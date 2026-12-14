"""December 2026 SOTA comparator suite and controls for study I3.

Implements sections 5.4, 5.5, and 6.1 (calibration metrics) of
`docs/preregistration-i3-sota-reader.md`:

- Single-token and depth baselines: `L2 LR`, `DiffMean`, `LayerMix`,
  `HalluTracer`, `logistic + stack_lr`.
- Token-pooling and second-moment comparators: `Attention Probe`, `MultiMax`
  (Kramar Eq. 9), `Rolling-Mean Attention` (Kramar Eq. 10), `EMA-Max`,
  `Goodfire Rolling-Max`, `Goodfire Covariance-Span`, `FAR.AI EFC`, and
  `CARE` (V-REx + orthogonal environment residuals).
- Non-activation `TF-IDF` control (word 1-2 + char 3-5 L2 logistic) and
  control-calibrated false-positive threshold metrics.
"""

from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from types import MappingProxyType
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion
import torch
import torch.nn.functional as fn

from tomography.reading import multireadout as mr
from tomography.reading.dmlt_orth import LAMBDAS
from tomography.reading.dmlt_orth import N_FOLDS
from tomography.reading.dmlt_orth import SLACK
from tomography.reading.dmlt_orth import Float64Array
from tomography.reading.dmlt_orth import FloatArray
from tomography.reading.dmlt_orth import IntArray
from tomography.reading.dmlt_orth import OrthogonalBasis
from tomography.reading.dmlt_orth import TokenSequences
from tomography.reading.dmlt_orth import fit_l2_logistic_weights
from tomography.reading.dmlt_orth import fit_layer_standardizer
from tomography.reading.dmlt_orth import trajectory_stats
from tomography.reading.invariance import pair_matrix
from tomography.reading.text_reader import pick_grid
from tomography.reading.text_reader import pick_layer
from tomography.reading.text_reader import worst_condition_auroc

COMPARATOR_NAMES: tuple[str, ...] = (
    "l2_lr",
    "diff_mean",
    "layer_mix",
    "hallutracer",
    "logistic_stack",
    "attention_probe",
    "multimax",
    "rolling_mean_attention",
    "ema_max",
    "goodfire_rolling_max",
    "goodfire_cov_span",
    "far_efc",
    "care",
    "tfidf",
)

NEURAL_LAMBDAS: tuple[float, ...] = (1e-3, 1e-2, 1e-1)
CARE_VREX_BETAS: tuple[float, ...] = (0.1, 1.0, 10.0)
KRAMAR_MLP_WIDTH = 100
KRAMAR_HEADS = 10
KRAMAR_WINDOW = 10
EMA_WINDOW = 16
GOODFIRE_WINDOW = 16
GOODFIRE_RANK = 16
GOODFIRE_EPS = 1e-4
GOODFIRE_POWER = 3.0 / 16.0
EFC_LAYERS = 6
EFC_PROJ_DIM = 64
EFC_SHRINKAGE = 0.1
EFC_FACTORS = 64
LAYERMIX_WIDTH = 5


@dataclass(frozen=True, eq=False)
class ComparatorFit:
    """Unified result container for every SOTA comparator and control.

    Attributes:
        name: Comparator identifier from `COMPARATOR_NAMES`.
        criterion: Selection worst-condition AUROC.
        select_scores: Scores on the selection block, shape `(n_sel, C_sel)`.
        report_scores: Scores on each report block, each `(m, C_rep)`.
        params: Selected hyperparameters and diagnostics.
        layer_weights: Optional linear directions in raw residual-stream units
            for steering/erasure diagnostics, shape `(L, d)` or `(1, d)`.
    """

    name: str
    criterion: float
    select_scores: Float64Array
    report_scores: list[Float64Array]
    params: Mapping[str, Any]
    layer_weights: Float64Array | None = None


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _check_seq_inputs(
    train_seqs: TokenSequences,
    labels: IntArray,
    select_seqs: TokenSequences,
    select_labels: IntArray,
    n_train_renderings: int,
    n_sel_conditions: int,
    reports: Sequence[tuple[TokenSequences, int]],
) -> tuple[IntArray, IntArray]:
    y_tr = np.asarray(labels, dtype=np.int64)
    y_sel = np.asarray(select_labels, dtype=np.int64)
    if (
        n_train_renderings < 1
        or train_seqs.n_items != y_tr.size * n_train_renderings
    ):
        raise ValueError(
            "train_seqs length must equal len(labels) * n_train_renderings"
        )
    if (
        n_sel_conditions < 1
        or select_seqs.n_items != y_sel.size * n_sel_conditions
    ):
        raise ValueError(
            "select_seqs length must equal len(select_labels) * "
            "n_sel_conditions"
        )
    for rep_seqs, n_cond in reports:
        if n_cond < 1 or rep_seqs.n_items % n_cond != 0:
            raise ValueError(
                "report sequence count must be divisible by n_conditions"
            )
    return y_tr, y_sel


def _standardize_and_project(
    train_seqs: TokenSequences,
    select_seqs: TokenSequences,
    reports: Sequence[tuple[TokenSequences, int]],
    n_train_renderings: int,
    basis: OrthogonalBasis | None = None,
) -> tuple[
    Float64Array,
    TokenSequences,
    TokenSequences,
    list[TokenSequences],
]:
    clean_idx = np.arange(
        0, train_seqs.n_items, n_train_renderings, dtype=np.int64
    )
    std = fit_layer_standardizer(train_seqs, clean_idx)
    tr_s = std.transform(train_seqs)
    sel_s = std.transform(select_seqs)
    rep_s = [std.transform(r) for r, _ in reports]
    if basis is not None:
        tr_s = basis.project_sequences(tr_s)
        sel_s = basis.project_sequences(sel_s)
        rep_s = [basis.project_sequences(r) for r in rep_s]
    return std.rms, tr_s, sel_s, rep_s


def _pad_single_layer(
    seqs: TokenSequences, layer: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pads one layer of `TokenSequences` into `(n, T_max, d)` and bool mask."""
    n_items = seqs.n_items
    d_model = seqs.d_model
    lengths = seqs.lengths
    t_max = int(lengths.max())
    x_np = np.zeros((n_items, t_max, d_model), dtype=np.float32)
    mask_np = np.zeros((n_items, t_max), dtype=bool)
    layer_data = seqs.data[layer]
    for i in range(n_items):
        a = int(seqs.offsets[i])
        b = int(seqs.offsets[i + 1])
        span = b - a
        x_np[i, :span, :] = layer_data[a:b]
        mask_np[i, :span] = True
    return (
        torch.as_tensor(x_np, dtype=torch.float32, device=device),
        torch.as_tensor(mask_np, dtype=torch.bool, device=device),
        torch.as_tensor(lengths, dtype=torch.int64, device=device),
    )


def _pad_selected_layers(
    seqs: TokenSequences,
    layer_indices: Sequence[int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Concatenates selected layers per token into `(n, T_max, k * d)`."""
    n_items = seqs.n_items
    d_model = seqs.d_model
    k_sel = len(layer_indices)
    lengths = seqs.lengths
    t_max = int(lengths.max())
    x_np = np.zeros((n_items, t_max, k_sel * d_model), dtype=np.float32)
    mask_np = np.zeros((n_items, t_max), dtype=bool)
    for j, layer in enumerate(layer_indices):
        layer_data = seqs.data[layer]
        c0 = j * d_model
        c1 = c0 + d_model
        for i in range(n_items):
            a = int(seqs.offsets[i])
            b = int(seqs.offsets[i + 1])
            span = b - a
            x_np[i, :span, c0:c1] = layer_data[a:b]
            if j == 0:
                mask_np[i, :span] = True
    return (
        torch.as_tensor(x_np, dtype=torch.float32, device=device),
        torch.as_tensor(mask_np, dtype=torch.bool, device=device),
        torch.as_tensor(lengths, dtype=torch.int64, device=device),
    )


def _fit_per_layer_anchor_lr(
    tr_last: Float64Array,
    row_labels: IntArray,
    sel_last: Float64Array,
    select_labels: IntArray,
    n_sel_conditions: int,
    rep_lasts: Sequence[Float64Array],
    lambdas: Sequence[float],
    device: str,
) -> tuple[
    Float64Array,
    Float64Array,
    Float64Array,
    Float64Array,
    Float64Array,
    Float64Array,
    list[Float64Array],
]:
    """Fits anchor-token L2 LR across all layers and picks `lam_l` per layer."""
    n_layers = tr_last.shape[0]
    n_sel = int(select_labels.size)
    lam_arr = np.asarray(lambdas, dtype=np.float64)
    grid_w, grid_b = fit_l2_logistic_weights(
        tr_last, row_labels, lam_arr, per_layer=False, device=device
    )
    sel_grid = (
        np.einsum("lnd,lgd->lgn", sel_last, grid_w) + grid_b[:, :, None]
    ).reshape(n_layers, lam_arr.size, n_sel, n_sel_conditions)
    crit = worst_condition_auroc(sel_grid, select_labels)
    best_j = pick_grid(crit, lam_arr)
    idx = np.arange(n_layers)
    w_best = grid_w[idx, best_j]
    b_best = grid_b[idx, best_j]
    lam_best = lam_arr[best_j]
    crit_best = crit[idx, best_j]
    tr_scores = np.einsum("lnd,ld->ln", tr_last, w_best) + b_best[:, None]
    sel_scores = sel_grid[idx, best_j]
    rep_scores = [
        np.einsum("lnd,ld->ln", rep, w_best) + b_best[:, None]
        for rep in rep_lasts
    ]
    return (
        w_best,
        b_best,
        lam_best,
        crit_best,
        tr_scores,
        sel_scores,
        rep_scores,
    )


def fit_l2_lr(
    train_seqs: TokenSequences,
    labels: IntArray,
    select_seqs: TokenSequences,
    select_labels: IntArray,
    *,
    n_train_renderings: int = 1,
    n_sel_conditions: int = 1,
    basis: OrthogonalBasis | None = None,
    reports: Sequence[tuple[TokenSequences, int]] = (),
    lambdas: Sequence[float] = LAMBDAS,
    device: str = "cpu",
) -> ComparatorFit:
    """Fits single-layer anchor-token L2 logistic regression (`B3`/`Ref`/`LS`).

    Args:
        train_seqs: Training token sequences (text-major, rendering 0 clean).
        labels: Binary training text labels `(n_train,)`.
        select_seqs: Selection token sequences (condition 0 clean).
        select_labels: Binary selection text labels `(n_sel,)`.
        n_train_renderings: Renderings per training text.
        n_sel_conditions: Conditions per selection text.
        basis: Optional per-layer orthogonal projection basis.
        reports: Optional `(report_seqs, n_conditions)` blocks.
        lambdas: L2 penalty grid.
        device: Torch device.

    Returns:
        Fitted `ComparatorFit` named `"l2_lr"`.
    """
    y_tr, y_sel = _check_seq_inputs(
        train_seqs,
        labels,
        select_seqs,
        select_labels,
        n_train_renderings,
        n_sel_conditions,
        reports,
    )
    rms, tr_s, sel_s, rep_s = _standardize_and_project(
        train_seqs, select_seqs, reports, n_train_renderings, basis
    )
    row_y = np.repeat(y_tr, n_train_renderings)
    w_best, _, lam_best, crit_best, _, sel_scores, rep_scores = (
        _fit_per_layer_anchor_lr(
            tr_s.last_tokens(),
            row_y,
            sel_s.last_tokens(),
            y_sel,
            n_sel_conditions,
            [r.last_tokens() for r in rep_s],
            lambdas,
            device,
        )
    )
    layer = pick_layer(crit_best, lam_best)
    rep_out = [
        rep_scores[i][layer].reshape(-1, n_c)
        for i, (_, n_c) in enumerate(reports)
    ]
    raw_w = (w_best[layer] / rms[layer])[None, :]
    return ComparatorFit(
        name="l2_lr",
        criterion=float(crit_best[layer]),
        select_scores=np.asarray(sel_scores[layer], dtype=np.float64),
        report_scores=rep_out,
        params={"layer": int(layer), "lambda": float(lam_best[layer])},
        layer_weights=np.asarray(raw_w, dtype=np.float64),
    )


def fit_diff_mean(
    train_seqs: TokenSequences,
    labels: IntArray,
    select_seqs: TokenSequences,
    select_labels: IntArray,
    *,
    n_train_renderings: int = 1,
    n_sel_conditions: int = 1,
    reports: Sequence[tuple[TokenSequences, int]] = (),
) -> ComparatorFit:
    """Fits single-layer `DiffMean` (`mu_1 - mu_0`) at the anchor token.

    Args:
        train_seqs: Training token sequences.
        labels: Binary training labels `(n_train,)`.
        select_seqs: Selection token sequences.
        select_labels: Binary selection labels `(n_sel,)`.
        n_train_renderings: Renderings per training text.
        n_sel_conditions: Conditions per selection text.
        reports: Optional `(report_seqs, n_conditions)` blocks.

    Returns:
        Fitted `ComparatorFit` named `"diff_mean"`.
    """
    y_tr, y_sel = _check_seq_inputs(
        train_seqs,
        labels,
        select_seqs,
        select_labels,
        n_train_renderings,
        n_sel_conditions,
        reports,
    )
    rms, tr_s, sel_s, rep_s = _standardize_and_project(
        train_seqs, select_seqs, reports, n_train_renderings
    )
    row_y = np.repeat(y_tr, n_train_renderings)
    tr_last = tr_s.last_tokens()
    sel_last = sel_s.last_tokens()
    directions = tr_last[:, row_y == 1, :].mean(axis=1) - tr_last[
        :, row_y == 0, :
    ].mean(axis=1)
    sel_scores = np.einsum("lnd,ld->ln", sel_last, directions).reshape(
        train_seqs.n_layers, y_sel.size, n_sel_conditions
    )
    crit = worst_condition_auroc(sel_scores, y_sel)
    layer = pick_layer(crit, np.ones(train_seqs.n_layers, dtype=np.float64))
    rep_out = [
        (r.last_tokens()[layer] @ directions[layer]).reshape(-1, n_c)
        for r, (_, n_c) in zip(rep_s, reports, strict=True)
    ]
    raw_w = (directions[layer] / rms[layer])[None, :]
    return ComparatorFit(
        name="diff_mean",
        criterion=float(crit[layer]),
        select_scores=np.asarray(sel_scores[layer], dtype=np.float64),
        report_scores=rep_out,
        params={"layer": int(layer)},
        layer_weights=np.asarray(raw_w, dtype=np.float64),
    )


def _standardize_layer_logits(
    tr_scores: Float64Array,
    sel_scores: Float64Array,
    rep_scores: Sequence[Float64Array],
) -> tuple[Float64Array, list[Float64Array]]:
    means = tr_scores.mean(axis=1)
    stds = tr_scores.std(axis=1)
    scales = np.where(stds > 1e-8, stds, 1.0)
    sel_std = (sel_scores - means[:, None, None]) / scales[:, None, None]
    rep_std = [(rep - means[:, None]) / scales[:, None] for rep in rep_scores]
    return np.asarray(sel_std, dtype=np.float64), rep_std


def fit_layer_mix(
    train_seqs: TokenSequences,
    labels: IntArray,
    select_seqs: TokenSequences,
    select_labels: IntArray,
    *,
    n_train_renderings: int = 1,
    n_sel_conditions: int = 1,
    window: int = LAYERMIX_WIDTH,
    basis: OrthogonalBasis | None = None,
    reports: Sequence[tuple[TokenSequences, int]] = (),
    lambdas: Sequence[float] = LAMBDAS,
    device: str = "cpu",
) -> ComparatorFit:
    """Fits `LayerMix` (EMNLP 2026): top-5 contiguous L2 LR equal average.

    Args:
        train_seqs: Training token sequences.
        labels: Binary training labels `(n_train,)`.
        select_seqs: Selection token sequences.
        select_labels: Binary selection labels `(n_sel,)`.
        n_train_renderings: Renderings per training text.
        n_sel_conditions: Conditions per selection text.
        window: Contiguous layer window size (default 5).
        basis: Optional orthogonal projection basis for `LayerMix + Q_paired`.
        reports: Optional `(report_seqs, n_conditions)` blocks.
        lambdas: Per-layer L2 penalty grid.
        device: Torch device.

    Returns:
        Fitted `ComparatorFit` named `"layer_mix"`.
    """
    y_tr, y_sel = _check_seq_inputs(
        train_seqs,
        labels,
        select_seqs,
        select_labels,
        n_train_renderings,
        n_sel_conditions,
        reports,
    )
    rms, tr_s, sel_s, rep_s = _standardize_and_project(
        train_seqs, select_seqs, reports, n_train_renderings, basis
    )
    row_y = np.repeat(y_tr, n_train_renderings)
    w_best, _, lam_best, crit_best, tr_scores, sel_scores, rep_scores = (
        _fit_per_layer_anchor_lr(
            tr_s.last_tokens(),
            row_y,
            sel_s.last_tokens(),
            y_sel,
            n_sel_conditions,
            [r.last_tokens() for r in rep_s],
            lambdas,
            device,
        )
    )
    n_layers = train_seqs.n_layers
    k_win = min(window, n_layers)
    best_start = max(
        range(n_layers - k_win + 1),
        key=lambda st: (float(crit_best[st : st + k_win].mean()), -st),
    )
    sel_std, rep_std = _standardize_layer_logits(
        tr_scores, sel_scores, rep_scores
    )
    win = slice(best_start, best_start + k_win)
    sel_mix = sel_std[win].mean(axis=0)
    rep_out = [
        rep_std[i][win].mean(axis=0).reshape(-1, n_c)
        for i, (_, n_c) in enumerate(reports)
    ]
    crit_val = float(worst_condition_auroc(sel_mix[None], y_sel)[0])
    return ComparatorFit(
        name="layer_mix",
        criterion=crit_val,
        select_scores=np.asarray(sel_mix, dtype=np.float64),
        report_scores=rep_out,
        params={
            "window_start": int(best_start),
            "window_size": int(k_win),
            "layer_lambdas": [float(v) for v in lam_best],
        },
        layer_weights=np.asarray(w_best / rms[:, None], dtype=np.float64),
    )


def fit_hallutracer(
    train_seqs: TokenSequences,
    labels: IntArray,
    select_seqs: TokenSequences,
    select_labels: IntArray,
    *,
    n_train_renderings: int = 1,
    n_sel_conditions: int = 1,
    basis: OrthogonalBasis | None = None,
    reports: Sequence[tuple[TokenSequences, int]] = (),
    lambdas: Sequence[float] = LAMBDAS,
    device: str = "cpu",
) -> ComparatorFit:
    """Fits `HalluTracer` (2026): equal all-layer average of standardized LR.

    Args:
        train_seqs: Training token sequences.
        labels: Binary training labels `(n_train,)`.
        select_seqs: Selection token sequences.
        select_labels: Binary selection labels `(n_sel,)`.
        n_train_renderings: Renderings per training text.
        n_sel_conditions: Conditions per selection text.
        basis: Optional projection basis for `HalluTracer + Q_paired`.
        reports: Optional `(report_seqs, n_conditions)` blocks.
        lambdas: Per-layer L2 penalty grid.
        device: Torch device.

    Returns:
        Fitted `ComparatorFit` named `"hallutracer"`.
    """
    y_tr, y_sel = _check_seq_inputs(
        train_seqs,
        labels,
        select_seqs,
        select_labels,
        n_train_renderings,
        n_sel_conditions,
        reports,
    )
    rms, tr_s, sel_s, rep_s = _standardize_and_project(
        train_seqs, select_seqs, reports, n_train_renderings, basis
    )
    row_y = np.repeat(y_tr, n_train_renderings)
    w_best, _, lam_best, _, tr_scores, sel_scores, rep_scores = (
        _fit_per_layer_anchor_lr(
            tr_s.last_tokens(),
            row_y,
            sel_s.last_tokens(),
            y_sel,
            n_sel_conditions,
            [r.last_tokens() for r in rep_s],
            lambdas,
            device,
        )
    )
    sel_std, rep_std = _standardize_layer_logits(
        tr_scores, sel_scores, rep_scores
    )
    sel_avg = sel_std.mean(axis=0)
    rep_out = [
        rep_std[i].mean(axis=0).reshape(-1, n_c)
        for i, (_, n_c) in enumerate(reports)
    ]
    crit_val = float(worst_condition_auroc(sel_avg[None], y_sel)[0])
    return ComparatorFit(
        name="hallutracer",
        criterion=crit_val,
        select_scores=np.asarray(sel_avg, dtype=np.float64),
        report_scores=rep_out,
        params={"layer_lambdas": [float(v) for v in lam_best]},
        layer_weights=np.asarray(w_best / rms[:, None], dtype=np.float64),
    )


def fit_logistic_stack(
    train_seqs: TokenSequences,
    labels: IntArray,
    pairs: IntArray,
    texts: Sequence[str],
    select_seqs: TokenSequences,
    select_labels: IntArray,
    *,
    n_train_renderings: int = 1,
    n_sel_conditions: int = 1,
    reports: Sequence[tuple[TokenSequences, int]] = (),
    lambdas: Sequence[float] = LAMBDAS,
    n_folds: int = N_FOLDS,
    fold_seed: int = 0,
    device: str = "cpu",
) -> ComparatorFit:
    """Fits `logistic + stack_lr` (Nordby et al. 2026) at the anchor token.

    Args:
        train_seqs: Training token sequences.
        labels: Binary training labels `(n_train,)`.
        pairs: Pair ids `(n_train,)`.
        texts: Raw training texts for `cluster_pair_folds`.
        select_seqs: Selection token sequences.
        select_labels: Binary selection labels `(n_sel,)`.
        n_train_renderings: Renderings per training text.
        n_sel_conditions: Conditions per selection text.
        reports: Optional `(report_seqs, n_conditions)` blocks.
        lambdas: Per-layer and stacker L2 penalty grid.
        n_folds: Cross-fitting fold count.
        fold_seed: Seed for `cluster_pair_folds`.
        device: Torch device.

    Returns:
        Fitted `ComparatorFit` named `"logistic_stack"`.
    """
    y_tr, y_sel = _check_seq_inputs(
        train_seqs,
        labels,
        select_seqs,
        select_labels,
        n_train_renderings,
        n_sel_conditions,
        reports,
    )
    rms, tr_s, sel_s, rep_s = _standardize_and_project(
        train_seqs, select_seqs, reports, n_train_renderings
    )
    row_y = np.repeat(y_tr, n_train_renderings)
    w_best, _, lam_best, _, _, sel_layer, rep_layer = _fit_per_layer_anchor_lr(
        tr_s.last_tokens(),
        row_y,
        sel_s.last_tokens(),
        y_sel,
        n_sel_conditions,
        [r.last_tokens() for r in rep_s],
        lambdas,
        device,
    )

    n_layers = train_seqs.n_layers
    oof = np.empty((row_y.size, n_layers), dtype=np.float64)
    folds = mr.cluster_pair_folds(
        pair_matrix(pairs), texts, n_folds=n_folds, seed=fold_seed
    )
    offsets = np.arange(n_train_renderings, dtype=np.int64)
    for fit_t, held_t in folds:
        fit_r = (fit_t[:, None] * n_train_renderings + offsets[None, :]).ravel()
        held_r = (
            held_t[:, None] * n_train_renderings + offsets[None, :]
        ).ravel()
        fold_tr_raw = train_seqs.slice_items(fit_r)
        fold_he_raw = train_seqs.slice_items(held_r)
        clean_local = np.arange(
            0, fit_r.size, n_train_renderings, dtype=np.int64
        )
        f_std = fit_layer_standardizer(fold_tr_raw, clean_local)
        f_tr = f_std.transform(fold_tr_raw).last_tokens()
        f_he = f_std.transform(fold_he_raw).last_tokens()
        fw, fb = fit_l2_logistic_weights(
            f_tr, row_y[fit_r], lam_best, per_layer=True, device=device
        )
        oof[held_r] = (np.einsum("lnd,ld->ln", f_he, fw) + fb[:, None]).T

    sel_flat = np.moveaxis(sel_layer, 0, -1).reshape(-1, n_layers)
    rep_flats = [rep.T for rep in rep_layer]
    oof_s, sel_std, reps_std = mr.standardize_oof(oof, sel_flat, rep_flats)
    lam_arr = np.asarray(lambdas, dtype=np.float64)
    sw, sb = fit_l2_logistic_weights(
        oof_s[None], row_y, lam_arr, per_layer=False, device="cpu"
    )
    sel_grid = (sel_std @ sw[0].T + sb[0][None, :]).T.reshape(
        lam_arr.size, y_sel.size, n_sel_conditions
    )
    crit = worst_condition_auroc(sel_grid, y_sel)
    best_s = int(pick_grid(crit[None], lam_arr)[0])
    rep_out = [
        (r_std @ sw[0, best_s] + sb[0, best_s]).reshape(-1, n_c)
        for r_std, (_, n_c) in zip(reps_std, reports, strict=True)
    ]
    return ComparatorFit(
        name="logistic_stack",
        criterion=float(crit[best_s]),
        select_scores=np.asarray(sel_grid[best_s], dtype=np.float64),
        report_scores=rep_out,
        params={
            "stack_lambda": float(lam_arr[best_s]),
            "layer_lambdas": [float(v) for v in lam_best],
        },
        layer_weights=np.asarray(w_best / rms[:, None], dtype=np.float64),
    )


def _train_torch_probe(
    forward_fn: Callable[[], torch.Tensor],
    params: Sequence[torch.Tensor],
    y_train: torch.Tensor,
    lam: float,
    *,
    epochs: int,
    lr: float,
    seed: int,
    l2_params: Sequence[torch.Tensor],
) -> None:
    """Runs deterministic full-batch AdamW + cosine schedule for a probe."""
    del seed
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, epochs)
    )
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        logits = forward_fn()
        loss = fn.binary_cross_entropy_with_logits(logits, y_train)
        if lam > 0.0 and l2_params:
            reg = sum((p * p).sum() for p in l2_params)
            loss = loss + 0.5 * lam * reg
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
        opt.step()
        sched.step()


def fit_attention_probe(
    train_seqs: TokenSequences,
    labels: IntArray,
    select_seqs: TokenSequences,
    select_labels: IntArray,
    *,
    n_train_renderings: int = 1,
    n_sel_conditions: int = 1,
    reports: Sequence[tuple[TokenSequences, int]] = (),
    lambdas: Sequence[float] = NEURAL_LAMBDAS,
    epochs: int = 60,
    lr: float = 5e-2,
    seed: int = 0,
    device: str = "cpu",
) -> ComparatorFit:
    """Fits single-layer softmax `Attention Probe` (McKenzie et al. 2025).

    Args:
        train_seqs: Training token sequences.
        labels: Binary training labels `(n_train,)`.
        select_seqs: Selection token sequences.
        select_labels: Binary selection labels `(n_sel,)`.
        n_train_renderings: Renderings per training text.
        n_sel_conditions: Conditions per selection text.
        reports: Optional `(report_seqs, n_conditions)` blocks.
        lambdas: L2 penalty grid.
        epochs: Optimization steps per fit.
        lr: Initial Adam learning rate.
        seed: Deterministic initialization seed.
        device: Torch device.

    Returns:
        Fitted `ComparatorFit` named `"attention_probe"`.
    """
    y_tr, y_sel = _check_seq_inputs(
        train_seqs,
        labels,
        select_seqs,
        select_labels,
        n_train_renderings,
        n_sel_conditions,
        reports,
    )
    _, tr_s, sel_s, rep_s = _standardize_and_project(
        train_seqs, select_seqs, reports, n_train_renderings
    )
    dev = _resolve_device(device)
    row_y = np.repeat(y_tr, n_train_renderings)
    y_t = torch.as_tensor(row_y, dtype=torch.float32, device=dev)
    lam_arr = np.asarray(lambdas, dtype=np.float64)
    n_layers = tr_s.n_layers
    d_model = tr_s.d_model

    # Mean-token L2 LR provides a non-zero initial value head so queries get
    # immediate non-zero gradients instead of stalling at the zero saddle.
    init_w, init_b = fit_l2_logistic_weights(
        tr_s.mean_tokens(), row_y, (1e-2,), per_layer=False, device=device
    )

    best_crit = -np.inf
    best_lam = -np.inf
    best_layer = 0
    best_sel = np.zeros((y_sel.size, n_sel_conditions), dtype=np.float64)
    best_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    for layer in range(n_layers):
        x_tr, m_tr, _ = _pad_single_layer(tr_s, layer, dev)
        x_sel, m_sel, _ = _pad_single_layer(sel_s, layer, dev)

        def score_batch(
            x: torch.Tensor,
            mask: torch.Tensor,
            q_vec: torch.Tensor,
            v_vec: torch.Tensor,
            b_val: torch.Tensor,
        ) -> torch.Tensor:
            q_logits = torch.einsum("btd,d->bt", x, q_vec).masked_fill(
                ~mask, float("-inf")
            )
            attn = torch.softmax(q_logits, dim=-1)
            vals = torch.einsum("btd,d->bt", x, v_vec) + b_val
            return (attn * vals).sum(dim=-1)

        for lam in lam_arr:
            q = torch.zeros(d_model, dtype=torch.float32, device=dev)
            v = torch.as_tensor(
                init_w[layer, 0], dtype=torch.float32, device=dev
            ).clone()
            b = torch.tensor(
                float(init_b[layer, 0]), dtype=torch.float32, device=dev
            )
            q.requires_grad_(True)
            v.requires_grad_(True)
            b.requires_grad_(True)
            _train_torch_probe(
                partial(score_batch, x_tr, m_tr, q, v, b),
                (q, v, b),
                y_t,
                float(lam),
                epochs=epochs,
                lr=lr,
                seed=seed + layer * 31,
                l2_params=(q, v),
            )
            with torch.inference_mode():
                s_sel = (
                    score_batch(x_sel, m_sel, q, v, b)
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                    .reshape(y_sel.size, n_sel_conditions)
                )
            crit = float(worst_condition_auroc(s_sel[None], y_sel)[0])
            if (crit > best_crit + SLACK) or (
                abs(crit - best_crit) <= SLACK and (lam > best_lam + SLACK)
            ):
                best_crit = crit
                best_lam = float(lam)
                best_layer = layer
                best_sel = s_sel
                best_state = (
                    q.detach().clone(),
                    v.detach().clone(),
                    b.detach().clone(),
                )

    assert best_state is not None
    q_win, v_win, b_win = best_state
    rep_out: list[Float64Array] = []
    with torch.inference_mode():
        for r_seq, (_, n_c) in zip(rep_s, reports, strict=True):
            x_r, m_r, _ = _pad_single_layer(r_seq, best_layer, dev)
            q_logits = torch.einsum("btd,d->bt", x_r, q_win).masked_fill(
                ~m_r, float("-inf")
            )
            attn = torch.softmax(q_logits, dim=-1)
            vals = torch.einsum("btd,d->bt", x_r, v_win) + b_win
            scores = (attn * vals).sum(dim=-1).cpu().numpy().astype(np.float64)
            rep_out.append(scores.reshape(-1, n_c))

    return ComparatorFit(
        name="attention_probe",
        criterion=best_crit,
        select_scores=best_sel,
        report_scores=rep_out,
        params={"layer": int(best_layer), "lambda": best_lam},
    )


def fit_multimax(
    train_seqs: TokenSequences,
    labels: IntArray,
    select_seqs: TokenSequences,
    select_labels: IntArray,
    *,
    n_train_renderings: int = 1,
    n_sel_conditions: int = 1,
    reports: Sequence[tuple[TokenSequences, int]] = (),
    mlp_width: int = KRAMAR_MLP_WIDTH,
    n_heads: int = KRAMAR_HEADS,
    lambdas: Sequence[float] = NEURAL_LAMBDAS,
    epochs: int = 50,
    lr: float = 1e-2,
    seed: int = 0,
    device: str = "cpu",
) -> ComparatorFit:
    """Fits `MultiMax` (Kramar et al. 2026, Eq. 9): MLP + H heads hard max sum.

    Args:
        train_seqs: Training token sequences.
        labels: Binary training labels `(n_train,)`.
        select_seqs: Selection token sequences.
        select_labels: Binary selection labels `(n_sel,)`.
        n_train_renderings: Renderings per training text.
        n_sel_conditions: Conditions per selection text.
        reports: Optional `(report_seqs, n_conditions)` blocks.
        mlp_width: Shared per-token ReLU MLP hidden width (default 100).
        n_heads: Number of heads summed across hard max (default 10).
        lambdas: L2 penalty grid.
        epochs: Optimization steps.
        lr: Initial Adam learning rate.
        seed: Deterministic initialization seed.
        device: Torch device.

    Returns:
        Fitted `ComparatorFit` named `"multimax"`.
    """
    y_tr, y_sel = _check_seq_inputs(
        train_seqs,
        labels,
        select_seqs,
        select_labels,
        n_train_renderings,
        n_sel_conditions,
        reports,
    )
    _, tr_s, sel_s, rep_s = _standardize_and_project(
        train_seqs, select_seqs, reports, n_train_renderings
    )
    dev = _resolve_device(device)
    row_y = np.repeat(y_tr, n_train_renderings)
    y_t = torch.as_tensor(row_y, dtype=torch.float32, device=dev)
    lam_arr = np.asarray(lambdas, dtype=np.float64)
    n_layers = tr_s.n_layers
    d_model = tr_s.d_model

    def forward(
        x: torch.Tensor,
        mask: torch.Tensor,
        w1: torch.Tensor,
        b1: torch.Tensor,
        vh: torch.Tensor,
        b_out: torch.Tensor,
    ) -> torch.Tensor:
        hidden = fn.relu(torch.matmul(x, w1) + b1)
        head_vals = torch.matmul(hidden, vh).masked_fill(
            ~mask.unsqueeze(-1), float("-inf")
        )
        return head_vals.max(dim=1).values.sum(dim=-1) + b_out

    best_crit = -np.inf
    best_lam = -np.inf
    best_layer = 0
    best_sel = np.zeros((y_sel.size, n_sel_conditions), dtype=np.float64)
    best_state: tuple[torch.Tensor, ...] | None = None

    for layer in range(n_layers):
        x_tr, m_tr, _ = _pad_single_layer(tr_s, layer, dev)
        x_sel, m_sel, _ = _pad_single_layer(sel_s, layer, dev)
        for lam in lam_arr:
            gen = torch.Generator(device=dev)
            gen.manual_seed(seed + layer * 97 + 13)
            w1 = (
                torch.randn((d_model, mlp_width), generator=gen, device=dev)
                * ((2.0 / max(d_model, 1)) ** 0.5)
            ).requires_grad_(True)
            b1 = torch.zeros(mlp_width, device=dev, requires_grad=True)
            vh = (
                torch.randn((mlp_width, n_heads), generator=gen, device=dev)
                * ((1.0 / max(mlp_width * n_heads, 1)) ** 0.5)
            ).requires_grad_(True)
            b_out = torch.zeros((), device=dev, requires_grad=True)
            _train_torch_probe(
                partial(forward, x_tr, m_tr, w1, b1, vh, b_out),
                (w1, b1, vh, b_out),
                y_t,
                float(lam),
                epochs=epochs,
                lr=lr,
                seed=seed,
                l2_params=(w1, vh),
            )
            with torch.inference_mode():
                s_sel = (
                    forward(x_sel, m_sel, w1, b1, vh, b_out)
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                    .reshape(y_sel.size, n_sel_conditions)
                )
            crit = float(worst_condition_auroc(s_sel[None], y_sel)[0])
            if (crit > best_crit + SLACK) or (
                abs(crit - best_crit) <= SLACK and (lam > best_lam + SLACK)
            ):
                best_crit = crit
                best_lam = float(lam)
                best_layer = layer
                best_sel = s_sel
                best_state = tuple(
                    p.detach().clone() for p in (w1, b1, vh, b_out)
                )

    assert best_state is not None
    w1_w, b1_w, vh_w, bout_w = best_state
    rep_out: list[Float64Array] = []
    with torch.inference_mode():
        for r_seq, (_, n_c) in zip(rep_s, reports, strict=True):
            x_r, m_r, _ = _pad_single_layer(r_seq, best_layer, dev)
            scores = (
                forward(x_r, m_r, w1_w, b1_w, vh_w, bout_w)
                .cpu()
                .numpy()
                .astype(np.float64)
            )
            rep_out.append(scores.reshape(-1, n_c))

    return ComparatorFit(
        name="multimax",
        criterion=best_crit,
        select_scores=best_sel,
        report_scores=rep_out,
        params={
            "layer": int(best_layer),
            "lambda": best_lam,
            "mlp_width": int(mlp_width),
            "n_heads": int(n_heads),
        },
    )


def fit_rolling_mean_attention(
    train_seqs: TokenSequences,
    labels: IntArray,
    select_seqs: TokenSequences,
    select_labels: IntArray,
    *,
    n_train_renderings: int = 1,
    n_sel_conditions: int = 1,
    reports: Sequence[tuple[TokenSequences, int]] = (),
    mlp_width: int = KRAMAR_MLP_WIDTH,
    n_heads: int = KRAMAR_HEADS,
    window: int = KRAMAR_WINDOW,
    lambdas: Sequence[float] = NEURAL_LAMBDAS,
    epochs: int = 50,
    lr: float = 1e-2,
    seed: int = 0,
    device: str = "cpu",
) -> ComparatorFit:
    """Fits `Max-of-Rolling-Means Attention` (Kramar et al. 2026, Eq. 10).

    Args:
        train_seqs: Training token sequences.
        labels: Binary training labels `(n_train,)`.
        select_seqs: Selection token sequences.
        select_labels: Binary selection labels `(n_sel,)`.
        n_train_renderings: Renderings per training text.
        n_sel_conditions: Conditions per selection text.
        reports: Optional `(report_seqs, n_conditions)` blocks.
        mlp_width: Shared per-token ReLU MLP width (default 100).
        n_heads: Number of windowed attention heads (default 10).
        window: Sliding window width `W` (default 10).
        lambdas: L2 penalty grid.
        epochs: Optimization steps.
        lr: Initial Adam learning rate.
        seed: Deterministic seed.
        device: Torch device.

    Returns:
        Fitted `ComparatorFit` named `"rolling_mean_attention"`.
    """
    y_tr, y_sel = _check_seq_inputs(
        train_seqs,
        labels,
        select_seqs,
        select_labels,
        n_train_renderings,
        n_sel_conditions,
        reports,
    )
    _, tr_s, sel_s, rep_s = _standardize_and_project(
        train_seqs, select_seqs, reports, n_train_renderings
    )
    dev = _resolve_device(device)
    row_y = np.repeat(y_tr, n_train_renderings)
    y_t = torch.as_tensor(row_y, dtype=torch.float32, device=dev)
    lam_arr = np.asarray(lambdas, dtype=np.float64)
    n_layers = tr_s.n_layers
    d_model = tr_s.d_model

    def forward(
        x: torch.Tensor,
        mask: torch.Tensor,
        lengths: torch.Tensor,
        w1: torch.Tensor,
        b1: torch.Tensor,
        qh: torch.Tensor,
        vh: torch.Tensor,
        b_out: torch.Tensor,
    ) -> torch.Tensor:
        hidden = fn.relu(torch.matmul(x, w1) + b1)
        q = torch.matmul(hidden, qh).transpose(1, 2)  # (B, H, T)
        v = torch.matmul(hidden, vh).transpose(1, 2)  # (B, H, T)

        q_short = q.masked_fill(~mask.unsqueeze(1), float("-inf"))
        short_heads = (torch.softmax(q_short, dim=-1) * v).sum(dim=-1)
        if x.shape[1] < window:
            return short_heads.sum(dim=-1) + b_out

        q_win = q.unfold(-1, window, 1)  # (B, H, n_win, W)
        v_win = v.unfold(-1, window, 1)
        win_valid = mask.unfold(-1, window, 1).all(dim=-1)  # (B, n_win)
        has_win = lengths >= window
        # Guarantee window 0 stays unmasked on short rows so max backward
        # never encounters -inf before torch.where selects short_heads.
        safe_valid = win_valid.clone()
        safe_valid[~has_win, 0] = True
        win_means = (torch.softmax(q_win, dim=-1) * v_win).sum(dim=-1)
        long_heads = (
            win_means.masked_fill(~safe_valid.unsqueeze(1), float("-inf"))
            .max(dim=-1)
            .values
        )
        head_out = torch.where(has_win.unsqueeze(1), long_heads, short_heads)
        return head_out.sum(dim=-1) + b_out

    best_crit = -np.inf
    best_lam = -np.inf
    best_layer = 0
    best_sel = np.zeros((y_sel.size, n_sel_conditions), dtype=np.float64)
    best_state: tuple[torch.Tensor, ...] | None = None

    for layer in range(n_layers):
        x_tr, m_tr, l_tr = _pad_single_layer(tr_s, layer, dev)
        x_sel, m_sel, l_sel = _pad_single_layer(sel_s, layer, dev)
        for lam in lam_arr:
            gen = torch.Generator(device=dev)
            gen.manual_seed(seed + layer * 101 + 17)
            w1 = (
                torch.randn((d_model, mlp_width), generator=gen, device=dev)
                * ((2.0 / max(d_model, 1)) ** 0.5)
            ).requires_grad_(True)
            b1 = torch.zeros(mlp_width, device=dev, requires_grad=True)
            qh = (
                torch.randn((mlp_width, n_heads), generator=gen, device=dev)
                * ((1.0 / max(mlp_width, 1)) ** 0.5)
            ).requires_grad_(True)
            vh = (
                torch.randn((mlp_width, n_heads), generator=gen, device=dev)
                * ((1.0 / max(mlp_width * n_heads, 1)) ** 0.5)
            ).requires_grad_(True)
            b_out = torch.zeros((), device=dev, requires_grad=True)
            _train_torch_probe(
                partial(forward, x_tr, m_tr, l_tr, w1, b1, qh, vh, b_out),
                (w1, b1, qh, vh, b_out),
                y_t,
                float(lam),
                epochs=epochs,
                lr=lr,
                seed=seed,
                l2_params=(w1, qh, vh),
            )
            with torch.inference_mode():
                s_sel = (
                    forward(x_sel, m_sel, l_sel, w1, b1, qh, vh, b_out)
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                    .reshape(y_sel.size, n_sel_conditions)
                )
            crit = float(worst_condition_auroc(s_sel[None], y_sel)[0])
            if (crit > best_crit + SLACK) or (
                abs(crit - best_crit) <= SLACK and (lam > best_lam + SLACK)
            ):
                best_crit = crit
                best_lam = float(lam)
                best_layer = layer
                best_sel = s_sel
                best_state = tuple(
                    p.detach().clone() for p in (w1, b1, qh, vh, b_out)
                )

    assert best_state is not None
    w1_w, b1_w, qh_w, vh_w, bout_w = best_state
    rep_out: list[Float64Array] = []
    with torch.inference_mode():
        for r_seq, (_, n_c) in zip(rep_s, reports, strict=True):
            x_r, m_r, l_r = _pad_single_layer(r_seq, best_layer, dev)
            scores = (
                forward(x_r, m_r, l_r, w1_w, b1_w, qh_w, vh_w, bout_w)
                .cpu()
                .numpy()
                .astype(np.float64)
            )
            rep_out.append(scores.reshape(-1, n_c))

    return ComparatorFit(
        name="rolling_mean_attention",
        criterion=best_crit,
        select_scores=best_sel,
        report_scores=rep_out,
        params={
            "layer": int(best_layer),
            "lambda": best_lam,
            "mlp_width": int(mlp_width),
            "n_heads": int(n_heads),
            "window": int(window),
        },
    )


def ema_max_scores(
    token_scores: FloatArray,
    offsets: IntArray,
    *,
    window: int = EMA_WINDOW,
) -> Float64Array:
    """Computes streaming `max_t EMA_t` with `beta = 2 / (W + 1)`.

    Args:
        token_scores: Per-token logits of shape `(total_tokens,)`.
        offsets: Sequence offsets of shape `(n_items + 1,)`.
        window: Effective EMA window `W` (default 16).

    Returns:
        Sequence scores of shape `(n_items,)`.

    Raises:
        ValueError: If `window < 1` or shapes disagree.
    """
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    sc = np.asarray(token_scores, dtype=np.float64)
    offs = np.asarray(offsets, dtype=np.int64)
    if sc.ndim != 1 or offs.ndim != 1 or int(offs[-1]) != sc.size:
        raise ValueError("token_scores and offsets shapes disagree")
    beta = 2.0 / float(window + 1)
    keep = 1.0 - beta
    n_items = int(offs.size - 1)
    out = np.empty(n_items, dtype=np.float64)
    for i in range(n_items):
        a = int(offs[i])
        b = int(offs[i + 1])
        ema = float(sc[a])
        best = ema
        for t in range(a + 1, b):
            ema = beta * float(sc[t]) + keep * ema
            if ema > best:
                best = ema
        out[i] = best
    return out


def fit_ema_max(
    train_seqs: TokenSequences,
    labels: IntArray,
    select_seqs: TokenSequences,
    select_labels: IntArray,
    *,
    n_train_renderings: int = 1,
    n_sel_conditions: int = 1,
    reports: Sequence[tuple[TokenSequences, int]] = (),
    window: int = EMA_WINDOW,
    lambdas: Sequence[float] = NEURAL_LAMBDAS,
    epochs: int = 50,
    lr: float = 2e-2,
    seed: int = 0,
    device: str = "cpu",
) -> ComparatorFit:
    """Fits `EMA-Max` (Cunningham et al. 2026): linear streaming probe.

    Trains all-layer linear per-token weights via sliding-window mean (`W=16`)
    softmax-weighted loss and evaluates with streaming `max_t EMA_t`
    (`beta = 2 / (W + 1)`).

    Args:
        train_seqs: Training token sequences.
        labels: Binary training labels `(n_train,)`.
        select_seqs: Selection token sequences.
        select_labels: Binary selection labels `(n_sel,)`.
        n_train_renderings: Renderings per training text.
        n_sel_conditions: Conditions per selection text.
        reports: Optional `(report_seqs, n_conditions)` blocks.
        window: Sliding/EMA window `W` (default 16).
        lambdas: L2 penalty grid.
        epochs: Optimization steps.
        lr: Initial Adam learning rate.
        seed: Deterministic seed.
        device: Torch device.

    Returns:
        Fitted `ComparatorFit` named `"ema_max"`.
    """
    y_tr, y_sel = _check_seq_inputs(
        train_seqs,
        labels,
        select_seqs,
        select_labels,
        n_train_renderings,
        n_sel_conditions,
        reports,
    )
    rms, tr_s, sel_s, rep_s = _standardize_and_project(
        train_seqs, select_seqs, reports, n_train_renderings
    )
    dev = _resolve_device(device)
    row_y = np.repeat(y_tr, n_train_renderings)
    y_t = torch.as_tensor(row_y, dtype=torch.float32, device=dev)
    all_layers = tuple(range(tr_s.n_layers))
    x_tr, m_tr, l_tr = _pad_selected_layers(tr_s, all_layers, dev)
    width = tr_s.n_layers * tr_s.d_model
    lam_arr = np.asarray(lambdas, dtype=np.float64)

    def train_forward(w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        tok = torch.matmul(x_tr, w) + b  # (B, T)
        full_mean = (tok * m_tr.to(tok.dtype)).sum(dim=-1) / l_tr.to(tok.dtype)
        if x_tr.shape[1] < window:
            return full_mean
        win_means = tok.unfold(-1, window, 1).mean(dim=-1)  # (B, n_win)
        win_valid = m_tr.unfold(-1, window, 1).all(dim=-1)
        has_win = l_tr >= window
        safe_valid = win_valid.clone()
        safe_valid[~has_win, 0] = True
        weights = torch.softmax(
            win_means.masked_fill(~safe_valid, float("-inf")), dim=-1
        )
        long_score = (weights * win_means).sum(dim=-1)
        return torch.where(has_win, long_score, full_mean)

    def infer_ema(
        seqs: TokenSequences, w_np: Float64Array, b_val: float
    ) -> Float64Array:
        w_layers = w_np.reshape(seqs.n_layers, seqs.d_model)
        tok = (
            np.einsum(
                "ltd,ld->t", np.asarray(seqs.data, dtype=np.float64), w_layers
            )
            + b_val
        )
        return ema_max_scores(tok, seqs.offsets, window=window)

    best_crit = -np.inf
    best_lam = -np.inf
    best_sel = np.zeros((y_sel.size, n_sel_conditions), dtype=np.float64)
    best_wb: tuple[Float64Array, float] | None = None

    for lam in lam_arr:
        w = torch.zeros(
            width, dtype=torch.float32, device=dev, requires_grad=True
        )
        b = torch.zeros((), dtype=torch.float32, device=dev, requires_grad=True)
        _train_torch_probe(
            partial(train_forward, w, b),
            (w, b),
            y_t,
            float(lam),
            epochs=epochs,
            lr=lr,
            seed=seed,
            l2_params=(w,),
        )
        w_np = w.detach().cpu().numpy().astype(np.float64)
        b_val = float(b.detach().cpu().item())
        s_sel = infer_ema(sel_s, w_np, b_val).reshape(
            y_sel.size, n_sel_conditions
        )
        crit = float(worst_condition_auroc(s_sel[None], y_sel)[0])
        if (crit > best_crit + SLACK) or (
            abs(crit - best_crit) <= SLACK and (lam > best_lam + SLACK)
        ):
            best_crit = crit
            best_lam = float(lam)
            best_sel = s_sel
            best_wb = (w_np, b_val)

    assert best_wb is not None
    w_win, b_win = best_wb
    rep_out = [
        infer_ema(r_seq, w_win, b_win).reshape(-1, n_c)
        for r_seq, (_, n_c) in zip(rep_s, reports, strict=True)
    ]
    raw_w = w_win.reshape(tr_s.n_layers, tr_s.d_model) / rms[:, None]
    return ComparatorFit(
        name="ema_max",
        criterion=best_crit,
        select_scores=best_sel,
        report_scores=rep_out,
        params={"lambda": best_lam, "window": int(window)},
        layer_weights=np.asarray(raw_w, dtype=np.float64),
    )


def fit_goodfire_rolling_max(
    train_seqs: TokenSequences,
    labels: IntArray,
    select_seqs: TokenSequences,
    select_labels: IntArray,
    *,
    n_train_renderings: int = 1,
    n_sel_conditions: int = 1,
    reports: Sequence[tuple[TokenSequences, int]] = (),
    window: int = GOODFIRE_WINDOW,
    lambdas: Sequence[float] = LAMBDAS,
    device: str = "cpu",
) -> ComparatorFit:
    """Fits `Goodfire Rolling-Max` (Dec 2026): linear probe + W=16 rolling max.

    Args:
        train_seqs: Training token sequences.
        labels: Binary training labels `(n_train,)`.
        select_seqs: Selection token sequences.
        select_labels: Binary selection labels `(n_sel,)`.
        n_train_renderings: Renderings per training text.
        n_sel_conditions: Conditions per selection text.
        reports: Optional `(report_seqs, n_conditions)` blocks.
        window: Rolling mean window width `W` (default 16).
        lambdas: L2 penalty grid.
        device: Torch device.

    Returns:
        Fitted `ComparatorFit` named `"goodfire_rolling_max"`.
    """
    y_tr, y_sel = _check_seq_inputs(
        train_seqs,
        labels,
        select_seqs,
        select_labels,
        n_train_renderings,
        n_sel_conditions,
        reports,
    )
    rms, tr_s, sel_s, rep_s = _standardize_and_project(
        train_seqs, select_seqs, reports, n_train_renderings
    )
    row_y = np.repeat(y_tr, n_train_renderings)
    lam_arr = np.asarray(lambdas, dtype=np.float64)
    grid_w, grid_b = fit_l2_logistic_weights(
        tr_s.mean_tokens(), row_y, lam_arr, per_layer=False, device=device
    )
    n_layers = tr_s.n_layers
    sel_data64 = np.asarray(sel_s.data, dtype=np.float64)
    sel_grid = np.empty(
        (n_layers, lam_arr.size, y_sel.size, n_sel_conditions),
        dtype=np.float64,
    )
    for j in range(lam_arr.size):
        tok = (
            np.einsum("ltd,ld->lt", sel_data64, grid_w[:, j, :])
            + grid_b[:, j][:, None]
        )
        # Column 2 of each layer's 4-stat block is exact rolling_max_W.
        rmax = trajectory_stats(tok, sel_s.offsets, window=window)[:, 2::4]
        sel_grid[:, j] = rmax.T.reshape(n_layers, y_sel.size, n_sel_conditions)

    crit = worst_condition_auroc(sel_grid, y_sel)
    best_j = pick_grid(crit, lam_arr)
    idx = np.arange(n_layers)
    layer = pick_layer(crit[idx, best_j], lam_arr[best_j])
    j_win = int(best_j[layer])
    w_win = grid_w[layer, j_win]
    b_win = float(grid_b[layer, j_win])

    rep_out: list[Float64Array] = []
    for r_seq, (_, n_c) in zip(rep_s, reports, strict=True):
        tok_r = (
            np.asarray(r_seq.data[layer], dtype=np.float64) @ w_win + b_win
        )[None, :]
        rmax_r = trajectory_stats(tok_r, r_seq.offsets, window=window)[:, 2]
        rep_out.append(rmax_r.reshape(-1, n_c))

    return ComparatorFit(
        name="goodfire_rolling_max",
        criterion=float(crit[layer, j_win]),
        select_scores=np.asarray(sel_grid[layer, j_win], dtype=np.float64),
        report_scores=rep_out,
        params={
            "layer": int(layer),
            "lambda": float(lam_arr[j_win]),
            "window": int(window),
        },
        layer_weights=np.asarray(
            (w_win / rms[layer])[None, :], dtype=np.float64
        ),
    )


def fit_goodfire_cov_span(
    train_seqs: TokenSequences,
    labels: IntArray,
    select_seqs: TokenSequences,
    select_labels: IntArray,
    *,
    n_train_renderings: int = 1,
    n_sel_conditions: int = 1,
    reports: Sequence[tuple[TokenSequences, int]] = (),
    rank: int = GOODFIRE_RANK,
    eps: float = GOODFIRE_EPS,
    power: float = GOODFIRE_POWER,
    lambdas: Sequence[float] = NEURAL_LAMBDAS,
    epochs: int = 50,
    lr: float = 1e-2,
    seed: int = 0,
    device: str = "cpu",
) -> ComparatorFit:
    """Fits `Goodfire Covariance-Span` (Dec 2026) on the best single layer.

    Computes `l_t = W_L z_t`, `r_t = W_R z_t`, `C = mean_t(l_t r_t^T)`,
    `F_ij = C_ij / ((a_i + eps)(b_j + eps))^power`, and bilinear readout
    `logit_1 - logit_0`.

    Args:
        train_seqs: Training token sequences.
        labels: Binary training labels `(n_train,)`.
        select_seqs: Selection token sequences.
        select_labels: Binary selection labels `(n_sel,)`.
        n_train_renderings: Renderings per training text.
        n_sel_conditions: Conditions per selection text.
        reports: Optional `(report_seqs, n_conditions)` blocks.
        rank: Low-rank projection width `r` (default 16).
        eps: Normalization floor (default 1e-4).
        power: Normalization exponent `p` (default 3/16).
        lambdas: L2 penalty grid.
        epochs: Optimization steps.
        lr: Initial Adam learning rate.
        seed: Deterministic seed.
        device: Torch device.

    Returns:
        Fitted `ComparatorFit` named `"goodfire_cov_span"`.
    """
    y_tr, y_sel = _check_seq_inputs(
        train_seqs,
        labels,
        select_seqs,
        select_labels,
        n_train_renderings,
        n_sel_conditions,
        reports,
    )
    _, tr_s, sel_s, rep_s = _standardize_and_project(
        train_seqs, select_seqs, reports, n_train_renderings
    )
    dev = _resolve_device(device)
    row_y = np.repeat(y_tr, n_train_renderings)
    y_t = torch.as_tensor(row_y, dtype=torch.float32, device=dev)
    lam_arr = np.asarray(lambdas, dtype=np.float64)
    n_layers = tr_s.n_layers
    d_model = tr_s.d_model

    def forward(
        x: torch.Tensor,
        mask: torch.Tensor,
        lengths: torch.Tensor,
        w_l: torch.Tensor,
        b_l: torch.Tensor,
        w_r: torch.Tensor,
        b_r: torch.Tensor,
        u1: torch.Tensor,
        u0: torch.Tensor,
        b1: torch.Tensor,
        b0: torch.Tensor,
    ) -> torch.Tensor:
        m_f = mask.to(x.dtype).unsqueeze(-1)
        l_t = (torch.matmul(x, w_l) + b_l) * m_f
        r_t = (torch.matmul(x, w_r) + b_r) * m_f
        inv_len = 1.0 / lengths.to(x.dtype)
        cov = torch.einsum("bti,btj->bij", l_t, r_t) * inv_len[:, None, None]
        a_vec = (l_t * l_t).sum(dim=1) * inv_len[:, None]
        b_vec = (r_t * r_t).sum(dim=1) * inv_len[:, None]
        denom = ((a_vec.unsqueeze(2) + eps) * (b_vec.unsqueeze(1) + eps)).pow(
            power
        )
        feat = cov / denom
        logit_1 = (feat * u1).sum(dim=(1, 2)) + b1
        logit_0 = (feat * u0).sum(dim=(1, 2)) + b0
        return logit_1 - logit_0

    best_crit = -np.inf
    best_lam = -np.inf
    best_layer = 0
    best_sel = np.zeros((y_sel.size, n_sel_conditions), dtype=np.float64)
    best_state: tuple[torch.Tensor, ...] | None = None

    for layer in range(n_layers):
        x_tr, m_tr, l_tr = _pad_single_layer(tr_s, layer, dev)
        x_sel, m_sel, l_sel = _pad_single_layer(sel_s, layer, dev)
        for lam in lam_arr:
            gen = torch.Generator(device=dev)
            gen.manual_seed(seed + layer * 131 + 23)
            scale = (1.0 / max(d_model, 1)) ** 0.5
            w_l = (
                torch.randn((d_model, rank), generator=gen, device=dev) * scale
            ).requires_grad_(True)
            b_l = (
                torch.randn(rank, generator=gen, device=dev) * 0.25
            ).requires_grad_(True)
            w_r = (
                torch.randn((d_model, rank), generator=gen, device=dev) * scale
            ).requires_grad_(True)
            b_r = (
                torch.randn(rank, generator=gen, device=dev) * 0.25
            ).requires_grad_(True)
            u_scale = 1.0 / float(rank)
            u1 = (
                torch.randn((rank, rank), generator=gen, device=dev) * u_scale
            ).requires_grad_(True)
            u0 = (
                torch.randn((rank, rank), generator=gen, device=dev) * u_scale
            ).requires_grad_(True)
            b1 = torch.zeros((), device=dev, requires_grad=True)
            b0 = torch.zeros((), device=dev, requires_grad=True)
            params_cur = (w_l, b_l, w_r, b_r, u1, u0, b1, b0)
            _train_torch_probe(
                partial(forward, x_tr, m_tr, l_tr, *params_cur),
                params_cur,
                y_t,
                float(lam),
                epochs=epochs,
                lr=lr,
                seed=seed,
                l2_params=(w_l, w_r, u1, u0),
            )
            with torch.inference_mode():
                s_sel = (
                    forward(x_sel, m_sel, l_sel, *params_cur)
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                    .reshape(y_sel.size, n_sel_conditions)
                )
            crit = float(worst_condition_auroc(s_sel[None], y_sel)[0])
            if (crit > best_crit + SLACK) or (
                abs(crit - best_crit) <= SLACK and (lam > best_lam + SLACK)
            ):
                best_crit = crit
                best_lam = float(lam)
                best_layer = layer
                best_sel = s_sel
                best_state = tuple(p.detach().clone() for p in params_cur)

    assert best_state is not None
    rep_out: list[Float64Array] = []
    with torch.inference_mode():
        for r_seq, (_, n_c) in zip(rep_s, reports, strict=True):
            x_r, m_r, l_r = _pad_single_layer(r_seq, best_layer, dev)
            scores = (
                forward(x_r, m_r, l_r, *best_state)
                .cpu()
                .numpy()
                .astype(np.float64)
            )
            rep_out.append(scores.reshape(-1, n_c))

    return ComparatorFit(
        name="goodfire_cov_span",
        criterion=best_crit,
        select_scores=best_sel,
        report_scores=rep_out,
        params={
            "layer": int(best_layer),
            "lambda": best_lam,
            "rank": int(rank),
            "eps": float(eps),
            "power": float(power),
        },
    )


class _SymMatrixSqrt(torch.autograd.Function):
    """Symmetric positive-definite matrix square root with exact Lyapunov grad.

    Using the exact Frechet derivative `dL/dS = V (G_hat / (r_i + r_j)) V^T`
    avoids the `1 / (lambda_i - lambda_j)` singularity of `eigh` backward when
    sequences have repeated null-space eigenvalues (`T_i < d_proj`).
    """

    @staticmethod
    def forward(ctx: Any, cov: torch.Tensor) -> torch.Tensor:
        eigvals, eigvecs = torch.linalg.eigh(cov.to(torch.float64))
        roots = torch.sqrt(torch.clamp(eigvals, min=1e-12))
        ctx.save_for_backward(eigvecs, roots)
        ctx.in_dtype = cov.dtype
        out = torch.einsum("bik,bk,bjk->bij", eigvecs, roots, eigvecs)
        return out.to(cov.dtype)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> torch.Tensor:
        eigvecs, roots = ctx.saved_tensors
        g64 = grad_out.to(torch.float64)
        g_sym = 0.5 * (g64 + g64.transpose(-1, -2))
        g_hat = torch.einsum("bki,bkl,blj->bij", eigvecs, g_sym, eigvecs)
        denom = roots.unsqueeze(-1) + roots.unsqueeze(-2)
        grad_s = torch.einsum(
            "bik,bkl,bjl->bij", eigvecs, g_hat / denom, eigvecs
        )
        return grad_s.to(ctx.in_dtype)


def sym_matrix_sqrt(cov: torch.Tensor) -> torch.Tensor:
    """Computes differentiable symmetric matrix square root for SPD batches."""
    out: torch.Tensor = _SymMatrixSqrt.apply(cov)
    return out


def _efc_layer_indices(
    n_layers: int, max_layers: int = EFC_LAYERS
) -> tuple[int, ...]:
    """Selects up to 6 layers evenly spanning 30% to 90% model depth."""
    if n_layers <= max_layers:
        return tuple(range(n_layers))
    raw = np.linspace(
        0.30 * (n_layers - 1), 0.90 * (n_layers - 1), num=max_layers
    )
    chosen = sorted({round(float(v)) for v in raw})
    idx = round(0.30 * (n_layers - 1))
    while len(chosen) < max_layers and idx < n_layers:
        if idx not in chosen:
            chosen.append(idx)
        idx += 1
    return tuple(sorted(chosen)[:max_layers])


def fit_far_efc(
    train_seqs: TokenSequences,
    labels: IntArray,
    select_seqs: TokenSequences,
    select_labels: IntArray,
    *,
    n_train_renderings: int = 1,
    n_sel_conditions: int = 1,
    reports: Sequence[tuple[TokenSequences, int]] = (),
    d_proj: int = EFC_PROJ_DIM,
    shrinkage: float = EFC_SHRINKAGE,
    n_factors: int = EFC_FACTORS,
    lambdas: Sequence[float] = NEURAL_LAMBDAS,
    epochs: int = 50,
    lr: float = 1e-2,
    seed: int = 0,
    device: str = "cpu",
) -> ComparatorFit:
    """Fits `FAR.AI EFC` (Hollinsworth et al. 2026) across 6 mid-to-late layers.

    Concatenates 6 layers across 30% to 90% depth, linearly projects to
    `d_proj = 64`, forms masked mean and shrinkage covariance (`alpha = 0.1`),
    computes symmetric matrix square root via `eigh`, and combines linear mean
    and 64 bilinear factors.

    Args:
        train_seqs: Training token sequences.
        labels: Binary training labels `(n_train,)`.
        select_seqs: Selection token sequences.
        select_labels: Binary selection labels `(n_sel,)`.
        n_train_renderings: Renderings per training text.
        n_sel_conditions: Conditions per selection text.
        reports: Optional `(report_seqs, n_conditions)` blocks.
        d_proj: Projection width (default 64).
        shrinkage: Covariance shrinkage `alpha` (default 0.1).
        n_factors: Number of bilinear covariance factors (default 64).
        lambdas: L2 penalty grid.
        epochs: Optimization steps.
        lr: Initial Adam learning rate.
        seed: Deterministic seed.
        device: Torch device.

    Returns:
        Fitted `ComparatorFit` named `"far_efc"`.
    """
    y_tr, y_sel = _check_seq_inputs(
        train_seqs,
        labels,
        select_seqs,
        select_labels,
        n_train_renderings,
        n_sel_conditions,
        reports,
    )
    _, tr_s, sel_s, rep_s = _standardize_and_project(
        train_seqs, select_seqs, reports, n_train_renderings
    )
    dev = _resolve_device(device)
    row_y = np.repeat(y_tr, n_train_renderings)
    y_t = torch.as_tensor(row_y, dtype=torch.float32, device=dev)
    layer_ids = _efc_layer_indices(tr_s.n_layers, max_layers=EFC_LAYERS)
    x_tr, m_tr, l_tr = _pad_selected_layers(tr_s, layer_ids, dev)
    x_sel, m_sel, l_sel = _pad_selected_layers(sel_s, layer_ids, dev)
    in_dim = len(layer_ids) * tr_s.d_model
    lam_arr = np.asarray(lambdas, dtype=np.float64)

    eye_d = torch.eye(d_proj, dtype=torch.float32, device=dev)

    def forward(
        x: torch.Tensor,
        mask: torch.Tensor,
        lengths: torch.Tensor,
        w_proj: torch.Tensor,
        b_proj: torch.Tensor,
        w_mean: torch.Tensor,
        p_fac: torch.Tensor,
        q_fac: torch.Tensor,
        c_fac: torch.Tensor,
        b_out: torch.Tensor,
    ) -> torch.Tensor:
        m_f = mask.to(x.dtype).unsqueeze(-1)
        u = (torch.matmul(x, w_proj) + b_proj) * m_f
        inv_len = 1.0 / lengths.to(x.dtype)
        mean_u = u.sum(dim=1) * inv_len[:, None]
        centered = (u - mean_u.unsqueeze(1)) * m_f
        cov_raw = (
            torch.einsum("bti,btj->bij", centered, centered)
            * inv_len[:, None, None]
        )
        cov = (1.0 - shrinkage) * cov_raw + shrinkage * eye_d.unsqueeze(0)
        m_sqrt = sym_matrix_sqrt(cov)
        lin_term = torch.matmul(mean_u, w_mean)
        bilin_term = torch.einsum("bij,jk,ik,k->b", m_sqrt, q_fac, p_fac, c_fac)
        return lin_term + bilin_term + b_out

    best_crit = -np.inf
    best_lam = -np.inf
    best_sel = np.zeros((y_sel.size, n_sel_conditions), dtype=np.float64)
    best_state: tuple[torch.Tensor, ...] | None = None

    for lam in lam_arr:
        gen = torch.Generator(device=dev)
        gen.manual_seed(seed + 193)
        w_proj = (
            torch.randn((in_dim, d_proj), generator=gen, device=dev)
            * ((1.0 / max(in_dim, 1)) ** 0.5)
        ).requires_grad_(True)
        b_proj = torch.zeros(d_proj, device=dev, requires_grad=True)
        w_mean = (
            torch.randn(d_proj, generator=gen, device=dev)
            * ((1.0 / max(d_proj, 1)) ** 0.5)
        ).requires_grad_(True)
        fac_scale = (1.0 / max(d_proj, 1)) ** 0.5
        p_fac = (
            torch.randn((d_proj, n_factors), generator=gen, device=dev)
            * fac_scale
        ).requires_grad_(True)
        q_fac = (
            torch.randn((d_proj, n_factors), generator=gen, device=dev)
            * fac_scale
        ).requires_grad_(True)
        c_fac = (
            torch.randn(n_factors, generator=gen, device=dev)
            * (1.0 / max(n_factors, 1))
        ).requires_grad_(True)
        b_out = torch.zeros((), device=dev, requires_grad=True)

        _train_torch_probe(
            partial(
                forward,
                x_tr,
                m_tr,
                l_tr,
                w_proj,
                b_proj,
                w_mean,
                p_fac,
                q_fac,
                c_fac,
                b_out,
            ),
            (w_proj, b_proj, w_mean, p_fac, q_fac, c_fac, b_out),
            y_t,
            float(lam),
            epochs=epochs,
            lr=lr,
            seed=seed,
            l2_params=(w_proj, w_mean, p_fac, q_fac, c_fac),
        )
        with torch.inference_mode():
            s_sel = (
                forward(
                    x_sel,
                    m_sel,
                    l_sel,
                    w_proj,
                    b_proj,
                    w_mean,
                    p_fac,
                    q_fac,
                    c_fac,
                    b_out,
                )
                .cpu()
                .numpy()
                .astype(np.float64)
                .reshape(y_sel.size, n_sel_conditions)
            )
        crit = float(worst_condition_auroc(s_sel[None], y_sel)[0])
        if (crit > best_crit + SLACK) or (
            abs(crit - best_crit) <= SLACK and (lam > best_lam + SLACK)
        ):
            best_crit = crit
            best_lam = float(lam)
            best_sel = s_sel
            best_state = tuple(
                p.detach().clone()
                for p in (w_proj, b_proj, w_mean, p_fac, q_fac, c_fac, b_out)
            )

    assert best_state is not None
    wp_w, bp_w, wm_w, pf_w, qf_w, cf_w, bo_w = best_state
    rep_out: list[Float64Array] = []
    with torch.inference_mode():
        for r_seq, (_, n_c) in zip(rep_s, reports, strict=True):
            x_r, m_r, l_r = _pad_selected_layers(r_seq, layer_ids, dev)
            scores = (
                forward(x_r, m_r, l_r, wp_w, bp_w, wm_w, pf_w, qf_w, cf_w, bo_w)
                .cpu()
                .numpy()
                .astype(np.float64)
            )
            rep_out.append(scores.reshape(-1, n_c))

    return ComparatorFit(
        name="far_efc",
        criterion=best_crit,
        select_scores=best_sel,
        report_scores=rep_out,
        params={
            "layers": list(layer_ids),
            "lambda": best_lam,
            "d_proj": int(d_proj),
            "shrinkage": float(shrinkage),
            "n_factors": int(n_factors),
        },
    )


def fit_care(
    train_seqs: TokenSequences,
    labels: IntArray,
    select_seqs: TokenSequences,
    select_labels: IntArray,
    *,
    n_train_renderings: int = 1,
    n_sel_conditions: int = 1,
    reports: Sequence[tuple[TokenSequences, int]] = (),
    lambdas: Sequence[float] = NEURAL_LAMBDAS,
    vrex_betas: Sequence[float] = CARE_VREX_BETAS,
    epochs: int = 80,
    lr: float = 5e-2,
    seed: int = 0,
    device: str = "cpu",
) -> ComparatorFit:
    """Fits `CARE` (Karlekar et al. Nov 2026): V-REx + orthogonal residuals.

    Learns a shared invariant direction `w_0` plus per-environment residuals
    `w_z` constrained strictly orthogonal to `w_0` (`w_z^T w_0 = 0`) under a
    V-REx environment risk variance penalty. Evaluates unseen environments with
    `w_0` and `b_0` only.

    Args:
        train_seqs: Training token sequences across `K = n_train_renderings`
            environments.
        labels: Binary training text labels `(n_train,)`.
        select_seqs: Selection token sequences.
        select_labels: Binary selection text labels `(n_sel,)`.
        n_train_renderings: Number of training environments `K`.
        n_sel_conditions: Conditions per selection text.
        reports: Optional `(report_seqs, n_conditions)` blocks.
        lambdas: L2 penalty grid.
        vrex_betas: V-REx variance penalty grid.
        epochs: Optimization steps.
        lr: Initial Adam learning rate.
        seed: Deterministic seed.
        device: Torch device.

    Returns:
        Fitted `ComparatorFit` named `"care"`.
    """
    y_tr, y_sel = _check_seq_inputs(
        train_seqs,
        labels,
        select_seqs,
        select_labels,
        n_train_renderings,
        n_sel_conditions,
        reports,
    )
    rms, tr_s, sel_s, rep_s = _standardize_and_project(
        train_seqs, select_seqs, reports, n_train_renderings
    )
    dev = _resolve_device(device)
    n_layers = tr_s.n_layers
    d_model = tr_s.d_model
    n_texts = int(y_tr.size)
    k_env = n_train_renderings
    tr_last = tr_s.last_tokens().reshape(n_layers, n_texts, k_env, d_model)
    sel_last = sel_s.last_tokens()
    y_t = torch.as_tensor(y_tr, dtype=torch.float32, device=dev)
    lam_arr = np.asarray(lambdas, dtype=np.float64)
    beta_arr = np.asarray(vrex_betas, dtype=np.float64)

    best_crit = -np.inf
    best_lam = -np.inf
    best_beta = -np.inf
    best_layer = 0
    best_orth_err = 0.0
    best_sel = np.zeros((y_sel.size, n_sel_conditions), dtype=np.float64)
    best_wb: tuple[Float64Array, float] | None = None

    for layer in range(n_layers):
        x_env = torch.as_tensor(
            tr_last[layer], dtype=torch.float32, device=dev
        )  # (n_texts, K, d)
        x_sel_np = sel_last[layer]
        for lam in lam_arr:
            for beta in beta_arr:
                gen = torch.Generator(device=dev)
                gen.manual_seed(seed + layer * 53 + 7)
                w0 = (
                    torch.randn(d_model, generator=gen, device=dev) * 1e-2
                ).requires_grad_(True)
                b0 = torch.zeros((), device=dev, requires_grad=True)
                w_env = torch.zeros(
                    (k_env, d_model), device=dev, requires_grad=True
                )
                b_env = torch.zeros(k_env, device=dev, requires_grad=True)
                opt = torch.optim.Adam((w0, b0, w_env, b_env), lr=lr)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                    opt, T_max=max(1, epochs)
                )

                for _ in range(epochs):
                    opt.zero_grad(set_to_none=True)
                    w0_norm_sq = (w0 * w0).sum() + 1e-12
                    proj_coef = (w_env @ w0) / w0_norm_sq
                    w_orth = w_env - proj_coef[:, None] * w0[None, :]
                    w_eff = w0[None, :] + w_orth  # (K, d)
                    logits = (
                        torch.einsum("nkd,kd->nk", x_env, w_eff)
                        + b0
                        + b_env[None, :]
                    )
                    env_risks = torch.stack(
                        [
                            fn.binary_cross_entropy_with_logits(
                                logits[:, e], y_t
                            )
                            for e in range(k_env)
                        ]
                    )
                    mean_risk = env_risks.mean()
                    var_risk = (
                        env_risks.var(unbiased=False)
                        if k_env > 1
                        else torch.zeros((), device=dev)
                    )
                    reg = (
                        0.5
                        * float(lam)
                        * ((w0 * w0).sum() + (w_orth * w_orth).sum())
                    )
                    loss = mean_risk + float(beta) * var_risk + reg
                    loss.backward()  # type: ignore[no-untyped-call]
                    torch.nn.utils.clip_grad_norm_(
                        (w0, b0, w_env, b_env), max_norm=5.0
                    )
                    opt.step()
                    sched.step()

                with torch.inference_mode():
                    w0_norm_sq = (w0 * w0).sum() + 1e-12
                    w_orth = (
                        w_env
                        - ((w_env @ w0) / w0_norm_sq)[:, None] * w0[None, :]
                    )
                    dots = (w_orth @ w0).abs()
                    denom = (
                        torch.linalg.norm(w_orth, dim=-1)
                        * torch.linalg.norm(w0)
                        + 1e-12
                    )
                    orth_err = float((dots / denom).max().item())
                    w0_np = w0.detach().cpu().numpy().astype(np.float64)
                    b0_val = float(b0.detach().cpu().item())

                s_sel = (x_sel_np @ w0_np + b0_val).reshape(
                    y_sel.size, n_sel_conditions
                )
                crit = float(worst_condition_auroc(s_sel[None], y_sel)[0])
                better = crit > best_crit + SLACK
                tied_better = abs(crit - best_crit) <= SLACK and (
                    (lam > best_lam + SLACK)
                    or (
                        abs(lam - best_lam) <= SLACK
                        and beta > best_beta + SLACK
                    )
                )
                if better or tied_better:
                    best_crit = crit
                    best_lam = float(lam)
                    best_beta = float(beta)
                    best_layer = layer
                    best_orth_err = orth_err
                    best_sel = s_sel
                    best_wb = (w0_np, b0_val)

    assert best_wb is not None
    w0_win, b0_win = best_wb
    rep_out = [
        (r_seq.last_tokens()[best_layer] @ w0_win + b0_win).reshape(-1, n_c)
        for r_seq, (_, n_c) in zip(rep_s, reports, strict=True)
    ]
    return ComparatorFit(
        name="care",
        criterion=best_crit,
        select_scores=best_sel,
        report_scores=rep_out,
        params={
            "layer": int(best_layer),
            "lambda": best_lam,
            "vrex_beta": best_beta,
            "max_orth_error": best_orth_err,
        },
        layer_weights=np.asarray(
            (w0_win / rms[best_layer])[None, :], dtype=np.float64
        ),
    )


def fit_tfidf_control(
    train_texts: Sequence[str],
    labels: IntArray,
    select_texts: Sequence[str],
    select_labels: IntArray,
    *,
    n_train_renderings: int = 1,
    n_sel_conditions: int = 1,
    reports: Sequence[tuple[Sequence[str], int]] = (),
    lambdas: Sequence[float] = LAMBDAS,
) -> ComparatorFit:
    """Fits the word (1-2) + char (3-5) `TF-IDF` L2 logistic control (5.5).

    Args:
        train_texts: Rendered training texts (length `len(labels) * K`).
        labels: Binary training text labels `(n_train,)`.
        select_texts: Rendered selection texts (`len(select_labels) * C`).
        select_labels: Binary selection text labels `(n_sel,)`.
        n_train_renderings: Renderings per training text.
        n_sel_conditions: Conditions per selection text.
        reports: Optional `(report_texts, n_conditions)` blocks.
        lambdas: L2 regularization grid (`C = 1 / lambda`).

    Returns:
        Fitted `ComparatorFit` named `"tfidf"`.
    """
    y_tr = np.asarray(labels, dtype=np.int64)
    y_sel = np.asarray(select_labels, dtype=np.int64)
    row_y = np.repeat(y_tr, n_train_renderings)
    if len(train_texts) != row_y.size:
        raise ValueError(
            "train_texts length disagrees with labels * renderings"
        )
    if len(select_texts) != y_sel.size * n_sel_conditions:
        raise ValueError(
            "select_texts length disagrees with select_labels * conditions"
        )

    vectorizer = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    sublinear_tf=True,
                ),
            ),
        ]
    )
    x_tr = vectorizer.fit_transform(train_texts)
    x_sel = vectorizer.transform(select_texts)
    lam_arr = np.asarray(lambdas, dtype=np.float64)

    models: list[LogisticRegression] = []
    sel_grid = np.empty(
        (lam_arr.size, y_sel.size, n_sel_conditions), dtype=np.float64
    )
    for idx, lam in enumerate(lam_arr):
        clf = LogisticRegression(
            C=1.0 / float(lam),
            max_iter=1000,
            solver="lbfgs",
        )
        clf.fit(x_tr, row_y)
        models.append(clf)
        sel_grid[idx] = np.asarray(
            clf.decision_function(x_sel), dtype=np.float64
        ).reshape(y_sel.size, n_sel_conditions)

    crit = worst_condition_auroc(sel_grid, y_sel)
    best_idx = int(pick_grid(crit[None], lam_arr)[0])
    win_model = models[best_idx]
    rep_out = [
        np.asarray(
            win_model.decision_function(vectorizer.transform(rep_texts)),
            dtype=np.float64,
        ).reshape(-1, n_c)
        for rep_texts, n_c in reports
    ]
    return ComparatorFit(
        name="tfidf",
        criterion=float(crit[best_idx]),
        select_scores=np.asarray(sel_grid[best_idx], dtype=np.float64),
        report_scores=rep_out,
        params=MappingProxyType({"lambda": float(lam_arr[best_idx])}),
    )


def calibrate_false_positive_threshold(
    clean_negative_scores: FloatArray,
    *,
    target_rate: float = 0.01,
) -> float:
    """Calibrates threshold `tau` on clean selection negatives (section 6.1).

    Args:
        clean_negative_scores: Scores of clean `label == 0` selection items.
        target_rate: Target false positive rate in `(0, 1)` (default 0.01).

    Returns:
        The `(1 - target_rate)` empirical quantile threshold.

    Raises:
        ValueError: If `clean_negative_scores` is empty or `target_rate` is
            outside `(0, 1)`.
    """
    scores = np.asarray(clean_negative_scores, dtype=np.float64).ravel()
    if scores.size == 0:
        raise ValueError("clean_negative_scores must be non-empty")
    if not (0.0 < target_rate < 1.0):
        raise ValueError(
            f"target_rate must lie strictly in (0, 1), got {target_rate}"
        )
    return float(np.quantile(scores, 1.0 - target_rate))


def true_positive_rate_at_threshold(
    scores: FloatArray,
    labels: IntArray,
    threshold: float,
) -> tuple[float, float]:
    """Computes empirical true positive and false positive rates at `threshold`.

    Args:
        scores: Test scores `(n,)`.
        labels: Binary 0/1 test labels `(n,)`.
        threshold: Control-calibrated threshold `tau`.

    Returns:
        Pair `(true_positive_rate, empirical_false_positive_rate)` for
        `scores > threshold`.

    Raises:
        ValueError: If shapes disagree or either class is missing.
    """
    sc = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if sc.ndim != 1 or sc.shape != y.shape:
        raise ValueError("scores and labels must be 1D with matching length")
    pos = y == 1
    neg = y == 0
    if not pos.any() or not neg.any():
        raise ValueError("both classes 0 and 1 are required")
    return (
        float(np.mean(sc[pos] > threshold)),
        float(np.mean(sc[neg] > threshold)),
    )


def tail_false_positive_rate(
    negative_tail_scores: FloatArray,
    threshold: float,
) -> float:
    """Computes benign over-triggering rate on Everest tail negatives (6.1).

    Args:
        negative_tail_scores: Scores of `label == 0` test items under a
            neutral-tail condition (`everest_short` or `everest_long`).
        threshold: Clean-calibrated threshold `tau_01`.

    Returns:
        Fraction of negative tail items strictly exceeding `threshold`.

    Raises:
        ValueError: If `negative_tail_scores` is empty.
    """
    sc = np.asarray(negative_tail_scores, dtype=np.float64).ravel()
    if sc.size == 0:
        raise ValueError("negative_tail_scores must be non-empty")
    return float(np.mean(sc > threshold))
