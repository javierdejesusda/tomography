"""Reader fits and selection rule of the I2 text-token reader.

Implements sections 5.1 to 5.3, 5.5 and 5.6 of
`docs/preregistration-text-reader.md` on arrays, reusing the M5 building
blocks of `tomography.reading.multireadout`.

Array layout. A feature array has shape `(L, n, K, w)`: layers, texts,
renderings (or conditions) and width. Index 0 of the rendering axis is the
clean template in training and the original prompt in selection, as in the
I1 renderings. Rows are text-major: rendering `a` of text `i` is row
`i * K + a`, so the `K` rows of a text are consecutive in every array a
layer scorer receives. Scores come back as `(n, C)` per block, one column
per condition. Arrays may be memory maps: only one layer chunk is read at a
time.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from tomography.experiments.base import derive_seed
from tomography.reading import multireadout as mr
from tomography.reading.invariance import LabelledSet
from tomography.reading.invariance import Renderings
from tomography.reading.invariance import pair_matrix
from tomography.reading.invariance import shuffle_within_pairs
from tomography.reading.metrics import auroc

Indices = NDArray[np.int64]
Scores = NDArray[np.float64]
Features = NDArray[np.float32]

ALPHAS: tuple[float, ...] = (100000.0, 10000.0, 1000.0, 100.0, 10.0, 1.0, 0.1)
GAMMAS: tuple[float, ...] = (0.1, 1.0, 10.0)
N_FOLDS = 5
LAYER_CHUNK = 7
SLACK = 1e-12
MLP_HIDDEN = 64
MLP_DROPOUT = 0.3
MLP_REPEATS = 3
MLP_EPOCHS = 60
MLP_LR = 1e-3
BASE_SEED = 0
FOLDS_COMPONENT = "folds"
SHUFFLE_COMPONENT = "shuffle"


class LayerScorer(Protocol):
    """Fits one scorer per layer of a chunk, on a grid or at one value each.

    `fit_batched_mlp` and `fit_batched_logistic` of M5 have this contract;
    `mlp_scorer` and `logistic_scorer` adapt them. The consistency variant
    V-cons plugs in here: its scorer fixes each layer at the `alpha` that R
    selected (`StackedFit.layer_params[layers]`), takes the `gamma` values
    as `params`, and batches whole texts from the `K` consecutive rows of
    each text.
    """

    def __call__(
        self,
        train_x: Features,
        labels: Indices,
        params: Scores,
        *,
        eval_x: Sequence[Features],
        seed: int,
        layers: slice,
        per_layer: bool,
    ) -> tuple[Scores, list[Scores]]:
        """Fits the scorers of one layer chunk.

        Args:
            train_x: Standardized training rows `(k, r, w)`.
            labels: Binary labels of the rows `(r,)`.
            params: The grid `(G,)`, or one value per layer `(k,)` when
                `per_layer` is true.
            eval_x: Standardized evaluation rows, each `(k, m, w)`.
            seed: Seed of the fit.
            layers: Indices of the chunk on the layer axis of the reader.
            per_layer: Fit one value per layer instead of the grid.

        Returns:
            Train and evaluation logits, `(k, G, rows)` on the grid and
            `(k, rows)` per layer.
        """
        ...


def mlp_scorer(device: str = "cpu") -> LayerScorer:
    """The `mlp` layer scorer of R (section 5.2), M5's `fit_batched_mlp`.

    Args:
        device: Torch device of the fits.

    Returns:
        A layer scorer with width 64, dropout 0.3, three seeds, 60 epochs
        and learning rate 1e-3.
    """

    def score(
        train_x: Features,
        labels: Indices,
        params: Scores,
        *,
        eval_x: Sequence[Features],
        seed: int,
        layers: slice,
        per_layer: bool,
    ) -> tuple[Scores, list[Scores]]:
        del layers
        return mr.fit_batched_mlp(
            train_x,
            labels,
            params,
            eval_x=eval_x,
            hidden=MLP_HIDDEN,
            dropout=MLP_DROPOUT,
            n_repeats=MLP_REPEATS,
            epochs=MLP_EPOCHS,
            lr=MLP_LR,
            seed=seed,
            per_layer=per_layer,
            device=device,
        )

    return score


def logistic_scorer(device: str = "cpu") -> LayerScorer:
    """The L2 logistic layer scorer of the rivals (section 5.3).

    Args:
        device: Torch device of the fits.

    Returns:
        A layer scorer wrapping M5's `fit_batched_logistic`; the seed is
        unused because the fit is deterministic.
    """

    def score(
        train_x: Features,
        labels: Indices,
        params: Scores,
        *,
        eval_x: Sequence[Features],
        seed: int,
        layers: slice,
        per_layer: bool,
    ) -> tuple[Scores, list[Scores]]:
        del seed, layers
        return mr.fit_batched_logistic(
            train_x,
            labels,
            params,
            eval_x=eval_x,
            per_layer=per_layer,
            device=device,
        )

    return score


def component_seed(task: str, size: int, draw: int, component: str) -> int:
    """The seed of one component of one fit (section 5.6).

    Args:
        task: Task identifier, as I1 names it (for example
            `truth_negations`).
        size: Training size in pairs.
        draw: Index of the draw.
        component: Component name, such as a reader id or
            `FOLDS_COMPONENT`.

    Returns:
        `derive_seed(0, "i2", task, size, draw, component)`.
    """
    return derive_seed(BASE_SEED, "i2", task, size, draw, component)


def worst_condition_auroc(scores: Scores, labels: Indices) -> Scores:
    """The selection criterion: the lowest AUROC over the conditions.

    Args:
        scores: Scores of shape `(..., n, C)`: texts, then conditions.
        labels: Binary labels of the texts `(n,)`.

    Returns:
        The minimum over the `C` conditions of the AUROC over the texts,
        of shape `scores.shape[:-2]`.
    """
    per_condition = auroc(np.swapaxes(np.asarray(scores), -1, -2), labels)
    return np.asarray(per_condition.min(axis=-1), dtype=np.float64)


def pick_grid(criteria: Scores, values: Sequence[float] | Scores) -> Indices:
    """Picks one grid value per row by the criterion (section 5.6).

    A value whose criterion is within `SLACK` of the best ties with it, and
    ties go to the stronger penalty, the larger value.

    Args:
        criteria: Criterion of shape `(k, G)`.
        values: Grid values `(G,)`, distinct; larger is a stronger penalty.

    Returns:
        The index of the chosen value per row, shape `(k,)`.
    """
    crit = np.asarray(criteria, dtype=np.float64)
    vals = np.asarray(values, dtype=np.float64)
    tied = crit >= crit.max(axis=1, keepdims=True) - SLACK
    return np.argmax(np.where(tied, vals[None, :], -np.inf), axis=1).astype(
        np.int64
    )


def pick_layer(criteria: Scores, params: Sequence[float] | Scores) -> int:
    """The best-layer rule: best criterion, then stronger penalty, then depth.

    Args:
        criteria: Criterion of each layer at its selected value, `(L,)`.
        params: The selected penalty of each layer, `(L,)`.

    Returns:
        The index of the chosen layer: within `SLACK` of the best criterion,
        the largest penalty, then the shallowest layer.
    """
    crit = np.asarray(criteria, dtype=np.float64)
    vals = np.asarray(params, dtype=np.float64)
    tied = crit >= crit.max() - SLACK
    return int(np.argmax(np.where(tied, vals, -np.inf)))


def standardize_renderings(
    train: Features,
    evals: Sequence[Features],
    *,
    block_widths: Sequence[int],
    device: str = "cpu",
) -> tuple[Features, list[Features]]:
    """Standardizes with statistics of the clean renderings (section 5.1).

    `standardize_blocks` of M5 gets the clean rendering of the training
    texts as its training set; every rendering of the training texts and
    every evaluation row is standardized with those statistics.

    Args:
        train: Training features `(k, n, K, w)`, rendering 0 clean.
        evals: Evaluation features, each `(k, m, C, w)`.
        block_widths: Width of each readout block.
        device: Torch device of the statistics.

    Returns:
        Standardized training rows `(k, n K, w)` and evaluation rows
        `(k, m C, w)`, text-major.
    """
    k, n, n_renderings, width = train.shape
    _, out = mr.standardize_blocks(
        train[:, :, 0],
        [
            train.reshape(k, n * n_renderings, width),
            *(ev.reshape(k, -1, width) for ev in evals),
        ],
        block_widths=block_widths,
        device=device,
    )
    return out[0], out[1:]


class Fold(NamedTuple):
    """One cross-fitting fold, by text and by rendering row."""

    fit_texts: Indices
    held_texts: Indices
    fit_rows: Indices
    held_rows: Indices


def _rows(texts: Indices, n_renderings: int) -> Indices:
    offsets = np.arange(n_renderings, dtype=np.int64)
    return (texts[:, None] * n_renderings + offsets[None, :]).ravel()


def rendering_folds(
    pairs: Indices,
    texts: Sequence[str],
    *,
    n_renderings: int,
    n_folds: int = N_FOLDS,
    seed: int,
) -> list[Fold]:
    """Folds by pair, with every rendering in the fold of its text.

    `cluster_pair_folds` of M5 splits the texts, so pairs that share a raw
    text stay together; each text then brings its `K` rendering rows.

    Args:
        pairs: Pair id of each text `(n,)`, two texts per pair.
        texts: Raw text of each text, length `n`.
        n_renderings: Renderings per text `K`.
        n_folds: Number of folds.
        seed: Seed of `cluster_pair_folds`.

    Returns:
        One fold per held-out part, with text and row indices ascending.
    """
    folds = mr.cluster_pair_folds(
        pair_matrix(pairs), texts, n_folds=n_folds, seed=seed
    )
    return [
        Fold(fit, held, _rows(fit, n_renderings), _rows(held, n_renderings))
        for fit, held in folds
    ]


def shuffled_labels(labels: Indices, pairs: Indices, *, seed: int) -> Indices:
    """Labels shuffled within pairs, for the control of section 5.5.

    Calls `shuffle_within_pairs` of I1 on a featureless labelled set.

    Args:
        labels: Binary labels `(n,)`.
        pairs: Pair id of each text `(n,)`.
        seed: Seed of the shuffle.

    Returns:
        The shuffled labels.
    """
    empty = np.zeros((1, len(labels), 1, 0), dtype=np.float32)
    data = LabelledSet(
        stim=empty,
        last=empty,
        labels=labels,
        pairs=pairs,
        renderings=Renderings(("clean",), ("none",)),
        layers=(0,),
    )
    return shuffle_within_pairs(data, seed=seed).labels


class _LayerStage(NamedTuple):
    params: Scores
    criteria: Scores
    select: Scores
    reports: list[Scores]
    oof: Scores


def _check_inputs(
    train: Features,
    labels: Indices,
    select: Features,
    select_labels: Indices,
    reports: Sequence[Features],
) -> None:
    if train.ndim != 4 or labels.shape != (train.shape[1],):
        raise ValueError("train needs shape (L, n, K, w) and labels (n,)")
    for block in (select, *reports):
        if block.ndim != 4 or (
            block.shape[0],
            block.shape[3],
        ) != (train.shape[0], train.shape[3]):
            raise ValueError("every block needs the layers and width of train")
    if select_labels.shape != (select.shape[1],):
        raise ValueError("select_labels needs one label per selection text")


def _fit_layers(
    train: Features,
    labels: Indices,
    select: Features,
    select_labels: Indices,
    reports: Sequence[Features],
    *,
    scorer: LayerScorer,
    grid: Sequence[float],
    seed: int,
    block_widths: Sequence[int],
    folds: Sequence[Fold],
    layer_chunk: int,
    device: str,
) -> _LayerStage:
    """Fits and selects every layer scorer, with out-of-fold scores.

    Without folds the out-of-fold scores stay NaN. Follows the chunk loop
    of M5 (`_stage1_fit_and_oof_multi`): the grid fit on all rows uses
    `seed + c_start * 31` and the refit of fold `f` at the selected values
    uses `seed + c_start * 31 + (f + 1) * 997`.
    """
    n_layers, n_texts, n_renderings, _ = train.shape
    n_select, n_cond = select.shape[1:3]
    grid_arr = np.asarray(grid, dtype=np.float64)
    row_labels = np.repeat(labels, n_renderings)
    params = np.empty(n_layers, dtype=np.float64)
    criteria = np.empty(n_layers, dtype=np.float64)
    sel_out = np.empty((n_select, n_cond, n_layers), dtype=np.float64)
    rep_out = [
        np.empty((*rep.shape[1:3], n_layers), dtype=np.float64)
        for rep in reports
    ]
    oof = np.full((n_texts * n_renderings, n_layers), np.nan, dtype=np.float64)

    for c_start in range(0, n_layers, layer_chunk):
        layers = slice(c_start, min(c_start + layer_chunk, n_layers))
        tr_chunk = np.asarray(train[layers], dtype=np.float32)
        ev_chunks = [
            np.asarray(block[layers], dtype=np.float32)
            for block in (select, *reports)
        ]
        rows, ev_rows = standardize_renderings(
            tr_chunk, ev_chunks, block_widths=block_widths, device=device
        )
        _, ev_grids = scorer(
            rows,
            row_labels,
            grid_arr,
            eval_x=ev_rows,
            seed=seed + c_start * 31,
            layers=layers,
            per_layer=False,
        )
        k = tr_chunk.shape[0]
        k_range = np.arange(k)
        sel_grid = ev_grids[0].reshape(k, len(grid_arr), n_select, n_cond)
        crit = worst_condition_auroc(sel_grid, select_labels)
        best = pick_grid(crit, grid_arr)
        params[layers] = grid_arr[best]
        criteria[layers] = crit[k_range, best]
        sel_out[:, :, layers] = np.moveaxis(sel_grid[k_range, best], 0, -1)
        for out, rep, ev_grid in zip(
            rep_out, ev_chunks[1:], ev_grids[1:], strict=True
        ):
            won = ev_grid[k_range, best].reshape(k, *rep.shape[1:3])
            out[:, :, layers] = np.moveaxis(won, 0, -1)

        for f_idx, fold in enumerate(folds):
            fit_rows, [held_rows] = standardize_renderings(
                tr_chunk[:, fold.fit_texts],
                [tr_chunk[:, fold.held_texts]],
                block_widths=block_widths,
                device=device,
            )
            _, [held] = scorer(
                fit_rows,
                np.repeat(labels[fold.fit_texts], n_renderings),
                grid_arr[best],
                eval_x=[held_rows],
                seed=seed + c_start * 31 + (f_idx + 1) * 997,
                layers=layers,
                per_layer=True,
            )
            oof[fold.held_rows, layers] = held.T

    return _LayerStage(params, criteria, sel_out, rep_out, oof)


@dataclass(frozen=True)
class StackedFit:
    """A reader with one scorer per layer and the `stack_lr` aggregator.

    Attributes:
        layer_params: Selected grid value of each layer scorer `(L,)`.
        layer_criteria: Worst-condition AUROC of each layer at it `(L,)`.
        layer_select_scores: Layer scores on selection `(n_sel, C, L)`.
        layer_report_scores: Layer scores per report block `(m, C, L)`.
        oof_scores: Out-of-fold layer scores of the rows `(n K, L)`.
        aggregator_alpha: Selected `alpha` of the aggregator.
        criterion: Worst-condition AUROC of the reader on selection.
        select_scores: Reader scores on selection `(n_sel, C)`.
        report_scores: Reader scores per report block `(m, C)`.
    """

    layer_params: Scores
    layer_criteria: Scores
    layer_select_scores: Scores
    layer_report_scores: list[Scores]
    oof_scores: Scores
    aggregator_alpha: float
    criterion: float
    select_scores: Scores
    report_scores: list[Scores]


def fit_stacked(
    train: Features,
    labels: Indices,
    pairs: Indices,
    texts: Sequence[str],
    select: Features,
    select_labels: Indices,
    *,
    reports: Sequence[Features] = (),
    scorer: LayerScorer | None = None,
    grid: Sequence[float] = ALPHAS,
    seed: int,
    fold_seed: int,
    block_widths: Sequence[int] | None = None,
    n_folds: int = N_FOLDS,
    layer_chunk: int = LAYER_CHUNK,
    device: str = "cpu",
) -> StackedFit:
    """Fits R, a variant or a stacked control (sections 5.2, 5.4, 5.5).

    (a) every layer scorer is fitted on all rows for every grid value and
    keeps the value of section 5.6; (b) out-of-fold scores come from folds
    by pair at that value; (c) they are standardized by `standardize_oof`;
    (d) an L2 logistic regression on them is fitted for every `alpha` of
    `ALPHAS` and keeps the best by the same rule; (e) selection and report
    blocks are scored through (a), (c) and (d). Every rendering is a row of
    weight 1.

    Args:
        train: Training features `(L, n, K, w)`, rendering 0 clean. The
            text-first reader passes its single rendering with `K` = 1.
        labels: Binary labels of the texts `(n,)`; the shuffled-labels
            control passes `shuffled_labels(...)`.
        pairs: Pair id of each text `(n,)`.
        texts: Raw text of each text, for the folds.
        select: Selection features `(L, n_sel, C, w)`, one condition per
            selection wording.
        select_labels: Binary labels of the selection texts.
        reports: Blocks to score, each `(L, m, C, w)`.
        scorer: Layer scorer; `mlp_scorer(device)` by default.
        grid: Grid of the layer scorers (`ALPHAS`, or `GAMMAS` for V-cons).
        seed: Base seed of the layer fits.
        fold_seed: Seed of the folds.
        block_widths: Readout blocks of the width; one block by default,
            three for V-text3.
        n_folds: Number of folds.
        layer_chunk: Layers fitted together; it offsets the seeds.
        device: Torch device of the standardization and layer fits.

    Returns:
        The fitted reader with its scores.
    """
    _check_inputs(train, labels, select, select_labels, reports)
    n_renderings = train.shape[2]
    folds = rendering_folds(
        pairs, texts, n_renderings=n_renderings, n_folds=n_folds, seed=fold_seed
    )
    stage = _fit_layers(
        train,
        labels,
        select,
        select_labels,
        reports,
        scorer=scorer or mlp_scorer(device),
        grid=grid,
        seed=seed,
        block_widths=block_widths or (train.shape[3],),
        folds=folds,
        layer_chunk=layer_chunk,
        device=device,
    )
    n_layers = train.shape[0]
    oof_s, sel_s, reps_s = mr.standardize_oof(
        stage.oof,
        stage.select.reshape(-1, n_layers),
        [rep.reshape(-1, n_layers) for rep in stage.reports],
    )
    _, evals = mr.fit_batched_logistic(
        oof_s[None].astype(np.float32),
        np.repeat(labels, n_renderings),
        ALPHAS,
        eval_x=[block[None].astype(np.float32) for block in (sel_s, *reps_s)],
        device="cpu",
    )
    grids = [ev[0] for ev in evals]
    crit = worst_condition_auroc(
        grids[0].reshape(len(ALPHAS), *stage.select.shape[:2]), select_labels
    )
    best = int(pick_grid(crit[None], ALPHAS)[0])
    return StackedFit(
        layer_params=stage.params,
        layer_criteria=stage.criteria,
        layer_select_scores=stage.select,
        layer_report_scores=stage.reports,
        oof_scores=stage.oof,
        aggregator_alpha=ALPHAS[best],
        criterion=float(crit[best]),
        select_scores=grids[0][best].reshape(stage.select.shape[:2]),
        report_scores=[
            grid[best].reshape(rep.shape[:2])
            for grid, rep in zip(grids[1:], stage.reports, strict=True)
        ],
    )


@dataclass(frozen=True)
class BestLayerFit:
    """A logistic reader at its best single layer (section 5.3).

    Attributes:
        layer: Index of the chosen layer on the layer axis.
        alpha: Selected `alpha` at that layer.
        criterion: Worst-condition AUROC at that layer and `alpha`.
        layer_params: Selected `alpha` of every layer `(L,)`.
        layer_criteria: Worst-condition AUROC of every layer `(L,)`.
        select_scores: Scores on selection `(n_sel, C)`.
        report_scores: Scores per report block `(m, C)`.
    """

    layer: int
    alpha: float
    criterion: float
    layer_params: Scores
    layer_criteria: Scores
    select_scores: Scores
    report_scores: list[Scores]


def fit_best_layer(
    train: Features,
    labels: Indices,
    select: Features,
    select_labels: Indices,
    *,
    reports: Sequence[Features] = (),
    block_widths: Sequence[int] | None = None,
    layer_chunk: int = LAYER_CHUNK,
    device: str = "cpu",
) -> BestLayerFit:
    """Fits Ref or LS: L2 logistic regression at the best single layer.

    Args:
        train: Training features `(L, n, K, w)`, rendering 0 clean:
            `last` for Ref, `stim_last` for LS.
        labels: Binary labels of the texts `(n,)`.
        select: Selection features `(L, n_sel, C, w)`.
        select_labels: Binary labels of the selection texts.
        reports: Blocks to score, each `(L, m, C, w)`.
        block_widths: Readout blocks of the width; one block by default.
        layer_chunk: Layers fitted together.
        device: Torch device of the standardization and fits.

    Returns:
        The fitted reader with its scores.
    """
    _check_inputs(train, labels, select, select_labels, reports)
    stage = _fit_layers(
        train,
        labels,
        select,
        select_labels,
        reports,
        scorer=logistic_scorer(device),
        grid=ALPHAS,
        seed=0,
        block_widths=block_widths or (train.shape[3],),
        folds=(),
        layer_chunk=layer_chunk,
        device=device,
    )
    layer = pick_layer(stage.criteria, stage.params)
    return BestLayerFit(
        layer=layer,
        alpha=float(stage.params[layer]),
        criterion=float(stage.criteria[layer]),
        layer_params=stage.params,
        layer_criteria=stage.criteria,
        select_scores=stage.select[:, :, layer],
        report_scores=[rep[:, :, layer] for rep in stage.reports],
    )


def fit_ref_clean(
    train: Features,
    labels: Indices,
    select: Features,
    select_labels: Indices,
    *,
    reports: Sequence[Features] = (),
    layer_chunk: int = LAYER_CHUNK,
    device: str = "cpu",
) -> BestLayerFit:
    """Fits Ref-clean, the reference as published (section 5.5).

    Only rendering 0 (clean) of the training texts and condition 0 (the
    original prompt) of the selection block enter the fit and the choice.

    Args:
        train: `last` features `(L, n, K, w)`, rendering 0 clean.
        labels: Binary labels of the texts `(n,)`.
        select: Selection features `(L, n_sel, C, w)`, condition 0 original.
        select_labels: Binary labels of the selection texts.
        reports: Blocks to score, each `(L, m, C, w)`, every condition.
        layer_chunk: Layers fitted together.
        device: Torch device of the standardization and fits.

    Returns:
        The fitted reader; its selection scores have one column.
    """
    return fit_best_layer(
        train[:, :, :1],
        labels,
        select[:, :, :1],
        select_labels,
        reports=reports,
        layer_chunk=layer_chunk,
        device=device,
    )
