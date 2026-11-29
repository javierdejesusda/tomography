"""Multi-readout activation extraction, cluster folds, and batched scorers."""

from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
import contextlib
from pathlib import Path
from types import MappingProxyType
from typing import Any
from typing import Literal
from typing import cast

import numpy as np
from numpy.typing import NDArray
import torch
import torch.nn.functional as fn

from tomography.activations import Span
from tomography.activations import _overlapping_tokens
from tomography.hooks import capture_residuals
from tomography.model import BosMode
from tomography.model import LoadedModel
from tomography.reading.metrics import FloatArray

AtomicReadout = Literal["last", "penult", "stim_last", "mean", "max", "min"]
Indices = NDArray[np.int64]
Scores = NDArray[np.float64]

ATOMIC_READOUTS: tuple[AtomicReadout, ...] = (
    "last",
    "penult",
    "stim_last",
    "mean",
    "max",
    "min",
)
ATOMIC_INDEX: Mapping[AtomicReadout, int] = MappingProxyType(
    {name: idx for idx, name in enumerate(ATOMIC_READOUTS)}
)
SINGLE_BUNDLES: tuple[str, ...] = ATOMIC_READOUTS
MULTI_BUNDLES: tuple[str, ...] = (
    "base3",
    "plus_penult",
    "plus_min",
    "plus_stim",
    "all5",
    "all6",
)
READOUT_BUNDLES: Mapping[str, tuple[AtomicReadout, ...]] = MappingProxyType(
    {
        "last": ("last",),
        "penult": ("penult",),
        "stim_last": ("stim_last",),
        "mean": ("mean",),
        "max": ("max",),
        "min": ("min",),
        "base3": ("last", "max", "mean"),
        "plus_penult": ("last", "max", "mean", "penult"),
        "plus_min": ("last", "max", "mean", "min"),
        "plus_stim": ("last", "max", "mean", "stim_last"),
        "all5": ("last", "max", "mean", "min", "penult"),
        "all6": ("last", "max", "mean", "min", "penult", "stim_last"),
    }
)


def extract_readouts_memmap(
    loaded: LoadedModel,
    texts: Sequence[str],
    spans: Sequence[Span | None],
    layers: Sequence[int],
    out_path: Path,
    *,
    bos: BosMode | None = None,
    batch_size: int = 8,
) -> np.memmap[tuple[int, int, int, int], np.dtype[np.float32]]:
    """Extracts all six atomic readouts in one forward pass into a memmap.

    Reduces `last`, `penult`, `stim_last`, `mean`, `max` and `min` on device
    per batch inside `torch.inference_mode()` and writes a layer-major float32
    memmap of shape `(len(layers), 6, len(texts), d_model)`.

    Args:
        loaded: The wrapped model (loaded in float32).
        texts: Prompt strings to run.
        spans: Half-open character ranges of the stimulus inside each prompt.
        layers: 1-based layer indices to capture.
        out_path: File path for the output memmap.
        bos: BOS policy forwarded to `LoadedModel.encode`.
        batch_size: Prompts per forward pass.

    Returns:
        Open read-write float32 memmap of shape `(K, 6, N, d)`.

    Raises:
        ValueError: If `texts` or `layers` is empty, `batch_size < 1`,
            `len(spans) != len(texts)`, any span is missing or overlaps no
            token, or any prompt has fewer than 2 tokens.
    """
    n_texts = len(texts)
    if n_texts == 0:
        raise ValueError("texts is empty")
    if not layers:
        raise ValueError("layers is empty")
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")
    if len(spans) != n_texts:
        raise ValueError(f"spans has {len(spans)} entries for {n_texts} texts")
    for idx, span in enumerate(spans):
        if span is None:
            raise ValueError(f"stimulus {idx} has no response span")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    shape = (len(layers), len(ATOMIC_READOUTS), n_texts, loaded.d_model)
    mmap = np.memmap(out_path, dtype=np.float32, mode="w+", shape=shape)
    device = loaded.device
    layer_tuple = tuple(int(layer) for layer in layers)
    try:
        for first in range(0, n_texts, batch_size):
            end = min(first + batch_size, n_texts)
            batch_texts = texts[first:end]
            batch = loaded.encode(batch_texts, bos=bos, padding_side="right")
            b_size = end - first
            last_cols: list[int] = []
            penult_cols: list[int] = []
            stim_last_cols: list[int] = []
            span_rows: list[int] = []
            span_cols: list[int] = []
            for row in range(b_size):
                stim_idx = first + row
                length = int(batch.lengths[row])
                if length < 2:
                    raise ValueError(
                        f"stimulus {stim_idx} has length {length} (< 2)"
                    )
                span = spans[stim_idx]
                assert span is not None
                tokens = _overlapping_tokens(batch.offsets[row], length, span)
                if not tokens:
                    raise ValueError(
                        f"stimulus {stim_idx}: span {span} overlaps no token"
                    )
                last_cols.append(length - 1)
                penult_cols.append(length - 2)
                stim_last_cols.append(tokens[-1])
                span_rows.extend([row] * len(tokens))
                span_cols.extend(tokens)

            row_idx = torch.arange(b_size, device=device)
            last_t = torch.tensor(last_cols, device=device)
            penult_t = torch.tensor(penult_cols, device=device)
            stim_last_t = torch.tensor(stim_last_cols, device=device)
            s_rows = torch.tensor(span_rows, device=device)
            s_cols = torch.tensor(span_cols, device=device)
            counts = torch.bincount(s_rows, minlength=b_size).to(torch.float32)

            with (
                torch.inference_mode(),
                capture_residuals(loaded, layer_tuple) as captured,
            ):
                loaded.decoder(
                    input_ids=batch.input_ids.to(device),
                    attention_mask=batch.attention_mask.to(device),
                    position_ids=batch.position_ids.to(device),
                )
                for k, layer in enumerate(layer_tuple):
                    hidden = captured[layer].float()
                    last_vec = hidden[row_idx, last_t]
                    penult_vec = hidden[row_idx, penult_t]
                    stim_last_vec = hidden[row_idx, stim_last_t]
                    gathered = hidden[s_rows, s_cols]
                    d_dim = gathered.shape[-1]
                    scatter_idx = s_rows.view(-1, 1).expand(-1, d_dim)

                    mean_buf = torch.zeros(
                        b_size, d_dim, device=device, dtype=torch.float32
                    )
                    mean_buf.index_add_(0, s_rows, gathered)
                    mean_vec = mean_buf / counts.view(-1, 1)

                    max_buf = torch.zeros(
                        b_size, d_dim, device=device, dtype=torch.float32
                    )
                    max_vec = max_buf.scatter_reduce_(
                        0, scatter_idx, gathered, "amax", include_self=False
                    )
                    min_buf = torch.zeros(
                        b_size, d_dim, device=device, dtype=torch.float32
                    )
                    min_vec = min_buf.scatter_reduce_(
                        0, scatter_idx, gathered, "amin", include_self=False
                    )
                    stacked = torch.stack(
                        (
                            last_vec,
                            penult_vec,
                            stim_last_vec,
                            mean_vec,
                            max_vec,
                            min_vec,
                        ),
                        dim=0,
                    )
                    mmap[k, :, first:end, :] = stacked.cpu().numpy()
        mmap.flush()
    except Exception:
        del mmap
        out_path.unlink(missing_ok=True)
        raise
    return cast(
        "np.memmap[tuple[int, int, int, int], np.dtype[np.float32]]", mmap
    )


def standardize_blocks(
    train: FloatArray,
    evals: Sequence[FloatArray],
    *,
    block_widths: Sequence[int],
    eps: float = 1e-6,
) -> tuple[NDArray[np.float32], list[NDArray[np.float32]]]:
    """Centers each readout block and scales it by its scalar RMS norm.

    Statistics are computed in float64 strictly on `train` (no leakage). A
    block whose RMS norm is at most `eps` uses scale 1.0 so near-constant
    blocks stay zero rather than exploding.

    Args:
        train: Training activations of shape `(K, n_train, d_total)`.
        evals: Evaluation arrays, each of shape `(K, n_eval, d_total)`.
        block_widths: Width of each concatenated readout block.
        eps: Minimum RMS norm before falling back to scale 1.0.

    Returns:
        Standardized `(train_out, evals_out)` in float32.

    Raises:
        ValueError: If `train` is not 3D or `sum(block_widths)` disagrees
            with `train.shape[2]`.
    """
    tr_arr = np.asarray(train)
    if tr_arr.ndim != 3:
        raise ValueError(f"train must be 3D, got {tr_arr.shape}")
    if sum(block_widths) != tr_arr.shape[2]:
        raise ValueError(
            f"block_widths sum {sum(block_widths)} != width {tr_arr.shape[2]}"
        )
    tr_out = np.empty(tr_arr.shape, dtype=np.float32)
    ev_outs = [np.empty(np.asarray(ev).shape, dtype=np.float32) for ev in evals]
    offset = 0
    for width in block_widths:
        end = offset + width
        block = tr_arr[:, :, offset:end].astype(np.float64)
        mu = block.mean(axis=1, keepdims=True)
        centered = block - mu
        rms = np.sqrt(np.mean(centered * centered, axis=(1, 2), keepdims=True))
        scale = np.where(rms > eps, rms, 1.0)
        tr_out[:, :, offset:end] = (centered / scale).astype(np.float32)
        for src, dst in zip(evals, ev_outs, strict=True):
            ev_block = np.asarray(src)[:, :, offset:end].astype(np.float64)
            dst[:, :, offset:end] = ((ev_block - mu) / scale).astype(np.float32)
        offset = end
    return tr_out, ev_outs


def standardize_oof(
    oof: Scores,
    select: Scores,
    reports: Sequence[Scores],
    *,
    eps: float = 1e-8,
) -> tuple[Scores, Scores, list[Scores]]:
    """Standardizes OOF, select, and report layer scores in float64.

    Args:
        oof: Out-of-fold scores of shape `(n_train, K)`.
        select: Select scores of shape `(n_select, K)`.
        reports: Report score arrays, each with `K` on the last axis.
        eps: Minimum standard deviation before falling back to scale 1.0.

    Returns:
        Tuple `(oof_std, select_std, reports_std)` in float64.
    """
    oof64 = np.asarray(oof, dtype=np.float64)
    center = oof64.mean(axis=0)
    dev = oof64.std(axis=0)
    scale = np.where(dev > eps, dev, 1.0)
    return (
        (oof64 - center) / scale,
        (np.asarray(select, dtype=np.float64) - center) / scale,
        [
            (np.asarray(rep, dtype=np.float64) - center) / scale
            for rep in reports
        ],
    )


def cluster_pair_folds(
    pairs: Indices,
    texts: Sequence[str],
    *,
    n_folds: int,
    seed: int,
) -> list[tuple[Indices, Indices]]:
    """Splits pairs into folds without splitting shared scenario texts.

    Builds connected components of pairs that share any raw text (via
    union-find), shuffles components deterministically, and assigns whole
    components greedily to the lightest fold so folds stay balanced and no
    raw text appears in both fit and held-out sets.

    Args:
        pairs: Pair indices of shape `(n_pairs, 2)` covering `0..n_rows-1`.
        texts: Raw text per row, length `n_rows`.
        n_folds: Number of folds, at least 2.
        seed: Random seed for shuffling components.

    Returns:
        List of `(fit_indices, held_indices)` tuples in ascending row order.

    Raises:
        ValueError: If `pairs` does not partition `0..len(texts)-1`,
            `n_folds < 2`, or fewer than `n_folds` components exist.
    """
    n_rows = len(texts)
    if (
        pairs.ndim != 2
        or pairs.shape[1] != 2
        or not np.issubdtype(pairs.dtype, np.integer)
        or not np.array_equal(np.sort(pairs, axis=None), np.arange(n_rows))
    ):
        raise ValueError("pairs must partition 0..len(texts)-1")
    if n_folds < 2:
        raise ValueError(f"n_folds must be at least 2, got {n_folds}")

    n_pairs = len(pairs)
    parent = list(range(n_pairs))

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    seen_text: dict[str, int] = {}
    for pair_idx, (i, j) in enumerate(pairs):
        for row in (int(i), int(j)):
            key = texts[row]
            if key in seen_text:
                union(pair_idx, seen_text[key])
            else:
                seen_text[key] = pair_idx

    groups: dict[int, list[int]] = {}
    for pair_idx in range(n_pairs):
        groups.setdefault(find(pair_idx), []).append(pair_idx)
    components = list(groups.values())
    if len(components) < n_folds:
        raise ValueError(
            f"only {len(components)} text components for {n_folds} folds"
        )

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(components))
    ordered = [components[int(i)] for i in perm]
    ordered.sort(key=len, reverse=True)

    bins: list[list[int]] = [[] for _ in range(n_folds)]
    loads = [0] * n_folds
    for comp in ordered:
        target = min(range(n_folds), key=loads.__getitem__)
        bins[target].extend(comp)
        loads[target] += len(comp)

    folds: list[tuple[Indices, Indices]] = []
    for fold_pairs in bins:
        held = np.zeros(n_rows, dtype=bool)
        held[pairs[fold_pairs].ravel()] = True
        folds.append((np.flatnonzero(~held), np.flatnonzero(held)))
    return folds


def _check_labels_binary(labels: Indices, n_rows: int) -> NDArray[np.int64]:
    arr = np.asarray(labels, dtype=np.int64)
    if arr.ndim != 1 or arr.shape[0] != n_rows:
        raise ValueError(f"labels must have shape ({n_rows},), got {arr.shape}")
    if not np.isin(arr, (0, 1)).all() or arr.min() == arr.max():
        raise ValueError("labels must be binary with both 0 and 1 present")
    return arr


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def fit_batched_logistic(
    train_x: FloatArray,
    labels: Indices,
    alphas: Sequence[float] | FloatArray,
    *,
    eval_x: Sequence[FloatArray] = (),
    per_layer: bool = False,
    device: str = "cpu",
    max_iter: int = 40,
    tol: float = 1e-6,
) -> tuple[Scores, list[Scores]]:
    """Fits batched L2 logistic regression via exact Newton-CG.

    Minimizes `sum_i log(1 + exp(-y_signed_i * (x_i @ w + b))) + 0.5 * alpha
    * ||w||^2` across all `(K, A)` models sharing `X` in parallel. Matches
    `sklearn` `LogisticRegression(C=1/alpha)` to solver tolerance in float64 on
    CPU; on CUDA uses float32 matmuls (TF32 disabled) with float64 Newton/CG
    updates to stay inside an 8 GB VRAM budget.

    Args:
        train_x: Training features of shape `(K, n_train, d)`.
        labels: Binary labels of shape `(n_train,)`.
        alphas: Positive L2 strengths. If `per_layer=False`, a 1D sequence of
            length `A` applied to every layer. If `per_layer=True`, length `K`
            with one penalty per layer.
        eval_x: Optional evaluation arrays of shape `(K, n_eval, d)`.
        per_layer: Fit one alpha per layer (`(K,)` outputs) instead of a grid
            (`(K, A)` outputs).
        device: Torch device (`"cpu"`, `"cuda"`, or `"auto"`).
        max_iter: Maximum outer Newton iterations.
        tol: Infinity-norm gradient convergence tolerance.

    Returns:
        `(train_logits, eval_logits_list)` in float64 with shapes
        `(K, A, n)` when `per_layer=False` and `(K, n)` when `per_layer=True`.

    Raises:
        ValueError: If shapes disagree, labels are invalid, or any alpha <= 0.
    """
    tr_np = np.asarray(train_x)
    if tr_np.ndim != 3:
        raise ValueError(f"train_x must be 3D, got {tr_np.shape}")
    k_layers, n_train, width = tr_np.shape
    y_np = _check_labels_binary(labels, n_train)
    alpha_arr = np.asarray(alphas, dtype=np.float64)
    if alpha_arr.ndim != 1 or alpha_arr.size == 0 or not (alpha_arr > 0).all():
        raise ValueError("alphas must be nonempty positive 1D floats")
    if per_layer and alpha_arr.size != k_layers:
        raise ValueError(
            f"per_layer=True expects {k_layers} alphas, got {alpha_arr.size}"
        )

    dev = _resolve_device(device)
    # Use float64 on CPU for exactness; float32 matmul (no TF32) + float64
    # accumulation on CUDA to stay well inside 8 GB VRAM while matching sklearn.
    use_f64 = dev.type == "cpu"
    mat_dtype = torch.float64 if use_f64 else torch.float32
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        x_t = torch.as_tensor(tr_np, dtype=mat_dtype, device=dev)
        x_tr = x_t.transpose(1, 2).contiguous()
        y_t = torch.as_tensor(y_np, dtype=torch.float64, device=dev).view(
            1, n_train, 1
        )
        y_sign = 2.0 * y_t - 1.0

        n_models = 1 if per_layer else int(alpha_arr.size)
        if per_layer:
            alpha_t = torch.as_tensor(
                alpha_arr, dtype=torch.float64, device=dev
            ).view(k_layers, 1, 1)
        else:
            alpha_t = torch.as_tensor(
                alpha_arr, dtype=torch.float64, device=dev
            ).view(1, 1, n_models)

        w = torch.zeros(
            (k_layers, width, n_models), dtype=torch.float64, device=dev
        )
        bias = torch.zeros(
            (k_layers, 1, n_models), dtype=torch.float64, device=dev
        )

        def matmul_x(vec: torch.Tensor) -> torch.Tensor:
            if use_f64:
                return torch.bmm(x_t, vec)
            return torch.bmm(x_t, vec.to(torch.float32)).to(torch.float64)

        def matmul_xt(vec: torch.Tensor) -> torch.Tensor:
            if use_f64:
                return torch.bmm(x_tr, vec)
            return torch.bmm(x_tr, vec.to(torch.float32)).to(torch.float64)

        def loss_from_z(
            z_val: torch.Tensor, w_val: torch.Tensor
        ) -> torch.Tensor:
            data_loss = fn.softplus(-y_sign * z_val).sum(dim=1)
            reg_loss = 0.5 * alpha_t.squeeze(1) * (w_val * w_val).sum(dim=1)
            return data_loss + reg_loss

        z = torch.zeros(
            (k_layers, n_train, n_models), dtype=torch.float64, device=dev
        )
        cur_loss = loss_from_z(z, w)
        active = torch.ones((k_layers, n_models), dtype=torch.bool, device=dev)

        for _ in range(max_iter):
            prob = torch.sigmoid(z)
            diff = prob - y_t
            gw = matmul_xt(diff) + alpha_t * w
            gb = diff.sum(dim=1, keepdim=True)
            gnorm_inf = torch.maximum(gw.abs().amax(dim=1), gb.abs().squeeze(1))
            active = active & (gnorm_inf > tol)
            if not active.any():
                break

            hes_w = torch.clamp(prob * (1.0 - prob), min=1e-12)
            # Conjugate gradient solve H * d = -g.
            dw = torch.zeros_like(w)
            db = torch.zeros_like(bias)
            rw = -gw
            rb = -gb
            pw = rw.clone()
            pb = rb.clone()
            rs_old = (rw * rw).sum(dim=1) + (rb * rb).sum(dim=1)
            g_l2 = torch.sqrt(rs_old)
            eta = torch.minimum(torch.full_like(g_l2, 0.1), g_l2)
            cg_tol_sq = (eta * g_l2) ** 2
            cg_live = active.clone()

            for _cg in range(30):
                if not cg_live.any():
                    break
                u = matmul_x(pw) + pb
                q = hes_w * u
                hpw = matmul_xt(q) + alpha_t * pw
                hpb = q.sum(dim=1, keepdim=True)
                denom = (pw * hpw).sum(dim=1) + (pb * hpb).sum(dim=1)
                safe_denom = torch.where(
                    denom > 1e-30, denom, torch.ones_like(denom)
                )
                step_cg = torch.where(
                    cg_live & (denom > 1e-30),
                    rs_old / safe_denom,
                    torch.zeros_like(rs_old),
                )
                step_3 = step_cg.unsqueeze(1)
                dw = dw + step_3 * pw
                db = db + step_3 * pb
                rw = rw - step_3 * hpw
                rb = rb - step_3 * hpb
                rs_new = (rw * rw).sum(dim=1) + (rb * rb).sum(dim=1)
                cg_live = cg_live & (rs_new > cg_tol_sq) & (denom > 1e-30)
                safe_rs = torch.where(
                    rs_old > 1e-30, rs_old, torch.ones_like(rs_old)
                )
                beta = torch.where(
                    cg_live & (rs_old > 1e-30),
                    rs_new / safe_rs,
                    torch.zeros_like(rs_old),
                ).unsqueeze(1)
                pw = rw + beta * pw
                pb = rb + beta * pb
                rs_old = rs_new

            dir_deriv = (gw * dw).sum(dim=1) + (gb * db).sum(dim=1)
            # Fall back to negative gradient if CG direction is not descent.
            bad_dir = active & (dir_deriv >= 0.0)
            if bad_dir.any():
                mask3 = bad_dir.unsqueeze(1)
                dw = torch.where(mask3, -gw, dw)
                db = torch.where(mask3, -gb, db)
                dir_deriv = (gw * dw).sum(dim=1) + (gb * db).sum(dim=1)

            dz = matmul_x(dw) + db
            step = torch.where(
                active, torch.ones_like(cur_loss), torch.zeros_like(cur_loss)
            )
            accepted = ~active
            for _ls in range(25):
                if accepted.all():
                    break
                step3 = step.unsqueeze(1)
                cand_w = w + step3 * dw
                cand_z = z + step3 * dz
                cand_loss = loss_from_z(cand_z, cand_w)
                ok = cand_loss <= cur_loss + 1e-4 * step * dir_deriv
                newly_ok = (~accepted) & ok
                if newly_ok.any():
                    m3 = newly_ok.unsqueeze(1)
                    w = torch.where(m3, cand_w, w)
                    bias = torch.where(m3, bias + step3 * db, bias)
                    z = torch.where(m3, cand_z, z)
                    cur_loss = torch.where(newly_ok, cand_loss, cur_loss)
                    accepted = accepted | newly_ok
                step = torch.where(accepted, step, step * 0.5)

        train_logits = z.permute(0, 2, 1).cpu().numpy()
        eval_outs: list[Scores] = []
        for ev in eval_x:
            ev_t = torch.as_tensor(np.asarray(ev), dtype=mat_dtype, device=dev)
            if use_f64:
                ez = torch.bmm(ev_t, w) + bias
            else:
                ez = (
                    torch.bmm(ev_t, w.to(torch.float32)).to(torch.float64)
                    + bias
                )
            arr = ez.permute(0, 2, 1).cpu().numpy()
            eval_outs.append(arr[:, 0, :] if per_layer else arr)
        tr_out = train_logits[:, 0, :] if per_layer else train_logits
        return tr_out, eval_outs
    finally:
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def _make_batch_size(n_train: int, max_batch: int = 512) -> int:
    return min(n_train, min(max_batch, max(32, n_train // 4)))


def _init_linear(
    shape: tuple[int, ...], fan_in: int, gen: torch.Generator, dev: torch.device
) -> torch.Tensor:
    std = (2.0 / max(fan_in, 1)) ** 0.5
    tensor = torch.empty(shape, dtype=torch.float32, device=dev)
    tensor.normal_(0.0, std, generator=gen)
    return tensor.requires_grad_(True)


def _clip_model_grads(
    params: Sequence[torch.Tensor], max_norm: float = 5.0
) -> None:
    """Clips gradient L2 norm independently per `(K, R)` model."""
    sq_sum: torch.Tensor | None = None
    for p in params:
        if p.grad is None:
            continue
        dims = tuple(range(2, p.grad.ndim))
        term = (p.grad * p.grad).sum(dim=dims)
        sq_sum = term if sq_sum is None else sq_sum + term
    if sq_sum is None:
        return
    norms = torch.sqrt(sq_sum)
    coef = torch.clamp(max_norm / (norms + 1e-12), max=1.0)
    for p in params:
        if p.grad is None:
            continue
        view = coef.view(coef.shape + (1,) * (p.grad.ndim - 2))
        p.grad.mul_(view)


def _train_mlp_one_pass(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    alpha_vec: torch.Tensor,
    eval_tensors: Sequence[torch.Tensor],
    *,
    hidden: int,
    dropout: float,
    n_repeats: int,
    epochs: int,
    lr: float,
    seed: int,
    max_batch: int = 512,
) -> tuple[NDArray[np.float64], list[NDArray[np.float64]]]:
    """Trains `K * n_repeats` 2-layer MLPs simultaneously in float32."""
    k_layers, n_train, width = x_tr.shape
    dev = x_tr.device
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    # Parameters shaped (K, R, ...) so X stays un-duplicated across R seeds.
    w1 = _init_linear((k_layers, n_repeats, width, hidden), width, gen, dev)
    b1 = torch.zeros(
        (k_layers, n_repeats, 1, hidden),
        dtype=torch.float32,
        device=dev,
        requires_grad=True,
    )
    w2 = _init_linear((k_layers, n_repeats, hidden, 1), hidden, gen, dev)
    b2 = torch.zeros(
        (k_layers, n_repeats, 1, 1),
        dtype=torch.float32,
        device=dev,
        requires_grad=True,
    )
    params = (w1, b1, w2, b2)
    opt = torch.optim.Adam(params, lr=lr)
    batch_size = _make_batch_size(n_train, max_batch=max_batch)
    n_steps = max(1, epochs * ((n_train + batch_size - 1) // batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps)
    # Explicit sample-size-invariant L2: (alpha / (2 * n_train)) * sum(W^2).
    l2_scale = (alpha_vec / (2.0 * n_train)).view(k_layers, 1)
    y_exp = y_tr.view(1, 1, n_train, 1)

    for _ in range(epochs):
        perm = torch.randperm(n_train, generator=gen, device=dev)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_tr[:, idx, :]  # (K, B, d)
            yb = y_exp[:, :, idx, :].expand(k_layers, n_repeats, -1, 1)
            h = torch.einsum("kbd,krdh->krbh", xb, w1) + b1
            h = fn.relu(h)
            if dropout > 0.0:
                keep = (
                    torch.rand(h.shape, generator=gen, device=dev) >= dropout
                ).to(h.dtype)
                h = h * keep / (1.0 - dropout)
            logits = torch.einsum("krbh,krho->krbo", h, w2) + b2
            bce = fn.binary_cross_entropy_with_logits(
                logits, yb, reduction="none"
            ).mean(dim=(2, 3))
            l2 = l2_scale * (
                (w1 * w1).sum(dim=(2, 3)) + (w2 * w2).sum(dim=(2, 3))
            )
            loss = (bce + l2).sum()
            opt.zero_grad(set_to_none=True)
            grads = torch.autograd.grad(loss, params)
            for p, g in zip(params, grads, strict=True):
                p.grad = g
            _clip_model_grads(params, 5.0)
            opt.step()
            sched.step()

    def score_tensor(arr: torch.Tensor) -> NDArray[np.float64]:
        with torch.inference_mode():
            h = fn.relu(torch.einsum("knd,krdh->krnh", arr, w1) + b1)
            out = (torch.einsum("krnh,krho->krno", h, w2) + b2).squeeze(-1)
            return out.to(torch.float64).cpu().numpy()

    return score_tensor(x_tr), [score_tensor(ev) for ev in eval_tensors]


def _train_gated_mlp_one_pass(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    alpha_vec: torch.Tensor,
    eval_tensors: Sequence[torch.Tensor],
    *,
    n_readouts: int,
    bottleneck: int,
    dropout: float,
    n_repeats: int,
    epochs: int,
    lr: float,
    seed: int,
    max_batch: int = 512,
) -> tuple[NDArray[np.float64], list[NDArray[np.float64]]]:
    """Trains `K * n_repeats` multiplicative readout-gated MLPs in float32."""
    k_layers, n_train, width = x_tr.shape
    if width % n_readouts != 0:
        raise ValueError(
            f"width {width} is not divisible by n_readouts {n_readouts}"
        )
    d_read = width // n_readouts
    fused_dim = n_readouts * bottleneck
    dev = x_tr.device
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    # Per-readout bottleneck: (K, R, M, d_read, bottleneck).
    w_proj = _init_linear(
        (k_layers, n_repeats, n_readouts, d_read, bottleneck), d_read, gen, dev
    )
    b_proj = torch.zeros(
        (k_layers, n_repeats, n_readouts, 1, bottleneck),
        dtype=torch.float32,
        device=dev,
        requires_grad=True,
    )
    # Multiplicative sigmoid gate over the M readouts: (K, R, M*B, M).
    w_gate = _init_linear(
        (k_layers, n_repeats, fused_dim, n_readouts), fused_dim, gen, dev
    )
    b_gate = torch.zeros(
        (k_layers, n_repeats, 1, n_readouts),
        dtype=torch.float32,
        device=dev,
        requires_grad=True,
    )
    # Output head on gated concatenated representations: (K, R, M*B, 1).
    w_out = _init_linear(
        (k_layers, n_repeats, fused_dim, 1), fused_dim, gen, dev
    )
    b_out = torch.zeros(
        (k_layers, n_repeats, 1, 1),
        dtype=torch.float32,
        device=dev,
        requires_grad=True,
    )
    params = (w_proj, b_proj, w_gate, b_gate, w_out, b_out)
    opt = torch.optim.Adam(params, lr=lr)
    batch_size = _make_batch_size(n_train, max_batch=max_batch)
    n_steps = max(1, epochs * ((n_train + batch_size - 1) // batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps)
    l2_scale = (alpha_vec / (2.0 * n_train)).view(k_layers, 1)
    x_view = x_tr.view(k_layers, n_train, n_readouts, d_read)
    y_exp = y_tr.view(1, 1, n_train, 1)

    def forward(xv: torch.Tensor, *, train_mode: bool) -> torch.Tensor:
        # xv: (K, B, M, d_read) -> h: (K, R, M, B, bottleneck)
        h = torch.einsum("kbmd,krmdc->krmbc", xv, w_proj) + b_proj
        h = fn.relu(h)
        if train_mode and dropout > 0.0:
            keep = (
                torch.rand(h.shape, generator=gen, device=dev) >= dropout
            ).to(h.dtype)
            h = h * keep / (1.0 - dropout)
        # Reorder to (K, R, B, M, bottleneck) and flatten to (K, R, B, M*C).
        h_bm = h.permute(0, 1, 3, 2, 4).contiguous()
        h_flat = h_bm.view(k_layers, n_repeats, xv.shape[1], fused_dim)
        gates = torch.sigmoid(
            torch.einsum("krbf,krfm->krbm", h_flat, w_gate) + b_gate
        )
        gated = (h_bm * gates.unsqueeze(-1)).reshape(
            k_layers, n_repeats, xv.shape[1], fused_dim
        )
        return torch.einsum("krbf,krfo->krbo", gated, w_out) + b_out

    for _ in range(epochs):
        perm = torch.randperm(n_train, generator=gen, device=dev)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_view[:, idx, :, :]
            yb = y_exp[:, :, idx, :].expand(k_layers, n_repeats, -1, 1)
            logits = forward(xb, train_mode=True)
            bce = fn.binary_cross_entropy_with_logits(
                logits, yb, reduction="none"
            ).mean(dim=(2, 3))
            w_sq = (
                (w_proj * w_proj).sum(dim=(2, 3, 4))
                + (w_gate * w_gate).sum(dim=(2, 3))
                + (w_out * w_out).sum(dim=(2, 3))
            )
            loss = (bce + l2_scale * w_sq).sum()
            opt.zero_grad(set_to_none=True)
            grads = torch.autograd.grad(loss, params)
            for p, g in zip(params, grads, strict=True):
                p.grad = g
            _clip_model_grads(params, 5.0)
            opt.step()
            sched.step()

    def score_tensor(arr: torch.Tensor) -> NDArray[np.float64]:
        with torch.inference_mode():
            av = arr.view(k_layers, arr.shape[1], n_readouts, d_read)
            out = forward(av, train_mode=False).squeeze(-1)
            return out.to(torch.float64).cpu().numpy()

    return score_tensor(x_tr), [score_tensor(ev) for ev in eval_tensors]


@contextlib.contextmanager
def _matmul_precision_guard(
    dev: torch.device, precision: str = "high"
) -> Iterator[None]:
    """Sets CUDA float32 matmul precision temporarily and restores it."""
    if dev.type != "cuda":
        yield
        return
    prev = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(precision)
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(prev)


def _validate_batched_inputs(
    train_x: FloatArray,
    labels: Indices,
    alphas: Sequence[float] | FloatArray,
    per_layer: bool,
) -> tuple[NDArray[Any], Indices, NDArray[np.float64]]:
    tr_np = np.asarray(train_x)
    if tr_np.ndim != 3:
        raise ValueError(f"train_x must be 3D, got {tr_np.shape}")
    k_layers, n_train, _ = tr_np.shape
    y_np = _check_labels_binary(labels, n_train)
    alpha_arr = np.asarray(alphas, dtype=np.float64)
    if alpha_arr.ndim != 1 or alpha_arr.size == 0 or not (alpha_arr > 0).all():
        raise ValueError("alphas must be positive 1D values")
    if per_layer and alpha_arr.size != k_layers:
        raise ValueError(
            f"per_layer=True expects {k_layers} alphas, got {alpha_arr.size}"
        )
    return tr_np, y_np, alpha_arr


def fit_batched_mlp(
    train_x: FloatArray,
    labels: Indices,
    alphas: Sequence[float] | FloatArray,
    *,
    eval_x: Sequence[FloatArray] = (),
    hidden: int = 64,
    dropout: float = 0.3,
    n_repeats: int = 3,
    epochs: int = 60,
    lr: float = 1e-3,
    seed: int = 0,
    per_layer: bool = False,
    device: str = "cpu",
    return_repeats: bool = False,
) -> tuple[Scores, list[Scores]]:
    """Fits batched 2-layer MLPs with explicit `(alpha / (2n)) * ||W||^2` L2.

    Trains with fixed epochs and cosine-decayed Adam (no early stopping).

    Args:
        train_x: Training features `(K, n_train, d)`.
        labels: Binary labels `(n_train,)`.
        alphas: Positive L2 penalties; grid of length `A` when `per_layer=False`
            or one per layer `(K,)` when `per_layer=True`.
        eval_x: Optional evaluation arrays `(K, n_eval, d)`.
        hidden: Hidden layer width.
        dropout: Hidden dropout probability.
        n_repeats: Random initializations averaged per model.
        epochs: Training epochs.
        lr: Initial Adam learning rate (cosine decayed).
        seed: Base random seed.
        per_layer: Use one penalty per layer instead of a grid.
        device: Torch device (`"cpu"`, `"cuda"`, or `"auto"`).
        return_repeats: Keep the repeat axis (before `n`) instead of averaging.

    Returns:
        `(train_logits, eval_logits_list)` averaged over repeats (unless
        `return_repeats=True`).
    """
    tr_np, y_np, alpha_arr = _validate_batched_inputs(
        train_x, labels, alphas, per_layer
    )
    k_layers = tr_np.shape[0]
    dev = _resolve_device(device)
    with _matmul_precision_guard(dev):
        x_t = torch.as_tensor(tr_np, dtype=torch.float32, device=dev)
        y_t = torch.as_tensor(y_np, dtype=torch.float32, device=dev)
        ev_ts = [
            torch.as_tensor(np.asarray(ev), dtype=torch.float32, device=dev)
            for ev in eval_x
        ]

        if per_layer:
            a_vec = torch.as_tensor(alpha_arr, dtype=torch.float32, device=dev)
            tr_rep, ev_reps = _train_mlp_one_pass(
                x_t,
                y_t,
                a_vec,
                ev_ts,
                hidden=hidden,
                dropout=dropout,
                n_repeats=n_repeats,
                epochs=epochs,
                lr=lr,
                seed=seed,
            )
            if return_repeats:
                return tr_rep, ev_reps
            return tr_rep.mean(axis=1), [ev.mean(axis=1) for ev in ev_reps]

        tr_grid: list[Scores] = []
        ev_grid: list[list[Scores]] = [[] for _ in eval_x]
        for a_idx, alpha in enumerate(alpha_arr):
            a_vec = torch.full(
                (k_layers,), float(alpha), dtype=torch.float32, device=dev
            )
            tr_rep, ev_reps = _train_mlp_one_pass(
                x_t,
                y_t,
                a_vec,
                ev_ts,
                hidden=hidden,
                dropout=dropout,
                n_repeats=n_repeats,
                epochs=epochs,
                lr=lr,
                seed=seed + a_idx * 1009,
            )
            tr_grid.append(tr_rep if return_repeats else tr_rep.mean(axis=1))
            for j, ev_rep in enumerate(ev_reps):
                ev_grid[j].append(
                    ev_rep if return_repeats else ev_rep.mean(axis=1)
                )
        return (
            np.stack(tr_grid, axis=1),
            [np.stack(items, axis=1) for items in ev_grid],
        )


def fit_batched_gated_mlp(
    train_x: FloatArray,
    labels: Indices,
    alphas: Sequence[float] | FloatArray,
    *,
    n_readouts: int,
    eval_x: Sequence[FloatArray] = (),
    bottleneck: int = 16,
    dropout: float = 0.3,
    n_repeats: int = 3,
    epochs: int = 60,
    lr: float = 1e-3,
    seed: int = 0,
    per_layer: bool = False,
    device: str = "cpu",
    return_repeats: bool = False,
) -> tuple[Scores, list[Scores]]:
    """Fits batched multiplicative readout-gated MLPs on multi-readout inputs.

    Trains with fixed epochs and cosine-decayed Adam (no early stopping).

    Args:
        train_x: Training features `(K, n_train, n_readouts * d)`.
        labels: Binary labels `(n_train,)`.
        alphas: Positive L2 penalties (`(A,)` or `(K,)` if `per_layer=True`).
        n_readouts: Number of concatenated readout blocks (`>= 2`).
        eval_x: Optional evaluation arrays `(K, n_eval, n_readouts * d)`.
        bottleneck: Per-readout hidden projection dimension.
        dropout: Dropout probability on bottleneck representations.
        n_repeats: Random initializations averaged per model.
        epochs: Training epochs.
        lr: Initial Adam learning rate (cosine decayed).
        seed: Base random seed.
        per_layer: Use one penalty per layer instead of a grid.
        device: Torch device (`"cpu"`, `"cuda"`, or `"auto"`).
        return_repeats: Keep the repeat axis instead of averaging.

    Returns:
        `(train_logits, eval_logits_list)` averaged over repeats (unless
        `return_repeats=True`).
    """
    if n_readouts < 2:
        raise ValueError(f"gated_mlp needs n_readouts >= 2, got {n_readouts}")
    tr_np, y_np, alpha_arr = _validate_batched_inputs(
        train_x, labels, alphas, per_layer
    )
    k_layers = tr_np.shape[0]
    dev = _resolve_device(device)
    with _matmul_precision_guard(dev):
        x_t = torch.as_tensor(tr_np, dtype=torch.float32, device=dev)
        y_t = torch.as_tensor(y_np, dtype=torch.float32, device=dev)
        ev_ts = [
            torch.as_tensor(np.asarray(ev), dtype=torch.float32, device=dev)
            for ev in eval_x
        ]

        if per_layer:
            a_vec = torch.as_tensor(alpha_arr, dtype=torch.float32, device=dev)
            tr_rep, ev_reps = _train_gated_mlp_one_pass(
                x_t,
                y_t,
                a_vec,
                ev_ts,
                n_readouts=n_readouts,
                bottleneck=bottleneck,
                dropout=dropout,
                n_repeats=n_repeats,
                epochs=epochs,
                lr=lr,
                seed=seed,
            )
            if return_repeats:
                return tr_rep, ev_reps
            return tr_rep.mean(axis=1), [ev.mean(axis=1) for ev in ev_reps]

        tr_grid: list[Scores] = []
        ev_grid: list[list[Scores]] = [[] for _ in eval_x]
        for a_idx, alpha in enumerate(alpha_arr):
            a_vec = torch.full(
                (k_layers,), float(alpha), dtype=torch.float32, device=dev
            )
            tr_rep, ev_reps = _train_gated_mlp_one_pass(
                x_t,
                y_t,
                a_vec,
                ev_ts,
                n_readouts=n_readouts,
                bottleneck=bottleneck,
                dropout=dropout,
                n_repeats=n_repeats,
                epochs=epochs,
                lr=lr,
                seed=seed + a_idx * 1009,
            )
            tr_grid.append(tr_rep if return_repeats else tr_rep.mean(axis=1))
            for j, ev_rep in enumerate(ev_reps):
                ev_grid[j].append(
                    ev_rep if return_repeats else ev_rep.mean(axis=1)
                )
        return (
            np.stack(tr_grid, axis=1),
            [np.stack(items, axis=1) for items in ev_grid],
        )


def fit_batched_stack_mlp(
    oof_x: FloatArray,
    labels: Indices,
    alphas: Sequence[float] | FloatArray,
    *,
    eval_x: Sequence[FloatArray] = (),
    hidden: int = 32,
    dropout: float = 0.2,
    n_repeats: int = 5,
    epochs: int = 100,
    lr: float = 3e-3,
    seed: int = 0,
    device: str = "cpu",
) -> tuple[Scores, list[Scores]]:
    """Fits the Stage-2 neural layer-ensemble aggregator across all alphas.

    Batches all `len(alphas) * n_repeats` small MLPs in one tensor pass so
    Stage-2 tuning incurs negligible kernel-launch overhead.

    Args:
        oof_x: Standardized out-of-fold layer scores of shape `(n_train, K)`.
        labels: Binary labels of shape `(n_train,)`.
        alphas: Positive L2 penalties of length `A`.
        eval_x: Evaluation score matrices of shape `(n_eval, K)`.
        hidden: Hidden layer width.
        dropout: Hidden dropout probability.
        n_repeats: Seeds averaged per alpha.
        epochs: Training epochs.
        lr: Initial Adam learning rate.
        seed: Random seed.
        device: Torch device (`"cpu"`, `"cuda"`, or `"auto"`).

    Returns:
        `(train_logits, eval_logits_list)` with shape `(A, n)` in float64.
    """
    oof_np = np.asarray(oof_x, dtype=np.float32)
    if oof_np.ndim != 2:
        raise ValueError(f"oof_x must be 2D, got {oof_np.shape}")
    n_train, n_layers = oof_np.shape
    y_np = _check_labels_binary(labels, n_train)
    alpha_arr = np.asarray(alphas, dtype=np.float64)
    if alpha_arr.ndim != 1 or alpha_arr.size == 0 or not (alpha_arr > 0).all():
        raise ValueError("alphas must be positive 1D values")

    n_alphas = int(alpha_arr.size)
    dev = _resolve_device(device)
    x_t = torch.as_tensor(oof_np, dtype=torch.float32, device=dev)
    x_rep = x_t.unsqueeze(0).expand(n_alphas, n_train, n_layers)
    y_t = torch.as_tensor(y_np, dtype=torch.float32, device=dev)
    ev_ts = [
        torch.as_tensor(np.asarray(ev, dtype=np.float32), device=dev)
        .unsqueeze(0)
        .expand(n_alphas, -1, n_layers)
        for ev in eval_x
    ]
    a_vec = torch.as_tensor(alpha_arr, dtype=torch.float32, device=dev)
    tr_rep, ev_reps = _train_mlp_one_pass(
        x_rep,
        y_t,
        a_vec,
        ev_ts,
        hidden=hidden,
        dropout=dropout,
        n_repeats=n_repeats,
        epochs=epochs,
        lr=lr,
        seed=seed,
        max_batch=128,
    )
    return tr_rep.mean(axis=1), [ev.mean(axis=1) for ev in ev_reps]
