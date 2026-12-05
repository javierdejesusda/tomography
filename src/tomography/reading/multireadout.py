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
    readouts: Sequence[AtomicReadout] = ATOMIC_READOUTS,
) -> np.memmap[tuple[int, int, int, int], np.dtype[np.float32]]:
    """Extracts atomic readouts in one forward pass into a memmap.

    Extracts `last`, `penult` and `stim_last` on device per batch and pools
    `mean`, `max` and `min` deterministically via CPU `reduceat` (matching
    `m2._reduce` bit-for-bit) into a layer-major float32 memmap of shape
    `(len(layers), len(readouts), len(texts), d_model)`. The default writes
    all six readouts in `ATOMIC_READOUTS` order, the M5 layout.

    Args:
        loaded: The wrapped model (loaded in float32).
        texts: Prompt strings to run.
        spans: Half-open character ranges of the stimulus inside each prompt.
        layers: 1-based layer indices to capture.
        out_path: File path for the output memmap.
        bos: BOS policy forwarded to `LoadedModel.encode`.
        batch_size: Prompts per forward pass.
        readouts: The readouts written, in this order along axis 1.

    Returns:
        Open read-write float32 memmap of shape `(K, R, N, d)`.

    Raises:
        ValueError: If `texts`, `layers` or `readouts` is empty,
            `batch_size < 1`, `len(spans) != len(texts)`, a readout is
            unknown or repeated, any span is missing or overlaps no token,
            or any prompt has fewer than 2 tokens.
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
    chosen = tuple(readouts)
    if not chosen or len(set(chosen)) != len(chosen):
        raise ValueError(f"readouts must be distinct and nonempty: {chosen}")
    unknown = [name for name in chosen if name not in ATOMIC_INDEX]
    if unknown:
        raise ValueError(f"unknown readouts {unknown}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    shape = (len(layers), len(chosen), n_texts, loaded.d_model)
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
            counts_int = np.bincount(span_rows, minlength=b_size)
            starts_np = np.cumsum(counts_int) - counts_int
            counts_f32 = counts_int.astype(np.float32)[:, None]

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
                    point = (
                        torch.stack(
                            (
                                hidden[row_idx, last_t],
                                hidden[row_idx, penult_t],
                                hidden[row_idx, stim_last_t],
                            ),
                            dim=0,
                        )
                        .cpu()
                        .numpy()
                    )
                    # Deterministic CPU reduceat matches m2._reduce bit-for-bit
                    # and avoids non-deterministic CUDA index_add_ summation.
                    gathered_np = hidden[s_rows, s_cols].cpu().numpy()
                    mean_np = (
                        np.add.reduceat(gathered_np, starts_np, axis=0)
                        / counts_f32
                    )
                    max_np = np.maximum.reduceat(gathered_np, starts_np, axis=0)
                    min_np = np.minimum.reduceat(gathered_np, starts_np, axis=0)
                    values = {
                        "last": point[0],
                        "penult": point[1],
                        "stim_last": point[2],
                        "mean": mean_np,
                        "max": max_np,
                        "min": min_np,
                    }
                    for j, name in enumerate(chosen):
                        mmap[k, j, first:end, :] = values[name]
        mmap.flush()
    except Exception:
        close_memmap(mmap)
        del mmap
        out_path.unlink(missing_ok=True)
        raise
    return cast(
        "np.memmap[tuple[int, int, int, int], np.dtype[np.float32]]", mmap
    )


def close_memmap(arr: np.memmap[Any, Any]) -> None:
    """Explicitly closes a NumPy memmap handle so Windows can unlink it."""
    backing = getattr(arr, "_mmap", None)
    if backing is not None:
        backing.close()


def standardize_blocks(
    train: FloatArray,
    evals: Sequence[FloatArray],
    *,
    block_widths: Sequence[int],
    eps: float = 1e-6,
    device: str = "cpu",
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
        device: Torch device (`"cpu"`, `"cuda"`, or `"auto"`). Uses float64
            statistics on GPU when CUDA is selected.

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
    dev = _resolve_device(device)
    if dev.type == "cuda":
        with torch.inference_mode():
            tr_t = torch.as_tensor(tr_arr, dtype=torch.float32, device=dev)
            ev_ts = [
                torch.as_tensor(np.asarray(ev), dtype=torch.float32, device=dev)
                for ev in evals
            ]
            tr_out_t = torch.empty_like(tr_t)
            ev_out_ts = [torch.empty_like(e) for e in ev_ts]
            offset = 0
            for width in block_widths:
                end = offset + width
                blk64 = tr_t[:, :, offset:end].to(torch.float64)
                mu64 = blk64.mean(dim=1, keepdim=True)
                cen64 = blk64 - mu64
                rms64 = torch.sqrt(
                    (cen64 * cen64).mean(dim=(1, 2), keepdim=True)
                )
                scale64 = torch.where(
                    rms64 > eps, rms64, torch.ones_like(rms64)
                )
                mu32 = mu64.to(torch.float32)
                inv32 = (1.0 / scale64).to(torch.float32)
                tr_out_t[:, :, offset:end] = (
                    tr_t[:, :, offset:end] - mu32
                ) * inv32
                for src_t, dst_t in zip(ev_ts, ev_out_ts, strict=True):
                    dst_t[:, :, offset:end] = (
                        src_t[:, :, offset:end] - mu32
                    ) * inv32
                offset = end
            return tr_out_t.cpu().numpy(), [e.cpu().numpy() for e in ev_out_ts]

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


def _make_batch_size(
    n_train: int, max_batch: int = 1024, min_batch: int = 64
) -> int:
    return min(n_train, min(max_batch, max(min_batch, (n_train + 3) // 4)))


def _init_linear(
    shape: tuple[int, ...], fan_in: int, gen: torch.Generator, dev: torch.device
) -> torch.Tensor:
    std = (2.0 / max(fan_in, 1)) ** 0.5
    tensor = torch.empty(shape, dtype=torch.float32, device=dev)
    tensor.normal_(0.0, std, generator=gen)
    return tensor.requires_grad_(True)


def _clip_model_grads(
    params: Sequence[torch.Tensor],
    model_axis: Sequence[int],
    max_norm: float = 5.0,
) -> None:
    """Clips gradient L2 norm independently per `(K, M)` model.

    Axis 0 is always `K` and `model_axis[i]` is the `M` axis of `params[i]`.
    """
    sq_sum: torch.Tensor | None = None
    for p, m_ax in zip(params, model_axis, strict=True):
        if p.grad is None:
            continue
        dims = tuple(d for d in range(p.grad.ndim) if d not in (0, m_ax))
        term = (p.grad * p.grad).sum(dim=dims)
        sq_sum = term if sq_sum is None else sq_sum + term
    if sq_sum is None:
        return
    norms = torch.sqrt(sq_sum)
    coef = torch.clamp(max_norm / (norms + 1e-12), max=1.0)
    for p, m_ax in zip(params, model_axis, strict=True):
        if p.grad is None:
            continue
        shape = [1] * p.grad.ndim
        shape[0] = coef.shape[0]
        shape[m_ax] = coef.shape[1]
        p.grad.mul_(coef.view(shape))


def _train_mlp_one_pass(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    alpha_mat: torch.Tensor,
    eval_tensors: Sequence[torch.Tensor],
    *,
    hidden: int,
    dropout: float,
    epochs: int,
    lr: float,
    seed: int,
    max_batch: int = 1024,
    min_batch: int = 64,
) -> tuple[NDArray[np.float64], list[NDArray[np.float64]]]:
    """Trains `K * M` 2-layer MLPs simultaneously via fused `torch.bmm`."""
    k_layers, n_train, width = x_tr.shape
    n_models = int(alpha_mat.shape[1])
    dev = x_tr.device
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    # w1 is (K, width, M, hidden) so view(K, width, M * hidden) is zero-copy.
    w1 = _init_linear((k_layers, width, n_models, hidden), width, gen, dev)
    b1 = torch.zeros(
        (k_layers, n_models, 1, hidden),
        dtype=torch.float32,
        device=dev,
        requires_grad=True,
    )
    w2 = _init_linear((k_layers, n_models, hidden, 1), hidden, gen, dev)
    b2 = torch.zeros(
        (k_layers, n_models, 1, 1),
        dtype=torch.float32,
        device=dev,
        requires_grad=True,
    )
    params = (w1, b1, w2, b2)
    m_axes = (2, 1, 1, 1)
    opt = torch.optim.Adam(params, lr=lr, fused=(dev.type == "cuda"))
    batch_size = _make_batch_size(
        n_train, max_batch=max_batch, min_batch=min_batch
    )
    n_steps = max(1, epochs * ((n_train + batch_size - 1) // batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps)
    # Explicit sample-size-invariant L2: (alpha / (2 * n_train)) * sum(W^2).
    l2_scale = alpha_mat / (2.0 * n_train)
    y_exp = y_tr.view(1, 1, n_train, 1)

    for _ in range(epochs):
        if batch_size >= n_train:
            batches: Sequence[torch.Tensor | None] = (None,)
        else:
            perm = torch.randperm(n_train, generator=gen, device=dev)
            batches = [
                perm[st : st + batch_size]
                for st in range(0, n_train, batch_size)
            ]
        for idx in batches:
            if idx is None:
                xb = x_tr
                yb = y_exp.expand(k_layers, n_models, -1, 1)
            else:
                xb = x_tr[:, idx, :]
                yb = y_exp[:, :, idx, :].expand(k_layers, n_models, -1, 1)
            b_len = xb.shape[1]
            h_lin = (
                torch.bmm(xb, w1.view(k_layers, width, n_models * hidden))
                .view(k_layers, b_len, n_models, hidden)
                .transpose(1, 2)
            )
            h = fn.relu(h_lin + b1)
            if dropout > 0.0:
                keep = (
                    torch.rand(h.shape, generator=gen, device=dev) >= dropout
                ).to(h.dtype)
                h = h * keep / (1.0 - dropout)
            logits = torch.matmul(h, w2) + b2
            bce = fn.binary_cross_entropy_with_logits(
                logits, yb, reduction="none"
            ).mean(dim=(2, 3))
            l2 = l2_scale * (
                (w1 * w1).sum(dim=(1, 3)) + (w2 * w2).sum(dim=(2, 3))
            )
            loss = (bce + l2).sum()
            opt.zero_grad(set_to_none=True)
            grads = torch.autograd.grad(loss, params)
            for p, g in zip(params, grads, strict=True):
                p.grad = g
            _clip_model_grads(params, m_axes, 5.0)
            opt.step()
            sched.step()

    def score_tensor(arr: torch.Tensor) -> NDArray[np.float64]:
        with torch.inference_mode():
            n_ev = arr.shape[1]
            h = fn.relu(
                torch.bmm(arr, w1.view(k_layers, width, n_models * hidden))
                .view(k_layers, n_ev, n_models, hidden)
                .transpose(1, 2)
                + b1
            )
            out = (torch.matmul(h, w2) + b2).squeeze(-1)
            return out.to(torch.float64).cpu().numpy()

    return score_tensor(x_tr), [score_tensor(ev) for ev in eval_tensors]


def _train_gated_mlp_one_pass(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    alpha_mat: torch.Tensor,
    eval_tensors: Sequence[torch.Tensor],
    *,
    n_readouts: int,
    bottleneck: int,
    dropout: float,
    epochs: int,
    lr: float,
    seed: int,
    max_batch: int = 1024,
    min_batch: int = 64,
) -> tuple[NDArray[np.float64], list[NDArray[np.float64]]]:
    """Trains `K * M` multiplicative readout-gated MLPs via fused `bmm`."""
    k_layers, n_train, width = x_tr.shape
    if width % n_readouts != 0:
        raise ValueError(
            f"width {width} is not divisible by n_readouts {n_readouts}"
        )
    d_read = width // n_readouts
    fused_dim = n_readouts * bottleneck
    n_models = int(alpha_mat.shape[1])
    dev = x_tr.device
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    # w_proj shaped (K, R_out, d_read, M, bottleneck) for zero-copy bmm.
    w_proj = _init_linear(
        (k_layers, n_readouts, d_read, n_models, bottleneck), d_read, gen, dev
    )
    b_proj = torch.zeros(
        (k_layers, n_models, 1, n_readouts, bottleneck),
        dtype=torch.float32,
        device=dev,
        requires_grad=True,
    )
    w_gate = _init_linear(
        (k_layers, n_models, fused_dim, n_readouts), fused_dim, gen, dev
    )
    b_gate = torch.zeros(
        (k_layers, n_models, 1, n_readouts),
        dtype=torch.float32,
        device=dev,
        requires_grad=True,
    )
    w_out = _init_linear(
        (k_layers, n_models, fused_dim, 1), fused_dim, gen, dev
    )
    b_out = torch.zeros(
        (k_layers, n_models, 1, 1),
        dtype=torch.float32,
        device=dev,
        requires_grad=True,
    )
    params = (w_proj, b_proj, w_gate, b_gate, w_out, b_out)
    m_axes = (3, 1, 1, 1, 1, 1)
    opt = torch.optim.Adam(params, lr=lr, fused=(dev.type == "cuda"))
    batch_size = _make_batch_size(
        n_train, max_batch=max_batch, min_batch=min_batch
    )
    n_steps = max(1, epochs * ((n_train + batch_size - 1) // batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps)
    l2_scale = alpha_mat / (2.0 * n_train)
    # Pre-transpose to (K, n_readouts, n_train, d_read) for contiguous bmm.
    x_km = (
        x_tr.view(k_layers, n_train, n_readouts, d_read)
        .permute(0, 2, 1, 3)
        .contiguous()
    )
    y_exp = y_tr.view(1, 1, n_train, 1)

    def forward(x_batch_km: torch.Tensor, *, train_mode: bool) -> torch.Tensor:
        b_len = x_batch_km.shape[2]
        x_flat_km = x_batch_km.reshape(k_layers * n_readouts, b_len, d_read)
        w_flat = w_proj.view(
            k_layers * n_readouts, d_read, n_models * bottleneck
        )
        proj = (
            torch.bmm(x_flat_km, w_flat)
            .view(k_layers, n_readouts, b_len, n_models, bottleneck)
            .permute(0, 3, 2, 1, 4)
        )
        h_bm = fn.relu(proj + b_proj)
        if train_mode and dropout > 0.0:
            keep = (
                torch.rand(h_bm.shape, generator=gen, device=dev) >= dropout
            ).to(h_bm.dtype)
            h_bm = h_bm * keep / (1.0 - dropout)
        h_flat = h_bm.reshape(k_layers, n_models, b_len, fused_dim)
        gates = torch.sigmoid(torch.matmul(h_flat, w_gate) + b_gate)
        gated = (h_bm * gates.unsqueeze(-1)).reshape(
            k_layers, n_models, b_len, fused_dim
        )
        return torch.matmul(gated, w_out) + b_out

    for _ in range(epochs):
        if batch_size >= n_train:
            batches: Sequence[torch.Tensor | None] = (None,)
        else:
            perm = torch.randperm(n_train, generator=gen, device=dev)
            batches = [
                perm[st : st + batch_size]
                for st in range(0, n_train, batch_size)
            ]
        for idx in batches:
            if idx is None:
                xb = x_km
                yb = y_exp.expand(k_layers, n_models, -1, 1)
            else:
                xb = x_km[:, :, idx, :]
                yb = y_exp[:, :, idx, :].expand(k_layers, n_models, -1, 1)
            logits = forward(xb, train_mode=True)
            bce = fn.binary_cross_entropy_with_logits(
                logits, yb, reduction="none"
            ).mean(dim=(2, 3))
            w_sq = (
                (w_proj * w_proj).sum(dim=(1, 2, 4))
                + (w_gate * w_gate).sum(dim=(2, 3))
                + (w_out * w_out).sum(dim=(2, 3))
            )
            loss = (bce + l2_scale * w_sq).sum()
            opt.zero_grad(set_to_none=True)
            grads = torch.autograd.grad(loss, params)
            for p, g in zip(params, grads, strict=True):
                p.grad = g
            _clip_model_grads(params, m_axes, 5.0)
            opt.step()
            sched.step()

    def score_tensor(arr: torch.Tensor) -> NDArray[np.float64]:
        with torch.inference_mode():
            n_ev = arr.shape[1]
            av = (
                arr.view(k_layers, n_ev, n_readouts, d_read)
                .permute(0, 2, 1, 3)
                .contiguous()
            )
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
            alpha_mat = torch.as_tensor(
                alpha_arr, dtype=torch.float32, device=dev
            )[:, None].expand(k_layers, n_repeats)
            tr_rep, ev_reps = _train_mlp_one_pass(
                x_t,
                y_t,
                alpha_mat,
                ev_ts,
                hidden=hidden,
                dropout=dropout,
                epochs=epochs,
                lr=lr,
                seed=seed,
            )
            if return_repeats:
                return tr_rep, ev_reps
            return tr_rep.mean(axis=1), [ev.mean(axis=1) for ev in ev_reps]

        n_alphas = int(alpha_arr.size)
        alpha_mat = (
            torch.as_tensor(alpha_arr, dtype=torch.float32, device=dev)
            .repeat_interleave(n_repeats)[None, :]
            .expand(k_layers, n_alphas * n_repeats)
        )
        tr_all, ev_alls = _train_mlp_one_pass(
            x_t,
            y_t,
            alpha_mat,
            ev_ts,
            hidden=hidden,
            dropout=dropout,
            epochs=epochs,
            lr=lr,
            seed=seed,
        )
        tr_4d = tr_all.reshape(k_layers, n_alphas, n_repeats, -1)
        ev_4ds = [
            ev.reshape(k_layers, n_alphas, n_repeats, -1) for ev in ev_alls
        ]
        if return_repeats:
            return tr_4d, ev_4ds
        return tr_4d.mean(axis=2), [ev.mean(axis=2) for ev in ev_4ds]


def _consistency_penalty(
    logits: torch.Tensor, gamma: torch.Tensor
) -> torch.Tensor:
    """Returns the I2 V-cons penalty (prereg 5.4) per model.

    Args:
        logits: Training-pass logits `s(i, a)` shaped `(..., B, K)`: `B` texts
            of the batch by their `K` renderings.
        gamma: Penalty weights broadcastable to the leading `(...)` shape.

    Returns:
        `gamma * sum_i sum_a e(i, a)^2 / (B (K - 1))`, where `e` is the logit
        centred per rendering over the batch, then per text over renderings.
    """
    n_texts, n_renderings = logits.shape[-2], logits.shape[-1]
    centred = logits - logits.mean(dim=-2, keepdim=True)
    resid = centred - centred.mean(dim=-1, keepdim=True)
    sq_sum = (resid * resid).sum(dim=(-2, -1))
    return gamma * sq_sum / (n_texts * (n_renderings - 1))


def _consistency_batch_texts(n_texts: int, n_renderings: int) -> int:
    """Returns `B`: the 5.2 batch of `n K` rows divided by `K`, at least 2."""
    rows = _make_batch_size(n_texts * n_renderings)
    return max(2, rows // n_renderings)


def _rows_by_text(
    text_ids: Indices, rendering_ids: Indices, y_np: Indices
) -> NDArray[np.int64]:
    """Maps rows to a `(n_texts, K)` grid, renderings in sorted id order.

    Raises:
        ValueError: If a text misses or repeats a rendering, if fewer than 2
            texts or 2 renderings are given, or if a text mixes labels.
    """
    t_np = np.asarray(text_ids)
    a_np = np.asarray(rendering_ids)
    n_rows = y_np.shape[0]
    if t_np.shape != (n_rows,) or a_np.shape != (n_rows,):
        raise ValueError(
            f"text_ids and rendering_ids must have shape ({n_rows},)"
        )
    _, t_idx = np.unique(t_np, return_inverse=True)
    _, a_idx = np.unique(a_np, return_inverse=True)
    n_texts = int(t_idx.max()) + 1
    n_renderings = int(a_idx.max()) + 1
    if n_texts < 2 or n_renderings < 2:
        raise ValueError("V-cons needs at least 2 texts and 2 renderings")
    grid = np.full((n_texts, n_renderings), -1, dtype=np.int64)
    grid[t_idx, a_idx] = np.arange(n_rows, dtype=np.int64)
    if n_rows != n_texts * n_renderings or (grid < 0).any():
        raise ValueError("every text must hold every rendering exactly once")
    if (y_np[grid] != y_np[grid[:, :1]]).any():
        raise ValueError("every rendering of a text must share its label")
    return grid


def _text_row_batches(
    grid: torch.Tensor, batch_texts: int, gen: torch.Generator
) -> list[torch.Tensor]:
    """Splits the `(n_texts, K)` row grid into shuffled whole-text batches."""
    n_texts = grid.shape[0]
    if batch_texts >= n_texts:
        return [grid]
    perm = torch.randperm(n_texts, generator=gen, device=grid.device)
    return [
        grid[perm[st : st + batch_texts]]
        for st in range(0, n_texts, batch_texts)
    ]


def _train_consistency_mlp_one_pass(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    grid: torch.Tensor,
    alpha_mat: torch.Tensor,
    gamma_mat: torch.Tensor,
    eval_tensors: Sequence[torch.Tensor],
    *,
    hidden: int,
    dropout: float,
    epochs: int,
    lr: float,
    seed: int,
) -> tuple[NDArray[np.float64], list[NDArray[np.float64]]]:
    """Trains `K * M` V-cons MLPs on whole-text batches via `torch.bmm`.

    Initialization, dropout, optimizer, schedule, L2 and clipping follow
    `_train_mlp_one_pass`; only the batching and the added penalty differ.
    """
    k_layers, n_train, width = x_tr.shape
    n_models = int(alpha_mat.shape[1])
    n_texts, n_renderings = grid.shape
    dev = x_tr.device
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    w1 = _init_linear((k_layers, width, n_models, hidden), width, gen, dev)
    b1 = torch.zeros(
        (k_layers, n_models, 1, hidden),
        dtype=torch.float32,
        device=dev,
        requires_grad=True,
    )
    w2 = _init_linear((k_layers, n_models, hidden, 1), hidden, gen, dev)
    b2 = torch.zeros(
        (k_layers, n_models, 1, 1),
        dtype=torch.float32,
        device=dev,
        requires_grad=True,
    )
    params = (w1, b1, w2, b2)
    m_axes = (2, 1, 1, 1)
    opt = torch.optim.Adam(params, lr=lr, fused=(dev.type == "cuda"))
    batch_texts = _consistency_batch_texts(n_texts, n_renderings)
    n_steps = max(1, epochs * ((n_texts + batch_texts - 1) // batch_texts))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps)
    l2_scale = alpha_mat / (2.0 * n_train)
    y_exp = y_tr.view(1, 1, n_train, 1)

    for _ in range(epochs):
        for rows in _text_row_batches(grid, batch_texts, gen):
            b_texts = rows.shape[0]
            idx = rows.reshape(-1)
            xb = x_tr[:, idx, :]
            yb = y_exp[:, :, idx, :].expand(k_layers, n_models, -1, 1)
            b_len = xb.shape[1]
            h_lin = (
                torch.bmm(xb, w1.view(k_layers, width, n_models * hidden))
                .view(k_layers, b_len, n_models, hidden)
                .transpose(1, 2)
            )
            h = fn.relu(h_lin + b1)
            if dropout > 0.0:
                keep = (
                    torch.rand(h.shape, generator=gen, device=dev) >= dropout
                ).to(h.dtype)
                h = h * keep / (1.0 - dropout)
            logits = torch.matmul(h, w2) + b2
            bce = fn.binary_cross_entropy_with_logits(
                logits, yb, reduction="none"
            ).mean(dim=(2, 3))
            l2 = l2_scale * (
                (w1 * w1).sum(dim=(1, 3)) + (w2 * w2).sum(dim=(2, 3))
            )
            penalty = _consistency_penalty(
                logits.view(k_layers, n_models, b_texts, n_renderings),
                gamma_mat,
            )
            loss = (bce + l2 + penalty).sum()
            opt.zero_grad(set_to_none=True)
            grads = torch.autograd.grad(loss, params)
            for p, g in zip(params, grads, strict=True):
                p.grad = g
            _clip_model_grads(params, m_axes, 5.0)
            opt.step()
            sched.step()

    def score_tensor(arr: torch.Tensor) -> NDArray[np.float64]:
        with torch.inference_mode():
            n_ev = arr.shape[1]
            h = fn.relu(
                torch.bmm(arr, w1.view(k_layers, width, n_models * hidden))
                .view(k_layers, n_ev, n_models, hidden)
                .transpose(1, 2)
                + b1
            )
            out = (torch.matmul(h, w2) + b2).squeeze(-1)
            return out.to(torch.float64).cpu().numpy()

    return score_tensor(x_tr), [score_tensor(ev) for ev in eval_tensors]


def fit_batched_consistency_mlp(
    train_x: FloatArray,
    labels: Indices,
    alphas: Sequence[float] | FloatArray,
    gammas: Sequence[float] | FloatArray,
    *,
    text_ids: Indices,
    rendering_ids: Indices,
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
    """Fits the I2 V-cons scorers: `fit_batched_mlp` plus a consistency term.

    Mini-batches hold whole texts with all their renderings (prereg 5.4), and
    the loss of each network adds `_consistency_penalty` to the mean
    cross-entropy and the `(alpha / (2r)) * ||W||^2` L2 of `fit_batched_mlp`.
    Each layer keeps its own `alpha` (the one R selected).

    Args:
        train_x: Training features `(L, n_rows, d)`, rows in any order.
        labels: Binary labels `(n_rows,)`, equal across a text's renderings.
        alphas: Positive L2 penalties, one per layer `(L,)`.
        gammas: Non-negative penalty weights; a grid of length `G` when
            `per_layer=False` or one per layer `(L,)` when `per_layer=True`.
        text_ids: Text of each row `(n_rows,)`.
        rendering_ids: Rendering of each row `(n_rows,)`; every text must hold
            every rendering exactly once.
        eval_x: Optional evaluation arrays `(L, n_eval, d)`.
        hidden: Hidden layer width.
        dropout: Hidden dropout probability.
        n_repeats: Random initializations averaged per model.
        epochs: Training epochs.
        lr: Initial Adam learning rate (cosine decayed).
        seed: Base random seed.
        per_layer: Use one `gamma` per layer instead of a grid.
        device: Torch device (`"cpu"`, `"cuda"`, or `"auto"`).
        return_repeats: Keep the repeat axis (before `n`) instead of averaging.

    Returns:
        `(train_logits, eval_logits_list)`, shaped `(L, G, n)` for a grid or
        `(L, n)` per layer, averaged over repeats (unless `return_repeats`).

    Raises:
        ValueError: On malformed features, labels, penalties or row grid.
    """
    tr_np, y_np, alpha_arr = _validate_batched_inputs(
        train_x, labels, alphas, per_layer=True
    )
    k_layers = tr_np.shape[0]
    gamma_arr = np.asarray(gammas, dtype=np.float64)
    if gamma_arr.ndim != 1 or gamma_arr.size == 0 or not (gamma_arr >= 0).all():
        raise ValueError("gammas must be non-negative 1D values")
    if per_layer and gamma_arr.size != k_layers:
        raise ValueError(
            f"per_layer=True expects {k_layers} gammas, got {gamma_arr.size}"
        )
    grid_np = _rows_by_text(text_ids, rendering_ids, y_np)
    n_gammas = 1 if per_layer else int(gamma_arr.size)
    n_models = n_gammas * n_repeats
    dev = _resolve_device(device)
    with _matmul_precision_guard(dev):
        x_t = torch.as_tensor(tr_np, dtype=torch.float32, device=dev)
        y_t = torch.as_tensor(y_np, dtype=torch.float32, device=dev)
        ev_ts = [
            torch.as_tensor(np.asarray(ev), dtype=torch.float32, device=dev)
            for ev in eval_x
        ]
        alpha_mat = torch.as_tensor(alpha_arr, dtype=torch.float32, device=dev)[
            :, None
        ].expand(k_layers, n_models)
        gamma_t = torch.as_tensor(gamma_arr, dtype=torch.float32, device=dev)
        if per_layer:
            gamma_mat = gamma_t[:, None].expand(k_layers, n_models)
        else:
            gamma_mat = gamma_t.repeat_interleave(n_repeats)[None, :].expand(
                k_layers, n_models
            )
        tr_all, ev_alls = _train_consistency_mlp_one_pass(
            x_t,
            y_t,
            torch.as_tensor(grid_np, device=dev),
            alpha_mat,
            gamma_mat,
            ev_ts,
            hidden=hidden,
            dropout=dropout,
            epochs=epochs,
            lr=lr,
            seed=seed,
        )
    tr_4d = tr_all.reshape(k_layers, n_gammas, n_repeats, -1)
    ev_4ds = [ev.reshape(k_layers, n_gammas, n_repeats, -1) for ev in ev_alls]
    if per_layer:
        tr_4d = tr_4d[:, 0]
        ev_4ds = [ev[:, 0] for ev in ev_4ds]
    if return_repeats:
        return tr_4d, ev_4ds
    axis = 1 if per_layer else 2
    return tr_4d.mean(axis=axis), [ev.mean(axis=axis) for ev in ev_4ds]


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
            alpha_mat = torch.as_tensor(
                alpha_arr, dtype=torch.float32, device=dev
            )[:, None].expand(k_layers, n_repeats)
            tr_rep, ev_reps = _train_gated_mlp_one_pass(
                x_t,
                y_t,
                alpha_mat,
                ev_ts,
                n_readouts=n_readouts,
                bottleneck=bottleneck,
                dropout=dropout,
                epochs=epochs,
                lr=lr,
                seed=seed,
            )
            if return_repeats:
                return tr_rep, ev_reps
            return tr_rep.mean(axis=1), [ev.mean(axis=1) for ev in ev_reps]

        n_alphas = int(alpha_arr.size)
        alpha_mat = (
            torch.as_tensor(alpha_arr, dtype=torch.float32, device=dev)
            .repeat_interleave(n_repeats)[None, :]
            .expand(k_layers, n_alphas * n_repeats)
        )
        tr_all, ev_alls = _train_gated_mlp_one_pass(
            x_t,
            y_t,
            alpha_mat,
            ev_ts,
            n_readouts=n_readouts,
            bottleneck=bottleneck,
            dropout=dropout,
            epochs=epochs,
            lr=lr,
            seed=seed,
        )
        tr_4d = tr_all.reshape(k_layers, n_alphas, n_repeats, -1)
        ev_4ds = [
            ev.reshape(k_layers, n_alphas, n_repeats, -1) for ev in ev_alls
        ]
        if return_repeats:
            return tr_4d, ev_4ds
        return tr_4d.mean(axis=2), [ev.mean(axis=2) for ev in ev_4ds]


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

    Batches all `len(alphas) * n_repeats` small MLPs in one full-batch tensor
    pass so Stage-2 tuning incurs negligible kernel-launch overhead.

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
    n_train, _ = oof_np.shape
    y_np = _check_labels_binary(labels, n_train)
    alpha_arr = np.asarray(alphas, dtype=np.float64)
    if alpha_arr.ndim != 1 or alpha_arr.size == 0 or not (alpha_arr > 0).all():
        raise ValueError("alphas must be positive 1D values")

    n_alphas = int(alpha_arr.size)
    dev = _resolve_device(device)
    with _matmul_precision_guard(dev):
        x_t = torch.as_tensor(
            oof_np, dtype=torch.float32, device=dev
        ).unsqueeze(0)
        y_t = torch.as_tensor(y_np, dtype=torch.float32, device=dev)
        ev_ts = [
            torch.as_tensor(
                np.asarray(ev, dtype=np.float32), device=dev
            ).unsqueeze(0)
            for ev in eval_x
        ]
        alpha_mat = (
            torch.as_tensor(alpha_arr, dtype=torch.float32, device=dev)
            .repeat_interleave(n_repeats)
            .unsqueeze(0)
        )
        tr_all, ev_alls = _train_mlp_one_pass(
            x_t,
            y_t,
            alpha_mat,
            ev_ts,
            hidden=hidden,
            dropout=dropout,
            epochs=epochs,
            lr=lr,
            seed=seed,
            max_batch=1024,
            min_batch=32,
        )
    tr_3d = tr_all[0].reshape(n_alphas, n_repeats, -1)
    ev_3ds = [ev[0].reshape(n_alphas, n_repeats, -1) for ev in ev_alls]
    return tr_3d.mean(axis=1), [ev.mean(axis=1) for ev in ev_3ds]
