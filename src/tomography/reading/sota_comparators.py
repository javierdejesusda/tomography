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
import math
import os
from pathlib import Path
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
from tomography.reading.dmlt_orth import SCORE_CHUNK_ITEMS
from tomography.reading.dmlt_orth import SLACK
from tomography.reading.dmlt_orth import Float32Array
from tomography.reading.dmlt_orth import Float64Array
from tomography.reading.dmlt_orth import Float64Scratch
from tomography.reading.dmlt_orth import FloatArray
from tomography.reading.dmlt_orth import IntArray
from tomography.reading.dmlt_orth import LayerStandardizer
from tomography.reading.dmlt_orth import OrthogonalBasis
from tomography.reading.dmlt_orth import TokenSequences
from tomography.reading.dmlt_orth import _resolve_device_layer_chunk
from tomography.reading.dmlt_orth import check_fold_standardizers
from tomography.reading.dmlt_orth import check_standardizer_shape
from tomography.reading.dmlt_orth import fit_clean_standardizer
from tomography.reading.dmlt_orth import fit_fold_standardizers
from tomography.reading.dmlt_orth import fit_l2_logistic_weights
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
SINGLE_LAYER_CHUNK = 256
EFC_CHUNK = 64
EMA_CHUNK = 32
# Fixed byte budget for padded, standardized training and selection chunks
# that one probe layer keeps on its device and replays across every epoch and
# lambda trained on that layer, instead of padding and uploading them again
# for each epoch and lambda. Sized for an NVIDIA L4 (24 GB): leaves room for
# the float32 model (about 2.4 GB) and the per-chunk autograd working set
# while holding all 6-layer EFC chunks at N = 256 (8 GB) plus selection
# chunks (2.2 GB), and caching twice as many 28-layer EMA chunks. Chunks that
# would exceed the budget are reloaded every epoch exactly as before. A
# constant on purpose: outputs and memory use never depend on live free
# memory.
PROBE_CHUNK_CACHE_BYTES = 12 * 1024**3
# A non-empty `PROBE_DEVICE_CACHE_ENV` environment variable (whole bytes)
# overrides the device budget above per machine, e.g. to use more of a
# 48 GB GPU. The train and selection caches of a fit share it.
PROBE_DEVICE_CACHE_ENV = "TOMOGRAPHY_PROBE_DEVICE_CACHE_BYTES"
# Host RAM tier below the device budget above. Chunks that do not fit on the
# device keep only their standardized valid rows `x[mask]` (plus mask and
# lengths) in host RAM, so later epochs rebuild them with `zeros` and one
# masked copy instead of re-reading the training memmap. Readers whose train
# set exceeds host RAM (N = 2048 aug draws, 211 GB) otherwise thrash the page
# cache on every epoch (EMA-Max: 50 sweeps of all layers; FAR-EFC: 150 sweeps
# of 6 layers). None sizes the tier to `PROBE_HOST_CACHE_RAM_FRACTION` of the
# RAM limit (the lower of physical RAM and the container's cgroup memory
# limit: static per machine type, never live free memory), capped at
# `PROBE_HOST_CACHE_MAX_BYTES` so a large shared host is not monopolized; an
# int fixes it in bytes. A non-empty `PROBE_HOST_CACHE_ENV` environment
# variable (whole bytes, 0 disables the tier) overrides both, so an operator
# can size the tier per machine without a code change. Outputs never depend
# on any of these values.
PROBE_HOST_CACHE_BYTES: int | None = None
PROBE_HOST_CACHE_RAM_FRACTION = 0.4
PROBE_HOST_CACHE_MAX_BYTES = 32 * 1024**3
PROBE_HOST_CACHE_ENV = "TOMOGRAPHY_PROBE_HOST_CACHE_BYTES"
# The cgroup mount and this process's cgroup membership. A container with its
# own cgroup namespace sees its limit at the mount root; a process without one
# (a systemd session or a batch job's slice) has it on its own cgroup or an
# ancestor, so the limit files of every level count.
_CGROUP_ROOT = Path("/sys/fs/cgroup")
_PROC_SELF_CGROUP = Path("/proc/self/cgroup")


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
        predict_fn: Optional lightweight CPU-backed sequence scorer.
        predict_text_fn: Optional raw-text scorer (for `tfidf`).
    """

    name: str
    criterion: float
    select_scores: Float64Array
    report_scores: list[Float64Array]
    params: Mapping[str, Any]
    layer_weights: Float64Array | None = None
    predict_fn: Callable[[TokenSequences], Float64Array] | None = None
    predict_text_fn: Callable[[Sequence[str]], Float64Array] | None = None

    def score_sequences(self, seqs: TokenSequences) -> Float64Array:
        """Scores raw token sequences using the fitted comparator.

        Args:
            seqs: Raw token sequences.

        Returns:
            Float64 score array of shape `(seqs.n_items,)`.

        Raises:
            ValueError: If this comparator does not score token sequences.
        """
        if self.predict_fn is None:
            raise ValueError(
                f"comparator {self.name!r} does not score token sequences"
            )
        return np.asarray(self.predict_fn(seqs), dtype=np.float64)

    def score_texts(self, texts: Sequence[str]) -> Float64Array:
        """Scores raw strings using the fitted text comparator.

        Args:
            texts: Raw input strings.

        Returns:
            Float64 score array of shape `(len(texts),)`.

        Raises:
            ValueError: If this comparator does not score raw texts.
        """
        if self.predict_text_fn is None:
            raise ValueError(
                f"comparator {self.name!r} does not score raw texts"
            )
        return np.asarray(self.predict_text_fn(texts), dtype=np.float64)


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


def _fit_clean_standardizer(
    train_seqs: TokenSequences, n_train_renderings: int
) -> LayerStandardizer:
    return fit_clean_standardizer(train_seqs, n_train_renderings)


def _validate_standardizer(
    std: LayerStandardizer, n_layers: int, d_model: int
) -> LayerStandardizer:
    check_standardizer_shape(std, n_layers, d_model)
    return std


def _validate_layer_offset(
    layer_offset: int, train_layers: int, select_layers: int
) -> None:
    if layer_offset < 0:
        raise ValueError(f"layer_offset must be >= 0, got {layer_offset}")
    if layer_offset + train_layers > select_layers:
        raise ValueError(
            f"layer_offset ({layer_offset}) + train_seqs.n_layers "
            f"({train_layers}) exceeds select_seqs.n_layers ({select_layers})"
        )


def merge_single_layer_fits(fits: Sequence[ComparatorFit]) -> ComparatorFit:
    """Selects the winning single-layer `ComparatorFit` across layer shards.

    Breaks ties identically to the monolithic single-layer search: highest
    `criterion` (within `SLACK`), then largest `params["lambda"]` (within
    `SLACK`), then smallest `params["layer"]`.

    Args:
        fits: Non-empty sequence of per-shard `ComparatorFit` objects.

    Returns:
        Winning `ComparatorFit`.

    Raises:
        ValueError: If `fits` is empty.
    """
    if not fits:
        raise ValueError("fits must be non-empty")
    best = fits[0]
    best_crit = float(best.criterion)
    best_lam = float(best.params.get("lambda", 0.0))
    best_layer = int(best.params.get("layer", 0))
    for cand in fits[1:]:
        c_crit = float(cand.criterion)
        c_lam = float(cand.params.get("lambda", 0.0))
        c_layer = int(cand.params.get("layer", 0))
        better = c_crit > best_crit + SLACK
        tied_crit = abs(c_crit - best_crit) <= SLACK
        better_tie = tied_crit and (
            (c_lam > best_lam + SLACK)
            or (abs(c_lam - best_lam) <= SLACK and c_layer < best_layer)
        )
        if better or better_tie:
            best = cand
            best_crit = c_crit
            best_lam = c_lam
            best_layer = c_layer
    return best


def _transform_array_inplace(
    std: LayerStandardizer, arr: Float64Array
) -> Float64Array:
    """Standardizes `(L, ..., d)` float64 activations in place per layer."""
    if arr.dtype != np.float64:
        raise ValueError(f"arr must be float64, got {arr.dtype}")
    if arr.ndim < 2 or arr.shape[0] != std.mean.shape[0]:
        raise ValueError(
            f"arr shape {arr.shape} disagrees with {std.mean.shape[0]} layers"
        )
    extra = (1,) * (arr.ndim - 2)
    for layer in range(arr.shape[0]):
        arr[layer] -= std.mean[layer].reshape(*extra, std.mean.shape[1])
        arr[layer] /= std.rms[layer]
    return arr


def _project_array_inplace(
    basis: OrthogonalBasis, arr: Float64Array
) -> Float64Array:
    """Projects out `Q_l` in place per layer on `(L, ..., d)` float64."""
    if arr.dtype != np.float64:
        raise ValueError(f"arr must be float64, got {arr.dtype}")
    if arr.ndim < 2 or arr.shape[0] != basis.n_layers:
        raise ValueError(
            f"arr shape {arr.shape} disagrees with {basis.n_layers} layers"
        )
    for layer, q in enumerate(basis.bases):
        if q.shape[1] > 0:
            arr[layer] -= (arr[layer] @ q) @ q.T
    return arr


def _standardize_last_tokens(
    train_seqs: TokenSequences,
    select_seqs: TokenSequences,
    n_train_renderings: int,
    basis: OrthogonalBasis | None = None,
    *,
    return_raw: bool = False,
    standardizer: LayerStandardizer | None = None,
) -> tuple[LayerStandardizer, Float32Array | None, Float64Array, Float64Array]:
    """Fits clean standardizer and returns standardized last tokens only."""
    std = (
        _fit_clean_standardizer(train_seqs, n_train_renderings)
        if standardizer is None
        else _validate_standardizer(
            standardizer, train_seqs.n_layers, train_seqs.d_model
        )
    )
    raw_tr_last: Float32Array | None
    if return_raw:
        raw_tr_last = train_seqs.last_tokens_f32()
        tr_last = np.array(raw_tr_last, dtype=np.float64)
    else:
        raw_tr_last = None
        tr_last = train_seqs.last_tokens()
    _transform_array_inplace(std, tr_last)
    sel_last = _transform_array_inplace(std, select_seqs.last_tokens())
    if basis is not None:
        _project_array_inplace(basis, tr_last)
        _project_array_inplace(basis, sel_last)
    return std, raw_tr_last, tr_last, sel_last


def _fold_single_layer(
    std: LayerStandardizer,
    basis: OrthogonalBasis | None,
    layer: int,
    weight: Float64Array,
    bias: float,
) -> tuple[Float64Array, float]:
    """Folds standardizer and optional `Q_l^perp` into raw `(w_raw, b_raw)`."""
    w_l = np.asarray(weight, dtype=np.float64)
    if basis is not None and basis.bases[layer].shape[1] > 0:
        q = basis.bases[layer]
        w_l = w_l - q @ (q.T @ w_l)
    w_raw = np.asarray(w_l / std.rms[layer], dtype=np.float64)
    b_raw = float(bias - float(std.mean[layer] @ w_raw))
    return w_raw, b_raw


def _chunk_lengths_and_mask(
    seqs: TokenSequences, start: int, end: int
) -> tuple[IntArray, np.ndarray]:
    """Returns int64 lengths `(B,)` and the bool padding mask `(B, T_max)`.

    The mask is True exactly at `(i, t)` with `t < lengths[i]`. Its True
    entries in row-major order enumerate the contiguous token rows
    `offsets[start]:offsets[end]` in storage order, so `x[mask] = rows` is the
    same pure copy as filling each item's prefix one sequence at a time.

    Args:
        seqs: Token sequences.
        start: First item index (inclusive).
        end: Last item index (exclusive).

    Returns:
        Tuple `(lengths, mask)`.
    """
    lengths = seqs.offsets[start + 1 : end + 1] - seqs.offsets[start:end]
    t_max = int(lengths.max())
    mask_np = np.arange(t_max)[None, :] < lengths[:, None]
    return lengths, mask_np


ChunkTensors = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def _physical_ram_bytes() -> int | None:
    """Returns total physical RAM in bytes, or None when unavailable."""
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        return None
    if pages <= 0 or page_size <= 0:
        return None
    return int(pages) * int(page_size)


def _cgroup_memory_limit_files() -> list[Path]:
    """Lists the memory limit files of this process's cgroups.

    Returns:
        The v2 and v1 files at the mount root, then those of the process's
        own cgroup and each ancestor named in `_PROC_SELF_CGROUP`. Paths
        that leave the cgroup namespace (`..`) are skipped.
    """
    v1_root = _CGROUP_ROOT / "memory"
    files = [_CGROUP_ROOT / "memory.max", v1_root / "memory.limit_in_bytes"]
    try:
        lines = _PROC_SELF_CGROUP.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return files
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        _, controllers, rel = parts
        if not controllers:
            base, name = _CGROUP_ROOT, "memory.max"
        elif "memory" in controllers.split(","):
            base, name = v1_root, "memory.limit_in_bytes"
        else:
            continue
        segs = [seg for seg in rel.split("/") if seg]
        if ".." in segs:
            continue
        files.extend(
            base.joinpath(*segs[:depth]) / name
            for depth in range(len(segs), 0, -1)
        )
    return files


def _cgroup_memory_limit_bytes() -> int | None:
    """Returns the tightest cgroup memory limit in bytes, or None if unset."""
    limits: list[int] = []
    for path in _cgroup_memory_limit_files():
        try:
            raw = path.read_text(encoding="ascii").strip()
        except (OSError, UnicodeDecodeError):
            continue
        if raw.isascii() and raw.isdigit() and int(raw) > 0:
            limits.append(int(raw))
    return min(limits) if limits else None


def _ram_limit_bytes() -> int | None:
    """Returns the RAM this process may use, or None when unknown.

    Containers report the host's RAM to `os.sysconf`, so a lower cgroup
    memory limit wins over physical RAM.
    """
    known = [
        b
        for b in (_physical_ram_bytes(), _cgroup_memory_limit_bytes())
        if b is not None
    ]
    return min(known) if known else None


def env_bytes(name: str) -> int | None:
    """Returns the byte count in environment variable `name`, or None.

    Args:
        name: Environment variable holding a whole number of bytes.

    Returns:
        The value, or None when the variable is unset or blank.

    Raises:
        ValueError: If the value is not a non-negative whole number.
    """
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    if not (raw.isascii() and raw.isdigit()):
        raise ValueError(
            f"{name} must be a non-negative whole number of bytes, got {raw!r}"
        )
    return int(raw)


def device_cache_budget() -> int:
    """Returns the device-tier byte budget of a new `_EpochChunkCache`.

    Returns:
        The `PROBE_DEVICE_CACHE_ENV` override when set, else
        `PROBE_CHUNK_CACHE_BYTES`.

    Raises:
        ValueError: If the environment override is malformed.
    """
    env = env_bytes(PROBE_DEVICE_CACHE_ENV)
    if env is not None:
        return env
    return max(0, int(PROBE_CHUNK_CACHE_BYTES))


def host_cache_budget() -> int:
    """Returns the host-tier byte budget of a new `_EpochChunkCache`.

    Returns:
        The `PROBE_HOST_CACHE_ENV` override when set, else
        `PROBE_HOST_CACHE_BYTES` when set, else
        `PROBE_HOST_CACHE_RAM_FRACTION` of the RAM limit capped at
        `PROBE_HOST_CACHE_MAX_BYTES`, else 0.

    Raises:
        ValueError: If the environment override is malformed.
    """
    env = env_bytes(PROBE_HOST_CACHE_ENV)
    if env is not None:
        return env
    if PROBE_HOST_CACHE_BYTES is not None:
        return max(0, int(PROBE_HOST_CACHE_BYTES))
    ram = _ram_limit_bytes()
    if ram is None:
        return 0
    share = int(ram * PROBE_HOST_CACHE_RAM_FRACTION)
    return max(0, min(share, PROBE_HOST_CACHE_MAX_BYTES))


def _plus_zero_padded(x: torch.Tensor, mask: torch.Tensor) -> bool:
    """Returns True when every padding entry of `x` is exactly `+0.0`."""
    if (
        mask.dtype != torch.bool
        or x.dim() < 2
        or tuple(x.shape[:2]) != tuple(mask.shape)
        or not x.is_floating_point()
    ):
        return False
    pad = x[~mask]
    if pad.numel() == 0:
        return True
    return not bool(((pad != 0) | torch.signbit(pad)).any())


class _EpochChunkCache:
    """Builds each training chunk once and replays it on later requests.

    Wraps a deterministic `(start, end) -> (x, mask, lengths)` loader. The
    first request for a chunk runs the loader; the result is kept while the
    running total of kept bytes stays within `budget` (defaulting to
    `device_cache_budget()`, read when the cache is created), and later
    requests for that chunk return the same tensors. A chunk that does not
    fit the device budget keeps its valid rows `x[mask]`, mask, and lengths in
    host RAM while they fit `host_budget` (less the device tier's bytes when
    the chunks live on the CPU, where both tiers use host RAM); later
    requests rebuild it as
    `zeros` plus one masked copy, which is bit-identical whenever every
    padding entry is `+0.0` (checked before storing). Remaining chunks are
    reloaded on every request, which is the behavior without a cache.
    Callers must not mutate returned tensors.
    """

    def __init__(
        self,
        loader: Callable[[int, int], ChunkTensors],
        *,
        budget: int | None = None,
        host_budget: int | None = None,
    ) -> None:
        """Creates an empty cache over `loader`.

        Args:
            loader: Deterministic chunk loader returning fresh tensors.
            budget: Optional explicit device byte budget. Defaults to
                `device_cache_budget()`.
            host_budget: Optional explicit host-tier byte budget. Defaults
                to `host_cache_budget()`.
        """
        self._loader = loader
        self._budget = (
            device_cache_budget() if budget is None else max(0, int(budget))
        )
        self._host_budget = (
            host_cache_budget()
            if host_budget is None
            else max(0, int(host_budget))
        )
        self._used = 0
        self._host_used = 0
        self._chunks: dict[tuple[int, int], ChunkTensors] = {}
        # Chunks the host tier refused. The loader is deterministic and the
        # tier never frees bytes, so a refusal is final and the chunk is not
        # scanned again.
        self._host_refused: set[tuple[int, int]] = set()
        self._host: dict[
            tuple[int, int],
            tuple[
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                tuple[int, ...],
                torch.dtype,
                torch.device,
            ],
        ] = {}

    @property
    def budget(self) -> int:
        """Device-tier byte budget fixed when the cache was created."""
        return self._budget

    @property
    def used_bytes(self) -> int:
        """Total bytes currently held in the device tier."""
        return self._used

    @property
    def host_used_bytes(self) -> int:
        """Total bytes currently held in the host tier."""
        return self._host_used

    def _store_host(self, key: tuple[int, int], chunk: ChunkTensors) -> None:
        x, mask, lengths = chunk
        budget = self._host_budget
        if x.device.type == "cpu":
            budget -= self._used
        if self._host_used >= budget or key in self._host_refused:
            return
        # Exactly `rows.nbytes + mask.nbytes + lengths.nbytes` for a valid
        # chunk, known before anything is copied off the device.
        n_bytes = (
            int(mask.sum()) * math.prod(x.shape[2:]) * x.element_size()
            + mask.nbytes
            + lengths.nbytes
        )
        if self._host_used + n_bytes > budget:
            self._host_refused.add(key)
            return
        # Checks and gathers a host copy, so a store takes no device memory
        # beyond the chunk itself.
        x_host = x.detach().cpu()
        mask_host = mask.detach().cpu()
        if not _plus_zero_padded(x_host, mask_host):
            self._host_refused.add(key)
            return
        rows = x_host[mask_host]
        self._host[key] = (
            rows,
            mask_host.clone(),
            lengths.detach().cpu().clone(),
            tuple(int(s) for s in x.shape),
            x.dtype,
            x.device,
        )
        self._host_used += n_bytes

    def _rebuild(self, key: tuple[int, int]) -> ChunkTensors:
        rows, mask, lengths, shape, dtype, dev = self._host[key]
        m_t = mask.to(device=dev)
        x_t = torch.zeros(shape, dtype=dtype, device=dev)
        x_t[m_t] = rows.to(device=dev)
        return x_t, m_t, lengths.to(device=dev)

    def __call__(self, start: int, end: int) -> ChunkTensors:
        """Returns the chunk for items `[start:end]`, loading it if needed.

        Args:
            start: First item index (inclusive).
            end: Last item index (exclusive).

        Returns:
            Tuple `(x, mask, lengths)` as returned by the wrapped loader.
        """
        key = (start, end)
        hit = self._chunks.get(key)
        if hit is not None:
            return hit
        if key in self._host:
            return self._rebuild(key)
        chunk = self._loader(start, end)
        n_bytes = sum(t.nbytes for t in chunk)
        if self._used + n_bytes <= self._budget:
            self._chunks[key] = chunk
            self._used += n_bytes
        else:
            self._store_host(key, chunk)
        return chunk


class _PinnedStagingBuffer:
    """Reusable pinned host float32 buffer for unpadded CUDA chunk uploads."""

    _MAX_CAP_ELEMS = (512 * 1024**2) // 4

    def __init__(self) -> None:
        self._buf: torch.Tensor | None = None

    def stage_single_layer(
        self,
        seqs: TokenSequences,
        layer: int,
        tok_a: int,
        tok_b: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Uploads unpadded `(n_tok, d)` rows to `device` via pinned memory."""
        n_tok = tok_b - tok_a
        d_model = seqs.d_model
        n_elems = n_tok * d_model
        src = seqs.data[layer, tok_a:tok_b, :]
        if n_elems == 0 or n_elems > self._MAX_CAP_ELEMS:
            return torch.as_tensor(src, dtype=torch.float32, device=device)
        if self._buf is None or self._buf.numel() < n_elems:
            self._buf = torch.empty(
                n_elems, dtype=torch.float32, pin_memory=True
            )
        view = self._buf[:n_elems].view(n_tok, d_model)
        view.numpy()[:] = src
        return view.to(device=device, non_blocking=False)

    def stage_selected_layers(
        self,
        seqs: TokenSequences,
        layer_indices: Sequence[int],
        tok_a: int,
        tok_b: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Uploads unpadded `(k_sel, n_tok, d)` rows to `device`."""
        k_sel = len(layer_indices)
        n_tok = tok_b - tok_a
        d_model = seqs.d_model
        n_elems = k_sel * n_tok * d_model
        if n_elems == 0 or n_elems > self._MAX_CAP_ELEMS:
            raw_np = np.empty((k_sel, n_tok, d_model), dtype=np.float32)
            for j, layer in enumerate(layer_indices):
                raw_np[j] = seqs.data[layer, tok_a:tok_b, :]
            return torch.as_tensor(raw_np, dtype=torch.float32, device=device)
        if self._buf is None or self._buf.numel() < n_elems:
            self._buf = torch.empty(
                n_elems, dtype=torch.float32, pin_memory=True
            )
        view = self._buf[:n_elems].view(k_sel, n_tok, d_model)
        view_np = view.numpy()
        for j, layer in enumerate(layer_indices):
            view_np[j] = seqs.data[layer, tok_a:tok_b, :]
        return view.to(device=device, non_blocking=False)


_PINNED_STAGING = _PinnedStagingBuffer()


def _pad_single_layer_from_unpadded(
    raw_rows_t: torch.Tensor,
    lengths: IntArray,
    mask_np: np.ndarray,
    mean_t: torch.Tensor,
    inv_rms_t: torch.Tensor,
    device: torch.device,
) -> ChunkTensors:
    """Scatters unpadded `(n_tok, d)` into `(B, T_max, d)` and standardizes."""
    m_t = torch.as_tensor(mask_np, dtype=torch.bool, device=device)
    l_t = torch.as_tensor(lengths, dtype=torch.int64, device=device)
    x_t = torch.zeros(
        (*mask_np.shape, int(raw_rows_t.shape[-1])),
        dtype=torch.float32,
        device=device,
    )
    x_t[m_t] = raw_rows_t
    x_t.sub_(mean_t).mul_(inv_rms_t)
    x_t.masked_fill_(~m_t.unsqueeze(-1), 0.0)
    return x_t, m_t, l_t


def _pad_selected_layers_from_unpadded(
    raw_layers_t: torch.Tensor,
    lengths: IntArray,
    mask_np: np.ndarray,
    mean_cat: torch.Tensor,
    inv_rms_cat: torch.Tensor,
    device: torch.device,
) -> ChunkTensors:
    """Scatters unpadded `(k_sel, n_tok, d)` into `(B, T_max, k_sel*d)`."""
    k_sel, n_tok, d_model = raw_layers_t.shape
    m_t = torch.as_tensor(mask_np, dtype=torch.bool, device=device)
    l_t = torch.as_tensor(lengths, dtype=torch.int64, device=device)
    x_t = torch.zeros(
        (*mask_np.shape, int(k_sel * d_model)),
        dtype=torch.float32,
        device=device,
    )
    x_t[m_t] = raw_layers_t.permute(1, 0, 2).reshape(n_tok, k_sel * d_model)
    x_t.sub_(mean_cat).mul_(inv_rms_cat)
    x_t.masked_fill_(~m_t.unsqueeze(-1), 0.0)
    return x_t, m_t, l_t


def _pad_single_layer_chunk(
    seqs: TokenSequences,
    layer: int,
    start: int,
    end: int,
    mean_t: torch.Tensor,
    inv_rms_t: torch.Tensor,
    device: torch.device,
) -> ChunkTensors:
    """Pads items `[start:end]` of one layer and standardizes on `device`."""
    lengths, mask_np = _chunk_lengths_and_mask(seqs, start, end)
    tok_a = int(seqs.offsets[start])
    tok_b = int(seqs.offsets[end])
    if device.type == "cuda":
        raw_t = _PINNED_STAGING.stage_single_layer(
            seqs, layer, tok_a, tok_b, device
        )
        return _pad_single_layer_from_unpadded(
            raw_t, lengths, mask_np, mean_t, inv_rms_t, device
        )
    x_np = np.zeros((*mask_np.shape, seqs.d_model), dtype=np.float32)
    x_np[mask_np] = seqs.data[layer, tok_a:tok_b, :]
    x_t = torch.as_tensor(x_np, dtype=torch.float32, device=device)
    m_t = torch.as_tensor(mask_np, dtype=torch.bool, device=device)
    l_t = torch.as_tensor(lengths, dtype=torch.int64, device=device)
    x_t.sub_(mean_t).mul_(inv_rms_t)
    x_t.masked_fill_(~m_t.unsqueeze(-1), 0.0)
    return x_t, m_t, l_t


def _pad_selected_layers_chunk(
    seqs: TokenSequences,
    layer_indices: Sequence[int],
    start: int,
    end: int,
    mean_cat: torch.Tensor,
    inv_rms_cat: torch.Tensor,
    device: torch.device,
) -> ChunkTensors:
    """Pads `[start:end]` across `layer_indices` and standardizes on device."""
    d_model = seqs.d_model
    k_sel = len(layer_indices)
    lengths, mask_np = _chunk_lengths_and_mask(seqs, start, end)
    tok_a = int(seqs.offsets[start])
    tok_b = int(seqs.offsets[end])
    if device.type == "cuda":
        raw_t = _PINNED_STAGING.stage_selected_layers(
            seqs, layer_indices, tok_a, tok_b, device
        )
        return _pad_selected_layers_from_unpadded(
            raw_t, lengths, mask_np, mean_cat, inv_rms_cat, device
        )
    x_np = np.zeros((*mask_np.shape, k_sel * d_model), dtype=np.float32)
    for j, layer in enumerate(layer_indices):
        c0 = j * d_model
        x_np[mask_np, c0 : c0 + d_model] = seqs.data[layer, tok_a:tok_b, :]
    x_t = torch.as_tensor(x_np, dtype=torch.float32, device=device)
    m_t = torch.as_tensor(mask_np, dtype=torch.bool, device=device)
    l_t = torch.as_tensor(lengths, dtype=torch.int64, device=device)
    x_t.sub_(mean_cat).mul_(inv_rms_cat)
    x_t.masked_fill_(~m_t.unsqueeze(-1), 0.0)
    return x_t, m_t, l_t


def _selected_std_vectors(
    std: LayerStandardizer,
    layer_indices: Sequence[int],
    d_model: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    mean_np = np.concatenate(
        [std.mean[layer] for layer in layer_indices]
    ).astype(np.float32)
    inv_rms_np = np.repeat(
        np.array(
            [1.0 / float(std.rms[layer]) for layer in layer_indices],
            dtype=np.float32,
        ),
        d_model,
    )
    return (
        torch.as_tensor(mean_np, dtype=torch.float32, device=device),
        torch.as_tensor(inv_rms_np, dtype=torch.float32, device=device),
    )


AnchorLRResult = tuple[
    Float64Array,
    Float64Array,
    Float64Array,
    Float64Array,
    Float64Array,
    Float64Array,
]


def _validate_train_mean(
    train_mean: Float64Array, train_seqs: TokenSequences
) -> Float64Array:
    """Validates precomputed `train_mean` shape and float64 dtype."""
    expected = (train_seqs.n_layers, train_seqs.n_items, train_seqs.d_model)
    if train_mean.dtype != np.float64 or train_mean.shape != expected:
        raise ValueError(
            f"train_mean must be float64 of shape {expected}, got "
            f"{train_mean.dtype} {train_mean.shape}"
        )
    return train_mean


def _validate_train_last(
    train_last: Float32Array, train_seqs: TokenSequences
) -> Float32Array:
    """Validates precomputed `train_last` shape and float32 dtype."""
    expected = (train_seqs.n_layers, train_seqs.n_items, train_seqs.d_model)
    if train_last.dtype != np.float32 or train_last.shape != expected:
        raise ValueError(
            f"train_last must be float32 of shape {expected}, got "
            f"{train_last.dtype} {train_last.shape}"
        )
    return train_last


def precompute_anchor_lr(
    train_seqs: TokenSequences,
    labels: IntArray,
    select_seqs: TokenSequences,
    select_labels: IntArray,
    *,
    n_train_renderings: int = 1,
    n_sel_conditions: int = 1,
    basis: OrthogonalBasis | None = None,
    lambdas: Sequence[float] = LAMBDAS,
    device: str = "cpu",
    layer_chunk: int | None = None,
    standardizer: LayerStandardizer | None = None,
    train_last: Float32Array | None = None,
) -> AnchorLRResult:
    """Fits per-layer anchor-token L2 LR once for reuse across readers.

    Args:
        train_seqs: Training token sequences.
        labels: Binary training text labels `(n_train,)`.
        select_seqs: Selection token sequences.
        select_labels: Binary selection text labels `(n_sel,)`.
        n_train_renderings: Renderings per training text.
        n_sel_conditions: Conditions per selection text.
        basis: Optional per-layer orthogonal projection basis.
        lambdas: L2 penalty grid.
        device: Torch device.
        layer_chunk: Optional maximum layers solved simultaneously.
        standardizer: Optional precomputed clean-training `LayerStandardizer`.
        train_last: Optional precomputed `train_seqs.last_tokens_f32()`.

    Returns:
        Tuple `(w_best, b_best, lam_best, crit_best, tr_scores, sel_scores)`.
    """
    y_tr, y_sel = _check_seq_inputs(
        train_seqs,
        labels,
        select_seqs,
        select_labels,
        n_train_renderings,
        n_sel_conditions,
        (),
    )
    std = (
        _fit_clean_standardizer(train_seqs, n_train_renderings)
        if standardizer is None
        else _validate_standardizer(
            standardizer, train_seqs.n_layers, train_seqs.d_model
        )
    )
    if train_last is None:
        tr_last = train_seqs.last_tokens()
    else:
        tr_last = np.array(
            _validate_train_last(train_last, train_seqs), dtype=np.float64
        )
    _transform_array_inplace(std, tr_last)
    sel_last = _transform_array_inplace(std, select_seqs.last_tokens())
    if basis is not None:
        _project_array_inplace(basis, tr_last)
        _project_array_inplace(basis, sel_last)
    row_y = np.repeat(y_tr, n_train_renderings)
    return _fit_per_layer_anchor_lr(
        tr_last,
        row_y,
        sel_last,
        y_sel,
        n_sel_conditions,
        lambdas,
        device,
        layer_chunk=layer_chunk,
    )


def _fit_per_layer_anchor_lr(
    tr_last: Float64Array,
    row_labels: IntArray,
    sel_last: Float64Array,
    select_labels: IntArray,
    n_sel_conditions: int,
    lambdas: Sequence[float],
    device: str,
    *,
    layer_chunk: int | None = None,
) -> tuple[
    Float64Array,
    Float64Array,
    Float64Array,
    Float64Array,
    Float64Array,
    Float64Array,
]:
    """Fits anchor-token L2 LR across all layers and picks `lam_l` per layer."""
    n_layers = tr_last.shape[0]
    n_sel = int(select_labels.size)
    lam_arr = np.asarray(lambdas, dtype=np.float64)
    grid_w, grid_b = fit_l2_logistic_weights(
        tr_last,
        row_labels,
        lam_arr,
        per_layer=False,
        device=device,
        layer_chunk=layer_chunk,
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
    return (
        w_best,
        b_best,
        lam_best,
        crit_best,
        tr_scores,
        sel_scores,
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
    standardizer: LayerStandardizer | None = None,
    anchor_lr: AnchorLRResult | None = None,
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
        standardizer: Optional precomputed clean-training `LayerStandardizer`.
        anchor_lr: Optional precomputed result from `precompute_anchor_lr`.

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
    if anchor_lr is None:
        std, _, tr_last, sel_last = _standardize_last_tokens(
            train_seqs,
            select_seqs,
            n_train_renderings,
            basis,
            standardizer=standardizer,
        )
        row_y = np.repeat(y_tr, n_train_renderings)
        w_best, b_best, lam_best, crit_best, _, sel_scores = (
            _fit_per_layer_anchor_lr(
                tr_last,
                row_y,
                sel_last,
                y_sel,
                n_sel_conditions,
                lambdas,
                device,
            )
        )
        del tr_last
    else:
        std = (
            _fit_clean_standardizer(train_seqs, n_train_renderings)
            if standardizer is None
            else _validate_standardizer(
                standardizer, train_seqs.n_layers, train_seqs.d_model
            )
        )
        w_best, b_best, lam_best, crit_best, _, sel_scores = anchor_lr
    layer = pick_layer(crit_best, lam_best)
    w_raw, b_raw = _fold_single_layer(
        std, basis, layer, w_best[layer], float(b_best[layer])
    )

    def predict(seqs: TokenSequences) -> Float64Array:
        last_idx = seqs.offsets[1:] - 1
        h = np.asarray(seqs.data[layer, last_idx, :], dtype=np.float64)
        return np.asarray(h @ w_raw + b_raw, dtype=np.float64)

    rep_out = [predict(r_seq).reshape(-1, n_c) for r_seq, n_c in reports]
    raw_w = (w_best[layer] / std.rms[layer])[None, :]
    return ComparatorFit(
        name="l2_lr",
        criterion=float(crit_best[layer]),
        select_scores=np.asarray(sel_scores[layer], dtype=np.float64),
        report_scores=rep_out,
        params={"layer": int(layer), "lambda": float(lam_best[layer])},
        layer_weights=np.asarray(raw_w, dtype=np.float64),
        predict_fn=predict,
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
    standardizer: LayerStandardizer | None = None,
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
        standardizer: Optional precomputed clean-training `LayerStandardizer`.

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
    std, _, tr_last, sel_last = _standardize_last_tokens(
        train_seqs,
        select_seqs,
        n_train_renderings,
        standardizer=standardizer,
    )
    row_y = np.repeat(y_tr, n_train_renderings)
    pos_mask = row_y == 1
    neg_mask = row_y == 0
    directions = np.empty(
        (train_seqs.n_layers, train_seqs.d_model), dtype=np.float64
    )
    for layer_i in range(train_seqs.n_layers):
        directions[layer_i] = tr_last[layer_i, pos_mask, :].mean(
            axis=0
        ) - tr_last[layer_i, neg_mask, :].mean(axis=0)
    del tr_last
    sel_scores = np.einsum("lnd,ld->ln", sel_last, directions).reshape(
        train_seqs.n_layers, y_sel.size, n_sel_conditions
    )
    crit = worst_condition_auroc(sel_scores, y_sel)
    layer = pick_layer(crit, np.ones(train_seqs.n_layers, dtype=np.float64))
    w_raw, b_raw = _fold_single_layer(std, None, layer, directions[layer], 0.0)

    def predict(seqs: TokenSequences) -> Float64Array:
        last_idx = seqs.offsets[1:] - 1
        h = np.asarray(seqs.data[layer, last_idx, :], dtype=np.float64)
        return np.asarray(h @ w_raw + b_raw, dtype=np.float64)

    rep_out = [predict(r_seq).reshape(-1, n_c) for r_seq, n_c in reports]
    raw_w = (directions[layer] / std.rms[layer])[None, :]
    return ComparatorFit(
        name="diff_mean",
        criterion=float(crit[layer]),
        select_scores=np.asarray(sel_scores[layer], dtype=np.float64),
        report_scores=rep_out,
        params={"layer": int(layer)},
        layer_weights=np.asarray(raw_w, dtype=np.float64),
        predict_fn=predict,
    )


def _layer_logit_stats(
    tr_scores: Float64Array,
) -> tuple[Float64Array, Float64Array]:
    means = tr_scores.mean(axis=1)
    stds = tr_scores.std(axis=1)
    scales = np.where(stds > 1e-8, stds, 1.0)
    return (
        np.asarray(means, dtype=np.float64),
        np.asarray(scales, dtype=np.float64),
    )


def _make_window_predictor(
    std: LayerStandardizer,
    basis: OrthogonalBasis | None,
    layer_ids: tuple[int, ...],
    w_best: Float64Array,
    b_best: Float64Array,
    logit_means: Float64Array,
    logit_scales: Float64Array,
) -> Callable[[TokenSequences], Float64Array]:
    w_eff = np.empty((len(layer_ids), w_best.shape[1]), dtype=np.float64)
    b_eff = np.empty(len(layer_ids), dtype=np.float64)
    for pos, layer in enumerate(layer_ids):
        w_raw, b_raw = _fold_single_layer(
            std, basis, layer, w_best[layer], float(b_best[layer])
        )
        scale = float(logit_scales[layer])
        w_eff[pos] = w_raw / scale
        b_eff[pos] = (b_raw - float(logit_means[layer])) / scale
    inv_count = 1.0 / float(len(layer_ids))

    def predict(seqs: TokenSequences) -> Float64Array:
        last_idx = seqs.offsets[1:] - 1
        acc = np.zeros(seqs.n_items, dtype=np.float64)
        for pos, layer in enumerate(layer_ids):
            h = np.asarray(seqs.data[layer, last_idx, :], dtype=np.float64)
            acc += h @ w_eff[pos] + b_eff[pos]
        return np.asarray(acc * inv_count, dtype=np.float64)

    return predict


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
    standardizer: LayerStandardizer | None = None,
    anchor_lr: AnchorLRResult | None = None,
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
        standardizer: Optional precomputed clean-training `LayerStandardizer`.
        anchor_lr: Optional precomputed result from `precompute_anchor_lr`.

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
    if anchor_lr is None:
        std, _, tr_last, sel_last = _standardize_last_tokens(
            train_seqs,
            select_seqs,
            n_train_renderings,
            basis,
            standardizer=standardizer,
        )
        row_y = np.repeat(y_tr, n_train_renderings)
        w_best, b_best, lam_best, crit_best, tr_scores, sel_scores = (
            _fit_per_layer_anchor_lr(
                tr_last,
                row_y,
                sel_last,
                y_sel,
                n_sel_conditions,
                lambdas,
                device,
            )
        )
        del tr_last
    else:
        std = (
            _fit_clean_standardizer(train_seqs, n_train_renderings)
            if standardizer is None
            else _validate_standardizer(
                standardizer, train_seqs.n_layers, train_seqs.d_model
            )
        )
        w_best, b_best, lam_best, crit_best, tr_scores, sel_scores = anchor_lr
    n_layers = train_seqs.n_layers
    k_win = min(window, n_layers)
    best_start = max(
        range(n_layers - k_win + 1),
        key=lambda st: (float(crit_best[st : st + k_win].mean()), -st),
    )
    means, scales = _layer_logit_stats(tr_scores)
    sel_std = (sel_scores - means[:, None, None]) / scales[:, None, None]
    win = slice(best_start, best_start + k_win)
    sel_mix = sel_std[win].mean(axis=0)
    win_layers = tuple(range(best_start, best_start + k_win))
    predict = _make_window_predictor(
        std, basis, win_layers, w_best, b_best, means, scales
    )
    rep_out = [predict(r_seq).reshape(-1, n_c) for r_seq, n_c in reports]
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
        layer_weights=np.asarray(w_best / std.rms[:, None], dtype=np.float64),
        predict_fn=predict,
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
    standardizer: LayerStandardizer | None = None,
    anchor_lr: AnchorLRResult | None = None,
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
        standardizer: Optional precomputed clean-training `LayerStandardizer`.
        anchor_lr: Optional precomputed result from `precompute_anchor_lr`.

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
    if anchor_lr is None:
        std, _, tr_last, sel_last = _standardize_last_tokens(
            train_seqs,
            select_seqs,
            n_train_renderings,
            basis,
            standardizer=standardizer,
        )
        row_y = np.repeat(y_tr, n_train_renderings)
        w_best, b_best, lam_best, _, tr_scores, sel_scores = (
            _fit_per_layer_anchor_lr(
                tr_last,
                row_y,
                sel_last,
                y_sel,
                n_sel_conditions,
                lambdas,
                device,
            )
        )
        del tr_last
    else:
        std = (
            _fit_clean_standardizer(train_seqs, n_train_renderings)
            if standardizer is None
            else _validate_standardizer(
                standardizer, train_seqs.n_layers, train_seqs.d_model
            )
        )
        w_best, b_best, lam_best, _, tr_scores, sel_scores = anchor_lr
    means, scales = _layer_logit_stats(tr_scores)
    sel_std = (sel_scores - means[:, None, None]) / scales[:, None, None]
    sel_avg = sel_std.mean(axis=0)
    all_layers = tuple(range(train_seqs.n_layers))
    predict = _make_window_predictor(
        std, basis, all_layers, w_best, b_best, means, scales
    )
    rep_out = [predict(r_seq).reshape(-1, n_c) for r_seq, n_c in reports]
    crit_val = float(worst_condition_auroc(sel_avg[None], y_sel)[0])
    return ComparatorFit(
        name="hallutracer",
        criterion=crit_val,
        select_scores=np.asarray(sel_avg, dtype=np.float64),
        report_scores=rep_out,
        params={"layer_lambdas": [float(v) for v in lam_best]},
        layer_weights=np.asarray(w_best / std.rms[:, None], dtype=np.float64),
        predict_fn=predict,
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
    layer_chunk: int | None = None,
    device: str = "cpu",
    standardizer: LayerStandardizer | None = None,
    fold_standardizers: Sequence[LayerStandardizer] | None = None,
    anchor_lr: AnchorLRResult | None = None,
    train_last: Float32Array | None = None,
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
        layer_chunk: Optional maximum layers solved simultaneously per chunk.
            When None, adapts to keep each chunk within the device chunk budget.
        device: Torch device.
        standardizer: Optional precomputed clean-training `LayerStandardizer`.
        fold_standardizers: Optional precomputed per-fold clean-training
            `LayerStandardizer`s matching `cluster_pair_folds` order.
        anchor_lr: Optional precomputed result from `precompute_anchor_lr`.
        train_last: Optional precomputed `train_seqs.last_tokens_f32()`.

    Returns:
        Fitted `ComparatorFit` named `"logistic_stack"`.

    Raises:
        ValueError: If `layer_chunk` is less than 1 or input shapes disagree.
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
    if layer_chunk is not None and layer_chunk < 1:
        raise ValueError(f"layer_chunk must be >= 1, got {layer_chunk}")
    row_y = np.repeat(y_tr, n_train_renderings)
    if anchor_lr is None:
        std, raw_tr_last, tr_last, sel_last = _standardize_last_tokens(
            train_seqs,
            select_seqs,
            n_train_renderings,
            return_raw=True,
            standardizer=standardizer,
        )
        assert raw_tr_last is not None
        w_best, b_best, lam_best, _, _, sel_layer = _fit_per_layer_anchor_lr(
            tr_last,
            row_y,
            sel_last,
            y_sel,
            n_sel_conditions,
            lambdas,
            device,
            layer_chunk=layer_chunk,
        )
        del tr_last
    else:
        std = (
            _fit_clean_standardizer(train_seqs, n_train_renderings)
            if standardizer is None
            else _validate_standardizer(
                standardizer, train_seqs.n_layers, train_seqs.d_model
            )
        )
        raw_tr_last = (
            train_seqs.last_tokens_f32()
            if train_last is None
            else _validate_train_last(train_last, train_seqs)
        )
        w_best, b_best, lam_best, _, _, sel_layer = anchor_lr

    n_layers = train_seqs.n_layers
    d_model = train_seqs.d_model
    oof = np.empty((row_y.size, n_layers), dtype=np.float64)
    folds = mr.cluster_pair_folds(
        pair_matrix(pairs), texts, n_folds=n_folds, seed=fold_seed
    )
    if fold_standardizers is None:
        fold_stds = fit_fold_standardizers(
            train_seqs, folds, n_train_renderings
        )
    else:
        check_fold_standardizers(
            fold_standardizers, len(folds), n_layers, d_model
        )
        fold_stds = list(fold_standardizers)
    offsets = np.arange(n_train_renderings, dtype=np.int64)
    for fold_idx, (fit_t, held_t) in enumerate(folds):
        fit_r = (fit_t[:, None] * n_train_renderings + offsets[None, :]).ravel()
        held_r = (
            held_t[:, None] * n_train_renderings + offsets[None, :]
        ).ravel()
        f_std = fold_stds[fold_idx]
        eff_chunk = _resolve_device_layer_chunk(
            n_layers, int(fit_r.size), d_model, device, layer_chunk
        )
        for c_start in range(0, n_layers, eff_chunk):
            c_end = min(c_start + eff_chunk, n_layers)
            k_c = c_end - c_start
            f_tr = np.empty((k_c, fit_r.size, d_model), dtype=np.float64)
            f_he = np.empty((k_c, held_r.size, d_model), dtype=np.float64)
            for pos, layer_i in enumerate(range(c_start, c_end)):
                mu_l = f_std.mean[layer_i]
                rms_l = f_std.rms[layer_i]
                f_tr[pos] = raw_tr_last[layer_i, fit_r, :]
                f_tr[pos] -= mu_l
                f_tr[pos] /= rms_l
                f_he[pos] = raw_tr_last[layer_i, held_r, :]
                f_he[pos] -= mu_l
                f_he[pos] /= rms_l
            fw, fb = fit_l2_logistic_weights(
                f_tr,
                row_y[fit_r],
                lam_best[c_start:c_end],
                per_layer=True,
                device=device,
                layer_chunk=eff_chunk,
            )
            oof[held_r, c_start:c_end] = (
                np.einsum("lnd,ld->ln", f_he, fw) + fb[:, None]
            ).T
            del f_tr, f_he
    del raw_tr_last

    oof_mean = np.asarray(oof.mean(axis=0), dtype=np.float64)
    oof_dev = np.asarray(oof.std(axis=0), dtype=np.float64)
    oof_scale = np.asarray(np.where(oof_dev > 1e-8, oof_dev, 1.0), np.float64)
    oof_s = (oof - oof_mean) / oof_scale
    sel_flat = np.moveaxis(sel_layer, 0, -1).reshape(-1, n_layers)
    sel_std = (sel_flat - oof_mean) / oof_scale
    lam_arr = np.asarray(lambdas, dtype=np.float64)
    sw, sb = fit_l2_logistic_weights(
        oof_s[None], row_y, lam_arr, per_layer=False, device="cpu"
    )
    sel_grid = (sel_std @ sw[0].T + sb[0][None, :]).T.reshape(
        lam_arr.size, y_sel.size, n_sel_conditions
    )
    crit = worst_condition_auroc(sel_grid, y_sel)
    best_s = int(pick_grid(crit[None], lam_arr)[0])
    w_stack = np.asarray(sw[0, best_s], dtype=np.float64)
    b_stack = float(sb[0, best_s])
    w_raw_all = np.asarray(w_best / std.rms[:, None], dtype=np.float64)
    b_raw_all = np.asarray(
        b_best - np.einsum("ld,ld->l", std.mean, w_raw_all), dtype=np.float64
    )

    def predict(seqs: TokenSequences) -> Float64Array:
        last_idx = seqs.offsets[1:] - 1
        layer_scores = np.empty((seqs.n_items, n_layers), dtype=np.float64)
        for layer_i in range(n_layers):
            h = np.asarray(seqs.data[layer_i, last_idx, :], dtype=np.float64)
            layer_scores[:, layer_i] = (
                h @ w_raw_all[layer_i] + b_raw_all[layer_i]
            )
        return np.asarray(
            ((layer_scores - oof_mean) / oof_scale) @ w_stack + b_stack,
            dtype=np.float64,
        )

    rep_out = [predict(r_seq).reshape(-1, n_c) for r_seq, n_c in reports]
    return ComparatorFit(
        name="logistic_stack",
        criterion=float(crit[best_s]),
        select_scores=np.asarray(sel_grid[best_s], dtype=np.float64),
        report_scores=rep_out,
        params={
            "stack_lambda": float(lam_arr[best_s]),
            "layer_lambdas": [float(v) for v in lam_best],
        },
        layer_weights=w_raw_all,
        predict_fn=predict,
    )


def _train_torch_probe_chunked(
    n_items: int,
    chunk_size: int,
    chunk_loader: Callable[[int, int], ChunkTensors],
    forward_chunk: Callable[
        [torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor
    ],
    params: Sequence[torch.Tensor],
    y_train: torch.Tensor,
    lam: float,
    *,
    epochs: int,
    lr: float,
    l2_params: Sequence[torch.Tensor],
) -> None:
    """Runs exact full-batch Adam + cosine schedule via chunked grad accum."""
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, epochs)
    )
    inv_n = 1.0 / float(n_items)
    y_f64 = y_train.to(torch.float64)
    single_batch = chunk_loader(0, n_items) if n_items <= chunk_size else None
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        if single_batch is not None:
            logits = forward_chunk(*single_batch)
            loss = (
                fn.binary_cross_entropy_with_logits(
                    logits.to(torch.float64), y_f64, reduction="sum"
                )
                * inv_n
            )
            loss.backward()  # type: ignore[no-untyped-call]
            if lam > 0.0 and l2_params:
                reg = torch.zeros(
                    (), dtype=torch.float64, device=l2_params[0].device
                )
                for p in l2_params:
                    reg = reg + (p.to(torch.float64) ** 2).sum()
                (0.5 * lam * reg).backward()  # type: ignore[no-untyped-call]
        else:
            grad_acc = [
                torch.zeros_like(p, dtype=torch.float64) for p in params
            ]
            for start in range(0, n_items, chunk_size):
                end = min(start + chunk_size, n_items)
                opt.zero_grad(set_to_none=True)
                x_c, m_c, l_c = chunk_loader(start, end)
                logits = forward_chunk(x_c, m_c, l_c)
                loss = fn.binary_cross_entropy_with_logits(
                    logits.to(torch.float64), y_f64[start:end], reduction="sum"
                )
                loss.backward()  # type: ignore[no-untyped-call]
                for acc, p in zip(grad_acc, params, strict=True):
                    if p.grad is not None:
                        acc.add_(p.grad.to(torch.float64))
            opt.zero_grad(set_to_none=True)
            if lam > 0.0 and l2_params:
                reg = torch.zeros(
                    (), dtype=torch.float64, device=l2_params[0].device
                )
                for p in l2_params:
                    reg = reg + (p.to(torch.float64) ** 2).sum()
                (0.5 * lam * reg).backward()  # type: ignore[no-untyped-call]
            for acc, p in zip(grad_acc, params, strict=True):
                total = acc * inv_n
                if p.grad is not None:
                    total = total + p.grad.to(torch.float64)
                p.grad = total.to(p.dtype)
        torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
        opt.step()
        sched.step()


def _make_sel_chunk_loader(
    select_seqs: TokenSequences,
    load_sel: Callable[[TokenSequences, int, int], ChunkTensors],
    train_chunks: _EpochChunkCache,
) -> Callable[[TokenSequences, int, int], ChunkTensors]:
    """Wraps `load_sel` in an `_EpochChunkCache` using remaining budget."""
    budget = max(0, train_chunks.budget - train_chunks.used_bytes)

    def _load(start: int, end: int) -> ChunkTensors:
        return load_sel(select_seqs, start, end)

    cache = _EpochChunkCache(_load, budget=budget, host_budget=0)

    def _cached(_seqs: TokenSequences, start: int, end: int) -> ChunkTensors:
        return cache(start, end)

    return _cached


def _score_torch_probe_chunked(
    seqs: TokenSequences,
    chunk_size: int,
    chunk_loader: Callable[
        [TokenSequences, int, int],
        tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ],
    forward_chunk: Callable[
        [torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor
    ],
) -> Float64Array:
    """Scores `seqs` chunk-by-chunk under `torch.inference_mode()`."""
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    out = np.empty(seqs.n_items, dtype=np.float64)
    with torch.inference_mode():
        for start in range(0, seqs.n_items, chunk_size):
            end = min(start + chunk_size, seqs.n_items)
            x_c, m_c, l_c = chunk_loader(seqs, start, end)
            out[start:end] = (
                forward_chunk(x_c, m_c, l_c)
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )
    return out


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
    chunk_size: int = SINGLE_LAYER_CHUNK,
    device: str = "cpu",
    layer_offset: int = 0,
    standardizer: LayerStandardizer | None = None,
    train_mean: Float64Array | None = None,
) -> ComparatorFit:
    """Fits single-layer softmax `Attention Probe` (McKenzie et al. 2025).

    Args:
        train_seqs: Training token sequences (all layers or one contiguous
            layer shard starting at `layer_offset`).
        labels: Binary training labels `(n_train,)`.
        select_seqs: Full selection token sequences.
        select_labels: Binary selection labels `(n_sel,)`.
        n_train_renderings: Renderings per training text.
        n_sel_conditions: Conditions per selection text.
        reports: Optional `(report_seqs, n_conditions)` blocks.
        lambdas: L2 penalty grid.
        epochs: Optimization steps per fit.
        lr: Initial Adam learning rate.
        seed: Deterministic initialization seed.
        chunk_size: Items per gradient-accumulation and inference chunk.
        device: Torch device.
        layer_offset: Starting 0-based global layer index of `train_seqs`.
        standardizer: Optional precomputed `LayerStandardizer` for `train_seqs`.
        train_mean: Optional precomputed `train_seqs.mean_tokens()`.

    Returns:
        Fitted `ComparatorFit` named `"attention_probe"`.
    """
    del seed
    y_tr, y_sel = _check_seq_inputs(
        train_seqs,
        labels,
        select_seqs,
        select_labels,
        n_train_renderings,
        n_sel_conditions,
        reports,
    )
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    _validate_layer_offset(
        layer_offset, train_seqs.n_layers, select_seqs.n_layers
    )
    std = (
        _fit_clean_standardizer(train_seqs, n_train_renderings)
        if standardizer is None
        else _validate_standardizer(
            standardizer, train_seqs.n_layers, train_seqs.d_model
        )
    )
    dev = _resolve_device(device)
    row_y = np.repeat(y_tr, n_train_renderings)
    y_t = torch.as_tensor(row_y, dtype=torch.float32, device=dev)
    lam_arr = np.asarray(lambdas, dtype=np.float64)
    n_layers = train_seqs.n_layers
    d_model = train_seqs.d_model

    # Mean-token L2 LR provides a non-zero initial value head so queries get
    # immediate non-zero gradients instead of stalling at the zero saddle.
    raw_mean = (
        train_seqs.mean_tokens()
        if train_mean is None
        else _validate_train_mean(train_mean, train_seqs).copy()
    )
    tr_mean_std = _transform_array_inplace(std, raw_mean)
    init_w, init_b = fit_l2_logistic_weights(
        tr_mean_std, row_y, (1e-2,), per_layer=False, device=device
    )
    del tr_mean_std

    def score_batch(
        x: torch.Tensor,
        mask: torch.Tensor,
        lengths: torch.Tensor,
        q_vec: torch.Tensor,
        v_vec: torch.Tensor,
        b_val: torch.Tensor,
    ) -> torch.Tensor:
        del lengths
        x64 = x if x.dtype == torch.float64 else x.to(torch.float64)
        q_logits = torch.einsum("btd,d->bt", x64, q_vec).masked_fill(
            ~mask, float("-inf")
        )
        attn = torch.softmax(q_logits, dim=-1)
        vals = torch.einsum("btd,d->bt", x64, v_vec)
        return (attn * vals).sum(dim=-1) + b_val

    best_crit = -np.inf
    best_lam = -np.inf
    best_layer = layer_offset
    best_local_layer = 0
    best_sel = np.zeros((y_sel.size, n_sel_conditions), dtype=np.float64)
    best_state_cpu: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = (
        None
    )

    for layer in range(n_layers):
        global_layer = layer_offset + layer
        mean_t = torch.as_tensor(
            std.mean[layer], dtype=torch.float32, device=dev
        )
        inv_rms_t = torch.tensor(
            1.0 / float(std.rms[layer]), dtype=torch.float32, device=dev
        )

        def load_train(
            start: int,
            end: int,
            lyr: int = layer,
            m_t: torch.Tensor = mean_t,
            ir_t: torch.Tensor = inv_rms_t,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            x_f32, m_c, l_c = _pad_single_layer_chunk(
                train_seqs, lyr, start, end, m_t, ir_t, dev
            )
            return x_f32.to(torch.float64), m_c, l_c

        def load_sel(
            seqs: TokenSequences,
            start: int,
            end: int,
            g_lyr: int = global_layer,
            m_t: torch.Tensor = mean_t,
            ir_t: torch.Tensor = inv_rms_t,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            x_f32, m_c, l_c = _pad_single_layer_chunk(
                seqs, g_lyr, start, end, m_t, ir_t, dev
            )
            return x_f32.to(torch.float64), m_c, l_c

        train_chunks = _EpochChunkCache(load_train)
        sel_loader: (
            Callable[[TokenSequences, int, int], ChunkTensors] | None
        ) = None

        for lam in lam_arr:
            q = torch.zeros(d_model, dtype=torch.float64, device=dev)
            v = torch.as_tensor(
                init_w[layer, 0], dtype=torch.float64, device=dev
            ).clone()
            b = torch.tensor(
                float(init_b[layer, 0]), dtype=torch.float64, device=dev
            )
            q.requires_grad_(True)
            v.requires_grad_(True)
            b.requires_grad_(True)
            fwd_cur = partial(score_batch, q_vec=q, v_vec=v, b_val=b)

            _train_torch_probe_chunked(
                train_seqs.n_items,
                chunk_size,
                train_chunks,
                fwd_cur,
                (q, v, b),
                y_t,
                float(lam),
                epochs=epochs,
                lr=lr,
                l2_params=(q, v),
            )
            if sel_loader is None:
                sel_loader = _make_sel_chunk_loader(
                    select_seqs, load_sel, train_chunks
                )
            s_sel = _score_torch_probe_chunked(
                select_seqs,
                chunk_size,
                sel_loader,
                fwd_cur,
            ).reshape(y_sel.size, n_sel_conditions)
            crit = float(worst_condition_auroc(s_sel[None], y_sel)[0])
            if (crit > best_crit + SLACK) or (
                abs(crit - best_crit) <= SLACK and (lam > best_lam + SLACK)
            ):
                best_crit = crit
                best_lam = float(lam)
                best_layer = global_layer
                best_local_layer = layer
                best_sel = s_sel
                best_state_cpu = (
                    q.detach().cpu().clone(),
                    v.detach().cpu().clone(),
                    b.detach().cpu().clone(),
                )

    assert best_state_cpu is not None
    q_cpu, v_cpu, b_cpu = best_state_cpu
    win_mean_cpu = np.asarray(
        std.mean[best_local_layer], dtype=np.float32
    ).copy()
    win_inv_rms = float(1.0 / float(std.rms[best_local_layer]))

    def predict(seqs: TokenSequences) -> Float64Array:
        m_dev = torch.as_tensor(win_mean_cpu, dtype=torch.float32, device=dev)
        ir_dev = torch.tensor(win_inv_rms, dtype=torch.float32, device=dev)
        q_d = q_cpu.to(dev)
        v_d = v_cpu.to(dev)
        b_d = b_cpu.to(dev)
        return _score_torch_probe_chunked(
            seqs,
            chunk_size,
            lambda sq, a, b_end: _pad_single_layer_chunk(
                sq, best_layer, a, b_end, m_dev, ir_dev, dev
            ),
            lambda x, m, ln: score_batch(x, m, ln, q_d, v_d, b_d),
        )

    rep_out = [predict(r_seq).reshape(-1, n_c) for r_seq, n_c in reports]
    return ComparatorFit(
        name="attention_probe",
        criterion=best_crit,
        select_scores=best_sel,
        report_scores=rep_out,
        params={"layer": int(best_layer), "lambda": best_lam},
        predict_fn=predict,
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
    chunk_size: int = SINGLE_LAYER_CHUNK,
    device: str = "cpu",
    layer_offset: int = 0,
    standardizer: LayerStandardizer | None = None,
) -> ComparatorFit:
    """Fits `MultiMax` (Kramar et al. 2026, Eq. 9): MLP + H heads hard max sum.

    Args:
        train_seqs: Training token sequences (all layers or one contiguous
            layer shard starting at `layer_offset`).
        labels: Binary training labels `(n_train,)`.
        select_seqs: Full selection token sequences.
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
        chunk_size: Items per gradient-accumulation and inference chunk.
        device: Torch device.
        layer_offset: Starting 0-based global layer index of `train_seqs`.
        standardizer: Optional precomputed `LayerStandardizer` for `train_seqs`.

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
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    _validate_layer_offset(
        layer_offset, train_seqs.n_layers, select_seqs.n_layers
    )
    std = (
        _fit_clean_standardizer(train_seqs, n_train_renderings)
        if standardizer is None
        else _validate_standardizer(
            standardizer, train_seqs.n_layers, train_seqs.d_model
        )
    )
    dev = _resolve_device(device)
    row_y = np.repeat(y_tr, n_train_renderings)
    y_t = torch.as_tensor(row_y, dtype=torch.float32, device=dev)
    lam_arr = np.asarray(lambdas, dtype=np.float64)
    n_layers = train_seqs.n_layers
    d_model = train_seqs.d_model

    def forward(
        x: torch.Tensor,
        mask: torch.Tensor,
        lengths: torch.Tensor,
        w1: torch.Tensor,
        b1: torch.Tensor,
        vh: torch.Tensor,
        b_out: torch.Tensor,
    ) -> torch.Tensor:
        del lengths
        hidden = fn.relu(torch.matmul(x, w1) + b1)
        head_vals = torch.matmul(hidden, vh).masked_fill(
            ~mask.unsqueeze(-1), float("-inf")
        )
        return head_vals.max(dim=1).values.sum(dim=-1) + b_out

    best_crit = -np.inf
    best_lam = -np.inf
    best_layer = layer_offset
    best_local_layer = 0
    best_sel = np.zeros((y_sel.size, n_sel_conditions), dtype=np.float64)
    best_state_cpu: tuple[torch.Tensor, ...] | None = None

    for layer in range(n_layers):
        global_layer = layer_offset + layer
        mean_t = torch.as_tensor(
            std.mean[layer], dtype=torch.float32, device=dev
        )
        inv_rms_t = torch.tensor(
            1.0 / float(std.rms[layer]), dtype=torch.float32, device=dev
        )

        def load_train(
            start: int,
            end: int,
            lyr: int = layer,
            m_t: torch.Tensor = mean_t,
            ir_t: torch.Tensor = inv_rms_t,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return _pad_single_layer_chunk(
                train_seqs, lyr, start, end, m_t, ir_t, dev
            )

        def load_sel(
            seqs: TokenSequences,
            start: int,
            end: int,
            g_lyr: int = global_layer,
            m_t: torch.Tensor = mean_t,
            ir_t: torch.Tensor = inv_rms_t,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return _pad_single_layer_chunk(
                seqs, g_lyr, start, end, m_t, ir_t, dev
            )

        train_chunks = _EpochChunkCache(load_train)
        sel_loader: (
            Callable[[TokenSequences, int, int], ChunkTensors] | None
        ) = None

        for lam in lam_arr:
            gen = torch.Generator(device=dev)
            gen.manual_seed(seed + global_layer * 97 + 13)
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
            fwd_cur = partial(forward, w1=w1, b1=b1, vh=vh, b_out=b_out)

            _train_torch_probe_chunked(
                train_seqs.n_items,
                chunk_size,
                train_chunks,
                fwd_cur,
                (w1, b1, vh, b_out),
                y_t,
                float(lam),
                epochs=epochs,
                lr=lr,
                l2_params=(w1, vh),
            )
            if sel_loader is None:
                sel_loader = _make_sel_chunk_loader(
                    select_seqs, load_sel, train_chunks
                )
            s_sel = _score_torch_probe_chunked(
                select_seqs,
                chunk_size,
                sel_loader,
                fwd_cur,
            ).reshape(y_sel.size, n_sel_conditions)
            crit = float(worst_condition_auroc(s_sel[None], y_sel)[0])
            if (crit > best_crit + SLACK) or (
                abs(crit - best_crit) <= SLACK and (lam > best_lam + SLACK)
            ):
                best_crit = crit
                best_lam = float(lam)
                best_layer = global_layer
                best_local_layer = layer
                best_sel = s_sel
                best_state_cpu = tuple(
                    p.detach().cpu().clone() for p in (w1, b1, vh, b_out)
                )

    assert best_state_cpu is not None
    w1_c, b1_c, vh_c, bout_c = best_state_cpu
    win_mean_cpu = np.asarray(
        std.mean[best_local_layer], dtype=np.float32
    ).copy()
    win_inv_rms = float(1.0 / float(std.rms[best_local_layer]))

    def predict(seqs: TokenSequences) -> Float64Array:
        m_dev = torch.as_tensor(win_mean_cpu, dtype=torch.float32, device=dev)
        ir_dev = torch.tensor(win_inv_rms, dtype=torch.float32, device=dev)
        w1_d, b1_d, vh_d, bout_d = (
            w1_c.to(dev),
            b1_c.to(dev),
            vh_c.to(dev),
            bout_c.to(dev),
        )
        return _score_torch_probe_chunked(
            seqs,
            chunk_size,
            lambda sq, a, b_end: _pad_single_layer_chunk(
                sq, best_layer, a, b_end, m_dev, ir_dev, dev
            ),
            lambda x, m, ln: forward(x, m, ln, w1_d, b1_d, vh_d, bout_d),
        )

    rep_out = [predict(r_seq).reshape(-1, n_c) for r_seq, n_c in reports]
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
        predict_fn=predict,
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
    chunk_size: int = SINGLE_LAYER_CHUNK,
    device: str = "cpu",
    layer_offset: int = 0,
    standardizer: LayerStandardizer | None = None,
) -> ComparatorFit:
    """Fits `Max-of-Rolling-Means Attention` (Kramar et al. 2026, Eq. 10).

    Args:
        train_seqs: Training token sequences (all layers or one contiguous
            layer shard starting at `layer_offset`).
        labels: Binary training labels `(n_train,)`.
        select_seqs: Full selection token sequences.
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
        chunk_size: Items per gradient-accumulation and inference chunk.
        device: Torch device.
        layer_offset: Starting 0-based global layer index of `train_seqs`.
        standardizer: Optional precomputed `LayerStandardizer` for `train_seqs`.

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
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    _validate_layer_offset(
        layer_offset, train_seqs.n_layers, select_seqs.n_layers
    )
    std = (
        _fit_clean_standardizer(train_seqs, n_train_renderings)
        if standardizer is None
        else _validate_standardizer(
            standardizer, train_seqs.n_layers, train_seqs.d_model
        )
    )
    dev = _resolve_device(device)
    row_y = np.repeat(y_tr, n_train_renderings)
    y_t = torch.as_tensor(row_y, dtype=torch.float32, device=dev)
    lam_arr = np.asarray(lambdas, dtype=np.float64)
    n_layers = train_seqs.n_layers
    d_model = train_seqs.d_model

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
    best_layer = layer_offset
    best_local_layer = 0
    best_sel = np.zeros((y_sel.size, n_sel_conditions), dtype=np.float64)
    best_state_cpu: tuple[torch.Tensor, ...] | None = None

    for layer in range(n_layers):
        global_layer = layer_offset + layer
        mean_t = torch.as_tensor(
            std.mean[layer], dtype=torch.float32, device=dev
        )
        inv_rms_t = torch.tensor(
            1.0 / float(std.rms[layer]), dtype=torch.float32, device=dev
        )

        def load_train(
            start: int,
            end: int,
            lyr: int = layer,
            m_t: torch.Tensor = mean_t,
            ir_t: torch.Tensor = inv_rms_t,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return _pad_single_layer_chunk(
                train_seqs, lyr, start, end, m_t, ir_t, dev
            )

        def load_sel(
            seqs: TokenSequences,
            start: int,
            end: int,
            g_lyr: int = global_layer,
            m_t: torch.Tensor = mean_t,
            ir_t: torch.Tensor = inv_rms_t,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return _pad_single_layer_chunk(
                seqs, g_lyr, start, end, m_t, ir_t, dev
            )

        train_chunks = _EpochChunkCache(load_train)
        sel_loader: (
            Callable[[TokenSequences, int, int], ChunkTensors] | None
        ) = None

        for lam in lam_arr:
            gen = torch.Generator(device=dev)
            gen.manual_seed(seed + global_layer * 101 + 17)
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
            fwd_cur = partial(forward, w1=w1, b1=b1, qh=qh, vh=vh, b_out=b_out)

            _train_torch_probe_chunked(
                train_seqs.n_items,
                chunk_size,
                train_chunks,
                fwd_cur,
                (w1, b1, qh, vh, b_out),
                y_t,
                float(lam),
                epochs=epochs,
                lr=lr,
                l2_params=(w1, qh, vh),
            )
            if sel_loader is None:
                sel_loader = _make_sel_chunk_loader(
                    select_seqs, load_sel, train_chunks
                )
            s_sel = _score_torch_probe_chunked(
                select_seqs,
                chunk_size,
                sel_loader,
                fwd_cur,
            ).reshape(y_sel.size, n_sel_conditions)
            crit = float(worst_condition_auroc(s_sel[None], y_sel)[0])
            if (crit > best_crit + SLACK) or (
                abs(crit - best_crit) <= SLACK and (lam > best_lam + SLACK)
            ):
                best_crit = crit
                best_lam = float(lam)
                best_layer = global_layer
                best_local_layer = layer
                best_sel = s_sel
                best_state_cpu = tuple(
                    p.detach().cpu().clone() for p in (w1, b1, qh, vh, b_out)
                )

    assert best_state_cpu is not None
    w1_c, b1_c, qh_c, vh_c, bout_c = best_state_cpu
    win_mean_cpu = np.asarray(
        std.mean[best_local_layer], dtype=np.float32
    ).copy()
    win_inv_rms = float(1.0 / float(std.rms[best_local_layer]))

    def predict(seqs: TokenSequences) -> Float64Array:
        m_dev = torch.as_tensor(win_mean_cpu, dtype=torch.float32, device=dev)
        ir_dev = torch.tensor(win_inv_rms, dtype=torch.float32, device=dev)
        w1_d, b1_d, qh_d, vh_d, bout_d = (
            w1_c.to(dev),
            b1_c.to(dev),
            qh_c.to(dev),
            vh_c.to(dev),
            bout_c.to(dev),
        )
        return _score_torch_probe_chunked(
            seqs,
            chunk_size,
            lambda sq, a, b_end: _pad_single_layer_chunk(
                sq, best_layer, a, b_end, m_dev, ir_dev, dev
            ),
            lambda x, m, ln: forward(x, m, ln, w1_d, b1_d, qh_d, vh_d, bout_d),
        )

    rep_out = [predict(r_seq).reshape(-1, n_c) for r_seq, n_c in reports]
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
        predict_fn=predict,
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
    train_seqs: TokenSequences | None,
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
    chunk_size: int = EMA_CHUNK,
    device: str = "cpu",
    standardizer: LayerStandardizer | None = None,
    train_chunk_loader: (
        Callable[[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
        | None
    ) = None,
) -> ComparatorFit:
    """Fits `EMA-Max` (Cunningham et al. 2026): linear streaming probe.

    Trains all-layer linear per-token weights via sliding-window mean (`W=16`)
    softmax-weighted loss and evaluates with streaming `max_t EMA_t`
    (`beta = 2 / (W + 1)`). All candidate penalties in `lambdas` are trained in
    a single chunk pass per epoch with strictly separate parameters, optimizers,
    schedulers, float64 gradient accumulators, and gradient-norm clipping.

    Args:
        train_seqs: Training token sequences, or None when `train_chunk_loader`
            and `standardizer` are supplied for exact streaming training.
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
        chunk_size: Items per gradient-accumulation chunk (default 32).
        device: Torch device.
        standardizer: Optional pre-fitted clean-training `LayerStandardizer`.
            Required when `train_seqs` is None.
        train_chunk_loader: Optional callable `(start, end) -> (x, mask,
            lengths)` returning fresh unstandardized float32 `(B, T, L * d)`,
            bool `(B, T)`, and int64 `(B,)` tensors for items `[start:end]`.
            `x` is standardized in place on `device`.

    Returns:
        Fitted `ComparatorFit` named `"ema_max"`.

    Raises:
        ValueError: If input shapes, `chunk_size`, `lambdas`, `standardizer`,
            or streaming loader arguments are invalid.
    """
    del seed
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    lam_arr = np.asarray(lambdas, dtype=np.float64)
    if lam_arr.ndim != 1 or lam_arr.size == 0:
        raise ValueError("lambdas must be a non-empty 1D sequence")

    if train_seqs is not None:
        y_tr, y_sel = _check_seq_inputs(
            train_seqs,
            labels,
            select_seqs,
            select_labels,
            n_train_renderings,
            n_sel_conditions,
            reports,
        )
        if (
            select_seqs.n_layers != train_seqs.n_layers
            or select_seqs.d_model != train_seqs.d_model
        ):
            raise ValueError(
                "select_seqs layers and width must match train_seqs"
            )
        n_train_items = train_seqs.n_items
        n_layers = train_seqs.n_layers
        d_model = train_seqs.d_model
        std = (
            _fit_clean_standardizer(train_seqs, n_train_renderings)
            if standardizer is None
            else standardizer
        )
    else:
        if train_chunk_loader is None or standardizer is None:
            raise ValueError(
                "train_chunk_loader and standardizer are required when "
                "train_seqs is None"
            )
        y_tr = np.asarray(labels, dtype=np.int64)
        y_sel = np.asarray(select_labels, dtype=np.int64)
        if n_train_renderings < 1 or y_tr.size == 0:
            raise ValueError("labels must be non-empty and renderings >= 1")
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
        n_train_items = int(y_tr.size) * n_train_renderings
        n_layers = select_seqs.n_layers
        d_model = select_seqs.d_model
        std = standardizer

    check_standardizer_shape(std, n_layers, d_model)

    dev = _resolve_device(device)
    row_y = np.repeat(y_tr, n_train_renderings)
    y_f64 = torch.as_tensor(row_y, dtype=torch.float64, device=dev)
    all_layers = tuple(range(n_layers))
    mean_cat, inv_rms_cat = _selected_std_vectors(std, all_layers, d_model, dev)
    width = n_layers * d_model
    n_lam = int(lam_arr.size)

    def load_train_chunk(
        start: int, end: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if train_chunk_loader is not None:
            x_raw, m_raw, l_raw = train_chunk_loader(start, end)
            x_t = x_raw.to(device=dev, dtype=torch.float32)
            m_t = m_raw.to(device=dev, dtype=torch.bool)
            l_t = l_raw.to(device=dev, dtype=torch.int64)
            x_t.sub_(mean_cat).mul_(inv_rms_cat)
            x_t.masked_fill_(~m_t.unsqueeze(-1), 0.0)
            return x_t, m_t, l_t
        assert train_seqs is not None
        return _pad_selected_layers_chunk(
            train_seqs, all_layers, start, end, mean_cat, inv_rms_cat, dev
        )

    tr_cached = (
        load_train_chunk(0, n_train_items)
        if n_train_items <= chunk_size
        else None
    )

    def train_forward(
        x: torch.Tensor,
        mask: torch.Tensor,
        lengths: torch.Tensor,
        w: torch.Tensor,
        b: torch.Tensor,
    ) -> torch.Tensor:
        tok = torch.matmul(x, w)  # (B, T)
        full_mean = (tok * mask.to(tok.dtype)).sum(dim=-1) / lengths.to(
            tok.dtype
        )
        if x.shape[1] < window:
            return full_mean + b
        win_means = tok.unfold(-1, window, 1).mean(dim=-1)  # (B, n_win)
        win_valid = mask.unfold(-1, window, 1).all(dim=-1)
        has_win = lengths >= window
        safe_valid = win_valid.clone()
        safe_valid[~has_win, 0] = True
        weights = torch.softmax(
            win_means.masked_fill(~safe_valid, float("-inf")), dim=-1
        )
        long_score = (weights * win_means).sum(dim=-1)
        return torch.where(has_win, long_score, full_mean) + b

    def infer_ema_folded_batch(
        seqs: TokenSequences,
        w_raws: Sequence[Float64Array],
        b_raws: Sequence[float],
    ) -> Float64Array:
        n_k = len(w_raws)
        out = np.empty((n_k, seqs.n_items), dtype=np.float64)
        scratch = Float64Scratch()
        for pos_a in range(0, seqs.n_items, SCORE_CHUNK_ITEMS):
            pos_b = min(pos_a + SCORE_CHUNK_ITEMS, seqs.n_items)
            tok_a = int(seqs.offsets[pos_a])
            tok_b = int(seqs.offsets[pos_b])
            local_offs = seqs.offsets[pos_a : pos_b + 1] - tok_a
            tok_k = np.empty((n_k, tok_b - tok_a), dtype=np.float64)
            for k, b_raw in enumerate(b_raws):
                tok_k[k, :] = b_raw
            for layer_i in range(n_layers):
                chunk64 = scratch.load(seqs.data, layer_i, slice(tok_a, tok_b))
                for k, w_raw in enumerate(w_raws):
                    tok_k[k] += chunk64 @ w_raw[layer_i]
            for k in range(n_k):
                out[k, pos_a:pos_b] = ema_max_scores(
                    tok_k[k], local_offs, window=window
                )
        return out

    ws = [
        torch.zeros(width, dtype=torch.float32, device=dev, requires_grad=True)
        for _ in range(n_lam)
    ]
    bs = [
        torch.zeros((), dtype=torch.float32, device=dev, requires_grad=True)
        for _ in range(n_lam)
    ]
    opts = [torch.optim.Adam((ws[k], bs[k]), lr=lr) for k in range(n_lam)]
    scheds = [
        torch.optim.lr_scheduler.CosineAnnealingLR(
            opts[k], T_max=max(1, epochs)
        )
        for k in range(n_lam)
    ]
    inv_n = 1.0 / float(n_train_items)

    if tr_cached is not None:
        x_single, m_single, l_single = tr_cached
        for _ in range(epochs):
            for k in range(n_lam):
                opts[k].zero_grad(set_to_none=True)
                logits_k = train_forward(
                    x_single, m_single, l_single, ws[k], bs[k]
                )
                loss_k = (
                    fn.binary_cross_entropy_with_logits(
                        logits_k.to(torch.float64), y_f64, reduction="sum"
                    )
                    * inv_n
                )
                loss_k.backward()  # type: ignore[no-untyped-call]
                lam_k = float(lam_arr[k])
                if lam_k > 0.0:
                    reg_k = (ws[k].to(torch.float64) ** 2).sum()
                    (0.5 * lam_k * reg_k).backward()  # type: ignore[no-untyped-call]
                torch.nn.utils.clip_grad_norm_((ws[k], bs[k]), max_norm=5.0)
                opts[k].step()
                scheds[k].step()
    else:
        grad_accs = [
            (
                torch.zeros_like(ws[k], dtype=torch.float64),
                torch.zeros_like(bs[k], dtype=torch.float64),
            )
            for k in range(n_lam)
        ]
        # A streaming loader keeps its own host and disk tiers; a second
        # host tier here would double its RAM footprint.
        load_cached_chunk = _EpochChunkCache(
            load_train_chunk,
            host_budget=0 if train_chunk_loader is not None else None,
        )
        for _ in range(epochs):
            for acc_w, acc_b in grad_accs:
                acc_w.zero_()
                acc_b.zero_()
            for start in range(0, n_train_items, chunk_size):
                end = min(start + chunk_size, n_train_items)
                x_c, m_c, l_c = load_cached_chunk(start, end)
                y_c = y_f64[start:end]
                for k in range(n_lam):
                    opts[k].zero_grad(set_to_none=True)
                    logits_k = train_forward(x_c, m_c, l_c, ws[k], bs[k])
                    loss_k = fn.binary_cross_entropy_with_logits(
                        logits_k.to(torch.float64), y_c, reduction="sum"
                    )
                    loss_k.backward()  # type: ignore[no-untyped-call]
                    g_w = ws[k].grad
                    if g_w is not None:
                        grad_accs[k][0].add_(g_w.to(torch.float64))
                    g_b = bs[k].grad
                    if g_b is not None:
                        grad_accs[k][1].add_(g_b.to(torch.float64))
            for k in range(n_lam):
                opts[k].zero_grad(set_to_none=True)
                lam_k = float(lam_arr[k])
                if lam_k > 0.0:
                    reg_k = (ws[k].to(torch.float64) ** 2).sum()
                    (0.5 * lam_k * reg_k).backward()  # type: ignore[no-untyped-call]
                for acc, p in zip(grad_accs[k], (ws[k], bs[k]), strict=True):
                    total = acc * inv_n
                    if p.grad is not None:
                        total = total + p.grad.to(torch.float64)
                    p.grad = total.to(p.dtype)
                torch.nn.utils.clip_grad_norm_((ws[k], bs[k]), max_norm=5.0)
                opts[k].step()
                scheds[k].step()
        del load_cached_chunk

    w_raws: list[Float64Array] = []
    b_raws: list[float] = []
    for k in range(n_lam):
        w_np = ws[k].detach().cpu().numpy().astype(np.float64)
        b_val = float(bs[k].detach().cpu().item())
        w_raw = np.asarray(
            w_np.reshape(n_layers, d_model) / std.rms[:, None], dtype=np.float64
        )
        b_raw = float(b_val - float(np.sum(std.mean * w_raw)))
        w_raws.append(w_raw)
        b_raws.append(b_raw)

    sel_all = infer_ema_folded_batch(select_seqs, w_raws, b_raws).reshape(
        n_lam, y_sel.size, n_sel_conditions
    )

    best_crit = -np.inf
    best_lam = -np.inf
    best_sel = np.zeros((y_sel.size, n_sel_conditions), dtype=np.float64)
    best_wb: tuple[Float64Array, float] | None = None
    for k, lam in enumerate(lam_arr):
        s_sel = sel_all[k]
        crit = float(worst_condition_auroc(s_sel[None], y_sel)[0])
        if (crit > best_crit + SLACK) or (
            abs(crit - best_crit) <= SLACK and (lam > best_lam + SLACK)
        ):
            best_crit = crit
            best_lam = float(lam)
            best_sel = s_sel
            best_wb = (w_raws[k], b_raws[k])

    assert best_wb is not None
    w_raw_win, b_raw_win = best_wb

    def predict(seqs: TokenSequences) -> Float64Array:
        return np.asarray(
            infer_ema_folded_batch(seqs, (w_raw_win,), (b_raw_win,))[0],
            dtype=np.float64,
        )

    rep_out = [predict(r_seq).reshape(-1, n_c) for r_seq, n_c in reports]
    return ComparatorFit(
        name="ema_max",
        criterion=best_crit,
        select_scores=best_sel,
        report_scores=rep_out,
        params={"lambda": best_lam, "window": int(window)},
        layer_weights=w_raw_win,
        predict_fn=predict,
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
    layer_offset: int = 0,
    standardizer: LayerStandardizer | None = None,
    train_mean: Float64Array | None = None,
) -> ComparatorFit:
    """Fits `Goodfire Rolling-Max` (Dec 2026): linear probe + W=16 rolling max.

    Args:
        train_seqs: Training token sequences (all layers or one contiguous
            layer shard starting at `layer_offset`).
        labels: Binary training labels `(n_train,)`.
        select_seqs: Full selection token sequences.
        select_labels: Binary selection labels `(n_sel,)`.
        n_train_renderings: Renderings per training text.
        n_sel_conditions: Conditions per selection text.
        reports: Optional `(report_seqs, n_conditions)` blocks.
        window: Rolling mean window width `W` (default 16).
        lambdas: L2 penalty grid.
        device: Torch device.
        layer_offset: Starting 0-based global layer index of `train_seqs`.
        standardizer: Optional precomputed `LayerStandardizer` for `train_seqs`.
        train_mean: Optional precomputed `train_seqs.mean_tokens()`.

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
    _validate_layer_offset(
        layer_offset, train_seqs.n_layers, select_seqs.n_layers
    )
    std = (
        _fit_clean_standardizer(train_seqs, n_train_renderings)
        if standardizer is None
        else _validate_standardizer(
            standardizer, train_seqs.n_layers, train_seqs.d_model
        )
    )
    row_y = np.repeat(y_tr, n_train_renderings)
    lam_arr = np.asarray(lambdas, dtype=np.float64)
    raw_mean = (
        train_seqs.mean_tokens()
        if train_mean is None
        else _validate_train_mean(train_mean, train_seqs).copy()
    )
    tr_mean_std = _transform_array_inplace(std, raw_mean)
    grid_w, grid_b = fit_l2_logistic_weights(
        tr_mean_std, row_y, lam_arr, per_layer=False, device=device
    )
    del tr_mean_std
    n_layers = train_seqs.n_layers
    w_raw_grid = np.asarray(grid_w / std.rms[:, None, None], dtype=np.float64)
    b_raw_grid = np.asarray(
        grid_b - np.einsum("lgd,ld->lg", w_raw_grid, std.mean), dtype=np.float64
    )

    sel_flat = np.empty(
        (n_layers, lam_arr.size, select_seqs.n_items), dtype=np.float64
    )
    sel_scratch = Float64Scratch()
    for layer_i in range(n_layers):
        global_layer = layer_offset + layer_i
        w_l = w_raw_grid[layer_i]
        b_l = b_raw_grid[layer_i]
        for pos_a in range(0, select_seqs.n_items, SCORE_CHUNK_ITEMS):
            pos_b = min(pos_a + SCORE_CHUNK_ITEMS, select_seqs.n_items)
            tok_a = int(select_seqs.offsets[pos_a])
            tok_b = int(select_seqs.offsets[pos_b])
            local_offs = select_seqs.offsets[pos_a : pos_b + 1] - tok_a
            chunk64 = sel_scratch.load(
                select_seqs.data, global_layer, slice(tok_a, tok_b)
            )
            tok = (chunk64 @ w_l.T + b_l[None, :]).T
            # Column 2 of each grid entry's 4-stat block is rolling_max_W.
            rmax = trajectory_stats(tok, local_offs, window=window)[:, 2::4]
            sel_flat[layer_i, :, pos_a:pos_b] = rmax.T

    sel_grid = sel_flat.reshape(
        n_layers, lam_arr.size, y_sel.size, n_sel_conditions
    )
    crit = worst_condition_auroc(sel_grid, y_sel)
    best_j = pick_grid(crit, lam_arr)
    idx = np.arange(n_layers)
    layer = pick_layer(crit[idx, best_j], lam_arr[best_j])
    best_global_layer = layer_offset + layer
    j_win = int(best_j[layer])
    w_raw_win = w_raw_grid[layer, j_win].copy()
    b_raw_win = float(b_raw_grid[layer, j_win])

    def predict(seqs: TokenSequences) -> Float64Array:
        out = np.empty(seqs.n_items, dtype=np.float64)
        scratch = Float64Scratch()
        for pos_a in range(0, seqs.n_items, SCORE_CHUNK_ITEMS):
            pos_b = min(pos_a + SCORE_CHUNK_ITEMS, seqs.n_items)
            tok_a = int(seqs.offsets[pos_a])
            tok_b = int(seqs.offsets[pos_b])
            local_offs = seqs.offsets[pos_a : pos_b + 1] - tok_a
            chunk64 = scratch.load(
                seqs.data, best_global_layer, slice(tok_a, tok_b)
            )
            tok_r = (chunk64 @ w_raw_win + b_raw_win)[None, :]
            out[pos_a:pos_b] = trajectory_stats(
                tok_r, local_offs, window=window
            )[:, 2]
        return out

    rep_out = [predict(r_seq).reshape(-1, n_c) for r_seq, n_c in reports]
    return ComparatorFit(
        name="goodfire_rolling_max",
        criterion=float(crit[layer, j_win]),
        select_scores=np.asarray(sel_grid[layer, j_win], dtype=np.float64),
        report_scores=rep_out,
        params={
            "layer": int(best_global_layer),
            "lambda": float(lam_arr[j_win]),
            "window": int(window),
        },
        layer_weights=np.asarray(w_raw_win[None, :], dtype=np.float64),
        predict_fn=predict,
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
    chunk_size: int = SINGLE_LAYER_CHUNK,
    device: str = "cpu",
    layer_offset: int = 0,
    standardizer: LayerStandardizer | None = None,
) -> ComparatorFit:
    """Fits `Goodfire Covariance-Span` (Dec 2026) on the best single layer.

    Computes `l_t = W_L z_t`, `r_t = W_R z_t`, `C = mean_t(l_t r_t^T)`,
    `F_ij = C_ij / ((a_i + eps)(b_j + eps))^power`, and bilinear readout
    `logit_1 - logit_0`.

    Args:
        train_seqs: Training token sequences (all layers or one contiguous
            layer shard starting at `layer_offset`).
        labels: Binary training labels `(n_train,)`.
        select_seqs: Full selection token sequences.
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
        chunk_size: Items per gradient-accumulation and inference chunk.
        device: Torch device.
        layer_offset: Starting 0-based global layer index of `train_seqs`.
        standardizer: Optional precomputed `LayerStandardizer` for `train_seqs`.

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
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    _validate_layer_offset(
        layer_offset, train_seqs.n_layers, select_seqs.n_layers
    )
    std = (
        _fit_clean_standardizer(train_seqs, n_train_renderings)
        if standardizer is None
        else _validate_standardizer(
            standardizer, train_seqs.n_layers, train_seqs.d_model
        )
    )
    dev = _resolve_device(device)
    row_y = np.repeat(y_tr, n_train_renderings)
    y_t = torch.as_tensor(row_y, dtype=torch.float32, device=dev)
    lam_arr = np.asarray(lambdas, dtype=np.float64)
    n_layers = train_seqs.n_layers
    d_model = train_seqs.d_model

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
    best_layer = layer_offset
    best_local_layer = 0
    best_sel = np.zeros((y_sel.size, n_sel_conditions), dtype=np.float64)
    best_state_cpu: tuple[torch.Tensor, ...] | None = None

    for layer in range(n_layers):
        global_layer = layer_offset + layer
        mean_t = torch.as_tensor(
            std.mean[layer], dtype=torch.float32, device=dev
        )
        inv_rms_t = torch.tensor(
            1.0 / float(std.rms[layer]), dtype=torch.float32, device=dev
        )

        def load_train(
            start: int,
            end: int,
            lyr: int = layer,
            m_t: torch.Tensor = mean_t,
            ir_t: torch.Tensor = inv_rms_t,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return _pad_single_layer_chunk(
                train_seqs, lyr, start, end, m_t, ir_t, dev
            )

        def load_sel(
            seqs: TokenSequences,
            start: int,
            end: int,
            g_lyr: int = global_layer,
            m_t: torch.Tensor = mean_t,
            ir_t: torch.Tensor = inv_rms_t,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return _pad_single_layer_chunk(
                seqs, g_lyr, start, end, m_t, ir_t, dev
            )

        train_chunks = _EpochChunkCache(load_train)
        sel_loader: (
            Callable[[TokenSequences, int, int], ChunkTensors] | None
        ) = None

        for lam in lam_arr:
            gen = torch.Generator(device=dev)
            gen.manual_seed(seed + global_layer * 131 + 23)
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
            fwd_cur = partial(
                forward,
                w_l=w_l,
                b_l=b_l,
                w_r=w_r,
                b_r=b_r,
                u1=u1,
                u0=u0,
                b1=b1,
                b0=b0,
            )

            _train_torch_probe_chunked(
                train_seqs.n_items,
                chunk_size,
                train_chunks,
                fwd_cur,
                params_cur,
                y_t,
                float(lam),
                epochs=epochs,
                lr=lr,
                l2_params=(w_l, w_r, u1, u0),
            )
            if sel_loader is None:
                sel_loader = _make_sel_chunk_loader(
                    select_seqs, load_sel, train_chunks
                )
            s_sel = _score_torch_probe_chunked(
                select_seqs,
                chunk_size,
                sel_loader,
                fwd_cur,
            ).reshape(y_sel.size, n_sel_conditions)
            crit = float(worst_condition_auroc(s_sel[None], y_sel)[0])
            if (crit > best_crit + SLACK) or (
                abs(crit - best_crit) <= SLACK and (lam > best_lam + SLACK)
            ):
                best_crit = crit
                best_lam = float(lam)
                best_layer = global_layer
                best_local_layer = layer
                best_sel = s_sel
                best_state_cpu = tuple(
                    p.detach().cpu().clone() for p in params_cur
                )

    assert best_state_cpu is not None
    wl_c, bl_c, wr_c, br_c, u1_c, u0_c, b1_c, b0_c = best_state_cpu
    win_mean_cpu = np.asarray(
        std.mean[best_local_layer], dtype=np.float32
    ).copy()
    win_inv_rms = float(1.0 / float(std.rms[best_local_layer]))

    def predict(seqs: TokenSequences) -> Float64Array:
        m_dev = torch.as_tensor(win_mean_cpu, dtype=torch.float32, device=dev)
        ir_dev = torch.tensor(win_inv_rms, dtype=torch.float32, device=dev)
        wl_d, bl_d, wr_d, br_d = (
            wl_c.to(dev),
            bl_c.to(dev),
            wr_c.to(dev),
            br_c.to(dev),
        )
        u1_d, u0_d, b1_d, b0_d = (
            u1_c.to(dev),
            u0_c.to(dev),
            b1_c.to(dev),
            b0_c.to(dev),
        )
        return _score_torch_probe_chunked(
            seqs,
            chunk_size,
            lambda sq, a, b_end: _pad_single_layer_chunk(
                sq, best_layer, a, b_end, m_dev, ir_dev, dev
            ),
            lambda x, m, ln: forward(
                x, m, ln, wl_d, bl_d, wr_d, br_d, u1_d, u0_d, b1_d, b0_d
            ),
        )

    rep_out = [predict(r_seq).reshape(-1, n_c) for r_seq, n_c in reports]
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
        predict_fn=predict,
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
    chunk_size: int = EFC_CHUNK,
    device: str = "cpu",
    train_layer_ids: Sequence[int] | None = None,
    standardizer: LayerStandardizer | None = None,
) -> ComparatorFit:
    """Fits `FAR.AI EFC` (Hollinsworth et al. 2026) across 6 mid-to-late layers.

    Concatenates 6 layers across 30% to 90% depth, linearly projects to
    `d_proj = 64`, forms masked mean and shrinkage covariance (`alpha = 0.1`),
    computes symmetric matrix square root via `eigh`, and combines linear mean
    and 64 bilinear factors.

    Args:
        train_seqs: Training token sequences (all layers, or only the layers in
            `train_layer_ids` when supplied).
        labels: Binary training labels `(n_train,)`.
        select_seqs: Full selection token sequences.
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
        chunk_size: Items per gradient-accumulation and inference chunk.
        device: Torch device.
        train_layer_ids: Optional global 0-based layer indices corresponding to
            the layers present in `train_seqs`. Preserved in `params["layers"]`
            and used to index `select_seqs`, `reports`, and `predict`.
        standardizer: Optional precomputed `LayerStandardizer` matching
            `train_seqs.n_layers`.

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
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    if train_layer_ids is None:
        layer_ids = _efc_layer_indices(
            train_seqs.n_layers, max_layers=EFC_LAYERS
        )
        train_load_layers = layer_ids
    else:
        layer_ids = tuple(int(i) for i in train_layer_ids)
        if not layer_ids or len(layer_ids) != train_seqs.n_layers:
            raise ValueError(
                "train_layer_ids must be non-empty and match "
                "train_seqs.n_layers"
            )
        if len(set(layer_ids)) != len(layer_ids):
            raise ValueError("train_layer_ids must not contain duplicates")
        if min(layer_ids) < 0 or max(layer_ids) >= select_seqs.n_layers:
            raise ValueError(
                "train_layer_ids out of range for select_seqs.n_layers"
            )
        train_load_layers = tuple(range(len(layer_ids)))

    std = (
        _fit_clean_standardizer(train_seqs, n_train_renderings)
        if standardizer is None
        else _validate_standardizer(
            standardizer, train_seqs.n_layers, train_seqs.d_model
        )
    )
    dev = _resolve_device(device)
    row_y = np.repeat(y_tr, n_train_renderings)
    y_t = torch.as_tensor(row_y, dtype=torch.float32, device=dev)
    d_model = train_seqs.d_model
    mean_cat, inv_rms_cat = _selected_std_vectors(
        std, train_load_layers, d_model, dev
    )
    in_dim = len(layer_ids) * d_model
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
        eye_mat: torch.Tensor,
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
        cov = (1.0 - shrinkage) * cov_raw + shrinkage * eye_mat.unsqueeze(0)
        m_sqrt = sym_matrix_sqrt(cov)
        lin_term = torch.matmul(mean_u, w_mean)
        bilin_term = torch.einsum("bij,jk,ik,k->b", m_sqrt, q_fac, p_fac, c_fac)
        return lin_term + bilin_term + b_out

    def load_train_chunk(
        start: int, end: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _pad_selected_layers_chunk(
            train_seqs,
            train_load_layers,
            start,
            end,
            mean_cat,
            inv_rms_cat,
            dev,
        )

    def load_eval_chunk(
        seqs: TokenSequences, start: int, end: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _pad_selected_layers_chunk(
            seqs, layer_ids, start, end, mean_cat, inv_rms_cat, dev
        )

    train_chunks = _EpochChunkCache(load_train_chunk)
    sel_loader: Callable[[TokenSequences, int, int], ChunkTensors] | None = None

    best_crit = -np.inf
    best_lam = -np.inf
    best_sel = np.zeros((y_sel.size, n_sel_conditions), dtype=np.float64)
    best_state_cpu: tuple[torch.Tensor, ...] | None = None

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
        params_cur = (w_proj, b_proj, w_mean, p_fac, q_fac, c_fac, b_out)

        fwd_cur = partial(
            forward,
            w_proj=w_proj,
            b_proj=b_proj,
            w_mean=w_mean,
            p_fac=p_fac,
            q_fac=q_fac,
            c_fac=c_fac,
            b_out=b_out,
            eye_mat=eye_d,
        )

        _train_torch_probe_chunked(
            train_seqs.n_items,
            chunk_size,
            train_chunks,
            fwd_cur,
            params_cur,
            y_t,
            float(lam),
            epochs=epochs,
            lr=lr,
            l2_params=(w_proj, w_mean, p_fac, q_fac, c_fac),
        )
        if sel_loader is None:
            sel_loader = _make_sel_chunk_loader(
                select_seqs, load_eval_chunk, train_chunks
            )
        s_sel = _score_torch_probe_chunked(
            select_seqs,
            chunk_size,
            sel_loader,
            fwd_cur,
        ).reshape(y_sel.size, n_sel_conditions)
        crit = float(worst_condition_auroc(s_sel[None], y_sel)[0])
        if (crit > best_crit + SLACK) or (
            abs(crit - best_crit) <= SLACK and (lam > best_lam + SLACK)
        ):
            best_crit = crit
            best_lam = float(lam)
            best_sel = s_sel
            best_state_cpu = tuple(p.detach().cpu().clone() for p in params_cur)

    assert best_state_cpu is not None
    wp_c, bp_c, wm_c, pf_c, qf_c, cf_c, bo_c = best_state_cpu
    mean_cat_cpu = mean_cat.detach().cpu().clone()
    inv_rms_cat_cpu = inv_rms_cat.detach().cpu().clone()

    def predict(seqs: TokenSequences) -> Float64Array:
        m_dev = mean_cat_cpu.to(dev)
        ir_dev = inv_rms_cat_cpu.to(dev)
        eye_dev = torch.eye(d_proj, dtype=torch.float32, device=dev)
        wp_d, bp_d, wm_d = wp_c.to(dev), bp_c.to(dev), wm_c.to(dev)
        pf_d, qf_d, cf_d, bo_d = (
            pf_c.to(dev),
            qf_c.to(dev),
            cf_c.to(dev),
            bo_c.to(dev),
        )
        return _score_torch_probe_chunked(
            seqs,
            chunk_size,
            lambda sq, a, b_end: _pad_selected_layers_chunk(
                sq, layer_ids, a, b_end, m_dev, ir_dev, dev
            ),
            lambda x, m, ln: forward(
                x, m, ln, wp_d, bp_d, wm_d, pf_d, qf_d, cf_d, bo_d, eye_dev
            ),
        )

    rep_out = [predict(r_seq).reshape(-1, n_c) for r_seq, n_c in reports]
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
        predict_fn=predict,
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
    standardizer: LayerStandardizer | None = None,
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
        standardizer: Optional precomputed clean-training `LayerStandardizer`.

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
    std, _, tr_last_all, sel_last = _standardize_last_tokens(
        train_seqs,
        select_seqs,
        n_train_renderings,
        standardizer=standardizer,
    )
    dev = _resolve_device(device)
    n_layers = train_seqs.n_layers
    d_model = train_seqs.d_model
    n_texts = int(y_tr.size)
    k_env = n_train_renderings
    tr_last = tr_last_all.reshape(n_layers, n_texts, k_env, d_model)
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
    w_raw, b_raw = _fold_single_layer(std, None, best_layer, w0_win, b0_win)

    def predict(seqs: TokenSequences) -> Float64Array:
        last_idx = seqs.offsets[1:] - 1
        h = np.asarray(seqs.data[best_layer, last_idx, :], dtype=np.float64)
        return np.asarray(h @ w_raw + b_raw, dtype=np.float64)

    rep_out = [predict(r_seq).reshape(-1, n_c) for r_seq, n_c in reports]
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
        layer_weights=np.asarray(w_raw[None, :], dtype=np.float64),
        predict_fn=predict,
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

    def predict_text(texts: Sequence[str]) -> Float64Array:
        return np.asarray(
            win_model.decision_function(vectorizer.transform(texts)),
            dtype=np.float64,
        )

    rep_out = [
        predict_text(rep_texts).reshape(-1, n_c) for rep_texts, n_c in reports
    ]
    return ComparatorFit(
        name="tfidf",
        criterion=float(crit[best_idx]),
        select_scores=np.asarray(sel_grid[best_idx], dtype=np.float64),
        report_scores=rep_out,
        params=MappingProxyType({"lambda": float(lam_arr[best_idx])}),
        predict_text_fn=predict_text,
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
