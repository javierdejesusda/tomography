"""Depth-Fused Multi-Scale Linear-Trajectory Probe with Orthogonalization.

Implements `DMLT-Orth` from sections 5.1 to 5.3 of
`docs/preregistration-i3-sota-reader.md`:

- Scalar-RMS per-layer standardization on clean training activations.
- Unlabeled paired-level decoy-subspace orthogonalization (`Q_paired_k`)
  with a clean-CV rank guard, plus ablation subspace builders (`Q_prd3`,
  `Q_hyb13`).
- Per-layer convex L2 logistic trajectory direction on `[z_last, z_mean]`,
  four per-layer trajectory summary statistics (`last`, `mean`,
  `rolling_max_W`, `spread`), 5-fold pair/group OOF cross-fitting, and
  convex prior-shrunk depth fusion (`ShrunkStack`).
"""

from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import replace
from types import MappingProxyType
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import cho_factor
from scipy.linalg import cho_solve
from scipy.optimize import minimize
from scipy.special import expit
import torch
import torch.nn.functional as fn

from tomography.reading import multireadout as mr
from tomography.reading.invariance import pair_matrix
from tomography.reading.metrics import auroc
from tomography.reading.text_reader import pick_grid
from tomography.reading.text_reader import worst_condition_auroc

FloatArray = NDArray[np.floating]
Float64Array = NDArray[np.float64]
Float32Array = NDArray[np.float32]
IntArray = NDArray[np.int64]

LAMBDAS: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
STACK_LAMBDAS: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0)
CANDIDATE_RANKS: tuple[int, ...] = (0, 3, 6, 10, 13)
ROLLING_WINDOW = 10
CLEAN_GUARD_TOL = 0.005
SLACK = 1e-12
RMS_FLOOR = 1e-6
SVD_TOL = 1e-10
N_FOLDS = 5
SCORE_CHUNK_ITEMS = 256
LOGISTIC_CHUNK_BYTES = 256 * 1024 * 1024
CUDA_LOGISTIC_CHUNK_BYTES = 1024 * 1024 * 1024
STAT_NAMES: tuple[str, ...] = ("last", "mean", "rolling_max", "spread")


@dataclass(frozen=True, eq=False)
class TokenSequences:
    """Ragged per-token activations across layers.

    Attributes:
        data: Float32 token rows of shape `(L, total_tokens, d)`.
        offsets: Int64 prefix offsets of shape `(n_items + 1,)`, strictly
            increasing with `offsets[0] == 0` and `offsets[-1] == total_tokens`.
    """

    data: Float32Array
    offsets: IntArray

    def __post_init__(self) -> None:
        """Validates shapes and monotonically increasing offsets.

        Raises:
            ValueError: If shapes disagree or an item has zero tokens.
        """
        if isinstance(self.data, np.ndarray) and self.data.dtype == np.float32:
            data: Float32Array = self.data
        else:
            data = np.asarray(self.data, dtype=np.float32)
        offsets = np.asarray(self.offsets, dtype=np.int64)
        if data.ndim != 3:
            raise ValueError(f"data must be 3D (L, T, d), got {data.shape}")
        if offsets.ndim != 1 or offsets.size < 2:
            raise ValueError("offsets must be 1D with at least 2 entries")
        if int(offsets[0]) != 0 or int(offsets[-1]) != data.shape[1]:
            raise ValueError(
                "offsets must start at 0 and end at total token count"
            )
        if np.any(np.diff(offsets) <= 0):
            raise ValueError("every item must have at least one token")
        object.__setattr__(self, "data", data)
        object.__setattr__(self, "offsets", offsets)

    @property
    def n_layers(self) -> int:
        """Number of layers `L`."""
        return int(self.data.shape[0])

    @property
    def n_items(self) -> int:
        """Number of sequences."""
        return int(self.offsets.size - 1)

    @property
    def d_model(self) -> int:
        """Hidden width `d`."""
        return int(self.data.shape[2])

    @property
    def lengths(self) -> IntArray:
        """Token count `T_i` per sequence, shape `(n_items,)`."""
        return np.asarray(np.diff(self.offsets), dtype=np.int64)

    @classmethod
    def from_lists(cls, sequences: Sequence[FloatArray]) -> "TokenSequences":
        """Packs a sequence of `(L, T_i, d)` arrays into one `TokenSequences`.

        Args:
            sequences: Non-empty sequence of `(L, T_i, d)` arrays.

        Returns:
            Packed `TokenSequences`.

        Raises:
            ValueError: If `sequences` is empty or shapes are inconsistent.
        """
        if not sequences:
            raise ValueError("sequences must be non-empty")
        arrays = [np.asarray(seq, dtype=np.float32) for seq in sequences]
        first = arrays[0]
        if first.ndim != 3:
            raise ValueError(f"each sequence must be 3D, got {first.shape}")
        n_layers, _, d_model = first.shape
        lengths: list[int] = []
        for idx, arr in enumerate(arrays):
            if arr.ndim != 3 or (arr.shape[0], arr.shape[2]) != (
                n_layers,
                d_model,
            ):
                raise ValueError(
                    f"sequence {idx} shape {arr.shape} disagrees with "
                    f"({n_layers}, T, {d_model})"
                )
            if arr.shape[1] < 1:
                raise ValueError(f"sequence {idx} has zero tokens")
            lengths.append(int(arr.shape[1]))
        offsets = np.zeros(len(arrays) + 1, dtype=np.int64)
        np.cumsum(lengths, out=offsets[1:])
        data = np.concatenate(arrays, axis=1)
        return cls(data=data, offsets=offsets)

    @classmethod
    def from_single_token(cls, features: FloatArray) -> "TokenSequences":
        """Wraps single-token activations `(L, n, d)` as `T_i = 1` sequences.

        Args:
            features: Activations of shape `(L, n, d)`.

        Returns:
            Packed `TokenSequences` with unit lengths.

        Raises:
            ValueError: If `features` is not 3D or has zero items.
        """
        arr = np.asarray(features, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[1] == 0:
            raise ValueError(
                f"features must be 3D with n >= 1, got {arr.shape}"
            )
        offsets = np.arange(arr.shape[1] + 1, dtype=np.int64)
        return cls(data=arr, offsets=offsets)

    def slice_items(
        self, indices: Sequence[int] | IntArray
    ) -> "TokenSequences":
        """Extracts a subset of sequences in the requested item order.

        Args:
            indices: Item indices into `0..n_items-1`.

        Returns:
            A new `TokenSequences` containing only the selected items.

        Raises:
            ValueError: If `indices` is empty or out of bounds.
        """
        idx_arr = np.asarray(indices, dtype=np.int64)
        if idx_arr.ndim != 1 or idx_arr.size == 0:
            raise ValueError("indices must be a non-empty 1D sequence")
        if int(idx_arr.min()) < 0 or int(idx_arr.max()) >= self.n_items:
            raise ValueError("indices out of bounds")
        starts = self.offsets[idx_arr]
        ends = self.offsets[idx_arr + 1]
        lengths = ends - starts
        new_offsets = np.zeros(idx_arr.size + 1, dtype=np.int64)
        np.cumsum(lengths, out=new_offsets[1:])
        total = int(new_offsets[-1])
        out = np.empty((self.n_layers, total, self.d_model), dtype=np.float32)
        for pos, (src_a, src_b, dst_a, dst_b) in enumerate(
            zip(starts, ends, new_offsets[:-1], new_offsets[1:], strict=True)
        ):
            del pos
            out[:, dst_a:dst_b, :] = self.data[:, src_a:src_b, :]
        return TokenSequences(data=out, offsets=new_offsets)

    def last_tokens(self) -> Float64Array:
        """Returns the last token of each sequence, shape `(L, n_items, d)`."""
        last_idx = self.offsets[1:] - 1
        out = np.empty(
            (self.n_layers, self.n_items, self.d_model), dtype=np.float64
        )
        for layer in range(self.n_layers):
            out[layer] = self.data[layer, last_idx, :]
        return out

    def last_tokens_f32(self) -> Float32Array:
        """Returns the last token of each sequence in lossless float32."""
        last_idx = self.offsets[1:] - 1
        out = np.empty(
            (self.n_layers, self.n_items, self.d_model), dtype=np.float32
        )
        for layer in range(self.n_layers):
            out[layer] = self.data[layer, last_idx, :]
        return out

    def mean_tokens(
        self, *, chunk_items: int = SCORE_CHUNK_ITEMS
    ) -> Float64Array:
        """Returns deterministic mean tokens of shape `(L, n_items, d)`."""
        if chunk_items < 1:
            raise ValueError(f"chunk_items must be >= 1, got {chunk_items}")
        n_items = self.n_items
        lengths = self.lengths.astype(np.float64)
        out = np.empty((self.n_layers, n_items, self.d_model), dtype=np.float64)
        scratch = Float64Scratch()
        for layer in range(self.n_layers):
            for start in range(0, n_items, chunk_items):
                end = min(start + chunk_items, n_items)
                tok_a = int(self.offsets[start])
                tok_b = int(self.offsets[end])
                local_offs = self.offsets[start:end] - tok_a
                chunk64 = scratch.load(self.data, layer, slice(tok_a, tok_b))
                sums = np.add.reduceat(chunk64, local_offs, axis=0)
                out[layer, start:end, :] = sums / lengths[start:end, None]
        return out


@dataclass(frozen=True, eq=False)
class LayerStandardizer:
    """Isotropic per-layer scalar-RMS standardizer (section 5.1).

    Attributes:
        mean: Per-dimension clean training mean, shape `(L, d)`.
        rms: Scalar RMS norm per layer, shape `(L,)`, floored at `1.0` when
            at most `eps`.
    """

    mean: Float64Array
    rms: Float64Array

    def transform_array(self, arr: FloatArray) -> Float64Array:
        """Standardizes an array whose axis 0 is layers and last axis is `d`.

        Args:
            arr: Activations of shape `(L, ..., d)`.

        Returns:
            Standardized float64 array of the same shape.
        """
        arr64 = np.asarray(arr, dtype=np.float64)
        extra = (1,) * (arr64.ndim - 2)
        mean = self.mean.reshape(self.mean.shape[0], *extra, self.mean.shape[1])
        rms = self.rms.reshape(self.rms.shape[0], *extra, 1)
        return np.asarray((arr64 - mean) / rms, dtype=np.float64)

    def transform(self, seqs: TokenSequences) -> TokenSequences:
        """Standardizes every token of `seqs` in float64, returned as float32.

        Args:
            seqs: Input token sequences.

        Returns:
            Standardized `TokenSequences`.
        """
        out = np.empty(seqs.data.shape, dtype=np.float32)
        for layer in range(seqs.n_layers):
            layer64 = np.asarray(seqs.data[layer], dtype=np.float64)
            out[layer] = (
                (layer64 - self.mean[layer]) / self.rms[layer]
            ).astype(np.float32)
        return TokenSequences(data=out, offsets=seqs.offsets.copy())


def check_standardizer_shape(
    std: LayerStandardizer, n_layers: int, d_model: int
) -> None:
    """Checks that `std` covers `n_layers` layers of width `d_model`.

    Args:
        std: Standardizer to check.
        n_layers: Expected layer count.
        d_model: Expected residual width.

    Raises:
        ValueError: If the mean or RMS shapes disagree.
    """
    if std.mean.shape != (n_layers, d_model) or std.rms.shape != (n_layers,):
        raise ValueError(
            f"standardizer shape ({std.mean.shape}, {std.rms.shape}) disagrees "
            f"with ({n_layers}, {d_model})"
        )


def check_fold_standardizers(
    fold_standardizers: Sequence[LayerStandardizer],
    n_folds: int,
    n_layers: int,
    d_model: int,
) -> None:
    """Checks one precomputed standardizer per fold, each of the right shape.

    Args:
        fold_standardizers: Precomputed per-fold standardizers.
        n_folds: Number of folds they must match.
        n_layers: Expected layer count.
        d_model: Expected residual width.

    Raises:
        ValueError: If the count or any shape disagrees.
    """
    if len(fold_standardizers) != n_folds:
        raise ValueError(
            f"fold_standardizers length {len(fold_standardizers)} != {n_folds}"
        )
    for f_std in fold_standardizers:
        check_standardizer_shape(f_std, n_layers, d_model)


class Float64Scratch:
    """Converts float32 token chunks to float64 in memory it keeps.

    A fresh `(tokens, d_model)` float64 chunk is over 100 MB, so allocating
    one per chunk spends more time faulting pages in than converting. Every
    `load` overwrites the array the previous one returned. Use one instance
    per thread.
    """

    def __init__(self) -> None:
        """Starts with empty buffers that grow to the largest chunk."""
        self._f64: Float64Array = np.empty(0, dtype=np.float64)
        self._f32: Float32Array = np.empty(0, dtype=np.float32)

    def load(
        self, data: Float32Array, layer: int, selector: slice | IntArray
    ) -> Float64Array:
        """Returns `data[layer, selector, :]` as C-ordered float64.

        Args:
            data: Token activations `(L, n_tokens, d_model)`.
            layer: Layer to read.
            selector: Token slice, or non-negative in-range token indices.

        Returns:
            View of the kept buffer, valid until the next `load`.
        """
        if isinstance(selector, slice):
            src = data[layer, selector, :]
        else:
            d_model = int(data.shape[2])
            need = int(selector.size) * d_model
            if self._f32.size < need:
                self._f32 = np.empty(need, dtype=np.float32)
            src = self._f32[:need].reshape(selector.size, d_model)
            # The indices are in range; "clip" skips the copy "raise" makes.
            np.take(data[layer, :, :], selector, axis=0, out=src, mode="clip")
        if self._f64.size < src.size:
            self._f64 = np.empty(src.size, dtype=np.float64)
        out = self._f64[: src.size].reshape(src.shape)
        np.copyto(out, src)
        return out


def _chunk_token_selector(
    offsets: IntArray, idx_chunk: IntArray
) -> slice | IntArray:
    """Builds a contiguous slice or 1D token index array for `idx_chunk`."""
    if idx_chunk.size == 1 or (
        int(idx_chunk[-1] - idx_chunk[0] + 1) == int(idx_chunk.size)
        and bool(np.all(np.diff(idx_chunk) == 1))
    ):
        return slice(
            int(offsets[idx_chunk[0]]), int(offsets[idx_chunk[-1] + 1])
        )
    starts = offsets[idx_chunk]
    ends = offsets[idx_chunk + 1]
    return np.concatenate(
        [
            np.arange(int(s), int(e), dtype=np.int64)
            for s, e in zip(starts, ends, strict=True)
        ]
    )


def _mean_and_square_sum(
    data: Float32Array,
    layer: int,
    selectors: Sequence[slice | IntArray],
    total_tokens: int,
    scratch: Float64Scratch,
) -> tuple[Float64Array, float]:
    """Returns the token mean and summed squared deviation of one layer."""
    acc = np.zeros(data.shape[2], dtype=np.float64)
    for sel in selectors:
        acc += scratch.load(data, layer, sel).sum(axis=0)
    mean = acc / float(total_tokens)
    sq_sum = 0.0
    for sel in selectors:
        dev = scratch.load(data, layer, sel)
        np.subtract(dev, mean, out=dev)
        np.multiply(dev, dev, out=dev)
        sq_sum += float(np.sum(dev))
    return mean, sq_sum


def fit_layer_standardizer(
    seqs: TokenSequences,
    clean_indices: Sequence[int] | IntArray | None = None,
    *,
    eps: float = RMS_FLOOR,
    chunk_items: int = SCORE_CHUNK_ITEMS,
) -> LayerStandardizer:
    """Computes per-layer mean and scalar RMS strictly on clean training tokens.

    Streams layer-by-layer and item-chunk-by-item-chunk directly from
    `seqs.data` without allocating sliced or full-sequence float64 copies.

    Args:
        seqs: Training token sequences.
        clean_indices: Optional item indices of clean renderings. Uses all
            items when None.
        eps: Floor below which scalar RMS falls back to `1.0`.
        chunk_items: Items processed per streaming chunk.

    Returns:
        Fitted `LayerStandardizer`.

    Raises:
        ValueError: If `chunk_items < 1` or `clean_indices` is invalid.
    """
    if chunk_items < 1:
        raise ValueError(f"chunk_items must be >= 1, got {chunk_items}")
    if clean_indices is None:
        idx_arr = np.arange(seqs.n_items, dtype=np.int64)
    else:
        idx_arr = np.asarray(clean_indices, dtype=np.int64)
        if idx_arr.ndim != 1 or idx_arr.size == 0:
            raise ValueError("clean_indices must be a non-empty 1D sequence")
        if int(idx_arr.min()) < 0 or int(idx_arr.max()) >= seqs.n_items:
            raise ValueError("clean_indices out of bounds")

    total_tokens = int(
        np.sum(seqs.offsets[idx_arr + 1] - seqs.offsets[idx_arr])
    )
    selectors = [
        _chunk_token_selector(seqs.offsets, idx_arr[s : s + chunk_items])
        for s in range(0, idx_arr.size, chunk_items)
    ]
    n_layers = seqs.n_layers
    d_model = seqs.d_model
    mean = np.empty((n_layers, d_model), dtype=np.float64)
    rms = np.empty(n_layers, dtype=np.float64)
    denom_sq = float(total_tokens * d_model)
    scratch = Float64Scratch()
    for layer in range(n_layers):
        layer_mean, sq_sum = _mean_and_square_sum(
            seqs.data, layer, selectors, total_tokens, scratch
        )
        mean[layer] = layer_mean
        rms_val = float(np.sqrt(sq_sum / denom_sq))
        rms[layer] = rms_val if rms_val > eps else 1.0
    return LayerStandardizer(mean=mean, rms=rms)


def fit_clean_standardizer(
    seqs: TokenSequences,
    n_train_renderings: int,
    *,
    chunk_items: int = SCORE_CHUNK_ITEMS,
) -> LayerStandardizer:
    """Fits the standardizer on the clean rendering of every training text.

    Args:
        seqs: Training token sequences in text-major order, rendering 0 clean.
        n_train_renderings: Renderings per training text.
        chunk_items: Items processed per streaming chunk.

    Returns:
        `fit_layer_standardizer` on items `0, R, 2R, ...`.
    """
    clean_indices = np.arange(
        0, seqs.n_items, n_train_renderings, dtype=np.int64
    )
    return fit_layer_standardizer(seqs, clean_indices, chunk_items=chunk_items)


def fit_fold_standardizers(
    seqs: TokenSequences,
    folds: Sequence[tuple[IntArray, IntArray]],
    n_train_renderings: int,
    *,
    chunk_items: int = SCORE_CHUNK_ITEMS,
) -> list[LayerStandardizer]:
    """Fits one clean standardizer per fold on its fitting texts.

    Args:
        seqs: Training token sequences in text-major order, rendering 0 clean.
        folds: `(fit_texts, held_texts)` index pairs from `cluster_pair_folds`.
        n_train_renderings: Renderings per training text.
        chunk_items: Items processed per streaming chunk.

    Returns:
        Per-fold standardizers in `folds` order.
    """
    return [
        fit_layer_standardizer(
            seqs, fit_texts * n_train_renderings, chunk_items=chunk_items
        )
        for fit_texts, _ in folds
    ]


def fit_clean_and_fold_standardizers(
    seqs: TokenSequences,
    folds: Sequence[tuple[IntArray, IntArray]],
    n_train_renderings: int,
    *,
    chunk_items: int = SCORE_CHUNK_ITEMS,
    eps: float = RMS_FLOOR,
) -> tuple[LayerStandardizer, list[LayerStandardizer]]:
    """Fits full and per-fold clean standardizers in one layer-outer pass.

    Bit-identical to calling `fit_clean_standardizer` and
    `fit_fold_standardizers`, while reading each layer's clean tokens from
    `seqs.data` once instead of `2 * (1 + len(folds))` times.

    Args:
        seqs: Training token sequences in text-major order, rendering 0 clean.
        folds: `(fit_texts, held_texts)` index pairs from `cluster_pair_folds`.
        n_train_renderings: Renderings per training text.
        chunk_items: Items processed per streaming chunk.
        eps: Floor below which layer RMS defaults to `1.0`.

    Returns:
        Tuple `(full_std, fold_stds)`.

    Raises:
        ValueError: If `chunk_items < 1`, `n_train_renderings < 1`, or any
            fold index is out of bounds.
    """
    if chunk_items < 1:
        raise ValueError(f"chunk_items must be >= 1, got {chunk_items}")
    if n_train_renderings < 1:
        raise ValueError(
            f"n_train_renderings must be >= 1, got {n_train_renderings}"
        )

    clean_idx = np.arange(0, seqs.n_items, n_train_renderings, dtype=np.int64)
    n_clean = int(clean_idx.size)
    if n_clean == 0:
        raise ValueError("seqs must contain at least one clean item")

    clean_lengths = seqs.offsets[clean_idx + 1] - seqs.offsets[clean_idx]
    clean_offs = np.zeros(n_clean + 1, dtype=np.int64)
    np.cumsum(clean_lengths, out=clean_offs[1:])
    clean_total_tokens = int(clean_offs[-1])

    gather_chunks: list[tuple[int, int, slice | IntArray]] = []
    for s in range(0, n_clean, chunk_items):
        e = min(s + chunk_items, n_clean)
        gather_chunks.append(
            (
                int(clean_offs[s]),
                int(clean_offs[e]),
                _chunk_token_selector(seqs.offsets, clean_idx[s:e]),
            )
        )

    group_specs: list[tuple[int, list[slice | IntArray]]] = []
    group_local_indices: list[IntArray] = [np.arange(n_clean, dtype=np.int64)]
    for fit_texts, _ in folds:
        ft = np.asarray(fit_texts, dtype=np.int64)
        if ft.ndim != 1 or ft.size == 0:
            raise ValueError("fold fit_texts must be a non-empty 1D sequence")
        if int(ft.min()) < 0 or int(ft.max()) >= n_clean:
            raise ValueError("fold fit_texts out of bounds")
        group_local_indices.append(ft)

    for local_idx in group_local_indices:
        total_toks = int(np.sum(clean_lengths[local_idx]))
        sels = [
            _chunk_token_selector(clean_offs, local_idx[s : s + chunk_items])
            for s in range(0, local_idx.size, chunk_items)
        ]
        group_specs.append((total_toks, sels))

    n_groups = len(group_specs)
    n_layers = seqs.n_layers
    d_model = seqs.d_model
    means = [
        np.empty((n_layers, d_model), dtype=np.float64) for _ in range(n_groups)
    ]
    rmss = [np.empty(n_layers, dtype=np.float64) for _ in range(n_groups)]
    layer_clean = np.empty((1, clean_total_tokens, d_model), dtype=np.float32)
    scratch = Float64Scratch()

    for layer in range(n_layers):
        for dst_a, dst_b, src_sel in gather_chunks:
            layer_clean[0, dst_a:dst_b] = seqs.data[layer, src_sel, :]
        for g_idx, (total_toks, sels) in enumerate(group_specs):
            layer_mean, sq_sum = _mean_and_square_sum(
                layer_clean, 0, sels, total_toks, scratch
            )
            means[g_idx][layer] = layer_mean
            rms_val = float(np.sqrt(sq_sum / float(total_toks * d_model)))
            rmss[g_idx][layer] = rms_val if rms_val > eps else 1.0

    full_std = LayerStandardizer(mean=means[0], rms=rmss[0])
    fold_stds = [
        LayerStandardizer(mean=means[i], rms=rmss[i])
        for i in range(1, n_groups)
    ]
    return full_std, fold_stds


def mean_tokens_or_none(
    seqs: TokenSequences, *, chunk_items: int = SCORE_CHUNK_ITEMS
) -> Float64Array | None:
    """Returns mean tokens, or None when every sequence has one token.

    Args:
        seqs: Token sequences.
        chunk_items: Items processed per streaming chunk.

    Returns:
        `seqs.mean_tokens(chunk_items=chunk_items)`, or None for unit lengths.
    """
    if bool(np.all(seqs.lengths == 1)):
        return None
    return seqs.mean_tokens(chunk_items=chunk_items)


@dataclass(frozen=True, eq=False)
class OrthogonalBasis:
    """Per-layer orthonormal projection basis `Q_l` of shape `(d, r_l)`.

    Attributes:
        bases: Tuple of `L` float64 matrices with orthonormal columns.
    """

    bases: tuple[Float64Array, ...]

    @property
    def n_layers(self) -> int:
        """Number of layers `L`."""
        return len(self.bases)

    @property
    def ranks(self) -> tuple[int, ...]:
        """Actual retained rank per layer."""
        return tuple(int(q.shape[1]) for q in self.bases)

    @classmethod
    def empty(cls, n_layers: int, d_model: int) -> "OrthogonalBasis":
        """Builds a zero-rank basis across all layers."""
        return cls(
            tuple(
                np.zeros((d_model, 0), dtype=np.float64)
                for _ in range(n_layers)
            )
        )

    def truncate(self, rank: int) -> "OrthogonalBasis":
        """Returns a basis truncated to at most `rank` columns per layer.

        Args:
            rank: Non-negative maximum rank.

        Returns:
            Truncated `OrthogonalBasis`.

        Raises:
            ValueError: If `rank < 0`.
        """
        if rank < 0:
            raise ValueError(f"rank must be non-negative, got {rank}")
        return OrthogonalBasis(
            tuple(np.asarray(q[:, :rank], dtype=np.float64) for q in self.bases)
        )

    def project_array(self, arr: FloatArray) -> Float64Array:
        """Projects out `Q_l` along the last axis for each layer `l`.

        Args:
            arr: Standardized activations of shape `(L, ..., d)`.

        Returns:
            Projected float64 activations of identical shape.
        """
        arr64 = np.asarray(arr, dtype=np.float64)
        out = np.empty_like(arr64)
        for layer, q in enumerate(self.bases):
            if q.shape[1] == 0:
                out[layer] = arr64[layer]
            else:
                proj = (arr64[layer] @ q) @ q.T
                out[layer] = arr64[layer] - proj
        return out

    def project_sequences(self, seqs: TokenSequences) -> TokenSequences:
        """Projects every token sequence onto `Q_l^perp` per layer.

        Args:
            seqs: Standardized token sequences.

        Returns:
            Orthogonalized `TokenSequences` in float32.
        """
        out = np.empty(seqs.data.shape, dtype=np.float32)
        for layer, q in enumerate(self.bases):
            layer64 = np.asarray(seqs.data[layer], dtype=np.float64)
            if q.shape[1] == 0:
                out[layer] = layer64.astype(np.float32)
            else:
                out[layer] = (layer64 - (layer64 @ q) @ q.T).astype(np.float32)
        return TokenSequences(data=out, offsets=seqs.offsets.copy())


def _top_right_singular_vectors(
    rows: Float64Array, max_rank: int, svd_tol: float
) -> Float64Array:
    """Computes uncentered thin SVD right singular vectors of `rows`."""
    d_model = rows.shape[1]
    if max_rank <= 0 or rows.size == 0:
        return np.zeros((d_model, 0), dtype=np.float64)
    _, singular_values, vt = np.linalg.svd(rows, full_matrices=False)
    if singular_values.size == 0:
        return np.zeros((d_model, 0), dtype=np.float64)
    s_max = float(singular_values[0])
    if s_max <= 0.0:
        return np.zeros((d_model, 0), dtype=np.float64)
    valid = int(np.sum(singular_values > svd_tol * s_max))
    keep = min(max_rank, valid)
    return np.asarray(vt[:keep].T.copy(), dtype=np.float64)


def _append_orthonormal(
    q_base: Float64Array, q_extra: Float64Array, k_extra: int
) -> Float64Array:
    """Appends up to `k_extra` orthonormalized columns from `q_extra`."""
    cols = [q_base[:, j].copy() for j in range(q_base.shape[1])]
    added = 0
    for j in range(q_extra.shape[1]):
        if added >= k_extra:
            break
        vec = q_extra[:, j].copy()
        for _ in range(2):
            for col in cols:
                vec -= float(np.dot(col, vec)) * col
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            cols.append(vec / norm)
            added += 1
    if not cols:
        return np.zeros((q_base.shape[0], 0), dtype=np.float64)
    return np.stack(cols, axis=1)


def _check_pool_pair(
    pool_high: FloatArray, pool_low: FloatArray, rms: FloatArray
) -> tuple[Float64Array, Float64Array, Float64Array]:
    high = np.asarray(pool_high, dtype=np.float64)
    low = np.asarray(pool_low, dtype=np.float64)
    rms64 = np.asarray(rms, dtype=np.float64)
    if high.ndim != 4 or high.shape != low.shape:
        raise ValueError(
            "pool_high and pool_low must have matching 4D shape (L, M, W, d)"
        )
    if rms64.shape != (high.shape[0],) or not np.all(rms64 > 0.0):
        raise ValueError("rms must be positive of shape (L,)")
    return high, low, rms64


def build_paired_subspace(
    pool_high: FloatArray,
    pool_low: FloatArray,
    rms: FloatArray,
    *,
    max_rank: int = 13,
    svd_tol: float = SVD_TOL,
) -> OrthogonalBasis:
    """Builds unlabeled paired-level contrast subspace `Q_paired` (section 5.2).

    Forms `d_{l, i, w} = (h_l(text_i, w, high) - h_l(text_i, w, low)) / rms_l`
    and takes uncentered thin SVD across all `M * W` contrast rows per layer.

    Args:
        pool_high: Final-token activations at `high` levels, `(L, M, W, d)`.
        pool_low: Final-token activations at `low` levels, `(L, M, W, d)`.
        rms: Per-layer scalar RMS norms, `(L,)`.
        max_rank: Maximum number of singular vectors retained per layer.
        svd_tol: Relative singular value threshold (`s_j > svd_tol * s_max`).

    Returns:
        `OrthogonalBasis` with up to `max_rank` orthonormal columns per layer.
    """
    high, low, rms64 = _check_pool_pair(pool_high, pool_low, rms)
    n_layers, m_pool, n_wordings, d_model = high.shape
    bases: list[Float64Array] = []
    for layer in range(n_layers):
        diff = (high[layer] - low[layer]) / rms64[layer]
        rows = diff.reshape(m_pool * n_wordings, d_model)
        bases.append(_top_right_singular_vectors(rows, max_rank, svd_tol))
    return OrthogonalBasis(tuple(bases))


def build_prd3_subspace(
    pool_high: FloatArray,
    pool_low: FloatArray,
    rms: FloatArray,
    *,
    rank: int = 3,
    svd_tol: float = SVD_TOL,
) -> OrthogonalBasis:
    """Builds the `Q_prd3` ablation from wording-averaged paired contrasts.

    Args:
        pool_high: Final-token activations at `high` levels, `(L, M, W, d)`.
        pool_low: Final-token activations at `low` levels, `(L, M, W, d)`.
        rms: Per-layer scalar RMS norms, `(L,)`.
        rank: Maximum rank retained (default 3).
        svd_tol: Relative singular value threshold.

    Returns:
        `OrthogonalBasis` of rank at most `min(rank, W)`.
    """
    high, low, rms64 = _check_pool_pair(pool_high, pool_low, rms)
    bases: list[Float64Array] = []
    for layer in range(high.shape[0]):
        # Average across pool texts per wording: shape (W, d).
        mean_diff = (high[layer] - low[layer]).mean(axis=0) / rms64[layer]
        bases.append(_top_right_singular_vectors(mean_diff, rank, svd_tol))
    return OrthogonalBasis(tuple(bases))


def build_hyb13_subspace(
    pool_high: FloatArray,
    pool_low: FloatArray,
    pool_clean: FloatArray,
    rms: FloatArray,
    *,
    rank_prd: int = 3,
    rank_total: int = 13,
    pool_wrapped: FloatArray | None = None,
    svd_tol: float = SVD_TOL,
) -> OrthogonalBasis:
    """Builds the legacy Stage 1 `Q_hyb13` ablation (`h(wrapped) - h(clean)`).

    Combines `Q_prd3` with top right singular vectors of wording-centered
    `(h(wrapped) - h(clean)) / rms` projected onto `Q_prd3^perp`.

    Args:
        pool_high: Final-token activations at `high` levels, `(L, M, W, d)`.
        pool_low: Final-token activations at `low` levels, `(L, M, W, d)`.
        pool_clean: Clean pool activations, `(L, M, d)`.
        rms: Per-layer scalar RMS norms, `(L,)`.
        rank_prd: Rank of the leading wording-mean block (default 3).
        rank_total: Total target rank (default 13).
        pool_wrapped: Optional wrapped pool activations `(L, M, W', d)`. When
            None, concatenates `pool_high` and `pool_low` along axis 2.
        svd_tol: Relative singular value threshold.

    Returns:
        `OrthogonalBasis` of rank at most `rank_total`.
    """
    high, low, rms64 = _check_pool_pair(pool_high, pool_low, rms)
    clean = np.asarray(pool_clean, dtype=np.float64)
    if clean.shape != (high.shape[0], high.shape[1], high.shape[3]):
        raise ValueError("pool_clean must have shape (L, M, d)")
    wrapped = (
        np.concatenate([high, low], axis=2)
        if pool_wrapped is None
        else np.asarray(pool_wrapped, dtype=np.float64)
    )
    prd = build_prd3_subspace(high, low, rms64, rank=rank_prd, svd_tol=svd_tol)
    k_extra = max(0, rank_total - rank_prd)
    bases: list[Float64Array] = []
    for layer in range(high.shape[0]):
        q_prd = prd.bases[layer]
        diff_z = (wrapped[layer] - clean[layer][:, None, :]) / rms64[layer]
        centered = diff_z - diff_z.mean(axis=0, keepdims=True)
        resid_rows = centered.reshape(-1, high.shape[3])
        if q_prd.shape[1] > 0:
            resid_rows = resid_rows - (resid_rows @ q_prd) @ q_prd.T
        q_res = _top_right_singular_vectors(
            resid_rows, rank_total, svd_tol=svd_tol
        )
        bases.append(_append_orthonormal(q_prd, q_res, k_extra=k_extra))
    return OrthogonalBasis(tuple(bases))


def select_guarded_rank(
    rank_clean: Mapping[int, float],
    rank_worst: Mapping[int, float],
    *,
    clean_tol: float = CLEAN_GUARD_TOL,
    slack: float = SLACK,
) -> int:
    """Applies the clean-CV non-inferiority rank guard (section 5.2).

    A rank `k > 0` is eligible only if `A_sel(k, clean) >= A_sel(0, clean) -
    clean_tol`. Among eligible ranks, selects the `k` maximizing
    `rank_worst[k]` with ties within `slack` broken toward smaller `k`.

    Args:
        rank_clean: Selection clean AUROC keyed by candidate rank `k`.
        rank_worst: Selection worst-condition AUROC keyed by candidate rank `k`.
        clean_tol: Maximum permitted clean selection AUROC drop (default 0.005).
        slack: Tie-breaking tolerance on worst-condition AUROC (default 1e-12).

    Returns:
        Selected candidate rank `k`.

    Raises:
        ValueError: If `rank_clean` and `rank_worst` keys disagree or lack 0
            when positive ranks are evaluated.
    """
    if not rank_clean or set(rank_clean) != set(rank_worst):
        raise ValueError("rank_clean and rank_worst must have matching keys")
    ranks = sorted(rank_clean)
    if len(ranks) == 1:
        return ranks[0]
    if 0 not in rank_clean:
        raise ValueError("rank 0 baseline is required for the clean-CV guard")
    clean_floor = float(rank_clean[0]) - clean_tol - slack
    eligible = [0] + [
        k for k in ranks if k > 0 and float(rank_clean[k]) >= clean_floor
    ]
    best_worst = max(float(rank_worst[k]) for k in eligible)
    for k in eligible:
        if float(rank_worst[k]) >= best_worst - slack:
            return k
    return 0


def _resolve_layer_chunk(
    n_layers: int,
    n_rows: int,
    width: int,
    elem_bytes: int,
    layer_chunk: int | None,
    *,
    chunk_bytes: int = LOGISTIC_CHUNK_BYTES,
) -> int:
    """Chooses layer batch size bounded by `chunk_bytes`."""
    if layer_chunk is not None:
        if layer_chunk < 1:
            raise ValueError(f"layer_chunk must be >= 1, got {layer_chunk}")
        return min(n_layers, layer_chunk)
    bytes_per_layer = max(1, n_rows * width * elem_bytes)
    return min(n_layers, max(1, chunk_bytes // bytes_per_layer))


def _resolve_device_layer_chunk(
    n_layers: int,
    n_rows: int,
    width: int,
    device: str | torch.device,
    layer_chunk: int | None,
) -> int:
    """Chooses layer batch size using the CUDA or CPU logistic budget."""
    if isinstance(device, torch.device):
        dev = device
    elif device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)
    if dev.type == "cuda":
        return _resolve_layer_chunk(
            n_layers,
            n_rows,
            width,
            4,
            layer_chunk,
            chunk_bytes=CUDA_LOGISTIC_CHUNK_BYTES,
        )
    return _resolve_layer_chunk(
        n_layers,
        n_rows,
        width,
        8,
        layer_chunk,
        chunk_bytes=LOGISTIC_CHUNK_BYTES,
    )


def _fit_l2_logistic_chunk(
    x_chunk: np.ndarray,
    y_t: torch.Tensor,
    y_sign: torch.Tensor,
    alpha_chunk: Float64Array,
    *,
    per_layer: bool,
    dev: torch.device,
    use_f64: bool,
    max_iter: int,
    scaled_tol: float,
) -> tuple[Float64Array, Float64Array]:
    """Solves batched L2 logistic regression for one contiguous layer chunk."""
    c_layers, n_train, width = x_chunk.shape
    mat_dtype = torch.float64 if use_f64 else torch.float32
    x_t = torch.as_tensor(x_chunk, dtype=mat_dtype, device=dev)
    x_tr = x_t.transpose(1, 2).contiguous()
    n_models = 1 if per_layer else int(alpha_chunk.size)
    if per_layer:
        alpha_t = torch.as_tensor(
            alpha_chunk, dtype=torch.float64, device=dev
        ).view(c_layers, 1, 1)
    else:
        alpha_t = torch.as_tensor(
            alpha_chunk, dtype=torch.float64, device=dev
        ).view(1, 1, n_models)

    w = torch.zeros(
        (c_layers, width, n_models), dtype=torch.float64, device=dev
    )
    bias = torch.zeros((c_layers, 1, n_models), dtype=torch.float64, device=dev)

    def matmul_x(vec: torch.Tensor) -> torch.Tensor:
        if use_f64:
            return torch.bmm(x_t, vec)
        return torch.bmm(x_t, vec.to(torch.float32)).to(torch.float64)

    def matmul_xt(vec: torch.Tensor) -> torch.Tensor:
        if use_f64:
            return torch.bmm(x_tr, vec)
        return torch.bmm(x_tr, vec.to(torch.float32)).to(torch.float64)

    def loss_from_z(z_val: torch.Tensor, w_val: torch.Tensor) -> torch.Tensor:
        data_loss = fn.softplus(-y_sign * z_val).sum(dim=1)
        reg_loss = 0.5 * alpha_t.squeeze(1) * (w_val * w_val).sum(dim=1)
        return data_loss + reg_loss

    z = torch.zeros(
        (c_layers, n_train, n_models), dtype=torch.float64, device=dev
    )
    cur_loss = loss_from_z(z, w)
    active = torch.ones((c_layers, n_models), dtype=torch.bool, device=dev)

    for _ in range(max_iter):
        prob = torch.sigmoid(z)
        diff = prob - y_t
        gw = matmul_xt(diff) + alpha_t * w
        gb = diff.sum(dim=1, keepdim=True)
        gnorm_inf = torch.maximum(gw.abs().amax(dim=1), gb.abs().squeeze(1))
        active = active & (gnorm_inf > scaled_tol)
        if not active.any():
            break

        hes_w = torch.clamp(prob * (1.0 - prob), min=1e-12)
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

        for _cg in range(40):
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

    w_np = w.permute(0, 2, 1).cpu().numpy()
    b_np = bias.squeeze(1).cpu().numpy()
    if per_layer:
        return (
            np.asarray(w_np[:, 0, :], dtype=np.float64),
            np.asarray(b_np[:, 0], dtype=np.float64),
        )
    return (
        np.asarray(w_np, dtype=np.float64),
        np.asarray(b_np, dtype=np.float64),
    )


def fit_l2_logistic_weights(
    x: FloatArray,
    labels: IntArray,
    lambdas: Sequence[float] | FloatArray,
    *,
    per_layer: bool = False,
    device: str = "cpu",
    max_iter: int = 50,
    tol: float = 1e-8,
    layer_chunk: int | None = None,
) -> tuple[Float64Array, Float64Array]:
    """Fits batched L2 logistic regression and returns exact `(w, b)`.

    Minimizes `(1 / n) sum_i log(1 + exp(-y_i (x_i @ w + b))) + 0.5 * lam *
    ||w||_2^2` via Newton-CG. Every iterate lies strictly in `rowspace(X)`,
    preserving orthogonality to any projected-out subspace `Q`.

    Args:
        x: Features of shape `(L, n, d)`.
        labels: Binary 0/1 labels of shape `(n,)`.
        lambdas: Positive L2 penalties `(G,)` when `per_layer=False`, or `(L,)`
            when `per_layer=True`.
        per_layer: Fit one penalty per layer instead of a shared grid.
        device: Torch device (`"cpu"`, `"cuda"`, or `"auto"`).
        max_iter: Maximum outer Newton iterations.
        tol: Infinity-norm tolerance on the mean-loss gradient.
        layer_chunk: Optional maximum layers solved simultaneously on `device`.
            When None, adapts to keep each chunk within `LOGISTIC_CHUNK_BYTES`
            on CPU or `CUDA_LOGISTIC_CHUNK_BYTES` on CUDA.

    Returns:
        Tuple `(weights, biases)` in float64 with shapes `(L, G, d)` and
        `(L, G)` when `per_layer=False`, or `(L, d)` and `(L,)` when
        `per_layer=True`.

    Raises:
        ValueError: If input dimensions, labels, penalties, or `layer_chunk`
            are invalid.
    """
    x_np = np.asarray(x)
    if x_np.ndim != 3:
        raise ValueError(f"x must be 3D (L, n, d), got {x_np.shape}")
    k_layers, n_train, width = x_np.shape
    y_np = np.asarray(labels, dtype=np.int64)
    if y_np.shape != (n_train,) or not np.isin(y_np, (0, 1)).all():
        raise ValueError("labels must be binary 1D of length n")
    if y_np.min() == y_np.max():
        raise ValueError("labels must contain both classes 0 and 1")
    lam_arr = np.asarray(lambdas, dtype=np.float64)
    if lam_arr.ndim != 1 or lam_arr.size == 0 or not (lam_arr > 0.0).all():
        raise ValueError("lambdas must be positive 1D floats")
    if per_layer and lam_arr.size != k_layers:
        raise ValueError(
            f"per_layer=True expects {k_layers} lambdas, got {lam_arr.size}"
        )

    dev = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if device == "auto"
        else device
    )
    use_f64 = dev.type == "cpu"
    eff_chunk = _resolve_device_layer_chunk(
        k_layers, n_train, width, dev, layer_chunk
    )
    # Scale penalty by n_train so summed data loss matches mean-loss lam.
    alpha_arr = lam_arr * float(n_train)
    scaled_tol = tol * float(n_train)
    n_models = 1 if per_layer else int(lam_arr.size)
    if per_layer:
        w_out = np.empty((k_layers, width), dtype=np.float64)
        b_out = np.empty(k_layers, dtype=np.float64)
    else:
        w_out = np.empty((k_layers, n_models, width), dtype=np.float64)
        b_out = np.empty((k_layers, n_models), dtype=np.float64)

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        y_t = torch.as_tensor(y_np, dtype=torch.float64, device=dev).view(
            1, n_train, 1
        )
        y_sign = 2.0 * y_t - 1.0
        for c_start in range(0, k_layers, eff_chunk):
            c_end = min(c_start + eff_chunk, k_layers)
            alpha_chunk = alpha_arr[c_start:c_end] if per_layer else alpha_arr
            w_c, b_c = _fit_l2_logistic_chunk(
                x_np[c_start:c_end],
                y_t,
                y_sign,
                alpha_chunk,
                per_layer=per_layer,
                dev=dev,
                use_f64=use_f64,
                max_iter=max_iter,
                scaled_tol=scaled_tol,
            )
            w_out[c_start:c_end] = w_c
            b_out[c_start:c_end] = b_c
        return w_out, b_out
    finally:
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def trajectory_stats(
    scores: FloatArray,
    offsets: IntArray,
    *,
    window: int = ROLLING_WINDOW,
) -> Float64Array:
    """Computes the 4-statistic trajectory summary per layer (section 5.2).

    For each layer `l` and sequence `i`, returns `(last, mean, rolling_max_W,
    spread)` in columns `[4*l, 4*l + 1, 4*l + 2, 4*l + 3]`.

    Args:
        scores: Per-token scores of shape `(L, total_tokens)`.
        offsets: Sequence boundaries of shape `(n_items + 1,)`.
        window: Rolling mean window width `W` (default 10).

    Returns:
        Summary feature matrix of shape `(n_items, 4 * L)` in float64.

    Raises:
        ValueError: If `window < 1` or shapes disagree.
    """
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    sc = np.asarray(scores, dtype=np.float64, order="C")
    offs = np.asarray(offsets, dtype=np.int64)
    if sc.ndim != 2 or offs.ndim != 1 or offs.size < 2:
        raise ValueError("scores must be 2D (L, T) and offsets 1D")
    if int(offs[0]) != 0 or int(offs[-1]) != sc.shape[1]:
        raise ValueError("offsets do not match scores length")
    n_layers = sc.shape[0]
    n_items = int(offs.size - 1)
    lengths = np.diff(offs)
    if np.any(lengths <= 0):
        raise ValueError("every item must have at least one token")

    last_vals = sc[:, offs[1:] - 1]
    mean_vals = np.add.reduceat(sc, offs[:-1], axis=1) / lengths[None, :]
    expanded_mean = np.repeat(mean_vals, lengths, axis=1)
    sq_dev = (sc - expanded_mean) ** 2
    var_vals = np.add.reduceat(sq_dev, offs[:-1], axis=1) / lengths[None, :]
    spread_vals = np.where(
        lengths[None, :] > 1, np.sqrt(np.maximum(var_vals, 0.0)), 0.0
    )

    rmax_vals = mean_vals.copy()
    long_indices = np.flatnonzero(lengths >= window)
    if long_indices.size > 0:
        # Every item is padded to the longest one with whatever follows it.
        # Running sums go left to right, so the padding only reaches windows
        # past the item's end, which the mask drops.
        long_lengths = lengths[long_indices]
        max_len = int(long_lengths.max())
        gather = offs[long_indices][:, None] + np.arange(max_len)[None, :]
        np.minimum(gather, sc.shape[1] - 1, out=gather)
        seg_cs = np.zeros(
            (n_layers, long_indices.size, max_len + 1), dtype=np.float64
        )
        np.cumsum(sc[:, gather], axis=2, out=seg_cs[:, :, 1:])
        win_means = seg_cs[:, :, window:] - seg_cs[:, :, :-window]
        win_means *= 1.0 / float(window)
        past_end = (
            np.arange(max_len + 1 - window)[None, :]
            > (long_lengths - window)[:, None]
        )
        win_means[:, past_end] = -np.inf
        rmax_vals[:, long_indices] = win_means.max(axis=2)

    out = np.empty((n_items, 4 * n_layers), dtype=np.float64)
    for layer in range(n_layers):
        base = 4 * layer
        out[:, base] = last_vals[layer]
        out[:, base + 1] = mean_vals[layer]
        out[:, base + 2] = rmax_vals[layer]
        out[:, base + 3] = spread_vals[layer]
    return out


def shrunk_stack_prior(n_layers: int) -> Float64Array:
    """Returns the depth-scale prior `p_prior` of shape `(4 * L,)` (5.2).

    Places `1 / (3 L)` on each signed statistic (`last`, `mean`,
    `rolling_max_W`) across all `L` layers and `0.0` on `spread`.

    Args:
        n_layers: Number of layers `L >= 1`.

    Returns:
        Prior vector of shape `(4 * L,)`.

    Raises:
        ValueError: If `n_layers < 1`.
    """
    if n_layers < 1:
        raise ValueError(f"n_layers must be >= 1, got {n_layers}")
    prior = np.zeros(4 * n_layers, dtype=np.float64)
    weight = 1.0 / float(3 * n_layers)
    for layer in range(n_layers):
        base = 4 * layer
        prior[base : base + 3] = weight
    return prior


def fit_shrunk_stack(
    z_oof: FloatArray,
    labels: IntArray,
    *,
    prior: FloatArray,
    lam: float,
) -> tuple[Float64Array, float]:
    """Solves the convex `ShrunkStack` logistic problem (section 5.2).

    Minimizes `(1 / n) sum_i log(1 + exp(-y_i (z_i @ w + b))) + (lam / 2) *
    ||w - prior||_2^2` via damped Newton-Cholesky with L-BFGS-B fallback.

    Args:
        z_oof: Standardized OOF trajectory features of shape `(n, m)`.
        labels: Binary 0/1 labels of shape `(n,)`.
        prior: Prior weight vector of shape `(m,)`.
        lam: Positive shrinkage strength `lambda_s`.

    Returns:
        Tuple `(weights, bias)` where `weights` has shape `(m,)`.

    Raises:
        ValueError: If shapes disagree, labels are invalid, or `lam <= 0`.
    """
    z = np.asarray(z_oof, dtype=np.float64)
    y_bin = np.asarray(labels, dtype=np.int64)
    p = np.asarray(prior, dtype=np.float64)
    if z.ndim != 2 or y_bin.shape != (z.shape[0],) or p.shape != (z.shape[1],):
        raise ValueError("z_oof, labels, and prior shapes disagree")
    if lam <= 0.0:
        raise ValueError(f"lam must be positive, got {lam}")
    if not np.isin(y_bin, (0, 1)).all() or y_bin.min() == y_bin.max():
        raise ValueError("labels must be binary with both classes present")

    n_rows, n_feat = z.shape
    y_signed = 2.0 * y_bin.astype(np.float64) - 1.0
    inv_n = 1.0 / float(n_rows)
    w = p.copy()
    bias = 0.0
    eye_reg = lam * np.eye(n_feat, dtype=np.float64)

    def _objective(w_val: Float64Array, b_val: float) -> float:
        margin = y_signed * (z @ w_val + b_val)
        diff = w_val - p
        return float(np.mean(np.logaddexp(0.0, -margin))) + 0.5 * lam * float(
            diff @ diff
        )

    def _grad_norm(w_val: Float64Array, b_val: float) -> float:
        margin_val = y_signed * (z @ w_val + b_val)
        r_val = -(y_signed * inv_n) * expit(-margin_val)
        gw_val = z.T @ r_val + lam * (w_val - p)
        gb_val = float(r_val.sum())
        return float(np.hypot(np.linalg.norm(gw_val), abs(gb_val)))

    eps_tol = 16.0 * float(np.finfo(np.float64).eps)
    cur_loss = _objective(w, bias)
    converged = False
    for _ in range(40):
        margin = y_signed * (z @ w + bias)
        p_neg = expit(-margin)
        p_pos = expit(margin)
        r = -(y_signed * inv_n) * p_neg
        gw = z.T @ r + lam * (w - p)
        gb = float(r.sum())
        cur_gnorm = float(np.hypot(np.linalg.norm(gw), abs(gb)))
        if cur_gnorm < 1e-11:
            converged = True
            break
        w_h = inv_n * p_neg * p_pos
        zw = z * w_h[:, None]
        hess = np.empty((n_feat + 1, n_feat + 1), dtype=np.float64)
        hess[:n_feat, :n_feat] = zw.T @ z + eye_reg
        h_zb = zw.sum(axis=0)
        hess[:n_feat, n_feat] = h_zb
        hess[n_feat, :n_feat] = h_zb
        hess[n_feat, n_feat] = float(w_h.sum()) + 1e-12
        grad = np.empty(n_feat + 1, dtype=np.float64)
        grad[:n_feat] = gw
        grad[n_feat] = gb
        try:
            step = -cho_solve(
                cho_factor(hess, check_finite=False), grad, check_finite=False
            )
        except np.linalg.LinAlgError:
            step = -np.linalg.lstsq(hess, grad, rcond=None)[0]
        dw = step[:n_feat]
        db = float(step[n_feat])
        slope = float(grad @ step)
        if slope >= 0.0:
            break
        alpha = 1.0
        accepted = False
        loss_slack = eps_tol * max(1.0, abs(cur_loss))
        while alpha > 1e-10:
            cand_w = w + alpha * dw
            cand_b = bias + alpha * db
            cand_loss = _objective(cand_w, cand_b)
            # Accept Armijo decrease, or geometric gradient-norm decay when
            # the true objective drop is below float64 ULP precision.
            if cand_loss <= cur_loss + 1e-4 * alpha * slope or (
                cand_loss <= cur_loss + loss_slack
                and _grad_norm(cand_w, cand_b) < 0.9 * cur_gnorm
            ):
                w = cand_w
                bias = cand_b
                cur_loss = cand_loss
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break

    if not converged:

        def _scipy_obj(
            params: Float64Array,
        ) -> tuple[float, Float64Array]:
            w_cur = params[:n_feat]
            b_cur = float(params[n_feat])
            margin_cur = y_signed * (z @ w_cur + b_cur)
            p_neg_cur = expit(-margin_cur)
            r_cur = -(y_signed * inv_n) * p_neg_cur
            diff_cur = w_cur - p
            grad_cur = np.empty(n_feat + 1, dtype=np.float64)
            grad_cur[:n_feat] = z.T @ r_cur + lam * diff_cur
            grad_cur[n_feat] = float(r_cur.sum())
            val = float(
                np.mean(np.logaddexp(0.0, -margin_cur))
            ) + 0.5 * lam * float(diff_cur @ diff_cur)
            return val, grad_cur

        res = minimize(
            _scipy_obj,
            np.append(w, bias),
            jac=True,
            method="L-BFGS-B",
            options={"gtol": 1e-11, "ftol": 0.0, "maxiter": 1000},
        )
        w = np.asarray(res.x[:n_feat], dtype=np.float64)
        bias = float(res.x[n_feat])

    return w, bias


@dataclass(frozen=True, eq=False)
class ShrunkStackFit:
    """Fitted `ShrunkStack` depth-scale combiner.

    Attributes:
        weights: Fitted weights on standardized `4 x L` features.
        bias: Fitted intercept.
        lam: Selected shrinkage penalty `lambda_s`.
        prior: Depth-scale prior `p_prior`.
        oof_mean: OOF column means, shape `(4 * L,)`.
        oof_std: OOF column standard deviations, shape `(4 * L,)`.
    """

    weights: Float64Array
    bias: float
    lam: float
    prior: Float64Array
    oof_mean: Float64Array
    oof_std: Float64Array

    def score(self, raw_features: FloatArray) -> Float64Array:
        """Scores unstandardized `4 x L` trajectory features.

        Args:
            raw_features: Feature array of shape `(n, 4 * L)`.

        Returns:
            Scores of shape `(n,)`.
        """
        feats = np.asarray(raw_features, dtype=np.float64)
        standardized = (feats - self.oof_mean) / self.oof_std
        return np.asarray(
            standardized @ self.weights + self.bias, dtype=np.float64
        )


@dataclass(frozen=True, eq=False)
class DMLTOrthFit:
    """Fitted `DMLT-Orth` reader and its selection/report scores.

    Attributes:
        standardizer: Clean-training scalar-RMS standardizer.
        basis: Selected per-layer orthonormal basis `Q_{l, k*}`.
        selected_rank: Chosen orthogonalization rank `k*`.
        rank_diagnostics: Mapping `k -> {"clean": ..., "worst": ...}`.
        layer_weights: Fitted layer weights `w_l` in standardized coordinates,
            shape `(L, d)`.
        layer_biases: Fitted layer intercepts `b_l`, shape `(L,)`.
        layer_lambdas: Selected per-layer L2 penalties, shape `(L,)`.
        layer_criteria: Per-layer selection worst AUROCs, shape `(L,)`.
        stacker: Fitted `ShrunkStackFit`.
        criterion: Selection worst-condition AUROC of the fitted reader.
        select_scores: Selection scores of shape `(n_sel, C_sel)`.
        report_scores: Report scores per block, each `(m, C_rep)`.
        window: Rolling mean window width `W`.
    """

    standardizer: LayerStandardizer
    basis: OrthogonalBasis
    selected_rank: int
    rank_diagnostics: Mapping[int, Mapping[str, float]]
    layer_weights: Float64Array
    layer_biases: Float64Array
    layer_lambdas: Float64Array
    layer_criteria: Float64Array
    stacker: ShrunkStackFit
    criterion: float
    select_scores: Float64Array
    report_scores: list[Float64Array]
    window: int = ROLLING_WINDOW

    def trajectory_features(
        self,
        seqs: TokenSequences,
        *,
        chunk_items: int = SCORE_CHUNK_ITEMS,
    ) -> Float64Array:
        """Computes unstandardized `4 x L` trajectory features for `seqs`.

        Args:
            seqs: Raw (unstandardized) token sequences.
            chunk_items: Items processed per streaming chunk.

        Returns:
            Array of shape `(seqs.n_items, 4 * L)`.
        """
        return _trajectory_features_chunked(
            seqs,
            self.standardizer,
            self.basis,
            self.layer_weights,
            self.layer_biases,
            window=self.window,
            chunk_items=chunk_items,
        )

    def score_sequences(
        self,
        seqs: TokenSequences,
        *,
        chunk_items: int = SCORE_CHUNK_ITEMS,
    ) -> Float64Array:
        """Scores raw token sequences end-to-end.

        Args:
            seqs: Raw token sequences.
            chunk_items: Items processed per streaming chunk.

        Returns:
            Scores of shape `(seqs.n_items,)`.
        """
        return self.stacker.score(
            self.trajectory_features(seqs, chunk_items=chunk_items)
        )

    def steering_directions(self) -> Float64Array:
        """Returns residual-stream steering vectors projected onto `Q_l^perp`.

        Returns:
            Array of shape `(L, d)` satisfying `Q_l^T w_raw_l == 0`.
        """
        w_raw = np.empty_like(self.layer_weights, dtype=np.float64)
        for layer, q in enumerate(self.basis.bases):
            w_l = self.layer_weights[layer]
            w_perp = w_l - q @ (q.T @ w_l) if q.shape[1] > 0 else w_l
            w_raw[layer] = w_perp / self.standardizer.rms[layer]
        return w_raw


def fold_linear_weights(
    standardizer: LayerStandardizer,
    basis: OrthogonalBasis,
    weights: Float64Array,
    biases: Float64Array,
) -> tuple[Float64Array, Float64Array]:
    """Folds standardizer and `Q_l^perp` into raw linear `(w_raw, b_raw)`.

    Uses the exact identity `z_perp_l @ w_l + b_l == h_l @ w_raw_l + b_raw_l`
    with `w_raw_l = (w_l - Q_l (Q_l^T w_l)) / rms_l` and
    `b_raw_l = b_l - mu_l @ w_raw_l`.
    """
    w_arr = np.asarray(weights, dtype=np.float64)
    b_arr = np.asarray(biases, dtype=np.float64)
    w_raw = np.empty_like(w_arr)
    b_raw = np.empty_like(b_arr)
    if w_arr.ndim == 2:
        for layer, q in enumerate(basis.bases):
            w_l = w_arr[layer]
            w_perp = w_l - q @ (q.T @ w_l) if q.shape[1] > 0 else w_l
            w_r = w_perp / standardizer.rms[layer]
            w_raw[layer] = w_r
            b_raw[layer] = b_arr[layer] - float(standardizer.mean[layer] @ w_r)
        return w_raw, b_raw
    if w_arr.ndim == 3:
        for layer, q in enumerate(basis.bases):
            w_l = w_arr[layer]
            w_perp = w_l - (w_l @ q) @ q.T if q.shape[1] > 0 else w_l
            w_r = w_perp / standardizer.rms[layer]
            w_raw[layer] = w_r
            b_raw[layer] = b_arr[layer] - (w_r @ standardizer.mean[layer])
        return w_raw, b_raw
    raise ValueError(f"weights must be 2D or 3D, got {w_arr.shape}")


def _prepare_item_chunks(
    seqs: TokenSequences,
    item_indices: IntArray | None,
    chunk_items: int,
) -> tuple[int, list[tuple[int, int, slice | IntArray, IntArray]]]:
    """Builds `(pos_a, pos_b, token_selector, local_offsets)` item chunks."""
    if chunk_items < 1:
        raise ValueError(f"chunk_items must be >= 1, got {chunk_items}")
    idx_arr = (
        np.arange(seqs.n_items, dtype=np.int64)
        if item_indices is None
        else np.asarray(item_indices, dtype=np.int64)
    )
    if idx_arr.ndim != 1 or idx_arr.size == 0:
        raise ValueError("item_indices must be a non-empty 1D sequence")
    if int(idx_arr.min()) < 0 or int(idx_arr.max()) >= seqs.n_items:
        raise ValueError("item_indices out of bounds")
    chunks: list[tuple[int, int, slice | IntArray, IntArray]] = []
    for pos_a in range(0, idx_arr.size, chunk_items):
        pos_b = min(pos_a + chunk_items, idx_arr.size)
        sub = idx_arr[pos_a:pos_b]
        lengths = seqs.offsets[sub + 1] - seqs.offsets[sub]
        local_offs = np.zeros(sub.size + 1, dtype=np.int64)
        np.cumsum(lengths, out=local_offs[1:])
        sel = _chunk_token_selector(seqs.offsets, sub)
        chunks.append((pos_a, pos_b, sel, local_offs))
    return int(idx_arr.size), chunks


def _token_score_stats(
    chunk64: Float64Array,
    weights: Sequence[Float64Array],
    biases: Sequence[float],
    local_offsets: IntArray,
    *,
    window: int,
) -> Float64Array:
    """Returns `(n, 4 * K)` statistics of `K` linear fits on one token chunk.

    Each fit keeps its own matrix-vector product, because one product for all
    of them could round differently.
    """
    tok_scores = np.empty((len(weights), chunk64.shape[0]), dtype=np.float64)
    for row, (w_l, b_l) in enumerate(zip(weights, biases, strict=True)):
        tok_scores[row] = chunk64 @ w_l + float(b_l)
    return trajectory_stats(tok_scores, local_offsets, window=window)


def trajectory_features_multi(
    seqs: TokenSequences,
    folded: Sequence[tuple[Float64Array, Float64Array]],
    *,
    window: int = ROLLING_WINDOW,
    item_indices: IntArray | None = None,
    chunk_items: int = SCORE_CHUNK_ITEMS,
) -> Float64Array:
    """Computes trajectory features of several fits in one token pass.

    Every token chunk is converted once, and each fit gets the same bits it
    would get alone.

    Args:
        seqs: Raw (unstandardized) token sequences.
        folded: Raw-space `(weights, biases)` per fit, shapes `(L, d)` and
            `(L,)`, as returned by `fold_linear_weights`.
        window: Rolling mean window.
        item_indices: Items to score, in output order. None scores all.
        chunk_items: Items processed per streaming chunk.

    Returns:
        Array of shape `(len(folded), n_items_out, 4 * L)`.

    Raises:
        ValueError: If `chunk_items < 1` or `item_indices` is empty or out of
            bounds.
    """
    n_out, chunks = _prepare_item_chunks(seqs, item_indices, chunk_items)
    n_layers = seqs.n_layers
    out = np.empty((len(folded), n_out, 4 * n_layers), dtype=np.float64)
    scratch = Float64Scratch()
    for layer in range(n_layers):
        base = 4 * layer
        weights = [w_raw[layer] for w_raw, _ in folded]
        biases = [b_raw[layer] for _, b_raw in folded]
        for pos_a, pos_b, sel, local_offs in chunks:
            stats = _token_score_stats(
                scratch.load(seqs.data, layer, sel),
                weights,
                biases,
                local_offs,
                window=window,
            )
            for row in range(len(folded)):
                out[row, pos_a:pos_b, base : base + 4] = stats[
                    :, 4 * row : 4 * row + 4
                ]
    return out


def _trajectory_features_chunked(
    seqs: TokenSequences,
    standardizer: LayerStandardizer,
    basis: OrthogonalBasis,
    weights: Float64Array,
    biases: Float64Array,
    *,
    window: int = ROLLING_WINDOW,
    item_indices: IntArray | None = None,
    chunk_items: int = SCORE_CHUNK_ITEMS,
) -> Float64Array:
    """Computes `(n_out, 4 * L)` trajectory features with zero copies."""
    feats: Float64Array = trajectory_features_multi(
        seqs,
        [fold_linear_weights(standardizer, basis, weights, biases)],
        window=window,
        item_indices=item_indices,
        chunk_items=chunk_items,
    )[0]
    return feats


def _trajectory_features_grid_chunked(
    seqs: TokenSequences,
    standardizer: LayerStandardizer,
    basis: OrthogonalBasis,
    weights: Float64Array,
    biases: Float64Array,
    *,
    window: int = ROLLING_WINDOW,
    chunk_items: int = SCORE_CHUNK_ITEMS,
) -> Float64Array:
    """Computes `(G, n_items, 4 * L)` trajectory features in one pass."""
    w_raw, b_raw = fold_linear_weights(standardizer, basis, weights, biases)
    n_out, chunks = _prepare_item_chunks(seqs, None, chunk_items)
    n_layers, n_grid, _ = w_raw.shape
    out = np.empty((n_grid, n_out, 4 * n_layers), dtype=np.float64)
    scratch = Float64Scratch()
    for layer in range(n_layers):
        base = 4 * layer
        w_l = w_raw[layer]
        b_l = b_raw[layer]
        for pos_a, pos_b, sel, local_offs in chunks:
            chunk64 = scratch.load(seqs.data, layer, sel)
            tok_scores = (chunk64 @ w_l.T + b_l[None, :]).T
            chunk_stats = trajectory_stats(
                tok_scores, local_offs, window=window
            )
            for j in range(n_grid):
                out[j, pos_a:pos_b, base : base + 4] = chunk_stats[
                    :, 4 * j : 4 * j + 4
                ]
    return out


def _rendering_row_indices(text_idx: IntArray, n_renderings: int) -> IntArray:
    offsets = np.arange(n_renderings, dtype=np.int64)
    return (text_idx[:, None] * n_renderings + offsets[None, :]).ravel()


def _build_layer_chunk_design(
    train_last: Float32Array,
    train_mean: Float64Array | None,
    standardizer: LayerStandardizer,
    basis: OrthogonalBasis,
    c_start: int,
    c_end: int,
    row_indices: IntArray | None = None,
    *,
    include_mean: bool = True,
) -> Float64Array:
    """Standardizes and projects `[z_last; z_mean]` for one layer chunk."""
    k_c = c_end - c_start
    d_model = int(train_last.shape[2])
    n_sub = (
        int(train_last.shape[1])
        if row_indices is None
        else int(row_indices.size)
    )
    use_mean = include_mean and train_mean is not None
    x_chunk = np.empty(
        (k_c, n_sub * (2 if use_mean else 1), d_model), dtype=np.float64
    )
    for pos, layer in enumerate(range(c_start, c_end)):
        mu = standardizer.mean[layer]
        rms = standardizer.rms[layer]
        q = basis.bases[layer]
        dst = x_chunk[pos, :n_sub, :]
        if row_indices is None:
            dst[:] = train_last[layer]
        else:
            dst[:] = train_last[layer, row_indices, :]
        dst -= mu
        dst /= rms
        if q.shape[1] > 0:
            dst -= (dst @ q) @ q.T
        if use_mean and train_mean is not None:
            dst_m = x_chunk[pos, n_sub:, :]
            if row_indices is None:
                dst_m[:] = train_mean[layer]
            else:
                np.take(train_mean[layer], row_indices, axis=0, out=dst_m)
            dst_m -= mu
            dst_m /= rms
            if q.shape[1] > 0:
                dst_m -= (dst_m @ q) @ q.T
    return x_chunk


def _project_layer_chunk(
    base_chunk: Float64Array,
    basis: OrthogonalBasis,
    c_start: int,
    c_end: int,
    n_sub: int,
    use_mean: bool,
) -> Float64Array:
    """Projects out `basis` from a standardized `[z_last; z_mean]` chunk."""
    if all(basis.bases[layer].shape[1] == 0 for layer in range(c_start, c_end)):
        return base_chunk
    projected = base_chunk.copy()
    for pos, layer in enumerate(range(c_start, c_end)):
        q = basis.bases[layer]
        if q.shape[1] > 0:
            dst = projected[pos, :n_sub, :]
            dst -= (dst @ q) @ q.T
            if use_mean:
                dst_m = projected[pos, n_sub:, :]
                dst_m -= (dst_m @ q) @ q.T
    return projected


def _fit_part_a_layers_multi(
    train_seqs: TokenSequences,
    train_last: Float32Array,
    train_mean: Float64Array | None,
    row_labels: IntArray,
    n_train_renderings: int,
    folds: Sequence[tuple[IntArray, IntArray]],
    fold_stds: Sequence[LayerStandardizer],
    select_seqs: TokenSequences,
    select_labels: IntArray,
    n_sel_conditions: int,
    standardizer: LayerStandardizer,
    bases: Sequence[OrthogonalBasis],
    *,
    lambdas: Sequence[float],
    window: int,
    chunk_items: int,
    layer_chunk: int | None,
    device: str,
) -> list[
    tuple[
        Float64Array,
        Float64Array,
        Float64Array,
        Float64Array,
        Float64Array,
        Float64Array,
    ]
]:
    """Fits Part A across multiple candidate bases with single-pass memmap I/O.

    Produces outputs bit-identical to calling `_fit_part_a_layers` separately
    for each basis, while reading `select_seqs` and `train_seqs` in one
    monotonic layer-outer pass shared across all bases and folds.
    """
    n_bases = len(bases)
    if n_bases == 0:
        return []
    n_layers = train_seqs.n_layers
    d_model = train_seqs.d_model
    n_train_items = int(row_labels.size)
    n_sel_texts = int(select_labels.size)
    lam_arr = np.asarray(lambdas, dtype=np.float64)
    n_lam = int(lam_arr.size)
    empty_basis = OrthogonalBasis.empty(n_layers, d_model)

    y_train = (
        row_labels
        if train_mean is None
        else np.concatenate([row_labels, row_labels])
    )
    use_full_mean = train_mean is not None
    eff_full_chunk = _resolve_device_layer_chunk(
        n_layers, int(y_train.size), d_model, device, layer_chunk
    )
    grid_w_all = [
        np.empty((n_layers, n_lam, d_model), dtype=np.float64)
        for _ in range(n_bases)
    ]
    grid_b_all = [
        np.empty((n_layers, n_lam), dtype=np.float64) for _ in range(n_bases)
    ]
    for c_start in range(0, n_layers, eff_full_chunk):
        c_end = min(c_start + eff_full_chunk, n_layers)
        base_chunk = _build_layer_chunk_design(
            train_last,
            train_mean,
            standardizer,
            empty_basis,
            c_start,
            c_end,
            include_mean=use_full_mean,
        )
        for b_idx, basis in enumerate(bases):
            x_chunk = _project_layer_chunk(
                base_chunk, basis, c_start, c_end, n_train_items, use_full_mean
            )
            w_c, b_c = fit_l2_logistic_weights(
                x_chunk,
                y_train,
                lam_arr,
                per_layer=False,
                device=device,
                layer_chunk=eff_full_chunk,
            )
            grid_w_all[b_idx][c_start:c_end] = w_c
            grid_b_all[b_idx][c_start:c_end] = b_c
            del x_chunk
        del base_chunk

    # Single layer-outer pass over select_seqs shared across candidate bases.
    sel_w_raw: list[Float64Array] = []
    sel_b_raw: list[Float64Array] = []
    for b_idx, basis in enumerate(bases):
        w_r, b_r = fold_linear_weights(
            standardizer, basis, grid_w_all[b_idx], grid_b_all[b_idx]
        )
        sel_w_raw.append(w_r)
        sel_b_raw.append(b_r)

    n_sel_out, sel_chunks = _prepare_item_chunks(select_seqs, None, chunk_items)
    sel_stats_all = [
        np.empty((n_lam, n_sel_out, 4 * n_layers), dtype=np.float64)
        for _ in range(n_bases)
    ]
    scratch = Float64Scratch()
    for layer in range(n_layers):
        base_col = 4 * layer
        for pos_a, pos_b, sel, local_offs in sel_chunks:
            chunk64 = scratch.load(select_seqs.data, layer, sel)
            for b_idx in range(n_bases):
                w_l = sel_w_raw[b_idx][layer]
                b_l = sel_b_raw[b_idx][layer]
                tok_scores = (chunk64 @ w_l.T + b_l[None, :]).T
                chunk_stats = trajectory_stats(
                    tok_scores, local_offs, window=window
                )
                sel_stats_b = sel_stats_all[b_idx]
                for j in range(n_lam):
                    sel_stats_b[j, pos_a:pos_b, base_col : base_col + 4] = (
                        chunk_stats[:, 4 * j : 4 * j + 4]
                    )

    chosen_w_all: list[Float64Array] = []
    chosen_b_all: list[Float64Array] = []
    chosen_lam_all: list[Float64Array] = []
    chosen_crit_all: list[Float64Array] = []
    sel_raw_all: list[Float64Array] = []
    layer_idx = np.arange(n_layers)
    for b_idx in range(n_bases):
        sel_stats_grid = sel_stats_all[b_idx]
        layer_crit = np.empty((n_layers, n_lam), dtype=np.float64)
        for j in range(n_lam):
            stats_j = sel_stats_grid[j]
            layer_summary = np.empty(
                (n_layers, n_sel_texts, n_sel_conditions), dtype=np.float64
            )
            for layer in range(n_layers):
                base_col = 4 * layer
                avg_signed = stats_j[:, base_col : base_col + 3].mean(axis=1)
                layer_summary[layer] = avg_signed.reshape(
                    n_sel_texts, n_sel_conditions
                )
            layer_crit[:, j] = worst_condition_auroc(
                layer_summary, select_labels
            )
        best_j = pick_grid(layer_crit, lam_arr)
        chosen_lam_all.append(lam_arr[best_j])
        chosen_crit_all.append(layer_crit[layer_idx, best_j])
        chosen_w_all.append(grid_w_all[b_idx][layer_idx, best_j])
        chosen_b_all.append(grid_b_all[b_idx][layer_idx, best_j])
        sel_raw_feats = np.empty(
            (select_seqs.n_items, 4 * n_layers), dtype=np.float64
        )
        for layer in range(n_layers):
            base_col = 4 * layer
            sel_raw_feats[:, base_col : base_col + 4] = sel_stats_grid[
                int(best_j[layer]), :, base_col : base_col + 4
            ]
        sel_raw_all.append(sel_raw_feats)
    del sel_stats_all

    # Fit OOF weights for all folds and bases from in-RAM train_last/train_mean.
    train_lengths = train_seqs.lengths
    fold_chunks_list: list[
        tuple[IntArray, list[tuple[int, int, slice | IntArray, IntArray]]]
    ] = []
    oof_w_raw: list[list[Float64Array]] = [[] for _ in range(n_bases)]
    oof_b_raw: list[list[Float64Array]] = [[] for _ in range(n_bases)]

    for (fit_texts, held_texts), fold_std in zip(folds, fold_stds, strict=True):
        fit_rows = _rendering_row_indices(fit_texts, n_train_renderings)
        held_rows = _rendering_row_indices(held_texts, n_train_renderings)
        _, f_chunks = _prepare_item_chunks(train_seqs, held_rows, chunk_items)
        fold_chunks_list.append((held_rows, f_chunks))

        use_fold_mean = train_mean is not None and not bool(
            np.all(train_lengths[fit_rows] == 1)
        )
        y_f = (
            np.concatenate([row_labels[fit_rows], row_labels[fit_rows]])
            if use_fold_mean
            else row_labels[fit_rows]
        )
        eff_fold_chunk = _resolve_device_layer_chunk(
            n_layers, int(y_f.size), d_model, device, layer_chunk
        )
        w_f_bases = [
            np.empty((n_layers, d_model), dtype=np.float64)
            for _ in range(n_bases)
        ]
        b_f_bases = [
            np.empty(n_layers, dtype=np.float64) for _ in range(n_bases)
        ]
        n_fit_sub = int(fit_rows.size)
        for c_start in range(0, n_layers, eff_fold_chunk):
            c_end = min(c_start + eff_fold_chunk, n_layers)
            base_f = _build_layer_chunk_design(
                train_last,
                train_mean,
                fold_std,
                empty_basis,
                c_start,
                c_end,
                row_indices=fit_rows,
                include_mean=use_fold_mean,
            )
            for b_idx, basis in enumerate(bases):
                x_f_chunk = _project_layer_chunk(
                    base_f, basis, c_start, c_end, n_fit_sub, use_fold_mean
                )
                w_fc, b_fc = fit_l2_logistic_weights(
                    x_f_chunk,
                    y_f,
                    chosen_lam_all[b_idx][c_start:c_end],
                    per_layer=True,
                    device=device,
                    layer_chunk=eff_fold_chunk,
                )
                w_f_bases[b_idx][c_start:c_end] = w_fc
                b_f_bases[b_idx][c_start:c_end] = b_fc
                del x_f_chunk
            del base_f

        for b_idx, basis in enumerate(bases):
            wf_r, bf_r = fold_linear_weights(
                fold_std, basis, w_f_bases[b_idx], b_f_bases[b_idx]
            )
            oof_w_raw[b_idx].append(wf_r)
            oof_b_raw[b_idx].append(bf_r)

    # Single layer-outer OOF pass over train_seqs shared across folds and bases.
    oof_raw_all = [
        np.empty((n_train_items, 4 * n_layers), dtype=np.float64)
        for _ in range(n_bases)
    ]
    for layer in range(n_layers):
        base_col = 4 * layer
        for f_idx, (held_rows, f_chunks) in enumerate(fold_chunks_list):
            for pos_a, pos_b, sel, local_offs in f_chunks:
                stats = _token_score_stats(
                    scratch.load(train_seqs.data, layer, sel),
                    [w_folds[f_idx][layer] for w_folds in oof_w_raw],
                    [b_folds[f_idx][layer] for b_folds in oof_b_raw],
                    local_offs,
                    window=window,
                )
                dst_rows = held_rows[pos_a:pos_b]
                for b_idx in range(n_bases):
                    oof_raw_all[b_idx][dst_rows, base_col : base_col + 4] = (
                        stats[:, 4 * b_idx : 4 * b_idx + 4]
                    )

    return [
        (
            chosen_w_all[b_idx],
            chosen_b_all[b_idx],
            chosen_lam_all[b_idx],
            chosen_crit_all[b_idx],
            sel_raw_all[b_idx],
            oof_raw_all[b_idx],
        )
        for b_idx in range(n_bases)
    ]


def _fit_part_a_layers(
    train_seqs: TokenSequences,
    train_last: Float32Array,
    train_mean: Float64Array | None,
    row_labels: IntArray,
    n_train_renderings: int,
    folds: Sequence[tuple[IntArray, IntArray]],
    fold_stds: Sequence[LayerStandardizer],
    select_seqs: TokenSequences,
    select_labels: IntArray,
    n_sel_conditions: int,
    standardizer: LayerStandardizer,
    basis: OrthogonalBasis,
    *,
    lambdas: Sequence[float],
    window: int,
    chunk_items: int,
    layer_chunk: int | None,
    device: str,
) -> tuple[
    Float64Array,
    Float64Array,
    Float64Array,
    Float64Array,
    Float64Array,
    Float64Array,
]:
    """Fits per-layer Part A directions, selection stats, and OOF features."""
    n_layers = train_seqs.n_layers
    d_model = train_seqs.d_model
    n_train_items = int(row_labels.size)
    n_sel_texts = int(select_labels.size)
    lam_arr = np.asarray(lambdas, dtype=np.float64)
    n_lam = int(lam_arr.size)

    y_train = (
        row_labels
        if train_mean is None
        else np.concatenate([row_labels, row_labels])
    )
    eff_full_chunk = _resolve_device_layer_chunk(
        n_layers, int(y_train.size), d_model, device, layer_chunk
    )
    grid_w = np.empty((n_layers, n_lam, d_model), dtype=np.float64)
    grid_b = np.empty((n_layers, n_lam), dtype=np.float64)
    for c_start in range(0, n_layers, eff_full_chunk):
        c_end = min(c_start + eff_full_chunk, n_layers)
        x_chunk = _build_layer_chunk_design(
            train_last,
            train_mean,
            standardizer,
            basis,
            c_start,
            c_end,
            include_mean=train_mean is not None,
        )
        w_c, b_c = fit_l2_logistic_weights(
            x_chunk,
            y_train,
            lam_arr,
            per_layer=False,
            device=device,
            layer_chunk=eff_full_chunk,
        )
        grid_w[c_start:c_end] = w_c
        grid_b[c_start:c_end] = b_c
        del x_chunk

    # Select each layer's L2 penalty on the selection block using the
    # prior-weighted signed trajectory average (reduces to last when T=1).
    sel_stats_grid = _trajectory_features_grid_chunked(
        select_seqs,
        standardizer,
        basis,
        grid_w,
        grid_b,
        window=window,
        chunk_items=chunk_items,
    )
    layer_crit = np.empty((n_layers, n_lam), dtype=np.float64)
    for j in range(n_lam):
        stats_j = sel_stats_grid[j]
        layer_summary = np.empty(
            (n_layers, n_sel_texts, n_sel_conditions), dtype=np.float64
        )
        for layer in range(n_layers):
            base = 4 * layer
            avg_signed = stats_j[:, base : base + 3].mean(axis=1)
            layer_summary[layer] = avg_signed.reshape(
                n_sel_texts, n_sel_conditions
            )
        layer_crit[:, j] = worst_condition_auroc(layer_summary, select_labels)

    best_j = pick_grid(layer_crit, lam_arr)
    layer_idx = np.arange(n_layers)
    chosen_lambdas = lam_arr[best_j]
    chosen_criteria = layer_crit[layer_idx, best_j]
    chosen_w = grid_w[layer_idx, best_j]
    chosen_b = grid_b[layer_idx, best_j]

    # Reuse winning per-layer trajectory features computed in the grid pass.
    sel_raw_feats = np.empty(
        (select_seqs.n_items, 4 * n_layers), dtype=np.float64
    )
    for layer in range(n_layers):
        base = 4 * layer
        sel_raw_feats[:, base : base + 4] = sel_stats_grid[
            int(best_j[layer]), :, base : base + 4
        ]

    # Out-of-fold 4 x L trajectory features across cluster_pair_folds.
    train_lengths = train_seqs.lengths
    oof_raw = np.empty((n_train_items, 4 * n_layers), dtype=np.float64)
    for (fit_texts, held_texts), fold_std in zip(folds, fold_stds, strict=True):
        fit_rows = _rendering_row_indices(fit_texts, n_train_renderings)
        held_rows = _rendering_row_indices(held_texts, n_train_renderings)
        use_fold_mean = train_mean is not None and not bool(
            np.all(train_lengths[fit_rows] == 1)
        )
        y_f = (
            np.concatenate([row_labels[fit_rows], row_labels[fit_rows]])
            if use_fold_mean
            else row_labels[fit_rows]
        )
        eff_fold_chunk = _resolve_device_layer_chunk(
            n_layers, int(y_f.size), d_model, device, layer_chunk
        )
        w_f = np.empty((n_layers, d_model), dtype=np.float64)
        b_f = np.empty(n_layers, dtype=np.float64)
        for c_start in range(0, n_layers, eff_fold_chunk):
            c_end = min(c_start + eff_fold_chunk, n_layers)
            x_f_chunk = _build_layer_chunk_design(
                train_last,
                train_mean,
                fold_std,
                basis,
                c_start,
                c_end,
                row_indices=fit_rows,
                include_mean=use_fold_mean,
            )
            w_fc, b_fc = fit_l2_logistic_weights(
                x_f_chunk,
                y_f,
                chosen_lambdas[c_start:c_end],
                per_layer=True,
                device=device,
                layer_chunk=eff_fold_chunk,
            )
            w_f[c_start:c_end] = w_fc
            b_f[c_start:c_end] = b_fc
            del x_f_chunk
        oof_raw[held_rows] = _trajectory_features_chunked(
            train_seqs,
            fold_std,
            basis,
            w_f,
            b_f,
            window=window,
            item_indices=held_rows,
            chunk_items=chunk_items,
        )

    return (
        chosen_w,
        chosen_b,
        chosen_lambdas,
        chosen_criteria,
        sel_raw_feats,
        oof_raw,
    )


def _finalize_part_a_stack(
    oof_raw: Float64Array,
    sel_raw_feats: Float64Array,
    row_labels: IntArray,
    select_labels: IntArray,
    *,
    n_layers: int,
    n_sel_conditions: int,
    stack_lambdas: Sequence[float],
) -> tuple[ShrunkStackFit, float, Float64Array]:
    """Standardizes OOF 4 x L features and fits `ShrunkStack` on selection."""
    n_sel_texts = int(select_labels.size)
    oof_mean = oof_raw.mean(axis=0)
    oof_dev = oof_raw.std(axis=0)
    oof_std = np.where(oof_dev > 1e-8, oof_dev, 1.0)
    z_oof = (oof_raw - oof_mean) / oof_std
    z_sel = (sel_raw_feats - oof_mean) / oof_std

    prior = shrunk_stack_prior(n_layers)
    stack_lam_arr = np.asarray(stack_lambdas, dtype=np.float64)
    stack_weights_list: list[Float64Array] = []
    stack_biases_list: list[float] = []
    sel_grid = np.empty(
        (stack_lam_arr.size, n_sel_texts, n_sel_conditions), dtype=np.float64
    )
    for idx, lam_s in enumerate(stack_lam_arr):
        w_s, b_s = fit_shrunk_stack(
            z_oof, row_labels, prior=prior, lam=float(lam_s)
        )
        stack_weights_list.append(w_s)
        stack_biases_list.append(b_s)
        sel_grid[idx] = (z_sel @ w_s + b_s).reshape(
            n_sel_texts, n_sel_conditions
        )

    stack_crit = worst_condition_auroc(sel_grid, select_labels)
    best_s = int(pick_grid(stack_crit[None, :], stack_lam_arr)[0])
    stacker = ShrunkStackFit(
        weights=stack_weights_list[best_s],
        bias=stack_biases_list[best_s],
        lam=float(stack_lam_arr[best_s]),
        prior=prior,
        oof_mean=oof_mean,
        oof_std=oof_std,
    )
    return stacker, float(stack_crit[best_s]), sel_grid[best_s]


def _fit_part_a_for_basis(
    train_seqs: TokenSequences,
    train_last: Float32Array,
    train_mean: Float64Array | None,
    labels: IntArray,
    n_train_renderings: int,
    folds: Sequence[tuple[IntArray, IntArray]],
    fold_stds: Sequence[LayerStandardizer],
    select_seqs: TokenSequences,
    select_labels: IntArray,
    n_sel_conditions: int,
    standardizer: LayerStandardizer,
    basis: OrthogonalBasis,
    *,
    lambdas: Sequence[float],
    stack_lambdas: Sequence[float],
    window: int,
    chunk_items: int,
    layer_chunk: int | None,
    device: str,
) -> tuple[
    Float64Array,
    Float64Array,
    Float64Array,
    Float64Array,
    ShrunkStackFit,
    float,
    Float64Array,
]:
    """Fits Part A (per-layer trajectory + OOF + ShrunkStack) for one basis."""
    row_labels = np.repeat(labels, n_train_renderings)
    (
        chosen_w,
        chosen_b,
        chosen_lambdas,
        chosen_criteria,
        sel_raw_feats,
        oof_raw,
    ) = _fit_part_a_layers(
        train_seqs,
        train_last,
        train_mean,
        row_labels,
        n_train_renderings,
        folds,
        fold_stds,
        select_seqs,
        select_labels,
        n_sel_conditions,
        standardizer,
        basis,
        lambdas=lambdas,
        window=window,
        chunk_items=chunk_items,
        layer_chunk=layer_chunk,
        device=device,
    )
    stacker, crit, sel_scores = _finalize_part_a_stack(
        oof_raw,
        sel_raw_feats,
        row_labels,
        select_labels,
        n_layers=train_seqs.n_layers,
        n_sel_conditions=n_sel_conditions,
        stack_lambdas=stack_lambdas,
    )
    return (
        chosen_w,
        chosen_b,
        chosen_lambdas,
        chosen_criteria,
        stacker,
        crit,
        sel_scores,
    )


class _CandidateFit(NamedTuple):
    """One basis fitted end to end, before the rank guard."""

    basis: OrthogonalBasis
    layer_weights: Float64Array
    layer_biases: Float64Array
    layer_lambdas: Float64Array
    layer_criteria: Float64Array
    stacker: ShrunkStackFit
    criterion: float
    select_scores: Float64Array


def _assemble_dmlt_orth_fit(
    standardizer: LayerStandardizer,
    rank_clean: Mapping[int, float],
    rank_fits: Mapping[int, _CandidateFit],
    *,
    clean_guard_tol: float,
    window: int,
    reports: Sequence[tuple[TokenSequences, int]],
    chunk_items: int,
) -> DMLTOrthFit:
    """Applies the clean-CV rank guard, scores reports, and packs fit."""
    rank_worst = {k: fit.criterion for k, fit in rank_fits.items()}
    selected_k = select_guarded_rank(
        rank_clean, rank_worst, clean_tol=clean_guard_tol
    )
    winner = rank_fits[selected_k]

    clean_floor = (
        rank_clean[0] - clean_guard_tol - SLACK if 0 in rank_clean else -np.inf
    )
    diagnostics = MappingProxyType(
        {
            k: MappingProxyType(
                {
                    "clean": rank_clean[k],
                    "worst": rank_worst[k],
                    "eligible": float(
                        1.0 if (k == 0 or rank_clean[k] >= clean_floor) else 0.0
                    ),
                }
            )
            for k in sorted(rank_clean)
        }
    )

    fitted = DMLTOrthFit(
        standardizer=standardizer,
        selected_rank=selected_k,
        rank_diagnostics=diagnostics,
        report_scores=[],
        window=window,
        **winner._asdict(),
    )
    report_scores: list[Float64Array] = []
    for rep_seqs, n_rep_conds in reports:
        if rep_seqs.n_items % n_rep_conds != 0:
            raise ValueError(
                "report sequence count must be divisible by n_rep_conds"
            )
        rep_flat = fitted.score_sequences(rep_seqs, chunk_items=chunk_items)
        report_scores.append(rep_flat.reshape(-1, n_rep_conds))
    return replace(fitted, report_scores=report_scores)


class DMLTOrthLayerAccumulator:
    """Fits `DMLT-Orth` across disjoint layer shards with exact parity.

    Each call to `add_shard` processes one contiguous layer slice `[l0:l1]` of
    the training token sequences, accumulating per-layer directions, selection
    trajectory features, and OOF trajectory features without holding all `L`
    layers' full token sequences on disk simultaneously. Once all `L` layers
    are populated, `finalize` fits `ShrunkStack` and applies the clean-CV rank
    guard identically to monolithic `fit_dmlt_orth`.
    """

    def __init__(
        self,
        *,
        n_layers: int,
        d_model: int,
        labels: IntArray,
        pairs: IntArray,
        texts: Sequence[str],
        select_seqs: TokenSequences,
        select_labels: IntArray,
        n_train_renderings: int = 1,
        n_sel_conditions: int = 1,
        pool_high: FloatArray | None = None,
        pool_low: FloatArray | None = None,
        fixed_basis: OrthogonalBasis | None = None,
        candidate_ranks: Sequence[int] = CANDIDATE_RANKS,
        lambdas: Sequence[float] = LAMBDAS,
        stack_lambdas: Sequence[float] = STACK_LAMBDAS,
        window: int = ROLLING_WINDOW,
        n_folds: int = N_FOLDS,
        fold_seed: int = 0,
        clean_guard_tol: float = CLEAN_GUARD_TOL,
        chunk_items: int = SCORE_CHUNK_ITEMS,
        layer_chunk: int | None = None,
        device: str = "cpu",
    ) -> None:
        """Initializes per-rank layer-shard accumulation buffers.

        Args:
            n_layers: Total model layer count `L`.
            d_model: Residual stream width `d`.
            labels: Binary training text labels `(n_train,)`.
            pairs: Pair ids of training texts `(n_train,)`.
            texts: Raw training texts for `cluster_pair_folds`.
            select_seqs: Full `L`-layer selection token sequences.
            select_labels: Binary selection text labels `(n_sel,)`.
            n_train_renderings: Renderings per training text.
            n_sel_conditions: Conditions per selection text.
            pool_high: Unlabeled pool activations `(L, M, W, d)` at high levels.
            pool_low: Unlabeled pool activations `(L, M, W, d)` at low levels.
            fixed_basis: Optional prebuilt `OrthogonalBasis` of `L` layers.
            candidate_ranks: Ranks evaluated by the clean-CV rank guard.
            lambdas: Per-layer L2 logistic penalty grid.
            stack_lambdas: `ShrunkStack` penalty grid.
            window: Rolling mean window `W`.
            n_folds: Cross-fitting fold count.
            fold_seed: Seed passed to `cluster_pair_folds`.
            clean_guard_tol: Clean selection non-inferiority margin.
            chunk_items: Items processed per streaming chunk.
            layer_chunk: Optional maximum layers solved simultaneously.
            device: Torch device for layer logistic fits.

        Raises:
            ValueError: If shapes, layer counts, or rank/pool arguments are
                invalid.
        """
        if n_layers < 1 or d_model < 1:
            raise ValueError(
                f"n_layers and d_model must be >= 1, got ({n_layers}, "
                f"{d_model})"
            )
        if layer_chunk is not None and layer_chunk < 1:
            raise ValueError(f"layer_chunk must be >= 1, got {layer_chunk}")
        if n_train_renderings < 1 or labels.size == 0:
            raise ValueError("labels must be non-empty and renderings >= 1")
        if (
            n_sel_conditions < 1
            or select_seqs.n_items != int(select_labels.size) * n_sel_conditions
        ):
            raise ValueError(
                "select_seqs item count must equal len(select_labels) * "
                "n_sel_conditions"
            )
        if select_seqs.n_layers != n_layers or select_seqs.d_model != d_model:
            raise ValueError(
                "select_seqs layers and width must match (n_layers, d_model)"
            )

        self._n_layers = int(n_layers)
        self._d_model = int(d_model)
        self._labels = np.asarray(labels, dtype=np.int64)
        self._row_labels = np.repeat(self._labels, n_train_renderings)
        self._n_train_items = int(self._row_labels.size)
        self._n_train_renderings = int(n_train_renderings)
        self._select_seqs = select_seqs
        self._select_labels = np.asarray(select_labels, dtype=np.int64)
        self._n_sel_conditions = int(n_sel_conditions)
        self._pool_high = pool_high
        self._pool_low = pool_low
        self._fixed_basis = fixed_basis
        self._lambdas = tuple(float(v) for v in lambdas)
        self._stack_lambdas = tuple(float(v) for v in stack_lambdas)
        self._window = int(window)
        self._clean_guard_tol = float(clean_guard_tol)
        self._chunk_items = int(chunk_items)
        self._layer_chunk = layer_chunk
        self._device = device

        if fixed_basis is not None:
            if fixed_basis.n_layers != n_layers:
                raise ValueError("fixed_basis layer count must match n_layers")
            self._ranks: tuple[int, ...] = (max(fixed_basis.ranks, default=0),)
            self._max_rank = self._ranks[0]
        else:
            ranks_sorted = sorted(set(candidate_ranks))
            if not ranks_sorted:
                raise ValueError("candidate_ranks must be non-empty")
            self._ranks = tuple(ranks_sorted)
            self._max_rank = max(ranks_sorted)
            if self._max_rank > 0 and (pool_high is None or pool_low is None):
                raise ValueError(
                    "pool_high and pool_low are required when max rank > 0"
                )

        self.folds = tuple(
            mr.cluster_pair_folds(
                pair_matrix(pairs), texts, n_folds=n_folds, seed=fold_seed
            )
        )
        self._populated = np.zeros(self._n_layers, dtype=bool)
        self._std_mean = np.empty((self._n_layers, self._d_model), np.float64)
        self._std_rms = np.empty(self._n_layers, dtype=np.float64)

        self._bases: dict[int, list[Float64Array | None]] = {
            k: [None] * self._n_layers for k in self._ranks
        }
        self._chosen_w: dict[int, Float64Array] = {
            k: np.empty((self._n_layers, self._d_model), dtype=np.float64)
            for k in self._ranks
        }
        self._chosen_b: dict[int, Float64Array] = {
            k: np.empty(self._n_layers, dtype=np.float64) for k in self._ranks
        }
        self._chosen_lambdas: dict[int, Float64Array] = {
            k: np.empty(self._n_layers, dtype=np.float64) for k in self._ranks
        }
        self._chosen_criteria: dict[int, Float64Array] = {
            k: np.empty(self._n_layers, dtype=np.float64) for k in self._ranks
        }
        self._sel_raw: dict[int, Float64Array] = {
            k: np.empty(
                (select_seqs.n_items, 4 * self._n_layers), dtype=np.float64
            )
            for k in self._ranks
        }
        self._oof_raw: dict[int, Float64Array] = {
            k: np.empty(
                (self._n_train_items, 4 * self._n_layers), dtype=np.float64
            )
            for k in self._ranks
        }

    def add_shard(
        self,
        layer_offset: int,
        shard_seqs: TokenSequences,
        *,
        shard_last: Float32Array | None = None,
        shard_mean: Float64Array | None = None,
        shard_std: LayerStandardizer | None = None,
        shard_fold_stds: Sequence[LayerStandardizer] | None = None,
    ) -> None:
        """Accumulates per-layer Part A features for `[layer_offset:end]`.

        Args:
            layer_offset: Starting 0-based global layer index of `shard_seqs`.
            shard_seqs: Training token sequences for layers
                `layer_offset .. layer_offset + shard_seqs.n_layers - 1`.
            shard_last: Optional precomputed float32 last tokens `(S, N, d)`.
            shard_mean: Optional precomputed float64 mean tokens `(S, N, d)`.
            shard_std: Optional precomputed clean standardizer for the shard.
            shard_fold_stds: Optional precomputed per-fold clean standardizers.

        Raises:
            ValueError: If shard bounds, shapes, or overlap checks fail.
        """
        k_s = shard_seqs.n_layers
        l0 = int(layer_offset)
        l1 = l0 + k_s
        if l0 < 0 or l1 > self._n_layers:
            raise ValueError(
                f"shard [{l0}:{l1}] out of bounds for n_layers={self._n_layers}"
            )
        if shard_seqs.d_model != self._d_model:
            raise ValueError(
                f"shard d_model {shard_seqs.d_model} != {self._d_model}"
            )
        if shard_seqs.n_items != self._n_train_items:
            raise ValueError(
                f"shard n_items {shard_seqs.n_items} != {self._n_train_items}"
            )
        if bool(np.any(self._populated[l0:l1])):
            raise ValueError(f"shard [{l0}:{l1}] overlaps already populated")

        if shard_std is None and shard_fold_stds is None:
            std_cur, fold_stds_cur = fit_clean_and_fold_standardizers(
                shard_seqs,
                self.folds,
                self._n_train_renderings,
                chunk_items=self._chunk_items,
            )
        else:
            std_cur = (
                fit_clean_standardizer(
                    shard_seqs,
                    self._n_train_renderings,
                    chunk_items=self._chunk_items,
                )
                if shard_std is None
                else shard_std
            )
            fold_stds_cur = (
                fit_fold_standardizers(
                    shard_seqs,
                    self.folds,
                    self._n_train_renderings,
                    chunk_items=self._chunk_items,
                )
                if shard_fold_stds is None
                else list(shard_fold_stds)
            )
        last_cur = (
            shard_seqs.last_tokens_f32() if shard_last is None else shard_last
        )
        if shard_mean is not None:
            expected_mean = (k_s, self._n_train_items, self._d_model)
            unit_lengths = bool(np.all(shard_seqs.lengths == 1))
            if (
                unit_lengths
                or shard_mean.shape != expected_mean
                or shard_mean.dtype != np.float64
            ):
                raise ValueError(
                    f"shard_mean must be float64 of shape {expected_mean} and "
                    "None for unit-length sequences"
                )
            mean_cur: Float64Array | None = shard_mean
        else:
            mean_cur = mean_tokens_or_none(
                shard_seqs, chunk_items=self._chunk_items
            )
        self._std_mean[l0:l1] = std_cur.mean
        self._std_rms[l0:l1] = std_cur.rms

        if self._fixed_basis is not None:
            shard_candidates: list[tuple[int, OrthogonalBasis]] = [
                (
                    self._ranks[0],
                    OrthogonalBasis(self._fixed_basis.bases[l0:l1]),
                )
            ]
        else:
            if self._max_rank > 0:
                assert self._pool_high is not None
                assert self._pool_low is not None
                full_shard_basis = build_paired_subspace(
                    self._pool_high[l0:l1],
                    self._pool_low[l0:l1],
                    std_cur.rms,
                    max_rank=self._max_rank,
                )
            else:
                full_shard_basis = OrthogonalBasis.empty(k_s, self._d_model)
            shard_candidates = [
                (k, full_shard_basis.truncate(k)) for k in self._ranks
            ]

        select_shard = TokenSequences(
            data=self._select_seqs.data[l0:l1],
            offsets=self._select_seqs.offsets,
        )
        part_a_results = _fit_part_a_layers_multi(
            shard_seqs,
            last_cur,
            mean_cur,
            self._row_labels,
            self._n_train_renderings,
            self.folds,
            fold_stds_cur,
            select_shard,
            self._select_labels,
            self._n_sel_conditions,
            std_cur,
            [basis_s for _, basis_s in shard_candidates],
            lambdas=self._lambdas,
            window=self._window,
            chunk_items=self._chunk_items,
            layer_chunk=self._layer_chunk,
            device=self._device,
        )
        for (k, basis_s), (
            w_s,
            b_s,
            lam_s,
            crit_s,
            sel_s,
            oof_s,
        ) in zip(shard_candidates, part_a_results, strict=True):
            self._chosen_w[k][l0:l1] = w_s
            self._chosen_b[k][l0:l1] = b_s
            self._chosen_lambdas[k][l0:l1] = lam_s
            self._chosen_criteria[k][l0:l1] = crit_s
            self._sel_raw[k][:, 4 * l0 : 4 * l1] = sel_s
            self._oof_raw[k][:, 4 * l0 : 4 * l1] = oof_s
            for pos, q_mat in enumerate(basis_s.bases):
                self._bases[k][l0 + pos] = q_mat

        self._populated[l0:l1] = True

    def finalize(
        self, *, reports: Sequence[tuple[TokenSequences, int]] = ()
    ) -> DMLTOrthFit:
        """Fits `ShrunkStack`, runs the clean-CV rank guard, and returns fit.

        Args:
            reports: Optional `(report_seqs, n_conditions)` blocks to score.

        Returns:
            Fitted `DMLTOrthFit`.

        Raises:
            ValueError: If any layer in `0..n_layers-1` has not been populated.
        """
        if not bool(np.all(self._populated)):
            missing = np.flatnonzero(~self._populated).tolist()
            raise ValueError(
                f"cannot finalize with missing layers not populated: {missing}"
            )
        standardizer = LayerStandardizer(
            mean=self._std_mean.copy(), rms=self._std_rms.copy()
        )
        rank_clean: dict[int, float] = {}
        rank_fits: dict[int, _CandidateFit] = {}
        for k in self._ranks:
            bases_k = tuple(q for q in self._bases[k] if q is not None)
            basis_k = OrthogonalBasis(bases_k)
            stacker_k, crit_k, sel_scores_k = _finalize_part_a_stack(
                self._oof_raw[k],
                self._sel_raw[k],
                self._row_labels,
                self._select_labels,
                n_layers=self._n_layers,
                n_sel_conditions=self._n_sel_conditions,
                stack_lambdas=self._stack_lambdas,
            )
            rank_clean[k] = float(
                auroc(sel_scores_k[:, 0], self._select_labels)
            )
            rank_fits[k] = _CandidateFit(
                basis_k,
                self._chosen_w[k].copy(),
                self._chosen_b[k].copy(),
                self._chosen_lambdas[k].copy(),
                self._chosen_criteria[k].copy(),
                stacker_k,
                crit_k,
                sel_scores_k,
            )
        return _assemble_dmlt_orth_fit(
            standardizer,
            rank_clean,
            rank_fits,
            clean_guard_tol=self._clean_guard_tol,
            window=self._window,
            reports=reports,
            chunk_items=self._chunk_items,
        )


@dataclass(frozen=True, eq=False)
class DMLTOrthSuite:
    """Fits returned together by `fit_dmlt_orth_suite`.

    Attributes:
        guarded: Fit at the rank the clean-CV guard selected, or None when no
            candidate ranks were given.
        ablations: Ungated fits by name, in the order they were requested.
    """

    guarded: DMLTOrthFit | None
    ablations: Mapping[str, DMLTOrthFit]


def fit_dmlt_orth_suite(
    train_seqs: TokenSequences,
    labels: IntArray,
    pairs: IntArray,
    texts: Sequence[str],
    select_seqs: TokenSequences,
    select_labels: IntArray,
    *,
    ablations: Mapping[str, int | OrthogonalBasis],
    n_train_renderings: int = 1,
    n_sel_conditions: int = 1,
    pool_high: FloatArray | None = None,
    pool_low: FloatArray | None = None,
    candidate_ranks: Sequence[int] = CANDIDATE_RANKS,
    reports: Sequence[tuple[TokenSequences, int]] = (),
    lambdas: Sequence[float] = LAMBDAS,
    stack_lambdas: Sequence[float] = STACK_LAMBDAS,
    window: int = ROLLING_WINDOW,
    n_folds: int = N_FOLDS,
    fold_seed: int = 0,
    clean_guard_tol: float = CLEAN_GUARD_TOL,
    chunk_items: int = SCORE_CHUNK_ITEMS,
    layer_chunk: int | None = None,
    device: str = "cpu",
    standardizer: LayerStandardizer | None = None,
    fold_standardizers: Sequence[LayerStandardizer] | None = None,
    train_last: Float32Array | None = None,
    train_mean: Float64Array | None = None,
) -> DMLTOrthSuite:
    """Fits `DMLT-Orth` and its ablations in one shared pass (section 5.2).

    Every returned fit is bit-identical to its own `fit_dmlt_orth` call. All
    bases share one read of the training and selection tokens, and an
    ablation at an integer rank reuses the candidate fit of that rank.

    Args:
        train_seqs: Training token sequences, length `len(labels) *
            n_train_renderings` in text-major order with rendering 0 clean.
        labels: Binary 0/1 labels of the training texts, shape `(n_train,)`.
        pairs: Pair ids of the training texts, shape `(n_train,)`.
        texts: Raw training texts, length `n_train`, for `cluster_pair_folds`.
        select_seqs: Selection token sequences, length `len(select_labels) *
            n_sel_conditions` in text-major order with condition 0 clean.
        select_labels: Binary 0/1 labels of the selection texts.
        ablations: Ungated fits by name, each an explicit basis or the rank
            of the paired-level subspace to project out.
        n_train_renderings: Renderings per training text (`1` for clean
            training, `K` for decoy-augmented training).
        n_sel_conditions: Conditions per selection text (condition 0 is clean).
        pool_high: Unlabeled pool activations at `high` levels, `(L, M, W, d)`.
        pool_low: Unlabeled pool activations at `low` levels, `(L, M, W, d)`.
        candidate_ranks: Ranks evaluated by the clean-CV rank guard. Empty
            fits the ablations alone.
        reports: Optional `(report_seqs, n_conditions)` blocks every fit scores.
        lambdas: Per-layer L2 logistic penalty grid.
        stack_lambdas: `ShrunkStack` penalty grid.
        window: Rolling mean window `W` (default 10).
        n_folds: Number of pair/group cross-fitting folds (default 5).
        fold_seed: Seed passed to `cluster_pair_folds`.
        clean_guard_tol: Clean selection non-inferiority margin (default 0.005).
        chunk_items: Items processed per streaming chunk.
        layer_chunk: Optional maximum layers standardized and fitted together.
            When None, adapts to keep chunk buffers within
            `LOGISTIC_CHUNK_BYTES`.
        device: Torch device for layer logistic fits.
        standardizer: Optional precomputed clean standardizer, equal to
            `fit_layer_standardizer(train_seqs, clean_indices,
            chunk_items=chunk_items)`. Fitted here when None.
        fold_standardizers: Optional precomputed per-fold clean
            standardizers in `cluster_pair_folds` order, each fitted on
            `fit_texts * n_train_renderings` with `chunk_items`. Fitted here
            when None.
        train_last: Optional precomputed `train_seqs.last_tokens_f32()`.
        train_mean: Optional precomputed
            `train_seqs.mean_tokens(chunk_items=chunk_items)`. Must be None
            when every training sequence has one token.

    Returns:
        The rank-guarded fit, if any, and the ablations in given order.

    Raises:
        ValueError: If there is nothing to fit, or sequence counts, shapes,
            `layer_chunk`, pool arguments, or precomputed statistics are
            invalid.
    """
    if not candidate_ranks and not ablations:
        raise ValueError("nothing to fit: no candidate ranks and no ablations")
    if layer_chunk is not None and layer_chunk < 1:
        raise ValueError(f"layer_chunk must be >= 1, got {layer_chunk}")
    n_texts = int(labels.size)
    if (
        n_train_renderings < 1
        or train_seqs.n_items != n_texts * n_train_renderings
    ):
        raise ValueError(
            "train_seqs item count must equal len(labels) * n_train_renderings"
        )
    if (
        n_sel_conditions < 1
        or select_seqs.n_items != int(select_labels.size) * n_sel_conditions
    ):
        raise ValueError(
            "select_seqs item count must equal len(select_labels) * "
            "n_sel_conditions"
        )
    if (
        select_seqs.n_layers != train_seqs.n_layers
        or select_seqs.d_model != train_seqs.d_model
    ):
        raise ValueError("select_seqs layers and width must match train_seqs")

    n_layers = train_seqs.n_layers
    d_model = train_seqs.d_model
    token_shape = (n_layers, train_seqs.n_items, d_model)
    unit_lengths = bool(np.all(train_seqs.lengths == 1))
    if standardizer is not None:
        check_standardizer_shape(standardizer, n_layers, d_model)
    if train_last is not None and (
        train_last.shape != token_shape or train_last.dtype != np.float32
    ):
        raise ValueError(
            f"train_last must be float32 of shape {token_shape}, got "
            f"{train_last.dtype} {train_last.shape}"
        )
    if train_mean is not None and (
        unit_lengths
        or train_mean.shape != token_shape
        or train_mean.dtype != np.float64
    ):
        raise ValueError(
            f"train_mean must be float64 of shape {token_shape} and None "
            "for unit-length sequences"
        )
    folds = mr.cluster_pair_folds(
        pair_matrix(pairs), texts, n_folds=n_folds, seed=fold_seed
    )
    if fold_standardizers is not None:
        check_fold_standardizers(
            fold_standardizers, len(folds), n_layers, d_model
        )

    if standardizer is None and fold_standardizers is None:
        standardizer, fold_stds = fit_clean_and_fold_standardizers(
            train_seqs, folds, n_train_renderings, chunk_items=chunk_items
        )
    else:
        if standardizer is None:
            standardizer = fit_clean_standardizer(
                train_seqs, n_train_renderings, chunk_items=chunk_items
            )
        fold_stds = (
            fit_fold_standardizers(
                train_seqs, folds, n_train_renderings, chunk_items=chunk_items
            )
            if fold_standardizers is None
            else list(fold_standardizers)
        )
    if train_last is None:
        train_last = train_seqs.last_tokens_f32()
    if train_mean is None:
        train_mean = mean_tokens_or_none(train_seqs, chunk_items=chunk_items)

    ranks = sorted(
        set(candidate_ranks)
        | {spec for spec in ablations.values() if isinstance(spec, int)}
    )
    max_k = max(ranks, default=0)
    if max_k > 0:
        if pool_high is None or pool_low is None:
            raise ValueError(
                "pool_high and pool_low are required when max rank > 0"
            )
        full_basis = build_paired_subspace(
            pool_high, pool_low, standardizer.rms, max_rank=max_k
        )
    else:
        full_basis = OrthogonalBasis.empty(n_layers, d_model)
    bases: dict[int | str, OrthogonalBasis] = {
        k: full_basis.truncate(k) for k in ranks
    }
    for name, spec in ablations.items():
        if not isinstance(spec, int):
            bases[name] = spec

    row_labels = np.repeat(labels, n_train_renderings)
    part_a_results = _fit_part_a_layers_multi(
        train_seqs,
        train_last,
        train_mean,
        row_labels,
        n_train_renderings,
        folds,
        fold_stds,
        select_seqs,
        select_labels,
        n_sel_conditions,
        standardizer,
        list(bases.values()),
        lambdas=lambdas,
        window=window,
        chunk_items=chunk_items,
        layer_chunk=layer_chunk,
        device=device,
    )
    clean_auroc: dict[int | str, float] = {}
    fits: dict[int | str, _CandidateFit] = {}
    for (key, basis), (
        chosen_w,
        chosen_b,
        chosen_lambdas,
        chosen_criteria,
        sel_raw_feats,
        oof_raw,
    ) in zip(bases.items(), part_a_results, strict=True):
        stacker, crit, sel_scores = _finalize_part_a_stack(
            oof_raw,
            sel_raw_feats,
            row_labels,
            select_labels,
            n_layers=n_layers,
            n_sel_conditions=n_sel_conditions,
            stack_lambdas=stack_lambdas,
        )
        clean_auroc[key] = float(auroc(sel_scores[:, 0], select_labels))
        fits[key] = _CandidateFit(
            basis,
            chosen_w,
            chosen_b,
            chosen_lambdas,
            chosen_criteria,
            stacker,
            crit,
            sel_scores,
        )

    def assemble(keys: Mapping[int, int | str]) -> DMLTOrthFit:
        """Runs the rank guard over the fits of `keys`, by reported rank."""
        return _assemble_dmlt_orth_fit(
            standardizer,
            {rank: clean_auroc[key] for rank, key in keys.items()},
            {rank: fits[key] for rank, key in keys.items()},
            clean_guard_tol=clean_guard_tol,
            window=window,
            reports=reports,
            chunk_items=chunk_items,
        )

    guarded = (
        assemble({k: k for k in sorted(set(candidate_ranks))})
        if candidate_ranks
        else None
    )
    ablation_fits: dict[str, DMLTOrthFit] = {}
    for name, spec in ablations.items():
        key = spec if isinstance(spec, int) else name
        ablation_fits[name] = assemble({max(bases[key].ranks, default=0): key})
    return DMLTOrthSuite(guarded=guarded, ablations=ablation_fits)


def fit_dmlt_orth(
    train_seqs: TokenSequences,
    labels: IntArray,
    pairs: IntArray,
    texts: Sequence[str],
    select_seqs: TokenSequences,
    select_labels: IntArray,
    *,
    n_train_renderings: int = 1,
    n_sel_conditions: int = 1,
    pool_high: FloatArray | None = None,
    pool_low: FloatArray | None = None,
    fixed_basis: OrthogonalBasis | None = None,
    candidate_ranks: Sequence[int] = CANDIDATE_RANKS,
    reports: Sequence[tuple[TokenSequences, int]] = (),
    lambdas: Sequence[float] = LAMBDAS,
    stack_lambdas: Sequence[float] = STACK_LAMBDAS,
    window: int = ROLLING_WINDOW,
    n_folds: int = N_FOLDS,
    fold_seed: int = 0,
    clean_guard_tol: float = CLEAN_GUARD_TOL,
    chunk_items: int = SCORE_CHUNK_ITEMS,
    layer_chunk: int | None = None,
    device: str = "cpu",
    standardizer: LayerStandardizer | None = None,
    fold_standardizers: Sequence[LayerStandardizer] | None = None,
    train_last: Float32Array | None = None,
    train_mean: Float64Array | None = None,
) -> DMLTOrthFit:
    """Fits `DMLT-Orth` (or an explicit ablation) end-to-end (section 5.2).

    Args:
        train_seqs: Training token sequences, length `len(labels) *
            n_train_renderings` in text-major order with rendering 0 clean.
        labels: Binary 0/1 labels of the training texts, shape `(n_train,)`.
        pairs: Pair ids of the training texts, shape `(n_train,)`.
        texts: Raw training texts, length `n_train`, for `cluster_pair_folds`.
        select_seqs: Selection token sequences, length `len(select_labels) *
            n_sel_conditions` in text-major order with condition 0 clean.
        select_labels: Binary 0/1 labels of the selection texts.
        n_train_renderings: Renderings per training text (`1` for clean
            training, `K` for decoy-augmented training).
        n_sel_conditions: Conditions per selection text (condition 0 is clean).
        pool_high: Unlabeled pool activations at `high` levels, `(L, M, W, d)`.
        pool_low: Unlabeled pool activations at `low` levels, `(L, M, W, d)`.
        fixed_basis: Optional prebuilt `OrthogonalBasis` (for ablations such as
            `Q_prd3` or `Q_hyb13`); bypasses rank guard search when provided.
        candidate_ranks: Ranks evaluated by the clean-CV rank guard.
        reports: Optional `(report_seqs, n_conditions)` blocks to score.
        lambdas: Per-layer L2 logistic penalty grid.
        stack_lambdas: `ShrunkStack` penalty grid.
        window: Rolling mean window `W` (default 10).
        n_folds: Number of pair/group cross-fitting folds (default 5).
        fold_seed: Seed passed to `cluster_pair_folds`.
        clean_guard_tol: Clean selection non-inferiority margin (default 0.005).
        chunk_items: Items processed per streaming chunk.
        layer_chunk: Optional maximum layers standardized and fitted together.
            When None, adapts to keep chunk buffers within
            `LOGISTIC_CHUNK_BYTES`.
        device: Torch device for layer logistic fits.
        standardizer: Optional precomputed clean standardizer, equal to
            `fit_layer_standardizer(train_seqs, clean_indices,
            chunk_items=chunk_items)`. Fitted here when None.
        fold_standardizers: Optional precomputed per-fold clean
            standardizers in `cluster_pair_folds` order, each fitted on
            `fit_texts * n_train_renderings` with `chunk_items`. Fitted here
            when None.
        train_last: Optional precomputed `train_seqs.last_tokens_f32()`.
        train_mean: Optional precomputed
            `train_seqs.mean_tokens(chunk_items=chunk_items)`. Must be None
            when every training sequence has one token.

    Returns:
        Fitted `DMLTOrthFit`.

    Raises:
        ValueError: If sequence counts, shapes, `layer_chunk`, pool
            arguments, or precomputed statistics are invalid.
    """
    if fixed_basis is None and not candidate_ranks:
        raise ValueError("candidate_ranks must be non-empty")
    suite = fit_dmlt_orth_suite(
        train_seqs,
        labels,
        pairs,
        texts,
        select_seqs,
        select_labels,
        ablations={} if fixed_basis is None else {"fixed": fixed_basis},
        n_train_renderings=n_train_renderings,
        n_sel_conditions=n_sel_conditions,
        pool_high=pool_high,
        pool_low=pool_low,
        candidate_ranks=candidate_ranks if fixed_basis is None else (),
        reports=reports,
        lambdas=lambdas,
        stack_lambdas=stack_lambdas,
        window=window,
        n_folds=n_folds,
        fold_seed=fold_seed,
        clean_guard_tol=clean_guard_tol,
        chunk_items=chunk_items,
        layer_chunk=layer_chunk,
        device=device,
        standardizer=standardizer,
        fold_standardizers=fold_standardizers,
        train_last=train_last,
        train_mean=train_mean,
    )
    return suite.guarded or suite.ablations["fixed"]
