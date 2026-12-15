"""Synthetic DMLT-Orth inputs and exact fit comparison for reader tests.

Both the DMLT-Orth and the I3 suite tests load this module with
`runpy.run_path`, so it imports nothing from the test packages.
"""

from typing import Any

import numpy as np

from tomography.reading.dmlt_orth import DMLTOrthFit
from tomography.reading.dmlt_orth import TokenSequences


def synthetic_dmlt_inputs(n_renderings: int, *, seed: int) -> dict[str, Any]:
    """Builds variable-length training, selection, and pool activations.

    Args:
        n_renderings: Renderings per training text; rendering 0 is clean and
            the others carry a last-token decoy.
        seed: Seed of the generator.

    Returns:
        Mapping with `train_seqs`, `labels`, `pairs`, `raw_texts`,
        `select_seqs` (two conditions per text), `select_labels`,
        `pool_high`, `pool_low`, and `pool_clean`.
    """
    rng = np.random.default_rng(seed)
    n_layers, d_model, n_wordings = 3, 10, 3
    n_train_pairs, n_sel_pairs, n_pool = 12, 8, 10

    def synth_item(label: int, decoy_idx: int | None) -> np.ndarray:
        length = int(rng.integers(2, 9))
        arr = 0.25 * rng.standard_normal((n_layers, length, d_model))
        arr[:, :, 0] += 0.9 * (1.0 if label == 1 else -1.0)
        if decoy_idx is not None:
            arr[:, -1, 1 + decoy_idx] += 4.0 * float(rng.choice([-1.0, 1.0]))
        return arr.astype(np.float32)

    train_items: list[np.ndarray] = []
    labels: list[int] = []
    pairs: list[int] = []
    raw_texts: list[str] = []
    for p in range(n_train_pairs):
        for label in (1, 0):
            train_items.append(synth_item(label, None))
            for r in range(1, n_renderings):
                train_items.append(synth_item(label, (p + r) % n_wordings))
            labels.append(label)
            pairs.append(p)
            raw_texts.append(f"synthetic statement {p} {label}")
    sel_items: list[np.ndarray] = []
    sel_labels: list[int] = []
    for p in range(n_sel_pairs):
        for label in (1, 0):
            sel_items.append(synth_item(label, None))
            sel_items.append(synth_item(label, p % n_wordings))
            sel_labels.append(label)
    pool_high = np.empty((n_layers, n_pool, n_wordings, d_model))
    pool_low = np.empty_like(pool_high)
    for i in range(n_pool):
        base = 0.25 * rng.standard_normal((n_layers, d_model))
        for w_idx in range(n_wordings):
            shift = np.zeros((n_layers, d_model))
            shift[:, 1 + w_idx] = 3.0
            pool_high[:, i, w_idx, :] = base + shift
            pool_low[:, i, w_idx, :] = base - shift
    return {
        "train_seqs": TokenSequences.from_lists(train_items),
        "labels": np.array(labels, dtype=np.int64),
        "pairs": np.array(pairs, dtype=np.int64),
        "raw_texts": raw_texts,
        "select_seqs": TokenSequences.from_lists(sel_items),
        "select_labels": np.array(sel_labels, dtype=np.int64),
        "pool_high": pool_high,
        "pool_low": pool_low,
        "pool_clean": 0.5 * (pool_high + pool_low)[:, :, 0, :],
    }


def assert_dmlt_fits_identical(got: DMLTOrthFit, ref: DMLTOrthFit) -> None:
    """Asserts every array and scalar of two DMLT-Orth fits is identical.

    Args:
        got: Fit under test.
        ref: Reference fit.
    """
    assert got.selected_rank == ref.selected_rank
    assert got.rank_diagnostics == ref.rank_diagnostics
    assert got.criterion == ref.criterion
    assert got.window == ref.window
    assert np.array_equal(got.standardizer.mean, ref.standardizer.mean)
    assert np.array_equal(got.standardizer.rms, ref.standardizer.rms)
    assert len(got.basis.bases) == len(ref.basis.bases)
    for q_got, q_ref in zip(got.basis.bases, ref.basis.bases, strict=True):
        assert np.array_equal(q_got, q_ref)
    for name in (
        "layer_weights",
        "layer_biases",
        "layer_lambdas",
        "layer_criteria",
        "select_scores",
    ):
        assert np.array_equal(getattr(got, name), getattr(ref, name)), name
    for name in ("weights", "prior", "oof_mean", "oof_std"):
        assert np.array_equal(
            getattr(got.stacker, name), getattr(ref.stacker, name)
        ), name
    assert got.stacker.bias == ref.stacker.bias
    assert got.stacker.lam == ref.stacker.lam
    assert len(got.report_scores) == len(ref.report_scores)
    for r_got, r_ref in zip(got.report_scores, ref.report_scores, strict=True):
        assert np.array_equal(r_got, r_ref)
    assert np.array_equal(got.steering_directions(), ref.steering_directions())
