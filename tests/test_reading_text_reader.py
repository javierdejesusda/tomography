"""Tests for the I2 text-token reader fits and selection rule."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from tomography.experiments.base import derive_seed
from tomography.experiments.sweep import shuffle_within_groups
from tomography.reading import multireadout as mr
from tomography.reading import text_reader as tr
from tomography.reading.invariance import pair_matrix
from tomography.reading.metrics import auroc


def _labelled(
    rng: np.random.Generator,
    n_layers: int,
    n_pairs: int,
    n_conditions: int,
    width: int,
) -> tuple[NDArray[np.float32], NDArray[np.int64], NDArray[np.int64]]:
    """Fake features with a weak label signal on dimension 0.

    Returns:
        Features of shape (L, n, C, d), labels (n,) and pair ids (n,).
    """
    n = 2 * n_pairs
    labels = np.tile(np.array([0, 1], dtype=np.int64), n_pairs)
    pairs = np.repeat(np.arange(n_pairs, dtype=np.int64), 2)
    feats = rng.normal(size=(n_layers, n, n_conditions, width))
    feats[:, :, :, 0] += 0.8 * (2 * labels - 1)[None, :, None]
    feats += 3.0
    return feats.astype(np.float32), labels, pairs


class _Recorder:
    """A deterministic layer scorer that records its calls."""

    def __init__(self, n_renderings: int) -> None:
        self.n_renderings = n_renderings
        self.calls: list[tuple[bool, int, slice]] = []
        self.clean_means: list[float] = []

    def __call__(
        self,
        train_x: NDArray[np.float32],
        labels: NDArray[np.int64],
        params: NDArray[np.float64],
        *,
        eval_x: Sequence[NDArray[np.float32]],
        seed: int,
        layers: slice,
        per_layer: bool,
    ) -> tuple[NDArray[np.float64], list[NDArray[np.float64]]]:
        self.calls.append((per_layer, seed, layers))
        clean = train_x[:, :: self.n_renderings].astype(np.float64)
        self.clean_means.append(float(np.abs(clean.mean(axis=1)).max()))

        def score(x: NDArray[np.float32]) -> NDArray[np.float64]:
            base = x[..., 0].astype(np.float64)
            if per_layer:
                return base
            return np.repeat(base[:, None, :], len(params), axis=1)

        return score(train_x), [score(ev) for ev in eval_x]


def test_statistics_use_clean_rows_only() -> None:
    rng = np.random.default_rng(0)
    train, _, _ = _labelled(rng, 2, 5, 3, 4)
    evals = [rng.normal(size=(2, 6, 2, 4)).astype(np.float32)]

    rows, [ev_rows] = tr.standardize_renderings(train, evals, block_widths=(4,))

    _, [want_rows, want_ev] = mr.standardize_blocks(
        train[:, :, 0],
        [train.reshape(2, 30, 4), evals[0].reshape(2, 12, 4)],
        block_widths=(4,),
    )
    np.testing.assert_allclose(rows, want_rows, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(ev_rows, want_ev, rtol=1e-6, atol=1e-6)

    moved = train.copy()
    moved[:, :, 1:] += 50.0
    rows_moved, [ev_moved] = tr.standardize_renderings(
        moved, evals, block_widths=(4,)
    )
    np.testing.assert_array_equal(rows_moved[:, ::3], rows[:, ::3])
    np.testing.assert_array_equal(ev_moved, ev_rows)

    n_renderings = 3
    full, labels, pairs = _labelled(rng, 2, 10, n_renderings, 4)
    select, sel_labels, _ = _labelled(rng, 2, 4, 2, 4)
    texts = [f"t{i}" for i in range(len(labels))]
    recorder = _Recorder(n_renderings)
    tr.fit_stacked(
        full,
        labels,
        pairs,
        texts,
        select,
        sel_labels,
        scorer=recorder,
        seed=1,
        fold_seed=2,
    )
    assert len(recorder.clean_means) == 1 + tr.N_FOLDS
    assert max(recorder.clean_means) < 1e-5


def test_renderings_share_the_fold_of_their_pair() -> None:
    n_pairs, n_renderings = 10, 3
    pairs = np.repeat(np.arange(n_pairs, dtype=np.int64), 2)
    texts = [f"t{i}" for i in range(2 * n_pairs)]
    texts[2] = texts[0]
    texts[7] = texts[5]

    folds = tr.rendering_folds(
        pairs, texts, n_renderings=n_renderings, n_folds=5, seed=7
    )

    want = mr.cluster_pair_folds(pair_matrix(pairs), texts, n_folds=5, seed=7)
    assert len(folds) == len(want) == 5
    n_rows = 2 * n_pairs * n_renderings
    for fold, (_, want_held) in zip(folds, want, strict=True):
        np.testing.assert_array_equal(fold.held_texts, want_held)
        held = set(fold.held_rows.tolist())
        assert held.isdisjoint(fold.fit_rows.tolist())
        assert len(held) + len(fold.fit_rows) == n_rows
        held_texts = {row // n_renderings for row in held}
        for text in held_texts:
            rows = {text * n_renderings + a for a in range(n_renderings)}
            assert rows <= held
            partner = np.flatnonzero(pairs == pairs[text])
            assert set(partner.tolist()) <= held_texts
        assert ({0, 2} <= held_texts) or not ({0, 2} & held_texts)
        assert ({5, 7} <= held_texts) or not ({5, 7} & held_texts)


def test_selection_is_worst_condition_auroc() -> None:
    labels = np.array([0, 1, 0, 1], dtype=np.int64)
    scores = np.array(
        [
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.2],
            [1.0, 1.0, 1.5],
        ]
    )

    assert tr.worst_condition_auroc(scores, labels) == 0.5

    batch = np.stack([scores, scores[:, [0, 0, 0]]])
    got = tr.worst_condition_auroc(batch, labels)
    np.testing.assert_allclose(got, [0.5, 1.0])
    per_condition = auroc(scores.T, labels)
    np.testing.assert_allclose(per_condition, [1.0, 0.5, 0.75])


def test_ties_take_stronger_penalty_then_shallower_layer() -> None:
    crit = np.array([[0.8, 0.8, 0.7], [0.7, 0.8, 0.8]])
    np.testing.assert_array_equal(
        tr.pick_grid(crit, (100.0, 10.0, 1.0)), [0, 1]
    )
    np.testing.assert_array_equal(
        tr.pick_grid(crit[:, ::-1], (1.0, 10.0, 100.0)), [2, 1]
    )
    near = np.array([[0.8 - 5e-13, 0.8], [0.8 - 1e-11, 0.8]])
    np.testing.assert_array_equal(tr.pick_grid(near, (100.0, 10.0)), [0, 1])
    np.testing.assert_array_equal(
        tr.pick_grid(np.array([[0.6, 0.6, 0.6]]), tr.GAMMAS), [2]
    )

    assert tr.pick_layer(np.array([0.9, 0.9, 0.9]), [10.0, 100.0, 100.0]) == 1
    assert tr.pick_layer(np.array([0.9, 0.9 + 5e-13]), [10.0, 10.0]) == 0
    assert tr.pick_layer(np.array([0.8, 0.9]), [100.0, 0.1]) == 1


def test_aggregator_is_logistic_on_standardized_oof() -> None:
    rng = np.random.default_rng(1)
    n_layers, n_renderings = 3, 2
    train, labels, pairs = _labelled(rng, n_layers, 10, n_renderings, 4)
    select, sel_labels, _ = _labelled(rng, n_layers, 4, 3, 4)
    report, _, _ = _labelled(rng, n_layers, 3, 2, 4)
    texts = [f"t{i}" for i in range(len(labels))]

    fit = tr.fit_stacked(
        train,
        labels,
        pairs,
        texts,
        select,
        sel_labels,
        reports=[report],
        seed=3,
        fold_seed=4,
    )

    assert fit.oof_scores.shape == (len(labels) * n_renderings, n_layers)
    assert np.isfinite(fit.oof_scores).all()
    oof_s, sel_s, [rep_s] = mr.standardize_oof(
        fit.oof_scores,
        fit.layer_select_scores.reshape(-1, n_layers),
        [fit.layer_report_scores[0].reshape(-1, n_layers)],
    )
    _, [sel_grid, rep_grid] = mr.fit_batched_logistic(
        oof_s[None].astype(np.float32),
        np.repeat(labels, n_renderings),
        tr.ALPHAS,
        eval_x=[sel_s[None].astype(np.float32), rep_s[None].astype(np.float32)],
    )
    crit = tr.worst_condition_auroc(sel_grid[0].reshape(-1, 8, 3), sel_labels)
    best = int(tr.pick_grid(crit[None], tr.ALPHAS)[0])
    assert fit.aggregator_alpha == tr.ALPHAS[best]
    assert fit.criterion == crit[best]
    np.testing.assert_allclose(
        fit.select_scores, sel_grid[0, best].reshape(8, 3), rtol=1e-6
    )
    np.testing.assert_allclose(
        fit.report_scores[0], rep_grid[0, best].reshape(6, 2), rtol=1e-6
    )
    assert fit.layer_params.shape == (n_layers,)
    assert set(fit.layer_params.tolist()) <= set(tr.ALPHAS)


def test_seeds_follow_the_m5_offsets_and_chunk() -> None:
    rng = np.random.default_rng(2)
    n_layers, n_renderings = 9, 2
    train, labels, pairs = _labelled(rng, n_layers, 10, n_renderings, 3)
    select, sel_labels, _ = _labelled(rng, n_layers, 4, 2, 3)
    texts = [f"t{i}" for i in range(len(labels))]
    recorder = _Recorder(n_renderings)

    tr.fit_stacked(
        train,
        labels,
        pairs,
        texts,
        select,
        sel_labels,
        scorer=recorder,
        seed=100,
        fold_seed=5,
    )

    assert tr.LAYER_CHUNK == 7
    grid = [(seed, sl) for per, seed, sl in recorder.calls if not per]
    assert grid == [(100, slice(0, 7)), (100 + 7 * 31, slice(7, 9))]
    oof = sorted(seed for per, seed, _ in recorder.calls if per)
    want = sorted(
        100 + c * 31 + (f + 1) * 997 for c in (0, 7) for f in range(tr.N_FOLDS)
    )
    assert oof == want


def test_ref_clean_sees_clean_rows_only() -> None:
    rng = np.random.default_rng(3)
    train, labels, _ = _labelled(rng, 3, 10, 3, 4)
    select, sel_labels, _ = _labelled(rng, 3, 4, 3, 4)
    report, _, _ = _labelled(rng, 3, 3, 2, 4)

    fit = tr.fit_ref_clean(train, labels, select, sel_labels, reports=[report])

    moved_train = train.copy()
    moved_train[:, :, 1:] = rng.normal(size=moved_train[:, :, 1:].shape)
    moved_select = select.copy()
    moved_select[:, :, 1:] = rng.normal(size=moved_select[:, :, 1:].shape)
    moved = tr.fit_ref_clean(
        moved_train, labels, moved_select, sel_labels, reports=[report]
    )
    assert (moved.layer, moved.alpha) == (fit.layer, fit.alpha)
    assert fit.select_scores.shape == (8, 1)
    np.testing.assert_array_equal(moved.select_scores, fit.select_scores)
    np.testing.assert_array_equal(moved.report_scores[0], fit.report_scores[0])

    full = tr.fit_best_layer(
        train, labels, select, sel_labels, reports=[report]
    )
    full_moved = tr.fit_best_layer(
        moved_train, labels, moved_select, sel_labels, reports=[report]
    )
    assert not np.allclose(full.report_scores[0], full_moved.report_scores[0])


def test_shuffled_labels_use_shuffle_within_pairs() -> None:
    labels = np.tile(np.array([0, 1], dtype=np.int64), 20)
    pairs = np.repeat(np.arange(20, dtype=np.int64), 2)

    got = tr.shuffled_labels(labels, pairs, seed=9)

    want = shuffle_within_groups(labels, pair_matrix(pairs), seed=9)
    np.testing.assert_array_equal(got, want)
    assert not np.array_equal(got, labels)


def test_component_seed_uses_the_i2_keys() -> None:
    assert tr.component_seed("truth_negations", 512, 1, "R") == derive_seed(
        0, "i2", "truth_negations", 512, 1, "R"
    )
