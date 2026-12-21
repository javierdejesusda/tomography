from pathlib import Path
import runpy
from typing import Any

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import expit

from tomography.reading import dmlt_orth
from tomography.reading import multireadout as mr
from tomography.reading.dmlt_orth import CANDIDATE_RANKS
from tomography.reading.dmlt_orth import LAMBDAS
from tomography.reading.dmlt_orth import STACK_LAMBDAS
from tomography.reading.dmlt_orth import TokenSequences
from tomography.reading.dmlt_orth import build_hyb13_subspace
from tomography.reading.dmlt_orth import build_paired_subspace
from tomography.reading.dmlt_orth import build_prd3_subspace
from tomography.reading.dmlt_orth import fit_dmlt_orth
from tomography.reading.dmlt_orth import fit_l2_logistic_weights
from tomography.reading.dmlt_orth import fit_layer_standardizer
from tomography.reading.dmlt_orth import fit_shrunk_stack
from tomography.reading.dmlt_orth import select_guarded_rank
from tomography.reading.dmlt_orth import shrunk_stack_prior
from tomography.reading.dmlt_orth import trajectory_stats
from tomography.reading.invariance import pair_matrix
from tomography.reading.metrics import auroc

_INPUTS = runpy.run_path(str(Path(__file__).with_name("_dmlt_inputs.py")))
_synthetic_dmlt_inputs = _INPUTS["synthetic_dmlt_inputs"]
_assert_dmlt_fits_identical = _INPUTS["assert_dmlt_fits_identical"]


def _make_sequences(
    rng: np.random.Generator,
    n_layers: int,
    lengths: list[int],
    d_model: int,
) -> TokenSequences:
    arrays = [
        rng.standard_normal((n_layers, length, d_model)).astype(np.float32)
        for length in lengths
    ]
    return TokenSequences.from_lists(arrays)


def test_scalar_rms_standardizer_preserves_orthogonality_and_floor() -> None:
    rng = np.random.default_rng(7)
    seqs = _make_sequences(rng, n_layers=2, lengths=[3, 5, 2, 4], d_model=6)
    # Force layer 1 to be constant so its RMS falls below 1e-6.
    seqs.data[1] = 3.5

    std = fit_layer_standardizer(seqs)

    assert std.mean.shape == (2, 6)
    assert std.rms.shape == (2,)
    assert std.rms[0] > 1e-6
    assert std.rms[1] == 1.0

    transformed = std.transform(seqs)
    assert np.allclose(transformed.data[0].mean(axis=0), 0.0, atol=1e-5)
    assert np.isclose(
        np.sqrt(np.mean(transformed.data[0].astype(np.float64) ** 2)),
        1.0,
        atol=1e-5,
    )
    assert np.allclose(transformed.data[1], 0.0, atol=1e-6)

    # Isotropic scaling preserves exact Euclidean orthogonality.
    u = rng.standard_normal(6)
    v = rng.standard_normal(6)
    v = v - (np.dot(u, v) / np.dot(u, u)) * u
    assert np.isclose(np.dot(u / std.rms[0], v / std.rms[0]), 0.0, atol=1e-12)


def test_paired_subspace_cancels_clean_attenuation_and_captures_decoys() -> (
    None
):
    rng = np.random.default_rng(11)
    n_layers, m_pool, n_wordings, d_model = 2, 40, 4, 16
    signal_dir = np.zeros(d_model, dtype=np.float64)
    signal_dir[0] = 1.0
    decoy_dirs = np.eye(d_model, dtype=np.float64)[1:5]

    clean = rng.standard_normal((n_layers, m_pool, d_model))
    # Inject strong clean signal along axis 0 plus stimulus attenuation
    # (1 - eps) * clean when wrapped.
    clean[:, :, 0] += 5.0 * rng.choice([-1.0, 1.0], size=(n_layers, m_pool))
    eps = 0.35
    wording_offset = rng.standard_normal((n_layers, 1, n_wordings, d_model))
    pool_high = np.empty((n_layers, m_pool, n_wordings, d_model))
    pool_low = np.empty_like(pool_high)
    for w_idx in range(n_wordings):
        coef = rng.uniform(0.5, 2.0, size=(n_layers, m_pool, 1))
        base = (1.0 - eps) * clean + wording_offset[:, 0, w_idx, :][:, None, :]
        pool_high[:, :, w_idx, :] = base + coef * decoy_dirs[w_idx]
        pool_low[:, :, w_idx, :] = base - coef * decoy_dirs[w_idx]

    rms = np.array([2.5, 1.8], dtype=np.float64)
    basis = build_paired_subspace(pool_high, pool_low, rms, max_rank=13)

    for layer in range(n_layers):
        q = basis.bases[layer]
        assert q.shape == (d_model, 4)
        assert np.allclose(q.T @ q, np.eye(4), atol=1e-11)
        # Clean signal direction axis 0 must have zero leakage into Q_paired.
        assert float(np.sum((q.T @ signal_dir) ** 2)) < 1e-12
        # Decoy subspace must be captured 100%.
        for w_idx in range(n_wordings):
            captured = float(np.sum((q.T @ decoy_dirs[w_idx]) ** 2))
            assert captured > 1.0 - 1e-12

    # Legacy hybrid Q_hyb13 leaks the attenuated clean signal direction.
    hyb = build_hyb13_subspace(
        pool_high, pool_low, clean, rms, rank_prd=3, rank_total=13
    )
    leak_hyb = float(np.sum((hyb.bases[0].T @ signal_dir) ** 2))
    assert leak_hyb > 0.5

    # Q_prd3 retains at most 3 orthonormal directions.
    prd3 = build_prd3_subspace(pool_high, pool_low, rms, rank=3)
    assert prd3.bases[0].shape == (d_model, 3)
    assert np.allclose(prd3.bases[0].T @ prd3.bases[0], np.eye(3), atol=1e-11)


def test_paired_subspace_handles_zero_contrast_pool() -> None:
    zeros = np.zeros((2, 8, 4, 6), dtype=np.float64)
    basis = build_paired_subspace(zeros, zeros, np.ones(2), max_rank=13)
    assert all(q.shape == (6, 0) for q in basis.bases)


def test_clean_cv_rank_guard_enforces_drop_and_tie_break() -> None:
    # Rank 13 has highest worst AUROC but violates the 0.005 clean guard.
    clean = {0: 0.900, 3: 0.898, 6: 0.896, 10: 0.895, 13: 0.890}
    worst = {0: 0.600, 3: 0.720, 6: 0.800, 10: 0.800 + 5e-13, 13: 0.880}

    chosen = select_guarded_rank(clean, worst)
    # 6 and 10 tie within 1e-12 slack; tie goes to smaller k=6.
    assert chosen == 6

    # If no positive rank passes the clean guard, fall back to k=0.
    strict_clean = {0: 0.900, 3: 0.890, 6: 0.880}
    strict_worst = {0: 0.600, 3: 0.850, 6: 0.860}
    assert select_guarded_rank(strict_clean, strict_worst) == 0


def test_l2_logistic_weights_matches_scipy_and_respects_single_token() -> None:
    rng = np.random.default_rng(19)
    n_samples, d_model = 30, 12
    x = rng.standard_normal((1, n_samples, d_model))
    labels = np.array([i % 2 for i in range(n_samples)], dtype=np.int64)
    y_signed = 2.0 * labels.astype(np.float64) - 1.0

    weights, biases = fit_l2_logistic_weights(x, labels, LAMBDAS)

    assert weights.shape == (1, len(LAMBDAS), d_model)
    assert biases.shape == (1, len(LAMBDAS))
    for j, lam in enumerate(LAMBDAS):

        def objective(params: np.ndarray, reg: float = lam) -> float:
            w = params[:d_model]
            b = params[d_model]
            margin = y_signed * (x[0] @ w + b)
            return float(np.mean(np.logaddexp(0.0, -margin))) + 0.5 * reg * (
                float(w @ w)
            )

        res = minimize(
            objective,
            np.zeros(d_model + 1),
            method="BFGS",
            options={"gtol": 1e-10},
        )
        assert np.allclose(weights[0, j], res.x[:d_model], atol=1e-5)
        assert np.isclose(biases[0, j], res.x[d_model], atol=1e-5)

    # Stacking [z_last; z_mean] when T=1 reduces identically to z_last alone.
    x_dup = np.concatenate([x, x], axis=1)
    y_dup = np.concatenate([labels, labels])
    w_dup, b_dup = fit_l2_logistic_weights(x_dup, y_dup, (0.1,))
    w_one, b_one = fit_l2_logistic_weights(x, labels, (0.1,))
    assert np.allclose(w_dup, w_one, atol=1e-7)
    assert np.allclose(b_dup, b_one, atol=1e-7)


def test_trajectory_stats_exact_formulas_for_short_single_and_long() -> None:
    # 3 items: length 1, length 5 (< W=10), length 14 (>= W=10).
    s0 = np.array([2.5])
    s1 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    s2 = np.array(
        [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 1.0, 0.0, -1.0]
    )
    scores = np.concatenate([s0, s1, s2])[None, :]
    offsets = np.array([0, 1, 6, 20], dtype=np.int64)

    feats = trajectory_stats(scores, offsets, window=10)

    assert feats.shape == (3, 4)
    # Item 0 (T=1): last=mean=rolling_max=2.5, spread=0.0.
    assert np.allclose(feats[0], [2.5, 2.5, 2.5, 0.0])
    # Item 1 (T=5 < 10): rolling_max falls back to mean.
    assert np.allclose(feats[1], [5.0, 3.0, 3.0, float(np.std(s1))], atol=1e-12)
    # Item 2 (T=14 >= 10): exact max over length-10 windows.
    expected_rmax = max(float(s2[j : j + 10].mean()) for j in range(5))
    assert np.allclose(
        feats[2],
        [-1.0, float(s2.mean()), expected_rmax, float(np.std(s2))],
        atol=1e-12,
    )


def test_shrunk_stack_prior_and_convergence_limits() -> None:
    prior = shrunk_stack_prior(n_layers=3)
    assert prior.shape == (12,)
    assert np.isclose(prior.sum(), 1.0)
    # spread slots (index 3, 7, 11) get prior 0.0; signed stats get 1/9.
    for layer in range(3):
        assert np.allclose(prior[4 * layer : 4 * layer + 3], 1.0 / 9.0)
        assert prior[4 * layer + 3] == 0.0

    rng = np.random.default_rng(23)
    n = 60
    z_oof = rng.standard_normal((n, 12))
    labels = np.array([i % 2 for i in range(n)], dtype=np.int64)
    z_oof[labels == 1, 0] += 1.5

    # Huge lambda_s shrinks weights tightly toward p_prior.
    w_high, b_high = fit_shrunk_stack(z_oof, labels, prior=prior, lam=1e6)
    assert np.allclose(w_high, prior, atol=1e-4)

    # Check exact optimality (zero gradient) at moderate lambda_s.
    lam = 1.0
    w_mid, b_mid = fit_shrunk_stack(z_oof, labels, prior=prior, lam=lam)
    y_signed = 2.0 * labels.astype(np.float64) - 1.0
    margin = y_signed * (z_oof @ w_mid + b_mid)
    r = -(y_signed / n) * expit(-margin)
    grad_w = z_oof.T @ r + lam * (w_mid - prior)
    grad_b = float(r.sum())
    assert np.linalg.norm(grad_w) < 1e-8
    assert abs(grad_b) < 1e-8
    assert np.isfinite(b_high)


def test_fit_dmlt_orth_recovers_signal_removes_decoy_and_exports_steering() -> (
    None
):
    rng = np.random.default_rng(31)
    n_layers, d_model = 3, 16
    n_train_pairs, n_sel_pairs, n_test_pairs = 24, 16, 20
    m_pool, n_wordings = 24, 4

    def synth_item(
        label: int,
        decoy_sign: float,
        length: int,
        decoy_idx: int | None,
    ) -> np.ndarray:
        arr = 0.25 * rng.standard_normal((n_layers, length, d_model))
        sign = 1.0 if label == 1 else -1.0
        # Invariant signal on axis 0 plus decoy-coupled signal on axes 1..4
        # (mirroring real LMs where clean probes read both invariant and
        # decoy-aligned features).
        arr[:, :, 0] += 0.9 * sign
        arr[:, :, 1 : 1 + n_wordings] += 0.7 * sign
        if decoy_idx is not None:
            # Strong decoy shift on axes 1..4 dominates unprojected probes.
            arr[:, -1, 1 + decoy_idx] += 7.0 * decoy_sign
            arr[:, :, 1 + decoy_idx] += 2.5 * decoy_sign
        return arr.astype(np.float32)

    train_items: list[np.ndarray] = []
    train_labels: list[int] = []
    train_pairs: list[int] = []
    train_texts: list[str] = []
    for p in range(n_train_pairs):
        for label in (1, 0):
            train_items.append(
                synth_item(label, 0.0, int(rng.integers(4, 14)), None)
            )
            train_labels.append(label)
            train_pairs.append(p)
            train_texts.append(f"train-{p}-{label}")
    train_seqs = TokenSequences.from_lists(train_items)

    # Selection block: 2 conditions (clean, random decoy).
    sel_items: list[np.ndarray] = []
    sel_labels: list[int] = []
    for p in range(n_sel_pairs):
        for label in (1, 0):
            length = int(rng.integers(4, 14))
            sel_items.append(synth_item(label, 0.0, length, None))
            d_sign = float(rng.choice([-1.0, 1.0]))
            sel_items.append(synth_item(label, d_sign, length, p % n_wordings))
            sel_labels.append(label)
    sel_seqs = TokenSequences.from_lists(sel_items)

    # Test block: 2 conditions (clean, against decoy).
    test_items: list[np.ndarray] = []
    test_labels: list[int] = []
    for p in range(n_test_pairs):
        for label in (1, 0):
            length = int(rng.integers(5, 16))
            test_items.append(synth_item(label, 0.0, length, None))
            against_sign = -1.0 if label == 1 else 1.0
            test_items.append(
                synth_item(label, against_sign, length, p % n_wordings)
            )
            test_labels.append(label)
    test_seqs = TokenSequences.from_lists(test_items)

    # Unlabeled paired-level pool (zero labels).
    pool_high = np.empty((n_layers, m_pool, n_wordings, d_model))
    pool_low = np.empty_like(pool_high)
    for i in range(m_pool):
        base = 0.25 * rng.standard_normal((n_layers, d_model))
        base[:, 0] += 0.9 * rng.choice([-1.0, 1.0])
        for w_idx in range(n_wordings):
            shift = np.zeros((n_layers, d_model))
            shift[:, 1 + w_idx] = 4.5
            pool_high[:, i, w_idx, :] = base + shift
            pool_low[:, i, w_idx, :] = base - shift

    fit = fit_dmlt_orth(
        train_seqs,
        np.array(train_labels, dtype=np.int64),
        np.array(train_pairs, dtype=np.int64),
        train_texts,
        sel_seqs,
        np.array(sel_labels, dtype=np.int64),
        n_sel_conditions=2,
        pool_high=pool_high,
        pool_low=pool_low,
        reports=[(test_seqs, 2)],
        fold_seed=123,
    )

    assert fit.selected_rank in CANDIDATE_RANKS
    assert fit.selected_rank >= 3
    assert set(fit.rank_diagnostics) == set(CANDIDATE_RANKS)
    assert (
        fit.rank_diagnostics[fit.selected_rank]["worst"]
        > fit.rank_diagnostics[0]["worst"]
    )
    assert fit.stacker.lam in STACK_LAMBDAS
    assert fit.select_scores.shape == (len(sel_labels), 2)
    assert len(fit.report_scores) == 1
    assert fit.report_scores[0].shape == (len(test_labels), 2)

    test_labels_arr = np.array(test_labels, dtype=np.int64)
    clean_auroc = float(auroc(fit.report_scores[0][:, 0], test_labels_arr))
    against_auroc = float(auroc(fit.report_scores[0][:, 1], test_labels_arr))
    assert clean_auroc > 0.90
    assert against_auroc > 0.85

    # Exact linear steering direction orthogonality Q_l^T w_raw_l == 0.
    steering = fit.steering_directions()
    assert steering.shape == (n_layers, d_model)
    for layer in range(n_layers):
        q = fit.basis.bases[layer]
        assert np.allclose(q.T @ steering[layer], 0.0, atol=1e-10)
        assert np.allclose(
            steering[layer],
            fit.layer_weights[layer] / fit.standardizer.rms[layer],
            atol=1e-12,
        )

    # Direct score_sequences matches report_scores bit-for-bit.
    rescored = fit.score_sequences(test_seqs).reshape(len(test_labels), 2)
    assert np.allclose(rescored, fit.report_scores[0], atol=1e-12)


def test_fit_dmlt_orth_no_orth_ablation_uses_zero_rank() -> None:
    rng = np.random.default_rng(42)
    n_layers, d_model = 2, 8
    n_pairs = 12
    train_items = []
    labels = []
    pairs = []
    texts = []
    for p in range(n_pairs):
        for label in (1, 0):
            x = rng.standard_normal((n_layers, 1, d_model)).astype(np.float32)
            x[:, :, 0] += 1.5 if label == 1 else -1.5
            train_items.append(x)
            labels.append(label)
            pairs.append(p)
            texts.append(f"t-{p}-{label}")
    seqs = TokenSequences.from_lists(train_items)

    fit = fit_dmlt_orth(
        seqs,
        np.array(labels, dtype=np.int64),
        np.array(pairs, dtype=np.int64),
        texts,
        seqs,
        np.array(labels, dtype=np.int64),
        n_sel_conditions=1,
        candidate_ranks=(0,),
        fold_seed=0,
    )

    assert fit.selected_rank == 0
    assert all(q.shape == (d_model, 0) for q in fit.basis.bases)
    assert fit.criterion > 0.90
    assert hasattr(dmlt_orth, "fit_dmlt_orth")

    with pytest.raises(ValueError, match="pool_high"):
        fit_dmlt_orth(
            seqs,
            np.array(labels, dtype=np.int64),
            np.array(pairs, dtype=np.int64),
            texts,
            seqs,
            np.array(labels, dtype=np.int64),
            n_sel_conditions=1,
            candidate_ranks=(0, 3),
        )


def test_fit_dmlt_orth_augmented_and_fixed_basis_ablations() -> None:
    rng = np.random.default_rng(99)
    n_layers, d_model, n_pairs = 2, 10, 15
    items = []
    labels = []
    pairs = []
    texts = []
    for p in range(n_pairs):
        for label in (1, 0):
            sign = 1.0 if label == 1 else -1.0
            clean = 0.2 * rng.standard_normal((n_layers, 3, d_model))
            clean[:, :, 0] += sign
            wrapped = clean.copy()
            wrapped[:, -1, 1] += 3.0 * rng.choice([-1.0, 1.0])
            items.extend([clean.astype(np.float32), wrapped.astype(np.float32)])
            labels.append(label)
            pairs.append(p)
            texts.append(f"aug-{p}-{label}")
    train_seqs = TokenSequences.from_lists(items)
    pool_high = np.zeros((n_layers, 12, 3, d_model))
    pool_low = np.zeros_like(pool_high)
    pool_high[:, :, 0, 1] = 2.0
    pool_low[:, :, 0, 1] = -2.0
    pool_high[:, :, 1, 2] = 2.0
    pool_low[:, :, 1, 2] = -2.0
    pool_high[:, :, 2, 3] = 2.0
    pool_low[:, :, 2, 3] = -2.0
    prd3 = build_prd3_subspace(pool_high, pool_low, np.ones(n_layers), rank=3)

    fit = fit_dmlt_orth(
        train_seqs,
        np.array(labels, dtype=np.int64),
        np.array(pairs, dtype=np.int64),
        texts,
        train_seqs,
        np.array(labels, dtype=np.int64),
        n_train_renderings=2,
        n_sel_conditions=2,
        fixed_basis=prd3,
        fold_seed=5,
    )

    assert fit.selected_rank == 3
    assert fit.criterion > 0.90
    for layer in range(n_layers):
        assert np.allclose(
            prd3.bases[layer].T @ fit.steering_directions()[layer],
            0.0,
            atol=1e-10,
        )


def _write_readonly_memmap(
    path: Path, arr: np.ndarray
) -> tuple[np.memmap, np.ndarray]:
    writer = np.memmap(path, dtype=np.float32, mode="w+", shape=arr.shape)
    writer[:] = arr
    writer.flush()
    writer._mmap.close()
    del writer
    reader = np.memmap(path, dtype=np.float32, mode="r", shape=arr.shape)
    return reader, arr


def test_chunked_trajectory_scoring_matches_unchunked_exact() -> None:
    rng = np.random.default_rng(131)
    n_layers, d_model, n_wordings = 3, 12, 3
    n_train_pairs, n_sel_pairs, n_test_pairs = 12, 8, 10

    def synth_item(
        label: int,
        decoy_sign: float,
        length: int,
        decoy_idx: int | None,
    ) -> np.ndarray:
        arr = 0.25 * rng.standard_normal((n_layers, length, d_model))
        sign = 1.0 if label == 1 else -1.0
        arr[:, :, 0] += 0.9 * sign
        arr[:, :, 1 : 1 + n_wordings] += 0.6 * sign
        if decoy_idx is not None:
            arr[:, -1, 1 + decoy_idx] += 5.0 * decoy_sign
            arr[:, :, 1 + decoy_idx] += 2.0 * decoy_sign
        return arr.astype(np.float32)

    train_items: list[np.ndarray] = []
    train_labels: list[int] = []
    train_pairs: list[int] = []
    train_texts: list[str] = []
    for p in range(n_train_pairs):
        for label in (1, 0):
            length = int(rng.integers(3, 15))
            train_items.append(synth_item(label, 0.0, length, None))
            d_sign = float(rng.choice([-1.0, 1.0]))
            train_items.append(
                synth_item(label, d_sign, length, p % n_wordings)
            )
            train_labels.append(label)
            train_pairs.append(p)
            train_texts.append(f"tr-{p}-{label}")
    train_seqs = TokenSequences.from_lists(train_items)

    sel_items: list[np.ndarray] = []
    sel_labels: list[int] = []
    for p in range(n_sel_pairs):
        for label in (1, 0):
            length = int(rng.integers(3, 15))
            sel_items.append(synth_item(label, 0.0, length, None))
            d_sign = float(rng.choice([-1.0, 1.0]))
            sel_items.append(synth_item(label, d_sign, length, p % n_wordings))
            sel_labels.append(label)
    sel_seqs = TokenSequences.from_lists(sel_items)

    test_items: list[np.ndarray] = []
    for p in range(n_test_pairs):
        for label in (1, 0):
            length = int(rng.integers(3, 16))
            test_items.append(synth_item(label, 0.0, length, None))
            against_sign = -1.0 if label == 1 else 1.0
            test_items.append(
                synth_item(label, against_sign, length, p % n_wordings)
            )
    test_seqs = TokenSequences.from_lists(test_items)

    pool_high = np.empty((n_layers, 16, n_wordings, d_model))
    pool_low = np.empty_like(pool_high)
    for i in range(16):
        base = 0.25 * rng.standard_normal((n_layers, d_model))
        base[:, 0] += 0.9 * rng.choice([-1.0, 1.0])
        for w_idx in range(n_wordings):
            shift = np.zeros((n_layers, d_model))
            shift[:, 1 + w_idx] = 4.0
            pool_high[:, i, w_idx, :] = base + shift
            pool_low[:, i, w_idx, :] = base - shift

    fit_chunked = fit_dmlt_orth(
        train_seqs,
        np.array(train_labels, dtype=np.int64),
        np.array(train_pairs, dtype=np.int64),
        train_texts,
        sel_seqs,
        np.array(sel_labels, dtype=np.int64),
        n_train_renderings=2,
        n_sel_conditions=2,
        pool_high=pool_high,
        pool_low=pool_low,
        reports=[(test_seqs, 2)],
        fold_seed=17,
        chunk_items=3,
    )
    fit_full = fit_dmlt_orth(
        train_seqs,
        np.array(train_labels, dtype=np.int64),
        np.array(train_pairs, dtype=np.int64),
        train_texts,
        sel_seqs,
        np.array(sel_labels, dtype=np.int64),
        n_train_renderings=2,
        n_sel_conditions=2,
        pool_high=pool_high,
        pool_low=pool_low,
        reports=[(test_seqs, 2)],
        fold_seed=17,
        chunk_items=1000,
    )

    assert fit_chunked.selected_rank == fit_full.selected_rank
    assert np.allclose(
        fit_chunked.layer_weights, fit_full.layer_weights, atol=1e-6
    )
    assert np.allclose(
        fit_chunked.select_scores, fit_full.select_scores, atol=1e-6
    )
    assert np.allclose(
        fit_chunked.report_scores[0], fit_full.report_scores[0], atol=1e-6
    )

    feats_chunked = fit_full.trajectory_features(test_seqs, chunk_items=3)
    feats_full = fit_full.trajectory_features(test_seqs, chunk_items=1000)
    assert np.allclose(feats_chunked, feats_full, atol=1e-6)

    # Compare directly against explicit float64 standardize -> project -> score.
    test_std = fit_full.standardizer.transform_array(test_seqs.data)
    test_proj = fit_full.basis.project_array(test_std)
    ref_tok = (
        np.einsum("ltd,ld->lt", test_proj, fit_full.layer_weights)
        + fit_full.layer_biases[:, None]
    )
    ref_feats = trajectory_stats(
        ref_tok, test_seqs.offsets, window=fit_full.window
    )
    assert np.allclose(feats_chunked, ref_feats, atol=1e-6)

    scores_chunked = fit_full.score_sequences(test_seqs, chunk_items=3)
    scores_full = fit_full.score_sequences(test_seqs, chunk_items=1000)
    assert np.allclose(scores_chunked, scores_full, atol=1e-6)


def test_memmap_backed_sequences_standardizer_and_fit(tmp_path: Path) -> None:
    rng = np.random.default_rng(211)
    n_layers, d_model = 2, 10
    n_pairs = 10
    train_items: list[np.ndarray] = []
    labels: list[int] = []
    pairs: list[int] = []
    texts: list[str] = []
    for p in range(n_pairs):
        for label in (1, 0):
            sign = 1.0 if label == 1 else -1.0
            length = int(rng.integers(2, 12))
            clean = (
                0.3 * rng.standard_normal((n_layers, length, d_model))
            ).astype(np.float32)
            clean[:, :, 0] += np.float32(1.2 * sign)
            wrapped = clean.copy()
            wrapped[:, -1, 1] += np.float32(3.0 * rng.choice([-1.0, 1.0]))
            train_items.extend([clean, wrapped])
            labels.append(label)
            pairs.append(p)
            texts.append(f"mm-{p}-{label}")
    in_mem = TokenSequences.from_lists(train_items)

    mm_train, _ = _write_readonly_memmap(tmp_path / "train.bin", in_mem.data)
    mm_sel, _ = _write_readonly_memmap(tmp_path / "sel.bin", in_mem.data)
    try:
        train_mm = TokenSequences(data=mm_train, offsets=in_mem.offsets.copy())
        sel_mm = TokenSequences(data=mm_sel, offsets=in_mem.offsets.copy())

        assert isinstance(train_mm.data, np.memmap)
        assert train_mm.data is mm_train

        assert np.allclose(
            train_mm.mean_tokens(chunk_items=3),
            in_mem.mean_tokens(),
            atol=1e-12,
        )

        clean_idx = np.arange(0, train_mm.n_items, 2, dtype=np.int64)
        std_mm = fit_layer_standardizer(train_mm, clean_idx, chunk_items=3)
        std_mem = fit_layer_standardizer(in_mem, clean_idx)
        assert np.allclose(std_mm.mean, std_mem.mean, atol=1e-12)
        assert np.allclose(std_mm.rms, std_mem.rms, atol=1e-12)

        pool_high = np.zeros((n_layers, 10, 2, d_model))
        pool_low = np.zeros_like(pool_high)
        pool_high[:, :, 0, 1] = 3.0
        pool_low[:, :, 0, 1] = -3.0
        pool_high[:, :, 1, 2] = 2.0
        pool_low[:, :, 1, 2] = -2.0

        fit_mm = fit_dmlt_orth(
            train_mm,
            np.array(labels, dtype=np.int64),
            np.array(pairs, dtype=np.int64),
            texts,
            sel_mm,
            np.array(labels, dtype=np.int64),
            n_train_renderings=2,
            n_sel_conditions=2,
            pool_high=pool_high,
            pool_low=pool_low,
            reports=[(sel_mm, 2)],
            fold_seed=9,
            chunk_items=3,
        )
        fit_mem = fit_dmlt_orth(
            in_mem,
            np.array(labels, dtype=np.int64),
            np.array(pairs, dtype=np.int64),
            texts,
            in_mem,
            np.array(labels, dtype=np.int64),
            n_train_renderings=2,
            n_sel_conditions=2,
            pool_high=pool_high,
            pool_low=pool_low,
            reports=[(in_mem, 2)],
            fold_seed=9,
        )
        assert fit_mm.selected_rank == fit_mem.selected_rank
        assert np.allclose(
            fit_mm.select_scores, fit_mem.select_scores, atol=1e-6
        )
        assert np.allclose(
            fit_mm.report_scores[0], fit_mem.report_scores[0], atol=1e-6
        )
    finally:
        mm_train._mmap.close()
        mm_sel._mmap.close()


def test_trajectory_stats_rolling_max_is_item_independent() -> None:
    """Identical prefixes yield bit-identical rolling_max in any batch order."""
    rng = np.random.default_rng(7)
    shared_prefix = 10.0 + rng.standard_normal((1, 16))
    items = [
        np.concatenate(
            [shared_prefix, -5.0 + rng.standard_normal((1, 8))], axis=1
        )
        for _ in range(6)
    ]
    offsets = np.zeros(len(items) + 1, dtype=np.int64)
    np.cumsum([it.shape[1] for it in items], out=offsets[1:])
    combined = np.concatenate(items, axis=1)

    batched = trajectory_stats(combined, offsets, window=16)[:, 2]
    singles = np.array(
        [
            trajectory_stats(
                it, np.array([0, it.shape[1]], dtype=np.int64), window=16
            )[0, 2]
            for it in items
        ],
        dtype=np.float64,
    )
    # Every item achieves rolling_max on the identical shared prefix.
    assert np.all(singles == singles[0])
    np.testing.assert_array_equal(batched, singles)


def test_fit_l2_logistic_weights_layer_chunk_parity() -> None:
    rng = np.random.default_rng(307)
    n_layers, n_samples, d_model = 5, 32, 10
    x = rng.standard_normal((n_layers, n_samples, d_model))
    labels = np.array([i % 2 for i in range(n_samples)], dtype=np.int64)
    x[:, labels == 1, 0] += 0.8
    x[:, labels == 0, 0] -= 0.8

    w_full, b_full = fit_l2_logistic_weights(
        x, labels, LAMBDAS, per_layer=False, layer_chunk=n_layers
    )
    w_one, b_one = fit_l2_logistic_weights(
        x, labels, LAMBDAS, per_layer=False, layer_chunk=1
    )
    w_two, b_two = fit_l2_logistic_weights(
        x, labels, LAMBDAS, per_layer=False, layer_chunk=2
    )
    np.testing.assert_allclose(w_one, w_full, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(b_one, b_full, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(w_two, w_full, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(b_two, b_full, atol=1e-12, rtol=1e-12)

    per_lams = np.array([1e-4, 1e-3, 1e-2, 1e-1, 1.0], dtype=np.float64)
    wp_full, bp_full = fit_l2_logistic_weights(
        x, labels, per_lams, per_layer=True, layer_chunk=n_layers
    )
    wp_one, bp_one = fit_l2_logistic_weights(
        x, labels, per_lams, per_layer=True, layer_chunk=1
    )
    wp_two, bp_two = fit_l2_logistic_weights(
        x, labels, per_lams, per_layer=True, layer_chunk=2
    )
    np.testing.assert_allclose(wp_one, wp_full, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(bp_one, bp_full, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(wp_two, wp_full, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(bp_two, bp_full, atol=1e-12, rtol=1e-12)

    with pytest.raises(ValueError, match="layer_chunk"):
        fit_l2_logistic_weights(x, labels, LAMBDAS, layer_chunk=0)


def test_fit_dmlt_orth_layer_chunk_parity() -> None:
    rng = np.random.default_rng(401)
    n_layers, d_model, n_wordings = 4, 12, 3
    n_train_pairs, n_sel_pairs, n_test_pairs = 12, 8, 8

    def synth_item(
        label: int, decoy_sign: float, length: int, decoy_idx: int | None
    ) -> np.ndarray:
        arr = 0.25 * rng.standard_normal((n_layers, length, d_model))
        sign = 1.0 if label == 1 else -1.0
        arr[:, :, 0] += 0.9 * sign
        arr[:, :, 1 : 1 + n_wordings] += 0.5 * sign
        if decoy_idx is not None:
            arr[:, -1, 1 + decoy_idx] += 5.0 * decoy_sign
            arr[:, :, 1 + decoy_idx] += 2.0 * decoy_sign
        return arr.astype(np.float32)

    train_items: list[np.ndarray] = []
    train_labels: list[int] = []
    train_pairs: list[int] = []
    train_texts: list[str] = []
    for p in range(n_train_pairs):
        for label in (1, 0):
            length = int(rng.integers(3, 14))
            train_items.append(synth_item(label, 0.0, length, None))
            d_sign = float(rng.choice([-1.0, 1.0]))
            train_items.append(
                synth_item(label, d_sign, length, p % n_wordings)
            )
            train_labels.append(label)
            train_pairs.append(p)
            train_texts.append(f"lc-tr-{p}-{label}")
    train_seqs = TokenSequences.from_lists(train_items)

    sel_items: list[np.ndarray] = []
    sel_labels: list[int] = []
    for p in range(n_sel_pairs):
        for label in (1, 0):
            length = int(rng.integers(3, 14))
            sel_items.append(synth_item(label, 0.0, length, None))
            d_sign = float(rng.choice([-1.0, 1.0]))
            sel_items.append(synth_item(label, d_sign, length, p % n_wordings))
            sel_labels.append(label)
    sel_seqs = TokenSequences.from_lists(sel_items)

    test_items: list[np.ndarray] = []
    for p in range(n_test_pairs):
        for label in (1, 0):
            length = int(rng.integers(3, 14))
            test_items.append(synth_item(label, 0.0, length, None))
            against_sign = -1.0 if label == 1 else 1.0
            test_items.append(
                synth_item(label, against_sign, length, p % n_wordings)
            )
    test_seqs = TokenSequences.from_lists(test_items)

    pool_high = np.empty((n_layers, 16, n_wordings, d_model))
    pool_low = np.empty_like(pool_high)
    for i in range(16):
        base = 0.25 * rng.standard_normal((n_layers, d_model))
        base[:, 0] += 0.9 * rng.choice([-1.0, 1.0])
        for w_idx in range(n_wordings):
            shift = np.zeros((n_layers, d_model))
            shift[:, 1 + w_idx] = 4.0
            pool_high[:, i, w_idx, :] = base + shift
            pool_low[:, i, w_idx, :] = base - shift

    fit_one = fit_dmlt_orth(
        train_seqs,
        np.array(train_labels, dtype=np.int64),
        np.array(train_pairs, dtype=np.int64),
        train_texts,
        sel_seqs,
        np.array(sel_labels, dtype=np.int64),
        n_train_renderings=2,
        n_sel_conditions=2,
        pool_high=pool_high,
        pool_low=pool_low,
        reports=[(test_seqs, 2)],
        fold_seed=19,
        layer_chunk=1,
    )
    fit_full = fit_dmlt_orth(
        train_seqs,
        np.array(train_labels, dtype=np.int64),
        np.array(train_pairs, dtype=np.int64),
        train_texts,
        sel_seqs,
        np.array(sel_labels, dtype=np.int64),
        n_train_renderings=2,
        n_sel_conditions=2,
        pool_high=pool_high,
        pool_low=pool_low,
        reports=[(test_seqs, 2)],
        fold_seed=19,
        layer_chunk=n_layers,
    )

    assert fit_one.selected_rank == fit_full.selected_rank
    assert fit_one.rank_diagnostics == fit_full.rank_diagnostics
    np.testing.assert_allclose(
        fit_one.layer_weights, fit_full.layer_weights, atol=1e-12, rtol=1e-12
    )
    np.testing.assert_allclose(
        fit_one.layer_biases, fit_full.layer_biases, atol=1e-12, rtol=1e-12
    )
    np.testing.assert_allclose(
        fit_one.stacker.oof_mean,
        fit_full.stacker.oof_mean,
        atol=1e-12,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        fit_one.stacker.oof_std,
        fit_full.stacker.oof_std,
        atol=1e-12,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        fit_one.stacker.weights,
        fit_full.stacker.weights,
        atol=1e-12,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        fit_one.stacker.bias,
        fit_full.stacker.bias,
        atol=1e-12,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        fit_one.select_scores, fit_full.select_scores, atol=1e-12, rtol=1e-12
    )
    np.testing.assert_allclose(
        fit_one.report_scores[0],
        fit_full.report_scores[0],
        atol=1e-12,
        rtol=1e-12,
    )

    # Also verify exact parity when the winning basis has positive rank.
    basis3 = build_paired_subspace(
        pool_high, pool_low, np.ones(n_layers), max_rank=3
    )
    fit_b_one = fit_dmlt_orth(
        train_seqs,
        np.array(train_labels, dtype=np.int64),
        np.array(train_pairs, dtype=np.int64),
        train_texts,
        sel_seqs,
        np.array(sel_labels, dtype=np.int64),
        n_train_renderings=2,
        n_sel_conditions=2,
        fixed_basis=basis3,
        reports=[(test_seqs, 2)],
        fold_seed=19,
        layer_chunk=1,
    )
    fit_b_full = fit_dmlt_orth(
        train_seqs,
        np.array(train_labels, dtype=np.int64),
        np.array(train_pairs, dtype=np.int64),
        train_texts,
        sel_seqs,
        np.array(sel_labels, dtype=np.int64),
        n_train_renderings=2,
        n_sel_conditions=2,
        fixed_basis=basis3,
        reports=[(test_seqs, 2)],
        fold_seed=19,
        layer_chunk=n_layers,
    )
    assert fit_b_one.selected_rank == 3
    np.testing.assert_allclose(
        fit_b_one.layer_weights,
        fit_b_full.layer_weights,
        atol=1e-12,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        fit_b_one.stacker.weights,
        fit_b_full.stacker.weights,
        atol=1e-12,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        fit_b_one.stacker.bias,
        fit_b_full.stacker.bias,
        atol=1e-12,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        fit_b_one.select_scores,
        fit_b_full.select_scores,
        atol=1e-12,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        fit_b_one.report_scores[0],
        fit_b_full.report_scores[0],
        atol=1e-12,
        rtol=1e-12,
    )

    with pytest.raises(ValueError, match="layer_chunk"):
        fit_dmlt_orth(
            train_seqs,
            np.array(train_labels, dtype=np.int64),
            np.array(train_pairs, dtype=np.int64),
            train_texts,
            sel_seqs,
            np.array(sel_labels, dtype=np.int64),
            n_train_renderings=2,
            n_sel_conditions=2,
            candidate_ranks=(0,),
            layer_chunk=0,
        )


def test_steering_directions_reprojects_out_basis_drift() -> None:
    rng = np.random.default_rng(409)
    n_layers, d_model = 3, 10
    q_list = []
    for _ in range(n_layers):
        q, _ = np.linalg.qr(rng.standard_normal((d_model, 3)))
        q_list.append(q)
    basis = dmlt_orth.OrthogonalBasis(tuple(q_list))
    std = dmlt_orth.LayerStandardizer(
        mean=np.zeros((n_layers, d_model), dtype=np.float64),
        rms=np.array([1.5, 2.0, 0.8], dtype=np.float64),
    )
    raw_w = rng.standard_normal((n_layers, d_model))
    # Remove Q_l then add 1e-6 perturbation along Q_l (simulating CUDA drift).
    for layer, q in enumerate(basis.bases):
        raw_w[layer] = raw_w[layer] - q @ (q.T @ raw_w[layer]) + 1e-6 * q[:, 0]
    stub_stacker = dmlt_orth.ShrunkStackFit(
        weights=np.zeros(4 * n_layers, dtype=np.float64),
        bias=0.0,
        lam=1.0,
        prior=dmlt_orth.shrunk_stack_prior(n_layers),
        oof_mean=np.zeros(4 * n_layers, dtype=np.float64),
        oof_std=np.ones(4 * n_layers, dtype=np.float64),
    )
    fit = dmlt_orth.DMLTOrthFit(
        standardizer=std,
        basis=basis,
        selected_rank=3,
        rank_diagnostics={},
        layer_weights=raw_w,
        layer_biases=np.zeros(n_layers, dtype=np.float64),
        layer_lambdas=np.ones(n_layers, dtype=np.float64),
        layer_criteria=np.full(n_layers, 0.9, dtype=np.float64),
        stacker=stub_stacker,
        criterion=0.9,
        select_scores=np.zeros((2, 1), dtype=np.float64),
        report_scores=[],
    )
    steering = fit.steering_directions()
    for layer, q in enumerate(basis.bases):
        leak = float(np.max(np.abs(q.T @ steering[layer])))
        assert leak < 1e-12


def test_fit_shrunk_stack_converges_past_objective_ulp_floor() -> None:
    rng = np.random.default_rng(1)
    n_rows, n_layers = 48, 4
    n_feat = 4 * n_layers
    labels = np.array([1] * 24 + [0] * 24, dtype=np.int64)
    base_sig = rng.standard_normal((n_rows, 1))
    z_base = base_sig + 0.3 * rng.standard_normal((n_rows, n_feat))
    z_base[labels == 1, :] += 2.0
    z_base[labels == 0, :] -= 1.2
    z_base = (z_base - z_base.mean(axis=0)) / z_base.std(axis=0)
    prior = shrunk_stack_prior(n_layers)
    lam = 100.0
    y_signed = 2.0 * labels.astype(np.float64) - 1.0

    w_ref, b_ref = fit_shrunk_stack(z_base, labels, prior=prior, lam=lam)

    def grad_norm(z_mat: np.ndarray, w_val: np.ndarray, b_val: float) -> float:
        margin = y_signed * (z_mat @ w_val + b_val)
        resid = -(y_signed / float(n_rows)) * expit(-margin)
        gw = z_mat.T @ resid + lam * (w_val - prior)
        gb = float(resid.sum())
        return float(np.hypot(np.linalg.norm(gw), abs(gb)))

    assert grad_norm(z_base, w_ref, b_ref) < 1e-11
    for seed in range(32):
        prng = np.random.default_rng(5000 + seed)
        jitter = (
            prng.integers(-4, 5, size=z_base.shape) * np.finfo(np.float64).eps
        )
        z_pert = z_base * (1.0 + jitter)
        w_cur, b_cur = fit_shrunk_stack(z_pert, labels, prior=prior, lam=lam)
        assert grad_norm(z_pert, w_cur, b_cur) < 1e-11
        np.testing.assert_allclose(w_cur, w_ref, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(b_cur, b_ref, atol=1e-12, rtol=1e-12)


def test_dmlt_orth_layer_accumulator_matches_monolithic_fit() -> None:
    rng = np.random.default_rng(509)
    n_layers, d_model, n_wordings = 5, 10, 3
    n_train_pairs, n_sel_pairs, n_test_pairs = 12, 8, 8

    def synth_item(
        label: int, decoy_sign: float, length: int, decoy_idx: int | None
    ) -> np.ndarray:
        arr = 0.25 * rng.standard_normal((n_layers, length, d_model))
        sign = 1.0 if label == 1 else -1.0
        arr[:, :, 0] += 0.85 * sign
        arr[:, :, 1 : 1 + n_wordings] += 0.45 * sign
        if decoy_idx is not None:
            arr[:, -1, 1 + decoy_idx] += 4.5 * decoy_sign
            arr[:, :, 1 + decoy_idx] += 1.8 * decoy_sign
        return arr.astype(np.float32)

    train_items: list[np.ndarray] = []
    train_labels: list[int] = []
    train_pairs: list[int] = []
    train_texts: list[str] = []
    for p in range(n_train_pairs):
        for label in (1, 0):
            length = int(rng.integers(3, 13))
            train_items.append(synth_item(label, 0.0, length, None))
            d_sign = float(rng.choice([-1.0, 1.0]))
            train_items.append(
                synth_item(label, d_sign, length, p % n_wordings)
            )
            train_labels.append(label)
            train_pairs.append(p)
            train_texts.append(f"sh-tr-{p}-{label}")
    train_seqs = TokenSequences.from_lists(train_items)

    sel_items: list[np.ndarray] = []
    sel_labels: list[int] = []
    for p in range(n_sel_pairs):
        for label in (1, 0):
            length = int(rng.integers(3, 13))
            sel_items.append(synth_item(label, 0.0, length, None))
            d_sign = float(rng.choice([-1.0, 1.0]))
            sel_items.append(synth_item(label, d_sign, length, p % n_wordings))
            sel_labels.append(label)
    sel_seqs = TokenSequences.from_lists(sel_items)

    test_items: list[np.ndarray] = []
    for p in range(n_test_pairs):
        for label in (1, 0):
            length = int(rng.integers(3, 13))
            test_items.append(synth_item(label, 0.0, length, None))
            against_sign = -1.0 if label == 1 else 1.0
            test_items.append(
                synth_item(label, against_sign, length, p % n_wordings)
            )
    test_seqs = TokenSequences.from_lists(test_items)

    pool_high = np.empty((n_layers, 16, n_wordings, d_model))
    pool_low = np.empty_like(pool_high)
    for i in range(16):
        base = 0.25 * rng.standard_normal((n_layers, d_model))
        base[:, 0] += 0.85 * rng.choice([-1.0, 1.0])
        for w_idx in range(n_wordings):
            shift = np.zeros((n_layers, d_model))
            shift[:, 1 + w_idx] = 4.0
            pool_high[:, i, w_idx, :] = base + shift
            pool_low[:, i, w_idx, :] = base - shift

    y_tr = np.array(train_labels, dtype=np.int64)
    p_tr = np.array(train_pairs, dtype=np.int64)
    y_sel = np.array(sel_labels, dtype=np.int64)

    ref = fit_dmlt_orth(
        train_seqs,
        y_tr,
        p_tr,
        train_texts,
        sel_seqs,
        y_sel,
        n_train_renderings=2,
        n_sel_conditions=2,
        pool_high=pool_high,
        pool_low=pool_low,
        candidate_ranks=(0, 3, 6),
        reports=[(test_seqs, 2)],
        fold_seed=23,
    )

    for shard_spans in (
        ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5)),
        ((0, 2), (2, 4), (4, 5)),
    ):
        acc = dmlt_orth.DMLTOrthLayerAccumulator(
            n_layers=n_layers,
            d_model=d_model,
            labels=y_tr,
            pairs=p_tr,
            texts=train_texts,
            select_seqs=sel_seqs,
            select_labels=y_sel,
            n_train_renderings=2,
            n_sel_conditions=2,
            pool_high=pool_high,
            pool_low=pool_low,
            candidate_ranks=(0, 3, 6),
            fold_seed=23,
        )
        for l0, l1 in shard_spans:
            shard_seqs = TokenSequences(
                data=train_seqs.data[l0:l1], offsets=train_seqs.offsets
            )
            acc.add_shard(l0, shard_seqs)
        got = acc.finalize(reports=[(test_seqs, 2)])

        assert got.selected_rank == ref.selected_rank
        assert got.rank_diagnostics == ref.rank_diagnostics
        assert got.criterion == pytest.approx(ref.criterion, abs=1e-12)
        np.testing.assert_allclose(
            got.layer_weights, ref.layer_weights, atol=1e-12, rtol=1e-12
        )
        np.testing.assert_allclose(
            got.layer_biases, ref.layer_biases, atol=1e-12, rtol=1e-12
        )
        np.testing.assert_allclose(
            got.layer_lambdas, ref.layer_lambdas, atol=1e-12, rtol=1e-12
        )
        np.testing.assert_allclose(
            got.select_scores, ref.select_scores, atol=1e-12, rtol=1e-12
        )
        np.testing.assert_allclose(
            got.report_scores[0], ref.report_scores[0], atol=1e-12, rtol=1e-12
        )
        np.testing.assert_allclose(
            got.steering_directions(),
            ref.steering_directions(),
            atol=1e-12,
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            got.score_sequences(test_seqs),
            ref.score_sequences(test_seqs),
            atol=1e-12,
            rtol=1e-12,
        )

    # Validation: incomplete and overlapping shards raise ValueError.
    incomplete = dmlt_orth.DMLTOrthLayerAccumulator(
        n_layers=n_layers,
        d_model=d_model,
        labels=y_tr,
        pairs=p_tr,
        texts=train_texts,
        select_seqs=sel_seqs,
        select_labels=y_sel,
        n_train_renderings=2,
        n_sel_conditions=2,
        pool_high=pool_high,
        pool_low=pool_low,
        candidate_ranks=(0, 3),
        fold_seed=23,
    )
    first_shard = TokenSequences(
        data=train_seqs.data[0:2], offsets=train_seqs.offsets
    )
    incomplete.add_shard(0, first_shard)
    with pytest.raises(ValueError, match=r"overlap|already"):
        incomplete.add_shard(1, first_shard)
    with pytest.raises(ValueError, match="out of bounds"):
        incomplete.add_shard(-1, first_shard)
    with pytest.raises(ValueError, match="out of bounds"):
        incomplete.add_shard(n_layers - 1, first_shard)
    bad_d = TokenSequences(
        data=train_seqs.data[2:3, :, : d_model - 1], offsets=train_seqs.offsets
    )
    with pytest.raises(ValueError, match="d_model"):
        incomplete.add_shard(2, bad_d)
    bad_n = train_seqs.slice_items([0, 1])
    bad_n_shard = TokenSequences(data=bad_n.data[2:3], offsets=bad_n.offsets)
    with pytest.raises(ValueError, match="n_items"):
        incomplete.add_shard(2, bad_n_shard)
    with pytest.raises(ValueError, match=r"missing|populated"):
        incomplete.finalize()

    # fixed_basis path matches fit_dmlt_orth(..., fixed_basis=...) to 1e-12.
    clean_idx = np.arange(0, train_seqs.n_items, 2, dtype=np.int64)
    std_ref = dmlt_orth.fit_layer_standardizer(train_seqs, clean_idx)
    fixed = dmlt_orth.build_paired_subspace(
        pool_high, pool_low, std_ref.rms, max_rank=3
    )
    ref_fixed = fit_dmlt_orth(
        train_seqs,
        y_tr,
        p_tr,
        train_texts,
        sel_seqs,
        y_sel,
        n_train_renderings=2,
        n_sel_conditions=2,
        fixed_basis=fixed,
        reports=[(test_seqs, 2)],
        fold_seed=23,
    )
    acc_fixed = dmlt_orth.DMLTOrthLayerAccumulator(
        n_layers=n_layers,
        d_model=d_model,
        labels=y_tr,
        pairs=p_tr,
        texts=train_texts,
        select_seqs=sel_seqs,
        select_labels=y_sel,
        n_train_renderings=2,
        n_sel_conditions=2,
        fixed_basis=fixed,
        fold_seed=23,
    )
    for l0, l1 in ((0, 2), (2, 5)):
        acc_fixed.add_shard(
            l0,
            TokenSequences(
                data=train_seqs.data[l0:l1], offsets=train_seqs.offsets
            ),
        )
    got_fixed = acc_fixed.finalize(reports=[(test_seqs, 2)])
    assert got_fixed.selected_rank == ref_fixed.selected_rank
    assert got_fixed.criterion == pytest.approx(ref_fixed.criterion, abs=1e-12)
    np.testing.assert_allclose(
        got_fixed.select_scores,
        ref_fixed.select_scores,
        atol=1e-12,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        got_fixed.report_scores[0],
        ref_fixed.report_scores[0],
        atol=1e-12,
        rtol=1e-12,
    )


@pytest.mark.parametrize("n_renderings", [1, 2])
def test_clean_and_fold_standardizer_helpers_match_inline_recipes(
    n_renderings: int,
) -> None:
    inp = _synthetic_dmlt_inputs(n_renderings, seed=503 + n_renderings)
    seqs = inp["train_seqs"]
    folds = mr.cluster_pair_folds(
        pair_matrix(inp["pairs"]), inp["raw_texts"], n_folds=3, seed=5
    )
    for chunk_items in (dmlt_orth.SCORE_CHUNK_ITEMS, 3):
        ref = fit_layer_standardizer(
            seqs,
            np.arange(0, seqs.n_items, n_renderings, dtype=np.int64),
            chunk_items=chunk_items,
        )
        got = dmlt_orth.fit_clean_standardizer(
            seqs, n_renderings, chunk_items=chunk_items
        )
        assert np.array_equal(got.mean, ref.mean)
        assert np.array_equal(got.rms, ref.rms)
        got_folds = dmlt_orth.fit_fold_standardizers(
            seqs, folds, n_renderings, chunk_items=chunk_items
        )
        assert len(got_folds) == len(folds)
        for f_got, (fit_t, _) in zip(got_folds, folds, strict=True):
            f_ref = fit_layer_standardizer(
                seqs, fit_t * n_renderings, chunk_items=chunk_items
            )
            assert np.array_equal(f_got.mean, f_ref.mean)
            assert np.array_equal(f_got.rms, f_ref.rms)
        mean = dmlt_orth.mean_tokens_or_none(seqs, chunk_items=chunk_items)
        assert mean is not None
        assert np.array_equal(mean, seqs.mean_tokens(chunk_items=chunk_items))
    unit = TokenSequences.from_single_token(seqs.last_tokens_f32())
    assert dmlt_orth.mean_tokens_or_none(unit) is None


@pytest.mark.parametrize("n_renderings", [1, 2])
def test_fit_dmlt_orth_precomputed_statistics_match_self_fitting(
    n_renderings: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    inp = _synthetic_dmlt_inputs(n_renderings, seed=611 + n_renderings)
    train_seqs = inp["train_seqs"]
    assert not bool(np.all(train_seqs.lengths == 1))
    pool_high = inp["pool_high"]
    pool_low = inp["pool_low"]
    fold_seed = 29
    n_folds = 3
    report = TokenSequences.from_lists(
        [train_seqs.data[:, a:b, :] for a, b in [(0, 3), (3, 7)]]
    )

    def fit(**extra: Any) -> dmlt_orth.DMLTOrthFit:
        kwargs: dict[str, Any] = {
            "n_train_renderings": n_renderings,
            "n_sel_conditions": 2,
            "candidate_ranks": (0, 3),
            "reports": [(report, 1)],
            "n_folds": n_folds,
            "fold_seed": fold_seed,
            **extra,
        }
        return fit_dmlt_orth(
            train_seqs,
            inp["labels"],
            inp["pairs"],
            inp["raw_texts"],
            inp["select_seqs"],
            inp["select_labels"],
            **kwargs,
        )

    clean_idx = np.arange(0, train_seqs.n_items, n_renderings, dtype=np.int64)
    std = fit_layer_standardizer(train_seqs, clean_idx)
    folds = mr.cluster_pair_folds(
        pair_matrix(inp["pairs"]),
        inp["raw_texts"],
        n_folds=n_folds,
        seed=fold_seed,
    )
    fold_stds = [
        fit_layer_standardizer(train_seqs, fit_t * n_renderings)
        for fit_t, _ in folds
    ]
    last = train_seqs.last_tokens_f32()
    mean = train_seqs.mean_tokens()
    basis3 = build_paired_subspace(pool_high, pool_low, std.rms, max_rank=3)

    def refuse_refit(*args: object, **kwargs: object) -> None:
        raise AssertionError("standardizer refitted despite precompute")

    def refuse_tokens(*args: object, **kwargs: object) -> None:
        raise AssertionError("token arrays recomputed despite precompute")

    variants: list[dict[str, Any]] = [
        {"pool_high": pool_high, "pool_low": pool_low},
        {"candidate_ranks": (0,)},
        {"fixed_basis": basis3},
    ]
    for variant in variants:
        ref = fit(**variant)
        with monkeypatch.context() as m:
            m.setattr(dmlt_orth, "fit_layer_standardizer", refuse_refit)
            m.setattr(TokenSequences, "last_tokens_f32", refuse_tokens)
            m.setattr(TokenSequences, "mean_tokens", refuse_tokens)
            got = fit(
                standardizer=std,
                fold_standardizers=fold_stds,
                train_last=last,
                train_mean=mean,
                **variant,
            )
        _assert_dmlt_fits_identical(got, ref)
        assert got.standardizer is std

    bad_std = dmlt_orth.LayerStandardizer(mean=std.mean[:1], rms=std.rms[:1])
    with pytest.raises(ValueError, match="standardizer shape"):
        fit(candidate_ranks=(0,), standardizer=bad_std)
    with pytest.raises(ValueError, match="fold_standardizers length"):
        fit(candidate_ranks=(0,), fold_standardizers=fold_stds[:-1])
    with pytest.raises(ValueError, match="standardizer shape"):
        fit(candidate_ranks=(0,), fold_standardizers=[bad_std] * n_folds)
    with pytest.raises(ValueError, match="train_last"):
        fit(candidate_ranks=(0,), train_last=last.astype(np.float64))
    with pytest.raises(ValueError, match="train_mean"):
        fit(candidate_ranks=(0,), train_mean=mean[:, :-1, :])


def test_fit_dmlt_orth_rejects_precomputed_mean_for_unit_lengths() -> None:
    inp = _synthetic_dmlt_inputs(1, seed=7)
    unit_train = TokenSequences.from_single_token(
        inp["train_seqs"].last_tokens_f32()
    )
    unit_sel = TokenSequences.from_single_token(
        inp["select_seqs"].last_tokens_f32()
    )

    def fit(**extra: Any) -> dmlt_orth.DMLTOrthFit:
        return fit_dmlt_orth(
            unit_train,
            inp["labels"],
            inp["pairs"],
            inp["raw_texts"],
            unit_sel,
            inp["select_labels"],
            n_sel_conditions=2,
            candidate_ranks=(0,),
            n_folds=3,
            fold_seed=3,
            **extra,
        )

    _assert_dmlt_fits_identical(
        fit(train_last=unit_train.last_tokens_f32()), fit()
    )
    with pytest.raises(ValueError, match="train_mean"):
        fit(train_mean=unit_train.last_tokens())


class _LayerReadTracker(np.ndarray):
    """Float32 ndarray subclass recording the sequence of layer indices read."""

    layer_reads: list[int]

    def __new__(cls, arr: np.ndarray) -> "_LayerReadTracker":
        obj = np.asarray(arr, dtype=np.float32).view(cls)
        obj.layer_reads = []
        return obj

    def __array_finalize__(self, obj: object) -> None:
        if obj is None:
            return
        self.layer_reads = getattr(obj, "layer_reads", [])

    def __getitem__(self, key: Any) -> Any:
        if (
            isinstance(key, tuple)
            and len(key) >= 1
            and isinstance(key[0], (int, np.integer))
        ):
            self.layer_reads.append(int(key[0]))
        return super().__getitem__(key)


def _assert_monotonic_layers(reads: list[int], n_layers: int) -> None:
    assert reads, "expected at least one layer read"
    assert set(reads) == set(range(n_layers))
    assert reads == sorted(reads), f"layers revisited out of order: {reads}"


@pytest.mark.parametrize("n_renderings", [1, 3])
def test_fit_clean_and_fold_standardizers_bit_identical_and_single_pass(
    n_renderings: int,
) -> None:
    inp = _synthetic_dmlt_inputs(n_renderings, seed=19 + n_renderings)
    raw_seqs: TokenSequences = inp["train_seqs"]
    folds = mr.cluster_pair_folds(
        pair_matrix(inp["pairs"]),
        inp["raw_texts"],
        n_folds=3,
        seed=11,
    )
    ref_std = dmlt_orth.fit_clean_standardizer(
        raw_seqs, n_renderings, chunk_items=5
    )
    ref_folds = dmlt_orth.fit_fold_standardizers(
        raw_seqs, folds, n_renderings, chunk_items=5
    )

    tracked = _LayerReadTracker(raw_seqs.data)
    tracked_seqs = TokenSequences(data=tracked, offsets=raw_seqs.offsets)
    got_std, got_folds = dmlt_orth.fit_clean_and_fold_standardizers(
        tracked_seqs, folds, n_renderings, chunk_items=5
    )

    assert np.array_equal(got_std.mean, ref_std.mean)
    assert np.array_equal(got_std.rms, ref_std.rms)
    assert len(got_folds) == len(ref_folds)
    for got_f, ref_f in zip(got_folds, ref_folds, strict=True):
        assert np.array_equal(got_f.mean, ref_f.mean)
        assert np.array_equal(got_f.rms, ref_f.rms)
    _assert_monotonic_layers(tracked.layer_reads, raw_seqs.n_layers)
    # One read per layer (or per clean chunk), never 6x2 sweeps.
    assert len(tracked.layer_reads) <= raw_seqs.n_layers * (
        (inp["labels"].size + 4) // 5
    )


def test_fit_dmlt_orth_multi_rank_hoisted_matches_reference() -> None:
    inp = _synthetic_dmlt_inputs(2, seed=29)
    raw_tr: TokenSequences = inp["train_seqs"]
    raw_sel: TokenSequences = inp["select_seqs"]
    ranks = (0, 2, 4)
    n_folds = 3
    fold_seed = 7
    chunk_items = 5

    folds = mr.cluster_pair_folds(
        pair_matrix(inp["pairs"]),
        inp["raw_texts"],
        n_folds=n_folds,
        seed=fold_seed,
    )
    std = dmlt_orth.fit_clean_standardizer(raw_tr, 2, chunk_items=chunk_items)
    fold_stds = dmlt_orth.fit_fold_standardizers(
        raw_tr, folds, 2, chunk_items=chunk_items
    )
    tr_last = raw_tr.last_tokens_f32()
    tr_mean = dmlt_orth.mean_tokens_or_none(raw_tr, chunk_items=chunk_items)
    full_basis = build_paired_subspace(
        inp["pool_high"], inp["pool_low"], std.rms, max_rank=max(ranks)
    )

    # Reference: run _fit_part_a_for_basis independently per candidate rank.
    ref_clean: dict[int, float] = {}
    ref_fits: dict[int, Any] = {}
    for k in ranks:
        basis_k = full_basis.truncate(k)
        fit_k = dmlt_orth._fit_part_a_for_basis(
            raw_tr,
            tr_last,
            tr_mean,
            inp["labels"],
            2,
            folds,
            fold_stds,
            raw_sel,
            inp["select_labels"],
            2,
            std,
            basis_k,
            lambdas=LAMBDAS,
            stack_lambdas=dmlt_orth.STACK_LAMBDAS,
            window=dmlt_orth.ROLLING_WINDOW,
            chunk_items=chunk_items,
            layer_chunk=None,
            device="cpu",
        )
        ref_clean[k] = float(auroc(fit_k[6][:, 0], inp["select_labels"]))
        ref_fits[k] = dmlt_orth._CandidateFit(basis_k, *fit_k)
    ref = dmlt_orth._assemble_dmlt_orth_fit(
        std,
        ref_clean,
        ref_fits,
        clean_guard_tol=dmlt_orth.CLEAN_GUARD_TOL,
        window=dmlt_orth.ROLLING_WINDOW,
        reports=(),
        chunk_items=chunk_items,
    )

    tr_tracked = _LayerReadTracker(raw_tr.data)
    sel_tracked = _LayerReadTracker(raw_sel.data)
    got = fit_dmlt_orth(
        TokenSequences(data=tr_tracked, offsets=raw_tr.offsets),
        inp["labels"],
        inp["pairs"],
        inp["raw_texts"],
        TokenSequences(data=sel_tracked, offsets=raw_sel.offsets),
        inp["select_labels"],
        n_train_renderings=2,
        n_sel_conditions=2,
        pool_high=inp["pool_high"],
        pool_low=inp["pool_low"],
        candidate_ranks=ranks,
        n_folds=n_folds,
        fold_seed=fold_seed,
        chunk_items=chunk_items,
        standardizer=std,
        fold_standardizers=fold_stds,
        train_last=tr_last,
        train_mean=tr_mean,
    )

    _assert_dmlt_fits_identical(got, ref)
    _assert_monotonic_layers(sel_tracked.layer_reads, raw_sel.n_layers)
    _assert_monotonic_layers(tr_tracked.layer_reads, raw_tr.n_layers)
    # Selection read once per (layer, chunk), not once per rank.
    n_sel_chunks = (raw_sel.n_items + chunk_items - 1) // chunk_items
    assert len(sel_tracked.layer_reads) == raw_sel.n_layers * n_sel_chunks


def test_dmlt_accumulator_add_shard_hoisted_matches_monolithic() -> None:
    inp = _synthetic_dmlt_inputs(2, seed=31)
    raw_tr: TokenSequences = inp["train_seqs"]
    raw_sel: TokenSequences = inp["select_seqs"]
    ranks = (0, 2, 4)
    chunk_items = 5

    ref = fit_dmlt_orth(
        raw_tr,
        inp["labels"],
        inp["pairs"],
        inp["raw_texts"],
        raw_sel,
        inp["select_labels"],
        n_train_renderings=2,
        n_sel_conditions=2,
        pool_high=inp["pool_high"],
        pool_low=inp["pool_low"],
        candidate_ranks=ranks,
        n_folds=3,
        fold_seed=5,
        chunk_items=chunk_items,
        layer_chunk=1,
    )

    sel_tracked = _LayerReadTracker(raw_sel.data)
    acc = dmlt_orth.DMLTOrthLayerAccumulator(
        n_layers=raw_tr.n_layers,
        d_model=raw_tr.d_model,
        labels=inp["labels"],
        pairs=inp["pairs"],
        texts=inp["raw_texts"],
        select_seqs=TokenSequences(data=sel_tracked, offsets=raw_sel.offsets),
        select_labels=inp["select_labels"],
        n_train_renderings=2,
        n_sel_conditions=2,
        pool_high=inp["pool_high"],
        pool_low=inp["pool_low"],
        candidate_ranks=ranks,
        n_folds=3,
        fold_seed=5,
        chunk_items=chunk_items,
        layer_chunk=1,
    )
    mid = raw_tr.n_layers // 2
    for l0, l1 in ((0, mid), (mid, raw_tr.n_layers)):
        shard_tr = _LayerReadTracker(raw_tr.data[l0:l1])
        shard_seqs = TokenSequences(data=shard_tr, offsets=raw_tr.offsets)
        shard_std, shard_fold_stds = dmlt_orth.fit_clean_and_fold_standardizers(
            shard_seqs, acc.folds, 2, chunk_items=chunk_items
        )
        shard_last = shard_seqs.last_tokens_f32()
        shard_mean = dmlt_orth.mean_tokens_or_none(
            shard_seqs, chunk_items=chunk_items
        )
        shard_tr.layer_reads.clear()
        acc.add_shard(
            l0,
            shard_seqs,
            shard_last=shard_last,
            shard_mean=shard_mean,
            shard_std=shard_std,
            shard_fold_stds=shard_fold_stds,
        )
        _assert_monotonic_layers(shard_tr.layer_reads, l1 - l0)

    got = acc.finalize()
    _assert_dmlt_fits_identical(got, ref)
    n_sel_chunks = (raw_sel.n_items + chunk_items - 1) // chunk_items
    assert len(sel_tracked.layer_reads) == raw_sel.n_layers * n_sel_chunks


def test_resolve_device_layer_chunk_and_exact_logistic_chunk_parity() -> None:
    cpu_chunk = dmlt_orth._resolve_device_layer_chunk(
        28, 8192, 1024, "cpu", None
    )
    cuda_chunk = dmlt_orth._resolve_device_layer_chunk(
        28, 8192, 1024, "cuda", None
    )
    assert cpu_chunk == 4
    assert cuda_chunk == 28
    assert dmlt_orth._resolve_device_layer_chunk(28, 8192, 1024, "cuda", 3) == 3

    rng = np.random.default_rng(307)
    x = rng.standard_normal((5, 32, 10))
    labels = np.array([i % 2 for i in range(32)], dtype=np.int64)
    w_full, b_full = fit_l2_logistic_weights(
        x, labels, LAMBDAS, per_layer=False, layer_chunk=5
    )
    w_one, b_one = fit_l2_logistic_weights(
        x, labels, LAMBDAS, per_layer=False, layer_chunk=1
    )
    assert np.array_equal(w_one, w_full)
    assert np.array_equal(b_one, b_full)


def test_regime1_unit_length_standardizers_multi_rank_and_shard_mean() -> None:
    inp = _synthetic_dmlt_inputs(1, seed=509)
    tr_unit = TokenSequences.from_single_token(
        inp["train_seqs"].last_tokens_f32()
    )
    sel_unit = TokenSequences.from_single_token(
        inp["select_seqs"].last_tokens_f32()
    )
    labels = inp["labels"]
    pairs = inp["pairs"]
    raw_texts = inp["raw_texts"]
    select_labels = inp["select_labels"]
    pool_high = inp["pool_high"]
    pool_low = inp["pool_low"]
    folds = mr.cluster_pair_folds(
        pair_matrix(pairs), raw_texts, n_folds=3, seed=11
    )

    full_std, fold_stds = dmlt_orth.fit_clean_and_fold_standardizers(
        tr_unit, folds, 1
    )
    ref_full = dmlt_orth.fit_clean_standardizer(tr_unit, 1)
    ref_folds = dmlt_orth.fit_fold_standardizers(tr_unit, folds, 1)
    assert np.array_equal(full_std.mean, ref_full.mean)
    assert np.array_equal(full_std.rms, ref_full.rms)
    for got_f, ref_f in zip(fold_stds, ref_folds, strict=True):
        assert np.array_equal(got_f.mean, ref_f.mean)
        assert np.array_equal(got_f.rms, ref_f.rms)

    # Multi-rank Regime I fit matches single-rank fixed-basis fits bit-for-bit.
    fit = fit_dmlt_orth(
        tr_unit,
        labels,
        pairs,
        raw_texts,
        sel_unit,
        select_labels,
        n_train_renderings=1,
        n_sel_conditions=2,
        pool_high=pool_high,
        pool_low=pool_low,
        candidate_ranks=(0, 3),
        lambdas=(1e-2, 1e-1),
        stack_lambdas=(1.0,),
        n_folds=3,
        fold_seed=11,
        device="cpu",
    )
    ref_basis = (
        dmlt_orth.build_paired_subspace(
            pool_high, pool_low, full_std.rms, max_rank=fit.selected_rank
        )
        if fit.selected_rank > 0
        else dmlt_orth.OrthogonalBasis(
            tuple(
                np.zeros((tr_unit.d_model, 0), dtype=np.float64)
                for _ in range(tr_unit.n_layers)
            )
        )
    )
    ref_single = fit_dmlt_orth(
        tr_unit,
        labels,
        pairs,
        raw_texts,
        sel_unit,
        select_labels,
        n_train_renderings=1,
        n_sel_conditions=2,
        fixed_basis=ref_basis,
        lambdas=(1e-2, 1e-1),
        stack_lambdas=(1.0,),
        n_folds=3,
        fold_seed=11,
        device="cpu",
    )
    assert np.array_equal(fit.select_scores, ref_single.select_scores)
    assert np.array_equal(
        fit.steering_directions(), ref_single.steering_directions()
    )

    # DMLTOrthLayerAccumulator.add_shard validates shard_mean shape/dtype/unit.
    acc = dmlt_orth.DMLTOrthLayerAccumulator(
        n_layers=tr_unit.n_layers,
        d_model=tr_unit.d_model,
        labels=labels,
        pairs=pairs,
        texts=raw_texts,
        select_seqs=sel_unit,
        select_labels=select_labels,
        n_train_renderings=1,
        n_sel_conditions=2,
        pool_high=pool_high,
        pool_low=pool_low,
        candidate_ranks=(0, 3),
        lambdas=(1e-2, 1e-1),
        stack_lambdas=(1.0,),
        n_folds=3,
        fold_seed=11,
        device="cpu",
    )
    bad_unit_mean = np.zeros(
        (tr_unit.n_layers, tr_unit.n_items, tr_unit.d_model), dtype=np.float64
    )
    with pytest.raises(ValueError, match="shard_mean"):
        acc.add_shard(0, tr_unit, shard_mean=bad_unit_mean)

    multi_tr: TokenSequences = inp["train_seqs"]
    acc_m = dmlt_orth.DMLTOrthLayerAccumulator(
        n_layers=multi_tr.n_layers,
        d_model=multi_tr.d_model,
        labels=labels,
        pairs=pairs,
        texts=raw_texts,
        select_seqs=inp["select_seqs"],
        select_labels=select_labels,
        n_train_renderings=1,
        n_sel_conditions=2,
        pool_high=pool_high,
        pool_low=pool_low,
        candidate_ranks=(0,),
        lambdas=(1e-2,),
        stack_lambdas=(1.0,),
        n_folds=3,
        fold_seed=11,
        device="cpu",
    )
    with pytest.raises(ValueError, match="shard_mean"):
        acc_m.add_shard(
            0,
            multi_tr,
            shard_mean=np.zeros(
                (multi_tr.n_layers, multi_tr.n_items, multi_tr.d_model),
                dtype=np.float32,  # type: ignore[arg-type]
            ),
        )
    with pytest.raises(ValueError, match="shard_mean"):
        acc_m.add_shard(
            0,
            multi_tr,
            shard_mean=np.zeros((1, 1, 1), dtype=np.float64),
        )


def _trajectory_stats_per_item(
    scores: np.ndarray, offsets: np.ndarray, window: int
) -> np.ndarray:
    """Reference trajectory statistics with one rolling sum per item."""
    n_rows, n_items = scores.shape[0], offsets.size - 1
    lengths = np.diff(offsets)
    mean = np.add.reduceat(scores, offsets[:-1], axis=1) / lengths[None, :]
    dev = (scores - np.repeat(mean, lengths, axis=1)) ** 2
    var = np.add.reduceat(dev, offsets[:-1], axis=1) / lengths[None, :]
    rmax = mean.copy()
    for i in np.flatnonzero(lengths >= window):
        a, b = int(offsets[i]), int(offsets[i + 1])
        cs = np.zeros((n_rows, b - a + 1))
        np.cumsum(scores[:, a:b], axis=1, out=cs[:, 1:])
        win = (cs[:, window:] - cs[:, :-window]) * (1.0 / float(window))
        rmax[:, i] = win.max(axis=1)
    out = np.empty((n_items, 4 * n_rows))
    for row in range(n_rows):
        out[:, 4 * row] = scores[row, offsets[1:] - 1]
        out[:, 4 * row + 1] = mean[row]
        out[:, 4 * row + 2] = rmax[row]
        out[:, 4 * row + 3] = np.where(
            lengths > 1, np.sqrt(np.maximum(var[row], 0.0)), 0.0
        )
    return out


@pytest.mark.parametrize("window", [1, 3, 10])
@pytest.mark.parametrize("max_len", [2, 12, 90])
def test_trajectory_stats_matches_per_item_rolling_sums_exactly(
    window: int, max_len: int
) -> None:
    rng = np.random.default_rng(100 * window + max_len)
    lengths = rng.integers(1, max_len + 1, size=257)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    scores = rng.standard_normal((6, int(offsets[-1]))) * 10.0 ** (
        rng.integers(-3, 4, size=(6, 1))
    )

    got = trajectory_stats(scores, offsets, window=window)

    ref = _trajectory_stats_per_item(scores, offsets, window)
    assert np.array_equal(got, ref)
    # Rows never interact, whatever their count or memory order.
    fortran = trajectory_stats(
        np.asfortranarray(scores), offsets, window=window
    )
    assert np.array_equal(fortran, ref)
    for row in range(scores.shape[0]):
        single = trajectory_stats(scores[row : row + 1], offsets, window=window)
        assert np.array_equal(single, ref[:, 4 * row : 4 * row + 4])


def test_float64_scratch_matches_fresh_conversion_and_reuses_memory() -> None:
    rng = np.random.default_rng(5)
    data = rng.standard_normal((2, 40, 7), dtype=np.float32)
    ref = data.astype(np.float64)
    scratch = dmlt_orth.Float64Scratch()

    first = scratch.load(data, 1, slice(0, 30))
    assert first.dtype == np.float64
    assert np.array_equal(first, ref[1, :30])

    idx = np.array([3, 4, 5, 20, 21, 39], dtype=np.int64)
    second = scratch.load(data, 0, idx)
    assert np.array_equal(second, ref[0, idx])
    assert second.flags.c_contiguous
    assert np.shares_memory(first, second)

    assert np.array_equal(scratch.load(data, 1, slice(0, 40)), ref[1])


@pytest.mark.parametrize("scattered", [False, True])
def test_layer_standardizer_matches_fresh_array_arithmetic(
    scattered: bool,
) -> None:
    rng = np.random.default_rng(17)
    seqs = TokenSequences.from_lists(
        [
            rng.standard_normal((2, int(n), 33), dtype=np.float32)
            for n in rng.integers(1, 40, size=23)
        ]
    )
    items = np.arange(1, 23, 2) if scattered else np.arange(23)
    chunk_items = 4

    got = fit_layer_standardizer(seqs, items, chunk_items=chunk_items)

    # Written out with a new array per step, so that it shares no code with
    # the helper that reuses its buffers.
    offs = seqs.offsets
    groups = [
        np.concatenate([np.arange(offs[i], offs[i + 1]) for i in part])
        for part in np.split(items, range(chunk_items, items.size, chunk_items))
    ]
    n_tokens = sum(group.size for group in groups)
    for layer in range(2):
        chunks = [
            seqs.data[layer, group, :].astype(np.float64) for group in groups
        ]
        total = np.zeros(33)
        for chunk in chunks:
            total = total + chunk.sum(axis=0)
        mean = total / float(n_tokens)
        squares = 0.0
        for chunk in chunks:
            dev = chunk - mean
            squares += float(np.sum(dev * dev))
        assert np.array_equal(got.mean[layer], mean)
        assert got.rms[layer] == np.sqrt(squares / float(n_tokens * 33))


def test_trajectory_features_multi_matches_each_fit_with_one_load_per_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(23)
    seqs = TokenSequences.from_lists(
        [
            rng.standard_normal((2, int(n), 9), dtype=np.float32)
            for n in rng.integers(1, 30, size=11)
        ]
    )
    folded = [
        (rng.standard_normal((2, 9)), rng.standard_normal(2)) for _ in range(3)
    ]
    items = np.array([0, 1, 2, 5, 6, 9, 10], dtype=np.int64)
    refs = []
    for w_raw, b_raw in folded:
        scores = np.stack(
            [
                seqs.data[layer].astype(np.float64) @ w_raw[layer]
                + b_raw[layer]
                for layer in range(2)
            ]
        )
        refs.append(trajectory_stats(scores, seqs.offsets, window=4)[items])

    loads: list[int] = []
    real_load = dmlt_orth.Float64Scratch.load

    def spy_load(self: Any, data: Any, layer: int, selector: Any) -> Any:
        loads.append(layer)
        return real_load(self, data, layer, selector)

    monkeypatch.setattr(dmlt_orth.Float64Scratch, "load", spy_load)
    got = dmlt_orth.trajectory_features_multi(
        seqs, folded, window=4, item_indices=items, chunk_items=3
    )

    assert got.shape == (3, items.size, 8)
    np.testing.assert_allclose(got, np.stack(refs), rtol=1e-12, atol=1e-13)
    assert loads == [0, 0, 0, 1, 1, 1]
    for row, fit in enumerate(folded):
        alone = dmlt_orth.trajectory_features_multi(
            seqs, [fit], window=4, item_indices=items, chunk_items=3
        )
        assert np.array_equal(alone[0], got[row])


@pytest.mark.parametrize("n_renderings", [1, 2])
def test_fit_dmlt_orth_suite_matches_separate_fits_in_one_pass(
    n_renderings: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    inp = _synthetic_dmlt_inputs(n_renderings, seed=31)
    args = (
        inp["train_seqs"],
        inp["labels"],
        inp["pairs"],
        inp["raw_texts"],
        inp["select_seqs"],
        inp["select_labels"],
    )
    pools = {"pool_high": inp["pool_high"], "pool_low": inp["pool_low"]}
    common: dict[str, Any] = {
        "n_train_renderings": n_renderings,
        "n_sel_conditions": 2,
        "reports": ((inp["select_seqs"], 2),),
        "fold_seed": 4,
    }
    rms = dmlt_orth.fit_clean_standardizer(inp["train_seqs"], n_renderings).rms
    prd3 = build_prd3_subspace(inp["pool_high"], inp["pool_low"], rms)
    paired = build_paired_subspace(
        inp["pool_high"], inp["pool_low"], rms, max_rank=13
    )
    ref_guarded = fit_dmlt_orth(*args, **pools, **common)
    ref_none = fit_dmlt_orth(*args, candidate_ranks=(0,), **common)
    ref_prd3 = fit_dmlt_orth(*args, fixed_basis=prd3, **common)
    ref_paired = fit_dmlt_orth(*args, fixed_basis=paired, **common)

    n_bases: list[int] = []
    real = dmlt_orth._fit_part_a_layers_multi

    def spy(*a: Any, **k: Any) -> Any:
        n_bases.append(len(a[11]))
        return real(*a, **k)

    monkeypatch.setattr(dmlt_orth, "_fit_part_a_layers_multi", spy)
    suite = dmlt_orth.fit_dmlt_orth_suite(
        *args,
        ablations={"none": 0, "prd3": prd3, "paired13": 13},
        **pools,
        **common,
    )

    assert n_bases == [len(CANDIDATE_RANKS) + 1]
    assert suite.guarded is not None
    assert list(suite.ablations) == ["none", "prd3", "paired13"]
    _assert_dmlt_fits_identical(suite.guarded, ref_guarded)
    _assert_dmlt_fits_identical(suite.ablations["none"], ref_none)
    _assert_dmlt_fits_identical(suite.ablations["prd3"], ref_prd3)
    _assert_dmlt_fits_identical(suite.ablations["paired13"], ref_paired)

    only = dmlt_orth.fit_dmlt_orth_suite(
        *args, ablations={"none": 0}, candidate_ranks=(), **common
    )
    assert only.guarded is None
    _assert_dmlt_fits_identical(only.ablations["none"], ref_none)


def test_fit_dmlt_orth_suite_rejects_empty_or_poolless_requests() -> None:
    inp = _synthetic_dmlt_inputs(1, seed=2)
    args = (
        inp["train_seqs"],
        inp["labels"],
        inp["pairs"],
        inp["raw_texts"],
        inp["select_seqs"],
        inp["select_labels"],
    )
    with pytest.raises(ValueError, match="nothing to fit"):
        dmlt_orth.fit_dmlt_orth_suite(
            *args, ablations={}, candidate_ranks=(), n_sel_conditions=2
        )
    with pytest.raises(ValueError, match="pool_high"):
        dmlt_orth.fit_dmlt_orth_suite(
            *args, ablations={"p": 13}, candidate_ranks=(), n_sel_conditions=2
        )
