from collections import Counter
from collections.abc import Callable
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from tomography.reading import sota_comparators
from tomography.reading.dmlt_orth import OrthogonalBasis
from tomography.reading.dmlt_orth import TokenSequences
from tomography.reading.dmlt_orth import build_paired_subspace
from tomography.reading.dmlt_orth import fit_layer_standardizer
from tomography.reading.metrics import auroc
from tomography.reading.sota_comparators import (
    calibrate_false_positive_threshold,
)
from tomography.reading.sota_comparators import ema_max_scores
from tomography.reading.sota_comparators import fit_attention_probe
from tomography.reading.sota_comparators import fit_care
from tomography.reading.sota_comparators import fit_diff_mean
from tomography.reading.sota_comparators import fit_ema_max
from tomography.reading.sota_comparators import fit_far_efc
from tomography.reading.sota_comparators import fit_goodfire_cov_span
from tomography.reading.sota_comparators import fit_goodfire_rolling_max
from tomography.reading.sota_comparators import fit_hallutracer
from tomography.reading.sota_comparators import fit_l2_lr
from tomography.reading.sota_comparators import fit_layer_mix
from tomography.reading.sota_comparators import fit_logistic_stack
from tomography.reading.sota_comparators import fit_multimax
from tomography.reading.sota_comparators import fit_rolling_mean_attention
from tomography.reading.sota_comparators import fit_tfidf_control
from tomography.reading.sota_comparators import sym_matrix_sqrt
from tomography.reading.sota_comparators import tail_false_positive_rate
from tomography.reading.sota_comparators import true_positive_rate_at_threshold

_GIB = 1024**3


@pytest.fixture(autouse=True)
def _no_host_tier(monkeypatch: pytest.MonkeyPatch) -> None:
    """Turns the host RAM chunk tier off unless a test turns it on.

    Its default budget follows the machine's RAM, so the reload-count tests
    written for the device tier alone keep their meaning only without it.
    """
    monkeypatch.setattr(sota_comparators, "PROBE_HOST_CACHE_BYTES", 0)


def _make_synthetic_dataset(
    seed: int = 0,
    n_layers: int = 6,
    d_model: int = 12,
    n_train_pairs: int = 20,
    n_sel_pairs: int = 12,
    n_test_pairs: int = 16,
    n_renderings: int = 1,
    min_len: int = 6,
    max_len: int = 22,
) -> tuple[
    TokenSequences,
    np.ndarray,
    np.ndarray,
    list[str],
    TokenSequences,
    np.ndarray,
    TokenSequences,
    np.ndarray,
]:
    rng = np.random.default_rng(seed)

    def build_block(
        n_pairs: int, k_rend: int, prefix: str
    ) -> tuple[TokenSequences, np.ndarray, np.ndarray, list[str]]:
        items: list[np.ndarray] = []
        labels: list[int] = []
        pairs: list[int] = []
        texts: list[str] = []
        for p in range(n_pairs):
            for label in (1, 0):
                sign = 1.0 if label == 1 else -1.0
                length = int(rng.integers(min_len, max_len + 1))
                for r in range(k_rend):
                    arr = 0.3 * rng.standard_normal((n_layers, length, d_model))
                    # Clear signal on axis 0 across tokens, stronger in mid
                    # to late layers.
                    for layer in range(n_layers):
                        strength = 0.4 + 0.25 * layer
                        arr[layer, :, 0] += strength * sign
                    if r > 0:
                        # Environment-specific nuisance on axis 1.
                        env_shift = 2.0 * rng.choice([-1.0, 1.0])
                        arr[:, -1, 1 + (r % 3)] += env_shift
                    items.append(arr.astype(np.float32))
                labels.append(label)
                pairs.append(p)
                texts.append(f"{prefix}-{p}-{label}")
        return (
            TokenSequences.from_lists(items),
            np.array(labels, dtype=np.int64),
            np.array(pairs, dtype=np.int64),
            texts,
        )

    tr_s, tr_y, tr_p, tr_t = build_block(n_train_pairs, n_renderings, "tr")
    sel_s, sel_y, _, _ = build_block(n_sel_pairs, 2, "sel")
    test_s, test_y, _, _ = build_block(n_test_pairs, 2, "test")
    return tr_s, tr_y, tr_p, tr_t, sel_s, sel_y, test_s, test_y


def test_single_token_and_depth_comparators_recover_signal() -> None:
    tr_s, tr_y, tr_p, tr_t, sel_s, sel_y, te_s, te_y = _make_synthetic_dataset(
        seed=1, n_layers=6, d_model=12
    )

    fits = [
        fit_l2_lr(
            tr_s, tr_y, sel_s, sel_y, n_sel_conditions=2, reports=[(te_s, 2)]
        ),
        fit_diff_mean(
            tr_s, tr_y, sel_s, sel_y, n_sel_conditions=2, reports=[(te_s, 2)]
        ),
        fit_layer_mix(
            tr_s, tr_y, sel_s, sel_y, n_sel_conditions=2, reports=[(te_s, 2)]
        ),
        fit_hallutracer(
            tr_s, tr_y, sel_s, sel_y, n_sel_conditions=2, reports=[(te_s, 2)]
        ),
        fit_logistic_stack(
            tr_s,
            tr_y,
            tr_p,
            tr_t,
            sel_s,
            sel_y,
            n_sel_conditions=2,
            reports=[(te_s, 2)],
            fold_seed=0,
        ),
    ]

    for fit in fits:
        assert fit.select_scores.shape == (len(sel_y), 2)
        assert fit.report_scores[0].shape == (len(te_y), 2)
        assert float(auroc(fit.report_scores[0][:, 0], te_y)) > 0.90

    # LayerMix + Q_paired ablation hook accepts an explicit orthogonal basis.
    pool_high = np.zeros((6, 8, 2, 12))
    pool_low = np.zeros_like(pool_high)
    pool_high[:, :, 0, 1] = 3.0
    pool_low[:, :, 0, 1] = -3.0
    basis = build_paired_subspace(pool_high, pool_low, np.ones(6), max_rank=2)
    lm_q = fit_layer_mix(
        tr_s,
        tr_y,
        sel_s,
        sel_y,
        n_sel_conditions=2,
        basis=basis,
        reports=[(te_s, 2)],
    )
    assert lm_q.layer_weights is not None
    assert np.allclose(basis.bases[0].T @ lm_q.layer_weights[0], 0.0, atol=1e-9)


def test_ema_max_recurrence_matches_exact_formula() -> None:
    scores = np.array([1.0, 4.0, 0.0, 2.0, 10.0, -5.0], dtype=np.float64)
    offsets = np.array([0, 2, 6], dtype=np.int64)
    window = 16
    beta = 2.0 / (window + 1)

    got = ema_max_scores(scores, offsets, window=window)

    # Item 0: [1.0, 4.0] -> ema_0=1.0, ema_1=beta*4 + (1-beta)*1
    e0_1 = beta * 4.0 + (1.0 - beta) * 1.0
    assert np.isclose(got[0], max(1.0, e0_1), atol=1e-12)
    # Item 1: [0.0, 2.0, 10.0, -5.0]
    ema = 0.0
    best = ema
    for val in (2.0, 10.0, -5.0):
        ema = beta * val + (1.0 - beta) * ema
        best = max(best, ema)
    assert np.isclose(got[1], best, atol=1e-12)


def test_token_pooling_and_second_moment_comparators_recover_signal() -> None:
    tr_s, tr_y, _, _, sel_s, sel_y, te_s, te_y = _make_synthetic_dataset(
        seed=2,
        n_layers=6,
        d_model=10,
        n_train_pairs=18,
        n_sel_pairs=10,
        n_test_pairs=12,
        min_len=4,
        max_len=18,
    )

    fits = [
        fit_attention_probe(
            tr_s,
            tr_y,
            sel_s,
            sel_y,
            n_sel_conditions=2,
            reports=[(te_s, 2)],
            lambdas=(1e-2,),
            epochs=25,
            seed=0,
        ),
        fit_multimax(
            tr_s,
            tr_y,
            sel_s,
            sel_y,
            n_sel_conditions=2,
            reports=[(te_s, 2)],
            lambdas=(1e-2,),
            epochs=25,
            seed=0,
        ),
        fit_rolling_mean_attention(
            tr_s,
            tr_y,
            sel_s,
            sel_y,
            n_sel_conditions=2,
            reports=[(te_s, 2)],
            lambdas=(1e-2,),
            epochs=25,
            seed=0,
        ),
        fit_ema_max(
            tr_s,
            tr_y,
            sel_s,
            sel_y,
            n_sel_conditions=2,
            reports=[(te_s, 2)],
            lambdas=(1e-2,),
            epochs=25,
            seed=0,
        ),
        fit_goodfire_rolling_max(
            tr_s,
            tr_y,
            sel_s,
            sel_y,
            n_sel_conditions=2,
            reports=[(te_s, 2)],
        ),
        fit_goodfire_cov_span(
            tr_s,
            tr_y,
            sel_s,
            sel_y,
            n_sel_conditions=2,
            reports=[(te_s, 2)],
            lambdas=(1e-2,),
            epochs=25,
            seed=0,
        ),
        fit_far_efc(
            tr_s,
            tr_y,
            sel_s,
            sel_y,
            n_sel_conditions=2,
            reports=[(te_s, 2)],
            lambdas=(1e-2,),
            epochs=25,
            seed=0,
        ),
    ]

    for fit in fits:
        assert fit.select_scores.shape == (len(sel_y), 2)
        assert fit.report_scores[0].shape == (len(te_y), 2)
        assert np.all(np.isfinite(fit.select_scores))
        assert np.all(np.isfinite(fit.report_scores[0]))
        score = float(auroc(fit.report_scores[0][:, 0], te_y))
        assert score > 0.80, f"{fit.name} achieved only {score:.3f}"


def test_far_efc_handles_single_token_sequences_without_nan() -> None:
    rng = np.random.default_rng(77)
    n_layers, n_items, d_model = 6, 20, 8
    x = rng.standard_normal((n_layers, n_items, d_model)).astype(np.float32)
    labels = np.array([i % 2 for i in range(n_items)], dtype=np.int64)
    x[:, labels == 1, 0] += 2.0
    x[:, labels == 0, 0] -= 2.0
    seqs = TokenSequences.from_single_token(x)

    fit = fit_far_efc(
        seqs,
        labels,
        seqs,
        labels,
        n_sel_conditions=1,
        lambdas=(1e-2,),
        epochs=15,
        seed=0,
    )

    assert np.all(np.isfinite(fit.select_scores))
    assert float(auroc(fit.select_scores[:, 0], labels)) > 0.85


def test_sym_matrix_sqrt_passes_gradcheck_with_repeated_eigenvalues() -> None:
    # Matrix with repeated eigenvalues (identity + rank-1 update).
    vec = torch.tensor([0.6, -0.3, 0.2, 0.5], dtype=torch.float64)
    mat = (0.1 * torch.eye(4, dtype=torch.float64) + torch.outer(vec, vec))[
        None
    ].requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda x: sym_matrix_sqrt(0.5 * (x + x.transpose(-1, -2))),
        (mat,),
        eps=1e-6,
        atol=1e-5,
    )


def test_care_enforces_orthogonality_and_recovers_invariant_direction() -> None:
    tr_s, tr_y, _, _, sel_s, sel_y, te_s, te_y = _make_synthetic_dataset(
        seed=5,
        n_layers=3,
        d_model=10,
        n_train_pairs=18,
        n_sel_pairs=10,
        n_test_pairs=12,
        n_renderings=3,
        min_len=3,
        max_len=6,
    )

    fit = fit_care(
        tr_s,
        tr_y,
        sel_s,
        sel_y,
        n_train_renderings=3,
        n_sel_conditions=2,
        reports=[(te_s, 2)],
        lambdas=(1e-2,),
        vrex_betas=(1.0,),
        epochs=40,
        seed=0,
    )

    assert fit.name == "care"
    assert fit.select_scores.shape == (len(sel_y), 2)
    assert fit.report_scores[0].shape == (len(te_y), 2)
    assert float(auroc(fit.report_scores[0][:, 0], te_y)) > 0.85
    # Verify exact orthogonality w_z^T w_0 == 0 stored in diagnostics.
    assert fit.params["max_orth_error"] < 1e-6


def test_tfidf_control_and_calibration_metrics() -> None:
    pos_texts = [
        f"wonderful brilliant joyful movie review {i}" for i in range(20)
    ]
    neg_texts = [f"terrible awful boring movie review {i}" for i in range(20)]
    train_texts = [
        x
        for pair in zip(pos_texts[:12], neg_texts[:12], strict=True)
        for x in pair
    ]
    train_labels = np.array([1, 0] * 12, dtype=np.int64)
    sel_texts = [
        x
        for pair in zip(pos_texts[12:16], neg_texts[12:16], strict=True)
        for x in pair
    ]
    sel_labels = np.array([1, 0] * 4, dtype=np.int64)
    test_texts = [
        x
        for pair in zip(pos_texts[16:], neg_texts[16:], strict=True)
        for x in pair
    ]
    test_labels = np.array([1, 0] * 4, dtype=np.int64)

    fit = fit_tfidf_control(
        train_texts,
        train_labels,
        sel_texts,
        sel_labels,
        n_sel_conditions=1,
        reports=[(test_texts, 1)],
    )

    assert fit.name == "tfidf"
    assert float(auroc(fit.report_scores[0][:, 0], test_labels)) > 0.95

    # Calibration threshold and Everest tail false positive rate checks.
    clean_neg = np.linspace(0.0, 1.0, 101)
    tau = calibrate_false_positive_threshold(clean_neg, target_rate=0.01)
    assert np.isclose(tau, 0.99, atol=1e-6)

    test_scores = np.array([1.5, 2.0, 0.5, 0.2, 0.8, 1.1])
    labels = np.array([1, 1, 1, 0, 0, 0], dtype=np.int64)
    tpr, emp_rate = true_positive_rate_at_threshold(test_scores, labels, tau)
    assert np.isclose(tpr, 2.0 / 3.0)
    assert np.isclose(emp_rate, 1.0 / 3.0)

    everest_neg = np.array([0.1, 0.5, 1.2, 1.3])
    assert np.isclose(tail_false_positive_rate(everest_neg, tau), 0.5)

    with pytest.raises(ValueError, match="target_rate"):
        calibrate_false_positive_threshold(clean_neg, target_rate=0.0)
    assert hasattr(sota_comparators, "COMPARATOR_NAMES")


def test_comparator_score_sequences_and_texts_match_reports() -> None:
    tr_s, tr_y, tr_p, tr_t, sel_s, sel_y, te_s, _ = _make_synthetic_dataset(
        seed=13,
        n_layers=6,
        d_model=10,
        n_train_pairs=12,
        n_sel_pairs=8,
        n_test_pairs=8,
        n_renderings=2,
        min_len=4,
        max_len=14,
    )
    pool_high = np.zeros((6, 8, 2, 10))
    pool_low = np.zeros_like(pool_high)
    pool_high[:, :, 0, 1] = 3.0
    pool_low[:, :, 0, 1] = -3.0
    basis = build_paired_subspace(pool_high, pool_low, np.ones(6), max_rank=2)

    builders = [
        lambda reps: fit_l2_lr(
            tr_s,
            tr_y,
            sel_s,
            sel_y,
            n_train_renderings=2,
            n_sel_conditions=2,
            basis=basis,
            reports=reps,
            lambdas=(1e-2,),
        ),
        lambda reps: fit_diff_mean(
            tr_s,
            tr_y,
            sel_s,
            sel_y,
            n_train_renderings=2,
            n_sel_conditions=2,
            reports=reps,
        ),
        lambda reps: fit_layer_mix(
            tr_s,
            tr_y,
            sel_s,
            sel_y,
            n_train_renderings=2,
            n_sel_conditions=2,
            basis=basis,
            reports=reps,
            lambdas=(1e-2,),
        ),
        lambda reps: fit_hallutracer(
            tr_s,
            tr_y,
            sel_s,
            sel_y,
            n_train_renderings=2,
            n_sel_conditions=2,
            basis=basis,
            reports=reps,
            lambdas=(1e-2,),
        ),
        lambda reps: fit_logistic_stack(
            tr_s,
            tr_y,
            tr_p,
            tr_t,
            sel_s,
            sel_y,
            n_train_renderings=2,
            n_sel_conditions=2,
            reports=reps,
            lambdas=(1e-2,),
            n_folds=3,
            fold_seed=0,
        ),
        lambda reps: fit_attention_probe(
            tr_s,
            tr_y,
            sel_s,
            sel_y,
            n_train_renderings=2,
            n_sel_conditions=2,
            reports=reps,
            lambdas=(1e-2,),
            epochs=5,
            seed=0,
        ),
        lambda reps: fit_multimax(
            tr_s,
            tr_y,
            sel_s,
            sel_y,
            n_train_renderings=2,
            n_sel_conditions=2,
            reports=reps,
            mlp_width=16,
            n_heads=3,
            lambdas=(1e-2,),
            epochs=5,
            seed=0,
        ),
        lambda reps: fit_rolling_mean_attention(
            tr_s,
            tr_y,
            sel_s,
            sel_y,
            n_train_renderings=2,
            n_sel_conditions=2,
            reports=reps,
            mlp_width=16,
            n_heads=3,
            lambdas=(1e-2,),
            epochs=5,
            seed=0,
        ),
        lambda reps: fit_ema_max(
            tr_s,
            tr_y,
            sel_s,
            sel_y,
            n_train_renderings=2,
            n_sel_conditions=2,
            reports=reps,
            lambdas=(1e-2,),
            epochs=5,
            seed=0,
        ),
        lambda reps: fit_goodfire_rolling_max(
            tr_s,
            tr_y,
            sel_s,
            sel_y,
            n_train_renderings=2,
            n_sel_conditions=2,
            reports=reps,
            lambdas=(1e-2,),
        ),
        lambda reps: fit_goodfire_cov_span(
            tr_s,
            tr_y,
            sel_s,
            sel_y,
            n_train_renderings=2,
            n_sel_conditions=2,
            reports=reps,
            rank=4,
            lambdas=(1e-2,),
            epochs=5,
            seed=0,
        ),
        lambda reps: fit_far_efc(
            tr_s,
            tr_y,
            sel_s,
            sel_y,
            n_train_renderings=2,
            n_sel_conditions=2,
            reports=reps,
            d_proj=8,
            n_factors=8,
            lambdas=(1e-2,),
            epochs=5,
            seed=0,
        ),
        lambda reps: fit_care(
            tr_s,
            tr_y,
            sel_s,
            sel_y,
            n_train_renderings=2,
            n_sel_conditions=2,
            reports=reps,
            lambdas=(1e-2,),
            vrex_betas=(1.0,),
            epochs=5,
            seed=0,
        ),
    ]

    for build in builders:
        direct = build([(te_s, 2)])
        lazy = build(())
        assert lazy.report_scores == []
        scored = lazy.score_sequences(te_s).reshape(-1, 2)
        assert np.allclose(scored, direct.report_scores[0], atol=1e-6), (
            direct.name
        )
        with pytest.raises(ValueError, match="raw texts"):
            lazy.score_texts(["sample text"])

    # Text comparator (TF-IDF) supports score_texts and rejects sequences.
    train_texts = [f"positive joyful review {i}" for i in range(10)] + [
        f"negative dull review {i}" for i in range(10)
    ]
    train_y = np.array([1] * 10 + [0] * 10, dtype=np.int64)
    sel_texts = [f"positive joyful sel {i}" for i in range(4)] + [
        f"negative dull sel {i}" for i in range(4)
    ]
    sel_y_txt = np.array([1] * 4 + [0] * 4, dtype=np.int64)
    test_texts = [f"positive joyful test {i}" for i in range(4)] + [
        f"negative dull test {i}" for i in range(4)
    ]

    tf_direct = fit_tfidf_control(
        train_texts,
        train_y,
        sel_texts,
        sel_y_txt,
        n_sel_conditions=1,
        reports=[(test_texts, 1)],
    )
    tf_lazy = fit_tfidf_control(
        train_texts,
        train_y,
        sel_texts,
        sel_y_txt,
        n_sel_conditions=1,
        reports=(),
    )
    assert np.allclose(
        tf_lazy.score_texts(test_texts).reshape(-1, 1),
        tf_direct.report_scores[0],
        atol=1e-12,
    )
    with pytest.raises(ValueError, match="token sequences"):
        tf_lazy.score_sequences(te_s)


def test_neural_comparators_chunked_grad_accumulation_matches_full_batch() -> (
    None
):
    tr_s, tr_y, _, _, sel_s, sel_y, te_s, _ = _make_synthetic_dataset(
        seed=29,
        n_layers=6,
        d_model=10,
        n_train_pairs=10,
        n_sel_pairs=6,
        n_test_pairs=6,
        n_renderings=1,
        min_len=4,
        max_len=14,
    )

    neural_builders = [
        lambda chunk_sz: fit_attention_probe(
            tr_s,
            tr_y,
            sel_s,
            sel_y,
            n_sel_conditions=2,
            reports=[(te_s, 2)],
            lambdas=(1e-2,),
            epochs=10,
            seed=7,
            chunk_size=chunk_sz,
        ),
        lambda chunk_sz: fit_multimax(
            tr_s,
            tr_y,
            sel_s,
            sel_y,
            n_sel_conditions=2,
            reports=[(te_s, 2)],
            mlp_width=16,
            n_heads=3,
            lambdas=(1e-2,),
            epochs=10,
            seed=7,
            chunk_size=chunk_sz,
        ),
        lambda chunk_sz: fit_rolling_mean_attention(
            tr_s,
            tr_y,
            sel_s,
            sel_y,
            n_sel_conditions=2,
            reports=[(te_s, 2)],
            mlp_width=16,
            n_heads=3,
            lambdas=(1e-2,),
            epochs=10,
            seed=7,
            chunk_size=chunk_sz,
        ),
        lambda chunk_sz: fit_ema_max(
            tr_s,
            tr_y,
            sel_s,
            sel_y,
            n_sel_conditions=2,
            reports=[(te_s, 2)],
            lambdas=(1e-2,),
            epochs=10,
            seed=7,
            chunk_size=chunk_sz,
        ),
        lambda chunk_sz: fit_goodfire_cov_span(
            tr_s,
            tr_y,
            sel_s,
            sel_y,
            n_sel_conditions=2,
            reports=[(te_s, 2)],
            rank=4,
            lambdas=(1e-2,),
            epochs=10,
            seed=7,
            chunk_size=chunk_sz,
        ),
        lambda chunk_sz: fit_far_efc(
            tr_s,
            tr_y,
            sel_s,
            sel_y,
            n_sel_conditions=2,
            reports=[(te_s, 2)],
            d_proj=8,
            n_factors=8,
            lambdas=(1e-2,),
            epochs=10,
            seed=7,
            chunk_size=chunk_sz,
        ),
    ]

    for build in neural_builders:
        fit_small = build(3)
        fit_full = build(1000)
        assert np.allclose(
            fit_small.select_scores, fit_full.select_scores, atol=1e-4
        ), fit_full.name
        assert np.allclose(
            fit_small.report_scores[0], fit_full.report_scores[0], atol=1e-4
        ), fit_full.name
        assert np.allclose(
            fit_small.score_sequences(te_s).reshape(-1, 2),
            fit_full.report_scores[0],
            atol=1e-4,
        ), fit_full.name


def test_inplace_standardize_and_project_match_reference() -> None:
    tr_s, _, _, _, sel_s, _, _, _ = _make_synthetic_dataset(
        seed=31,
        n_layers=6,
        d_model=10,
        n_train_pairs=10,
        n_sel_pairs=6,
        n_test_pairs=4,
        n_renderings=2,
        min_len=3,
        max_len=8,
    )
    std = fit_layer_standardizer(tr_s, np.arange(0, tr_s.n_items, 2))
    raw_last = tr_s.last_tokens()
    ref_std = std.transform_array(raw_last)

    buf_std = raw_last.copy()
    got_std = sota_comparators._transform_array_inplace(std, buf_std)
    assert got_std is buf_std
    np.testing.assert_allclose(got_std, ref_std, atol=1e-12, rtol=1e-12)

    pool_high = np.zeros((6, 8, 2, 10))
    pool_low = np.zeros_like(pool_high)
    pool_high[:, :, 0, 1] = 3.0
    pool_low[:, :, 0, 1] = -3.0
    basis = build_paired_subspace(pool_high, pool_low, np.ones(6), max_rank=2)
    ref_proj = basis.project_array(ref_std)

    buf_proj = ref_std.copy()
    got_proj = sota_comparators._project_array_inplace(basis, buf_proj)
    assert got_proj is buf_proj
    np.testing.assert_allclose(got_proj, ref_proj, atol=1e-12, rtol=1e-12)

    empty_basis = OrthogonalBasis.empty(6, 10)
    buf_empty = ref_std.copy()
    got_empty = sota_comparators._project_array_inplace(empty_basis, buf_empty)
    assert got_empty is buf_empty
    np.testing.assert_allclose(got_empty, ref_std, atol=1e-12, rtol=1e-12)

    with pytest.raises(ValueError, match="float64"):
        sota_comparators._transform_array_inplace(
            std,
            tr_s.last_tokens_f32(),  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="float64"):
        sota_comparators._project_array_inplace(
            basis,
            tr_s.last_tokens_f32(),  # type: ignore[arg-type]
        )

    std_no_raw, raw_none, tr_std, sel_std = (
        sota_comparators._standardize_last_tokens(
            tr_s, sel_s, 2, return_raw=False
        )
    )
    assert raw_none is None
    np.testing.assert_allclose(
        tr_std, std_no_raw.transform_array(tr_s.last_tokens()), atol=1e-12
    )
    np.testing.assert_allclose(
        sel_std, std_no_raw.transform_array(sel_s.last_tokens()), atol=1e-12
    )

    _, raw_none_b, tr_proj, sel_proj = (
        sota_comparators._standardize_last_tokens(
            tr_s, sel_s, 2, basis=basis, return_raw=False
        )
    )
    assert raw_none_b is None
    np.testing.assert_allclose(tr_proj, ref_proj, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(
        sel_proj,
        basis.project_array(std_no_raw.transform_array(sel_s.last_tokens())),
        atol=1e-12,
        rtol=1e-12,
    )

    std_raw, raw_f32, tr_from_raw, sel_from_raw = (
        sota_comparators._standardize_last_tokens(
            tr_s, sel_s, 2, basis=basis, return_raw=True
        )
    )
    assert raw_f32 is not None
    assert raw_f32.dtype == np.float32
    np.testing.assert_array_equal(raw_f32, tr_s.last_tokens_f32())
    np.testing.assert_allclose(
        tr_from_raw,
        basis.project_array(std_raw.transform_array(raw_f32)),
        atol=1e-12,
        rtol=1e-12,
    )
    np.testing.assert_allclose(sel_from_raw, sel_proj, atol=1e-12, rtol=1e-12)


def test_logistic_stack_layer_chunk_parity_and_validation() -> None:
    tr_s, tr_y, tr_p, tr_t, sel_s, sel_y, test_s, _ = _make_synthetic_dataset(
        seed=37,
        n_layers=6,
        d_model=10,
        n_train_pairs=12,
        n_sel_pairs=8,
        n_test_pairs=8,
        n_renderings=2,
        min_len=4,
        max_len=10,
    )
    fit_chunk1 = fit_logistic_stack(
        tr_s,
        tr_y,
        tr_p,
        tr_t,
        sel_s,
        sel_y,
        n_train_renderings=2,
        n_sel_conditions=2,
        reports=[(test_s, 2)],
        lambdas=(1e-2, 1e-1),
        n_folds=3,
        fold_seed=0,
        layer_chunk=1,
    )
    fit_all = fit_logistic_stack(
        tr_s,
        tr_y,
        tr_p,
        tr_t,
        sel_s,
        sel_y,
        n_train_renderings=2,
        n_sel_conditions=2,
        reports=[(test_s, 2)],
        lambdas=(1e-2, 1e-1),
        n_folds=3,
        fold_seed=0,
        layer_chunk=6,
    )
    fit_auto = fit_logistic_stack(
        tr_s,
        tr_y,
        tr_p,
        tr_t,
        sel_s,
        sel_y,
        n_train_renderings=2,
        n_sel_conditions=2,
        reports=[(test_s, 2)],
        lambdas=(1e-2, 1e-1),
        n_folds=3,
        fold_seed=0,
    )
    for cand in (fit_chunk1, fit_auto):
        assert cand.params == fit_all.params
        np.testing.assert_allclose(
            cand.criterion, fit_all.criterion, atol=1e-12, rtol=1e-12
        )
        np.testing.assert_allclose(
            cand.select_scores, fit_all.select_scores, atol=1e-12, rtol=1e-12
        )
        np.testing.assert_allclose(
            cand.report_scores[0],
            fit_all.report_scores[0],
            atol=1e-12,
            rtol=1e-12,
        )
        assert cand.layer_weights is not None
        assert fit_all.layer_weights is not None
        np.testing.assert_allclose(
            cand.layer_weights, fit_all.layer_weights, atol=1e-12, rtol=1e-12
        )
        np.testing.assert_allclose(
            cand.score_sequences(test_s),
            fit_all.score_sequences(test_s),
            atol=1e-12,
            rtol=1e-12,
        )

    with pytest.raises(ValueError, match="layer_chunk"):
        fit_logistic_stack(
            tr_s,
            tr_y,
            tr_p,
            tr_t,
            sel_s,
            sel_y,
            n_train_renderings=2,
            n_sel_conditions=2,
            lambdas=(1e-2,),
            n_folds=3,
            fold_seed=0,
            layer_chunk=0,
        )


def test_fit_ema_max_batches_all_lambdas_in_one_pass_and_matches_single_lambda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tr_s, tr_y, _, _, sel_s, sel_y, te_s, _ = _make_synthetic_dataset(
        seed=43,
        n_layers=4,
        d_model=8,
        n_train_pairs=10,
        n_sel_pairs=6,
        n_test_pairs=6,
        n_renderings=2,
        min_len=4,
        max_len=14,
    )
    lambdas = (1e-3, 1e-2, 1e-1)
    chunk_size = 12
    epochs = 6
    n_chunks = (tr_s.n_items + chunk_size - 1) // chunk_size

    singles = [
        fit_ema_max(
            tr_s,
            tr_y,
            sel_s,
            sel_y,
            n_train_renderings=2,
            n_sel_conditions=2,
            reports=[(te_s, 2)],
            lambdas=(lam,),
            epochs=epochs,
            chunk_size=chunk_size,
        )
        for lam in lambdas
    ]
    best_single = singles[0]
    for cand in singles[1:]:
        c_lam = float(cand.params["lambda"])
        b_lam = float(best_single.params["lambda"])
        if (cand.criterion > best_single.criterion + 1e-12) or (
            abs(cand.criterion - best_single.criterion) <= 1e-12
            and c_lam > b_lam + 1e-12
        ):
            best_single = cand

    orig_pad = sota_comparators._pad_selected_layers_chunk
    chunk_calls = 0

    def spy_pad(*args: object, **kwargs: object) -> object:
        nonlocal chunk_calls
        chunk_calls += 1
        return orig_pad(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(sota_comparators, "_pad_selected_layers_chunk", spy_pad)
    batched = fit_ema_max(
        tr_s,
        tr_y,
        sel_s,
        sel_y,
        n_train_renderings=2,
        n_sel_conditions=2,
        reports=[(te_s, 2)],
        lambdas=lambdas,
        epochs=epochs,
        chunk_size=chunk_size,
    )

    assert chunk_calls == n_chunks
    assert batched.params == best_single.params
    assert batched.criterion == pytest.approx(best_single.criterion, abs=1e-12)
    np.testing.assert_allclose(
        batched.select_scores, best_single.select_scores, atol=1e-12, rtol=1e-12
    )
    np.testing.assert_allclose(
        batched.report_scores[0],
        best_single.report_scores[0],
        atol=1e-12,
        rtol=1e-12,
    )
    assert batched.layer_weights is not None
    assert best_single.layer_weights is not None
    np.testing.assert_allclose(
        batched.layer_weights, best_single.layer_weights, atol=1e-12, rtol=1e-12
    )

    # Single-batch fast path (n_items <= chunk_size) also matches single-lambda.
    chunk_calls = 0
    batched_full = fit_ema_max(
        tr_s,
        tr_y,
        sel_s,
        sel_y,
        n_train_renderings=2,
        n_sel_conditions=2,
        reports=[(te_s, 2)],
        lambdas=lambdas,
        epochs=epochs,
        chunk_size=1000,
    )
    assert chunk_calls == 1
    singles_full = [
        fit_ema_max(
            tr_s,
            tr_y,
            sel_s,
            sel_y,
            n_train_renderings=2,
            n_sel_conditions=2,
            reports=[(te_s, 2)],
            lambdas=(lam,),
            epochs=epochs,
            chunk_size=1000,
        )
        for lam in lambdas
    ]
    best_full = singles_full[0]
    for cand in singles_full[1:]:
        if (cand.criterion > best_full.criterion + 1e-12) or (
            abs(cand.criterion - best_full.criterion) <= 1e-12
            and float(cand.params["lambda"])
            > float(best_full.params["lambda"]) + 1e-12
        ):
            best_full = cand
    assert batched_full.params == best_full.params
    np.testing.assert_allclose(
        batched_full.select_scores,
        best_full.select_scores,
        atol=1e-12,
        rtol=1e-12,
    )


@pytest.mark.parametrize("reader", [fit_ema_max, fit_goodfire_rolling_max])
def test_token_scoring_reuses_one_conversion_buffer_per_pass(
    reader: Callable[..., sota_comparators.ComparatorFit],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tr_s, tr_y, _, _, sel_s, sel_y, te_s, _ = _make_synthetic_dataset(
        seed=45,
        n_layers=3,
        d_model=8,
        n_train_pairs=8,
        n_sel_pairs=6,
        n_test_pairs=6,
        n_renderings=2,
        min_len=4,
        max_len=14,
    )
    monkeypatch.setattr(sota_comparators, "SCORE_CHUNK_ITEMS", 5)
    kwargs: dict[str, Any] = {
        "n_train_renderings": 2,
        "n_sel_conditions": 2,
        "reports": [(te_s, 2)],
        "lambdas": (1e-2, 1e-1),
    }
    if reader is fit_ema_max:
        kwargs |= {"epochs": 2, "chunk_size": 6}
    scratch = sota_comparators.Float64Scratch
    real_load = scratch.load
    loads: list[tuple[Any, Any, int]] = []

    def spy_load(self: Any, data: Any, layer: int, selector: Any) -> Any:
        loads.append((self, data, layer))
        return real_load(self, data, layer, selector)

    def fresh_load(self: Any, data: Any, layer: int, selector: Any) -> Any:
        return np.array(data[layer, selector, :], dtype=np.float64)

    monkeypatch.setattr(scratch, "load", spy_load)
    got = reader(tr_s, tr_y, sel_s, sel_y, **kwargs)
    monkeypatch.setattr(scratch, "load", fresh_load)
    ref = reader(tr_s, tr_y, sel_s, sel_y, **kwargs)

    for seqs in (sel_s, te_s):
        n_chunks = -(-seqs.n_items // 5)
        assert n_chunks > 1
        mine = [(buf, layer) for buf, data, layer in loads if data is seqs.data]
        layers = {layer for _, layer in mine}
        # Goodfire predicts from its best layer alone.
        n_layers = 1 if seqs is te_s and reader is not fit_ema_max else 3
        assert len(layers) == n_layers
        assert len(mine) == n_chunks * n_layers
        assert len({id(buf) for buf, _ in mine}) == 1
    assert np.array_equal(got.select_scores, ref.select_scores)
    assert np.array_equal(got.report_scores[0], ref.report_scores[0])
    assert got.params == ref.params


def test_fit_ema_max_streaming_chunk_loader_matches_train_seqs() -> None:
    tr_s, tr_y, _, _, sel_s, sel_y, te_s, _ = _make_synthetic_dataset(
        seed=47,
        n_layers=4,
        d_model=8,
        n_train_pairs=10,
        n_sel_pairs=6,
        n_test_pairs=6,
        n_renderings=2,
        min_len=4,
        max_len=14,
    )
    lambdas = (1e-3, 1e-2, 1e-1)
    chunk_size = 12
    epochs = 6
    n_chunks = (tr_s.n_items + chunk_size - 1) // chunk_size
    std = fit_layer_standardizer(tr_s, np.arange(0, tr_s.n_items, 2))
    ref = fit_ema_max(
        tr_s,
        tr_y,
        sel_s,
        sel_y,
        n_train_renderings=2,
        n_sel_conditions=2,
        reports=[(te_s, 2)],
        lambdas=lambdas,
        epochs=epochs,
        chunk_size=chunk_size,
    )

    loader_calls = 0

    def raw_chunk_loader(
        start: int, end: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        nonlocal loader_calls
        loader_calls += 1
        n_chunk = end - start
        lengths = tr_s.offsets[start + 1 : end + 1] - tr_s.offsets[start:end]
        t_max = int(lengths.max())
        x_np = np.zeros(
            (n_chunk, t_max, tr_s.n_layers * tr_s.d_model), dtype=np.float32
        )
        m_np = np.zeros((n_chunk, t_max), dtype=bool)
        tok_a = int(tr_s.offsets[start])
        tok_b = int(tr_s.offsets[end])
        for layer_i in range(tr_s.n_layers):
            c0 = layer_i * tr_s.d_model
            c1 = c0 + tr_s.d_model
            layer_slice = tr_s.data[layer_i, tok_a:tok_b, :]
            for i in range(n_chunk):
                a = int(tr_s.offsets[start + i]) - tok_a
                b = int(tr_s.offsets[start + i + 1]) - tok_a
                x_np[i, : b - a, c0:c1] = layer_slice[a:b]
                if layer_i == 0:
                    m_np[i, : b - a] = True
        return (
            torch.as_tensor(x_np, dtype=torch.float32),
            torch.as_tensor(m_np, dtype=torch.bool),
            torch.as_tensor(lengths, dtype=torch.int64),
        )

    streamed = fit_ema_max(
        None,
        tr_y,
        sel_s,
        sel_y,
        n_train_renderings=2,
        n_sel_conditions=2,
        reports=[(te_s, 2)],
        lambdas=lambdas,
        epochs=epochs,
        chunk_size=chunk_size,
        standardizer=std,
        train_chunk_loader=raw_chunk_loader,
    )

    assert loader_calls == n_chunks
    assert streamed.params == ref.params
    assert streamed.criterion == pytest.approx(ref.criterion, abs=1e-12)
    np.testing.assert_allclose(
        streamed.select_scores, ref.select_scores, atol=1e-12, rtol=1e-12
    )
    np.testing.assert_allclose(
        streamed.report_scores[0], ref.report_scores[0], atol=1e-12, rtol=1e-12
    )
    assert streamed.layer_weights is not None
    assert ref.layer_weights is not None
    np.testing.assert_allclose(
        streamed.layer_weights, ref.layer_weights, atol=1e-12, rtol=1e-12
    )

    with pytest.raises(ValueError, match=r"train_seqs|train_chunk_loader"):
        fit_ema_max(
            None,
            tr_y,
            sel_s,
            sel_y,
            n_train_renderings=2,
            n_sel_conditions=2,
        )


def test_anchor_comparators_single_token_with_precomputed_std() -> None:
    tr_s, tr_y, tr_p, tr_t, sel_s, sel_y, te_s, _ = _make_synthetic_dataset(
        seed=53,
        n_layers=6,
        d_model=10,
        n_train_pairs=12,
        n_sel_pairs=8,
        n_test_pairs=8,
        n_renderings=2,
        min_len=4,
        max_len=12,
    )
    std = fit_layer_standardizer(tr_s, np.arange(0, tr_s.n_items, 2))
    last_only = TokenSequences.from_single_token(tr_s.last_tokens_f32())

    from tomography.reading import multireadout as mr
    from tomography.reading.invariance import pair_matrix

    folds = mr.cluster_pair_folds(pair_matrix(tr_p), tr_t, n_folds=3, seed=11)
    fold_stds = [fit_layer_standardizer(tr_s, fit_t * 2) for fit_t, _ in folds]

    pairs_to_check = [
        (
            fit_l2_lr(
                tr_s,
                tr_y,
                sel_s,
                sel_y,
                n_train_renderings=2,
                n_sel_conditions=2,
                reports=[(te_s, 2)],
                lambdas=(1e-2, 1e-1),
            ),
            fit_l2_lr(
                last_only,
                tr_y,
                sel_s,
                sel_y,
                n_train_renderings=2,
                n_sel_conditions=2,
                reports=[(te_s, 2)],
                lambdas=(1e-2, 1e-1),
                standardizer=std,
            ),
        ),
        (
            fit_diff_mean(
                tr_s,
                tr_y,
                sel_s,
                sel_y,
                n_train_renderings=2,
                n_sel_conditions=2,
                reports=[(te_s, 2)],
            ),
            fit_diff_mean(
                last_only,
                tr_y,
                sel_s,
                sel_y,
                n_train_renderings=2,
                n_sel_conditions=2,
                reports=[(te_s, 2)],
                standardizer=std,
            ),
        ),
        (
            fit_layer_mix(
                tr_s,
                tr_y,
                sel_s,
                sel_y,
                n_train_renderings=2,
                n_sel_conditions=2,
                reports=[(te_s, 2)],
                lambdas=(1e-2, 1e-1),
            ),
            fit_layer_mix(
                last_only,
                tr_y,
                sel_s,
                sel_y,
                n_train_renderings=2,
                n_sel_conditions=2,
                reports=[(te_s, 2)],
                lambdas=(1e-2, 1e-1),
                standardizer=std,
            ),
        ),
        (
            fit_hallutracer(
                tr_s,
                tr_y,
                sel_s,
                sel_y,
                n_train_renderings=2,
                n_sel_conditions=2,
                reports=[(te_s, 2)],
                lambdas=(1e-2, 1e-1),
            ),
            fit_hallutracer(
                last_only,
                tr_y,
                sel_s,
                sel_y,
                n_train_renderings=2,
                n_sel_conditions=2,
                reports=[(te_s, 2)],
                lambdas=(1e-2, 1e-1),
                standardizer=std,
            ),
        ),
        (
            fit_logistic_stack(
                tr_s,
                tr_y,
                tr_p,
                tr_t,
                sel_s,
                sel_y,
                n_train_renderings=2,
                n_sel_conditions=2,
                reports=[(te_s, 2)],
                lambdas=(1e-2, 1e-1),
                n_folds=3,
                fold_seed=11,
            ),
            fit_logistic_stack(
                last_only,
                tr_y,
                tr_p,
                tr_t,
                sel_s,
                sel_y,
                n_train_renderings=2,
                n_sel_conditions=2,
                reports=[(te_s, 2)],
                lambdas=(1e-2, 1e-1),
                n_folds=3,
                fold_seed=11,
                standardizer=std,
                fold_standardizers=fold_stds,
            ),
        ),
        (
            fit_care(
                tr_s,
                tr_y,
                sel_s,
                sel_y,
                n_train_renderings=2,
                n_sel_conditions=2,
                reports=[(te_s, 2)],
                lambdas=(1e-2,),
                vrex_betas=(1.0,),
                epochs=5,
                seed=7,
            ),
            fit_care(
                last_only,
                tr_y,
                sel_s,
                sel_y,
                n_train_renderings=2,
                n_sel_conditions=2,
                reports=[(te_s, 2)],
                lambdas=(1e-2,),
                vrex_betas=(1.0,),
                epochs=5,
                seed=7,
                standardizer=std,
            ),
        ),
    ]

    for ref, got in pairs_to_check:
        assert got.params == ref.params, ref.name
        assert got.criterion == pytest.approx(ref.criterion, abs=1e-12), (
            ref.name
        )
        np.testing.assert_allclose(
            got.select_scores, ref.select_scores, atol=1e-12, rtol=1e-12
        )
        np.testing.assert_allclose(
            got.report_scores[0], ref.report_scores[0], atol=1e-12, rtol=1e-12
        )
        np.testing.assert_allclose(
            got.score_sequences(te_s),
            ref.score_sequences(te_s),
            atol=1e-12,
            rtol=1e-12,
        )


def test_single_layer_poolers_layer_offset_shards_match_monolithic() -> None:
    tr_s, tr_y, _, _, sel_s, sel_y, te_s, _ = _make_synthetic_dataset(
        seed=59,
        n_layers=6,
        d_model=8,
        n_train_pairs=10,
        n_sel_pairs=6,
        n_test_pairs=6,
        n_renderings=2,
        min_len=4,
        max_len=14,
    )
    shards = ((0, 2), (2, 4), (4, 6))
    std_full = fit_layer_standardizer(tr_s, np.arange(0, tr_s.n_items, 2))

    builders = [
        (
            "attention_probe",
            lambda sq, lo, sd: fit_attention_probe(
                sq,
                tr_y,
                sel_s,
                sel_y,
                n_train_renderings=2,
                n_sel_conditions=2,
                reports=[(te_s, 2)],
                lambdas=(1e-2, 1e-1),
                epochs=5,
                seed=7,
                layer_offset=lo,
                standardizer=sd,
            ),
        ),
        (
            "multimax",
            lambda sq, lo, sd: fit_multimax(
                sq,
                tr_y,
                sel_s,
                sel_y,
                n_train_renderings=2,
                n_sel_conditions=2,
                reports=[(te_s, 2)],
                mlp_width=12,
                n_heads=3,
                lambdas=(1e-2, 1e-1),
                epochs=5,
                seed=7,
                layer_offset=lo,
                standardizer=sd,
            ),
        ),
        (
            "rolling_mean_attention",
            lambda sq, lo, sd: fit_rolling_mean_attention(
                sq,
                tr_y,
                sel_s,
                sel_y,
                n_train_renderings=2,
                n_sel_conditions=2,
                reports=[(te_s, 2)],
                mlp_width=12,
                n_heads=3,
                lambdas=(1e-2, 1e-1),
                epochs=5,
                seed=7,
                layer_offset=lo,
                standardizer=sd,
            ),
        ),
        (
            "goodfire_rolling_max",
            lambda sq, lo, sd: fit_goodfire_rolling_max(
                sq,
                tr_y,
                sel_s,
                sel_y,
                n_train_renderings=2,
                n_sel_conditions=2,
                reports=[(te_s, 2)],
                lambdas=(1e-2, 1e-1),
                layer_offset=lo,
                standardizer=sd,
            ),
        ),
        (
            "goodfire_cov_span",
            lambda sq, lo, sd: fit_goodfire_cov_span(
                sq,
                tr_y,
                sel_s,
                sel_y,
                n_train_renderings=2,
                n_sel_conditions=2,
                reports=[(te_s, 2)],
                rank=4,
                lambdas=(1e-2, 1e-1),
                epochs=5,
                seed=7,
                layer_offset=lo,
                standardizer=sd,
            ),
        ),
    ]

    for name, fn_build in builders:
        ref = fn_build(tr_s, 0, None)
        shard_fits = []
        for l0, l1 in shards:
            shard_sq = TokenSequences(
                data=tr_s.data[l0:l1], offsets=tr_s.offsets
            )
            shard_std = sota_comparators.LayerStandardizer(
                mean=std_full.mean[l0:l1], rms=std_full.rms[l0:l1]
            )
            shard_fits.append(fn_build(shard_sq, l0, shard_std))
        merged = sota_comparators.merge_single_layer_fits(shard_fits)

        assert merged.params == ref.params, name
        assert merged.criterion == pytest.approx(ref.criterion, abs=1e-12), name
        np.testing.assert_allclose(
            merged.select_scores, ref.select_scores, atol=1e-12, rtol=1e-12
        )
        np.testing.assert_allclose(
            merged.report_scores[0],
            ref.report_scores[0],
            atol=1e-12,
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            merged.score_sequences(te_s),
            ref.score_sequences(te_s),
            atol=1e-12,
            rtol=1e-12,
        )


def test_fit_far_efc_train_layer_ids_subset_matches_monolithic() -> None:
    tr_s, tr_y, _, _, sel_s, sel_y, te_s, _ = _make_synthetic_dataset(
        seed=61,
        n_layers=10,
        d_model=8,
        n_train_pairs=10,
        n_sel_pairs=6,
        n_test_pairs=6,
        n_renderings=2,
        min_len=4,
        max_len=14,
    )
    efc_layers = sota_comparators._efc_layer_indices(10)
    assert len(efc_layers) == 6

    ref = fit_far_efc(
        tr_s,
        tr_y,
        sel_s,
        sel_y,
        n_train_renderings=2,
        n_sel_conditions=2,
        reports=[(te_s, 2)],
        d_proj=8,
        n_factors=8,
        lambdas=(1e-2, 1e-1),
        epochs=5,
        seed=13,
    )
    tr_sub = TokenSequences(
        data=tr_s.data[list(efc_layers)], offsets=tr_s.offsets
    )
    got = fit_far_efc(
        tr_sub,
        tr_y,
        sel_s,
        sel_y,
        n_train_renderings=2,
        n_sel_conditions=2,
        reports=[(te_s, 2)],
        d_proj=8,
        n_factors=8,
        lambdas=(1e-2, 1e-1),
        epochs=5,
        seed=13,
        train_layer_ids=efc_layers,
    )

    assert got.params == ref.params
    assert got.params["layers"] == list(efc_layers)
    assert got.criterion == pytest.approx(ref.criterion, abs=1e-12)
    np.testing.assert_allclose(
        got.select_scores, ref.select_scores, atol=1e-12, rtol=1e-12
    )
    np.testing.assert_allclose(
        got.report_scores[0], ref.report_scores[0], atol=1e-12, rtol=1e-12
    )
    np.testing.assert_allclose(
        got.score_sequences(te_s),
        ref.score_sequences(te_s),
        atol=1e-12,
        rtol=1e-12,
    )


def test_sharded_comparator_api_validation_errors() -> None:
    tr_s, tr_y, tr_p, tr_t, sel_s, sel_y, _, _ = _make_synthetic_dataset(
        seed=73,
        n_layers=4,
        d_model=8,
        n_train_pairs=8,
        n_sel_pairs=4,
        n_test_pairs=4,
        n_renderings=2,
        min_len=4,
        max_len=10,
    )
    with pytest.raises(ValueError, match="layer_offset"):
        sota_comparators._validate_layer_offset(-1, 2, 4)
    with pytest.raises(ValueError, match="exceeds"):
        sota_comparators._validate_layer_offset(3, 2, 4)

    clean_idx = np.arange(0, tr_s.n_items, 2, dtype=np.int64)
    std_full = fit_layer_standardizer(tr_s, clean_idx)
    with pytest.raises(ValueError, match="fold_standardizers length"):
        fit_logistic_stack(
            tr_s,
            tr_y,
            tr_p,
            tr_t,
            sel_s,
            sel_y,
            n_train_renderings=2,
            n_sel_conditions=2,
            lambdas=(1e-2,),
            n_folds=3,
            fold_seed=0,
            standardizer=std_full,
            fold_standardizers=[std_full],
        )

    with pytest.raises(ValueError, match="train_chunk_loader and standardizer"):
        fit_ema_max(
            None,
            tr_y,
            sel_s,
            sel_y,
            n_train_renderings=2,
            n_sel_conditions=2,
            lambdas=(1e-2,),
            epochs=1,
            standardizer=std_full,
            train_chunk_loader=None,
        )
    with pytest.raises(ValueError, match="train_chunk_loader and standardizer"):
        fit_ema_max(
            None,
            tr_y,
            sel_s,
            sel_y,
            n_train_renderings=2,
            n_sel_conditions=2,
            lambdas=(1e-2,),
            epochs=1,
            standardizer=None,
            train_chunk_loader=lambda a, b: (
                torch.zeros((b - a, 4, 32), dtype=torch.float32),
                torch.ones((b - a, 4), dtype=torch.bool),
                torch.full((b - a,), 4, dtype=torch.int64),
            ),
        )


def _loop_pad_selected_layers_reference(
    seqs: TokenSequences,
    layer_indices: tuple[int, ...],
    start: int,
    end: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d_model = seqs.d_model
    lengths = seqs.offsets[start + 1 : end + 1] - seqs.offsets[start:end]
    t_max = int(lengths.max())
    x_np = np.zeros(
        (end - start, t_max, len(layer_indices) * d_model), dtype=np.float32
    )
    mask_np = np.zeros((end - start, t_max), dtype=bool)
    tok_a = int(seqs.offsets[start])
    for j, layer in enumerate(layer_indices):
        layer_slice = seqs.data[layer, tok_a : int(seqs.offsets[end]), :]
        for i in range(end - start):
            a = int(seqs.offsets[start + i]) - tok_a
            b = int(seqs.offsets[start + i + 1]) - tok_a
            x_np[i, : b - a, j * d_model : (j + 1) * d_model] = layer_slice[a:b]
            if j == 0:
                mask_np[i, : b - a] = True
    return x_np, mask_np, lengths


def test_pad_chunk_helpers_match_per_sequence_loop_reference() -> None:
    tr_s, _, _, _, _, _, _, _ = _make_synthetic_dataset(
        seed=59,
        n_layers=4,
        d_model=7,
        n_train_pairs=9,
        n_sel_pairs=2,
        n_test_pairs=2,
        min_len=1,
        max_len=13,
    )
    lengths_all = np.diff(tr_s.offsets)
    assert lengths_all.min() < lengths_all.max()
    dev = torch.device("cpu")
    rng = np.random.default_rng(3)
    std = fit_layer_standardizer(tr_s, np.arange(tr_s.n_items))
    layer_sel = (3, 0, 2)
    mean_cat, inv_rms_cat = sota_comparators._selected_std_vectors(
        std, layer_sel, tr_s.d_model, dev
    )

    def assert_matches_reference(
        got: sota_comparators.ChunkTensors,
        layers: tuple[int, ...],
        start: int,
        end: int,
        mean: torch.Tensor,
        inv_rms: torch.Tensor,
    ) -> None:
        x_ref, m_ref, l_ref = _loop_pad_selected_layers_reference(
            tr_s, layers, start, end
        )
        x_ref_t = torch.as_tensor(x_ref)
        m_ref_t = torch.as_tensor(m_ref)
        x_ref_t.sub_(mean).mul_(inv_rms)
        x_ref_t.masked_fill_(~m_ref_t.unsqueeze(-1), 0.0)
        x_t, m_t, l_t = got
        assert x_t.dtype == torch.float32
        assert m_t.dtype == torch.bool
        assert l_t.dtype == torch.int64
        assert torch.equal(x_t, x_ref_t)
        assert torch.equal(m_t, m_ref_t)
        assert torch.equal(l_t, torch.as_tensor(l_ref, dtype=torch.int64))

    for start, end in ((0, tr_s.n_items), (0, 1), (2, 9), (5, 6), (11, 18)):
        for layer in range(tr_s.n_layers):
            mean_t = torch.as_tensor(
                rng.standard_normal(tr_s.d_model).astype(np.float32)
            )
            inv_rms_t = torch.tensor(1.7, dtype=torch.float32)
            got = sota_comparators._pad_single_layer_chunk(
                tr_s, layer, start, end, mean_t, inv_rms_t, dev
            )
            assert_matches_reference(
                got, (layer,), start, end, mean_t, inv_rms_t
            )
        got = sota_comparators._pad_selected_layers_chunk(
            tr_s, layer_sel, start, end, mean_cat, inv_rms_cat, dev
        )
        assert_matches_reference(
            got, layer_sel, start, end, mean_cat, inv_rms_cat
        )


def _train_spy_linear_probe(
    budget: int | None,
    monkeypatch: pytest.MonkeyPatch,
    *,
    epochs: int = 4,
    chunk_size: int = 3,
) -> tuple[dict[tuple[int, int], int], list[torch.Tensor], int]:
    tr_s, tr_y, _, _, _, _, _, _ = _make_synthetic_dataset(
        seed=53,
        n_layers=2,
        d_model=5,
        n_train_pairs=5,
        n_sel_pairs=2,
        n_test_pairs=2,
        min_len=2,
        max_len=9,
    )
    if budget is not None:
        monkeypatch.setattr(sota_comparators, "PROBE_CHUNK_CACHE_BYTES", budget)
    dev = torch.device("cpu")
    mean_t = torch.zeros(tr_s.d_model, dtype=torch.float32)
    inv_rms_t = torch.tensor(1.0, dtype=torch.float32)
    calls: dict[tuple[int, int], int] = {}

    def loader(start: int, end: int) -> sota_comparators.ChunkTensors:
        calls[(start, end)] = calls.get((start, end), 0) + 1
        return sota_comparators._pad_single_layer_chunk(
            tr_s, 1, start, end, mean_t, inv_rms_t, dev
        )

    first = sota_comparators._pad_single_layer_chunk(
        tr_s, 1, 0, chunk_size, mean_t, inv_rms_t, dev
    )
    first_bytes = sum(t.nbytes for t in first)

    w = torch.zeros(tr_s.d_model, dtype=torch.float32, requires_grad=True)
    b = torch.zeros((), dtype=torch.float32, requires_grad=True)

    def forward(
        x: torch.Tensor, mask: torch.Tensor, lengths: torch.Tensor
    ) -> torch.Tensor:
        tok = torch.matmul(x, w) * mask.to(x.dtype)
        return tok.sum(dim=-1) / lengths.to(x.dtype) + b

    y_t = torch.as_tensor(tr_y, dtype=torch.float32)
    sota_comparators._train_torch_probe_chunked(
        tr_s.n_items,
        chunk_size,
        sota_comparators._EpochChunkCache(loader),
        forward,
        (w, b),
        y_t,
        1e-2,
        epochs=epochs,
        lr=5e-2,
        l2_params=(w,),
    )
    return calls, [w.detach().clone(), b.detach().clone()], first_bytes


def test_epoch_chunk_cache_loads_each_training_chunk_once_under_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    epochs = 4
    chunk_size = 3
    n_items = 10
    expected_keys = {
        (a, min(a + chunk_size, n_items)) for a in range(0, n_items, chunk_size)
    }

    cached_calls, cached_params, first_bytes = _train_spy_linear_probe(
        None, monkeypatch, epochs=epochs, chunk_size=chunk_size
    )
    assert set(cached_calls) == expected_keys
    assert all(n == 1 for n in cached_calls.values())

    reload_calls, reload_params, _ = _train_spy_linear_probe(
        0, monkeypatch, epochs=epochs, chunk_size=chunk_size
    )
    assert set(reload_calls) == expected_keys
    assert all(n == epochs for n in reload_calls.values())

    partial_calls, partial_params, _ = _train_spy_linear_probe(
        first_bytes, monkeypatch, epochs=epochs, chunk_size=chunk_size
    )
    assert partial_calls[(0, chunk_size)] == 1
    assert all(
        n == epochs for k, n in partial_calls.items() if k != (0, chunk_size)
    )

    for p_cached, p_reload, p_partial in zip(
        cached_params, reload_params, partial_params, strict=True
    ):
        assert torch.equal(p_cached, p_reload)
        assert torch.equal(p_cached, p_partial)


def _record_probe_training(
    monkeypatch: pytest.MonkeyPatch,
) -> list[list[torch.Tensor]]:
    orig = sota_comparators._train_torch_probe_chunked
    records: list[list[torch.Tensor]] = []

    def wrapped(
        n_items: int,
        chunk_size: int,
        chunk_loader: Callable[[int, int], sota_comparators.ChunkTensors],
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
        orig(
            n_items,
            chunk_size,
            chunk_loader,
            forward_chunk,
            params,
            y_train,
            lam,
            epochs=epochs,
            lr=lr,
            l2_params=l2_params,
        )
        records.append([p.detach().clone() for p in params])

    monkeypatch.setattr(sota_comparators, "_train_torch_probe_chunked", wrapped)
    return records


def _spy_train_pad_loads(
    monkeypatch: pytest.MonkeyPatch, train_seqs: TokenSequences
) -> dict[tuple[object, int, int], int]:
    """Counts pad-helper calls on `train_seqs`, keyed by (layers, start, end).

    Args:
        monkeypatch: Pytest fixture used to swap in the counting helpers.
        train_seqs: Sequences whose pad calls are counted (by identity).

    Returns:
        Live dict from `(layer or layer tuple, start, end)` to call count.
    """
    loads: dict[tuple[object, int, int], int] = {}
    orig_single = sota_comparators._pad_single_layer_chunk
    orig_selected = sota_comparators._pad_selected_layers_chunk

    def spy_single(
        seqs: TokenSequences,
        layer: int,
        start: int,
        end: int,
        mean_t: torch.Tensor,
        inv_rms_t: torch.Tensor,
        device: torch.device,
    ) -> sota_comparators.ChunkTensors:
        if seqs is train_seqs:
            key = (layer, start, end)
            loads[key] = loads.get(key, 0) + 1
        return orig_single(seqs, layer, start, end, mean_t, inv_rms_t, device)

    def spy_selected(
        seqs: TokenSequences,
        layer_indices: Sequence[int],
        start: int,
        end: int,
        mean_cat: torch.Tensor,
        inv_rms_cat: torch.Tensor,
        device: torch.device,
    ) -> sota_comparators.ChunkTensors:
        if seqs is train_seqs:
            key = (tuple(layer_indices), start, end)
            loads[key] = loads.get(key, 0) + 1
        return orig_selected(
            seqs, layer_indices, start, end, mean_cat, inv_rms_cat, device
        )

    monkeypatch.setattr(sota_comparators, "_pad_single_layer_chunk", spy_single)
    monkeypatch.setattr(
        sota_comparators, "_pad_selected_layers_chunk", spy_selected
    )
    return loads


@pytest.mark.parametrize("chunk_size", [5, 64], ids=["multi", "single"])
@pytest.mark.parametrize(
    "name",
    [
        "attention_probe",
        "multimax",
        "rolling_mean_attention",
        "goodfire_cov_span",
        "far_efc",
    ],
)
def test_torch_probe_chunk_cache_is_bit_identical_to_per_epoch_reload(
    name: str, chunk_size: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    tr_s, tr_y, _, _, sel_s, sel_y, te_s, _ = _make_synthetic_dataset(
        seed=61,
        n_layers=2,
        d_model=6,
        n_train_pairs=8,
        n_sel_pairs=4,
        n_test_pairs=4,
        n_renderings=1,
        min_len=3,
        max_len=12,
    )
    epochs = 4
    lambdas = (1e-3, 1e-2, 1e-1)
    n_chunks = (tr_s.n_items + chunk_size - 1) // chunk_size
    assert (n_chunks > 1) == (chunk_size == 5)
    common = {
        "n_sel_conditions": 2,
        "reports": [(te_s, 2)],
        "lambdas": lambdas,
        "epochs": epochs,
        "seed": 5,
        "chunk_size": chunk_size,
    }
    builders = {
        "attention_probe": lambda: fit_attention_probe(
            tr_s, tr_y, sel_s, sel_y, **common
        ),
        "multimax": lambda: fit_multimax(
            tr_s, tr_y, sel_s, sel_y, mlp_width=8, n_heads=3, **common
        ),
        "rolling_mean_attention": lambda: fit_rolling_mean_attention(
            tr_s, tr_y, sel_s, sel_y, mlp_width=8, n_heads=3, **common
        ),
        "goodfire_cov_span": lambda: fit_goodfire_cov_span(
            tr_s, tr_y, sel_s, sel_y, rank=3, **common
        ),
        "far_efc": lambda: fit_far_efc(
            tr_s, tr_y, sel_s, sel_y, d_proj=4, n_factors=4, **common
        ),
    }
    build = builders[name]

    n_loaded_layers = 1 if name == "far_efc" else tr_s.n_layers
    expected_spans = {
        (a, min(a + chunk_size, tr_s.n_items))
        for a in range(0, tr_s.n_items, chunk_size)
    }
    records = _record_probe_training(monkeypatch)
    loads = _spy_train_pad_loads(monkeypatch, tr_s)
    cached = build()
    cached_records = list(records)
    cached_loads = dict(loads)
    records.clear()
    loads.clear()
    monkeypatch.setattr(sota_comparators, "PROBE_CHUNK_CACHE_BYTES", 0)
    reloaded = build()
    reload_records = list(records)

    assert len(cached_records) == n_loaded_layers * len(lambdas)
    assert len(cached_records) == len(reload_records)
    assert {(a, b) for _, a, b in cached_loads} == expected_spans
    assert len({lyr for lyr, _, _ in cached_loads}) == n_loaded_layers
    assert set(loads) == set(cached_loads)
    assert all(n == 1 for n in cached_loads.values()), cached_loads
    reload_per_span = len(lambdas) * (epochs if n_chunks > 1 else 1)
    assert all(n == reload_per_span for n in loads.values()), dict(loads)
    for p_cached, p_reload in zip(cached_records, reload_records, strict=True):
        for a, b in zip(p_cached, p_reload, strict=True):
            assert torch.equal(a, b), name
    assert cached.params == reloaded.params
    assert cached.criterion == reloaded.criterion
    assert np.array_equal(cached.select_scores, reloaded.select_scores)
    assert np.array_equal(cached.report_scores[0], reloaded.report_scores[0])
    assert np.array_equal(
        cached.score_sequences(te_s), reloaded.score_sequences(te_s)
    )


@pytest.mark.parametrize("streaming", [False, True])
def test_ema_max_chunk_cache_is_bit_identical_to_per_epoch_reload(
    streaming: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    tr_s, tr_y, _, _, sel_s, sel_y, te_s, _ = _make_synthetic_dataset(
        seed=67,
        n_layers=3,
        d_model=6,
        n_train_pairs=8,
        n_sel_pairs=4,
        n_test_pairs=4,
        n_renderings=2,
        min_len=3,
        max_len=20,
    )
    epochs = 4
    chunk_size = 7
    n_chunks = (tr_s.n_items + chunk_size - 1) // chunk_size
    assert n_chunks > 1
    std = fit_layer_standardizer(tr_s, np.arange(0, tr_s.n_items, 2))
    all_layers = tuple(range(tr_s.n_layers))
    zero_mean = torch.zeros(tr_s.n_layers * tr_s.d_model, dtype=torch.float32)
    unit_rms = torch.ones(tr_s.n_layers * tr_s.d_model, dtype=torch.float32)
    loads = 0
    orig_pad = sota_comparators._pad_selected_layers_chunk

    def spy_pad(*args: object, **kwargs: object) -> object:
        nonlocal loads
        loads += 1
        return orig_pad(*args, **kwargs)  # type: ignore[arg-type]

    def raw_loader(
        start: int, end: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        nonlocal loads
        loads += 1
        return orig_pad(
            tr_s,
            all_layers,
            start,
            end,
            zero_mean,
            unit_rms,
            torch.device("cpu"),
        )

    monkeypatch.setattr(sota_comparators, "_pad_selected_layers_chunk", spy_pad)

    def build() -> sota_comparators.ComparatorFit:
        return fit_ema_max(
            None if streaming else tr_s,
            tr_y,
            sel_s,
            sel_y,
            n_train_renderings=2,
            n_sel_conditions=2,
            reports=[(te_s, 2)],
            lambdas=(1e-3, 1e-1),
            epochs=epochs,
            chunk_size=chunk_size,
            standardizer=std,
            train_chunk_loader=raw_loader if streaming else None,
        )

    cached = build()
    cached_loads = loads
    loads = 0
    monkeypatch.setattr(sota_comparators, "PROBE_CHUNK_CACHE_BYTES", 0)
    reloaded = build()

    assert cached_loads == n_chunks
    assert loads == n_chunks * epochs
    assert cached.params == reloaded.params
    assert cached.criterion == reloaded.criterion
    assert cached.layer_weights is not None
    assert reloaded.layer_weights is not None
    assert np.array_equal(cached.layer_weights, reloaded.layer_weights)
    assert np.array_equal(cached.select_scores, reloaded.select_scores)
    assert np.array_equal(cached.report_scores[0], reloaded.report_scores[0])


def test_unpadded_scatter_padding_helpers_match_cpu_reference_bit_exact() -> (
    None
):
    tr_s, _, _, _, _, _, _, _ = _make_synthetic_dataset(
        seed=73,
        n_layers=4,
        d_model=8,
        n_train_pairs=6,
        n_sel_pairs=2,
        n_test_pairs=2,
        n_renderings=1,
        min_len=2,
        max_len=15,
    )
    std = fit_layer_standardizer(tr_s)
    dev = torch.device("cpu")
    mean_t = torch.as_tensor(std.mean[2], dtype=torch.float32, device=dev)
    inv_rms_t = torch.tensor(
        1.0 / float(std.rms[2]), dtype=torch.float32, device=dev
    )
    ref_s = sota_comparators._pad_single_layer_chunk(
        tr_s, 2, 1, 9, mean_t, inv_rms_t, dev
    )
    tok_a = int(tr_s.offsets[1])
    tok_b = int(tr_s.offsets[9])
    lengths, mask_np = sota_comparators._chunk_lengths_and_mask(tr_s, 1, 9)
    raw_single = torch.as_tensor(
        tr_s.data[2, tok_a:tok_b, :], dtype=torch.float32, device=dev
    )
    got_s = sota_comparators._pad_single_layer_from_unpadded(
        raw_single, lengths, mask_np, mean_t, inv_rms_t, dev
    )
    for g, r in zip(got_s, ref_s, strict=True):
        assert torch.equal(g, r)

    layer_ids = (0, 2, 3)
    mean_cat, inv_rms_cat = sota_comparators._selected_std_vectors(
        std, layer_ids, tr_s.d_model, dev
    )
    ref_m = sota_comparators._pad_selected_layers_chunk(
        tr_s, layer_ids, 1, 9, mean_cat, inv_rms_cat, dev
    )
    raw_sel = torch.as_tensor(
        np.stack([tr_s.data[i, tok_a:tok_b, :] for i in layer_ids], axis=0),
        dtype=torch.float32,
        device=dev,
    )
    got_m = sota_comparators._pad_selected_layers_from_unpadded(
        raw_sel, lengths, mask_np, mean_cat, inv_rms_cat, dev
    )
    for g, r in zip(got_m, ref_m, strict=True):
        assert torch.equal(g, r)


@pytest.mark.parametrize(
    "name",
    [
        "attention_probe",
        "multimax",
        "rolling_mean_attention",
        "goodfire_cov_span",
        "far_efc",
    ],
)
def test_selection_chunk_cache_loads_once_per_layer_and_is_bit_exact(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert sota_comparators.PROBE_CHUNK_CACHE_BYTES == 12 * 1024**3
    tr_s, tr_y, _, _, sel_s, sel_y, te_s, _ = _make_synthetic_dataset(
        seed=79,
        n_layers=2,
        d_model=6,
        n_train_pairs=6,
        n_sel_pairs=6,
        n_test_pairs=3,
        n_renderings=1,
        min_len=3,
        max_len=11,
    )
    chunk_size = 5
    assert sel_s.n_items > chunk_size
    lambdas = (1e-3, 1e-2, 1e-1)
    common = {
        "n_sel_conditions": 2,
        "reports": [(te_s, 2)],
        "lambdas": lambdas,
        "epochs": 3,
        "seed": 11,
        "chunk_size": chunk_size,
    }
    builders = {
        "attention_probe": lambda: fit_attention_probe(
            tr_s, tr_y, sel_s, sel_y, **common
        ),
        "multimax": lambda: fit_multimax(
            tr_s, tr_y, sel_s, sel_y, mlp_width=8, n_heads=3, **common
        ),
        "rolling_mean_attention": lambda: fit_rolling_mean_attention(
            tr_s, tr_y, sel_s, sel_y, mlp_width=8, n_heads=3, **common
        ),
        "goodfire_cov_span": lambda: fit_goodfire_cov_span(
            tr_s, tr_y, sel_s, sel_y, rank=3, **common
        ),
        "far_efc": lambda: fit_far_efc(
            tr_s, tr_y, sel_s, sel_y, d_proj=4, n_factors=4, **common
        ),
    }
    build = builders[name]

    sel_loads: dict[tuple[object, int, int], int] = {}
    orig_single = sota_comparators._pad_single_layer_chunk
    orig_selected = sota_comparators._pad_selected_layers_chunk

    def spy_single(
        seqs: TokenSequences,
        layer: int,
        start: int,
        end: int,
        mean_t: torch.Tensor,
        inv_rms_t: torch.Tensor,
        device: torch.device,
    ) -> sota_comparators.ChunkTensors:
        if seqs is sel_s:
            key = (layer, start, end)
            sel_loads[key] = sel_loads.get(key, 0) + 1
        return orig_single(seqs, layer, start, end, mean_t, inv_rms_t, device)

    def spy_selected(
        seqs: TokenSequences,
        layer_indices: tuple[int, ...],
        start: int,
        end: int,
        mean_cat: torch.Tensor,
        inv_rms_cat: torch.Tensor,
        device: torch.device,
    ) -> sota_comparators.ChunkTensors:
        if seqs is sel_s:
            key = (tuple(layer_indices), start, end)
            sel_loads[key] = sel_loads.get(key, 0) + 1
        return orig_selected(
            seqs, layer_indices, start, end, mean_cat, inv_rms_cat, device
        )

    monkeypatch.setattr(sota_comparators, "_pad_single_layer_chunk", spy_single)
    monkeypatch.setattr(
        sota_comparators, "_pad_selected_layers_chunk", spy_selected
    )

    cached = build()
    cached_sel_loads = dict(sel_loads)
    sel_loads.clear()
    monkeypatch.setattr(sota_comparators, "PROBE_CHUNK_CACHE_BYTES", 0)
    reloaded = build()

    assert cached_sel_loads
    assert all(n == 1 for n in cached_sel_loads.values()), cached_sel_loads
    assert all(n == len(lambdas) for n in sel_loads.values()), sel_loads
    assert cached.params == reloaded.params
    assert cached.criterion == reloaded.criterion
    assert np.array_equal(cached.select_scores, reloaded.select_scores)
    assert np.array_equal(cached.report_scores[0], reloaded.report_scores[0])


def test_attention_probe_caches_float64_chunks_bit_exact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tr_s, tr_y, _, _, sel_s, sel_y, te_s, _ = _make_synthetic_dataset(
        seed=83,
        n_layers=2,
        d_model=6,
        n_train_pairs=6,
        n_sel_pairs=4,
        n_test_pairs=3,
        n_renderings=1,
        min_len=3,
        max_len=10,
    )
    seen_dtypes: list[torch.dtype] = []
    orig_train = sota_comparators._train_torch_probe_chunked

    def spy_train(
        n_items: int,
        chunk_size: int,
        chunk_loader: object,
        *args: object,
        **kwargs: object,
    ) -> None:
        def wrapped_loader(a: int, b: int) -> sota_comparators.ChunkTensors:
            chunk = chunk_loader(a, b)  # type: ignore[operator]
            seen_dtypes.append(chunk[0].dtype)
            return chunk

        orig_train(n_items, chunk_size, wrapped_loader, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(
        sota_comparators, "_train_torch_probe_chunked", spy_train
    )
    got = fit_attention_probe(
        tr_s,
        tr_y,
        sel_s,
        sel_y,
        n_sel_conditions=2,
        reports=[(te_s, 2)],
        lambdas=(1e-3, 1e-1),
        epochs=3,
        chunk_size=5,
    )
    assert seen_dtypes
    assert all(dt == torch.float64 for dt in seen_dtypes)

    monkeypatch.setattr(sota_comparators, "PROBE_CHUNK_CACHE_BYTES", 0)
    ref = fit_attention_probe(
        tr_s,
        tr_y,
        sel_s,
        sel_y,
        n_sel_conditions=2,
        reports=[(te_s, 2)],
        lambdas=(1e-3, 1e-1),
        epochs=3,
        chunk_size=5,
    )
    assert got.params == ref.params
    assert got.criterion == ref.criterion
    assert np.array_equal(got.select_scores, ref.select_scores)
    assert np.array_equal(got.report_scores[0], ref.report_scores[0])


def test_precomputed_train_mean_matches_exact_for_attention_and_goodfire(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tr_s, tr_y, _, _, sel_s, sel_y, te_s, _ = _make_synthetic_dataset(
        seed=89,
        n_layers=2,
        d_model=6,
        n_train_pairs=6,
        n_sel_pairs=4,
        n_test_pairs=3,
        n_renderings=2,
        min_len=3,
        max_len=12,
    )
    std = fit_layer_standardizer(tr_s, np.arange(0, tr_s.n_items, 2))
    tr_mean = tr_s.mean_tokens()
    tr_mean_copy = tr_mean.copy()

    ref_attn = fit_attention_probe(
        tr_s,
        tr_y,
        sel_s,
        sel_y,
        n_train_renderings=2,
        n_sel_conditions=2,
        reports=[(te_s, 2)],
        lambdas=(1e-3, 1e-1),
        epochs=3,
        chunk_size=5,
        standardizer=std,
    )
    ref_gf = fit_goodfire_rolling_max(
        tr_s,
        tr_y,
        sel_s,
        sel_y,
        n_train_renderings=2,
        n_sel_conditions=2,
        reports=[(te_s, 2)],
        lambdas=(1e-3, 1e-1),
        standardizer=std,
    )

    def refuse_mean(*args: object, **kwargs: object) -> None:
        raise AssertionError("mean_tokens recomputed despite train_mean")

    monkeypatch.setattr(TokenSequences, "mean_tokens", refuse_mean)
    got_attn = fit_attention_probe(
        tr_s,
        tr_y,
        sel_s,
        sel_y,
        n_train_renderings=2,
        n_sel_conditions=2,
        reports=[(te_s, 2)],
        lambdas=(1e-3, 1e-1),
        epochs=3,
        chunk_size=5,
        standardizer=std,
        train_mean=tr_mean,
    )
    got_gf = fit_goodfire_rolling_max(
        tr_s,
        tr_y,
        sel_s,
        sel_y,
        n_train_renderings=2,
        n_sel_conditions=2,
        reports=[(te_s, 2)],
        lambdas=(1e-3, 1e-1),
        standardizer=std,
        train_mean=tr_mean,
    )

    assert np.array_equal(tr_mean, tr_mean_copy)
    assert got_attn.params == ref_attn.params
    assert got_attn.criterion == ref_attn.criterion
    assert np.array_equal(got_attn.select_scores, ref_attn.select_scores)
    assert np.array_equal(got_attn.report_scores[0], ref_attn.report_scores[0])
    assert got_gf.params == ref_gf.params
    assert got_gf.criterion == ref_gf.criterion
    assert np.array_equal(got_gf.select_scores, ref_gf.select_scores)
    assert np.array_equal(got_gf.report_scores[0], ref_gf.report_scores[0])

    with pytest.raises(ValueError, match="train_mean"):
        fit_attention_probe(
            tr_s,
            tr_y,
            sel_s,
            sel_y,
            n_train_renderings=2,
            n_sel_conditions=2,
            train_mean=tr_mean.astype(np.float32),
        )
    with pytest.raises(ValueError, match="train_mean"):
        fit_goodfire_rolling_max(
            tr_s,
            tr_y,
            sel_s,
            sel_y,
            n_train_renderings=2,
            n_sel_conditions=2,
            train_mean=tr_mean[:, :-1, :],
        )


def test_precomputed_anchor_lr_matches_exact_across_anchor_readers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tr_s, tr_y, tr_p, tr_texts, sel_s, sel_y, te_s, _ = _make_synthetic_dataset(
        seed=97,
        n_layers=3,
        d_model=6,
        n_train_pairs=8,
        n_sel_pairs=4,
        n_test_pairs=4,
        n_renderings=2,
        min_len=2,
        max_len=10,
    )
    std = fit_layer_standardizer(tr_s, np.arange(0, tr_s.n_items, 2))
    tr_last = tr_s.last_tokens_f32()
    lams = (1e-3, 1e-2, 1e-1)

    ref_lr = fit_l2_lr(
        tr_s,
        tr_y,
        sel_s,
        sel_y,
        n_train_renderings=2,
        n_sel_conditions=2,
        reports=[(te_s, 2)],
        lambdas=lams,
        standardizer=std,
    )
    ref_lm = fit_layer_mix(
        tr_s,
        tr_y,
        sel_s,
        sel_y,
        n_train_renderings=2,
        n_sel_conditions=2,
        reports=[(te_s, 2)],
        lambdas=lams,
        standardizer=std,
    )
    ref_ht = fit_hallutracer(
        tr_s,
        tr_y,
        sel_s,
        sel_y,
        n_train_renderings=2,
        n_sel_conditions=2,
        reports=[(te_s, 2)],
        lambdas=lams,
        standardizer=std,
    )
    ref_ls = fit_logistic_stack(
        tr_s,
        tr_y,
        tr_p,
        tr_texts,
        sel_s,
        sel_y,
        n_train_renderings=2,
        n_sel_conditions=2,
        reports=[(te_s, 2)],
        lambdas=lams,
        n_folds=3,
        fold_seed=5,
        standardizer=std,
    )

    anchor = sota_comparators.precompute_anchor_lr(
        tr_s,
        tr_y,
        sel_s,
        sel_y,
        n_train_renderings=2,
        n_sel_conditions=2,
        lambdas=lams,
        standardizer=std,
        train_last=tr_last,
    )

    def refuse_anchor(*args: object, **kwargs: object) -> None:
        raise AssertionError("_fit_per_layer_anchor_lr recomputed")

    monkeypatch.setattr(
        sota_comparators, "_fit_per_layer_anchor_lr", refuse_anchor
    )
    got_lr = fit_l2_lr(
        tr_s,
        tr_y,
        sel_s,
        sel_y,
        n_train_renderings=2,
        n_sel_conditions=2,
        reports=[(te_s, 2)],
        lambdas=lams,
        standardizer=std,
        anchor_lr=anchor,
    )
    got_lm = fit_layer_mix(
        tr_s,
        tr_y,
        sel_s,
        sel_y,
        n_train_renderings=2,
        n_sel_conditions=2,
        reports=[(te_s, 2)],
        lambdas=lams,
        standardizer=std,
        anchor_lr=anchor,
    )
    got_ht = fit_hallutracer(
        tr_s,
        tr_y,
        sel_s,
        sel_y,
        n_train_renderings=2,
        n_sel_conditions=2,
        reports=[(te_s, 2)],
        lambdas=lams,
        standardizer=std,
        anchor_lr=anchor,
    )
    got_ls = fit_logistic_stack(
        tr_s,
        tr_y,
        tr_p,
        tr_texts,
        sel_s,
        sel_y,
        n_train_renderings=2,
        n_sel_conditions=2,
        reports=[(te_s, 2)],
        lambdas=lams,
        n_folds=3,
        fold_seed=5,
        standardizer=std,
        anchor_lr=anchor,
        train_last=tr_last,
    )

    for got, ref in (
        (got_lr, ref_lr),
        (got_lm, ref_lm),
        (got_ht, ref_ht),
        (got_ls, ref_ls),
    ):
        assert got.params == ref.params
        assert got.criterion == ref.criterion
        assert np.array_equal(got.select_scores, ref.select_scores)
        assert np.array_equal(got.report_scores[0], ref.report_scores[0])
        assert got.layer_weights is not None
        assert ref.layer_weights is not None
        assert np.array_equal(got.layer_weights, ref.layer_weights)


def _host_tier_bytes(chunk: sota_comparators.ChunkTensors) -> int:
    """Returns the host-tier footprint of one zero-padded chunk."""
    x, m, lengths = chunk
    return int(x[m].nbytes + m.nbytes + lengths.nbytes)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_epoch_chunk_cache_host_tier_rebuilds_zero_padded_chunks_exactly(
    dtype: torch.dtype,
) -> None:
    mask = torch.tensor([[True, True, False], [True, False, False]])
    lengths = torch.tensor([2, 1], dtype=torch.int64)
    x = torch.randn((2, 3, 4), generator=torch.Generator().manual_seed(3))
    x = x.to(dtype).masked_fill(~mask.unsqueeze(-1), 0.0)
    x[0, 1, 2] = -0.0
    calls = 0

    def loader(start: int, end: int) -> sota_comparators.ChunkTensors:
        nonlocal calls
        calls += 1
        assert (start, end) == (0, 2)
        return x.clone(), mask.clone(), lengths.clone()

    cache = sota_comparators._EpochChunkCache(
        loader, budget=0, host_budget=1 << 20
    )
    outs = [cache(0, 2) for _ in range(3)]
    assert calls == 1
    assert cache.used_bytes == 0
    assert cache.host_used_bytes == _host_tier_bytes((x, mask, lengths))
    for got_x, got_m, got_l in outs:
        assert got_x.dtype == dtype
        assert torch.equal(got_x.view(torch.uint8), x.view(torch.uint8))
        assert torch.equal(got_m, mask)
        assert torch.equal(got_l, lengths)
    assert outs[1][0] is not outs[2][0]


@pytest.mark.parametrize("pad_value", [1.0, -0.0])
def test_epoch_chunk_cache_host_tier_skips_chunks_without_plus_zero_padding(
    pad_value: float,
) -> None:
    mask = torch.tensor([[True, False], [True, True]])
    lengths = torch.tensor([1, 2], dtype=torch.int64)
    x = torch.ones((2, 2, 3), dtype=torch.float32)
    x[0, 1, :] = pad_value
    calls = 0

    def loader(start: int, end: int) -> sota_comparators.ChunkTensors:
        nonlocal calls
        calls += 1
        return x.clone(), mask.clone(), lengths.clone()

    cache = sota_comparators._EpochChunkCache(
        loader, budget=0, host_budget=1 << 20
    )
    for _ in range(3):
        got_x, _, _ = cache(0, 2)
        assert torch.equal(got_x.view(torch.uint8), x.view(torch.uint8))
    assert calls == 3
    assert cache.host_used_bytes == 0


def test_epoch_chunk_cache_host_tier_checks_each_chunk_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mask = torch.tensor([[True, True, False], [True, False, False]])
    lengths = torch.tensor([2, 1], dtype=torch.int64)
    base = torch.randn((2, 3, 4), generator=torch.Generator().manual_seed(5))
    good = base.masked_fill(~mask.unsqueeze(-1), 0.0)
    bad_pad = good.clone()
    bad_pad[1, 2, :] = 1.0
    # Requested in this order: refused for its padding, stored, refused
    # for its size.
    chunks = {
        (0, 2): bad_pad,
        (2, 4): good,
        (4, 6): good + 1.0 * mask[..., None],
    }
    loads: Counter[tuple[int, int]] = Counter()

    def loader(start: int, end: int) -> sota_comparators.ChunkTensors:
        loads[(start, end)] += 1
        return chunks[(start, end)].clone(), mask.clone(), lengths.clone()

    scans = 0
    orig_scan = sota_comparators._plus_zero_padded

    def counting_scan(x: torch.Tensor, m: torch.Tensor) -> bool:
        nonlocal scans
        scans += 1
        return orig_scan(x, m)

    monkeypatch.setattr(sota_comparators, "_plus_zero_padded", counting_scan)
    # Room for one chunk only: the third passes the "tier full" check but
    # not the size check.
    one_chunk = _host_tier_bytes((good, mask, lengths))
    cache = sota_comparators._EpochChunkCache(
        loader, budget=0, host_budget=one_chunk + 1
    )
    epochs = 4
    for _ in range(epochs):
        for key, want in chunks.items():
            got_x, got_m, got_l = cache(*key)
            assert torch.equal(got_x.view(torch.uint8), want.view(torch.uint8))
            assert torch.equal(got_m, mask)
            assert torch.equal(got_l, lengths)
    assert loads == {(0, 2): epochs, (2, 4): 1, (4, 6): epochs}
    assert cache.host_used_bytes == one_chunk
    # A chunk the tier refuses once is refused for good (the loader is
    # deterministic and the tier never frees bytes), so it is never
    # scanned again; one too large for the budget is never scanned at all.
    assert scans == 2


def test_host_tier_budget_counts_a_cpu_device_tier() -> None:
    mask = torch.tensor([[True, True, False], [True, False, False]])
    lengths = torch.tensor([2, 1], dtype=torch.int64)
    x = torch.randn((2, 3, 4), generator=torch.Generator().manual_seed(7))
    x = x.masked_fill(~mask.unsqueeze(-1), 0.0)

    def loader(start: int, end: int) -> sota_comparators.ChunkTensors:
        del start, end
        return x.clone(), mask.clone(), lengths.clone()

    full = sum(t.nbytes for t in (x, mask, lengths))
    rows = _host_tier_bytes((x, mask, lengths))
    # On CPU the "device" tier also sits in host RAM, so both tiers share
    # the host budget: one full chunk plus one chunk of rows.
    cache = sota_comparators._EpochChunkCache(
        loader, budget=full, host_budget=full + rows
    )
    keys = [(0, 2), (2, 4), (4, 6), (6, 8)]
    for _ in range(2):
        for key in keys:
            got_x, _, _ = cache(*key)
            assert torch.equal(got_x.view(torch.uint8), x.view(torch.uint8))
    assert cache.used_bytes == full
    assert cache.host_used_bytes == rows
    assert cache.used_bytes + cache.host_used_bytes <= full + rows


def test_epoch_chunk_cache_host_tier_respects_budget_after_device_tier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    epochs = 4
    chunk_size = 3
    tr_s, _, _, _, _, _, _, _ = _make_synthetic_dataset(
        seed=53,
        n_layers=2,
        d_model=5,
        n_train_pairs=5,
        n_sel_pairs=2,
        n_test_pairs=2,
        min_len=2,
        max_len=9,
    )
    dev = torch.device("cpu")
    zero = torch.zeros(tr_s.d_model, dtype=torch.float32)
    one = torch.tensor(1.0, dtype=torch.float32)
    first_host = _host_tier_bytes(
        sota_comparators._pad_single_layer_chunk(
            tr_s, 1, 0, chunk_size, zero, one, dev
        )
    )

    monkeypatch.setattr(sota_comparators, "PROBE_HOST_CACHE_BYTES", 1 << 30)
    host_calls, host_params, _ = _train_spy_linear_probe(
        0, monkeypatch, epochs=epochs, chunk_size=chunk_size
    )
    assert all(n == 1 for n in host_calls.values()), host_calls

    monkeypatch.setattr(sota_comparators, "PROBE_HOST_CACHE_BYTES", first_host)
    part_calls, part_params, _ = _train_spy_linear_probe(
        0, monkeypatch, epochs=epochs, chunk_size=chunk_size
    )
    assert part_calls[(0, chunk_size)] == 1
    assert all(
        n == epochs for k, n in part_calls.items() if k != (0, chunk_size)
    )

    monkeypatch.setattr(sota_comparators, "PROBE_HOST_CACHE_BYTES", 0)
    reload_calls, reload_params, first_bytes = _train_spy_linear_probe(
        0, monkeypatch, epochs=epochs, chunk_size=chunk_size
    )
    assert all(n == epochs for n in reload_calls.values())

    monkeypatch.setattr(sota_comparators, "PROBE_HOST_CACHE_BYTES", 1 << 30)
    both_calls, both_params, _ = _train_spy_linear_probe(
        first_bytes, monkeypatch, epochs=epochs, chunk_size=chunk_size
    )
    assert all(n == 1 for n in both_calls.values()), both_calls

    for got in (host_params, part_params, both_params):
        for a, b in zip(got, reload_params, strict=True):
            assert torch.equal(a, b)


def test_host_cache_budget_uses_override_or_capped_ram_fraction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(sota_comparators.PROBE_HOST_CACHE_ENV, raising=False)
    monkeypatch.setattr(sota_comparators, "PROBE_HOST_CACHE_BYTES", None)
    assert sota_comparators.PROBE_HOST_CACHE_RAM_FRACTION == 0.4
    assert sota_comparators.PROBE_HOST_CACHE_MAX_BYTES == 32 * _GIB
    l4_ram = 52 * _GIB
    monkeypatch.setattr(sota_comparators, "_ram_limit_bytes", lambda: l4_ram)
    assert sota_comparators.host_cache_budget() == int(l4_ram * 0.4)
    shared_ram = 251 * _GIB
    monkeypatch.setattr(
        sota_comparators, "_ram_limit_bytes", lambda: shared_ram
    )
    assert sota_comparators.host_cache_budget() == 32 * _GIB
    monkeypatch.setattr(sota_comparators, "_ram_limit_bytes", lambda: None)
    assert sota_comparators.host_cache_budget() == 0
    monkeypatch.setattr(sota_comparators, "PROBE_HOST_CACHE_BYTES", 123)
    assert sota_comparators.host_cache_budget() == 123


@pytest.mark.parametrize(
    ("raw", "want"), [("0", 0), ("123", 123), (" 68719476736 ", 64 * _GIB)]
)
def test_host_cache_budget_env_override_wins(
    raw: str, want: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert sota_comparators.PROBE_HOST_CACHE_ENV == (
        "TOMOGRAPHY_PROBE_HOST_CACHE_BYTES"
    )
    monkeypatch.setattr(sota_comparators, "_ram_limit_bytes", lambda: 50 * _GIB)
    monkeypatch.setenv(sota_comparators.PROBE_HOST_CACHE_ENV, raw)
    for const in (None, 0, 7):
        monkeypatch.setattr(sota_comparators, "PROBE_HOST_CACHE_BYTES", const)
        assert sota_comparators.host_cache_budget() == want


def test_host_cache_budget_treats_empty_env_as_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sota_comparators, "_ram_limit_bytes", lambda: 50 * _GIB)
    monkeypatch.setenv(sota_comparators.PROBE_HOST_CACHE_ENV, " ")
    monkeypatch.setattr(sota_comparators, "PROBE_HOST_CACHE_BYTES", None)
    assert sota_comparators.host_cache_budget() == 20 * _GIB
    monkeypatch.setattr(sota_comparators, "PROBE_HOST_CACHE_BYTES", 7)
    assert sota_comparators.host_cache_budget() == 7


@pytest.mark.parametrize("raw", ["abc", "-1", "1.5", "1e9", "32GiB"])
def test_host_cache_budget_rejects_invalid_env_override(
    raw: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sota_comparators, "PROBE_HOST_CACHE_BYTES", None)
    monkeypatch.setenv(sota_comparators.PROBE_HOST_CACHE_ENV, raw)
    with pytest.raises(ValueError, match=sota_comparators.PROBE_HOST_CACHE_ENV):
        sota_comparators.host_cache_budget()


def test_ram_limit_bytes_takes_the_lower_of_physical_ram_and_cgroup_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v2 = tmp_path / "memory.max"
    v1 = tmp_path / "memory" / "memory.limit_in_bytes"
    v1.parent.mkdir()
    monkeypatch.setattr(sota_comparators, "_CGROUP_ROOT", tmp_path)
    monkeypatch.setattr(
        sota_comparators, "_PROC_SELF_CGROUP", tmp_path / "missing"
    )
    host = 251 * _GIB
    monkeypatch.setattr(sota_comparators, "_physical_ram_bytes", lambda: host)
    assert sota_comparators._ram_limit_bytes() == host
    v2.write_text("max\n")
    assert sota_comparators._ram_limit_bytes() == host
    v2.write_text(f"{64 * _GIB}\n")
    assert sota_comparators._ram_limit_bytes() == 64 * _GIB
    v2.unlink()
    v1.write_text("9223372036854771712\n")
    assert sota_comparators._ram_limit_bytes() == host
    v1.write_text(f"{48 * _GIB}\n")
    assert sota_comparators._ram_limit_bytes() == 48 * _GIB
    v1.write_text("garbage\n")
    assert sota_comparators._ram_limit_bytes() == host
    monkeypatch.setattr(sota_comparators, "_physical_ram_bytes", lambda: None)
    assert sota_comparators._ram_limit_bytes() is None
    v1.write_text(f"{48 * _GIB}\n")
    assert sota_comparators._ram_limit_bytes() == 48 * _GIB


def test_cgroup_limit_includes_the_process_cgroup_and_its_ancestors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "cgroup"
    proc = tmp_path / "self_cgroup"
    monkeypatch.setattr(sota_comparators, "_CGROUP_ROOT", root)
    monkeypatch.setattr(sota_comparators, "_PROC_SELF_CGROUP", proc)
    host = 251 * _GIB
    monkeypatch.setattr(sota_comparators, "_physical_ram_bytes", lambda: host)
    # cgroup v2 without a cgroup namespace (a systemd session or a job
    # slice): the limit sits on the process's cgroup or an ancestor.
    proc.write_text("0::/user.slice/user-1000.slice/session-7.scope\n")
    session = root / "user.slice" / "user-1000.slice" / "session-7.scope"
    session.mkdir(parents=True)
    (session / "memory.max").write_text("max\n")
    assert sota_comparators._ram_limit_bytes() == host
    (root / "user.slice" / "memory.max").write_text(f"{64 * _GIB}\n")
    assert sota_comparators._ram_limit_bytes() == 64 * _GIB
    (session / "memory.max").write_text(f"{32 * _GIB}\n")
    assert sota_comparators._ram_limit_bytes() == 32 * _GIB
    # cgroup v1: the memory controller's own hierarchy.
    proc.write_text("12:pids:/slurm/job_9\n7:cpuset,memory:/slurm/job_9\n")
    job = root / "memory" / "slurm" / "job_9"
    job.mkdir(parents=True)
    (job / "memory.limit_in_bytes").write_text(f"{16 * _GIB}\n")
    assert sota_comparators._ram_limit_bytes() == 16 * _GIB
    # A path outside the cgroup namespace is never followed.
    escaped = tmp_path / "outside"
    escaped.mkdir()
    (escaped / "memory.max").write_text(f"{1 * _GIB}\n")
    proc.write_text("0::/../outside\n")
    assert sota_comparators._ram_limit_bytes() == host
    proc.write_bytes(b"\xff\xfe")
    assert sota_comparators._ram_limit_bytes() == host


@pytest.mark.parametrize(
    "name",
    [
        "attention_probe",
        "multimax",
        "rolling_mean_attention",
        "goodfire_cov_span",
        "far_efc",
        "ema_max",
    ],
)
def test_reader_host_tier_is_bit_identical_and_loads_each_span_once(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    tr_s, tr_y, _, _, sel_s, sel_y, te_s, _ = _make_synthetic_dataset(
        seed=71,
        n_layers=3,
        d_model=6,
        n_train_pairs=8,
        n_sel_pairs=4,
        n_test_pairs=4,
        n_renderings=2,
        min_len=3,
        max_len=20,
    )
    epochs = 3
    chunk_size = 5
    lambdas = (1e-3, 1e-1)
    std = fit_layer_standardizer(tr_s, np.arange(0, tr_s.n_items, 2))
    common = {
        "n_train_renderings": 2,
        "n_sel_conditions": 2,
        "reports": [(te_s, 2)],
        "lambdas": lambdas,
        "epochs": epochs,
        "seed": 5,
        "chunk_size": chunk_size,
        "standardizer": std,
    }
    builders = {
        "attention_probe": lambda: fit_attention_probe(
            tr_s, tr_y, sel_s, sel_y, **common
        ),
        "multimax": lambda: fit_multimax(
            tr_s, tr_y, sel_s, sel_y, mlp_width=8, n_heads=3, **common
        ),
        "rolling_mean_attention": lambda: fit_rolling_mean_attention(
            tr_s, tr_y, sel_s, sel_y, mlp_width=8, n_heads=3, **common
        ),
        "goodfire_cov_span": lambda: fit_goodfire_cov_span(
            tr_s, tr_y, sel_s, sel_y, rank=3, **common
        ),
        "far_efc": lambda: fit_far_efc(
            tr_s, tr_y, sel_s, sel_y, d_proj=4, n_factors=4, **common
        ),
        "ema_max": lambda: fit_ema_max(tr_s, tr_y, sel_s, sel_y, **common),
    }
    build = builders[name]
    loads = _spy_train_pad_loads(monkeypatch, tr_s)
    monkeypatch.setattr(sota_comparators, "PROBE_CHUNK_CACHE_BYTES", 0)
    monkeypatch.setattr(sota_comparators, "PROBE_HOST_CACHE_BYTES", 1 << 30)
    hosted = build()
    hosted_loads = dict(loads)
    loads.clear()
    monkeypatch.setattr(sota_comparators, "PROBE_HOST_CACHE_BYTES", 0)
    reloaded = build()

    assert hosted_loads
    assert all(n == 1 for n in hosted_loads.values()), hosted_loads
    assert set(loads) == set(hosted_loads)
    assert any(n > 1 for n in loads.values()), dict(loads)
    assert hosted.params == reloaded.params
    assert hosted.criterion == reloaded.criterion
    assert np.array_equal(hosted.select_scores, reloaded.select_scores)
    assert np.array_equal(hosted.report_scores[0], reloaded.report_scores[0])
    assert np.array_equal(
        hosted.score_sequences(te_s), reloaded.score_sequences(te_s)
    )
    if hosted.layer_weights is not None:
        assert reloaded.layer_weights is not None
        assert np.array_equal(hosted.layer_weights, reloaded.layer_weights)


def test_streaming_ema_max_disables_host_tier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tr_s, tr_y, _, _, sel_s, sel_y, _, _ = _make_synthetic_dataset(
        seed=67,
        n_layers=3,
        d_model=6,
        n_train_pairs=8,
        n_sel_pairs=4,
        n_test_pairs=4,
        n_renderings=2,
        min_len=3,
        max_len=20,
    )
    epochs = 3
    chunk_size = 7
    n_chunks = (tr_s.n_items + chunk_size - 1) // chunk_size
    std = fit_layer_standardizer(tr_s, np.arange(0, tr_s.n_items, 2))
    all_layers = tuple(range(tr_s.n_layers))
    zero_mean = torch.zeros(tr_s.n_layers * tr_s.d_model, dtype=torch.float32)
    unit_rms = torch.ones(tr_s.n_layers * tr_s.d_model, dtype=torch.float32)
    loads = 0

    def raw_loader(
        start: int, end: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        nonlocal loads
        loads += 1
        return sota_comparators._pad_selected_layers_chunk(
            tr_s,
            all_layers,
            start,
            end,
            zero_mean,
            unit_rms,
            torch.device("cpu"),
        )

    monkeypatch.setattr(sota_comparators, "PROBE_CHUNK_CACHE_BYTES", 0)
    monkeypatch.setattr(sota_comparators, "PROBE_HOST_CACHE_BYTES", 1 << 30)
    fit_ema_max(
        None,
        tr_y,
        sel_s,
        sel_y,
        n_train_renderings=2,
        n_sel_conditions=2,
        lambdas=(1e-3,),
        epochs=epochs,
        chunk_size=chunk_size,
        standardizer=std,
        train_chunk_loader=raw_loader,
    )
    assert loads == n_chunks * epochs


def test_device_cache_budget_reads_env_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = sota_comparators.PROBE_DEVICE_CACHE_ENV
    assert env == "TOMOGRAPHY_PROBE_DEVICE_CACHE_BYTES"
    monkeypatch.delenv(env, raising=False)
    assert sota_comparators.device_cache_budget() == 12 * _GIB
    monkeypatch.setattr(sota_comparators, "PROBE_CHUNK_CACHE_BYTES", 5)
    assert sota_comparators.device_cache_budget() == 5
    monkeypatch.setenv(env, " ")
    assert sota_comparators.device_cache_budget() == 5
    monkeypatch.setenv(env, str(30 * _GIB))
    assert sota_comparators.device_cache_budget() == 30 * _GIB
    monkeypatch.setenv(env, "0")
    assert sota_comparators.device_cache_budget() == 0
    monkeypatch.setenv(env, "big")
    with pytest.raises(ValueError, match=env):
        sota_comparators.device_cache_budget()


def test_device_cache_env_budget_covers_train_and_selection_caches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x = torch.zeros((2, 4, 3), dtype=torch.float32)
    m = torch.ones((2, 4), dtype=torch.bool)
    ln = torch.full((2,), 4, dtype=torch.int64)
    one = int(x.nbytes + m.nbytes + ln.nbytes)
    loads: dict[str, int] = {}

    def make(tag: str) -> Callable[[int, int], sota_comparators.ChunkTensors]:
        def load(start: int, end: int) -> sota_comparators.ChunkTensors:
            key = f"{tag}{start}"
            loads[key] = loads.get(key, 0) + 1
            return x.clone(), m.clone(), ln.clone()

        return load

    def run() -> dict[str, int]:
        loads.clear()
        train = sota_comparators._EpochChunkCache(make("t"))
        for _ in range(3):
            train(0, 2)
        # As in the fits: the selection cache gets what training left.
        load_sel = make("s")
        sel = sota_comparators._make_sel_chunk_loader(
            None,  # type: ignore[arg-type]
            lambda _seqs, start, end: load_sel(start, end),
            train,
        )
        for _ in range(3):
            sel(None, 0, 2)  # type: ignore[arg-type]
            sel(None, 2, 4)  # type: ignore[arg-type]
        return dict(loads)

    env = sota_comparators.PROBE_DEVICE_CACHE_ENV
    monkeypatch.delenv(env, raising=False)
    assert run() == {"t0": 1, "s0": 1, "s2": 1}
    monkeypatch.setenv(env, str(2 * one))
    assert run() == {"t0": 1, "s0": 1, "s2": 3}
    monkeypatch.setenv(env, "0")
    assert run() == {"t0": 3, "s0": 3, "s2": 3}
