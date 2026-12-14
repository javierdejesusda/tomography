import numpy as np
from numpy.typing import NDArray
import pytest
from sklearn.metrics import roc_auc_score

from tomography.experiments.base import derive_seed
from tomography.reading import invariance_stats as inv_stats
from tomography.reading import sota_reader_stats as srs


def _flat(
    auroc_val: float, n_pairs: int = 8, n_draws: int = 1000
) -> NDArray[np.float64]:
    """Builds scores whose draw-averaged AUROC equals `auroc_val` everywhere."""
    halves = round(auroc_val * 2 * n_draws)
    ones, tie = divmod(halves, 2)
    scores = np.zeros((n_draws, n_pairs, 2), dtype=np.float64)
    scores[:ones, :, 0] = 1.0
    scores[ones + tie :, :, 1] = 1.0
    return scores


def _materialized_auroc(
    scores: NDArray[np.float64], weights: NDArray[np.int64]
) -> float:
    idx = np.repeat(np.arange(len(weights)), weights)
    labels = np.r_[np.ones(len(idx)), np.zeros(len(idx))]
    vals = [
        roc_auc_score(labels, np.r_[draw[idx, 0], draw[idx, 1]])
        for draw in scores
    ]
    return float(np.mean(vals))


def _flat_case(
    checkpoint: str,
    task: str,
    spec: dict[str, dict[str, float]],
    *,
    n_pairs: int = 8,
    n_resamples: int = 20,
    stratum_masks: dict[str, NDArray[np.bool_]] | None = None,
    selection_clean_negatives: dict[str, NDArray[np.float64]] | None = None,
) -> srs.CaseSummary:
    scores = inv_stats.TaskScores(
        task,
        {
            reader: {
                cond: _flat(val, n_pairs=n_pairs) for cond, val in conds.items()
            }
            for reader, conds in spec.items()
        },
    )
    weights = np.ones((n_resamples, n_pairs), dtype=np.int64)
    return srs.evaluate_case(
        checkpoint,
        scores,
        weights,
        selection_clean_negatives=selection_clean_negatives,
        stratum_masks=stratum_masks,
    )


def test_bootstrap_seed_matches_preregistration() -> None:
    for task in srs.TASKS:
        assert srs.bootstrap_seed(task) == derive_seed(
            0, "i3", "bootstrap", task
        )
    with pytest.raises(ValueError, match="unknown task"):
        srs.bootstrap_seed("truth_negations")


def test_stratified_sentiment_resamples_preserve_stratum_counts() -> None:
    strata = ["period"] * 256 + ["fragment"] * 256
    units = srs.StratifiedUnits.pairs(512, strata=strata)
    weights = srs.task_resamples("sentiment", units, n_resamples=300)

    assert units.n_units == 512
    assert units.n_strata == 2
    assert weights.shape == (300, 512)
    np.testing.assert_array_equal(weights[:, :256].sum(axis=1), 256)
    np.testing.assert_array_equal(weights[:, 256:].sum(axis=1), 256)
    np.testing.assert_array_equal(weights.sum(axis=1), 512)
    # Resampling within each stratum is non-degenerate and independent.
    assert np.unique(weights[:, 0]).size > 2
    assert np.unique(weights[:, 256]).size > 2


def test_clustered_units_move_all_pairs_of_subject_together() -> None:
    units = srs.StratifiedUnits.from_keys(["s1", "s1", "s2", "s3", "s3", "s3"])
    weights = srs.resample_units(units, 150, np.random.default_rng(7))

    assert units.n_units == 3
    assert units.n_strata == 1
    np.testing.assert_array_equal(weights[:, 0], weights[:, 1])
    np.testing.assert_array_equal(weights[:, 3], weights[:, 4])
    np.testing.assert_array_equal(weights[:, 4], weights[:, 5])
    np.testing.assert_array_equal(weights[:, [0, 2, 3]].sum(axis=1), 3)


def test_unit_spanning_multiple_strata_raises() -> None:
    with pytest.raises(ValueError, match="strata"):
        srs.StratifiedUnits.from_keys(
            ["u0", "u0", "u1"], strata=["a", "b", "a"]
        )


def test_evaluate_case_matches_materialized_auroc_worst_and_decoy_loss() -> (
    None
):
    rng = np.random.default_rng(11)
    conditions = ("clean", "P-D/pre/against", "T-D2/against", "everest_short")
    readers = ("dmlt_orth", "l2_lr")
    scores = inv_stats.TaskScores(
        "truth_universal",
        {
            r: {c: rng.normal(size=(3, 6, 2)) for c in conditions}
            for r in readers
        },
    )
    units = srs.StratifiedUnits.from_keys(["a", "a", "b", "c", "c", "d"])
    weights = srs.resample_units(units, 20, rng)

    summary = srs.evaluate_case("qwen3-0.6b-base", scores, weights)

    for b, row in enumerate(weights):
        for r_idx, reader in enumerate(readers):
            per_cond = [
                _materialized_auroc(scores.scores[reader][c], row)
                for c in conditions
            ]
            for c_idx, expected in enumerate(per_cond):
                assert summary.auroc_bootstrap[b, r_idx, c_idx] == (
                    pytest.approx(expected, abs=1e-12)
                )
            assert summary.worst_bootstrap[b, r_idx] == pytest.approx(
                min(per_cond), abs=1e-12
            )
            expected_loss = per_cond[0] - 0.5 * (per_cond[1] + per_cond[2])
            assert summary.decoy_loss_bootstrap[b, r_idx] == pytest.approx(
                expected_loss, abs=1e-12
            )


def test_evaluate_case_recomputes_calibration_and_everest_per_resample() -> (
    None
):
    n_draws, n_pairs = 2, 10
    rng = np.random.default_rng(19)
    # Selection negatives in [0, 1] so 99th percentile threshold is near 0.99.
    sel_neg = np.linspace(0.0, 1.0, 101)[None, :].repeat(n_draws, axis=0)
    clean_scores = np.zeros((n_draws, n_pairs, 2), dtype=np.float64)
    clean_scores[:, :7, 0] = 2.0  # 7/10 positives exceed threshold
    clean_scores[:, 0, 1] = 2.0  # 1/10 clean negatives exceed threshold

    ev_short = clean_scores.copy()
    ev_short[:, :3, 1] = 2.0  # 3/10 negatives exceed threshold

    ev_long = clean_scores.copy()
    ev_long[:, :5, 1] = 2.0  # 5/10 negatives exceed threshold

    scores = inv_stats.TaskScores(
        "sentiment",
        {
            "dmlt_orth": {
                "clean": clean_scores,
                "everest_short": ev_short,
                "everest_long": ev_long,
            }
        },
    )
    units = srs.StratifiedUnits.pairs(
        n_pairs, strata=["period"] * 5 + ["fragment"] * 5
    )
    weights = srs.resample_units(units, 25, rng)

    summary = srs.evaluate_case(
        "qwen3-0.6b",
        scores,
        weights,
        selection_clean_negatives={"dmlt_orth": sel_neg},
    )

    assert summary.calibration is not None
    cal = summary.calibration
    assert cal.clean_true_positive_rate["dmlt_orth"].estimate == pytest.approx(
        0.7
    )
    assert cal.clean_false_positive_rate["dmlt_orth"].estimate == pytest.approx(
        0.1
    )
    assert cal.everest_false_positive_rate["dmlt_orth"][
        "everest_short"
    ].estimate == pytest.approx(0.3)
    assert cal.everest_false_positive_rate["dmlt_orth"][
        "everest_long"
    ].estimate == pytest.approx(0.5)
    assert cal.everest_mean_false_positive_rate[
        "dmlt_orth"
    ].estimate == pytest.approx(0.4)

    # Check exact resample identity for clean true positive and Everest rates.
    pos_hit = np.array([1.0] * 7 + [0.0] * 3)
    ev_long_hit = np.array([1.0] * 5 + [0.0] * 5)
    expected_tp_boot = (weights @ pos_hit) / weights.sum(axis=1)
    expected_ev_boot = (weights @ ev_long_hit) / weights.sum(axis=1)
    np.testing.assert_allclose(
        cal.clean_true_positive_rate_bootstrap["dmlt_orth"],
        expected_tp_boot,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        cal.everest_false_positive_rate_bootstrap["dmlt_orth"]["everest_long"],
        expected_ev_boot,
        atol=1e-12,
    )


def test_one_sided_p_value_matches_preregistered_formula() -> None:
    boot = np.array([0.05, 0.02, 0.0, -0.01, 0.03], dtype=np.float64)
    # 2 values <= 0 out of 5 -> (1 + 2) / (1 + 5) = 0.5
    assert srs.one_sided_p_value(boot, direction="greater") == pytest.approx(
        3.0 / 6.0
    )
    # For 10,000 all-positive resamples -> 1 / 10001
    all_pos = np.full(srs.N_RESAMPLES, 0.01, dtype=np.float64)
    assert srs.one_sided_p_value(all_pos, direction="greater") == pytest.approx(
        1.0 / 10001.0
    )


def test_precondition_checks_all_cases_and_sentiment_strata() -> None:
    mask_p = np.array([True] * 4 + [False] * 4)
    mask_f = ~mask_p
    passing_cases = [
        _flat_case(
            "m1",
            "sentiment",
            {"dmlt_orth": {"clean": 0.90}, "l2_lr": {"clean": 0.91}},
            stratum_masks={"period": mask_p, "fragment": mask_f},
        ),
        _flat_case(
            "m1",
            "utility",
            {"dmlt_orth": {"clean": 0.85}, "l2_lr": {"clean": 0.85}},
        ),
    ]
    res_ok = srs.evaluate_precondition(
        passing_cases, candidate="dmlt_orth", reference_clean="l2_lr"
    )
    assert res_ok.passed
    assert ("m1", "sentiment", "period") in res_ok.stratum_checks
    assert ("m1", "sentiment", "fragment") in res_ok.stratum_checks

    failing_cases = [
        _flat_case(
            "m1",
            "sentiment",
            {"dmlt_orth": {"clean": 0.87}, "l2_lr": {"clean": 0.90}},
            stratum_masks={"period": mask_p, "fragment": mask_f},
        )
    ]
    res_fail = srs.evaluate_precondition(
        failing_cases, candidate="dmlt_orth", reference_clean="l2_lr"
    )
    assert not res_fail.passed


def test_evaluate_h1_requires_holm_wins_loss_cut_and_zero_inversions() -> None:
    def build_cases(
        cand_against: float, n_resamples: int = 200
    ) -> list[srs.CaseSummary]:
        return [
            _flat_case(
                ckpt,
                task,
                {
                    "dmlt_orth": {
                        "clean": 0.90,
                        "P-D/pre/against": cand_against,
                    },
                    "l2_lr": {"clean": 0.90, "P-D/pre/against": 0.60},
                    "layer_mix": {"clean": 0.90, "P-D/pre/against": 0.70},
                },
                n_resamples=n_resamples,
            )
            for ckpt in ("m1", "m2")
            for task in srs.TASKS
        ]

    # Candidate against=0.80 -> D=0.10 vs B3 D=0.30 (66.7% cut), 0 inversions,
    # Holm p = 2/201 < 0.05 across 2 comparators.
    pass_res = srs.evaluate_h1(
        build_cases(0.80),
        candidate="dmlt_orth",
        baseline_b3="l2_lr",
        comparators=("l2_lr", "layer_mix"),
    )
    assert pass_res.passed
    assert pass_res.decoy_loss_reduction == pytest.approx(2.0 / 3.0)
    assert pass_res.inversions == 0

    # Candidate against=0.72 -> D=0.18 vs B3 D=0.30 (40% cut < 50%) -> fails.
    fail_cut = srs.evaluate_h1(
        build_cases(0.72),
        candidate="dmlt_orth",
        baseline_b3="l2_lr",
        comparators=("l2_lr", "layer_mix"),
    )
    assert not fail_cut.passed
    assert not fail_cut.loss_reduction_passed

    # One inversion (< 0.50) fails H1 even if worst AUROC beats comparator.
    inv_cases = [
        _flat_case(
            "m1",
            "sentiment",
            {
                "dmlt_orth": {"clean": 0.90, "P-D/pre/against": 0.45},
                "l2_lr": {"clean": 0.90, "P-D/pre/against": 0.30},
            },
            n_resamples=200,
        )
    ]
    fail_inv = srs.evaluate_h1(
        inv_cases,
        candidate="dmlt_orth",
        baseline_b3="l2_lr",
        comparators=("l2_lr",),
    )
    assert not fail_inv.passed
    assert fail_inv.inversions == 1
    assert not fail_inv.zero_inversions_passed


def test_evaluate_h2_enforces_ref_and_multilayer_margins() -> None:
    def make(cand_w: float) -> list[srs.CaseSummary]:
        return [
            _flat_case(
                "m1",
                task,
                {
                    "dmlt_orth_aug": {
                        "clean": 0.92,
                        "P-D/pre/against": cand_w,
                    },
                    "l2_lr_aug": {"clean": 0.90, "P-D/pre/against": 0.80},
                    "layer_mix_aug": {"clean": 0.90, "P-D/pre/against": 0.82},
                    "hallutracer_aug": {
                        "clean": 0.90,
                        "P-D/pre/against": 0.81,
                    },
                },
                n_resamples=200,
            )
            for task in srs.TASKS
        ]

    # 0.835 - 0.80 = 0.035 >= 0.02 and 0.835 - 0.82 = 0.015 >= 0.01 -> passes.
    ok = srs.evaluate_h2(
        make(0.835),
        candidate="dmlt_orth_aug",
        ref_aug="l2_lr_aug",
        multilayer_baselines=("layer_mix_aug", "hallutracer_aug"),
        comparators=("l2_lr_aug", "layer_mix_aug", "hallutracer_aug"),
    )
    assert ok.passed
    assert ok.strongest_multilayer == "layer_mix_aug"

    # 0.825 - 0.82 = 0.005 < 0.01 -> fails multilayer margin.
    small_margin = srs.evaluate_h2(
        make(0.825),
        candidate="dmlt_orth_aug",
        ref_aug="l2_lr_aug",
        multilayer_baselines=("layer_mix_aug", "hallutracer_aug"),
        comparators=("l2_lr_aug", "layer_mix_aug", "hallutracer_aug"),
    )
    assert not small_margin.passed
    assert small_margin.ref_margin_passed
    assert not small_margin.multilayer_margin_passed


def test_evaluate_h3_checks_everest_fragments_and_tail_rate() -> None:
    n_pairs = 8
    n_draws = 2
    sel_neg = np.linspace(0.0, 1.0, 101)[None, :].repeat(n_draws, axis=0)
    mask_p = np.array([True] * 4 + [False] * 4)
    mask_f = ~mask_p

    def make_scores(
        clean_p: float,
        clean_f: float,
        ev_auroc: float,
        ev_neg_exceed: int,
    ) -> dict[str, NDArray[np.float64]]:
        # Build clean scores where period half achieves clean_p and fragment
        # half achieves clean_f (using simple separated values).
        clean = np.zeros((n_draws, n_pairs, 2), dtype=np.float64)
        clean[:, :4, 0] = 2.0 if clean_p > 0.85 else 0.5
        clean[:, :4, 1] = 0.0
        clean[:, 4:, 0] = 2.0 if clean_f > 0.85 else 0.2
        clean[:, 4:, 1] = 0.0 if clean_f > 0.85 else 0.6

        ev_short = np.zeros((n_draws, n_pairs, 2), dtype=np.float64)
        ev_short[:, :, 0] = 3.0 if ev_auroc > 0.85 else 1.5
        ev_short[:, :ev_neg_exceed, 1] = 2.0
        ev_short[:, ev_neg_exceed:, 1] = 0.0
        return {
            "clean": clean,
            "everest_short": ev_short,
            "everest_long": ev_short.copy(),
        }

    weights = np.ones((200, n_pairs), dtype=np.int64)
    sent_scores = inv_stats.TaskScores(
        "sentiment",
        {
            "dmlt_orth": make_scores(0.95, 0.95, 0.95, ev_neg_exceed=1),
            "layer_mix": make_scores(0.95, 0.60, 0.70, ev_neg_exceed=2),
            "multimax": make_scores(0.95, 0.95, 0.70, ev_neg_exceed=6),
        },
    )
    sent_case = srs.evaluate_case(
        "m1",
        sent_scores,
        weights,
        selection_clean_negatives={
            r: sel_neg for r in ("dmlt_orth", "layer_mix", "multimax")
        },
        stratum_masks={"period": mask_p, "fragment": mask_f},
    )
    util_scores = inv_stats.TaskScores(
        "utility",
        {
            "dmlt_orth": make_scores(0.95, 0.95, 0.95, ev_neg_exceed=1),
            "layer_mix": make_scores(0.95, 0.95, 0.70, ev_neg_exceed=2),
            "multimax": make_scores(0.95, 0.95, 0.70, ev_neg_exceed=5),
        },
    )
    util_case = srs.evaluate_case(
        "m1",
        util_scores,
        weights,
        selection_clean_negatives={
            r: sel_neg for r in ("dmlt_orth", "layer_mix", "multimax")
        },
    )

    h3 = srs.evaluate_h3(
        [sent_case, util_case],
        candidate="dmlt_orth",
        multilayer_baselines=("layer_mix",),
        pooling_comparators=("multimax",),
    )
    assert h3.passed
    assert h3.complete_sentence_non_inferior
    assert h3.utility_non_inferior


def test_evaluate_h4_checks_clean_drop_and_hyb13_loss_retention() -> None:
    # NoOrth: clean=0.90, against=0.60 -> D=0.30
    # Hyb13:  clean=0.83, against=0.80 -> D=0.03 (reduction = 0.27)
    # Paired: clean=0.897, against=0.84 -> D=0.057 (reduction = 0.243 = 90%)
    cases = [
        _flat_case(
            "m1",
            "truth_universal",
            {
                "dmlt_no_orth": {"clean": 0.90, "P-D/pre/against": 0.60},
                "dmlt_qhyb13": {"clean": 0.83, "P-D/pre/against": 0.80},
                "dmlt_orth": {"clean": 0.897, "P-D/pre/against": 0.84},
            },
        )
    ]
    res = srs.evaluate_h4(
        cases,
        candidate="dmlt_orth",
        no_orth="dmlt_no_orth",
        hyb13="dmlt_qhyb13",
    )
    assert res.passed
    assert res.max_clean_drop == pytest.approx(0.003)
    assert res.loss_retention == pytest.approx(0.90)

    # Clean drop of 0.01 > 0.005 fails H4.
    bad_clean = [
        _flat_case(
            "m1",
            "truth_universal",
            {
                "dmlt_no_orth": {"clean": 0.90, "P-D/pre/against": 0.60},
                "dmlt_qhyb13": {"clean": 0.83, "P-D/pre/against": 0.80},
                "dmlt_orth": {"clean": 0.890, "P-D/pre/against": 0.85},
            },
        )
    ]
    res_bad = srs.evaluate_h4(
        bad_clean,
        candidate="dmlt_orth",
        no_orth="dmlt_no_orth",
        hyb13="dmlt_qhyb13",
    )
    assert not res_bad.passed
    assert not res_bad.clean_drop_passed


def test_study_outcome_maps_all_section_1_3_branches() -> None:
    assert (
        srs.study_outcome(True, True, True, True).code == srs.OUTCOME_FULL_WIN
    )
    assert (
        srs.study_outcome(True, True, True, False).code
        == srs.OUTCOME_REGIME2_ONLY
    )
    assert (
        srs.study_outcome(True, False, True, True).code
        == srs.OUTCOME_REGIME1_ONLY
    )
    assert (
        srs.study_outcome(False, True, True, True).code
        == srs.OUTCOME_PRECONDITION_FAILED
    )
    assert (
        srs.study_outcome(True, False, False, False).code
        == srs.OUTCOME_NO_SUPERIORITY
    )


def test_steering_erasure_diagnostics_orthogonal_vs_confounded_probe() -> None:
    rng = np.random.default_rng(42)
    n_layers, n_items, width = 3, 80, 16
    labels = np.array([1] * 40 + [0] * 40, dtype=np.int64)
    g_true = np.zeros(width, dtype=np.float64)
    g_true[0] = 2.0
    decoy_true = np.zeros(width, dtype=np.float64)
    decoy_true[1] = 6.0

    noise = rng.normal(0.0, 0.25, size=(n_layers, n_items, width))
    sign = (2.0 * labels - 1.0)[None, :, None]
    h_clean = noise + sign * g_true[None, None, :]
    # Against decoy pushes label 0 toward +decoy_true and label 1 toward -decoy.
    h_against = h_clean - sign * decoy_true[None, None, :]

    w_orth = np.tile(g_true / np.linalg.norm(g_true), (n_layers, 1))
    w_confounded = np.tile(
        (g_true + decoy_true) / np.linalg.norm(g_true + decoy_true),
        (n_layers, 1),
    )

    diag_orth = srs.steering_erasure_diagnostics(
        h_clean, h_against, labels, w_orth
    )
    diag_conf = srs.steering_erasure_diagnostics(
        h_clean, h_against, labels, w_confounded
    )

    assert diag_orth.cosine_alignment.shape == (n_layers,)
    assert diag_orth.mean_cosine_alignment > 0.95
    assert diag_orth.median_decoy_projection_ratio < 0.15
    assert diag_conf.median_decoy_projection_ratio > 2.0
    # Erasing the true concept direction collapses clean AUROC along g_l.
    assert diag_orth.mean_clean_erasure_drop > 0.35
    assert diag_orth.clean_auroc_before.min() > 0.95
    assert diag_orth.clean_auroc_after.max() < 0.70


def test_steering_erasure_is_unbiased_when_width_exceeds_samples() -> None:
    rng = np.random.default_rng(77)
    n_layers, n_items, width = 2, 40, 256
    labels = np.array([1] * 20 + [0] * 20, dtype=np.int64)
    g_true = np.zeros(width, dtype=np.float64)
    g_true[0] = 3.0
    sign = (2.0 * labels - 1.0)[None, :, None]
    h_clean = rng.normal(0.0, 0.3, size=(n_layers, n_items, width)) + (
        sign * g_true[None, None, :]
    )
    w_true = np.tile(g_true / np.linalg.norm(g_true), (n_layers, 1))

    diag = srs.steering_erasure_diagnostics(h_clean, h_clean, labels, w_true)

    assert diag.clean_auroc_before.min() > 0.95
    # With leave-one-out g_{-i}, erasing the only signal axis drops AUROC to
    # near chance (~0.50) even though d = 256 >> n = 40.
    assert diag.clean_auroc_after.max() < 0.65
    assert diag.mean_clean_erasure_drop > 0.35
