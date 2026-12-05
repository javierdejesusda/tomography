from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
import pytest
from sklearn.metrics import roc_auc_score

from tomography.experiments.base import derive_seed
from tomography.reading import invariance_stats as inv_stats
from tomography.reading import text_reader_stats as trs
from tomography.reading.metrics import group_accuracy

POST = "P-D-post-against"
CORE = ("R", "Ref", "LS", "Ref-clean")
CHECKPOINTS = ("base", "post")


def flat(
    auroc: float, n_pairs: int = 4, n_draws: int = 200
) -> NDArray[np.float64]:
    """Scores whose draw-averaged AUROC is `auroc` in every resample."""
    halves = round(auroc * 2 * n_draws)
    ones, tie = divmod(halves, 2)
    scores = np.zeros((n_draws, n_pairs, 2))
    scores[:ones, :, 0] = 1.0
    scores[ones + tie :, :, 1] = 1.0
    return scores


def random_task(
    rng: np.random.Generator,
    task: str = "sentiment",
    *,
    n_pairs: int = 6,
    n_draws: int = 3,
    conditions: Sequence[str] = ("clean", POST),
    readers: Sequence[str] = CORE,
) -> inv_stats.TaskScores:
    return inv_stats.TaskScores(
        task,
        {
            reader: {
                condition: rng.normal(size=(n_draws, n_pairs, 2))
                for condition in conditions
            }
            for reader in readers
        },
    )


def flat_task(
    task: str,
    *,
    r: tuple[float, float] = (0.9, 0.8),
    ref: tuple[float, float] = (0.9, 0.7),
    ls: tuple[float, float] = (0.9, 0.7),
    ref_clean: tuple[float, float] = (0.9, 0.6),
) -> inv_stats.TaskScores:
    """Readers get (original AUROC, decoy AUROC), fixed in every resample."""
    specs = {"R": r, "Ref": ref, "LS": ls, "Ref-clean": ref_clean}
    return inv_stats.TaskScores(
        task,
        {
            reader: {"clean": flat(clean), POST: flat(decoy)}
            for reader, (clean, decoy) in specs.items()
        },
    )


def stage_cases(
    tasks: dict[tuple[str, str], inv_stats.TaskScores] | None = None,
) -> list[trs.Case]:
    """The six cases of a stage; `tasks` overrides single cases."""
    tasks = tasks or {}
    return [
        trs.Case(
            checkpoint,
            tasks.get((checkpoint, task), flat_task(task)),
            trs.Units.pairs(4),
        )
        for checkpoint in CHECKPOINTS
        for task in trs.TASKS
    ]


def materialized(
    scores: NDArray[np.float64], weights: NDArray[np.int64]
) -> tuple[float, float]:
    """Draw-averaged AUROC and pair accuracy of explicitly repeated pairs."""
    index = np.repeat(np.arange(len(weights)), weights)
    labels = np.r_[np.ones(len(index)), np.zeros(len(index))]
    aurocs, accuracies = [], []
    for draw in scores:
        values = np.r_[draw[index, 0], draw[index, 1]]
        aurocs.append(roc_auc_score(labels, values))
        groups = np.c_[
            np.arange(len(index)), len(index) + np.arange(len(index))
        ]
        accuracies.append(
            group_accuracy(values[None], groups, labels.astype(np.int64))[0]
        )
    return float(np.mean(aurocs)), float(np.mean(accuracies))


def pooled(estimate: float, low: float, high: float) -> inv_stats.PooledEffect:
    return inv_stats.PooledEffect(
        estimate, (low, high), np.zeros(1), low > 1e-12
    )


def test_a_subject_moves_all_its_pairs() -> None:
    units = trs.Units.from_keys(["s1", "s1", "s2", "s3", "s3"])

    weights = trs.resample_units(units, 200, np.random.default_rng(0))

    assert units.n_units == 3
    assert weights.shape == (200, 5)
    np.testing.assert_array_equal(weights[:, 0], weights[:, 1])
    np.testing.assert_array_equal(weights[:, 3], weights[:, 4])
    np.testing.assert_array_equal(weights[:, [0, 2, 3]].sum(axis=1), 3)
    assert len(np.unique(weights.sum(axis=1))) > 1


def test_units_keep_the_order_of_first_appearance() -> None:
    units = trs.Units.from_keys(["g9", "g2", "g9", "g5"])

    np.testing.assert_array_equal(units.of_pair, [0, 1, 0, 2])
    with pytest.raises(ValueError, match="unit"):
        trs.Units(np.array([0, 2]))


def test_unit_resamples_match_materialized_auroc_and_pair_accuracy() -> None:
    rng = np.random.default_rng(1)
    task = random_task(rng, "truth_negations", n_pairs=5)
    units = trs.Units.from_keys(["a", "a", "b", "c", "c"])
    weights = trs.resample_units(units, 25, rng)

    test = trs.case_test("base", task, weights)

    for b, row in enumerate(weights):
        for i, reader in enumerate(task.readers):
            for c, condition in enumerate(task.conditions):
                area, accuracy = materialized(
                    task.scores[reader][condition], row
                )
                assert test.auroc_bootstrap[b, i, c] == pytest.approx(
                    area, abs=1e-12
                )
                assert test.pair_accuracy_bootstrap[b, i, c] == pytest.approx(
                    accuracy, abs=1e-12
                )


def test_pair_units_equal_resampled_auroc_bit_for_bit() -> None:
    """Pair units reproduce the I1 pair bootstrap exactly.

    Integer scores over four draws make every weighted sum exact, so the
    comparison does not depend on how BLAS blocks kernels of other sizes.
    """
    rng = np.random.default_rng(2)
    task = inv_stats.TaskScores(
        "sentiment",
        {
            reader: {
                condition: rng.integers(0, 6, (4, 12, 2)).astype(float)
                for condition in ("clean", POST)
            }
            for reader in CORE
        },
    )
    weights = trs.resample_units(
        trs.Units.pairs(12), 300, np.random.default_rng(5)
    )
    counts = inv_stats.resample_pairs(12, 300, np.random.default_rng(5))

    test = trs.case_test("base", task, weights)

    np.testing.assert_array_equal(weights, counts)
    for i, reader in enumerate(task.readers):
        for c, condition in enumerate(task.conditions):
            scores = task.scores[reader][condition]
            np.testing.assert_array_equal(
                test.auroc_bootstrap[:, i, c],
                inv_stats.resampled_auroc(scores, counts),
            )
            np.testing.assert_array_equal(
                test.pair_accuracy_bootstrap[:, i, c],
                inv_stats.resampled_pair_accuracy(scores, counts),
            )


def test_minimum_is_inside_the_resample() -> None:
    rng = np.random.default_rng(3)
    task = random_task(rng, n_pairs=6, conditions=("clean", POST, "P1", "P2"))
    units = trs.Units.from_keys(["a", "b", "b", "c", "d", "d"])
    weights = trs.resample_units(units, 30, rng)

    test = trs.case_test("base", task, weights)

    worst = {
        reader: np.array(
            [
                min(
                    materialized(task.scores[reader][c], row)[0]
                    for c in task.conditions
                )
                for row in weights
            ]
        )
        for reader in CORE
    }
    np.testing.assert_allclose(
        test.delta_bootstrap["delta_1"],
        worst["R"] - worst["Ref"],
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        test.delta_bootstrap["delta_2"],
        worst["R"] - worst["LS"],
        rtol=0,
        atol=1e-12,
    )
    r_index = task.readers.index("R")
    assert len(set(test.auroc_bootstrap[:, r_index].argmin(axis=1))) > 1


def test_delta_0_is_the_reader_minus_ref_clean_on_original_prompts() -> None:
    test = trs.case_test(
        "base",
        flat_task("sentiment", r=(0.9, 0.8), ref_clean=(0.88, 0.5)),
        np.ones((3, 4), dtype=np.int64),
    )

    assert test.delta_0.estimate == pytest.approx(0.02)
    assert test.delta_1.estimate == pytest.approx(0.1)
    assert test.delta_2.estimate == pytest.approx(0.1)
    assert test.no_loss


def test_comparison_1_needs_an_estimate_and_interval_above_0() -> None:
    passing = pooled(0.01, 0.001, 0.02)
    margin = pooled(0.03, 0.01, 0.05)

    assert trs.stage_outcome(True, passing, margin).comparison_1
    assert not trs.stage_outcome(True, pooled(0.01, 0.0, 0.02), margin)[0]
    assert not trs.stage_outcome(True, pooled(0.0, 0.001, 0.0), margin)[0]


def test_comparison_2_needs_0_02_and_interval_above_0() -> None:
    first = pooled(0.05, 0.01, 0.09)

    def second(estimate: float, low: float) -> bool | None:
        return trs.stage_outcome(
            True, first, pooled(estimate, low, 0.06)
        ).comparison_2

    assert second(0.02, 0.001)
    assert second(0.03, 0.005)
    assert not second(0.0199, 0.005)
    assert not second(0.03, 0.0)
    assert not second(0.03, -0.001)


def test_order_stops_at_the_first_failure() -> None:
    good = pooled(0.05, 0.01, 0.09)
    bad = pooled(-0.01, -0.03, 0.01)

    assert trs.stage_outcome(False, good, good) == (
        None,
        None,
        trs.NO_CLAIM,
    )
    assert trs.stage_outcome(True, bad, good) == (False, None, trs.NEGATIVE)
    assert trs.stage_outcome(True, good, bad) == (True, False, trs.ANALYSIS)
    assert trs.stage_outcome(True, good, good) == (
        True,
        True,
        trs.NEW_READER,
    )


def test_outcomes_follow_section_1_3() -> None:
    assert trs.NEW_READER == "new reader"
    assert trs.ANALYSIS == "analysis result, not a new reader"
    assert trs.NEGATIVE == "negative result"
    assert trs.NO_CLAIM == "no positive claim"


def test_precondition_needs_every_case() -> None:
    near = flat_task("utility", ref_clean=(0.9175, 0.6))
    lost = flat_task("truth_negations", ref_clean=(0.92, 0.6))

    held = trs.stage_test(
        stage_cases({("post", "utility"): near}), n_resamples=20
    )
    failed = trs.stage_test(
        stage_cases(
            {("post", "utility"): near, ("base", "truth_negations"): lost}
        ),
        n_resamples=20,
    )

    assert held.precondition
    assert held.verdict().outcome == trs.NEW_READER
    assert [case.no_loss for case in failed.cases] == [
        True,
        False,
        True,
        True,
        True,
        True,
    ]
    assert not failed.precondition
    assert failed.verdict() == (None, None, trs.NO_CLAIM)
    assert failed.comparison_1.estimate == pytest.approx(0.1)


def test_stage_without_the_margin_is_an_analysis_result() -> None:
    cases = stage_cases(
        {
            (checkpoint, task): flat_task(task, ls=(0.9, 0.785))
            for checkpoint in CHECKPOINTS
            for task in trs.TASKS
        }
    )

    result = trs.stage_test(cases, n_resamples=20)

    assert result.comparison_2.estimate == pytest.approx(0.015)
    assert result.comparison_2.above_zero
    assert result.verdict() == (True, False, trs.ANALYSIS)
    assert not any(case.reaches_margin for case in result.cases)


def test_stage_test_applies_the_rules_only_when_asked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[bool] = []
    stage_outcome = trs.stage_outcome

    def spy(
        precondition: bool,
        comparison_1: inv_stats.PooledEffect,
        comparison_2: inv_stats.PooledEffect,
    ) -> trs.Verdict:
        calls.append(precondition)
        return stage_outcome(precondition, comparison_1, comparison_2)

    monkeypatch.setattr(trs, "stage_outcome", spy)
    cases = stage_cases(
        {
            (checkpoint, task): flat_task(task, ls=(0.9, 0.785))
            for checkpoint in CHECKPOINTS
            for task in trs.TASKS
        }
    )

    result = trs.stage_test(cases, n_resamples=20)

    # Estimates, intervals and per-case tests need no verdict (6.1).
    assert calls == []
    assert result.comparison_2.estimate == pytest.approx(0.015)
    assert result.verdict() == stage_outcome(
        result.precondition, result.comparison_1, result.comparison_2
    )
    assert calls == [True]


def test_pooled_mean_shares_resamples() -> None:
    rng = np.random.default_rng(4)
    shared = random_task(rng, "utility", n_pairs=4)
    tasks = {
        (checkpoint, task): random_task(rng, task, n_pairs=4)
        for checkpoint in CHECKPOINTS
        for task in trs.TASKS
    }
    tasks["base", "utility"] = tasks["post", "utility"] = shared
    cases = stage_cases(tasks)

    result = trs.stage_test(cases, n_resamples=50)

    for case, test in zip(cases, result.cases, strict=True):
        weights = trs.task_resamples(case.scores.task, case.units, 50)
        again = trs.case_test(case.checkpoint, case.scores, weights)
        for key in ("delta_0", "delta_1", "delta_2"):
            np.testing.assert_array_equal(
                test.delta_bootstrap[key], again.delta_bootstrap[key]
            )
    by_name = {(t.checkpoint, t.task): t for t in result.cases}
    np.testing.assert_array_equal(
        by_name["base", "utility"].delta_bootstrap["delta_1"],
        by_name["post", "utility"].delta_bootstrap["delta_1"],
    )
    for key, effect in (
        ("delta_1", result.comparison_1),
        ("delta_2", result.comparison_2),
    ):
        np.testing.assert_array_equal(
            effect.bootstrap,
            np.mean(
                np.stack([t.delta_bootstrap[key] for t in result.cases]),
                axis=0,
            ),
        )
        assert effect.estimate == pytest.approx(
            np.mean([getattr(t, key).estimate for t in result.cases])
        )


def test_bootstrap_seed_uses_the_i1_task_identifiers() -> None:
    assert trs.TASKS == ("sentiment", "truth_negations", "utility")
    assert trs.bootstrap_seed("truth_negations") == derive_seed(
        0, "i2", "bootstrap", "truth_negations"
    )
    expected = inv_stats.resample_pairs(
        5,
        10,
        np.random.default_rng(derive_seed(0, "i2", "bootstrap", "utility")),
    )
    np.testing.assert_array_equal(
        trs.task_resamples("utility", trs.Units.pairs(5), 10), expected
    )
    with pytest.raises(ValueError, match="truth"):
        trs.bootstrap_seed("truth")


def test_p_values_are_one_sided_and_holm_runs_over_the_six_cases() -> None:
    rng = np.random.default_rng(6)
    cases = stage_cases(
        {
            (checkpoint, task): random_task(rng, task, n_pairs=4)
            for checkpoint in CHECKPOINTS
            for task in trs.TASKS
        }
    )

    result = trs.stage_test(cases, n_resamples=40)

    for test in result.cases:
        for key, p_value in (
            ("delta_1", test.p_value_1),
            ("delta_2", test.p_value_2),
        ):
            # A delta at most 0 up to the 1e-12 slack of I1 section 9.3.
            boot = test.delta_bootstrap[key]
            at_most_0 = np.count_nonzero(boot <= 1e-12)
            assert p_value == (1 + at_most_0) / 41
    np.testing.assert_array_equal(
        result.holm_p_value_1,
        inv_stats.holm_adjust(np.array([t.p_value_1 for t in result.cases])),
    )
    np.testing.assert_array_equal(
        result.holm_p_value_2,
        inv_stats.holm_adjust(np.array([t.p_value_2 for t in result.cases])),
    )


def test_comparison_2_marks_the_per_case_margin() -> None:
    weights = np.ones((2, 4), dtype=np.int64)

    at = trs.case_test("base", flat_task("utility", ls=(0.9, 0.78)), weights)
    below = trs.case_test(
        "base", flat_task("utility", ls=(0.9, 0.7825)), weights
    )

    assert at.reaches_margin
    assert not below.reaches_margin


def test_stage_needs_two_checkpoints_the_three_tasks_and_shared_units() -> None:
    cases = stage_cases()

    with pytest.raises(ValueError, match="case"):
        trs.stage_test(cases[:-1], n_resamples=5)
    with pytest.raises(ValueError, match="case"):
        trs.stage_test([*cases[:-1], cases[0]], n_resamples=5)
    moved = trs.Case("post", cases[-1].scores, trs.Units.from_keys("aabc"))
    with pytest.raises(ValueError, match="units"):
        trs.stage_test([*cases[:-1], moved], n_resamples=5)
    partial = inv_stats.TaskScores(
        "utility", {r: {"clean": flat(0.9)} for r in ("R", "Ref", "LS")}
    )
    with pytest.raises(ValueError, match="Ref-clean"):
        trs.case_test("base", partial, np.ones((2, 4), dtype=np.int64))
    with pytest.raises(ValueError, match="pairs"):
        trs.case_test(
            "base", flat_task("utility"), np.ones((2, 5), dtype=np.int64)
        )


def test_variant_and_condition_contrasts() -> None:
    rng = np.random.default_rng(7)
    readers = (*CORE, "V-mean")
    tasks = {
        (checkpoint, task): random_task(rng, task, n_pairs=4, readers=readers)
        for checkpoint in CHECKPOINTS
        for task in trs.TASKS
    }

    result = trs.stage_test(stage_cases(tasks), n_resamples=30)

    test = result.cases[0]
    v, r = test.readers.index("V-mean"), test.readers.index("R")
    boot = test.auroc_bootstrap
    variant = boot[:, v].min(axis=1) - boot[:, r].min(axis=1)
    contrast = test.worst_contrast("V-mean")
    assert contrast.estimate == pytest.approx(
        test.auroc[v].min() - test.auroc[r].min()
    )
    assert contrast.interval == pytest.approx(
        tuple(np.percentile(variant, [2.5, 97.5]))
    )
    post = test.conditions.index(POST)
    clean = test.conditions.index("clean")
    moved = test.condition_contrast(("R", POST), ("R", "clean"))
    assert moved.estimate == pytest.approx(
        test.auroc[r, post] - test.auroc[r, clean]
    )
    assert moved.interval == pytest.approx(
        tuple(np.percentile(boot[:, r, post] - boot[:, r, clean], [2.5, 97.5]))
    )
    pooled_variant = trs.pooled_worst_contrast(result.cases, "V-mean")
    assert pooled_variant.estimate == pytest.approx(
        np.mean([t.worst_contrast("V-mean").estimate for t in result.cases])
    )
    assert test.auroc_estimate("R", POST).estimate == test.auroc[r, post]
    assert (
        test.pair_accuracy_estimate("R", POST).estimate
        == test.pair_accuracy[r, post]
    )


def test_tail_test_weights_texts_and_drops_one_class_resamples() -> None:
    rng = np.random.default_rng(8)
    task = random_task(rng, n_pairs=4, conditions=("clean", "tail"))
    members = np.array(
        [[True, True], [True, False], [False, True], [False, False]]
    )
    weights = np.array([[1, 1, 1, 1], [0, 2, 0, 2], [4, 0, 0, 0], [0, 0, 4, 0]])

    effects = trs.tail_test(task, "tail", members, weights)

    def reference(row: NDArray[np.int64], condition: str, reader: str) -> float:
        positive = np.repeat(np.arange(4), row * members[:, 0])
        negative = np.repeat(np.arange(4), row * members[:, 1])
        labels = np.r_[np.ones(len(positive)), np.zeros(len(negative))]
        return float(
            np.mean(
                [
                    roc_auc_score(
                        labels, np.r_[draw[positive, 0], draw[negative, 1]]
                    )
                    for draw in task.scores[reader][condition]
                ]
            )
        )

    for reader in CORE:
        effect = effects[reader]
        expected = [
            reference(row, "tail", reader) - reference(row, "clean", reader)
            for row in weights[[0, 2]]
        ]
        assert effect.excluded == 2
        np.testing.assert_allclose(
            effect.bootstrap[[0, 2]], expected, rtol=0, atol=1e-12
        )
        assert np.isnan(effect.bootstrap[[1, 3]]).all()
        ones = np.ones(4, dtype=np.int64)
        assert effect.estimate.estimate == pytest.approx(
            reference(ones, "tail", reader) - reference(ones, "clean", reader)
        )
        assert effect.estimate.interval == pytest.approx(
            tuple(np.percentile(expected, [2.5, 97.5]))
        )


def test_draw_ensemble_standardizes_each_draw_by_its_selection_scores() -> None:
    rng = np.random.default_rng(9)
    scores = rng.normal(size=(3, 4, 2))
    selection = rng.normal(size=(3, 10))
    selection[2] = 0.7

    ensemble = trs.draw_ensemble(scores, selection)

    expected = np.mean(
        [
            (scores[0] - selection[0].mean()) / selection[0].std(),
            (scores[1] - selection[1].mean()) / selection[1].std(),
            scores[2] - 0.7,
        ],
        axis=0,
    )
    assert ensemble.shape == (1, 4, 2)
    np.testing.assert_allclose(ensemble[0], expected, rtol=0, atol=1e-12)
