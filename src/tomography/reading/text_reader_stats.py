"""Bootstrap units and decision rules of the text-token reader study (I2).

Implements sections 6.1 to 6.6 of `docs/preregistration-text-reader.md` on
reader scores. Scores of one case (a checkpoint on a task) are an
`invariance_stats.TaskScores` whose conditions are the condition set of the
endpoint (section 4.4), the original prompt being the condition named
`clean`, and whose arrays have shape `(n_draws, n_pairs, 2)`.

A resample draws the units of section 6.2 (pairs in sentiment, subjects in
truth, linked groups in utility) with multinomial counts; every pair takes
the count of its unit. The AUROC of a resample is the weighted Mann-Whitney
statistic of `invariance_stats`, divided by the realized weight.
"""

from collections.abc import Hashable
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from tomography.experiments.base import derive_seed
from tomography.reading import invariance_stats as inv_stats

FloatArray = inv_stats.FloatArray
IntArray = inv_stats.IntArray
BoolArray = NDArray[np.bool_]

TaskName = Literal["sentiment", "truth_negations", "utility"]

# The I1 task identifiers, which also key the seeds (section 2.3; "truth"
# in the preregistration is I1's truth with negations).
TASKS: tuple[TaskName, ...] = ("sentiment", "truth_negations", "utility")
STUDY_TAG = "i2"
CHECKPOINTS_PER_STAGE = 2
READER = "R"
REFERENCE = "Ref"
LOGISTIC = "LS"
REFERENCE_CLEAN = "Ref-clean"
REQUIRED_READERS = (READER, REFERENCE, LOGISTIC, REFERENCE_CLEAN)
ORIGINAL = inv_stats.CLEAN
N_RESAMPLES = inv_stats.N_RESAMPLES
PRECONDITION_MARGIN = 0.02
COMPARISON_2_MARGIN = 0.02
DELTAS = ("delta_0", "delta_1", "delta_2")

NEW_READER = "new reader"
ANALYSIS = "analysis result, not a new reader"
NEGATIVE = "negative result"
NO_CLAIM = "no positive claim"

_TOL = inv_stats._TOL
_SCALE_FLOOR = 1e-8


@dataclass(frozen=True, eq=False)
class Units:
    """Resampling units of a test block (section 6.2).

    Attributes:
        of_pair: Unit index of each pair, in pair order. Units are numbered
            from 0 and every unit holds at least one pair.
    """

    of_pair: IntArray

    def __post_init__(self) -> None:
        """Validates the unit indices.

        Raises:
            ValueError: If the indices are not one-dimensional or a unit
                below the largest index holds no pair.
        """
        of_pair = np.asarray(self.of_pair, dtype=np.int64)
        if of_pair.ndim != 1 or not len(of_pair):
            raise ValueError("units need a one-dimensional index per pair")
        if of_pair.min() < 0 or len(np.unique(of_pair)) != of_pair.max() + 1:
            raise ValueError(
                "every unit from 0 to the largest must hold a pair"
            )
        object.__setattr__(self, "of_pair", of_pair)

    @property
    def n_units(self) -> int:
        """Number of units."""
        return int(self.of_pair.max()) + 1

    @property
    def n_pairs(self) -> int:
        """Number of pairs."""
        return len(self.of_pair)

    @classmethod
    def pairs(cls, n_pairs: int) -> "Units":
        """Makes every pair its own unit (sentiment).

        Args:
            n_pairs: Number of pairs.

        Returns:
            Units numbered as the pairs.
        """
        return cls(np.arange(n_pairs, dtype=np.int64))

    @classmethod
    def from_keys(cls, keys: Sequence[Hashable]) -> "Units":
        """Groups pairs by a key, such as a subject or a linked group.

        Args:
            keys: Key of each pair, in pair order.

        Returns:
            Units numbered in the order of first appearance of their key.
        """
        index: dict[Hashable, int] = {}
        return cls(
            np.array([index.setdefault(k, len(index)) for k in keys], np.int64)
        )

    def same_as(self, other: "Units") -> bool:
        """Returns whether both assign the same unit to every pair."""
        return np.array_equal(self.of_pair, other.of_pair)


def bootstrap_seed(task: str) -> int:
    """Returns the seed of the resample set of a task (section 6.2).

    Args:
        task: An I1 task identifier, one of `TASKS`.

    Returns:
        `derive_seed(0, "i2", "bootstrap", task)`.

    Raises:
        ValueError: If the task is not one of `TASKS`.
    """
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}; expected one of {TASKS}")
    return derive_seed(0, STUDY_TAG, "bootstrap", task)


def resample_units(
    units: Units, n_resamples: int, rng: np.random.Generator
) -> IntArray:
    """Draws resamples of units and gives each pair the count of its unit.

    Args:
        units: Units of the test block.
        n_resamples: Number of resamples.
        rng: Source of randomness.

    Returns:
        Pair weights of shape `(n_resamples, n_pairs)`.
    """
    counts = inv_stats.resample_pairs(units.n_units, n_resamples, rng)
    return np.asarray(counts[:, units.of_pair], dtype=np.int64)


def task_resamples(
    task: str, units: Units, n_resamples: int = N_RESAMPLES
) -> IntArray:
    """Returns the one resample set of a task, shared by every checkpoint.

    Args:
        task: An I1 task identifier, one of `TASKS`.
        units: Units of the test block of the task.
        n_resamples: Number of resamples.

    Returns:
        Pair weights of shape `(n_resamples, n_pairs)`.
    """
    rng = np.random.default_rng(bootstrap_seed(task))
    return resample_units(units, n_resamples, rng)


def estimate(point: float, bootstrap: FloatArray) -> inv_stats.Estimate:
    """Returns a point estimate with the percentile interval of its resamples.

    Args:
        point: The estimate on the observed data.
        bootstrap: The estimate in every resample.

    Returns:
        The point and its percentile interval.
    """
    return inv_stats.Estimate(
        float(point), inv_stats._percentile_interval(bootstrap)
    )


def _p_value(bootstrap: FloatArray) -> float:
    at_most_0 = np.count_nonzero(bootstrap <= _TOL)
    return float((1 + at_most_0) / (1 + len(bootstrap)))


@dataclass(frozen=True, eq=False)
class CaseTest:
    """Endpoint, contrasts and per-case tests of one case (6.1 to 6.5).

    Attributes:
        checkpoint: Checkpoint name.
        task: Task name.
        readers: Reader names, the order of the reader axis.
        conditions: Condition names, the order of the condition axis.
        auroc: Draw-averaged AUROC `A` of shape `(readers, conditions)`.
        auroc_bootstrap: `A` in every resample, shape
            `(n_resamples, readers, conditions)`.
        pair_accuracy: Draw-averaged pair accuracy, shaped as `auroc`.
        pair_accuracy_bootstrap: Pair accuracy in every resample.
        delta_0: `A(R, original) - A(Ref-clean, original)`.
        delta_1: `W(R) - W(Ref)`, comparison 1.
        delta_2: `W(R) - W(LS)`, comparison 2.
        delta_bootstrap: Each delta, by name, in every resample, with the
            minima recomputed inside each one.
        p_value_1: One-sided bootstrap p value for `delta_1 > 0`.
        p_value_2: One-sided bootstrap p value for `delta_2 > 0`.
        no_loss: Whether the lower bound of `delta_0` is above -0.02.
        reaches_margin: Whether `delta_2` is at least 0.02.
    """

    checkpoint: str
    task: str
    readers: tuple[str, ...]
    conditions: tuple[str, ...]
    auroc: FloatArray
    auroc_bootstrap: FloatArray
    pair_accuracy: FloatArray
    pair_accuracy_bootstrap: FloatArray
    delta_0: inv_stats.Estimate
    delta_1: inv_stats.Estimate
    delta_2: inv_stats.Estimate
    delta_bootstrap: Mapping[str, FloatArray]
    p_value_1: float
    p_value_2: float
    no_loss: bool
    reaches_margin: bool

    def _cell(self, reader: str, condition: str) -> tuple[int, int]:
        return self.readers.index(reader), self.conditions.index(condition)

    def auroc_estimate(self, reader: str, condition: str) -> inv_stats.Estimate:
        """Returns `A(reader, condition)` with its interval."""
        r, c = self._cell(reader, condition)
        return estimate(self.auroc[r, c], self.auroc_bootstrap[:, r, c])

    def pair_accuracy_estimate(
        self, reader: str, condition: str
    ) -> inv_stats.Estimate:
        """Returns the pair accuracy of a reader and condition."""
        r, c = self._cell(reader, condition)
        return estimate(
            self.pair_accuracy[r, c], self.pair_accuracy_bootstrap[:, r, c]
        )

    def worst_bootstrap(self, reader: str) -> FloatArray:
        """Returns `W(reader)` in every resample."""
        values = self.auroc_bootstrap[:, self.readers.index(reader)]
        return np.asarray(values.min(axis=1))

    def worst_contrast(
        self, reader: str, against: str = READER
    ) -> inv_stats.Estimate:
        """Returns `W(reader) - W(against)`, such as a variant minus R."""
        point = self.auroc[self.readers.index(reader)].min()
        point -= self.auroc[self.readers.index(against)].min()
        boot = self.worst_bootstrap(reader) - self.worst_bootstrap(against)
        return estimate(point, boot)

    def condition_contrast(
        self, first: tuple[str, str], second: tuple[str, str]
    ) -> inv_stats.Estimate:
        """Returns `A(first) - A(second)`, each a (reader, condition) cell.

        P-D before against P-D after the text, or Ref against Ref-clean on
        one condition, are such contrasts.
        """
        a, b = self._cell(*first), self._cell(*second)
        boot = self.auroc_bootstrap
        return estimate(
            self.auroc[a] - self.auroc[b],
            boot[:, a[0], a[1]] - boot[:, b[0], b[1]],
        )


def case_test(
    checkpoint: str, scores: inv_stats.TaskScores, weights: IntArray
) -> CaseTest:
    """Computes the endpoint and the tests of one case on given resamples.

    Args:
        checkpoint: Checkpoint name.
        scores: Scores of the case on the endpoint conditions, with at
            least R, Ref, LS and Ref-clean.
        weights: Pair weights of shape `(n_resamples, n_pairs)`, from
            `task_resamples`.

    Returns:
        The point values, their resampled values and the per-case tests.

    Raises:
        ValueError: If a required reader is missing or the weights do not
            have one column per pair.
    """
    missing = [r for r in REQUIRED_READERS if r not in scores.readers]
    if missing:
        raise ValueError(f"case {scores.task} lacks the readers {missing}")
    weights = np.asarray(weights, dtype=np.int64)
    if weights.ndim != 2 or weights.shape[1] != scores.n_pairs:
        raise ValueError(
            f"weights need {scores.n_pairs} pairs per resample, got"
            f" {weights.shape}"
        )
    kernel = inv_stats._Kernel(scores, scores.readers)
    ones = np.ones((1, scores.n_pairs), dtype=np.int64)
    auroc = kernel.aurocs(ones)[0]
    accuracy = kernel.pair_accuracy(ones)[0]
    boot_auroc = kernel.aurocs(weights)
    boot_accuracy = kernel.pair_accuracy(weights)
    index = {name: i for i, name in enumerate(scores.readers)}
    original = scores.conditions.index(ORIGINAL)
    worst, boot_worst = auroc.min(axis=1), boot_auroc.min(axis=2)
    r = index[READER]
    points = {
        "delta_0": auroc[r, original] - auroc[index[REFERENCE_CLEAN], original],
        "delta_1": worst[r] - worst[index[REFERENCE]],
        "delta_2": worst[r] - worst[index[LOGISTIC]],
    }
    boots = {
        "delta_0": boot_auroc[:, r, original]
        - boot_auroc[:, index[REFERENCE_CLEAN], original],
        "delta_1": boot_worst[:, r] - boot_worst[:, index[REFERENCE]],
        "delta_2": boot_worst[:, r] - boot_worst[:, index[LOGISTIC]],
    }
    deltas = {key: estimate(points[key], boots[key]) for key in DELTAS}
    return CaseTest(
        checkpoint=checkpoint,
        task=scores.task,
        readers=scores.readers,
        conditions=scores.conditions,
        auroc=auroc,
        auroc_bootstrap=boot_auroc,
        pair_accuracy=accuracy,
        pair_accuracy_bootstrap=boot_accuracy,
        delta_0=deltas["delta_0"],
        delta_1=deltas["delta_1"],
        delta_2=deltas["delta_2"],
        delta_bootstrap=boots,
        p_value_1=_p_value(boots["delta_1"]),
        p_value_2=_p_value(boots["delta_2"]),
        no_loss=deltas["delta_0"].interval[0] > -PRECONDITION_MARGIN + _TOL,
        reaches_margin=deltas["delta_2"].estimate >= COMPARISON_2_MARGIN - _TOL,
    )


class Verdict(NamedTuple):
    """The ordered decision of a stage (sections 6.4 and 1.3).

    Attributes:
        comparison_1: Whether comparison 1 passes; None if not tested.
        comparison_2: Whether comparison 2 passes; None if not tested.
        outcome: The statement of section 1.3.
    """

    comparison_1: bool | None
    comparison_2: bool | None
    outcome: str


def stage_outcome(
    precondition: bool,
    comparison_1: inv_stats.PooledEffect,
    comparison_2: inv_stats.PooledEffect,
) -> Verdict:
    """Applies the rules in order, stopping at the first failure (6.4).

    Comparison 1 passes if the pooled `delta_1` is above 0 and its interval
    lies above 0. Comparison 2 passes if the pooled `delta_2` is at least
    0.02 and its interval lies above 0 (not above 0.02).

    Args:
        precondition: Whether the reader loses on original prompts in no
            case of the stage.
        comparison_1: Pooled `delta_1`.
        comparison_2: Pooled `delta_2`.

    Returns:
        Which comparisons were tested and passed, and the outcome.
    """
    if not precondition:
        return Verdict(None, None, NO_CLAIM)
    if not (comparison_1.estimate > _TOL and comparison_1.above_zero):
        return Verdict(False, None, NEGATIVE)
    if not (
        comparison_2.estimate >= COMPARISON_2_MARGIN - _TOL
        and comparison_2.above_zero
    ):
        return Verdict(True, False, ANALYSIS)
    return Verdict(True, True, NEW_READER)


@dataclass(frozen=True, eq=False)
class Case:
    """Scores of one checkpoint on one task, with the units of the task.

    Attributes:
        checkpoint: Checkpoint name.
        scores: Scores on the endpoint conditions; `scores.task` is an I1
            task identifier.
        units: Resampling units of the test block of the task.
    """

    checkpoint: str
    scores: inv_stats.TaskScores
    units: Units


@dataclass(frozen=True, eq=False)
class StageDecision:
    """The estimates of one stage (sections 6.3 to 6.5).

    The ordered rules of section 6.4 are applied only by `verdict`, so a
    size that enters no rule (512 pairs, section 6.1) never applies them.

    Attributes:
        cases: The test of every case, in input order.
        precondition: Whether the reader loses on original prompts in no
            case.
        comparison_1: Mean `delta_1` over the cases, with its bootstrap.
        comparison_2: Mean `delta_2` over the cases, with its bootstrap.
        holm_p_value_1: Holm-adjusted p value of `delta_1` per case.
        holm_p_value_2: Holm-adjusted p value of `delta_2` per case.
    """

    cases: tuple[CaseTest, ...]
    precondition: bool
    comparison_1: inv_stats.PooledEffect
    comparison_2: inv_stats.PooledEffect
    holm_p_value_1: tuple[float, ...]
    holm_p_value_2: tuple[float, ...]

    def verdict(self) -> Verdict:
        """Applies the ordered rules of section 6.4 with `stage_outcome`.

        Returns:
            Which comparisons were tested and passed, and the outcome.
        """
        return stage_outcome(
            self.precondition, self.comparison_1, self.comparison_2
        )


def _check_stage(cases: Sequence[Case]) -> dict[str, Units]:
    keys = [(c.checkpoint, c.scores.task) for c in cases]
    checkpoints = {c.checkpoint for c in cases}
    expected = {(p, t) for p in checkpoints for t in TASKS}
    if (
        len(set(keys)) != len(keys)
        or set(keys) != expected
        or len(checkpoints) != CHECKPOINTS_PER_STAGE
    ):
        raise ValueError(
            "a stage needs one case per checkpoint and task: 2 checkpoints"
            f" by {TASKS}"
        )
    units: dict[str, Units] = {}
    for case in cases:
        if case.units.n_pairs != case.scores.n_pairs:
            raise ValueError(f"units of {case.scores.task} do not fit pairs")
        first = units.setdefault(case.scores.task, case.units)
        if not first.same_as(case.units):
            raise ValueError(
                f"units of {case.scores.task} differ by checkpoint"
            )
    return units


def pooled_worst_contrast(
    tests: Sequence[CaseTest], reader: str, against: str = READER
) -> inv_stats.PooledEffect:
    """Pools `W(reader) - W(against)` over cases with shared resamples.

    Args:
        tests: Case tests of one stage, from `stage_test`.
        reader: Reader, variant or control.
        against: Reader it is compared with.

    Returns:
        The mean contrast with its bootstrap.
    """
    return inv_stats._pooled(
        [t.worst_contrast(reader, against).estimate for t in tests],
        [t.worst_bootstrap(reader) - t.worst_bootstrap(against) for t in tests],
    )


def stage_test(
    cases: Sequence[Case], *, n_resamples: int = N_RESAMPLES
) -> StageDecision:
    """Estimates the precondition, the two comparisons and per-case tests.

    Each task gets one resample set from `task_resamples`, shared by both
    checkpoints. Inside each resample every `A`, `W` and delta is
    recomputed before the mean over the six cases is taken.

    Args:
        cases: The six cases of a stage (2 checkpoints by 3 tasks).
        n_resamples: Number of resamples.

    Returns:
        Every case test and the pooled effects; `StageDecision.verdict`
        applies the rules of section 6.4 to them.

    Raises:
        ValueError: If the cases are not 2 checkpoints by the three tasks,
            or a task has different units in its two checkpoints.
    """
    units = _check_stage(cases)
    weights = {
        task: task_resamples(task, units[task], n_resamples)
        for task in sorted(units)
    }
    tests = tuple(
        case_test(c.checkpoint, c.scores, weights[c.scores.task]) for c in cases
    )
    precondition = all(t.no_loss for t in tests)
    comparison_1 = inv_stats._pooled(
        [t.delta_1.estimate for t in tests],
        [t.delta_bootstrap["delta_1"] for t in tests],
    )
    comparison_2 = inv_stats._pooled(
        [t.delta_2.estimate for t in tests],
        [t.delta_bootstrap["delta_2"] for t in tests],
    )
    holm_1 = inv_stats.holm_adjust(np.array([t.p_value_1 for t in tests]))
    holm_2 = inv_stats.holm_adjust(np.array([t.p_value_2 for t in tests]))
    return StageDecision(
        cases=tests,
        precondition=precondition,
        comparison_1=comparison_1,
        comparison_2=comparison_2,
        holm_p_value_1=tuple(map(float, holm_1)),
        holm_p_value_2=tuple(map(float, holm_2)),
    )


@dataclass(frozen=True, eq=False)
class TailEffect:
    """The tail test of one reader (section 6.6).

    Attributes:
        estimate: AUROC on the texts of the tail test with the tail minus
            without it, with its interval over the resamples that hold both
            labels.
        bootstrap: The difference in every resample; NaN where a resample
            holds texts of one label only.
        excluded: Number of resamples left out for holding one label.
    """

    estimate: inv_stats.Estimate
    bootstrap: FloatArray
    excluded: int


def tail_test(
    scores: inv_stats.TaskScores,
    tail: str,
    members: BoolArray,
    weights: IntArray,
) -> dict[str, TailEffect]:
    """Computes the tail test on the shared resamples restricted to its texts.

    The texts of the tail test need not form pairs (98 and 79 in
    sentiment), so the AUROC weights each label-1 text and each label-0
    text by the count of its unit when it is a member, and by 0 otherwise.

    Args:
        scores: Scores with the untailed texts under `clean` and the tailed
            texts under `tail`; scores of non-members are ignored.
        tail: Name of the condition of the tailed texts.
        members: Shape `(n_pairs, 2)`: whether the label-1 and the label-0
            text of each pair are in the tail test.
        weights: Pair weights of the task, from `task_resamples`.

    Returns:
        Reader name to its tail effect.

    Raises:
        ValueError: If `members` has the wrong shape or one label has no
            member.
    """
    members = np.asarray(members, dtype=bool)
    if members.shape != (scores.n_pairs, 2) or not members.any(axis=0).all():
        raise ValueError("members need shape (n_pairs, 2) and both labels")
    kernel = inv_stats._Kernel(scores, scores.readers)
    columns = [scores.conditions.index(tail), scores.conditions.index(ORIGINAL)]
    ones = np.ones((1, scores.n_pairs), dtype=np.int64)

    def differences(rows: IntArray) -> FloatArray:
        values = kernel.aurocs(
            rows * members[:, 0], negative=rows * members[:, 1]
        )
        return np.asarray(values[:, :, columns[0]] - values[:, :, columns[1]])

    point = differences(ones)[0]
    boot = differences(np.asarray(weights, dtype=np.int64))
    kept = np.isfinite(boot[:, 0])
    return {
        reader: TailEffect(
            estimate(point[i], boot[kept, i]),
            boot[:, i],
            int(np.count_nonzero(~kept)),
        )
        for i, reader in enumerate(scores.readers)
    }


def draw_ensemble(scores: FloatArray, selection: FloatArray) -> FloatArray:
    """Averages draws after standardizing each by its selection scores.

    Follows the draw ensemble of M5: a draw is centred by the mean and
    divided by the standard deviation of its scores on the selection block,
    with a scale of 1 when that deviation is at most 1e-8.

    Args:
        scores: Test scores of shape `(n_draws, n_pairs, 2)`.
        selection: Selection scores of shape `(n_draws, n_selection)`.

    Returns:
        Ensemble scores of shape `(1, n_pairs, 2)`.

    Raises:
        ValueError: If the two arrays have different numbers of draws.
    """
    scores = np.asarray(scores, dtype=np.float64)
    selection = np.asarray(selection, dtype=np.float64)
    if selection.ndim != 2 or len(selection) != len(scores):
        raise ValueError("selection needs one row of scores per draw")
    parts = []
    for draw, chosen in zip(scores, selection, strict=True):
        deviation = float(chosen.std())
        scale = deviation if deviation > _SCALE_FLOOR else 1.0
        parts.append((draw - float(chosen.mean())) / scale)
    return np.asarray(np.mean(parts, axis=0)[None])
