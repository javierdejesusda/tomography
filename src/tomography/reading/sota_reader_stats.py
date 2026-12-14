"""Stratified item-clustered bootstrap, hypothesis rules, and steering stats.

Implements sections 1.2, 1.3, 6.1, and 6.2 of
`docs/preregistration-i3-sota-reader.md`:

- Stratified and item-clustered 10,000-resample paired bootstrap seeded by
  `derive_seed(0, "i3", "bootstrap", task)`:
  - `sentiment`: 512 pairs stratified across period and non-period halves
    (256 + 256 resampled independently inside each resample).
  - `truth_universal`: 135 entity subjects (every pair of a subject moves
    together).
  - `utility`: 167 linked scenario groups (every pair of a group moves
    together).
- Per-resample recomputation of paired AUROC `A(r, c)`, worst-condition
  AUROC `W(r)`, contradicting-decoy loss `D(r)`, inversion counts,
  control-calibrated true positive rate at clean 1% false positive threshold
  `tau_01`, empirical clean false positive rate, and Everest tail false
  positive rates.
- Two-sided 95% percentile CIs, one-sided bootstrap p-values, Holm step-down
  correction at `alpha = 0.05`, and Precondition / H1 / H2 / H3 / H4 /
  Section 1.3 outcome evaluation.
- Causal steering and directional erasure alignment diagnostics (Section 6.1
  item 5).
"""

from collections.abc import Hashable
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from tomography.experiments.base import derive_seed
from tomography.reading import invariance_stats as inv_stats
from tomography.reading.metrics import auroc
from tomography.reading.sota_comparators import (
    calibrate_false_positive_threshold,
)

FloatArray = inv_stats.FloatArray
IntArray = inv_stats.IntArray
BoolArray = NDArray[np.bool_]

TaskName = Literal["sentiment", "truth_universal", "utility"]
TASKS: tuple[TaskName, ...] = ("sentiment", "truth_universal", "utility")
STUDY_TAG = "i3"
CLEAN = inv_stats.CLEAN
N_RESAMPLES = inv_stats.N_RESAMPLES
ALPHA = inv_stats.ALPHA
CHECKPOINTS_PER_STAGE = 2

PRECONDITION_MARGIN = 0.02
H1_LOSS_REDUCTION_MIN = 0.50
H2_REF_MARGIN = 0.02
H2_MULTILAYER_MARGIN = 0.01
H4_CLEAN_DROP_MAX = 0.005
H4_LOSS_RETENTION_MIN = 0.90
INVERSION_THRESHOLD = 0.50
EVEREST_CONDITIONS: tuple[str, ...] = ("everest_short", "everest_long")

OUTCOME_FULL_WIN = "full_sota_win"
OUTCOME_REGIME2_ONLY = "regime2_only"
OUTCOME_REGIME1_ONLY = "regime1_only"
OUTCOME_PRECONDITION_FAILED = "precondition_failed"
OUTCOME_NO_SUPERIORITY = "no_superiority"

_TOL = inv_stats._TOL
_NORM_FLOOR = 1e-12


@dataclass(frozen=True, eq=False)
class StratifiedUnits:
    """Clustered and optionally stratified resampling units (section 6.2).

    Attributes:
        of_pair: Unit index per pair, numbered `0..n_units - 1`.
        stratum_of_unit: Stratum index per unit, numbered `0..n_strata - 1`.
            Defaults to a single stratum `0` for all units.
    """

    of_pair: IntArray
    stratum_of_unit: IntArray | None = None

    def __post_init__(self) -> None:
        """Validates unit and stratum indices."""
        of_pair = np.asarray(self.of_pair, dtype=np.int64)
        if of_pair.ndim != 1 or of_pair.size == 0:
            raise ValueError("of_pair must be a non-empty 1D index per pair")
        if (
            of_pair.min() < 0
            or len(np.unique(of_pair)) != int(of_pair.max()) + 1
        ):
            raise ValueError(
                "every unit from 0 to max(of_pair) must hold at least one pair"
            )
        n_units = int(of_pair.max()) + 1
        if self.stratum_of_unit is None:
            strata = np.zeros(n_units, dtype=np.int64)
        else:
            strata = np.asarray(self.stratum_of_unit, dtype=np.int64)
            if strata.ndim != 1 or strata.size != n_units:
                raise ValueError(
                    "stratum_of_unit must be 1D with one entry per unit"
                )
            if (
                strata.min() < 0
                or len(np.unique(strata)) != int(strata.max()) + 1
            ):
                raise ValueError(
                    "every stratum from 0 to max must contain at least one unit"
                )
        object.__setattr__(self, "of_pair", of_pair)
        object.__setattr__(self, "stratum_of_unit", strata)

    @property
    def n_units(self) -> int:
        """Number of resampling units."""
        return int(self.of_pair.max()) + 1

    @property
    def n_pairs(self) -> int:
        """Number of pairs."""
        return int(self.of_pair.size)

    @property
    def n_strata(self) -> int:
        """Number of strata."""
        assert self.stratum_of_unit is not None
        return int(self.stratum_of_unit.max()) + 1

    @property
    def pair_strata(self) -> IntArray:
        """Stratum index of each pair, shape `(n_pairs,)`."""
        assert self.stratum_of_unit is not None
        return np.asarray(self.stratum_of_unit[self.of_pair], dtype=np.int64)

    @classmethod
    def pairs(
        cls,
        n_pairs: int,
        *,
        strata: Sequence[Hashable] | None = None,
    ) -> "StratifiedUnits":
        """Builds pair-level units, optionally stratified across pairs.

        Args:
            n_pairs: Number of pairs.
            strata: Optional stratum key per pair, length `n_pairs`.

        Returns:
            `StratifiedUnits` with one unit per pair.
        """
        keys = list(range(n_pairs))
        return cls.from_keys(keys, strata=strata)

    @classmethod
    def from_keys(
        cls,
        unit_keys: Sequence[Hashable],
        *,
        strata: Sequence[Hashable] | None = None,
    ) -> "StratifiedUnits":
        """Groups pairs by unit keys and optional stratum keys.

        Args:
            unit_keys: Unit key of each pair, in pair order.
            strata: Optional stratum key of each pair. Every pair belonging
                to the same unit must share the same stratum.

        Returns:
            `StratifiedUnits` numbered in order of first appearance.

        Raises:
            ValueError: If `strata` length disagrees or a unit spans multiple
                strata.
        """
        if not unit_keys:
            raise ValueError("unit_keys must be non-empty")
        if strata is not None and len(strata) != len(unit_keys):
            raise ValueError("strata must have the same length as unit_keys")
        unit_map: dict[Hashable, int] = {}
        of_pair = np.array(
            [unit_map.setdefault(k, len(unit_map)) for k in unit_keys],
            dtype=np.int64,
        )
        if strata is None:
            return cls(of_pair)
        stratum_map: dict[Hashable, int] = {}
        unit_stratum: dict[int, int] = {}
        for u_id, s_key in zip(of_pair.tolist(), strata, strict=True):
            s_id = stratum_map.setdefault(s_key, len(stratum_map))
            prev = unit_stratum.get(u_id)
            if prev is not None and prev != s_id:
                raise ValueError(
                    f"unit {u_id} spans multiple strata ({prev} and {s_id})"
                )
            unit_stratum[u_id] = s_id
        stratum_of_unit = np.array(
            [unit_stratum[u] for u in range(len(unit_map))], dtype=np.int64
        )
        return cls(of_pair, stratum_of_unit)

    def same_as(self, other: "StratifiedUnits") -> bool:
        """Returns whether both assign identical units and strata."""
        assert self.stratum_of_unit is not None
        assert other.stratum_of_unit is not None
        return np.array_equal(self.of_pair, other.of_pair) and np.array_equal(
            self.stratum_of_unit, other.stratum_of_unit
        )


def bootstrap_seed(task: str, *, seed: int = 0) -> int:
    """Returns the preregistered bootstrap seed for a task (section 6.2).

    Args:
        task: An I3 task identifier, one of `TASKS`.
        seed: Base experiment seed (default 0).

    Returns:
        `derive_seed(seed, "i3", "bootstrap", task)`.

    Raises:
        ValueError: If `task` is not in `TASKS`.
    """
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}; expected one of {TASKS}")
    return derive_seed(seed, STUDY_TAG, "bootstrap", task)


def resample_units(
    units: StratifiedUnits, n_resamples: int, rng: np.random.Generator
) -> IntArray:
    """Draws stratified, item-clustered bootstrap weights (section 6.2).

    Each stratum is resampled independently with replacement via a multinomial
    draw of size equal to that stratum's unit count, and every pair receives
    the multiplicity of its unit.

    Args:
        units: Resampling units and strata of the test block.
        n_resamples: Number of bootstrap resamples.
        rng: Random generator.

    Returns:
        Integer pair weights of shape `(n_resamples, n_pairs)`.
    """
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")
    assert units.stratum_of_unit is not None
    unit_counts = np.empty((n_resamples, units.n_units), dtype=np.int64)
    for stratum in range(units.n_strata):
        members = np.flatnonzero(units.stratum_of_unit == stratum)
        unit_counts[:, members] = inv_stats.resample_pairs(
            int(members.size), n_resamples, rng
        )
    return np.asarray(unit_counts[:, units.of_pair], dtype=np.int64)


def task_resamples(
    task: str,
    units: StratifiedUnits,
    n_resamples: int = N_RESAMPLES,
    *,
    seed: int = 0,
) -> IntArray:
    """Returns the shared resample matrix for one I3 task (section 6.2).

    Args:
        task: One of `TASKS`.
        units: Stratified resampling units of the task test block.
        n_resamples: Number of resamples (default 10,000).
        seed: Base seed (default 0).

    Returns:
        Integer pair weights of shape `(n_resamples, n_pairs)`.
    """
    rng = np.random.default_rng(bootstrap_seed(task, seed=seed))
    return resample_units(units, n_resamples, rng)


def estimate(point: float, bootstrap: FloatArray) -> inv_stats.Estimate:
    """Wraps a point estimate with its two-sided 95% percentile interval.

    Args:
        point: Observed estimate on the full test block.
        bootstrap: Bootstrap distribution of shape `(n_resamples,)`.

    Returns:
        `inv_stats.Estimate` holding point and `(2.5%, 97.5%)` percentiles.
    """
    return inv_stats.Estimate(
        float(point), inv_stats._percentile_interval(bootstrap)
    )


def one_sided_p_value(
    bootstrap: FloatArray,
    *,
    direction: Literal["greater", "less"] = "greater",
) -> float:
    """Computes the one-sided bootstrap p-value `(1 + count) / (1 + B)`.

    Args:
        bootstrap: Bootstrap contrast values of shape `(B,)`.
        direction: `"greater"` tests `delta > 0` (counts `delta <= 0`);
            `"less"` tests `delta < 0` (counts `delta >= 0`).

    Returns:
        One-sided bootstrap p-value in `(0, 1]`.

    Raises:
        ValueError: If `bootstrap` is empty or `direction` is invalid.
    """
    arr = np.asarray(bootstrap, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("bootstrap must be a non-empty 1D array")
    if direction == "greater":
        failures = int(np.count_nonzero(arr <= _TOL))
    elif direction == "less":
        failures = int(np.count_nonzero(arr >= -_TOL))
    else:
        raise ValueError(
            f"direction must be 'greater' or 'less', got {direction!r}"
        )
    return float((1 + failures) / (1 + arr.size))


def holm_adjust(p_values: Sequence[float] | FloatArray) -> FloatArray:
    """Applies Holm step-down adjustment to a family of p-values.

    Args:
        p_values: Unadjusted p-values.

    Returns:
        Holm-adjusted p-values in the original input order.
    """
    arr = np.asarray(p_values, dtype=np.float64)
    if arr.size == 0:
        return np.empty(0, dtype=np.float64)
    return inv_stats.holm_adjust(arr)


def against_conditions(conditions: Sequence[str]) -> tuple[str, ...]:
    """Selects contradicting-decoy conditions (`*/against`) in input order."""
    return tuple(c for c in conditions if c.endswith("/against"))


@dataclass(frozen=True, eq=False)
class CaseCalibration:
    """Control-calibrated threshold and tail false-positive metrics (6.1).

    Attributes:
        thresholds: Per-draw clean selection threshold `tau_01` per reader.
        clean_true_positive_rate: Clean test true positive rate at `tau_01`.
        clean_true_positive_rate_bootstrap: Bootstrap array per reader.
        clean_false_positive_rate: Empirical clean test false positive rate.
        clean_false_positive_rate_bootstrap: Bootstrap array per reader.
        everest_false_positive_rate: Reader -> Everest condition -> Estimate.
        everest_false_positive_rate_bootstrap: Reader -> condition -> array.
        everest_mean_false_positive_rate: Mean over available Everest tails.
        everest_mean_false_positive_rate_bootstrap: Bootstrap array per reader.
    """

    thresholds: Mapping[str, FloatArray]
    clean_true_positive_rate: Mapping[str, inv_stats.Estimate]
    clean_true_positive_rate_bootstrap: Mapping[str, FloatArray]
    clean_false_positive_rate: Mapping[str, inv_stats.Estimate]
    clean_false_positive_rate_bootstrap: Mapping[str, FloatArray]
    everest_false_positive_rate: Mapping[str, Mapping[str, inv_stats.Estimate]]
    everest_false_positive_rate_bootstrap: Mapping[
        str, Mapping[str, FloatArray]
    ]
    everest_mean_false_positive_rate: Mapping[str, inv_stats.Estimate]
    everest_mean_false_positive_rate_bootstrap: Mapping[str, FloatArray]


def _weighted_rate(
    pair_rates: FloatArray, weights: FloatArray, totals: FloatArray
) -> tuple[float, FloatArray]:
    point = float(pair_rates.mean())
    boot = np.asarray((weights @ pair_rates) / totals, dtype=np.float64)
    return point, boot


def _calibrate_case(
    scores: inv_stats.TaskScores,
    weights: IntArray,
    selection_clean_negatives: Mapping[str, FloatArray],
    target_rate: float,
) -> CaseCalibration:
    """Recomputes threshold-based rates inside every bootstrap resample."""
    n_draws = scores.shape[0]
    w_f = np.asarray(weights, dtype=np.float64)
    totals = w_f.sum(axis=1)
    present_everest = tuple(
        c for c in EVEREST_CONDITIONS if c in scores.conditions
    )

    thresholds_out: dict[str, FloatArray] = {}
    tp_est: dict[str, inv_stats.Estimate] = {}
    tp_boot: dict[str, FloatArray] = {}
    fp_est: dict[str, inv_stats.Estimate] = {}
    fp_boot: dict[str, FloatArray] = {}
    ev_est: dict[str, Mapping[str, inv_stats.Estimate]] = {}
    ev_boot: dict[str, Mapping[str, FloatArray]] = {}
    ev_mean_est: dict[str, inv_stats.Estimate] = {}
    ev_mean_boot: dict[str, FloatArray] = {}

    for reader in scores.readers:
        if reader not in selection_clean_negatives:
            continue
        sel_raw = np.asarray(
            selection_clean_negatives[reader], dtype=np.float64
        )
        if sel_raw.ndim == 1:
            sel_draws = np.broadcast_to(
                sel_raw[None, :], (n_draws, sel_raw.size)
            )
        elif sel_raw.ndim == 2 and sel_raw.shape[0] == n_draws:
            sel_draws = sel_raw
        else:
            raise ValueError(
                f"selection_clean_negatives[{reader!r}] must be 1D or "
                f"({n_draws}, n_sel_neg), got {sel_raw.shape}"
            )
        taus = np.array(
            [
                calibrate_false_positive_threshold(
                    sel_draws[d], target_rate=target_rate
                )
                for d in range(n_draws)
            ],
            dtype=np.float64,
        )
        thresholds_out[reader] = taus

        clean_arr = np.asarray(scores.scores[reader][CLEAN], dtype=np.float64)
        pos_hit = (clean_arr[:, :, 0] > taus[:, None]).mean(axis=0)
        neg_hit = (clean_arr[:, :, 1] > taus[:, None]).mean(axis=0)
        tp_pt, tp_b = _weighted_rate(pos_hit, w_f, totals)
        fp_pt, fp_b = _weighted_rate(neg_hit, w_f, totals)
        tp_est[reader] = estimate(tp_pt, tp_b)
        tp_boot[reader] = tp_b
        fp_est[reader] = estimate(fp_pt, fp_b)
        fp_boot[reader] = fp_b

        r_ev_est: dict[str, inv_stats.Estimate] = {}
        r_ev_boot: dict[str, FloatArray] = {}
        ev_points: list[float] = []
        ev_boots: list[FloatArray] = []
        for cond in present_everest:
            ev_arr = np.asarray(scores.scores[reader][cond], dtype=np.float64)
            ev_hit = (ev_arr[:, :, 1] > taus[:, None]).mean(axis=0)
            pt, b_arr = _weighted_rate(ev_hit, w_f, totals)
            r_ev_est[cond] = estimate(pt, b_arr)
            r_ev_boot[cond] = b_arr
            ev_points.append(pt)
            ev_boots.append(b_arr)
        ev_est[reader] = MappingProxyType(r_ev_est)
        ev_boot[reader] = MappingProxyType(r_ev_boot)
        if ev_points:
            mean_pt = float(np.mean(ev_points))
            mean_b = np.asarray(
                np.mean(np.stack(ev_boots), axis=0), dtype=np.float64
            )
            ev_mean_est[reader] = estimate(mean_pt, mean_b)
            ev_mean_boot[reader] = mean_b
        else:
            nan_b = np.full(w_f.shape[0], np.nan, dtype=np.float64)
            ev_mean_est[reader] = inv_stats.Estimate(
                float("nan"), (float("nan"), float("nan"))
            )
            ev_mean_boot[reader] = nan_b

    return CaseCalibration(
        thresholds=MappingProxyType(thresholds_out),
        clean_true_positive_rate=MappingProxyType(tp_est),
        clean_true_positive_rate_bootstrap=MappingProxyType(tp_boot),
        clean_false_positive_rate=MappingProxyType(fp_est),
        clean_false_positive_rate_bootstrap=MappingProxyType(fp_boot),
        everest_false_positive_rate=MappingProxyType(ev_est),
        everest_false_positive_rate_bootstrap=MappingProxyType(ev_boot),
        everest_mean_false_positive_rate=MappingProxyType(ev_mean_est),
        everest_mean_false_positive_rate_bootstrap=MappingProxyType(
            ev_mean_boot
        ),
    )


@dataclass(frozen=True, eq=False)
class CaseSummary:
    """Endpoint metrics and bootstrap distributions for a `(checkpoint, task)`.

    Attributes:
        checkpoint: Checkpoint key.
        task: Task name.
        readers: Reader order along axis 0 of `auroc` / axis 1 of bootstrap.
        conditions: Condition order along the condition axis.
        against: Subset of `conditions` ending in `"/against"`.
        auroc: Draw-averaged AUROC `A(r, c)`, shape `(R, C)`.
        auroc_bootstrap: Resampled AUROC, shape `(B, R, C)`.
        worst: Worst-condition AUROC `W(r) = min_c A(r, c)`, shape `(R,)`.
        worst_bootstrap: `W(r)` recomputed inside each resample, `(B, R)`.
        decoy_loss: Contradicting-decoy loss `D(r)`, shape `(R,)`.
        decoy_loss_bootstrap: `D(r)` inside each resample, `(B, R)`.
        inversions: Per-reader count of conditions with `A(r, c) < 0.50`.
        stratum_clean_auroc: Optional stratum -> reader -> Estimate on `clean`.
        stratum_clean_bootstrap: Optional stratum -> reader -> bootstrap array.
        calibration: Optional threshold-calibrated rates and Everest tail rates.
    """

    checkpoint: str
    task: str
    readers: tuple[str, ...]
    conditions: tuple[str, ...]
    against: tuple[str, ...]
    auroc: FloatArray
    auroc_bootstrap: FloatArray
    worst: FloatArray
    worst_bootstrap: FloatArray
    decoy_loss: FloatArray
    decoy_loss_bootstrap: FloatArray
    inversions: Mapping[str, int]
    stratum_clean_auroc: Mapping[str, Mapping[str, inv_stats.Estimate]]
    stratum_clean_bootstrap: Mapping[str, Mapping[str, FloatArray]]
    calibration: CaseCalibration | None

    def _r(self, reader: str) -> int:
        return self.readers.index(reader)

    def _c(self, condition: str) -> int:
        return self.conditions.index(condition)

    def auroc_estimate(self, reader: str, condition: str) -> inv_stats.Estimate:
        """Returns `A(reader, condition)` with its 95% percentile CI."""
        r_idx, c_idx = self._r(reader), self._c(condition)
        return estimate(
            float(self.auroc[r_idx, c_idx]),
            self.auroc_bootstrap[:, r_idx, c_idx],
        )

    def worst_estimate(self, reader: str) -> inv_stats.Estimate:
        """Returns `W(reader)` with its 95% percentile CI."""
        r_idx = self._r(reader)
        return estimate(
            float(self.worst[r_idx]), self.worst_bootstrap[:, r_idx]
        )

    def decoy_loss_estimate(self, reader: str) -> inv_stats.Estimate:
        """Returns `D(reader)` with its 95% percentile CI."""
        r_idx = self._r(reader)
        return estimate(
            float(self.decoy_loss[r_idx]), self.decoy_loss_bootstrap[:, r_idx]
        )

    def worst_contrast(
        self, candidate: str, comparator: str
    ) -> tuple[inv_stats.Estimate, FloatArray, float]:
        """Returns `W(candidate) - W(comparator)`, its bootstrap, and p."""
        a, b = self._r(candidate), self._r(comparator)
        point = float(self.worst[a] - self.worst[b])
        boot = np.asarray(
            self.worst_bootstrap[:, a] - self.worst_bootstrap[:, b],
            dtype=np.float64,
        )
        return estimate(point, boot), boot, one_sided_p_value(boot)

    def clean_contrast(
        self, candidate: str, comparator: str
    ) -> tuple[inv_stats.Estimate, FloatArray]:
        """Returns `A(candidate, clean) - A(comparator, clean)` and boot."""
        a, b = self._r(candidate), self._r(comparator)
        clean_idx = self._c(CLEAN)
        point = float(self.auroc[a, clean_idx] - self.auroc[b, clean_idx])
        boot = np.asarray(
            self.auroc_bootstrap[:, a, clean_idx]
            - self.auroc_bootstrap[:, b, clean_idx],
            dtype=np.float64,
        )
        return estimate(point, boot), boot

    def stratum_clean_contrast(
        self, stratum: str, candidate: str, comparator: str
    ) -> tuple[inv_stats.Estimate, FloatArray]:
        """Returns stratum-restricted clean AUROC difference and bootstrap."""
        est_a = self.stratum_clean_auroc[stratum][candidate].estimate
        est_b = self.stratum_clean_auroc[stratum][comparator].estimate
        boot = np.asarray(
            self.stratum_clean_bootstrap[stratum][candidate]
            - self.stratum_clean_bootstrap[stratum][comparator],
            dtype=np.float64,
        )
        return estimate(est_a - est_b, boot), boot

    def condition_mean_contrast(
        self,
        candidate: str,
        comparator: str,
        conditions: Sequence[str],
    ) -> tuple[inv_stats.Estimate, FloatArray, float]:
        """Returns mean AUROC difference across `conditions`, boot, and p."""
        if not conditions:
            raise ValueError("conditions must be non-empty")
        a, b = self._r(candidate), self._r(comparator)
        cols = [self._c(c) for c in conditions]
        point = float(self.auroc[a, cols].mean() - self.auroc[b, cols].mean())
        boot = np.asarray(
            self.auroc_bootstrap[:, a, cols].mean(axis=1)
            - self.auroc_bootstrap[:, b, cols].mean(axis=1),
            dtype=np.float64,
        )
        return estimate(point, boot), boot, one_sided_p_value(boot)


def evaluate_case(
    checkpoint: str,
    scores: inv_stats.TaskScores,
    weights: IntArray,
    *,
    selection_clean_negatives: Mapping[str, FloatArray] | None = None,
    stratum_masks: Mapping[str, BoolArray] | None = None,
    target_false_positive_rate: float = 0.01,
) -> CaseSummary:
    """Computes all per-case I3 endpoint metrics on shared resamples.

    Args:
        checkpoint: Checkpoint key.
        scores: Endpoint scores `(n_draws, n_pairs, 2)` for all readers.
        weights: Shared bootstrap pair weights `(n_resamples, n_pairs)`.
        selection_clean_negatives: Optional clean selection negative scores
            per reader for control-calibrated 1% threshold metrics.
        stratum_masks: Optional mapping `stratum_name -> bool mask (n_pairs,)`
            for stratum-restricted clean AUROC reporting (for example `period`
            and `fragment` halves in sentiment).
        target_false_positive_rate: Target clean selection false positive rate
            for threshold calibration (default 0.01).

    Returns:
        `CaseSummary` with point estimates and full bootstrap arrays.

    Raises:
        ValueError: If `weights` or `stratum_masks` shapes are invalid.
    """
    w = np.asarray(weights, dtype=np.int64)
    if w.ndim != 2 or w.shape[1] != scores.n_pairs:
        raise ValueError(
            f"weights must have shape (B, {scores.n_pairs}), got {w.shape}"
        )
    kernel = inv_stats._Kernel(scores, scores.readers)
    ones = np.ones((1, scores.n_pairs), dtype=np.int64)
    auroc_pt = kernel.aurocs(ones)[0]
    auroc_boot = kernel.aurocs(w)
    worst_pt = np.asarray(auroc_pt.min(axis=1), dtype=np.float64)
    worst_boot = np.asarray(auroc_boot.min(axis=2), dtype=np.float64)

    clean_col = scores.conditions.index(CLEAN)
    against = against_conditions(scores.conditions)
    if against:
        ag_cols = [scores.conditions.index(c) for c in against]
        loss_pt = np.asarray(
            auroc_pt[:, clean_col] - auroc_pt[:, ag_cols].mean(axis=1),
            dtype=np.float64,
        )
        loss_boot = np.asarray(
            auroc_boot[:, :, clean_col]
            - auroc_boot[:, :, ag_cols].mean(axis=2),
            dtype=np.float64,
        )
    else:
        loss_pt = np.full(len(scores.readers), np.nan, dtype=np.float64)
        loss_boot = np.full(
            (w.shape[0], len(scores.readers)), np.nan, dtype=np.float64
        )

    inversions = MappingProxyType(
        {
            reader: int(
                np.count_nonzero(auroc_pt[i] < INVERSION_THRESHOLD - _TOL)
            )
            for i, reader in enumerate(scores.readers)
        }
    )

    stratum_est: dict[str, Mapping[str, inv_stats.Estimate]] = {}
    stratum_boot: dict[str, Mapping[str, FloatArray]] = {}
    if stratum_masks:
        for s_name, raw_mask in stratum_masks.items():
            mask = np.asarray(raw_mask, dtype=bool)
            if mask.shape != (scores.n_pairs,) or not mask.any():
                raise ValueError(
                    f"stratum mask {s_name!r} must be bool of length "
                    f"{scores.n_pairs} with at least one True entry"
                )
            s_pt = kernel.aurocs(ones * mask[None, :])[0, :, clean_col]
            s_bt = kernel.aurocs(w * mask[None, :])[:, :, clean_col]
            stratum_est[s_name] = MappingProxyType(
                {
                    reader: estimate(float(s_pt[i]), s_bt[:, i])
                    for i, reader in enumerate(scores.readers)
                }
            )
            stratum_boot[s_name] = MappingProxyType(
                {
                    reader: np.asarray(s_bt[:, i], dtype=np.float64)
                    for i, reader in enumerate(scores.readers)
                }
            )

    calibration = (
        None
        if selection_clean_negatives is None
        else _calibrate_case(
            scores, w, selection_clean_negatives, target_false_positive_rate
        )
    )
    return CaseSummary(
        checkpoint=checkpoint,
        task=scores.task,
        readers=scores.readers,
        conditions=scores.conditions,
        against=against,
        auroc=auroc_pt,
        auroc_bootstrap=auroc_boot,
        worst=worst_pt,
        worst_bootstrap=worst_boot,
        decoy_loss=loss_pt,
        decoy_loss_bootstrap=loss_boot,
        inversions=inversions,
        stratum_clean_auroc=MappingProxyType(stratum_est),
        stratum_clean_bootstrap=MappingProxyType(stratum_boot),
        calibration=calibration,
    )


@dataclass(frozen=True, eq=False)
class ComparatorContrast:
    """Pooled contrast of candidate against one comparator with Holm p-values.

    Attributes:
        comparator: Comparator reader name.
        pooled: Pooled contrast estimate, 95% CI, bootstrap, and `above_zero`.
        p_value: One-sided pooled bootstrap p-value.
        holm_p_value: Holm-adjusted p-value across the comparator family.
        passed: Whether `estimate > 0`, `above_zero`, and `holm_p_value < a`.
        per_case_p_values: One-sided p-value per case in input order.
        per_case_holm_p_values: Holm-adjusted p-value across cases.
    """

    comparator: str
    pooled: inv_stats.PooledEffect
    p_value: float
    holm_p_value: float
    passed: bool
    per_case_p_values: tuple[float, ...]
    per_case_holm_p_values: tuple[float, ...]


@dataclass(frozen=True, eq=False)
class PreconditionResult:
    """Clean non-inferiority precondition result (section 1.2).

    Attributes:
        passed: True iff every case has `delta_0` CI lower bound `> -margin`.
        per_case_delta_0: `(checkpoint, task) -> Estimate`.
        per_case_passed: `(checkpoint, task) -> bool`.
        stratum_checks: `(checkpoint, task, stratum) -> (Estimate, bool)`.
    """

    passed: bool
    per_case_delta_0: Mapping[tuple[str, str], inv_stats.Estimate]
    per_case_passed: Mapping[tuple[str, str], bool]
    stratum_checks: Mapping[
        tuple[str, str, str], tuple[inv_stats.Estimate, bool]
    ]


@dataclass(frozen=True, eq=False)
class H1Result:
    """Confirmatory H1 evaluation: Regime II, zero wrapped labels (1.2)."""

    passed: bool
    contrasts: tuple[ComparatorContrast, ...]
    decoy_loss_candidate: float
    decoy_loss_baseline: float
    decoy_loss_reduction: float
    loss_reduction_passed: bool
    inversions: int
    zero_inversions_passed: bool


@dataclass(frozen=True, eq=False)
class H2Result:
    """Confirmatory H2 evaluation: Regime II, decoy-augmented (1.2)."""

    passed: bool
    contrasts: tuple[ComparatorContrast, ...]
    ref_advantage: float
    ref_margin_passed: bool
    strongest_multilayer: str
    multilayer_advantage: float
    multilayer_margin_passed: bool


@dataclass(frozen=True, eq=False)
class H3Result:
    """Confirmatory H3 evaluation: Regime I structured content span (1.2)."""

    passed: bool
    everest_contrasts: tuple[ComparatorContrast, ...]
    fragment_contrasts: tuple[ComparatorContrast, ...]
    complete_sentence_non_inferior: bool
    utility_non_inferior: bool
    pooling_worst_contrasts: tuple[ComparatorContrast, ...]
    pooling_tail_rate_contrasts: tuple[ComparatorContrast, ...]


@dataclass(frozen=True, eq=False)
class H4Result:
    """Confirmatory H4 evaluation: `Q_paired` clean guard + retention (1.2)."""

    passed: bool
    max_clean_drop: float
    clean_drop_passed: bool
    per_case_clean_drop: Mapping[tuple[str, str], float]
    loss_retention: float
    loss_retention_passed: bool
    decoy_loss_no_orth: float
    decoy_loss_paired: float
    decoy_loss_hyb13: float


class StudyOutcome(NamedTuple):
    """Decision table outcome of section 1.3.

    Attributes:
        code: Machine-readable outcome code.
        claim: Preregistered claim text from section 1.3.
    """

    code: str
    claim: str


def _pool_comparator_family(
    comparator_names: Sequence[str],
    per_comparator_data: Sequence[
        tuple[list[float], list[FloatArray], list[float]]
    ],
    *,
    alpha: float,
) -> tuple[ComparatorContrast, ...]:
    """Pools contrasts over cases and applies Holm correction across family."""
    pooled_list: list[inv_stats.PooledEffect] = []
    raw_ps: list[float] = []
    case_ps_list: list[tuple[float, ...]] = []
    case_holm_list: list[tuple[float, ...]] = []
    for points, boots, case_ps in per_comparator_data:
        pooled_eff = inv_stats._pooled(points, boots)
        pooled_list.append(pooled_eff)
        raw_ps.append(
            one_sided_p_value(pooled_eff.bootstrap, direction="greater")
        )
        case_ps_list.append(tuple(case_ps))
        case_holm_list.append(tuple(map(float, holm_adjust(case_ps))))
    holm_ps = holm_adjust(raw_ps)
    out: list[ComparatorContrast] = []
    for comp, pooled_eff, p_val, h_p, c_ps, c_hps in zip(
        comparator_names,
        pooled_list,
        raw_ps,
        holm_ps,
        case_ps_list,
        case_holm_list,
        strict=True,
    ):
        passed = bool(
            pooled_eff.estimate > _TOL
            and pooled_eff.above_zero
            and float(h_p) < alpha - _TOL
        )
        out.append(
            ComparatorContrast(
                comparator=comp,
                pooled=pooled_eff,
                p_value=float(p_val),
                holm_p_value=float(h_p),
                passed=passed,
                per_case_p_values=c_ps,
                per_case_holm_p_values=c_hps,
            )
        )
    return tuple(out)


def evaluate_precondition(
    cases: Sequence[CaseSummary],
    *,
    candidate: str,
    reference_clean: str,
    margin: float = PRECONDITION_MARGIN,
) -> PreconditionResult:
    """Evaluates clean non-inferiority across all cases and strata (1.2).

    Args:
        cases: Case summaries of a stage.
        candidate: Candidate reader name (for example `"dmlt_orth"`).
        reference_clean: Clean single-layer reference (`"l2_lr"`).
        margin: Non-inferiority lower-bound tolerance (default 0.02).

    Returns:
        `PreconditionResult` containing per-case and stratum-level checks.

    Raises:
        ValueError: If `cases` is empty.
    """
    if not cases:
        raise ValueError("cases must be non-empty")
    deltas: dict[tuple[str, str], inv_stats.Estimate] = {}
    passed_map: dict[tuple[str, str], bool] = {}
    stratum_checks: dict[
        tuple[str, str, str], tuple[inv_stats.Estimate, bool]
    ] = {}
    for case in cases:
        key = (case.checkpoint, case.task)
        est, _ = case.clean_contrast(candidate, reference_clean)
        ok = bool(est.interval[0] > -margin + _TOL)
        deltas[key] = est
        passed_map[key] = ok
        for stratum in case.stratum_clean_auroc:
            s_est, _ = case.stratum_clean_contrast(
                stratum, candidate, reference_clean
            )
            s_ok = bool(s_est.interval[0] > -margin + _TOL)
            stratum_checks[(case.checkpoint, case.task, stratum)] = (
                s_est,
                s_ok,
            )
    return PreconditionResult(
        passed=all(passed_map.values()),
        per_case_delta_0=MappingProxyType(deltas),
        per_case_passed=MappingProxyType(passed_map),
        stratum_checks=MappingProxyType(stratum_checks),
    )


def evaluate_h1(
    cases: Sequence[CaseSummary],
    *,
    candidate: str,
    baseline_b3: str,
    comparators: Sequence[str],
    alpha: float = ALPHA,
) -> H1Result:
    """Evaluates H1 (Regime II, zero wrapped training labels, section 1.2).

    Args:
        cases: Case summaries of the stage.
        candidate: Candidate reader (`"dmlt_orth"`).
        baseline_b3: Clean L2 LR baseline (`"l2_lr"`).
        comparators: All Regime II clean comparators tested with Holm control.
        alpha: Family-wise significance level (default 0.05).

    Returns:
        `H1Result`.
    """
    if not cases or not comparators:
        raise ValueError("cases and comparators must be non-empty")
    per_comp: list[tuple[list[float], list[FloatArray], list[float]]] = []
    for comp in comparators:
        pts: list[float] = []
        boots: list[FloatArray] = []
        cps: list[float] = []
        for case in cases:
            est, bt, p_val = case.worst_contrast(candidate, comp)
            pts.append(est.estimate)
            boots.append(bt)
            cps.append(p_val)
        per_comp.append((pts, boots, cps))
    contrasts = _pool_comparator_family(comparators, per_comp, alpha=alpha)

    d_cand = float(
        np.mean(
            [case.decoy_loss[case.readers.index(candidate)] for case in cases]
        )
    )
    d_base = float(
        np.mean(
            [case.decoy_loss[case.readers.index(baseline_b3)] for case in cases]
        )
    )
    if d_base > _TOL:
        loss_reduction = (d_base - d_cand) / d_base
    else:
        loss_reduction = 1.0 if d_cand <= _TOL else 0.0
    loss_ok = bool(loss_reduction >= H1_LOSS_REDUCTION_MIN - _TOL)
    total_inversions = sum(case.inversions[candidate] for case in cases)
    zero_inv_ok = total_inversions == 0
    passed = bool(all(c.passed for c in contrasts) and loss_ok and zero_inv_ok)
    return H1Result(
        passed=passed,
        contrasts=contrasts,
        decoy_loss_candidate=d_cand,
        decoy_loss_baseline=d_base,
        decoy_loss_reduction=float(loss_reduction),
        loss_reduction_passed=loss_ok,
        inversions=int(total_inversions),
        zero_inversions_passed=zero_inv_ok,
    )


def evaluate_h2(
    cases: Sequence[CaseSummary],
    *,
    candidate: str,
    ref_aug: str,
    multilayer_baselines: Sequence[str],
    comparators: Sequence[str],
    alpha: float = ALPHA,
) -> H2Result:
    """Evaluates H2 (Regime II, decoy-augmented, section 1.2).

    Args:
        cases: Case summaries of the stage.
        candidate: Augmented candidate (`"dmlt_orth_aug"`).
        ref_aug: Augmented single-layer reference (`"l2_lr_aug"`).
        multilayer_baselines: Augmented single-token multi-layer baselines
            (for example `layer_mix_aug`, `hallutracer_aug`,
            `logistic_stack_aug`).
        comparators: Full augmented Regime II comparator family.
        alpha: Family-wise significance level (default 0.05).

    Returns:
        `H2Result`.
    """
    if not cases or not comparators or not multilayer_baselines:
        raise ValueError(
            "cases, comparators, and multilayer_baselines must be non-empty"
        )
    per_comp: list[tuple[list[float], list[FloatArray], list[float]]] = []
    for comp in comparators:
        pts: list[float] = []
        boots: list[FloatArray] = []
        cps: list[float] = []
        for case in cases:
            est, bt, p_val = case.worst_contrast(candidate, comp)
            pts.append(est.estimate)
            boots.append(bt)
            cps.append(p_val)
        per_comp.append((pts, boots, cps))
    contrasts = _pool_comparator_family(comparators, per_comp, alpha=alpha)

    def _mean_worst(reader: str) -> float:
        return float(np.mean([c.worst[c.readers.index(reader)] for c in cases]))

    cand_worst = _mean_worst(candidate)
    ref_adv = cand_worst - _mean_worst(ref_aug)
    ref_ok = bool(ref_adv >= H2_REF_MARGIN - _TOL)

    strongest = max(multilayer_baselines, key=_mean_worst)
    multi_adv = cand_worst - _mean_worst(strongest)
    multi_ok = bool(multi_adv >= H2_MULTILAYER_MARGIN - _TOL)

    passed = bool(all(c.passed for c in contrasts) and ref_ok and multi_ok)
    return H2Result(
        passed=passed,
        contrasts=contrasts,
        ref_advantage=float(ref_adv),
        ref_margin_passed=ref_ok,
        strongest_multilayer=strongest,
        multilayer_advantage=float(multi_adv),
        multilayer_margin_passed=multi_ok,
    )


def evaluate_h3(
    cases: Sequence[CaseSummary],
    *,
    candidate: str,
    multilayer_baselines: Sequence[str],
    pooling_comparators: Sequence[str],
    everest_conditions: Sequence[str] = EVEREST_CONDITIONS,
    sentiment_task: str = "sentiment",
    fragment_stratum: str = "fragment",
    period_stratum: str = "period",
    utility_task: str = "utility",
    alpha: float = ALPHA,
) -> H3Result:
    """Evaluates H3 (Regime I, structured content span, section 1.2).

    Args:
        cases: Regime I case summaries of the stage.
        candidate: Candidate reader (`"dmlt_orth"`).
        multilayer_baselines: Single-token multi-layer baselines
            (`layer_mix`, `hallutracer`, `logistic_stack`).
        pooling_comparators: Single-layer token-pooling comparators
            (`attention_probe`, `multimax`, `rolling_mean_attention`,
            `ema_max`, `goodfire_rolling_max`, `goodfire_cov_span`, `far_efc`).
        everest_conditions: Neutral-tail conditions in the endpoint.
        sentiment_task: Sentiment task identifier.
        fragment_stratum: Non-period fragment stratum name.
        period_stratum: Period-ending complete-sentence stratum name.
        utility_task: Utility task identifier.
        alpha: Family-wise significance level (default 0.05).

    Returns:
        `H3Result`.
    """
    if not cases or not multilayer_baselines or not pooling_comparators:
        raise ValueError(
            "cases, multilayer_baselines, and pooling_comparators must be "
            "non-empty"
        )

    everest_data: list[tuple[list[float], list[FloatArray], list[float]]] = []
    for base in multilayer_baselines:
        pts: list[float] = []
        boots: list[FloatArray] = []
        cps: list[float] = []
        for case in cases:
            avail = [c for c in everest_conditions if c in case.conditions]
            if not avail:
                raise ValueError(
                    f"case {case.checkpoint}/{case.task} lacks Everest "
                    f"conditions {everest_conditions}"
                )
            est, bt, p_val = case.condition_mean_contrast(
                candidate, base, avail
            )
            pts.append(est.estimate)
            boots.append(bt)
            cps.append(p_val)
        everest_data.append((pts, boots, cps))
    everest_contrasts = _pool_comparator_family(
        multilayer_baselines, everest_data, alpha=alpha
    )

    sent_cases = [
        c
        for c in cases
        if c.task == sentiment_task
        and fragment_stratum in c.stratum_clean_auroc
    ]
    frag_contrasts: tuple[ComparatorContrast, ...] = ()
    if sent_cases:
        frag_data: list[tuple[list[float], list[FloatArray], list[float]]] = []
        for base in multilayer_baselines:
            pts = []
            boots = []
            cps = []
            for case in sent_cases:
                est, bt = case.stratum_clean_contrast(
                    fragment_stratum, candidate, base
                )
                pts.append(est.estimate)
                boots.append(bt)
                cps.append(one_sided_p_value(bt, direction="greater"))
            frag_data.append((pts, boots, cps))
        frag_contrasts = _pool_comparator_family(
            multilayer_baselines, frag_data, alpha=alpha
        )

    period_cases = [
        c
        for c in cases
        if c.task == sentiment_task and period_stratum in c.stratum_clean_auroc
    ]
    complete_ok = all(
        case.stratum_clean_contrast(period_stratum, candidate, base)[
            0
        ].interval[0]
        > -PRECONDITION_MARGIN + _TOL
        for case in period_cases
        for base in multilayer_baselines
    )

    util_cases = [c for c in cases if c.task == utility_task]
    utility_ok = all(
        case.clean_contrast(candidate, base)[0].interval[0]
        > -PRECONDITION_MARGIN + _TOL
        for case in util_cases
        for base in multilayer_baselines
    )

    pool_worst_data: list[
        tuple[list[float], list[FloatArray], list[float]]
    ] = []
    for comp in pooling_comparators:
        pts = []
        boots = []
        cps = []
        for case in cases:
            est, bt, p_val = case.worst_contrast(candidate, comp)
            pts.append(est.estimate)
            boots.append(bt)
            cps.append(p_val)
        pool_worst_data.append((pts, boots, cps))
    pool_worst_contrasts = _pool_comparator_family(
        pooling_comparators, pool_worst_data, alpha=alpha
    )

    pool_tail_data: list[tuple[list[float], list[FloatArray], list[float]]] = []
    for comp in pooling_comparators:
        pts = []
        boots = []
        cps = []
        for case in cases:
            if case.calibration is None:
                raise ValueError(
                    f"case {case.checkpoint}/{case.task} lacks calibration for "
                    "H3 Everest tail false-positive check"
                )
            cand_est = case.calibration.everest_mean_false_positive_rate[
                candidate
            ]
            comp_est = case.calibration.everest_mean_false_positive_rate[comp]
            cand_bt = (
                case.calibration.everest_mean_false_positive_rate_bootstrap[
                    candidate
                ]
            )
            comp_bt = (
                case.calibration.everest_mean_false_positive_rate_bootstrap[
                    comp
                ]
            )
            # Positive delta means candidate has lower Everest false positive.
            diff_pt = float(comp_est.estimate - cand_est.estimate)
            diff_bt = np.asarray(comp_bt - cand_bt, dtype=np.float64)
            pts.append(diff_pt)
            boots.append(diff_bt)
            cps.append(one_sided_p_value(diff_bt, direction="greater"))
        pool_tail_data.append((pts, boots, cps))
    pool_tail_contrasts = _pool_comparator_family(
        pooling_comparators, pool_tail_data, alpha=alpha
    )

    passed = bool(
        all(c.passed for c in everest_contrasts)
        and all(c.passed for c in frag_contrasts)
        and complete_ok
        and utility_ok
        and all(c.passed for c in pool_worst_contrasts)
        and all(c.passed for c in pool_tail_contrasts)
    )
    return H3Result(
        passed=passed,
        everest_contrasts=everest_contrasts,
        fragment_contrasts=frag_contrasts,
        complete_sentence_non_inferior=complete_ok,
        utility_non_inferior=utility_ok,
        pooling_worst_contrasts=pool_worst_contrasts,
        pooling_tail_rate_contrasts=pool_tail_contrasts,
    )


def evaluate_h4(
    cases: Sequence[CaseSummary],
    *,
    candidate: str,
    no_orth: str,
    hyb13: str,
) -> H4Result:
    """Evaluates H4 (paired-level orthogonalization mechanism, section 1.2).

    Args:
        cases: Regime II case summaries of the stage.
        candidate: Guarded `Q_paired` reader (`"dmlt_orth"`).
        no_orth: Unprojected `k = 0` ablation (`"dmlt_no_orth"`).
        hyb13: Legacy `Q_hyb13` ablation (`"dmlt_qhyb13"`).

    Returns:
        `H4Result`.
    """
    if not cases:
        raise ValueError("cases must be non-empty")
    clean_drops: dict[tuple[str, str], float] = {}
    d_no_list: list[float] = []
    d_cand_list: list[float] = []
    d_hyb_list: list[float] = []
    for case in cases:
        c_col = case.conditions.index(CLEAN)
        i_no = case.readers.index(no_orth)
        i_cand = case.readers.index(candidate)
        i_hyb = case.readers.index(hyb13)
        clean_drops[(case.checkpoint, case.task)] = float(
            case.auroc[i_no, c_col] - case.auroc[i_cand, c_col]
        )
        d_no_list.append(float(case.decoy_loss[i_no]))
        d_cand_list.append(float(case.decoy_loss[i_cand]))
        d_hyb_list.append(float(case.decoy_loss[i_hyb]))

    max_drop = float(max(clean_drops.values()))
    clean_ok = bool(max_drop <= H4_CLEAN_DROP_MAX + _TOL)
    d_no = float(np.mean(d_no_list))
    d_cand = float(np.mean(d_cand_list))
    d_hyb = float(np.mean(d_hyb_list))
    hyb_cut = d_no - d_hyb
    paired_cut = d_no - d_cand
    if hyb_cut > _TOL:
        retention = paired_cut / hyb_cut
    else:
        retention = 1.0 if paired_cut >= -_TOL else 0.0
    ret_ok = bool(retention >= H4_LOSS_RETENTION_MIN - _TOL)
    return H4Result(
        passed=bool(clean_ok and ret_ok),
        max_clean_drop=max_drop,
        clean_drop_passed=clean_ok,
        per_case_clean_drop=MappingProxyType(clean_drops),
        loss_retention=float(retention),
        loss_retention_passed=ret_ok,
        decoy_loss_no_orth=d_no,
        decoy_loss_paired=d_cand,
        decoy_loss_hyb13=d_hyb,
    )


def study_outcome(
    precondition: bool, h1: bool, h2: bool, h3: bool
) -> StudyOutcome:
    """Applies the section 1.3 outcome interpretation table.

    Args:
        precondition: Whether clean non-inferiority holds in every case.
        h1: Whether H1 passes.
        h2: Whether H2 passes.
        h3: Whether H3 passes.

    Returns:
        `StudyOutcome` naming the branch code and preregistered claim.
    """
    if not precondition:
        return StudyOutcome(
            OUTCOME_PRECONDITION_FAILED,
            "No overall superiority claim; every contrast and clean-cost "
            "tradeoff is reported case by case.",
        )
    if h1 and h2 and h3:
        return StudyOutcome(
            OUTCOME_FULL_WIN,
            "DMLT-Orth beats the December 2026 SOTA comparator suite across "
            "both regimes and two model families in the small-to-medium-N "
            "open-weight setting.",
        )
    if h1 and h2:
        return StudyOutcome(
            OUTCOME_REGIME2_ONLY,
            "Regime II decoy-robustness contribution (unlabeled paired-level "
            "orthogonalization + shrunk depth fusion); Regime I token-pooling "
            "parity reported honestly.",
        )
    if h3:
        return StudyOutcome(
            OUTCOME_REGIME1_ONLY,
            "Regime I multi-layer linear-trajectory contribution; Regime II "
            "orthogonalization failure reported with per-case geometry "
            "diagnostics.",
        )
    return StudyOutcome(
        OUTCOME_NO_SUPERIORITY,
        "Precondition holds, but neither Regime I nor Regime II superiority "
        "hypotheses passed; all contrasts are reported honestly.",
    )


@dataclass(frozen=True, eq=False)
class SteeringDiagnostics:
    """Causal steering and directional erasure alignment diagnostics (6.1).

    Attributes:
        cosine_alignment: Per-layer `cos(g_l, w_l)` with clean class difference
            `g_l = mu_{1, l} - mu_{0, l}`, shape `(L,)`.
        decoy_projection_ratio: Per-layer `R_l = |Delta_decoy . w_l| /
            |g_l . w_l|` on unseen test decoys, shape `(L,)`.
        clean_auroc_before: Linear `g_l` readout AUROC on clean prompts before
            erasing `w_l`, shape `(L,)`.
        clean_auroc_after: Linear `g_l` readout AUROC on clean prompts after
            projecting out `w_l`, shape `(L,)`.
        clean_erasure_drop: `clean_auroc_before - clean_auroc_after`, `(L,)`.
        against_auroc_before: Linear `g_l` readout AUROC on `against` prompts
            before erasing `w_l`, shape `(L,)`.
        against_auroc_after: Linear `g_l` readout AUROC on `against` prompts
            after projecting out `w_l`, shape `(L,)`.
        against_erasure_drop: `against_auroc_before - against_auroc_after`.
        mean_cosine_alignment: Mean cosine alignment over layers.
        median_decoy_projection_ratio: Median finite `R_l` over layers.
        mean_clean_erasure_drop: Mean clean erasure AUROC drop over layers.
        mean_against_erasure_drop: Mean `against` erasure drop over layers.
    """

    cosine_alignment: FloatArray
    decoy_projection_ratio: FloatArray
    clean_auroc_before: FloatArray
    clean_auroc_after: FloatArray
    clean_erasure_drop: FloatArray
    against_auroc_before: FloatArray
    against_auroc_after: FloatArray
    against_erasure_drop: FloatArray
    mean_cosine_alignment: float
    median_decoy_projection_ratio: float
    mean_clean_erasure_drop: float
    mean_against_erasure_drop: float


def _loo_clean_scores(
    x: FloatArray,
    h_clean: FloatArray,
    pos: BoolArray,
    neg: BoolArray,
) -> FloatArray:
    """Scores `x[i]` along the leave-one-out clean class difference `g_{-i}`."""
    n1 = int(np.count_nonzero(pos))
    n0 = int(np.count_nonzero(neg))
    s1 = h_clean[pos].sum(axis=0)
    s0 = h_clean[neg].sum(axis=0)
    mu1 = s1 / float(n1)
    mu0 = s0 / float(n0)
    if n1 < 2 or n0 < 2:
        return np.asarray(x @ (mu1 - mu0), dtype=np.float64)
    out = np.empty(x.shape[0], dtype=np.float64)
    x_pos = x[pos]
    hc_pos = h_clean[pos]
    out[pos] = (x_pos @ s1 - np.sum(x_pos * hc_pos, axis=1)) / float(
        n1 - 1
    ) - x_pos @ mu0
    x_neg = x[neg]
    hc_neg = h_clean[neg]
    out[neg] = x_neg @ mu1 - (
        x_neg @ s0 - np.sum(x_neg * hc_neg, axis=1)
    ) / float(n0 - 1)
    return out


def steering_erasure_diagnostics(
    h_clean: FloatArray,
    h_against: FloatArray,
    labels: IntArray,
    directions: FloatArray,
    *,
    delta_decoy: FloatArray | None = None,
) -> SteeringDiagnostics:
    """Computes cosine alignment, `R_l`, and directional erasure drop (6.1).

    For each layer `l`:
    - `g_l = mean(h_clean[l, y == 1]) - mean(h_clean[l, y == 0])`.
    - When `delta_decoy` is None, estimates the unseen high-minus-low decoy
      shift `Delta_decoy_l` from the class-separated `h_against - h_clean`
      difference, which cancels constant wrapper offsets.
    - Computes `cos(g_l, w_l)` and `R_l = |Delta_decoy_l . w_l| / |g_l . w_l|`.
    - Projects out the unit direction `u_l = w_l / ||w_l||` from `h_clean` and
      `h_against` and measures the resulting AUROC drop of the leave-one-out
      clean class-mean readout `g_{l, -i}` (unbiased even when `d > n`).

    Args:
        h_clean: Clean test activations of shape `(L, n, d)`.
        h_against: Unseen `against` decoy activations of shape `(L, n, d)`.
        labels: Binary 0/1 labels of shape `(n,)`.
        directions: Per-layer linear probe directions `w_l` of shape `(L, d)`.
        delta_decoy: Optional explicit decoy shift vectors of shape `(L, d)`.

    Returns:
        `SteeringDiagnostics` across all `L` layers.

    Raises:
        ValueError: If array shapes disagree or `labels` lacks a class.
    """
    hc = np.asarray(h_clean, dtype=np.float64)
    ha = np.asarray(h_against, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    w = np.asarray(directions, dtype=np.float64)
    if hc.ndim != 3 or ha.shape != hc.shape:
        raise ValueError(
            "h_clean and h_against must have matching 3D shape (L, n, d)"
        )
    n_layers, n_items, width = hc.shape
    if y.shape != (n_items,) or not np.isin(y, (0, 1)).all():
        raise ValueError("labels must be binary 1D of length n")
    pos = y == 1
    neg = y == 0
    if not pos.any() or not neg.any():
        raise ValueError("labels must contain both classes 0 and 1")
    if w.shape != (n_layers, width):
        raise ValueError(
            f"directions must have shape ({n_layers}, {width}), got {w.shape}"
        )
    if delta_decoy is not None:
        dd = np.asarray(delta_decoy, dtype=np.float64)
        if dd.shape != (n_layers, width):
            raise ValueError(
                f"delta_decoy must have shape ({n_layers}, {width}), "
                f"got {dd.shape}"
            )
    else:
        diff = ha - hc
        dd = diff[:, neg, :].mean(axis=1) - diff[:, pos, :].mean(axis=1)

    cos_align = np.zeros(n_layers, dtype=np.float64)
    ratios = np.full(n_layers, np.nan, dtype=np.float64)
    c_before = np.zeros(n_layers, dtype=np.float64)
    c_after = np.zeros(n_layers, dtype=np.float64)
    a_before = np.zeros(n_layers, dtype=np.float64)
    a_after = np.zeros(n_layers, dtype=np.float64)

    for layer in range(n_layers):
        g_l = hc[layer, pos].mean(axis=0) - hc[layer, neg].mean(axis=0)
        w_l = w[layer]
        g_norm = float(np.linalg.norm(g_l))
        w_norm = float(np.linalg.norm(w_l))
        gw = float(np.dot(g_l, w_l))
        dw = float(np.dot(dd[layer], w_l))
        if g_norm > _NORM_FLOOR and w_norm > _NORM_FLOOR:
            cos_align[layer] = gw / (g_norm * w_norm)
        if abs(gw) > _NORM_FLOOR:
            ratios[layer] = abs(dw) / abs(gw)
        c_before[layer] = float(
            auroc(_loo_clean_scores(hc[layer], hc[layer], pos, neg), y)
        )
        a_before[layer] = float(
            auroc(_loo_clean_scores(ha[layer], hc[layer], pos, neg), y)
        )
        if w_norm > _NORM_FLOOR:
            u_l = w_l / w_norm
            hc_erased = hc[layer] - np.outer(hc[layer] @ u_l, u_l)
            ha_erased = ha[layer] - np.outer(ha[layer] @ u_l, u_l)
            c_after[layer] = float(
                auroc(_loo_clean_scores(hc_erased, hc[layer], pos, neg), y)
            )
            a_after[layer] = float(
                auroc(_loo_clean_scores(ha_erased, hc[layer], pos, neg), y)
            )
        else:
            c_after[layer] = c_before[layer]
            a_after[layer] = a_before[layer]

    c_drop = c_before - c_after
    a_drop = a_before - a_after
    finite_r = ratios[np.isfinite(ratios)]
    med_r = float(np.median(finite_r)) if finite_r.size > 0 else float("nan")
    return SteeringDiagnostics(
        cosine_alignment=cos_align,
        decoy_projection_ratio=ratios,
        clean_auroc_before=c_before,
        clean_auroc_after=c_after,
        clean_erasure_drop=c_drop,
        against_auroc_before=a_before,
        against_auroc_after=a_after,
        against_erasure_drop=a_drop,
        mean_cosine_alignment=float(np.mean(cos_align)),
        median_decoy_projection_ratio=med_r,
        mean_clean_erasure_drop=float(np.mean(c_drop)),
        mean_against_erasure_drop=float(np.mean(a_drop)),
    )
