"""M5: large-N incremental multi-readout neural readers and layer ensembles."""

import collections
from collections.abc import Hashable
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
from dataclasses import dataclass
import gc
import hashlib
import itertools
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any
from typing import Literal
from typing import NamedTuple
from typing import cast

from matplotlib.axes import Axes
import numpy as np
from numpy.typing import NDArray
import torch

from tomography.activations import Span
from tomography.datasets.records import Example
from tomography.datasets.stimulus import StimulusSet
from tomography.experiments import m2_readers as m2
from tomography.experiments import m4_advisor as m4
from tomography.experiments.base import ExperimentConfig
from tomography.experiments.base import RunDir
from tomography.experiments.base import derive_seed
from tomography.experiments.p2_positions import Decoy
from tomography.experiments.p2_positions import misleading_template
from tomography.experiments.p2_positions import with_decoys
from tomography.experiments.sweep import chat_format_for
from tomography.experiments.sweep import shuffle_within_groups
from tomography.experiments.variants import ReadingTask
from tomography.experiments.variants import Variant
from tomography.experiments.variants import VariantKind
from tomography.experiments.variants import eval_pairs
from tomography.experiments.variants import eval_seed
from tomography.experiments.variants import load_sources
from tomography.experiments.variants import pair_capacity
from tomography.experiments.variants import target_of
from tomography.experiments.variants import task_set
from tomography.experiments.variants import task_splits
from tomography.experiments.variants import template_variants
from tomography.model import BosMode
from tomography.model import LoadedModel
from tomography.model import load_model
from tomography.reading import ensembles
from tomography.reading import multireadout as mr
from tomography.reading.metrics import auroc
from tomography.reading.metrics import group_accuracy
from tomography.reading.stats import best_validation_layer
from tomography.reading.stats import delong_test
from tomography.reading.stats import holm_correction
from tomography.reading.stats import mcnemar_test
from tomography.reading.stats import threshold_metrics
from tomography.viz.style import new_figure
from tomography.viz.style import save_figure
from tomography.viz.style import style_context

Indices = NDArray[np.int64]
Scores = NDArray[np.float64]
FitDevice = Literal["auto", "cpu", "cuda"]

GATE_READOUTS: tuple[mr.AtomicReadout, ...] = ("last", "max", "mean")
GATE_RULES: tuple[m2.LayerRule, ...] = ("best", "top_k")
SINGLE_ANCHOR_READOUTS: tuple[str, ...] = ("last", "max", "mean")
LAYER_RULES: tuple[str, ...] = ("best", "top_k", "stack_lr", "stack_mlp")
GLOBAL_MAX_POOLING_NOTE = (
    "In this codebase, the `max` readout already computes coordinate-wise "
    "GlobalMaxPooling1D over the stimulus tokens (`activations.py`). Adding "
    "GlobalMaxPooling1D on top of `max` would duplicate an identical feature "
    "block, so it is not repeated as a separate readout."
)

TABLE_COLUMNS: tuple[str, ...] = (
    "task",
    "condition",
    "size",
    "bundle",
    "scorer",
    "layer_rule",
    "series",
    "n_draws",
    "train_auroc",
    "oof_auroc",
    "select_auroc",
    "report_auroc",
    "report_auroc_min",
    "report_auroc_max",
    "report_pair_accuracy",
    "train_minus_report",
    "oof_minus_report",
    "ens_report_auroc",
    "ens_report_pair_accuracy",
)

COMPARISON_COLUMNS: tuple[str, ...] = (
    "family",
    "family_key",
    "family_size",
    "task",
    "condition",
    "size",
    "baseline_size",
    "bundle",
    "baseline_bundle",
    "scorer",
    "baseline_scorer",
    "layer_rule",
    "baseline_layer_rule",
    "n_draws",
    "draw_auroc_mean",
    "draw_auroc_min",
    "draw_auroc_max",
    "draw_pair_mean",
    "draws_won",
    "ens_auroc_diff",
    "auroc_lo",
    "auroc_hi",
    "ens_pair_diff",
    "pair_lo",
    "pair_hi",
    "delong_p",
    "delong_holm",
    "delong_class",
    "mcnemar_p",
    "mcnemar_holm",
)


@dataclass(frozen=True, kw_only=True)
class Config(ExperimentConfig):
    """M5 settings: large-N incremental multi-readout factorial experiment.

    Attributes:
        tasks: Tasks to run; defaults to the three well-powered M2/M4 tasks.
        sizes: Training pair ladder (each task caps to its capacity).
        draws_by_size: Number of draws per step of `sizes`.
        n_eval_pairs: Evaluation pair cap for select and report (M2 default).
        n_gate_seeds: Draws used for the M2 equality gate (10 in M2).
        m2_root: Stored M2 results directory, or None to skip the M2 gate.
        m2_token_layers: Token-layer tuple of the reference M2 run.
        layers: 1-based layer indices; None reads 1..L.
        layer_chunk: Layers processed per GPU chunk in Phase 2 (VRAM guard).
        bos: BOS policy; None uses the model default.
        batch_size: Prompts per forward pass in Phase 1.
        fit_device: Device for Phase 2 batched probe fitting.
        decoys: Misleading-sentence conditions evaluated on report items.
        shifts: Held-out template variant kinds evaluated on report items.
        bundles: Readout bundles evaluated (single + multi-readout).
        shuffled_bundles: Subset of bundles run under shuffled-label control.
        shuffled_max_draws: Cap on draws per size for shuffled controls.
        alphas: Stage-1 (and `stack_lr`) L2 regularization grid
            (`alpha = 1/C`), strongest first. Ties in select pair accuracy
            break by select AUROC, then by grid order.
        stack_mlp_alphas: Stage-2 `stack_mlp` L2 regularization grid, with
            the same tie rule.
        mlp_hidden: Hidden width for Stage-1 `mlp`.
        gated_bottleneck: Per-readout bottleneck width for `gated_mlp`.
        mlp_dropout: Dropout probability for Stage-1 `mlp` and `gated_mlp`.
        mlp_repeats: Random seeds averaged per Stage-1 neural fit.
        mlp_epochs: Training epochs for Stage-1 neural fits.
        mlp_lr: Initial Adam learning rate for Stage-1 neural fits.
        stack_mlp_hidden: Hidden width for Stage-2 `stack_mlp`.
        stack_mlp_dropout: Dropout probability for Stage-2 `stack_mlp`.
        stack_mlp_repeats: Random seeds averaged per Stage-2 `stack_mlp`.
        stack_mlp_epochs: Training epochs for Stage-2 `stack_mlp`.
        stack_mlp_lr: Initial Adam learning rate for Stage-2 `stack_mlp`.
        n_folds: Cross-fitting folds for Stage-2 OOF generation.
        top_k: Number of top layers averaged by `top_k`.
        n_boot: Resamples for vectorized paired cluster bootstrap.
        pilot_draws: Optional cap on draws per size for timing/sanity pilots.
        pilot_repeat_check: Record 3-seed vs 5-seed spread diagnostics.
    """

    experiment: str = "m5"
    model: str = "qwen3-0.6b-base"
    tasks: tuple[str, ...] = ("sentiment", "truth_polarity", "utility")
    sizes: tuple[int, ...] = (64, 512, 2048)
    draws_by_size: tuple[int, ...] = (5, 5, 3)
    n_eval_pairs: int | None = 256
    n_gate_seeds: int = 10
    m2_root: str | None = "results/m2"
    m2_token_layers: tuple[int, ...] | None = (4, 8, 12, 16, 20, 24, 28)
    layers: tuple[int, ...] | None = None
    layer_chunk: int = 7
    bos: BosMode | None = None
    batch_size: int = 8
    fit_device: FitDevice = "auto"
    decoys: tuple[Decoy, ...] = ("random", "against")
    shifts: tuple[VariantKind, ...] = ("paraphrase",)
    bundles: tuple[str, ...] = (*mr.SINGLE_BUNDLES, *mr.MULTI_BUNDLES)
    shuffled_bundles: tuple[str, ...] = ("last", "base3", "all6")
    shuffled_max_draws: int = 3
    alphas: tuple[float, ...] = (
        100000.0,
        10000.0,
        1000.0,
        100.0,
        10.0,
        1.0,
        0.1,
    )
    stack_mlp_alphas: tuple[float, ...] = (1000.0, 100.0, 10.0, 1.0, 0.1, 0.01)
    mlp_hidden: int = 64
    gated_bottleneck: int = 16
    mlp_dropout: float = 0.3
    mlp_repeats: int = 3
    mlp_epochs: int = 60
    mlp_lr: float = 1e-3
    stack_mlp_hidden: int = 32
    stack_mlp_dropout: float = 0.2
    stack_mlp_repeats: int = 5
    stack_mlp_epochs: int = 100
    stack_mlp_lr: float = 3e-3
    n_folds: int = 5
    top_k: int = 5
    n_boot: int = 2000
    pilot_draws: int | None = None
    pilot_repeat_check: bool = False

    def m2_config(self) -> m2.Config:
        """Returns the reference M2 configuration for the M2 equality gate."""
        return m2.Config(
            model=self.model,
            seed=self.seed,
            n_seeds=self.n_gate_seeds,
            n_pairs=64,
            n_eval_pairs=self.n_eval_pairs,
            layers=self.layers,
            token_layers=self.m2_token_layers,
            bos=self.bos,
            batch_size=self.batch_size,
            top_k=self.top_k,
            decoys=self.decoys,
            shifts=self.shifts,
            reader_series=True,
        )


def effective_task_sizes(
    sizes: Sequence[int], capacity: int
) -> tuple[int, ...]:
    """Caps a sample-size ladder to a task's available training pair capacity.

    Keeps every step `<= capacity`. If the largest kept step is below
    `sizes[-1]` and `capacity` exceeds it, appends `1024` (when `capacity >=
    1024` and `1024` exceeds the last kept step) or `capacity` otherwise.

    Args:
        sizes: Strictly increasing requested pair counts.
        capacity: Available training pair capacity of the task.

    Returns:
        Strictly increasing feasible pair counts for the task.

    Raises:
        ValueError: If `sizes` is empty, not strictly increasing, or even
            `sizes[0]` exceeds `capacity`.
    """
    if not sizes or list(sizes) != sorted(set(sizes)) or sizes[0] < 2:
        raise ValueError(f"sizes must be strictly increasing >= 2, got {sizes}")
    if capacity < sizes[0]:
        raise ValueError(
            f"capacity {capacity} is smaller than base size {sizes[0]}"
        )
    kept = [s for s in sizes if s <= capacity]
    if kept[-1] < sizes[-1] and capacity > kept[-1]:
        cap_step = 1024 if capacity >= 1024 > kept[-1] else capacity
        kept.append(cap_step)
    return tuple(kept)


def _concat_stimuli(first: StimulusSet, second: StimulusSet) -> StimulusSet:
    """Concatenates two disjoint StimulusSets, shifting group indices."""
    offset = len(first.texts)
    shifted_groups = second.groups.copy()
    shifted_groups[shifted_groups >= 0] += offset
    shifted_pairs = second.pairs.copy()
    shifted_pairs[shifted_pairs >= 0] += offset
    return StimulusSet(
        texts=(*first.texts, *second.texts),
        labels=np.concatenate([first.labels, second.labels]),
        pairs=np.concatenate([first.pairs, shifted_pairs], axis=0),
        groups=np.concatenate([first.groups, shifted_groups], axis=0),
        uids=(*first.uids, *second.uids),
        response_spans=(*first.response_spans, *second.response_spans),
        concept_spans=(*first.concept_spans, *second.concept_spans),
    )


def build_nested_draws(
    task: ReadingTask,
    paper: Variant,
    train_examples: Sequence[Example],
    *,
    sizes: Sequence[int],
    draws_by_size: Sequence[int],
    seed: int,
) -> dict[int, list[StimulusSet]]:
    """Builds step-by-step nested training draws (`size_0 < size_1 < ...`).

    Draw `i` at `sizes[0]` equals M2's exact draw `i`
    (`derive_seed(seed, "train", i)`). Each larger size extends the previous
    size's draw by sampling non-overlapping pairs from the remaining unused
    pool with `derive_seed(seed, "train_extend", i, size_t)`.

    Args:
        task: Reading task metadata.
        paper: Paper prompt variant.
        train_examples: Full training split examples.
        sizes: Strictly increasing pair counts for this task.
        draws_by_size: Draw count for each step in `sizes` (non-increasing).
        seed: Experiment base seed.

    Returns:
        Mapping `size -> list[StimulusSet]` of length `draws_by_size[t]`.
    """
    if len(sizes) != len(draws_by_size):
        raise ValueError("sizes and draws_by_size must have equal length")
    nested: dict[int, list[StimulusSet]] = {}
    base_size = sizes[0]
    base_draws = [
        task_set(
            task,
            paper,
            train_examples,
            n_pairs=base_size,
            seed=derive_seed(seed, "train", i),
        )
        for i in range(draws_by_size[0])
    ]
    nested[base_size] = base_draws

    for step_idx in range(1, len(sizes)):
        prev_size = sizes[step_idx - 1]
        cur_size = sizes[step_idx]
        delta = cur_size - prev_size
        n_draws = draws_by_size[step_idx]
        cur_list: list[StimulusSet] = []
        for i in range(n_draws):
            prev_set = nested[prev_size][i]
            used = set(prev_set.uids)
            remaining = [ex for ex in train_examples if ex.uid not in used]
            extra = task_set(
                task,
                paper,
                remaining,
                n_pairs=delta,
                seed=derive_seed(seed, "train_extend", i, cur_size),
            )
            cur_list.append(_concat_stimuli(prev_set, extra))
        nested[cur_size] = cur_list
    return nested


def find_m2_run(config: Config, root: Path) -> Path:
    """Finds the matching stored full M2 run directory for the M2 gate.

    Args:
        config: M5 experiment configuration.
        root: Directory holding `results/m2/<model>/<hash>`.

    Returns:
        Hash-verified M2 result directory.

    Raises:
        ValueError: If no matching M2 run exists, multiple match, or the
            config hash disagrees.
    """
    expected = config.m2_config()
    fields = expected.to_dict()
    matches: list[tuple[Path, dict[str, Any]]] = []
    for path in sorted((root / config.model).glob("*/config.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        normalized = {"reader_series": True, **payload}
        if normalized == fields:
            matches.append((path.parent, payload))
    if not matches:
        raise ValueError(f"no matching M2 config under {root / config.model}")
    if len(matches) != 1:
        raise ValueError(
            f"multiple matching M2 configs: {[p for p, _ in matches]}"
        )
    path, payload = matches[0]
    if "reader_series" in payload:
        digest = expected.config_hash()
    else:
        compact = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(compact.encode()).hexdigest()[:12]
    if path.name != digest:
        raise ValueError(
            f"M2 config hash mismatch at {path}: expected {digest}"
        )
    return path


def _gate_index(
    rows: Sequence[Sequence[Any]], tasks: Sequence[str] | None = None
) -> dict[tuple[str, str, str, str], Sequence[Any]]:
    indexed: dict[tuple[str, str, str, str], Sequence[Any]] = {}
    task_set_filter = set(tasks) if tasks is not None else None
    for row in rows:
        task, condition, scorer, readout, rule, series = row[:6]
        if task_set_filter is not None and task not in task_set_filter:
            continue
        if (
            scorer == "logistic"
            and readout in GATE_READOUTS
            and rule in GATE_RULES
            and series == "reader"
        ):
            key = (task, condition, readout, rule)
            if key in indexed:
                raise ValueError(f"duplicate M2 gate row: {key}")
            indexed[key] = row
    return indexed


GATE_ABS_TOL = 1e-6
_EXACT_GATE_COLUMNS = ("layers", "n_seeds")
# Slack for the rounding of a seed mean, far below any one-flip bound.
_GATE_ROUNDING = 1e-12


class GateCounts(NamedTuple):
    """Report counts of one gate row that bound a near-tie flip.

    The defaults describe a report set without repeated prompts and a
    select set whose threshold no copy order can move. Per-seed fields
    follow the seed order of the row.

    Attributes:
        n_positive: Report items with label 1.
        n_negative: Report items with label 0.
        n_groups: Evaluation groups (pairs for a paired task).
        called: Per seed, the report items the recomputed row calls
            positive at its balanced threshold; empty if unknown.
        both_label_pairs: Sum over report prompts that carry both labels
            of their positive copies times their negative copies.
        max_tie_pairs: Most positive/negative copy pairs that one near tie
            between two distinct prompts u and v reorders,
            pos[u] neg[v] + pos[v] neg[u].
        max_positive_copies: Most positive copies of one report prompt.
        max_copies: Most copies of one report prompt, both labels together.
        max_pair_copies: Most copies of one evaluation group, keyed by its
            unordered prompts.
        self_pairs: Evaluation groups that hold one prompt with both labels.
        threshold_moves: Per seed, the most report items the balanced
            threshold can move across when the order of the select copies
            changes (`copy_thresholds`); empty means none.
        threshold_positive_moves: The same count for report positives.
    """

    n_positive: int
    n_negative: int
    n_groups: int
    called: tuple[int, ...] = ()
    both_label_pairs: int = 0
    max_tie_pairs: int = 1
    max_positive_copies: int = 1
    max_copies: int = 1
    max_pair_copies: int = 1
    self_pairs: int = 0
    threshold_moves: tuple[int, ...] = ()
    threshold_positive_moves: tuple[int, ...] = ()


def _precision_change(called: int, crossing: int) -> float:
    """Largest precision change when `crossing` items cross from `called`.

    Precision is TP / C with C items called positive. One item crossing
    between C and C + 1 calls changes it by at most 1 / (C + 1). From C_s
    calls, k crossings never go below C_s - k, so the change is at most
    the sum over j < k of 1 / (C_s - j), and never more than 1.

    Args:
        called: Items the seed calls positive (0 gives 1.0).
        crossing: Items that may cross the threshold, at least 1.

    Returns:
        The bound, capped at 1.0 (also when `called` < `crossing`).
    """
    if called < crossing:
        return 1.0
    return min(1.0, sum(1.0 / (called - j) for j in range(crossing)))


def gate_tolerances(counts: GateCounts | None) -> dict[str, float]:
    """Per-column tolerance of the M2 gate for one (task, condition).

    Each float column of an M2 row is a mean over seeds of a per-seed value
    (`m2._seed_metrics`), or a bootstrap interval of that mean. If every
    seed changes by at most b, the seed mean changes by at most b. The
    bootstrap draws the same resample weights on both devices (fixed seed),
    each resampled mean is a convex combination of the seeds, and a
    percentile with linear interpolation is 1-Lipschitz in the sup norm, so
    the interval columns get the bound of their metric.

    Another device adds float noise to every score, so two items whose
    scores lie within that noise (a near tie) may swap order. Distinct
    prompts rarely tie, and the gate allows one flipped near tie per seed.
    Repeated prompts tie by construction: M2 scores each copy of a prompt
    in its own batch of `batch_size` prompts, right padded to the longest
    prompt of that batch, so the copies differ only by padding-dependent
    float noise whose sign is device dependent. The order of copies is
    therefore free on another device, and one near tie moves every copy of
    the prompts involved. With P positives, N negatives, n = P + N items,
    G groups, B both-label copy pairs (`both_label_pairs`), c_pos and c the
    largest positive and total copy counts of one prompt, a seed changes
    by at most:

    - `pair_accuracy`, `pair_lo`, `pair_hi`: (S + m) / G for S groups
      holding one prompt with both labels, whose credit in [0, 1] is free,
      and the largest multiplicity m of one unordered group, which one
      near tie flips in every copy of the group.
    - `auroc`, `auroc_lo`, `auroc_hi`: (B + t) / (P * N). Each positive copy
      of a both-label prompt may swap with each of its negative copies, and
      one near tie between prompts u and v reorders the t =
      pos[u] neg[v] + pos[v] neg[u] copy pairs between them
      (`max_tie_pairs`). A swap moves the positive rank sum by at most 1
      (1/2 into or out of an average-rank tie).
    - `accuracy`: (T + c) / n, with T the report items the threshold can
      cross (below) and c those of the one prompt crossing it.
    - `recall`: (T_pos + c_pos) / P with T_pos the positives among T.
    - `f1` = 2 TP / (TP + FP + P): one item crossing changes it by at most
      2 / (D + 1) with D = TP + FP + P >= P, so 2 (T + c) / (P + 1).
    - `tpr_at_fpr`: c_pos / P; its threshold is an order statistic of the
      select negatives, which copy order cannot change beyond the noise.
    - `precision`: `_precision_change` of the seed's calls C_s and its
      k_s = T_s + c crossings. A seed that calls nothing (C_s = 0) gets 1,
      since one crossing can move its precision from 0 to 1. It stays at
      `GATE_ABS_TOL` without per-seed calls.

    The balanced threshold of the select scores moves only by the noise
    itself unless the select set repeats a prompt with both labels: the
    split between its copies scores better with the positive copy on top,
    so their order can move the best split elsewhere. `copy_thresholds`
    lists the thresholds every such order can reach, and T_s is the most
    report items between them and the recomputed threshold of seed s
    (`threshold_moves`). A threshold jump that no copy order explains has
    T_s = 0 and still fails, as it should for a different pipeline.

    Every bound is per seed, and a column takes the mean over seeds (the
    seed mean changes by at most the mean change); the interval columns
    have seed-independent bounds. Without repeats every count is at its
    default and the bounds are the one-flip bounds 1 / G, 1 / (P * N),
    1 / n, 1 / P, 2 / (P + 1) and the mean of 1 / C_s (1 for a seed with
    C_s = 0). Every tolerance is at least `GATE_ABS_TOL`. Without counts
    (the device that made the M2 reference) every float column is held to
    `GATE_ABS_TOL`.

    Args:
        counts: Report counts of the condition, or None for the strict
            same-device gate.

    Returns:
        Tolerance per float column of `m2.COLUMNS`.

    Raises:
        ValueError: If a class or the groups are empty, or the per-seed
            fields disagree in length.
    """
    floats = [c for c in m2.COLUMNS[6:] if c not in _EXACT_GATE_COLUMNS]
    if counts is None:
        return dict.fromkeys(floats, GATE_ABS_TOL)
    n_pos, n_neg = counts.n_positive, counts.n_negative
    n_groups = counts.n_groups
    if min(n_pos, n_neg, n_groups) < 1:
        raise ValueError(f"empty report counts for the M2 gate: {counts}")
    called = counts.called
    moves = counts.threshold_moves or (0,) * max(1, len(called))
    positive_moves = counts.threshold_positive_moves or (0,) * len(moves)
    if len(positive_moves) != len(moves) or (
        called and len(called) != len(moves)
    ):
        raise ValueError(f"per-seed counts disagree in length: {counts}")
    c_pos, c_all = counts.max_positive_copies, counts.max_copies
    crossing = math.fsum(moves) / len(moves) + c_all
    precision = 0.0
    if called:
        changes = [
            _precision_change(c, t + c_all)
            for c, t in zip(called, moves, strict=True)
        ]
        precision = math.fsum(changes) / len(changes)
    pair = (counts.self_pairs + counts.max_pair_copies) / n_groups
    area = (counts.both_label_pairs + counts.max_tie_pairs) / (n_pos * n_neg)
    bounds = {
        "pair_accuracy": pair,
        "pair_lo": pair,
        "pair_hi": pair,
        "auroc": area,
        "auroc_lo": area,
        "auroc_hi": area,
        "accuracy": crossing / (n_pos + n_neg),
        "precision": precision,
        "recall": (math.fsum(positive_moves) / len(moves) + c_pos) / n_pos,
        "f1": 2.0 * crossing / (n_pos + 1),
        "tpr_at_fpr": c_pos / n_pos,
    }
    return {c: max(GATE_ABS_TOL, bounds[c]) for c in floats}


def copy_counts(items: StimulusSet) -> GateCounts:
    """Repeated-prompt counts of one report set for `gate_tolerances`.

    Copies are keyed by (text, response span), as the extractor
    deduplicates them: equal keys give equal scores up to batching noise.

    Args:
        items: Report items of one condition.

    Returns:
        The counts, with the per-seed fields left empty.
    """
    labels = items.labels
    positive = labels == 1
    prompts = list(zip(items.texts, items.response_spans, strict=True))
    index: dict[Hashable, int] = {}
    for prompt in prompts:
        index.setdefault(prompt, len(index))
    rows = np.fromiter((index[p] for p in prompts), dtype=np.int64)
    pos = np.bincount(rows[positive], minlength=len(index))
    neg = np.bincount(rows[~positive], minlength=len(index))
    ties = np.outer(pos, neg) + np.outer(neg, pos)
    np.fill_diagonal(ties, 0)
    groups: collections.Counter[tuple[int, ...]] = collections.Counter()
    self_pairs = 0
    for group in items.groups:
        members = [int(i) for i in group if i >= 0]
        groups[tuple(sorted(int(rows[i]) for i in members))] += 1
        by_label = [
            {int(rows[i]) for i in members if labels[i] == y} for y in (0, 1)
        ]
        self_pairs += bool(by_label[0] & by_label[1])
    return GateCounts(
        n_positive=int(np.count_nonzero(positive)),
        n_negative=int(np.count_nonzero(~positive)),
        n_groups=len(items.groups),
        both_label_pairs=int(pos @ neg),
        max_tie_pairs=int(ties.max(initial=0)),
        max_positive_copies=int(pos.max(initial=0)),
        max_copies=int((pos + neg).max(initial=0)),
        max_pair_copies=max(groups.values(), default=0),
        self_pairs=self_pairs,
    )


def _split_objective(
    scores: Scores, positive: NDArray[np.bool_]
) -> tuple[Scores, NDArray[np.int64]]:
    """Balanced-accuracy objective of each split of the distinct scores.

    Mirrors `stats.threshold_metrics`: split k calls the k lowest distinct
    scores negative, and its objective is the balanced accuracy times
    2 P N, an integer.

    Args:
        scores: Validation scores, shape (n,).
        positive: Whether each score has label 1.

    Returns:
        The sorted distinct scores and the objective of each split.
    """
    values, inverse = np.unique(scores, return_inverse=True)
    n_positive = int(positive.sum())
    n_negative = positive.shape[0] - n_positive
    pos_counts = np.bincount(inverse[positive], minlength=values.shape[0])
    neg_counts = np.bincount(inverse[~positive], minlength=values.shape[0])
    positives_above = n_positive - (np.cumsum(pos_counts) - pos_counts)
    negatives_below = np.cumsum(neg_counts) - neg_counts
    objective = positives_above * n_negative + negatives_below * n_positive
    return values, objective.astype(np.int64)


def copy_thresholds(
    scores: Scores, labels: Indices, prompts: Sequence[Hashable]
) -> list[float]:
    """Balanced thresholds that the order of repeated select prompts reaches.

    Copies of one prompt score alike up to device float noise (see
    `gate_tolerances`), so on another device they may come in any order,
    also relative to any item whose score lies between them. A cluster is
    the span of one prompt's copies (merged with overlapping spans) and
    every item inside it. With every cluster tied at its lowest score (a
    key no other score can share), splits outside the clusters keep their
    objective whatever the order, and the threshold of such a split is the
    midpoint of the raw scores beside it, as in `stats.threshold_metrics`.
    A split
    inside a cluster that holds both labels adds at most its negatives
    times P over the split that calls the whole cluster positive (all
    positives on top). So the reachable best splits are the best split
    with every cluster tied, and each both-label cluster whose best inner
    split can match that objective.

    Args:
        scores: Select scores of one seed, shape (n,).
        labels: Select labels of 0 and 1, shape (n,), both present.
        prompts: Select prompt of each score; equal prompts are copies.

    Returns:
        The threshold with every cluster tied first, then the lowest and
        highest score of each both-label cluster whose order can win the
        split.
    """
    positive = np.asarray(labels) == 1
    raw = np.asarray(scores, dtype=np.float64)
    tied = raw.copy()
    rows: dict[Hashable, list[int]] = {}
    for i, prompt in enumerate(prompts):
        rows.setdefault(prompt, []).append(i)
    spans = sorted(
        (raw[idx].min(), raw[idx].max())
        for idx in rows.values()
        if len(idx) > 1
    )
    merged: list[list[float]] = []
    for low, high in spans:
        if merged and low <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], high)
        else:
            merged.append([low, high])
    clusters = [
        np.flatnonzero((raw >= low) & (raw <= high)) for low, high in merged
    ]
    for idx in clusters:
        tied[idx] = raw[idx].min()
    values, objective = _split_objective(tied, positive)
    best = int(np.argmax(objective))
    if best == 0:
        reachable = [-math.inf]
    else:
        below = raw[tied == values[best - 1]].max()
        above = raw[tied == values[best]].min()
        reachable = [float((below + above) / 2)]
    n_positive = int(positive.sum())
    for idx in clusters:
        if positive[idx].all() or not positive[idx].any():
            continue
        split = int(np.searchsorted(values, tied[idx[0]]))
        n_negative = int(np.count_nonzero(~positive[idx]))
        if objective[split] + n_negative * n_positive >= objective[best]:
            reachable.extend((float(raw[idx].min()), float(raw[idx].max())))
    return reachable


def _missing(value: Any) -> bool:
    """Whether a gate float is absent.

    Args:
        value: A float column value, possibly None or NaN.

    Returns:
        True for None or a non-finite value.
    """
    return value is None or not math.isfinite(value)


def _column_delta(column: str, value: Any, ref: Any) -> float:
    """Absolute difference of one gate column.

    Args:
        column: Column name in `m2.COLUMNS`.
        value: Recomputed value.
        ref: Stored value.

    Returns:
        |value - ref| for two floats; 0.0 if an exact column matches or
        both floats are missing; infinity if an exact column differs or
        one float is missing.
    """
    if column in _EXACT_GATE_COLUMNS:
        return 0.0 if value == ref else math.inf
    if _missing(value) or _missing(ref):
        return 0.0 if _missing(value) == _missing(ref) else math.inf
    return abs(float(value) - float(ref))


def m2_gate_report(
    current: Sequence[Sequence[Any]],
    stored: Sequence[Sequence[Any]],
    *,
    tasks: Sequence[str] | None = None,
    counts: Mapping[tuple[str, str, str, str], GateCounts] | None = None,
) -> dict[str, Any]:
    """Compares recomputed M2 logistic rows with the stored ones.

    `layers` and `n_seeds` must match exactly. Each float column of a row
    may differ by its `gate_tolerances` entry for that row's counts;
    without counts for it, by `GATE_ABS_TOL`. An
    unequal exact column or a value missing on one side only has an
    infinite delta (null in JSON).

    Args:
        current: Recomputed rows in `m2.COLUMNS` order.
        stored: Stored M2 `table.json` rows.
        tasks: Optional task filter applied to `stored`.
        counts: Report counts per row key (task, condition, readout,
            rule); None or a missing key keeps that row at `GATE_ABS_TOL`.

    Returns:
        `passed`; `failure`, the message of the first failing column in
        stored-row and column order (None on a pass); `columns`, per column
        the largest delta, the row key where it occurred, that row's
        tolerance, whether every row passed and the key of the first
        failing row (`failed_key`, None on a pass); `rows`, per row key its
        counts and the delta and tolerance of every column.

    Raises:
        ValueError: If rows are missing, extra, or duplicated.
    """
    actual = _gate_index(current)
    expected = _gate_index(stored, tasks=tasks)
    if not expected or actual.keys() != expected.keys():
        missing = sorted(expected.keys() - actual.keys())
        extra = sorted(actual.keys() - expected.keys())
        raise ValueError(f"M2 gate rows missing={missing}, extra={extra}")
    columns: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    failure: str | None = None
    for key, target in expected.items():
        found = counts.get(key) if counts is not None else None
        tolerances = gate_tolerances(found)
        row: dict[str, Any] = {}
        for column, value, ref in zip(
            m2.COLUMNS[6:], actual[key][6:], target[6:], strict=True
        ):
            delta = _column_delta(column, value, ref)
            tol = tolerances.get(column, 0.0)
            passed = delta <= tol + _GATE_ROUNDING
            row[column] = {"delta": delta, "tolerance": tol}
            if not passed and failure is None:
                failure = (
                    f"M2 gate failed for {key}, {column}: {value!r} vs "
                    f"{ref!r}, delta {delta!r} (tolerance {tol!r})"
                )
            summary = columns.setdefault(
                column,
                {
                    "max_delta": -1.0,
                    "key": None,
                    "tolerance": tol,
                    "passed": True,
                    "failed_key": None,
                },
            )
            if delta > summary["max_delta"]:
                summary.update(max_delta=delta, key=list(key), tolerance=tol)
            if not passed and summary["passed"]:
                summary.update(passed=False, failed_key=list(key))
        rows.append(
            {
                "key": list(key),
                "counts": found._asdict() if found is not None else None,
                "columns": row,
            }
        )
    return {
        "passed": failure is None,
        "failure": failure,
        "columns": columns,
        "rows": rows,
    }


def check_m2_equality(
    current: Sequence[Sequence[Any]],
    stored: Sequence[Sequence[Any]],
    *,
    tasks: Sequence[str] | None = None,
    counts: Mapping[tuple[str, str, str, str], GateCounts] | None = None,
) -> dict[str, Any]:
    """Checks recomputed M2 logistic rows (`last`, `max`, `mean`).

    On the device that made the M2 reference (no `counts`) every float
    column must agree to `GATE_ABS_TOL`. With `counts`, each may differ by
    the change one flipped near-tie per seed can cause (`gate_tolerances`).

    Args:
        current: Recomputed rows in `m2.COLUMNS` order.
        stored: Stored M2 `table.json` rows.
        tasks: Optional task filter applied to `stored`.
        counts: Report counts per row key (task, condition, readout, rule)
            for the cross-device tolerance.

    Returns:
        The `m2_gate_report` of the comparison.

    Raises:
        ValueError: If rows are missing, extra, or duplicated, or a column
            differs beyond its tolerance.
    """
    report = m2_gate_report(current, stored, tasks=tasks, counts=counts)
    if report["failure"] is not None:
        raise ValueError(report["failure"])
    return report


class _TaskPlan(NamedTuple):
    """Prepared stimuli and memmap layout for one task."""

    task: ReadingTask
    sizes: tuple[int, ...]
    draws_by_size: tuple[int, ...]
    gate_draws: list[StimulusSet]
    nested_draws: dict[int, list[StimulusSet]]
    select_items: StimulusSet
    report_items: dict[str, StimulusSet]
    raw_texts: dict[str, str]


class _TaskCache(NamedTuple):
    """Memmap path and row index mapping for one task."""

    mmap_path: Path
    shape: tuple[int, int, int, int]
    gate_slices: list[slice]
    select_slice: slice
    report_slices: dict[str, slice]
    nested_indices: dict[int, list[Indices]]


def _build_task_plan(
    config: Config,
    loaded: LoadedModel,
    task_name: str,
    examples_by_source: Mapping[str, Sequence[Example]],
) -> _TaskPlan:
    task = m2._task(task_name)
    exs = m2._task_examples(task_name, examples_by_source)
    raw_texts = {ex.uid: ex.text for ex in exs[task.source]}
    splits = task_splits(task, exs, seed=config.seed)
    variants, _ = template_variants(
        task, chat_format_for(loaded), kinds=("paper", *config.shifts)
    )
    paper, *shifts = variants
    cap = pair_capacity(task, splits.train)
    eff_sizes = effective_task_sizes(config.sizes, cap)
    eff_draws = tuple(
        min(config.pilot_draws, d) if config.pilot_draws is not None else d
        for d in config.draws_by_size[: len(eff_sizes)]
    )
    nested = build_nested_draws(
        task,
        paper,
        splits.train,
        sizes=eff_sizes,
        draws_by_size=eff_draws,
        seed=config.seed,
    )
    gate_draws: list[StimulusSet] = []
    if config.m2_root is not None:
        gate_draws = [
            task_set(
                task,
                paper,
                splits.train,
                n_pairs=64,
                seed=derive_seed(config.seed, "train", i),
            )
            for i in range(config.n_gate_seeds)
        ]

    select_items = task_set(
        task,
        paper,
        splits.select,
        n_pairs=eval_pairs(task, splits.select, config.n_eval_pairs),
        seed=eval_seed(task, "select", config.seed),
    )
    biased = dataclasses.replace(
        paper,
        name="misleading",
        template=misleading_template(task.template, task.noun),
    )
    report_cases: list[tuple[str, Variant, Sequence[Example]]] = [
        ("original", paper, splits.report)
    ]
    report_cases.extend(
        (decoy, biased, with_decoys(splits.report, decoy, seed=config.seed))
        for decoy in config.decoys
    )
    report_cases.extend(
        (v.name, v, splits.report) for v in shifts if v.evaluable
    )
    n_rep_pairs = eval_pairs(task, splits.report, config.n_eval_pairs)
    report_items = {
        name: task_set(
            task,
            variant,
            rows,
            n_pairs=n_rep_pairs,
            seed=eval_seed(task, "report", config.seed),
        )
        for name, variant, rows in report_cases
    }
    return _TaskPlan(
        task=task,
        sizes=eff_sizes,
        draws_by_size=eff_draws,
        gate_draws=gate_draws,
        nested_draws=nested,
        select_items=select_items,
        report_items=report_items,
        raw_texts=raw_texts,
    )


def _extract_task_cache(
    config: Config,
    loaded: LoadedModel,
    layers: tuple[int, ...],
    plan: _TaskPlan,
    scratch_dir: Path,
    *,
    gated: _TaskCache | None = None,
    stem: str | None = None,
) -> _TaskCache:
    """Extracts exact M2-batched gate/eval sets + deduplicated extra prompts.

    Args:
        config: M5 experiment configuration.
        loaded: Model to read.
        layers: Layers read.
        plan: Task plan; with no sizes, only the gate/eval rows.
        scratch_dir: Directory of the memmap.
        gated: Gate-only cache of the same plan, whose gate, select and
            report rows are copied instead of extracted again, so the fits
            read exactly the rows the M2 gate checked.
        stem: Memmap file stem; defaults to the task name.

    Returns:
        The cache.

    Raises:
        RuntimeError: If the scratch disk is too small.
        ValueError: If `gated` does not hold this plan's leading rows.
    """
    # Exact M2-batched segments are written sequentially so SDPA right-padding
    # matches M2 bit-for-bit on gate draws, select, and each report condition.
    segments: list[tuple[str, Sequence[str], Sequence[Span | None]]] = []
    gate_slices: list[slice] = []
    cursor = 0

    for i, g_set in enumerate(plan.gate_draws):
        segments.append((f"gate:{i}", g_set.texts, g_set.response_spans))
        gate_slices.append(slice(cursor, cursor + len(g_set.texts)))
        cursor += len(g_set.texts)

    segments.append(
        ("select", plan.select_items.texts, plan.select_items.response_spans)
    )
    select_slice = slice(cursor, cursor + len(plan.select_items.texts))
    cursor += len(plan.select_items.texts)

    report_slices: dict[str, slice] = {}
    for cond, r_set in plan.report_items.items():
        segments.append((f"report:{cond}", r_set.texts, r_set.response_spans))
        report_slices[cond] = slice(cursor, cursor + len(r_set.texts))
        cursor += len(r_set.texts)

    # Index already-extracted gate draws by (text, span) so base-size draws
    # reuse exact M2-batched rows when the gate ran; deduplicate extra prompts.
    seen_key: dict[tuple[str, Span | None], int] = {}
    if plan.gate_draws:
        offset = 0
        for g_set in plan.gate_draws:
            for j, (txt, sp) in enumerate(
                zip(g_set.texts, g_set.response_spans, strict=True)
            ):
                seen_key.setdefault((txt, sp), offset + j)
            offset += len(g_set.texts)

    extra_texts: list[str] = []
    extra_spans: list[Span | None] = []
    nested_indices: dict[int, list[Indices]] = {}
    for size in plan.sizes:
        draw_idx_list: list[Indices] = []
        for draw_i, d_set in enumerate(plan.nested_draws[size]):
            # When size == 64 and gate ran, point directly to the exact M2 draw.
            if size == 64 and draw_i < len(gate_slices):
                sl = gate_slices[draw_i]
                draw_idx_list.append(
                    np.arange(sl.start, sl.stop, dtype=np.int64)
                )
                continue
            idxs: list[int] = []
            for txt, sp in zip(d_set.texts, d_set.response_spans, strict=True):
                key = (txt, sp)
                pos = seen_key.get(key)
                if pos is None:
                    pos = cursor + len(extra_texts)
                    seen_key[key] = pos
                    extra_texts.append(txt)
                    extra_spans.append(sp)
                idxs.append(pos)
            draw_idx_list.append(np.asarray(idxs, dtype=np.int64))
        nested_indices[size] = draw_idx_list

    total_rows = cursor + len(extra_texts)
    shape = (len(layers), len(mr.ATOMIC_READOUTS), total_rows, loaded.d_model)
    needed_bytes = math.prod(shape) * 4
    free_bytes = shutil.disk_usage(scratch_dir).free
    if free_bytes < needed_bytes:
        raise RuntimeError(
            f"insufficient scratch disk space for {plan.task.name}: "
            f"need {needed_bytes / (1024**3):.2f} GiB, "
            f"have {free_bytes / (1024**3):.2f} GiB free"
        )
    if gated is not None and (
        gated.shape != (*shape[:2], cursor, shape[3])
        or gated.gate_slices != gate_slices
        or gated.select_slice != select_slice
        or gated.report_slices != report_slices
    ):
        raise ValueError(f"gate cache does not match the {plan.task.name} plan")
    mmap_path = scratch_dir / f"{stem or plan.task.name}.mmap"
    mmap = np.memmap(mmap_path, dtype=np.float32, mode="w+", shape=shape)
    try:
        write_pos = 0
        if gated is not None:
            source = np.memmap(
                gated.mmap_path, dtype=np.float32, mode="r", shape=gated.shape
            )
            try:
                for layer in range(shape[0]):
                    mmap[layer, :, :cursor, :] = source[layer]
            finally:
                mr.close_memmap(source)
                del source
            write_pos = cursor
            segments = []
        for _seg_name, texts, spans in segments:
            seg_path = scratch_dir / f"_seg_{plan.task.name}.mmap"
            seg = mr.extract_readouts_memmap(
                loaded,
                texts,
                spans,
                layers,
                seg_path,
                bos=config.bos,
                batch_size=config.batch_size,
            )
            try:
                mmap[:, :, write_pos : write_pos + len(texts), :] = seg
                write_pos += len(texts)
            finally:
                mr.close_memmap(seg)
                del seg
                seg_path.unlink(missing_ok=True)
        if extra_texts:
            seg_path = scratch_dir / f"_seg_{plan.task.name}_extra.mmap"
            seg = mr.extract_readouts_memmap(
                loaded,
                extra_texts,
                extra_spans,
                layers,
                seg_path,
                bos=config.bos,
                batch_size=config.batch_size,
            )
            try:
                mmap[:, :, write_pos : write_pos + len(extra_texts), :] = seg
            finally:
                mr.close_memmap(seg)
                del seg
                seg_path.unlink(missing_ok=True)
        mmap.flush()
    finally:
        mr.close_memmap(mmap)
        del mmap

    return _TaskCache(
        mmap_path=mmap_path,
        shape=shape,
        gate_slices=gate_slices,
        select_slice=select_slice,
        report_slices=report_slices,
        nested_indices=nested_indices,
    )


def _cross_device(device: str | None, reference: str | None) -> bool:
    """Whether two recorded devices are both known and differ.

    A missing or empty device name keeps the strict same-device gate.
    """
    return bool(device and reference and device != reference)


def _gate_counts(
    choices: Sequence[m2._Choice],
    m: int,
    items: StimulusSet,
    select_items: StimulusSet,
) -> GateCounts:
    """Report counts of one gate row for `gate_tolerances`.

    Adds the per-seed fields to `copy_counts`. Each seed calls a report
    item positive above the balanced threshold of its select scores, as
    `m2._seed_metrics` does, and `copy_thresholds` gives the thresholds the
    order of the select copies can reach.

    Args:
        choices: The seeds of the recomputed row.
        m: Index of the report condition.
        items: Report items of the condition.
        select_items: Select items of the gate.

    Returns:
        The counts of the row.
    """
    labels = items.labels
    positive = labels == 1
    select_prompts = list(
        zip(select_items.texts, select_items.response_spans, strict=True)
    )
    called: list[int] = []
    moves: list[int] = []
    positive_moves: list[int] = []
    for choice in choices:
        scores = choice.report[m]
        threshold = threshold_metrics(
            choice.select, choice.select_labels, scores, labels
        ).threshold
        called.append(int(np.count_nonzero(scores > threshold)))
        crossed = [
            (scores > min(threshold, other)) & (scores <= max(threshold, other))
            for other in copy_thresholds(
                choice.select, choice.select_labels, select_prompts
            )
        ]
        moves.append(max(int(np.count_nonzero(c)) for c in crossed))
        positive_moves.append(
            max(int(np.count_nonzero(c & positive)) for c in crossed)
        )
    return copy_counts(items)._replace(
        called=tuple(called),
        threshold_moves=tuple(moves),
        threshold_positive_moves=tuple(positive_moves),
    )


def _run_m2_gate(
    config: Config,
    layers: tuple[int, ...],
    plans: Sequence[_TaskPlan],
    caches: Sequence[_TaskCache],
    run_dir: RunDir,
    gate_log: dict[str, Any],
) -> Path | None:
    """Runs the M2 equality gate on `last`, `max`, and `mean`.

    On the device that made the M2 reference every float column must match
    to `GATE_ABS_TOL`; on another device each may differ by the change one
    flipped near-tie per seed can cause (`gate_tolerances`). The report of
    every call is stored in `gate_log` under the joined task names and
    written to `m2_gate.json` before a tolerance failure is raised; a
    missing, extra or duplicate row raises before any report exists.

    Args:
        config: M5 experiment configuration.
        layers: Layers read.
        plans: Task plans to gate.
        caches: Activation caches of `plans`.
        run_dir: M5 run directory that receives `m2_gate.json`.
        gate_log: Reports of the earlier gate calls of this run; updated.

    Returns:
        The M2 reference directory, or None without `config.m2_root`.

    Raises:
        ValueError: If the gate fails.
    """
    if config.m2_root is None:
        return None
    baseline_path = find_m2_run(config, Path(config.m2_root))
    baseline = RunDir.open(baseline_path)
    device = run_dir.meta.get("device")
    reference_device = baseline.meta.get("device")
    cross_device = _cross_device(device, reference_device)
    stored = cast(dict[str, Any], baseline.read_json("table"))
    if stored["columns"] != list(m2.COLUMNS):
        raise ValueError(f"unexpected M2 table columns at {baseline_path}")
    m2_cfg = config.m2_config()
    m4_cfg = m4.Config.from_dict({**m2_cfg.to_dict(), "experiment": "m4"})
    gate_rows: list[list[Any]] = []
    counts: dict[tuple[str, str, str, str], GateCounts] = {}
    for plan, cache in zip(plans, caches, strict=True):
        mmap = np.memmap(
            cache.mmap_path, dtype=np.float32, mode="r", shape=cache.shape
        )
        try:
            splits = m2._Splits(
                train_items=plan.gate_draws,
                select_items=plan.select_items,
                report_items=plan.report_items,
                train={},
                select={},
                report={},
                texts=plan.raw_texts,
                polarities=None,
            )
            for readout in GATE_READOUTS:
                r_idx = mr.ATOMIC_INDEX[readout]
                sel_data = np.array(
                    mmap[:, r_idx, cache.select_slice, :], copy=True
                )
                sel_labeled = m4._labeled(sel_data, layers, plan.select_items)
                rep_datas = [
                    np.array(
                        mmap[:, r_idx, cache.report_slices[c], :], copy=True
                    )
                    for c in plan.report_items
                ]
                best_choices: list[m2._Choice] = []
                topk_choices: list[m2._Choice] = []
                for draw_i, (g_set, sl) in enumerate(
                    zip(plan.gate_draws, cache.gate_slices, strict=True)
                ):
                    tr_data = np.array(mmap[:, r_idx, sl, :], copy=True)
                    tuned = m4._tuned_lr(
                        m4_cfg,
                        m4._labeled(tr_data, layers, g_set),
                        [sel_labeled],
                        seed=derive_seed(
                            config.seed,
                            "fit",
                            plan.task.name,
                            "logistic",
                            readout,
                            draw_i,
                        ),
                    )[0]
                    test = np.stack(
                        [tuned.reader.score(rep) for rep in rep_datas], axis=1
                    ).astype(np.float64)
                    flat = test.reshape(len(layers), -1)
                    b_choice = best_validation_layer(
                        tuned.select_accuracy,
                        layers,
                        tuned.select_scores,
                        flat,
                    )
                    k_choice = m2.read_top_k(
                        tuned.select_accuracy,
                        layers,
                        tuned.select_scores,
                        flat,
                        k=min(config.top_k, len(layers)),
                    )
                    best_choices.append(
                        m4._layer_choice(
                            b_choice, test, plan.select_items.labels
                        )
                    )
                    topk_choices.append(
                        m4._layer_choice(
                            k_choice, test, plan.select_items.labels
                        )
                    )
                for rule, ch_list in (
                    ("best", best_choices),
                    ("top_k", topk_choices),
                ):
                    entry = m2._Entry(
                        m2.Cell("logistic", readout, rule), "reader", ch_list
                    )
                    gate_rows.extend(
                        m2._metric_rows(m2_cfg, plan.task, splits, entry)
                    )
                    if not cross_device:
                        continue
                    for m, (condition, items) in enumerate(
                        plan.report_items.items()
                    ):
                        key = (plan.task.name, condition, readout, rule)
                        counts[key] = _gate_counts(
                            ch_list, m, items, plan.select_items
                        )
        finally:
            mr.close_memmap(mmap)
            del mmap
    names = [plan.task.name for plan in plans]
    report = m2_gate_report(
        gate_rows,
        stored["rows"],
        tasks=names,
        counts=counts if cross_device else None,
    )
    gate_log["+".join(names)] = {
        "device": device,
        "reference_device": reference_device,
        "cross_device": cross_device,
        **report,
    }
    run_dir.write_json("m2_gate", gate_log)
    if report["failure"] is not None:
        raise ValueError(report["failure"])
    return baseline_path


def _gather_bundle(
    mmap: np.memmap[Any, Any],
    layer_slice: slice,
    readouts: tuple[mr.AtomicReadout, ...],
    row_sel: Indices | slice,
) -> NDArray[np.float32]:
    """Loads `(chunk, n_rows, m * d)` float32 for one layer chunk and bundle."""
    parts = [
        np.array(
            mmap[layer_slice, mr.ATOMIC_INDEX[r], row_sel, :],
            dtype=np.float32,
            copy=True,
        )
        for r in readouts
    ]
    if len(parts) == 1:
        return parts[0]
    return np.concatenate(parts, axis=2)


def _pair_accuracy_matrix(
    scores: Scores, labels: Indices, pairs: Indices
) -> Scores:
    """Computes pair accuracy for each row of `(..., n_items)` scores."""
    return group_accuracy(scores, pairs, labels)


def _pick_alpha(
    grid: Scores, labels: Indices, pairs: Indices
) -> tuple[NDArray[np.int64], int]:
    """Picks one alpha per row of a `(K, A, n_select)` select score grid.

    The winner has the highest select pair accuracy; ties break by the
    higher select AUROC, then by grid order (index 0 is the strongest
    penalty).

    Args:
        grid: Select scores of shape `(K, A, n_select)`.
        labels: Binary select labels of shape `(n_select,)`.
        pairs: Select pair indices of shape `(n_pairs, 2)`.

    Returns:
        Tuple `(best, n_tied)`: the winning alpha index per row, and the
        number of rows where two or more alphas share the best pair accuracy.
    """
    n_rows, n_alphas, n_items = grid.shape
    acc = _pair_accuracy_matrix(grid, labels, pairs)
    auc = auroc(grid.reshape(n_rows * n_alphas, n_items), labels).reshape(
        n_rows, n_alphas
    )
    top = acc == acc.max(axis=1, keepdims=True)
    best = np.argmax(np.where(top, auc, -np.inf), axis=1)
    return best.astype(np.int64), int((top.sum(axis=1) > 1).sum())


class _Stage1Out(NamedTuple):
    train_scores: Scores
    oof_scores: Scores
    select_scores: Scores
    report_scores: list[Scores]
    chosen_alphas: list[float]
    repeat_spread: float | None
    n_tied_alphas: int
    nested_oof_scores: Scores


def _fit_one_scorer_grid(
    config: Config,
    scorer: str,
    n_readouts: int,
    tr_std: NDArray[np.float32],
    train_labels: Indices,
    eval_stds: Sequence[NDArray[np.float32]],
    *,
    seed: int,
) -> tuple[Scores, list[Scores]]:
    if scorer == "logistic":
        return mr.fit_batched_logistic(
            tr_std,
            train_labels,
            config.alphas,
            eval_x=eval_stds,
            device=config.fit_device,
        )
    if scorer == "mlp":
        return mr.fit_batched_mlp(
            tr_std,
            train_labels,
            config.alphas,
            eval_x=eval_stds,
            hidden=config.mlp_hidden,
            dropout=config.mlp_dropout,
            n_repeats=config.mlp_repeats,
            epochs=config.mlp_epochs,
            lr=config.mlp_lr,
            seed=seed,
            device=config.fit_device,
        )
    return mr.fit_batched_gated_mlp(
        tr_std,
        train_labels,
        config.alphas,
        n_readouts=n_readouts,
        eval_x=eval_stds,
        bottleneck=config.gated_bottleneck,
        dropout=config.mlp_dropout,
        n_repeats=config.mlp_repeats,
        epochs=config.mlp_epochs,
        lr=config.mlp_lr,
        seed=seed,
        device=config.fit_device,
    )


def _fit_one_scorer_per_layer(
    config: Config,
    scorer: str,
    n_readouts: int,
    tr_std: NDArray[np.float32],
    train_labels: Indices,
    win_alphas: NDArray[np.float64],
    eval_std: NDArray[np.float32],
    *,
    n_repeats: int,
    seed: int,
    return_repeats: bool = False,
) -> Scores:
    if scorer == "logistic":
        _, [ev] = mr.fit_batched_logistic(
            tr_std,
            train_labels,
            win_alphas,
            eval_x=[eval_std],
            per_layer=True,
            device=config.fit_device,
        )
        return ev
    if scorer == "mlp":
        _, [ev] = mr.fit_batched_mlp(
            tr_std,
            train_labels,
            win_alphas,
            eval_x=[eval_std],
            hidden=config.mlp_hidden,
            dropout=config.mlp_dropout,
            n_repeats=n_repeats,
            epochs=config.mlp_epochs,
            lr=config.mlp_lr,
            seed=seed,
            per_layer=True,
            device=config.fit_device,
            return_repeats=return_repeats,
        )
        return ev
    _, [ev] = mr.fit_batched_gated_mlp(
        tr_std,
        train_labels,
        win_alphas,
        n_readouts=n_readouts,
        eval_x=[eval_std],
        bottleneck=config.gated_bottleneck,
        dropout=config.mlp_dropout,
        n_repeats=n_repeats,
        epochs=config.mlp_epochs,
        lr=config.mlp_lr,
        seed=seed,
        per_layer=True,
        device=config.fit_device,
        return_repeats=return_repeats,
    )
    return ev


def _stage1_fit_and_oof_multi(
    config: Config,
    mmap: np.memmap[Any, Any],
    layers: tuple[int, ...],
    bundle_readouts: tuple[mr.AtomicReadout, ...],
    scorers: Sequence[str],
    train_idx: Indices,
    train_labels: Indices,
    folds: Sequence[tuple[Indices, Indices]],
    select_slice: slice,
    select_labels: Indices,
    select_pairs: Indices,
    report_slices: Sequence[slice],
    *,
    seeds: Mapping[str, int],
) -> dict[str, _Stage1Out]:
    """Fits all Stage-1 scorers + 5-fold OOF sharing chunk reads & scaling.

    Each layer chunk is gathered from the memmap and standardized once (on
    `config.fit_device`) for the full draw, once per OOF fold, and once per
    pair of folds, then reused across `logistic`, `mlp`, and `gated_mlp`.

    The pair-of-folds fits feed the nested 2nd-level CV of the stackers:
    `nested_oof_scores[k]` holds, for every row outside fold `k`, the score
    of the model fit without fold `k` and without the row's own fold, so a
    stacker evaluated on fold `k` never trains on scores of a Stage-1 model
    that saw fold `k`. Rows of fold `k` itself stay NaN there.
    """
    n_layers = len(layers)
    n_train = len(train_idx)
    n_select = select_slice.stop - select_slice.start
    n_readouts = len(bundle_readouts)
    d_model = int(mmap.shape[3])
    block_widths = (d_model,) * n_readouts

    train_fulls = {
        s: np.empty((n_train, n_layers), dtype=np.float64) for s in scorers
    }
    oof_fulls = {
        s: np.empty((n_train, n_layers), dtype=np.float64) for s in scorers
    }
    select_fulls = {
        s: np.empty((n_select, n_layers), dtype=np.float64) for s in scorers
    }
    reports_fulls = {
        s: [
            np.empty((sl.stop - sl.start, n_layers), dtype=np.float64)
            for sl in report_slices
        ]
        for s in scorers
    }
    n_folds = len(folds)
    nested_fulls = {
        s: np.full((n_folds, n_train, n_layers), np.nan, dtype=np.float64)
        for s in scorers
    }
    fold_pairs = list(itertools.combinations(range(n_folds), 2))
    chosen_alphas: dict[str, list[float]] = {s: [] for s in scorers}
    n_tied: dict[str, int] = dict.fromkeys(scorers, 0)
    spreads: dict[str, list[float]] = {s: [] for s in scorers}

    for c_start in range(0, n_layers, config.layer_chunk):
        c_end = min(c_start + config.layer_chunk, n_layers)
        l_sl = slice(c_start, c_end)
        tr_raw = _gather_bundle(mmap, l_sl, bundle_readouts, train_idx)
        sel_raw = _gather_bundle(mmap, l_sl, bundle_readouts, select_slice)
        rep_raws = [
            _gather_bundle(mmap, l_sl, bundle_readouts, r_sl)
            for r_sl in report_slices
        ]
        tr_std, evals_std = mr.standardize_blocks(
            tr_raw,
            [sel_raw, *rep_raws],
            block_widths=block_widths,
            device=config.fit_device,
        )
        sel_std = evals_std[0]
        chunk_k = c_end - c_start
        k_range = np.arange(chunk_k)
        chunk_win_alphas: dict[str, NDArray[np.float64]] = {}

        for scorer in scorers:
            seed = seeds[scorer]
            tr_grid, ev_grids = _fit_one_scorer_grid(
                config,
                scorer,
                n_readouts,
                tr_std,
                train_labels,
                evals_std,
                seed=seed + c_start * 31,
            )
            sel_grid = ev_grids[0]
            rep_grids = ev_grids[1:]
            sel_acc = _pair_accuracy_matrix(
                sel_grid, select_labels, select_pairs
            )
            best_a_idx, chunk_tied = _pick_alpha(
                sel_grid, select_labels, select_pairs
            )
            n_tied[scorer] += chunk_tied
            win_alphas = np.array(
                [config.alphas[int(i)] for i in best_a_idx], dtype=np.float64
            )
            chunk_win_alphas[scorer] = win_alphas
            chosen_alphas[scorer].extend(float(a) for a in win_alphas)

            train_fulls[scorer][:, c_start:c_end] = tr_grid[
                k_range, best_a_idx
            ].T
            select_fulls[scorer][:, c_start:c_end] = sel_grid[
                k_range, best_a_idx
            ].T
            for r_i, rg in enumerate(rep_grids):
                reports_fulls[scorer][r_i][:, c_start:c_end] = rg[
                    k_range, best_a_idx
                ].T

            if config.pilot_repeat_check and scorer in ("mlp", "gated_mlp"):
                rep_sel = _fit_one_scorer_per_layer(
                    config,
                    scorer,
                    n_readouts,
                    tr_std,
                    train_labels,
                    win_alphas,
                    sel_std,
                    n_repeats=5,
                    seed=seed + c_start * 31 + 777,
                    return_repeats=True,
                )
                best_local = int(np.argmax(sel_acc[k_range, best_a_idx]))
                seed_aucs = [
                    float(
                        auroc(rep_sel[best_local, r : r + 1], select_labels)[0]
                    )
                    for r in range(5)
                ]
                spreads[scorer].append(max(seed_aucs) - min(seed_aucs))

        # Strictly out-of-fold refit using only each layer's 1 winning alpha.
        for f_idx, (fit_rows, held_rows) in enumerate(folds):
            f_tr_std, [f_held_std] = mr.standardize_blocks(
                tr_raw[:, fit_rows, :],
                [tr_raw[:, held_rows, :]],
                block_widths=block_widths,
                device=config.fit_device,
            )
            f_y = train_labels[fit_rows]
            for scorer in scorers:
                seed = seeds[scorer]
                held_logits = _fit_one_scorer_per_layer(
                    config,
                    scorer,
                    n_readouts,
                    f_tr_std,
                    f_y,
                    chunk_win_alphas[scorer],
                    f_held_std,
                    n_repeats=config.mlp_repeats,
                    seed=seed + c_start * 31 + (f_idx + 1) * 997,
                )
                oof_fulls[scorer][held_rows, c_start:c_end] = held_logits.T

        # Nested refits without two folds (a, b): the scores of fold a rows
        # train the stacker held out on fold b, and vice versa.
        for p_idx, (a, b) in enumerate(fold_pairs):
            held_a, held_b = folds[a][1], folds[b][1]
            p_fit = np.setdiff1d(folds[a][0], held_b)
            p_eval = np.concatenate([held_a, held_b])
            p_tr_std, [p_eval_std] = mr.standardize_blocks(
                tr_raw[:, p_fit, :],
                [tr_raw[:, p_eval, :]],
                block_widths=block_widths,
                device=config.fit_device,
            )
            for scorer in scorers:
                p_logits = _fit_one_scorer_per_layer(
                    config,
                    scorer,
                    n_readouts,
                    p_tr_std,
                    train_labels[p_fit],
                    chunk_win_alphas[scorer],
                    p_eval_std,
                    n_repeats=config.mlp_repeats,
                    seed=seeds[scorer]
                    + c_start * 31
                    + (n_folds + 1 + p_idx) * 997,
                )
                nested = nested_fulls[scorer]
                n_a = len(held_a)
                nested[b, held_a, c_start:c_end] = p_logits[:, :n_a].T
                nested[a, held_b, c_start:c_end] = p_logits[:, n_a:].T

    return {
        s: _Stage1Out(
            train_scores=train_fulls[s],
            oof_scores=oof_fulls[s],
            select_scores=select_fulls[s],
            report_scores=reports_fulls[s],
            chosen_alphas=chosen_alphas[s],
            repeat_spread=float(max(spreads[s])) if spreads[s] else None,
            n_tied_alphas=n_tied[s],
            nested_oof_scores=nested_fulls[s],
        )
        for s in scorers
    }


class _DrawRuleResult(NamedTuple):
    """Scores and generalization diagnostics of one draw & layer rule."""

    train_auroc: float
    oof_auroc: float
    select_scores: Scores
    select_pair_acc: float
    report_scores: list[Scores]
    chosen_alpha: float | None
    alpha_tied: bool = False


def _stage2_rules(
    config: Config,
    layers: tuple[int, ...],
    train_scores: Scores,
    oof_scores: Scores,
    select_scores: Scores,
    report_scores: Sequence[Scores],
    train_labels: Indices,
    folds: Sequence[tuple[Indices, Indices]],
    select_labels: Indices,
    select_pairs: Indices,
    *,
    nested_oof_scores: Scores,
    seed: int,
) -> dict[str, _DrawRuleResult]:
    """Evaluates `best`, `top_k`, `stack_lr`, and `stack_mlp` on one draw.

    The stackers' `oof_auroc` comes from a nested 2nd-level CV: on each
    fold `k`, a stacker trains on `nested_oof_scores[k]` (scores of Stage-1
    models that never saw fold `k`), standardized with its own statistics,
    and scores the fold `k` OOF scores.
    """
    sel_acc = _pair_accuracy_matrix(
        select_scores.T, select_labels, select_pairs
    )
    results: dict[str, _DrawRuleResult] = {}

    # 1. best single layer (ties -> shallowest).
    best_idx = int(np.argmax(sel_acc))
    b_tr = train_scores[:, best_idx : best_idx + 1].T
    b_oof = oof_scores[:, best_idx : best_idx + 1].T
    results["best"] = _DrawRuleResult(
        train_auroc=float(auroc(b_tr, train_labels)[0]),
        oof_auroc=float(auroc(b_oof, train_labels)[0]),
        select_scores=select_scores[:, best_idx].copy(),
        select_pair_acc=float(sel_acc[best_idx]),
        report_scores=[rep[:, best_idx].copy() for rep in report_scores],
        chosen_alpha=None,
    )

    # 2. top_k unweighted mean of standardized scores (standardized by select
    # mean/std, matching M2 top_k_layers; train_auroc and oof_auroc therefore
    # use select scaling and are descriptive only, never used for tuning).
    k = min(config.top_k, len(layers))
    top_idx = np.argsort(-sel_acc, kind="stable")[:k]
    sel_mu = select_scores[:, top_idx].mean(axis=0)
    sel_sd = select_scores[:, top_idx].std(axis=0)
    sel_scale = np.where(sel_sd > 1e-8, sel_sd, 1.0)
    tk_tr = ((train_scores[:, top_idx] - sel_mu) / sel_scale).mean(axis=1)
    tk_oof = ((oof_scores[:, top_idx] - sel_mu) / sel_scale).mean(axis=1)
    tk_sel = ((select_scores[:, top_idx] - sel_mu) / sel_scale).mean(axis=1)
    tk_reps = [
        ((rep[:, top_idx] - sel_mu) / sel_scale).mean(axis=1)
        for rep in report_scores
    ]
    results["top_k"] = _DrawRuleResult(
        train_auroc=float(auroc(tk_tr[None], train_labels)[0]),
        oof_auroc=float(auroc(tk_oof[None], train_labels)[0]),
        select_scores=tk_sel,
        select_pair_acc=float(
            group_accuracy(tk_sel[None], select_pairs, select_labels)[0]
        ),
        report_scores=tk_reps,
        chosen_alpha=None,
    )

    # Standardize OOF scores strictly from OOF statistics for Stage-2 stackers.
    oof_s, sel_s, reps_s = mr.standardize_oof(
        oof_scores, select_scores, report_scores
    )

    # 3. stack_lr (batched Newton-CG on CPU, negligible time on K=28 features).
    lr_tr, lr_evals = mr.fit_batched_logistic(
        oof_s[None].astype(np.float32),
        train_labels,
        config.alphas,
        eval_x=[sel_s[None].astype(np.float32)]
        + [r[None].astype(np.float32) for r in reps_s],
        device="cpu",
    )
    lr_sel_grid = lr_evals[0][0]  # (A, n_select)
    lr_acc = _pair_accuracy_matrix(lr_sel_grid, select_labels, select_pairs)
    lr_pick, lr_tied = _pick_alpha(
        lr_sel_grid[None], select_labels, select_pairs
    )
    lr_best = int(lr_pick[0])
    lr_alpha = float(config.alphas[lr_best])
    # Nested 2nd-level CV: fold-k stackers train on scores of Stage-1 models
    # fit without fold k, standardized with training-fold statistics only.
    stack_folds = [
        mr.standardize_oof(
            nested_oof_scores[k][fit_rows], oof_scores[held_rows], []
        )[:2]
        for k, (fit_rows, held_rows) in enumerate(folds)
    ]
    lr_oof2 = np.empty(len(train_labels), dtype=np.float64)
    for (fit_rows, held_rows), (f_tr, f_held) in zip(
        folds, stack_folds, strict=True
    ):
        _, [h_out] = mr.fit_batched_logistic(
            f_tr[None].astype(np.float32),
            train_labels[fit_rows],
            (lr_alpha,),
            eval_x=[f_held[None].astype(np.float32)],
            device="cpu",
        )
        lr_oof2[held_rows] = h_out[0, 0]
    lr_tr_row = lr_tr[0, lr_best : lr_best + 1]
    results["stack_lr"] = _DrawRuleResult(
        train_auroc=float(auroc(lr_tr_row, train_labels)[0]),
        oof_auroc=float(auroc(lr_oof2[None], train_labels)[0]),
        select_scores=lr_sel_grid[lr_best].copy(),
        select_pair_acc=float(lr_acc[lr_best]),
        report_scores=[ev[0, lr_best].copy() for ev in lr_evals[1:]],
        chosen_alpha=lr_alpha,
        alpha_tied=lr_tied > 0,
    )

    # 4. stack_mlp (all alphas x repeats batched in one tensor).
    mlp_tr, mlp_evals = mr.fit_batched_stack_mlp(
        oof_s,
        train_labels,
        config.stack_mlp_alphas,
        eval_x=[sel_s, *reps_s],
        hidden=config.stack_mlp_hidden,
        dropout=config.stack_mlp_dropout,
        n_repeats=config.stack_mlp_repeats,
        epochs=config.stack_mlp_epochs,
        lr=config.stack_mlp_lr,
        seed=seed + 5003,
        device=config.fit_device,
    )
    mlp_sel_grid = mlp_evals[0]  # (A, n_select)
    mlp_acc = _pair_accuracy_matrix(mlp_sel_grid, select_labels, select_pairs)
    mlp_pick, mlp_tied = _pick_alpha(
        mlp_sel_grid[None], select_labels, select_pairs
    )
    mlp_best = int(mlp_pick[0])
    mlp_alpha = float(config.stack_mlp_alphas[mlp_best])
    # Nested 2nd-level CV for stack_mlp oof_auroc (same folds as stack_lr).
    mlp_oof2 = np.empty(len(train_labels), dtype=np.float64)
    for f_i, ((fit_rows, held_rows), (f_tr, f_held)) in enumerate(
        zip(folds, stack_folds, strict=True)
    ):
        _, [h_out] = mr.fit_batched_stack_mlp(
            f_tr,
            train_labels[fit_rows],
            (mlp_alpha,),
            eval_x=[f_held],
            hidden=config.stack_mlp_hidden,
            dropout=config.stack_mlp_dropout,
            n_repeats=config.stack_mlp_repeats,
            epochs=config.stack_mlp_epochs,
            lr=config.stack_mlp_lr,
            seed=seed + 5003 + (f_i + 1) * 101,
            device=config.fit_device,
        )
        mlp_oof2[held_rows] = h_out[0]
    mlp_tr_row = mlp_tr[mlp_best : mlp_best + 1]
    results["stack_mlp"] = _DrawRuleResult(
        train_auroc=float(auroc(mlp_tr_row, train_labels)[0]),
        oof_auroc=float(auroc(mlp_oof2[None], train_labels)[0]),
        select_scores=mlp_sel_grid[mlp_best].copy(),
        select_pair_acc=float(mlp_acc[mlp_best]),
        report_scores=[ev[mlp_best].copy() for ev in mlp_evals[1:]],
        chosen_alpha=mlp_alpha,
        alpha_tied=mlp_tied > 0,
    )
    return results


def _standardize_draw_ensemble(
    draws: Sequence[_DrawRuleResult], cond_idx: int
) -> Scores:
    """Averages select-standardized report scores across draws (matching M2)."""
    parts: list[Scores] = []
    for d in draws:
        sel = d.select_scores
        sd = float(sel.std())
        scale = sd if sd > 1e-8 else 1.0
        parts.append((d.report_scores[cond_idx] - float(sel.mean())) / scale)
    return np.mean(parts, axis=0)


def _pair_credits(scores: Scores, labels: Indices, pairs: Indices) -> Scores:
    """Returns per-pair accuracy credit in {0.0, 0.5, 1.0}."""
    s0 = scores[pairs[:, 0]]
    s1 = scores[pairs[:, 1]]
    l0 = labels[pairs[:, 0]]
    pos_score = np.where(l0 == 1, s0, s1)
    neg_score = np.where(l0 == 1, s1, s0)
    return np.where(
        pos_score > neg_score,
        1.0,
        np.where(pos_score == neg_score, 0.5, 0.0),
    )


class _BootstrapCache:
    """Exact vectorized cluster bootstrap for AUROC and pair accuracy."""

    def __init__(
        self,
        labels: Indices,
        pairs: Indices,
        row_clusters: Indices,
        pair_clusters: Indices,
        *,
        n_boot: int,
        seed: int,
    ) -> None:
        self.labels = np.asarray(labels, dtype=np.int64)
        self.pairs = np.asarray(pairs, dtype=np.int64)
        self.pos_idx = np.flatnonzero(self.labels == 1)
        self.neg_idx = np.flatnonzero(self.labels == 0)
        self.n_boot = n_boot

        # Build exact cluster-resample weight matrices for rows and pairs.
        self.w_pos, self.w_neg, self.valid_auc = self._row_weights(
            row_clusters, n_boot, seed
        )
        self.w_pairs, self.pair_denom = self._pair_weights(
            pair_clusters, n_boot, seed
        )
        self._auc_cache: dict[int, tuple[float, Scores]] = {}
        self._pair_cache: dict[int, tuple[float, Scores]] = {}

    def _row_weights(
        self, clusters: Indices, n_boot: int, seed: int
    ) -> tuple[Scores, Scores, NDArray[np.bool_]]:
        uniq, inv = np.unique(clusters, return_inverse=True)
        n_c = len(uniq)
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, n_c, size=(n_boot, n_c))
        counts = np.zeros((n_boot, n_c), dtype=np.float64)
        b_idx = np.repeat(np.arange(n_boot), n_c)
        np.add.at(counts, (b_idx, draws.ravel()), 1.0)
        row_w = counts[:, inv]
        w_pos = row_w[:, self.pos_idx]
        w_neg = row_w[:, self.neg_idx]
        valid = (w_pos.sum(axis=1) > 0) & (w_neg.sum(axis=1) > 0)
        return w_pos[valid], w_neg[valid], valid

    def _pair_weights(
        self, clusters: Indices, n_boot: int, seed: int
    ) -> tuple[Scores, Scores]:
        uniq, inv = np.unique(clusters, return_inverse=True)
        n_c = len(uniq)
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, n_c, size=(n_boot, n_c))
        counts = np.zeros((n_boot, n_c), dtype=np.float64)
        b_idx = np.repeat(np.arange(n_boot), n_c)
        np.add.at(counts, (b_idx, draws.ravel()), 1.0)
        pw = counts[:, inv]
        return pw, pw.sum(axis=1)

    def auc_boot(self, key: int, scores: Scores) -> tuple[float, Scores]:
        """Returns `(point_auroc, boot_aurocs)` cached by object id/key."""
        cached = self._auc_cache.get(key)
        if cached is not None:
            return cached
        s_pos = scores[self.pos_idx][:, None]
        s_neg = scores[self.neg_idx][None, :]
        comp = np.where(s_pos > s_neg, 1.0, np.where(s_pos == s_neg, 0.5, 0.0))
        point = float(comp.mean())
        num = ((self.w_pos @ comp) * self.w_neg).sum(axis=1)
        den = self.w_pos.sum(axis=1) * self.w_neg.sum(axis=1)
        boot = num / den
        self._auc_cache[key] = (point, boot)
        return point, boot

    def pair_boot(self, key: int, scores: Scores) -> tuple[float, Scores]:
        """Returns `(point_pair_acc, boot_pair_accs)` cached by key."""
        cached = self._pair_cache.get(key)
        if cached is not None:
            return cached
        credits = _pair_credits(scores, self.labels, self.pairs)
        point = float(credits.mean())
        boot = (self.w_pairs @ credits) / self.pair_denom
        self._pair_cache[key] = (point, boot)
        return point, boot


def _safe_boot_quantile(boot_a: Scores, boot_b: Scores) -> tuple[float, float]:
    """Returns 95% percentile bootstrap CI, or NaNs if no valid resamples."""
    if boot_a.size == 0 or boot_b.size == 0:
        return float("nan"), float("nan")
    lo, hi = np.quantile(boot_a - boot_b, [0.025, 0.975])
    return float(lo), float(hi)


def _holm_class(
    ens_diff: float, draw_mean: float, holm_p: float | None
) -> str | None:
    if holm_p is None:
        return None
    if holm_p > 0.05:
        return "ns"
    if ens_diff > 0 and draw_mean > 0:
        return "win"
    if ens_diff < 0 and draw_mean < 0:
        return "loss"
    return "mixed"


def _build_condition_comparisons(
    config: Config,
    plan: _TaskPlan,
    store: Mapping[tuple[int, str, str, str], list[_DrawRuleResult]],
    cond_idx: int,
    cond: str,
) -> list[list[Any]]:
    """Builds F1-F4 comparison rows for one report condition."""
    task_name = plan.task.name
    is_utility = task_name == "utility"
    r_set = plan.report_items[cond]
    row_cl, pair_cl = m4._report_clusters(plan.task, r_set, plan.raw_texts)
    boot = _BootstrapCache(
        r_set.labels,
        r_set.groups,
        row_cl,
        pair_cl,
        n_boot=config.n_boot,
        seed=derive_seed(config.seed, "m5_boot", task_name, cond),
    )
    ens_cache: dict[tuple[int, str, str, str, int], tuple[int, Scores]] = {}
    next_key = 0

    def get_ens(
        size: int, bundle: str, scorer: str, rule: str, n_use: int
    ) -> tuple[int, Scores]:
        nonlocal next_key
        ck = (size, bundle, scorer, rule, n_use)
        hit = ens_cache.get(ck)
        if hit is not None:
            return hit
        draws = store[(size, bundle, scorer, rule)][:n_use]
        sc = _standardize_draw_ensemble(draws, cond_idx)
        obj_id = next_key
        next_key += 1
        ens_cache[ck] = (obj_id, sc)
        return obj_id, sc

    def get_best_single_draws(
        size: int, scorer: str, rule: str, n_use: int
    ) -> list[_DrawRuleResult]:
        avail = [
            b
            for b in SINGLE_ANCHOR_READOUTS
            if (size, b, scorer, rule) in store
        ]
        chosen: list[_DrawRuleResult] = []
        for d_i in range(n_use):
            best_b = avail[0]
            best_acc = store[(size, best_b, scorer, rule)][d_i].select_pair_acc
            for cand in avail[1:]:
                cand_acc = store[(size, cand, scorer, rule)][
                    d_i
                ].select_pair_acc
                if cand_acc > best_acc:
                    best_b = cand
                    best_acc = cand_acc
            chosen.append(store[(size, best_b, scorer, rule)][d_i])
        return chosen

    family_buckets: dict[
        tuple[str, str],
        list[
            tuple[
                int,
                int,
                str,
                str,
                str,
                str,
                str,
                str,
                list[_DrawRuleResult],
                list[_DrawRuleResult],
                int,
                Scores,
                int,
                Scores,
            ]
        ],
    ] = {}

    def add_pair(
        family: str,
        fkey: str,
        size_a: int,
        size_b: int,
        bundle_a: str,
        bundle_b: str,
        scorer_a: str,
        scorer_b: str,
        rule_a: str,
        rule_b: str,
        draws_a: list[_DrawRuleResult],
        draws_b: list[_DrawRuleResult],
        id_a: int,
        ens_a: Scores,
        id_b: int,
        ens_b: Scores,
    ) -> None:
        family_buckets.setdefault((family, fkey), []).append(
            (
                size_a,
                size_b,
                bundle_a,
                bundle_b,
                scorer_a,
                scorer_b,
                rule_a,
                rule_b,
                draws_a,
                draws_b,
                id_a,
                ens_a,
                id_b,
                ens_b,
            )
        )

    # F1 (Nonlinearity): mlp and gated_mlp vs logistic at identical cell.
    for size in plan.sizes:
        n_d = len(plan.nested_draws[size])
        for rule in LAYER_RULES:
            fkey = f"{task_name}|{cond}|{size}|{rule}"
            for bundle in config.bundles:
                if (size, bundle, "logistic", rule) not in store:
                    continue
                b_draws = store[(size, bundle, "logistic", rule)][:n_d]
                id_b, ens_b = get_ens(size, bundle, "logistic", rule, n_d)
                for nl in ("mlp", "gated_mlp"):
                    if (size, bundle, nl, rule) not in store:
                        continue
                    a_draws = store[(size, bundle, nl, rule)][:n_d]
                    id_a, ens_a = get_ens(size, bundle, nl, rule, n_d)
                    add_pair(
                        "F1",
                        fkey,
                        size,
                        size,
                        bundle,
                        bundle,
                        nl,
                        "logistic",
                        rule,
                        rule,
                        a_draws,
                        b_draws,
                        id_a,
                        ens_a,
                        id_b,
                        ens_b,
                    )

    # F2 (Multi-readout): multi bundles vs last, base3, best_single_select.
    # gated_mlp has no single-readout fits, so it only meets the base3 anchor.
    multi_present = [
        b for b in config.bundles if len(mr.READOUT_BUNDLES[b]) >= 2
    ]
    for size in plan.sizes:
        n_d = len(plan.nested_draws[size])
        for scorer in ("logistic", "mlp", "gated_mlp"):
            for rule in LAYER_RULES:
                if (size, "last", scorer, rule) in store:
                    fkey = f"{task_name}|{cond}|{size}|{scorer}|{rule}|last"
                    b_draws = store[(size, "last", scorer, rule)][:n_d]
                    id_b, ens_b = get_ens(size, "last", scorer, rule, n_d)
                    for mb in multi_present:
                        if (size, mb, scorer, rule) not in store:
                            continue
                        a_draws = store[(size, mb, scorer, rule)][:n_d]
                        id_a, ens_a = get_ens(size, mb, scorer, rule, n_d)
                        add_pair(
                            "F2",
                            fkey,
                            size,
                            size,
                            mb,
                            "last",
                            scorer,
                            scorer,
                            rule,
                            rule,
                            a_draws,
                            b_draws,
                            id_a,
                            ens_a,
                            id_b,
                            ens_b,
                        )
                if (size, "base3", scorer, rule) in store:
                    fkey = f"{task_name}|{cond}|{size}|{scorer}|{rule}|base3"
                    b_draws = store[(size, "base3", scorer, rule)][:n_d]
                    id_b, ens_b = get_ens(size, "base3", scorer, rule, n_d)
                    for mb in multi_present:
                        if (
                            mb == "base3"
                            or (size, mb, scorer, rule) not in store
                        ):
                            continue
                        a_draws = store[(size, mb, scorer, rule)][:n_d]
                        id_a, ens_a = get_ens(size, mb, scorer, rule, n_d)
                        add_pair(
                            "F2",
                            fkey,
                            size,
                            size,
                            mb,
                            "base3",
                            scorer,
                            scorer,
                            rule,
                            rule,
                            a_draws,
                            b_draws,
                            id_a,
                            ens_a,
                            id_b,
                            ens_b,
                        )
                if any(
                    (size, sb, scorer, rule) in store
                    for sb in SINGLE_ANCHOR_READOUTS
                ):
                    fkey = (
                        f"{task_name}|{cond}|{size}|{scorer}|{rule}"
                        "|best_single_select"
                    )
                    bs_draws = get_best_single_draws(size, scorer, rule, n_d)
                    bs_ens = _standardize_draw_ensemble(bs_draws, cond_idx)
                    bs_id = next_key
                    next_key += 1
                    for mb in multi_present:
                        if (size, mb, scorer, rule) not in store:
                            continue
                        a_draws = store[(size, mb, scorer, rule)][:n_d]
                        id_a, ens_a = get_ens(size, mb, scorer, rule, n_d)
                        add_pair(
                            "F2",
                            fkey,
                            size,
                            size,
                            mb,
                            "best_single_select",
                            scorer,
                            scorer,
                            rule,
                            rule,
                            a_draws,
                            bs_draws,
                            id_a,
                            ens_a,
                            bs_id,
                            bs_ens,
                        )

    # F3 (Layer ensemble): stackers vs best/top_k, and stack_mlp vs stack_lr.
    f3_pairs = (
        ("stack_lr", "best"),
        ("stack_lr", "top_k"),
        ("stack_mlp", "best"),
        ("stack_mlp", "top_k"),
        ("stack_mlp", "stack_lr"),
    )
    for size in plan.sizes:
        n_d = len(plan.nested_draws[size])
        for bundle in config.bundles:
            scorers_here = (
                ("logistic", "mlp", "gated_mlp")
                if len(mr.READOUT_BUNDLES[bundle]) >= 2
                else ("logistic", "mlp")
            )
            for scorer in scorers_here:
                fkey = f"{task_name}|{cond}|{size}|{bundle}|{scorer}"
                for ra, rb in f3_pairs:
                    if (size, bundle, scorer, ra) not in store or (
                        size,
                        bundle,
                        scorer,
                        rb,
                    ) not in store:
                        continue
                    a_draws = store[(size, bundle, scorer, ra)][:n_d]
                    b_draws = store[(size, bundle, scorer, rb)][:n_d]
                    id_a, ens_a = get_ens(size, bundle, scorer, ra, n_d)
                    id_b, ens_b = get_ens(size, bundle, scorer, rb, n_d)
                    add_pair(
                        "F3",
                        fkey,
                        size,
                        size,
                        bundle,
                        bundle,
                        scorer,
                        scorer,
                        ra,
                        rb,
                        a_draws,
                        b_draws,
                        id_a,
                        ens_a,
                        id_b,
                        ens_b,
                    )

    # F4 (Sample size): larger sizes vs base size on matched shared draws.
    if len(plan.sizes) >= 2:
        base_size = plan.sizes[0]
        for bundle in config.bundles:
            scorers_here = (
                ("logistic", "mlp", "gated_mlp")
                if len(mr.READOUT_BUNDLES[bundle]) >= 2
                else ("logistic", "mlp")
            )
            for scorer in scorers_here:
                for rule in LAYER_RULES:
                    if (base_size, bundle, scorer, rule) not in store:
                        continue
                    fkey = f"{task_name}|{cond}|{bundle}|{scorer}|{rule}"
                    for big_size in plan.sizes[1:]:
                        if (big_size, bundle, scorer, rule) not in store:
                            continue
                        n_shared = min(
                            len(store[(big_size, bundle, scorer, rule)]),
                            len(store[(base_size, bundle, scorer, rule)]),
                        )
                        a_draws = store[(big_size, bundle, scorer, rule)][
                            :n_shared
                        ]
                        b_draws = store[(base_size, bundle, scorer, rule)][
                            :n_shared
                        ]
                        id_a, ens_a = get_ens(
                            big_size, bundle, scorer, rule, n_shared
                        )
                        id_b, ens_b = get_ens(
                            base_size, bundle, scorer, rule, n_shared
                        )
                        add_pair(
                            "F4",
                            fkey,
                            big_size,
                            base_size,
                            bundle,
                            bundle,
                            scorer,
                            scorer,
                            rule,
                            rule,
                            a_draws,
                            b_draws,
                            id_a,
                            ens_a,
                            id_b,
                            ens_b,
                        )

    rows: list[list[Any]] = []
    for (family, fkey), items in family_buckets.items():
        f_size = len(items)
        dl_ps: list[float] = []
        mc_ps: list[float] = []
        pending: list[dict[str, Any]] = []
        for (
            size_a,
            size_b,
            bundle_a,
            bundle_b,
            scorer_a,
            scorer_b,
            rule_a,
            rule_b,
            draws_a,
            draws_b,
            id_a,
            ens_a,
            id_b,
            ens_b,
        ) in items:
            n_shared = len(draws_a)
            d_aucs = [
                float(
                    auroc(a.report_scores[cond_idx][None], r_set.labels)[0]
                    - auroc(b.report_scores[cond_idx][None], r_set.labels)[0]
                )
                for a, b in zip(draws_a, draws_b, strict=True)
            ]
            d_pairs = [
                float(
                    group_accuracy(
                        a.report_scores[cond_idx][None],
                        r_set.groups,
                        r_set.labels,
                    )[0]
                    - group_accuracy(
                        b.report_scores[cond_idx][None],
                        r_set.groups,
                        r_set.labels,
                    )[0]
                )
                for a, b in zip(draws_a, draws_b, strict=True)
            ]
            pt_a, bt_a = boot.auc_boot(id_a, ens_a)
            pt_b, bt_b = boot.auc_boot(id_b, ens_b)
            auc_lo, auc_hi = _safe_boot_quantile(bt_a, bt_b)

            pr_a, bpr_a = boot.pair_boot(id_a, ens_a)
            pr_b, bpr_b = boot.pair_boot(id_b, ens_b)
            pr_lo, pr_hi = _safe_boot_quantile(bpr_a, bpr_b)

            if is_utility:
                dl_p: float | None = None
                mc_p: float | None = None
            else:
                # Matches M2: DeLong treats rows as independent; cluster
                # bootstrap CI (auroc_lo/auroc_hi) is cluster-correct.
                dl_p = delong_test(ens_a, ens_b, r_set.labels).p_value
                cred_a = _pair_credits(ens_a, r_set.labels, r_set.groups) == 1.0
                cred_b = _pair_credits(ens_b, r_set.labels, r_set.groups) == 1.0
                mc_p = mcnemar_test(cred_a, cred_b).p_value
                dl_ps.append(dl_p)
                mc_ps.append(mc_p)

            pending.append(
                {
                    "size_a": size_a,
                    "size_b": size_b,
                    "bundle_a": bundle_a,
                    "bundle_b": bundle_b,
                    "scorer_a": scorer_a,
                    "scorer_b": scorer_b,
                    "rule_a": rule_a,
                    "rule_b": rule_b,
                    "n_draws": n_shared,
                    "draw_auroc_mean": float(np.mean(d_aucs)),
                    "draw_auroc_min": float(np.min(d_aucs)),
                    "draw_auroc_max": float(np.max(d_aucs)),
                    "draw_pair_mean": float(np.mean(d_pairs)),
                    "draws_won": int(sum(d > 0.0 for d in d_aucs)),
                    "ens_auroc_diff": float(pt_a - pt_b),
                    "auroc_lo": float(auc_lo),
                    "auroc_hi": float(auc_hi),
                    "ens_pair_diff": float(pr_a - pr_b),
                    "pair_lo": float(pr_lo),
                    "pair_hi": float(pr_hi),
                    "delong_p": dl_p,
                    "mcnemar_p": mc_p,
                }
            )

        dl_adj = (
            holm_correction(np.asarray(dl_ps, dtype=np.float64)).adjusted
            if not is_utility and dl_ps
            else None
        )
        mc_adj = (
            holm_correction(np.asarray(mc_ps, dtype=np.float64)).adjusted
            if not is_utility and mc_ps
            else None
        )
        for i, rec in enumerate(pending):
            dh = None if dl_adj is None else float(dl_adj[i])
            mh = None if mc_adj is None else float(mc_adj[i])
            rows.append(
                [
                    family,
                    fkey,
                    f_size,
                    task_name,
                    cond,
                    rec["size_a"],
                    rec["size_b"],
                    rec["bundle_a"],
                    rec["bundle_b"],
                    rec["scorer_a"],
                    rec["scorer_b"],
                    rec["rule_a"],
                    rec["rule_b"],
                    rec["n_draws"],
                    rec["draw_auroc_mean"],
                    rec["draw_auroc_min"],
                    rec["draw_auroc_max"],
                    rec["draw_pair_mean"],
                    rec["draws_won"],
                    rec["ens_auroc_diff"],
                    rec["auroc_lo"],
                    rec["auroc_hi"],
                    rec["ens_pair_diff"],
                    rec["pair_lo"],
                    rec["pair_hi"],
                    rec["delong_p"],
                    dh,
                    _holm_class(
                        rec["ens_auroc_diff"], rec["draw_auroc_mean"], dh
                    ),
                    rec["mcnemar_p"],
                    mh,
                ]
            )
    return rows


def _build_comparisons(
    config: Config,
    plan: _TaskPlan,
    store: Mapping[tuple[int, str, str, str], list[_DrawRuleResult]],
) -> list[list[Any]]:
    """Builds comparison families F1-F4 with Holm grouping and matched draws."""
    rows: list[list[Any]] = []
    for cond_idx, cond in enumerate(plan.report_items):
        rows.extend(
            _build_condition_comparisons(config, plan, store, cond_idx, cond)
        )
    return rows


def _summarize_entry_rows(
    plan: _TaskPlan,
    size: int,
    bundle: str,
    scorer: str,
    rule: str,
    series: str,
    draws: Sequence[_DrawRuleResult],
) -> list[list[Any]]:
    """Aggregates draw results into compact `TABLE_COLUMNS` rows."""
    out: list[list[Any]] = []
    train_auc = float(np.mean([d.train_auroc for d in draws]))
    oof_auc = float(np.mean([d.oof_auroc for d in draws]))
    sel_labels = plan.select_items.labels
    sel_auc = float(
        np.mean(
            [float(auroc(d.select_scores[None], sel_labels)[0]) for d in draws]
        )
    )
    for cond_idx, (cond, r_set) in enumerate(plan.report_items.items()):
        rep_aucs = [
            float(auroc(d.report_scores[cond_idx][None], r_set.labels)[0])
            for d in draws
        ]
        rep_pairs = [
            float(
                group_accuracy(
                    d.report_scores[cond_idx][None],
                    r_set.groups,
                    r_set.labels,
                )[0]
            )
            for d in draws
        ]
        mean_rep = float(np.mean(rep_aucs))
        ens_sc = _standardize_draw_ensemble(draws, cond_idx)
        ens_auc = float(auroc(ens_sc[None], r_set.labels)[0])
        ens_pair = float(
            group_accuracy(ens_sc[None], r_set.groups, r_set.labels)[0]
        )
        out.append(
            [
                plan.task.name,
                cond,
                size,
                bundle,
                scorer,
                rule,
                series,
                len(draws),
                train_auc,
                oof_auc,
                sel_auc,
                mean_rep,
                float(np.min(rep_aucs)),
                float(np.max(rep_aucs)),
                float(np.mean(rep_pairs)),
                train_auc - mean_rep,
                oof_auc - mean_rep,
                ens_auc,
                ens_pair,
            ]
        )
    return out


def _validate_config(config: Config) -> None:
    if not config.tasks:
        raise ValueError("tasks must be non-empty")
    if len(config.sizes) != len(config.draws_by_size) or not config.sizes:
        raise ValueError("sizes and draws_by_size must be non-empty same len")
    if any(s < 1 for s in config.sizes) or any(
        a >= b for a, b in itertools.pairwise(config.sizes)
    ):
        raise ValueError("sizes must be strictly increasing positive ints")
    if any(d < 1 for d in config.draws_by_size) or list(
        config.draws_by_size
    ) != sorted(config.draws_by_size, reverse=True):
        raise ValueError(
            "draws_by_size must be positive and non-increasing across sizes"
        )
    for name, grid in (
        ("alphas", config.alphas),
        ("stack_mlp_alphas", config.stack_mlp_alphas),
    ):
        if not grid or any(a <= 0 for a in grid):
            raise ValueError(f"{name} must be non-empty positive floats")
        if any(a <= b for a, b in itertools.pairwise(grid)):
            raise ValueError(
                f"{name} must be strictly descending (strongest penalty first)"
            )
    if any(b not in mr.READOUT_BUNDLES for b in config.bundles):
        raise ValueError("unknown bundle in config.bundles")
    if any(b not in config.bundles for b in config.shuffled_bundles):
        raise ValueError("shuffled_bundles must be a subset of bundles")
    if config.layer_chunk < 1 or config.n_folds < 3 or config.top_k < 1:
        raise ValueError("layer_chunk >= 1, n_folds >= 3, top_k >= 1 required")
    if config.pilot_draws is not None and config.pilot_draws < 1:
        raise ValueError("pilot_draws must be >= 1")


def _check_vram_budget(
    *,
    layer_chunk: int,
    max_train_rows: int,
    max_readouts: int,
    width: int,
    total_vram_bytes: int,
) -> None:
    """Rejects layer_chunk settings whose worst-case feature copy risks OOM."""
    # Logistic Newton-CG holds x_t and contiguous x_tr simultaneously (2x f32).
    est_bytes = layer_chunk * max_train_rows * max_readouts * width * 4 * 2
    budget_bytes = int(total_vram_bytes * 0.75)
    if est_bytes > budget_bytes:
        raise ValueError(
            f"layer_chunk={layer_chunk} needs ~{est_bytes / (1024**3):.2f} GiB "
            f"for train tensors, exceeding 75% of "
            f"{total_vram_bytes / (1024**3):.2f} GiB VRAM; lower layer_chunk"
        )


PEAK_PHASES: tuple[str, ...] = ("extract", "gate", "fit")


def _max_rss_bytes() -> int | None:
    """Returns the process max resident set size in bytes, if known.

    Returns:
        The peak RSS since process start, or `None` on Windows, where the
        standard library has no `resource` module.
    """
    if sys.platform == "win32":
        return None
    # Imported here because `resource` exists on POSIX only.
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports kibibytes, macOS reports bytes.
    return int(peak) if sys.platform == "darwin" else int(peak) * 1024


class _PhasePeaks:
    """Tracks peak GPU memory and host max RSS per run phase.

    GPU peak statistics reset at each phase start, so each phase records its
    own peak; a phase that runs several times keeps its largest peak. Host
    max RSS is the process peak since start, read at each phase end.
    """

    def __init__(self) -> None:
        self._peaks: dict[str, dict[str, int | None]] = {
            phase: {"gpu_max_allocated_bytes": None, "host_max_rss_bytes": None}
            for phase in PEAK_PHASES
        }

    def start(self, device: torch.device | None = None) -> None:
        """Resets the CUDA peak memory statistics at a phase start.

        Args:
            device: The device the phase runs on, or None before the model
                has loaded. A non-CUDA device resets nothing, and nothing is
                reset before CUDA is initialized, so a CPU run never creates
                a CUDA context.
        """
        if device is not None and device.type != "cuda":
            return
        if not torch.cuda.is_available():
            return
        if torch.cuda.is_initialized():  # type: ignore[no-untyped-call]
            torch.cuda.reset_peak_memory_stats(device)

    def stop(self, phase: str, device: torch.device) -> None:
        """Records the peaks of one phase run.

        Args:
            phase: One of `PEAK_PHASES`.
            device: The device the phase ran on; a non-CUDA device records
                no GPU peak.
        """
        entry = self._peaks[phase]
        readings = {
            "gpu_max_allocated_bytes": (
                int(torch.cuda.max_memory_allocated(device))
                if device.type == "cuda"
                else None
            ),
            "host_max_rss_bytes": _max_rss_bytes(),
        }
        for key, value in readings.items():
            prev = entry[key]
            if value is not None:
                entry[key] = value if prev is None else max(prev, value)

    def as_dict(self) -> dict[str, dict[str, int | None]]:
        """Returns the recorded peaks keyed by phase."""
        return {phase: dict(v) for phase, v in self._peaks.items()}


def _count_ties(
    ties: dict[str, dict[str, int]], name: str, choices: int, tied: int
) -> None:
    """Adds alpha choices and pair-accuracy ties to the summary counts."""
    entry = ties.setdefault(name, {"choices": 0, "tied": 0})
    entry["choices"] += choices
    entry["tied"] += tied


def run(config: Config, run_dir: RunDir) -> None:
    """Runs the M5 two-phase experiment and writes tables, comparisons, summary.

    Runs the M2 equality gate of every task before any fitting, so a gate
    failure stops the run before fitting starts, then processes one task at
    a time so at most one scratch activation memmap exists on disk at once
    and the LLM is unloaded before Phase 2 GPU fitting.

    Args:
        config: M5 experiment configuration.
        run_dir: Destination directory initialized for this run.

    Raises:
        ValueError: If the M2 equality gate of any task fails.
    """
    _validate_config(config)
    t_start = time.perf_counter()
    timings: dict[str, float] = {
        "phase1_extract_s": 0.0,
        "m2_gate_s": 0.0,
        "phase2_fit_s": 0.0,
    }

    tasks = [m2._task(name) for name in config.tasks]
    sources = {task.source for task in tasks}
    sources.update(target_of(task).source for task in tasks)
    examples = load_sources(sorted(sources))

    fit_dev = mr._resolve_device(config.fit_device)
    max_readouts = max(len(mr.READOUT_BUNDLES[b]) for b in config.bundles)
    m2_ref: Path | None = None
    gate_log: dict[str, Any] = {}
    table_rows: list[list[Any]] = []
    comparison_rows: list[list[Any]] = []
    alpha_hist: dict[str, dict[str, int]] = {}
    alpha_ties: dict[str, dict[str, int]] = {}
    repeat_spreads: list[dict[str, Any]] = []
    task_sizes_meta: dict[str, list[int]] = {}
    eval_pairs_meta: dict[str, dict[str, int]] = {}

    peaks = _PhasePeaks()
    with tempfile.TemporaryDirectory(
        prefix="m5_cache_", ignore_cleanup_errors=True
    ) as tmp_name:
        scratch_dir = Path(tmp_name)
        t_setup = time.perf_counter()
        peaks.start()
        loaded = load_model(config.model, dtype=torch.float32)
        layers = (
            tuple(range(1, loaded.n_layers + 1))
            if config.layers is None
            else config.layers
        )
        plans = [
            _build_task_plan(config, loaded, name, examples)
            for name in config.tasks
        ]
        if fit_dev.type == "cuda":
            total_vram = torch.cuda.get_device_properties(
                fit_dev.index or 0
            ).total_memory
            for plan in plans:
                _check_vram_budget(
                    layer_chunk=min(config.layer_chunk, len(layers)),
                    max_train_rows=2 * max(plan.sizes),
                    max_readouts=max_readouts,
                    width=loaded.d_model,
                    total_vram_bytes=total_vram,
                )
        timings["phase1_extract_s"] += time.perf_counter() - t_setup
        peaks.stop("extract", loaded.device)
        # Gate every task before any fit. Each gate-only cache holds the
        # exact M2-batched gate, select and report rows, and its task's full
        # cache copies them, so the fits read the rows the gate checked.
        gate_caches: dict[str, _TaskCache] = {}
        if config.m2_root is not None:
            for plan in plans:
                t_gate = time.perf_counter()
                peaks.start(loaded.device)
                gate_caches[plan.task.name] = _extract_task_cache(
                    config,
                    loaded,
                    layers,
                    plan._replace(sizes=()),
                    scratch_dir,
                    stem=f"{plan.task.name}_gate",
                )
                m2_ref = _run_m2_gate(
                    config,
                    layers,
                    [plan],
                    [gate_caches[plan.task.name]],
                    run_dir,
                    gate_log,
                )
                peaks.stop("gate", loaded.device)
                gate_elapsed = time.perf_counter() - t_gate
                timings["m2_gate_s"] += gate_elapsed
                print(
                    f"[m5] {config.model} task={plan.task.name} "
                    f"gate={gate_elapsed:.1f}s (extract and check)",
                    flush=True,
                )
        # The model of the setup serves the first extraction.
        first: LoadedModel | None = loaded
        del loaded
        for plan in plans:
            task_name = plan.task.name
            t_p1 = time.perf_counter()
            peaks.start()
            model = (
                first
                if first is not None
                else load_model(config.model, dtype=torch.float32)
            )
            first = None
            model_device = model.device
            gated = gate_caches.pop(task_name, None)
            try:
                cache = _extract_task_cache(
                    config, model, layers, plan, scratch_dir, gated=gated
                )
            finally:
                if gated is not None:
                    gated.mmap_path.unlink(missing_ok=True)
            # Free the LLM completely before Phase 2 GPU probe fitting.
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            peaks.stop("extract", model_device)
            extract_elapsed = time.perf_counter() - t_p1
            timings["phase1_extract_s"] += extract_elapsed
            print(
                f"[m5] {config.model} task={task_name} "
                f"extract={extract_elapsed:.1f}s",
                flush=True,
            )

            t_task = time.perf_counter()
            peaks.start(fit_dev)
            task_sizes_meta[task_name] = list(plan.sizes)
            eval_pairs_meta[task_name] = {
                "select": len(plan.select_items.groups),
                "report": len(plan.report_items["original"].groups),
            }
            mmap = np.memmap(
                cache.mmap_path, dtype=np.float32, mode="r", shape=cache.shape
            )
            cond_slices = [cache.report_slices[c] for c in plan.report_items]
            reader_store: dict[
                tuple[int, str, str, str], list[_DrawRuleResult]
            ] = {}
            try:
                for size in plan.sizes:
                    t_size = time.perf_counter()
                    n_draws = len(plan.nested_draws[size])
                    n_shuf = min(n_draws, config.shuffled_max_draws)
                    for bundle in config.bundles:
                        readouts = mr.READOUT_BUNDLES[bundle]
                        scorers_here = (
                            ("logistic", "mlp", "gated_mlp")
                            if len(readouts) >= 2
                            else ("logistic", "mlp")
                        )
                        series_list: list[tuple[str, int]] = [
                            ("reader", n_draws)
                        ]
                        if bundle in config.shuffled_bundles:
                            series_list.append(("shuffled", n_shuf))

                        for series, count in series_list:
                            by_scorer_rule: dict[
                                str, dict[str, list[_DrawRuleResult]]
                            ] = {
                                sc: {r: [] for r in LAYER_RULES}
                                for sc in scorers_here
                            }
                            for draw_i in range(count):
                                d_set = plan.nested_draws[size][draw_i]
                                tr_idx = cache.nested_indices[size][draw_i]
                                draw_seed = derive_seed(
                                    config.seed,
                                    "m5",
                                    task_name,
                                    size,
                                    bundle,
                                    series,
                                    draw_i,
                                )
                                if series == "shuffled":
                                    tr_s = derive_seed(draw_seed, "tr_shuf")
                                    sel_s = derive_seed(draw_seed, "sel_shuf")
                                    tr_y = shuffle_within_groups(
                                        d_set.labels,
                                        d_set.groups,
                                        seed=tr_s,
                                    )
                                    sel_y = shuffle_within_groups(
                                        plan.select_items.labels,
                                        plan.select_items.groups,
                                        seed=sel_s,
                                    )
                                else:
                                    tr_y = d_set.labels
                                    sel_y = plan.select_items.labels

                                fold_seed = derive_seed(draw_seed, "folds")
                                if task_name == "utility":
                                    raw_t = plan.raw_texts
                                    draw_raw = [raw_t[u] for u in d_set.uids]
                                    folds = mr.cluster_pair_folds(
                                        d_set.groups,
                                        draw_raw,
                                        n_folds=config.n_folds,
                                        seed=fold_seed,
                                    )
                                else:
                                    folds = list(
                                        ensembles.pair_folds(
                                            d_set.groups,
                                            n_rows=len(tr_y),
                                            n_folds=config.n_folds,
                                            seed=fold_seed,
                                        )
                                    )

                                scorer_seeds = {
                                    sc: derive_seed(draw_seed, sc)
                                    for sc in scorers_here
                                }
                                stage1_map = _stage1_fit_and_oof_multi(
                                    config,
                                    mmap,
                                    layers,
                                    readouts,
                                    scorers_here,
                                    tr_idx,
                                    tr_y,
                                    folds,
                                    cache.select_slice,
                                    sel_y,
                                    plan.select_items.groups,
                                    cond_slices,
                                    seeds=scorer_seeds,
                                )
                                for scorer in scorers_here:
                                    s1 = stage1_map[scorer]
                                    if series == "reader":
                                        hist = alpha_hist.setdefault(scorer, {})
                                        for a in s1.chosen_alphas:
                                            k_a = str(a)
                                            hist[k_a] = hist.get(k_a, 0) + 1
                                        _count_ties(
                                            alpha_ties,
                                            scorer,
                                            len(s1.chosen_alphas),
                                            s1.n_tied_alphas,
                                        )
                                        if s1.repeat_spread is not None:
                                            repeat_spreads.append(
                                                {
                                                    "task": task_name,
                                                    "size": size,
                                                    "bundle": bundle,
                                                    "scorer": scorer,
                                                    "draw": draw_i,
                                                    "auroc_spread_5": (
                                                        s1.repeat_spread
                                                    ),
                                                }
                                            )

                                    rule_out = _stage2_rules(
                                        config,
                                        layers,
                                        s1.train_scores,
                                        s1.oof_scores,
                                        s1.select_scores,
                                        s1.report_scores,
                                        tr_y,
                                        folds,
                                        sel_y,
                                        plan.select_items.groups,
                                        nested_oof_scores=s1.nested_oof_scores,
                                        seed=scorer_seeds[scorer],
                                    )
                                    for r_name, res in rule_out.items():
                                        by_scorer_rule[scorer][r_name].append(
                                            res
                                        )
                                        alpha_c = res.chosen_alpha
                                        if (
                                            series == "reader"
                                            and alpha_c is not None
                                        ):
                                            sh = alpha_hist.setdefault(
                                                r_name, {}
                                            )
                                            ka = str(alpha_c)
                                            sh[ka] = sh.get(ka, 0) + 1
                                            _count_ties(
                                                alpha_ties,
                                                r_name,
                                                1,
                                                int(res.alpha_tied),
                                            )

                            for scorer in scorers_here:
                                for r_name, d_list in by_scorer_rule[
                                    scorer
                                ].items():
                                    table_rows.extend(
                                        _summarize_entry_rows(
                                            plan,
                                            size,
                                            bundle,
                                            scorer,
                                            r_name,
                                            series,
                                            d_list,
                                        )
                                    )
                                    if series == "reader":
                                        reader_store[
                                            (size, bundle, scorer, r_name)
                                        ] = d_list
                    print(
                        f"[m5] {config.model} task={task_name} size={size} "
                        f"done in {time.perf_counter() - t_size:.1f}s",
                        flush=True,
                    )
            finally:
                mr.close_memmap(mmap)
                del mmap
                cache.mmap_path.unlink(missing_ok=True)

            comparison_rows.extend(
                _build_comparisons(config, plan, reader_store)
            )
            peaks.stop("fit", fit_dev)
            task_elapsed = time.perf_counter() - t_task
            timings[f"task_{task_name}_s"] = task_elapsed
            timings["phase2_fit_s"] += task_elapsed

        timings["total_s"] = time.perf_counter() - t_start

    run_dir.write_json(
        "table", {"columns": list(TABLE_COLUMNS), "rows": table_rows}
    )
    run_dir.write_json(
        "comparisons",
        {"columns": list(COMPARISON_COLUMNS), "rows": comparison_rows},
    )
    run_dir.write_json(
        "summary",
        {
            "tasks": list(config.tasks),
            "sizes_by_task": task_sizes_meta,
            "n_eval_pairs": eval_pairs_meta,
            "bundles": {
                name: list(mr.READOUT_BUNDLES[name]) for name in config.bundles
            },
            "m2_reference": str(m2_ref) if m2_ref is not None else None,
            "m2_equality_passed": m2_ref is not None,
            "global_max_pooling_note": GLOBAL_MAX_POOLING_NOTE,
            "alpha_histograms": alpha_hist,
            "alpha_ties": alpha_ties,
            "repeat_spreads": repeat_spreads,
            "timings": timings,
            "peak_memory": peaks.as_dict(),
            "n_table_rows": len(table_rows),
            "n_comparison_rows": len(comparison_rows),
        },
    )


def plot(run_dir: RunDir, out_dir: Path) -> list[Path]:
    """Draws learning curves and multi-readout comparisons per task.

    Args:
        run_dir: A completed M5 run directory.
        out_dir: Output directory for figures.

    Returns:
        Paths to the generated figures.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    table = cast(dict[str, Any], run_dir.read_json("table"))
    cols = {name: idx for idx, name in enumerate(table["columns"])}
    rows = table["rows"]
    tasks = sorted({str(r[cols["task"]]) for r in rows})
    written: list[Path] = []

    with style_context():
        for task in tasks:
            sub = [
                r
                for r in rows
                if r[cols["task"]] == task
                and r[cols["condition"]] == "original"
                and r[cols["series"]] == "reader"
            ]
            if not sub:
                continue
            sizes = sorted({int(r[cols["size"]]) for r in sub})
            fig, axes = new_figure(width=6.4, aspect=0.62)
            ax = cast(Axes, axes[0, 0])
            series_specs = (
                ("last", "logistic", "best", "LR last (best)"),
                ("base3", "logistic", "stack_lr", "LR base3 (stack_lr)"),
                ("base3", "mlp", "stack_mlp", "MLP base3 (stack_mlp)"),
                ("all6", "mlp", "stack_mlp", "MLP all6 (stack_mlp)"),
                ("all6", "gated_mlp", "stack_mlp", "GatedMLP all6 (stack_mlp)"),
            )
            has_series = False
            for bundle, scorer, rule, label in series_specs:
                pts = sorted(
                    (int(r[cols["size"]]), float(r[cols["report_auroc"]]))
                    for r in sub
                    if r[cols["bundle"]] == bundle
                    and r[cols["scorer"]] == scorer
                    and r[cols["layer_rule"]] == rule
                )
                if pts:
                    xs, ys = zip(*pts, strict=True)
                    ax.plot(xs, ys, marker="o", label=label)
                    has_series = True
            ax.set_xticks(sizes)
            ax.set_xlabel("Training pairs (N)")
            ax.set_ylabel("Report AUROC (original)")
            ax.set_title(f"M5 learning curves: {task}")
            if has_series:
                ax.legend(frameon=False, fontsize=8)
            written.extend(
                save_figure(fig, out_dir, f"m5_{task}_learning_curves")
            )
    return written
