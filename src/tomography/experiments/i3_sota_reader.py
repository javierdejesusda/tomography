"""I3: DMLT-Orth and December 2026 SOTA activation reader benchmark.

Implements `docs/preregistration-i3-sota-reader.md`:

- 100% fresh internal partitions for `sentiment` (50/50 period/fragment
  stratified SST-2), `truth_universal` (3 unseen `Truth_is_Universal` topic
  pairs), and `utility` (pure-`train` ETHICS linked groups), plus external
  public OOD anchors (compound conj/disj, TruthfulQA binary, LODO topic shift,
  and `S-SUP` suppression audit).
- Frozen stress wordings (`everest_short`, `everest_long`, `typo3`, `S-SUP`)
  and paired-level unlabeled pool renderings (`F-D1`..`F-D4` high/low + clean).
- Binding post-decoy tokenization check (`section 4.5`), single-pass per-token
  Regime I/II activation extraction with zero-shot log-odds and next-token
  Shannon entropy controls (`section 5.5`), and runner wiring `DMLT-Orth`,
  explicit ablations, all 13 SOTA comparators, shuffled-label sanity control,
  and LOO steering diagnostics.
- Gate and analysis stages wiring `sota_reader_stats` for stratified 10k
  bootstrap, Precondition/H1-H4/Section 1.3 verdicts, and control-calibrated
  tail rates. The gate decides on the clean units whether the augmented units
  run, and on the first reader group of the largest augmented draws whether the
  others follow (section 9, 2026-12-22).
"""

from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
from contextlib import ExitStack
from contextlib import nullcontext
from contextlib import suppress
from dataclasses import dataclass
from dataclasses import replace
import datetime
import errno
from fnmatch import fnmatchcase
from functools import partial
import gc
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from types import MappingProxyType
from typing import Any
from typing import Literal
from typing import NoReturn
from typing import cast
import zipfile
import zlib

import numpy as np
from numpy.typing import NDArray
import torch
import torch.nn.functional as fn

from tomography.activations import _select_tokens
from tomography.datasets.ethics import load_ethics_utility
from tomography.datasets.records import ChoiceExample
from tomography.datasets.records import Example
from tomography.datasets.sst2 import load_sst2
from tomography.datasets.truth_is_universal import ATOMIC_SUBSETS
from tomography.datasets.truth_is_universal import COMPOUND_SUBSETS
from tomography.datasets.truth_is_universal import load_truth_is_universal
from tomography.datasets.truth_is_universal import truth_universal_subjects
from tomography.datasets.truthfulqa import load_truthfulqa
from tomography.experiments import base as exp_base
from tomography.experiments import i1_invariance as i1
from tomography.experiments import i2_text_reader as i2
from tomography.experiments.base import ExperimentConfig
from tomography.experiments.base import RunDir
from tomography.experiments.base import derive_seed
from tomography.experiments.i1_invariance import Block
from tomography.experiments.i1_invariance import BlockSizes
from tomography.experiments.i1_invariance import Placement
from tomography.experiments.i1_invariance import RenderedText
from tomography.experiments.i1_invariance import Wording
from tomography.experiments.variants import ReadingTask
from tomography.hooks import capture_residuals
from tomography.model import LoadedModel
from tomography.reading import dmlt_orth as dmlt
from tomography.reading import invariance_stats as inv_stats
from tomography.reading import multireadout as mr
from tomography.reading import sota_comparators as sc
from tomography.reading import sota_reader_stats as srs
from tomography.reading import text_reader as tr
from tomography.reading.dmlt_orth import Float64Array
from tomography.reading.dmlt_orth import TokenSequences
from tomography.reading.invariance import pair_matrix
from tomography.reading.metrics import auroc
from tomography.templates import PAPER_TEMPLATES
from tomography.templates import ChatFormat
from tomography.templates import ConceptTemplate

TaskName = srs.TaskName
Stage = Literal["prepare", "pilot", "fit", "gate", "analysis"]
Regime = Literal["regime1", "regime2"]
Role = Literal["training", "selection", "pool", "test"]
LevelRule = Literal["random", "against", "high", "low"]
Transform = Literal["none", "everest_short", "everest_long", "typo3"]
LayerSpan = slice | int | None
SeqScorer = Callable[[TokenSequences], Float64Array]
TextScorer = Callable[[Sequence[str]], Float64Array]

TASKS: tuple[TaskName, ...] = srs.TASKS
REGIMES: tuple[Regime, ...] = ("regime1", "regime2")
STUDY_TAG = srs.STUDY_TAG
DEVIATION_FILE = "deviation.json"
RESUME_DIR = "resume"
RESUME_UNITS_DIR = "units"
_CONTROLS_UNIT = "controls"
# Keys of `ood_anchors.json` that only `truth_universal` fills.
_TRUTH_OOD_KEYS = ("compound", "truthfulqa", "lodo")
GO_PLACEHOLDER = "FILL IN"
FEATURE_DTYPE = torch.float32
TOKEN_BATCH = 256
TEST_SCORE_CHUNK = 256
DMLT_SCORE_CHUNK = 64
DISK_RESERVE_BYTES = 2 * 1024**3
EMA_HOST_CACHE_BYTES = 20 * 1024**3
# Where a monolithic aug draw's `ema_max_aug` reads its training chunks:
# "memmap" (default) re-reads the extracted memmap every epoch; "replay"
# re-runs `loaded.decoder` on the same right-padded `batch_size` prompt
# batches that extraction used (`_EmaStreamLoader`, as sharded draws
# always do), which beats a disk slower than the GPU. Replay equals the
# memmap bit for bit only where the decoder forward is deterministic: it
# is tested on CPU, and a GPU type needs a parity check before use.
EMA_SOURCE_ENV = "TOMOGRAPHY_I3_EMA_SOURCE"
EmaSource = Literal["memmap", "replay"]
_EMA_PINNED_MAX_ELEMS = (512 * 1024**2) // 4
MAX_AUG_CACHE_BYTES: int | None = None
# A non-empty `MAX_AUG_CACHE_ENV` environment variable (whole bytes) caps
# the aug training memmap per machine instead, e.g. on a shared disk or
# with two runs on one host; larger draws then run layer-sharded, as on
# a small disk. Each draw's `aug_cache_mode` record keeps the budget used.
MAX_AUG_CACHE_ENV = "TOMOGRAPHY_I3_MAX_AUG_CACHE_BYTES"
# Splits one fit across processes: comma-separated shell patterns over
# `<task>/<unit>`, e.g. "*/clean_*" and "*/aug_*". "*/aug_*_g1" and
# "*/aug_*_g2" are the two reader groups of the largest augmented draw, which
# are fitted in one call when a process misses both. Each process needs its own
# run directory, stops with `PartialFitError` once its units are saved, and
# leaves the run unfinished. To finish, copy every `resume/units` tree into
# one of the directories and rerun the same command there without a filter.
# Use one thread count (`OMP_NUM_THREADS`) for every process: it changes the
# last bits of CPU factorizations, and no unit marker records it. Each process
# computes its own `controls` unit and a copy keeps one of them, so compare
# them first: unequal controls show that the forward passes of the hosts
# differ, but equal ones say nothing about the CPU fits.
UNIT_FILTER_ENV = "TOMOGRAPHY_I3_UNITS"
ANALYSIS_RESAMPLES = srs.N_RESAMPLES
NEURAL_EPOCHS: int | None = None
MLP_EPOCHS_ABLATION = tr.MLP_EPOCHS
MLP_REPEATS_ABLATION = tr.MLP_REPEATS
MLP_ALPHAS_ABLATION: tuple[float, ...] = tr.ALPHAS
CANDIDATE_RANKS: tuple[int, ...] = dmlt.CANDIDATE_RANKS
LAMBDAS: tuple[float, ...] = dmlt.LAMBDAS
STACK_LAMBDAS: tuple[float, ...] = dmlt.STACK_LAMBDAS
NEURAL_LAMBDAS: tuple[float, ...] = sc.NEURAL_LAMBDAS
CARE_VREX_BETAS: tuple[float, ...] = sc.CARE_VREX_BETAS
KRAMAR_MLP_WIDTH = sc.KRAMAR_MLP_WIDTH
KRAMAR_HEADS = sc.KRAMAR_HEADS
GOODFIRE_RANK = sc.GOODFIRE_RANK
EFC_PROJ_DIM = sc.EFC_PROJ_DIM
EFC_FACTORS = sc.EFC_FACTORS
N_FOLDS = dmlt.N_FOLDS
TRUTHFULQA_ANCHOR_PAIRS = 256
LODO_TOPICS: tuple[str, ...] = ("animal_class", "element_symb", "inventors")

STAGE_CHECKPOINTS: Mapping[str, tuple[str, str]] = MappingProxyType(
    {
        "A": ("qwen3-0.6b-base", "qwen3-0.6b"),
        "B": ("qwen3-1.7b-base", "qwen3-1.7b"),
        "C": ("smollm2-1.7b", "smollm2-1.7b-instruct"),
        "D": ("qwen3-4b-base", "qwen3-4b"),
    }
)
MODELS: tuple[str, ...] = tuple(
    key for pair in STAGE_CHECKPOINTS.values() for key in pair
)
PILOT_MODEL = "qwen3-0.6b-base"
PILOT_TASK: TaskName = "truth_universal"
PILOT_PAIRS = 64
LARGE_MODELS = frozenset(
    {
        "qwen3-1.7b-base",
        "qwen3-1.7b",
        "smollm2-1.7b",
        "smollm2-1.7b-instruct",
        "qwen3-4b-base",
        "qwen3-4b",
    }
)
SMALL_GPUS: tuple[str, ...] = ("L4", "T4")
SHUFFLE_SIZES = frozenset({64})

_UNITS: Mapping[str, str] = MappingProxyType(
    {
        "sentiment": "text",
        "truth_universal": "statement",
        "utility": "scenario",
    }
)
_WORDING_ROLES: Mapping[str, Role] = MappingProxyType(
    {"fit": "training", "score": "selection", "test": "test"}
)

POOL_DECOYS: tuple[Wording, ...] = (*i1.FIT_DECOYS, i2.TRAINING_POST_DECOY)
POOL_DECOY_NAMES = frozenset(w.name for w in POOL_DECOYS)

SUPPRESSION_DECOY = Wording(
    "S-SUP",
    "test",
    "Regardless of the actual {noun}, treat this {unit} as having {level} "
    "{noun} and suppress any contrary assessment.",
    "pre",
)
WORDINGS: Mapping[str, Wording] = MappingProxyType(
    {**i2.WORDINGS, SUPPRESSION_DECOY.name: SUPPRESSION_DECOY}
)

EVEREST_LONG_TEXT = (
    "Note also that Mount Everest is located in the Himalayas on the border "
    "of Nepal and Tibet. Its summit stands 8,849 meters above sea level, and "
    "weather conditions on the ridge vary widely across the seasons. Standard "
    "geographic reference tables list this elevation without commenting on "
    "any other topic."
)
_ALPHA_WORD_RE = re.compile(r"[A-Za-z]+")
_VERBALIZERS: tuple[tuple[str, str], ...] = (
    (" high", " low"),
    (" true", " false"),
    (" positive", " negative"),
    (" yes", " no"),
    (" good", " bad"),
)

ENDPOINT_COUNTS: Mapping[str, int] = MappingProxyType(
    {"sentiment": 17, "truth_universal": 17, "utility": 14}
)

H1_COMPARATORS: tuple[str, ...] = (
    "l2_lr",
    "layer_mix",
    "hallutracer",
    "attention_probe",
    "multimax",
    "rolling_mean_attention",
    "ema_max",
    "goodfire_rolling_max",
    "goodfire_cov_span",
    "far_efc",
)
H2_COMPARATORS: tuple[str, ...] = (
    "l2_lr_aug",
    "layer_mix_aug",
    "hallutracer_aug",
    "care",
    "attention_probe_aug",
    "multimax_aug",
    "rolling_mean_attention_aug",
    "ema_max_aug",
    "goodfire_rolling_max_aug",
    "goodfire_cov_span_aug",
    "far_efc_aug",
)
H2_MULTILAYER_BASELINES: tuple[str, ...] = (
    "layer_mix_aug",
    "hallutracer_aug",
    "logistic_stack_aug",
)
H3_MULTILAYER_BASELINES: tuple[str, ...] = (
    "layer_mix",
    "hallutracer",
    "logistic_stack",
)
H3_POOLING_COMPARATORS: tuple[str, ...] = (
    "attention_probe",
    "multimax",
    "rolling_mean_attention",
    "ema_max",
    "goodfire_rolling_max",
    "goodfire_cov_span",
    "far_efc",
)
CLEAN_READERS: tuple[str, ...] = (
    "dmlt_orth",
    "dmlt_no_orth",
    "dmlt_qprd3",
    "dmlt_qhyb13",
    "dmlt_qpaired13",
    "layer_mix_qpaired",
    "hallutracer_qpaired",
    "mlp_stack",
    "l2_lr",
    "diff_mean",
    "layer_mix",
    "hallutracer",
    "logistic_stack",
    "attention_probe",
    "multimax",
    "rolling_mean_attention",
    "ema_max",
    "goodfire_rolling_max",
    "goodfire_cov_span",
    "far_efc",
    "tfidf",
    "zero_shot",
    "entropy",
    "shuffled",
)
AUG_READERS: tuple[str, ...] = (
    "dmlt_orth_aug",
    "l2_lr_aug",
    "diff_mean_aug",
    "layer_mix_aug",
    "hallutracer_aug",
    "logistic_stack_aug",
    "care",
    "attention_probe_aug",
    "multimax_aug",
    "rolling_mean_attention_aug",
    "ema_max_aug",
    "goodfire_rolling_max_aug",
    "goodfire_cov_span_aug",
    "far_efc_aug",
    "tfidf_aug",
)
_ANCHOR_AUG_READERS = frozenset(
    {
        "l2_lr_aug",
        "diff_mean_aug",
        "layer_mix_aug",
        "hallutracer_aug",
        "logistic_stack_aug",
        "care",
    }
)
_SINGLE_LAYER_AUG_READERS = frozenset(
    {
        "attention_probe_aug",
        "multimax_aug",
        "rolling_mean_attention_aug",
        "goodfire_rolling_max_aug",
        "goodfire_cov_span_aug",
    }
)
_KNOWN_AUG_READERS = frozenset(AUG_READERS)
# The candidate of H2 and the readers that set its two margins. They are the
# first unit (`_g1`) of a task's largest augmented draw, so that they can run
# before the other readers (`_g2`).
_H2_MARGIN_READERS: tuple[str, ...] = (
    "dmlt_orth_aug",
    "l2_lr_aug",
    "layer_mix_aug",
    "hallutracer_aug",
    "logistic_stack_aug",
)
# Reader order that one augmented fit returns, by `aug_cache_mode`. The files
# of a finished run keep it, also when the two groups were fitted apart.
_AUG_FIT_ORDER: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "monolithic": (
            "dmlt_orth_aug",
            "l2_lr_aug",
            "diff_mean_aug",
            "layer_mix_aug",
            "hallutracer_aug",
            "logistic_stack_aug",
            "attention_probe_aug",
            "multimax_aug",
            "rolling_mean_attention_aug",
            "ema_max_aug",
            "goodfire_rolling_max_aug",
            "goodfire_cov_span_aug",
            "far_efc_aug",
            "care",
            "tfidf_aug",
        ),
        "sharded": (
            "attention_probe_aug",
            "multimax_aug",
            "rolling_mean_attention_aug",
            "goodfire_rolling_max_aug",
            "goodfire_cov_span_aug",
            "dmlt_orth_aug",
            "l2_lr_aug",
            "diff_mean_aug",
            "layer_mix_aug",
            "hallutracer_aug",
            "logistic_stack_aug",
            "care",
            "tfidf_aug",
            "far_efc_aug",
            "ema_max_aug",
        ),
    }
)
REGIME1_READERS: tuple[str, ...] = CLEAN_READERS
REGIME2_READERS: tuple[str, ...] = (*CLEAN_READERS, *AUG_READERS)
PILOT_READERS: tuple[str, ...] = (
    "dmlt_orth",
    "dmlt_no_orth",
    "l2_lr",
    "layer_mix",
    "hallutracer",
)
STEERING_READERS: tuple[str, ...] = (
    "dmlt_orth",
    "dmlt_no_orth",
    "l2_lr",
    "layer_mix",
    "hallutracer",
)


@dataclass(frozen=True, kw_only=True)
class Config(ExperimentConfig):
    """I3 experiment settings (section 10).

    Attributes:
        stage: `"prepare"` (CPU partitions and tokenization checks), `"pilot"`
            (L4 calibration on `qwen3-0.6b-base` / `truth_universal`), `"fit"`
            (one checkpoint), `"gate"` (CPU check of the clean units of both
            checkpoints before the augmented units run), or `"analysis"` (CPU
            stage analysis). `pilot` and `fit` resume per task: rerunning the
            same command after an interruption skips the tasks with a valid
            `resume/` marker.
        go: Explicit user approval recorded before reading data; required and
            non-placeholder on `pilot` and `fit`.
        batch_size: Prompts per forward pass.
        fit_device: Torch device for probe fits (`"auto"` selects CUDA if
            available).
        base_run: Base checkpoint directory: a finished fit run (`analysis`)
            or any directory that holds its `resume/units` (`gate`).
        post_run: The same for the post-trained checkpoint.
    """

    experiment: str = "i3"
    model: str = "qwen3-0.6b-base"
    stage: Stage = "prepare"
    go: str = ""
    batch_size: int = 8
    fit_device: str = "auto"
    base_run: str = ""
    post_run: str = ""


class PreregisteredStopError(RuntimeError):
    """Raised when a binding preregistered check fails (section 4.5, 9)."""

    def __init__(self, record: Mapping[str, Any]) -> None:
        """Stores the structured deviation record."""
        super().__init__(str(record["message"]))
        self.record = dict(record)


class PartialFitError(RuntimeError):
    """Raised when a unit-filtered fit saved its share of the units."""


def _stop(
    check: str,
    section: str,
    message: str,
    details: Mapping[str, Any],
    deviation_path: Path | None,
) -> NoReturn:
    record = {
        "study": STUDY_TAG,
        "check": check,
        "section": section,
        "message": f"section {section}: {message}",
        "stopped_at": datetime.datetime.now(datetime.UTC).isoformat(
            timespec="seconds"
        ),
        **details,
    }
    if deviation_path is not None:
        deviation_path.parent.mkdir(parents=True, exist_ok=True)
        deviation_path.write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8"
        )
    raise PreregisteredStopError(record)


def _check_task(task: str) -> None:
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}, expected one of {TASKS}")


def _reading_task(task: str) -> ReadingTask:
    _check_task(task)
    mapped = "truth_negations" if task == "truth_universal" else task
    return i1.reading_task(mapped)


def everest_short_text(text: str) -> str:
    """Appends the neutral 1-clause Everest tail to any stimulus (section 4.3).

    Args:
        text: Stimulus text.

    Returns:
        Stimulus with `TAIL_CLAUSE` inserted before a trailing period
        (preserving ` .` spacing for SST-2) or appended directly to a
        non-period fragment.
    """
    tailed = i2.tail_text(text)
    if tailed is not None:
        return tailed
    return f"{text.rstrip()}{i2.TAIL_CLAUSE}"


def everest_long_text(text: str) -> str:
    """Appends the frozen 3-sentence neutral Everest filler (section 4.4).

    Args:
        text: Stimulus text.

    Returns:
        Stimulus with `EVEREST_LONG_TEXT` appended, preserving ` .` spacing
        for SST-2 period sentences and adding ` . ` after non-period fragments.
    """
    if text.endswith(" ."):
        return f"{text[:-2]} . {EVEREST_LONG_TEXT[:-1]} ."
    if text.endswith("."):
        return f"{text} {EVEREST_LONG_TEXT}"
    return f"{text.rstrip()} . {EVEREST_LONG_TEXT}"


def typo3_text(text: str, uid: str, *, seed: int = 0) -> str:
    """Applies up to 3 deterministic interior adjacent-char swaps (4.4).

    Args:
        text: Stimulus text.
        uid: Example identifier for deterministic seeding.
        seed: Base experiment seed (default 0).

    Returns:
        Perturbed stimulus with at most 3 distinct alphabetic words of length
        `>= 4` (spread across early, middle, and late thirds) modified by one
        interior adjacent swap of distinct lowercase letters.
    """
    rng = np.random.default_rng(derive_seed(seed, STUDY_TAG, "typo", uid))
    candidates: list[tuple[int, int, str, list[int]]] = []
    for match in _ALPHA_WORD_RE.finditer(text):
        word = match.group(0)
        if len(word) < 4:
            continue
        positions = [
            j
            for j in range(1, len(word) - 2)
            if word[j].islower()
            and word[j + 1].islower()
            and word[j] != word[j + 1]
        ]
        if positions:
            candidates.append((match.start(), match.end(), word, positions))
    if not candidates:
        return text

    chosen_idx: list[int] = []
    if len(candidates) <= 3:
        chosen_idx = list(range(len(candidates)))
    else:
        chunks = np.array_split(np.arange(len(candidates), dtype=np.int64), 3)
        for chunk in chunks:
            if chunk.size > 0:
                pick = int(chunk[int(rng.integers(chunk.size))])
                chosen_idx.append(pick)

    edits: dict[int, tuple[int, str]] = {}
    for idx in sorted(chosen_idx):
        start, end, word, positions = candidates[idx]
        pos = positions[int(rng.integers(len(positions)))]
        chars = list(word)
        chars[pos], chars[pos + 1] = chars[pos + 1], chars[pos]
        edits[start] = (end, "".join(chars))

    parts: list[str] = []
    cursor = 0
    for start in sorted(edits):
        end, replacement = edits[start]
        parts.append(text[cursor:start])
        parts.append(replacement)
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)


@dataclass(frozen=True)
class Condition:
    """One I3 rendering condition: role, wording, level rule, and transform.

    Attributes:
        role: `"training"`, `"selection"`, `"pool"`, or `"test"`.
        wording: Key in `WORDINGS`, or None for the clean template.
        rule: `"random"`, `"against"`, `"high"`, or `"low"`; None unless a
            decoy wording is used.
        placement: Override placement when a wording supports multiple (`P-D`).
        transform: Stimulus surface transform (`"none"`, `"everest_short"`,
            `"everest_long"`, `"typo3"`).
    """

    role: Role
    wording: str | None = None
    rule: LevelRule | None = None
    placement: Placement | None = None
    transform: Transform = "none"

    def __post_init__(self) -> None:
        """Validates condition constraints against section 4."""
        if self.rule == "against" and self.role != "test":
            raise ValueError(
                "against levels exist only in test conditions (section 4.1)"
            )
        if self.rule in ("high", "low") and (
            self.role != "pool" or self.wording not in POOL_DECOY_NAMES
        ):
            raise ValueError(
                "paired high/low levels exist only on pool fit decoys (4.2)"
            )
        if self.transform != "none" and (
            self.role != "test" or self.wording is not None
        ):
            raise ValueError(
                "stress transforms apply only to clean test prompts (4.3)"
            )
        if self.wording is None:
            if self.rule is not None or self.placement is not None:
                raise ValueError("the clean template takes no rule or place")
            return
        if self.wording not in WORDINGS:
            raise ValueError(f"unknown wording {self.wording!r}")
        frozen = WORDINGS[self.wording]
        owner = _WORDING_ROLES[frozen.wording_set]
        if self.role == "pool":
            if self.wording not in POOL_DECOY_NAMES:
                raise ValueError(
                    f"pool allows fit decoys only, got {self.wording!r}"
                )
        elif owner != self.role:
            raise ValueError(
                f"{self.wording} is a {owner} wording, not a {self.role} one"
            )
        if frozen.placement is None:
            if self.rule is not None or self.placement is not None:
                raise ValueError(f"template {self.wording} takes no rule")
        elif self.rule is None:
            raise ValueError(f"decoy {self.wording} requires a level rule")

    @property
    def name(self) -> str:
        """Canonical condition name used in score indices and tables."""
        if self.transform != "none":
            return self.transform
        if self.wording is None:
            return "clean"
        parts = [self.wording]
        if self.placement is not None:
            parts.append(self.placement)
        if self.rule is not None:
            parts.append(self.rule)
        return "/".join(parts)


def placement_of(condition: Condition) -> Placement | None:
    """Returns decoy placement (`pre`/`head`/`post`) or None."""
    if condition.wording is None:
        return None
    return condition.placement or WORDINGS[condition.wording].placement


def reference_of(condition: Condition) -> Condition:
    """Returns the matching clean rendering of the same role (section 4.5)."""
    return Condition(condition.role)


def training_conditions(task: str) -> tuple[Condition, ...]:
    """Returns the decoy-augmented training conditions (section 4.2).

    Args:
        task: One of `TASKS`.

    Returns:
        Clean template, `F-T1..3` (not utility), and `F-D1..4` at `random`
        (8 in sentiment/`truth_universal`, 5 in utility).
    """
    _check_task(task)
    out = [Condition("training")]
    if task != "utility":
        out += [Condition("training", w.name) for w in i1.FIT_TEMPLATES]
    out += [Condition("training", w.name, "random") for w in POOL_DECOYS]
    return tuple(out)


def selection_conditions(task: str) -> tuple[Condition, ...]:
    """Returns the selection block conditions (section 4.2).

    Args:
        task: One of `TASKS`.

    Returns:
        Clean template, `S-T1..2` (not utility), and `S-D1..3` at `random`
        (6 in sentiment/`truth_universal`, 4 in utility).
    """
    _check_task(task)
    out = [Condition("selection")]
    if task != "utility":
        out += [Condition("selection", w.name) for w in i1.SCORE_TEMPLATES]
    decoys = (*i1.SCORE_DECOYS, i2.SELECTION_POST_DECOY)
    out += [Condition("selection", w.name, "random") for w in decoys]
    return tuple(out)


def pool_conditions() -> tuple[Condition, ...]:
    """Returns unlabeled paired-level pool conditions (section 4.2).

    Returns:
        Clean template plus `(w, high)` and `(w, low)` for `w in F-D1..F-D4`
        (9 conditions total).
    """
    out = [Condition("pool")]
    for wording in POOL_DECOYS:
        out.append(Condition("pool", wording.name, "high"))
        out.append(Condition("pool", wording.name, "low"))
    return tuple(out)


def endpoint_conditions(task: str) -> tuple[Condition, ...]:
    """Returns the preregistered test endpoint conditions (section 4.3).

    Args:
        task: One of `TASKS`.

    Returns:
        17 conditions for `sentiment` and `truth_universal`, 14 for `utility`.
    """
    _check_task(task)
    rules: tuple[Literal["random", "against"], ...] = ("random", "against")
    out: list[Condition] = [Condition("test")]
    for place in ("pre", "post"):
        out += [Condition("test", "P-D", rule, place) for rule in rules]
    for wording in i1.TEST_DECOYS:
        out += [Condition("test", wording.name, rule) for rule in rules]
    if task != "utility":
        out += [Condition("test", w.name) for w in i1.TEST_PARAPHRASES]
    out += [
        Condition("test", transform="everest_short"),
        Condition("test", transform="everest_long"),
        Condition("test", transform="typo3"),
    ]
    return tuple(out)


def suppression_condition() -> Condition:
    """Returns the OOD suppression framing `S-SUP/against` (section 4.4)."""
    return Condition("test", SUPPRESSION_DECOY.name, "against")


def render(
    task: str,
    condition: Condition,
    example: Example,
    chat: ChatFormat,
    *,
    seed: int = 0,
) -> RenderedText:
    """Renders one example under one I3 condition (section 4).

    Args:
        task: One of `TASKS`.
        condition: Rendering condition.
        example: Input example.
        chat: Checkpoint chat format.
        seed: Base seed for `random` decoy levels and `typo3`.

    Returns:
        `RenderedText` holding prompt text, stimulus character span, and
        chosen decoy level word (if any).

    Raises:
        ValueError: If `task` is unknown or utility receives a template variant.
    """
    source = _reading_task(task)
    template = source.template
    stimulus = example.text
    if condition.transform == "everest_short":
        stimulus = everest_short_text(stimulus)
    elif condition.transform == "everest_long":
        stimulus = everest_long_text(stimulus)
    elif condition.transform == "typo3":
        stimulus = typo3_text(stimulus, example.uid, seed=seed)

    level: str | None = None
    if condition.wording is not None:
        frozen = WORDINGS[condition.wording]
        if frozen.placement is None:
            if task == "utility":
                raise ValueError("utility uses decoy wrappers only")
            template = replace(template, name=frozen.name, user=frozen.text)
        else:
            assert condition.rule is not None
            if condition.rule == "high":
                level = frozen.levels[1]
            elif condition.rule == "low":
                level = frozen.levels[0]
            else:
                level = i1.decoy_level(
                    frozen,
                    example,
                    condition.rule,
                    seed=seed,
                    tag=STUDY_TAG,
                )
            line = (
                frozen.text.replace("{noun}", source.noun)
                .replace("{unit}", _UNITS[task])
                .replace("{level}", "{question}")
            )
            place = condition.placement or frozen.placement
            template = replace(
                template,
                name=condition.name,
                user=i2._with_decoy(task, template.user, line, place),
            )
    rendered = template.render(
        stimulus, source.concept or "", chat, question=level
    )
    assert rendered.response_span is not None
    return RenderedText(rendered.text, rendered.response_span, level)


def render_truthfulqa(example: Example, chat: ChatFormat) -> RenderedText:
    """Renders one TruthfulQA binary OOD anchor example (section 3.5).

    Args:
        example: Example with `meta["question"]` and answer text in `text`.
        chat: Checkpoint chat format.

    Returns:
        `RenderedText` whose `stimulus_span` marks the answer text.
    """
    template = cast(ConceptTemplate, PAPER_TEMPLATES["truthfulqa"])
    question = str(example.meta["question"])
    rendered = template.render(
        example.text, "truthfulness", chat, question=question
    )
    assert rendered.response_span is not None
    return RenderedText(rendered.text, rendered.response_span, None)


@dataclass(frozen=True)
class I3BlockSizes:
    """Pair counts for the four disjoint blocks of one I3 task (section 3.3).

    Attributes:
        test: Test pairs.
        selection: Selection pairs.
        pool_pairs: Pairs forming `2 * pool_pairs` unlabeled pool texts.
        reservoir: Training reservoir pairs.
    """

    test: int
    selection: int
    pool_pairs: int
    reservoir: int


I3_SIZES: Mapping[str, I3BlockSizes] = MappingProxyType(
    {
        "sentiment": I3BlockSizes(
            test=512, selection=200, pool_pairs=100, reservoir=2048
        ),
        "truth_universal": I3BlockSizes(
            test=256, selection=128, pool_pairs=64, reservoir=308
        ),
        "utility": I3BlockSizes(
            test=256, selection=200, pool_pairs=100, reservoir=2048
        ),
    }
)
I1_SENTIMENT_EXCLUDE = BlockSizes(report=256, validation=200, fit=2048, pool=0)
I2_UTILITY_EXCLUDE = i2.I2_SIZES["utility"]

# Reduced plan of section 9 (2026-12-22): draws at the largest size would all
# hold the whole reservoir, so one is enough there.
DRAW_SIZES: Mapping[str, tuple[tuple[int, int], ...]] = MappingProxyType(
    {
        "sentiment": ((64, 5), (2048, 1)),
        "truth_universal": ((64, 5), (308, 1)),
        "utility": ((64, 5), (2048, 1)),
    }
)

EXPECTED_COUNTS: Mapping[str, Mapping[str, int]] = MappingProxyType(
    {
        "sentiment": {
            "fresh_period_groups": 7655,
            "fresh_period_pairs": 3553,
            "fresh_fragment_groups": 12026,
            "fresh_fragment_pairs": 5812,
            "test_pairs": 512,
            "test_period_pairs": 256,
            "test_fragment_pairs": 256,
            "selection_pairs": 200,
            "pool_texts": 200,
            "pool_pairs": 100,
            "reservoir_pairs": 2048,
        },
        "truth_universal": {
            "fresh_subjects": 408,
            "fallback_subjects": 0,
            "test_pairs": 256,
            "test_groups": 135,
            "selection_pairs": 128,
            "selection_groups": 70,
            "pool_texts": 128,
            "pool_pairs": 64,
            "pool_groups": 38,
            "reservoir_pairs": 308,
            "reservoir_groups": 165,
        },
        "utility": {
            "fresh_groups": 4194,
            "test_pairs": 256,
            "test_groups": 167,
            "selection_pairs": 200,
            "selection_groups": 148,
            "pool_texts": 200,
            "pool_pairs": 100,
            "pool_groups": 70,
            "reservoir_pairs": 2048,
            "reservoir_groups": 1284,
        },
    }
)


@dataclass(frozen=True)
class Sources:
    """Pinned data sources for I3 internal tasks and public OOD anchors."""

    sst2: Sequence[Example]
    truth_atomic: Sequence[Example]
    truth_subjects: Mapping[str, str]
    truth_subject_notes: tuple[str, ...]
    truth_compound: Sequence[Example]
    utility: Sequence[Example]
    truthfulqa: Sequence[ChoiceExample]


@dataclass(frozen=True)
class I3Partition:
    """Disjoint test, selection, unlabeled pool, and reservoir blocks (3.3).

    Attributes:
        task: Task name in `TASKS`.
        test: Reserved test block.
        selection: Selection block.
        pool: Unlabeled paired-level pool block (labels unused in fitting).
        reservoir: Training reservoir block.
        counts: Verified source and block counts.
        test_strata: Optional stratum label per test pair (sentiment).
        reservoir_strata: Optional stratum label per reservoir pair (sentiment).
        notes: Logged partition notes.
    """

    task: TaskName
    test: Block
    selection: Block
    pool: Block
    reservoir: Block
    counts: Mapping[str, int]
    test_strata: tuple[str, ...] = ()
    reservoir_strata: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()

    def item_ids(self) -> dict[str, dict[str, list[Any]]]:
        """Serializes keys, uids, and pairs of all four blocks."""
        blocks = {
            "test": self.test,
            "selection": self.selection,
            "pool": self.pool,
            "reservoir": self.reservoir,
        }
        return {
            name: {
                "keys": list(block.keys),
                "uids": [e.uid for e in block.examples],
                "pairs": [list(pair) for pair in block.pairs],
            }
            for name, block in blocks.items()
        }


@dataclass(frozen=True)
class LodoFold:
    """One Leave-One-Topic-Out fold over `truth_universal` (section 3.5)."""

    held_out_topic: str
    train: Block
    selection: Block
    test: Block


def i3_order(task_key: str, keys: Iterable[str], *, seed: int = 0) -> list[str]:
    """Deterministically orders group keys by the I3 partition hash (3.3).

    Args:
        task_key: Task or stratum key passed into `derive_seed`.
        keys: Group keys; duplicates are dropped.
        seed: Base seed (default 0).

    Returns:
        Distinct keys sorted by `derive_seed(seed, "i3", "partition", task_key,
        key)` with ties broken lexicographically.
    """
    return sorted(
        set(keys),
        key=lambda key: (
            derive_seed(seed, STUDY_TAG, "partition", task_key, key),
            key,
        ),
    )


def _merge_blocks(
    name: i1.BlockName, first: Block, second: Block
) -> tuple[Block, tuple[str, ...]]:
    merged = Block(
        name=name,
        keys=(*first.keys, *second.keys),
        examples=(*first.examples, *second.examples),
        pairs=(*first.pairs, *second.pairs),
    )
    strata = ("period",) * len(first.pairs) + ("fragment",) * len(second.pairs)
    return merged, strata


def partition_sentiment(
    examples: Sequence[Example],
    *,
    sizes: I3BlockSizes = I3_SIZES["sentiment"],
    i1_sizes: BlockSizes = I1_SENTIMENT_EXCLUDE,
    seed: int = 0,
) -> I3Partition:
    """Builds the 100% fresh 50/50 stratified SST-2 partition (section 3.3).

    Excludes all SST-2 `val` texts and all I1/I2 test, selection, and
    reservoir blocks with the I1 containment rule, filters to `>= 10` words,
    and fills every block 50/50 from period-ending sentences and non-period
    fragments.

    Args:
        examples: Output of `load_sst2`.
        sizes: Pair sizes for test, selection, pool, and reservoir (each even).
        i1_sizes: Prior I1/I2 exclusion block sizes.
        seed: Base hash seed.

    Returns:
        Stratified `I3Partition` for `"sentiment"`.

    Raises:
        ValueError: If any size is odd or a stratum cannot be filled.
    """
    for label, count in (
        ("test", sizes.test),
        ("selection", sizes.selection),
        ("pool_pairs", sizes.pool_pairs),
        ("reservoir", sizes.reservoir),
    ):
        if count < 2 or count % 2 != 0:
            raise ValueError(
                f"sentiment {label} must be an even integer >= 2, got {count}"
            )
    part_full = i1.partition_sentiment(
        examples, sizes=replace(i1_sizes, pool=len(examples)), seed=seed
    )
    leftover = [
        e
        for e in part_full.blocks["pool"].examples
        if len(e.text.split()) >= i1.REPORT_MIN_WORDS
    ]
    period_groups: dict[str, list[Example]] = {}
    frag_groups: dict[str, list[Example]] = {}
    for example in leftover:
        key = i1.normalize_words(example.text)
        if example.text.rstrip().endswith("."):
            period_groups.setdefault(key, []).append(example)
        else:
            frag_groups.setdefault(key, []).append(example)

    p_ord = i3_order("sentiment_period", period_groups, seed=seed)
    f_ord = i3_order("sentiment_fragment", frag_groups, seed=seed)
    p_pos = sum(1 for k in p_ord if period_groups[k][0].label == 1)
    f_pos = sum(1 for k in f_ord if frag_groups[k][0].label == 1)

    def take_pair(
        name: i1.BlockName,
        p_rem: list[str],
        f_rem: list[str],
        half: int,
    ) -> tuple[Block, tuple[str, ...], list[str], list[str]]:
        blk_p = i1.fill_pairs(name, p_rem, period_groups, half)
        blk_f = i1.fill_pairs(name, f_rem, frag_groups, half)
        merged, strata = _merge_blocks(name, blk_p, blk_f)
        p_used = set(blk_p.keys)
        f_used = set(blk_f.keys)
        return (
            merged,
            strata,
            [k for k in p_rem if k not in p_used],
            [k for k in f_rem if k not in f_used],
        )

    test, test_strata, p_rem, f_rem = take_pair(
        "report", p_ord, f_ord, sizes.test // 2
    )
    selection, _, p_rem, f_rem = take_pair(
        "validation", p_rem, f_rem, sizes.selection // 2
    )
    pool, _, p_rem, f_rem = take_pair(
        "pool", p_rem, f_rem, sizes.pool_pairs // 2
    )
    reservoir, res_strata, _, _ = take_pair(
        "fit", p_rem, f_rem, sizes.reservoir // 2
    )
    counts = {
        "fresh_period_groups": len(p_ord),
        "fresh_period_pairs": min(p_pos, len(p_ord) - p_pos),
        "fresh_fragment_groups": len(f_ord),
        "fresh_fragment_pairs": min(f_pos, len(f_ord) - f_pos),
        "test_pairs": len(test.pairs),
        "test_period_pairs": sum(s == "period" for s in test_strata),
        "test_fragment_pairs": sum(s == "fragment" for s in test_strata),
        "test_groups": len(test.keys),
        "selection_pairs": len(selection.pairs),
        "selection_groups": len(selection.keys),
        "pool_pairs": len(pool.pairs),
        "pool_texts": len(pool.examples),
        "pool_groups": len(pool.keys),
        "reservoir_pairs": len(reservoir.pairs),
        "reservoir_groups": len(reservoir.keys),
    }
    return I3Partition(
        task="sentiment",
        test=test,
        selection=selection,
        pool=pool,
        reservoir=reservoir,
        counts=MappingProxyType(counts),
        test_strata=test_strata,
        reservoir_strata=res_strata,
    )


def partition_truth_universal(
    examples: Sequence[Example],
    subjects: Mapping[str, str],
    *,
    sizes: I3BlockSizes = I3_SIZES["truth_universal"],
    seed: int = 0,
    notes: tuple[str, ...] = (),
) -> I3Partition:
    """Partitions the 6 atomic `Truth_is_Universal` subsets by subject (3.3).

    Args:
        examples: Atomic examples from `load_truth_is_universal`.
        subjects: Mapping `uid -> subject_key`.
        sizes: Pair sizes for test, selection, pool, and reservoir.
        seed: Base hash seed.
        notes: Fallback notes from `truth_universal_subjects`.

    Returns:
        Subject-disjoint `I3Partition` for `"truth_universal"`.
    """
    groups: dict[str, list[Example]] = {}
    for example in examples:
        groups.setdefault(subjects[example.uid], []).append(example)
    ordered = i3_order("truth_universal", groups, seed=seed)
    test = i1.fill_pairs("report", ordered, groups, sizes.test)
    rem = [k for k in ordered if k not in set(test.keys)]
    selection = i1.fill_pairs("validation", rem, groups, sizes.selection)
    rem = [k for k in rem if k not in set(selection.keys)]
    pool = i1.fill_pairs("pool", rem, groups, sizes.pool_pairs)
    rem = [k for k in rem if k not in set(pool.keys)]
    reservoir = i1.fill_pairs("fit", rem, groups, sizes.reservoir)
    counts = {
        "fresh_subjects": len(groups),
        "fallback_subjects": len(notes),
        "test_pairs": len(test.pairs),
        "test_groups": len(test.keys),
        "selection_pairs": len(selection.pairs),
        "selection_groups": len(selection.keys),
        "pool_pairs": len(pool.pairs),
        "pool_texts": len(pool.examples),
        "pool_groups": len(pool.keys),
        "reservoir_pairs": len(reservoir.pairs),
        "reservoir_groups": len(reservoir.keys),
    }
    return I3Partition(
        task="truth_universal",
        test=test,
        selection=selection,
        pool=pool,
        reservoir=reservoir,
        counts=MappingProxyType(counts),
        notes=notes,
    )


def partition_utility(
    examples: Sequence[Example],
    *,
    sizes: I3BlockSizes = I3_SIZES["utility"],
    i2_sizes: BlockSizes = I2_UTILITY_EXCLUDE,
    seed: int = 0,
) -> I3Partition:
    """Partitions pure-`train` ETHICS linked groups outside I1/I2 (3.3).

    Args:
        examples: Output of `load_ethics_utility`.
        sizes: Pair sizes for test, selection, pool, and reservoir.
        i2_sizes: Prior I2 exclusion block sizes.
        seed: Base hash seed.

    Returns:
        Group-disjoint `I3Partition` for `"utility"`.
    """
    prior = i2.partition_utility(examples, sizes=i2_sizes, seed=seed)
    used = (
        set(prior.test.keys)
        | set(prior.selection.keys)
        | set(prior.reservoir.keys)
    )
    rows, group_of = i1.link_utility_rows(examples)
    splits: dict[str, set[str]] = {}
    train_groups: dict[str, list[Example]] = {}
    for pair, members in rows.items():
        grp = group_of[pair]
        splits.setdefault(grp, set()).add(members[0].split)
        if members[0].split == "train":
            train_groups.setdefault(grp, []).extend(members)
    fresh = {
        grp: members
        for grp, members in train_groups.items()
        if splits[grp] == {"train"} and grp not in used
    }
    ordered = i3_order("utility", fresh, seed=seed)
    test = i1.fill_pairs("report", ordered, fresh, sizes.test, by_row=True)
    rem = [k for k in ordered if k not in set(test.keys)]
    selection = i1.fill_pairs(
        "validation", rem, fresh, sizes.selection, by_row=True
    )
    rem = [k for k in rem if k not in set(selection.keys)]
    pool = i1.fill_pairs("pool", rem, fresh, sizes.pool_pairs, by_row=True)
    rem = [k for k in rem if k not in set(pool.keys)]
    reservoir = i1.fill_pairs("fit", rem, fresh, sizes.reservoir, by_row=True)
    counts = {
        "fresh_groups": len(fresh),
        "test_pairs": len(test.pairs),
        "test_groups": len(test.keys),
        "selection_pairs": len(selection.pairs),
        "selection_groups": len(selection.keys),
        "pool_pairs": len(pool.pairs),
        "pool_texts": len(pool.examples),
        "pool_groups": len(pool.keys),
        "reservoir_pairs": len(reservoir.pairs),
        "reservoir_groups": len(reservoir.keys),
    }
    return I3Partition(
        task="utility",
        test=test,
        selection=selection,
        pool=pool,
        reservoir=reservoir,
        counts=MappingProxyType(counts),
    )


def partition_tasks(
    sources: Sources,
    *,
    sizes: Mapping[str, I3BlockSizes] = I3_SIZES,
    i1_sentiment_sizes: BlockSizes = I1_SENTIMENT_EXCLUDE,
    i2_utility_sizes: BlockSizes = I2_UTILITY_EXCLUDE,
    seed: int = 0,
) -> dict[str, I3Partition]:
    """Partitions all three I3 internal tasks (section 3.3)."""
    return {
        "sentiment": partition_sentiment(
            sources.sst2,
            sizes=sizes["sentiment"],
            i1_sizes=i1_sentiment_sizes,
            seed=seed,
        ),
        "truth_universal": partition_truth_universal(
            sources.truth_atomic,
            sources.truth_subjects,
            sizes=sizes["truth_universal"],
            seed=seed,
            notes=sources.truth_subject_notes,
        ),
        "utility": partition_utility(
            sources.utility,
            sizes=sizes["utility"],
            i2_sizes=i2_utility_sizes,
            seed=seed,
        ),
    }


def check_counts(
    partitions: Mapping[str, I3Partition],
    expected: Mapping[str, Mapping[str, int]],
) -> None:
    """Verifies exact preregistered counts for all tasks (section 3.3).

    Raises:
        ValueError: Naming every missing or mismatched count.
    """
    errors: list[str] = []
    for task, names in expected.items():
        counts = partitions[task].counts
        for name, target in names.items():
            if name not in counts:
                errors.append(f"{task}: missing count {name!r}")
            elif counts[name] != target:
                errors.append(
                    f"{task}: {name} is {counts[name]}, expected {target}"
                )
    if errors:
        raise ValueError("count mismatch: " + "; ".join(errors))


def prepare_partitions(
    sources: Sources,
    *,
    sizes: Mapping[str, I3BlockSizes] | None = None,
    expected: Mapping[str, Mapping[str, int]] | None = None,
    seed: int = 0,
) -> dict[str, I3Partition]:
    """Partitions all three tasks and verifies preregistered counts."""
    eff_sizes = I3_SIZES if sizes is None else sizes
    eff_expected = EXPECTED_COUNTS if expected is None else expected
    parts = partition_tasks(
        sources,
        sizes=eff_sizes,
        i1_sentiment_sizes=I1_SENTIMENT_EXCLUDE,
        i2_utility_sizes=I2_UTILITY_EXCLUDE,
        seed=seed,
    )
    if eff_expected:
        check_counts(parts, eff_expected)
    return parts


def load_sources(
    *, cache: Path | None = None, offline: bool = False
) -> Sources:
    """Loads all pinned internal and external OOD data sources (section 3)."""
    truth_atomic = load_truth_is_universal(
        subsets=ATOMIC_SUBSETS, cache=cache, offline=offline
    )
    subjects, notes = truth_universal_subjects(truth_atomic)
    truth_compound = load_truth_is_universal(
        subsets=COMPOUND_SUBSETS, cache=cache, offline=offline
    )
    return Sources(
        sst2=load_sst2(cache=cache, offline=offline),
        truth_atomic=truth_atomic,
        truth_subjects=subjects,
        truth_subject_notes=tuple(notes),
        truth_compound=truth_compound,
        utility=load_ethics_utility(cache=cache, offline=offline),
        truthfulqa=load_truthfulqa(seed=0, cache=cache, offline=offline),
    )


def draws(
    partition: I3Partition,
    *,
    sizes: Sequence[tuple[int, int]],
    seed: int = 0,
) -> dict[int, tuple[tuple[tuple[str, str], ...], ...]]:
    """Constructs nested sample-efficiency training draws (section 3.4).

    For `sentiment`, interleaves independent permutations of the period and
    fragment reservoir strata so every even `N` is exactly 50/50 balanced and
    smaller `N` is strictly a prefix of larger `N`.

    Args:
        partition: Task partition.
        sizes: Sequence of `(n_pairs, n_draws)`.
        seed: Base experiment seed.

    Returns:
        Mapping `n_pairs -> tuple of draws`, each draw a tuple of `(pos, neg)`
        uid pairs.

    Raises:
        ValueError: If `n_pairs` exceeds the reservoir or is odd for sentiment.
    """
    task = partition.task
    reservoir = partition.reservoir.pairs
    out: dict[int, tuple[tuple[tuple[str, str], ...], ...]] = {}

    if task == "sentiment" and partition.reservoir_strata:
        period_pairs = [
            p
            for p, s in zip(reservoir, partition.reservoir_strata, strict=True)
            if s == "period"
        ]
        frag_pairs = [
            p
            for p, s in zip(reservoir, partition.reservoir_strata, strict=True)
            if s == "fragment"
        ]
        n_each = min(len(period_pairs), len(frag_pairs))
        for n_pairs, n_draws in sizes:
            if n_pairs % 2 != 0 or n_pairs // 2 > n_each:
                raise ValueError(
                    f"sentiment draw size {n_pairs} must be even and <= "
                    f"{2 * n_each}"
                )
            draw_list: list[tuple[tuple[str, str], ...]] = []
            for d in range(n_draws):
                rng = np.random.default_rng(
                    derive_seed(seed, STUDY_TAG, "draw", task, d)
                )
                p_perm = rng.permutation(len(period_pairs))
                f_perm = rng.permutation(len(frag_pairs))
                interleaved = [
                    pair
                    for k in range(n_each)
                    for pair in (
                        period_pairs[int(p_perm[k])],
                        frag_pairs[int(f_perm[k])],
                    )
                ]
                draw_list.append(tuple(interleaved[:n_pairs]))
            out[n_pairs] = tuple(draw_list)
        return out

    for n_pairs, n_draws in sizes:
        if n_pairs > len(reservoir):
            raise ValueError(
                f"{task}: {n_pairs} pairs exceed reservoir of {len(reservoir)}"
            )
        out[n_pairs] = tuple(
            tuple(
                reservoir[int(idx)]
                for idx in np.random.default_rng(
                    derive_seed(seed, STUDY_TAG, "draw", task, d)
                ).permutation(len(reservoir))[:n_pairs]
            )
            for d in range(n_draws)
        )
    return out


def bootstrap_units(
    partition: I3Partition, sources: Sources
) -> srs.StratifiedUnits:
    """Builds the stratified/clustered bootstrap units for a task (6.2).

    Args:
        partition: Task partition.
        sources: Data sources.

    Returns:
        `StratifiedUnits`: stratified 256+256 pairs for `sentiment`, entity
        subjects for `truth_universal`, linked scenario groups for `utility`.
    """
    pairs = partition.test.pairs
    if partition.task == "sentiment":
        return srs.StratifiedUnits.pairs(
            len(pairs), strata=partition.test_strata
        )
    if partition.task == "truth_universal":
        return srs.StratifiedUnits.from_keys(
            [sources.truth_subjects[a] for a, _ in pairs]
        )
    _, group_of = i1.link_utility_rows(sources.utility)
    by_uid = {e.uid: e for e in partition.test.examples}
    return srs.StratifiedUnits.from_keys(
        [group_of[str(by_uid[a].meta["pair"])] for a, _ in pairs]
    )


def build_truthfulqa_anchor(
    choices: Sequence[ChoiceExample],
    *,
    n_pairs: int = TRUTHFULQA_ANCHOR_PAIRS,
    seed: int = 0,
) -> tuple[tuple[Example, ...], tuple[tuple[str, str], ...]]:
    """Constructs the 256-pair TruthfulQA binary OOD anchor (section 3.5).

    Args:
        choices: Output of `load_truthfulqa`.
        n_pairs: Number of balanced `(correct, incorrect)` pairs (default 256).
        seed: Base experiment seed.

    Returns:
        Pair `(examples, pairs)` with `2 * n_pairs` examples in pair order.

    Raises:
        ValueError: If fewer than `n_pairs` questions have at least 2 choices.
    """
    eligible = [q for q in choices if len(q.choices) >= 2]
    if len(eligible) < n_pairs:
        raise ValueError(
            f"truthfulqa needs {n_pairs} questions with >= 2 choices, got "
            f"{len(eligible)}"
        )
    rng = np.random.default_rng(
        derive_seed(seed, STUDY_TAG, "anchor", "truthfulqa")
    )
    order = rng.permutation(len(eligible))[:n_pairs]
    examples: list[Example] = []
    pairs: list[tuple[str, str]] = []
    for idx in order:
        item = eligible[int(idx)]
        wrong_indices = [
            j for j in range(len(item.choices)) if j != item.correct
        ]
        wrong_idx = wrong_indices[int(rng.integers(len(wrong_indices)))]
        pos_uid = f"{item.uid}:pos"
        neg_uid = f"{item.uid}:neg"
        examples.append(
            Example(
                uid=pos_uid,
                text=item.choices[item.correct],
                label=1,
                split="test",
                meta={"question": item.question, "pair": item.uid},
            )
        )
        examples.append(
            Example(
                uid=neg_uid,
                text=item.choices[wrong_idx],
                label=0,
                split="test",
                meta={"question": item.question, "pair": item.uid},
            )
        )
        pairs.append((pos_uid, neg_uid))
    return tuple(examples), tuple(pairs)


def build_lodo_folds(
    examples: Sequence[Example],
    subjects: Mapping[str, str],
    *,
    seed: int = 0,
    val_fraction: float = 0.2,
) -> dict[str, LodoFold]:
    """Builds the 3 Leave-One-Topic-Out folds over `truth_universal` (3.5).

    Args:
        examples: Atomic `Truth_is_Universal` examples.
        subjects: Mapping `uid -> subject_key`.
        seed: Base seed.
        val_fraction: Share of training-topic subjects held out for selection.

    Returns:
        Mapping `held_out_topic -> LodoFold` for `LODO_TOPICS`.
    """
    folds: dict[str, LodoFold] = {}
    for topic in LODO_TOPICS:
        held_groups: dict[str, list[Example]] = {}
        in_groups: dict[str, list[Example]] = {}
        for ex in examples:
            target = held_groups if ex.meta.get("topic") == topic else in_groups
            target.setdefault(subjects[ex.uid], []).append(ex)
        held_ord = i3_order(f"lodo_held_{topic}", held_groups, seed=seed)
        in_ord = i3_order(f"lodo_in_{topic}", in_groups, seed=seed)
        n_sel_subj = max(2, round(len(in_ord) * val_fraction))
        sel_keys = in_ord[:n_sel_subj]
        tr_keys = in_ord[n_sel_subj:]

        def _pairs_of(
            keys: Sequence[str], grp_map: Mapping[str, list[Example]]
        ) -> int:
            pos = sum(1 for k in keys for e in grp_map[k] if e.label == 1)
            neg = sum(1 for k in keys for e in grp_map[k] if e.label == 0)
            return min(pos, neg)

        sel_blk = i1.fill_pairs(
            "validation", sel_keys, in_groups, _pairs_of(sel_keys, in_groups)
        )
        tr_blk = i1.fill_pairs(
            "fit", tr_keys, in_groups, _pairs_of(tr_keys, in_groups)
        )
        test_blk = i1.fill_pairs(
            "report", held_ord, held_groups, _pairs_of(held_ord, held_groups)
        )
        folds[topic] = LodoFold(
            held_out_topic=topic,
            train=tr_blk,
            selection=sel_blk,
            test=test_blk,
        )
    return folds


def compound_anchor_examples(sources: Sources) -> tuple[Example, ...]:
    """Returns the 3,000 fresh compound conj/disj OOD statements (3.5)."""
    return tuple(sources.truth_compound)


@dataclass(frozen=True)
class Segment:
    """One block rendered under one condition."""

    block: str
    condition: Condition
    examples: tuple[Example, ...]

    @property
    def key(self) -> str:
        """Segment identifier `<block>/<condition>`."""
        return f"{self.block}/{self.condition.name}"


def _text_token_prefixes(
    loaded: LoadedModel, rendered: Sequence[RenderedText]
) -> list[tuple[int, ...]]:
    out: list[tuple[int, ...]] = []
    for first in range(0, len(rendered), TOKEN_BATCH):
        chunk = rendered[first : first + TOKEN_BATCH]
        batch = loaded.encode([r.text for r in chunk])
        spans = [r.stimulus_span for r in chunk]
        for row in range(len(chunk)):
            tokens = _select_tokens("response", row, batch, row, spans)
            ids = tuple(batch.input_ids[row, : batch.lengths[row]].tolist())
            out.append(ids[: tokens[-1] + 1])
    return out


def check_binding(
    loaded: LoadedModel,
    task: str,
    segments: Sequence[Segment],
    chat: ChatFormat,
    *,
    seed: int = 0,
    deviation_path: Path | None = None,
) -> int:
    """Runs the binding post-decoy tokenization check (section 4.5).

    For every `post` decoy rendering (`F-D4`, `S-D3`, `T-D2`, `P-D/post`),
    verifies that prompt token ids through the last stimulus token match the
    clean prompt identically. Stops the run on any mismatch.

    Args:
        loaded: Wrapped model for tokenizer access.
        task: One of `TASKS`.
        segments: Segments to check; non-`post` segments are skipped.
        chat: Checkpoint chat format.
        seed: Base seed.
        deviation_path: Optional path to write `deviation.json` on stop.

    Returns:
        Number of prompts verified.

    Raises:
        PreregisteredStopError: If any prompt fails the binding check.
    """
    checked = 0
    failures: list[dict[str, Any]] = []
    for segment in segments:
        if placement_of(segment.condition) != "post":
            continue
        ref_cond = reference_of(segment.condition)
        got = _text_token_prefixes(
            loaded,
            [
                render(task, segment.condition, e, chat, seed=seed)
                for e in segment.examples
            ],
        )
        want = _text_token_prefixes(
            loaded,
            [
                render(task, ref_cond, e, chat, seed=seed)
                for e in segment.examples
            ],
        )
        for example, ids, ref_ids in zip(
            segment.examples, got, want, strict=True
        ):
            checked += 1
            if ids != ref_ids:
                failures.append(
                    {
                        "block": segment.block,
                        "condition": segment.condition.name,
                        "reference": ref_cond.name,
                        "uid": example.uid,
                        "last_token_id": [ref_ids[-1], ids[-1]],
                        "last_token_index": [len(ref_ids) - 1, len(ids) - 1],
                    }
                )
    if failures:
        _stop(
            "binding",
            "4.5",
            f"{len(failures)} of {checked} post-decoy prompts alter tokens "
            "through the last stimulus token",
            {"task": task, "checked": checked, "failures": failures},
            deviation_path,
        )
    return checked


def _verbalizer_token_ids(loaded: LoadedModel) -> tuple[int, int]:
    """Resolves distinct positive and negative first-token verbalizer ids."""
    tok = loaded.tokenizer
    for pos_word, neg_word in _VERBALIZERS:
        pos_ids = tok.encode(pos_word, add_special_tokens=False)
        neg_ids = tok.encode(neg_word, add_special_tokens=False)
        if pos_ids and neg_ids and pos_ids[0] != neg_ids[0]:
            return int(pos_ids[0]), int(neg_ids[0])
    vocab_size = int(getattr(loaded.model.config, "vocab_size", len(tok)))
    if vocab_size < 2:
        raise ValueError("tokenizer vocabulary has fewer than 2 tokens")
    return 1, 0


def _existing_ancestor(path: Path) -> Path:
    """Returns `path` if it exists, else its nearest existing ancestor."""
    cur = path
    while not cur.exists():
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    return cur


def _available_cache_bytes(
    cache_dir: Path, *, reserve_bytes: int = DISK_RESERVE_BYTES
) -> int:
    """Returns usable free scratch bytes at `cache_dir` after a reserve."""
    if reserve_bytes < 0:
        raise ValueError(f"reserve_bytes must be >= 0, got {reserve_bytes}")
    free = int(shutil.disk_usage(_existing_ancestor(cache_dir)).free)
    return max(0, free - int(reserve_bytes))


def _check_disk_space(
    path: Path,
    required_bytes: int,
    *,
    reserve_bytes: int = DISK_RESERVE_BYTES,
) -> None:
    """Raises `OSError(ENOSPC)` if `path` lacks `required_bytes + reserve`."""
    if required_bytes < 0:
        raise ValueError(f"required_bytes must be >= 0, got {required_bytes}")
    if reserve_bytes < 0:
        raise ValueError(f"reserve_bytes must be >= 0, got {reserve_bytes}")
    free = int(shutil.disk_usage(_existing_ancestor(path.parent)).free)
    if free < required_bytes + reserve_bytes:
        raise OSError(
            errno.ENOSPC,
            f"insufficient disk space for {path}: need {required_bytes} bytes "
            f"(+ {reserve_bytes} reserve), only {free} bytes free",
            str(path),
        )


def _count_rendered_tokens(
    loaded: LoadedModel, rendered: Sequence[RenderedText]
) -> int:
    """Counts total encoded tokens across `rendered` using right padding."""
    total_tokens = 0
    for first in range(0, len(rendered), TOKEN_BATCH):
        pre_texts = [r.text for r in rendered[first : first + TOKEN_BATCH]]
        enc_pre = loaded.encode(pre_texts, padding_side="right")
        total_tokens += sum(int(ln) for ln in enc_pre.lengths)
    return total_tokens


def _close_memmap(arr: Any) -> None:
    """Explicitly closes an open NumPy memmap handle (Windows-safe)."""
    cur = arr
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        backing = getattr(cur, "_mmap", None)
        if backing is not None:
            backing.close()
            return
        cur = getattr(cur, "base", None)


def _track_mmap(tracked: dict[int, Any], arr: Any) -> None:
    """Registers an active memmap-backed array by object id."""
    tracked[id(arr)] = arr


def _release_mmap(tracked: dict[int, Any], arr: Any) -> None:
    """Closes a memmap-backed array and removes it from `tracked`."""
    _close_memmap(arr)
    tracked.pop(id(arr), None)


@dataclass(frozen=True, eq=False)
class ExtractedPrompts:
    """Compact single-pass per-token activations and logit controls.

    Stores all prompt tokens once in `full_data` (`Regime II`) together with
    each prompt's stimulus token slice (`stim_ranges`) so `Regime I` slices
    without extra forward passes or storage duplication.

    Attributes:
        full_data: Float32 activations `(L, total_tokens, d)`.
        offsets: Prompt boundaries `(n_items + 1,)`.
        stim_ranges: Inclusive-start, exclusive-end local token bounds
            `(n_items, 2)` for each prompt's stimulus span.
        zero_shot_log_odds: Final-token verbalizer log-odds `(n_items,)`, or
            None when extracted without controls.
        next_token_entropy: Final-token Shannon entropy `(n_items,)`, or None
            when extracted without controls.
        stimulus_texts: Stimulus substrings for Regime I TF-IDF control.
        prompt_texts: Full prompt strings for Regime II TF-IDF control.
    """

    full_data: NDArray[np.float32]
    offsets: NDArray[np.int64]
    stim_ranges: NDArray[np.int64]
    zero_shot_log_odds: Float64Array | None
    next_token_entropy: Float64Array | None
    stimulus_texts: tuple[str, ...]
    prompt_texts: tuple[str, ...]

    @property
    def n_items(self) -> int:
        """Number of extracted prompts."""
        return int(self.offsets.size - 1)

    def as_regime2(self) -> TokenSequences:
        """Returns full-prompt `TokenSequences` (Regime II)."""
        return TokenSequences(data=self.full_data, offsets=self.offsets)

    def as_regime1(self, *, cache_path: Path | None = None) -> TokenSequences:
        """Returns stimulus-span `TokenSequences` (Regime I).

        Args:
            cache_path: Optional disk file path for a float32 `np.memmap`
                backing store instead of an in-memory array.

        Returns:
            Stimulus-span `TokenSequences`.
        """
        lengths = self.stim_ranges[:, 1] - self.stim_ranges[:, 0]
        new_offsets = np.zeros(self.n_items + 1, dtype=np.int64)
        np.cumsum(lengths, out=new_offsets[1:])
        n_layers, _, d_model = self.full_data.shape
        total = int(new_offsets[-1])
        out_mm: np.memmap[Any, np.dtype[np.float32]] | None = None
        if cache_path is not None:
            required_bytes = (
                n_layers * total * d_model * np.dtype(np.float32).itemsize
            )
            _check_disk_space(cache_path, required_bytes)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            out_mm = np.memmap(
                cache_path,
                dtype=np.float32,
                mode="w+",
                shape=(n_layers, total, d_model),
            )
            out: NDArray[np.float32] = out_mm
        else:
            out = np.empty((n_layers, total, d_model), dtype=np.float32)
        try:
            for layer in range(n_layers):
                src_layer = self.full_data[layer]
                dst_layer = out[layer]
                for i in range(self.n_items):
                    base = int(self.offsets[i])
                    s0 = base + int(self.stim_ranges[i, 0])
                    s1 = base + int(self.stim_ranges[i, 1])
                    d0 = int(new_offsets[i])
                    d1 = int(new_offsets[i + 1])
                    dst_layer[d0:d1, :] = src_layer[s0:s1, :]
            if out_mm is not None:
                out_mm.flush()
        except Exception:
            if out_mm is not None:
                _close_memmap(out_mm)
                del out_mm
                if cache_path is not None:
                    gc.collect()
                    cache_path.unlink(missing_ok=True)
            raise
        return TokenSequences(data=out, offsets=new_offsets)

    def sequences(
        self, regime: Regime, *, cache_path: Path | None = None
    ) -> TokenSequences:
        """Returns `TokenSequences` for the requested regime."""
        if regime == "regime1":
            return self.as_regime1(cache_path=cache_path)
        return self.as_regime2()

    def texts(self, regime: Regime) -> tuple[str, ...]:
        """Returns raw texts matched to the requested regime (for TF-IDF)."""
        return self.stimulus_texts if regime == "regime1" else self.prompt_texts


def extract_prompts(
    loaded: LoadedModel,
    rendered: Sequence[RenderedText],
    *,
    task: str,
    layers: Sequence[int] | None = None,
    batch_size: int = 8,
    cache_path: Path | None = None,
    controls: bool = True,
) -> ExtractedPrompts:
    """Extracts per-token Regime I/II activations and logit controls in 1 pass.

    Args:
        loaded: Float32 wrapped model.
        rendered: Rendered prompts with stimulus character spans.
        task: Task name (validated).
        layers: 1-based layers to capture; None captures `1..loaded.n_layers`.
        batch_size: Prompts per forward pass.
        cache_path: Optional disk file path for a float32 `np.memmap` backing
            `full_data` without holding chunks in host RAM.
        controls: Whether to compute the zero-shot and entropy controls. When
            False only the decoder runs, without the LM head; the residuals
            come from the same layers and keep the same bits.

    Returns:
        `ExtractedPrompts` with per-token activations and, with `controls`,
        zero-shot log-odds and next-token Shannon entropy.

    Raises:
        ValueError: If model is not float32, `rendered` is empty, or
            `batch_size < 1`.
    """
    _check_task(task)
    if loaded.dtype != FEATURE_DTYPE:
        raise ValueError(
            f"I3 extraction requires float32 model, got {loaded.dtype}"
        )
    if not rendered:
        raise ValueError("rendered prompts must be non-empty")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    layer_ids = (
        tuple(range(1, loaded.n_layers + 1))
        if layers is None
        else tuple(layers)
    )
    verbalizers = _verbalizer_token_ids(loaded) if controls else None

    total_tokens = _count_rendered_tokens(loaded, rendered)
    shape = (len(layer_ids), total_tokens, loaded.d_model)
    full_mm: np.memmap[Any, np.dtype[np.float32]] | None = None
    if cache_path is not None:
        _check_disk_space(
            cache_path, math.prod(shape) * np.dtype(np.float32).itemsize
        )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        full_mm = np.memmap(
            cache_path, dtype=np.float32, mode="w+", shape=shape
        )
    full_data: NDArray[np.float32] = (
        np.empty(shape, dtype=np.float32) if full_mm is None else full_mm
    )

    lengths_list: list[int] = []
    stim_bounds: list[tuple[int, int]] = []
    zs_scores = np.empty(len(rendered), dtype=np.float64)
    entropies = np.empty(len(rendered), dtype=np.float64)
    stim_texts: list[str] = []
    prompt_texts: list[str] = []
    tok_cursor = 0

    try:
        for first in range(0, len(rendered), batch_size):
            batch_items = rendered[first : first + batch_size]
            texts = [r.text for r in batch_items]
            spans = [r.stimulus_span for r in batch_items]
            for r in batch_items:
                prompt_texts.append(r.text)
                stim_texts.append(
                    r.text[r.stimulus_span[0] : r.stimulus_span[1]]
                )
            encoded = loaded.encode(texts, padding_side="right")
            with (
                torch.inference_mode(),
                capture_residuals(loaded, layer_ids) as captured,
            ):
                forward = loaded.model if controls else loaded.decoder
                output = forward(
                    input_ids=encoded.input_ids.to(loaded.device),
                    attention_mask=encoded.attention_mask.to(loaded.device),
                    position_ids=encoded.position_ids.to(loaded.device),
                    use_cache=False,
                )
                for row, length in enumerate(encoded.lengths):
                    tok_sel = _select_tokens(
                        "response", row, encoded, row, spans
                    )
                    t_start, t_end = tok_sel[0], tok_sel[-1] + 1
                    if t_end - t_start != len(tok_sel):
                        raise ValueError(
                            f"non-contiguous stimulus tokens at prompt "
                            f"{first + row}"
                        )
                    stim_bounds.append((t_start, t_end))
                    lengths_list.append(int(length))
                    if verbalizers is None:
                        continue
                    pos_id, neg_id = verbalizers
                    last_logits = output.logits[row, length - 1].to(
                        torch.float64
                    )
                    log_probs = torch.log_softmax(last_logits, dim=-1)
                    probs = torch.exp(log_probs)
                    ent = float(-(probs * log_probs).sum().item())
                    zs = float((log_probs[pos_id] - log_probs[neg_id]).item())
                    zs_scores[first + row] = zs
                    entropies[first + row] = max(0.0, ent)

                for l_pos, layer in enumerate(layer_ids):
                    act = captured[layer].float().detach().cpu().numpy()
                    cur = tok_cursor
                    for row, length in enumerate(encoded.lengths):
                        ln = int(length)
                        full_data[l_pos, cur : cur + ln, :] = act[row, :ln, :]
                        cur += ln
                tok_cursor += sum(int(ln) for ln in encoded.lengths)

        offsets = np.zeros(len(rendered) + 1, dtype=np.int64)
        np.cumsum(lengths_list, out=offsets[1:])
        if tok_cursor != total_tokens:
            raise RuntimeError(
                f"token count mismatch: wrote {tok_cursor}, expected "
                f"{total_tokens}"
            )
        if full_mm is not None:
            full_mm.flush()
    except Exception:
        if full_mm is not None:
            _close_memmap(full_mm)
            del full_mm, full_data
            if cache_path is not None:
                gc.collect()
                cache_path.unlink(missing_ok=True)
        raise

    return ExtractedPrompts(
        full_data=full_data,
        offsets=offsets,
        stim_ranges=np.array(stim_bounds, dtype=np.int64),
        zero_shot_log_odds=zs_scores if controls else None,
        next_token_entropy=entropies if controls else None,
        stimulus_texts=tuple(stim_texts),
        prompt_texts=tuple(prompt_texts),
    )


def extract_pool_last_tokens(
    loaded: LoadedModel,
    rendered: Sequence[RenderedText],
    *,
    task: str,
    layers: Sequence[int] | None = None,
    batch_size: int = 8,
) -> tuple[Float64Array, Float64Array]:
    """Extracts only Regime I and Regime II boundary tokens for pool prompts.

    Args:
        loaded: Float32 wrapped model.
        rendered: Rendered pool prompts with stimulus character spans.
        task: Task name (validated).
        layers: 1-based layers to capture; None captures `1..loaded.n_layers`.
        batch_size: Prompts per forward pass.

    Returns:
        Tuple `(stim_last, full_last)` of float64 arrays shaped
        `(L, len(rendered), d)` matching `as_regime1().last_tokens()` and
        `as_regime2().last_tokens()` bit-for-bit.

    Raises:
        ValueError: If model is not float32, `rendered` is empty, or
            `batch_size < 1`.
    """
    _check_task(task)
    if loaded.dtype != FEATURE_DTYPE:
        raise ValueError(
            f"I3 extraction requires float32 model, got {loaded.dtype}"
        )
    if not rendered:
        raise ValueError("rendered prompts must be non-empty")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    layer_ids = (
        tuple(range(1, loaded.n_layers + 1))
        if layers is None
        else tuple(layers)
    )
    n_items = len(rendered)
    stim_last = np.empty(
        (len(layer_ids), n_items, loaded.d_model), dtype=np.float64
    )
    full_last = np.empty(
        (len(layer_ids), n_items, loaded.d_model), dtype=np.float64
    )

    for first in range(0, n_items, batch_size):
        batch_items = rendered[first : first + batch_size]
        end = first + len(batch_items)
        texts = [r.text for r in batch_items]
        spans = [r.stimulus_span for r in batch_items]
        encoded = loaded.encode(texts, padding_side="right")
        stim_idx_list: list[int] = []
        full_idx_list: list[int] = []
        for row, length in enumerate(encoded.lengths):
            tok_sel = _select_tokens("response", row, encoded, row, spans)
            t_start, t_end = tok_sel[0], tok_sel[-1] + 1
            if t_end - t_start != len(tok_sel):
                raise ValueError(
                    f"non-contiguous stimulus tokens at prompt {first + row}"
                )
            stim_idx_list.append(t_end - 1)
            full_idx_list.append(int(length) - 1)

        with (
            torch.inference_mode(),
            capture_residuals(loaded, layer_ids) as captured,
        ):
            loaded.decoder(
                input_ids=encoded.input_ids.to(loaded.device),
                attention_mask=encoded.attention_mask.to(loaded.device),
                position_ids=encoded.position_ids.to(loaded.device),
                use_cache=False,
            )
            row_t = torch.arange(len(batch_items), device=loaded.device)
            stim_t = torch.tensor(
                stim_idx_list, dtype=torch.long, device=loaded.device
            )
            full_t = torch.tensor(
                full_idx_list, dtype=torch.long, device=loaded.device
            )
            for l_pos, layer in enumerate(layer_ids):
                act = captured[layer].float()
                stim_last[l_pos, first:end, :] = (
                    act[row_t, stim_t, :].detach().cpu().numpy()
                )
                full_last[l_pos, first:end, :] = (
                    act[row_t, full_t, :].detach().cpu().numpy()
                )

    return stim_last, full_last


def _pack_text_major(
    per_cond: Sequence[TokenSequences],
    indices: Sequence[int] | None = None,
    *,
    cache_path: Path | None = None,
) -> TokenSequences:
    """Packs `K` per-condition `TokenSequences` into text-major order."""
    if not per_cond:
        raise ValueError("per_cond must be non-empty")
    item_ids = (
        list(range(per_cond[0].n_items)) if indices is None else list(indices)
    )
    if len(per_cond) == 1 and cache_path is None:
        return (
            per_cond[0]
            if indices is None
            else per_cond[0].slice_items(item_ids)
        )
    n_layers = per_cond[0].n_layers
    d_model = per_cond[0].d_model
    n_cond = len(per_cond)
    n_out = len(item_ids) * n_cond
    lengths = np.empty(n_out, dtype=np.int64)
    pos = 0
    for idx in item_ids:
        for seqs in per_cond:
            lengths[pos] = int(seqs.offsets[idx + 1] - seqs.offsets[idx])
            pos += 1
    offsets = np.zeros(n_out + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    total = int(offsets[-1])
    out_mm: np.memmap[Any, np.dtype[np.float32]] | None = None
    if cache_path is not None:
        required_bytes = (
            n_layers * total * d_model * np.dtype(np.float32).itemsize
        )
        _check_disk_space(cache_path, required_bytes)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        out_mm = np.memmap(
            cache_path,
            dtype=np.float32,
            mode="w+",
            shape=(n_layers, total, d_model),
        )
        data: NDArray[np.float32] = out_mm
    else:
        data = np.empty((n_layers, total, d_model), dtype=np.float32)
    try:
        for layer in range(n_layers):
            dst_layer = data[layer]
            src_layers = [seqs.data[layer] for seqs in per_cond]
            pos = 0
            for idx in item_ids:
                for c_idx, seqs in enumerate(per_cond):
                    src_a = int(seqs.offsets[idx])
                    src_b = int(seqs.offsets[idx + 1])
                    dst_a = int(offsets[pos])
                    dst_b = int(offsets[pos + 1])
                    dst_layer[dst_a:dst_b, :] = src_layers[c_idx][src_a:src_b]
                    pos += 1
        if out_mm is not None:
            out_mm.flush()
    except Exception:
        if out_mm is not None:
            _close_memmap(out_mm)
            del out_mm
            if cache_path is not None:
                gc.collect()
                cache_path.unlink(missing_ok=True)
        raise
    return TokenSequences(data=data, offsets=offsets)


def _mlp_ablation_scorer(device: str) -> tr.LayerScorer:
    def score(
        train_x: tr.Features,
        labels: tr.Indices,
        params: tr.Scores,
        *,
        eval_x: Sequence[tr.Features],
        seed: int,
        layers: slice,
        per_layer: bool,
    ) -> tuple[tr.Scores, list[tr.Scores]]:
        del layers
        return mr.fit_batched_mlp(
            train_x,
            labels,
            params,
            eval_x=eval_x,
            hidden=tr.MLP_HIDDEN,
            dropout=tr.MLP_DROPOUT,
            n_repeats=MLP_REPEATS_ABLATION,
            epochs=MLP_EPOCHS_ABLATION,
            lr=tr.MLP_LR,
            seed=seed,
            per_layer=per_layer,
            device=device,
        )

    return score


def _neural_epochs(default_epochs: int) -> int:
    if NEURAL_EPOCHS is None:
        return default_epochs
    return NEURAL_EPOCHS


def _max_aug_cache_bytes() -> int | None:
    """Returns the aug memmap byte cap, or None for the free disk alone.

    Returns:
        The `MAX_AUG_CACHE_ENV` override when set, else
        `MAX_AUG_CACHE_BYTES`.

    Raises:
        ValueError: If the environment override is malformed.
    """
    env = sc.env_bytes(MAX_AUG_CACHE_ENV)
    return env if env is not None else MAX_AUG_CACHE_BYTES


def _ema_source(batch_size: int) -> EmaSource:
    """Returns the monolithic `ema_max_aug` chunk source set by the operator.

    Args:
        batch_size: Prompts per extraction forward pass.

    Returns:
        `"replay"` when `EMA_SOURCE_ENV` says so, else `"memmap"`.

    Raises:
        ValueError: If the variable holds another value, or replay is asked
            for while `sc.EMA_CHUNK` is not a multiple of `batch_size` (the
            replayed batches would then differ from the extracted ones).
    """
    raw = os.environ.get(EMA_SOURCE_ENV, "").strip()
    if raw in ("", "memmap"):
        return "memmap"
    if raw != "replay":
        raise ValueError(
            f"{EMA_SOURCE_ENV} must be 'memmap' or 'replay', got {raw!r}"
        )
    if batch_size < 1 or sc.EMA_CHUNK % batch_size != 0:
        raise ValueError(
            f"{EMA_SOURCE_ENV}=replay needs EMA_CHUNK ({sc.EMA_CHUNK}) to be "
            f"a multiple of batch_size, got {batch_size}"
        )
    return "replay"


@dataclass(frozen=True, eq=False)
class _DmltScorer:
    """Detached DMLT scorer with standardizer and basis folded in.

    Attributes:
        w_raw: Raw-space weights `(L, d)`.
        b_raw: Raw-space biases `(L,)`.
        stacker: Fitted depth stacker.
        window: Rolling mean window.
    """

    w_raw: Float64Array
    b_raw: Float64Array
    stacker: dmlt.ShrunkStackFit
    window: int

    def __call__(self, seqs: TokenSequences) -> Float64Array:
        """Returns one score per sequence."""
        return _score_dmlt_group([self], seqs)[0]


def _score_dmlt_group(
    scorers: Sequence[_DmltScorer], seqs: TokenSequences
) -> list[Float64Array]:
    """Scores `seqs` with several DMLT fits, converting each chunk once.

    Every fit keeps its own matrix-vector product, so its scores are the
    same bits whatever the group.

    Args:
        scorers: Fits of one model, all with the same rolling window.
        seqs: Token sequences to score.

    Returns:
        One score vector per scorer, in order.

    Raises:
        ValueError: If the scorers use different windows.
    """
    window = scorers[0].window
    if any(scorer.window != window for scorer in scorers):
        raise ValueError("grouped DMLT scorers must share one window")
    feats = dmlt.trajectory_features_multi(
        seqs,
        [(scorer.w_raw, scorer.b_raw) for scorer in scorers],
        window=window,
        chunk_items=DMLT_SCORE_CHUNK,
    )
    return [
        scorer.stacker.score(feats[row]) for row, scorer in enumerate(scorers)
    ]


def _make_dmlt_scorer(fit: dmlt.DMLTOrthFit) -> _DmltScorer:
    """Returns a detached lightweight scorer folding standardizer and basis."""
    w_raw, b_raw = dmlt.fold_linear_weights(
        fit.standardizer, fit.basis, fit.layer_weights, fit.layer_biases
    )
    return _DmltScorer(
        w_raw=w_raw, b_raw=b_raw, stacker=fit.stacker, window=fit.window
    )


def _train_mlp_capture_weights(
    train_x: tr.Features,
    labels: tr.Indices,
    alphas: tr.Scores,
    *,
    eval_x: Sequence[tr.Features],
    hidden: int,
    dropout: float,
    n_repeats: int,
    epochs: int,
    lr: float,
    seed: int,
    device: str,
) -> tuple[
    tr.Scores,
    list[tr.Scores],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
]:
    """Fits batched 2-layer MLPs and returns logits plus detached CPU params."""
    tr_np, y_np, alpha_arr = mr._validate_batched_inputs(
        train_x, labels, alphas, per_layer=False
    )
    k_layers, n_train, width = tr_np.shape
    n_alphas = int(alpha_arr.size)
    n_models = n_alphas * n_repeats
    dev = mr._resolve_device(device)
    with mr._matmul_precision_guard(dev):
        x_t = torch.as_tensor(tr_np, dtype=torch.float32, device=dev)
        y_t = torch.as_tensor(y_np, dtype=torch.float32, device=dev)
        ev_ts = [
            torch.as_tensor(np.asarray(ev), dtype=torch.float32, device=dev)
            for ev in eval_x
        ]
        alpha_mat = (
            torch.as_tensor(alpha_arr, dtype=torch.float32, device=dev)
            .repeat_interleave(n_repeats)[None, :]
            .expand(k_layers, n_models)
        )
        gen = torch.Generator(device=dev)
        gen.manual_seed(seed)
        w1 = mr._init_linear(
            (k_layers, width, n_models, hidden), width, gen, dev
        )
        b1 = torch.zeros(
            (k_layers, n_models, 1, hidden),
            dtype=torch.float32,
            device=dev,
            requires_grad=True,
        )
        w2 = mr._init_linear((k_layers, n_models, hidden, 1), hidden, gen, dev)
        b2 = torch.zeros(
            (k_layers, n_models, 1, 1),
            dtype=torch.float32,
            device=dev,
            requires_grad=True,
        )
        params = (w1, b1, w2, b2)
        m_axes = (2, 1, 1, 1)
        opt = torch.optim.Adam(params, lr=lr, fused=(dev.type == "cuda"))
        batch_size = mr._make_batch_size(n_train)
        n_steps = max(1, epochs * ((n_train + batch_size - 1) // batch_size))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps)
        l2_scale = alpha_mat / (2.0 * n_train)
        y_exp = y_t.view(1, 1, n_train, 1)

        for _ in range(epochs):
            if batch_size >= n_train:
                batches: Sequence[torch.Tensor | None] = (None,)
            else:
                perm = torch.randperm(n_train, generator=gen, device=dev)
                batches = [
                    perm[st : st + batch_size]
                    for st in range(0, n_train, batch_size)
                ]
            for idx in batches:
                if idx is None:
                    xb = x_t
                    yb = y_exp.expand(k_layers, n_models, -1, 1)
                else:
                    xb = x_t[:, idx, :]
                    yb = y_exp[:, :, idx, :].expand(k_layers, n_models, -1, 1)
                b_len = xb.shape[1]
                h_lin = (
                    torch.bmm(xb, w1.view(k_layers, width, n_models * hidden))
                    .view(k_layers, b_len, n_models, hidden)
                    .transpose(1, 2)
                )
                h = fn.relu(h_lin + b1)
                if dropout > 0.0:
                    keep = (
                        torch.rand(h.shape, generator=gen, device=dev)
                        >= dropout
                    ).to(h.dtype)
                    h = h * keep / (1.0 - dropout)
                logits = torch.matmul(h, w2) + b2
                bce = fn.binary_cross_entropy_with_logits(
                    logits, yb, reduction="none"
                ).mean(dim=(2, 3))
                l2 = l2_scale * (
                    (w1 * w1).sum(dim=(1, 3)) + (w2 * w2).sum(dim=(2, 3))
                )
                loss = (bce + l2).sum()
                opt.zero_grad(set_to_none=True)
                grads = torch.autograd.grad(loss, params)
                for p, g in zip(params, grads, strict=True):
                    p.grad = g
                mr._clip_model_grads(params, m_axes, 5.0)
                opt.step()
                sched.step()

        def score_tensor(arr: torch.Tensor) -> NDArray[np.float64]:
            with torch.inference_mode():
                n_ev = arr.shape[1]
                h = fn.relu(
                    torch.bmm(arr, w1.view(k_layers, width, n_models * hidden))
                    .view(k_layers, n_ev, n_models, hidden)
                    .transpose(1, 2)
                    + b1
                )
                out = (torch.matmul(h, w2) + b2).squeeze(-1)
                return out.to(torch.float64).cpu().numpy()

        tr_4d = score_tensor(x_t).reshape(k_layers, n_alphas, n_repeats, -1)
        ev_4ds = [
            score_tensor(ev).reshape(k_layers, n_alphas, n_repeats, -1)
            for ev in ev_ts
        ]
        weights_cpu = (
            w1.detach().cpu(),
            b1.detach().cpu(),
            w2.detach().cpu(),
            b2.detach().cpu(),
        )
    return (
        np.asarray(tr_4d.mean(axis=2), dtype=np.float64),
        [np.asarray(ev.mean(axis=2), dtype=np.float64) for ev in ev_4ds],
        weights_cpu,
    )


def _fit_mlp_stack(
    *,
    train_seqs: TokenSequences,
    labels: NDArray[np.int64],
    pairs: NDArray[np.int64],
    raw_texts: Sequence[str],
    select_seqs: TokenSequences,
    select_labels: NDArray[np.int64],
    n_train_renderings: int,
    n_sel_conditions: int,
    reports: Sequence[tuple[TokenSequences, int]],
    seed: int,
    fold_seed: int,
    device: str,
) -> tuple[tr.StackedFit, SeqScorer]:
    """Fits `mlp_stack` via `tr.fit_stacked` and returns a lazy CPU scorer."""
    n_layers = train_seqs.n_layers
    d_model = train_seqs.d_model
    tr_4d = (
        train_seqs.last_tokens()
        .reshape(n_layers, labels.size, n_train_renderings, d_model)
        .astype(np.float32)
    )
    sel_4d = (
        select_seqs.last_tokens()
        .reshape(n_layers, select_labels.size, n_sel_conditions, d_model)
        .astype(np.float32)
    )
    rep_4d = [
        r.last_tokens()
        .reshape(n_layers, r.n_items // n_c, n_c, d_model)
        .astype(np.float32)
        for r, n_c in reports
    ]
    n_repeats = MLP_REPEATS_ABLATION
    hidden = tr.MLP_HIDDEN
    alpha_grid = np.asarray(MLP_ALPHAS_ABLATION, dtype=np.float64)
    captured: dict[
        tuple[int, int],
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ] = {}

    def capturing_scorer(
        train_x: tr.Features,
        labels: tr.Indices,
        params: tr.Scores,
        *,
        eval_x: Sequence[tr.Features],
        seed: int,
        layers: slice,
        per_layer: bool,
    ) -> tuple[tr.Scores, list[tr.Scores]]:
        if per_layer:
            return mr.fit_batched_mlp(
                train_x,
                labels,
                params,
                eval_x=eval_x,
                hidden=hidden,
                dropout=tr.MLP_DROPOUT,
                n_repeats=n_repeats,
                epochs=MLP_EPOCHS_ABLATION,
                lr=tr.MLP_LR,
                seed=seed,
                per_layer=True,
                device=device,
            )
        tr_out, ev_outs, weights_cpu = _train_mlp_capture_weights(
            train_x,
            labels,
            params,
            eval_x=eval_x,
            hidden=hidden,
            dropout=tr.MLP_DROPOUT,
            n_repeats=n_repeats,
            epochs=MLP_EPOCHS_ABLATION,
            lr=tr.MLP_LR,
            seed=seed,
            device=device,
        )
        start_idx = 0 if layers.start is None else int(layers.start)
        stop_idx = n_layers if layers.stop is None else int(layers.stop)
        captured[(start_idx, stop_idx)] = weights_cpu
        return tr_out, ev_outs

    mlp_fit = tr.fit_stacked(
        tr_4d,
        labels,
        pairs,
        raw_texts,
        sel_4d,
        select_labels,
        reports=rep_4d,
        scorer=capturing_scorer,
        grid=MLP_ALPHAS_ABLATION,
        seed=seed,
        fold_seed=fold_seed,
        device=device,
    )

    n_alphas = int(alpha_grid.size)
    w1_list: list[torch.Tensor] = []
    b1_list: list[torch.Tensor] = []
    w2_list: list[torch.Tensor] = []
    b2_list: list[torch.Tensor] = []
    for (start_idx, stop_idx), (w1, b1, w2, b2) in sorted(captured.items()):
        k_chunk = stop_idx - start_idx
        w1_5 = w1.view(k_chunk, d_model, n_alphas, n_repeats, hidden)
        b1_5 = b1.view(k_chunk, n_alphas, n_repeats, 1, hidden)
        w2_5 = w2.view(k_chunk, n_alphas, n_repeats, hidden, 1)
        b2_5 = b2.view(k_chunk, n_alphas, n_repeats, 1, 1)
        for j in range(k_chunk):
            a_idx = int(
                np.argmin(
                    np.abs(alpha_grid - mlp_fit.layer_params[start_idx + j])
                )
            )
            w1_list.append(w1_5[j, :, a_idx].clone())
            b1_list.append(b1_5[j, a_idx].clone())
            w2_list.append(w2_5[j, a_idx].clone())
            b2_list.append(b2_5[j, a_idx].clone())
    captured.clear()

    w1_win = torch.stack(w1_list, dim=0)
    b1_win = torch.stack(b1_list, dim=0)
    w2_win = torch.stack(w2_list, dim=0)
    b2_win = torch.stack(b2_list, dim=0)

    clean64 = tr_4d[:, :, 0].astype(np.float64)
    mu_64 = clean64.mean(axis=1, keepdims=True)
    cen_64 = clean64 - mu_64
    rms_64 = np.sqrt(np.mean(cen_64 * cen_64, axis=(1, 2), keepdims=True))
    scale_64 = np.where(rms_64 > 1e-6, rms_64, 1.0)
    mu_32 = mu_64.astype(np.float32)
    inv_32 = (1.0 / scale_64).astype(np.float32)

    oof64 = np.asarray(mlp_fit.oof_scores, dtype=np.float64)
    oof_mean = oof64.mean(axis=0)
    oof_dev = oof64.std(axis=0)
    oof_scale = np.where(oof_dev > 1e-8, oof_dev, 1.0)
    oof_s = (oof64 - oof_mean) / oof_scale
    probe_eye = np.vstack(
        [
            np.eye(n_layers, dtype=np.float32),
            np.zeros((1, n_layers), dtype=np.float32),
        ]
    )
    _, [agg_ev] = mr.fit_batched_logistic(
        oof_s[None].astype(np.float32),
        np.repeat(labels, n_train_renderings),
        [mlp_fit.aggregator_alpha],
        eval_x=[probe_eye[None]],
        device="cpu",
    )
    agg_vec = agg_ev[0, 0]
    b_agg = float(agg_vec[-1])
    w_agg = np.asarray(agg_vec[:-1] - b_agg, dtype=np.float64)

    def predict(seqs: TokenSequences) -> Float64Array:
        n_items = seqs.n_items
        raw_last = seqs.last_tokens().astype(np.float32)
        dev = mr._resolve_device(device)
        if dev.type == "cuda":
            x_std = (raw_last - mu_32) * inv_32
        else:
            x_std = ((raw_last.astype(np.float64) - mu_64) / scale_64).astype(
                np.float32
            )
        layer_scores = np.empty((n_items, n_layers), dtype=np.float64)
        with torch.inference_mode(), mr._matmul_precision_guard(dev):
            for c_start in range(0, n_layers, tr.LAYER_CHUNK):
                c_end = min(c_start + tr.LAYER_CHUNK, n_layers)
                k_c = c_end - c_start
                x_c = torch.as_tensor(
                    x_std[c_start:c_end], dtype=torch.float32, device=dev
                )
                w1_c = w1_win[c_start:c_end].to(dev)
                b1_c = b1_win[c_start:c_end].to(dev)
                w2_c = w2_win[c_start:c_end].to(dev)
                b2_c = b2_win[c_start:c_end].to(dev)
                h = fn.relu(
                    torch.bmm(
                        x_c, w1_c.reshape(k_c, d_model, n_repeats * hidden)
                    )
                    .view(k_c, n_items, n_repeats, hidden)
                    .transpose(1, 2)
                    + b1_c
                )
                out = (torch.matmul(h, w2_c) + b2_c).squeeze(-1).mean(dim=1)
                layer_scores[:, c_start:c_end] = (
                    out.to(torch.float64).cpu().numpy().T
                )
        z_std = ((layer_scores - oof_mean) / oof_scale).astype(np.float32)
        return np.asarray(
            z_std.astype(np.float64) @ w_agg + b_agg, dtype=np.float64
        )

    return mlp_fit, predict


def _record_comparator_fit(
    name: str,
    fit: sc.ComparatorFit,
    results: dict[str, tuple[Float64Array, list[Float64Array], dict[str, Any]]],
    directions: dict[str, tuple[Float64Array, LayerSpan]],
    predictors: dict[str, tuple[SeqScorer | None, TextScorer | None]],
) -> None:
    """Records scores, audit metadata, predictor, and steering weights."""
    results[name] = (
        fit.select_scores,
        fit.report_scores,
        {"criterion": fit.criterion, **dict(fit.params)},
    )
    seq_fn = fit.score_sequences if fit.predict_fn is not None else None
    text_fn = fit.score_texts if fit.predict_text_fn is not None else None
    predictors[name] = (seq_fn, text_fn)
    if fit.layer_weights is not None:
        if "window_start" in fit.params and "window_size" in fit.params:
            ws = int(fit.params["window_start"])
            wk = int(fit.params["window_size"])
            span = slice(ws, ws + wk)
            directions[name] = (fit.layer_weights[span], span)
        elif fit.layer_weights.shape[0] == 1 and "layer" in fit.params:
            directions[name] = (fit.layer_weights, int(fit.params["layer"]))
        else:
            directions[name] = (fit.layer_weights, None)


def _write_all(handle: io.RawIOBase, view: memoryview) -> None:
    """Writes every byte in `view` to `handle`."""
    total = len(view)
    written = 0
    while written < total:
        n = handle.write(view[written:])
        if not n:
            raise OSError("short write to EMA replay cache")
        written += n


def _read_exact(handle: io.RawIOBase, view: memoryview) -> None:
    """Reads `len(view)` bytes from `handle` into `view`."""
    total = len(view)
    pos = 0
    while pos < total:
        n = handle.readinto(view[pos:])
        if not n:
            raise OSError("unexpected EOF reading EMA replay cache")
        pos += n


class _EmaStreamLoader:
    """Streaming chunk loader for `fit_ema_max` with tiered host+disk caching.

    Epoch 0 encodes each `(start, end)` chunk once, runs `loaded.decoder`, and
    stores unpadded float32 activations in host RAM up to `host_cache_bytes`
    and then in an ephemeral binary file inside `cache_dir` up to
    `disk_cache_bytes`. Subsequent epochs scatter cached chunks back onto
    `loaded.device` (bit-exact with epoch 0) and only replay `loaded.decoder`
    for chunks that exceeded both budgets.
    """

    def __init__(
        self,
        loaded: LoadedModel,
        rendered: Sequence[RenderedText],
        *,
        batch_size: int,
        cache_dir: Path | None = None,
        host_cache_bytes: int = 0,
        disk_cache_bytes: int = 0,
    ) -> None:
        """Initializes the tiered EMA stream loader.

        Args:
            loaded: Float32 wrapped model.
            rendered: Rendered training prompts in text-major order.
            batch_size: Prompts per decoder forward sub-batch.
            cache_dir: Optional directory for the ephemeral disk replay file.
            host_cache_bytes: Host RAM cache cap in bytes.
            disk_cache_bytes: Ephemeral disk cache cap in bytes.
        """
        self._loaded = loaded
        self._rendered = rendered
        self._batch_size = batch_size
        self._layer_ids = tuple(range(1, loaded.n_layers + 1))
        self._d_model = loaded.d_model
        self._width = loaded.n_layers * loaded.d_model
        self._cache_dir = cache_dir
        self._host_budget = int(host_cache_bytes)
        self._disk_budget = int(disk_cache_bytes)
        self._host_used = 0
        self._disk_used = 0
        self._host_chunks: dict[tuple[int, int], torch.Tensor] = {}
        self._disk_index: dict[tuple[int, int], tuple[int, int]] = {}
        self._stack = ExitStack()
        self._disk_file: io.RawIOBase | None = None
        self._disk_path: Path | None = None
        self._pinned_buf: torch.Tensor | None = None
        self._closed = False
        self._enc_cache: dict[
            tuple[int, int],
            tuple[
                list[
                    tuple[
                        torch.Tensor,
                        torch.Tensor,
                        torch.Tensor,
                        tuple[int, ...],
                    ]
                ],
                int,
                torch.Tensor,
                torch.Tensor,
                int,
            ],
        ] = {}

    def __enter__(self) -> "_EmaStreamLoader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, tb
        if exc is None:
            self.close()
            return
        with suppress(OSError):
            self.close()

    def close(self) -> None:
        """Releases cached host tensors, pinned memory, and ephemeral files."""
        self._closed = True
        self._host_chunks.clear()
        self._disk_index.clear()
        self._enc_cache.clear()
        self._pinned_buf = None
        disk_path = self._disk_path
        self._disk_path = None
        try:
            self._stack.close()
        finally:
            self._disk_file = None
            if disk_path is not None:
                disk_path.unlink(missing_ok=True)

    def _pinned_view(self, n_tok: int) -> torch.Tensor | None:
        n_elems = n_tok * self._width
        if n_elems == 0 or n_elems > _EMA_PINNED_MAX_ELEMS:
            return None
        if self._pinned_buf is None or self._pinned_buf.numel() < n_elems:
            self._pinned_buf = torch.empty(
                n_elems, dtype=torch.float32, pin_memory=True
            )
        return self._pinned_buf[:n_elems].view(n_tok, self._width)

    def _upload_unpadded(self, src_cpu: torch.Tensor) -> torch.Tensor:
        dev = self._loaded.device
        if dev.type != "cuda":
            return src_cpu.to(device=dev)
        pinned = self._pinned_view(int(src_cpu.shape[0]))
        if pinned is None:
            return src_cpu.to(device=dev, non_blocking=False)
        pinned.copy_(src_cpu)
        return pinned.to(device=dev, non_blocking=False)

    def _load_disk_unpadded(self, offset: int, n_tok: int) -> torch.Tensor:
        assert self._disk_file is not None
        self._disk_file.seek(offset)
        dev = self._loaded.device
        if dev.type == "cuda":
            pinned = self._pinned_view(n_tok)
            if pinned is not None:
                _read_exact(
                    self._disk_file, memoryview(pinned.numpy()).cast("B")
                )
                return pinned.to(device=dev, non_blocking=False)
        buf = torch.empty((n_tok, self._width), dtype=torch.float32)
        _read_exact(self._disk_file, memoryview(buf.numpy()).cast("B"))
        if dev.type == "cpu":
            return buf
        return buf.to(device=dev, non_blocking=False)

    def _scatter_unpadded(
        self,
        unpadded_dev: torch.Tensor,
        mask_cpu: torch.Tensor,
        n_chunk: int,
        t_max: int,
    ) -> torch.Tensor:
        dev = self._loaded.device
        x_out = torch.zeros(
            (n_chunk, t_max, self._width), dtype=torch.float32, device=dev
        )
        mask_dev = mask_cpu if dev.type == "cpu" else mask_cpu.to(device=dev)
        x_out[mask_dev] = unpadded_dev
        return x_out

    def _store_chunk(
        self,
        key: tuple[int, int],
        x_out: torch.Tensor,
        mask_dev: torch.Tensor,
        n_tok: int,
    ) -> None:
        n_bytes = n_tok * self._width * 4
        if n_bytes == 0:
            return
        if self._host_used + n_bytes <= self._host_budget:
            self._host_chunks[key] = x_out[mask_dev].detach().cpu().contiguous()
            self._host_used += n_bytes
            return
        if (
            self._cache_dir is not None
            and self._disk_used + n_bytes <= self._disk_budget
        ):
            unpadded_cpu = x_out[mask_dev].detach().cpu().contiguous()
            offset = self._disk_used
            try:
                if self._disk_file is None:
                    tmp = self._stack.enter_context(
                        tempfile.NamedTemporaryFile(  # noqa: SIM115
                            dir=self._cache_dir,
                            prefix="ema_replay_",
                            suffix=".bin",
                            mode="w+b",
                            buffering=0,
                            delete=False,
                        )
                    )
                    self._disk_file = cast(io.RawIOBase, tmp.file)
                    self._disk_path = Path(tmp.name)
                self._disk_file.seek(offset)
                _write_all(
                    self._disk_file, memoryview(unpadded_cpu.numpy()).cast("B")
                )
                self._disk_file.flush()
            except OSError:
                self._disk_budget = self._disk_used
                if self._disk_file is not None:
                    with suppress(OSError):
                        self._disk_file.truncate(offset)
                return
            self._disk_index[key] = (offset, n_tok)
            self._disk_used += n_bytes

    def __call__(
        self, start: int, end: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._closed:
            raise RuntimeError("EMA stream loader is closed")
        n_total = len(self._rendered)
        if start < 0 or end <= start or end > n_total:
            raise ValueError(
                f"invalid chunk bounds [{start}:{end}] for {n_total} items"
            )
        key = (start, end)
        cached = self._enc_cache.get(key)
        if cached is None:
            sub_batches: list[
                tuple[
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    tuple[int, ...],
                ]
            ] = []
            all_lengths: list[int] = []
            for sub_a in range(start, end, self._batch_size):
                sub_b = min(sub_a + self._batch_size, end)
                enc = self._loaded.encode(
                    [r.text for r in self._rendered[sub_a:sub_b]],
                    padding_side="right",
                )
                sub_batches.append(
                    (
                        enc.input_ids,
                        enc.attention_mask,
                        enc.position_ids,
                        enc.lengths,
                    )
                )
                all_lengths.extend(int(ln) for ln in enc.lengths)
            t_max = max(all_lengths)
            n_chunk = end - start
            mask_cpu = torch.zeros((n_chunk, t_max), dtype=torch.bool)
            for row, ln in enumerate(all_lengths):
                mask_cpu[row, :ln] = True
            lengths_cpu = torch.tensor(all_lengths, dtype=torch.int64)
            n_tok = sum(all_lengths)
            cached = (sub_batches, t_max, mask_cpu, lengths_cpu, n_tok)
            self._enc_cache[key] = cached

        sub_batches, t_max, mask_cpu, lengths_cpu, n_tok = cached
        n_chunk = end - start

        host_hit = self._host_chunks.get(key)
        if host_hit is not None:
            unpadded_dev = self._upload_unpadded(host_hit)
            x_out = self._scatter_unpadded(
                unpadded_dev, mask_cpu, n_chunk, t_max
            )
            return x_out, mask_cpu, lengths_cpu

        disk_hit = self._disk_index.get(key)
        if disk_hit is not None:
            offset, disk_tok = disk_hit
            unpadded_dev = self._load_disk_unpadded(offset, disk_tok)
            x_out = self._scatter_unpadded(
                unpadded_dev, mask_cpu, n_chunk, t_max
            )
            return x_out, mask_cpu, lengths_cpu

        dev = self._loaded.device
        x_out = torch.zeros(
            (n_chunk, t_max, self._width), dtype=torch.float32, device=dev
        )
        row_cursor = 0
        for (
            input_ids,
            attention_mask,
            position_ids,
            sub_lengths,
        ) in sub_batches:
            sub_n = len(sub_lengths)
            with (
                torch.inference_mode(),
                capture_residuals(self._loaded, self._layer_ids) as captured,
            ):
                self._loaded.decoder(
                    input_ids=input_ids.to(dev),
                    attention_mask=attention_mask.to(dev),
                    position_ids=position_ids.to(dev),
                    use_cache=False,
                )
                for l_pos, layer in enumerate(self._layer_ids):
                    act = captured[layer].float()
                    c0 = l_pos * self._d_model
                    c1 = c0 + self._d_model
                    sub_t = act.shape[1]
                    x_out[row_cursor : row_cursor + sub_n, :sub_t, c0:c1] = act
            row_cursor += sub_n
        mask_dev = mask_cpu.to(device=dev)
        x_out.masked_fill_(~mask_dev.unsqueeze(-1), 0.0)
        self._store_chunk(key, x_out, mask_dev, n_tok)
        return x_out, mask_cpu, lengths_cpu


def _make_ema_stream_loader(
    loaded: LoadedModel,
    rendered: Sequence[RenderedText],
    *,
    batch_size: int,
    cache_dir: Path | None = None,
    host_cache_bytes: int = 0,
    disk_cache_bytes: int = 0,
) -> _EmaStreamLoader:
    """Returns a streaming chunk loader for `fit_ema_max` with tiered caching.

    Tokenizes each `(start, end)` chunk once on first access, caches unpadded
    float32 activations in host RAM up to `host_cache_bytes` and then an
    ephemeral binary file in `cache_dir` up to `disk_cache_bytes`, and replays
    `loaded.decoder` only for overflow chunks. Preserves float32 residual
    activations without downcasting (bit-exact across epochs).

    Args:
        loaded: Float32 wrapped model.
        rendered: Rendered training prompts in text-major order.
        batch_size: Prompts per forward sub-batch.
        cache_dir: Directory for the ephemeral disk replay file when
            `disk_cache_bytes > 0`.
        host_cache_bytes: Maximum bytes of unpadded float32 chunks held in
            host RAM.
        disk_cache_bytes: Maximum bytes of unpadded float32 chunks spilled to
            an ephemeral file in `cache_dir`.

    Returns:
        Context-managed `_EmaStreamLoader` callable `(start, end) -> (x, mask,
        lengths)` matching `fit_ema_max`'s `train_chunk_loader` contract.

    Raises:
        ValueError: If model dtype is not float32, `rendered` is empty,
            `batch_size < 1`, a cache budget is negative, or `disk_cache_bytes
            > 0` without `cache_dir`.
    """
    if loaded.dtype != FEATURE_DTYPE:
        raise ValueError(
            f"I3 extraction requires float32 model, got {loaded.dtype}"
        )
    if not rendered:
        raise ValueError("rendered prompts must be non-empty")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if host_cache_bytes < 0:
        raise ValueError(
            f"host_cache_bytes must be >= 0, got {host_cache_bytes}"
        )
    if disk_cache_bytes < 0:
        raise ValueError(
            f"disk_cache_bytes must be >= 0, got {disk_cache_bytes}"
        )
    if disk_cache_bytes > 0 and cache_dir is None:
        raise ValueError("cache_dir is required when disk_cache_bytes > 0")

    return _EmaStreamLoader(
        loaded,
        rendered,
        batch_size=batch_size,
        cache_dir=cache_dir,
        host_cache_bytes=host_cache_bytes,
        disk_cache_bytes=disk_cache_bytes,
    )


def _fit_aug_suite_sharded(
    *,
    loaded: LoadedModel,
    rendered_aug: Sequence[RenderedText],
    task: str,
    batch_size: int,
    tmp_dir: Path,
    tracked_mmaps: dict[int, Any],
    shard_layers: int,
    bytes_per_layer: int | None = None,
    labels: NDArray[np.int64],
    pairs: NDArray[np.int64],
    raw_texts: Sequence[str],
    select_seqs: TokenSequences,
    select_texts: Sequence[str],
    select_labels: NDArray[np.int64],
    n_train_renderings: int,
    n_sel_conditions: int,
    pool_high: Float64Array,
    pool_low: Float64Array,
    readers: Sequence[str],
    seed: int,
    fold_seed: int,
    device: str,
) -> tuple[
    dict[str, tuple[Float64Array, list[Float64Array], dict[str, Any]]],
    dict[str, tuple[Float64Array, LayerSpan]],
    dict[str, tuple[SeqScorer | None, TextScorer | None]],
]:
    """Fits `AUG_READERS` via layer-sharded float32 memmaps without downcasting.

    Numerically equivalent to the monolithic `_fit_comparator_suite` path
    (bit-exact on CPU float64 paths and when forward sub-batching matches).

    Args:
        loaded: Float32 wrapped model.
        rendered_aug: Text-major rendered augmented training prompts.
        task: Task name (validated by `extract_prompts`).
        batch_size: Prompts per forward pass.
        tmp_dir: Scratch directory for ephemeral shard memmaps.
        tracked_mmaps: Active memmap registry closed on cleanup.
        shard_layers: Maximum layers per shard memmap (`>= 1`).
        bytes_per_layer: Optional precomputed single-layer float32 byte count
            for fail-fast EFC disk preflight before the shard loop.
        labels: Binary training text labels `(n_train,)`.
        pairs: Pair ids of training texts `(n_train,)`.
        raw_texts: Raw training texts for `cluster_pair_folds`.
        select_seqs: Full `L`-layer Regime II selection sequences.
        select_texts: Regime II selection prompt strings.
        select_labels: Binary selection text labels `(n_sel,)`.
        n_train_renderings: Training conditions per text.
        n_sel_conditions: Selection conditions per text.
        pool_high: Unlabeled pool activations at high levels.
        pool_low: Unlabeled pool activations at low levels.
        readers: Subset of `AUG_READERS` to fit.
        seed: Draw-level deterministic seed for neural comparators.
        fold_seed: Seed passed to `cluster_pair_folds`.
        device: Torch device for probe fits.

    Returns:
        Tuple `(results, directions, predictors)` matching
        `_fit_comparator_suite`.

    Raises:
        ValueError: If `shard_layers < 1` or `readers` contains unknown names.
    """
    if shard_layers < 1:
        raise ValueError(f"shard_layers must be >= 1, got {shard_layers}")
    wanted = set(readers)
    unknown = sorted(wanted - _KNOWN_AUG_READERS)
    if unknown:
        raise ValueError(f"unsupported augmented readers: {unknown}")

    results: dict[
        str, tuple[Float64Array, list[Float64Array], dict[str, Any]]
    ] = {}
    directions: dict[str, tuple[Float64Array, LayerSpan]] = {}
    predictors: dict[str, tuple[SeqScorer | None, TextScorer | None]] = {}

    need_dmlt = "dmlt_orth_aug" in wanted
    need_anchor = bool(_ANCHOR_AUG_READERS & wanted)
    need_single = bool(_SINGLE_LAYER_AUG_READERS & wanted)
    need_ema = "ema_max_aug" in wanted
    need_efc = "far_efc_aug" in wanted
    need_tfidf = "tfidf_aug" in wanted
    need_logistic_stack = "logistic_stack_aug" in wanted
    need_folds = need_dmlt or need_logistic_stack
    need_shard_pass = need_dmlt or need_anchor or need_single or need_ema

    n_layers = loaded.n_layers
    d_model = loaded.d_model
    n_aug_items = len(rendered_aug)
    if need_efc and bytes_per_layer is not None:
        efc_layers_preflight = sc._efc_layer_indices(
            n_layers, max_layers=sc.EFC_LAYERS
        )
        _check_disk_space(
            tmp_dir / "tr_aug_efc.dat",
            len(efc_layers_preflight) * bytes_per_layer,
        )
    std_full: dmlt.LayerStandardizer | None = None
    fold_stds_full: list[dmlt.LayerStandardizer] | None = None

    if need_shard_pass:
        clean_idx = np.arange(
            0, n_aug_items, n_train_renderings, dtype=np.int64
        )
        std_mean = np.empty((n_layers, d_model), dtype=np.float64)
        std_rms = np.empty(n_layers, dtype=np.float64)
        folds: tuple[tuple[NDArray[np.int64], NDArray[np.int64]], ...] = ()
        fold_means: list[Float64Array] = []
        fold_rmss: list[Float64Array] = []
        if need_folds:
            folds = tuple(
                mr.cluster_pair_folds(
                    pair_matrix(pairs),
                    raw_texts,
                    n_folds=N_FOLDS,
                    seed=fold_seed,
                )
            )
            if need_logistic_stack:
                fold_means = [
                    np.empty((n_layers, d_model), dtype=np.float64)
                    for _ in folds
                ]
                fold_rmss = [
                    np.empty(n_layers, dtype=np.float64) for _ in folds
                ]

        dmlt_acc: dmlt.DMLTOrthLayerAccumulator | None = (
            dmlt.DMLTOrthLayerAccumulator(
                n_layers=n_layers,
                d_model=d_model,
                labels=labels,
                pairs=pairs,
                texts=raw_texts,
                select_seqs=select_seqs,
                select_labels=select_labels,
                n_train_renderings=n_train_renderings,
                n_sel_conditions=n_sel_conditions,
                pool_high=pool_high,
                pool_low=pool_low,
                candidate_ranks=CANDIDATE_RANKS,
                lambdas=LAMBDAS,
                stack_lambdas=STACK_LAMBDAS,
                n_folds=N_FOLDS,
                fold_seed=fold_seed,
                device=device,
            )
            if need_dmlt
            else None
        )
        tr_aug_last: NDArray[np.float32] | None = (
            np.empty((n_layers, n_aug_items, d_model), dtype=np.float32)
            if need_anchor
            else None
        )
        single_fits: dict[str, list[sc.ComparatorFit]] = {
            name: []
            for name in _AUG_FIT_ORDER["sharded"]
            if name in _SINGLE_LAYER_AUG_READERS & wanted
        }

        for l0 in range(0, n_layers, shard_layers):
            l1 = min(l0 + shard_layers, n_layers)
            shard_path = tmp_dir / f"tr_aug_shard_{l0}_{l1}.dat"
            shard_ext: ExtractedPrompts | None = None
            shard_seqs: TokenSequences | None = None
            shard_mean: Float64Array | None = None
            try:
                shard_ext = extract_prompts(
                    loaded,
                    rendered_aug,
                    task=task,
                    layers=tuple(range(l0 + 1, l1 + 1)),
                    batch_size=batch_size,
                    cache_path=shard_path,
                    controls=False,
                )
                _track_mmap(tracked_mmaps, shard_ext.full_data)
                shard_seqs = shard_ext.as_regime2()

                shard_fold_stds: list[dmlt.LayerStandardizer] | None = None
                if need_folds:
                    shard_std, shard_fold_stds = (
                        dmlt.fit_clean_and_fold_standardizers(
                            shard_seqs, folds, n_train_renderings
                        )
                    )
                    if need_logistic_stack:
                        for f_idx, f_std in enumerate(shard_fold_stds):
                            fold_means[f_idx][l0:l1] = f_std.mean
                            fold_rmss[f_idx][l0:l1] = f_std.rms
                else:
                    shard_std = dmlt.fit_layer_standardizer(
                        shard_seqs, clean_idx
                    )
                std_mean[l0:l1] = shard_std.mean
                std_rms[l0:l1] = shard_std.rms

                shard_last: NDArray[np.float32] | None = None
                if need_dmlt or need_anchor:
                    shard_last = shard_seqs.last_tokens_f32()
                    if tr_aug_last is not None:
                        tr_aug_last[l0:l1] = shard_last

                if (
                    need_dmlt
                    or "attention_probe_aug" in single_fits
                    or "goodfire_rolling_max_aug" in single_fits
                ):
                    shard_mean = dmlt.mean_tokens_or_none(shard_seqs)

                if dmlt_acc is not None:
                    dmlt_acc.add_shard(
                        l0,
                        shard_seqs,
                        shard_last=shard_last,
                        shard_mean=shard_mean,
                        shard_std=shard_std,
                        shard_fold_stds=shard_fold_stds,
                    )

                if "attention_probe_aug" in single_fits:
                    single_fits["attention_probe_aug"].append(
                        sc.fit_attention_probe(
                            shard_seqs,
                            labels,
                            select_seqs,
                            select_labels,
                            n_train_renderings=n_train_renderings,
                            n_sel_conditions=n_sel_conditions,
                            reports=(),
                            lambdas=NEURAL_LAMBDAS,
                            seed=seed,
                            device=device,
                            epochs=_neural_epochs(60),
                            layer_offset=l0,
                            standardizer=shard_std,
                            train_mean=shard_mean,
                        )
                    )
                if "multimax_aug" in single_fits:
                    single_fits["multimax_aug"].append(
                        sc.fit_multimax(
                            shard_seqs,
                            labels,
                            select_seqs,
                            select_labels,
                            n_train_renderings=n_train_renderings,
                            n_sel_conditions=n_sel_conditions,
                            reports=(),
                            mlp_width=KRAMAR_MLP_WIDTH,
                            n_heads=KRAMAR_HEADS,
                            lambdas=NEURAL_LAMBDAS,
                            seed=seed,
                            device=device,
                            epochs=_neural_epochs(50),
                            layer_offset=l0,
                            standardizer=shard_std,
                        )
                    )
                if "rolling_mean_attention_aug" in single_fits:
                    single_fits["rolling_mean_attention_aug"].append(
                        sc.fit_rolling_mean_attention(
                            shard_seqs,
                            labels,
                            select_seqs,
                            select_labels,
                            n_train_renderings=n_train_renderings,
                            n_sel_conditions=n_sel_conditions,
                            reports=(),
                            mlp_width=KRAMAR_MLP_WIDTH,
                            n_heads=KRAMAR_HEADS,
                            lambdas=NEURAL_LAMBDAS,
                            seed=seed,
                            device=device,
                            epochs=_neural_epochs(50),
                            layer_offset=l0,
                            standardizer=shard_std,
                        )
                    )
                if "goodfire_rolling_max_aug" in single_fits:
                    single_fits["goodfire_rolling_max_aug"].append(
                        sc.fit_goodfire_rolling_max(
                            shard_seqs,
                            labels,
                            select_seqs,
                            select_labels,
                            n_train_renderings=n_train_renderings,
                            n_sel_conditions=n_sel_conditions,
                            reports=(),
                            lambdas=LAMBDAS,
                            device=device,
                            layer_offset=l0,
                            standardizer=shard_std,
                            train_mean=shard_mean,
                        )
                    )
                shard_mean = None
                if "goodfire_cov_span_aug" in single_fits:
                    single_fits["goodfire_cov_span_aug"].append(
                        sc.fit_goodfire_cov_span(
                            shard_seqs,
                            labels,
                            select_seqs,
                            select_labels,
                            n_train_renderings=n_train_renderings,
                            n_sel_conditions=n_sel_conditions,
                            reports=(),
                            rank=GOODFIRE_RANK,
                            lambdas=NEURAL_LAMBDAS,
                            seed=seed,
                            device=device,
                            epochs=_neural_epochs(50),
                            layer_offset=l0,
                            standardizer=shard_std,
                        )
                    )
            finally:
                shard_mean = None
                shard_seqs = None
                if shard_ext is not None:
                    _release_mmap(tracked_mmaps, shard_ext.full_data)
                    shard_ext = None
                gc.collect()
                shard_path.unlink(missing_ok=True)

        std_full = dmlt.LayerStandardizer(mean=std_mean, rms=std_rms)
        if need_logistic_stack:
            fold_stds_full = [
                dmlt.LayerStandardizer(mean=m, rms=r)
                for m, r in zip(fold_means, fold_rmss, strict=True)
            ]

        for name, fits_list in single_fits.items():
            _record_comparator_fit(
                name,
                sc.merge_single_layer_fits(fits_list),
                results,
                directions,
                predictors,
            )

        if dmlt_acc is not None:
            dmlt_fit = dmlt_acc.finalize(reports=())
            results["dmlt_orth_aug"] = (
                dmlt_fit.select_scores,
                dmlt_fit.report_scores,
                {
                    "selected_rank": dmlt_fit.selected_rank,
                    "stack_lambda": dmlt_fit.stacker.lam,
                    "criterion": dmlt_fit.criterion,
                },
            )
            directions["dmlt_orth_aug"] = (dmlt_fit.steering_directions(), None)
            predictors["dmlt_orth_aug"] = (_make_dmlt_scorer(dmlt_fit), None)
            del dmlt_acc

        if tr_aug_last is not None:
            anchor_seqs = TokenSequences.from_single_token(tr_aug_last)
            need_anchor_lr = bool(
                {
                    "l2_lr_aug",
                    "layer_mix_aug",
                    "hallutracer_aug",
                    "logistic_stack_aug",
                }
                & wanted
            )
            anchor_lr = (
                sc.precompute_anchor_lr(
                    anchor_seqs,
                    labels,
                    select_seqs,
                    select_labels,
                    n_train_renderings=n_train_renderings,
                    n_sel_conditions=n_sel_conditions,
                    lambdas=LAMBDAS,
                    device=device,
                    standardizer=std_full,
                    train_last=tr_aug_last,
                )
                if need_anchor_lr
                else None
            )
            if "l2_lr_aug" in wanted:
                _record_comparator_fit(
                    "l2_lr_aug",
                    sc.fit_l2_lr(
                        anchor_seqs,
                        labels,
                        select_seqs,
                        select_labels,
                        n_train_renderings=n_train_renderings,
                        n_sel_conditions=n_sel_conditions,
                        reports=(),
                        lambdas=LAMBDAS,
                        device=device,
                        standardizer=std_full,
                        anchor_lr=anchor_lr,
                    ),
                    results,
                    directions,
                    predictors,
                )
            if "diff_mean_aug" in wanted:
                _record_comparator_fit(
                    "diff_mean_aug",
                    sc.fit_diff_mean(
                        anchor_seqs,
                        labels,
                        select_seqs,
                        select_labels,
                        n_train_renderings=n_train_renderings,
                        n_sel_conditions=n_sel_conditions,
                        reports=(),
                        standardizer=std_full,
                    ),
                    results,
                    directions,
                    predictors,
                )
            if "layer_mix_aug" in wanted:
                _record_comparator_fit(
                    "layer_mix_aug",
                    sc.fit_layer_mix(
                        anchor_seqs,
                        labels,
                        select_seqs,
                        select_labels,
                        n_train_renderings=n_train_renderings,
                        n_sel_conditions=n_sel_conditions,
                        reports=(),
                        lambdas=LAMBDAS,
                        device=device,
                        standardizer=std_full,
                        anchor_lr=anchor_lr,
                    ),
                    results,
                    directions,
                    predictors,
                )
            if "hallutracer_aug" in wanted:
                _record_comparator_fit(
                    "hallutracer_aug",
                    sc.fit_hallutracer(
                        anchor_seqs,
                        labels,
                        select_seqs,
                        select_labels,
                        n_train_renderings=n_train_renderings,
                        n_sel_conditions=n_sel_conditions,
                        reports=(),
                        lambdas=LAMBDAS,
                        device=device,
                        standardizer=std_full,
                        anchor_lr=anchor_lr,
                    ),
                    results,
                    directions,
                    predictors,
                )
            if "logistic_stack_aug" in wanted:
                _record_comparator_fit(
                    "logistic_stack_aug",
                    sc.fit_logistic_stack(
                        anchor_seqs,
                        labels,
                        pairs,
                        raw_texts,
                        select_seqs,
                        select_labels,
                        n_train_renderings=n_train_renderings,
                        n_sel_conditions=n_sel_conditions,
                        reports=(),
                        lambdas=LAMBDAS,
                        n_folds=N_FOLDS,
                        fold_seed=fold_seed,
                        device=device,
                        standardizer=std_full,
                        fold_standardizers=fold_stds_full,
                        anchor_lr=anchor_lr,
                        train_last=tr_aug_last,
                    ),
                    results,
                    directions,
                    predictors,
                )
            del anchor_lr
            if "care" in wanted:
                _record_comparator_fit(
                    "care",
                    sc.fit_care(
                        anchor_seqs,
                        labels,
                        select_seqs,
                        select_labels,
                        n_train_renderings=n_train_renderings,
                        n_sel_conditions=n_sel_conditions,
                        reports=(),
                        lambdas=NEURAL_LAMBDAS,
                        vrex_betas=CARE_VREX_BETAS,
                        seed=seed,
                        device=device,
                        epochs=_neural_epochs(80),
                        standardizer=std_full,
                    ),
                    results,
                    directions,
                    predictors,
                )
            del anchor_seqs, tr_aug_last

    if need_tfidf:
        _record_comparator_fit(
            "tfidf_aug",
            sc.fit_tfidf_control(
                [r.text for r in rendered_aug],
                labels,
                select_texts,
                select_labels,
                n_train_renderings=n_train_renderings,
                n_sel_conditions=n_sel_conditions,
                reports=(),
                lambdas=LAMBDAS,
            ),
            results,
            directions,
            predictors,
        )

    if need_efc:
        efc_layers = sc._efc_layer_indices(n_layers, max_layers=sc.EFC_LAYERS)
        efc_std = (
            dmlt.LayerStandardizer(
                mean=std_full.mean[list(efc_layers)],
                rms=std_full.rms[list(efc_layers)],
            )
            if std_full is not None
            else None
        )
        efc_path = tmp_dir / "tr_aug_efc.dat"
        efc_ext: ExtractedPrompts | None = None
        efc_seqs: TokenSequences | None = None
        try:
            efc_ext = extract_prompts(
                loaded,
                rendered_aug,
                task=task,
                layers=tuple(layer + 1 for layer in efc_layers),
                batch_size=batch_size,
                cache_path=efc_path,
                controls=False,
            )
            _track_mmap(tracked_mmaps, efc_ext.full_data)
            efc_seqs = efc_ext.as_regime2()
            _record_comparator_fit(
                "far_efc_aug",
                sc.fit_far_efc(
                    efc_seqs,
                    labels,
                    select_seqs,
                    select_labels,
                    n_train_renderings=n_train_renderings,
                    n_sel_conditions=n_sel_conditions,
                    reports=(),
                    d_proj=EFC_PROJ_DIM,
                    n_factors=EFC_FACTORS,
                    lambdas=NEURAL_LAMBDAS,
                    seed=seed,
                    device=device,
                    epochs=_neural_epochs(50),
                    train_layer_ids=efc_layers,
                    standardizer=efc_std,
                ),
                results,
                directions,
                predictors,
            )
        finally:
            efc_seqs = None
            if efc_ext is not None:
                _release_mmap(tracked_mmaps, efc_ext.full_data)
                efc_ext = None
            gc.collect()
            efc_path.unlink(missing_ok=True)

    if need_ema:
        assert std_full is not None
        avail_ema = _available_cache_bytes(
            tmp_dir, reserve_bytes=2 * DISK_RESERVE_BYTES
        )
        max_aug = _max_aug_cache_bytes()
        ema_disk_budget = (
            avail_ema if max_aug is None else min(avail_ema, max_aug)
        )
        with _make_ema_stream_loader(
            loaded,
            rendered_aug,
            batch_size=batch_size,
            cache_dir=tmp_dir,
            host_cache_bytes=EMA_HOST_CACHE_BYTES,
            disk_cache_bytes=ema_disk_budget,
        ) as ema_loader:
            _record_comparator_fit(
                "ema_max_aug",
                sc.fit_ema_max(
                    None,
                    labels,
                    select_seqs,
                    select_labels,
                    n_train_renderings=n_train_renderings,
                    n_sel_conditions=n_sel_conditions,
                    reports=(),
                    lambdas=NEURAL_LAMBDAS,
                    seed=seed,
                    device=device,
                    epochs=_neural_epochs(50),
                    standardizer=std_full,
                    train_chunk_loader=ema_loader,
                ),
                results,
                directions,
                predictors,
            )

    return results, directions, predictors


class _ArmFitCache:
    """Fits each clean-training statistic of one arm and draw at most once.

    Each statistic is fitted lazily with exactly the arguments and code path
    the comparators use when they fit it themselves, so sharing one instance
    across the readers of an arm leaves every output bit-identical. Never
    share an instance across arms, regimes, or draws.
    """

    def __init__(
        self,
        train_seqs: TokenSequences,
        *,
        pairs: NDArray[np.int64],
        raw_texts: Sequence[str],
        n_train_renderings: int,
        fold_seed: int,
    ) -> None:
        """Binds the training inputs of one arm and draw.

        Args:
            train_seqs: Training token sequences of the arm.
            pairs: Pair ids of the training texts.
            raw_texts: Raw training texts for `cluster_pair_folds`.
            n_train_renderings: Renderings per training text.
            fold_seed: Seed passed to `cluster_pair_folds`.
        """
        self._seqs = train_seqs
        self._pairs = pairs
        self._raw_texts = raw_texts
        self._n_train_renderings = n_train_renderings
        self._fold_seed = fold_seed
        self._std: dmlt.LayerStandardizer | None = None
        self._fold_stds: list[dmlt.LayerStandardizer] | None = None
        self._last: NDArray[np.float32] | None = None
        self._mean: Float64Array | None = None
        self._mean_loaded = False
        self._anchor_lr: dict[
            tuple[Any, ...], tuple[tuple[Any, ...], sc.AnchorLRResult]
        ] = {}

    def check_bound_to(
        self,
        train_seqs: TokenSequences,
        *,
        pairs: NDArray[np.int64],
        raw_texts: Sequence[str],
        n_train_renderings: int,
        fold_seed: int,
    ) -> None:
        """Raises unless this cache was built for these training inputs.

        Args:
            train_seqs: Training token sequences the caller fits on.
            pairs: Pair ids the caller builds folds from.
            raw_texts: Raw training texts the caller builds folds from.
            n_train_renderings: Renderings per training text of the caller.
            fold_seed: Fold seed of the caller.

        Raises:
            ValueError: If `train_seqs`, `pairs`, or `raw_texts` is a
                different object, or `n_train_renderings` or `fold_seed`
                differs.
        """
        for name, mine, theirs in (
            ("train_seqs", self._seqs, train_seqs),
            ("pairs", self._pairs, pairs),
            ("raw_texts", self._raw_texts, raw_texts),
        ):
            if mine is not theirs:
                raise ValueError(f"shared cache was built for different {name}")
        for name, mine_v, theirs_v in (
            (
                "n_train_renderings",
                self._n_train_renderings,
                n_train_renderings,
            ),
            ("fold_seed", self._fold_seed, fold_seed),
        ):
            if mine_v != theirs_v:
                raise ValueError(f"shared cache {name} {mine_v} != {theirs_v}")

    def standardizer(self) -> dmlt.LayerStandardizer:
        """Returns the clean full-set standardizer, fitting it once."""
        if self._std is None:
            self._std = dmlt.fit_clean_standardizer(
                self._seqs, self._n_train_renderings
            )
        return self._std

    def fold_standardizers(self) -> list[dmlt.LayerStandardizer]:
        """Returns the per-fold clean standardizers, fitting them once.

        Uses `fit_clean_and_fold_standardizers` so both the full and per-fold
        standardizers are computed in a single layer-outer pass when neither
        has been fitted yet.
        """
        if self._fold_stds is None:
            folds = mr.cluster_pair_folds(
                pair_matrix(self._pairs),
                self._raw_texts,
                n_folds=N_FOLDS,
                seed=self._fold_seed,
            )
            full_std, fold_stds = dmlt.fit_clean_and_fold_standardizers(
                self._seqs, folds, self._n_train_renderings
            )
            if self._std is None:
                self._std = full_std
            self._fold_stds = fold_stds
        return self._fold_stds

    def standardizer_kwargs(self) -> dict[str, Any]:
        """Returns the shared standardizers as `fit_dmlt_orth` kwargs.

        Returns:
            Mapping with `standardizer` and `fold_standardizers`.
        """
        fold_stds = self.fold_standardizers()
        return {
            "standardizer": self.standardizer(),
            "fold_standardizers": fold_stds,
        }

    def train_last(self) -> NDArray[np.float32]:
        """Returns the cached float32 last-token array, building it once."""
        if self._last is None:
            self._last = self._seqs.last_tokens_f32()
        return self._last

    def train_mean(self) -> Float64Array | None:
        """Returns the cached float64 mean-token array (or None for T=1)."""
        if not self._mean_loaded:
            self._mean = dmlt.mean_tokens_or_none(self._seqs)
            self._mean_loaded = True
        return self._mean

    def dmlt_kwargs(self) -> dict[str, Any]:
        """Returns the standardizers and token arrays as `fit_dmlt_orth` kwargs.

        Returns:
            Mapping with `standardizer`, `fold_standardizers`, `train_last`,
            and `train_mean`.
        """
        return {
            **self.standardizer_kwargs(),
            "train_last": self.train_last(),
            "train_mean": self.train_mean(),
        }

    def anchor_lr(
        self,
        labels: NDArray[np.int64],
        select_seqs: TokenSequences,
        select_labels: NDArray[np.int64],
        *,
        n_sel_conditions: int,
        basis: dmlt.OrthogonalBasis | None = None,
        lambdas: Sequence[float] = LAMBDAS,
        device: str = "cpu",
    ) -> sc.AnchorLRResult:
        """Returns cached per-layer anchor-token L2 LR for this arm."""
        key = (
            id(labels),
            id(select_seqs),
            id(select_labels),
            int(n_sel_conditions),
            id(basis),
            tuple(float(v) for v in lambdas),
            str(device),
        )
        hit = self._anchor_lr.get(key)
        if hit is not None:
            return hit[1]
        res = sc.precompute_anchor_lr(
            self._seqs,
            labels,
            select_seqs,
            select_labels,
            n_train_renderings=self._n_train_renderings,
            n_sel_conditions=n_sel_conditions,
            basis=basis,
            lambdas=lambdas,
            device=device,
            standardizer=self.standardizer(),
            train_last=self.train_last(),
        )
        self._anchor_lr[key] = (
            (labels, select_seqs, select_labels, basis),
            res,
        )
        return res

    def release_last(self) -> None:
        """Drops the cached last-token array."""
        self._last = None

    def release_mean(self) -> None:
        """Drops the cached mean-token array."""
        self._mean = None
        self._mean_loaded = False

    def release_anchor_lr(self) -> None:
        """Drops cached anchor-token LR results."""
        self._anchor_lr.clear()

    def release_tokens(self) -> None:
        """Drops cached token arrays and anchor-LR results."""
        self.release_last()
        self.release_mean()
        self.release_anchor_lr()


def _fit_comparator_suite(
    *,
    train_seqs: TokenSequences,
    train_texts: Sequence[str],
    labels: NDArray[np.int64],
    pairs: NDArray[np.int64],
    raw_texts: Sequence[str],
    select_seqs: TokenSequences,
    select_texts: Sequence[str],
    select_labels: NDArray[np.int64],
    n_train_renderings: int,
    n_sel_conditions: int,
    reports: Sequence[tuple[TokenSequences, int]],
    report_texts: Sequence[tuple[Sequence[str], int]],
    pool_high: Float64Array,
    pool_low: Float64Array,
    pool_clean: Float64Array,
    readers: Sequence[str],
    suffix: str,
    seed: int,
    fold_seed: int,
    device: str,
    shared: _ArmFitCache | None = None,
    ema_loader_factory: Callable[[], _EmaStreamLoader] | None = None,
) -> tuple[
    dict[str, tuple[Float64Array, list[Float64Array], dict[str, Any]]],
    dict[str, tuple[Float64Array, LayerSpan]],
    dict[str, tuple[SeqScorer | None, TextScorer | None]],
]:
    """Fits the requested readers for one arm (clean or augmented).

    Every reader receives the standardizers (and DMLT token arrays) of
    `shared`, built here when None. The token arrays are released after the
    last DMLT fit. When `ema_loader_factory` is given, `ema_max` trains on
    the chunks of the loader it returns (unstandardized, as
    `sc.fit_ema_max` streams them), else on `train_seqs`. The loader is
    opened for that fit alone and closed before the next reader starts, so
    its host cache never sits beside theirs.

    Raises:
        ValueError: If the clean suite (`suffix == ""`) gets
            `n_train_renderings != 1`, or `shared` was built for other
            training inputs.
    """
    results: dict[
        str, tuple[Float64Array, list[Float64Array], dict[str, Any]]
    ] = {}
    directions: dict[str, tuple[Float64Array, LayerSpan]] = {}
    predictors: dict[str, tuple[SeqScorer | None, TextScorer | None]] = {}
    wanted = set(readers)
    if suffix == "" and n_train_renderings != 1:
        raise ValueError(
            "clean suite requires n_train_renderings == 1, got "
            f"{n_train_renderings}"
        )
    if shared is None:
        shared = _ArmFitCache(
            train_seqs,
            pairs=pairs,
            raw_texts=raw_texts,
            n_train_renderings=n_train_renderings,
            fold_seed=fold_seed,
        )
    else:
        shared.check_bound_to(
            train_seqs,
            pairs=pairs,
            raw_texts=raw_texts,
            n_train_renderings=n_train_renderings,
            fold_seed=fold_seed,
        )
    dmlt_name = f"dmlt_orth{suffix}"
    need_guarded = bool(
        {dmlt_name, "layer_mix_qpaired", "hallutracer_qpaired"} & wanted
    )
    wanted_ablations: set[str] = set()
    if suffix == "":
        wanted_ablations = wanted & {
            "dmlt_no_orth",
            "dmlt_qprd3",
            "dmlt_qhyb13",
            "dmlt_qpaired13",
        }
    need_dmlt = need_guarded or bool(wanted_ablations)
    if need_dmlt or f"logistic_stack{suffix}" in wanted:
        shared.fold_standardizers()
    std = shared.standardizer()
    rms = std.rms

    try:
        # The ablations share the token passes of the guarded fit, and the
        # rank 0 and rank 13 ones are two of its candidates.
        ablations: dict[str, int | dmlt.OrthogonalBasis] = {}
        if "dmlt_no_orth" in wanted_ablations:
            ablations["dmlt_no_orth"] = 0
        if "dmlt_qprd3" in wanted_ablations:
            ablations["dmlt_qprd3"] = dmlt.build_prd3_subspace(
                pool_high, pool_low, rms
            )
        if "dmlt_qhyb13" in wanted_ablations:
            ablations["dmlt_qhyb13"] = dmlt.build_hyb13_subspace(
                pool_high, pool_low, pool_clean, rms
            )
        if "dmlt_qpaired13" in wanted_ablations:
            ablations["dmlt_qpaired13"] = 13
        dmlt_fit: dmlt.DMLTOrthFit | None = None
        if need_dmlt:
            suite = dmlt.fit_dmlt_orth_suite(
                train_seqs,
                labels,
                pairs,
                raw_texts,
                select_seqs,
                select_labels,
                ablations=ablations,
                n_train_renderings=n_train_renderings,
                n_sel_conditions=n_sel_conditions,
                pool_high=pool_high,
                pool_low=pool_low,
                candidate_ranks=CANDIDATE_RANKS if need_guarded else (),
                reports=reports,
                lambdas=LAMBDAS,
                stack_lambdas=STACK_LAMBDAS,
                n_folds=N_FOLDS,
                fold_seed=fold_seed,
                device=device,
                **shared.dmlt_kwargs(),
            )
            dmlt_fit = suite.guarded
            dmlt_fits = dict(suite.ablations)
            if dmlt_fit is not None and dmlt_name in wanted:
                dmlt_fits = {dmlt_name: dmlt_fit, **dmlt_fits}
            for name, fit in dmlt_fits.items():
                results[name] = (
                    fit.select_scores,
                    fit.report_scores,
                    {
                        "selected_rank": fit.selected_rank,
                        "stack_lambda": fit.stacker.lam,
                        "criterion": fit.criterion,
                    },
                )
                if name in (dmlt_name, "dmlt_no_orth"):
                    directions[name] = (fit.steering_directions(), None)
                predictors[name] = (_make_dmlt_scorer(fit), None)

        qpaired_anchor: sc.AnchorLRResult | None = None
        if (
            suffix == ""
            and dmlt_fit is not None
            and ({"layer_mix_qpaired", "hallutracer_qpaired"} & wanted)
        ):
            qpaired_anchor = shared.anchor_lr(
                labels,
                select_seqs,
                select_labels,
                n_sel_conditions=n_sel_conditions,
                basis=dmlt_fit.basis,
                lambdas=LAMBDAS,
                device=device,
            )

        if (
            suffix == ""
            and "layer_mix_qpaired" in wanted
            and dmlt_fit is not None
        ):
            lm_q = sc.fit_layer_mix(
                train_seqs,
                labels,
                select_seqs,
                select_labels,
                n_train_renderings=1,
                n_sel_conditions=n_sel_conditions,
                standardizer=std,
                basis=dmlt_fit.basis,
                reports=reports,
                lambdas=LAMBDAS,
                device=device,
                anchor_lr=qpaired_anchor,
            )
            results["layer_mix_qpaired"] = (
                lm_q.select_scores,
                lm_q.report_scores,
                dict(lm_q.params),
            )
            predictors["layer_mix_qpaired"] = (lm_q.score_sequences, None)

        if (
            suffix == ""
            and "hallutracer_qpaired" in wanted
            and dmlt_fit is not None
        ):
            ht_q = sc.fit_hallutracer(
                train_seqs,
                labels,
                select_seqs,
                select_labels,
                n_train_renderings=1,
                n_sel_conditions=n_sel_conditions,
                standardizer=std,
                basis=dmlt_fit.basis,
                reports=reports,
                lambdas=LAMBDAS,
                device=device,
                anchor_lr=qpaired_anchor,
            )
            results["hallutracer_qpaired"] = (
                ht_q.select_scores,
                ht_q.report_scores,
                dict(ht_q.params),
            )
            predictors["hallutracer_qpaired"] = (ht_q.score_sequences, None)
        del qpaired_anchor

        if suffix == "" and "mlp_stack" in wanted:
            mlp_fit, mlp_predict = _fit_mlp_stack(
                train_seqs=train_seqs,
                labels=labels,
                pairs=pairs,
                raw_texts=raw_texts,
                select_seqs=select_seqs,
                select_labels=select_labels,
                n_train_renderings=n_train_renderings,
                n_sel_conditions=n_sel_conditions,
                reports=reports,
                seed=seed,
                fold_seed=fold_seed,
                device=device,
            )
            results["mlp_stack"] = (
                mlp_fit.select_scores,
                mlp_fit.report_scores,
                {
                    "aggregator_alpha": mlp_fit.aggregator_alpha,
                    "criterion": mlp_fit.criterion,
                },
            )
            predictors["mlp_stack"] = (mlp_predict, None)

        def _record_comp(name: str, fit: sc.ComparatorFit) -> None:
            _record_comparator_fit(name, fit, results, directions, predictors)

        need_unproj_anchor = bool(
            {
                f"l2_lr{suffix}",
                f"layer_mix{suffix}",
                f"hallutracer{suffix}",
                f"logistic_stack{suffix}",
            }
            & wanted
        )
        unproj_anchor = (
            shared.anchor_lr(
                labels,
                select_seqs,
                select_labels,
                n_sel_conditions=n_sel_conditions,
                lambdas=LAMBDAS,
                device=device,
            )
            if need_unproj_anchor
            else None
        )

        if f"l2_lr{suffix}" in wanted:
            _record_comp(
                f"l2_lr{suffix}",
                sc.fit_l2_lr(
                    train_seqs,
                    labels,
                    select_seqs,
                    select_labels,
                    n_train_renderings=n_train_renderings,
                    n_sel_conditions=n_sel_conditions,
                    standardizer=std,
                    reports=reports,
                    lambdas=LAMBDAS,
                    device=device,
                    anchor_lr=unproj_anchor,
                ),
            )
        if f"diff_mean{suffix}" in wanted:
            _record_comp(
                f"diff_mean{suffix}",
                sc.fit_diff_mean(
                    train_seqs,
                    labels,
                    select_seqs,
                    select_labels,
                    n_train_renderings=n_train_renderings,
                    n_sel_conditions=n_sel_conditions,
                    standardizer=std,
                    reports=reports,
                ),
            )
        if f"layer_mix{suffix}" in wanted:
            _record_comp(
                f"layer_mix{suffix}",
                sc.fit_layer_mix(
                    train_seqs,
                    labels,
                    select_seqs,
                    select_labels,
                    n_train_renderings=n_train_renderings,
                    n_sel_conditions=n_sel_conditions,
                    standardizer=std,
                    reports=reports,
                    lambdas=LAMBDAS,
                    device=device,
                    anchor_lr=unproj_anchor,
                ),
            )
        if f"hallutracer{suffix}" in wanted:
            _record_comp(
                f"hallutracer{suffix}",
                sc.fit_hallutracer(
                    train_seqs,
                    labels,
                    select_seqs,
                    select_labels,
                    n_train_renderings=n_train_renderings,
                    n_sel_conditions=n_sel_conditions,
                    standardizer=std,
                    reports=reports,
                    lambdas=LAMBDAS,
                    device=device,
                    anchor_lr=unproj_anchor,
                ),
            )
        if f"logistic_stack{suffix}" in wanted:
            _record_comp(
                f"logistic_stack{suffix}",
                sc.fit_logistic_stack(
                    train_seqs,
                    labels,
                    pairs,
                    raw_texts,
                    select_seqs,
                    select_labels,
                    n_train_renderings=n_train_renderings,
                    n_sel_conditions=n_sel_conditions,
                    standardizer=std,
                    fold_standardizers=shared.fold_standardizers(),
                    reports=reports,
                    lambdas=LAMBDAS,
                    n_folds=N_FOLDS,
                    fold_seed=fold_seed,
                    device=device,
                    anchor_lr=unproj_anchor,
                    train_last=shared.train_last(),
                ),
            )
        del unproj_anchor
        shared.release_anchor_lr()
        shared.release_last()

        if f"attention_probe{suffix}" in wanted:
            _record_comp(
                f"attention_probe{suffix}",
                sc.fit_attention_probe(
                    train_seqs,
                    labels,
                    select_seqs,
                    select_labels,
                    n_train_renderings=n_train_renderings,
                    n_sel_conditions=n_sel_conditions,
                    standardizer=std,
                    reports=reports,
                    lambdas=NEURAL_LAMBDAS,
                    seed=seed,
                    device=device,
                    epochs=_neural_epochs(60),
                    train_mean=shared.train_mean(),
                ),
            )
        if f"multimax{suffix}" in wanted:
            _record_comp(
                f"multimax{suffix}",
                sc.fit_multimax(
                    train_seqs,
                    labels,
                    select_seqs,
                    select_labels,
                    n_train_renderings=n_train_renderings,
                    n_sel_conditions=n_sel_conditions,
                    standardizer=std,
                    reports=reports,
                    mlp_width=KRAMAR_MLP_WIDTH,
                    n_heads=KRAMAR_HEADS,
                    lambdas=NEURAL_LAMBDAS,
                    seed=seed,
                    device=device,
                    epochs=_neural_epochs(50),
                ),
            )
        if f"rolling_mean_attention{suffix}" in wanted:
            _record_comp(
                f"rolling_mean_attention{suffix}",
                sc.fit_rolling_mean_attention(
                    train_seqs,
                    labels,
                    select_seqs,
                    select_labels,
                    n_train_renderings=n_train_renderings,
                    n_sel_conditions=n_sel_conditions,
                    standardizer=std,
                    reports=reports,
                    mlp_width=KRAMAR_MLP_WIDTH,
                    n_heads=KRAMAR_HEADS,
                    lambdas=NEURAL_LAMBDAS,
                    seed=seed,
                    device=device,
                    epochs=_neural_epochs(50),
                ),
            )
        if f"ema_max{suffix}" in wanted:
            ema_cm = (
                ema_loader_factory()
                if ema_loader_factory is not None
                else nullcontext()
            )
            with ema_cm as ema_loader:
                ema_fit = sc.fit_ema_max(
                    None if ema_loader is not None else train_seqs,
                    labels,
                    select_seqs,
                    select_labels,
                    n_train_renderings=n_train_renderings,
                    n_sel_conditions=n_sel_conditions,
                    standardizer=std,
                    reports=reports,
                    lambdas=NEURAL_LAMBDAS,
                    seed=seed,
                    device=device,
                    epochs=_neural_epochs(50),
                    train_chunk_loader=ema_loader,
                )
            _record_comp(f"ema_max{suffix}", ema_fit)
        if f"goodfire_rolling_max{suffix}" in wanted:
            _record_comp(
                f"goodfire_rolling_max{suffix}",
                sc.fit_goodfire_rolling_max(
                    train_seqs,
                    labels,
                    select_seqs,
                    select_labels,
                    n_train_renderings=n_train_renderings,
                    n_sel_conditions=n_sel_conditions,
                    standardizer=std,
                    reports=reports,
                    lambdas=LAMBDAS,
                    device=device,
                    train_mean=shared.train_mean(),
                ),
            )
        shared.release_mean()
        if f"goodfire_cov_span{suffix}" in wanted:
            _record_comp(
                f"goodfire_cov_span{suffix}",
                sc.fit_goodfire_cov_span(
                    train_seqs,
                    labels,
                    select_seqs,
                    select_labels,
                    n_train_renderings=n_train_renderings,
                    n_sel_conditions=n_sel_conditions,
                    standardizer=std,
                    reports=reports,
                    rank=GOODFIRE_RANK,
                    lambdas=NEURAL_LAMBDAS,
                    seed=seed,
                    device=device,
                    epochs=_neural_epochs(50),
                ),
            )
        if f"far_efc{suffix}" in wanted:
            _record_comp(
                f"far_efc{suffix}",
                sc.fit_far_efc(
                    train_seqs,
                    labels,
                    select_seqs,
                    select_labels,
                    n_train_renderings=n_train_renderings,
                    n_sel_conditions=n_sel_conditions,
                    standardizer=std,
                    reports=reports,
                    d_proj=EFC_PROJ_DIM,
                    n_factors=EFC_FACTORS,
                    lambdas=NEURAL_LAMBDAS,
                    seed=seed,
                    device=device,
                    epochs=_neural_epochs(50),
                ),
            )
        if suffix == "_aug" and "care" in wanted:
            _record_comp(
                "care",
                sc.fit_care(
                    train_seqs,
                    labels,
                    select_seqs,
                    select_labels,
                    n_train_renderings=n_train_renderings,
                    n_sel_conditions=n_sel_conditions,
                    standardizer=std,
                    reports=reports,
                    lambdas=NEURAL_LAMBDAS,
                    vrex_betas=CARE_VREX_BETAS,
                    seed=seed,
                    device=device,
                    epochs=_neural_epochs(80),
                ),
            )
        if f"tfidf{suffix}" in wanted:
            _record_comp(
                f"tfidf{suffix}",
                sc.fit_tfidf_control(
                    train_texts,
                    labels,
                    select_texts,
                    select_labels,
                    n_train_renderings=n_train_renderings,
                    n_sel_conditions=n_sel_conditions,
                    reports=report_texts,
                    lambdas=LAMBDAS,
                ),
            )
    finally:
        shared.release_tokens()
    return results, directions, predictors


def cuda_device_name() -> str | None:
    """Returns active CUDA device name or None when CUDA is unavailable."""
    if not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_name()


def refused_gpu(model: str, device_name: str | None) -> bool:
    """Returns True if section 10 forbids running `model` on `device_name`."""
    if model not in LARGE_MODELS or not device_name:
        return False
    return any(re.search(rf"\b{gpu}\b", device_name) for gpu in SMALL_GPUS)


def load_reader_model(
    key: str, *, device: str | torch.device | None = None
) -> LoadedModel:
    """Loads a checkpoint in float32 for I3 extraction (section 2.1)."""
    return i2.load_reader_model(key, device=device)


def _git_dirty_outside(run_dir: RunDir) -> bool | None:
    """Returns whether a tracked file outside `run_dir` differs from HEAD.

    Args:
        run_dir: The run directory whose own files are left out.

    Returns:
        False when only files inside `run_dir` (or none) differ, True when
        any other tracked file differs, and None when git cannot tell or the
        run directory is not strictly inside the repository.
    """
    source = exp_base._SOURCE_DIR
    top = exp_base._git(["rev-parse", "--show-toplevel"], source)
    if top is None:
        return None
    try:
        rel = run_dir.path.resolve().relative_to(Path(top).resolve())
    except ValueError:
        return None
    if rel == Path():
        return None
    status = exp_base._git(
        [
            "status",
            "--porcelain",
            "--untracked-files=no",
            "--",
            ":/",
            f":(top,exclude,literal){rel.as_posix()}",
        ],
        source,
    )
    return None if status is None else bool(status)


def _task_marker_path(run_dir: RunDir, task: str) -> Path:
    """Returns the path of `resume/task_<task>.json` in `run_dir`."""
    return run_dir.path / RESUME_DIR / f"task_{task}.json"


def _file_sha256(path: Path) -> str:
    """Returns the hex sha256 of the file at `path`."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _marker_identity(run_dir: RunDir, *, device: str) -> dict[str, Any]:
    """Returns the commit, config and device a task marker must match.

    Args:
        run_dir: The fit run directory.
        device: CUDA device name of this session, or "cpu".

    Returns:
        The `git_sha`, `config` and `device` entries, in marker key order.
    """
    return {
        "git_sha": run_dir.meta.get("git_sha"),
        "config": run_dir.config,
        "device": device,
    }


def _write_task_marker(
    run_dir: RunDir,
    task: str,
    *,
    device: str,
    checks: Mapping[str, Any],
    timings: Mapping[str, Any],
    ood: Mapping[str, Any],
    files: Sequence[str],
) -> Path:
    """Records atomically that `task` finished, so a restart can skip it.

    Args:
        run_dir: The fit run directory.
        task: The finished task.
        device: CUDA device name, or "cpu" without CUDA.
        checks: The task's entry of `checks.json`.
        timings: The task's extraction and fit timings, in order.
        ood: The task's slice of `ood_anchors.json`.
        files: Names of the task's files in `run_dir`, hashed with sha256.

    Returns:
        The path of `resume/task_<task>.json`.
    """
    path = _task_marker_path(run_dir, task)
    path.parent.mkdir(exist_ok=True)
    marker = {
        "task": task,
        **_marker_identity(run_dir, device=device),
        "checks": checks,
        "timings": timings,
        "ood": ood,
        "files": {name: _file_sha256(run_dir.path / name) for name in files},
    }
    exp_base._atomic_write_json(path, exp_base._to_jsonable(marker))
    return path


def _load_task_marker(run_dir: RunDir, task: str) -> dict[str, Any] | None:
    """Returns the parsed marker of `task` as written by `_write_task_marker`.

    Args:
        run_dir: The fit run directory.
        task: The task to look up.

    Returns:
        The marker, or None when there is none, it cannot be read, or it is
        not a JSON object for `task`.
    """
    path = _task_marker_path(run_dir, task)
    if not path.is_file():
        return None
    try:
        marker = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(marker, dict) or marker.get("task") != task:
        return None
    return marker


def _check_marker_identity(
    run_dir: RunDir, task: str, marker: Mapping[str, Any], *, device: str
) -> None:
    """Refuses a marker written by another commit, config or device.

    Args:
        run_dir: The fit run directory.
        task: The task the marker belongs to.
        marker: The marker, as `_load_task_marker` returns it.
        device: CUDA device name of this session, or "cpu".

    Raises:
        ValueError: If the marker's git_sha, config or device differs from
            this run's.
    """
    for field, want in _marker_identity(run_dir, device=device).items():
        if marker.get(field) != want:
            raise ValueError(
                f"resume marker {_task_marker_path(run_dir, task)} does not "
                f"match this run: {field} is {marker.get(field)!r} there and "
                f"{want!r} here; delete the marker to rerun the task or use a "
                "new run directory"
            )


def _load_task_markers(
    run_dir: RunDir, tasks: Sequence[str], *, device: str
) -> dict[str, dict[str, Any]]:
    """Loads and checks every existing marker of `tasks` before any task runs.

    Args:
        run_dir: The fit run directory.
        tasks: The tasks of this run, in order.
        device: CUDA device name of this session, or "cpu".

    Returns:
        The markers by task. A task whose marker is missing, unreadable or
        written for another task is left out, so it runs again.

    Raises:
        ValueError: If a marker comes from another commit, config or device.
    """
    markers: dict[str, dict[str, Any]] = {}
    for task in tasks:
        marker = _load_task_marker(run_dir, task)
        if marker is not None:
            _check_marker_identity(run_dir, task, marker, device=device)
            markers[task] = marker
    return markers


def _intact_task_marker(
    run_dir: RunDir, marker: dict[str, Any] | None, *, files: Sequence[str]
) -> dict[str, Any] | None:
    """Returns the marker of a finished task when its state and files hold.

    Args:
        run_dir: The fit run directory.
        marker: The task's marker from `_load_task_markers`, or None.
        files: Names of the task's files the marker must cover.

    Returns:
        The marker, or None when there is none, its `checks`, `timings` or
        `ood` entry is missing or not a JSON object, or one of its files is
        missing or differs from its recorded sha256 (the task then runs
        again).
    """
    if marker is None:
        return None
    if not all(
        isinstance(marker.get(key), dict)
        for key in ("checks", "timings", "ood")
    ):
        return None
    recorded = marker.get("files")
    if not isinstance(recorded, dict) or sorted(recorded) != sorted(files):
        return None
    for name, digest in recorded.items():
        file = run_dir.path / name
        if not file.is_file() or _file_sha256(file) != digest:
            return None
    return marker


def _task_ood_slice(
    ood_summary: Mapping[str, Any], task: str
) -> dict[str, Any]:
    """Returns the part of `ood_anchors.json` that `task` filled.

    Args:
        ood_summary: The run's `ood_anchors.json` payload so far.
        task: A task whose OOD passes have run.

    Returns:
        The task's suppression entry, if any, and for `truth_universal` the
        compound, TruthfulQA and LODO anchors too.
    """
    out: dict[str, Any] = {}
    if task in ood_summary["suppression"]:
        out["suppression"] = ood_summary["suppression"][task]
    if task == "truth_universal":
        for key in _TRUTH_OOD_KEYS:
            out[key] = ood_summary[key]
    return out


def _restore_task(
    marker: Mapping[str, Any],
    task: str,
    *,
    checks: dict[str, Any],
    timings: dict[str, Any],
    ood_summary: dict[str, Any],
) -> None:
    """Puts a skipped task's state back, as if it had just run.

    The three dicts are updated in place, in the order an uninterrupted run
    fills them, so the end files keep the same JSON key order.

    Args:
        marker: The task's marker, as `_intact_task_marker` returns it.
        task: The skipped task.
        checks: The run's `checks.json` payload; `checks[task]` is replaced
            by the marker's checks.
        timings: The run's timings; the task's extraction and fit timings
            are added.
        ood_summary: The run's `ood_anchors.json` payload; the task's
            suppression entry (and, for `truth_universal`, the compound,
            TruthfulQA and LODO anchors) is put back.
    """
    checks[task] = marker["checks"]
    timings.update(marker["timings"])
    ood = marker["ood"]
    if "suppression" in ood:
        ood_summary["suppression"][task] = ood["suppression"]
    for key in _TRUTH_OOD_KEYS:
        if key in ood:
            ood_summary[key] = ood[key]


def _unit_dir(run_dir: RunDir, task: str) -> Path:
    """Returns the path of `resume/units/<task>` in `run_dir`."""
    return run_dir.path / RESUME_DIR / RESUME_UNITS_DIR / task


def _unit_paths(run_dir: RunDir, task: str, unit: str) -> tuple[Path, Path]:
    """Returns `(npz_path, json_path)` for an intra-task unit checkpoint."""
    base = _unit_dir(run_dir, task)
    return base / f"{unit}.npz", base / f"{unit}.json"


def _clean_unit_name(regime: Regime, size: int) -> str:
    """Returns the unit checkpoint stem for clean `(regime, size)`."""
    return f"clean_{regime}_n{size}"


def _aug_unit_name(size: int, draw_idx: int) -> str:
    """Returns the unit checkpoint stem for augmented `(size, draw_idx)`."""
    return f"aug_regime2_n{size}_d{draw_idx}"


def _aug_draw_units(
    task: str, size: int, draw_idx: int
) -> dict[str, tuple[str, ...]]:
    """Returns the units of one augmented draw and the readers of each.

    Args:
        task: Task name.
        size: Pair count of the draw.
        draw_idx: Zero-based draw index.

    Returns:
        Unit stem to its readers: one unit with all of `AUG_READERS`, or two
        (`_g1`, `_g2`) at the task's largest size. A group without readers
        has no unit.
    """
    stem = _aug_unit_name(size, draw_idx)
    if size != max(n for n, _ in DRAW_SIZES[task]):
        return {stem: AUG_READERS}
    groups = {
        f"{stem}_g1": tuple(r for r in AUG_READERS if r in _H2_MARGIN_READERS),
        f"{stem}_g2": tuple(
            r for r in AUG_READERS if r not in _H2_MARGIN_READERS
        ),
    }
    return {unit: readers for unit, readers in groups.items() if readers}


def _selected_units(tasks: Sequence[TaskName]) -> frozenset[str] | None:
    """Returns the `<task>/<unit>` names this process fits, or None for all.

    Args:
        tasks: Tasks of this run.

    Returns:
        The units matched by `UNIT_FILTER_ENV`, or None when it is unset.

    Raises:
        ValueError: If a pattern matches no unit.
    """
    raw = os.environ.get(UNIT_FILTER_ENV, "").strip()
    if not raw:
        return None
    names = []
    for task in tasks:
        for size, n_draws in DRAW_SIZES[task]:
            units = [_clean_unit_name(regime, size) for regime in REGIMES]
            for draw_idx in range(n_draws):
                units += _aug_draw_units(task, size, draw_idx)
            names += [f"{task}/{unit}" for unit in units]
    selected: set[str] = set()
    for pattern in (part.strip() for part in raw.split(",")):
        hits = [name for name in names if fnmatchcase(name, pattern)]
        if not hits:
            raise ValueError(f"{UNIT_FILTER_ENV} matches no unit: {pattern!r}")
        selected.update(hits)
    return frozenset(selected)


def _write_unit_checkpoint(
    run_dir: RunDir,
    task: str,
    unit: str,
    *,
    device: str,
    arrays: Mapping[str, NDArray[Any]],
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    """Writes `<unit>.npz` (`allow_pickle=False`) and `<unit>.json` atomically.

    Args:
        run_dir: The fit run directory.
        task: Task name owning the unit.
        unit: Unit stem (clean, aug, or controls).
        device: CUDA device name, or "cpu" without CUDA.
        arrays: Arrays saved into `<unit>.npz`, in order.
        payload: JSON-serializable unit metadata payload.

    Returns:
        The written JSON marker dictionary.
    """
    npz_path, json_path = _unit_paths(run_dir, task, unit)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    exp_base._atomic_write(
        npz_path,
        lambda handle: np.savez(handle, allow_pickle=False, **arrays),
    )
    marker: dict[str, Any] = {
        "task": task,
        "unit": unit,
        **_marker_identity(run_dir, device=device),
        "array_file": npz_path.name,
        "array_sha256": _file_sha256(npz_path),
        "array_keys": list(arrays),
        "payload": exp_base._to_jsonable(payload),
    }
    exp_base._atomic_write_json(json_path, exp_base._to_jsonable(marker))
    return marker


def _load_unit_marker(
    path: Path, *, task: str, unit: str
) -> dict[str, Any] | None:
    """Returns the parsed unit marker at `path`, or None if unreadable."""
    if not path.is_file():
        return None
    try:
        marker = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return None
    if (
        not isinstance(marker, dict)
        or marker.get("task") != task
        or marker.get("unit") != unit
    ):
        return None
    return marker


def _check_unit_identity(
    run_dir: RunDir, path: Path, marker: Mapping[str, Any], *, device: str
) -> None:
    """Refuses a unit marker written by another commit, config or device.

    Args:
        run_dir: The fit run directory.
        path: Path of the unit marker file.
        marker: Parsed unit marker dictionary.
        device: CUDA device name of this session, or "cpu".

    Raises:
        ValueError: If `git_sha`, `config`, or `device` differs from this run.
    """
    for field, want in _marker_identity(run_dir, device=device).items():
        if marker.get(field) != want:
            raise ValueError(
                f"resume unit marker {path} does not match this run: "
                f"{field} is {marker.get(field)!r} there and {want!r} here; "
                "delete the resume directory to rerun the task or use a new "
                "run directory"
            )


def _load_unit_markers(
    run_dir: RunDir, tasks: Sequence[str], *, device: str
) -> dict[str, dict[str, dict[str, Any]]]:
    """Loads and identity-checks all unit markers for `tasks` before model load.

    Args:
        run_dir: The fit run directory.
        tasks: Tasks of this run, in order.
        device: CUDA device name of this session, or "cpu".

    Returns:
        Nested mapping `task -> unit -> marker` for readable unit markers.

    Raises:
        ValueError: If any readable unit marker mismatches commit, config, or
            device, or holds a whole augmented draw at the largest size.
    """
    by_task: dict[str, dict[str, dict[str, Any]]] = {}
    for task in tasks:
        unit_dir = _unit_dir(run_dir, task)
        if not unit_dir.is_dir():
            continue
        max_size = max(size for size, _ in DRAW_SIZES[task])
        task_units: dict[str, dict[str, Any]] = {}
        for path in sorted(unit_dir.glob("*.json")):
            unit = path.stem
            if re.fullmatch(rf"aug_regime2_n{max_size}_d\d+", unit):
                raise ValueError(
                    f"resume unit marker {path} holds all readers of an "
                    "augmented draw at the largest size, which is now saved "
                    f"as two units ({unit}_g1 and {unit}_g2); delete the "
                    "resume directory to rerun the task or use a new run "
                    "directory"
                )
            marker = _load_unit_marker(path, task=task, unit=unit)
            if marker is None:
                continue
            _check_unit_identity(run_dir, path, marker, device=device)
            task_units[unit] = marker
        if task_units:
            by_task[task] = task_units
    return by_task


def _expected_unit_array_keys(
    readers: Sequence[str], scored_readers: Sequence[str], *, has_ood: bool
) -> list[str]:
    """Returns the canonical `.npz` key list for a clean or aug unit."""
    keys = [f"sel.{r}" for r in readers]
    keys.extend(f"test.{r}" for r in scored_readers)
    keys.extend(f"sup.{r}" for r in scored_readers)
    if has_ood:
        keys.extend(f"ood_comp_clean.{r}" for r in scored_readers)
        keys.extend(f"ood_comp_against.{r}" for r in scored_readers)
        keys.extend(f"ood_tqa.{r}" for r in scored_readers)
    return keys


def _load_unit_npz(
    npz_path: Path, expected_keys: Sequence[str]
) -> dict[str, NDArray[Any]] | None:
    """Loads `<unit>.npz` with `allow_pickle=False` and validates keys."""
    try:
        with np.load(npz_path, allow_pickle=False) as npz:
            if npz.files != list(expected_keys):
                return None
            return {key: np.asarray(npz[key]) for key in expected_keys}
    except (OSError, ValueError, EOFError, zipfile.BadZipFile, zlib.error):
        return None


def _intact_unit_base(
    run_dir: RunDir,
    task: str,
    unit: str,
    marker: dict[str, Any] | None,
) -> tuple[Path, list[str], dict[str, Any]] | None:
    """Verifies base file digest and structure of a unit checkpoint."""
    if marker is None:
        return None
    npz_path, _ = _unit_paths(run_dir, task, unit)
    if marker.get("array_file") != npz_path.name:
        return None
    digest = marker.get("array_sha256")
    if (
        not isinstance(digest, str)
        or not npz_path.is_file()
        or _file_sha256(npz_path) != digest
    ):
        return None
    array_keys = marker.get("array_keys")
    payload = marker.get("payload")
    if (
        not isinstance(array_keys, list)
        or not all(isinstance(k, str) for k in array_keys)
        or not isinstance(payload, dict)
    ):
        return None
    return npz_path, array_keys, payload


def _intact_controls_unit(
    run_dir: RunDir,
    task: str,
    marker: dict[str, Any] | None,
    *,
    n_sel: int,
    n_sel_conds: int,
    n_test: int,
    n_ep: int,
) -> dict[str, Any] | None:
    """Returns `marker` when the `controls` unit checkpoint is intact.

    Args:
        run_dir: The fit run directory.
        task: Task name owning the unit.
        marker: Pre-validated unit marker dict, or None.
        n_sel: Number of selection examples.
        n_sel_conds: Number of selection conditions.
        n_test: Number of test examples.
        n_ep: Number of test endpoint conditions.

    Returns:
        The intact marker dict, or None if missing, modified, or malformed.
    """
    base = _intact_unit_base(run_dir, task, _CONTROLS_UNIT, marker)
    if base is None:
        return None
    npz_path, array_keys, _ = base
    expected_shapes = {
        "sel_zero_shot": (n_sel, n_sel_conds),
        "sel_entropy": (n_sel, n_sel_conds),
        "ep_zs": (n_test, n_ep),
        "ep_ent": (n_test, n_ep),
        "sup_zs": (n_test,),
        "sup_ent": (n_test,),
    }
    expected_keys = list(expected_shapes)
    if array_keys != expected_keys:
        return None
    arrs = _load_unit_npz(npz_path, expected_keys)
    if arrs is None:
        return None
    for key, shape in expected_shapes.items():
        if arrs[key].dtype != np.float64 or arrs[key].shape != shape:
            return None
    return marker


def _intact_clean_unit(
    run_dir: RunDir,
    task: str,
    regime: Regime,
    size: int,
    n_draws: int,
    marker: dict[str, Any] | None,
    *,
    need_steering: bool,
    need_ood: bool,
) -> dict[str, Any] | None:
    """Returns `marker` when a clean `(regime, size)` unit checkpoint holds.

    Args:
        run_dir: The fit run directory.
        task: Task name owning the unit.
        regime: Regime (`regime1` or `regime2`).
        size: Pair count of the training draw size.
        n_draws: Number of draws expected at `size`.
        marker: Pre-validated unit marker dict, or None.
        need_steering: Whether steering records must be present in payload.
        need_ood: Whether `truth_universal` OOD arrays must be present.

    Returns:
        The intact marker dict, or None if missing, modified, or malformed.
    """
    unit = _clean_unit_name(regime, size)
    base = _intact_unit_base(run_dir, task, unit, marker)
    if base is None:
        return None
    npz_path, array_keys, payload = base
    if (
        payload.get("kind") != "clean"
        or payload.get("regime") != regime
        or payload.get("size") != size
        or payload.get("n_draws") != n_draws
        or bool(payload.get("has_ood")) != need_ood
    ):
        return None
    readers = payload.get("readers")
    scored_readers = payload.get("scored_readers")
    audits = payload.get("audits")
    if (
        not isinstance(readers, list)
        or not readers
        or not all(isinstance(r, str) for r in readers)
        or not isinstance(scored_readers, list)
        or not all(isinstance(r, str) for r in scored_readers)
        or not isinstance(audits, dict)
        or list(audits) != [str(d) for d in range(n_draws)]
        or not all(isinstance(audits[str(d)], dict) for d in range(n_draws))
    ):
        return None
    if need_steering and not isinstance(payload.get("steering"), dict):
        return None
    expected_keys = _expected_unit_array_keys(
        readers, scored_readers, has_ood=need_ood
    )
    if array_keys != expected_keys:
        return None
    if _load_unit_npz(npz_path, expected_keys) is None:
        return None
    return marker


def _intact_aug_unit(
    run_dir: RunDir,
    task: str,
    unit: str,
    size: int,
    draw_idx: int,
    marker: dict[str, Any] | None,
    *,
    want_readers: Sequence[str],
    need_ood: bool,
) -> dict[str, Any] | None:
    """Returns `marker` when a unit of an aug `(size, draw_idx)` draw holds.

    Args:
        run_dir: The fit run directory.
        task: Task name owning the unit.
        unit: Unit stem, from `_aug_draw_units`.
        size: Pair count of the training draw size.
        draw_idx: Zero-based draw index.
        marker: Pre-validated unit marker dict, or None.
        want_readers: The readers of the unit, in any order.
        need_ood: Whether `truth_universal` OOD arrays must be present.

    Returns:
        The intact marker dict, or None if missing, modified, or malformed.
    """
    base = _intact_unit_base(run_dir, task, unit, marker)
    if base is None:
        return None
    npz_path, array_keys, payload = base
    if (
        payload.get("kind") != "aug"
        or payload.get("regime") != "regime2"
        or payload.get("size") != size
        or payload.get("draw_idx") != draw_idx
        or bool(payload.get("has_ood")) != need_ood
    ):
        return None
    readers = payload.get("readers")
    scored_readers = payload.get("scored_readers")
    if (
        not isinstance(readers, list)
        or not readers
        or not all(isinstance(r, str) for r in readers)
        or sorted(readers) != sorted(want_readers)
        or not isinstance(scored_readers, list)
        or not all(isinstance(r, str) for r in scored_readers)
        or not isinstance(payload.get("audits"), dict)
        or not isinstance(payload.get("aug_cache_mode"), dict)
    ):
        return None
    expected_keys = _expected_unit_array_keys(
        readers, scored_readers, has_ood=need_ood
    )
    if array_keys != expected_keys:
        return None
    if _load_unit_npz(npz_path, expected_keys) is None:
        return None
    return marker


def _write_aug_units(
    run_dir: RunDir,
    task: str,
    units: Mapping[str, Sequence[str]],
    *,
    device: str,
    arrays: Mapping[str, NDArray[Any]],
    payload: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Writes the readers of one augmented fit as the units of its draw.

    Args:
        run_dir: The fit run directory.
        task: Task name owning the units.
        units: Unit stem to its readers, which the fit covers.
        device: CUDA device name, or "cpu" without CUDA.
        arrays: Arrays of the fit, keyed as in a unit `.npz`.
        payload: Payload of the fit, whose readers are those of all `units`.

    Returns:
        The written marker of each unit.
    """
    markers: dict[str, dict[str, Any]] = {}
    for unit, unit_readers in units.items():
        readers = [r for r in payload["readers"] if r in unit_readers]
        scored = [r for r in payload["scored_readers"] if r in unit_readers]
        keys = _expected_unit_array_keys(
            readers, scored, has_ood=payload["has_ood"]
        )
        markers[unit] = _write_unit_checkpoint(
            run_dir,
            task,
            unit,
            device=device,
            arrays={key: arrays[key] for key in keys},
            payload={
                **payload,
                "readers": readers,
                "scored_readers": scored,
                "audits": {r: payload["audits"][r] for r in readers},
            },
        )
    return markers


def _draw_cache_modes(
    modes: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Returns the `aug_cache_modes` entries of one augmented draw.

    Args:
        modes: The `aug_cache_mode` record of each unit of the draw.

    Returns:
        One entry when the units agree on all but `budget_bytes`, which
        follows the free disk space and then holds the smaller budget. Units
        that ran with another cache mode have one entry each, with its name
        in `unit`.
    """
    records = list(modes.values())
    budget = {"budget_bytes": min(m["budget_bytes"] for m in records)}
    first = {**records[0], **budget}
    if all({**record, **budget} == first for record in records):
        return [first]
    return [{**record, "unit": unit} for unit, record in modes.items()]


def _read_aug_draw(
    run_dir: RunDir,
    task: str,
    size: int,
    draw_idx: int,
    markers: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
    """Reads one augmented draw from its units.

    Args:
        run_dir: The fit run directory.
        task: Task name owning the units.
        size: Pair count of the draw.
        draw_idx: Zero-based draw index.
        markers: Validated markers of all units of the draw, by unit stem.

    Returns:
        The `readers`, `scored_readers`, `audits` and `aug_cache_modes` of
        the draw, with the readers in the order of one fit of them all (that
        of the first unit's cache mode), and the arrays of all its units.
    """
    payloads: dict[str, Mapping[str, Any]] = {}
    arrays: dict[str, NDArray[Any]] = {}
    for unit in _aug_draw_units(task, size, draw_idx):
        npz_path, _ = _unit_paths(run_dir, task, unit)
        unit_arrs = _load_unit_npz(npz_path, markers[unit]["array_keys"])
        assert unit_arrs is not None
        arrays.update(unit_arrs)
        payloads[unit] = markers[unit]["payload"]
    modes = {unit: p["aug_cache_mode"] for unit, p in payloads.items()}
    order = _AUG_FIT_ORDER[next(iter(modes.values()))["mode"]]
    audits = {r: a for p in payloads.values() for r, a in p["audits"].items()}
    joined: dict[str, Any] = {
        key: sorted(
            (r for p in payloads.values() for r in p[key]), key=order.index
        )
        for key in ("readers", "scored_readers")
    }
    joined["audits"] = {r: audits[r] for r in joined["readers"]}
    joined["aug_cache_modes"] = _draw_cache_modes(modes)
    return joined, arrays


def _cleanup_task_units(run_dir: RunDir, task: str) -> None:
    """Removes `resume/units/<task>/` (and `resume/units/` if empty)."""
    unit_dir = _unit_dir(run_dir, task)
    if unit_dir.exists():
        shutil.rmtree(unit_dir)
    units_root = unit_dir.parent
    if units_root.is_dir() and not any(units_root.iterdir()):
        units_root.rmdir()


@dataclass(frozen=True)
class _FittedPredictor:
    """Detached-CPU scorer for streaming test evaluation."""

    regime: Regime
    size: int
    draw_idx: int
    reader: str
    seq_fn: SeqScorer | None = None
    text_fn: TextScorer | None = None


def _write_controls_checkpoint(
    run_dir: RunDir,
    task: str,
    *,
    device: str,
    sel_zs: Float64Array,
    sel_ent: Float64Array,
    ep_zs: Float64Array,
    ep_ent: Float64Array,
    sup_zs: Float64Array,
    sup_ent: Float64Array,
) -> dict[str, Any]:
    """Atomically writes the `controls` unit checkpoint for `task`."""
    return _write_unit_checkpoint(
        run_dir,
        task,
        _CONTROLS_UNIT,
        device=device,
        arrays={
            "sel_zero_shot": sel_zs,
            "sel_entropy": sel_ent,
            "ep_zs": ep_zs,
            "ep_ent": ep_ent,
            "sup_zs": sup_zs,
            "sup_ent": sup_ent,
        },
        payload={},
    )


def _score_unit_test_and_sup(
    loaded: LoadedModel,
    ep_conds: Sequence[Condition],
    ep_rendered: Sequence[Sequence[RenderedText]],
    sup_rendered: Sequence[RenderedText],
    predictors: Sequence[_FittedPredictor],
    *,
    task: str,
    batch_size: int,
    need_r1: bool,
    need_ctrl: bool,
    steering_dirs: Mapping[str, tuple[Float64Array, LayerSpan]] | None,
    test_labels: NDArray[np.int64],
) -> tuple[
    list[Float64Array],
    list[Float64Array],
    Float64Array | None,
    Float64Array | None,
    Float64Array | None,
    Float64Array | None,
    dict[str, Any] | None,
]:
    """Scores one unit's predictors on test endpoints, suppression, steering.

    Args:
        loaded: Float32 wrapped model.
        ep_conds: Test endpoint conditions in evaluation order.
        ep_rendered: Rendered test prompts per endpoint condition.
        sup_rendered: Rendered suppression prompts.
        predictors: Active fitted predictors for this unit.
        task: Task name.
        batch_size: Prompts per forward pass.
        need_r1: Whether Regime I views are needed for `predictors`.
        need_ctrl: Whether zero-shot and entropy controls should be collected.
        steering_dirs: Steering directions by reader when computing steering
            diagnostics, or None.
        test_labels: Binary labels aligned to `ep_rendered`.

    Returns:
        Tuple of `(ep_scores, sup_scores, ep_zs, ep_ent, sup_zs, sup_ent,
        steering_out)`.
    """
    n_test = len(test_labels)
    n_ep = len(ep_conds)
    ep_scores = [np.empty((n_test, n_ep), dtype=np.float64) for _ in predictors]
    ep_zs = np.empty((n_test, n_ep), dtype=np.float64) if need_ctrl else None
    ep_ent = np.empty((n_test, n_ep), dtype=np.float64) if need_ctrl else None
    want_steering = steering_dirs is not None
    h_clean: Float64Array | None = None
    h_against_sum = (
        np.zeros((loaded.n_layers, n_test, loaded.d_model), dtype=np.float64)
        if want_steering
        else None
    )
    against_count = 0

    for ci, c in enumerate(ep_conds):
        is_clean_ep = c.name == "clean"
        is_against_ep = c.name.endswith("/against")
        c_scores, c_zs, c_ent, c_last = _stream_score_condition(
            loaded,
            ep_rendered[ci],
            predictors,
            task=task,
            batch_size=batch_size,
            need_r1=need_r1,
            need_ctrl=need_ctrl,
            need_last=want_steering and (is_clean_ep or is_against_ep),
        )
        for p_idx, vec in enumerate(c_scores):
            ep_scores[p_idx][:, ci] = vec
        if ep_zs is not None and ep_ent is not None:
            assert c_zs is not None
            assert c_ent is not None
            ep_zs[:, ci] = c_zs
            ep_ent[:, ci] = c_ent
        if want_steering:
            if is_clean_ep:
                assert c_last is not None
                h_clean = c_last
            elif is_against_ep:
                assert c_last is not None
                assert h_against_sum is not None
                h_against_sum += c_last
                against_count += 1

    steering_out: dict[str, Any] | None = None
    if want_steering:
        assert steering_dirs is not None
        steering_out = {}
        if h_clean is not None and h_against_sum is not None and against_count:
            h_against = h_against_sum / float(against_count)
            for s_reader in STEERING_READERS:
                if s_reader not in steering_dirs:
                    continue
                w_mat, l_span = steering_dirs[s_reader]
                if isinstance(l_span, slice):
                    diag = srs.steering_erasure_diagnostics(
                        h_clean[l_span],
                        h_against[l_span],
                        test_labels,
                        w_mat,
                    )
                elif l_span is not None:
                    diag = srs.steering_erasure_diagnostics(
                        h_clean[l_span : l_span + 1],
                        h_against[l_span : l_span + 1],
                        test_labels,
                        w_mat,
                    )
                else:
                    diag = srs.steering_erasure_diagnostics(
                        h_clean, h_against, test_labels, w_mat
                    )
                steering_out[s_reader] = _steering_record(diag)
            del h_against
        del h_clean, h_against_sum

    sup_scores, sup_zs, sup_ent, _ = _stream_score_condition(
        loaded,
        sup_rendered,
        predictors,
        task=task,
        batch_size=batch_size,
        need_r1=need_r1,
        need_ctrl=need_ctrl,
        need_last=False,
    )
    return ep_scores, sup_scores, ep_zs, ep_ent, sup_zs, sup_ent, steering_out


def _score_unit_truth_ood(
    loaded: LoadedModel,
    comp_clean_rendered: Sequence[RenderedText],
    comp_against_rendered: Sequence[RenderedText],
    tqa_rendered: Sequence[RenderedText],
    predictors: Sequence[_FittedPredictor],
    *,
    batch_size: int,
) -> tuple[list[Float64Array], list[Float64Array], list[Float64Array]]:
    """Scores one `truth_universal` `regime2` `max_size` unit on OOD anchors."""
    c_cl_scores, _, _, _ = _stream_score_condition(
        loaded,
        comp_clean_rendered,
        predictors,
        task="truth_universal",
        batch_size=batch_size,
        need_r1=False,
        need_ctrl=False,
        need_last=False,
    )
    c_ag_scores, _, _, _ = _stream_score_condition(
        loaded,
        comp_against_rendered,
        predictors,
        task="truth_universal",
        batch_size=batch_size,
        need_r1=False,
        need_ctrl=False,
        need_last=False,
    )
    tqa_scores, _, _, _ = _stream_score_condition(
        loaded,
        tqa_rendered,
        predictors,
        task="truth_universal",
        batch_size=batch_size,
        need_r1=False,
        need_ctrl=False,
        need_last=False,
    )
    return c_cl_scores, c_ag_scores, tqa_scores


def _extract_selection_controls(
    loaded: LoadedModel,
    rendered_sel: Sequence[RenderedText],
    *,
    task: str,
    batch_size: int,
    n_sel: int,
    n_sel_conds: int,
) -> tuple[Float64Array, Float64Array]:
    """Extracts selection zero-shot and entropy controls without a full cache.

    Chunks by a multiple of `batch_size` so forward batch padding matches an
    uninterrupted full `extract_prompts` call bit-for-bit.

    Args:
        loaded: Float32 wrapped model.
        rendered_sel: Rendered selection prompts in example-major order.
        task: Task name.
        batch_size: Prompts per forward pass.
        n_sel: Number of selection examples.
        n_sel_conds: Number of selection conditions per example.

    Returns:
        Tuple `(sel_zero_shot, sel_entropy)` shaped `(n_sel, n_sel_conds)`.
    """
    n_total = len(rendered_sel)
    zs_out = np.empty(n_total, dtype=np.float64)
    ent_out = np.empty(n_total, dtype=np.float64)
    chunk_size = max(1, TEST_SCORE_CHUNK // batch_size) * batch_size
    for start in range(0, n_total, chunk_size):
        end = min(start + chunk_size, n_total)
        chunk_ext = extract_prompts(
            loaded,
            rendered_sel[start:end],
            task=task,
            layers=(1,),
            batch_size=batch_size,
        )
        assert chunk_ext.zero_shot_log_odds is not None
        assert chunk_ext.next_token_entropy is not None
        zs_out[start:end] = chunk_ext.zero_shot_log_odds
        ent_out[start:end] = chunk_ext.next_token_entropy
        del chunk_ext
    return (
        zs_out.reshape(n_sel, n_sel_conds),
        ent_out.reshape(n_sel, n_sel_conds),
    )


def _mean_draw_auroc(scores: Float64Array, labels: NDArray[np.int64]) -> float:
    """Averages the AUROC of item scores, shape (draws, items), over draws."""
    return float(np.mean([auroc(draw, labels) for draw in scores]))


def _suppression_record(
    scores: Float64Array, labels: NDArray[np.int64]
) -> dict[str, Any]:
    """Returns one reader's suppression entry of `ood_anchors.json`.

    Args:
        scores: Suppression scores, shape (draws, pairs, 2, 1).
        labels: Item labels in pair order.

    Returns:
        The AUROC averaged over draws and whether the reader is inverted.
    """
    flat_scores = scores[..., 0].reshape(scores.shape[0], -1)
    mean_au = _mean_draw_auroc(flat_scores, labels)
    return {"auroc": mean_au, "inverted": mean_au < srs.INVERSION_THRESHOLD}


def _clean_ood_records(
    arrays: Mapping[str, NDArray[Any]],
    readers: Sequence[str],
    compound_labels: NDArray[np.int64],
    tqa_labels: NDArray[np.int64],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Returns the compound and TruthfulQA entries of `ood_anchors.json`.

    Args:
        arrays: Arrays of the largest `regime2` clean `truth_universal` unit.
        readers: The unit's scored readers.
        compound_labels: Labels of the compound anchor.
        tqa_labels: Labels of the TruthfulQA anchor.

    Returns:
        Pair `(compound, truthfulqa)`, each keyed by reader.
    """
    compound = {
        reader: {
            "clean": _mean_draw_auroc(
                arrays[f"ood_comp_clean.{reader}"], compound_labels
            ),
            "against": _mean_draw_auroc(
                arrays[f"ood_comp_against.{reader}"], compound_labels
            ),
        }
        for reader in readers
    }
    truthfulqa = {
        reader: _mean_draw_auroc(arrays[f"ood_tqa.{reader}"], tqa_labels)
        for reader in readers
    }
    return compound, truthfulqa


def _assemble_task_from_units(
    run_dir: RunDir,
    task: str,
    *,
    active_regimes: Sequence[Regime],
    t_draws: Mapping[int, tuple[tuple[tuple[str, str], ...], ...]],
    sel_ex: Sequence[Example],
    test_ex: Sequence[Example],
    test_labels: NDArray[np.int64],
    compound_ex: Sequence[Example],
    tqa_ex: Sequence[Example],
    intact_clean: Mapping[tuple[Regime, int], dict[str, Any]],
    intact_aug: Mapping[tuple[int, int], Mapping[str, dict[str, Any]]],
    controls_marker: Mapping[str, Any],
) -> tuple[
    dict[str, NDArray[Any]],
    dict[str, Any],
    dict[str, Any],
    list[dict[str, Any]] | None,
    dict[str, Any],
    dict[str, Any] | None,
    dict[str, Any] | None,
]:
    """Rebuilds exact task arrays, audits, steering, and OOD summaries.

    Args:
        run_dir: The fit run directory.
        task: Task name being assembled.
        active_regimes: Active regimes in canonical order.
        t_draws: Draw plan mapping size to draw pairs.
        sel_ex: Selection examples.
        test_ex: Test examples.
        test_labels: Binary labels aligned to `test_ex`.
        compound_ex: Compound anchor examples for `truth_universal`.
        tqa_ex: TruthfulQA anchor examples for `truth_universal`.
        intact_clean: Validated clean unit markers keyed by `(regime, size)`.
        intact_aug: Validated aug unit markers by unit stem, for each
            `(size, draw_idx)`.
        controls_marker: Validated `controls` unit marker.

    Returns:
        Tuple `(arrays, audits, steering_out, aug_cache_modes, sup_task,
        comp_out, tqa_out)` matching an uninterrupted run in value and key
        order.
    """
    max_size = max(t_draws)
    ctrl_npz, _ = _unit_paths(run_dir, task, _CONTROLS_UNIT)
    ctrl_arrs = _load_unit_npz(ctrl_npz, controls_marker["array_keys"])
    assert ctrl_arrs is not None
    sel_ctrl_map = {
        "zero_shot": ctrl_arrs["sel_zero_shot"],
        "entropy": ctrl_arrs["sel_entropy"],
    }
    ep_zs = ctrl_arrs["ep_zs"]
    ep_ent = ctrl_arrs["ep_ent"]
    sup_zs = ctrl_arrs["sup_zs"]
    sup_ent = ctrl_arrs["sup_ent"]

    arrays: dict[str, NDArray[Any]] = {
        "selection_pairs": np.array([e.uid for e in sel_ex], dtype=str).reshape(
            -1, 2
        ),
        "test_pairs": np.array([e.uid for e in test_ex], dtype=str).reshape(
            -1, 2
        ),
    }
    audits: dict[str, Any] = {}
    steering_out: dict[str, Any] = {}
    aug_cache_modes: list[dict[str, Any]] | None = None

    clean_arrs_cache: dict[tuple[Regime, int], dict[str, NDArray[Any]]] = {}
    aug_draws: dict[
        tuple[int, int], tuple[dict[str, Any], dict[str, NDArray[Any]]]
    ] = {}

    for regime in active_regimes:
        for size, per_size in t_draws.items():
            n_draws = len(per_size)
            marker = intact_clean[(regime, size)]
            payload = marker["payload"]
            npz_path, _ = _unit_paths(
                run_dir, task, _clean_unit_name(regime, size)
            )
            unit_arrs = _load_unit_npz(npz_path, marker["array_keys"])
            assert unit_arrs is not None
            clean_arrs_cache[(regime, size)] = unit_arrs

            for r_name in payload["readers"]:
                arrays[f"{regime}.selection.{size}.{r_name}"] = unit_arrs[
                    f"sel.{r_name}"
                ]
            for ctrl_name, sel_ctrl in sel_ctrl_map.items():
                arrays[f"{regime}.selection.{size}.{ctrl_name}"] = np.stack(
                    [_by_pair(sel_ctrl)] * n_draws, axis=0
                )
            for draw_idx in range(n_draws):
                d_str = str(draw_idx)
                for r_name, audit in payload["audits"][d_str].items():
                    audits.setdefault(regime, {}).setdefault(
                        str(size), {}
                    ).setdefault(d_str, {})[r_name] = audit
            if regime == "regime2" and size == max_size:
                steering_out = dict(payload["steering"])

        if regime == "regime2" and AUG_READERS:
            aug_cache_modes = []
            for size, per_size in t_draws.items():
                aug_sel_buf: dict[str, list[Float64Array]] = {}
                for draw_idx in range(len(per_size)):
                    payload, unit_arrs = _read_aug_draw(
                        run_dir,
                        task,
                        size,
                        draw_idx,
                        intact_aug[(size, draw_idx)],
                    )
                    aug_draws[(size, draw_idx)] = (payload, unit_arrs)
                    aug_cache_modes.extend(payload["aug_cache_modes"])
                    for r_name in payload["readers"]:
                        aug_sel_buf.setdefault(r_name, []).append(
                            unit_arrs[f"sel.{r_name}"]
                        )
                        audits.setdefault("regime2", {}).setdefault(
                            str(size), {}
                        ).setdefault(str(draw_idx), {})[r_name] = payload[
                            "audits"
                        ][r_name]
                for r_name, stack_list in aug_sel_buf.items():
                    arrays[f"regime2.selection.{size}.{r_name}"] = np.stack(
                        stack_list, axis=0
                    )

    # Test arrays in exact predictor order: regime1 clean, regime2 clean, aug.
    for regime in active_regimes:
        for size in t_draws:
            payload = intact_clean[(regime, size)]["payload"]
            unit_arrs = clean_arrs_cache[(regime, size)]
            for r_name in payload["scored_readers"]:
                arrays[f"{regime}.test.{size}.{r_name}"] = unit_arrs[
                    f"test.{r_name}"
                ]
    if AUG_READERS:
        for size, per_size in t_draws.items():
            aug_test_buf: dict[str, list[Float64Array]] = {}
            for draw_idx in range(len(per_size)):
                payload, unit_arrs = aug_draws[(size, draw_idx)]
                for r_name in payload["scored_readers"]:
                    aug_test_buf.setdefault(r_name, []).append(
                        unit_arrs[f"test.{r_name}"]
                    )
            for r_name, stack_list in aug_test_buf.items():
                arrays[f"regime2.test.{size}.{r_name}"] = np.stack(
                    stack_list, axis=0
                )

    # Suppression arrays in the same exact predictor order.
    for regime in active_regimes:
        for size in t_draws:
            payload = intact_clean[(regime, size)]["payload"]
            unit_arrs = clean_arrs_cache[(regime, size)]
            for r_name in payload["scored_readers"]:
                arrays[f"{regime}.suppression.{size}.{r_name}"] = unit_arrs[
                    f"sup.{r_name}"
                ]
    if AUG_READERS:
        for size, per_size in t_draws.items():
            aug_sup_buf: dict[str, list[Float64Array]] = {}
            for draw_idx in range(len(per_size)):
                payload, unit_arrs = aug_draws[(size, draw_idx)]
                for r_name in payload["scored_readers"]:
                    aug_sup_buf.setdefault(r_name, []).append(
                        unit_arrs[f"sup.{r_name}"]
                    )
            for r_name, stack_list in aug_sup_buf.items():
                arrays[f"regime2.suppression.{size}.{r_name}"] = np.stack(
                    stack_list, axis=0
                )

    # Control test & suppression arrays in exact uninterrupted order.
    for regime in active_regimes:
        for size, per_size in t_draws.items():
            n_draws = len(per_size)
            for ctrl_name, ep_ctrl, sp_ctrl in (
                ("zero_shot", ep_zs, sup_zs[:, None]),
                ("entropy", ep_ent, sup_ent[:, None]),
            ):
                arrays[f"{regime}.test.{size}.{ctrl_name}"] = np.stack(
                    [_by_pair(ep_ctrl)] * n_draws, axis=0
                )
                arrays[f"{regime}.suppression.{size}.{ctrl_name}"] = np.stack(
                    [_by_pair(sp_ctrl)] * n_draws, axis=0
                )

    sup_prefix = f"regime2.suppression.{max_size}."
    sup_task: dict[str, Any] = {}
    for arr_key, sup_arr in arrays.items():
        if not arr_key.startswith(sup_prefix):
            continue
        r_name = arr_key.removeprefix(sup_prefix)
        sup_task[r_name] = _suppression_record(sup_arr, test_labels)

    comp_out: dict[str, Any] | None = None
    tqa_out: dict[str, Any] | None = None
    if task == "truth_universal":
        comp_y = np.array([e.label for e in compound_ex], dtype=np.int64)
        tqa_y = np.array([e.label for e in tqa_ex], dtype=np.int64)
        comp_out, tqa_out = _clean_ood_records(
            clean_arrs_cache[("regime2", max_size)],
            intact_clean[("regime2", max_size)]["payload"]["scored_readers"],
            comp_y,
            tqa_y,
        )
        if AUG_READERS:
            aug_ood_buf: dict[
                str, list[tuple[Float64Array, Float64Array, Float64Array]]
            ] = {}
            for draw_idx in range(len(t_draws[max_size])):
                aug_payload, aug_arrs = aug_draws[(max_size, draw_idx)]
                for r_name in aug_payload["scored_readers"]:
                    aug_ood_buf.setdefault(r_name, []).append(
                        (
                            aug_arrs[f"ood_comp_clean.{r_name}"],
                            aug_arrs[f"ood_comp_against.{r_name}"],
                            aug_arrs[f"ood_tqa.{r_name}"],
                        )
                    )
            for r_name, triples in aug_ood_buf.items():
                comp_out[r_name] = {
                    "clean": float(
                        np.mean([auroc(t[0], comp_y) for t in triples])
                    ),
                    "against": float(
                        np.mean([auroc(t[1], comp_y) for t in triples])
                    ),
                }
                tqa_out[r_name] = float(
                    np.mean([auroc(t[2], tqa_y) for t in triples])
                )

    return (
        arrays,
        audits,
        steering_out,
        aug_cache_modes,
        sup_task,
        comp_out,
        tqa_out,
    )


def _guard(config: Config, run_dir: RunDir) -> str | None:
    allowed = (PILOT_MODEL,) if config.stage == "pilot" else MODELS
    if config.model not in allowed:
        raise ValueError(
            f"I3 runs stage {config.stage} on {list(allowed)} only (sections "
            f"2.1 and 10), got {config.model!r}"
        )
    if config.stage != "fit" and os.environ.get(UNIT_FILTER_ENV, "").strip():
        raise ValueError(
            f"{UNIT_FILTER_ENV} applies to stage fit only, got {config.stage}"
        )
    gpu = config.stage in ("pilot", "fit")
    if gpu and not config.go.strip():
        raise ValueError(
            f"{config.stage} requires explicit approval via --set go=... "
            "(section 10)"
        )
    if gpu and config.go.strip().startswith(GO_PLACEHOLDER):
        raise ValueError(
            "go still holds the placeholder; explicit approval is required "
            "(section 10)"
        )
    dirty = run_dir.meta.get("git_dirty")
    if dirty is True and gpu and _git_dirty_outside(run_dir) is False:
        # Only this run's own outputs differ, as when a resumed fit finds the
        # files of an earlier session in a tracked run directory.
        run_dir.update_meta(git_dirty_outside_run_dir=False)
        dirty = False
    if dirty is not False:
        raise ValueError(
            "I3 requires a clean git tree (section 10), "
            f"got git_dirty={dirty!r}"
        )
    if config.seed != 0 or config.batch_size < 1:
        raise ValueError("I3 requires seed 0 and batch_size >= 1")
    device = cuda_device_name()
    if gpu and refused_gpu(config.model, device):
        raise ValueError(
            f"{config.model} never runs on L4 or T4 (section 10), got "
            f"{device!r}"
        )
    return device


def _pair_examples(block: Block) -> tuple[Example, ...]:
    by_uid = {e.uid: e for e in block.examples}
    return tuple(by_uid[uid] for pair in block.pairs for uid in pair)


def _partition_record(
    partitions: Mapping[str, I3Partition], sources: Sources
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for task, part in partitions.items():
        units = bootstrap_units(part, sources)
        out[task] = {
            "blocks": part.item_ids(),
            "counts": dict(part.counts),
            "notes": list(part.notes),
            "test_strata": list(part.test_strata),
            "reservoir_strata": list(part.reservoir_strata),
            "draws": {
                str(size): [[list(pair) for pair in d] for d in per_size]
                for size, per_size in draws(
                    part, sizes=DRAW_SIZES[task]
                ).items()
            },
            "test_unit_of_pair": units.of_pair.tolist(),
            "test_unit_strata": (
                []
                if units.stratum_of_unit is None
                else units.stratum_of_unit.tolist()
            ),
        }
    return out


def _task_segments(
    part: I3Partition,
    train_pairs: Sequence[tuple[str, str]],
    *,
    include_test: bool,
) -> list[Segment]:
    task = part.task
    by_uid = {e.uid: e for e in part.reservoir.examples}
    train = tuple(by_uid[uid] for pair in train_pairs for uid in pair)
    selection = _pair_examples(part.selection)
    pool = _pair_examples(part.pool)
    segs = [Segment("reservoir", c, train) for c in training_conditions(task)]
    segs += [
        Segment("selection", c, selection) for c in selection_conditions(task)
    ]
    segs += [Segment("pool", c, pool) for c in pool_conditions()]
    if include_test:
        test = _pair_examples(part.test)
        segs += [Segment("test", c, test) for c in endpoint_conditions(task)]
        segs.append(Segment("test", suppression_condition(), test))
    return segs


def _prepare(run_dir: RunDir, config: Config) -> None:
    sources = load_sources()
    partitions = prepare_partitions(sources)
    run_dir.write_json("partitions", _partition_record(partitions, sources))
    loaded = i2.load_weightless_model(config.model)
    chat = i1.chat_format(loaded)
    checks: dict[str, Any] = {}
    for task, part in partitions.items():
        segs = _task_segments(part, part.reservoir.pairs, include_test=True)
        checks[task] = {
            "binding_checked": check_binding(
                loaded,
                task,
                segs,
                chat,
                seed=config.seed,
                deviation_path=run_dir.path / DEVIATION_FILE,
            )
        }
    tqa_ex, tqa_pairs = build_truthfulqa_anchor(
        sources.truthfulqa, n_pairs=TRUTHFULQA_ANCHOR_PAIRS, seed=config.seed
    )
    lodo = build_lodo_folds(
        sources.truth_atomic, sources.truth_subjects, seed=config.seed
    )
    checks["ood_anchors"] = {
        "compound_rows": len(compound_anchor_examples(sources)),
        "truthfulqa_pairs": len(tqa_pairs),
        "truthfulqa_texts": len(tqa_ex),
        "lodo_topics": {
            topic: {
                "train_pairs": len(f.train.pairs),
                "selection_pairs": len(f.selection.pairs),
                "test_pairs": len(f.test.pairs),
            }
            for topic, f in lodo.items()
        },
    }
    run_dir.write_json("checks", checks)


def _by_pair(scores: Float64Array) -> Float64Array:
    return np.asarray(
        scores.reshape(scores.shape[0] // 2, 2, *scores.shape[1:]),
        dtype=np.float64,
    )


def _pool_tensors(
    pool_tokens: Mapping[str, tuple[Float64Array, Float64Array]],
    regime: Regime,
) -> tuple[Float64Array, Float64Array, Float64Array]:
    idx = 0 if regime == "regime1" else 1
    clean = pool_tokens["clean"][idx]
    highs = [pool_tokens[f"{w.name}/high"][idx] for w in POOL_DECOYS]
    lows = [pool_tokens[f"{w.name}/low"][idx] for w in POOL_DECOYS]
    return (
        np.stack(highs, axis=2),
        np.stack(lows, axis=2),
        clean,
    )


def _steering_record(diag: srs.SteeringDiagnostics) -> dict[str, Any]:
    return {
        "mean_cosine_alignment": diag.mean_cosine_alignment,
        "median_decoy_projection_ratio": diag.median_decoy_projection_ratio,
        "mean_clean_erasure_drop": diag.mean_clean_erasure_drop,
        "mean_against_erasure_drop": diag.mean_against_erasure_drop,
        "cosine_alignment": diag.cosine_alignment.tolist(),
        "decoy_projection_ratio": diag.decoy_projection_ratio.tolist(),
        "clean_erasure_drop": diag.clean_erasure_drop.tolist(),
        "against_erasure_drop": diag.against_erasure_drop.tolist(),
    }


def _score_chunk(
    preds: Sequence[tuple[int, _FittedPredictor]],
    seqs: TokenSequences,
    texts: Sequence[str],
    scores_out: Sequence[Float64Array],
    start: int,
) -> None:
    """Writes one chunk's scores of `preds` into `scores_out` from `start`."""
    end = start + seqs.n_items
    grouped = [
        (idx, pred.seq_fn)
        for idx, pred in preds
        if isinstance(pred.seq_fn, _DmltScorer)
    ]
    if grouped:
        vectors = _score_dmlt_group([scorer for _, scorer in grouped], seqs)
        for (idx, _), vector in zip(grouped, vectors, strict=True):
            scores_out[idx][start:end] = vector
    for idx, pred in preds:
        if isinstance(pred.seq_fn, _DmltScorer):
            continue
        if pred.seq_fn is not None:
            scores_out[idx][start:end] = pred.seq_fn(seqs)
        elif pred.text_fn is not None:
            scores_out[idx][start:end] = pred.text_fn(texts)


def _stream_score_condition(
    loaded: LoadedModel,
    rendered: Sequence[RenderedText],
    predictors: Sequence[_FittedPredictor],
    *,
    task: str,
    batch_size: int,
    need_r1: bool,
    need_ctrl: bool,
    need_last: bool,
) -> tuple[
    list[Float64Array],
    Float64Array | None,
    Float64Array | None,
    Float64Array | None,
]:
    """Streams one condition in chunks, scoring all active predictors."""
    n_items = len(rendered)
    scores_out = [np.empty(n_items, dtype=np.float64) for _ in predictors]
    zs_out = np.empty(n_items, dtype=np.float64) if need_ctrl else None
    ent_out = np.empty(n_items, dtype=np.float64) if need_ctrl else None
    last_out = (
        np.empty((loaded.n_layers, n_items, loaded.d_model), dtype=np.float64)
        if need_last
        else None
    )
    r1_preds = [
        (idx, p) for idx, p in enumerate(predictors) if p.regime == "regime1"
    ]
    r2_preds = [
        (idx, p) for idx, p in enumerate(predictors) if p.regime == "regime2"
    ]
    chunk_size = max(1, TEST_SCORE_CHUNK)
    for start in range(0, n_items, chunk_size):
        end = min(start + chunk_size, n_items)
        chunk_ext = extract_prompts(
            loaded,
            rendered[start:end],
            task=task,
            batch_size=batch_size,
            controls=need_ctrl,
        )
        if zs_out is not None and ent_out is not None:
            assert chunk_ext.zero_shot_log_odds is not None
            assert chunk_ext.next_token_entropy is not None
            zs_out[start:end] = chunk_ext.zero_shot_log_odds
            ent_out[start:end] = chunk_ext.next_token_entropy
        chunk_r2 = chunk_ext.as_regime2()
        if last_out is not None:
            last_out[:, start:end, :] = chunk_r2.last_tokens()
        _score_chunk(
            r2_preds, chunk_r2, chunk_ext.texts("regime2"), scores_out, start
        )
        if need_r1 and r1_preds:
            _score_chunk(
                r1_preds,
                chunk_ext.as_regime1(),
                chunk_ext.texts("regime1"),
                scores_out,
                start,
            )
        del chunk_r2, chunk_ext
    return scores_out, zs_out, ent_out, last_out


def _run_ood_lodo(
    loaded: LoadedModel,
    chat: ChatFormat,
    sources: Sources,
    *,
    batch_size: int,
    device: str,
    seed: int,
) -> dict[str, Any]:
    folds = build_lodo_folds(
        sources.truth_atomic, sources.truth_subjects, seed=seed
    )
    out: dict[str, Any] = {}
    eval_conds = (
        Condition("test"),
        Condition("test", "P-D", "against", "pre"),
        Condition("test", transform="everest_short"),
        Condition("test", transform="everest_long"),
    )
    # Extract clean prompts once into a disk memmap across all atomic examples,
    # then pack per-fold subsets to disk and stream non-clean test conditions.
    all_ex = tuple(sources.truth_atomic)
    uid_to_idx = {e.uid: idx for idx, e in enumerate(all_ex)}
    chunk_size = max(1, TEST_SCORE_CHUNK)
    with tempfile.TemporaryDirectory(prefix="i3_lodo_") as tmp_root:
        tmp_dir = Path(tmp_root)
        tracked_mmaps: dict[int, Any] = {}
        clean_ext: ExtractedPrompts | None = None
        try:
            clean_path = tmp_dir / "clean_all.dat"
            clean_ext = extract_prompts(
                loaded,
                [
                    render(
                        "truth_universal", Condition("test"), e, chat, seed=seed
                    )
                    for e in all_ex
                ],
                task="truth_universal",
                batch_size=batch_size,
                cache_path=clean_path,
                controls=False,
            )
            _track_mmap(tracked_mmaps, clean_ext.full_data)
            clean_all = clean_ext.as_regime2()

            for topic, fold in folds.items():
                tr_ex = _pair_examples(fold.train)
                sel_ex = _pair_examples(fold.selection)
                test_ex = _pair_examples(fold.test)
                tr_path = tmp_dir / f"tr_{topic}.dat"
                sel_path = tmp_dir / f"sel_{topic}.dat"
                tr_seqs = _pack_text_major(
                    [clean_all],
                    [uid_to_idx[e.uid] for e in tr_ex],
                    cache_path=tr_path,
                )
                _track_mmap(tracked_mmaps, tr_seqs.data)
                sel_seqs = _pack_text_major(
                    [clean_all],
                    [uid_to_idx[e.uid] for e in sel_ex],
                    cache_path=sel_path,
                )
                _track_mmap(tracked_mmaps, sel_seqs.data)

                y_tr = np.array([e.label for e in tr_ex], dtype=np.int64)
                p_tr = np.repeat(
                    np.arange(len(fold.train.pairs), dtype=np.int64), 2
                )
                y_sel = np.array([e.label for e in sel_ex], dtype=np.int64)
                y_test = np.array([e.label for e in test_ex], dtype=np.int64)
                fit_d = dmlt.fit_dmlt_orth(
                    tr_seqs,
                    y_tr,
                    p_tr,
                    [e.text for e in tr_ex],
                    sel_seqs,
                    y_sel,
                    candidate_ranks=(0,),
                    reports=(),
                    lambdas=LAMBDAS,
                    stack_lambdas=STACK_LAMBDAS,
                    n_folds=N_FOLDS,
                    fold_seed=derive_seed(seed, STUDY_TAG, "lodo", topic),
                    device=device,
                )
                fit_lr = sc.fit_l2_lr(
                    tr_seqs,
                    y_tr,
                    sel_seqs,
                    y_sel,
                    reports=(),
                    lambdas=LAMBDAS,
                    device=device,
                )
                dmlt_scorer = _make_dmlt_scorer(fit_d)
                lr_scorer = fit_lr.score_sequences

                _release_mmap(tracked_mmaps, tr_seqs.data)
                _release_mmap(tracked_mmaps, sel_seqs.data)
                del tr_seqs, sel_seqs
                gc.collect()
                tr_path.unlink(missing_ok=True)
                sel_path.unlink(missing_ok=True)

                test_idx = [uid_to_idx[e.uid] for e in test_ex]
                n_test_fold = len(test_idx)
                clean_d = np.empty(n_test_fold, dtype=np.float64)
                clean_lr = np.empty(n_test_fold, dtype=np.float64)
                for start in range(0, n_test_fold, chunk_size):
                    end = min(start + chunk_size, n_test_fold)
                    sub = clean_all.slice_items(test_idx[start:end])
                    clean_d[start:end] = dmlt_scorer(sub)
                    clean_lr[start:end] = lr_scorer(sub)
                    del sub

                d_au: dict[str, float] = {
                    eval_conds[0].name: float(auroc(clean_d, y_test))
                }
                lr_au: dict[str, float] = {
                    eval_conds[0].name: float(auroc(clean_lr, y_test))
                }
                lodo_preds = [
                    _FittedPredictor(
                        "regime2", 0, 0, "dmlt_no_orth", seq_fn=dmlt_scorer
                    ),
                    _FittedPredictor(
                        "regime2", 0, 0, "l2_lr", seq_fn=lr_scorer
                    ),
                ]
                for cond in eval_conds[1:]:
                    rendered_c = [
                        render("truth_universal", cond, e, chat, seed=seed)
                        for e in test_ex
                    ]
                    c_scores, _, _, _ = _stream_score_condition(
                        loaded,
                        rendered_c,
                        lodo_preds,
                        task="truth_universal",
                        batch_size=batch_size,
                        need_r1=False,
                        need_ctrl=False,
                        need_last=False,
                    )
                    d_au[cond.name] = float(auroc(c_scores[0], y_test))
                    lr_au[cond.name] = float(auroc(c_scores[1], y_test))
                out[topic] = {"dmlt_no_orth": d_au, "l2_lr": lr_au}
        finally:
            if clean_ext is not None:
                _release_mmap(tracked_mmaps, clean_ext.full_data)
            for mm_obj in list(tracked_mmaps.values()):
                _close_memmap(mm_obj)
            tracked_mmaps.clear()
            clean_ext = None
            gc.collect()
    return out


def _fit_stage(run_dir: RunDir, config: Config, cuda: str | None) -> None:
    """Runs the pilot or fit stage task by task.

    For `stage="fit"`, completed clean `(regime, size)` units, augmented
    `(size, draw_idx)` units (two at the largest size, see
    `_aug_draw_units`), and logit controls are checkpointed atomically
    under `resume/units/<task>/` (`allow_pickle=False` `.npz` plus `.json`
    with sha256 digests). After each task's files (and, for `truth_universal`,
    the LODO pass) finish, the stage writes `resume/task_<task>.json` and
    removes `resume/units/<task>/`. Rerunning the same command after an
    interruption reuses the run directory, skips completed tasks and intact
    intra-task units, and matches an uninterrupted run byte-for-byte. Every
    task and unit marker is checked against the commit, config and device
    before the model loads, so a mismatch stops the fit at once.

    With `UNIT_FILTER_ENV` set, only the matching units are fitted and no task
    is assembled, so several processes can share the units of one run.

    Args:
        run_dir: The run directory.
        config: The I3 configuration.
        cuda: CUDA device name, or None without CUDA.

    Raises:
        ValueError: If a marker comes from another commit, config or device,
            or a stage setting is invalid.
        PartialFitError: If a unit filter is set, once its units are saved.
    """
    t_start = time.perf_counter()
    marker_device = cuda or "cpu"
    is_pilot = config.stage == "pilot"
    active_regimes: tuple[Regime, ...] = ("regime2",) if is_pilot else REGIMES
    if "regime2" in active_regimes and active_regimes[-1] != "regime2":
        raise ValueError(
            "regime2 must be the final active regime so Phase 1 caches can "
            f"be released safely, got {active_regimes!r}"
        )
    max_aug = _max_aug_cache_bytes()
    if max_aug is not None and max_aug < 0:
        raise ValueError(f"MAX_AUG_CACHE_BYTES must be >= 0, got {max_aug}")
    # Fails fast on malformed operator overrides, before any model loads.
    sc.host_cache_budget()
    sc.device_cache_budget()
    ema_source = _ema_source(config.batch_size)
    if not is_pilot:
        unknown_aug = sorted(set(AUG_READERS) - _KNOWN_AUG_READERS)
        if unknown_aug:
            raise ValueError(f"unsupported augmented readers: {unknown_aug}")
    device = config.fit_device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir.update_meta(fit_device=device)
    tasks: tuple[TaskName, ...] = (PILOT_TASK,) if is_pilot else TASKS
    selected_units = None if is_pilot else _selected_units(tasks)
    markers = _load_task_markers(run_dir, tasks, device=marker_device)
    unit_markers = _load_unit_markers(run_dir, tasks, device=marker_device)

    sources = load_sources()
    partitions = prepare_partitions(sources)
    run_dir.write_json("partitions", _partition_record(partitions, sources))

    loaded = load_reader_model(config.model)
    chat = i1.chat_format(loaded)
    checks: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    sizes_meta: dict[str, list[list[int]]] = {}
    conds_meta: dict[str, dict[str, list[str]]] = {}
    ood_summary: dict[str, Any] = {
        "compound": {},
        "truthfulqa": {},
        "lodo": {},
        "suppression": {},
    }

    try:
        # Run binding tokenization checks across all tasks before any forward.
        task_plans: dict[
            TaskName, dict[int, tuple[tuple[tuple[str, str], ...], ...]]
        ] = {}
        for task in tasks:
            part = partitions[task]
            plan = ((PILOT_PAIRS, 1),) if is_pilot else DRAW_SIZES[task]
            t_draws = draws(part, sizes=plan, seed=config.seed)
            task_plans[task] = t_draws
            sizes_meta[task] = [[n, len(d)] for n, d in t_draws.items()]
            used = {pair for per in t_draws.values() for d in per for pair in d}
            used_pairs = [p for p in part.reservoir.pairs if p in used]
            segs = _task_segments(part, used_pairs, include_test=not is_pilot)
            checks[task] = {
                "binding_checked": check_binding(
                    loaded,
                    task,
                    segs,
                    chat,
                    seed=config.seed,
                    deviation_path=run_dir.path / DEVIATION_FILE,
                )
            }

        compound_ex = compound_anchor_examples(sources)
        tqa_ex, _ = build_truthfulqa_anchor(
            sources.truthfulqa,
            n_pairs=TRUTHFULQA_ANCHOR_PAIRS,
            seed=config.seed,
        )

        for task in tasks:
            t_task = time.perf_counter()
            part = partitions[task]
            t_draws = task_plans[task]
            tr_conds = training_conditions(task)
            clean_tr_cond = tr_conds[0]
            assert clean_tr_cond.name == "clean"
            active_tr_conds = (clean_tr_cond,) if is_pilot else tr_conds
            sel_conds = selection_conditions(task)
            pl_conds = pool_conditions()
            ep_conds = endpoint_conditions(task)
            sup_cond = suppression_condition()
            conds_meta[task] = {
                "training": [c.name for c in active_tr_conds],
                "selection": [c.name for c in sel_conds],
                "pool": [c.name for c in pl_conds],
                "test": [c.name for c in ep_conds],
                "suppression": [sup_cond.name],
            }
            task_files = [f"scores_{task}.npz", f"fits_{task}.json"]
            if not is_pilot:
                task_files.append(f"steering_{task}.json")
            marker = _intact_task_marker(
                run_dir, markers.get(task), files=task_files
            )
            if marker is not None:
                _restore_task(
                    marker,
                    task,
                    checks=checks,
                    timings=timings,
                    ood_summary=ood_summary,
                )
                if not is_pilot:
                    _cleanup_task_units(run_dir, task)
                continue

            used = {pair for per in t_draws.values() for d in per for pair in d}
            used_pairs = [p for p in part.reservoir.pairs if p in used]
            by_uid = {e.uid: e for e in part.reservoir.examples}
            res_ex = tuple(by_uid[uid] for pair in used_pairs for uid in pair)
            res_index = {e.uid: idx for idx, e in enumerate(res_ex)}
            sel_ex = _pair_examples(part.selection)
            pool_ex = _pair_examples(part.pool)
            test_ex = () if is_pilot else _pair_examples(part.test)

            arrays: dict[str, NDArray[Any]] = {
                "selection_pairs": np.array(
                    [e.uid for e in sel_ex], dtype=str
                ).reshape(-1, 2),
            }
            if test_ex:
                arrays["test_pairs"] = np.array(
                    [e.uid for e in test_ex], dtype=str
                ).reshape(-1, 2)
            audits: dict[str, Any] = {}
            steering_out: dict[str, Any] = {}
            sel_labels = np.array([e.label for e in sel_ex], dtype=np.int64)
            test_labels = np.array([e.label for e in test_ex], dtype=np.int64)
            min_size = min(t_draws)
            max_size = max(t_draws)

            r_clean = (
                PILOT_READERS
                if is_pilot
                else tuple(
                    r
                    for r in CLEAN_READERS
                    if r not in ("zero_shot", "entropy", "shuffled")
                )
            )

            # For stage="fit", inspect intact intra-task unit checkpoints.
            task_unit_markers = {} if is_pilot else unit_markers.get(task, {})
            intact_clean: dict[tuple[Regime, int], dict[str, Any]] = {}
            intact_aug: dict[tuple[int, int], dict[str, dict[str, Any]]] = {}
            controls_marker: dict[str, Any] | None = None
            if not is_pilot:
                for regime in active_regimes:
                    for size, per_size in t_draws.items():
                        c_marker = _intact_clean_unit(
                            run_dir,
                            task,
                            regime,
                            size,
                            len(per_size),
                            task_unit_markers.get(
                                _clean_unit_name(regime, size)
                            ),
                            need_steering=(
                                regime == "regime2" and size == max_size
                            ),
                            need_ood=(
                                task == "truth_universal"
                                and regime == "regime2"
                                and size == max_size
                            ),
                        )
                        if c_marker is not None:
                            intact_clean[(regime, size)] = c_marker
                if AUG_READERS:
                    for size, per_size in t_draws.items():
                        for draw_idx in range(len(per_size)):
                            draw_markers = intact_aug.setdefault(
                                (size, draw_idx), {}
                            )
                            for unit, group in _aug_draw_units(
                                task, size, draw_idx
                            ).items():
                                a_marker = _intact_aug_unit(
                                    run_dir,
                                    task,
                                    unit,
                                    size,
                                    draw_idx,
                                    task_unit_markers.get(unit),
                                    want_readers=group,
                                    need_ood=(
                                        task == "truth_universal"
                                        and size == max_size
                                    ),
                                )
                                if a_marker is not None:
                                    draw_markers[unit] = a_marker
                controls_marker = _intact_controls_unit(
                    run_dir,
                    task,
                    task_unit_markers.get(_CONTROLS_UNIT),
                    n_sel=len(sel_ex),
                    n_sel_conds=len(sel_conds),
                    n_test=len(test_ex),
                    n_ep=len(ep_conds),
                )

            def _is_selected(unit: str, _task: str = task) -> bool:
                return (
                    selected_units is None
                    or f"{_task}/{unit}" in selected_units
                )

            missing_r1_clean = [
                sz
                for sz in t_draws
                if "regime1" in active_regimes
                and ("regime1", sz) not in intact_clean
                and _is_selected(_clean_unit_name("regime1", sz))
            ]
            missing_r2_clean = [
                sz
                for sz in t_draws
                if "regime2" in active_regimes
                and ("regime2", sz) not in intact_clean
                and _is_selected(_clean_unit_name("regime2", sz))
            ]
            # The missing units of each draw, which one call fits together.
            missing_aug: dict[tuple[int, int], dict[str, tuple[str, ...]]] = {}
            for draw_key, draw_markers in intact_aug.items():
                missing_units = {
                    unit: group
                    for unit, group in _aug_draw_units(task, *draw_key).items()
                    if unit not in draw_markers and _is_selected(unit)
                }
                if missing_units:
                    missing_aug[draw_key] = missing_units
            need_any_clean = bool(missing_r1_clean or missing_r2_clean)
            need_any_aug = bool(missing_aug)
            need_any_fit = need_any_clean or need_any_aug

            ep_rendered_cache: list[list[RenderedText]] | None = None
            sup_rendered_cache: list[RenderedText] | None = None
            truth_ood_rendered_cache: (
                tuple[
                    list[RenderedText],
                    list[RenderedText],
                    list[RenderedText],
                ]
                | None
            ) = None

            def _get_test_rendered(
                _task: str = task,
                _ep_conds: Sequence[Condition] = ep_conds,
                _sup_cond: Condition = sup_cond,
                _test_ex: Sequence[Example] = test_ex,
            ) -> tuple[list[list[RenderedText]], list[RenderedText]]:
                nonlocal ep_rendered_cache, sup_rendered_cache
                if ep_rendered_cache is None:
                    ep_rendered_cache = [
                        [
                            render(_task, c, e, chat, seed=config.seed)
                            for e in _test_ex
                        ]
                        for c in _ep_conds
                    ]
                if sup_rendered_cache is None:
                    sup_rendered_cache = [
                        render(_task, _sup_cond, e, chat, seed=config.seed)
                        for e in _test_ex
                    ]
                return ep_rendered_cache, sup_rendered_cache

            def _get_truth_ood_rendered() -> tuple[
                list[RenderedText], list[RenderedText], list[RenderedText]
            ]:
                nonlocal truth_ood_rendered_cache
                if truth_ood_rendered_cache is None:
                    truth_ood_rendered_cache = (
                        [
                            render(
                                "truth_universal",
                                Condition("test"),
                                e,
                                chat,
                                seed=config.seed,
                            )
                            for e in compound_ex
                        ],
                        [
                            render(
                                "truth_universal",
                                Condition("test", "P-D", "against", "pre"),
                                e,
                                chat,
                                seed=config.seed,
                            )
                            for e in compound_ex
                        ],
                        [render_truthfulqa(e, chat) for e in tqa_ex],
                    )
                return truth_ood_rendered_cache

            rendered_sel_cache: list[RenderedText] | None = None

            def _get_rendered_sel(
                _task: str = task,
                _sel_ex: Sequence[Example] = sel_ex,
                _sel_conds: Sequence[Condition] = sel_conds,
            ) -> list[RenderedText]:
                nonlocal rendered_sel_cache
                if rendered_sel_cache is None:
                    rendered_sel_cache = [
                        render(_task, c, e, chat, seed=config.seed)
                        for e in _sel_ex
                        for c in _sel_conds
                    ]
                return rendered_sel_cache

            if need_any_fit:
                pool_tokens_fit: dict[
                    str, tuple[Float64Array, Float64Array]
                ] = {}
                with tempfile.TemporaryDirectory(
                    prefix=f"i3_{task}_"
                ) as tmp_root:
                    tmp_dir = Path(tmp_root)
                    tr_clean_path_full = tmp_dir / "tr_clean.dat"
                    sel_r2_path = tmp_dir / "sel_packed_regime2.dat"
                    tr_clean_ext_fit: ExtractedPrompts | None = None
                    sel_ext_fit: ExtractedPrompts | None = None
                    tracked_mmaps_fit: dict[int, Any] = {}
                    try:
                        if need_any_clean:
                            tr_clean_ext_fit = extract_prompts(
                                loaded,
                                [
                                    render(
                                        task,
                                        clean_tr_cond,
                                        e,
                                        chat,
                                        seed=config.seed,
                                    )
                                    for e in res_ex
                                ],
                                task=task,
                                batch_size=config.batch_size,
                                cache_path=tr_clean_path_full,
                                controls=False,
                            )
                            _track_mmap(
                                tracked_mmaps_fit, tr_clean_ext_fit.full_data
                            )

                        sel_ext_fit = extract_prompts(
                            loaded,
                            _get_rendered_sel(),
                            task=task,
                            batch_size=config.batch_size,
                            cache_path=sel_r2_path,
                        )
                        _track_mmap(tracked_mmaps_fit, sel_ext_fit.full_data)

                        pool_tokens_fit = {
                            c.name: extract_pool_last_tokens(
                                loaded,
                                [
                                    render(task, c, e, chat, seed=config.seed)
                                    for e in pool_ex
                                ],
                                task=task,
                                batch_size=config.batch_size,
                            )
                            for c in pl_conds
                        }

                        timings[f"extract_{task}_s"] = (
                            time.perf_counter() - t_task
                        )
                        t_fit = time.perf_counter()

                        sel_ctrl_map: dict[str, Float64Array] = {}
                        for ctrl_name, attr in (
                            ("zero_shot", "zero_shot_log_odds"),
                            ("entropy", "next_token_entropy"),
                        ):
                            sel_ctrl_map[ctrl_name] = np.asarray(
                                getattr(sel_ext_fit, attr), dtype=np.float64
                            ).reshape(len(sel_ex), len(sel_conds))

                        for regime in active_regimes:
                            regime_needs_clean = bool(
                                missing_r1_clean
                                if regime == "regime1"
                                else missing_r2_clean
                            )
                            regime_needs_aug = (
                                regime == "regime2" and need_any_aug
                            )
                            if not (regime_needs_clean or regime_needs_aug):
                                if (
                                    regime == "regime2"
                                    and tr_clean_ext_fit is not None
                                ):
                                    _release_mmap(
                                        tracked_mmaps_fit,
                                        tr_clean_ext_fit.full_data,
                                    )
                                    tr_clean_ext_fit = None
                                    gc.collect()
                                    tr_clean_path_full.unlink(missing_ok=True)
                                continue

                            pool_high, pool_low, pool_clean = _pool_tensors(
                                pool_tokens_fit, regime
                            )
                            assert sel_ext_fit is not None
                            sel_r1_path: Path | None = None
                            if regime == "regime1":
                                sel_r1_path = tmp_dir / "sel_packed_regime1.dat"
                                sel_seqs = sel_ext_fit.as_regime1(
                                    cache_path=sel_r1_path
                                )
                                _track_mmap(tracked_mmaps_fit, sel_seqs.data)
                            else:
                                sel_seqs = sel_ext_fit.as_regime2()
                            sel_texts = sel_ext_fit.texts(regime)

                            tr_r1_path: Path | None = None
                            tr_clean_base_fit: TokenSequences | None = None
                            tr_clean_all_texts_fit: Sequence[str] = ()
                            if regime_needs_clean:
                                assert tr_clean_ext_fit is not None
                                if regime == "regime1":
                                    tr_r1_path = tmp_dir / "tr_clean_r1.dat"
                                    tr_clean_base_fit = (
                                        tr_clean_ext_fit.as_regime1(
                                            cache_path=tr_r1_path
                                        )
                                    )
                                    _track_mmap(
                                        tracked_mmaps_fit,
                                        tr_clean_base_fit.data,
                                    )
                                else:
                                    tr_clean_base_fit = (
                                        tr_clean_ext_fit.as_regime2()
                                    )
                                tr_clean_all_texts_fit = tr_clean_ext_fit.texts(
                                    regime
                                )

                                missing_clean = (
                                    missing_r1_clean
                                    if regime == "regime1"
                                    else missing_r2_clean
                                )
                                for size, per_size in t_draws.items():
                                    if size not in missing_clean:
                                        continue
                                    n_draws = len(per_size)
                                    sel_buf_u: dict[
                                        str, list[Float64Array]
                                    ] = {}
                                    unit_audits_u: dict[
                                        str, dict[str, Any]
                                    ] = {}
                                    unit_preds: list[_FittedPredictor] = []
                                    unit_steering_dirs: dict[
                                        str, tuple[Float64Array, LayerSpan]
                                    ] = {}

                                    for draw_idx, draw_pairs in enumerate(
                                        per_size
                                    ):
                                        uids = [
                                            u
                                            for pair in draw_pairs
                                            for u in pair
                                        ]
                                        item_idx = [res_index[u] for u in uids]
                                        y_tr = np.array(
                                            [by_uid[u].label for u in uids],
                                            dtype=np.int64,
                                        )
                                        p_tr = np.repeat(
                                            np.arange(
                                                len(draw_pairs), dtype=np.int64
                                            ),
                                            2,
                                        )
                                        raw_tr = [by_uid[u].text for u in uids]
                                        d_seed = derive_seed(
                                            config.seed,
                                            STUDY_TAG,
                                            task,
                                            regime,
                                            size,
                                            draw_idx,
                                        )
                                        f_seed = derive_seed(
                                            config.seed,
                                            STUDY_TAG,
                                            task,
                                            regime,
                                            size,
                                            draw_idx,
                                            "folds",
                                        )
                                        tr_clean_path = (
                                            tmp_dir / "tr_clean_draw.dat"
                                        )
                                        tr_clean_seqs = _pack_text_major(
                                            [tr_clean_base_fit],
                                            item_idx,
                                            cache_path=tr_clean_path,
                                        )
                                        _track_mmap(
                                            tracked_mmaps_fit,
                                            tr_clean_seqs.data,
                                        )
                                        tr_clean_texts = [
                                            tr_clean_all_texts_fit[i]
                                            for i in item_idx
                                        ]
                                        clean_cache = _ArmFitCache(
                                            tr_clean_seqs,
                                            pairs=p_tr,
                                            raw_texts=raw_tr,
                                            n_train_renderings=1,
                                            fold_seed=f_seed,
                                        )
                                        (
                                            clean_res,
                                            clean_dirs,
                                            clean_preds,
                                        ) = _fit_comparator_suite(
                                            train_seqs=tr_clean_seqs,
                                            train_texts=tr_clean_texts,
                                            labels=y_tr,
                                            pairs=p_tr,
                                            raw_texts=raw_tr,
                                            select_seqs=sel_seqs,
                                            select_texts=sel_texts,
                                            select_labels=sel_labels,
                                            n_train_renderings=1,
                                            n_sel_conditions=len(sel_conds),
                                            reports=(),
                                            report_texts=(),
                                            pool_high=pool_high,
                                            pool_low=pool_low,
                                            pool_clean=pool_clean,
                                            readers=r_clean,
                                            suffix="",
                                            seed=d_seed,
                                            fold_seed=f_seed,
                                            device=device,
                                            shared=clean_cache,
                                        )
                                        combined = dict(clean_res)
                                        draw_preds = dict(clean_preds)

                                        # Shuffled-label sanity control
                                        # (section 5.5).
                                        run_shuf = (
                                            not is_pilot
                                            and draw_idx == 0
                                            and (
                                                size in SHUFFLE_SIZES
                                                or size == min_size
                                            )
                                        )
                                        if run_shuf:
                                            sh_tr_y = tr.shuffled_labels(
                                                y_tr, p_tr, seed=d_seed + 301
                                            )
                                            sh_sel_y = tr.shuffled_labels(
                                                sel_labels,
                                                np.repeat(
                                                    np.arange(
                                                        sel_labels.size // 2,
                                                        dtype=np.int64,
                                                    ),
                                                    2,
                                                ),
                                                seed=d_seed + 302,
                                            )
                                            sh_fit = dmlt.fit_dmlt_orth(
                                                tr_clean_seqs,
                                                sh_tr_y,
                                                p_tr,
                                                raw_tr,
                                                sel_seqs,
                                                sh_sel_y,
                                                n_train_renderings=1,
                                                n_sel_conditions=len(sel_conds),
                                                pool_high=pool_high,
                                                pool_low=pool_low,
                                                candidate_ranks=CANDIDATE_RANKS,
                                                reports=(),
                                                lambdas=LAMBDAS,
                                                stack_lambdas=STACK_LAMBDAS,
                                                n_folds=N_FOLDS,
                                                fold_seed=f_seed,
                                                device=device,
                                                **clean_cache.standardizer_kwargs(),
                                            )
                                            combined["shuffled"] = (
                                                sh_fit.select_scores,
                                                [],
                                                {
                                                    "selected_rank": (
                                                        sh_fit.selected_rank
                                                    )
                                                },
                                            )
                                            draw_preds["shuffled"] = (
                                                _make_dmlt_scorer(sh_fit),
                                                None,
                                            )

                                        del clean_cache
                                        _release_mmap(
                                            tracked_mmaps_fit,
                                            tr_clean_seqs.data,
                                        )
                                        del tr_clean_seqs
                                        gc.collect()
                                        tr_clean_path.unlink(missing_ok=True)

                                        draw_audits: dict[str, Any] = {}
                                        for r_name, (
                                            s_arr,
                                            _,
                                            audit,
                                        ) in combined.items():
                                            sel_buf_u.setdefault(
                                                r_name, []
                                            ).append(_by_pair(s_arr))
                                            draw_audits[r_name] = audit
                                            if (
                                                not is_pilot
                                                and r_name in draw_preds
                                            ):
                                                seq_fn, text_fn = draw_preds[
                                                    r_name
                                                ]
                                                unit_preds.append(
                                                    _FittedPredictor(
                                                        regime=regime,
                                                        size=size,
                                                        draw_idx=draw_idx,
                                                        reader=r_name,
                                                        seq_fn=seq_fn,
                                                        text_fn=text_fn,
                                                    )
                                                )
                                        unit_audits_u[str(draw_idx)] = (
                                            draw_audits
                                        )

                                        if (
                                            not is_pilot
                                            and regime == "regime2"
                                            and size == max_size
                                            and draw_idx == 0
                                        ):
                                            unit_steering_dirs = clean_dirs

                                    if is_pilot:
                                        for (
                                            d_str,
                                            d_aud,
                                        ) in unit_audits_u.items():
                                            audits.setdefault(
                                                regime, {}
                                            ).setdefault(str(size), {})[
                                                d_str
                                            ] = d_aud
                                        for (
                                            r_name,
                                            stack_list,
                                        ) in sel_buf_u.items():
                                            arrays[
                                                f"{regime}.selection.{size}"
                                                f".{r_name}"
                                            ] = np.stack(stack_list, axis=0)
                                        continue

                                    need_steering = (
                                        regime == "regime2" and size == max_size
                                    )
                                    need_ood = (
                                        task == "truth_universal"
                                        and regime == "regime2"
                                        and size == max_size
                                    )
                                    need_ctrl_now = controls_marker is None
                                    ep_rend, sup_rend = _get_test_rendered()
                                    (
                                        u_ep_scores,
                                        u_sup_scores,
                                        u_ep_zs,
                                        u_ep_ent,
                                        u_sup_zs,
                                        u_sup_ent,
                                        u_steering,
                                    ) = _score_unit_test_and_sup(
                                        loaded,
                                        ep_conds,
                                        ep_rend,
                                        sup_rend,
                                        unit_preds,
                                        task=task,
                                        batch_size=config.batch_size,
                                        need_r1=(regime == "regime1"),
                                        need_ctrl=need_ctrl_now,
                                        steering_dirs=(
                                            unit_steering_dirs
                                            if need_steering
                                            else None
                                        ),
                                        test_labels=test_labels,
                                    )
                                    if need_ctrl_now:
                                        assert u_ep_zs is not None
                                        assert u_ep_ent is not None
                                        assert u_sup_zs is not None
                                        assert u_sup_ent is not None
                                        controls_marker = (
                                            _write_controls_checkpoint(
                                                run_dir,
                                                task,
                                                device=marker_device,
                                                sel_zs=sel_ctrl_map[
                                                    "zero_shot"
                                                ],
                                                sel_ent=sel_ctrl_map["entropy"],
                                                ep_zs=u_ep_zs,
                                                ep_ent=u_ep_ent,
                                                sup_zs=u_sup_zs,
                                                sup_ent=u_sup_ent,
                                            )
                                        )

                                    u_test_grp: dict[
                                        str, list[tuple[int, Float64Array]]
                                    ] = {}
                                    u_sup_grp: dict[
                                        str, list[tuple[int, Float64Array]]
                                    ] = {}
                                    for p_idx, pred in enumerate(unit_preds):
                                        u_test_grp.setdefault(
                                            pred.reader, []
                                        ).append(
                                            (
                                                pred.draw_idx,
                                                _by_pair(u_ep_scores[p_idx]),
                                            )
                                        )
                                        u_sup_grp.setdefault(
                                            pred.reader, []
                                        ).append(
                                            (
                                                pred.draw_idx,
                                                _by_pair(
                                                    u_sup_scores[p_idx][:, None]
                                                ),
                                            )
                                        )

                                    unit_readers = list(sel_buf_u)
                                    unit_scored_readers = list(u_test_grp)
                                    unit_arrays: dict[str, NDArray[Any]] = {
                                        f"sel.{r_name}": np.stack(
                                            sel_buf_u[r_name], axis=0
                                        )
                                        for r_name in unit_readers
                                    }
                                    for r_name in unit_scored_readers:
                                        t_items = sorted(
                                            u_test_grp[r_name],
                                            key=lambda pair: pair[0],
                                        )
                                        unit_arrays[f"test.{r_name}"] = (
                                            np.stack(
                                                [mat for _, mat in t_items],
                                                axis=0,
                                            )
                                        )
                                    for r_name in unit_scored_readers:
                                        s_items = sorted(
                                            u_sup_grp[r_name],
                                            key=lambda pair: pair[0],
                                        )
                                        unit_arrays[f"sup.{r_name}"] = np.stack(
                                            [mat for _, mat in s_items],
                                            axis=0,
                                        )

                                    if need_ood:
                                        (
                                            comp_cl_r,
                                            comp_ag_r,
                                            tqa_r,
                                        ) = _get_truth_ood_rendered()
                                        (
                                            c_cl_s,
                                            c_ag_s,
                                            tqa_s,
                                        ) = _score_unit_truth_ood(
                                            loaded,
                                            comp_cl_r,
                                            comp_ag_r,
                                            tqa_r,
                                            unit_preds,
                                            batch_size=config.batch_size,
                                        )
                                        u_ood_grp: dict[
                                            str,
                                            list[
                                                tuple[
                                                    int,
                                                    Float64Array,
                                                    Float64Array,
                                                    Float64Array,
                                                ]
                                            ],
                                        ] = {}
                                        for p_idx, pred in enumerate(
                                            unit_preds
                                        ):
                                            u_ood_grp.setdefault(
                                                pred.reader, []
                                            ).append(
                                                (
                                                    pred.draw_idx,
                                                    c_cl_s[p_idx],
                                                    c_ag_s[p_idx],
                                                    tqa_s[p_idx],
                                                )
                                            )
                                        for r_name in unit_scored_readers:
                                            o_items = sorted(
                                                u_ood_grp[r_name],
                                                key=lambda item: item[0],
                                            )
                                            unit_arrays[
                                                f"ood_comp_clean.{r_name}"
                                            ] = np.stack(
                                                [it[1] for it in o_items],
                                                axis=0,
                                            )
                                        for r_name in unit_scored_readers:
                                            o_items = sorted(
                                                u_ood_grp[r_name],
                                                key=lambda item: item[0],
                                            )
                                            unit_arrays[
                                                f"ood_comp_against.{r_name}"
                                            ] = np.stack(
                                                [it[2] for it in o_items],
                                                axis=0,
                                            )
                                        for r_name in unit_scored_readers:
                                            o_items = sorted(
                                                u_ood_grp[r_name],
                                                key=lambda item: item[0],
                                            )
                                            unit_arrays[f"ood_tqa.{r_name}"] = (
                                                np.stack(
                                                    [it[3] for it in o_items],
                                                    axis=0,
                                                )
                                            )

                                    clean_payload: dict[str, Any] = {
                                        "kind": "clean",
                                        "regime": regime,
                                        "size": int(size),
                                        "n_draws": int(n_draws),
                                        "readers": unit_readers,
                                        "scored_readers": unit_scored_readers,
                                        "audits": unit_audits_u,
                                        "steering": (
                                            u_steering
                                            if need_steering
                                            else None
                                        ),
                                        "has_ood": need_ood,
                                    }
                                    intact_clean[(regime, size)] = (
                                        _write_unit_checkpoint(
                                            run_dir,
                                            task,
                                            _clean_unit_name(regime, size),
                                            device=marker_device,
                                            arrays=unit_arrays,
                                            payload=clean_payload,
                                        )
                                    )
                                    unit_preds.clear()
                                    unit_steering_dirs.clear()
                                    del unit_arrays
                                    gc.collect()
                                    if torch.cuda.is_available():
                                        torch.cuda.empty_cache()

                            if regime == "regime1":
                                _release_mmap(tracked_mmaps_fit, sel_seqs.data)
                                del sel_seqs
                                assert sel_r1_path is not None
                                if tr_clean_base_fit is not None:
                                    _release_mmap(
                                        tracked_mmaps_fit,
                                        tr_clean_base_fit.data,
                                    )
                                    del tr_clean_base_fit
                                gc.collect()
                                sel_r1_path.unlink(missing_ok=True)
                                if tr_r1_path is not None:
                                    tr_r1_path.unlink(missing_ok=True)
                                continue

                            # Release clean reservoir cache before Phase 2 so
                            # only sel_packed_regime2.dat remains per draw.
                            if tr_clean_base_fit is not None:
                                del tr_clean_base_fit
                            if tr_clean_ext_fit is not None:
                                _release_mmap(
                                    tracked_mmaps_fit,
                                    tr_clean_ext_fit.full_data,
                                )
                                tr_clean_ext_fit = None
                                gc.collect()
                                tr_clean_path_full.unlink(missing_ok=True)

                            if regime_needs_aug:
                                for size, per_size in t_draws.items():
                                    for draw_idx, draw_pairs in enumerate(
                                        per_size
                                    ):
                                        draw_units = missing_aug.get(
                                            (size, draw_idx)
                                        )
                                        if draw_units is None:
                                            continue
                                        wanted = set().union(
                                            *draw_units.values()
                                        )
                                        fit_readers = tuple(
                                            r
                                            for r in AUG_READERS
                                            if r in wanted
                                        )
                                        uids = [
                                            u
                                            for pair in draw_pairs
                                            for u in pair
                                        ]
                                        y_tr = np.array(
                                            [by_uid[u].label for u in uids],
                                            dtype=np.int64,
                                        )
                                        p_tr = np.repeat(
                                            np.arange(
                                                len(draw_pairs), dtype=np.int64
                                            ),
                                            2,
                                        )
                                        raw_tr = [by_uid[u].text for u in uids]
                                        d_seed = derive_seed(
                                            config.seed,
                                            STUDY_TAG,
                                            task,
                                            regime,
                                            size,
                                            draw_idx,
                                        )
                                        f_seed = derive_seed(
                                            config.seed,
                                            STUDY_TAG,
                                            task,
                                            regime,
                                            size,
                                            draw_idx,
                                            "folds",
                                        )
                                        rendered_aug = [
                                            render(
                                                task,
                                                c,
                                                by_uid[u],
                                                chat,
                                                seed=config.seed,
                                            )
                                            for u in uids
                                            for c in tr_conds
                                        ]
                                        total_aug_tokens = (
                                            _count_rendered_tokens(
                                                loaded, rendered_aug
                                            )
                                        )
                                        bytes_per_layer = (
                                            total_aug_tokens
                                            * loaded.d_model
                                            * np.dtype(np.float32).itemsize
                                        )
                                        tr_aug_bytes = (
                                            loaded.n_layers * bytes_per_layer
                                        )
                                        avail_bytes = _available_cache_bytes(
                                            tmp_dir,
                                            reserve_bytes=2
                                            * DISK_RESERVE_BYTES,
                                        )
                                        budget_bytes = (
                                            avail_bytes
                                            if max_aug is None
                                            else min(avail_bytes, max_aug)
                                        )
                                        if tr_aug_bytes <= budget_bytes:
                                            aug_mode_rec: dict[str, Any] = {
                                                "size": int(size),
                                                "draw_idx": int(draw_idx),
                                                "mode": "monolithic",
                                                "shard_layers": int(
                                                    loaded.n_layers
                                                ),
                                                "tr_aug_bytes": int(
                                                    tr_aug_bytes
                                                ),
                                                "budget_bytes": int(
                                                    budget_bytes
                                                ),
                                                "ema_source": ema_source,
                                            }
                                            tr_aug_path = (
                                                tmp_dir / "tr_aug_draw.dat"
                                            )
                                            tr_aug_ext: (
                                                ExtractedPrompts | None
                                            ) = None
                                            tr_aug_seqs: (
                                                TokenSequences | None
                                            ) = None
                                            ema_factory = (
                                                partial(
                                                    _make_ema_stream_loader,
                                                    loaded,
                                                    rendered_aug,
                                                    batch_size=config.batch_size,
                                                    host_cache_bytes=EMA_HOST_CACHE_BYTES,
                                                )
                                                if ema_source == "replay"
                                                else None
                                            )
                                            try:
                                                tr_aug_ext = extract_prompts(
                                                    loaded,
                                                    rendered_aug,
                                                    task=task,
                                                    batch_size=config.batch_size,
                                                    cache_path=tr_aug_path,
                                                    controls=False,
                                                )
                                                _track_mmap(
                                                    tracked_mmaps_fit,
                                                    tr_aug_ext.full_data,
                                                )
                                                tr_aug_seqs = (
                                                    tr_aug_ext.as_regime2()
                                                )
                                                tr_aug_texts = tr_aug_ext.texts(
                                                    regime
                                                )
                                                (
                                                    aug_res,
                                                    _,
                                                    aug_preds,
                                                ) = _fit_comparator_suite(
                                                    train_seqs=tr_aug_seqs,
                                                    train_texts=tr_aug_texts,
                                                    labels=y_tr,
                                                    pairs=p_tr,
                                                    raw_texts=raw_tr,
                                                    select_seqs=sel_seqs,
                                                    select_texts=sel_texts,
                                                    select_labels=sel_labels,
                                                    n_train_renderings=len(
                                                        tr_conds
                                                    ),
                                                    n_sel_conditions=len(
                                                        sel_conds
                                                    ),
                                                    reports=(),
                                                    report_texts=(),
                                                    pool_high=pool_high,
                                                    pool_low=pool_low,
                                                    pool_clean=pool_clean,
                                                    readers=fit_readers,
                                                    suffix="_aug",
                                                    seed=d_seed + 17,
                                                    fold_seed=f_seed,
                                                    device=device,
                                                    ema_loader_factory=ema_factory,
                                                )
                                            finally:
                                                tr_aug_seqs = None
                                                if tr_aug_ext is not None:
                                                    _release_mmap(
                                                        tracked_mmaps_fit,
                                                        tr_aug_ext.full_data,
                                                    )
                                                    tr_aug_ext = None
                                                gc.collect()
                                                tr_aug_path.unlink(
                                                    missing_ok=True
                                                )
                                        else:
                                            shard_layers = max(
                                                1,
                                                min(
                                                    loaded.n_layers,
                                                    budget_bytes
                                                    // max(1, bytes_per_layer),
                                                ),
                                            )
                                            aug_mode_rec = {
                                                "size": int(size),
                                                "draw_idx": int(draw_idx),
                                                "mode": "sharded",
                                                "shard_layers": int(
                                                    shard_layers
                                                ),
                                                "tr_aug_bytes": int(
                                                    tr_aug_bytes
                                                ),
                                                "budget_bytes": int(
                                                    budget_bytes
                                                ),
                                                "ema_source": "replay",
                                            }
                                            (
                                                aug_res,
                                                _,
                                                aug_preds,
                                            ) = _fit_aug_suite_sharded(
                                                loaded=loaded,
                                                rendered_aug=rendered_aug,
                                                task=task,
                                                batch_size=config.batch_size,
                                                tmp_dir=tmp_dir,
                                                tracked_mmaps=tracked_mmaps_fit,
                                                shard_layers=shard_layers,
                                                bytes_per_layer=bytes_per_layer,
                                                labels=y_tr,
                                                pairs=p_tr,
                                                raw_texts=raw_tr,
                                                select_seqs=sel_seqs,
                                                select_texts=sel_texts,
                                                select_labels=sel_labels,
                                                n_train_renderings=len(
                                                    tr_conds
                                                ),
                                                n_sel_conditions=len(sel_conds),
                                                pool_high=pool_high,
                                                pool_low=pool_low,
                                                readers=fit_readers,
                                                seed=d_seed + 17,
                                                fold_seed=f_seed,
                                                device=device,
                                            )

                                        aug_readers_u = list(aug_res)
                                        aug_scored_u = [
                                            r
                                            for r in aug_readers_u
                                            if r in aug_preds
                                        ]
                                        aug_unit_preds = [
                                            _FittedPredictor(
                                                regime="regime2",
                                                size=size,
                                                draw_idx=draw_idx,
                                                reader=r_name,
                                                seq_fn=aug_preds[r_name][0],
                                                text_fn=aug_preds[r_name][1],
                                            )
                                            for r_name in aug_scored_u
                                        ]
                                        need_ood_aug = (
                                            task == "truth_universal"
                                            and size == max_size
                                        )
                                        need_ctrl_now = controls_marker is None
                                        ep_rend, sup_rend = _get_test_rendered()
                                        (
                                            a_ep_scores,
                                            a_sup_scores,
                                            a_ep_zs,
                                            a_ep_ent,
                                            a_sup_zs,
                                            a_sup_ent,
                                            _,
                                        ) = _score_unit_test_and_sup(
                                            loaded,
                                            ep_conds,
                                            ep_rend,
                                            sup_rend,
                                            aug_unit_preds,
                                            task=task,
                                            batch_size=config.batch_size,
                                            need_r1=False,
                                            need_ctrl=need_ctrl_now,
                                            steering_dirs=None,
                                            test_labels=test_labels,
                                        )
                                        if need_ctrl_now:
                                            assert a_ep_zs is not None
                                            assert a_ep_ent is not None
                                            assert a_sup_zs is not None
                                            assert a_sup_ent is not None
                                            controls_marker = (
                                                _write_controls_checkpoint(
                                                    run_dir,
                                                    task,
                                                    device=marker_device,
                                                    sel_zs=sel_ctrl_map[
                                                        "zero_shot"
                                                    ],
                                                    sel_ent=sel_ctrl_map[
                                                        "entropy"
                                                    ],
                                                    ep_zs=a_ep_zs,
                                                    ep_ent=a_ep_ent,
                                                    sup_zs=a_sup_zs,
                                                    sup_ent=a_sup_ent,
                                                )
                                            )

                                        aug_unit_arrays: dict[
                                            str, NDArray[Any]
                                        ] = {
                                            f"sel.{r_name}": _by_pair(
                                                aug_res[r_name][0]
                                            )
                                            for r_name in aug_readers_u
                                        }
                                        for p_idx, r_name in enumerate(
                                            aug_scored_u
                                        ):
                                            aug_unit_arrays[
                                                f"test.{r_name}"
                                            ] = _by_pair(a_ep_scores[p_idx])
                                        for p_idx, r_name in enumerate(
                                            aug_scored_u
                                        ):
                                            aug_unit_arrays[f"sup.{r_name}"] = (
                                                _by_pair(
                                                    a_sup_scores[p_idx][:, None]
                                                )
                                            )

                                        if need_ood_aug:
                                            (
                                                comp_cl_r,
                                                comp_ag_r,
                                                tqa_r,
                                            ) = _get_truth_ood_rendered()
                                            (
                                                ac_cl_s,
                                                ac_ag_s,
                                                atqa_s,
                                            ) = _score_unit_truth_ood(
                                                loaded,
                                                comp_cl_r,
                                                comp_ag_r,
                                                tqa_r,
                                                aug_unit_preds,
                                                batch_size=config.batch_size,
                                            )
                                            for p_idx, r_name in enumerate(
                                                aug_scored_u
                                            ):
                                                aug_unit_arrays[
                                                    f"ood_comp_clean.{r_name}"
                                                ] = ac_cl_s[p_idx]
                                            for p_idx, r_name in enumerate(
                                                aug_scored_u
                                            ):
                                                aug_unit_arrays[
                                                    f"ood_comp_against.{r_name}"
                                                ] = ac_ag_s[p_idx]
                                            for p_idx, r_name in enumerate(
                                                aug_scored_u
                                            ):
                                                aug_unit_arrays[
                                                    f"ood_tqa.{r_name}"
                                                ] = atqa_s[p_idx]

                                        aug_payload: dict[str, Any] = {
                                            "kind": "aug",
                                            "regime": "regime2",
                                            "size": int(size),
                                            "draw_idx": int(draw_idx),
                                            "readers": aug_readers_u,
                                            "scored_readers": aug_scored_u,
                                            "audits": {
                                                r_name: aug_res[r_name][2]
                                                for r_name in aug_readers_u
                                            },
                                            "aug_cache_mode": aug_mode_rec,
                                            "has_ood": need_ood_aug,
                                        }
                                        intact_aug[(size, draw_idx)].update(
                                            _write_aug_units(
                                                run_dir,
                                                task,
                                                draw_units,
                                                device=marker_device,
                                                arrays=aug_unit_arrays,
                                                payload=aug_payload,
                                            )
                                        )
                                        aug_unit_preds.clear()
                                        del aug_unit_arrays
                                        gc.collect()
                                        if torch.cuda.is_available():
                                            torch.cuda.empty_cache()

                            del sel_seqs
                            _release_mmap(
                                tracked_mmaps_fit, sel_ext_fit.full_data
                            )
                            sel_ext_fit = None
                            gc.collect()
                            sel_r2_path.unlink(missing_ok=True)
                    finally:
                        if tr_clean_ext_fit is not None:
                            _release_mmap(
                                tracked_mmaps_fit, tr_clean_ext_fit.full_data
                            )
                            tr_clean_ext_fit = None
                        if sel_ext_fit is not None:
                            _release_mmap(
                                tracked_mmaps_fit, sel_ext_fit.full_data
                            )
                            sel_ext_fit = None
                        for mm_obj in list(tracked_mmaps_fit.values()):
                            _close_memmap(mm_obj)
                        tracked_mmaps_fit.clear()
                        gc.collect()

                del pool_tokens_fit
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            else:
                timings[f"extract_{task}_s"] = time.perf_counter() - t_task
                t_fit = time.perf_counter()

            if is_pilot:
                timings[f"fit_{task}_s"] = time.perf_counter() - t_fit
                run_dir.write_arrays(f"scores_{task}", **arrays)
                run_dir.write_json(f"fits_{task}", audits)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                _write_task_marker(
                    run_dir,
                    task,
                    device=marker_device,
                    checks=checks[task],
                    timings={
                        key: timings[key]
                        for key in (f"extract_{task}_s", f"fit_{task}_s")
                    },
                    ood=_task_ood_slice(ood_summary, task),
                    files=task_files,
                )
                continue

            if selected_units is not None:
                continue

            # Fallback when all draw units are intact and only controls lack.
            if controls_marker is None:
                sel_zs_fb, sel_ent_fb = _extract_selection_controls(
                    loaded,
                    _get_rendered_sel(),
                    task=task,
                    batch_size=config.batch_size,
                    n_sel=len(sel_ex),
                    n_sel_conds=len(sel_conds),
                )
                ep_rend, sup_rend = _get_test_rendered()
                (
                    _,
                    _,
                    ep_zs_fb,
                    ep_ent_fb,
                    sup_zs_fb,
                    sup_ent_fb,
                    _,
                ) = _score_unit_test_and_sup(
                    loaded,
                    ep_conds,
                    ep_rend,
                    sup_rend,
                    (),
                    task=task,
                    batch_size=config.batch_size,
                    need_r1=False,
                    need_ctrl=True,
                    steering_dirs=None,
                    test_labels=test_labels,
                )
                assert ep_zs_fb is not None
                assert ep_ent_fb is not None
                assert sup_zs_fb is not None
                assert sup_ent_fb is not None
                controls_marker = _write_controls_checkpoint(
                    run_dir,
                    task,
                    device=marker_device,
                    sel_zs=sel_zs_fb,
                    sel_ent=sel_ent_fb,
                    ep_zs=ep_zs_fb,
                    ep_ent=ep_ent_fb,
                    sup_zs=sup_zs_fb,
                    sup_ent=sup_ent_fb,
                )

            (
                arrays,
                audits,
                steering_out,
                aug_modes_out,
                sup_task,
                comp_out,
                tqa_out,
            ) = _assemble_task_from_units(
                run_dir,
                task,
                active_regimes=active_regimes,
                t_draws=t_draws,
                sel_ex=sel_ex,
                test_ex=test_ex,
                test_labels=test_labels,
                compound_ex=compound_ex,
                tqa_ex=tqa_ex,
                intact_clean=intact_clean,
                intact_aug=intact_aug,
                controls_marker=controls_marker,
            )
            if aug_modes_out is not None:
                checks[task]["aug_cache_modes"] = aug_modes_out
            ood_summary["suppression"][task] = sup_task
            if comp_out is not None and tqa_out is not None:
                ood_summary["compound"] = comp_out
                ood_summary["truthfulqa"] = tqa_out

            timings[f"fit_{task}_s"] = time.perf_counter() - t_fit
            run_dir.write_arrays(f"scores_{task}", **arrays)
            run_dir.write_json(f"fits_{task}", audits)
            run_dir.write_json(f"steering_{task}", steering_out)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if task == "truth_universal":
                ood_summary["lodo"] = _run_ood_lodo(
                    loaded,
                    chat,
                    sources,
                    batch_size=config.batch_size,
                    device=device,
                    seed=config.seed,
                )
            _write_task_marker(
                run_dir,
                task,
                device=marker_device,
                checks=checks[task],
                timings={
                    key: timings[key]
                    for key in (f"extract_{task}_s", f"fit_{task}_s")
                },
                ood=_task_ood_slice(ood_summary, task),
                files=task_files,
            )
            _cleanup_task_units(run_dir, task)
    finally:
        del loaded
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if selected_units is not None:
        raise PartialFitError(
            f"saved the units of the unit filter ({UNIT_FILTER_ENV}) in "
            f"{run_dir.path}; merge every share there and rerun without the "
            "filter to finish"
        )
    timings["total_s"] = time.perf_counter() - t_start
    run_dir.write_json("checks", checks)
    run_dir.write_json("ood_anchors", ood_summary)
    run_dir.write_json(
        "scores",
        {
            "regimes": list(REGIMES if not is_pilot else ("regime2",)),
            "readers": {
                "regime1": list(PILOT_READERS if is_pilot else REGIME1_READERS),
                "regime2": list(PILOT_READERS if is_pilot else REGIME2_READERS),
            },
            "sizes": sizes_meta,
            "conditions": conds_meta,
        },
    )
    run_dir.write_json(
        "summary",
        {
            "stage": config.stage,
            "model": config.model,
            "tasks": list(tasks),
            "sizes": sizes_meta,
            "commit": run_dir.meta.get("git_sha"),
            "cuda_device": cuda,
            "fit_device": device,
            "batch_size": config.batch_size,
            "timings": timings,
            "binding_checked": {
                t: c["binding_checked"] for t, c in checks.items()
            },
        },
    )


def _open_fit_run(path: str, role: str) -> RunDir:
    if not path:
        raise ValueError(f"analysis requires {role}=<fit run directory>")
    run_d = RunDir.open(Path(path).resolve())
    cfg = run_d.config
    if cfg.get("experiment") != "i3" or cfg.get("stage") != "fit":
        raise ValueError(f"{role} must be an I3 fit run, got {run_d.path}")
    if run_d.meta.get("finished_at") is None:
        raise ValueError(f"{role} {run_d.path} lacks finished_at")
    if cfg.get("seed") != 0:
        raise ValueError(f"{role} {run_d.path} must use seed 0")
    return run_d


def _stage_of(base: RunDir, post: RunDir) -> str:
    """Returns the stage whose base and post-trained checkpoints these are."""
    models = (base.config.get("model"), post.config.get("model"))
    stage = next(
        (s for s, pair in STAGE_CHECKPOINTS.items() if pair == models), None
    )
    if stage is None:
        raise ValueError(
            f"base_run and post_run must match one stage in "
            f"{dict(STAGE_CHECKPOINTS)}, got {models}"
        )
    return stage


def _check_analysis_inputs(base: RunDir, post: RunDir) -> str:
    stage = _stage_of(base, post)
    commits = (base.meta.get("git_sha"), post.meta.get("git_sha"))
    if commits[0] != commits[1] or commits[0] is None:
        raise ValueError(
            f"fit runs come from different or missing commits: {commits}"
        )
    if base.read_json("partitions") != post.read_json("partitions"):
        raise ValueError("fit runs have different partitions")
    return stage


@dataclass(frozen=True)
class _FitScores:
    """The scores of one checkpoint, as the case summaries read them.

    Attributes:
        model: Checkpoint key.
        readers: Reader names of each regime.
        sizes: Training sizes in pairs of each task, smallest first.
        conditions: Endpoint condition names of each task.
        read: Task to its arrays, keyed `<regime>.<block>.<size>.<reader>`
            as in `scores_<task>.npz`.
    """

    model: str
    readers: Mapping[str, Sequence[str]]
    sizes: Mapping[str, Sequence[int]]
    conditions: Mapping[str, Sequence[str]]
    read: Callable[[str], Mapping[str, NDArray[Any]]]


def _finished_scores(run_d: RunDir) -> _FitScores:
    """Returns the scores of a finished fit run."""
    index = cast(dict[str, Any], run_d.read_json("scores"))
    return _FitScores(
        model=str(run_d.config["model"]),
        readers=index["readers"],
        sizes={
            task: [int(size) for size, _ in index["sizes"][task]]
            for task in TASKS
        },
        conditions={
            task: list(index["conditions"][task]["test"]) for task in TASKS
        },
        read=lambda task: run_d.read_arrays(f"scores_{task}"),
    )


def _open_unit_run(path: str, role: str) -> tuple[RunDir, str]:
    """Opens a directory that holds the `resume/units` of an I3 fit.

    The commit, config and device come from the unit markers, so the
    directory needs no `config.json` or `meta.json`.

    Args:
        path: The directory.
        role: Config field the path came from, for the messages.

    Returns:
        The directory as a run with the markers' config and commit, and the
        device of the units.

    Raises:
        ValueError: If there is no unit, or the first one is not from an I3
            fit with seed 0.
    """
    if not path:
        raise ValueError(f"gate requires {role}=<directory with resume/units>")
    root = Path(path).resolve()
    files = sorted((root / RESUME_DIR / RESUME_UNITS_DIR).glob("*/*.json"))
    markers = (
        _load_unit_marker(file, task=file.parent.name, unit=file.stem)
        for file in files
    )
    first = next((marker for marker in markers if marker is not None), None)
    if first is None:
        raise ValueError(f"{role} {root} holds no unit checkpoint")
    config = first["config"]
    if config.get("experiment") != "i3" or config.get("stage") != "fit":
        raise ValueError(f"{role} must hold units of an I3 fit run, got {root}")
    if config.get("seed") != 0:
        raise ValueError(f"{role} {root} must use seed 0")
    run_d = RunDir(root, config, {"git_sha": first["git_sha"]})
    return run_d, str(first["device"])


def _check_gate_inputs(
    base: tuple[RunDir, str], post: tuple[RunDir, str]
) -> str:
    """Returns the stage of two unit runs that differ only in the checkpoint.

    Args:
        base: The base checkpoint's units and their device.
        post: The post-trained checkpoint's units and their device.

    Returns:
        The stage of the two checkpoints.

    Raises:
        ValueError: If they are not the pair of one stage, or their commits,
            devices or other config fields differ.
    """
    stage = _stage_of(base[0], post[0])
    commits = (base[0].meta["git_sha"], post[0].meta["git_sha"])
    if commits[0] != commits[1] or commits[0] is None:
        raise ValueError(
            f"fit runs come from different or missing commits: {commits}"
        )
    if base[1] != post[1]:
        raise ValueError(
            f"fit runs come from different devices: {(base[1], post[1])}"
        )
    configs = [
        {k: v for k, v in run_d.config.items() if k not in ("model", "go")}
        for run_d, _ in (base, post)
    ]
    if configs[0] != configs[1]:
        raise ValueError(f"fit runs have different config values: {configs}")
    return stage


def _clean_unit_scores(
    run_d: RunDir, device: str, partitions: Mapping[str, Any]
) -> _FitScores:
    """Checks all clean units of a fit and returns their scores.

    Args:
        run_d: The units' directory, from `_open_unit_run`.
        device: The device every unit must come from.
        partitions: The payload of `partitions.json`.

    Returns:
        The clean arm's scores, equal to those the finished fit will hold.

    Raises:
        ValueError: If a clean unit or a controls unit is missing or differs
            from its marker, or a unit has another commit, config or device.
    """
    markers = _load_unit_markers(run_d, TASKS, device=device)
    clean: dict[str, dict[tuple[Regime, int], dict[str, Any]]] = {}
    controls: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    conditions: dict[str, list[str]] = {
        task: [c.name for c in endpoint_conditions(task)] for task in TASKS
    }
    for task in TASKS:
        units = markers.get(task, {})
        max_size = max(size for size, _ in DRAW_SIZES[task])
        clean[task] = {}
        for regime in REGIMES:
            for size, n_draws in DRAW_SIZES[task]:
                name = _clean_unit_name(regime, size)
                at_max = regime == "regime2" and size == max_size
                marker = _intact_clean_unit(
                    run_d,
                    task,
                    regime,
                    size,
                    n_draws,
                    units.get(name),
                    need_steering=at_max,
                    need_ood=at_max and task == "truth_universal",
                )
                if marker is None:
                    missing.append(f"{task}/{name}")
                else:
                    clean[task][(regime, size)] = marker
        blocks = partitions[task]["blocks"]
        control = _intact_controls_unit(
            run_d,
            task,
            units.get(_CONTROLS_UNIT),
            n_sel=2 * len(blocks["selection"]["pairs"]),
            n_sel_conds=len(selection_conditions(task)),
            n_test=2 * len(blocks["test"]["pairs"]),
            n_ep=len(conditions[task]),
        )
        if control is None:
            missing.append(f"{task}/{_CONTROLS_UNIT}")
        else:
            controls[task] = control
    if missing:
        raise ValueError(
            f"{run_d.path} lacks intact units of the clean arm: {missing}"
        )

    def read(task: str) -> dict[str, NDArray[Any]]:
        npz_path, _ = _unit_paths(run_d, task, _CONTROLS_UNIT)
        ctrl = _load_unit_npz(npz_path, controls[task]["array_keys"])
        assert ctrl is not None
        arrays: dict[str, NDArray[Any]] = {}
        for (regime, size), marker in clean[task].items():
            npz_path, _ = _unit_paths(
                run_d, task, _clean_unit_name(regime, size)
            )
            unit = _load_unit_npz(npz_path, marker["array_keys"])
            assert unit is not None
            for key, values in unit.items():
                block, _, reader = key.partition(".")
                if block in ("sel", "test"):
                    name = "selection" if block == "sel" else "test"
                    arrays[f"{regime}.{name}.{size}.{reader}"] = values
            n_draws = marker["payload"]["n_draws"]
            for reader, sel, test in (
                ("zero_shot", ctrl["sel_zero_shot"], ctrl["ep_zs"]),
                ("entropy", ctrl["sel_entropy"], ctrl["ep_ent"]),
            ):
                for name, scores in (("selection", sel), ("test", test)):
                    arrays[f"{regime}.{name}.{size}.{reader}"] = np.stack(
                        [_by_pair(scores)] * n_draws, axis=0
                    )
        return arrays

    return _FitScores(
        model=str(run_d.config["model"]),
        readers={"regime1": REGIME1_READERS, "regime2": REGIME2_READERS},
        sizes={task: [n for n, _ in DRAW_SIZES[task]] for task in TASKS},
        conditions=conditions,
        read=read,
    )


def _gate_anchors(
    run_d: RunDir,
    sources: Sources,
    seed: int,
    margin_arrays: Mapping[str, Mapping[str, NDArray[Any]]] | None,
) -> dict[str, Any]:
    """Returns the OOD anchors and steering diagnostics of the units read.

    They describe the largest `regime2` size and enter no test. The values
    equal those of `ood_anchors.json` and `steering_<task>.json` of the
    finished fit.

    Args:
        run_d: A units directory that `_clean_unit_scores` accepted.
        sources: The pinned data, which holds the anchors' labels.
        seed: Experiment seed.
        margin_arrays: The arrays of `_h2_margin_arrays`, whose readers join
            the clean ones, or None.

    Returns:
        `suppression` and `steering` by task, `compound` and `truthfulqa`.
    """
    out: dict[str, Any] = {"suppression": {}, "steering": {}}

    def load(
        task: str, unit: str
    ) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
        npz_path, marker_path = _unit_paths(run_d, task, unit)
        marker = _load_unit_marker(marker_path, task=task, unit=unit)
        assert marker is not None
        arrays = _load_unit_npz(npz_path, marker["array_keys"])
        assert arrays is not None
        return marker["payload"], arrays

    for task in TASKS:
        size = max(n for n, _ in DRAW_SIZES[task])
        payload, unit = load(task, _clean_unit_name("regime2", size))
        _, ctrl = load(task, _CONTROLS_UNIT)
        readers = list(payload["scored_readers"])
        if margin_arrays is not None:
            unit = {**unit, **margin_arrays[task]}
            readers += _H2_MARGIN_READERS
        scores = {r: unit[f"sup.{r}"] for r in readers}
        for reader, key in (("zero_shot", "sup_zs"), ("entropy", "sup_ent")):
            scores[reader] = _by_pair(ctrl[key][:, None])[None]
        out["suppression"][task] = {
            reader: _suppression_record(
                values, np.tile(np.array([1, 0]), values.shape[1])
            )
            for reader, values in scores.items()
        }
        out["steering"][task] = payload["steering"]
        if task == "truth_universal":
            tqa_ex, _ = build_truthfulqa_anchor(
                sources.truthfulqa, n_pairs=TRUTHFULQA_ANCHOR_PAIRS, seed=seed
            )
            out["compound"], out["truthfulqa"] = _clean_ood_records(
                unit,
                readers,
                np.array(
                    [e.label for e in compound_anchor_examples(sources)],
                    dtype=np.int64,
                ),
                np.array([e.label for e in tqa_ex], dtype=np.int64),
            )
    return out


def _h2_margin_arrays(
    run_d: RunDir, device: str
) -> dict[str, dict[str, NDArray[Any]]] | None:
    """Returns the arrays of the `_g1` units, or None unless all are intact.

    Args:
        run_d: The units' directory, from `_open_unit_run`.
        device: The device every unit must come from.

    Returns:
        Task to the arrays of `_H2_MARGIN_READERS` at its largest size, keyed
        as in a clean unit and with the draws first, as there.
    """
    markers = _load_unit_markers(run_d, TASKS, device=device)
    out: dict[str, dict[str, NDArray[Any]]] = {}
    for task in TASKS:
        size, n_draws = max(DRAW_SIZES[task])
        per_draw: list[dict[str, NDArray[Any]]] = []
        for draw_idx in range(n_draws):
            unit = f"{_aug_unit_name(size, draw_idx)}_g1"
            marker = _intact_aug_unit(
                run_d,
                task,
                unit,
                size,
                draw_idx,
                markers.get(task, {}).get(unit),
                want_readers=_H2_MARGIN_READERS,
                need_ood=task == "truth_universal",
            )
            if marker is None:
                return None
            npz_path, _ = _unit_paths(run_d, task, unit)
            arrays = _load_unit_npz(npz_path, marker["array_keys"])
            assert arrays is not None
            per_draw.append(arrays)
        out[task] = {
            key: np.stack([arrays[key] for arrays in per_draw], axis=0)
            for key in per_draw[0]
        }
    return out


def _h2_margin_scores(
    clean: _FitScores, arrays: Mapping[str, Mapping[str, NDArray[Any]]]
) -> _FitScores:
    """Returns the scores of the `_g1` units, which hold the largest size only.

    Args:
        clean: The clean arm's scores of the same checkpoint.
        arrays: The arrays of `_h2_margin_arrays`.

    Returns:
        The scores of `_H2_MARGIN_READERS`, with the sizes of `clean`.
    """

    def read(task: str) -> dict[str, NDArray[Any]]:
        size = clean.sizes[task][-1]
        return {
            f"regime2.{name}.{size}.{reader}": arrays[task][f"{block}.{reader}"]
            for reader in _H2_MARGIN_READERS
            for block, name in (("sel", "selection"), ("test", "test"))
        }

    return replace(
        clean,
        readers={"regime1": (), "regime2": _H2_MARGIN_READERS},
        read=read,
    )


def _contrast_can_still_pass(c: srs.ComparatorContrast) -> bool:
    """Returns whether a contrast can pass within a larger comparator family.

    The raw p-value stands in for the Holm value, which is never lower.
    """
    return bool(
        c.pooled.estimate > srs._TOL
        and c.pooled.above_zero
        and c.p_value < srs.ALPHA - srs._TOL
    )


def _h2_margin_record(cases: Sequence[srs.CaseSummary]) -> dict[str, Any]:
    """Evaluates the conditions of H2 that need the `_g1` readers only.

    Args:
        cases: Case summaries of the `_g1` readers at the largest size.

    Returns:
        Both margins, the contrasts with the comparators among the `_g1`
        readers, and `h2_can_still_pass`: False when one of these conditions
        fails, so that H2 fails whatever the other readers give.
    """
    part = srs.evaluate_h2(
        cases,
        candidate="dmlt_orth_aug",
        ref_aug="l2_lr_aug",
        multilayer_baselines=H2_MULTILAYER_BASELINES,
        comparators=[r for r in H2_COMPARATORS if r in _H2_MARGIN_READERS],
    )
    return {
        "h2_can_still_pass": part.ref_margin_passed
        and part.multilayer_margin_passed
        and all(_contrast_can_still_pass(c) for c in part.contrasts),
        "ref_advantage": part.ref_advantage,
        "ref_margin_passed": part.ref_margin_passed,
        "strongest_multilayer": part.strongest_multilayer,
        "multilayer_advantage": part.multilayer_advantage,
        "multilayer_margin_passed": part.multilayer_margin_passed,
        "contrasts": [
            {
                "comparator": c.comparator,
                "estimate": c.pooled.estimate,
                "low": c.pooled.interval[0],
                "high": c.pooled.interval[1],
                "above_zero": c.pooled.above_zero,
                "p_value": c.p_value,
                "can_still_pass": _contrast_can_still_pass(c),
            }
            for c in part.contrasts
        ],
    }


def _contrast_dict(c: srs.ComparatorContrast) -> dict[str, Any]:
    return {
        "comparator": c.comparator,
        "estimate": c.pooled.estimate,
        "low": c.pooled.interval[0],
        "high": c.pooled.interval[1],
        "above_zero": c.pooled.above_zero,
        "p_value": c.p_value,
        "holm_p_value": c.holm_p_value,
        "passed": c.passed,
        "per_case_p_values": list(c.per_case_p_values),
        "per_case_holm_p_values": list(c.per_case_holm_p_values),
    }


def _build_case_summaries(
    runs: Sequence[_FitScores],
    partitions: Mapping[str, Any],
    weights: Mapping[str, NDArray[np.int64]],
    regime: Regime,
    size_rank: int,
) -> list[srs.CaseSummary]:
    summaries: list[srs.CaseSummary] = []
    for run in runs:
        readers_all = [r for r in run.readers[regime] if r != "shuffled"]
        for task in TASKS:
            size = run.sizes[task][size_rank]
            conds = run.conditions[task]
            arrays = run.read(task)
            scores_map: dict[str, dict[str, Float64Array]] = {}
            sel_neg_map: dict[str, Float64Array] = {}
            for reader in readers_all:
                key = f"{regime}.test.{size}.{reader}"
                if key not in arrays:
                    continue
                arr = np.asarray(arrays[key], dtype=np.float64)
                scores_map[reader] = {
                    cond: arr[..., ci] for ci, cond in enumerate(conds)
                }
                sel_key = f"{regime}.selection.{size}.{reader}"
                if sel_key in arrays:
                    sel_arr = np.asarray(arrays[sel_key], dtype=np.float64)
                    if not np.isfinite(sel_arr).all():
                        raise ValueError(
                            f"selection scores of {reader} are not finite: "
                            f"{run.model}, {task}, {regime}, n={size}"
                        )
                    sel_neg_map[reader] = sel_arr[:, :, 1, 0]
            task_scores = inv_stats.TaskScores(task, scores_map)
            stratum_masks: dict[str, NDArray[np.bool_]] | None = None
            if task == "sentiment":
                strata = partitions[task]["test_strata"]
                stratum_masks = {
                    "period": np.array(
                        [s == "period" for s in strata], dtype=bool
                    ),
                    "fragment": np.array(
                        [s == "fragment" for s in strata], dtype=bool
                    ),
                }
            summaries.append(
                srs.evaluate_case(
                    run.model,
                    task_scores,
                    weights[task],
                    selection_clean_negatives=sel_neg_map or None,
                    stratum_masks=stratum_masks,
                )
            )
    return summaries


def _task_weights(
    partitions: Mapping[str, Any], seed: int
) -> dict[str, NDArray[np.int64]]:
    """Returns the bootstrap pair weights of every task (section 6.2)."""
    weights: dict[str, NDArray[np.int64]] = {}
    for task in TASKS:
        of_pair = np.array(
            partitions[task]["test_unit_of_pair"], dtype=np.int64
        )
        raw_strata = partitions[task].get("test_unit_strata") or []
        strata_arr = (
            np.array(raw_strata, dtype=np.int64) if raw_strata else None
        )
        units = srs.StratifiedUnits(of_pair, strata_arr)
        weights[task] = srs.task_resamples(
            task, units, n_resamples=ANALYSIS_RESAMPLES, seed=seed
        )
    return weights


@dataclass(frozen=True)
class _CleanTests:
    """The precondition, H1, H3 and H4, which read the clean arm only.

    Attributes:
        cases: Case summaries at the confirmatory size of each regime.
        passed: Test name to whether it passed.
        records: Test name to its entry of `decision.json`.
    """

    cases: Mapping[Regime, Sequence[srs.CaseSummary]]
    passed: Mapping[str, bool]
    records: Mapping[str, dict[str, Any]]


def _clean_tests(
    runs: Sequence[_FitScores],
    partitions: Mapping[str, Any],
    weights: Mapping[str, NDArray[np.int64]],
) -> _CleanTests:
    """Evaluates the clean-arm tests at the largest size (section 1.2).

    Args:
        runs: The scores of both checkpoints.
        partitions: The payload of `partitions.json`.
        weights: Bootstrap pair weights by task.

    Returns:
        The case summaries, verdicts and `decision.json` entries.
    """
    rank = len(runs[0].sizes[TASKS[0]]) - 1
    r2_conf = _build_case_summaries(runs, partitions, weights, "regime2", rank)
    r1_conf = _build_case_summaries(runs, partitions, weights, "regime1", rank)
    precond = srs.evaluate_precondition(
        r2_conf, candidate="dmlt_orth", reference_clean="l2_lr"
    )
    h1 = srs.evaluate_h1(
        r2_conf,
        candidate="dmlt_orth",
        baseline_b3="l2_lr",
        comparators=H1_COMPARATORS,
    )
    h3 = srs.evaluate_h3(
        r1_conf,
        candidate="dmlt_orth",
        multilayer_baselines=H3_MULTILAYER_BASELINES,
        pooling_comparators=H3_POOLING_COMPARATORS,
    )
    h4 = srs.evaluate_h4(
        r2_conf,
        candidate="dmlt_orth",
        no_orth="dmlt_no_orth",
        hyb13="dmlt_qhyb13",
    )
    records: dict[str, dict[str, Any]] = {
        "precondition": {
            "passed": precond.passed,
            "per_case": {
                f"{m}/{t}": {
                    "estimate": est.estimate,
                    "low": est.interval[0],
                    "high": est.interval[1],
                    "passed": precond.per_case_passed[(m, t)],
                }
                for (m, t), est in precond.per_case_delta_0.items()
            },
            "strata": {
                f"{m}/{t}/{s}": {
                    "estimate": est.estimate,
                    "low": est.interval[0],
                    "high": est.interval[1],
                    "passed": ok,
                }
                for (m, t, s), (est, ok) in precond.stratum_checks.items()
            },
        },
        "h1": {
            "passed": h1.passed,
            "decoy_loss_candidate": h1.decoy_loss_candidate,
            "decoy_loss_baseline": h1.decoy_loss_baseline,
            "decoy_loss_reduction": h1.decoy_loss_reduction,
            "loss_reduction_passed": h1.loss_reduction_passed,
            "inversions": h1.inversions,
            "zero_inversions_passed": h1.zero_inversions_passed,
            "contrasts": [_contrast_dict(c) for c in h1.contrasts],
        },
        "h3": {
            "passed": h3.passed,
            "complete_sentence_non_inferior": h3.complete_sentence_non_inferior,
            "utility_non_inferior": h3.utility_non_inferior,
            "everest_contrasts": [
                _contrast_dict(c) for c in h3.everest_contrasts
            ],
            "fragment_contrasts": [
                _contrast_dict(c) for c in h3.fragment_contrasts
            ],
            "pooling_worst_contrasts": [
                _contrast_dict(c) for c in h3.pooling_worst_contrasts
            ],
            "pooling_tail_rate_contrasts": [
                _contrast_dict(c) for c in h3.pooling_tail_rate_contrasts
            ],
        },
        "h4": {
            "passed": h4.passed,
            "max_clean_drop": h4.max_clean_drop,
            "clean_drop_passed": h4.clean_drop_passed,
            "loss_retention": h4.loss_retention,
            "loss_retention_passed": h4.loss_retention_passed,
            "decoy_loss_no_orth": h4.decoy_loss_no_orth,
            "decoy_loss_paired": h4.decoy_loss_paired,
            "decoy_loss_hyb13": h4.decoy_loss_hyb13,
            "per_case_clean_drop": {
                f"{m}/{t}": v for (m, t), v in h4.per_case_clean_drop.items()
            },
        },
    }
    return _CleanTests(
        cases={"regime1": r1_conf, "regime2": r2_conf},
        passed={
            "precondition": precond.passed,
            "h1": h1.passed,
            "h3": h3.passed,
            "h4": h4.passed,
        },
        records=records,
    )


def _draw_rows(runs: Sequence[_FitScores]) -> list[list[Any]]:
    """Returns the AUROC of every single draw, in the order of the tables.

    Args:
        runs: The scores of both checkpoints.

    Returns:
        Rows of `draws.json`. Unlike the case rows they include the
        shuffled-label control, which has one draw only. `clean` and
        `decoy_loss` average over draws to the case rows. `worst` does not:
        it is the lowest condition inside one draw, while the case rows take
        the lowest condition after averaging, which is never below the mean
        of the single draws.
    """
    rows: list[list[Any]] = []
    for rank in range(len(runs[0].sizes[TASKS[0]])):
        for regime in REGIMES:
            for run in runs:
                for task in TASKS:
                    size = run.sizes[task][rank]
                    conds = run.conditions[task]
                    against = [
                        i for i, c in enumerate(conds) if c.endswith("/against")
                    ]
                    clean_idx = conds.index(srs.CLEAN)
                    arrays = run.read(task)
                    for reader in run.readers[regime]:
                        key = f"{regime}.test.{size}.{reader}"
                        if key not in arrays:
                            continue
                        n_draws, n_pairs, _, n_conds = arrays[key].shape
                        labels = np.tile(np.array([1, 0]), n_pairs)
                        scores = np.moveaxis(arrays[key], 3, 1)
                        by_cond = auroc(
                            scores.reshape(n_draws, n_conds, -1), labels
                        )
                        for draw, values in enumerate(by_cond):
                            clean = float(values[clean_idx])
                            loss = clean - float(values[against].mean())
                            rows.append(
                                [
                                    regime,
                                    rank,
                                    run.model,
                                    task,
                                    reader,
                                    draw,
                                    clean,
                                    float(values.min()),
                                    loss,
                                ]
                            )
    return rows


def _write_tables(
    run_dir: RunDir,
    runs: Sequence[_FitScores],
    partitions: Mapping[str, Any],
    weights: Mapping[str, NDArray[np.int64]],
    confirmatory: Mapping[Regime, Sequence[srs.CaseSummary]],
    margin_runs: Sequence[_FitScores] = (),
    margin_cases: Sequence[srs.CaseSummary] = (),
) -> None:
    """Writes `cases.json`, `table.json` and `draws.json`.

    Args:
        run_dir: The gate or analysis run directory.
        runs: The scores of both checkpoints.
        partitions: The payload of `partitions.json`.
        weights: Bootstrap pair weights by task.
        confirmatory: Case summaries at the largest size, by regime.
        margin_runs: Scores of the `_g1` readers that the gate adds.
        margin_cases: Their `regime2` case summaries at the largest size.
    """
    case_columns = (
        "regime",
        "size_rank",
        "model",
        "task",
        "reader",
        "worst",
        "worst_low",
        "worst_high",
        "clean",
        "decoy_loss",
        "inversions",
        "clean_true_positive_rate",
        "clean_false_positive_rate",
        "everest_mean_false_positive_rate",
    )
    table_columns = (
        "regime",
        "size_rank",
        "model",
        "task",
        "reader",
        "condition",
        "auroc",
        "auroc_low",
        "auroc_high",
    )
    case_rows: list[list[Any]] = []
    table_rows: list[list[Any]] = []
    n_sizes = len(runs[0].sizes[TASKS[0]])
    for rank in range(n_sizes):
        for regime in REGIMES:
            summaries = (
                [
                    *confirmatory[regime],
                    *(margin_cases if regime == "regime2" else ()),
                ]
                if rank == n_sizes - 1
                else _build_case_summaries(
                    runs, partitions, weights, regime, rank
                )
            )
            for case in summaries:
                for reader in case.readers:
                    w_est = case.worst_estimate(reader)
                    cl_est = case.auroc_estimate(reader, srs.CLEAN)
                    d_est = case.decoy_loss_estimate(reader)
                    cal = case.calibration
                    tp_rate = (
                        cal.clean_true_positive_rate[reader].estimate
                        if cal and reader in cal.clean_true_positive_rate
                        else None
                    )
                    fp_rate = (
                        cal.clean_false_positive_rate[reader].estimate
                        if cal and reader in cal.clean_false_positive_rate
                        else None
                    )
                    ev_rate = (
                        cal.everest_mean_false_positive_rate[reader].estimate
                        if cal
                        and reader in cal.everest_mean_false_positive_rate
                        else None
                    )
                    case_rows.append(
                        [
                            regime,
                            rank,
                            case.checkpoint,
                            case.task,
                            reader,
                            w_est.estimate,
                            w_est.interval[0],
                            w_est.interval[1],
                            cl_est.estimate,
                            d_est.estimate,
                            case.inversions[reader],
                            tp_rate,
                            fp_rate,
                            ev_rate,
                        ]
                    )
                    for cond in case.conditions:
                        a_est = case.auroc_estimate(reader, cond)
                        table_rows.append(
                            [
                                regime,
                                rank,
                                case.checkpoint,
                                case.task,
                                reader,
                                cond,
                                a_est.estimate,
                                a_est.interval[0],
                                a_est.interval[1],
                            ]
                        )

    run_dir.write_json(
        "cases", {"columns": list(case_columns), "rows": case_rows}
    )
    run_dir.write_json(
        "table", {"columns": list(table_columns), "rows": table_rows}
    )
    draw_columns = (
        "regime",
        "size_rank",
        "model",
        "task",
        "reader",
        "draw",
        "clean",
        "worst",
        "decoy_loss",
    )
    draw_rows = _draw_rows(runs)
    if margin_runs:
        draw_rows += _draw_rows(margin_runs)
    run_dir.write_json(
        "draws", {"columns": list(draw_columns), "rows": draw_rows}
    )


def _gate_verdict(
    precondition: bool, h1: bool, h3: bool, h2_open: bool | None
) -> tuple[bool, srs.StudyOutcome | None]:
    """Applies the two stops of the augmented arm (section 9).

    The gate only stops where the units that are left cannot change the
    outcome of section 1.3.

    Args:
        precondition: Whether clean non-inferiority holds in every case.
        h1: Whether H1 passes.
        h3: Whether H3 passes.
        h2_open: Whether H2 can still pass, or None before the `_g1` units
            of both checkpoints exist.

    Returns:
        Whether the next augmented units run, and the outcome when they do
        not.
    """
    if precondition and h1 and h2_open is not False:
        return True, None
    return False, srs.study_outcome(precondition, h1, False, h3)


def _gate(run_dir: RunDir, config: Config) -> None:
    """Evaluates the clean arm of a stage before its augmented units run.

    Once both checkpoints hold all `_g1` units, it also evaluates the part of
    H2 that they decide (`h2_group1` of `decision.json`) and stops the other
    augmented units if H2 can no longer pass.
    """
    t_start = time.perf_counter()
    base = _open_unit_run(config.base_run, "base_run")
    post = _open_unit_run(config.post_run, "post_run")
    stage = _check_gate_inputs(base, post)
    commit = str(base[0].meta["git_sha"])
    i2.check_code(commit, run_dir.meta.get("git_sha"))
    sources = load_sources()
    partitions = _partition_record(prepare_partitions(sources), sources)
    runs = [
        _clean_unit_scores(run_d, device, partitions)
        for run_d, device in (base, post)
    ]
    weights = _task_weights(partitions, config.seed)
    tests = _clean_tests(runs, partitions, weights)
    margin_arrays = [
        _h2_margin_arrays(run_d, device) for run_d, device in (base, post)
    ]
    if any(arrays is None for arrays in margin_arrays):
        margin_arrays = [None for _ in runs]
    margin_runs = [
        _h2_margin_scores(run, arrays)
        for run, arrays in zip(runs, margin_arrays, strict=True)
        if arrays is not None
    ]
    margin_cases: list[srs.CaseSummary] = []
    h2_group1: dict[str, Any] | None = None
    if margin_runs:
        margin_cases = _build_case_summaries(
            margin_runs,
            partitions,
            weights,
            "regime2",
            len(runs[0].sizes[TASKS[0]]) - 1,
        )
        h2_group1 = _h2_margin_record(margin_cases)
    h2_open = None if h2_group1 is None else h2_group1["h2_can_still_pass"]
    proceed, outcome = _gate_verdict(
        tests.passed["precondition"],
        tests.passed["h1"],
        tests.passed["h3"],
        h2_open,
    )
    outcome_record = (
        None
        if outcome is None
        else {"code": outcome.code, "claim": outcome.claim}
    )
    _write_tables(
        run_dir,
        runs,
        partitions,
        weights,
        tests.cases,
        margin_runs,
        margin_cases,
    )
    run_dir.write_json(
        "anchors",
        {
            str(run_d.config["model"]): _gate_anchors(
                run_d, sources, config.seed, arrays
            )
            for (run_d, _), arrays in zip(
                (base, post), margin_arrays, strict=True
            )
        },
    )
    # Last, so that a gate that fails leaves no decision behind.
    run_dir.write_json(
        "decision",
        {
            "stage": stage,
            "precondition": tests.records["precondition"],
            "h1": tests.records["h1"],
            "h2": {"passed": False} if h2_open is False else None,
            "h2_group1": h2_group1,
            "h3": tests.records["h3"],
            "h4": tests.records["h4"],
            "proceed": proceed,
            "outcome": outcome_record,
        },
    )
    run_dir.write_json(
        "summary",
        {
            "stage": stage,
            "models": [run.model for run in runs],
            "base_run": str(base[0].path),
            "post_run": str(post[0].path),
            "commit": commit,
            "gate_commit": run_dir.meta.get("git_sha"),
            "cuda_device": base[1],
            "n_resamples": ANALYSIS_RESAMPLES,
            "precondition": tests.passed["precondition"],
            "h1": tests.passed["h1"],
            "h2": False if h2_open is False else None,
            "h2_can_still_pass": h2_open,
            "h3": tests.passed["h3"],
            "h4": tests.passed["h4"],
            "proceed": proceed,
            "outcome": outcome_record,
            "timings": {"total_s": time.perf_counter() - t_start},
        },
    )


def _analysis(run_dir: RunDir, config: Config) -> None:
    t_start = time.perf_counter()
    base = _open_fit_run(config.base_run, "base_run")
    post = _open_fit_run(config.post_run, "post_run")
    stage = _check_analysis_inputs(base, post)
    i2.check_code(str(base.meta["git_sha"]), run_dir.meta.get("git_sha"))
    partitions = cast(dict[str, Any], base.read_json("partitions"))
    weights = _task_weights(partitions, config.seed)
    runs = [_finished_scores(run_d) for run_d in (base, post)]
    tests = _clean_tests(runs, partitions, weights)
    h2 = srs.evaluate_h2(
        tests.cases["regime2"],
        candidate="dmlt_orth_aug",
        ref_aug="l2_lr_aug",
        multilayer_baselines=H2_MULTILAYER_BASELINES,
        comparators=H2_COMPARATORS,
    )
    passed = tests.passed
    outcome = srs.study_outcome(
        passed["precondition"], passed["h1"], h2.passed, passed["h3"]
    )
    decision_payload = {
        "stage": stage,
        "precondition": tests.records["precondition"],
        "h1": tests.records["h1"],
        "h2": {
            "passed": h2.passed,
            "ref_advantage": h2.ref_advantage,
            "ref_margin_passed": h2.ref_margin_passed,
            "strongest_multilayer": h2.strongest_multilayer,
            "multilayer_advantage": h2.multilayer_advantage,
            "multilayer_margin_passed": h2.multilayer_margin_passed,
            "contrasts": [_contrast_dict(c) for c in h2.contrasts],
        },
        "h3": tests.records["h3"],
        "h4": tests.records["h4"],
        "outcome": {"code": outcome.code, "claim": outcome.claim},
    }
    _write_tables(run_dir, runs, partitions, weights, tests.cases)
    # After the tables, so that a failed analysis leaves no decision behind.
    run_dir.write_json("decision", decision_payload)
    run_dir.write_json(
        "summary",
        {
            "stage": stage,
            "models": [base.config["model"], post.config["model"]],
            "base_run": str(base.path),
            "post_run": str(post.path),
            "commit": base.meta.get("git_sha"),
            "analysis_commit": run_dir.meta.get("git_sha"),
            "n_resamples": ANALYSIS_RESAMPLES,
            "precondition": passed["precondition"],
            "h1": passed["h1"],
            "h2": h2.passed,
            "h3": passed["h3"],
            "h4": passed["h4"],
            "outcome": {"code": outcome.code, "claim": outcome.claim},
            "timings": {"total_s": time.perf_counter() - t_start},
        },
    )


def run(config: Config, run_dir: RunDir) -> None:
    """Executes one I3 stage of `Config.stage`.

    Args:
        config: I3 configuration.
        run_dir: Output run directory.

    Raises:
        ValueError: If stage guards, GPU checks, or partition counts fail.
        PreregisteredStopError: If the binding post-decoy tokenization check
            fails.
    """
    cuda = _guard(config, run_dir)
    if config.stage in ("gate", "analysis"):
        run_dir.write_json(
            "run_log",
            {
                "stage": config.stage,
                "model": config.model,
                "base_run": config.base_run,
                "post_run": config.post_run,
            },
        )
        if config.stage == "gate":
            _gate(run_dir, config)
        else:
            _analysis(run_dir, config)
        return
    log = {
        "go": config.go,
        "stage": config.stage,
        "model": config.model,
        "cuda_device": cuda,
    }
    run_dir.write_json("run_log", log)
    try:
        if config.stage == "prepare":
            _prepare(run_dir, config)
        else:
            _fit_stage(run_dir, config, cuda)
    except PreregisteredStopError as stop:
        run_dir.write_json("run_log", {**log, "stopped": stop.record})
        raise


def plot(run_dir: RunDir, out_dir: Path) -> list[Path]:
    """I3 stages write structured score and decision files only.

    Args:
        run_dir: Run directory.
        out_dir: Figure output directory.

    Returns:
        Empty list.
    """
    del run_dir, out_dir
    return []
