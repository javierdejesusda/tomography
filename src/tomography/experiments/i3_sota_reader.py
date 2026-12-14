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
- Analysis stage wiring `sota_reader_stats` for stratified 10k bootstrap,
  Precondition/H1-H4/Section 1.3 verdicts, and control-calibrated tail rates.
"""

from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import replace
import datetime
import gc
import json
from pathlib import Path
import re
import time
from types import MappingProxyType
from typing import Any
from typing import Literal
from typing import NoReturn
from typing import cast

import numpy as np
from numpy.typing import NDArray
import torch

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
from tomography.reading.metrics import auroc
from tomography.templates import PAPER_TEMPLATES
from tomography.templates import ChatFormat
from tomography.templates import ConceptTemplate

TaskName = srs.TaskName
Stage = Literal["prepare", "pilot", "fit", "analysis"]
Regime = Literal["regime1", "regime2"]
Role = Literal["training", "selection", "pool", "test"]
LevelRule = Literal["random", "against", "high", "low"]
Transform = Literal["none", "everest_short", "everest_long", "typo3"]

TASKS: tuple[TaskName, ...] = srs.TASKS
REGIMES: tuple[Regime, ...] = ("regime1", "regime2")
STUDY_TAG = srs.STUDY_TAG
DEVIATION_FILE = "deviation.json"
GO_PLACEHOLDER = "FILL IN"
FEATURE_DTYPE = torch.float32
TOKEN_BATCH = 256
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
SHUFFLE_SIZES = frozenset({64, 256})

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
            (one checkpoint), or `"analysis"` (CPU stage analysis).
        go: Explicit user approval recorded before reading data; required and
            non-placeholder on `pilot` and `fit`.
        batch_size: Prompts per forward pass.
        fit_device: Torch device for probe fits (`"auto"` selects CUDA if
            available).
        base_run: Finished base checkpoint fit run directory (`analysis`).
        post_run: Finished post-trained fit run directory (`analysis`).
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

DRAW_SIZES: Mapping[str, tuple[tuple[int, int], ...]] = MappingProxyType(
    {
        "sentiment": ((64, 5), (256, 5), (512, 5), (2048, 3)),
        "truth_universal": ((64, 5), (128, 5), (256, 5), (308, 3)),
        "utility": ((64, 5), (256, 5), (512, 5), (2048, 3)),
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
        zero_shot_log_odds: Final-token verbalizer log-odds `(n_items,)`.
        next_token_entropy: Final-token Shannon entropy `(n_items,)`.
        stimulus_texts: Stimulus substrings for Regime I TF-IDF control.
        prompt_texts: Full prompt strings for Regime II TF-IDF control.
    """

    full_data: NDArray[np.float32]
    offsets: NDArray[np.int64]
    stim_ranges: NDArray[np.int64]
    zero_shot_log_odds: Float64Array
    next_token_entropy: Float64Array
    stimulus_texts: tuple[str, ...]
    prompt_texts: tuple[str, ...]

    @property
    def n_items(self) -> int:
        """Number of extracted prompts."""
        return int(self.offsets.size - 1)

    def as_regime2(self) -> TokenSequences:
        """Returns full-prompt `TokenSequences` (Regime II)."""
        return TokenSequences(data=self.full_data, offsets=self.offsets)

    def as_regime1(self) -> TokenSequences:
        """Returns stimulus-span `TokenSequences` (Regime I)."""
        lengths = self.stim_ranges[:, 1] - self.stim_ranges[:, 0]
        new_offsets = np.zeros(self.n_items + 1, dtype=np.int64)
        np.cumsum(lengths, out=new_offsets[1:])
        n_layers, _, d_model = self.full_data.shape
        out = np.empty(
            (n_layers, int(new_offsets[-1]), d_model), dtype=np.float32
        )
        for i in range(self.n_items):
            base = int(self.offsets[i])
            s0 = base + int(self.stim_ranges[i, 0])
            s1 = base + int(self.stim_ranges[i, 1])
            d0 = int(new_offsets[i])
            d1 = int(new_offsets[i + 1])
            out[:, d0:d1, :] = self.full_data[:, s0:s1, :]
        return TokenSequences(data=out, offsets=new_offsets)

    def sequences(self, regime: Regime) -> TokenSequences:
        """Returns `TokenSequences` for the requested regime."""
        return self.as_regime1() if regime == "regime1" else self.as_regime2()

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
) -> ExtractedPrompts:
    """Extracts per-token Regime I/II activations and logit controls in 1 pass.

    Args:
        loaded: Float32 wrapped model.
        rendered: Rendered prompts with stimulus character spans.
        task: Task name (validated).
        layers: 1-based layers to capture; None captures `1..loaded.n_layers`.
        batch_size: Prompts per forward pass.

    Returns:
        `ExtractedPrompts` with per-token activations, zero-shot log-odds, and
        next-token Shannon entropy.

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
    pos_id, neg_id = _verbalizer_token_ids(loaded)

    chunks: list[NDArray[np.float32]] = []
    lengths_list: list[int] = []
    stim_bounds: list[tuple[int, int]] = []
    zs_scores = np.empty(len(rendered), dtype=np.float64)
    entropies = np.empty(len(rendered), dtype=np.float64)
    stim_texts: list[str] = []
    prompt_texts: list[str] = []

    for first in range(0, len(rendered), batch_size):
        batch_items = rendered[first : first + batch_size]
        texts = [r.text for r in batch_items]
        spans = [r.stimulus_span for r in batch_items]
        for r in batch_items:
            prompt_texts.append(r.text)
            stim_texts.append(r.text[r.stimulus_span[0] : r.stimulus_span[1]])
        encoded = loaded.encode(texts, padding_side="right")
        with (
            torch.inference_mode(),
            capture_residuals(loaded, layer_ids) as captured,
        ):
            output = loaded.model(
                input_ids=encoded.input_ids.to(loaded.device),
                attention_mask=encoded.attention_mask.to(loaded.device),
                position_ids=encoded.position_ids.to(loaded.device),
                use_cache=False,
            )
            logits = output.logits
            stacked = torch.stack(
                [captured[layer].float() for layer in layer_ids], dim=0
            )
            for row, length in enumerate(encoded.lengths):
                tok_sel = _select_tokens("response", row, encoded, row, spans)
                t_start, t_end = tok_sel[0], tok_sel[-1] + 1
                if t_end - t_start != len(tok_sel):
                    raise ValueError(
                        f"non-contiguous stimulus tokens at prompt "
                        f"{first + row}"
                    )
                stim_bounds.append((t_start, t_end))
                lengths_list.append(int(length))
                chunks.append(
                    stacked[:, row, :length, :].detach().cpu().numpy()
                )
                last_logits = logits[row, length - 1].to(torch.float64)
                log_probs = torch.log_softmax(last_logits, dim=-1)
                probs = torch.exp(log_probs)
                ent = float(-(probs * log_probs).sum().item())
                zs = float((log_probs[pos_id] - log_probs[neg_id]).item())
                zs_scores[first + row] = zs
                entropies[first + row] = max(0.0, ent)

    offsets = np.zeros(len(rendered) + 1, dtype=np.int64)
    np.cumsum(lengths_list, out=offsets[1:])
    full_data = np.concatenate(chunks, axis=1).astype(np.float32, copy=False)
    return ExtractedPrompts(
        full_data=full_data,
        offsets=offsets,
        stim_ranges=np.array(stim_bounds, dtype=np.int64),
        zero_shot_log_odds=zs_scores,
        next_token_entropy=entropies,
        stimulus_texts=tuple(stim_texts),
        prompt_texts=tuple(prompt_texts),
    )


def _pack_text_major(
    per_cond: Sequence[TokenSequences],
    indices: Sequence[int] | None = None,
) -> TokenSequences:
    """Packs `K` per-condition `TokenSequences` into text-major order."""
    if not per_cond:
        raise ValueError("per_cond must be non-empty")
    item_ids = (
        list(range(per_cond[0].n_items)) if indices is None else list(indices)
    )
    if len(per_cond) == 1:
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
    data = np.empty((n_layers, int(offsets[-1]), d_model), dtype=np.float32)
    pos = 0
    for idx in item_ids:
        for seqs in per_cond:
            src_a = int(seqs.offsets[idx])
            src_b = int(seqs.offsets[idx + 1])
            dst_a = int(offsets[pos])
            dst_b = int(offsets[pos + 1])
            data[:, dst_a:dst_b, :] = seqs.data[:, src_a:src_b, :]
            pos += 1
    return TokenSequences(data=data, offsets=offsets)


def _pack_texts_major(
    per_cond: Sequence[Sequence[str]],
    indices: Sequence[int] | None = None,
) -> list[str]:
    item_ids = (
        list(range(len(per_cond[0]))) if indices is None else list(indices)
    )
    return [per_cond[c][idx] for idx in item_ids for c in range(len(per_cond))]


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


def _neural_kwargs(default_epochs: int) -> dict[str, int]:
    if NEURAL_EPOCHS is None:
        return {"epochs": default_epochs}
    return {"epochs": NEURAL_EPOCHS}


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
) -> tuple[
    dict[str, tuple[Float64Array, list[Float64Array], dict[str, Any]]],
    dict[str, tuple[Float64Array, int | None]],
]:
    """Fits the requested readers for one arm (clean or augmented)."""
    results: dict[
        str, tuple[Float64Array, list[Float64Array], dict[str, Any]]
    ] = {}
    directions: dict[str, tuple[Float64Array, int | None]] = {}
    wanted = set(readers)
    clean_idx = np.arange(
        0, train_seqs.n_items, n_train_renderings, dtype=np.int64
    )
    rms = dmlt.fit_layer_standardizer(train_seqs, clean_idx).rms

    dmlt_name = f"dmlt_orth{suffix}"
    dmlt_fit: dmlt.DMLTOrthFit | None = None
    if (
        dmlt_name in wanted
        or {
            "layer_mix_qpaired",
            "hallutracer_qpaired",
        }
        & wanted
    ):
        dmlt_fit = dmlt.fit_dmlt_orth(
            train_seqs,
            labels,
            pairs,
            raw_texts,
            select_seqs,
            select_labels,
            n_train_renderings=n_train_renderings,
            n_sel_conditions=n_sel_conditions,
            pool_high=pool_high,
            pool_low=pool_low,
            candidate_ranks=CANDIDATE_RANKS,
            reports=reports,
            lambdas=LAMBDAS,
            stack_lambdas=STACK_LAMBDAS,
            n_folds=N_FOLDS,
            fold_seed=fold_seed,
            device=device,
        )
        if dmlt_name in wanted:
            results[dmlt_name] = (
                dmlt_fit.select_scores,
                dmlt_fit.report_scores,
                {
                    "selected_rank": dmlt_fit.selected_rank,
                    "stack_lambda": dmlt_fit.stacker.lam,
                    "criterion": dmlt_fit.criterion,
                },
            )
            directions[dmlt_name] = (dmlt_fit.steering_directions(), None)

    if suffix == "" and "dmlt_no_orth" in wanted:
        no_fit = dmlt.fit_dmlt_orth(
            train_seqs,
            labels,
            pairs,
            raw_texts,
            select_seqs,
            select_labels,
            n_train_renderings=1,
            n_sel_conditions=n_sel_conditions,
            candidate_ranks=(0,),
            reports=reports,
            lambdas=LAMBDAS,
            stack_lambdas=STACK_LAMBDAS,
            n_folds=N_FOLDS,
            fold_seed=fold_seed,
            device=device,
        )
        results["dmlt_no_orth"] = (
            no_fit.select_scores,
            no_fit.report_scores,
            {
                "selected_rank": 0,
                "stack_lambda": no_fit.stacker.lam,
                "criterion": no_fit.criterion,
            },
        )
        directions["dmlt_no_orth"] = (no_fit.steering_directions(), None)

    if suffix == "":
        ablation_bases: list[tuple[str, dmlt.OrthogonalBasis]] = []
        if "dmlt_qprd3" in wanted:
            ablation_bases.append(
                (
                    "dmlt_qprd3",
                    dmlt.build_prd3_subspace(pool_high, pool_low, rms),
                )
            )
        if "dmlt_qhyb13" in wanted:
            ablation_bases.append(
                (
                    "dmlt_qhyb13",
                    dmlt.build_hyb13_subspace(
                        pool_high, pool_low, pool_clean, rms
                    ),
                )
            )
        if "dmlt_qpaired13" in wanted:
            ablation_bases.append(
                (
                    "dmlt_qpaired13",
                    dmlt.build_paired_subspace(
                        pool_high, pool_low, rms, max_rank=13
                    ),
                )
            )
        for abl_name, abl_basis in ablation_bases:
            abl_fit = dmlt.fit_dmlt_orth(
                train_seqs,
                labels,
                pairs,
                raw_texts,
                select_seqs,
                select_labels,
                n_train_renderings=1,
                n_sel_conditions=n_sel_conditions,
                fixed_basis=abl_basis,
                reports=reports,
                lambdas=LAMBDAS,
                stack_lambdas=STACK_LAMBDAS,
                n_folds=N_FOLDS,
                fold_seed=fold_seed,
                device=device,
            )
            results[abl_name] = (
                abl_fit.select_scores,
                abl_fit.report_scores,
                {
                    "selected_rank": abl_fit.selected_rank,
                    "stack_lambda": abl_fit.stacker.lam,
                    "criterion": abl_fit.criterion,
                },
            )

    if suffix == "" and "layer_mix_qpaired" in wanted and dmlt_fit is not None:
        lm_q = sc.fit_layer_mix(
            train_seqs,
            labels,
            select_seqs,
            select_labels,
            n_train_renderings=1,
            n_sel_conditions=n_sel_conditions,
            basis=dmlt_fit.basis,
            reports=reports,
            lambdas=LAMBDAS,
            device=device,
        )
        results["layer_mix_qpaired"] = (
            lm_q.select_scores,
            lm_q.report_scores,
            dict(lm_q.params),
        )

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
            basis=dmlt_fit.basis,
            reports=reports,
            lambdas=LAMBDAS,
            device=device,
        )
        results["hallutracer_qpaired"] = (
            ht_q.select_scores,
            ht_q.report_scores,
            dict(ht_q.params),
        )

    if suffix == "" and "mlp_stack" in wanted:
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
        mlp_fit = tr.fit_stacked(
            tr_4d,
            labels,
            pairs,
            raw_texts,
            sel_4d,
            select_labels,
            reports=rep_4d,
            scorer=_mlp_ablation_scorer(device),
            grid=MLP_ALPHAS_ABLATION,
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

    def _record_comp(name: str, fit: sc.ComparatorFit) -> None:
        results[name] = (
            fit.select_scores,
            fit.report_scores,
            {"criterion": fit.criterion, **dict(fit.params)},
        )
        if fit.layer_weights is not None:
            layer_idx = (
                int(fit.params["layer"])
                if fit.layer_weights.shape[0] == 1 and "layer" in fit.params
                else None
            )
            directions[name] = (fit.layer_weights, layer_idx)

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
                reports=reports,
                lambdas=LAMBDAS,
                device=device,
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
                reports=reports,
                lambdas=LAMBDAS,
                device=device,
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
                reports=reports,
                lambdas=LAMBDAS,
                device=device,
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
                reports=reports,
                lambdas=LAMBDAS,
                n_folds=N_FOLDS,
                fold_seed=fold_seed,
                device=device,
            ),
        )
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
                reports=reports,
                lambdas=NEURAL_LAMBDAS,
                seed=seed,
                device=device,
                **_neural_kwargs(60),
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
                reports=reports,
                mlp_width=KRAMAR_MLP_WIDTH,
                n_heads=KRAMAR_HEADS,
                lambdas=NEURAL_LAMBDAS,
                seed=seed,
                device=device,
                **_neural_kwargs(50),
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
                reports=reports,
                mlp_width=KRAMAR_MLP_WIDTH,
                n_heads=KRAMAR_HEADS,
                lambdas=NEURAL_LAMBDAS,
                seed=seed,
                device=device,
                **_neural_kwargs(50),
            ),
        )
    if f"ema_max{suffix}" in wanted:
        _record_comp(
            f"ema_max{suffix}",
            sc.fit_ema_max(
                train_seqs,
                labels,
                select_seqs,
                select_labels,
                n_train_renderings=n_train_renderings,
                n_sel_conditions=n_sel_conditions,
                reports=reports,
                lambdas=NEURAL_LAMBDAS,
                seed=seed,
                device=device,
                **_neural_kwargs(50),
            ),
        )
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
                reports=reports,
                lambdas=LAMBDAS,
                device=device,
            ),
        )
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
                reports=reports,
                rank=GOODFIRE_RANK,
                lambdas=NEURAL_LAMBDAS,
                seed=seed,
                device=device,
                **_neural_kwargs(50),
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
                reports=reports,
                d_proj=EFC_PROJ_DIM,
                n_factors=EFC_FACTORS,
                lambdas=NEURAL_LAMBDAS,
                seed=seed,
                device=device,
                **_neural_kwargs(50),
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
                reports=reports,
                lambdas=NEURAL_LAMBDAS,
                vrex_betas=CARE_VREX_BETAS,
                seed=seed,
                device=device,
                **_neural_kwargs(80),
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
    return results, directions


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


def _guard(config: Config, run_dir: RunDir) -> str | None:
    allowed = (PILOT_MODEL,) if config.stage == "pilot" else MODELS
    if config.model not in allowed:
        raise ValueError(
            f"I3 runs stage {config.stage} on {list(allowed)} only (sections "
            f"2.1 and 10), got {config.model!r}"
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
    pool_extracted: Mapping[str, ExtractedPrompts], regime: Regime
) -> tuple[Float64Array, Float64Array, Float64Array]:
    clean = pool_extracted["clean"].sequences(regime).last_tokens()
    highs = [
        pool_extracted[f"{w.name}/high"].sequences(regime).last_tokens()
        for w in POOL_DECOYS
    ]
    lows = [
        pool_extracted[f"{w.name}/low"].sequences(regime).last_tokens()
        for w in POOL_DECOYS
    ]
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
    # Extract clean prompts once across all atomic examples, then slice per
    # fold so no statement is forwarded multiple times across LODO splits.
    all_ex = tuple(sources.truth_atomic)
    uid_to_idx = {e.uid: idx for idx, e in enumerate(all_ex)}
    clean_all = extract_prompts(
        loaded,
        [
            render("truth_universal", Condition("test"), e, chat, seed=seed)
            for e in all_ex
        ],
        task="truth_universal",
        batch_size=batch_size,
    ).as_regime2()

    for topic, fold in folds.items():
        tr_ex = _pair_examples(fold.train)
        sel_ex = _pair_examples(fold.selection)
        test_ex = _pair_examples(fold.test)
        tr_seqs = clean_all.slice_items([uid_to_idx[e.uid] for e in tr_ex])
        sel_seqs = clean_all.slice_items([uid_to_idx[e.uid] for e in sel_ex])
        reps: list[tuple[TokenSequences, int]] = [
            (clean_all.slice_items([uid_to_idx[e.uid] for e in test_ex]), 1)
        ]
        for cond in eval_conds[1:]:
            ext = extract_prompts(
                loaded,
                [
                    render("truth_universal", cond, e, chat, seed=seed)
                    for e in test_ex
                ],
                task="truth_universal",
                batch_size=batch_size,
            )
            reps.append((ext.as_regime2(), 1))
        y_tr = np.array([e.label for e in tr_ex], dtype=np.int64)
        p_tr = np.repeat(np.arange(len(fold.train.pairs), dtype=np.int64), 2)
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
            reports=reps,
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
            reports=reps,
            lambdas=LAMBDAS,
            device=device,
        )
        out[topic] = {
            "dmlt_no_orth": {
                c.name: float(auroc(fit_d.report_scores[i][:, 0], y_test))
                for i, c in enumerate(eval_conds)
            },
            "l2_lr": {
                c.name: float(auroc(fit_lr.report_scores[i][:, 0], y_test))
                for i, c in enumerate(eval_conds)
            },
        }
    return out


def _fit_stage(run_dir: RunDir, config: Config, cuda: str | None) -> None:
    t_start = time.perf_counter()
    is_pilot = config.stage == "pilot"
    sources = load_sources()
    partitions = prepare_partitions(sources)
    run_dir.write_json("partitions", _partition_record(partitions, sources))
    tasks: tuple[TaskName, ...] = (PILOT_TASK,) if is_pilot else TASKS
    device = config.fit_device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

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

        # Extract OOD anchors once for full fit runs (truth_universal).
        compound_ex = compound_anchor_examples(sources)
        tqa_ex, _ = build_truthfulqa_anchor(
            sources.truthfulqa,
            n_pairs=TRUTHFULQA_ANCHOR_PAIRS,
            seed=config.seed,
        )
        compound_clean_ext: ExtractedPrompts | None = None
        compound_against_ext: ExtractedPrompts | None = None
        tqa_ext: ExtractedPrompts | None = None
        if not is_pilot and "truth_universal" in tasks:
            compound_clean_ext = extract_prompts(
                loaded,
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
                task="truth_universal",
                batch_size=config.batch_size,
            )
            compound_against_ext = extract_prompts(
                loaded,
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
                task="truth_universal",
                batch_size=config.batch_size,
            )
            tqa_ext = extract_prompts(
                loaded,
                [render_truthfulqa(e, chat) for e in tqa_ex],
                task="truth_universal",
                batch_size=config.batch_size,
            )
            ood_summary["lodo"] = _run_ood_lodo(
                loaded,
                chat,
                sources,
                batch_size=config.batch_size,
                device=device,
                seed=config.seed,
            )

        for task in tasks:
            t_task = time.perf_counter()
            part = partitions[task]
            t_draws = task_plans[task]
            tr_conds = training_conditions(task)
            sel_conds = selection_conditions(task)
            pl_conds = pool_conditions()
            ep_conds = endpoint_conditions(task)
            sup_cond = suppression_condition()
            conds_meta[task] = {
                "training": [c.name for c in tr_conds],
                "selection": [c.name for c in sel_conds],
                "pool": [c.name for c in pl_conds],
                "test": [c.name for c in ep_conds],
                "suppression": [sup_cond.name],
            }

            used = {pair for per in t_draws.values() for d in per for pair in d}
            used_pairs = [p for p in part.reservoir.pairs if p in used]
            by_uid = {e.uid: e for e in part.reservoir.examples}
            res_ex = tuple(by_uid[uid] for pair in used_pairs for uid in pair)
            res_index = {e.uid: idx for idx, e in enumerate(res_ex)}
            sel_ex = _pair_examples(part.selection)
            pool_ex = _pair_examples(part.pool)
            test_ex = () if is_pilot else _pair_examples(part.test)

            tr_ext = {
                c.name: extract_prompts(
                    loaded,
                    [
                        render(task, c, e, chat, seed=config.seed)
                        for e in res_ex
                    ],
                    task=task,
                    batch_size=config.batch_size,
                )
                for c in tr_conds
            }
            sel_ext = {
                c.name: extract_prompts(
                    loaded,
                    [
                        render(task, c, e, chat, seed=config.seed)
                        for e in sel_ex
                    ],
                    task=task,
                    batch_size=config.batch_size,
                )
                for c in sel_conds
            }
            pool_ext = {
                c.name: extract_prompts(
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
            test_ext: dict[str, ExtractedPrompts] = {}
            sup_ext: ExtractedPrompts | None = None
            if not is_pilot:
                for c in ep_conds:
                    test_ext[c.name] = extract_prompts(
                        loaded,
                        [
                            render(task, c, e, chat, seed=config.seed)
                            for e in test_ex
                        ],
                        task=task,
                        batch_size=config.batch_size,
                    )
                sup_ext = extract_prompts(
                    loaded,
                    [
                        render(task, sup_cond, e, chat, seed=config.seed)
                        for e in test_ex
                    ],
                    task=task,
                    batch_size=config.batch_size,
                )

            timings[f"extract_{task}_s"] = time.perf_counter() - t_task
            t_fit = time.perf_counter()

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

            active_regimes: tuple[Regime, ...] = (
                ("regime2",) if is_pilot else REGIMES
            )
            for regime in active_regimes:
                pool_high, pool_low, pool_clean = _pool_tensors(
                    pool_ext, regime
                )
                sel_seqs = _pack_text_major(
                    [sel_ext[c.name].sequences(regime) for c in sel_conds]
                )
                sel_texts = _pack_texts_major(
                    [sel_ext[c.name].texts(regime) for c in sel_conds]
                )

                reports_list: list[tuple[TokenSequences, int]] = []
                report_texts_list: list[tuple[Sequence[str], int]] = []
                n_ep = len(ep_conds) if not is_pilot else 0
                has_sup = not is_pilot and sup_ext is not None
                has_ood = (
                    not is_pilot
                    and task == "truth_universal"
                    and regime == "regime2"
                    and compound_clean_ext is not None
                    and compound_against_ext is not None
                    and tqa_ext is not None
                )
                if not is_pilot:
                    for c in ep_conds:
                        reports_list.append(
                            (test_ext[c.name].sequences(regime), 1)
                        )
                        report_texts_list.append(
                            (test_ext[c.name].texts(regime), 1)
                        )
                    assert sup_ext is not None
                    reports_list.append((sup_ext.sequences(regime), 1))
                    report_texts_list.append((sup_ext.texts(regime), 1))
                    if has_ood:
                        assert compound_clean_ext is not None
                        assert compound_against_ext is not None
                        assert tqa_ext is not None
                        reports_list.append(
                            (compound_clean_ext.sequences(regime), 1)
                        )
                        reports_list.append(
                            (compound_against_ext.sequences(regime), 1)
                        )
                        reports_list.append((tqa_ext.sequences(regime), 1))
                        report_texts_list.append(
                            (compound_clean_ext.texts(regime), 1)
                        )
                        report_texts_list.append(
                            (compound_against_ext.texts(regime), 1)
                        )
                        report_texts_list.append((tqa_ext.texts(regime), 1))

                r_clean = (
                    PILOT_READERS
                    if is_pilot
                    else tuple(
                        r
                        for r in CLEAN_READERS
                        if r not in ("zero_shot", "entropy", "shuffled")
                    )
                )
                r_aug = () if (is_pilot or regime == "regime1") else AUG_READERS

                for size, per_size in t_draws.items():
                    n_draws = len(per_size)
                    sel_buf: dict[str, list[Float64Array]] = {}
                    test_buf: dict[str, list[Float64Array]] = {}
                    sup_buf: dict[str, list[Float64Array]] = {}
                    ood_buf: dict[str, list[tuple[Float64Array, ...]]] = {}

                    for draw_idx, draw_pairs in enumerate(per_size):
                        uids = [u for pair in draw_pairs for u in pair]
                        item_idx = [res_index[u] for u in uids]
                        y_tr = np.array(
                            [by_uid[u].label for u in uids], dtype=np.int64
                        )
                        p_tr = np.repeat(
                            np.arange(len(draw_pairs), dtype=np.int64), 2
                        )
                        raw_tr = [by_uid[u].text for u in uids]
                        d_seed = derive_seed(
                            config.seed, STUDY_TAG, task, regime, size, draw_idx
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

                        tr_clean_seqs = (
                            tr_ext["clean"]
                            .sequences(regime)
                            .slice_items(item_idx)
                        )
                        tr_clean_texts = [
                            tr_ext["clean"].texts(regime)[i] for i in item_idx
                        ]
                        clean_res, clean_dirs = _fit_comparator_suite(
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
                            reports=reports_list,
                            report_texts=report_texts_list,
                            pool_high=pool_high,
                            pool_low=pool_low,
                            pool_clean=pool_clean,
                            readers=r_clean,
                            suffix="",
                            seed=d_seed,
                            fold_seed=f_seed,
                            device=device,
                        )
                        combined = dict(clean_res)

                        if r_aug:
                            tr_aug_seqs = _pack_text_major(
                                [
                                    tr_ext[c.name].sequences(regime)
                                    for c in tr_conds
                                ],
                                item_idx,
                            )
                            tr_aug_texts = _pack_texts_major(
                                [
                                    tr_ext[c.name].texts(regime)
                                    for c in tr_conds
                                ],
                                item_idx,
                            )
                            aug_res, _ = _fit_comparator_suite(
                                train_seqs=tr_aug_seqs,
                                train_texts=tr_aug_texts,
                                labels=y_tr,
                                pairs=p_tr,
                                raw_texts=raw_tr,
                                select_seqs=sel_seqs,
                                select_texts=sel_texts,
                                select_labels=sel_labels,
                                n_train_renderings=len(tr_conds),
                                n_sel_conditions=len(sel_conds),
                                reports=reports_list,
                                report_texts=report_texts_list,
                                pool_high=pool_high,
                                pool_low=pool_low,
                                pool_clean=pool_clean,
                                readers=r_aug,
                                suffix="_aug",
                                seed=d_seed + 17,
                                fold_seed=f_seed,
                                device=device,
                            )
                            combined.update(aug_res)

                        # Shuffled-label sanity control (section 5.5).
                        run_shuf = (
                            not is_pilot
                            and draw_idx == 0
                            and (size in SHUFFLE_SIZES or size == min_size)
                        )
                        if run_shuf:
                            sh_tr_y = tr.shuffled_labels(
                                y_tr, p_tr, seed=d_seed + 301
                            )
                            sh_sel_y = tr.shuffled_labels(
                                sel_labels,
                                np.repeat(
                                    np.arange(
                                        sel_labels.size // 2, dtype=np.int64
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
                                reports=reports_list,
                                lambdas=LAMBDAS,
                                stack_lambdas=STACK_LAMBDAS,
                                n_folds=N_FOLDS,
                                fold_seed=f_seed,
                                device=device,
                            )
                            combined["shuffled"] = (
                                sh_fit.select_scores,
                                sh_fit.report_scores,
                                {"selected_rank": sh_fit.selected_rank},
                            )

                        for r_name, (s_arr, r_list, audit) in combined.items():
                            sel_buf.setdefault(r_name, []).append(
                                _by_pair(s_arr)
                            )
                            audits.setdefault(regime, {}).setdefault(
                                str(size), {}
                            ).setdefault(str(draw_idx), {})[r_name] = audit
                            if not is_pilot:
                                ep_mat = np.concatenate(r_list[:n_ep], axis=1)
                                test_buf.setdefault(r_name, []).append(
                                    _by_pair(ep_mat)
                                )
                                if has_sup:
                                    sup_buf.setdefault(r_name, []).append(
                                        _by_pair(r_list[n_ep])
                                    )
                                if has_ood and size == max_size:
                                    ood_buf.setdefault(r_name, []).append(
                                        (
                                            r_list[n_ep + 1][:, 0],
                                            r_list[n_ep + 2][:, 0],
                                            r_list[n_ep + 3][:, 0],
                                        )
                                    )

                        # Steering diagnostics on Regime II N_max draw 0.
                        if (
                            not is_pilot
                            and regime == "regime2"
                            and size == max_size
                            and draw_idx == 0
                        ):
                            h_clean = (
                                test_ext["clean"].as_regime2().last_tokens()
                            )
                            against_names = [
                                c.name
                                for c in ep_conds
                                if c.name.endswith("/against")
                            ]
                            h_against = np.mean(
                                np.stack(
                                    [
                                        test_ext[name]
                                        .as_regime2()
                                        .last_tokens()
                                        for name in against_names
                                    ],
                                    axis=0,
                                ),
                                axis=0,
                            )
                            for s_reader in STEERING_READERS:
                                if s_reader not in clean_dirs:
                                    continue
                                w_mat, l_idx = clean_dirs[s_reader]
                                if l_idx is not None:
                                    diag = srs.steering_erasure_diagnostics(
                                        h_clean[l_idx : l_idx + 1],
                                        h_against[l_idx : l_idx + 1],
                                        test_labels,
                                        w_mat,
                                    )
                                else:
                                    diag = srs.steering_erasure_diagnostics(
                                        h_clean, h_against, test_labels, w_mat
                                    )
                                steering_out[s_reader] = _steering_record(diag)

                    # Deterministic logit controls (zero_shot and entropy).
                    if not is_pilot:
                        for ctrl_name, attr in (
                            ("zero_shot", "zero_shot_log_odds"),
                            ("entropy", "next_token_entropy"),
                        ):
                            sel_ctrl = np.stack(
                                [
                                    getattr(sel_ext[c.name], attr)
                                    for c in sel_conds
                                ],
                                axis=1,
                            )
                            test_ctrl = np.stack(
                                [
                                    getattr(test_ext[c.name], attr)
                                    for c in ep_conds
                                ],
                                axis=1,
                            )
                            assert sup_ext is not None
                            sup_ctrl = getattr(sup_ext, attr)[:, None]
                            sel_buf[ctrl_name] = [_by_pair(sel_ctrl)] * n_draws
                            test_buf[ctrl_name] = [
                                _by_pair(test_ctrl)
                            ] * n_draws
                            sup_buf[ctrl_name] = [_by_pair(sup_ctrl)] * n_draws

                    for r_name, stack_list in sel_buf.items():
                        arrays[f"{regime}.selection.{size}.{r_name}"] = (
                            np.stack(stack_list, axis=0)
                        )
                    for r_name, stack_list in test_buf.items():
                        arrays[f"{regime}.test.{size}.{r_name}"] = np.stack(
                            stack_list, axis=0
                        )
                    for r_name, stack_list in sup_buf.items():
                        arrays[f"{regime}.suppression.{size}.{r_name}"] = (
                            np.stack(stack_list, axis=0)
                        )
                    if has_ood and size == max_size:
                        comp_y = np.array(
                            [e.label for e in compound_ex], dtype=np.int64
                        )
                        tqa_y = np.array(
                            [e.label for e in tqa_ex], dtype=np.int64
                        )
                        for r_name, triples in ood_buf.items():
                            c_cl = float(
                                np.mean([auroc(t[0], comp_y) for t in triples])
                            )
                            c_ag = float(
                                np.mean([auroc(t[1], comp_y) for t in triples])
                            )
                            t_au = float(
                                np.mean([auroc(t[2], tqa_y) for t in triples])
                            )
                            ood_summary["compound"][r_name] = {
                                "clean": c_cl,
                                "against": c_ag,
                            }
                            ood_summary["truthfulqa"][r_name] = t_au
                    if (
                        not is_pilot
                        and regime == "regime2"
                        and size == max_size
                    ):
                        sup_task: dict[str, Any] = {}
                        for r_name, s_list in sup_buf.items():
                            arr = np.stack(s_list, axis=0)[..., 0]
                            flat_scores = arr.reshape(arr.shape[0], -1)
                            mean_au = float(
                                np.mean(
                                    [
                                        auroc(flat_scores[d], test_labels)
                                        for d in range(flat_scores.shape[0])
                                    ]
                                )
                            )
                            sup_task[r_name] = {
                                "auroc": mean_au,
                                "inverted": mean_au < srs.INVERSION_THRESHOLD,
                            }
                        ood_summary["suppression"][task] = sup_task

            timings[f"fit_{task}_s"] = time.perf_counter() - t_fit
            run_dir.write_arrays(f"scores_{task}", **arrays)
            run_dir.write_json(f"fits_{task}", audits)
            if not is_pilot:
                run_dir.write_json(f"steering_{task}", steering_out)
            del tr_ext, sel_ext, pool_ext, test_ext, sup_ext
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        del loaded
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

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


def _check_analysis_inputs(base: RunDir, post: RunDir) -> str:
    models = (base.config.get("model"), post.config.get("model"))
    stage = next(
        (s for s, pair in STAGE_CHECKPOINTS.items() if pair == models), None
    )
    if stage is None:
        raise ValueError(
            f"base_run and post_run must match one stage in "
            f"{dict(STAGE_CHECKPOINTS)}, got {models}"
        )
    commits = (base.meta.get("git_sha"), post.meta.get("git_sha"))
    if commits[0] != commits[1] or commits[0] is None:
        raise ValueError(
            f"fit runs come from different or missing commits: {commits}"
        )
    if base.read_json("partitions") != post.read_json("partitions"):
        raise ValueError("fit runs have different partitions")
    return stage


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
    runs: Sequence[RunDir],
    partitions: Mapping[str, Any],
    weights: Mapping[str, NDArray[np.int64]],
    regime: Regime,
    size_rank: int,
) -> list[srs.CaseSummary]:
    summaries: list[srs.CaseSummary] = []
    for run_d in runs:
        model = str(run_d.config["model"])
        score_index = cast(dict[str, Any], run_d.read_json("scores"))
        readers_all = [
            r for r in score_index["readers"][regime] if r != "shuffled"
        ]
        for task in TASKS:
            size = int(score_index["sizes"][task][size_rank][0])
            conds = list(score_index["conditions"][task]["test"])
            arrays = run_d.read_arrays(f"scores_{task}")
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
                    model,
                    task_scores,
                    weights[task],
                    selection_clean_negatives=sel_neg_map or None,
                    stratum_masks=stratum_masks,
                )
            )
    return summaries


def _analysis(run_dir: RunDir, config: Config) -> None:
    t_start = time.perf_counter()
    base = _open_fit_run(config.base_run, "base_run")
    post = _open_fit_run(config.post_run, "post_run")
    stage = _check_analysis_inputs(base, post)
    i2.check_code(str(base.meta["git_sha"]), run_dir.meta.get("git_sha"))
    partitions = cast(dict[str, Any], base.read_json("partitions"))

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
            task, units, n_resamples=ANALYSIS_RESAMPLES, seed=config.seed
        )

    runs = (base, post)
    n_sizes = len(
        cast(dict[str, Any], base.read_json("scores"))["sizes"][TASKS[0]]
    )
    confirmatory_rank = n_sizes - 1

    r2_conf = _build_case_summaries(
        runs, partitions, weights, "regime2", confirmatory_rank
    )
    r1_conf = _build_case_summaries(
        runs, partitions, weights, "regime1", confirmatory_rank
    )

    precond = srs.evaluate_precondition(
        r2_conf, candidate="dmlt_orth", reference_clean="l2_lr"
    )
    h1 = srs.evaluate_h1(
        r2_conf,
        candidate="dmlt_orth",
        baseline_b3="l2_lr",
        comparators=H1_COMPARATORS,
    )
    h2 = srs.evaluate_h2(
        r2_conf,
        candidate="dmlt_orth_aug",
        ref_aug="l2_lr_aug",
        multilayer_baselines=H2_MULTILAYER_BASELINES,
        comparators=H2_COMPARATORS,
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
    outcome = srs.study_outcome(precond.passed, h1.passed, h2.passed, h3.passed)

    decision_payload = {
        "stage": stage,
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
        "h2": {
            "passed": h2.passed,
            "ref_advantage": h2.ref_advantage,
            "ref_margin_passed": h2.ref_margin_passed,
            "strongest_multilayer": h2.strongest_multilayer,
            "multilayer_advantage": h2.multilayer_advantage,
            "multilayer_margin_passed": h2.multilayer_margin_passed,
            "contrasts": [_contrast_dict(c) for c in h2.contrasts],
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
        "outcome": {"code": outcome.code, "claim": outcome.claim},
    }
    run_dir.write_json("decision", decision_payload)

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
    for rank in range(n_sizes):
        for regime in REGIMES:
            summaries = (
                r2_conf
                if (rank == confirmatory_rank and regime == "regime2")
                else r1_conf
                if (rank == confirmatory_rank and regime == "regime1")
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
            "precondition": precond.passed,
            "h1": h1.passed,
            "h2": h2.passed,
            "h3": h3.passed,
            "h4": h4.passed,
            "outcome": {"code": outcome.code, "claim": outcome.claim},
            "timings": {"total_s": time.perf_counter() - t_start},
        },
    )


def run(config: Config, run_dir: RunDir) -> None:
    """Executes one I3 stage (`prepare`, `pilot`, `fit`, or `analysis`).

    Args:
        config: I3 configuration.
        run_dir: Output run directory.

    Raises:
        ValueError: If stage guards, GPU checks, or partition counts fail.
        PreregisteredStopError: If the binding post-decoy tokenization check
            fails.
    """
    cuda = _guard(config, run_dir)
    if config.stage == "analysis":
        run_dir.write_json(
            "run_log",
            {
                "stage": config.stage,
                "model": config.model,
                "base_run": config.base_run,
                "post_run": config.post_run,
            },
        )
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
