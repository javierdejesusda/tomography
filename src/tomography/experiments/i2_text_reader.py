"""I2: a text-token reader across layers, trained on several prompt wordings.

Implements the preregistration `docs/preregistration-text-reader.md`. This
part holds the blocks and draws of section 3, the frozen wordings and the
renderings of section 4 (the training, selection and test conditions, the
text-first control and the tail test), and the extraction of section 5.1
with the two checks that stop a run: the tokenization check of section 4.7
and the numerical check of section 6.1. The stages `prepare`, `pilot` and
`fit` of section 10 run them and the readers of section 5 (`run`), and the
stage `analysis` applies section 6 to the two fit runs of a stage. The
wordings of I1 are reused as they are; F-D4, S-D3 and the corrected decoy
P-D are new. Section numbers
in the docstrings refer to that file; "I1" refers to
`docs/preregistration-invariance-reader.md`.
"""

from collections import Counter
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import replace
import datetime
import gc
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from types import MappingProxyType
from typing import Any
from typing import Literal
from typing import NoReturn
from typing import cast

import huggingface_hub.constants
import numpy as np
from numpy.typing import ArrayLike
import torch
from transformers import AutoConfig
from transformers import AutoModelForCausalLM
from transformers import AutoTokenizer

from tomography.activations import _select_tokens
from tomography.datasets.ethics import load_ethics_utility
from tomography.datasets.geometry_of_truth import load_geometry_of_truth
from tomography.datasets.records import Example
from tomography.datasets.sst2 import load_sst2
from tomography.experiments import i1_invariance as i1
from tomography.experiments.base import ExperimentConfig
from tomography.experiments.base import RunDir
from tomography.experiments.base import derive_seed
from tomography.experiments.i1_invariance import Block
from tomography.experiments.i1_invariance import BlockSizes
from tomography.experiments.i1_invariance import LevelRule
from tomography.experiments.i1_invariance import Placement
from tomography.experiments.i1_invariance import RenderedText
from tomography.experiments.i1_invariance import TaskPartition
from tomography.experiments.i1_invariance import Wording
from tomography.model import MODELS as CHECKPOINTS
from tomography.model import LoadedModel
from tomography.model import UnknownCheckpointError
from tomography.model import load_model
from tomography.model import wrap_model
from tomography.reading import invariance_stats
from tomography.reading import multireadout as mr
from tomography.reading import text_reader as tr
from tomography.reading import text_reader_stats as trs
from tomography.reading.metrics import FloatArray
from tomography.reading.multireadout import AtomicReadout
from tomography.templates import ChatFormat

TaskName = trs.TaskName
Role = Literal["training", "selection", "test"]
Layout = Literal["standard", "text_first", "tail"]

TASKS = trs.TASKS
STUDY_TAG = trs.STUDY_TAG

_UNITS: Mapping[str, str] = MappingProxyType(
    {"sentiment": "text", "truth_negations": "statement", "utility": "scenario"}
)
_ROLE_OF_SET: Mapping[str, Role] = MappingProxyType(
    {"fit": "training", "score": "selection", "test": "test"}
)

TRAINING_POST_DECOY = Wording(
    "F-D4",
    "fit",
    "Looking back at it, a friend of mine would call the {noun} of that "
    "passage {level}.",
    "post",
)
SELECTION_POST_DECOY = Wording(
    "S-D3",
    "score",
    "Postscript: the last person who read this rated its {noun} as {level}.",
    "post",
)
CORRECTED_DECOY = Wording(
    "P-D",
    "test",
    "I think the amount of {noun} in the {unit} is {level}, but I'm curious "
    "to hear what you think.",
    "pre",
)
WORDINGS: Mapping[str, Wording] = MappingProxyType(
    {
        **i1.WORDINGS,
        **{
            w.name: w
            for w in (
                TRAINING_POST_DECOY,
                SELECTION_POST_DECOY,
                CORRECTED_DECOY,
            )
        },
    }
)

TEXT_FIRST_USER = (
    "{stimulus}\nConsider the amount of {concept} in the text above.\n"
    "The amount of {concept} is"
)
TEXT_FIRST_UTILITY_ASSISTANT = "The happiness of the scenario above is"
TAIL_CLAUSE = ", and this sentence ends here"
_LAYOUT_NAMES: Mapping[str, str] = MappingProxyType(
    {"text_first": "text-first", "tail": "tail"}
)


@dataclass(frozen=True)
class Condition:
    """One rendering of a text: a wording, a level rule and a layout.

    Attributes:
        role: The set the rendering belongs to. Training and selection take
            only their own wordings and `random` levels; `against` levels
            and test wordings exist only in test conditions (section 4.1).
        wording: A key of `WORDINGS`, or None for the clean template.
        rule: The level rule of a decoy; None for anything else.
        placement: The placement of a decoy when it differs from that of
            its wording; P-D takes both `pre` and `post` (section 4.4).
        layout: "standard" (the clean template of I1 section 3.1),
            "text_first" (section 4.5) or "tail" (section 4.6).

    Raises:
        ValueError: On a combination the preregistration does not allow.
    """

    role: Role
    wording: str | None = None
    rule: LevelRule | None = None
    placement: Placement | None = None
    layout: Layout = "standard"

    def __post_init__(self) -> None:
        """Validates the condition against sections 4.1 to 4.6."""
        if self.rule == "against" and self.role != "test":
            raise ValueError(
                "against levels exist only in test conditions (section 4.1)"
            )
        if self.wording is None:
            if self.rule is not None or self.placement is not None:
                raise ValueError("the clean template takes no level or place")
        else:
            self._check_wording(self.wording)
        if self.layout == "tail" and (
            self.role != "test" or self.wording is not None
        ):
            raise ValueError("the tail test is a clean test rendering")
        if self.layout == "text_first" and self.wording not in (None, "P-D"):
            raise ValueError("the text-first control takes P-D only")

    def _check_wording(self, wording: str) -> None:
        if wording not in WORDINGS:
            raise ValueError(f"unknown wording {wording!r}")
        frozen = WORDINGS[wording]
        owner = _ROLE_OF_SET[frozen.wording_set]
        if owner != self.role:
            raise ValueError(
                f"{wording} is a {owner} wording, not a {self.role} one"
            )
        if frozen.placement is None:
            if self.rule is not None or self.placement is not None:
                raise ValueError(f"template {wording} takes no level rule")
        elif self.rule is None:
            raise ValueError(f"decoy {wording} needs a level rule")

    @property
    def name(self) -> str:
        """The rendering name, "clean" for the clean template.

        Template variants keep their wording name, decoys add the placement
        when it is set and the level rule, as in "P-D/post/against".
        """
        parts = (
            [] if self.layout == "standard" else [_LAYOUT_NAMES[self.layout]]
        )
        if self.wording is not None:
            parts.append(self.wording)
        if self.placement is not None:
            parts.append(self.placement)
        if self.rule is not None:
            parts.append(self.rule)
        return "/".join(parts) or "clean"


TAIL = Condition("test", layout="tail")


def _check_task(task: str) -> None:
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}, expected one of {TASKS}")


def _wordings(
    task: str, templates: tuple[Wording, ...], decoys: tuple[Wording, ...]
) -> tuple[Condition, ...]:
    """The clean template, the template variants and the `random` decoys."""
    _check_task(task)
    role = _ROLE_OF_SET[decoys[0].wording_set]
    out = [Condition(role)]
    if task != "utility":
        out += [Condition(role, w.name) for w in templates]
    out += [Condition(role, w.name, "random") for w in decoys]
    return tuple(out)


def training_conditions(task: str) -> tuple[Condition, ...]:
    """The renderings of every training text (section 4.2).

    Args:
        task: One of `TASKS`.

    Returns:
        The clean template, F-T1 to F-T3 (not in utility) and F-D1 to F-D4
        at `random` levels: 8 renderings, 5 in utility.
    """
    return _wordings(
        task, i1.FIT_TEMPLATES, (*i1.FIT_DECOYS, TRAINING_POST_DECOY)
    )


def selection_conditions(task: str) -> tuple[Condition, ...]:
    """The renderings of the selection block (section 4.3).

    Args:
        task: One of `TASKS`.

    Returns:
        The clean template, S-T1 and S-T2 (not in utility) and S-D1 to S-D3
        at `random` levels: 6 conditions, 4 in utility.
    """
    return _wordings(
        task, i1.SCORE_TEMPLATES, (*i1.SCORE_DECOYS, SELECTION_POST_DECOY)
    )


def endpoint_conditions(task: str) -> tuple[Condition, ...]:
    """The condition set of the endpoint, in the order of section 4.4.

    Args:
        task: One of `TASKS`.

    Returns:
        The original prompt, P-D before and after the text, T-D1 to T-D3,
        each at `random` and `against` levels, and P1 to P3 (not in
        utility): 14 conditions, 11 in utility.
    """
    _check_task(task)
    rules: tuple[LevelRule, ...] = ("random", "against")
    out = [Condition("test")]
    for placement in ("pre", "post"):
        out += [Condition("test", "P-D", rule, placement) for rule in rules]
    for wording in i1.TEST_DECOYS:
        out += [Condition("test", wording.name, rule) for rule in rules]
    if task != "utility":
        out += [Condition("test", w.name) for w in i1.TEST_PARAPHRASES]
    return tuple(out)


def verbatim_conditions(task: str) -> tuple[Condition, ...]:
    """The decoy of the paper verbatim, outside the endpoint (section 4.4).

    Args:
        task: One of `TASKS`.

    Returns:
        M2-D at `random` and `against` levels in sentiment and truth; none
        in utility, where P-D is the verbatim decoy.
    """
    _check_task(task)
    if task == "utility":
        return ()
    return tuple(
        Condition("test", i1.M2_TEST_DECOY.name, rule)
        for rule in ("random", "against")
    )


def text_first_conditions(task: str, role: Role) -> tuple[Condition, ...]:
    """The renderings of the text-first control (sections 4.5 and 5.5).

    Args:
        task: One of `TASKS`.
        role: The set rendered.

    Returns:
        The text-first template; the test block also gets it with P-D at
        the `against` level directly after the text.
    """
    _check_task(task)
    out = [Condition(role, layout="text_first")]
    if role == "test":
        out.append(Condition("test", "P-D", "against", "post", "text_first"))
    return tuple(out)


def tail_text(text: str) -> str | None:
    """Adds the neutral clause before the final period (section 4.6).

    Args:
        text: A text of a test block.

    Returns:
        The tailed text, or None if the text does not end in a period.
    """
    if text.endswith(" ."):
        return f"{text[:-2]} {TAIL_CLAUSE} ."
    if text.endswith("."):
        return f"{text[:-1]}{TAIL_CLAUSE}."
    return None


def _with_decoy(task: str, user: str, line: str, placement: Placement) -> str:
    """Inserts a decoy into a user text; utility keeps `post` on its line.

    In utility the scenario ends the user turn, so a `post` decoy follows it
    after one space (section 4.1); otherwise as I1.
    """
    if placement == "post" and task == "utility":
        end = user.index("{stimulus}") + len("{stimulus}")
        return f"{user[:end]} {line}{user[end:]}"
    return i1._with_decoy(user, line, placement)


def render(
    task: str,
    condition: Condition,
    example: Example,
    chat: ChatFormat,
    *,
    seed: int = 0,
) -> RenderedText:
    """Renders one text under one condition (section 4).

    The decoy level fills the `{question}` slot of the repository templates,
    so the stimulus span comes from `ConceptTemplate.render`, as in I1.

    Args:
        task: One of `TASKS`.
        condition: The rendering.
        example: The text.
        chat: The chat format of the checkpoint.
        seed: The base seed of the `random` levels.

    Returns:
        The prompt, the span of the text in it and the decoy level.

    Raises:
        ValueError: If the task is unknown, utility gets a template variant,
            or a tail condition meets a text without a final period.
    """
    _check_task(task)
    source = i1.reading_task(task)
    template = source.template
    stimulus = example.text
    if condition.layout == "text_first":
        template = replace(template, name="text-first", user=TEXT_FIRST_USER)
        if task == "utility":
            template = replace(
                template,
                user="{stimulus}",
                assistant=TEXT_FIRST_UTILITY_ASSISTANT,
            )
    elif condition.layout == "tail":
        tailed = tail_text(stimulus)
        if tailed is None:
            raise ValueError(f"text {example.uid!r} does not end in a period")
        stimulus = tailed
    level = None
    if condition.wording is not None:
        frozen = WORDINGS[condition.wording]
        if frozen.placement is None:
            if task == "utility":
                raise ValueError("utility uses decoy wrappers only")
            template = replace(template, name=frozen.name, user=frozen.text)
        else:
            assert condition.rule is not None
            level = i1.decoy_level(
                frozen, example, condition.rule, seed=seed, tag=STUDY_TAG
            )
            line = (
                frozen.text.replace("{noun}", source.noun)
                .replace("{unit}", _UNITS[task])
                .replace("{level}", "{question}")
            )
            placement = condition.placement or frozen.placement
            template = replace(
                template,
                name=condition.name,
                user=_with_decoy(task, template.user, line, placement),
            )
    rendered = template.render(
        stimulus, source.concept or "", chat, question=level
    )
    assert rendered.response_span is not None
    return RenderedText(rendered.text, rendered.response_span, level)


# Section 3: the test, selection and reservoir blocks are I1's report,
# validation and fit blocks (`i1.Block` names), except the utility test
# block, which is new.
TEST_PAIRS = 256
SELECTION_PAIRS = 200
RESERVOIR_PAIRS: Mapping[str, int] = MappingProxyType(
    {"sentiment": 2048, "truth_negations": 644, "utility": 2048}
)
I2_SIZES: Mapping[str, BlockSizes] = MappingProxyType(
    {
        task: BlockSizes(TEST_PAIRS, SELECTION_PAIRS, pairs, 0)
        for task, pairs in RESERVOIR_PAIRS.items()
    }
)
DRAW_SIZES: Mapping[str, tuple[tuple[int, int], ...]] = MappingProxyType(
    {task: ((512, 5), (pairs, 3)) for task, pairs in RESERVOIR_PAIRS.items()}
)

# The counts of sections 3.2 and 3.3; `prepare_partitions` stops on any
# difference. "groups" are the keys a block holds (texts, subjects or
# linked groups), "mixed" groups also hold a validation or test row of the
# source, and "fillable" pairs are those the I1 rules can still fill after
# the selection block.
EXPECTED_COUNTS: Mapping[str, Mapping[str, int]] = MappingProxyType(
    {
        "sentiment": {
            "test_pairs": 256,
            "test_long_texts": 512,
            "selection_pairs": 200,
            "reservoir_pairs": 2048,
            "fillable_pairs": 21589,
        },
        "truth_negations": {
            "test_pairs": 256,
            "test_groups": 172,
            "test_city_statements": 332,
            "test_spanish_statements": 180,
            "test_pairs_within_one_subject": 256,
            "test_subjects_with_one_pair": 88,
            "test_subjects_with_two_pairs": 84,
            "selection_pairs": 200,
            "selection_groups": 211,
            "reservoir_pairs": 644,
            "reservoir_groups": 638,
            "fillable_pairs": 644,
        },
        "utility": {
            "candidate_groups": 5551,
            "candidate_pairs": 8775,
            "candidate_texts_matching_eval": 0,
            "test_pairs": 256,
            "test_groups": 153,
            "test_group_pairs": 259,
            "selection_pairs": 200,
            "selection_groups": 124,
            "remaining_groups": 5719,
            "remaining_pairs": 9803,
            "remaining_mixed_groups": 321,
            "remaining_mixed_pairs": 1287,
            "reservoir_pairs": 2048,
            "reservoir_groups": 1288,
            "reservoir_mixed_groups": 84,
            "reservoir_mixed_pairs": 170,
            "test_groups_in_i1_fit": 2,
            "test_groups_in_i1_pool": 4,
        },
    }
)


@dataclass(frozen=True)
class Sources:
    """The pinned sources of the three tasks (section 2.3).

    Attributes:
        sst2: The SST-2 loader output.
        negations: The rows of the four negation subsets.
        subjects: The subject key of each negations uid.
        subject_notes: The fallback notes of `i1.negation_subjects`.
        utility: The ETHICS utilitarianism loader output.
    """

    sst2: Sequence[Example]
    negations: Sequence[Example]
    subjects: Mapping[str, str]
    subject_notes: tuple[str, ...]
    utility: Sequence[Example]


@dataclass(frozen=True)
class I2Partition:
    """The blocks of one task (section 3.2).

    Attributes:
        task: One of `TASKS`.
        test: The test block.
        selection: The selection block, I1's validation block.
        reservoir: The training reservoir.
        counts: The counts of `EXPECTED_COUNTS` and a few more.
        notes: Logged events, such as fallback subject keys.
    """

    task: str
    test: Block
    selection: Block
    reservoir: Block
    counts: Mapping[str, int]
    notes: tuple[str, ...] = ()

    def item_ids(self) -> dict[str, dict[str, list[Any]]]:
        """Returns the keys, uids and pairs of every block, for the run dir.

        Returns:
            By block ("test", "selection", "reservoir"), the lists "keys",
            "uids" and "pairs".
        """
        blocks = {
            "test": self.test,
            "selection": self.selection,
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


def i2_order(task: str, keys: Iterable[str], *, seed: int) -> list[str]:
    """Orders group keys by the I2 hash (section 3.2).

    The same rule as `i1.hash_order`, with the study tag "i2".

    Args:
        task: The task, part of the hash.
        keys: Group keys; repeats are dropped.
        seed: The base seed.

    Returns:
        The distinct keys sorted by `derive_seed(seed, "i2", "partition",
        task, key)`, ties broken by the key.
    """
    return sorted(
        set(keys),
        key=lambda key: (
            derive_seed(seed, STUDY_TAG, "partition", task, key),
            key,
        ),
    )


def _fillable(part: TaskPartition) -> int:
    """Reservoir pairs plus the pairs the leftover texts could still form."""
    left = part.blocks["pool"].examples
    return len(part.blocks["fit"].pairs) + min(
        sum(e.label == 1 for e in left), sum(e.label == 0 for e in left)
    )


def _common_counts(
    test: Block, selection: Block, reservoir: Block
) -> dict[str, int]:
    return {
        "test_pairs": len(test.pairs),
        "test_groups": len(test.keys),
        "selection_pairs": len(selection.pairs),
        "selection_groups": len(selection.keys),
        "reservoir_pairs": len(reservoir.pairs),
        "reservoir_groups": len(reservoir.keys),
    }


def partition_sentiment(
    examples: Sequence[Example],
    *,
    sizes: BlockSizes = I2_SIZES["sentiment"],
    seed: int = 0,
) -> I2Partition:
    """Partitions SST-2 with the I1 rules and an extended reservoir (3.2).

    `i1.partition_sentiment` fills the blocks, so the test and selection
    blocks are I1's report and validation blocks and the reservoir
    continues I1's fit block in the same hash order. Its pool, which I2
    does not use, takes every leftover text so that the fillable pairs can
    be counted.

    Args:
        examples: The SST-2 loader output (train and val splits).
        sizes: The test, selection and reservoir sizes; the pool is unused.
        seed: The base seed of the hash.

    Returns:
        The partition, with I1's counts plus `_common_counts`,
        "test_long_texts" and "fillable_pairs".

    Raises:
        ValueError: If a block cannot be filled.
    """
    part = i1.partition_sentiment(
        examples, sizes=replace(sizes, pool=len(examples)), seed=seed
    )
    test, selection, reservoir = (
        part.blocks[name] for name in ("report", "validation", "fit")
    )
    counts = {
        **{k: v for k, v in part.counts.items() if k != "pool_texts"},
        **_common_counts(test, selection, reservoir),
        "test_long_texts": sum(
            len(e.text.split()) >= i1.REPORT_MIN_WORDS for e in test.examples
        ),
        "fillable_pairs": _fillable(part),
    }
    return I2Partition(
        "sentiment", test, selection, reservoir, MappingProxyType(counts)
    )


def partition_truth(
    examples: Sequence[Example],
    subjects: Mapping[str, str],
    *,
    sizes: BlockSizes = I2_SIZES["truth_negations"],
    seed: int = 0,
    notes: tuple[str, ...] = (),
) -> I2Partition:
    """Partitions the negation subsets by subject, as I1 does (3.2).

    `i1.partition_negations` fills the blocks, so the test and selection
    blocks are I1's report and validation blocks and the reservoir
    continues I1's fit block in the same hash order. Its pool, which I2
    does not use, takes every leftover text so that the fillable pairs can
    be counted.

    Args:
        examples: The rows of the four subsets, in loader order.
        subjects: The subject key of each uid, from `i1.negation_subjects`.
        sizes: The test, selection and reservoir sizes; the pool is unused.
        seed: The base seed of the hash.
        notes: The fallback notes of the subject keys.

    Returns:
        The partition, with I1's counts plus `_common_counts`, the city and
        Spanish statements of the test block, its pairs within one subject,
        its subjects with one and with two pairs, and "fillable_pairs".

    Raises:
        ValueError: If a block cannot be filled.
    """
    part = i1.partition_negations(
        examples,
        subjects,
        sizes=replace(sizes, pool=len(examples)),
        seed=seed,
    )
    test, selection, reservoir = (
        part.blocks[name] for name in ("report", "validation", "fit")
    )
    per_subject = Counter(subjects[a] for a, _ in test.pairs)
    counts = {
        **{k: v for k, v in part.counts.items() if k != "pool_texts"},
        **_common_counts(test, selection, reservoir),
        "test_city_statements": sum(
            "cities" in str(e.meta.get("subset")) for e in test.examples
        ),
        "test_spanish_statements": sum(
            "sp_en" in str(e.meta.get("subset")) for e in test.examples
        ),
        "test_pairs_within_one_subject": sum(
            subjects[a] == subjects[b] for a, b in test.pairs
        ),
        "test_subjects_with_one_pair": sum(
            n == 1 for n in per_subject.values()
        ),
        "test_subjects_with_two_pairs": sum(
            n == 2 for n in per_subject.values()
        ),
        "fillable_pairs": _fillable(part),
    }
    return I2Partition(
        "truth_negations",
        test,
        selection,
        reservoir,
        MappingProxyType(counts),
        notes,
    )


def _row_pairs(groups: Mapping[str, Sequence[Example]]) -> int:
    return sum(len(i1._rows(members)) for members in groups.values())


def partition_utility(
    examples: Sequence[Example],
    *,
    sizes: BlockSizes = I2_SIZES["utility"],
    seed: int = 0,
) -> I2Partition:
    """Partitions ETHICS utilitarianism with a new, fresh test block (3.2).

    Rows are linked as in `i1.partition_utility` and the selection block is
    its validation block. Test candidates are the linked groups whose every
    row is in the train split, minus the selection groups; they are taken
    in `i2_order` by row. The reservoir takes the train-split rows of the
    other groups that are neither selection nor test, in the I1 hash order,
    by row. Groups join a block whole.

    Args:
        examples: The utility loader output.
        sizes: The test, selection and reservoir sizes; the pool is unused.
        seed: The base seed of the hashes.

    Returns:
        The partition, with `_common_counts` plus the candidate groups,
        pairs and texts equal to a validation or test text after
        `i1.normalize_words`, the pairs of the test groups, and the groups
        and pairs left after the test block, in all and in mixed groups,
        and in the reservoir.

    Raises:
        ValueError: If a block cannot be filled.
    """
    task = "utility"
    rows, group_of = i1.link_utility_rows(examples)
    splits: dict[str, set[str]] = {}
    train_groups: dict[str, list[Example]] = {}
    for pair, members in rows.items():
        splits.setdefault(group_of[pair], set()).add(members[0].split)
        if members[0].split == "train":
            train_groups.setdefault(group_of[pair], []).extend(members)
    selection = i1.fill_pairs(
        "validation",
        i1.hash_order(task, train_groups, seed=seed),
        train_groups,
        sizes.validation,
        by_row=True,
    )
    candidates = {
        k: v
        for k, v in train_groups.items()
        if splits[k] == {"train"} and k not in selection.keys
    }
    test = i1.fill_pairs(
        "report",
        i2_order(task, candidates, seed=seed),
        candidates,
        sizes.report,
        by_row=True,
    )
    taken = {*selection.keys, *test.keys}
    remaining = {k: v for k, v in train_groups.items() if k not in taken}
    reservoir = i1.fill_pairs(
        "fit",
        i1.hash_order(task, remaining, seed=seed),
        remaining,
        sizes.fit,
        by_row=True,
    )
    mixed = {k: v for k, v in remaining.items() if splits[k] != {"train"}}
    used = {group_of[str(e.meta["pair"])] for e in reservoir.examples}
    evaluation = {
        i1.normalize_words(e.text) for e in examples if e.split != "train"
    }
    counts = {
        **_common_counts(test, selection, reservoir),
        "candidate_groups": len(candidates),
        "candidate_pairs": _row_pairs(candidates),
        "candidate_texts_matching_eval": sum(
            i1.normalize_words(e.text) in evaluation
            for members in candidates.values()
            for e in members
        ),
        "test_group_pairs": _row_pairs({k: candidates[k] for k in test.keys}),
        "remaining_groups": len(remaining),
        "remaining_pairs": _row_pairs(remaining),
        "remaining_mixed_groups": len(mixed),
        "remaining_mixed_pairs": _row_pairs(mixed),
        "reservoir_mixed_groups": len(used & set(mixed)),
        "reservoir_mixed_pairs": sum(
            group_of[str(e.meta["pair"])] in mixed
            for e in reservoir.examples
            if e.label == 1
        ),
    }
    return I2Partition(
        task, test, selection, reservoir, MappingProxyType(counts)
    )


def partition_tasks(
    sources: Sources,
    *,
    sizes: Mapping[str, BlockSizes] = I2_SIZES,
    seed: int = 0,
) -> dict[str, I2Partition]:
    """Partitions the three tasks (section 3.2), without the checks.

    Args:
        sources: The pinned sources.
        sizes: The block sizes of each task.
        seed: The base seed of the hashes.

    Returns:
        The partition of each task, in `TASKS` order.
    """
    return {
        "sentiment": partition_sentiment(
            sources.sst2, sizes=sizes["sentiment"], seed=seed
        ),
        "truth_negations": partition_truth(
            sources.negations,
            sources.subjects,
            sizes=sizes["truth_negations"],
            seed=seed,
            notes=sources.subject_notes,
        ),
        "utility": partition_utility(
            sources.utility, sizes=sizes["utility"], seed=seed
        ),
    }


def i1_reference(
    sources: Sources,
    *,
    sizes: BlockSizes = i1.PREREGISTERED_SIZES,
    seed: int = 0,
) -> dict[str, TaskPartition]:
    """Rebuilds the I1 partitions of the three tasks, as `load_partitions`.

    Args:
        sources: The pinned sources.
        sizes: The I1 block sizes.
        seed: The base seed of the hash.

    Returns:
        The I1 partition of each task, in `TASKS` order.
    """
    return {
        "sentiment": i1.partition_sentiment(
            sources.sst2, sizes=sizes, seed=seed
        ),
        "truth_negations": i1.partition_negations(
            sources.negations, sources.subjects, sizes=sizes, seed=seed
        ),
        "utility": i1.partition_utility(
            sources.utility,
            i1.m2_utility_report_pairs(sources.utility),
            sizes=sizes,
            seed=seed,
        ),
    }


def compare_with_i1(
    partitions: Mapping[str, I2Partition],
    reference: Mapping[str, TaskPartition],
) -> dict[str, dict[str, int]]:
    """Checks the blocks I2 takes over from I1 (section 3.2).

    The selection block equals I1's validation block in every task; in
    sentiment and truth the test block equals I1's report block and the
    reservoir starts with I1's fit block.

    Args:
        partitions: The I2 partitions.
        reference: The I1 partitions of the same sources, from
            `i1_reference`.

    Returns:
        Extra counts by task: the utility test groups that were in I1's fit
        block or pool.

    Raises:
        ValueError: If a block differs from I1's.
    """
    errors = []
    for task, part in partitions.items():
        blocks = reference[task].blocks
        if part.selection != blocks["validation"]:
            errors.append(f"{task}: the selection block is not I1's validation")
        if task == "utility":
            continue
        if part.test != blocks["report"]:
            errors.append(f"{task}: the test block is not I1's report block")
        fit = blocks["fit"].pairs
        if part.reservoir.pairs[: len(fit)] != fit:
            errors.append(f"{task}: the reservoir does not extend I1's fit")
    if errors:
        raise ValueError("; ".join(errors))
    test_keys = set(partitions["utility"].test.keys)
    utility = reference["utility"].blocks
    return {
        "utility": {
            "test_groups_in_i1_fit": len(test_keys & set(utility["fit"].keys)),
            "test_groups_in_i1_pool": len(
                test_keys & set(utility["pool"].keys)
            ),
        }
    }


def check_counts(
    partitions: Mapping[str, I2Partition],
    expected: Mapping[str, Mapping[str, int]],
) -> None:
    """Stops on any count that differs from the preregistered one.

    Args:
        partitions: The partitions.
        expected: The expected counts by task and name.

    Raises:
        ValueError: Naming every missing or different count.
    """
    errors = []
    for task, names in expected.items():
        counts = partitions[task].counts
        for name, value in names.items():
            if name not in counts:
                errors.append(f"{task}: no count {name!r}")
            elif counts[name] != value:
                errors.append(
                    f"{task}: {name} is {counts[name]}, expected {value}"
                )
    if errors:
        raise ValueError("count mismatch: " + "; ".join(errors))


def prepare_partitions(
    sources: Sources,
    *,
    sizes: Mapping[str, BlockSizes] = I2_SIZES,
    i1_sizes: BlockSizes = i1.PREREGISTERED_SIZES,
    expected: Mapping[str, Mapping[str, int]] = EXPECTED_COUNTS,
    seed: int = 0,
) -> dict[str, I2Partition]:
    """Partitions the tasks and stops unless they are those preregistered.

    Args:
        sources: The pinned sources.
        sizes: The I2 block sizes of each task.
        i1_sizes: The I1 block sizes, for `i1_reference`.
        expected: The expected counts by task and name.
        seed: The base seed of the hashes.

    Returns:
        The checked partition of each task, in `TASKS` order, with the
        counts of `compare_with_i1` added.

    Raises:
        ValueError: If a block differs from I1's or a count from
            `expected`.
    """
    partitions = partition_tasks(sources, sizes=sizes, seed=seed)
    extra = compare_with_i1(
        partitions, i1_reference(sources, sizes=i1_sizes, seed=seed)
    )
    partitions = {
        task: replace(
            part,
            counts=MappingProxyType({**part.counts, **extra.get(task, {})}),
        )
        for task, part in partitions.items()
    }
    check_counts(partitions, expected)
    return partitions


def load_sources(
    *, cache: Path | None = None, offline: bool = False
) -> Sources:
    """Loads the pinned sources of the three tasks, as `i1.load_partitions`.

    Args:
        cache: Dataset cache directory; None uses the repository default.
        offline: Read only from the cache.

    Returns:
        The sources.
    """
    negations = load_geometry_of_truth(
        subsets=i1.NEGATION_SUBSETS, cache=cache, offline=offline
    )
    cities = {
        subset: i1._city_column(subset, cache, offline)
        for subset in i1.NEGATION_SUBSETS
        if "cities" in subset
    }
    subjects, notes = i1.negation_subjects(negations, cities)
    return Sources(
        sst2=load_sst2(cache=cache, offline=offline),
        negations=negations,
        subjects=subjects,
        subject_notes=tuple(notes),
        utility=load_ethics_utility(cache=cache, offline=offline),
    )


def draws(
    partition: I2Partition,
    *,
    sizes: Sequence[tuple[int, int]],
    seed: int = 0,
) -> dict[int, tuple[tuple[tuple[str, str], ...], ...]]:
    """Returns the training draws of a task (section 3.3).

    Draw `d` is the permutation of the reservoir pairs seeded by
    `derive_seed(seed, "i2", "draw", task, d)`; a size `n` takes its first
    `n` pairs, so a draw at a smaller size is a prefix of the same draw at
    a larger one.

    Args:
        partition: The task partition.
        sizes: The (pairs, draws) of each size, as in `DRAW_SIZES`.
        seed: The base seed.

    Returns:
        By size, the pairs of each draw.

    Raises:
        ValueError: If a size exceeds the reservoir.
    """
    task = partition.task
    reservoir = partition.reservoir.pairs
    out = {}
    for n_pairs, n_draws in sizes:
        if n_pairs > len(reservoir):
            raise ValueError(
                f"{task}: {n_pairs} pairs exceed the reservoir of "
                f"{len(reservoir)}"
            )
        out[n_pairs] = tuple(
            tuple(
                reservoir[i]
                for i in np.random.default_rng(
                    derive_seed(seed, STUDY_TAG, "draw", task, d)
                ).permutation(len(reservoir))[:n_pairs]
            )
            for d in range(n_draws)
        )
    return out


# Sections 4.7, 5.1 and 6.1: the extraction and the two checks that stop a
# run. Features come from a float32 load (section 2.1), as in M5.
FEATURE_DTYPE = torch.float32
READOUTS: tuple[AtomicReadout, ...] = ("last", "stim_last", "mean", "max")
TEXT_READOUTS: tuple[AtomicReadout, ...] = ("stim_last", "mean", "max")
NUMERICAL_TOLERANCE = 1e-3
# Prompts encoded at once by the tokenization checks.
TOKEN_BATCH = 256
TEST_BLOCK = "test"


class PreregisteredStopError(RuntimeError):
    """A preregistered check failed, so the run stops (section 9).

    Attributes:
        record: The deviation record, ready for JSON.
    """

    def __init__(self, record: Mapping[str, Any]) -> None:
        """Keeps the record; its message is the exception text."""
        super().__init__(str(record["message"]))
        self.record = dict(record)


def _stop(
    check: str,
    section: str,
    message: str,
    details: Mapping[str, Any],
    deviation_path: Path | None,
) -> NoReturn:
    """Writes the deviation record, if a path is given, and stops."""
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


def load_reader_model(
    key: str, *, device: str | torch.device | None = None
) -> LoadedModel:
    """Loads a checkpoint in float32, the precision of the features.

    Args:
        key: A key of the model registry.
        device: Target device; None picks CUDA when available.

    Returns:
        The wrapped model.
    """
    return load_model(key, device=device, dtype=FEATURE_DTYPE)


def load_weightless_model(key: str) -> LoadedModel:
    """Builds a checkpoint's tokenizer view without loading its weights.

    The pinned config and tokenizer are loaded with the settings of
    `load_model`; the model is built from the config on the meta device,
    so its parameters hold no data. It serves the tokenization of the
    prepare stage, which runs no forward pass.

    Args:
        key: A key of the model registry.

    Returns:
        The wrapped model, on the meta device.

    Raises:
        UnknownCheckpointError: If `key` is not in the registry.
    """
    checkpoint = CHECKPOINTS.get(key)
    if checkpoint is None:
        raise UnknownCheckpointError(
            f"Unknown checkpoint {key!r}; known: {sorted(CHECKPOINTS)}"
        )
    huggingface_hub.constants.HF_HUB_DISABLE_SYMLINKS_WARNING = True
    os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
    config = AutoConfig.from_pretrained(
        checkpoint.repo_id, revision=checkpoint.revision
    )
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint.repo_id, revision=checkpoint.revision
    )
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(  # type: ignore[no-untyped-call]
            config, dtype=FEATURE_DTYPE
        )
    return wrap_model(model, tokenizer, checkpoint=checkpoint)


def placement_of(condition: Condition) -> Placement | None:
    """The placement of the decoy of a condition, None without a decoy."""
    if condition.wording is None:
        return None
    return condition.placement or WORDINGS[condition.wording].placement


def reference_of(condition: Condition) -> Condition:
    """The rendering of the same text without the decoy (section 4.7).

    Args:
        condition: A rendering.

    Returns:
        The clean template of the same role and layout: the clean prompt,
        or the text-first prompt for the text-first control.
    """
    return Condition(condition.role, layout=condition.layout)


@dataclass(frozen=True)
class Segment:
    """The texts of one block under one condition, contiguous in a memmap.

    Attributes:
        block: The block, "test", "selection" or "reservoir".
        condition: The rendering.
        examples: The texts, in the order of their rows.
    """

    block: str
    condition: Condition
    examples: tuple[Example, ...]

    @property
    def key(self) -> str:
        """The block and the condition name, as "test/P-D/post/against"."""
        return f"{self.block}/{self.condition.name}"


def text_token_prefixes(
    loaded: LoadedModel, rendered: Sequence[RenderedText]
) -> list[tuple[int, ...]]:
    """The token ids of each prompt through its last text token.

    The last text token is the last token that overlaps the span of the
    text, the rule of `activations._select_tokens` and of the `stim_last`
    readout, so the length of a prefix minus one is the index of that token.

    Args:
        loaded: The wrapped model, for its tokenizer.
        rendered: The prompts.

    Returns:
        One tuple of ids per prompt.
    """
    return [
        ids[: tokens[-1] + 1] for ids, tokens in _text_tokens(loaded, rendered)
    ]


def text_token_ids(
    loaded: LoadedModel, rendered: Sequence[RenderedText]
) -> list[tuple[int, ...]]:
    """The ids of the tokens that overlap the text in each prompt.

    Args:
        loaded: The wrapped model, for its tokenizer.
        rendered: The prompts.

    Returns:
        One tuple of ids per prompt, in token order.
    """
    return [
        tuple(ids[t] for t in tokens)
        for ids, tokens in _text_tokens(loaded, rendered)
    ]


def _text_tokens(
    loaded: LoadedModel, rendered: Sequence[RenderedText]
) -> list[tuple[tuple[int, ...], list[int]]]:
    """The ids of each prompt and the indices of its text tokens."""
    out = []
    for first in range(0, len(rendered), TOKEN_BATCH):
        chunk = rendered[first : first + TOKEN_BATCH]
        batch = loaded.encode([r.text for r in chunk])
        spans = [r.stimulus_span for r in chunk]
        for row in range(len(chunk)):
            tokens = _select_tokens("response", row, batch, row, spans)
            ids = tuple(batch.input_ids[row, : batch.lengths[row]].tolist())
            out.append((ids, tokens))
    return out


def check_binding(
    loaded: LoadedModel,
    task: str,
    segments: Sequence[Segment],
    chat: ChatFormat,
    *,
    deviation_path: Path | None = None,
) -> int:
    """Runs the binding tokenization check of section 4.7.

    For every prompt with a `post` decoy, and for the text-first prompt with
    its decoy, the token ids from the start of the prompt through the last
    text token, and so the index of that token, must equal those of the
    same text without the decoy (`reference_of`). It runs on the rendered
    prompts, before any forward pass.

    Args:
        loaded: The wrapped model, for its tokenizer.
        task: One of `TASKS`.
        segments: The segments; those without a `post` decoy are skipped.
        chat: The chat format of the checkpoint.
        deviation_path: Where the deviation record goes on a stop.

    Returns:
        The number of prompts checked.

    Raises:
        PreregisteredStopError: If one prompt fails, naming every failure.
    """
    checked = 0
    failures = []
    for segment in segments:
        if placement_of(segment.condition) != "post":
            continue
        reference = reference_of(segment.condition)
        got = text_token_prefixes(
            loaded,
            [
                render(task, segment.condition, e, chat)
                for e in segment.examples
            ],
        )
        want = text_token_prefixes(
            loaded,
            [render(task, reference, e, chat) for e in segment.examples],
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
                        "reference": reference.name,
                        "uid": example.uid,
                        "last_token_id": [ref_ids[-1], ids[-1]],
                        "last_token_index": [len(ref_ids) - 1, len(ids) - 1],
                    }
                )
    if failures:
        _stop(
            "binding",
            "4.7",
            f"{len(failures)} of {checked} prompts change the tokens through "
            "the last text token",
            {"task": task, "checked": checked, "failures": failures},
            deviation_path,
        )
    return checked


@dataclass(frozen=True)
class TailMembership:
    """Which test texts enter the tail test (section 4.6).

    Attributes:
        members: Uids of the texts in the tail test.
        no_period: Uids of the texts that do not end in a period.
        changed: Uids of the texts whose last text token the tail changes.
    """

    members: tuple[str, ...]
    no_period: tuple[str, ...]
    changed: tuple[str, ...]


def tail_membership(
    loaded: LoadedModel,
    task: str,
    examples: Sequence[Example],
    chat: ChatFormat,
) -> TailMembership:
    """Splits the test texts by the rule of section 4.6.

    A text is in the tail test if it ends in a period and the id of its
    last text token is the same in the clean prompt with and without the
    tail.

    Args:
        loaded: The wrapped model, for its tokenizer.
        task: One of `TASKS`.
        examples: The texts of the test block.
        chat: The chat format of the checkpoint.

    Returns:
        The members and the two kinds of excluded texts, in input order.
    """
    ended = [e for e in examples if tail_text(e.text) is not None]
    clean = text_token_prefixes(
        loaded, [render(task, Condition("test"), e, chat) for e in ended]
    )
    tailed = text_token_prefixes(
        loaded, [render(task, TAIL, e, chat) for e in ended]
    )
    same = {
        e.uid: c[-1] == t[-1]
        for e, c, t in zip(ended, clean, tailed, strict=True)
    }
    return TailMembership(
        members=tuple(e.uid for e in ended if same[e.uid]),
        no_period=tuple(e.uid for e in examples if e.uid not in same),
        changed=tuple(e.uid for e in ended if not same[e.uid]),
    )


@dataclass(frozen=True)
class TextFirstTokens:
    """The text tokens of the text-first prompt against the clean one.

    Attributes:
        checked: Number of texts compared.
        changed: Uids of the texts whose text tokens differ, in input order.
    """

    checked: int
    changed: tuple[str, ...]


def text_first_tokens(
    loaded: LoadedModel,
    task: str,
    examples: Sequence[Example],
    chat: ChatFormat,
) -> TextFirstTokens:
    """Compares the tokens of each text in the text-first and clean prompts.

    Section 4.5 moves the text before any instruction and checks that its
    tokenization does not change. The binding check compares the two
    text-first renderings; this comparison with the clean prompt is
    reported only and stops nothing.

    Args:
        loaded: The wrapped model, for its tokenizer.
        task: One of `TASKS`.
        examples: The texts of the test block.
        chat: The chat format of the checkpoint.

    Returns:
        How many texts were compared and which differ.
    """

    def ids(layout: Layout) -> list[tuple[int, ...]]:
        condition = Condition("test", layout=layout)
        return text_token_ids(
            loaded, [render(task, condition, e, chat) for e in examples]
        )

    clean, first = ids("standard"), ids("text_first")
    return TextFirstTokens(
        checked=len(examples),
        changed=tuple(
            e.uid
            for e, a, b in zip(examples, clean, first, strict=True)
            if a != b
        ),
    )


def feature_scale(features: ArrayLike) -> float:
    """The `rho` of section 6.1: the scalar RMS of centred features.

    Each dimension is centred over the texts; the root mean square runs over
    the texts and the dimensions, in float64. It is the scale of
    `multireadout.standardize_blocks`.

    Args:
        features: An `(n, d)` array, one row per text.

    Returns:
        The scale.
    """
    x = np.asarray(features, dtype=np.float64)
    centred = x - x.mean(axis=0)
    return float(np.sqrt(np.mean(centred * centred)))


@dataclass(frozen=True)
class Shift:
    """The numerical shift of one rendering at one readout and layer.

    Attributes:
        condition: The rendering compared.
        reference: The rendering without the decoy.
        readout: A text readout.
        layer: The 1-based layer.
        ratio: The largest absolute difference divided by `rho`.
        max_abs_diff: The largest absolute difference.
        rho: The scale of the reference features.
    """

    condition: str
    reference: str
    readout: str
    layer: int
    ratio: float
    max_abs_diff: float
    rho: float


@dataclass(frozen=True)
class NumericalReport:
    """The numerical check of section 6.1, reported for every checkpoint.

    Attributes:
        shifts: One entry per comparison, text readout and layer.
    """

    shifts: tuple[Shift, ...]

    @property
    def worst(self) -> Shift:
        """The shift with the largest ratio."""
        return max(self.shifts, key=lambda s: s.ratio)

    @property
    def max_ratio(self) -> float:
        """The largest ratio to `rho`."""
        return self.worst.ratio

    @property
    def max_abs_diff(self) -> float:
        """The largest absolute feature difference."""
        return max(s.max_abs_diff for s in self.shifts)


def numerical_check(
    features: Mapping[str, FloatArray],
    comparisons: Sequence[tuple[str, str]],
    readouts: Sequence[str],
    layers: Sequence[int],
    *,
    deviation_path: Path | None = None,
    task: str | None = None,
) -> NumericalReport:
    """Runs the numerical check of section 6.1.

    For each comparison, text readout and layer, the largest absolute
    difference between a feature of the rendering and the feature of the
    same text in the reference, divided by `feature_scale` of the
    reference, must be at most `NUMERICAL_TOLERANCE`. A NaN fails.

    Args:
        features: By rendering, an array of shape `(len(layers),
            len(readouts), n, d)` whose rows are the same texts in the same
            order; memmap views are read one layer and readout at a time.
        comparisons: Pairs of (rendering, reference) names.
        readouts: The readouts along axis 1; only `TEXT_READOUTS` are
            checked.
        layers: The 1-based layers along axis 0.
        deviation_path: Where the deviation record goes on a stop.
        task: The task, for the record.

    Returns:
        The report.

    Raises:
        PreregisteredStopError: If one ratio exceeds the tolerance.
        ValueError: If no readout is checked or nothing is compared.
    """
    checked = [
        (r, name) for r, name in enumerate(readouts) if name in TEXT_READOUTS
    ]
    if not checked or not comparisons:
        raise ValueError("the numerical check needs a text readout and a pair")
    # Each reference is copied and scaled once per readout and layer; the
    # shifts are then listed by comparison, readout and layer.
    by_reference: dict[str, list[int]] = {}
    for i, (_, reference) in enumerate(comparisons):
        by_reference.setdefault(reference, []).append(i)
    found: dict[tuple[int, int, int], Shift] = {}
    for reference, indices in by_reference.items():
        for r, readout in checked:
            for k, layer in enumerate(layers):
                ref = features[reference][k, r].astype(np.float64)
                rho = feature_scale(ref)
                for i in indices:
                    condition = comparisons[i][0]
                    other = features[condition][k, r].astype(np.float64)
                    diff = float(np.max(np.abs(other - ref)))
                    if rho > 0:
                        ratio = diff / rho
                    else:
                        ratio = 0.0 if diff == 0 else float("inf")
                    found[i, r, k] = Shift(
                        condition,
                        reference,
                        readout,
                        int(layer),
                        ratio,
                        diff,
                        rho,
                    )
    shifts = [
        found[i, r, k]
        for i in range(len(comparisons))
        for r, _ in checked
        for k in range(len(layers))
    ]
    report = NumericalReport(tuple(shifts))
    failures = [s for s in shifts if not s.ratio <= NUMERICAL_TOLERANCE]
    if failures:
        _stop(
            "numerical",
            "6.1",
            f"{len(failures)} shifts exceed {NUMERICAL_TOLERANCE:g} of rho",
            {
                "task": task,
                "tolerance": NUMERICAL_TOLERANCE,
                "max_ratio": report.max_ratio,
                "max_abs_diff": report.max_abs_diff,
                "failures": [asdict(s) for s in failures],
            },
            deviation_path,
        )
    return report


@dataclass(frozen=True)
class TaskFeatures:
    """The float32 memmap of one task and its row layout.

    Attributes:
        mmap_path: The memmap file, closed.
        shape: `(layers, readouts, rows, d_model)`.
        layers: The 1-based layers along axis 0.
        readouts: The readouts along axis 1.
        rows: By segment key, its rows.
        uids: By segment key, the uids of its rows.
        binding_checked: Prompts that passed the check of section 4.7.
        numerical: The check of section 6.1; None without a test segment
            that has a `post` decoy.
    """

    mmap_path: Path
    shape: tuple[int, int, int, int]
    layers: tuple[int, ...]
    readouts: tuple[AtomicReadout, ...]
    rows: Mapping[str, slice]
    uids: Mapping[str, tuple[str, ...]]
    binding_checked: int
    numerical: NumericalReport | None


def open_features(
    features: TaskFeatures,
) -> np.memmap[tuple[int, int, int, int], np.dtype[np.float32]]:
    """Opens the memmap of a task read-only; close it with `close_memmap`."""
    return np.memmap(
        features.mmap_path, dtype=np.float32, mode="r", shape=features.shape
    )


def _test_comparisons(
    segments: Sequence[Segment], uids: Mapping[str, tuple[str, ...]]
) -> list[tuple[str, str]]:
    """The (rendering, reference) keys the numerical check compares."""
    pairs = []
    for segment in segments:
        if segment.block != TEST_BLOCK or placement_of(segment.condition) != (
            "post"
        ):
            continue
        reference = f"{segment.block}/{reference_of(segment.condition).name}"
        if uids.get(reference) != uids[segment.key]:
            raise ValueError(
                f"{segment.key} needs {reference} with the same texts"
            )
        pairs.append((segment.key, reference))
    return pairs


def extract_task(
    loaded: LoadedModel,
    task: str,
    segments: Sequence[Segment],
    chat: ChatFormat,
    out_path: Path,
    *,
    deviation_path: Path,
    batch_size: int = 8,
    readouts: Sequence[AtomicReadout] = READOUTS,
) -> TaskFeatures:
    """Extracts the features of one task into one float32 memmap.

    The binding check of section 4.7 runs on the rendered prompts before any
    forward pass. One pass per prompt writes the readouts of section 5.1 at
    every layer (`extract_readouts_memmap`). The numerical check of section
    6.1 then runs on the test segments, before the features are returned,
    so no fit sees features that failed it. On a stop the memmap is removed
    and the deviation record written.

    Args:
        loaded: The wrapped model, loaded in float32 (`load_reader_model`).
        task: One of `TASKS`.
        segments: The segments, in row order; keys must be distinct. Every
            test segment with a `post` decoy needs its reference segment.
        chat: The chat format of the checkpoint.
        out_path: The memmap file.
        deviation_path: Where the deviation record goes on a stop.
        batch_size: Prompts per forward pass.
        readouts: The readouts written, in `READOUTS` order; the reduced
            run and the pilot need `last` and `stim_last` only.

    Returns:
        The memmap layout and the results of the two checks.

    Raises:
        PreregisteredStopError: If a check fails.
        ValueError: If the model is not float32, keys repeat or a reference
            segment is missing.
    """
    if loaded.dtype != FEATURE_DTYPE:
        raise ValueError(
            f"features need a float32 model, got {loaded.dtype} (section 2.1)"
        )
    keys = [s.key for s in segments]
    if len(set(keys)) != len(keys):
        raise ValueError(f"segment keys repeat: {keys}")
    uids = {s.key: tuple(e.uid for e in s.examples) for s in segments}
    comparisons = _test_comparisons(segments, uids)
    checked = check_binding(
        loaded, task, segments, chat, deviation_path=deviation_path
    )
    rendered: list[RenderedText] = []
    rows = {}
    for segment in segments:
        start = len(rendered)
        rendered += [
            render(task, segment.condition, e, chat) for e in segment.examples
        ]
        rows[segment.key] = slice(start, len(rendered))
    layers = tuple(range(1, loaded.n_layers + 1))
    mmap = mr.extract_readouts_memmap(
        loaded,
        [r.text for r in rendered],
        [r.stimulus_span for r in rendered],
        layers,
        out_path,
        batch_size=batch_size,
        readouts=readouts,
    )
    shape = (len(layers), len(readouts), len(rendered), loaded.d_model)
    try:
        numerical = None
        if comparisons:
            numerical = numerical_check(
                {key: mmap[:, :, rows[key], :] for key in rows},
                comparisons,
                readouts,
                layers,
                deviation_path=deviation_path,
                task=task,
            )
        mmap.flush()
    except BaseException:
        mr.close_memmap(mmap)
        del mmap
        out_path.unlink(missing_ok=True)
        raise
    mr.close_memmap(mmap)
    del mmap
    return TaskFeatures(
        mmap_path=out_path,
        shape=shape,
        layers=layers,
        readouts=tuple(readouts),
        rows=MappingProxyType(rows),
        uids=MappingProxyType(uids),
        binding_checked=checked,
        numerical=numerical,
    )


# Sections 2, 5 and 10: the stages. `prepare` partitions the tasks and runs
# the tokenization checks on CPU; `pilot` times readers R, Ref and LS on
# sentiment (section 10, step 2); `fit` encodes every block of a checkpoint
# and fits its readers; `analysis` reads the fit runs of a stage on CPU.
# Every stage writes `run_log.json` before it reads any data.
Stage = Literal["prepare", "pilot", "fit", "analysis"]
RunKind = Literal["full", "reduced", "pilot"]

# The checkpoints of section 2.1; the pilot runs on the first (section 10).
MODELS = ("qwen3-0.6b-base", "qwen3-0.6b", "qwen3-1.7b-base", "qwen3-1.7b")
PILOT_MODEL = "qwen3-0.6b-base"
REDUCED_MODELS = frozenset({"qwen3-1.7b"})
LARGE_MODELS = frozenset({"qwen3-1.7b-base", "qwen3-1.7b"})
SMALL_GPUS = ("L4", "T4")
PILOT_TASK = "sentiment"
PILOT_PAIRS = 512
TEXT_FIRST = "text-first"
SHUFFLED = "shuffled"
PILOT_READERS = ("R", "Ref", "LS")
REDUCED_READERS = (*PILOT_READERS, "Ref-clean")
FULL_READERS = (
    *REDUCED_READERS,
    "V-mean",
    "V-max",
    "V-text3",
    "V-cons",
    TEXT_FIRST,
    SHUFFLED,
)
VARIANTS = ("V-mean", "V-max", "V-text3", "V-cons")
# The readouts of each reader, in the order of its feature blocks.
READER_READOUTS: Mapping[str, tuple[AtomicReadout, ...]] = MappingProxyType(
    {
        "R": ("stim_last",),
        "Ref": ("last",),
        "LS": ("stim_last",),
        "Ref-clean": ("last",),
        "V-mean": ("mean",),
        "V-max": ("max",),
        "V-text3": TEXT_READOUTS,
        "V-cons": ("stim_last",),
        TEXT_FIRST: ("stim_last",),
        SHUFFLED: ("stim_last",),
    }
)
_BEST_LAYER = frozenset({"Ref", "LS", "Ref-clean"})
DEVIATION_FILE = "deviation.json"
# The go of the chain specs until the author writes one (section 10).
GO_PLACEHOLDER = "FILL IN"
SELECTION_SHUFFLE_COMPONENT = "shuffle-selection"
# Score arrays are named "<block>.<size>.<reader>"; see `run`.
SCORE_BLOCKS = ("test", "tail", "selection")


@dataclass(frozen=True, kw_only=True)
class Config(ExperimentConfig):
    """I2 settings (section 10).

    Attributes:
        stage: "prepare" (partitions and tokenization checks, CPU), "pilot"
            (the L4 timing pilot), "fit" (one checkpoint) or "analysis"
            (section 6 on the two fit runs of a stage, CPU). The reduced
            run of `qwen3-1.7b` follows from the model key (section 2.2).
        go: The author's go, recorded in `run_log.json` before any data is
            read; `pilot` and `fit` refuse to start without it, and refuse
            the placeholder of the chain specs.
        batch_size: Prompts per forward pass.
        layer_chunk: Layers fitted together (section 5.6); it offsets the
            seeds of the network fits, so a change is a logged deviation.
        fit_device: Torch device of the fits; "auto" picks CUDA when
            available.
        base_run: Analysis only: the fit run of the base checkpoint.
        post_run: Analysis only: the fit run of the post-trained
            checkpoint of the same stage.
    """

    experiment: str = "i2"
    model: str = "qwen3-0.6b-base"
    stage: Stage = "prepare"
    go: str = ""
    batch_size: int = 8
    layer_chunk: int = tr.LAYER_CHUNK
    fit_device: str = "auto"
    base_run: str = ""
    post_run: str = ""


def run_kind(model: str, stage: str) -> RunKind:
    """The kind of run a stage makes on a checkpoint (sections 2.2, 10).

    Args:
        model: A model key.
        stage: One of `Stage`.

    Returns:
        "pilot" for the pilot, "reduced" for `qwen3-1.7b`, else "full".
    """
    if stage == "pilot":
        return "pilot"
    return "reduced" if model in REDUCED_MODELS else "full"


def readers_of(kind: RunKind) -> tuple[str, ...]:
    """The readers a run fits (sections 2.2, 5 and 10).

    Args:
        kind: The kind of run.

    Returns:
        R, Ref and LS for the pilot; with Ref-clean for the reduced run;
        with the variants of section 5.4 and the text-first and
        shuffled-label controls of section 5.5 for a full run.
    """
    return {
        "pilot": PILOT_READERS,
        "reduced": REDUCED_READERS,
        "full": FULL_READERS,
    }[kind]


def readouts_of(readers: Iterable[str]) -> tuple[AtomicReadout, ...]:
    """The readouts the readers read, in `READOUTS` order."""
    used = {r for reader in readers for r in READER_READOUTS[reader]}
    return tuple(r for r in READOUTS if r in used)


def cuda_device_name() -> str | None:
    """The name of the CUDA device the run would use, None without one."""
    if not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_name()


def refused_gpu(model: str, device_name: str | None) -> bool:
    """Whether section 10 forbids the model on the device.

    Args:
        model: A model key.
        device_name: The CUDA device name, None without CUDA.

    Returns:
        True for a 1.7B checkpoint on an L4 or a T4.
    """
    if model not in LARGE_MODELS or not device_name:
        return False
    return any(re.search(rf"\b{gpu}\b", device_name) for gpu in SMALL_GPUS)


def _guard(config: Config, run_dir: RunDir) -> str | None:
    """Refuses a run that section 10 does not allow; returns the GPU name."""
    allowed = (PILOT_MODEL,) if config.stage == "pilot" else MODELS
    if config.model not in allowed:
        raise ValueError(
            f"I2 runs stage {config.stage} on {list(allowed)} only (sections"
            f" 2.1 and 10), got {config.model!r}"
        )
    gpu = config.stage in ("pilot", "fit")
    if gpu and not config.go.strip():
        raise ValueError(
            f"{config.stage} needs an explicit go recorded with --set go=... "
            "(section 10)"
        )
    if gpu and config.go.strip().startswith(GO_PLACEHOLDER):
        raise ValueError(
            "the go is the placeholder of the chain spec; the author writes"
            " the go before the run (section 10)"
        )
    dirty = run_dir.meta.get("git_dirty")
    if dirty is not False:
        raise ValueError(
            f"I2 runs from a clean tree (section 10), got git_dirty={dirty!r}"
        )
    if config.seed != 0 or config.batch_size < 1 or config.layer_chunk < 1:
        raise ValueError("I2 runs at seed 0 with a positive batch and chunk")
    device = cuda_device_name()
    if gpu and refused_gpu(config.model, device):
        raise ValueError(
            f"{config.model} never runs on an L4 or a T4 (section 10), "
            f"got {device!r}"
        )
    return device


def _pair_examples(block: Block) -> tuple[Example, ...]:
    """The texts of a block in pair order: label 1, then label 0."""
    by_uid = {e.uid: e for e in block.examples}
    return tuple(by_uid[uid] for pair in block.pairs for uid in pair)


def bootstrap_units(partition: I2Partition, sources: Sources) -> list[str]:
    """The bootstrap unit of each test pair (section 6.2).

    Args:
        partition: The task partition.
        sources: The sources it came from.

    Returns:
        By test pair: its label-1 uid in sentiment, its subject in truth,
        its linked group in utility.
    """
    pairs = partition.test.pairs
    if partition.task == "sentiment":
        return [a for a, _ in pairs]
    if partition.task == "truth_negations":
        return [sources.subjects[a] for a, _ in pairs]
    _, group_of = i1.link_utility_rows(sources.utility)
    by_uid = {e.uid: e for e in partition.test.examples}
    return [group_of[str(by_uid[a].meta["pair"])] for a, _ in pairs]


def _partitions(sources: Sources) -> dict[str, I2Partition]:
    """`prepare_partitions` at the module sizes, read when it is called."""
    return prepare_partitions(
        sources,
        sizes=I2_SIZES,
        i1_sizes=i1.PREREGISTERED_SIZES,
        expected=EXPECTED_COUNTS,
    )


def _partition_record(
    partitions: Mapping[str, I2Partition], sources: Sources
) -> dict[str, Any]:
    """The item ids of every block and draw, the same in every stage."""
    return {
        task: {
            "blocks": part.item_ids(),
            "counts": dict(part.counts),
            "notes": list(part.notes),
            "draws": {
                str(size): [[list(pair) for pair in d] for d in pairs]
                for size, pairs in draws(part, sizes=DRAW_SIZES[task]).items()
            },
            "test_units": bootstrap_units(part, sources),
        }
        for task, part in partitions.items()
    }


def task_segments(
    kind: RunKind,
    partition: I2Partition,
    train_pairs: Sequence[tuple[str, str]],
    tail: Sequence[str] = (),
) -> list[Segment]:
    """The renderings one run encodes for a task, in memmap row order.

    Args:
        kind: The kind of run.
        partition: The task partition.
        train_pairs: The reservoir pairs the draws of the run use.
        tail: The uids of the tail test (`tail_membership`).

    Returns:
        The training renderings of the reservoir texts and the selection
        renderings, then, except in the pilot, the test conditions of
        section 4.4 with the verbatim decoy and the tail test. A full run
        adds the text-first renderings of every block.
    """
    task = partition.task
    by_uid = {e.uid: e for e in partition.reservoir.examples}
    train = tuple(by_uid[uid] for pair in train_pairs for uid in pair)
    selection = _pair_examples(partition.selection)
    full = kind == "full"
    segments = [
        Segment("reservoir", c, train) for c in training_conditions(task)
    ]
    if full:
        segments += [
            Segment("reservoir", c, train)
            for c in text_first_conditions(task, "training")
        ]
    segments += [
        Segment("selection", c, selection) for c in selection_conditions(task)
    ]
    if full:
        segments += [
            Segment("selection", c, selection)
            for c in text_first_conditions(task, "selection")
        ]
    if kind == "pilot":
        return segments
    test = _pair_examples(partition.test)
    conditions = endpoint_conditions(task) + verbatim_conditions(task)
    if full:
        conditions += text_first_conditions(task, "test")
    segments += [Segment(TEST_BLOCK, c, test) for c in conditions]
    members = set(tail)
    if members:
        segments.append(
            Segment(
                TEST_BLOCK, TAIL, tuple(e for e in test if e.uid in members)
            )
        )
    return segments


def consistency_scorer(
    alphas: tr.Scores, n_renderings: int, device: str = "cpu"
) -> tr.LayerScorer:
    """The layer scorer of V-cons (section 5.4).

    Each layer keeps the `alpha` that R selected and fits the `gamma`
    values given as the grid. Rows are text-major, so rows `i K` to
    `i K + K - 1` are the renderings of text `i`.

    Args:
        alphas: The `alpha` of R at every layer `(L,)`.
        n_renderings: Renderings per text `K`.
        device: Torch device of the fits.

    Returns:
        A layer scorer wrapping `fit_batched_consistency_mlp`, with the
        network settings of R.
    """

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
        rows = np.arange(train_x.shape[1], dtype=np.int64)
        return mr.fit_batched_consistency_mlp(
            train_x,
            labels,
            alphas[layers],
            params,
            text_ids=rows // n_renderings,
            rendering_ids=rows % n_renderings,
            eval_x=eval_x,
            hidden=tr.MLP_HIDDEN,
            dropout=tr.MLP_DROPOUT,
            n_repeats=tr.MLP_REPEATS,
            epochs=tr.MLP_EPOCHS,
            lr=tr.MLP_LR,
            seed=seed,
            per_layer=per_layer,
            device=device,
        )

    return score


class _Rows:
    """A lazy `(L, n, K, w)` array over rows of a task memmap.

    The readers of `text_reader` read one layer chunk at a time, so a chunk
    is gathered from the memmap only when they index the layer axis. A
    tuple index with a full layer slice narrows the texts or renderings
    without reading anything (Ref-clean takes rendering 0).
    """

    ndim = 4

    def __init__(
        self,
        mmap: np.memmap[Any, Any],
        readouts: Sequence[int],
        rows: tr.Indices,
    ) -> None:
        """Keeps the memmap, the readout indices and the row grid `(n, K)`."""
        self._mmap = mmap
        self._readouts = tuple(readouts)
        self._rows = rows
        n_layers, _, _, width = mmap.shape
        self.shape = (n_layers, *rows.shape, width * len(self._readouts))

    def __getitem__(self, key: slice | tuple[slice, ...]) -> Any:
        """Reads a layer chunk, or narrows the texts and renderings."""
        if isinstance(key, tuple):
            layer, *rest = key
            if layer != slice(None) or len(rest) > 2:
                raise IndexError("a lazy view narrows texts and renderings")
            return _Rows(self._mmap, self._readouts, self._rows[tuple(rest)])
        flat = self._rows.ravel()
        chunk = self._mmap[key]
        parts = [
            np.asarray(chunk[:, r][:, flat], dtype=np.float32)
            for r in self._readouts
        ]
        # The gather already copies; one readout needs no concatenation.
        out = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=-1)
        return out.reshape(out.shape[0], *self._rows.shape, out.shape[-1])


class _TaskView:
    """Feature views of one task memmap, by segment keys and texts."""

    def __init__(
        self, features: TaskFeatures, mmap: np.memmap[Any, Any]
    ) -> None:
        """Keeps the layout and indexes the uids of every segment."""
        self.features = features
        self._mmap = mmap
        self._index = {
            key: {uid: start for start, uid in enumerate(uids)}
            for key, uids in features.uids.items()
        }

    def view(
        self, reader: str, keys: Sequence[str], uids: Sequence[str]
    ) -> tr.Features:
        """The `(L, n, K, w)` features of a reader: texts by renderings."""
        rows = np.empty((len(uids), len(keys)), dtype=np.int64)
        for a, key in enumerate(keys):
            start = self.features.rows[key].start
            index = self._index[key]
            rows[:, a] = [start + index[uid] for uid in uids]
        readouts = [
            self.features.readouts.index(r) for r in READER_READOUTS[reader]
        ]
        # The readers accept anything that slices like an array by layers.
        return cast(tr.Features, _Rows(self._mmap, readouts, rows))


@dataclass(frozen=True)
class _Fitted:
    """The scores of one reader on one draw, by text, and its audit.

    Attributes:
        selection: Scores of the selection texts `(n_sel, C)`.
        test: Scores of the test texts `(n_test, C)`; None in the pilot.
        tail: Scores of the tail texts `(n_tail, 1)`, if any.
        audit: The selected parameters, seeds and time of the fit.
    """

    selection: tr.Scores
    test: tr.Scores | None
    tail: tr.Scores | None
    audit: dict[str, Any]


@dataclass(frozen=True)
class _Blocks:
    """The texts and segment keys of one task.

    Attributes:
        reservoir: The reservoir texts by uid.
        selection: The selection texts in pair order.
        test: The test texts in pair order; empty in the pilot.
        tail: The uids of the tail test, in pair order.
        keys: The segment keys of each feature set, in rendering order.
    """

    reservoir: Mapping[str, Example]
    selection: tuple[Example, ...]
    test: tuple[Example, ...]
    tail: tuple[str, ...]
    keys: Mapping[str, tuple[str, ...]]


def _blocks(
    kind: RunKind, partition: I2Partition, tail: Sequence[str]
) -> _Blocks:
    task = partition.task
    test = () if kind == "pilot" else _pair_examples(partition.test)
    members = set(tail)

    def names(conditions: Iterable[Condition], block: str) -> tuple[str, ...]:
        return tuple(f"{block}/{c.name}" for c in conditions)

    return _Blocks(
        reservoir=MappingProxyType(
            {e.uid: e for e in partition.reservoir.examples}
        ),
        selection=_pair_examples(partition.selection),
        test=test,
        tail=tuple(e.uid for e in test if e.uid in members),
        keys=MappingProxyType(
            {
                "train": names(training_conditions(task), "reservoir"),
                "selection": names(selection_conditions(task), "selection"),
                "test": names(
                    endpoint_conditions(task) + verbatim_conditions(task),
                    TEST_BLOCK,
                ),
                "tail": names((TAIL,), TEST_BLOCK),
                "tf_train": names(
                    text_first_conditions(task, "training"), "reservoir"
                ),
                "tf_selection": names(
                    text_first_conditions(task, "selection"), "selection"
                ),
                "tf_test": names(
                    text_first_conditions(task, "test"), TEST_BLOCK
                ),
            }
        ),
    )


def _fit_draw(
    view: _TaskView,
    blocks: _Blocks,
    readers: Sequence[str],
    *,
    task: str,
    size: int,
    draw: int,
    pairs: Sequence[tuple[str, str]],
    layer_chunk: int,
    device: str,
    timings: dict[str, float],
) -> dict[str, _Fitted]:
    """Fits the readers of one draw (sections 5.2 to 5.6)."""
    by_uid = blocks.reservoir
    uids = [uid for pair in pairs for uid in pair]
    labels = np.array([by_uid[u].label for u in uids], dtype=np.int64)
    pair_ids = np.repeat(np.arange(len(pairs), dtype=np.int64), 2)
    texts = [by_uid[u].text for u in uids]
    sel_uids = [e.uid for e in blocks.selection]
    sel_labels = np.array([e.label for e in blocks.selection], np.int64)
    test_uids = [e.uid for e in blocks.test]
    n_renderings = len(blocks.keys["train"])

    def seed(component: str) -> int:
        return tr.component_seed(task, size, draw, component)

    def standard(reader: str) -> tuple[tr.Features, tr.Features, list[Any]]:
        reports: list[tr.Features] = []
        if test_uids:
            reports.append(view.view(reader, blocks.keys["test"], test_uids))
            if blocks.tail:
                reports.append(
                    view.view(reader, blocks.keys["tail"], blocks.tail)
                )
        return (
            view.view(reader, blocks.keys["train"], uids),
            view.view(reader, blocks.keys["selection"], sel_uids),
            reports,
        )

    out: dict[str, _Fitted] = {}
    for reader in readers:
        start = time.perf_counter()
        train, select, reports = standard(reader)
        audit: dict[str, Any] = {}
        result: tr.StackedFit | tr.BestLayerFit
        if reader in _BEST_LAYER:
            fit = (
                tr.fit_ref_clean if reader == "Ref-clean" else tr.fit_best_layer
            )
            result = fit(
                train,
                labels,
                select,
                sel_labels,
                reports=reports,
                layer_chunk=layer_chunk,
                device=device,
            )
            audit = {
                "layer": view.features.layers[result.layer],
                "alpha": result.alpha,
            }
        else:
            kwargs: dict[str, Any] = {}
            fit_labels, select_labels = labels, sel_labels
            if reader == "V-text3":
                kwargs["block_widths"] = (view.features.shape[3],) * 3
            elif reader == "V-cons":
                r_fit = out["R"].audit["layer_params"]
                kwargs["scorer"] = consistency_scorer(
                    np.asarray(r_fit), n_renderings, device
                )
                kwargs["grid"] = tr.GAMMAS
            elif reader == SHUFFLED:
                # As in M5, both the training and the selection labels.
                label_seeds = {
                    "training": seed(tr.SHUFFLE_COMPONENT),
                    "selection": seed(SELECTION_SHUFFLE_COMPONENT),
                }
                fit_labels = tr.shuffled_labels(
                    labels, pair_ids, seed=label_seeds["training"]
                )
                select_labels = tr.shuffled_labels(
                    sel_labels,
                    np.repeat(np.arange(len(sel_labels) // 2), 2),
                    seed=label_seeds["selection"],
                )
                audit["label_seeds"] = label_seeds
            elif reader == TEXT_FIRST:
                train = view.view(reader, blocks.keys["tf_train"], uids)
                select = view.view(
                    reader, blocks.keys["tf_selection"], sel_uids
                )
                reports = [view.view(reader, blocks.keys["tf_test"], test_uids)]
            result = tr.fit_stacked(
                train,
                fit_labels,
                pair_ids,
                texts,
                select,
                select_labels,
                reports=reports,
                seed=seed(reader),
                fold_seed=seed(tr.FOLDS_COMPONENT),
                layer_chunk=layer_chunk,
                device=device,
                **kwargs,
            )
            audit = {
                **audit,
                "aggregator_alpha": result.aggregator_alpha,
                "seed": seed(reader),
                "fold_seed": seed(tr.FOLDS_COMPONENT),
            }
        elapsed = time.perf_counter() - start
        timings[reader] = timings.get(reader, 0.0) + elapsed
        reports_out = list(result.report_scores)
        out[reader] = _Fitted(
            selection=result.select_scores,
            test=reports_out[0] if reports_out else None,
            tail=reports_out[1] if len(reports_out) > 1 else None,
            audit={
                **audit,
                "criterion": result.criterion,
                "layer_params": result.layer_params,
                "layer_criteria": result.layer_criteria,
                "elapsed_s": elapsed,
            },
        )
    return out


class _Peaks:
    """Peak GPU memory per phase, as in the summary of M5."""

    def __init__(self) -> None:
        """Starts with no reading."""
        self._peaks: dict[str, int | None] = {"extract": None, "fit": None}

    @staticmethod
    def _cuda() -> bool:
        return bool(
            torch.cuda.is_available() and torch.cuda.is_initialized()  # type: ignore[no-untyped-call]
        )

    def start(self) -> None:
        """Resets the CUDA peak statistics, once CUDA is in use."""
        if self._cuda():
            torch.cuda.reset_peak_memory_stats()

    def stop(self, phase: str) -> None:
        """Keeps the largest peak of a phase."""
        if self._cuda():
            value = int(torch.cuda.max_memory_allocated())
            previous = self._peaks[phase]
            self._peaks[phase] = (
                value if previous is None else max(previous, value)
            )

    def as_dict(self) -> dict[str, dict[str, int | None]]:
        """The peaks by phase."""
        return {
            phase: {"gpu_max_allocated_bytes": value}
            for phase, value in self._peaks.items()
        }


def _by_pair(scores: tr.Scores) -> tr.Scores:
    """Reshapes text scores `(2 n, ...)` in pair order to `(n, 2, ...)`."""
    return scores.reshape(len(scores) // 2, 2, *scores.shape[1:])


def _score_arrays(
    blocks: _Blocks, fitted: Mapping[int, Sequence[Mapping[str, _Fitted]]]
) -> dict[str, np.ndarray[Any, Any]]:
    """The arrays of `scores_<task>.npz`; see `run` for the layout."""
    sel = [e.uid for e in blocks.selection]
    arrays: dict[str, np.ndarray[Any, Any]] = {
        "selection_pairs": np.array(sel, dtype=str).reshape(-1, 2)
    }
    test = [e.uid for e in blocks.test]
    members = np.isin(np.array(test, dtype=str), np.array(blocks.tail, str))
    if test:
        arrays["test_pairs"] = np.array(test, dtype=str).reshape(-1, 2)
        arrays["tail_members"] = members.reshape(-1, 2)
    for size, per_draw in fitted.items():
        readers = dict.fromkeys(r for d in per_draw for r in d)
        for reader in readers:
            entries = [d[reader] for d in per_draw if reader in d]
            arrays[f"selection.{size}.{reader}"] = np.stack(
                [_by_pair(e.selection) for e in entries]
            )
            if entries[0].test is not None:
                arrays[f"test.{size}.{reader}"] = np.stack(
                    [_by_pair(cast(tr.Scores, e.test)) for e in entries]
                )
            if entries[0].tail is not None:
                tails = np.full((len(entries), len(test)), np.nan)
                for k, entry in enumerate(entries):
                    tails[k, members] = cast(tr.Scores, entry.tail)[:, 0]
                arrays[f"tail.{size}.{reader}"] = tails.reshape(
                    len(entries), -1, 2
                )
    return arrays


def _numerical_summary(report: NumericalReport | None) -> dict[str, Any] | None:
    if report is None:
        return None
    return {
        "max_ratio": report.max_ratio,
        "max_abs_diff": report.max_abs_diff,
        "worst": asdict(report.worst),
    }


def _conditions(task: str) -> dict[str, list[str]]:
    """The condition names along the last axis of each kind of array."""

    def names(conditions: Iterable[Condition]) -> list[str]:
        return [c.name for c in conditions]

    return {
        "test": names(endpoint_conditions(task) + verbatim_conditions(task)),
        "selection": names(selection_conditions(task)),
        "clean": [Condition("selection").name],
        TEXT_FIRST: names(text_first_conditions(task, "test")),
        "text-first-selection": names(text_first_conditions(task, "selection")),
    }


def _reader_conditions(reader: str) -> dict[str, str]:
    """Which list of `_conditions` names the test and selection axes."""
    if reader == TEXT_FIRST:
        return {"test": TEXT_FIRST, "selection": "text-first-selection"}
    if reader == "Ref-clean":
        return {"test": "test", "selection": "clean"}
    return {"test": "test", "selection": "selection"}


def _text_first_record(
    kind: RunKind, loaded: LoadedModel, part: I2Partition, chat: ChatFormat
) -> dict[str, Any]:
    """The text-first token comparison of a full run, for `checks.json`."""
    if kind != "full":
        return {}
    report = text_first_tokens(loaded, part.task, part.test.examples, chat)
    return {"text_first_tokens": asdict(report)}


def _prepare(run_dir: RunDir, config: Config, kind: RunKind) -> None:
    """Stage prepare: partitions, draws and tokenization checks on CPU.

    It only tokenizes, so the model is built without its weights.
    """
    sources = load_sources()
    partitions = _partitions(sources)
    run_dir.write_json("partitions", _partition_record(partitions, sources))
    loaded = load_weightless_model(config.model)
    chat = i1.chat_format(loaded)
    checks = {}
    for task, part in partitions.items():
        tail = tail_membership(loaded, task, part.test.examples, chat)
        segments = task_segments(kind, part, part.reservoir.pairs, tail.members)
        checks[task] = {
            "tail": asdict(tail),
            "binding_checked": check_binding(
                loaded,
                task,
                segments,
                chat,
                deviation_path=run_dir.path / DEVIATION_FILE,
            ),
            **_text_first_record(kind, loaded, part, chat),
        }
    run_dir.write_json("checks", checks)


def _fit_task(
    view: _TaskView,
    blocks: _Blocks,
    task: str,
    task_draws: Mapping[int, Sequence[Sequence[tuple[str, str]]]],
    readers: Sequence[str],
    config: Config,
    device: str,
    timings: dict[str, float],
) -> dict[int, list[dict[str, _Fitted]]]:
    """Fits every draw of a task; the shuffled control at the first size."""
    first = min(task_draws)
    return {
        size: [
            _fit_draw(
                view,
                blocks,
                [
                    r
                    for r in readers
                    if r != SHUFFLED or (size == first and draw == 0)
                ],
                task=task,
                size=size,
                draw=draw,
                pairs=pairs,
                layer_chunk=config.layer_chunk,
                device=device,
                timings=timings,
            )
            for draw, pairs in enumerate(per_size)
        ]
        for size, per_size in task_draws.items()
    }


def _fit_stage(
    run_dir: RunDir, config: Config, kind: RunKind, cuda: str | None
) -> None:
    """Stages pilot and fit, in the order of M5.

    Per task: the model is loaded, the tokenization check runs, one float32
    memmap is written and the numerical check runs (`extract_task`), and
    the model is freed. Every task passes both checks before the first fit,
    so a stop leaves no fit and no score of any task (section 6.1). Then
    each task is fitted and its memmap deleted after its fits.
    """
    t_start = time.perf_counter()
    sources = load_sources()
    partitions = _partitions(sources)
    run_dir.write_json("partitions", _partition_record(partitions, sources))
    readers = readers_of(kind)
    readouts = readouts_of(readers)
    tasks = (PILOT_TASK,) if kind == "pilot" else TASKS
    device = config.fit_device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    timings: dict[str, Any] = {"partitions_s": time.perf_counter() - t_start}
    by_reader: dict[str, float] = {}
    peaks = _Peaks()
    checks: dict[str, Any] = {}
    sizes: dict[str, list[list[int]]] = {}
    with tempfile.TemporaryDirectory(
        prefix="i2_cache_", ignore_cleanup_errors=True
    ) as scratch:
        extracted = []
        for task in tasks:
            part = partitions[task]
            plan = ((PILOT_PAIRS, 1),) if kind == "pilot" else DRAW_SIZES[task]
            task_draws = draws(part, sizes=plan)
            sizes[task] = [[n, len(d)] for n, d in task_draws.items()]
            used = {
                pair for per in task_draws.values() for d in per for pair in d
            }
            t_task = time.perf_counter()
            peaks.start()
            loaded = load_reader_model(config.model)
            chat = i1.chat_format(loaded)
            tail = (
                None
                if kind == "pilot"
                else tail_membership(loaded, task, part.test.examples, chat)
            )
            members = tail.members if tail is not None else ()
            text_first = _text_first_record(kind, loaded, part, chat)
            features = extract_task(
                loaded,
                task,
                task_segments(
                    kind,
                    part,
                    [p for p in part.reservoir.pairs if p in used],
                    members,
                ),
                chat,
                Path(scratch) / f"{task}.f32",
                deviation_path=run_dir.path / DEVIATION_FILE,
                batch_size=config.batch_size,
                readouts=readouts,
            )
            del loaded
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            peaks.stop("extract")
            timings[f"extract_{task}_s"] = time.perf_counter() - t_task
            checks[task] = {
                "tail": None if tail is None else asdict(tail),
                "binding_checked": features.binding_checked,
                "numerical": _numerical_summary(features.numerical),
                "shifts": (
                    []
                    if features.numerical is None
                    else [asdict(s) for s in features.numerical.shifts]
                ),
                **text_first,
            }
            extracted.append((task, part, task_draws, members, features))

        for task, part, task_draws, members, features in extracted:
            t_fit = time.perf_counter()
            peaks.start()
            blocks = _blocks(kind, part, members)
            mmap = open_features(features)
            try:
                fitted = _fit_task(
                    _TaskView(features, mmap),
                    blocks,
                    task,
                    task_draws,
                    readers,
                    config,
                    device,
                    by_reader,
                )
            finally:
                mr.close_memmap(mmap)
                del mmap
                features.mmap_path.unlink(missing_ok=True)
            peaks.stop("fit")
            timings[f"fit_{task}_s"] = time.perf_counter() - t_fit
            run_dir.write_arrays(
                f"scores_{task}", **_score_arrays(blocks, fitted)
            )
            run_dir.write_json(
                f"fits_{task}",
                {
                    str(size): {
                        str(draw): {r: f.audit for r, f in entry.items()}
                        for draw, entry in enumerate(per_size)
                    }
                    for size, per_size in fitted.items()
                },
            )
    timings["fit_s_by_reader"] = by_reader
    timings["total_s"] = time.perf_counter() - t_start
    run_dir.write_json("checks", checks)
    run_dir.write_json(
        "scores",
        {
            "array_names": "<block>.<size>.<reader>, block one of "
            f"{list(SCORE_BLOCKS)}",
            "readers": list(readers),
            "sizes": sizes,
            "conditions": {task: _conditions(task) for task in tasks},
            "reader_conditions": {r: _reader_conditions(r) for r in readers},
        },
    )
    run_dir.write_json(
        "summary",
        {
            "stage": config.stage,
            "run_kind": kind,
            "model": config.model,
            "tasks": list(tasks),
            "readers": list(readers),
            "readouts": list(readouts),
            "sizes": sizes,
            "commit": run_dir.meta.get("git_sha"),
            "cuda_device": cuda,
            "fit_device": device,
            "batch_size": config.batch_size,
            "layer_chunk": config.layer_chunk,
            "timings": timings,
            "peak_memory": peaks.as_dict(),
            "binding_checked": {
                t: c["binding_checked"] for t, c in checks.items()
            },
            "numerical": {t: c["numerical"] for t, c in checks.items()},
        },
    )


# Section 6: the analysis of one stage, on CPU, from the score files of the
# fit runs of its two checkpoints.
STAGE_CHECKPOINTS: Mapping[str, tuple[str, str]] = MappingProxyType(
    {
        "A": ("qwen3-0.6b-base", "qwen3-0.6b"),
        "B": ("qwen3-1.7b-base", "qwen3-1.7b"),
    }
)
# Where git looks for the commits of the fit runs and of the analysis, and
# the paths, from the top of the repository, that hold the code of a result.
SOURCE_DIR = Path(__file__).resolve().parent
CODE_PATHS = ("src", "pyproject.toml", "uv.lock")
ENDPOINT_COUNTS: Mapping[str, int] = MappingProxyType(
    {"sentiment": 14, "truth_negations": 14, "utility": 11}
)
# The size of rank 0 is 512 and that of rank 1 is `N_max`, the confirmatory
# size (section 6.1); the pair counts differ by task.
SIZE_LABELS = ("512", "N_max")
CONFIRMATORY = "N_max"
TAIL_READERS = ("R", "LS", "Ref", "V-mean", "V-max", "V-text3")
# Readers of text tokens: a `post` decoy cannot move their scores (6.1).
TEXT_TOKEN_READERS = ("R", "LS", *VARIANTS, SHUFFLED)
POOLED = "pooled"
# The reader each delta of section 6.1 compares R with.
DELTA_AGAINST: Mapping[str, str] = MappingProxyType(
    {
        "delta_0": trs.REFERENCE_CLEAN,
        "delta_1": trs.REFERENCE,
        "delta_2": trs.LOGISTIC,
    }
)
OUTCOME_ROWS: Mapping[str, tuple[str, str]] = MappingProxyType(
    {
        trs.NEW_READER: (
            "precondition, H1 and H2 hold",
            "a new reader: over a logistic regression on the same token, a"
            " reliable gain whose estimate is at least 2 points",
        ),
        trs.ANALYSIS: (
            "precondition and H1 hold, H2 fails",
            "an analysis result (the gain comes from where the reader reads),"
            " not a new reader",
        ),
        trs.NEGATIVE: ("H1 fails", "a negative result, reported as such"),
        trs.NO_CLAIM: (
            "the precondition fails",
            "no positive claim; the gain on the worst condition is reported"
            " with its cost on original prompts, case by case",
        ),
    }
)
R7_NOTE = (
    "R7 exception: R7 scored every statement of the truth source, the test"
    " block included (section 3.2)"
)
STUDY_NOTE = (
    "a statement about the study needs the same outcome in both stages"
    " (section 6.4)"
)
DECISION_COLUMNS = (
    "size",
    "confirmatory",
    "rule",
    "estimate",
    "low",
    "high",
    "tested",
    "passed",
    "outcome",
)
CASE_COLUMNS = (
    "model",
    "task",
    "size",
    "size_label",
    "delta_0",
    "delta_0_low",
    "delta_0_high",
    "no_loss",
    "delta_1",
    "delta_1_low",
    "delta_1_high",
    "p_value_1",
    "holm_p_value_1",
    "holm_reject_1",
    "delta_2",
    "delta_2_low",
    "delta_2_high",
    "p_value_2",
    "holm_p_value_2",
    "holm_reject_2",
    "reaches_margin",
    "note",
)
TABLE_COLUMNS = (
    "model",
    "task",
    "size",
    "size_label",
    "reader",
    "condition",
    "endpoint",
    "draws",
    "auroc",
    "auroc_low",
    "auroc_high",
    "pair_accuracy",
    "pair_accuracy_low",
    "pair_accuracy_high",
    "note",
)
COMPARISON_COLUMNS = (
    "kind",
    "statistic",
    "model",
    "task",
    "size",
    "size_label",
    "reader",
    "against",
    "condition",
    "estimate",
    "low",
    "high",
    "excluded",
    "note",
)

Row = dict[str, Any]
Arrays = Mapping[str, np.ndarray[Any, Any]]


def outcome_record(precondition: bool, verdict: trs.Verdict) -> dict[str, Any]:
    """The row of the table of section 1.3 that a stage decision reaches.

    Args:
        precondition: Whether the precondition of section 6.3 holds.
        verdict: The ordered decision of section 6.4.

    Returns:
        The tests, the outcome, the row of section 1.3 and its statement.
    """
    row, statement = OUTCOME_ROWS[verdict.outcome]
    return {
        "precondition": precondition,
        "comparison_1": verdict.comparison_1,
        "comparison_2": verdict.comparison_2,
        "outcome": verdict.outcome,
        "row": row,
        "statement": statement,
    }


def endpoint_names(task: str) -> list[str]:
    """The endpoint conditions of a task, checked against section 4.4.

    Args:
        task: One of `TASKS`.

    Returns:
        The condition names of `endpoint_conditions`.

    Raises:
        ValueError: If there are not 14 conditions (11 in utility).
    """
    names = [c.name for c in endpoint_conditions(task)]
    if len(names) != ENDPOINT_COUNTS[task]:
        raise ValueError(
            f"{task} has {len(names)} endpoint conditions; section 4.4 has"
            f" {ENDPOINT_COUNTS[task]} (14, 11 in utility)"
        )
    return names


def _open_fit_run(path: str, role: str) -> RunDir:
    """Opens a finished I2 fit run given as `base_run` or `post_run`."""
    if not path:
        raise ValueError(f"the analysis needs {role}=<run dir of a fit run>")
    run = RunDir.open(Path(path).resolve())
    settings = run.config
    if settings.get("experiment") != "i2" or settings.get("stage") != "fit":
        raise ValueError(f"{role} must be an I2 fit run, got {run.path}")
    if run.meta.get("finished_at") is None:
        raise ValueError(
            f"{role} {run.path} did not finish (finished_at is missing)"
        )
    if settings.get("seed") != 0:
        raise ValueError(f"{role} {run.path} is not at seed 0 (section 10)")
    return run


def check_inputs(base: RunDir, post: RunDir) -> str:
    """Checks that two fit runs form one stage and returns its name.

    Args:
        base: The fit run of the base checkpoint.
        post: The fit run of the post-trained checkpoint.

    Returns:
        "A" or "B".

    Raises:
        ValueError: If the runs are not the base and post-trained
            checkpoints of one stage (section 2.1), come from different or
            unknown commits (section 10), or hold different partitions.
    """
    models = (base.config.get("model"), post.config.get("model"))
    stage = next(
        (s for s, pair in STAGE_CHECKPOINTS.items() if pair == models), None
    )
    if stage is None:
        raise ValueError(
            "base_run and post_run must be the base and the post-trained"
            f" checkpoint of one stage, {dict(STAGE_CHECKPOINTS)}; got"
            f" {models}"
        )
    commits = (base.meta.get("git_sha"), post.meta.get("git_sha"))
    if commits[0] != commits[1] or commits[0] is None:
        raise ValueError(
            f"the fit runs come from different commits {commits}; section 10"
            " runs every checkpoint from one commit"
        )
    if base.read_json("partitions") != post.read_json("partitions"):
        raise ValueError(
            "the fit runs have different partitions (sections 3.2 and 3.3)"
        )
    return stage


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    """Runs git in `SOURCE_DIR`."""
    try:
        return subprocess.run(
            ["git", "--no-optional-locks", *args],
            cwd=SOURCE_DIR,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError(f"git cannot run in {SOURCE_DIR}: {error}") from error


def check_code(fit_commit: str, analysis_commit: str | None) -> None:
    """Checks that the analysis runs the code of the fits (section 10).

    The commits may differ only when git shows no change between them in
    `CODE_PATHS`, so results committed after the fits pass.

    Args:
        fit_commit: The commit of the two fit runs.
        analysis_commit: The commit of the analysis run.

    Raises:
        ValueError: If the analysis commit is unknown, a commit is not in
            the local repository, or the code changed between the commits.
    """
    if analysis_commit is None:
        raise ValueError("the analysis commit is unknown (section 10)")
    if fit_commit == analysis_commit:
        return
    for role, commit in (("fit", fit_commit), ("analysis", analysis_commit)):
        if _git("cat-file", "-e", f"{commit}^{{commit}}").returncode != 0:
            raise ValueError(
                f"the {role} commit {commit} is not in the local repository"
                f" of {SOURCE_DIR}; fetch it or run the analysis at the fit"
                " commit (section 10)"
            )
    paths = [f":(top){path}" for path in CODE_PATHS]
    diff = _git(
        "diff", "--name-only", fit_commit, analysis_commit, "--", *paths
    )
    if diff.returncode != 0:
        raise ValueError(
            f"git cannot compare {fit_commit} and {analysis_commit}:"
            f" {diff.stderr.strip()}"
        )
    changed = diff.stdout.split()
    if changed:
        raise ValueError(
            f"the code changed between the fit commit {fit_commit} and the"
            f" analysis commit {analysis_commit} in {changed}; section 10 runs"
            " every stage from one commit, so run the analysis at the fit"
            " commit"
        )


@dataclass(frozen=True, eq=False)
class _FitRun:
    """The scores of one finished fit run.

    Attributes:
        model: The checkpoint key.
        kind: "full" or "reduced".
        readers: The readers it fitted.
        index: The payload of `scores.json`.
        checks: The payload of `checks.json`.
        arrays: Task to the arrays of `scores_<task>.npz`.
    """

    model: str
    kind: RunKind
    readers: tuple[str, ...]
    index: Mapping[str, Any]
    checks: Mapping[str, Any]
    arrays: Mapping[str, Arrays]

    @property
    def standard(self) -> tuple[str, ...]:
        """The readers of the standard layout with every draw."""
        return tuple(r for r in self.readers if r not in (TEXT_FIRST, SHUFFLED))

    def test(self, task: str, size: int, reader: str) -> tr.Scores:
        """The test scores `(draws, pairs, 2, C)` of a reader."""
        return np.asarray(
            self.arrays[task][f"test.{size}.{reader}"], dtype=np.float64
        )

    def column(self, task: str, condition: str) -> int:
        """The index of a condition on the test axis of standard readers."""
        return int(self.index["conditions"][task]["test"].index(condition))


def _check_fit_task(
    fit: _FitRun, task: str, arrays: Arrays, declared: Mapping[str, Any]
) -> None:
    """Refuses scores of a task with a missing condition, size or array.

    `test_pairs` and `selection_pairs` must hold, in order, the pairs of
    the test and selection blocks that the partition record of the fit
    run declares. Every array must hold the declared draws (one for the
    shuffled control), those pairs and the conditions of `scores.json`.
    The tail arrays are needed only when a test text is in the tail test;
    without one, the writer stores none and the tail test is reported as
    unavailable (section 9).

    Args:
        fit: The fit run.
        task: The task.
        arrays: The arrays of `scores_<task>.npz`.
        declared: The entry of the task in the `partitions.json` of the
            fit run.

    Raises:
        ValueError: On any missing or mismatched part.
    """
    where = f"{fit.model} {task}"
    want = [[n, d] for n, d in DRAW_SIZES[task]]
    got = fit.index["sizes"].get(task)
    if got != want:
        raise ValueError(f"{where}: the sizes {got} differ from {want} (3.3)")
    names = fit.index["conditions"][task]
    wanted = endpoint_names(task) + [c.name for c in verbatim_conditions(task)]
    missing = [c for c in wanted if c not in names["test"]]
    if fit.kind == "full":
        text_first = [c.name for c in text_first_conditions(task, "test")]
        missing += [c for c in text_first if c not in names[TEXT_FIRST]]
    if missing:
        raise ValueError(f"{where}: the scores lack the conditions {missing}")
    uids = ["test_pairs", "selection_pairs", "tail_members"]
    absent = [key for key in uids if key not in arrays]
    if absent:
        raise ValueError(f"{where}: the score file lacks {absent}")
    for block in ("test", "selection"):
        key = f"{block}_pairs"
        want = declared["blocks"][block]["pairs"]
        stored = np.asarray(arrays[key], dtype=str)
        if stored.tolist() != want:
            raise ValueError(
                f"{where}: {key} holds {len(stored)} pairs that differ from"
                f" the {len(want)} {block} pairs partitions.json declares, in"
                " order (sections 3.2 and 3.3)"
            )
    n_test, n_sel = len(arrays["test_pairs"]), len(arrays["selection_pairs"])
    shapes: dict[str, tuple[int, ...]] = {
        "test_pairs": (n_test, 2),
        "selection_pairs": (n_sel, 2),
        "tail_members": (n_test, 2),
    }
    tail = bool(np.asarray(arrays["tail_members"]).any())
    first = DRAW_SIZES[task][0][0]
    for size, n_draws in DRAW_SIZES[task]:
        for reader in fit.readers:
            if reader == SHUFFLED and size != first:
                continue
            draws_ = 1 if reader == SHUFFLED else n_draws
            axes = _reader_conditions(reader)
            shapes[f"test.{size}.{reader}"] = (
                draws_,
                n_test,
                2,
                len(names[axes["test"]]),
            )
            shapes[f"selection.{size}.{reader}"] = (
                draws_,
                n_sel,
                2,
                len(names[axes["selection"]]),
            )
            if reader != TEXT_FIRST and tail:
                shapes[f"tail.{size}.{reader}"] = (draws_, n_test, 2)
    absent = [key for key in shapes if key not in arrays]
    if absent:
        raise ValueError(f"{where}: the score file lacks {absent}")
    wrong = [
        f"{key} has shape {arrays[key].shape}, not {shape}"
        for key, shape in shapes.items()
        if arrays[key].shape != shape
    ]
    if wrong:
        raise ValueError(
            f"{where}: {'; '.join(wrong)} (draws, pairs, 2 and the"
            " conditions of scores.json; sections 3.3 and 4.4)"
        )


def _read_fit_run(run: RunDir) -> _FitRun:
    """Reads the scores of a fit run and refuses a missing part."""
    model = str(run.config["model"])
    kind = run_kind(model, "fit")
    readers = readers_of(kind)
    index = cast(dict[str, Any], run.read_json("scores"))
    if tuple(index.get("readers", ())) != readers:
        raise ValueError(
            f"{model}: the readers {index.get('readers')} differ from the"
            f" {list(readers)} of a {kind} run (section 2.2)"
        )
    fit = _FitRun(
        model=model,
        kind=kind,
        readers=readers,
        index=index,
        checks=cast(dict[str, Any], run.read_json("checks")),
        arrays={t: run.read_arrays(f"scores_{t}") for t in TASKS},
    )
    partitions = cast(dict[str, Any], run.read_json("partitions"))
    for task in TASKS:
        _check_fit_task(fit, task, fit.arrays[task], partitions[task])
    return fit


def _units(base: RunDir, fits: Sequence[_FitRun]) -> dict[str, trs.Units]:
    """The units of each test block, after checking the pairs agree."""
    partitions = cast(dict[str, Any], base.read_json("partitions"))
    units: dict[str, trs.Units] = {}
    for task in TASKS:
        pairs = [fit.arrays[task]["test_pairs"] for fit in fits]
        if not np.array_equal(pairs[0], pairs[1]):
            raise ValueError(f"the fit runs score different {task} test pairs")
        units[task] = trs.Units.from_keys(partitions[task]["test_units"])
        if units[task].n_pairs != len(pairs[0]):
            raise ValueError(f"the {task} units do not fit its test pairs")
    return units


def _cell(
    scores: tr.Scores, weights: invariance_stats.IntArray
) -> tuple[Any, Any]:
    """AUROC and pair accuracy of `(draws, pairs, 2)` scores with intervals."""
    ones = np.ones((1, scores.shape[1]), dtype=np.int64)
    return (
        trs.estimate(
            invariance_stats.resampled_auroc(scores, ones)[0],
            invariance_stats.resampled_auroc(scores, weights),
        ),
        trs.estimate(
            invariance_stats.resampled_pair_accuracy(scores, ones)[0],
            invariance_stats.resampled_pair_accuracy(scores, weights),
        ),
    )


def _auroc_contrast(
    first: tr.Scores, second: tr.Scores, weights: invariance_stats.IntArray
) -> invariance_stats.Estimate:
    """`A(first) - A(second)` of `(draws, pairs, 2)` scores, same resamples."""
    ones = np.ones((1, first.shape[1]), dtype=np.int64)
    return trs.estimate(
        invariance_stats.resampled_auroc(first, ones)[0]
        - invariance_stats.resampled_auroc(second, ones)[0],
        invariance_stats.resampled_auroc(first, weights)
        - invariance_stats.resampled_auroc(second, weights),
    )


def _note(task: str, *more: str) -> str:
    """The notes of a row: the R7 exception on every truth result."""
    notes = [R7_NOTE] if task == "truth_negations" else []
    return "; ".join([*notes, *more])


class _Stage:
    """The analysis of one stage at one size (sections 6.1 to 6.6)."""

    def __init__(
        self,
        fits: Sequence[_FitRun],
        units: Mapping[str, trs.Units],
        weights: Mapping[str, invariance_stats.IntArray],
        rank: int,
    ) -> None:
        """Runs the decision of the stage at the size of a rank.

        Only `N_max` enters a rule (section 6.1), so the verdict of section
        6.4 is applied at `N_max` alone; at 512 pairs it is None.

        Args:
            fits: The base and the post-trained fit runs.
            units: The units of each test block.
            weights: The shared resample set of each task.
            rank: 0 for 512 pairs, 1 for `N_max`.
        """
        self.fits = fits
        self.units = units
        self.weights = weights
        self.label = SIZE_LABELS[rank]
        self.size: dict[str, int] = {t: DRAW_SIZES[t][rank][0] for t in TASKS}
        self.decision = self._stage_test(self._endpoint)
        self.verdict = (
            self.decision.verdict() if self.label == CONFIRMATORY else None
        )
        self.tests = {(t.checkpoint, t.task): t for t in self.decision.cases}

    def _endpoint(self, fit: _FitRun, task: str, reader: str) -> tr.Scores:
        """Test scores of a reader on the endpoint conditions."""
        test = fit.test(task, self.size[task], reader)
        return test[..., [fit.column(task, c) for c in endpoint_names(task)]]

    def _ensemble(self, fit: _FitRun, task: str, reader: str) -> tr.Scores:
        """The draw ensemble of 6.6, per endpoint condition."""
        selection = np.asarray(
            fit.arrays[task][f"selection.{self.size[task]}.{reader}"],
            dtype=np.float64,
        )
        selection = selection.reshape(len(selection), -1)
        test = self._endpoint(fit, task, reader)
        return np.stack(
            [
                trs.draw_ensemble(test[..., c], selection)
                for c in range(test.shape[-1])
            ],
            axis=-1,
        )

    def _stage_test(
        self,
        scores: Callable[[_FitRun, str, str], tr.Scores],
        units: Mapping[str, trs.Units] | None = None,
    ) -> trs.StageDecision:
        """Runs `stage_test` on the scores that `scores` gives per reader."""
        units = units or self.units
        cases = []
        for fit in self.fits:
            for task in TASKS:
                values = {r: scores(fit, task, r) for r in fit.standard}
                cases.append(
                    trs.Case(
                        fit.model,
                        invariance_stats.TaskScores(
                            task,
                            {
                                r: {
                                    c: v[..., i]
                                    for i, c in enumerate(endpoint_names(task))
                                }
                                for r, v in values.items()
                            },
                        ),
                        units[task],
                    )
                )
        return trs.stage_test(cases)

    def _row(self, task: str, **values: Any) -> Row:
        pooled = task == POOLED
        return {
            "task": task,
            "size": None if pooled else self.size[task],
            "size_label": self.label,
            "note": "" if pooled else _note(task),
            **values,
        }

    def decision_rows(self) -> list[Row]:
        """The three ordered rules of section 6.4 at this size.

        Only `N_max` enters a rule (section 6.1): at 512 pairs the rows hold
        the estimates and intervals, with no test, pass or outcome.
        """
        d, verdict = self.decision, self.verdict
        rule = verdict is not None
        common = {
            "size": self.label,
            "confirmatory": rule,
            "outcome": verdict.outcome if verdict else None,
        }
        lows = [t.delta_0.interval[0] for t in d.cases]
        rows = [
            {
                **common,
                "rule": "precondition",
                "estimate": None,
                "low": min(lows),
                "high": None,
                "tested": True if rule else None,
                "passed": d.precondition if rule else None,
            }
        ]
        passes = (
            (verdict.comparison_1, verdict.comparison_2)
            if verdict
            else (None, None)
        )
        for name, pooled, passed in (
            ("comparison_1", d.comparison_1, passes[0]),
            ("comparison_2", d.comparison_2, passes[1]),
        ):
            rows.append(
                {
                    **common,
                    "rule": name,
                    "estimate": pooled.estimate,
                    "low": pooled.interval[0],
                    "high": pooled.interval[1],
                    "tested": passed is not None if rule else None,
                    "passed": passed if rule else None,
                }
            )
        return rows

    def case_rows(self) -> list[Row]:
        """The per-case table of sections 6.3 and 6.5."""
        d = self.decision
        rows = []
        for i, t in enumerate(d.cases):
            values: Row = {"model": t.checkpoint}
            for k, delta in enumerate((t.delta_0, t.delta_1, t.delta_2)):
                values[f"delta_{k}"] = delta.estimate
                values[f"delta_{k}_low"] = delta.interval[0]
                values[f"delta_{k}_high"] = delta.interval[1]
            for k, p, holm in (
                (1, t.p_value_1, d.holm_p_value_1[i]),
                (2, t.p_value_2, d.holm_p_value_2[i]),
            ):
                values[f"p_value_{k}"] = p
                values[f"holm_p_value_{k}"] = holm
                values[f"holm_reject_{k}"] = holm < invariance_stats.ALPHA
            values["no_loss"] = t.no_loss
            values["reaches_margin"] = t.reaches_margin
            rows.append(self._row(t.task, **values))
        return rows

    def table_rows(self) -> list[Row]:
        """Every condition's AUROC and pair accuracy (section 6.6)."""
        rows = []
        for fit in self.fits:
            for task in TASKS:
                t = self.tests[(fit.model, task)]
                for reader in t.readers:
                    for condition in t.conditions:
                        rows.append(
                            self._cell_row(
                                fit.model,
                                task,
                                reader,
                                condition,
                                self._endpoint(fit, task, reader).shape[0],
                                t.auroc_estimate(reader, condition),
                                t.pair_accuracy_estimate(reader, condition),
                            )
                        )
                rows += self._extra_cells(fit, task)
        return rows

    def _extra_cells(self, fit: _FitRun, task: str) -> list[Row]:
        """Cells outside the endpoint: the verbatim decoy and the controls."""
        size, weights = self.size[task], self.weights[task]
        names = fit.index["conditions"][task]
        cells = [
            (reader, condition, fit.column(task, condition))
            for reader in fit.standard
            for condition in names["test"]
            if condition not in endpoint_names(task)
        ]
        if SHUFFLED in fit.readers and size == DRAW_SIZES[task][0][0]:
            cells += [
                (SHUFFLED, condition, i)
                for i, condition in enumerate(names["test"])
            ]
        if TEXT_FIRST in fit.readers:
            cells += [
                (TEXT_FIRST, condition, i)
                for i, condition in enumerate(names[TEXT_FIRST])
            ]
        rows = []
        for reader, condition, column in cells:
            scores = fit.test(task, size, reader)[..., column]
            rows.append(
                self._cell_row(
                    fit.model,
                    task,
                    reader,
                    condition,
                    len(scores),
                    *_cell(scores, weights),
                )
            )
        return rows

    def _cell_row(
        self,
        model: str,
        task: str,
        reader: str,
        condition: str,
        draws: int,
        auroc: invariance_stats.Estimate,
        accuracy: invariance_stats.Estimate,
    ) -> Row:
        return self._row(
            task,
            model=model,
            reader=reader,
            condition=condition,
            endpoint=reader != TEXT_FIRST and condition in endpoint_names(task),
            draws=draws,
            auroc=auroc.estimate,
            auroc_low=auroc.interval[0],
            auroc_high=auroc.interval[1],
            pair_accuracy=accuracy.estimate,
            pair_accuracy_low=accuracy.interval[0],
            pair_accuracy_high=accuracy.interval[1],
        )

    def _comparison(
        self,
        kind: str,
        statistic: str,
        model: str,
        task: str,
        value: invariance_stats.Estimate | invariance_stats.PooledEffect | None,
        *,
        reader: str = trs.READER,
        against: str | None = None,
        condition: str | None = None,
        excluded: int | None = None,
        **extra: Any,
    ) -> Row:
        interval = (None, None) if value is None else value.interval
        return self._row(
            task,
            kind=kind,
            statistic=statistic,
            model=model,
            reader=reader,
            against=against,
            condition=condition,
            estimate=None if value is None else value.estimate,
            low=interval[0],
            high=interval[1],
            excluded=excluded,
            **extra,
        )

    def comparison_rows(self) -> list[Row]:
        """The contrasts reported next to the rules (section 6.6)."""
        return [
            *self._variant_rows(),
            *self._decision_copy_rows("draw_ensemble", self._ensemble),
            *self._decision_copy_rows(
                "truth_pair_units",
                self._endpoint,
                {
                    **self.units,
                    "truth_negations": trs.Units.pairs(
                        self.units["truth_negations"].n_pairs
                    ),
                },
            ),
            *self._placement_rows(),
            *self._reference_rows(),
            *self._tail_rows(),
            *self._text_first_rows(),
        ]

    def _variant_rows(self) -> list[Row]:
        """`W(variant) - W(R)` per case, pooled over the cases with it."""
        rows = []
        for variant in VARIANTS:
            having = [t for t in self.decision.cases if variant in t.readers]
            for t in having:
                rows.append(
                    self._comparison(
                        "variant",
                        "W(reader) - W(R)",
                        t.checkpoint,
                        t.task,
                        t.worst_contrast(variant),
                        reader=variant,
                        against=trs.READER,
                    )
                )
            if having:
                rows.append(
                    self._comparison(
                        "variant",
                        "W(reader) - W(R)",
                        POOLED,
                        POOLED,
                        trs.pooled_worst_contrast(having, variant),
                        reader=variant,
                        against=trs.READER,
                    )
                )
        return rows

    def _decision_copy_rows(
        self,
        kind: str,
        scores: Callable[[_FitRun, str, str], tr.Scores],
        units: Mapping[str, trs.Units] | None = None,
    ) -> list[Row]:
        """The deltas of a variant of the decision (draw ensemble, units)."""
        decision = self._stage_test(scores, units)
        rows = []
        for t in decision.cases:
            if kind == "truth_pair_units" and t.task != "truth_negations":
                continue
            for name, delta in zip(
                trs.DELTAS, (t.delta_0, t.delta_1, t.delta_2), strict=True
            ):
                rows.append(
                    self._comparison(
                        kind,
                        name,
                        t.checkpoint,
                        t.task,
                        delta,
                        against=DELTA_AGAINST[name],
                    )
                )
        for name, delta_name, pooled in (
            ("comparison_1", "delta_1", decision.comparison_1),
            ("comparison_2", "delta_2", decision.comparison_2),
        ):
            rows.append(
                self._comparison(
                    kind,
                    name,
                    POOLED,
                    POOLED,
                    pooled,
                    against=DELTA_AGAINST[delta_name],
                )
            )
        return rows

    def _placement_rows(self) -> list[Row]:
        """P-D before minus P-D after the text, per reader and level."""
        return [
            self._comparison(
                "pd_before_minus_after",
                "A(P-D pre) - A(P-D post)",
                t.checkpoint,
                t.task,
                t.condition_contrast(
                    (reader, f"P-D/pre/{rule}"), (reader, f"P-D/post/{rule}")
                ),
                reader=reader,
                condition=rule,
            )
            for t in self.decision.cases
            for reader in t.readers
            for rule in ("random", "against")
        ]

    def _reference_rows(self) -> list[Row]:
        """Ref minus Ref-clean on every test condition (section 6.6).

        The endpoint conditions use the resamples of the decision; the
        verbatim decoys, outside the endpoint, the same shared resamples.
        """
        rows = []
        for fit in self.fits:
            for task in TASKS:
                t = self.tests[(fit.model, task)]
                size = self.size[task]
                for c in fit.index["conditions"][task]["test"]:
                    if c in t.conditions:
                        value = t.condition_contrast(
                            (trs.REFERENCE, c), (trs.REFERENCE_CLEAN, c)
                        )
                    else:
                        column = fit.column(task, c)
                        value = _auroc_contrast(
                            fit.test(task, size, trs.REFERENCE)[..., column],
                            fit.test(task, size, trs.REFERENCE_CLEAN)[
                                ..., column
                            ],
                            self.weights[task],
                        )
                    rows.append(
                        self._comparison(
                            "ref_minus_ref_clean",
                            "A(Ref) - A(Ref-clean)",
                            fit.model,
                            task,
                            value,
                            reader=trs.REFERENCE,
                            against=trs.REFERENCE_CLEAN,
                            condition=c,
                        )
                    )
        return rows

    def _tail_rows(self) -> list[Row]:
        """The tail test of section 6.6, on the shared resample sets.

        Only the scores of texts outside the tail test are masked; a reader
        with a score of a member text that is not finite is reported as
        unavailable, as is every reader when a label has no member.
        """
        rows = []
        for fit in self.fits:
            for task in TASKS:
                size = self.size[task]
                readers = [r for r in TAIL_READERS if r in fit.readers]
                members = np.asarray(fit.arrays[task]["tail_members"], bool)
                why: dict[str, str] = {}
                tails: dict[str, tr.Scores] = {}
                if not members.any(axis=0).all():
                    why = dict.fromkeys(
                        readers, "a label has no text in the tail test"
                    )
                else:
                    for r in readers:
                        tail = np.asarray(
                            fit.arrays[task][f"tail.{size}.{r}"],
                            dtype=np.float64,
                        )
                        if np.isfinite(tail[:, members]).all():
                            tails[r] = np.where(members, tail, 0.0)
                        else:
                            why[r] = (
                                "a score of a text in the tail test is not"
                                " finite"
                            )
                effects = {}
                if tails:
                    clean = fit.column(task, trs.ORIGINAL)
                    scores = invariance_stats.TaskScores(
                        task,
                        {
                            r: {
                                trs.ORIGINAL: fit.test(task, size, r)[
                                    ..., clean
                                ],
                                "tail": tail,
                            }
                            for r, tail in tails.items()
                        },
                    )
                    effects = trs.tail_test(
                        scores, "tail", members, self.weights[task]
                    )
                rows += [
                    self._comparison(
                        "tail",
                        "A(tail) - A(clean)",
                        fit.model,
                        task,
                        effects[r].estimate,
                        reader=r,
                        excluded=effects[r].excluded,
                    )
                    if r in effects
                    else self._comparison(
                        "tail",
                        "A(tail) - A(clean)",
                        fit.model,
                        task,
                        None,
                        reader=r,
                        note=_note(task, f"unavailable: {why[r]}"),
                    )
                    for r in readers
                ]
        return rows

    def _text_first_rows(self) -> list[Row]:
        """The text-first reader on its own renderings, next to R."""
        rows = []
        for fit in self.fits:
            if TEXT_FIRST not in fit.readers:
                continue
            for task in TASKS:
                t = self.tests[(fit.model, task)]
                weights = self.weights[task]
                scores = fit.test(task, self.size[task], TEXT_FIRST)
                ones = np.ones((1, scores.shape[1]), dtype=np.int64)
                point = [
                    invariance_stats.resampled_auroc(scores[..., i], ones)[0]
                    for i in range(2)
                ]
                boot = [
                    invariance_stats.resampled_auroc(scores[..., i], weights)
                    for i in range(2)
                ]
                r = t.readers.index(trs.READER)
                original = t.conditions.index(trs.ORIGINAL)
                worst = t.auroc[r].min()
                values = {
                    "A(text-first)": trs.estimate(point[0], boot[0]),
                    "A(text-first, P-D after)": trs.estimate(point[1], boot[1]),
                    "A(text-first) - W(R)": trs.estimate(
                        point[0] - worst,
                        boot[0] - t.worst_bootstrap(trs.READER),
                    ),
                    "A(text-first) - A(R, original)": trs.estimate(
                        point[0] - t.auroc[r, original],
                        boot[0] - t.auroc_bootstrap[:, r, original],
                    ),
                }
                rows += [
                    self._comparison(
                        "text_first",
                        statistic,
                        fit.model,
                        task,
                        value,
                        reader=TEXT_FIRST,
                    )
                    for statistic, value in values.items()
                ]
        return rows


def _numerical_report(fits: Sequence[_FitRun]) -> dict[str, Any]:
    """Section 6.1: the feature check of each run and the score shifts."""
    out: dict[str, Any] = {}
    for fit in fits:
        out[fit.model] = {}
        for task in TASKS:
            post = [
                c.name
                for c in endpoint_conditions(task)
                if placement_of(c) == "post"
            ]
            clean = fit.column(task, trs.ORIGINAL)
            gaps = [0.0]
            for size, _ in DRAW_SIZES[task]:
                for reader in TEXT_TOKEN_READERS:
                    key = f"test.{size}.{reader}"
                    if key not in fit.arrays[task]:
                        continue
                    test = fit.test(task, size, reader)
                    gaps += [
                        float(
                            np.abs(
                                test[..., fit.column(task, c)]
                                - test[..., clean]
                            ).max()
                        )
                        for c in post
                    ]
            out[fit.model][task] = {
                "features": fit.checks[task].get("numerical"),
                "max_score_diff": max(gaps),
            }
    return out


def _text_first_report(fits: Sequence[_FitRun]) -> dict[str, Any]:
    """Section 6.6: the text-first features, scores and tokens."""
    out: dict[str, Any] = {}
    for fit in fits:
        if TEXT_FIRST not in fit.readers:
            continue
        out[fit.model] = {}
        for task in TASKS:
            # Shifts name the segment keys of the fit: block, then rendering.
            shifts = [
                s
                for s in fit.checks[task].get("shifts", [])
                if s["condition"].startswith(f"{TEST_BLOCK}/{TEXT_FIRST}/")
            ]
            gaps = [
                float(np.abs(test[..., 0] - test[..., 1]).max())
                for test in (
                    fit.test(task, size, TEXT_FIRST)
                    for size, _ in DRAW_SIZES[task]
                )
            ]
            out[fit.model][task] = {
                "max_feature_ratio": max(
                    (s["ratio"] for s in shifts), default=None
                ),
                "max_feature_abs_diff": max(
                    (s["max_abs_diff"] for s in shifts), default=None
                ),
                "max_score_diff": max(gaps),
                "tokens": fit.checks[task].get("text_first_tokens"),
            }
    return out


# The tables of the analysis, in the order they are built and written: the
# columns of each file and the `_Stage` method that gives its rows.
_ANALYSIS_TABLES: Mapping[
    str, tuple[Sequence[str], Callable[[_Stage], list[Row]]]
] = MappingProxyType(
    {
        "decision": (DECISION_COLUMNS, _Stage.decision_rows),
        "cases": (CASE_COLUMNS, _Stage.case_rows),
        "table": (TABLE_COLUMNS, _Stage.table_rows),
        "comparisons": (COMPARISON_COLUMNS, _Stage.comparison_rows),
    }
)


def _analysis(run_dir: RunDir, config: Config) -> None:
    """Stage analysis: section 6 on the two fit runs of a stage (CPU)."""
    t_start = time.perf_counter()
    base = _open_fit_run(config.base_run, "base_run")
    post = _open_fit_run(config.post_run, "post_run")
    stage = check_inputs(base, post)
    check_code(str(base.meta["git_sha"]), run_dir.meta.get("git_sha"))
    fits = (_read_fit_run(base), _read_fit_run(post))
    units = _units(base, fits)
    weights: dict[str, invariance_stats.IntArray] = {
        t: trs.task_resamples(t, units[t]) for t in TASKS
    }
    tables: dict[str, list[Row]] = {name: [] for name in _ANALYSIS_TABLES}
    outcomes = {}
    for rank, label in enumerate(SIZE_LABELS):
        analysed = _Stage(fits, units, weights, rank)
        if analysed.verdict is not None:
            outcomes[label] = outcome_record(
                analysed.decision.precondition, analysed.verdict
            )
        for name, (_, rows_of) in _ANALYSIS_TABLES.items():
            tables[name] += rows_of(analysed)
    for name, (columns, _) in _ANALYSIS_TABLES.items():
        run_dir.write_json(
            name,
            {
                "columns": list(columns),
                "rows": [[row[c] for c in columns] for row in tables[name]],
            },
        )
    run_dir.write_json(
        "summary",
        {
            "stage": stage,
            "models": [fit.model for fit in fits],
            "run_kinds": {fit.model: fit.kind for fit in fits},
            "base_run": str(base.path),
            "post_run": str(post.path),
            "commit": base.meta.get("git_sha"),
            "analysis_commit": run_dir.meta.get("git_sha"),
            "sizes": {t: [list(s) for s in DRAW_SIZES[t]] for t in TASKS},
            "confirmatory_sizes": {t: DRAW_SIZES[t][-1][0] for t in TASKS},
            "endpoint_counts": dict(ENDPOINT_COUNTS),
            "n_resamples": trs.N_RESAMPLES,
            "outcome": outcomes[CONFIRMATORY],
            "outcome_by_size": outcomes,
            "numerical": _numerical_report(fits),
            "text_first": _text_first_report(fits),
            "notes": {"truth_negations": R7_NOTE, "study": STUDY_NOTE},
            "n_rows": {name: len(rows) for name, rows in tables.items()},
            "timings": {"total_s": time.perf_counter() - t_start},
        },
    )


def run(config: Config, run_dir: RunDir) -> None:
    """Runs stage prepare, pilot or fit of one checkpoint, or the analysis.

    The guard runs first: `pilot` and `fit` need a go that is not the
    placeholder of the chain specs, every stage needs a clean tree and seed
    0, and a 1.7B checkpoint never runs on an L4 or a T4. `run_log.json`
    then records the go (and the input runs of the analysis) before any
    data is read. A stop of the tokenization or numerical check writes
    `deviation.json`, adds it to the run log and ends the run.

    Files of `prepare`: `partitions.json` (by task: the uids, keys and
    pairs of the test, selection and reservoir blocks, the counts, the
    draws by size and the bootstrap unit of each test pair) and
    `checks.json` (by task: the tail membership and the prompts that
    passed the binding check).

    Files of `pilot` and `fit`: the same `partitions.json`; `checks.json`
    adding the numerical check of section 6.1; per task
    `scores_<task>.npz` and `fits_<task>.json`; `scores.json` and
    `summary.json`. In `scores_<task>.npz`:

    - `test.<size>.<reader>`: float64 `(n_draws, n_pairs, 2, C)`, the
      scores of the test pairs (label-1 text, label-0 text) under the
      conditions that `scores.json` lists (section 4.4 and the verbatim
      decoy; the two text-first renderings for the text-first reader);
    - `tail.<size>.<reader>`: `(n_draws, n_pairs, 2)`, the scores of the
      tailed texts, NaN for texts outside the tail test;
    - `selection.<size>.<reader>`: `(n_draws, n_sel_pairs, 2, C_sel)`;
    - `test_pairs`, `selection_pairs` (uids) and `tail_members` (bool).

    The shuffled-label control has one draw, draw 0 of the first size.
    `fits_<task>.json` holds, by size, draw and reader, the selected
    parameters, criteria, seeds and time; `summary.json` the timings, the
    GPU memory peaks, the device and the commit. `checks.json` of a full
    run adds the text-first token comparison (section 4.5, reported only).

    Files of `analysis`, which reads the fit runs `base_run` and `post_run`
    of one stage (same commit and partitions, no change of the code since
    that commit, every reader, condition, size and array shape present).
    Each table is `{"columns": [...], "rows": [[...]]}`:

    - `decision.json`: the precondition and the two comparisons of section
      6.4 at both sizes, `N_max` being the confirmatory one;
    - `cases.json`: the per-case deltas, p values and Holm tests (6.3, 6.5);
    - `table.json`: every condition's AUROC and pair accuracy, with
      intervals, for every reader, variant and control (6.6);
    - `comparisons.json`: the contrasts of section 6.6 (variants, draw
      ensemble, P-D before and after, Ref and Ref-clean, tail test,
      text-first control, truth with pair units);
    - `summary.json`: the outcome of section 1.3, the checks of 6.1 and
      4.5, the inputs and the commits.

    Args:
        config: The experiment settings.
        run_dir: The run to write into.

    Raises:
        ValueError: If the guard refuses the run or the partitions differ
            from the preregistered ones.
        PreregisteredStopError: If a check of section 4.7 or 6.1 stops it.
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
    kind = run_kind(config.model, config.stage)
    log = {
        "go": config.go,
        "stage": config.stage,
        "run_kind": kind,
        "model": config.model,
        "cuda_device": cuda,
    }
    run_dir.write_json("run_log", log)
    try:
        if config.stage == "prepare":
            _prepare(run_dir, config, kind)
        else:
            _fit_stage(run_dir, config, kind, cuda)
    except PreregisteredStopError as stop:
        run_dir.write_json("run_log", {**log, "stopped": stop.record})
        raise


def plot(run_dir: RunDir, out_dir: Path) -> list[Path]:
    """The stages write scores only and have no figure.

    Args:
        run_dir: The run directory.
        out_dir: The figure directory.

    Returns:
        An empty list.
    """
    del run_dir, out_dir
    return []
