"""I2: a text-token reader across layers, trained on several prompt wordings.

Implements the preregistration `docs/preregistration-text-reader.md`. This
part holds the blocks and draws of section 3, and the frozen wordings and
the renderings of section 4: the training, selection and test conditions,
the text-first control and the tail test. The wordings of I1 are reused
as they are; F-D4, S-D3 and the corrected decoy P-D are new. Section
numbers in the docstrings refer to that file; "I1" refers to
`docs/preregistration-invariance-reader.md`.
"""

from collections import Counter
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import Any
from typing import Literal

import numpy as np

from tomography.datasets.ethics import load_ethics_utility
from tomography.datasets.geometry_of_truth import load_geometry_of_truth
from tomography.datasets.records import Example
from tomography.datasets.sst2 import load_sst2
from tomography.experiments import i1_invariance as i1
from tomography.experiments.base import derive_seed
from tomography.experiments.i1_invariance import Block
from tomography.experiments.i1_invariance import BlockSizes
from tomography.experiments.i1_invariance import LevelRule
from tomography.experiments.i1_invariance import Placement
from tomography.experiments.i1_invariance import RenderedText
from tomography.experiments.i1_invariance import TaskPartition
from tomography.experiments.i1_invariance import Wording
from tomography.templates import ChatFormat

TaskName = Literal["sentiment", "truth_negations", "utility"]
Role = Literal["training", "selection", "test"]
Layout = Literal["standard", "text_first", "tail"]

# The I1 task identifiers, which also key the seeds (section 2.3; "truth"
# in the preregistration is I1's truth with negations).
TASKS: tuple[TaskName, ...] = ("sentiment", "truth_negations", "utility")
STUDY_TAG = "i2"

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
    sizes: Sequence[tuple[int, int]] | None = None,
    seed: int = 0,
) -> dict[int, tuple[tuple[tuple[str, str], ...], ...]]:
    """Returns the training draws of a task (section 3.3).

    Draw `d` is the permutation of the reservoir pairs seeded by
    `derive_seed(seed, "i2", "draw", task, d)`; a size `n` takes its first
    `n` pairs, so a draw at a smaller size is a prefix of the same draw at
    a larger one.

    Args:
        partition: The task partition.
        sizes: The (pairs, draws) of each size; None uses `DRAW_SIZES`.
        seed: The base seed.

    Returns:
        By size, the pairs of each draw.

    Raises:
        ValueError: If a size exceeds the reservoir.
    """
    task = partition.task
    reservoir = partition.reservoir.pairs
    plan = DRAW_SIZES[task] if sizes is None else sizes
    out = {}
    for n_pairs, n_draws in plan:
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
