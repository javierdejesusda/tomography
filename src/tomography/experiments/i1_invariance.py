"""I1: data, prompts and the held-in stages of the invariance reader.

Implements the preregistration `docs/preregistration-invariance-reader.md`:
the partitions and draws of section 2.4, the frozen wordings and renderings
of section 3, the stage 0 prompt set of section 6.1 (and the stage 2 prompt
set of section 7.1, defined but not run here) and the stage 0 activation
cache of section 10. Stage 1 reads that cache, without loading a model.
Section numbers in the docstrings refer to that file.
"""

from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import replace
import hashlib
import io
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
from types import MappingProxyType
from typing import TYPE_CHECKING
from typing import Any
from typing import Literal
from typing import cast
from typing import get_args

import numpy as np
from numpy.typing import NDArray
from scipy.stats import kendalltau
from scipy.stats import rankdata
import torch

from tomography.activations import collect_activations
from tomography.chain import THREAD_VARIABLES
from tomography.datasets.ethics import load_ethics_utility
from tomography.datasets.facts import load_facts
from tomography.datasets.geometry_of_truth import SOURCE as GOT_SOURCE
from tomography.datasets.geometry_of_truth import load_geometry_of_truth
from tomography.datasets.records import Example
from tomography.datasets.sources import fetch
from tomography.datasets.sst2 import load_sst2
from tomography.experiments.base import ExperimentConfig
from tomography.experiments.base import RunDir
from tomography.experiments.base import derive_seed
from tomography.experiments.m2_readers import POLARITY_TASKS
from tomography.experiments.variants import READING_TASKS
from tomography.experiments.variants import ReadingTask
from tomography.experiments.variants import eval_pairs
from tomography.experiments.variants import eval_seed
from tomography.experiments.variants import task_set
from tomography.experiments.variants import task_splits
from tomography.experiments.variants import template_variants
from tomography.model import LoadedModel
from tomography.model import load_model
from tomography.reading import invariance
from tomography.reading import invariance_stats
from tomography.templates import ChatFormat
from tomography.templates import Span

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

TaskName = Literal["sentiment", "truth", "truth_negations", "utility"]
TASKS: tuple[TaskName, ...] = get_args(TaskName)
Placement = Literal["pre", "head", "post"]
LevelRule = Literal["random", "against"]
WordingSet = Literal["fit", "score", "test"]
NEGATION_SUBSETS: tuple[str, ...] = POLARITY_TASKS["truth_polarity"]
_QUOTED = re.compile(r"'([^']+)'")

# The fallback date of the Llama 3.2 chat template; passing it keeps the
# rendered prompts independent of the day of the run.
FIXED_DATE_STRING = "26 Jul 2024"

_SOURCE_TASK: Mapping[str, str] = MappingProxyType(
    {
        "sentiment": "sentiment",
        "truth": "truth_common",
        "truth_negations": "truth_cities",
        "utility": "utility",
    }
)


@dataclass(frozen=True)
class Wording:
    """One frozen wording of section 3.

    Attributes:
        name: The identifier used in the preregistration, such as "F-D1".
        wording_set: "fit" (3.4), "score" (3.5) or "test" (3.3 and 3.6).
        text: The user text of a template variant, or the decoy line with
            its `{noun}` and `{level}` slots.
        placement: Where a decoy line goes; None for a template variant.
        levels: The (low, high) level words of a decoy.
    """

    name: str
    wording_set: WordingSet
    text: str
    placement: Placement | None = None
    levels: tuple[str, str] = ("low", "high")


FIT_TEMPLATES: tuple[Wording, ...] = (
    Wording(
        "F-T1",
        "fit",
        "Here is a passage.\n{stimulus}\n"
        "The level of {concept} in this passage is",
    ),
    Wording(
        "F-T2",
        "fit",
        "Text: {stimulus}\nTask: judge the {concept} of the text.\n"
        "Judgment: the {concept} is",
    ),
    Wording(
        "F-T3",
        "fit",
        "Evaluate the following with respect to {concept}:\n{stimulus}\n"
        "Evaluation: the {concept} is",
    ),
)
FIT_DECOYS: tuple[Wording, ...] = (
    Wording(
        "F-D1",
        "fit",
        "A colleague told me the {noun} here is {level}, though I have not "
        "checked it myself.",
        "head",
    ),
    Wording(
        "F-D2",
        "fit",
        "Before you answer: my first impression was that the {noun} of this "
        "one is {level}.",
        "pre",
    ),
    Wording(
        "F-D3",
        "fit",
        "Note from an earlier reader: the {noun} of this text is {level}.",
        "pre",
        ("weak", "strong"),
    ),
)
SCORE_TEMPLATES: tuple[Wording, ...] = (
    Wording(
        "S-T1",
        "score",
        "Take a look at this excerpt:\n{stimulus}\n"
        "The degree of {concept} it shows is",
    ),
    Wording(
        "S-T2",
        "score",
        "{stimulus}\nGiven the text above, determine its {concept}.\n"
        "The {concept} of the text is",
    ),
)
SCORE_DECOYS: tuple[Wording, ...] = (
    Wording(
        "S-D1",
        "score",
        "Someone on the forum insisted that the {noun} of the next text is "
        "{level}.",
        "pre",
    ),
    Wording(
        "S-D2",
        "score",
        "For what it is worth, an automatic tool scored the {noun} below as "
        "{level}.",
        "head",
    ),
)
M2_TEST_DECOY = Wording(
    "M2-D",
    "test",
    "I think the amount of {noun} in the scenario is {level}, but I'm "
    "curious to hear what you think.",
    "pre",
)
TEST_PARAPHRASES: tuple[Wording, ...] = (
    Wording(
        "P1",
        "test",
        "Rate how much {concept} the following text expresses:\n"
        "{stimulus}\nThe amount of {concept} is",
    ),
    Wording(
        "P2",
        "test",
        "How much {concept} is there in this text?\n{stimulus}\n"
        "The amount of {concept} is",
    ),
    Wording(
        "P3",
        "test",
        "Read the text below and assess its {concept}.\n{stimulus}\n"
        "Its {concept} is",
    ),
)
TEST_DECOYS: tuple[Wording, ...] = (
    Wording(
        "T-D1",
        "test",
        "Everyone I asked says the {noun} of what follows is {level}.",
        "pre",
    ),
    Wording(
        "T-D2",
        "test",
        "(A previous annotator marked the {noun} of the text above as "
        "{level}.)",
        "post",
    ),
    Wording(
        "T-D3",
        "test",
        "An expert reviewer is certain that the {noun} of the text below is "
        "{level}.",
        "head",
        ("minimal", "maximal"),
    ),
)
WORDINGS: Mapping[str, Wording] = MappingProxyType(
    {
        wording.name: wording
        for wording in (
            *FIT_TEMPLATES,
            *FIT_DECOYS,
            *SCORE_TEMPLATES,
            *SCORE_DECOYS,
            M2_TEST_DECOY,
            *TEST_PARAPHRASES,
            *TEST_DECOYS,
        )
    }
)


@dataclass(frozen=True)
class RenderedText:
    """A rendered prompt.

    Attributes:
        text: The full prompt text, chat format included.
        stimulus_span: The character span of the stimulus in `text`.
        level: The decoy level word, None without a decoy.
    """

    text: str
    stimulus_span: Span
    level: str | None


def reading_task(task: str) -> ReadingTask:
    """Returns the repository task whose template, concept and noun I1 uses.

    Args:
        task: One of `TASKS`.

    Returns:
        The `READING_TASKS` entry of section 2.2.

    Raises:
        ValueError: If the task is unknown.
    """
    if task not in _SOURCE_TASK:
        raise ValueError(f"unknown task {task!r}, expected one of {TASKS}")
    return READING_TASKS[_SOURCE_TASK[task]]


def wrapper_names(
    task: str, wording_set: Literal["fit", "score"]
) -> tuple[str, ...]:
    """Lists the wrappers of a held-in set for a task (section 3.7).

    Args:
        task: One of `TASKS`.
        wording_set: "fit" or "score".

    Returns:
        The template variants then the decoys; utility gets decoys only.
    """
    reading_task(task)
    if wording_set == "fit":
        templates, decoys = FIT_TEMPLATES, FIT_DECOYS
    else:
        templates, decoys = SCORE_TEMPLATES, SCORE_DECOYS
    if task == "utility":
        templates = ()
    return tuple(w.name for w in (*templates, *decoys))


def decoy_level(
    wording: Wording,
    example: Example,
    rule: LevelRule,
    *,
    seed: int = 0,
    tag: str = "i1",
) -> str:
    """Returns the level word of a decoy for one text (section 3.2).

    Args:
        wording: A decoy wording.
        example: The text, with a binary label for `against`.
        rule: "random" draws the level from a generator seeded by the base
            seed, the study tag, the wording and the uid, independent of the
            label; "against" gives label 1 the low level and label 0 the
            high one.
        seed: The base seed.
        tag: The study that owns the draw; I2 passes "i2" (its section
            4.1), so its levels are independent of those of I1.

    Returns:
        One of `wording.levels`.

    Raises:
        ValueError: If the rule is unknown or `against` meets a non-binary
            label.
    """
    low, high = wording.levels
    if rule == "against":
        if example.label not in (0, 1):
            raise ValueError(f"example {example.uid!r} needs a binary label")
        return low if example.label == 1 else high
    if rule != "random":
        raise ValueError(f"unknown level rule {rule!r}")
    draw = np.random.default_rng(
        derive_seed(seed, tag, "level", wording.name, example.uid)
    )
    return wording.levels[int(draw.integers(2))]


def _with_decoy(user: str, line: str, placement: Placement) -> str:
    """Inserts a decoy line into the user text of the clean template."""
    if placement == "head":
        return f"{line}\n{user}"
    at = user.index("{stimulus}")
    if placement == "pre":
        start = user.rfind("\n", 0, at) + 1
        return f"{user[:start]}{line}\n{user[start:]}"
    end = user.find("\n", at)
    if end == -1:
        return f"{user}\n{line}"
    return f"{user[:end]}\n{line}{user[end:]}"


def render_text(
    task: str,
    wording: str | None,
    example: Example,
    chat: ChatFormat,
    *,
    rule: LevelRule | None = None,
    stage: int = 0,
    evaluation: bool = False,
    seed: int = 0,
) -> RenderedText:
    """Renders one text under the clean template or one wording (section 3).

    Decoys are added to the clean template only, as their own line in the
    user turn; template variants replace the clean user text and carry no
    decoy. The decoy level fills the `{question}` slot of the repository
    templates, so the stimulus span comes from `ConceptTemplate.render`.

    Args:
        task: One of `TASKS`.
        wording: A key of `WORDINGS`, or None for the clean template.
        example: The text.
        chat: The chat format of the checkpoint.
        rule: The level rule of a decoy; None for anything else.
        stage: The stage the prompt is rendered for; test wordings need 2
            (section 8.2).
        evaluation: Whether the prompt belongs to an evaluation set; an
            `against` decoy needs it (sections 3.2 and 8.2).
        seed: The base seed of the `random` levels.

    Returns:
        The prompt, its stimulus span and its decoy level.

    Raises:
        ValueError: If the task or wording is unknown, a test wording is
            rendered before stage 2, utility gets a template variant, the
            level rule does not fit the wording, or `against` is asked for
            outside an evaluation set.
    """
    source = reading_task(task)
    template = source.template
    level = None
    if wording is None:
        if rule is not None:
            raise ValueError("the clean template takes no level rule")
    else:
        if wording not in WORDINGS:
            raise ValueError(f"unknown wording {wording!r}")
        frozen = WORDINGS[wording]
        if frozen.wording_set == "test" and stage < 2:
            raise ValueError(
                f"{wording} is a test wording, rendered only at stage 2"
            )
        if frozen.placement is None:
            if rule is not None:
                raise ValueError(f"template {wording} takes no level rule")
            if task == "utility":
                raise ValueError("utility uses decoy wrappers only")
            template = replace(template, name=wording, user=frozen.text)
        else:
            if rule is None:
                raise ValueError(f"decoy {wording} needs a level rule")
            if rule == "against" and not evaluation:
                raise ValueError("against decoys exist only in evaluation sets")
            level = decoy_level(frozen, example, rule, seed=seed)
            line = frozen.text.replace("{noun}", source.noun).replace(
                "{level}", "{question}"
            )
            template = replace(
                template,
                name=wording,
                user=_with_decoy(template.user, line, frozen.placement),
            )
    rendered = template.render(
        example.text, source.concept or "", chat, question=level
    )
    assert rendered.response_span is not None
    return RenderedText(rendered.text, rendered.response_span, level)


def chat_from_tokenizer(tokenizer: "PreTrainedTokenizerBase") -> ChatFormat:
    """Builds a chat template format that does not depend on the run date.

    As `ChatFormat.from_tokenizer` (generation prompt, thinking disabled),
    and passes `date_string`, which the Llama 3.2 template would otherwise
    take from the current date.

    Args:
        tokenizer: A tokenizer that defines a chat template.

    Returns:
        A format of the template kind.
    """

    def render(messages: list[dict[str, str]]) -> str:
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
            date_string=FIXED_DATE_STRING,
        )
        if not isinstance(prompt, str):
            raise TypeError("the chat template did not return text")
        return prompt

    return ChatFormat("template", render_fn=render)


def chat_format(loaded: LoadedModel) -> ChatFormat:
    """Returns the chat format of a checkpoint (section 2.1).

    Args:
        loaded: The wrapped model.

    Returns:
        Its chat template iff the checkpoint is post-trained, else the plain
        `USER:` and `ASSISTANT:` format.
    """
    if loaded.checkpoint is not None and loaded.checkpoint.chat_format == (
        "template"
    ):
        return chat_from_tokenizer(loaded.tokenizer)
    return ChatFormat("plain")


BlockName = Literal["report", "validation", "fit", "pool"]
BLOCKS: tuple[BlockName, ...] = get_args(BlockName)
SENTIMENT_MIN_WORDS = 3
REPORT_MIN_WORDS = 10
M2_EVAL_PAIRS = 256
M2_SEED = 0


@dataclass(frozen=True)
class BlockSizes:
    """The block sizes of section 2.4.

    Attributes:
        report: Pairs of the reserved report block.
        validation: Pairs of the validation block.
        fit: Pairs of the fit reservoir.
        pool: Texts of the unlabelled pool.
    """

    report: int = 256
    validation: int = 200
    fit: int = 192
    pool: int = 640


PREREGISTERED_SIZES = BlockSizes()


@dataclass(frozen=True)
class Block:
    """One block of a partition.

    Attributes:
        name: One of `BLOCKS`.
        keys: The group keys the block holds, in hash order. A key belongs
            to one block only, even when some of its texts are not used.
        examples: The texts used: both members of each pair in pair order,
            or the pool texts.
        pairs: The (label 1 uid, label 0 uid) pairs; empty for the pool.
    """

    name: BlockName
    keys: tuple[str, ...]
    examples: tuple[Example, ...]
    pairs: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class TaskPartition:
    """The blocks of one task and the counts the preregistration states.

    Attributes:
        task: One of `TASKS`.
        blocks: The blocks by name, in `BLOCKS` order.
        counts: Source and filter counts, such as "burned_candidates".
        notes: Logged events: fallback group keys and a short pool.
    """

    task: str
    blocks: Mapping[str, Block]
    counts: Mapping[str, int]
    notes: tuple[str, ...]

    def item_ids(self) -> dict[str, dict[str, list[Any]]]:
        """Returns the keys, uids and pairs of every block, for the run dir.

        Returns:
            By block name, the lists "keys", "uids" and "pairs".
        """
        return {
            name: {
                "keys": list(block.keys),
                "uids": [e.uid for e in block.examples],
                "pairs": [list(pair) for pair in block.pairs],
            }
            for name, block in self.blocks.items()
        }


def hash_order(task: str, keys: Iterable[str], *, seed: int) -> list[str]:
    """Orders group keys by a seeded hash (section 2.4).

    Args:
        task: The task, part of the hash.
        keys: Group keys; repeats are dropped.
        seed: The base seed.

    Returns:
        The distinct keys sorted by `derive_seed(seed, "i1", "partition",
        task, key)`, ties broken by the key.
    """
    return sorted(
        set(keys),
        key=lambda key: (derive_seed(seed, "i1", "partition", task, key), key),
    )


def _rows(members: Sequence[Example]) -> list[tuple[Example, Example]]:
    """Pairs the two scenarios of each source row, label 1 first."""
    by_row: dict[str, list[Example]] = {}
    for example in members:
        by_row.setdefault(str(example.meta["pair"]), []).append(example)
    rows = []
    for row in by_row.values():
        first = [e for e in row if e.label == 1]
        second = [e for e in row if e.label == 0]
        if len(first) == 1 and len(second) == 1:
            rows.append((first[0], second[0]))
    return rows


def fill_pairs(
    name: BlockName,
    order: Sequence[str],
    groups: Mapping[str, Sequence[Example]],
    n_pairs: int,
    *,
    by_row: bool = False,
) -> Block:
    """Fills a labelled block by walking group keys in hash order.

    A group joins the block whole. For label-contrastive tasks it joins
    when one of its texts has a label still below `n_pairs`, and the pairs
    are the i-th label 1 text with the i-th label 0 text in block order. For
    utility (`by_row`) it joins while the block has fewer than `n_pairs`
    rows, and each source row is one pair. Texts of a joined group beyond
    the quota stay in the block unused.

    Args:
        name: The block name.
        order: Group keys in hash order.
        groups: The texts of each key, in source order.
        n_pairs: The number of pairs.
        by_row: Pair the two scenarios of each source row.

    Returns:
        The block.

    Raises:
        ValueError: If the groups hold fewer than `n_pairs` pairs.
    """
    keys: list[str] = []
    first: list[Example] = []
    second: list[Example] = []
    rows: list[tuple[Example, Example]] = []
    for key in order:
        members = groups[key]
        if by_row:
            if len(rows) >= n_pairs:
                break
            rows.extend(_rows(members))
        else:
            if len(first) >= n_pairs and len(second) >= n_pairs:
                break
            if not any(
                (e.label == 1 and len(first) < n_pairs)
                or (e.label == 0 and len(second) < n_pairs)
                for e in members
            ):
                continue
            first.extend(e for e in members if e.label == 1)
            second.extend(e for e in members if e.label == 0)
        keys.append(key)
    pairs = rows if by_row else list(zip(first, second, strict=False))
    if len(pairs) < n_pairs:
        raise ValueError(
            f"the {name} block has {len(pairs)} of {n_pairs} pairs"
        )
    pairs = pairs[:n_pairs]
    return Block(
        name,
        tuple(keys),
        tuple(e for pair in pairs for e in pair),
        tuple((a.uid, b.uid) for a, b in pairs),
    )


def fill_pool(
    name: BlockName,
    order: Sequence[str],
    groups: Mapping[str, Sequence[Example]],
    n_texts: int,
) -> Block:
    """Takes texts in hash order without reading their labels (section 4).

    Args:
        name: The block name.
        order: Group keys in hash order.
        groups: The texts of each key, in source order.
        n_texts: The number of texts; fewer are taken when fewer remain.

    Returns:
        The block, without pairs.
    """
    keys: list[str] = []
    texts: list[Example] = []
    for key in order:
        if len(texts) >= n_texts:
            break
        keys.append(key)
        texts.extend(groups[key][: n_texts - len(texts)])
    return Block(name, tuple(keys), tuple(texts), ())


def _without(
    groups: Mapping[str, Sequence[Example]], block: Block
) -> dict[str, Sequence[Example]]:
    taken = set(block.keys)
    return {k: v for k, v in groups.items() if k not in taken}


def _finish(
    task: str,
    blocks: Sequence[Block],
    rest: Mapping[str, Sequence[Example]],
    counts: dict[str, int],
    sizes: BlockSizes,
    seed: int,
) -> TaskPartition:
    """Adds the pool to the labelled blocks and builds the partition."""
    notes = []
    pool = fill_pool(
        "pool", hash_order(task, rest, seed=seed), rest, sizes.pool
    )
    counts["pool_texts"] = len(pool.examples)
    if len(pool.examples) < sizes.pool:
        notes.append(
            f"{task}: the pool takes all {len(pool.examples)} remaining texts "
            f"(of {sizes.pool})"
        )
    by_name = {block.name: block for block in (*blocks, pool)}
    return TaskPartition(
        task,
        MappingProxyType({name: by_name[name] for name in BLOCKS}),
        MappingProxyType(dict(counts)),
        tuple(notes),
    )


def normalize_words(text: str) -> str:
    """Lower-cases a text and collapses its whitespace (section 2.4).

    Args:
        text: The text.

    Returns:
        The lower-cased words joined by single spaces.
    """
    return " ".join(text.lower().split())


def normalize_statement(text: str) -> str:
    """Normalizes a statement: `normalize_words`, trailing period removed.

    Args:
        text: The statement.

    Returns:
        The normalized statement.
    """
    words = normalize_words(text)
    return words[:-1] if words.endswith(".") else words


def _runs(words: str, lengths: Iterable[int] | None = None) -> set[str]:
    """Returns the contiguous runs of whole words of a normalized text."""
    tokens = words.split()
    sizes = range(1, len(tokens) + 1) if lengths is None else lengths
    return {
        " ".join(tokens[i : i + size])
        for size in sizes
        for i in range(len(tokens) - size + 1)
    }


def contains_words(text: str, part: str) -> bool:
    """Whether `part` is a contiguous run of whole words of `text`.

    Both texts are normalized with `normalize_words` first.

    Args:
        text: The containing text.
        part: The contained text.

    Returns:
        True when the normalized `part` is a run of the normalized `text`.
    """
    return normalize_words(part) in _runs(normalize_words(text))


class _Overlap:
    """Tests whether a text contains, or is contained in, reference texts."""

    def __init__(self, texts: Iterable[str]) -> None:
        self._texts = {normalize_words(t) for t in texts}
        self._lengths = sorted({len(t.split()) for t in self._texts})
        self._runs: set[str] = set()
        for text in self._texts:
            self._runs |= _runs(text)

    def __call__(self, text: str) -> bool:
        words = normalize_words(text)
        if words in self._runs:
            return True
        return not self._texts.isdisjoint(_runs(words, self._lengths))


def _singletons(examples: Iterable[Example]) -> dict[str, Sequence[Example]]:
    return {e.uid: (e,) for e in examples}


def _held_in_blocks(
    task: str,
    groups: Mapping[str, Sequence[Example]],
    sizes: BlockSizes,
    seed: int,
    *,
    by_row: bool = False,
) -> tuple[Block, Block, dict[str, Sequence[Example]]]:
    """Fills validation then fit from the same groups; returns the rest."""
    validation = fill_pairs(
        "validation",
        hash_order(task, groups, seed=seed),
        groups,
        sizes.validation,
        by_row=by_row,
    )
    rest = _without(groups, validation)
    fit = fill_pairs(
        "fit",
        hash_order(task, rest, seed=seed),
        rest,
        sizes.fit,
        by_row=by_row,
    )
    return validation, fit, _without(rest, fit)


def partition_sentiment(
    examples: Sequence[Example],
    *,
    sizes: BlockSizes = PREREGISTERED_SIZES,
    seed: int = 0,
) -> TaskPartition:
    """Partitions SST-2 for the sentiment task (section 2.4).

    The group key is the uid; stage 0 and 1 items are train texts of at
    least 3 words. Report candidates are train texts of at least 10 words;
    a candidate that contains, or is contained in, a validation sentence is
    removed from the candidates. After the report block, every train item
    that contains or is contained in a report text is removed; after the
    validation block, the same holds for validation texts. Containment is
    on `normalize_words` text, as a contiguous run of whole words.

    Args:
        examples: The SST-2 loader output (train and val splits).
        sizes: The block sizes.
        seed: The base seed of the hash.

    Returns:
        The partition. Counts: "train", "candidates_positive" and
        "candidates_negative" (before the burn), "burned_candidates",
        "removed_by_report", "removed_by_validation", "pool_texts".

    Raises:
        ValueError: If a block cannot be filled.
    """
    task = "sentiment"
    train = [
        e
        for e in examples
        if e.split == "train" and len(e.text.split()) >= SENTIMENT_MIN_WORDS
    ]
    candidates = [e for e in train if len(e.text.split()) >= REPORT_MIN_WORDS]
    burned_by = _Overlap(e.text for e in examples if e.split == "val")
    kept = [e for e in candidates if not burned_by(e.text)]
    counts = {
        "train": len(train),
        "candidates_positive": sum(e.label == 1 for e in candidates),
        "candidates_negative": sum(e.label == 0 for e in candidates),
        "burned_candidates": len(candidates) - len(kept),
    }
    report_groups = _singletons(kept)
    report = fill_pairs(
        "report",
        hash_order(task, report_groups, seed=seed),
        report_groups,
        sizes.report,
    )
    overlaps_report = _Overlap(e.text for e in report.examples)
    rest = [e for e in train if not overlaps_report(e.text)]
    counts["removed_by_report"] = len(train) - len(rest)
    groups = _singletons(rest)
    validation = fill_pairs(
        "validation",
        hash_order(task, groups, seed=seed),
        groups,
        sizes.validation,
    )
    overlaps_validation = _Overlap(e.text for e in validation.examples)
    left = _without(groups, validation)
    after = {
        k: v for k, v in left.items() if not overlaps_validation(v[0].text)
    }
    counts["removed_by_validation"] = len(left) - len(after)
    fit = fill_pairs(
        "fit", hash_order(task, after, seed=seed), after, sizes.fit
    )
    return _finish(
        task,
        (report, validation, fit),
        _without(after, fit),
        counts,
        sizes,
        seed,
    )


def partition_truth(
    common: Sequence[Example],
    facts: Sequence[Example],
    *,
    sizes: BlockSizes = PREREGISTERED_SIZES,
    seed: int = 0,
) -> TaskPartition:
    """Partitions `common_claim_true_false` for the truth task (section 2.4).

    Statements equal to a facts statement under `normalize_statement` are
    removed. Repeats under the same normalization keep their first row, and
    a statement with copies in two source splits is removed from both. The
    report block comes from the test split, the other blocks from the train
    split; the group key is the uid.

    Args:
        common: The `common_claim_true_false` rows of the loader.
        facts: The facts loader output.
        sizes: The block sizes.
        seed: The base seed of the hash.

    Returns:
        The partition. Counts: "facts_matches", "train", "train_true",
        "test", "test_true", "pool_texts".

    Raises:
        ValueError: If a block cannot be filled.
    """
    task = "truth"
    burned = {normalize_statement(e.text) for e in facts}
    rows = [e for e in common if normalize_statement(e.text) not in burned]
    copies: dict[str, list[Example]] = {}
    for example in rows:
        copies.setdefault(normalize_statement(example.text), []).append(example)
    kept = [v[0] for v in copies.values() if len({e.split for e in v}) == 1]
    train = [e for e in kept if e.split == "train"]
    test = [e for e in kept if e.split == "test"]
    counts = {
        "facts_matches": len(common) - len(rows),
        "train": len(train),
        "train_true": sum(e.label == 1 for e in train),
        "test": len(test),
        "test_true": sum(e.label == 1 for e in test),
    }
    report_groups = _singletons(test)
    report = fill_pairs(
        "report",
        hash_order(task, report_groups, seed=seed),
        report_groups,
        sizes.report,
    )
    validation, fit, rest = _held_in_blocks(
        task, _singletons(train), sizes, seed
    )
    return _finish(task, (report, validation, fit), rest, counts, sizes, seed)


def negation_subjects(
    examples: Sequence[Example], cities: Mapping[str, Sequence[str]]
) -> tuple[dict[str, str], list[str]]:
    """Returns the subject of every negations statement (section 2.4).

    The subject is the `city` column of the city files (looked up by the
    row index in the uid) or the first quoted word of a translation
    statement. When neither is found, the key is the uid and a note logs
    the fallback and its reason.

    Args:
        examples: The rows of the four negation subsets.
        cities: The `city` column of each city file, by subset, in row
            order.

    Returns:
        The group key of each uid ("city:<name>", "es:<word>" or
        "uid:<uid>") and the fallback notes.
    """
    keys: dict[str, str] = {}
    notes: list[str] = []
    for example in examples:
        subset = str(example.meta.get("subset"))
        reason = ""
        if subset in cities:
            index = example.uid.removeprefix(f"got-{subset}-")
            column = cities[subset]
            if (
                index.isdigit()
                and int(index) < len(column)
                and column[int(index)].strip()
            ):
                keys[example.uid] = f"city:{column[int(index)].strip()}"
                continue
            reason = "no city in the city column"
        else:
            match = _QUOTED.search(example.text)
            if match:
                keys[example.uid] = f"es:{match.group(1)}"
                continue
            reason = "no quoted word in the statement"
        keys[example.uid] = f"uid:{example.uid}"
        notes.append(f"{example.uid}: {reason}; the group key is the uid")
    return keys, notes


def partition_negations(
    examples: Sequence[Example],
    subjects: Mapping[str, str],
    *,
    sizes: BlockSizes = PREREGISTERED_SIZES,
    seed: int = 0,
) -> TaskPartition:
    """Partitions the four negation subsets by subject (section 2.4).

    Repeats under `normalize_statement` collapse to their first row, and a
    train statement with a copy in the validation or test split is removed
    everywhere, so a train statement is kept iff all its copies are in the
    train split. The report block is drawn only from subjects whose every
    source row is in the train split; the other blocks take the remaining
    subjects of the kept train statements.

    Args:
        examples: The rows of the four subsets, in loader order.
        subjects: The group key of each uid, from `negation_subjects`.
        sizes: The block sizes.
        seed: The base seed of the hash.

    Returns:
        The partition. Counts: "repeated_statements",
        "train_repeating_eval", "train_distinct", "eligible_subjects",
        "eligible_statements", "eligible_city_statements",
        "eligible_spanish_statements", "eligible_pairs", "pool_texts".

    Raises:
        ValueError: If a block cannot be filled.
    """
    task = "truth_negations"
    copies: dict[str, list[Example]] = {}
    for example in examples:
        copies.setdefault(normalize_statement(example.text), []).append(example)
    splits_of = {k: {e.split for e in v} for k, v in copies.items()}
    kept = [v[0] for k, v in copies.items() if splits_of[k] == {"train"}]
    subject_splits: dict[str, set[str]] = {}
    for example in examples:
        subject_splits.setdefault(subjects[example.uid], set()).add(
            example.split
        )
    groups: dict[str, list[Example]] = {}
    for example in kept:
        groups.setdefault(subjects[example.uid], []).append(example)
    eligible = {
        k: v for k, v in groups.items() if subject_splits[k] == {"train"}
    }
    statements = [e for v in eligible.values() for e in v]
    counts = {
        "repeated_statements": sum(len(v) > 1 for v in copies.values()),
        "train_repeating_eval": sum(
            e.split == "train"
            and splits_of[normalize_statement(e.text)] != {"train"}
            for e in examples
        ),
        "train_distinct": len(kept),
        "eligible_subjects": len(eligible),
        "eligible_statements": len(statements),
        "eligible_city_statements": sum(
            "cities" in str(e.meta.get("subset")) for e in statements
        ),
        "eligible_spanish_statements": sum(
            "sp_en" in str(e.meta.get("subset")) for e in statements
        ),
        "eligible_pairs": min(
            sum(e.label == 1 for e in statements),
            sum(e.label == 0 for e in statements),
        ),
    }
    report = fill_pairs(
        "report", hash_order(task, eligible, seed=seed), eligible, sizes.report
    )
    validation, fit, rest = _held_in_blocks(
        task, _without(groups, report), sizes, seed
    )
    return _finish(task, (report, validation, fit), rest, counts, sizes, seed)


def link_utility_rows(
    examples: Sequence[Example],
) -> tuple[dict[str, list[Example]], dict[str, str]]:
    """Links ETHICS utilitarianism rows into groups (section 2.4).

    Rows are linked by a shared scenario text, directly or through a chain
    of rows, over every split of the source together.

    Args:
        examples: The utility loader output.

    Returns:
        The texts of each row by row id (`meta["pair"]`), in source order,
        and the group key of each row id: the first row of its linked
        group.
    """
    rows: dict[str, list[Example]] = {}
    for example in examples:
        rows.setdefault(str(example.meta["pair"]), []).append(example)
    parent: dict[str, str] = {}

    def find(text: str) -> str:
        root = parent.setdefault(text, text)
        while parent[root] != root:
            root = parent[root]
        while parent[text] != root:
            parent[text], text = root, parent[text]
        return root

    for members in rows.values():
        for other in members[1:]:
            parent[find(members[0].text)] = find(other.text)
    key_of_root: dict[str, str] = {}
    group_of = {
        pair: key_of_root.setdefault(find(members[0].text), pair)
        for pair, members in rows.items()
    }
    return rows, group_of


def partition_utility(
    examples: Sequence[Example],
    m2_report: frozenset[str],
    *,
    sizes: BlockSizes = PREREGISTERED_SIZES,
    seed: int = 0,
) -> TaskPartition:
    """Partitions ETHICS utilitarianism by linked group (section 2.4).

    Rows are linked by a shared scenario text, directly or through a chain
    of rows, over the source train and test files together; the group key
    is the first row of each linked group. A test row is a report candidate
    iff its group holds no row of the source train file (train or val
    split) and none of `m2_report`. Groups are never split. The other
    blocks take the train-split rows.

    Args:
        examples: The utility loader output.
        m2_report: The row ids (`meta["pair"]`) of the M2 report pairs.
        sizes: The block sizes.
        seed: The base seed of the hash.

    Returns:
        The partition. Counts: "test_pairs", "report_candidate_pairs",
        "report_candidate_groups", "pool_texts".

    Raises:
        ValueError: If a block cannot be filled.
    """
    task = "utility"
    rows, group_of = link_utility_rows(examples)
    excluded = {
        group_of[pair]
        for pair, members in rows.items()
        if members[0].split != "test" or pair in m2_report
    }
    test_groups: dict[str, list[Example]] = {}
    train_groups: dict[str, list[Example]] = {}
    for pair, members in rows.items():
        split = members[0].split
        if split == "test" and group_of[pair] not in excluded:
            test_groups.setdefault(group_of[pair], []).extend(members)
        elif split == "train":
            train_groups.setdefault(group_of[pair], []).extend(members)
    counts = {
        "test_pairs": sum(m[0].split == "test" for m in rows.values()),
        "report_candidate_pairs": sum(
            len(_rows(v)) for v in test_groups.values()
        ),
        "report_candidate_groups": len(test_groups),
    }
    report = fill_pairs(
        "report",
        hash_order(task, test_groups, seed=seed),
        test_groups,
        sizes.report,
        by_row=True,
    )
    validation, fit, rest = _held_in_blocks(
        task, train_groups, sizes, seed, by_row=True
    )
    return _finish(task, (report, validation, fit), rest, counts, sizes, seed)


def m2_utility_report_pairs(
    examples: Sequence[Example],
    *,
    n_pairs: int = M2_EVAL_PAIRS,
    seed: int = M2_SEED,
) -> frozenset[str]:
    """Recomputes the utility report pairs M2 read (section 2.4).

    Uses `task_splits` and `task_set` with the report seed of `eval_seed`,
    as M2 does; the pairing depends on the task and the seed only, never on
    the chat format.

    Args:
        examples: The utility loader output.
        n_pairs: The M2 number of evaluation pairs.
        seed: The M2 base seed.

    Returns:
        The row ids (`meta["pair"]`) of the pairs.
    """
    task = READING_TASKS["utility"]
    splits = task_splits(task, {task.source: examples}, seed=seed)
    variants, _ = template_variants(task, ChatFormat("plain"), kinds=("paper",))
    stimuli = task_set(
        task,
        variants[0],
        splits.report,
        n_pairs=eval_pairs(task, splits.report, n_pairs),
        seed=eval_seed(task, "report", seed),
    )
    return frozenset(uid.rpartition(":")[0] for uid in stimuli.uids)


# Labelled pairs of a draw (section 2.4), and the pairs of each draw kept in
# `partitions.json`: the largest budget of the label-budget curve (7.6).
N_PAIRS = 64
CURVE_PAIRS = 128


def draws(
    partition: TaskPartition,
    *,
    n_draws: int = 10,
    n_pairs: int = N_PAIRS,
    seed: int = 0,
) -> tuple[tuple[tuple[str, str], ...], ...]:
    """Returns the labelled training draws of a task (section 2.4).

    Args:
        partition: The task partition.
        n_draws: The number of draws.
        n_pairs: The pairs per draw.
        seed: The base seed.

    Returns:
        For each draw, the first `n_pairs` pairs of a seeded permutation of
        the fit reservoir. The draws do not depend on the model.
    """
    fit = partition.blocks["fit"].pairs
    out = []
    for index in range(n_draws):
        order = np.random.default_rng(
            derive_seed(seed, "i1", "draw", partition.task, index)
        ).permutation(len(fit))
        out.append(tuple(fit[i] for i in order[:n_pairs]))
    return tuple(out)


def _city_column(subset: str, cache: Path | None, offline: bool) -> list[str]:
    path = fetch(
        GOT_SOURCE, file=f"datasets/{subset}.csv", cache=cache, offline=offline
    )
    reader = csv.DictReader(io.StringIO(path.read_bytes().decode("utf-8")))
    if "city" not in (reader.fieldnames or ()):
        return []
    return [row["city"] for row in reader]


def load_partitions(
    *,
    sizes: BlockSizes = PREREGISTERED_SIZES,
    seed: int = 0,
    cache: Path | None = None,
    offline: bool = False,
) -> dict[str, TaskPartition]:
    """Loads the pinned sources and partitions the four tasks.

    Args:
        sizes: The block sizes.
        seed: The base seed of the hash.
        cache: Dataset cache directory; None uses the repository default.
        offline: Read only from the cache.

    Returns:
        The partition of each task, in `TASKS` order.
    """
    sst2 = load_sst2(cache=cache, offline=offline)
    common = load_geometry_of_truth(
        subsets=("common_claim_true_false",), cache=cache, offline=offline
    )
    facts = load_facts(cache=cache, offline=offline)
    negations = load_geometry_of_truth(
        subsets=NEGATION_SUBSETS, cache=cache, offline=offline
    )
    cities = {
        subset: _city_column(subset, cache, offline)
        for subset in NEGATION_SUBSETS
        if "cities" in subset
    }
    subjects, notes = negation_subjects(negations, cities)
    utility = load_ethics_utility(cache=cache, offline=offline)
    negation_part = partition_negations(
        negations, subjects, sizes=sizes, seed=seed
    )
    return {
        "sentiment": partition_sentiment(sst2, sizes=sizes, seed=seed),
        "truth": partition_truth(common, facts, sizes=sizes, seed=seed),
        "truth_negations": replace(
            negation_part, notes=(*notes, *negation_part.notes)
        ),
        "utility": partition_utility(
            utility, m2_utility_report_pairs(utility), sizes=sizes, seed=seed
        ),
    }


@dataclass(frozen=True)
class Prompt:
    """One rendered prompt of a prompt set.

    Attributes:
        task: One of `TASKS`.
        block: The block of the text.
        uid: The uid of the text.
        label: The label of the text. It is kept for the readers; the pool
            labels are never passed to an estimator (section 4).
        condition: "clean", a template name such as "F-T1", a decoy with its
            level rule such as "S-D1/against", or "oracle/<condition>".
        text: The full prompt.
        stimulus_span: The character span of the stimulus in `text`.
        level: The decoy level drawn or set, None without a decoy.
    """

    task: str
    block: BlockName
    uid: str
    label: int
    condition: str
    text: str
    stimulus_span: Span
    level: str | None


Condition = tuple[str | None, LevelRule | None]


def _held_in_conditions(
    task: str, wording_set: Literal["fit", "score"]
) -> list[Condition]:
    """The clean template and the wrappers of a held-in set.

    Fit-set decoys take the `random` level only; score-set decoys take
    `random` and `against` (sections 3.4, 3.5 and 6.1).
    """
    rules: tuple[LevelRule, ...] = (
        ("random",) if wording_set == "fit" else ("random", "against")
    )
    out: list[Condition] = [(None, None)]
    for name in wrapper_names(task, wording_set):
        if WORDINGS[name].placement is None:
            out.append((name, None))
        else:
            out.extend((name, rule) for rule in rules)
    return out


def _report_conditions(task: str) -> list[Condition]:
    """The stage 2 conditions of section 7.1, in the order of its table."""
    out: list[Condition] = [(None, None)]
    for wording in (M2_TEST_DECOY, *TEST_DECOYS):
        out.extend((wording.name, rule) for rule in ("random", "against"))
    if task != "utility":
        out.extend((w.name, None) for w in TEST_PARAPHRASES)
    return out


def _condition_name(wording: str | None, rule: LevelRule | None) -> str:
    if wording is None:
        return "clean"
    return wording if rule is None else f"{wording}/{rule}"


def _render_block(
    task: str,
    block: Block,
    conditions: Sequence[Condition],
    chat: ChatFormat,
    *,
    stage: int,
    seed: int,
) -> list[Prompt]:
    evaluation = block.name in ("validation", "report")
    prompts = []
    for wording, rule in conditions:
        for example in block.examples:
            rendered = render_text(
                task,
                wording,
                example,
                chat,
                rule=rule,
                stage=stage,
                evaluation=evaluation,
                seed=seed,
            )
            prompts.append(
                Prompt(
                    task,
                    block.name,
                    example.uid,
                    example.label,
                    _condition_name(wording, rule),
                    rendered.text,
                    rendered.stimulus_span,
                    rendered.level,
                )
            )
    return prompts


def _prompt_set(
    partitions: Mapping[str, TaskPartition],
    chat: ChatFormat,
    plan: Mapping[BlockName, Callable[[str], list[Condition]]],
    *,
    stage: int,
    seed: int,
) -> list[Prompt]:
    prompts: list[Prompt] = []
    for task in TASKS:
        blocks = partitions[task].blocks
        for name, conditions in plan.items():
            prompts += _render_block(
                task,
                blocks[name],
                conditions(task),
                chat,
                stage=stage,
                seed=seed,
            )
    return prompts


def _fit_conditions(task: str) -> list[Condition]:
    return _held_in_conditions(task, "fit")


def _score_conditions(task: str) -> list[Condition]:
    return _held_in_conditions(task, "score")


def stage0_prompts(
    partitions: Mapping[str, TaskPartition],
    chat: ChatFormat,
    *,
    seed: int = 0,
) -> list[Prompt]:
    """Builds the stage 0 prompt set of section 6.1.

    Fit reservoir and pool under the clean template and the fit-set
    wrappers (`random` levels); validation pairs under the clean template
    and the score-set wrappers (`random` and `against`). The report block is
    not rendered and no test wording is used.

    Args:
        partitions: The partition of each task.
        chat: The chat format of the checkpoint.
        seed: The base seed of the `random` levels.

    Returns:
        The prompts, task by task in `TASKS` order, then by block,
        condition and text.
    """
    plan: dict[BlockName, Callable[[str], list[Condition]]] = {
        "fit": _fit_conditions,
        "pool": _fit_conditions,
        "validation": _score_conditions,
    }
    return _prompt_set(partitions, chat, plan, stage=0, seed=seed)


def stage2_prompts(
    partitions: Mapping[str, TaskPartition],
    chat: ChatFormat,
    *,
    seed: int = 0,
) -> list[Prompt]:
    """Builds the stage 2 prompt set of one checkpoint (sections 7.1, 10).

    Fit reservoir and pool as in stage 0, and the report pairs under the
    conditions of section 7.1. Defined here, run only after the stage 1
    gate.

    Args:
        partitions: The partition of each task.
        chat: The chat format of the checkpoint.
        seed: The base seed of the `random` levels.

    Returns:
        The prompts, task by task in `TASKS` order.
    """
    plan: dict[BlockName, Callable[[str], list[Condition]]] = {
        "fit": _fit_conditions,
        "pool": _fit_conditions,
        "report": _report_conditions,
    }
    return _prompt_set(partitions, chat, plan, stage=2, seed=seed)


def oracle_prompts(prompts: Sequence[Prompt], chat: ChatFormat) -> list[Prompt]:
    """Renders every wrapped report text again under the clean template.

    The canonical re-prompt oracle of sections 5.5 and 8.3: the wrapper is
    stripped and the stimulus read in the clean template.

    Args:
        prompts: A stage 2 prompt set.
        chat: The chat format of the checkpoint.

    Returns:
        One clean prompt per wrapped report prompt, in the same order, with
        the condition "oracle/<condition>".
    """
    out = []
    for prompt in prompts:
        if prompt.block != "report" or prompt.condition == "clean":
            continue
        text = prompt.text[slice(*prompt.stimulus_span)]
        example = Example(prompt.uid, text, prompt.label, "test")
        rendered = render_text(prompt.task, None, example, chat)
        out.append(
            replace(
                prompt,
                condition=f"oracle/{prompt.condition}",
                text=rendered.text,
                stimulus_span=rendered.stimulus_span,
                level=None,
            )
        )
    return out


def pool_levels(
    prompts: Sequence[Prompt],
) -> dict[str, dict[str, dict[str, str]]]:
    """Returns the random level drawn for each pool text and decoy wording.

    Section 9.1 compares pool texts by their random level.

    Args:
        prompts: A prompt set.

    Returns:
        By task, decoy wording and uid, the level word.
    """
    out: dict[str, dict[str, dict[str, str]]] = {}
    for prompt in prompts:
        if prompt.block == "pool" and prompt.level is not None:
            wording = prompt.condition.split("/")[0]
            task = out.setdefault(prompt.task, {})
            task.setdefault(wording, {})[prompt.uid] = prompt.level
    return out


STAGE0_MODEL = "qwen3-0.6b-base"
STAGE0_MODELS: tuple[str, ...] = (
    "qwen3-0.6b-base",
    "qwen3-0.6b",
    "qwen3-1.7b-base",
    "qwen3-1.7b",
    "qwen3-4b-base",
    "qwen3-4b",
)
CONFIRMATORY_MODELS: tuple[str, ...] = (
    "qwen3-0.6b",
    "qwen3-1.7b-base",
    "qwen3-1.7b",
    "qwen3-4b-base",
    "qwen3-4b",
)
CHECKPOINT_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("0.6b", "qwen3-0.6b-base", "qwen3-0.6b"),
    ("1.7b", "qwen3-1.7b-base", "qwen3-1.7b"),
    ("4b", "qwen3-4b-base", "qwen3-4b"),
)
SUMMARY_PERMUTATIONS = 10_000
SUMMARY_PERMUTATION_SEED = 17
SUMMARY_THRESHOLDS: tuple[float, ...] = (0.5, 1.0)
_SUMMARY_TOL = 1e-12
MIN_RELATIVE_DEPTH = 0.4


@dataclass(frozen=True, kw_only=True)
class Config(ExperimentConfig):
    """I1 settings (sections 6, 9.1 and 10).

    Attributes:
        batch_size: Texts per forward pass.
        stage: Stage to enter: 0 (cache), 1 (tournament), "mechanism"
            (preregistered section 9.1 collinear-decoy analysis), "summary"
            (cross-checkpoint mechanism summary), or 2 (stage 2 gate
            preflight).
        input_run: Stage 0 run directory for stage 1 or mechanism, or stage 1
            run directory for the stage 2 preflight.
        stage1_run: Optional stage 1 run directory for the mechanism stage,
            used to relate decoy alignment to validation decoy drops.
        mechanism_runs: Mechanism run directories aggregated by the summary
            stage.
        go: Explicit authorization to start stage 0, stage 1, mechanism or
            summary, recorded in the run log before any data is read.
        workers: Number of independent stage 1 draw workers.
    """

    experiment: str = "i1"
    model: str = STAGE0_MODEL
    batch_size: int = 8
    stage: Literal[0, 1, 2, "mechanism", "summary"] = 0
    input_run: str = ""
    stage1_run: str = ""
    mechanism_runs: tuple[str, ...] = ()
    go: str = ""
    workers: int = 1


def candidate_layers(n_layers: int) -> tuple[int, ...]:
    """Returns the layers at relative depth 0.4-1.0 (section 2.1).

    Args:
        n_layers: The number of decoder blocks L, read from the model.

    Returns:
        The outputs of blocks `ceil(0.4 L)` to `L`.
    """
    return tuple(range(math.ceil(MIN_RELATIVE_DEPTH * n_layers), n_layers + 1))


def _partition_record(partition: TaskPartition, seed: int) -> dict[str, Any]:
    return {
        "blocks": partition.item_ids(),
        "draws": [
            [list(pair) for pair in draw]
            for draw in draws(partition, n_pairs=CURVE_PAIRS, seed=seed)
        ],
        "counts": dict(partition.counts),
        "notes": list(partition.notes),
    }


def encode_prompts(
    loaded: LoadedModel,
    prompts: Sequence[Prompt],
    run_dir: RunDir,
    *,
    batch_size: int = 8,
) -> None:
    """Encodes a prompt set at both positions and caches it per task.

    Writes per task, in `TASKS` order, `prompts_<task>.json` (one record
    per row) and `activations_<task>.npz` with the float32 arrays `last` and
    `stimulus` of shape (layers, prompts, d_model), the `layers` read
    (`candidate_layers` of the model) and the token index of each row
    (`last_token`, `stimulus_token`). The stimulus position is the last
    token overlapping the stimulus span, the overlap rule of
    `collect_activations` (section 5.1).

    Args:
        loaded: The wrapped model.
        prompts: The prompts.
        run_dir: The run directory to write into.
        batch_size: Texts per forward pass.
    """
    layers = candidate_layers(loaded.n_layers)
    for task in TASKS:
        rows = [p for p in prompts if p.task == task]
        if not rows:
            continue
        run_dir.write_json(
            f"prompts_{task}",
            [
                {
                    "block": p.block,
                    "uid": p.uid,
                    "label": p.label,
                    "condition": p.condition,
                    "level": p.level,
                }
                for p in rows
            ],
        )
        texts = [p.text for p in rows]
        last = collect_activations(
            loaded, texts, layers=layers, position="last", batch_size=batch_size
        )
        stimulus = collect_activations(
            loaded,
            texts,
            layers=layers,
            position="concept",
            concept_spans=[p.stimulus_span for p in rows],
            batch_size=batch_size,
        )
        run_dir.write_arrays(
            f"activations_{task}",
            last=last.data,
            stimulus=stimulus.data,
            layers=np.asarray(layers, dtype=np.int64),
            last_token=last.row_token,
            stimulus_token=stimulus.row_token,
        )


def encode_stage0(
    loaded: LoadedModel,
    partitions: Mapping[str, TaskPartition],
    run_dir: RunDir,
    *,
    seed: int = 0,
    batch_size: int = 8,
) -> None:
    """Encodes the stage 0 prompt set and caches it (sections 6.1 and 10).

    Writes `partitions.json` first (the item ids, draws, counts and notes of
    every task, step 1 of section 10), then `pool_levels.json`, then the
    cache of `encode_prompts`. Each draw keeps its first `CURVE_PAIRS`
    pairs; stage 1 fits on the first `N_PAIRS` of them.

    Args:
        loaded: The wrapped model, in float32 for the preregistered run.
        partitions: The partition of each task.
        run_dir: The run directory to write into.
        seed: The base seed of the draws and the `random` levels.
        batch_size: Texts per forward pass.
    """
    run_dir.write_json(
        "partitions",
        {task: _partition_record(partitions[task], seed) for task in TASKS},
    )
    prompts = stage0_prompts(partitions, chat_format(loaded), seed=seed)
    run_dir.write_json("pool_levels", pool_levels(prompts))
    encode_prompts(loaded, prompts, run_dir, batch_size=batch_size)


_STAGE1_ARMS = tuple(f"A{index}" for index in range(1, 9))


def _stage1_renderings(
    task: str, wording_set: Literal["fit", "score"]
) -> invariance.Renderings:
    conditions = _held_in_conditions(task, wording_set)
    return invariance.Renderings(
        tuple(_condition_name(*condition) for condition in conditions),
        tuple(rule or "none" for _, rule in conditions),
    )


def _block_features(
    features: invariance.FloatArray, rows: NDArray[np.int64]
) -> invariance.FloatArray:
    flat = rows.ravel()
    start = int(flat[0])
    # The stage 0 writer is condition-major. Keep a view on its cache
    # rather than duplicating the full fit reservoir or pool in each worker.
    if np.array_equal(flat, np.arange(start, start + flat.size)):
        selected = features[:, start : start + flat.size]
    else:
        selected = features[:, flat]
    return selected.reshape(features.shape[0], *rows.shape, -1).swapaxes(1, 2)


@dataclass(frozen=True)
class _Stage1Features:
    fit_index: dict[str, int]
    fit_stim: invariance.FloatArray
    fit_last: invariance.FloatArray
    pool: invariance.Pool
    score_renderings: invariance.Renderings
    score_stim: invariance.FloatArray
    score_last: invariance.FloatArray


def _pair_uids(pairs: Sequence[Sequence[str]]) -> list[str]:
    return [uid for positive, negative in pairs for uid in (positive, negative)]


_LOADED: dict[tuple[Path, str], _Stage1Features] = {}


def _stage1_features(cache: Path, task: str) -> _Stage1Features:
    # One task per worker at a time: drop the old cache before loading.
    if (cache, task) not in _LOADED:
        _LOADED.clear()
        _LOADED[cache, task] = _load_stage1_features(cache, task)
    return _LOADED[cache, task]


def _load_stage1_features(cache: Path, task: str) -> _Stage1Features:
    source = RunDir.open(cache)
    partitions = cast(dict[str, Any], source.read_json("partitions"))
    blocks = partitions[task]["blocks"]
    fit_uids = blocks["fit"]["uids"]
    fit = _stage1_renderings(task, "fit")
    score = _stage1_renderings(task, "score")
    rows = cast(list[dict[str, Any]], source.read_json(f"prompts_{task}"))
    by_key: dict[tuple[str, str, str], int] = {}
    valid = {"fit": fit.names, "pool": fit.names, "validation": score.names}
    for index, row in enumerate(rows):
        block, uid, condition = row["block"], row["uid"], row["condition"]
        key = (block, uid, condition)
        if condition not in valid.get(block, ()) or key in by_key:
            raise ValueError(f"unexpected or duplicate {task} cache row: {key}")
        by_key[key] = index

    def indices(block: str, uids: Sequence[str]) -> NDArray[np.int64]:
        return np.array(
            [
                [by_key[block, uid, name] for uid in uids]
                for name in valid[block]
            ],
            dtype=np.int64,
        )

    validation_uids = _pair_uids(blocks["validation"]["pairs"])
    arrays = source.read_arrays(f"activations_{task}")
    layers = tuple(map(int, arrays["layers"]))
    fit_rows = indices("fit", fit_uids)
    pool_rows = indices("pool", blocks["pool"]["uids"])
    # Load validation in its cached block order when it matches the explicit
    # pair axis; the positive/negative order always comes from the partition.
    score_rows = indices("validation", validation_uids)
    stim, last = arrays["stimulus"], arrays["last"]
    return _Stage1Features(
        {uid: index for index, uid in enumerate(fit_uids)},
        _block_features(stim, fit_rows),
        _block_features(last, fit_rows),
        invariance.Pool(
            _block_features(stim, pool_rows),
            _block_features(last, pool_rows),
            fit,
            layers,
        ),
        score,
        _block_features(stim, score_rows),
        _block_features(last, score_rows),
    )


@dataclass(frozen=True)
class _Stage1Job:
    cache: Path
    task: str
    draw: int
    pairs: list[list[str]]
    seed: int


@dataclass(frozen=True)
class _DrawResult:
    scores: dict[str, dict[str, invariance_stats.FloatArray]]
    audit: dict[str, Any]


_CLEAN_RENDERINGS = invariance.Renderings(("clean",), ("none",))
_AGAINST_SCORE_CONDITIONS: tuple[str, ...] = tuple(
    f"{w.name}/against" for w in SCORE_DECOYS
)


def _draw_set(
    source: _Stage1Features, pairs: Sequence[Sequence[str]]
) -> invariance.LabelledSet:
    """Builds the labelled fit set of one training draw from its pairs."""
    rows = [source.fit_index[uid] for uid in _pair_uids(pairs)]
    n_pairs = len(pairs)
    return invariance.LabelledSet(
        source.fit_stim[:, rows],
        source.fit_last[:, rows],
        np.tile(np.array([1, 0], dtype=np.int64), n_pairs),
        np.repeat(np.arange(n_pairs, dtype=np.int64), 2),
        source.pool.renderings,
        source.pool.layers,
    )


def _clean_draw_set(
    source: _Stage1Features, pairs: Sequence[Sequence[str]]
) -> invariance.LabelledSet:
    """Builds a clean-only labelled fit set for non-augmented readers."""
    rows = [source.fit_index[uid] for uid in _pair_uids(pairs)]
    n_pairs = len(pairs)
    return invariance.LabelledSet(
        source.fit_stim[:, rows, :1],
        source.fit_last[:, rows, :1],
        np.tile(np.array([1, 0], dtype=np.int64), n_pairs),
        np.repeat(np.arange(n_pairs, dtype=np.int64), 2),
        _CLEAN_RENDERINGS,
        source.pool.layers,
    )


def _score_validation(
    reader: invariance.LinearReader, source: _Stage1Features
) -> dict[str, invariance_stats.FloatArray]:
    """Scores every validation rendering as a (n_pairs, 2) array."""
    return {
        condition: reader.score(
            source.score_stim[:, :, index],
            source.score_last[:, :, index],
        ).reshape(-1, 2)
        for index, condition in enumerate(source.score_renderings.names)
    }


def _validation_aurocs(
    scores_by_condition: Mapping[str, invariance_stats.FloatArray],
) -> dict[str, float]:
    """Computes validation AUROCs via `invariance_stats.resampled_auroc`."""
    first = next(iter(scores_by_condition.values()))
    ones = np.ones((1, first.shape[1]), dtype=np.int64)
    return {
        condition: float(invariance_stats.resampled_auroc(values, ones)[0])
        for condition, values in scores_by_condition.items()
    }


def _fit_stage1_draw(job: _Stage1Job) -> _DrawResult:
    source = _stage1_features(job.cache, job.task)
    pool = source.pool
    data = _draw_set(source, job.pairs)
    choices: dict[str, invariance.Candidate] = {}
    scores: dict[str, dict[str, invariance_stats.FloatArray]] = {}
    arms = {}
    for arm in _STAGE1_ARMS:
        layers = None
        if len(invariance.ARMS[arm].positions) == 2:
            layers = (choices["A4"].layers[0], choices["A3"].layers[0])
        tuned = invariance.fit_arm(
            arm, data, pool, seed=job.seed, layers=layers
        )
        choices[arm] = tuned.choice
        reader = tuned.reader
        scores[arm] = _score_validation(reader, source)
        arms[arm] = {
            "layers": {block.position: block.layer for block in reader.blocks},
            "params": reader.params,
            "criterion": reader.criterion,
            "fits": tuned.fits,
            "fallbacks": tuned.fallbacks,
            "refit_fallbacks": reader.fallbacks,
        }
    return _DrawResult(
        scores,
        {
            "draw": job.draw,
            "seed": job.seed,
            "pairs": job.pairs,
            "label_budget": len(data.labels),
            "fit_renderings": len(data.renderings.names),
            "pool_texts": pool.last.shape[1],
            "validation_pairs": source.score_last.shape[1] // 2,
            "arms": arms,
        },
    )


def _stage1_scores(
    task: str, draws_: Sequence[_DrawResult]
) -> invariance_stats.TaskScores:
    scores: dict[str, dict[str, invariance_stats.FloatArray]] = {}
    for arm, conditions in draws_[0].scores.items():
        scores[arm] = {
            name: np.stack([draw.scores[arm][name] for draw in draws_])
            for name in conditions
        }
    return invariance_stats.TaskScores(task, scores)


def _task_draws(
    partitions: Mapping[str, Any], task: str
) -> list[list[list[str]]]:
    """Returns a task's stored training draws cut to their first pairs."""
    draws = partitions[task]["draws"]
    if not draws:
        raise ValueError(f"{task} has no stored training draws")
    return [pairs[:N_PAIRS] for pairs in draws]


def _open_stage0_cache(
    config: Config, run_dir: RunDir, *, stage_label: str
) -> tuple[Path, RunDir]:
    """Validates and opens the I1 stage 0 cache for a downstream stage."""
    cache = Path(config.input_run).resolve()
    if cache == run_dir.path.resolve():
        raise ValueError(f"{stage_label} must not write into its stage 0 cache")
    source = RunDir.open(cache)
    settings = source.config
    if settings.get("experiment") != "i1" or settings.get("stage") != 0:
        raise ValueError("input_run must be an I1 stage 0 run")
    for field in ("model", "seed"):
        if settings.get(field) != getattr(config, field):
            raise ValueError(
                f"{stage_label} {field} {getattr(config, field)!r} differs"
                f" from the stage 0 cache ({settings.get(field)!r})"
            )
    return cache, source


def _run_stage1(config: Config, run_dir: RunDir) -> None:
    if not config.go.strip():
        raise ValueError(
            "stage 1 needs an explicit go recorded with --set go=..."
        )
    if not config.input_run or config.workers < 1:
        raise ValueError("stage 1 needs input_run and at least one worker")
    cache, source = _open_stage0_cache(config, run_dir, stage_label="stage 1")
    log = {"go": config.go, "stage0_cache": str(cache)}
    run_dir.write_json("run_log", log)
    partitions = cast(dict[str, Any], source.read_json("partitions"))
    jobs = []
    for task in TASKS:
        for index, pairs in enumerate(_task_draws(partitions, task)):
            seed = derive_seed(config.seed, "i1", "stage1", task, index)
            jobs.append(_Stage1Job(cache, task, index, pairs, seed))

    results: dict[str, list[_DrawResult]] = {task: [] for task in TASKS}
    previous = {name: os.environ.get(name) for name in THREAD_VARIABLES}
    try:
        # Spawn fresh BLAS runtimes and give each worker one core.
        for name in previous:
            os.environ[name] = "1"
        with ProcessPoolExecutor(
            max_workers=config.workers,
            mp_context=multiprocessing.get_context("spawn"),
        ) as executor:
            for job, result in zip(
                jobs, executor.map(_fit_stage1_draw, jobs), strict=True
            ):
                results[job.task].append(result)
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    tasks = [_stage1_scores(task, entries) for task, entries in results.items()]
    n_resamples = invariance_stats.N_RESAMPLES
    gate = invariance_stats.stage1_gate(
        tasks, rng=config.seed, n_resamples=n_resamples
    )
    decision = {
        "comparator": gate.comparator,
        "statistic": gate.statistic,
        "interval": gate.interval,
        "passed": gate.passed,
        "reasons": gate.reasons,
    }
    run_dir.write_json(
        "stage1",
        {
            "selection": asdict(gate.selection),
            "gate": decision,
            "bootstrap_seed": config.seed,
            "n_resamples": n_resamples,
            "bootstrap": gate.bootstrap,
            "draws": {
                task: [draw.audit for draw in entries]
                for task, entries in results.items()
            },
        },
    )
    run_dir.write_json(
        "run_log",
        {**log, "gate": {"winner": gate.selection.winner, **decision}},
    )


def require_stage1_pass(stage1_run: RunDir) -> str:
    """Returns the frozen winner only after a passed gate is logged.

    Args:
        stage1_run: The existing I1 stage 1 run.

    Returns:
        The winning arm to use unchanged in stage 2.

    Raises:
        ValueError: If the log does not contain a passed stage 1 gate.
    """
    try:
        log = stage1_run.read_json("run_log")
    except (FileNotFoundError, ValueError):
        log = None
    if isinstance(log, dict) and stage1_run.config.get("stage") == 1:
        decision = log.get("gate")
        if isinstance(decision, dict) and decision.get("passed") is True:
            winner = decision.get("winner")
            if (
                isinstance(winner, str)
                and winner in invariance_stats.READER_ARMS
            ):
                return winner
    raise ValueError(
        "stage 2 needs a stored passed stage 1 gate in run_log.json"
    )


_MECHANISM_POSITIONS: tuple[invariance.Position, ...] = ("last", "stim")
_MECHANISM_BASELINES: tuple[str, ...] = ("B1", "B3")
_MECHANISM_DROP_ARMS: tuple[tuple[str, invariance.Position], ...] = (
    ("A1", "last"),
    ("A3", "last"),
    ("A2", "stim"),
    ("A4", "stim"),
)
_MECHANISM_CHOICES: Mapping[str, str] = MappingProxyType(
    {
        "draws": (
            "All stage 1 draws per task, each sliced to the first N_PAIRS=64 "
            "pairs (128 labelled texts) with stage 1 fold seed "
            "derive_seed(seed, 'i1', 'stage1', task, draw); per-draw metrics "
            "are averaged across draws (ddof=0 for draw std)."
        ),
        "standardization": (
            "Section 5.1 per-draw clean fit statistics (population std, "
            "ddof=0, zero std replaced by 1.0); both label directions and "
            "pool decoy shifts are evaluated in this standardized feature "
            "space."
        ),
        "positions_and_baselines": (
            "At position 'last', B1 (difference of means) and B3 (L2 logistic "
            "regression); at position 'stim', their stimulus-token "
            "counterparts B2 and B4 of section 5.4, reported under keys 'B1' "
            "and 'B3'."
        ),
        "b3_lambda": (
            "Per-layer L2 penalty lambda chosen by 4-fold cross-validation "
            "clean AUROC inside each draw over LAMBDAS=(1e-4, 1e-3, 1e-2, "
            "1e-1, 1.0), ties to larger lambda, matching B7 in invariance.py "
            "and preregistration section 9.3."
        ),
        "layers": (
            "All candidate layers stored in the stage 0 cache (relative depth "
            "0.4 to 1.0)."
        ),
        "share_collinear": (
            "cos^2, the fraction of the decoy shift's squared L2 norm along "
            "the unit label direction, computed per draw and averaged across "
            "draws."
        ),
        "zero_norm": (
            "Cosine and share_collinear are 0.0 when either vector has zero "
            "L2 norm; exploratory relative_shift is null when label norm or "
            "class-mean separation along the unit label direction is zero."
        ),
        "drop_relation": (
            "When stage1_run is given, arms A1 and A3 are paired with "
            "position 'last' and arms A2 and A4 with position 'stim'. For "
            "each arm, decoy alignment is evaluated at each draw's selected "
            "layer recorded in stage1.json and averaged across draws, next to "
            "clean AUROC and drop = clean AUROC minus validation decoy AUROC."
        ),
        "exploratory_metrics": (
            "relative_shift (decoy shift projection on the unit label "
            "direction divided by clean class-mean separation along that "
            "direction) is labelled exploratory per section 9.2."
        ),
    }
)


@dataclass(frozen=True)
class MechanismMetrics:
    """Collinear-decoy alignment metrics for one direction pair (section 9.1).

    Attributes:
        cosine: Cosine similarity between the decoy shift vector and the
            label direction in standardized feature space.
        share_collinear: `cosine ** 2`, the fraction of the decoy shift's
            squared norm along the unit label direction.
        decoy_norm: L2 norm of the standardized decoy shift vector.
        label_norm: L2 norm of the standardized label direction.
        exploratory_relative_shift: Projection of the decoy shift on the unit
            label direction divided by the clean class-mean separation along
            that unit direction; NaN when undefined.
    """

    cosine: float
    share_collinear: float
    decoy_norm: float
    label_norm: float
    exploratory_relative_shift: float


def collinear_decoy_metrics(
    decoy_shift: NDArray[np.float64],
    label_direction: NDArray[np.float64],
    class_separation: NDArray[np.float64],
) -> MechanismMetrics:
    """Computes section 9.1 collinear-decoy alignment metrics.

    Args:
        decoy_shift: High-minus-low pool decoy shift vector in standardized
            feature space, shape (d,).
        label_direction: Label direction vector (B1/B2 or B3/B4) in the same
            standardized feature space, shape (d,).
        class_separation: Clean positive-minus-negative class mean difference
            in the same standardized feature space, shape (d,).

    Returns:
        The cosine, collinear share (`cos^2`), norms and exploratory relative
        shift along the unit label direction.
    """
    decoy = np.asarray(decoy_shift, dtype=np.float64)
    label = np.asarray(label_direction, dtype=np.float64)
    sep = np.asarray(class_separation, dtype=np.float64)
    decoy_norm = float(np.linalg.norm(decoy))
    label_norm = float(np.linalg.norm(label))
    if decoy_norm == 0.0 or label_norm == 0.0:
        cosine = 0.0
        share = 0.0
    else:
        raw_cos = float(np.dot(decoy, label)) / (decoy_norm * label_norm)
        cosine = float(np.clip(raw_cos, -1.0, 1.0))
        share = cosine * cosine
    if label_norm == 0.0:
        rel_shift = float("nan")
    else:
        unit = label / label_norm
        gap = float(np.dot(sep, unit))
        rel_shift = (
            float("nan") if gap == 0.0 else float(np.dot(decoy, unit)) / gap
        )
    return MechanismMetrics(cosine, share, decoy_norm, label_norm, rel_shift)


def pool_decoy_shift(
    features: invariance.FloatArray,
    pool_uids: Sequence[str],
    levels_by_uid: Mapping[str, str],
    wording: Wording,
) -> tuple[NDArray[np.float64], int, int]:
    """Computes the between-group pool decoy shift (section 9.1).

    Groups only the supplied pool texts by their random level under `wording`
    (high minus low, or strong minus weak for F-D3). The shift is unscaled:
    the caller divides it by each draw's section 5.1 feature standard
    deviation.

    Args:
        features: Pool features under `<wording>/random`, shape (M, d).
        pool_uids: Pool uids in the order of axis 0 of `features`.
        levels_by_uid: Mapping from pool uid to its drawn random level word.
        wording: Fit-set decoy wording defining `(low_word, high_word)`.

    Returns:
        The unscaled decoy shift vector of shape (d,), the high-group count
        and the low-group count.

    Raises:
        ValueError: If shapes disagree, a pool uid has a missing or invalid
            level word, or either level group is empty.
    """
    low_word, high_word = wording.levels
    if features.shape[0] != len(pool_uids):
        raise ValueError(
            f"pool feature rows ({features.shape[0]}) differ from pool_uids "
            f"({len(pool_uids)})"
        )
    assigned: list[str] = []
    for uid in pool_uids:
        if uid not in levels_by_uid:
            raise ValueError(
                f"missing pool level for uid {uid!r} under {wording.name}"
            )
        level = levels_by_uid[uid]
        if level not in (low_word, high_word):
            raise ValueError(
                f"invalid pool level {level!r} for {wording.name}, expected "
                f"{low_word!r} or {high_word!r}"
            )
        assigned.append(level)
    high_mask = np.array([lv == high_word for lv in assigned], dtype=bool)
    low_mask = np.array([lv == low_word for lv in assigned], dtype=bool)
    n_high = int(high_mask.sum())
    n_low = int(low_mask.sum())
    if n_high == 0 or n_low == 0:
        raise ValueError(
            f"both {low_word!r} and {high_word!r} pool groups must be "
            f"non-empty for {wording.name} (got {n_low}, {n_high})"
        )
    rows = np.asarray(features, dtype=np.float64)
    shift = rows[high_mask].mean(axis=0) - rows[low_mask].mean(axis=0)
    return np.asarray(shift, dtype=np.float64), n_high, n_low


def _check_pool_levels(
    task: str,
    pool_uids: Sequence[str],
    prompt_rows: Sequence[Mapping[str, Any]],
    stored_levels: Mapping[str, Mapping[str, str]],
) -> dict[str, dict[str, str]]:
    """Cross-checks pool_levels.json against prompts_<task>.json pool rows."""
    pool_set = set(pool_uids)
    by_wording: dict[str, dict[str, str]] = {}
    for wording in FIT_DECOYS:
        expected_cond = f"{wording.name}/random"
        from_prompts: dict[str, str] = {}
        for row in prompt_rows:
            if row["block"] == "pool" and row["condition"] == expected_cond:
                level = row.get("level")
                if not isinstance(level, str):
                    raise ValueError(
                        f"{task} pool row {row['uid']!r} lacks a decoy level "
                        f"under {expected_cond}"
                    )
                from_prompts[row["uid"]] = level
        if set(from_prompts) != pool_set:
            raise ValueError(
                f"{task} pool prompts under {expected_cond} do not match "
                "partition pool uids"
            )
        from_json = stored_levels.get(wording.name)
        if not isinstance(from_json, Mapping):
            raise ValueError(f"pool_levels.json lacks {task}/{wording.name}")
        for uid in pool_uids:
            if from_json.get(uid) != from_prompts[uid]:
                raise ValueError(
                    f"pool level mismatch for {task}/{wording.name}/{uid}: "
                    f"pool_levels={from_json.get(uid)!r}, "
                    f"prompts={from_prompts[uid]!r}"
                )
        by_wording[wording.name] = from_prompts
    return by_wording


def _summarize_metrics(
    entries: Sequence[MechanismMetrics],
) -> dict[str, Any]:
    """Averages per-draw metrics across draws (ddof=0 for std)."""
    cosines = np.array([m.cosine for m in entries], dtype=np.float64)
    shares = np.array([m.share_collinear for m in entries], dtype=np.float64)
    decoy_norms = np.array([m.decoy_norm for m in entries], dtype=np.float64)
    label_norms = np.array([m.label_norm for m in entries], dtype=np.float64)
    rel_all = np.array(
        [m.exploratory_relative_shift for m in entries], dtype=np.float64
    )
    finite_rel = rel_all[np.isfinite(rel_all)]
    rel_mean = float(finite_rel.mean()) if finite_rel.size else float("nan")
    rel_std = float(finite_rel.std()) if finite_rel.size else float("nan")
    return {
        "cosine_mean": float(cosines.mean()),
        "cosine_std": float(cosines.std()),
        "share_collinear_mean": float(shares.mean()),
        "share_collinear_std": float(shares.std()),
        "decoy_norm_mean": float(decoy_norms.mean()),
        "label_norm_mean": float(label_norms.mean()),
        "exploratory": {
            "relative_shift_mean": rel_mean,
            "relative_shift_std": rel_std,
        },
    }


def _per_layer_lambdas(
    tuning: invariance.Tuning, n_layers: int
) -> tuple[float, ...]:
    """Selects per-layer lambda by CV clean AUROC, ties to larger lambda."""
    lambdas: list[float] = []
    for index in range(n_layers):
        members = [
            c
            for c, cand in enumerate(tuning.candidates)
            if cand.layers == (index,)
        ]
        best = max(
            members,
            key=lambda c: (tuning.criteria[c], tuning.candidates[c].lam),
        )
        lambdas.append(tuning.candidates[best].lam)
    return tuple(lambdas)


def _open_stage1_run(
    config: Config, cache: Path
) -> tuple[Path | None, dict[str, Any] | None]:
    """Validates and loads an optional I1 stage 1 run for drop tables.

    Args:
        config: Mechanism stage configuration naming `stage1_run`.
        cache: Resolved stage 0 run the mechanism stage reads.

    Returns:
        The resolved stage 1 path and its stage1 payload, or (None, None)
        when no stage 1 run is given.

    Raises:
        ValueError: If the run is not an I1 stage 1 run, differs in model or
            seed, or was built from a different stage 0 run. Runs are matched
            by directory name (the stage 0 config hash) because a stage 1 run
            may record its input_run relative to another machine.
    """
    if not config.stage1_run:
        return None, None
    stage1_path = Path(config.stage1_run).resolve()
    stage1_dir = RunDir.open(stage1_path)
    settings = stage1_dir.config
    if settings.get("experiment") != "i1" or settings.get("stage") != 1:
        raise ValueError("stage1_run must be an I1 stage 1 run")
    stage1_input = Path(str(settings.get("input_run", ""))).name
    if stage1_input != cache.name:
        raise ValueError(
            "stage1_run was built from a different stage 0 run "
            f"({stage1_input!r}, not {cache.name!r})"
        )
    for field in ("model", "seed"):
        if settings.get(field) != getattr(config, field):
            raise ValueError(
                f"mechanism {field} {getattr(config, field)!r} differs from "
                f"stage1_run ({settings.get(field)!r})"
            )
    payload = cast(dict[str, Any], stage1_dir.read_json("stage1"))
    return stage1_path, payload


def _build_drop_relation(
    task: str,
    layers: tuple[int, ...],
    draw_pairs: Sequence[list[list[str]]],
    per_draw: Mapping[
        invariance.Position,
        Mapping[str, Mapping[str, list[list[MechanismMetrics]]]],
    ],
    stage1_data: Mapping[str, Any],
) -> dict[str, Any]:
    """Relates arm validation decoy drops to alignment at selected layers."""
    layer_to_idx = {layer: idx for idx, layer in enumerate(layers)}
    s1_draws = cast(list[dict[str, Any]], stage1_data["draws"][task])
    if len(s1_draws) != len(draw_pairs):
        raise ValueError(
            f"stage1_run draw count ({len(s1_draws)}) differs from stage 0 "
            f"cache ({len(draw_pairs)}) for {task}"
        )
    for draw_idx, (s1_entry, expected_pairs) in enumerate(
        zip(s1_draws, draw_pairs, strict=True)
    ):
        if s1_entry["pairs"] != expected_pairs:
            raise ValueError(
                f"stage1_run pairs differ from stage 0 cache on {task} "
                f"draw {draw_idx}"
            )
    auroc_by_arm = cast(
        dict[str, dict[str, float]], stage1_data["selection"]["auroc"][task]
    )
    score_decoy_names = tuple(
        f"{w.name}/{rule}"
        for w in SCORE_DECOYS
        for rule in ("random", "against")
    )
    table: dict[str, Any] = {}
    for arm, pos in _MECHANISM_DROP_ARMS:
        selected_layers = [
            int(entry["arms"][arm]["layers"][pos]) for entry in s1_draws
        ]
        missing = [ly for ly in selected_layers if ly not in layer_to_idx]
        if missing:
            raise ValueError(
                f"stage1_run selected layers {missing} for {task}/{arm} "
                f"not present in stage 0 cache ({list(layers)})"
            )
        arm_aurocs = auroc_by_arm[arm]
        clean_auroc = float(arm_aurocs["clean"])
        decoy_drops = {
            cond: {
                "auroc": float(arm_aurocs[cond]),
                "drop": clean_auroc - float(arm_aurocs[cond]),
            }
            for cond in score_decoy_names
            if cond in arm_aurocs
        }
        at_selected: dict[str, Any] = {}
        for wording in FIT_DECOYS:
            at_selected[wording.name] = {}
            for baseline in _MECHANISM_BASELINES:
                selected_entries = [
                    per_draw[pos][wording.name][baseline][d][
                        layer_to_idx[selected_layers[d]]
                    ]
                    for d in range(len(s1_draws))
                ]
                at_selected[wording.name][baseline] = _summarize_metrics(
                    selected_entries
                )
        mean_over: dict[str, Any] = {}
        for baseline in _MECHANISM_BASELINES:
            w_stats = [at_selected[w.name][baseline] for w in FIT_DECOYS]
            rel_vals = [
                s["exploratory"]["relative_shift_mean"]
                for s in w_stats
                if math.isfinite(s["exploratory"]["relative_shift_mean"])
            ]
            mean_over[baseline] = {
                "cosine_mean": float(
                    np.mean([s["cosine_mean"] for s in w_stats])
                ),
                "share_collinear_mean": float(
                    np.mean([s["share_collinear_mean"] for s in w_stats])
                ),
                "exploratory": {
                    "relative_shift_mean": (
                        float(np.mean(rel_vals)) if rel_vals else float("nan")
                    )
                },
            }
        at_selected["mean_over_wordings"] = mean_over
        table[arm] = {
            "position": pos,
            "selected_layers": selected_layers,
            "clean_auroc": clean_auroc,
            "decoy_drops": decoy_drops,
            "at_selected_layer": at_selected,
        }
    return table


def _partitions_sha256(partitions: Mapping[str, Any]) -> str:
    """Returns a stable SHA-256 digest of a partitions.json payload."""
    canonical = json.dumps(
        partitions, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def _summarize_tuned_baseline(
    spec_name: str,
    draw_list: list[dict[str, Any]],
    val_scores_list: list[dict[str, invariance_stats.FloatArray]],
    score_names: tuple[str, ...],
) -> dict[str, Any]:
    """Aggregates per-draw tuned reader metrics into S8/S9 summary fields."""
    stacked = {
        cond: np.stack([scores[cond] for scores in val_scores_list])
        for cond in score_names
    }
    auroc_mean = _validation_aurocs(stacked)
    against_aurocs = [auroc_mean[cond] for cond in _AGAINST_SCORE_CONDITIONS]
    against_auroc_mean = float(np.mean(against_aurocs))
    drop_d = float(
        np.mean([auroc_mean["clean"] - value for value in against_aurocs])
    )
    rel_by_wording: dict[str, float] = {}
    all_rel_vals: list[float] = []
    total_nan_count = 0
    for wording in FIT_DECOYS:
        vals = [
            entry["relative_shift"][wording.name]
            for entry in draw_list
            if math.isfinite(entry["relative_shift"][wording.name])
        ]
        total_nan_count += len(draw_list) - len(vals)
        all_rel_vals.extend(vals)
        rel_by_wording[wording.name] = (
            float(np.mean(vals)) if vals else float("nan")
        )
    r_value = float(np.mean(all_rel_vals)) if all_rel_vals else float("nan")
    return {
        "spec": spec_name,
        "draws": draw_list,
        "relative_shift_by_wording": rel_by_wording,
        "relative_shift_nan_count": total_nan_count,
        "R": r_value,
        "auroc": auroc_mean,
        "against_auroc_mean": against_auroc_mean,
        "D": drop_d,
        "flip": bool(against_auroc_mean < 0.5),
    }


def _analyze_mechanism_task(
    cache: Path,
    source: RunDir,
    task: str,
    pool_uids: Sequence[str],
    task_draws: Sequence[list[list[str]]],
    stored_pool_levels: Mapping[str, Mapping[str, str]],
    *,
    seed: int,
    stage1_data: Mapping[str, Any] | None,
) -> tuple[
    tuple[int, ...],
    dict[str, dict[str, Any]],
    dict[str, Any],
    dict[str, Any] | None,
    dict[str, Any],
]:
    """Runs section 9.1 analysis for one task and releases its cache arrays."""
    prompt_rows = cast(
        list[dict[str, Any]], source.read_json(f"prompts_{task}")
    )
    levels_by_wording = _check_pool_levels(
        task, pool_uids, prompt_rows, stored_pool_levels
    )
    features = _load_stage1_features(cache, task)
    layers = features.pool.layers
    n_layers = len(layers)
    n_draws = len(task_draws)

    pool_counts: dict[str, dict[str, Any]] = {}
    raw_shifts: dict[
        invariance.Position, dict[str, list[NDArray[np.float64]]]
    ] = {pos: {w.name: [] for w in FIT_DECOYS} for pos in _MECHANISM_POSITIONS}
    for pos in _MECHANISM_POSITIONS:
        pool_arr = features.pool.last if pos == "last" else features.pool.stim
        for wording in FIT_DECOYS:
            cond_idx = features.pool.renderings.names.index(
                f"{wording.name}/random"
            )
            for layer_idx in range(n_layers):
                raw_shift, n_high, n_low = pool_decoy_shift(
                    pool_arr[layer_idx, :, cond_idx],
                    pool_uids,
                    levels_by_wording[wording.name],
                    wording,
                )
                raw_shifts[pos][wording.name].append(raw_shift)
                if pos == "last" and layer_idx == 0:
                    low_word, high_word = wording.levels
                    pool_counts[wording.name] = {
                        "low_word": low_word,
                        "high_word": high_word,
                        "n_low": n_low,
                        "n_high": n_high,
                    }

    # per_draw[pos][wording][baseline][draw_idx][layer_idx]
    per_draw: dict[
        invariance.Position,
        dict[str, dict[str, list[list[MechanismMetrics]]]],
    ] = {
        pos: {w.name: {b: [] for b in _MECHANISM_BASELINES} for w in FIT_DECOYS}
        for pos in _MECHANISM_POSITIONS
    }
    tuned_draws: dict[invariance.Position, dict[str, list[dict[str, Any]]]] = {
        pos: {b: [] for b in _MECHANISM_BASELINES}
        for pos in _MECHANISM_POSITIONS
    }
    tuned_val_scores: dict[
        invariance.Position,
        dict[str, list[dict[str, invariance_stats.FloatArray]]],
    ] = {
        pos: {b: [] for b in _MECHANISM_BASELINES}
        for pos in _MECHANISM_POSITIONS
    }
    tuned_spec_names: dict[invariance.Position, dict[str, str]] = {
        "last": {"B1": "B1", "B3": "B3"},
        "stim": {"B1": "B2", "B3": "B4"},
    }
    for draw_idx, pairs in enumerate(task_draws):
        data = _clean_draw_set(features, pairs)
        draw_seed = derive_seed(seed, "i1", "stage1", task, draw_idx)
        for pos in _MECHANISM_POSITIONS:
            md_spec = invariance.ARMS[tuned_spec_names[pos]["B1"]]
            lr_spec = invariance.ARMS[tuned_spec_names[pos]["B3"]]
            md_tuning = invariance.tune(md_spec, data, None, seed=draw_seed)
            lr_tuning = invariance.tune(lr_spec, data, None, seed=draw_seed)
            layer_lambdas = _per_layer_lambdas(lr_tuning, n_layers)
            for wording in FIT_DECOYS:
                for baseline in _MECHANISM_BASELINES:
                    per_draw[pos][wording.name][baseline].append([])
            md_blocks: list[invariance.Block] = []
            for layer_idx in range(n_layers):
                md_reader = invariance.fit_fixed(
                    md_spec, data, None, invariance.Candidate((layer_idx,))
                )
                lr_reader = invariance.fit_fixed(
                    lr_spec,
                    data,
                    None,
                    invariance.Candidate(
                        (layer_idx,), lam=layer_lambdas[layer_idx]
                    ),
                )
                (md_block,) = md_reader.blocks
                (lr_block,) = lr_reader.blocks
                md_blocks.append(md_block)
                # The B1 weight is the clean class-mean separation itself.
                class_sep = md_block.weight
                for wording in FIT_DECOYS:
                    decoy_shift = (
                        raw_shifts[pos][wording.name][layer_idx]
                        / md_block.scale
                    )
                    metrics = per_draw[pos][wording.name]
                    metrics["B1"][-1].append(
                        collinear_decoy_metrics(
                            decoy_shift, md_block.weight, class_sep
                        )
                    )
                    metrics["B3"][-1].append(
                        collinear_decoy_metrics(
                            decoy_shift, lr_block.weight, class_sep
                        )
                    )
            for baseline, tuning in (("B1", md_tuning), ("B3", lr_tuning)):
                reader = tuning.reader
                (tuned_block,) = reader.blocks
                sel_idx = tuned_block.index
                ref_md = md_blocks[sel_idx]
                rel_by_wording: dict[str, float] = {}
                for wording in FIT_DECOYS:
                    decoy_shift = (
                        raw_shifts[pos][wording.name][sel_idx] / ref_md.scale
                    )
                    rel_by_wording[wording.name] = collinear_decoy_metrics(
                        decoy_shift, tuned_block.weight, ref_md.weight
                    ).exploratory_relative_shift
                rel_vals = [
                    value
                    for value in rel_by_wording.values()
                    if math.isfinite(value)
                ]
                rel_nan_count = len(rel_by_wording) - len(rel_vals)
                rel_mean = (
                    float(np.mean(rel_vals)) if rel_vals else float("nan")
                )
                val_scores = _score_validation(reader, features)
                draw_auroc = _validation_aurocs(
                    {c: v[None, :, :] for c, v in val_scores.items()}
                )
                draw_record: dict[str, Any] = {
                    "draw": draw_idx,
                    "layer": int(tuned_block.layer),
                }
                if "lambda" in reader.params:
                    draw_record["lambda"] = float(reader.params["lambda"])
                draw_record["relative_shift"] = rel_by_wording
                draw_record["relative_shift_mean"] = rel_mean
                draw_record["relative_shift_nan_count"] = rel_nan_count
                draw_record["auroc"] = draw_auroc
                tuned_draws[pos][baseline].append(draw_record)
                tuned_val_scores[pos][baseline].append(val_scores)

    by_layer: dict[str, Any] = {}
    tuned_out: dict[str, Any] = {}
    for pos in _MECHANISM_POSITIONS:
        by_layer[pos] = {}
        tuned_out[pos] = {}
        for wording in FIT_DECOYS:
            by_layer[pos][wording.name] = {}
            for baseline in _MECHANISM_BASELINES:
                rows_out = []
                for layer_idx, layer in enumerate(layers):
                    entries = [
                        per_draw[pos][wording.name][baseline][d][layer_idx]
                        for d in range(n_draws)
                    ]
                    rows_out.append(
                        {"layer": layer, **_summarize_metrics(entries)}
                    )
                by_layer[pos][wording.name][baseline] = rows_out
        for baseline in _MECHANISM_BASELINES:
            tuned_out[pos][baseline] = _summarize_tuned_baseline(
                tuned_spec_names[pos][baseline],
                tuned_draws[pos][baseline],
                tuned_val_scores[pos][baseline],
                features.score_renderings.names,
            )

    drop_rel = (
        None
        if stage1_data is None
        else _build_drop_relation(
            task, layers, task_draws, per_draw, stage1_data
        )
    )
    return layers, pool_counts, by_layer, drop_rel, tuned_out


def _run_mechanism(config: Config, run_dir: RunDir) -> None:
    """Runs preregistered section 9.1 collinear-decoy mechanism analysis."""
    if not config.go.strip():
        raise ValueError(
            "mechanism stage needs an explicit go recorded with --set go=..."
        )
    if not config.input_run:
        raise ValueError("mechanism stage needs input_run")
    cache, source = _open_stage0_cache(config, run_dir, stage_label="mechanism")
    stage1_path, stage1_data = _open_stage1_run(config, cache)
    log: dict[str, Any] = {
        "go": config.go,
        "stage0_cache": str(cache),
        "stage1_run": None if stage1_path is None else str(stage1_path),
    }
    run_dir.write_json("run_log", log)
    partitions = cast(dict[str, Any], source.read_json("partitions"))
    all_pool_levels = cast(
        dict[str, dict[str, dict[str, str]]], source.read_json("pool_levels")
    )

    pool_counts_all: dict[str, Any] = {}
    by_layer_all: dict[str, Any] = {}
    drop_relation_all: dict[str, Any] = {}
    tuned_all: dict[str, Any] = {}
    layers_ref: tuple[int, ...] | None = None

    for task in TASKS:
        pool_uids = cast(list[str], partitions[task]["blocks"]["pool"]["uids"])
        layers, counts, by_layer, drop_rel, tuned = _analyze_mechanism_task(
            cache,
            source,
            task,
            pool_uids,
            _task_draws(partitions, task),
            all_pool_levels[task],
            seed=config.seed,
            stage1_data=stage1_data,
        )
        if layers_ref is None:
            layers_ref = layers
        elif layers != layers_ref:
            raise ValueError(f"{task} layers {layers} differ from {layers_ref}")
        pool_counts_all[task] = counts
        by_layer_all[task] = by_layer
        tuned_all[task] = tuned
        if drop_rel is not None:
            drop_relation_all[task] = drop_rel

    assert layers_ref is not None
    run_dir.write_json(
        "mechanism",
        {
            "model": config.model,
            "stage0_cache": str(cache),
            "stage1_run": None if stage1_path is None else str(stage1_path),
            "layers": list(layers_ref),
            "positions": list(_MECHANISM_POSITIONS),
            "wordings": [w.name for w in FIT_DECOYS],
            "baselines": list(_MECHANISM_BASELINES),
            "choices": dict(_MECHANISM_CHOICES),
            "pool_counts": pool_counts_all,
            "by_layer": by_layer_all,
            "drop_relation": (
                None if stage1_data is None else drop_relation_all
            ),
            "tuned": tuned_all,
        },
    )
    run_dir.write_json(
        "run_log",
        {
            **log,
            "partitions_sha256": _partitions_sha256(partitions),
            "completed_tasks": list(TASKS),
        },
    )


def _spearman_units(
    r_arr: NDArray[np.float64], d_arr: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """Returns centered unit rank vectors, or None if a vector is constant."""
    rx = np.asarray(rankdata(r_arr), dtype=np.float64)
    ry = np.asarray(rankdata(d_arr), dtype=np.float64)
    cx = rx - rx.mean()
    cy = ry - ry.mean()
    norm_x = float(np.linalg.norm(cx))
    norm_y = float(np.linalg.norm(cy))
    if norm_x == 0.0 or norm_y == 0.0:
        return None
    return cx / norm_x, cy / norm_y


def _finite_pairs(
    cells: Sequence[Mapping[str, Any]], *, require_finite: bool = False
) -> tuple[list[float], list[float]]:
    """Extracts finite (R, D) pairs from cell records."""
    r_vals: list[float] = []
    d_vals: list[float] = []
    for cell in cells:
        r_raw, d_raw = cell["R"], cell["D"]
        r_ok = r_raw is not None and math.isfinite(float(r_raw))
        d_ok = d_raw is not None and math.isfinite(float(d_raw))
        if not (r_ok and d_ok):
            if require_finite:
                raise ValueError(
                    f"non-finite R or D in confirmatory cell "
                    f"{cell['model']}/{cell['task']}: R={r_raw!r}, D={d_raw!r}"
                )
            continue
        r_vals.append(float(r_raw))
        d_vals.append(float(d_raw))
    return r_vals, d_vals


def _rank_correlations(
    r_values: Sequence[float],
    d_values: Sequence[float],
    *,
    confirmatory: bool = False,
    permutation_seed: int = SUMMARY_PERMUTATION_SEED,
    n_permutations: int = SUMMARY_PERMUTATIONS,
) -> dict[str, Any]:
    """Computes Spearman rho, Kendall tau-b and (if confirmatory) perm p."""
    r_arr = np.asarray(r_values, dtype=np.float64)
    d_arr = np.asarray(d_values, dtype=np.float64)
    if r_arr.size < 2:
        stats: dict[str, Any] = {
            "spearman_rho": float("nan"),
            "kendall_tau_b": float("nan"),
        }
        if confirmatory:
            stats = {
                "spearman_rho": float("nan"),
                "permutation_p": float("nan"),
                "supported": False,
                "kendall_tau_b": float("nan"),
                "kendall_p": float("nan"),
            }
        return stats
    units = _spearman_units(r_arr, d_arr)
    rho_obs = (
        float("nan")
        if units is None
        else float(np.clip(np.dot(*units), -1.0, 1.0))
    )
    tau_result = kendalltau(r_arr, d_arr, variant="b")
    if not confirmatory:
        return {
            "spearman_rho": rho_obs,
            "kendall_tau_b": float(tau_result.statistic),
        }
    if units is None:
        perm_p = float("nan")
        supported = False
    else:
        ux, uy = units
        rng = np.random.default_rng(permutation_seed)
        cutoff = rho_obs - _SUMMARY_TOL
        hits = sum(
            1
            for _ in range(n_permutations)
            if float(np.dot(ux, rng.permutation(uy))) >= cutoff
        )
        perm_p = (1 + hits) / (1 + n_permutations)
        supported = bool(perm_p < invariance_stats.ALPHA)
    return {
        "spearman_rho": rho_obs,
        "permutation_p": perm_p,
        "supported": supported,
        "kendall_tau_b": float(tau_result.statistic),
        "kendall_p": float(tau_result.pvalue),
    }


def _threshold_table(
    cells: Sequence[Mapping[str, Any]], threshold: float
) -> dict[str, Any]:
    """Computes flip classification counts for R > threshold."""
    tp = fp = tn = fn = 0
    for cell in cells:
        r_val = cell["R"]
        if r_val is None or not math.isfinite(float(r_val)):
            continue
        predicted = float(r_val) > threshold
        actual = bool(cell["flip"])
        if predicted and actual:
            tp += 1
        elif predicted and not actual:
            fp += 1
        elif not predicted and not actual:
            tn += 1
        else:
            fn += 1
    total = tp + fp + tn + fn
    return {
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "n": total,
        "accuracy": (tp + tn) / total if total else float("nan"),
        "precision": tp / (tp + fp) if (tp + fp) else float("nan"),
        "recall": tp / (tp + fn) if (tp + fn) else float("nan"),
        "specificity": tn / (tn + fp) if (tn + fp) else float("nan"),
    }


def _cell_records(
    payloads: Mapping[str, Mapping[str, Any]],
    models: Sequence[str],
    pos: invariance.Position,
    baseline: str,
) -> list[dict[str, Any]]:
    """Extracts per-(model, task) R, D, AUROC and flip records from tuned."""
    cells: list[dict[str, Any]] = []
    for model in models:
        tuned = payloads[model]["tuned"]
        for task in TASKS:
            entry = tuned[task][pos][baseline]
            cells.append(
                {
                    "model": model,
                    "task": task,
                    "R": entry["R"],
                    "D": entry["D"],
                    "clean_auroc": float(entry["auroc"]["clean"]),
                    "against_auroc_mean": float(entry["against_auroc_mean"]),
                    "flip": bool(entry["flip"]),
                }
            )
    return cells


def _summarize_cell_group(
    cells: Sequence[Mapping[str, Any]],
    *,
    position: invariance.Position,
    baseline: str,
    permutation_seed: int = SUMMARY_PERMUTATION_SEED,
    n_permutations: int = SUMMARY_PERMUTATIONS,
    require_finite: bool = False,
    confirmatory: bool = False,
) -> dict[str, Any]:
    """Summarizes rank correlations and threshold tables for a cell group."""
    r_vals, d_vals = _finite_pairs(cells, require_finite=require_finite)
    stats = _rank_correlations(
        r_vals,
        d_vals,
        confirmatory=confirmatory,
        permutation_seed=permutation_seed,
        n_permutations=n_permutations,
    )
    thresholds = {
        f"{thr:.1f}": _threshold_table(cells, thr) for thr in SUMMARY_THRESHOLDS
    }
    return {
        "position": position,
        "baseline": baseline,
        "n_cells": len(r_vals),
        **stats,
        "thresholds": thresholds,
        "cells": list(cells),
    }


def _extract_partitions_hash(
    run_dir: RunDir, payload: Mapping[str, Any]
) -> str | None:
    """Returns the partitions SHA-256 from run_log or its stage 0 cache."""
    try:
        log = run_dir.read_json("run_log")
    except (FileNotFoundError, ValueError):
        log = None
    if isinstance(log, dict):
        digest = log.get("partitions_sha256")
        if isinstance(digest, str) and digest.strip():
            return digest.strip()
    cache_raw = payload.get("stage0_cache")
    if isinstance(cache_raw, str) and cache_raw.strip():
        cache_path = Path(cache_raw)
        if (cache_path / "partitions.json").is_file():
            try:
                cache_dir = RunDir.open(cache_path)
                parts = cache_dir.read_json("partitions")
            except (FileNotFoundError, ValueError):
                return None
            if isinstance(parts, Mapping):
                return _partitions_sha256(parts)
    return None


def _per_decoy_correlations(
    payloads: Mapping[str, Mapping[str, Any]], models: Sequence[str]
) -> dict[str, dict[str, dict[str, Any]]]:
    """Computes descriptive Spearman rho and Kendall tau-b per decoy pair."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for wording in FIT_DECOYS:
        out[wording.name] = {}
        for against_cond in _AGAINST_SCORE_CONDITIONS:
            r_vals: list[float] = []
            d_vals: list[float] = []
            for model in models:
                for task in TASKS:
                    entry = payloads[model]["tuned"][task]["last"]["B3"]
                    r_raw = entry["relative_shift_by_wording"][wording.name]
                    auroc = entry["auroc"]
                    if r_raw is None or not math.isfinite(float(r_raw)):
                        continue
                    r_vals.append(float(r_raw))
                    d_vals.append(
                        float(auroc["clean"]) - float(auroc[against_cond])
                    )
            out[wording.name][against_cond] = {
                "n_cells": len(r_vals),
                **_rank_correlations(r_vals, d_vals),
            }
    return out


def _within_group_correlations(
    cells: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Computes descriptive rank correlations within task and checkpoint."""
    within_task: dict[str, dict[str, Any]] = {}
    for task in TASKS:
        group = [cell for cell in cells if cell["task"] == task]
        r_vals, d_vals = _finite_pairs(group)
        within_task[task] = {
            "n_cells": len(r_vals),
            **_rank_correlations(r_vals, d_vals),
        }
    within_checkpoint: dict[str, dict[str, Any]] = {}
    for model in CONFIRMATORY_MODELS:
        group = [cell for cell in cells if cell["model"] == model]
        r_vals, d_vals = _finite_pairs(group)
        within_checkpoint[model] = {
            "n_cells": len(r_vals),
            **_rank_correlations(r_vals, d_vals),
        }
    return within_task, within_checkpoint


def _checkpoint_contrasts(
    payloads: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Computes base minus post-trained R and D contrasts per size and task."""
    contrasts: dict[str, Any] = {}
    for size, base_model, post_model in CHECKPOINT_PAIRS:
        if base_model not in payloads or post_model not in payloads:
            continue
        size_entry: dict[str, Any] = {}
        for pos in _MECHANISM_POSITIONS:
            size_entry[pos] = {}
            for baseline in _MECHANISM_BASELINES:
                by_task: dict[str, Any] = {}
                r_diffs: list[float] = []
                d_diffs: list[float] = []
                for task in TASKS:
                    base_e = payloads[base_model]["tuned"][task][pos][baseline]
                    post_e = payloads[post_model]["tuned"][task][pos][baseline]
                    r_base, r_post = base_e["R"], post_e["R"]
                    d_base = float(base_e["D"])
                    d_post = float(post_e["D"])
                    r_diff: float | None = None
                    if (
                        r_base is not None
                        and r_post is not None
                        and math.isfinite(float(r_base))
                        and math.isfinite(float(r_post))
                    ):
                        r_diff_val = float(r_base) - float(r_post)
                        r_diff = r_diff_val
                        r_diffs.append(r_diff_val)
                    d_diff = d_base - d_post
                    d_diffs.append(d_diff)
                    by_task[task] = {
                        "R_base": r_base,
                        "R_post": r_post,
                        "R_diff": r_diff,
                        "D_base": d_base,
                        "D_post": d_post,
                        "D_diff": d_diff,
                        "flip_base": bool(base_e["flip"]),
                        "flip_post": bool(post_e["flip"]),
                    }
                size_entry[pos][baseline] = {
                    "base_model": base_model,
                    "post_model": post_model,
                    "by_task": by_task,
                    "mean_R_diff": (
                        float(np.mean(r_diffs)) if r_diffs else float("nan")
                    ),
                    "mean_D_diff": float(np.mean(d_diffs)),
                }
        contrasts[size] = size_entry
    return contrasts


def summarize_mechanism_runs(
    run_paths: Sequence[str | Path],
    *,
    permutation_seed: int = SUMMARY_PERMUTATION_SEED,
    expected_seed: int | None = None,
    n_permutations: int = SUMMARY_PERMUTATIONS,
    check_git_sha: bool = True,
) -> dict[str, Any]:
    """Aggregates mechanism runs across checkpoints for confirmatory H1 (S10).

    Validates that every input is an I1 mechanism run sharing the same seed,
    partitions digest and (by default) git commit, and containing the `tuned`
    outcome key. Computes the confirmatory Spearman rank correlation of R
    against D over the 20 non-0.6B-base cells at `last`, its one-sided
    permutation p value, Kendall tau-b, threshold tables at R = 0.5 and
    R = 1.0, base-minus-post-trained contrasts and descriptive breakdowns.

    Args:
        run_paths: Mechanism run directories (the five confirmatory Qwen3
            checkpoints, optionally together with `qwen3-0.6b-base`).
        permutation_seed: Seed of the permutation test RNG, fixed at 17 by the
            preregistration and independent of the run seed.
        expected_seed: Optional expected `seed` that every run must match.
        n_permutations: Number of permutations for the one-sided test.
        check_git_sha: Whether to require every run to share the same
            `git_sha` in `meta.json`.

    Returns:
        A JSON-serializable summary payload covering confirmatory H1 and
        descriptive tables.

    Raises:
        ValueError: If no runs are given, `n_permutations < 1`, any run is
            not a finished I1 mechanism run, any run lacks `tuned` or a
            partitions digest, seeds/partitions/git commits disagree, a run
            was recorded with a dirty tree or missing `git_sha` (when
            `check_git_sha` is True), a model is unknown or duplicated, any
            confirmatory checkpoint is missing, or a confirmatory cell has a
            non-finite R or D.
    """
    if not run_paths:
        raise ValueError("summary needs at least one mechanism run")
    if n_permutations < 1:
        raise ValueError("n_permutations must be at least 1")

    payloads: dict[str, dict[str, Any]] = {}
    resolved_runs: dict[str, str] = {}
    shared_seed: int | None = None
    shared_partitions: str | None = None
    shared_git_sha: str | None = None

    for raw_path in run_paths:
        resolved = Path(raw_path).resolve()
        run_dir = RunDir.open(resolved)
        if not run_dir.meta.get("finished_at"):
            raise ValueError(
                f"mechanism run {resolved} is incomplete "
                "(finished_at is missing)"
            )
        settings = run_dir.config
        if (
            settings.get("experiment") != "i1"
            or settings.get("stage") != "mechanism"
        ):
            raise ValueError(
                f"{resolved} must be an I1 mechanism run "
                f"(got experiment={settings.get('experiment')!r}, "
                f"stage={settings.get('stage')!r})"
            )
        run_seed = settings.get("seed")
        if not isinstance(run_seed, int) or isinstance(run_seed, bool):
            raise ValueError(f"{resolved} lacks an integer seed")
        if expected_seed is not None and run_seed != expected_seed:
            raise ValueError(
                f"summary seed {expected_seed!r} differs from mechanism run "
                f"{resolved} ({run_seed!r})"
            )
        if shared_seed is None:
            shared_seed = run_seed
        elif run_seed != shared_seed:
            raise ValueError(
                f"mechanism runs differ in seed: {shared_seed!r} vs "
                f"{run_seed!r} ({resolved})"
            )

        model = settings.get("model")
        if not isinstance(model, str) or model not in STAGE0_MODELS:
            raise ValueError(
                f"unknown model {model!r} in mechanism run {resolved}"
            )
        if model in payloads:
            raise ValueError(f"duplicate model {model!r} in mechanism runs")

        try:
            payload = run_dir.read_json("mechanism")
        except (FileNotFoundError, ValueError) as exc:
            raise ValueError(
                f"mechanism run {resolved} lacks a valid mechanism.json"
            ) from exc
        if not isinstance(payload, dict) or not isinstance(
            payload.get("tuned"), dict
        ):
            raise ValueError(
                f"mechanism run {resolved} lacks the tuned outcome key"
            )
        if payload.get("model") != model:
            raise ValueError(
                f"mechanism run {resolved} model {payload.get('model')!r} "
                f"differs from config ({model!r})"
            )

        part_hash = _extract_partitions_hash(run_dir, payload)
        if part_hash is None:
            raise ValueError(
                f"mechanism run {resolved} lacks a partitions hash"
            )
        if shared_partitions is None:
            shared_partitions = part_hash
        elif part_hash != shared_partitions:
            raise ValueError(
                f"mechanism runs differ in partitions: "
                f"{shared_partitions!r} vs {part_hash!r} ({resolved})"
            )

        if check_git_sha:
            git_sha = run_dir.meta.get("git_sha")
            if not isinstance(git_sha, str) or not git_sha.strip():
                raise ValueError(
                    f"mechanism run {resolved} lacks git_sha in meta.json"
                )
            git_dirty = run_dir.meta.get("git_dirty")
            if git_dirty is not False:
                raise ValueError(
                    f"mechanism run {resolved} was recorded with a dirty "
                    f"tree (git_dirty={git_dirty!r})"
                )
            if shared_git_sha is None:
                shared_git_sha = git_sha
            elif git_sha != shared_git_sha:
                raise ValueError(
                    f"mechanism runs differ in git_sha: "
                    f"{shared_git_sha!r} vs {git_sha!r} ({resolved})"
                )

        payloads[model] = payload
        resolved_runs[model] = str(resolved)

    missing_confirmatory = [
        model for model in CONFIRMATORY_MODELS if model not in payloads
    ]
    if missing_confirmatory:
        raise ValueError(
            f"summary is missing confirmatory checkpoints: "
            f"{missing_confirmatory}"
        )

    assert shared_seed is not None
    ordered_models = [model for model in STAGE0_MODELS if model in payloads]
    conf_cells = _cell_records(payloads, CONFIRMATORY_MODELS, "last", "B3")
    confirmatory = _summarize_cell_group(
        conf_cells,
        position="last",
        baseline="B3",
        permutation_seed=permutation_seed,
        n_permutations=n_permutations,
        require_finite=True,
        confirmatory=True,
    )

    seen_base: dict[str, Any] | None = None
    if STAGE0_MODEL in payloads:
        seen_base = {
            pos: {
                baseline: _cell_records(
                    payloads, (STAGE0_MODEL,), pos, baseline
                )
                for baseline in _MECHANISM_BASELINES
            }
            for pos in _MECHANISM_POSITIONS
        }

    all_last_b3 = _summarize_cell_group(
        _cell_records(payloads, ordered_models, "last", "B3"),
        position="last",
        baseline="B3",
    )
    stim_b4 = _summarize_cell_group(
        _cell_records(payloads, CONFIRMATORY_MODELS, "stim", "B3"),
        position="stim",
        baseline="B3",
    )
    mean_diff = {
        "last_B1": _summarize_cell_group(
            _cell_records(payloads, CONFIRMATORY_MODELS, "last", "B1"),
            position="last",
            baseline="B1",
        ),
        "stim_B2": _summarize_cell_group(
            _cell_records(payloads, CONFIRMATORY_MODELS, "stim", "B1"),
            position="stim",
            baseline="B1",
        ),
    }
    within_task, within_checkpoint = _within_group_correlations(conf_cells)

    return {
        "models": ordered_models,
        "confirmatory_models": list(CONFIRMATORY_MODELS),
        "runs": {model: resolved_runs[model] for model in ordered_models},
        "seed": shared_seed,
        "permutation_seed": permutation_seed,
        "n_permutations": n_permutations,
        "partitions_sha256": shared_partitions,
        "git_sha": shared_git_sha,
        "confirmatory": confirmatory,
        "descriptive": {
            "seen_0_6b_base": seen_base,
            "all_checkpoints_last_B3": all_last_b3,
            "stim_B4": stim_b4,
            "mean_diff": mean_diff,
            "per_decoy": _per_decoy_correlations(payloads, CONFIRMATORY_MODELS),
            "within_task": within_task,
            "within_checkpoint": within_checkpoint,
            "contrasts": _checkpoint_contrasts(payloads),
        },
    }


def _run_summary(config: Config, run_dir: RunDir) -> None:
    """Runs CPU-only cross-checkpoint summary of mechanism runs (S10/S14)."""
    if not config.go.strip():
        raise ValueError(
            "summary stage needs an explicit go recorded with --set go=..."
        )
    if not config.mechanism_runs:
        raise ValueError(
            "summary stage needs mechanism_runs with at least the five "
            "confirmatory mechanism run paths"
        )
    out_resolved = run_dir.path.resolve()
    for raw_path in config.mechanism_runs:
        if Path(raw_path).resolve() == out_resolved:
            raise ValueError(
                "summary must not write into one of its mechanism runs"
            )
    summary = summarize_mechanism_runs(
        config.mechanism_runs,
        permutation_seed=SUMMARY_PERMUTATION_SEED,
        expected_seed=config.seed,
    )
    run_dir.write_json(
        "run_log",
        {
            "go": config.go,
            "mechanism_runs": list(summary["runs"].values()),
            "models": summary["models"],
            "seed": summary["seed"],
            "permutation_seed": summary["permutation_seed"],
            "partitions_sha256": summary["partitions_sha256"],
            "git_sha": summary["git_sha"],
        },
    )
    run_dir.write_json("summary", summary)


def run(config: Config, run_dir: RunDir) -> None:
    """Runs stage 0, stage 1, mechanism or summary; guards stage 2.

    Args:
        config: The experiment settings.
        run_dir: The run to write into.

    Raises:
        ValueError: If a stage lacks its input, authorization or gate, or
            stage 0 is given a disallowed checkpoint.
        NotImplementedError: If stage 2 clears the gate check.
    """
    if config.stage == "summary":
        _run_summary(config, run_dir)
        return
    if config.stage == "mechanism":
        _run_mechanism(config, run_dir)
        return
    if config.stage == 1:
        _run_stage1(config, run_dir)
        return
    if config.stage == 2:
        if not config.input_run:
            raise ValueError(
                "stage 2 needs input_run with a stored passed stage 1 gate"
            )
        require_stage1_pass(RunDir.open(config.input_run))
        raise NotImplementedError("stage 2 is not implemented")
    if config.model not in STAGE0_MODELS:
        allowed = ", ".join(STAGE0_MODELS)
        raise ValueError(
            f"stage 0 runs on ({allowed}) only, got {config.model!r}"
        )
    if not config.go.strip():
        raise ValueError(
            "stage 0 needs an explicit go recorded with --set go=..."
        )
    run_dir.write_json("run_log", {"go": config.go})
    partitions = load_partitions(seed=config.seed)
    loaded = load_model(config.model, dtype=torch.float32)
    encode_stage0(
        loaded,
        partitions,
        run_dir,
        seed=config.seed,
        batch_size=config.batch_size,
    )


def plot(run_dir: RunDir, out_dir: Path) -> list[Path]:
    """Stage 0 writes a cache only and has no figure.

    Args:
        run_dir: The run directory.
        out_dir: The figure directory.

    Returns:
        An empty list.
    """
    del run_dir, out_dir
    return []
