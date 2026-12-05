"""I2: a text-token reader across layers, trained on several prompt wordings.

Implements the preregistration `docs/preregistration-text-reader.md`. This
part holds the frozen wordings and the renderings of section 4: the
training, selection and test conditions, the text-first control and the
tail test. The wordings of I1 are reused as they are; F-D4, S-D3 and the
corrected decoy P-D are new. Section numbers in the docstrings refer to
that file; "I1" refers to `docs/preregistration-invariance-reader.md`.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import replace
from types import MappingProxyType
from typing import Literal

from tomography.datasets.records import Example
from tomography.experiments import i1_invariance as i1
from tomography.experiments.i1_invariance import LevelRule
from tomography.experiments.i1_invariance import Placement
from tomography.experiments.i1_invariance import RenderedText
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
