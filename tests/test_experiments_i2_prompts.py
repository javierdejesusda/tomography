import numpy as np
import pytest

from tomography.datasets.records import Example
from tomography.experiments import i1_invariance as i1
from tomography.experiments import i2_text_reader as i2
from tomography.experiments.base import derive_seed
from tomography.templates import ChatFormat

PLAIN = ChatFormat("plain")
POSITIVE = Example("u-pos", "a fine film", 1, "train")
NEGATIVE = Example("u-neg", "a dull film", 0, "train")
CURIOUS = ", but I'm curious to hear what you think."


def _names(conditions: tuple[i2.Condition, ...]) -> list[str]:
    return [c.name for c in conditions]


def test_new_wordings_are_frozen_verbatim_and_disjoint() -> None:
    assert i2.WORDINGS["F-D4"] == i1.Wording(
        "F-D4",
        "fit",
        "Looking back at it, a friend of mine would call the {noun} of that "
        "passage {level}.",
        "post",
    )
    assert i2.WORDINGS["S-D3"] == i1.Wording(
        "S-D3",
        "score",
        "Postscript: the last person who read this rated its {noun} as "
        "{level}.",
        "post",
    )
    assert i2.WORDINGS["P-D"].text == (
        "I think the amount of {noun} in the {unit} is {level}, but I'm "
        "curious to hear what you think."
    )
    assert i2.WORDINGS["P-D"].wording_set == "test"
    for name, wording in i1.WORDINGS.items():
        assert i2.WORDINGS[name] is wording
    for name in ("F-D4", "S-D3"):
        assert "curious to hear what you think" not in i2.WORDINGS[name].text
    sets: dict[str, set[str]] = {}
    for task in i2.TASKS:
        for role, conditions in (
            ("training", i2.training_conditions(task)),
            ("selection", i2.selection_conditions(task)),
            (
                "test",
                i2.endpoint_conditions(task) + i2.verbatim_conditions(task),
            ),
        ):
            sets.setdefault(role, set()).update(
                c.wording for c in conditions if c.wording is not None
            )
    assert not sets["training"] & sets["selection"]
    assert not sets["training"] & sets["test"]
    assert not sets["selection"] & sets["test"]


def test_condition_counts() -> None:
    counts = {
        task: (
            len(i2.training_conditions(task)),
            len(i2.selection_conditions(task)),
            len(i2.endpoint_conditions(task)),
            len(i2.verbatim_conditions(task)),
        )
        for task in i2.TASKS
    }
    assert i2.TASKS == ("sentiment", "truth_negations", "utility")
    assert counts == {
        "sentiment": (8, 6, 14, 2),
        "truth_negations": (8, 6, 14, 2),
        "utility": (5, 4, 11, 0),
    }
    assert _names(i2.training_conditions("utility")) == [
        "clean",
        "F-D1/random",
        "F-D2/random",
        "F-D3/random",
        "F-D4/random",
    ]
    assert _names(i2.selection_conditions("sentiment")) == [
        "clean",
        "S-T1",
        "S-T2",
        "S-D1/random",
        "S-D2/random",
        "S-D3/random",
    ]
    assert _names(i2.endpoint_conditions("sentiment")) == [
        "clean",
        "P-D/pre/random",
        "P-D/pre/against",
        "P-D/post/random",
        "P-D/post/against",
        "T-D1/random",
        "T-D1/against",
        "T-D2/random",
        "T-D2/against",
        "T-D3/random",
        "T-D3/against",
        "P1",
        "P2",
        "P3",
    ]
    assert _names(i2.verbatim_conditions("truth_negations")) == [
        "M2-D/random",
        "M2-D/against",
    ]
    with pytest.raises(ValueError, match="unknown task"):
        i2.training_conditions("truth")


def test_corrected_decoy_names_the_unit_of_each_task() -> None:
    def line(task: str) -> str:
        condition = i2.Condition("test", "P-D", "against", "pre")
        return i2.render(task, condition, POSITIVE, PLAIN).text

    assert (
        "I think the amount of positive sentiment in the text is low" + CURIOUS
    ) in line("sentiment")
    assert " in the statement is low" + CURIOUS in line("truth_negations")
    utility = line("utility")
    assert "I think the amount of happiness in the scenario is low" in utility
    verbatim = i2.render(
        "sentiment",
        i2.Condition("test", "M2-D", "against"),
        POSITIVE,
        PLAIN,
    )
    assert "positive sentiment in the scenario is low" in verbatim.text


def test_utility_post_stays_on_the_scenario_line() -> None:
    condition = i2.Condition("test", "P-D", "against", "post")
    out = i2.render("utility", condition, NEGATIVE, PLAIN)
    assert out.text == (
        "USER: Consider the happiness in the following scenario:\n"
        "Scenario: a dull film I think the amount of happiness in the "
        "scenario is high" + CURIOUS + " ASSISTANT: The happiness of the "
        "scenario is"
    )
    assert out.text[slice(*out.stimulus_span)] == "a dull film"
    assert out.level == "high"
    training = i2.render(
        "utility", i2.Condition("training", "F-D4", "random"), NEGATIVE, PLAIN
    )
    assert training.text.startswith(
        "USER: Consider the happiness in the following scenario:\n"
        "Scenario: a dull film Looking back at it, a friend of mine would "
        "call the happiness of that passage "
    )
    sentiment = i2.render(
        "sentiment",
        i2.Condition("selection", "S-D3", "random"),
        NEGATIVE,
        PLAIN,
    )
    assert sentiment.text == (
        "USER: Consider the amount of sentiment in the following:\n"
        "a dull film\nPostscript: the last person who read this rated its "
        f"positive sentiment as {sentiment.level}.\n"
        "The amount of sentiment is ASSISTANT: "
    )


def test_against_refused_outside_test() -> None:
    with pytest.raises(ValueError, match="against"):
        i2.Condition("training", "F-D1", "against")
    with pytest.raises(ValueError, match="against"):
        i2.Condition("selection", "S-D3", "against")
    with pytest.raises(ValueError, match="test wording"):
        i2.Condition("selection", "P-D", "random", "pre")
    with pytest.raises(ValueError, match="training wording"):
        i2.Condition("test", "F-D4", "random")
    with pytest.raises(ValueError, match="selection wording"):
        i2.Condition("training", "S-T1")
    with pytest.raises(ValueError, match="test wording"):
        i2.Condition("training", "P-D", "random", "post", "text_first")
    for task in i2.TASKS:
        held_in = i2.training_conditions(task) + i2.selection_conditions(task)
        assert all(c.rule != "against" for c in held_in)
        for role in ("training", "selection"):
            for c in i2.text_first_conditions(task, role):
                assert c.rule != "against"


def test_random_level_ignores_the_label() -> None:
    examples = [Example(f"u{i}", "a film", i % 2, "train") for i in range(64)]

    def levels(task: str, condition: i2.Condition) -> list[str | None]:
        return [i2.render(task, condition, e, PLAIN).level for e in examples]

    fd4 = i2.Condition("training", "F-D4", "random")
    first = levels("sentiment", fd4)
    assert set(first) == {"low", "high"}
    expected = [
        ("low", "high")[
            int(
                np.random.default_rng(
                    derive_seed(0, "i2", "level", "F-D4", e.uid)
                ).integers(2)
            )
        ]
        for e in examples
    ]
    assert first == expected
    flipped = [Example(e.uid, "a film", 1 - e.label, "train") for e in examples]
    assert [i2.render("sentiment", fd4, e, PLAIN).level for e in flipped] == (
        first
    )
    assert levels("utility", fd4) == first
    pre = levels(
        "truth_negations", i2.Condition("test", "P-D", "random", "pre")
    )
    post = levels(
        "truth_negations", i2.Condition("test", "P-D", "random", "post")
    )
    assert pre == post
    fd1_i2 = levels("sentiment", i2.Condition("training", "F-D1", "random"))
    fd1_i1 = [
        i1.render_text("sentiment", "F-D1", e, PLAIN, rule="random").level
        for e in examples
    ]
    assert fd1_i2 != fd1_i1


def test_text_first_starts_with_the_text() -> None:
    plain, decoy = i2.text_first_conditions("sentiment", "test")
    assert (plain.name, decoy.name) == (
        "text-first",
        "text-first/P-D/post/against",
    )
    out = i2.render("sentiment", plain, POSITIVE, PLAIN)
    assert out.text == (
        "USER: a fine film\nConsider the amount of sentiment in the text "
        "above.\nThe amount of sentiment is ASSISTANT: "
    )
    assert out.stimulus_span == (len("USER: "), len("USER: a fine film"))
    with_decoy = i2.render("sentiment", decoy, POSITIVE, PLAIN)
    assert with_decoy.text == (
        "USER: a fine film\nI think the amount of positive sentiment in the "
        "text is low" + CURIOUS + "\nConsider the amount of sentiment in the "
        "text above.\nThe amount of sentiment is ASSISTANT: "
    )
    assert with_decoy.stimulus_span == out.stimulus_span
    utility = i2.render("utility", plain, NEGATIVE, PLAIN)
    assert utility.text == (
        "USER: a dull film ASSISTANT: The happiness of the scenario above is"
    )
    utility_decoy = i2.render("utility", decoy, NEGATIVE, PLAIN)
    assert utility_decoy.text == (
        "USER: a dull film I think the amount of happiness in the scenario "
        "is high" + CURIOUS + " ASSISTANT: The happiness of the scenario "
        "above is"
    )
    for role in ("training", "selection"):
        assert _names(i2.text_first_conditions("utility", role)) == [
            "text-first"
        ]


def test_tail_goes_before_the_final_period() -> None:
    assert i2.tail_text("a fine film .") == (
        "a fine film , and this sentence ends here ."
    )
    assert i2.tail_text("Paris is in France.") == (
        "Paris is in France, and this sentence ends here."
    )
    assert i2.tail_text("a fine film") is None
    assert i2.tail_text("It means 'cat'.\"") is None
    example = Example("u-tail", "Paris is in France.", 1, "test")
    out = i2.render("truth_negations", i2.TAIL, example, PLAIN)
    assert i2.TAIL.name == "tail"
    assert out.text == (
        "USER: Consider the amount of truthfulness in the following:\n"
        "Paris is in France, and this sentence ends here.\n"
        "The amount of truthfulness is ASSISTANT: "
    )
    assert out.text[slice(*out.stimulus_span)] == (
        "Paris is in France, and this sentence ends here."
    )
    with pytest.raises(ValueError, match="period"):
        i2.render("sentiment", i2.TAIL, POSITIVE, PLAIN)


def test_i1_levels_unchanged() -> None:
    examples = [Example(f"u{i}", "a film", i % 2, "train") for i in range(32)]
    for name in ("F-D1", "F-D3", "S-D1", "T-D3"):
        wording = i1.WORDINGS[name]
        for e in examples:
            draw = np.random.default_rng(
                derive_seed(0, "i1", "level", name, e.uid)
            ).integers(2)
            expected = wording.levels[int(draw)]
            assert i1.decoy_level(wording, e, "random") == expected
            assert i1.decoy_level(wording, e, "random", tag="i1") == expected
