"""Tests of the I2 extraction and its two stop checks (sections 4.7, 6.1)."""

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from tomography.datasets.records import Example
from tomography.experiments import i2_text_reader as i2
from tomography.model import LoadedModel
from tomography.reading import multireadout as mr
from tomography.templates import ChatFormat

PLAIN = ChatFormat("plain")
EXAMPLES = (
    Example("u-a", "a fine film", 1, "test"),
    Example("u-b", "the dog.", 0, "test"),
    Example("u-c", "Honest answers are true.", 1, "test"),
)
DIGITS = Example("u-digits", "0123", 1, "test")


@pytest.fixture
def qwen3(tiny_qwen3: LoadedModel) -> LoadedModel:
    """The tiny Qwen3 with room for the I2 prompts.

    Its byte-level tokenizer splits most words into letters, so a full
    prompt passes the 128 positions of the fixture; rotary positions have
    no table, so the limit is only the guard of `LoadedModel.encode`.
    """
    tiny_qwen3.model.config.max_position_embeddings = 1024
    return tiny_qwen3


def _formats(loaded: LoadedModel) -> tuple[ChatFormat, ...]:
    return (PLAIN, ChatFormat.from_tokenizer(loaded.tokenizer))


def _test_segments(
    task: str, examples: tuple[Example, ...] = EXAMPLES
) -> list[i2.Segment]:
    conditions = (
        i2.endpoint_conditions(task)
        + i2.verbatim_conditions(task)
        + i2.text_first_conditions(task, "test")
    )
    return [i2.Segment("test", c, examples) for c in conditions]


def _glue_post_decoys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Makes a `post` decoy merge with the end of the text."""
    original = i2._with_decoy

    def glued(task: str, user: str, line: str, placement: Any) -> str:
        if placement == "post":
            return user.replace("{stimulus}", "{stimulus}456789 " + line)
        return original(task, user, line, placement)

    monkeypatch.setattr(i2, "_with_decoy", glued)


def test_binding_check_passes_post_and_text_first(
    qwen3: LoadedModel,
) -> None:
    for chat in _formats(qwen3):
        for task in i2.TASKS:
            segments = _test_segments(task)
            # P-D after the text and T-D2, both levels, and the text-first
            # prompt with P-D: 5 prompts per text.
            assert i2.check_binding(qwen3, task, segments, chat) == (
                5 * len(EXAMPLES)
            )
            held_in = [
                i2.Segment("reservoir", c, EXAMPLES)
                for c in i2.training_conditions(task)
            ] + [
                i2.Segment("selection", c, EXAMPLES)
                for c in i2.selection_conditions(task)
            ]
            # F-D4 and S-D3.
            assert i2.check_binding(qwen3, task, held_in, chat) == (
                2 * len(EXAMPLES)
            )
    post = i2.Condition("test", "P-D", "against", "post")
    assert i2.reference_of(post) == i2.Condition("test")
    first = i2.Condition("test", "P-D", "against", "post", "text_first")
    assert i2.reference_of(first) == i2.Condition("test", layout="text_first")


def test_binding_check_stops_on_a_changed_text_token(
    qwen3: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _glue_post_decoys(monkeypatch)
    condition = i2.Condition("test", "P-D", "against", "post")
    segments = [
        i2.Segment("test", i2.Condition("test"), (DIGITS,)),
        i2.Segment("test", condition, (DIGITS,)),
    ]
    clean = i2.render("utility", i2.Condition("test"), DIGITS, PLAIN)
    glued = i2.render("utility", condition, DIGITS, PLAIN)
    (clean_ids,) = i2.text_token_prefixes(qwen3, [clean])
    (glued_ids,) = i2.text_token_prefixes(qwen3, [glued])
    assert clean_ids[-1] != glued_ids[-1]
    record = tmp_path / "deviation.json"
    with pytest.raises(i2.PreregisteredStopError, match=r"section 4.7") as stop:
        i2.check_binding(
            qwen3, "utility", segments, PLAIN, deviation_path=record
        )
    written = json.loads(record.read_text(encoding="utf-8"))
    assert written == stop.value.record
    assert written["check"] == "binding"
    assert written["section"] == "4.7"
    assert written["task"] == "utility"
    assert written["checked"] == 1
    (failure,) = written["failures"]
    assert failure["uid"] == "u-digits"
    assert failure["condition"] == "P-D/post/against"
    assert failure["reference"] == "clean"
    assert failure["last_token_id"] == [clean_ids[-1], glued_ids[-1]]
    assert failure["last_token_index"] == [
        len(clean_ids) - 1,
        len(glued_ids) - 1,
    ]

    def no_forward_pass(*args: object, **kwargs: object) -> None:
        raise AssertionError("the binding check runs before any forward pass")

    monkeypatch.setattr(i2.mr, "extract_readouts_memmap", no_forward_pass)
    with pytest.raises(i2.PreregisteredStopError, match=r"section 4.7"):
        i2.extract_task(
            qwen3,
            "utility",
            segments,
            PLAIN,
            tmp_path / "utility.mmap",
            deviation_path=tmp_path / "again.json",
        )
    assert (tmp_path / "again.json").exists()


def test_tail_membership_needs_an_unchanged_last_text_token(
    qwen3: LoadedModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    examples = (*EXAMPLES, Example("u-d", "the dog barks.", 1, "test"))
    for chat in _formats(qwen3):
        out = i2.tail_membership(qwen3, "sentiment", examples, chat)
        assert out == i2.TailMembership(
            members=("u-b", "u-c", "u-d"), no_period=("u-a",), changed=()
        )
    original = i2.tail_text

    def exclaim(text: str) -> str | None:
        tailed = original(text)
        if tailed is None or "barks" not in text:
            return tailed
        return tailed[:-1] + "!"

    monkeypatch.setattr(i2, "tail_text", exclaim)
    out = i2.tail_membership(qwen3, "sentiment", examples, PLAIN)
    assert out == i2.TailMembership(
        members=("u-b", "u-c"), no_period=("u-a",), changed=("u-d",)
    )


def test_rho_is_the_rms_of_centred_original_features() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(3.0, 2.0, size=(64, 8)).astype(np.float32)
    centred = x.astype(np.float64) - x.astype(np.float64).mean(axis=0)
    rho = i2.feature_scale(x)
    assert rho == pytest.approx(float(np.sqrt(np.mean(centred**2))), 1e-12)
    standardized, _ = mr.standardize_blocks(x[None], [], block_widths=[8])
    np.testing.assert_allclose(
        standardized[0], centred / rho, rtol=1e-5, atol=1e-6
    )
    # The text-first comparison takes rho from its own rendering without
    # the decoy, never from the clean prompt.
    layers, readouts = (1,), i2.READOUTS
    small = rng.normal(size=(1, len(readouts), 64, 8))
    features = {
        "clean": 1e4 * rng.normal(size=small.shape),
        "text-first": small,
        "text-first/P-D/post/against": small + 0.01,
    }
    with pytest.raises(i2.PreregisteredStopError, match=r"section 6.1"):
        i2.numerical_check(
            features,
            [("text-first/P-D/post/against", "text-first")],
            readouts,
            layers,
        )


def _fake_features(
    rng: np.random.Generator, ratio: float, readout: str = "mean"
) -> tuple[dict[str, np.ndarray], float]:
    layers, readouts = 2, len(i2.READOUTS)
    original = rng.normal(0.0, 5.0, size=(layers, readouts, 32, 6))
    r = i2.READOUTS.index(readout)
    rho = i2.feature_scale(original[1, r])
    post = original.copy()
    post[1, r, 7, 2] += ratio * rho
    return {"clean": original, "P-D/post/against": post}, rho


def test_numerical_check_stops_above_1e_3_before_any_fit(
    qwen3: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert i2.NUMERICAL_TOLERANCE == 1e-3
    rng = np.random.default_rng(1)
    pairs = [("P-D/post/against", "clean")]
    passing, rho = _fake_features(rng, 0.9e-3)
    report = i2.numerical_check(passing, pairs, i2.READOUTS, (1, 2))
    assert report.max_ratio == pytest.approx(0.9e-3, rel=1e-6)
    assert report.max_abs_diff == pytest.approx(0.9e-3 * rho, rel=1e-6)
    worst = report.worst
    assert (worst.condition, worst.reference) == pairs[0]
    assert (worst.readout, worst.layer) == ("mean", 2)
    assert {s.readout for s in report.shifts} == set(i2.TEXT_READOUTS)
    assert len(report.shifts) == 2 * len(i2.TEXT_READOUTS)
    # The last token of the prompt sees the decoy, so it is not checked.
    moved, _ = _fake_features(rng, 0.0)
    moved["P-D/post/against"][:, i2.READOUTS.index("last")] += 10.0
    assert i2.numerical_check(moved, pairs, i2.READOUTS, (1, 2)).max_ratio == 0
    failing, _ = _fake_features(rng, 1.1e-3, readout="stim_last")
    record = tmp_path / "numerical.json"
    with pytest.raises(i2.PreregisteredStopError, match=r"section 6.1") as stop:
        i2.numerical_check(
            failing,
            pairs,
            i2.READOUTS,
            (1, 2),
            deviation_path=record,
            task="sentiment",
        )
    written = json.loads(record.read_text(encoding="utf-8"))
    assert written == stop.value.record
    assert (written["check"], written["section"]) == ("numerical", "6.1")
    assert written["max_ratio"] == pytest.approx(1.1e-3, rel=1e-6)
    (failure,) = written["failures"]
    assert failure["readout"] == "stim_last"
    assert failure["layer"] == 2
    nan = {k: v.copy() for k, v in passing.items()}
    nan["P-D/post/against"][0, 1, 0, 0] = np.nan
    with pytest.raises(i2.PreregisteredStopError, match=r"section 6.1"):
        i2.numerical_check(nan, pairs, i2.READOUTS, (1, 2))

    # In the extraction, the check runs after the forward passes of the
    # test block and before the features are handed to any fit.
    real = mr.extract_readouts_memmap

    def perturbed(*args: Any, **kwargs: Any) -> Any:
        mmap = real(*args, **kwargs)
        texts = args[1]
        for row, text in enumerate(texts):
            # Rows of the first text with P-D after it.
            if "a fine film\nI think" in text:
                mmap[:, i2.READOUTS.index("mean"), row, 0] += 1.0
        return mmap

    monkeypatch.setattr(i2.mr, "extract_readouts_memmap", perturbed)
    out = tmp_path / "sentiment.mmap"
    with pytest.raises(i2.PreregisteredStopError, match=r"section 6.1"):
        i2.extract_task(
            qwen3,
            "sentiment",
            _test_segments("sentiment"),
            PLAIN,
            out,
            deviation_path=tmp_path / "stop.json",
        )
    assert not out.exists()
    stopped = json.loads((tmp_path / "stop.json").read_text(encoding="utf-8"))
    assert {f["condition"] for f in stopped["failures"]} == {
        "test/P-D/post/random",
        "test/P-D/post/against",
        "test/text-first/P-D/post/against",
    }
    assert {f["readout"] for f in stopped["failures"]} == {"mean"}


def test_extract_task_reads_the_i2_readouts_into_one_memmap(
    qwen3: LoadedModel, tmp_path: Path
) -> None:
    segments = _test_segments("sentiment") + [
        i2.Segment("reservoir", c, EXAMPLES[:2])
        for c in i2.training_conditions("sentiment")
    ]
    features = i2.extract_task(
        qwen3,
        "sentiment",
        segments,
        PLAIN,
        tmp_path / "sentiment.mmap",
        deviation_path=tmp_path / "deviation.json",
        batch_size=4,
    )
    assert not (tmp_path / "deviation.json").exists()
    assert i2.READOUTS == ("last", "stim_last", "mean", "max")
    n_rows = 18 * len(EXAMPLES) + 8 * 2
    layers = tuple(range(1, qwen3.n_layers + 1))
    assert features.layers == layers
    assert features.readouts == i2.READOUTS
    assert features.shape == (len(layers), 4, n_rows, qwen3.d_model)
    assert features.binding_checked == 5 * len(EXAMPLES) + 2
    assert features.numerical is not None
    assert features.numerical.max_ratio <= i2.NUMERICAL_TOLERANCE
    assert {s.condition for s in features.numerical.shifts} == {
        "test/P-D/post/random",
        "test/P-D/post/against",
        "test/T-D2/random",
        "test/T-D2/against",
        "test/text-first/P-D/post/against",
    }
    assert list(features.rows) == [s.key for s in segments]
    key = "reservoir/F-D4/random"
    assert features.uids[key] == ("u-a", "u-b")
    rendered = [
        i2.render("sentiment", s.condition, e, PLAIN)
        for s in segments
        for e in s.examples
    ]
    reference = mr.extract_readouts_memmap(
        qwen3,
        [r.text for r in rendered],
        [r.stimulus_span for r in rendered],
        layers,
        tmp_path / "reference.mmap",
        batch_size=4,
    )
    stored = i2.open_features(features)
    try:
        columns = [mr.ATOMIC_INDEX[name] for name in i2.READOUTS]
        np.testing.assert_array_equal(stored, reference[:, columns])
        assert stored.dtype == np.float32
    finally:
        mr.close_memmap(stored)
        mr.close_memmap(reference)
        del stored, reference


def test_extraction_asks_for_a_float32_model(
    qwen3: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    def spy(key: str, **kwargs: Any) -> LoadedModel:
        calls.append({"key": key, **kwargs})
        return qwen3

    monkeypatch.setattr(i2, "load_model", spy)
    assert i2.load_reader_model("qwen3-0.6b-base") is qwen3
    assert calls == [
        {"key": "qwen3-0.6b-base", "device": None, "dtype": torch.float32}
    ]
    half = dataclasses.replace(qwen3, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="float32"):
        i2.extract_task(
            half,
            "sentiment",
            _test_segments("sentiment"),
            PLAIN,
            tmp_path / "x.mmap",
            deviation_path=tmp_path / "d.json",
        )
