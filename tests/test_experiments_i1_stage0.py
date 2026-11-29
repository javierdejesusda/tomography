from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pytest
import torch

from tomography.activations import Activations
from tomography.activations import collect_activations
from tomography.datasets.records import Example
from tomography.experiments import i1_invariance as i1
from tomography.experiments.base import RunDir
from tomography.model import MODELS
from tomography.model import LoadedModel
from tomography.templates import ChatFormat

TINY = i1.BlockSizes(report=1, validation=1, fit=1, pool=2)


def _block(task: str, name: i1.BlockName, n: int) -> i1.Block:
    if name == "pool":
        texts = tuple(
            Example(f"{task}-pool-{i}", f"the pool {i} is calm", 0, "train")
            for i in range(n)
        )
        return i1.Block(name, tuple(e.uid for e in texts), texts, ())
    texts = tuple(
        Example(
            f"{task}-{name}-{i}{side}",
            f"a {side} film about {i} dogs",
            int(side == "a"),
            "train",
            {"pair": f"{task}-{name}-{i}"},
        )
        for i in range(n)
        for side in ("a", "b")
    )
    pairs = tuple((texts[2 * i].uid, texts[2 * i + 1].uid) for i in range(n))
    return i1.Block(name, tuple(p[0] for p in pairs), texts, pairs)


def _partitions() -> dict[str, i1.TaskPartition]:
    return {
        task: i1.TaskPartition(
            task,
            MappingProxyType(
                {n: _block(task, n, getattr(TINY, n)) for n in i1.BLOCKS}
            ),
            MappingProxyType({"pool_texts": 2}),
            ("a note",),
        )
        for task in i1.TASKS
    }


def _run_dir(root: Path) -> RunDir:
    return RunDir.create(i1.Config(), out_root=root)


def test_candidate_layers_cover_relative_depth_0_4_to_1() -> None:
    assert i1.candidate_layers(36) == tuple(range(15, 37))
    assert len(i1.candidate_layers(36)) == 22
    assert i1.candidate_layers(28) == tuple(range(12, 29))
    assert i1.candidate_layers(16) == tuple(range(7, 17))
    assert i1.candidate_layers(3) == (2, 3)
    assert len(i1.candidate_layers(28)) == 17


def _short_prompts() -> list[i1.Prompt]:
    prompts = []
    for task in ("truth", "utility"):
        for i in range(5):
            stimulus = f"the {i} dog"
            text = f"ok {stimulus} is it"
            start = text.index(stimulus)
            prompts.append(
                i1.Prompt(
                    task,
                    "pool",
                    f"{task}-{i}",
                    i % 2,
                    "F-D1/random",
                    text,
                    (start, start + len(stimulus)),
                    "low",
                )
            )
    return prompts


def test_cache_holds_both_positions_at_every_candidate_layer(
    reading_arch: LoadedModel, tmp_path: Path
) -> None:
    run_dir = _run_dir(tmp_path)
    prompts = _short_prompts()
    i1.encode_prompts(reading_arch, prompts, run_dir, batch_size=2)
    layers = i1.candidate_layers(reading_arch.n_layers)
    assert not list(run_dir.path.glob("activations_sentiment*"))
    for task in ("truth", "utility"):
        rows = [p for p in prompts if p.task == task]
        arrays = run_dir.read_arrays(f"activations_{task}")
        shape = (len(layers), len(rows), reading_arch.d_model)
        assert arrays["last"].shape == shape
        assert arrays["stimulus"].shape == shape
        assert arrays["last"].dtype == np.float32
        assert arrays["stimulus"].dtype == np.float32
        assert tuple(arrays["layers"]) == layers
        index: Any = run_dir.read_json(f"prompts_{task}")
        assert index == [
            {
                "block": p.block,
                "uid": p.uid,
                "label": p.label,
                "condition": p.condition,
                "level": p.level,
            }
            for p in rows
        ]
        assert np.all(arrays["stimulus_token"] < arrays["last_token"])
        for row, prompt in enumerate(rows):
            for position, spans, key in (
                ("last", None, "last"),
                ("concept", [prompt.stimulus_span], "stimulus"),
            ):
                one = collect_activations(
                    reading_arch,
                    [prompt.text],
                    layers=layers,
                    position=position,
                    concept_spans=spans,
                )
                np.testing.assert_allclose(
                    arrays[key][:, row], one.data[:, 0], rtol=1e-4, atol=1e-3
                )
                assert arrays[f"{key}_token"][row] == one.row_token[0]


def test_stage0_encodes_the_stage0_prompt_set_in_float32_rows(
    tiny_qwen3: LoadedModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []

    def record(
        loaded: LoadedModel, texts: list[str], **kwargs: Any
    ) -> Activations:
        calls.append({"texts": texts, **kwargs})
        n, k = len(texts), len(kwargs["layers"])
        return Activations(
            data=np.zeros((k, n, loaded.d_model), dtype=np.float32),
            layers=tuple(kwargs["layers"]),
            position=kwargs["position"],
            row_stimulus=np.arange(n),
            row_rank=np.zeros(n, dtype=np.int64),
            row_token=np.arange(n),
            row_token_id=np.zeros(n, dtype=np.int64),
            n_stimuli=n,
        )

    monkeypatch.setattr(i1, "collect_activations", record)
    run_dir = _run_dir(tmp_path)
    parts = _partitions()
    i1.encode_stage0(tiny_qwen3, parts, run_dir, batch_size=3)
    prompts = i1.stage0_prompts(parts, ChatFormat("plain"))
    assert len(calls) == 2 * len(i1.TASKS)
    for task, (last, stimulus) in zip(
        i1.TASKS, zip(calls[::2], calls[1::2], strict=True), strict=True
    ):
        rows = [p for p in prompts if p.task == task]
        assert last["texts"] == stimulus["texts"] == [p.text for p in rows]
        assert last["position"] == "last"
        assert stimulus["position"] == "concept"
        assert stimulus["concept_spans"] == [p.stimulus_span for p in rows]
        assert last["layers"] == i1.candidate_layers(tiny_qwen3.n_layers)
        assert last["batch_size"] == 3
    levels: Any = run_dir.read_json("pool_levels")
    assert levels == i1.pool_levels(prompts)


def test_partitions_are_written_before_any_encoding(
    tiny_qwen3: LoadedModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("encoding started")

    monkeypatch.setattr(i1, "collect_activations", fail)
    run_dir = _run_dir(tmp_path)
    parts = _partitions()
    with pytest.raises(RuntimeError, match="encoding started"):
        i1.encode_stage0(tiny_qwen3, parts, run_dir)
    written: Any = run_dir.read_json("partitions")
    assert written["sentiment"]["blocks"] == parts["sentiment"].item_ids()
    assert written["sentiment"]["counts"] == {"pool_texts": 2}
    assert written["utility"]["notes"] == ["a note"]
    assert written["truth"]["draws"] == [
        [list(p) for p in draw] for draw in i1.draws(parts["truth"], n_pairs=1)
    ]


def test_partitions_record_the_first_128_pairs_of_each_draw(
    tiny_qwen3: LoadedModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("encoding started")

    monkeypatch.setattr(i1, "collect_activations", fail)
    run_dir = _run_dir(tmp_path)
    parts = _partitions()
    blocks = {**parts["truth"].blocks, "fit": _block("truth", "fit", 130)}
    parts["truth"] = replace(parts["truth"], blocks=MappingProxyType(blocks))
    with pytest.raises(RuntimeError, match="encoding started"):
        i1.encode_stage0(tiny_qwen3, parts, run_dir)
    written: Any = run_dir.read_json("partitions")
    stored = written["truth"]["draws"]
    longest = i1.draws(parts["truth"], n_pairs=128)
    assert stored == [[list(p) for p in draw] for draw in longest]
    assert [draw[:64] for draw in stored] == [
        [list(p) for p in draw] for draw in i1.draws(parts["truth"])
    ]


def test_stage0_needs_a_recorded_go_before_loading_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(**kwargs: object) -> None:
        raise RuntimeError("partitions loaded")

    monkeypatch.setattr(i1, "load_partitions", fail)
    config = i1.Config()
    run_dir = RunDir.create(config, out_root=tmp_path / "without")
    with pytest.raises(ValueError, match="go"):
        i1.run(config, run_dir)
    assert not (run_dir.path / "run_log.json").exists()
    config = i1.Config(go="test go")
    run_dir = RunDir.create(config, out_root=tmp_path / "with")
    with pytest.raises(RuntimeError, match="partitions loaded"):
        i1.run(config, run_dir)
    assert run_dir.read_json("run_log") == {"go": "test go"}


@pytest.mark.parametrize("bad_model", ["gpt2", "llama-3.2-1b", "qwen3-8b"])
def test_stage0_refuses_disallowed_checkpoints_with_allowed_list(
    tmp_path: Path, bad_model: str
) -> None:
    config = i1.Config(model=bad_model)
    with pytest.raises(ValueError, match="stage 0 runs on") as exc_info:
        i1.run(config, RunDir.create(config, out_root=tmp_path))
    message = str(exc_info.value)
    for allowed in i1.STAGE0_MODELS:
        assert allowed in message
    assert i1.Config().model == "qwen3-0.6b-base"
    assert i1.plot(_run_dir(tmp_path / "b"), tmp_path) == []


@pytest.mark.parametrize(
    "model_key",
    [
        "qwen3-0.6b-base",
        "qwen3-0.6b",
        "qwen3-1.7b-base",
        "qwen3-1.7b",
        "qwen3-4b-base",
        "qwen3-4b",
    ],
)
def test_stage0_allows_the_six_preregistered_checkpoints_in_float32(
    model_key: str,
    tiny_qwen3: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert model_key in i1.STAGE0_MODELS
    assert model_key in MODELS
    no_go = i1.Config(model=model_key)
    with pytest.raises(ValueError, match="go"):
        i1.run(no_go, RunDir.create(no_go, out_root=tmp_path / "no-go"))

    loaded_calls: list[tuple[str, torch.dtype]] = []
    encoded_chats: list[str] = []

    def fake_load_model(key: str, *, dtype: torch.dtype) -> LoadedModel:
        loaded_calls.append((key, dtype))
        return replace(tiny_qwen3, checkpoint=MODELS[key])

    def fake_encode(
        loaded: LoadedModel,
        partitions: dict[str, i1.TaskPartition],
        run_dir: RunDir,
        *,
        seed: int = 0,
        batch_size: int = 8,
    ) -> None:
        del partitions, run_dir, seed, batch_size
        encoded_chats.append(i1.chat_format(loaded).kind)

    monkeypatch.setattr(i1, "load_partitions", lambda *, seed=0: _partitions())
    monkeypatch.setattr(i1, "load_model", fake_load_model)
    monkeypatch.setattr(i1, "encode_stage0", fake_encode)

    config = i1.Config(model=model_key, go="stage0 allowlist test", seed=7)
    run_dir = RunDir.create(config, out_root=tmp_path / "ok")
    i1.run(config, run_dir)
    assert loaded_calls == [(model_key, torch.float32)]
    expected_kind = "template" if MODELS[model_key].post_trained else "plain"
    assert encoded_chats == [expected_kind]


def test_stage0_partitions_and_pre_template_prompts_ignore_checkpoint(
    tiny_qwen3: LoadedModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded_texts: dict[str, list[str]] = {}

    def fake_collect(
        loaded: LoadedModel, texts: list[str], **kwargs: Any
    ) -> Activations:
        if kwargs["position"] == "last":
            assert loaded.checkpoint is not None
            recorded_texts.setdefault(loaded.checkpoint.key, []).extend(texts)
        n, k = len(texts), len(kwargs["layers"])
        return Activations(
            data=np.zeros((k, n, loaded.d_model), dtype=np.float32),
            layers=tuple(kwargs["layers"]),
            position=kwargs["position"],
            row_stimulus=np.arange(n),
            row_rank=np.zeros(n, dtype=np.int64),
            row_token=np.arange(n),
            row_token_id=np.zeros(n, dtype=np.int64),
            n_stimuli=n,
        )

    def fake_load_model(key: str, *, dtype: torch.dtype) -> LoadedModel:
        assert dtype is torch.float32
        return replace(tiny_qwen3, checkpoint=MODELS[key])

    monkeypatch.setattr(i1, "load_partitions", lambda *, seed=0: _partitions())
    monkeypatch.setattr(i1, "load_model", fake_load_model)
    monkeypatch.setattr(i1, "collect_activations", fake_collect)

    runs: dict[str, RunDir] = {}
    for model_key in ("qwen3-0.6b-base", "qwen3-0.6b"):
        cfg = i1.Config(model=model_key, go="checkpoint independence", seed=17)
        run_dir = RunDir.create(cfg, out_root=tmp_path / model_key)
        i1.run(cfg, run_dir)
        runs[model_key] = run_dir

    base_dir = runs["qwen3-0.6b-base"]
    post_dir = runs["qwen3-0.6b"]
    assert base_dir.read_json("partitions") == post_dir.read_json("partitions")
    assert base_dir.read_json("pool_levels") == post_dir.read_json(
        "pool_levels"
    )
    for task in i1.TASKS:
        assert base_dir.read_json(f"prompts_{task}") == post_dir.read_json(
            f"prompts_{task}"
        )

    base_prompts = recorded_texts["qwen3-0.6b-base"]
    post_prompts = recorded_texts["qwen3-0.6b"]
    assert len(base_prompts) == len(post_prompts) > 0
    assert all(text.startswith("USER: ") for text in base_prompts)
    assert all(text.startswith("<|im_start|>user\n") for text in post_prompts)
    assert all("<think>\n\n</think>\n\n" in text for text in post_prompts)

    # Strip the chat wrappers to compare (user, assistant) before templating.
    plain_head = "USER: "
    plain_sep = " ASSISTANT: "
    template_head = "<|im_start|>user\n"
    template_sep = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    base_turns = [
        text.removeprefix(plain_head).split(plain_sep, 1)
        for text in base_prompts
    ]
    post_turns = [
        text.removeprefix(template_head).split(template_sep, 1)
        for text in post_prompts
    ]
    assert base_turns == post_turns

    # Verify the same pre-templated texts match ChatFormat("none").
    parts = _partitions()
    raw_prompts = i1.stage0_prompts(parts, ChatFormat("none"), seed=17)
    joined_turns = [
        f"{user} {assistant}" if assistant else user
        for user, assistant in base_turns
    ]
    assert joined_turns == [p.text for p in raw_prompts]
