"""Tests of the I2 stages prepare, pilot and fit (sections 2, 5 and 10)."""

import copy
import json
import os
from pathlib import Path
from typing import Any
import weakref

import huggingface_hub.constants
import numpy as np
import pytest
import torch
from transformers import AutoConfig
from transformers import AutoModelForCausalLM
from transformers import AutoTokenizer

from tomography import cli
from tomography.datasets.records import Example
from tomography.datasets.records import Split
from tomography.experiments import i1_invariance as i1
from tomography.experiments import i2_text_reader as i2
from tomography.experiments.base import RunDir
from tomography.model import MODELS
from tomography.model import LoadedModel
from tomography.reading import text_reader as tr

SMOKE_SIZES = {
    task: i1.BlockSizes(report=3, validation=3, fit=12, pool=0)
    for task in i2.TASKS
}
SMOKE_I1_SIZES = i1.BlockSizes(report=3, validation=3, fit=4, pool=4)
SMOKE_DRAWS = {task: ((8, 2), (12, 2)) for task in i2.TASKS}
LARGE_GPUS = ("NVIDIA A100-SXM4-40GB", "NVIDIA RTX PRO 6000 Blackwell")


class DataTouchedError(RuntimeError):
    """Raised by a stub loader to end a run when it reads data."""


def _ex(
    uid: str, text: str, label: int, split: Split = "train", **meta: str
) -> Example:
    return Example(uid, text, label, split, meta)


def _sst(n: int, words: int, *, split: Split = "train") -> list[Example]:
    # Every third text ends in " .", so the tail test has members.
    return [
        _ex(
            f"sst2-{split}-{i}",
            " ".join(f"w{i}x{j}" for j in range(words))
            + (" ." if i % 3 == 0 else ""),
            i % 2,
            split,
        )
        for i in range(n)
    ]


def _negations() -> tuple[list[Example], dict[str, str]]:
    rows: list[Example] = []
    cities: dict[str, list[str]] = {"cities": [], "neg_cities": []}
    for subset, verb in (("cities", "is"), ("neg_cities", "is not")):
        for i in range(30):
            for j, country in enumerate(("A", "B")):
                n = len(cities[subset])
                split: Split = "test" if i < 3 and j == 1 else "train"
                rows.append(
                    _ex(
                        f"got-{subset}-{n}",
                        f"The city of C{i} {verb} in {country}.",
                        int((j == 0) == (subset == "cities")),
                        split,
                        subset=subset,
                    )
                )
                cities[subset].append(f"C{i}")
    for i in range(8):
        rows.append(
            _ex(
                f"got-sp_en_trans-{i}",
                f"The Spanish word 'p{i}' means 'w{i}'.",
                i % 2,
                subset="sp_en_trans",
            )
        )
    subjects, _ = i1.negation_subjects(rows, cities)
    return rows, subjects


def _utility() -> list[Example]:
    rows: list[Example] = []

    def row(split: Split, n: int, a: str, b: str) -> None:
        file = "test" if split == "test" else "train"
        pair = f"ethics-util-{file}-{n}"
        rows.append(_ex(f"{pair}:a", a, 1, split, pair=pair))
        rows.append(_ex(f"{pair}:b", b, 0, split, pair=pair))

    for n in range(0, 60, 2):
        row("train", n, f"g{n}a.", f"g{n}b.")
        row("train", n + 1, f"g{n}b.", f"g{n}c.")
    for n in range(60, 70):
        row("train", n, f"s{n}a.", f"s{n}b.")
    for n in range(70, 80):
        row("train", n, f"mx{n}a", f"mx{n}b")
        row("val", n + 100, f"mx{n}b", f"va{n}")
    for n in range(80, 90):
        row("train", n, f"my{n}a", f"my{n}b")
    for n in range(300):
        row("test", n, f"ts{n}a", f"ts{n}b")
    for n in range(80, 90):
        row("test", n + 300, f"my{n}a", f"tt{n}")
    return rows


def _sources() -> i2.Sources:
    negations, subjects = _negations()
    return i2.Sources(
        sst2=_sst(80, 12) + _sst(4, 5, split="val"),
        negations=negations,
        subjects=subjects,
        subject_notes=(),
        utility=_utility(),
    )


class Study:
    """The patched study of a smoke run and what it observed."""

    def __init__(self) -> None:
        """Starts with no model loaded and nothing extracted."""
        self.models: list[weakref.ref[LoadedModel]] = []
        self.loads: list[tuple[str, Any]] = []
        self.extractions: list[dict[str, Any]] = []
        self.pinned: list[tuple[str, str, str]] = []


def _serve_tiny_parts(
    tiny: LoadedModel, monkeypatch: pytest.MonkeyPatch, seen: Study
) -> None:
    """Serves the config and tokenizer of `tiny` for every pinned checkpoint.

    Each call is logged in `seen.pinned` as (part, repo id, revision). The
    two global settings the loaders write are registered first, so the
    teardown of `monkeypatch` restores them.
    """
    monkeypatch.setattr(
        huggingface_hub.constants, "HF_HUB_DISABLE_SYMLINKS_WARNING", True
    )
    monkeypatch.setenv("DISABLE_SAFETENSORS_CONVERSION", "1")

    def config(repo_id: str, *, revision: str, **kwargs: Any) -> Any:
        seen.pinned.append(("config", repo_id, revision))
        return copy.deepcopy(tiny.model.config)

    def tokenizer(repo_id: str, *, revision: str, **kwargs: Any) -> Any:
        seen.pinned.append(("tokenizer", repo_id, revision))
        return tiny.tokenizer

    monkeypatch.setattr(AutoConfig, "from_pretrained", config)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", tokenizer)


@pytest.fixture
def study(tiny_qwen3: LoadedModel, monkeypatch: pytest.MonkeyPatch) -> Study:
    """Patches the sources, sizes and loader of I2 for a CPU smoke run.

    Sizes are 8 and 12 pairs with 2 draws each; every load returns a fresh
    copy of the tiny Qwen3, so a test can see whether it was freed.
    """
    tiny_qwen3.model.config.max_position_embeddings = 1024
    seen = Study()
    sources = _sources()

    def load(key: str, **kwargs: Any) -> LoadedModel:
        seen.loads.append((key, kwargs.get("device")))
        loaded = copy.deepcopy(tiny_qwen3)
        seen.models.append(weakref.ref(loaded))
        return loaded

    extract = i2.extract_task

    def spy_extract(*args: Any, **kwargs: Any) -> i2.TaskFeatures:
        features = extract(*args, **kwargs)
        seen.extractions.append(
            {
                "task": args[1],
                "keys": [s.key for s in args[2]],
                "readouts": features.readouts,
                "path": features.mmap_path,
            }
        )
        return features

    monkeypatch.setattr(i2, "load_sources", lambda **kwargs: sources)
    monkeypatch.setattr(i2, "I2_SIZES", SMOKE_SIZES)
    monkeypatch.setattr(i1, "PREREGISTERED_SIZES", SMOKE_I1_SIZES)
    monkeypatch.setattr(i2, "EXPECTED_COUNTS", {})
    monkeypatch.setattr(i2, "DRAW_SIZES", SMOKE_DRAWS)
    monkeypatch.setattr(i2, "PILOT_PAIRS", 8)
    monkeypatch.setattr(i2, "load_model", load)
    monkeypatch.setattr(i2, "extract_task", spy_extract)
    monkeypatch.setattr(i2, "cuda_device_name", lambda: None)
    monkeypatch.setattr(tr, "MLP_EPOCHS", 1)
    _serve_tiny_parts(tiny_qwen3, monkeypatch, seen)
    return seen


def _run_dir(
    tmp_path: Path, *, dirty: bool | None = False, **settings: Any
) -> tuple[i2.Config, RunDir]:
    config = i2.Config(**settings)
    created = RunDir.create(config, out_root=tmp_path / "runs")
    meta = {**created.meta, "git_sha": "a" * 40, "git_dirty": dirty}
    return config, RunDir(created.path, created.config, meta)


def _stop_at_data(monkeypatch: pytest.MonkeyPatch) -> None:
    def touched(**kwargs: Any) -> i2.Sources:
        raise DataTouchedError

    monkeypatch.setattr(i2, "load_sources", touched)


def test_cli_discovers_i2(tmp_path: Path) -> None:
    experiment = cli.load_experiment("i2")
    assert experiment.config_cls is i2.Config
    assert experiment.run is i2.run
    defaults = i2.Config()
    assert (defaults.experiment, defaults.stage, defaults.go) == (
        "i2",
        "prepare",
        "",
    )
    out = tmp_path / "runs"
    with pytest.raises(ValueError, match="go"):
        cli.main(
            [
                "run",
                "i2",
                "--model",
                "qwen3-0.6b-base",
                "--set",
                "stage=fit",
                "--out",
                str(out),
            ]
        )
    (config_file,) = out.glob("i2/qwen3-0.6b-base/*/config.json")
    stored = json.loads(config_file.read_text("utf-8"))
    assert (stored["stage"], stored["go"]) == ("fit", "")
    with pytest.raises(SystemExit):
        cli.main(["run", "i2", "--set", "stage=analyse", "--out", str(out)])


@pytest.mark.parametrize("stage", ["pilot", "fit"])
@pytest.mark.parametrize("go", ["", "   "])
def test_fit_needs_a_go(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str, go: str
) -> None:
    _stop_at_data(monkeypatch)
    monkeypatch.setattr(i2, "cuda_device_name", lambda: None)
    config, run_dir = _run_dir(tmp_path, stage=stage, go=go)
    with pytest.raises(ValueError, match=f"{stage} needs an explicit go"):
        i2.run(config, run_dir)
    assert not (run_dir.path / "run_log.json").exists()
    # Prepare runs on CPU and needs no go.
    config, run_dir = _run_dir(tmp_path, stage="prepare")
    with pytest.raises(DataTouchedError):
        i2.run(config, run_dir)


@pytest.mark.parametrize("dirty", [True, None])
@pytest.mark.parametrize("stage", ["prepare", "pilot", "fit"])
def test_dirty_tree_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dirty: bool | None,
    stage: str,
) -> None:
    _stop_at_data(monkeypatch)
    monkeypatch.setattr(i2, "cuda_device_name", lambda: None)
    config, run_dir = _run_dir(tmp_path, dirty=dirty, stage=stage, go="ok")
    with pytest.raises(ValueError, match="clean tree"):
        i2.run(config, run_dir)
    assert not (run_dir.path / "run_log.json").exists()


@pytest.mark.parametrize(
    ("stage", "model"),
    [
        ("pilot", "qwen3-0.6b"),
        ("pilot", "qwen3-1.7b-base"),
        ("pilot", "qwen3-1.7b"),
        ("pilot", "gpt2"),
        ("fit", "gpt2"),
        ("prepare", "gpt2"),
        ("analysis", "gpt2"),
    ],
)
def test_models_outside_the_protocol_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str, model: str
) -> None:
    _stop_at_data(monkeypatch)
    monkeypatch.setattr(i2, "cuda_device_name", lambda: None)
    config, run_dir = _run_dir(tmp_path, model=model, stage=stage, go="ok")
    with pytest.raises(ValueError, match=r"sections 2\.1 and 10"):
        i2.run(config, run_dir)
    assert not (run_dir.path / "run_log.json").exists()
    # The pilot runs on the base 0.6B checkpoint, the other stages on the
    # four checkpoints of section 2.1.
    allowed = [("pilot", "qwen3-0.6b-base")] + [
        (other, key)
        for other in ("prepare", "fit")
        for key in (
            "qwen3-0.6b-base",
            "qwen3-0.6b",
            "qwen3-1.7b-base",
            "qwen3-1.7b",
        )
    ]
    for other, key in allowed:
        config, run_dir = _run_dir(tmp_path, model=key, stage=other, go="ok")
        with pytest.raises(DataTouchedError):
            i2.run(config, run_dir)


@pytest.mark.parametrize("model", ["qwen3-1.7b-base", "qwen3-1.7b"])
@pytest.mark.parametrize("gpu", ["NVIDIA L4", "Tesla T4"])
def test_1_7b_refused_on_l4_and_t4(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str, gpu: str
) -> None:
    # The pilot runs on qwen3-0.6b-base only, so the fit is the GPU stage
    # of a 1.7B checkpoint.
    _stop_at_data(monkeypatch)
    monkeypatch.setattr(i2, "cuda_device_name", lambda: gpu)
    config, run_dir = _run_dir(tmp_path, model=model, stage="fit", go="ok")
    with pytest.raises(ValueError, match="never runs on an L4 or a T4"):
        i2.run(config, run_dir)
    assert not (run_dir.path / "run_log.json").exists()
    # A 0.6B checkpoint may use the L4 or T4; a 1.7B one a larger GPU.
    for other_model, other_gpu in (
        ("qwen3-0.6b-base", gpu),
        *((model, large) for large in LARGE_GPUS),
    ):
        monkeypatch.setattr(i2, "cuda_device_name", lambda g=other_gpu: g)
        config, run_dir = _run_dir(
            tmp_path, model=other_model, stage="fit", go=f"ok {other_gpu}"
        )
        with pytest.raises(DataTouchedError):
            i2.run(config, run_dir)
    assert not i2.refused_gpu("qwen3-1.7b", "NVIDIA L40S")


def test_run_log_is_written_before_any_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(i2, "cuda_device_name", lambda: "NVIDIA L4")
    logged: list[object] = []

    def touched(**kwargs: Any) -> i2.Sources:
        logged.append(run_dir.read_json("run_log"))
        raise DataTouchedError

    monkeypatch.setattr(i2, "load_sources", touched)
    config, run_dir = _run_dir(
        tmp_path, stage="fit", go="author go: L4, 7 h, 24 units"
    )
    with pytest.raises(DataTouchedError):
        i2.run(config, run_dir)
    (log,) = logged
    assert isinstance(log, dict)
    assert log["go"] == "author go: L4, 7 h, 24 units"
    assert (log["stage"], log["run_kind"], log["model"]) == (
        "fit",
        "full",
        "qwen3-0.6b-base",
    )
    assert log["cuda_device"] == "NVIDIA L4"


def test_reduced_model_drops_variants_and_controls(
    tmp_path: Path, study: Study
) -> None:
    assert i2.run_kind("qwen3-1.7b", "fit") == "reduced"
    for model in ("qwen3-0.6b-base", "qwen3-0.6b", "qwen3-1.7b-base"):
        assert i2.run_kind(model, "fit") == "full"
    assert i2.readers_of("reduced") == ("R", "Ref", "LS", "Ref-clean")
    assert set(i2.readers_of("full")) == {
        "R",
        "Ref",
        "LS",
        "Ref-clean",
        "V-mean",
        "V-max",
        "V-text3",
        "V-cons",
        "text-first",
        "shuffled",
    }
    config, run_dir = _run_dir(
        tmp_path, model="qwen3-1.7b", stage="fit", go="ok"
    )
    i2.run(config, run_dir)
    assert [e["task"] for e in study.extractions] == list(i2.TASKS)
    for extraction in study.extractions:
        task = extraction["task"]
        assert extraction["readouts"] == ("last", "stim_last")
        assert not any("text-first" in key for key in extraction["keys"])
        conditions = i2.endpoint_conditions(task) + i2.verbatim_conditions(task)
        for condition in (*conditions, i2.TAIL):
            assert f"test/{condition.name}" in extraction["keys"]
        names = [k for k in run_dir.read_arrays(f"scores_{task}") if "." in k]
        readers = {key.split(".")[2] for key in names}
        sizes = {key.split(".")[1] for key in names}
        assert readers == {"R", "Ref", "LS", "Ref-clean"}
        assert sizes == {"8", "12"}
    summary = run_dir.read_json("summary")
    assert isinstance(summary, dict)
    assert summary["run_kind"] == "reduced"
    assert summary["readers"] == ["R", "Ref", "LS", "Ref-clean"]


def test_pilot_encodes_no_test_block(tmp_path: Path, study: Study) -> None:
    config, run_dir = _run_dir(tmp_path, stage="pilot", go="ok")
    i2.run(config, run_dir)
    (extraction,) = study.extractions
    assert extraction["task"] == "sentiment"
    assert not any(key.startswith("test/") for key in extraction["keys"])
    assert any(key.startswith("selection/") for key in extraction["keys"])
    keys = set(run_dir.read_arrays("scores_sentiment"))
    assert keys == {
        "selection_pairs",
        *(f"selection.8.{r}" for r in ("R", "Ref", "LS")),
    }
    assert scores_shape(run_dir, "sentiment", "selection.8.R") == (1, 3, 2, 6)
    summary = run_dir.read_json("summary")
    assert isinstance(summary, dict)
    assert summary["run_kind"] == "pilot"
    assert summary["sizes"] == {"sentiment": [[8, 1]]}
    assert set(summary["timings"]["fit_s_by_reader"]) == {"R", "Ref", "LS"}


def scores_shape(run_dir: RunDir, task: str, key: str) -> tuple[int, ...]:
    """The shape of one array of a score file."""
    return tuple(run_dir.read_arrays(f"scores_{task}")[key].shape)


def test_stops_end_the_run_with_their_deviation_record(
    tmp_path: Path, study: Study, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = i2._with_decoy

    def glued(task: str, user: str, line: str, placement: Any) -> str:
        # A post decoy that also writes before the text changes the tokens
        # through the last text token.
        if placement == "post":
            user = user.replace("{stimulus}", "zz {stimulus}")
        return original(task, user, line, placement)

    monkeypatch.setattr(i2, "_with_decoy", glued)
    config, run_dir = _run_dir(tmp_path, stage="fit", go="ok")
    with pytest.raises(i2.PreregisteredStopError, match=r"section 4\.7"):
        i2.run(config, run_dir)
    record = json.loads((run_dir.path / "deviation.json").read_text("utf-8"))
    assert (record["check"], record["task"]) == ("binding", "sentiment")
    log = run_dir.read_json("run_log")
    assert isinstance(log, dict)
    assert log["stopped"]["check"] == "binding"
    assert not list(run_dir.path.glob("scores_*"))
    assert not (run_dir.path / "summary.json").exists()


def test_a_late_numerical_stop_leaves_no_fit_of_any_task(
    tmp_path: Path, study: Study, monkeypatch: pytest.MonkeyPatch
) -> None:
    checked = i2.numerical_check

    def shifted(
        features: Any, comparisons: Any, readouts: Any, layers: Any, **kw: Any
    ) -> i2.NumericalReport:
        # The second task moves a post rendering, so its check fails after
        # the first task passed.
        if kw.get("task") == "truth_negations":
            changed, _ = comparisons[0]
            features = {**features, changed: np.asarray(features[changed]) + 1}
        return checked(features, comparisons, readouts, layers, **kw)

    monkeypatch.setattr(i2, "numerical_check", shifted)
    config, run_dir = _run_dir(tmp_path, stage="fit", go="ok")
    with pytest.raises(i2.PreregisteredStopError, match=r"section 6\.1"):
        i2.run(config, run_dir)
    record = json.loads((run_dir.path / "deviation.json").read_text("utf-8"))
    assert (record["check"], record["task"]) == ("numerical", "truth_negations")
    log = run_dir.read_json("run_log")
    assert isinstance(log, dict)
    assert log["stopped"]["check"] == "numerical"
    # No fit is made for any task (section 6.1), and every cache is gone.
    assert not list(run_dir.path.glob("fits_*"))
    assert not list(run_dir.path.glob("scores_*"))
    assert not (run_dir.path / "summary.json").exists()
    assert [e["task"] for e in study.extractions] == ["sentiment"]
    assert not study.extractions[0]["path"].exists()


def _spy_on_the_order(
    study: Study, monkeypatch: pytest.MonkeyPatch
) -> list[tuple[str, int]]:
    """Checks the M5 order at every stacked fit and logs (task, loads)."""
    fits: list[tuple[str, int]] = []
    fit_stacked = tr.fit_stacked

    def spy(*args: Any, **kwargs: Any) -> tr.StackedFit:
        # Every task is extracted and checked before the first fit, every
        # model is freed, and the memmap of a task is deleted after its
        # fits: the task being fitted and the later ones are on disk.
        assert all(ref() is None for ref in study.models)
        assert [e["task"] for e in study.extractions] == list(i2.TASKS)
        on_disk = [e["path"].exists() for e in study.extractions]
        current = on_disk.index(True)
        assert all(on_disk[current:])
        folder = study.extractions[current]["path"].parent
        assert len(list(folder.iterdir())) == len(on_disk) - current
        fits.append((study.extractions[current]["task"], len(study.loads)))
        return fit_stacked(*args, **kwargs)

    monkeypatch.setattr(tr, "fit_stacked", spy)
    return fits


def _partitions_record(run_dir: RunDir) -> dict[str, Any]:
    record = run_dir.read_json("partitions")
    assert isinstance(record, dict)
    return record


def _no_weights(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("weights were loaded")


def test_prepare_loads_no_weights(
    tmp_path: Path, study: Study, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(i2, "load_model", _no_weights)
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", _no_weights)
    config, run_dir = _run_dir(tmp_path, stage="prepare")
    i2.run(config, run_dir)
    checks = run_dir.read_json("checks")
    assert isinstance(checks, dict)
    assert all(checks[task]["binding_checked"] > 0 for task in i2.TASKS)
    pinned = MODELS["qwen3-0.6b-base"]
    assert set(study.pinned) == {
        (part, pinned.repo_id, pinned.revision)
        for part in ("config", "tokenizer")
    }


@pytest.mark.parametrize("key", ["qwen3-0.6b-base", "qwen3-0.6b"])
def test_weightless_model_matches_a_real_load(
    tiny_qwen3: LoadedModel, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    tiny_qwen3.model.config.max_position_embeddings = 1024
    _serve_tiny_parts(tiny_qwen3, monkeypatch, Study())

    def weights(repo_id: str, **kwargs: Any) -> Any:
        return copy.deepcopy(tiny_qwen3.model)

    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", weights)
    real = i2.load_reader_model(key, device="cpu")
    view = i2.load_weightless_model(key)
    assert all(p.device.type == "meta" for p in view.model.parameters())
    for field in ("checkpoint", "n_layers", "bos_id", "pad_id", "default_bos"):
        assert getattr(view, field) == getattr(real, field), field
    chats = (i1.chat_format(real), i1.chat_format(view))
    assert chats[0].kind == chats[1].kind
    example = _sst(1, 12)[0]
    prompts = [
        [
            i2.render(task, condition, example, chat).text
            for task in i2.TASKS
            for condition in (i2.Condition("test"), i2.TAIL)
        ]
        for chat in chats
    ]
    assert prompts[0] == prompts[1]
    got, want = view.encode(prompts[1]), real.encode(prompts[0])
    assert torch.equal(got.input_ids, want.input_ids)
    assert (got.offsets, got.lengths, got.has_bos) == (
        want.offsets,
        want.lengths,
        want.has_bos,
    )


def test_the_loader_settings_are_restored_after_a_test(
    tiny_qwen3: LoadedModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        huggingface_hub.constants, "HF_HUB_DISABLE_SYMLINKS_WARNING", False
    )
    monkeypatch.delenv("DISABLE_SAFETENSORS_CONVERSION", raising=False)
    with pytest.MonkeyPatch.context() as inner:
        _serve_tiny_parts(tiny_qwen3, inner, Study())
        i2.load_weightless_model("qwen3-0.6b-base")
    assert huggingface_hub.constants.HF_HUB_DISABLE_SYMLINKS_WARNING is False
    assert "DISABLE_SAFETENSORS_CONVERSION" not in os.environ


def test_prepare_writes_the_same_records_with_or_without_weights(
    tmp_path: Path,
    study: Study,
    tiny_qwen3: LoadedModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_forward(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("prepare ran a forward pass")

    monkeypatch.setattr(type(tiny_qwen3.model), "forward", no_forward)
    config, weightless = _run_dir(tmp_path / "weightless", stage="prepare")
    i2.run(config, weightless)
    monkeypatch.setattr(
        i2,
        "load_weightless_model",
        lambda key: i2.load_reader_model(key, device="cpu"),
    )
    config, loaded = _run_dir(tmp_path / "loaded", stage="prepare")
    i2.run(config, loaded)
    assert study.loads == [("qwen3-0.6b-base", "cpu")]
    for name in ("partitions", "checks"):
        assert weightless.read_json(name) == loaded.read_json(name), name


def test_smoke_run_writes_scores_and_tables(
    tmp_path: Path, study: Study, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, prepared = _run_dir(tmp_path, stage="prepare")
    i2.run(config, prepared)
    assert not study.loads
    assert not study.extractions
    record = _partitions_record(prepared)
    for task in i2.TASKS:
        entry = record[task]
        assert set(entry["blocks"]) == {"test", "selection", "reservoir"}
        assert [[size, len(d)] for size, d in entry["draws"].items()] == [
            ["8", 2],
            ["12", 2],
        ]
        assert len(entry["test_units"]) == 3
    checks = prepared.read_json("checks")
    assert isinstance(checks, dict)
    for task in i2.TASKS:
        assert checks[task]["binding_checked"] > 0
        assert set(checks[task]["tail"]) == {"members", "no_period", "changed"}
    assert record["truth_negations"]["test_units"] == [
        _sources().subjects[a]
        for a, _ in record["truth_negations"]["blocks"]["test"]["pairs"]
    ]

    fits = _spy_on_the_order(study, monkeypatch)
    config, run_dir = _run_dir(tmp_path, stage="fit", go="ok")
    i2.run(config, run_dir)
    # One memmap per task and the model freed before the fits (M5 order):
    # one load per task, all before any fit.
    assert list(dict(fits).items()) == [(task, 3) for task in i2.TASKS]
    assert all(not e["path"].exists() for e in study.extractions)
    fitted = _partitions_record(run_dir)
    for task in i2.TASKS:
        assert fitted[task]["blocks"] == record[task]["blocks"]
        assert fitted[task]["draws"] == record[task]["draws"]
        n_test = len(
            i2.endpoint_conditions(task) + i2.verbatim_conditions(task)
        )
        n_sel = len(i2.selection_conditions(task))
        arrays = run_dir.read_arrays(f"scores_{task}")
        assert arrays["test_pairs"].shape == (3, 2)
        assert arrays["tail_members"].shape == (3, 2)
        for size in (8, 12):
            for reader in i2.readers_of("full"):
                draws = 1 if reader == "shuffled" else 2
                if reader == "shuffled" and size == 12:
                    assert f"test.{size}.{reader}" not in arrays
                    continue
                test = arrays[f"test.{size}.{reader}"]
                conditions = 2 if reader == "text-first" else n_test
                assert test.shape == (draws, 3, 2, conditions)
                assert np.isfinite(test).all()
                selection = arrays[f"selection.{size}.{reader}"]
                width = {"Ref-clean": 1, "text-first": 1}.get(reader, n_sel)
                assert selection.shape == (draws, 3, 2, width)
                if reader != "text-first":
                    tail = arrays[f"tail.{size}.{reader}"]
                    assert tail.shape == (draws, 3, 2)
                    members = arrays["tail_members"]
                    assert np.isfinite(tail[:, members]).all()
                    assert np.isnan(tail[:, ~members]).all()
        fits = run_dir.read_json(f"fits_{task}")
        assert isinstance(fits, dict)
        r_fit = fits["8"]["0"]["R"]
        assert len(r_fit["layer_params"]) == 3
        assert r_fit["seed"] == tr.component_seed(task, 8, 0, "R")
        assert fits["12"]["1"]["Ref"]["layer"] in (1, 2, 3)
        # As in M5, the control shuffles the training and selection labels.
        assert fits["8"]["0"]["shuffled"]["label_seeds"] == {
            "training": tr.component_seed(task, 8, 0, "shuffle"),
            "selection": tr.component_seed(task, 8, 0, "shuffle-selection"),
        }
        assert list(fits["12"]["0"]) == [
            r for r in i2.readers_of("full") if r != "shuffled"
        ]
    index = run_dir.read_json("scores")
    assert isinstance(index, dict)
    assert index["conditions"]["utility"]["test"] == [
        c.name
        for c in i2.endpoint_conditions("utility")
        + i2.verbatim_conditions("utility")
    ]
    assert index["conditions"]["utility"]["text-first"] == [
        "text-first",
        "text-first/P-D/post/against",
    ]
    summary = run_dir.read_json("summary")
    assert isinstance(summary, dict)
    assert summary["commit"] == "a" * 40
    assert summary["run_kind"] == "full"
    assert set(summary["timings"]) >= {"total_s", "fit_s_by_reader"}
    assert set(summary["peak_memory"]) == {"extract", "fit"}
    for task in i2.TASKS:
        assert summary["numerical"][task]["max_ratio"] <= 1e-3
    readouts = {e["task"]: e["readouts"] for e in study.extractions}
    assert readouts == {task: i2.READOUTS for task in i2.TASKS}
