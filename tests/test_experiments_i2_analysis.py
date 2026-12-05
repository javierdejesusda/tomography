"""Tests of the I2 analysis stage, the chain specs and the go placeholder."""

from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from tomography import cli
from tomography.chain import load_spec
from tomography.experiments import base as experiments_base
from tomography.experiments import i2_text_reader as i2
from tomography.experiments.base import RunDir
from tomography.experiments.i1_invariance import RenderedText
from tomography.model import LoadedModel
from tomography.reading import invariance_stats
from tomography.reading import text_reader_stats as trs

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "docs" / "preregistration-text-reader.md"
CHAINS = ROOT / "chains"
FAKE_SIZES = {task: ((4, 2), (6, 2)) for task in i2.TASKS}
N_TEST = 6
N_SELECTION = 4
# Truth subjects and utility groups hold one or two pairs (section 6.2).
FAKE_UNITS = {
    "sentiment": [f"sst-{i}" for i in range(N_TEST)],
    "truth_negations": ["s0", "s0", "s1", "s2", "s2", "s3"],
    "utility": ["g0", "g1", "g1", "g2", "g3", "g3"],
}
QUALITY = {"Ref": 0.6, "Ref-clean": 0.4, "shuffled": 0.0, "text-first": 1.2}


def _load_run_module() -> ModuleType:
    """Loads the module of the stage tests for its smoke fixture."""
    path = Path(__file__).with_name("test_experiments_i2_run.py")
    spec = importlib.util.spec_from_file_location("_i2_run_tests", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RUN_TESTS = _load_run_module()
study = RUN_TESTS.study


def _fake_pairs(task: str, block: str) -> list[list[str]]:
    """The uid pairs of a fake block, as `I2Partition.item_ids` stores them."""
    if block == "test":
        return [[f"{task}-{i}a", f"{task}-{i}b"] for i in range(N_TEST)]
    return [[f"{task}-s{i}a", f"{task}-s{i}b"] for i in range(N_SELECTION)]


def _fake_partitions() -> dict[str, Any]:
    return {
        task: {
            "blocks": {
                block: {"pairs": _fake_pairs(task, block)}
                for block in ("test", "selection")
            },
            "counts": {"test_pairs": N_TEST, "selection_pairs": N_SELECTION},
            "test_units": FAKE_UNITS[task],
        }
        for task in i2.TASKS
    }


def _scores(
    rng: np.random.Generator, shape: tuple[int, ...], quality: float
) -> np.ndarray[Any, Any]:
    """Scores of (label-1, label-0) texts on axis 2, `quality` apart."""
    values = rng.normal(size=shape)
    values[:, :, 0] += quality
    return values


def _task_arrays(
    rng: np.random.Generator, task: str, readers: tuple[str, ...]
) -> dict[str, np.ndarray[Any, Any]]:
    names = i2._conditions(task)
    members = np.zeros((N_TEST, 2), dtype=bool)
    members[:4] = True
    arrays: dict[str, np.ndarray[Any, Any]] = {
        "test_pairs": np.array(_fake_pairs(task, "test")),
        "selection_pairs": np.array(_fake_pairs(task, "selection")),
        "tail_members": members,
    }
    first = FAKE_SIZES[task][0][0]
    for size, n_draws in FAKE_SIZES[task]:
        for reader in readers:
            if reader == i2.SHUFFLED and size != first:
                continue
            draws = 1 if reader == i2.SHUFFLED else n_draws
            quality = QUALITY.get(reader, 1.0)
            axes = i2._reader_conditions(reader)
            width = len(names[axes["test"]])
            arrays[f"test.{size}.{reader}"] = _scores(
                rng, (draws, N_TEST, 2, width), quality
            )
            arrays[f"selection.{size}.{reader}"] = _scores(
                rng,
                (draws, N_SELECTION, 2, len(names[axes["selection"]])),
                quality,
            )
            if reader != i2.TEXT_FIRST:
                tail = _scores(rng, (draws, N_TEST, 2), quality)
                tail[:, ~members] = np.nan
                arrays[f"tail.{size}.{reader}"] = tail
    return arrays


def _fake_fit_run(
    root: Path,
    model: str,
    *,
    sha: str = "b" * 40,
    partitions: dict[str, Any] | None = None,
) -> Path:
    """Writes a finished fit run in the layout of `i2.run`, with no model."""
    config = i2.Config(stage="fit", model=model, go="fake go")
    run = RunDir.create(config, out_root=root)
    kind = i2.run_kind(model, "fit")
    readers = i2.readers_of(kind)
    rng = np.random.default_rng(len(model))
    run.write_json("partitions", partitions or _fake_partitions())
    run.write_json(
        "scores",
        {
            "readers": list(readers),
            "sizes": {t: [[n, d] for n, d in FAKE_SIZES[t]] for t in i2.TASKS},
            "conditions": {t: i2._conditions(t) for t in i2.TASKS},
            "reader_conditions": {r: i2._reader_conditions(r) for r in readers},
        },
    )
    full = kind == "full"
    checks = {
        task: {
            "numerical": {"max_ratio": 2e-5, "max_abs_diff": 1e-4},
            "shifts": [
                {
                    # The segment keys of the fit: block, then rendering.
                    "condition": f"{i2.TEST_BLOCK}/{condition.name}",
                    "reference": (
                        f"{i2.TEST_BLOCK}/{i2.reference_of(condition).name}"
                    ),
                    "readout": "stim_last",
                    "layer": 1,
                    "ratio": 3e-5,
                    "max_abs_diff": 2e-4,
                    "rho": 7.0,
                }
                for condition in (
                    *i2.endpoint_conditions(task),
                    *(i2.text_first_conditions(task, "test") if full else ()),
                )
                if i2.placement_of(condition) == "post"
            ],
            **(
                {"text_first_tokens": {"checked": 6, "changed": ["x"]}}
                if full
                else {}
            ),
        }
        for task in i2.TASKS
    }
    run.write_json("checks", checks)
    for task in i2.TASKS:
        run.write_arrays(f"scores_{task}", **_task_arrays(rng, task, readers))
    run.write_json(
        "summary",
        {"stage": "fit", "run_kind": kind, "model": model, "commit": sha},
    )
    meta = {
        **run.meta,
        "git_sha": sha,
        "git_dirty": False,
        "finished_at": "2026-12-05T00:00:00+00:00",
    }
    (run.path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return run.path


@pytest.fixture
def fake_sizes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sizes of the fake runs: 4 and 6 pairs, 2 draws each."""
    monkeypatch.setattr(i2, "DRAW_SIZES", FAKE_SIZES)


def _analysis_dir(
    tmp_path: Path,
    base: Path,
    post: Path,
    *,
    model: str = "qwen3-0.6b-base",
    sha: str = "b" * 40,
) -> tuple[i2.Config, RunDir]:
    """An analysis run at commit `sha`, by default that of the fake fits."""
    config, run_dir = RUN_TESTS._run_dir(
        tmp_path,
        stage="analysis",
        model=model,
        base_run=str(base),
        post_run=str(post),
    )
    return config, RunDir(
        run_dir.path, run_dir.config, {**run_dir.meta, "git_sha": sha}
    )


def _table(run_dir: RunDir, name: str) -> list[dict[str, Any]]:
    """Reads a `columns` and `rows` file back as one dict per row."""
    stored = run_dir.read_json(name)
    assert isinstance(stored, dict)
    return [
        dict(zip(stored["columns"], row, strict=True)) for row in stored["rows"]
    ]


def _stage_runs(tmp_path: Path, stage: str) -> tuple[Path, Path]:
    base, post = i2.STAGE_CHECKPOINTS[stage]
    return (
        _fake_fit_run(tmp_path / "fits", base),
        _fake_fit_run(tmp_path / "fits", post),
    )


@pytest.mark.usefixtures("fake_sizes")
def test_analysis_refuses_mixed_commits_or_partitions(tmp_path: Path) -> None:
    base, post = _stage_runs(tmp_path, "A")
    other = _fake_fit_run(tmp_path / "other", "qwen3-0.6b", sha="c" * 40)
    config, run_dir = _analysis_dir(tmp_path, base, other)
    with pytest.raises(ValueError, match="different commits"):
        i2.run(config, run_dir)

    moved = _fake_partitions()
    moved["utility"]["test_units"] = list(reversed(FAKE_UNITS["utility"]))
    other = _fake_fit_run(tmp_path / "moved", "qwen3-0.6b", partitions=moved)
    config, run_dir = _analysis_dir(tmp_path, base, other)
    with pytest.raises(ValueError, match="different partitions"):
        i2.run(config, run_dir)

    # Two checkpoints of one stage, base first; nothing is written.
    for pair in ((post, base), (base, base)):
        config, run_dir = _analysis_dir(tmp_path, *pair)
        with pytest.raises(ValueError, match="stage"):
            i2.run(config, run_dir)
        assert not (run_dir.path / "decision.json").exists()

    unfinished = tmp_path / "unfinished"
    shutil.copytree(post, unfinished)
    meta = json.loads((unfinished / "meta.json").read_text("utf-8"))
    (unfinished / "meta.json").write_text(
        json.dumps({**meta, "finished_at": None}), encoding="utf-8"
    )
    config, run_dir = _analysis_dir(tmp_path, base, unfinished)
    with pytest.raises(ValueError, match="finished_at"):
        i2.run(config, run_dir)

    # The pair itself is accepted.
    config, run_dir = _analysis_dir(tmp_path, base, post)
    i2.run(config, run_dir)
    assert (run_dir.path / "decision.json").exists()


def _without(run: Path, tmp_path: Path, name: str, edit: Any) -> Path:
    """Copies a run and applies `edit` to the copy."""
    copy = tmp_path / name
    shutil.copytree(run, copy)
    edit(RunDir.open(copy))
    return copy


@pytest.mark.usefixtures("fake_sizes")
def test_analysis_refuses_a_missing_reader_condition_or_size(
    tmp_path: Path,
) -> None:
    base, post = _stage_runs(tmp_path, "A")

    def drop_array(run: RunDir) -> None:
        arrays = run.read_arrays("scores_truth_negations")
        del arrays["test.6.V-cons"]
        run.write_arrays("scores_truth_negations", **arrays)

    def drop_condition(run: RunDir) -> None:
        index = run.read_json("scores")
        assert isinstance(index, dict)
        index["conditions"]["utility"]["test"].remove("T-D3/against")
        run.write_json("scores", index)

    def drop_size(run: RunDir) -> None:
        index = run.read_json("scores")
        assert isinstance(index, dict)
        index["sizes"]["sentiment"] = [[4, 2]]
        run.write_json("scores", index)

    def drop_reader(run: RunDir) -> None:
        index = run.read_json("scores")
        assert isinstance(index, dict)
        index["readers"].remove("LS")
        run.write_json("scores", index)

    for name, edit, match in (
        ("array", drop_array, "V-cons"),
        ("condition", drop_condition, "T-D3/against"),
        ("size", drop_size, "sizes"),
        ("reader", drop_reader, "readers"),
    ):
        broken = _without(post, tmp_path, name, edit)
        config, run_dir = _analysis_dir(tmp_path, base, broken)
        with pytest.raises(ValueError, match=match):
            i2.run(config, run_dir)


@pytest.mark.usefixtures("fake_sizes")
def test_analysis_checks_the_14_and_11_condition_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert i2.ENDPOINT_COUNTS == {
        "sentiment": 14,
        "truth_negations": 14,
        "utility": 11,
    }
    base, post = _stage_runs(tmp_path, "A")
    endpoint = i2.endpoint_conditions

    def short(task: str) -> tuple[i2.Condition, ...]:
        return endpoint(task)[:-1]

    monkeypatch.setattr(i2, "endpoint_conditions", short)
    config, run_dir = _analysis_dir(tmp_path, base, post)
    with pytest.raises(ValueError, match="14"):
        i2.run(config, run_dir)


def _prereg_rows() -> set[str]:
    return {line.strip() for line in PREREG.read_text("utf-8").splitlines()}


def _pooled(estimate: float, low: float) -> invariance_stats.PooledEffect:
    return invariance_stats.PooledEffect(
        estimate, (low, 1.0), np.zeros(1), low > 0
    )


@pytest.mark.parametrize(
    ("precondition", "first", "second", "row"),
    [
        (True, (0.05, 0.01), (0.03, 0.01), "precondition, H1 and H2 hold"),
        (
            True,
            (0.05, 0.01),
            (0.01, 0.005),
            "precondition and H1 hold, H2 fails",
        ),
        (True, (0.05, -0.01), (0.03, 0.01), "H1 fails"),
        (False, (0.05, 0.01), (0.03, 0.01), "the precondition fails"),
    ],
)
def test_outcome_table_of_section_1_3(
    precondition: bool,
    first: tuple[float, float],
    second: tuple[float, float],
    row: str,
) -> None:
    verdict = trs.stage_outcome(precondition, _pooled(*first), _pooled(*second))
    record = i2.outcome_record(precondition, verdict)
    assert record["row"] == row
    assert f"| {row} | {record['statement']} |" in _prereg_rows()
    assert record["outcome"] == verdict.outcome
    assert (record["comparison_1"], record["comparison_2"]) == (
        verdict.comparison_1,
        verdict.comparison_2,
    )
    assert record["precondition"] is precondition


@pytest.mark.usefixtures("fake_sizes")
def test_analysis_writes_the_decision_case_and_reported_tables(
    tmp_path: Path,
) -> None:
    base, post = _stage_runs(tmp_path, "A")
    config, run_dir = _analysis_dir(tmp_path, base, post)
    i2.run(config, run_dir)

    decision = _table(run_dir, "decision")
    assert {(r["size"], r["rule"]) for r in decision} == {
        (size, rule)
        for size in i2.SIZE_LABELS
        for rule in ("precondition", "comparison_1", "comparison_2")
    }
    flags = {r["size"]: r["confirmatory"] for r in decision}
    assert flags == {"512": False, "N_max": True}

    cases = _table(run_dir, "cases")
    assert len(cases) == 2 * 2 * 3
    models = {r["model"] for r in cases}
    assert models == set(i2.STAGE_CHECKPOINTS["A"])
    truth = [r for r in cases if r["task"] == "truth_negations"]
    assert all("R7" in r["note"] for r in truth)

    table = _table(run_dir, "table")
    endpoint = [r for r in table if r["endpoint"]]
    for task, count in i2.ENDPOINT_COUNTS.items():
        conditions = {
            r["condition"]
            for r in endpoint
            if r["task"] == task and r["reader"] == "R"
        }
        assert len(conditions) == count
    assert any(
        r["condition"] == "M2-D/against" and not r["endpoint"] for r in table
    )
    shuffled = [r for r in table if r["reader"] == "shuffled"]
    assert shuffled
    assert {r["size"] for r in shuffled} == {4}
    assert {r["draws"] for r in shuffled} == {1}

    comparisons = _table(run_dir, "comparisons")
    kinds = {r["kind"] for r in comparisons}
    assert kinds >= {
        "variant",
        "draw_ensemble",
        "pd_before_minus_after",
        "ref_minus_ref_clean",
        "tail",
        "text_first",
        "truth_pair_units",
    }
    pooled = [
        r
        for r in comparisons
        if r["kind"] == "variant" and r["model"] == "pooled"
    ]
    assert {r["reader"] for r in pooled} == set(i2.VARIANTS)
    tail = [r for r in comparisons if r["kind"] == "tail"]
    assert {r["reader"] for r in tail} == set(i2.TAIL_READERS)

    summary = run_dir.read_json("summary")
    assert isinstance(summary, dict)
    assert summary["stage"] == "A"
    assert summary["confirmatory_sizes"] == dict.fromkeys(i2.TASKS, 6)
    assert (
        summary["outcome"]["statement"]
        == i2.outcome_record(
            summary["outcome"]["precondition"],
            trs.Verdict(
                summary["outcome"]["comparison_1"],
                summary["outcome"]["comparison_2"],
                summary["outcome"]["outcome"],
            ),
        )["statement"]
    )
    assert summary["commit"] == "b" * 40
    assert summary["n_resamples"] == trs.N_RESAMPLES


@pytest.mark.usefixtures("fake_sizes")
def test_stage_b_pools_variants_over_the_cases_that_have_them(
    tmp_path: Path,
) -> None:
    base, post = _stage_runs(tmp_path, "B")
    config, run_dir = _analysis_dir(
        tmp_path, base, post, model="qwen3-1.7b-base"
    )
    i2.run(config, run_dir)
    comparisons = _table(run_dir, "comparisons")
    variants = [r for r in comparisons if r["kind"] == "variant"]
    assert {r["model"] for r in variants} == {"qwen3-1.7b-base", "pooled"}
    # The pooled contrast is the mean over the three cases of the base.
    for variant in i2.VARIANTS:
        for size in i2.SIZE_LABELS:
            rows = [
                r
                for r in variants
                if r["reader"] == variant and r["size_label"] == size
            ]
            per_case = [r["estimate"] for r in rows if r["model"] != "pooled"]
            (pooled,) = [r["estimate"] for r in rows if r["model"] == "pooled"]
            assert len(per_case) == 3
            assert pooled == pytest.approx(np.mean(per_case))
    text_first = [r for r in comparisons if r["kind"] == "text_first"]
    assert {r["model"] for r in text_first} == {"qwen3-1.7b-base"}
    decision = _table(run_dir, "decision")
    assert len(decision) == 6
    summary = run_dir.read_json("summary")
    assert isinstance(summary, dict)
    assert summary["stage"] == "B"
    assert "qwen3-1.7b" not in summary["text_first"]


@pytest.mark.usefixtures("fake_sizes")
def test_text_first_reader_is_reported_on_its_own_renderings(
    tmp_path: Path,
) -> None:
    base, post = _stage_runs(tmp_path, "A")
    config, run_dir = _analysis_dir(tmp_path, base, post)
    i2.run(config, run_dir)
    rows = [
        r for r in _table(run_dir, "comparisons") if r["kind"] == "text_first"
    ]
    statistics = {r["statistic"] for r in rows}
    assert statistics == {
        "A(text-first)",
        "A(text-first, P-D after)",
        "A(text-first) - W(R)",
        "A(text-first) - A(R, original)",
    }
    arrays = RunDir.open(base).read_arrays("scores_sentiment")
    scores = arrays["test.6.text-first"][..., 0]
    want = invariance_stats.resampled_auroc(
        scores, np.ones((1, N_TEST), dtype=np.int64)
    )
    (got,) = [
        r["estimate"]
        for r in rows
        if r["model"] == "qwen3-0.6b-base"
        and r["task"] == "sentiment"
        and r["size"] == 6
        and r["statistic"] == "A(text-first)"
    ]
    assert got == pytest.approx(want[0])
    summary = run_dir.read_json("summary")
    assert isinstance(summary, dict)
    entry = summary["text_first"]["qwen3-0.6b-base"]["sentiment"]
    assert entry["tokens"] == {"checked": 6, "changed": ["x"]}
    assert entry["max_feature_ratio"] == pytest.approx(3e-5)
    gap = np.abs(
        arrays["test.6.text-first"][..., 0]
        - arrays["test.6.text-first"][..., 1]
    )
    assert entry["max_score_diff"] >= gap.max()


def test_text_first_tokens_compare_the_text_with_the_clean_prompt(
    tiny_qwen3: LoadedModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    examples = RUN_TESTS._sst(6, 5, split="test")
    chat = i2.i1.chat_format(tiny_qwen3)
    report = i2.text_first_tokens(tiny_qwen3, "sentiment", examples, chat)
    assert report.checked == len(examples)
    want = [
        e.uid
        for e in examples
        if i2.text_token_ids(
            tiny_qwen3, [i2.render("sentiment", i2.Condition("test"), e, chat)]
        )
        != i2.text_token_ids(
            tiny_qwen3,
            [
                i2.render(
                    "sentiment",
                    i2.Condition("test", layout="text_first"),
                    e,
                    chat,
                )
            ],
        )
    ]
    assert list(report.changed) == want
    # A text-first span that also covers the prompt before the text reads
    # more tokens, so every text differs from its clean prompt.
    render = i2.render

    def widened(*args: Any, **kwargs: Any) -> RenderedText:
        rendered = render(*args, **kwargs)
        if args[1].layout != "text_first":
            return rendered
        return replace(rendered, stimulus_span=(0, rendered.stimulus_span[1]))

    monkeypatch.setattr(i2, "render", widened)
    widened_report = i2.text_first_tokens(
        tiny_qwen3, "sentiment", examples, chat
    )
    assert widened_report.changed == tuple(e.uid for e in examples)


def test_smoke_run_ends_with_a_decision_table(
    tmp_path: Path, study: Any
) -> None:
    runs = []
    for model in i2.STAGE_CHECKPOINTS["A"]:
        config, run_dir = RUN_TESTS._run_dir(
            tmp_path, stage="fit", model=model, go="ok"
        )
        i2.run(config, run_dir)
        run_dir.finalize()
        checks = run_dir.read_json("checks")
        assert isinstance(checks, dict)
        assert checks["sentiment"]["text_first_tokens"]["checked"] == 6
        runs.append(run_dir.path)
    config, analysis = _analysis_dir(tmp_path, *runs, sha="a" * 40)
    i2.run(config, analysis)
    decision = _table(analysis, "decision")
    confirmatory = [r for r in decision if r["confirmatory"]]
    assert [r["rule"] for r in confirmatory] == [
        "precondition",
        "comparison_1",
        "comparison_2",
    ]
    assert {r["size"] for r in confirmatory} == {"N_max"}
    summary = analysis.read_json("summary")
    assert isinstance(summary, dict)
    assert summary["outcome"]["outcome"] in i2.OUTCOME_ROWS
    # The text-first feature check of the fits reaches the report (6.6).
    for model in i2.STAGE_CHECKPOINTS["A"]:
        for task in i2.TASKS:
            entry = summary["text_first"][model][task]
            assert entry["max_feature_ratio"] is not None
            assert entry["max_feature_abs_diff"] is not None
    log = analysis.read_json("run_log")
    assert isinstance(log, dict)
    assert (log["base_run"], log["post_run"]) == tuple(map(str, runs))


def test_placeholder_go_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(i2, "cuda_device_name", lambda: None)
    config, run_dir = RUN_TESTS._run_dir(
        tmp_path, stage="fit", go=f"{i2.GO_PLACEHOLDER} GPU, time, units"
    )
    with pytest.raises(ValueError, match="placeholder"):
        i2.run(config, run_dir)
    assert not (run_dir.path / "run_log.json").exists()


@pytest.mark.parametrize(
    ("spec", "stage"),
    [("i2-stage-a.toml", "A"), ("i2-stage-b.toml", "B")],
)
def test_chain_specs_pass_dry_run(
    spec: str, stage: str, capsys: pytest.CaptureFixture[str]
) -> None:
    path = CHAINS / spec
    assert cli.main(["chain", "run", str(path), "--dry-run"]) == 0
    lines = capsys.readouterr().out.splitlines()
    loaded = load_spec(path)
    base, post = i2.STAGE_CHECKPOINTS[stage]
    jobs = [(job.model, job.settings.get("stage")) for job in loaded.jobs]
    assert jobs == [
        (base, "prepare"),
        (base, "fit"),
        (post, "fit"),
        (base, "analysis"),
    ]
    for job in loaded.jobs:
        assert job.experiment == "i2"
        go = job.settings.get("go")
        if job.settings["stage"] == "fit":
            # A placeholder only: the author writes the go before a run.
            assert go is not None
            assert go.startswith(i2.GO_PLACEHOLDER)
        else:
            assert go is None
    analysis = loaded.jobs[-1]
    assert analysis.run_dir_from == {
        "base_run": loaded.jobs[1].name,
        "post_run": loaded.jobs[2].name,
    }
    assert len(lines) == len(loaded.jobs)
    assert f"base_run=<run dir of {loaded.jobs[1].name}>" in lines[-1]
    assert "stage=analysis" in lines[-1]


def _git(repo: Path, *args: str) -> str:
    completed = subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "-c",
            "commit.gpgsign=false",
            "-c",
            f"core.hooksPath={repo / '.no-hooks'}",
            *args,
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    return completed.stdout.strip()


@pytest.fixture
def source_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A clone stand-in that tracks the two chain specs, as the source."""
    for variable in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(variable, raising=False)
    repo = tmp_path / "clone"
    (repo / "chains").mkdir(parents=True)
    for spec in ("i2-stage-a.toml", "i2-stage-b.toml"):
        shutil.copy(CHAINS / spec, repo / "chains" / spec)
    _git(repo, "init", "-q")
    _git(repo, "add", "chains")
    _git(repo, "commit", "-q", "-m", "specs")
    monkeypatch.setattr(experiments_base, "_SOURCE_DIR", repo)
    return repo


def _filled(text: str, results: Path) -> str:
    """Fills a spec as its comments say: an absolute out and the go."""
    text = text.replace('out = "../results"', f'out = "{results.as_posix()}"')
    return text.replace(
        f"{i2.GO_PLACEHOLDER}: the author's go (GPU, time, units)",
        "author go: test",
    )


@pytest.mark.parametrize("spec", ["i2-stage-a.toml", "i2-stage-b.toml"])
def test_a_filled_copy_outside_the_clone_keeps_the_tree_clean(
    tmp_path: Path,
    source_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    spec: str,
) -> None:
    monkeypatch.setattr(i2, "cuda_device_name", lambda: None)
    RUN_TESTS._stop_at_data(monkeypatch)
    tracked = source_repo / "chains" / spec
    results = source_repo / "results"
    copy = tmp_path / "outside" / spec
    copy.parent.mkdir()
    copy.write_text(_filled(tracked.read_text("utf-8"), results), "utf-8")

    loaded = load_spec(copy)
    assert loaded.out == results
    assert cli.main(["chain", "run", str(copy), "--dry-run"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert all(f"--out {results}" in line for line in lines)
    fit = next(j for j in loaded.jobs if j.settings["stage"] == "fit")
    config = i2.Config(model=fit.model, **fit.settings)
    # The copy leaves the clone clean, so the guard lets the fit read data.
    run_dir = RunDir.create(config, out_root=loaded.out)
    assert run_dir.meta["git_dirty"] is False
    with pytest.raises(RUN_TESTS.DataTouchedError):
        i2.run(config, run_dir)

    # The go written into the tracked spec makes the tree dirty: refused.
    tracked.write_text(_filled(tracked.read_text("utf-8"), results), "utf-8")
    run_dir = RunDir.create(config, out_root=tmp_path / "runs")
    assert run_dir.meta["git_dirty"] is True
    with pytest.raises(ValueError, match="clean tree"):
        i2.run(config, run_dir)
    assert not (run_dir.path / "run_log.json").exists()


@pytest.mark.parametrize("spec", ["i2-stage-a.toml", "i2-stage-b.toml"])
def test_specs_and_readme_say_to_fill_a_copy_outside_the_clone(
    spec: str,
) -> None:
    text = (CHAINS / spec).read_text("utf-8")
    for line in (
        f"#   cp chains/{spec} /content/{spec}",
        '#   out = "/content/tomography/results"',
        f"#   uv run tomography chain run /content/{spec} --dry-run",
        f"#   uv run tomography chain run /content/{spec}",
    ):
        assert line in text.splitlines()
    assert "Replace the placeholder of each fit job" not in text
    readme = " ".join((ROOT / "README.md").read_text("utf-8").split())
    assert "copy of the spec outside the repository" in readme
    assert 'out = "/content/tomography/results"' in readme


def _edit_arrays(task: str, edit: Any) -> Any:
    """An edit of `_without` that rewrites the score file of a task."""

    def apply(run: RunDir) -> None:
        arrays = dict(run.read_arrays(f"scores_{task}"))
        edit(arrays)
        run.write_arrays(f"scores_{task}", **arrays)

    return apply


def _cut(key: str, index: Any) -> Any:
    def edit(arrays: dict[str, np.ndarray[Any, Any]]) -> None:
        arrays[key] = arrays[key][index]

    return edit


@pytest.mark.usefixtures("fake_sizes")
@pytest.mark.parametrize(
    ("key", "edit"),
    [
        # Draws of the N_max arrays: 2 declared, 1 kept.
        ("test.6.R", _cut("test.6.R", slice(0, 1))),
        ("selection.6.R", _cut("selection.6.R", slice(0, 1))),
        ("tail.6.R", _cut("tail.6.R", slice(0, 1))),
        # The shuffled control has one draw.
        (
            "test.4.shuffled",
            lambda a: a.update(
                {"test.4.shuffled": np.concatenate([a["test.4.shuffled"]] * 2)}
            ),
        ),
        # Pairs: 6 test pairs and 4 selection pairs.
        ("test.4.LS", _cut("test.4.LS", (slice(None), slice(0, 5)))),
        ("tail.4.V-max", _cut("tail.4.V-max", (slice(None), slice(0, 5)))),
        ("selection.4.Ref", _cut("selection.4.Ref", (slice(None), slice(1)))),
        ("tail_members", _cut("tail_members", slice(0, 5))),
    ],
)
def test_analysis_refuses_arrays_that_do_not_hold_the_declared_counts(
    tmp_path: Path, key: str, edit: Any
) -> None:
    base, post = _stage_runs(tmp_path, "A")
    broken = _without(post, tmp_path, "cut", _edit_arrays("sentiment", edit))
    config, run_dir = _analysis_dir(tmp_path, base, broken)
    with pytest.raises(ValueError, match=rf"{key}.*shape"):
        i2.run(config, run_dir)
    assert not (run_dir.path / "decision.json").exists()


def _drop_last_pair(block: str) -> Any:
    """Drops the last pair of a block from its uids and every score array."""
    linked = {
        "test": ("test.", "tail.", "test_pairs", "tail_members"),
        "selection": ("selection.", "selection_pairs"),
    }[block]

    def edit(arrays: dict[str, np.ndarray[Any, Any]]) -> None:
        for key in [k for k in arrays if k.startswith(linked)]:
            axis = 0 if key.endswith(("_pairs", "_members")) else 1
            arrays[key] = np.delete(arrays[key], -1, axis=axis)

    return edit


@pytest.mark.usefixtures("fake_sizes")
@pytest.mark.parametrize("block", ["selection", "test"])
def test_analysis_refuses_pairs_that_differ_from_the_declared_partition(
    tmp_path: Path, block: str
) -> None:
    # Pairs and scores are cut together, so every shape agrees with the
    # uids in the score file; only partitions.json still has every pair.
    base, post = _stage_runs(tmp_path, "A")
    edit = _edit_arrays("sentiment", _drop_last_pair(block))
    broken = _without(post, tmp_path, "cut", edit)
    arrays = RunDir.open(broken).read_arrays("scores_sentiment")
    assert (
        len(arrays[f"{block}_pairs"])
        == len(_fake_pairs("sentiment", block)) - 1
    )
    config, run_dir = _analysis_dir(tmp_path, base, broken)
    with pytest.raises(
        ValueError, match=rf"{block}_pairs .* partitions\.json declares"
    ):
        i2.run(config, run_dir)
    assert not (run_dir.path / "decision.json").exists()


def _tail_rows(run_dir: RunDir, model: str, task: str) -> list[dict[str, Any]]:
    return [
        r
        for r in _table(run_dir, "comparisons")
        if r["kind"] == "tail" and r["model"] == model and r["task"] == task
    ]


@pytest.mark.usefixtures("fake_sizes")
def test_an_empty_tail_test_is_reported_as_unavailable(tmp_path: Path) -> None:
    base, post = _stage_runs(tmp_path, "A")

    def no_tail(arrays: dict[str, np.ndarray[Any, Any]]) -> None:
        # The writer stores no tail arrays when no test text qualifies.
        arrays["tail_members"] = np.zeros_like(arrays["tail_members"])
        for key in [k for k in arrays if k.startswith("tail.")]:
            del arrays[key]

    empty = _without(post, tmp_path, "empty", _edit_arrays("utility", no_tail))
    config, run_dir = _analysis_dir(tmp_path, base, empty)
    i2.run(config, run_dir)
    rows = _tail_rows(run_dir, "qwen3-0.6b", "utility")
    assert {r["reader"] for r in rows} == set(i2.TAIL_READERS)
    assert len(rows) == 2 * len(i2.TAIL_READERS)
    for row in rows:
        assert (row["estimate"], row["low"], row["high"]) == (None,) * 3
        assert "unavailable" in row["note"]
    # The other cases keep their tail test.
    assert all(
        r["estimate"] is not None
        for r in _tail_rows(run_dir, "qwen3-0.6b-base", "utility")
    )


@pytest.mark.usefixtures("fake_sizes")
def test_nan_tail_scores_of_members_never_become_numbers(
    tmp_path: Path,
) -> None:
    base, post = _stage_runs(tmp_path, "A")

    def nan_members(arrays: dict[str, np.ndarray[Any, Any]]) -> None:
        tail = arrays["tail.6.R"].copy()
        tail[:, arrays["tail_members"]] = np.nan
        arrays["tail.6.R"] = tail

    broken = _without(
        base, tmp_path, "nan", _edit_arrays("sentiment", nan_members)
    )
    config, run_dir = _analysis_dir(tmp_path, broken, post)
    i2.run(config, run_dir)
    rows = _tail_rows(run_dir, "qwen3-0.6b-base", "sentiment")
    (r_max,) = [
        r for r in rows if r["reader"] == "R" and r["size_label"] == "N_max"
    ]
    assert (r_max["estimate"], r_max["low"], r_max["high"]) == (None,) * 3
    assert "unavailable" in r_max["note"]
    others = [r for r in rows if r is not r_max]
    assert others
    assert all(r["estimate"] is not None for r in others)


@pytest.mark.usefixtures("fake_sizes")
def test_the_512_pair_size_enters_no_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    verdicts: list[tuple[float, float]] = []
    stage_outcome = trs.stage_outcome

    def spy(
        precondition: bool,
        comparison_1: invariance_stats.PooledEffect,
        comparison_2: invariance_stats.PooledEffect,
    ) -> trs.Verdict:
        verdicts.append((comparison_1.estimate, comparison_2.estimate))
        return stage_outcome(precondition, comparison_1, comparison_2)

    monkeypatch.setattr(trs, "stage_outcome", spy)
    base, post = _stage_runs(tmp_path, "A")
    config, run_dir = _analysis_dir(tmp_path, base, post)
    i2.run(config, run_dir)
    rows = _table(run_dir, "decision")
    # The rules of section 6.4 are applied once, to the N_max decision.
    assert verdicts == [
        tuple(
            r["estimate"]
            for r in rows
            if r["size"] == "N_max" and r["rule"] != "precondition"
        )
    ]
    small = [r for r in rows if r["size"] == "512"]
    assert [r["rule"] for r in small] == [
        "precondition",
        "comparison_1",
        "comparison_2",
    ]
    for row in small:
        # Its estimates and intervals, and no decision flag (section 6.1).
        assert (row["tested"], row["passed"], row["outcome"]) == (None,) * 3
        assert row["confirmatory"] is False
        assert row["low"] is not None
    for row in small[1:]:
        assert None not in (row["estimate"], row["high"])
    # The per-case statistics stay at 512 (sections 6.3 and 6.5).
    cases = [r for r in _table(run_dir, "cases") if r["size_label"] == "512"]
    assert len(cases) == 6
    for case in cases:
        for key in (
            "holm_reject_1",
            "holm_reject_2",
            "no_loss",
            "reaches_margin",
        ):
            assert isinstance(case[key], bool)
    confirmatory = [r for r in rows if r["size"] == "N_max"]
    assert confirmatory[0]["tested"] is True
    assert all(r["outcome"] is not None for r in confirmatory)
    summary = run_dir.read_json("summary")
    assert isinstance(summary, dict)
    assert set(summary["outcome_by_size"]) == {"N_max"}


@pytest.mark.usefixtures("fake_sizes")
def test_ref_against_ref_clean_is_reported_on_every_condition(
    tmp_path: Path,
) -> None:
    base, post = _stage_runs(tmp_path, "A")
    config, run_dir = _analysis_dir(tmp_path, base, post)
    i2.run(config, run_dir)
    rows = [
        r
        for r in _table(run_dir, "comparisons")
        if r["kind"] == "ref_minus_ref_clean"
    ]
    for model in i2.STAGE_CHECKPOINTS["A"]:
        for task in i2.TASKS:
            for size in (4, 6):
                got = {
                    r["condition"]: r
                    for r in rows
                    if (r["model"], r["task"], r["size"]) == (model, task, size)
                }
                assert list(got) == i2._conditions(task)["test"]
    # The verbatim decoy of M2: A(Ref) - A(Ref-clean) on its column.
    arrays = RunDir.open(base).read_arrays("scores_sentiment")
    names = i2._conditions("sentiment")["test"]
    ones = np.ones((1, N_TEST), dtype=np.int64)
    for condition in (c.name for c in i2.verbatim_conditions("sentiment")):
        column = names.index(condition)
        want = (
            invariance_stats.resampled_auroc(
                arrays["test.6.Ref"][..., column], ones
            )[0]
            - invariance_stats.resampled_auroc(
                arrays["test.6.Ref-clean"][..., column], ones
            )[0]
        )
        (row,) = [
            r
            for r in rows
            if (r["model"], r["task"], r["size"], r["condition"])
            == ("qwen3-0.6b-base", "sentiment", 6, condition)
        ]
        assert row["estimate"] == pytest.approx(want)
        assert row["low"] <= row["high"]


@pytest.fixture
def code_history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """A repository with a fit commit and later commits, as the source.

    Returns:
        Commit by name: `fit`, `results` (only `results/` changed), and one
        commit per code path (`src`, `pyproject.toml`, `uv.lock`), each on
        top of `results`.
    """
    for variable in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(variable, raising=False)
    repo = tmp_path / "code"
    (repo / "src" / "tomography").mkdir(parents=True)
    files = {
        "src": repo / "src" / "tomography" / "module.py",
        "pyproject.toml": repo / "pyproject.toml",
        "uv.lock": repo / "uv.lock",
    }
    for path in files.values():
        path.write_text("x = 1\n", encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "code")
    commits = {"fit": _git(repo, "rev-parse", "HEAD")}
    (repo / "results").mkdir()
    (repo / "results" / "fit.json").write_text("{}\n", encoding="utf-8")
    _git(repo, "add", "results")
    _git(repo, "commit", "-q", "-m", "results")
    commits["results"] = _git(repo, "rev-parse", "HEAD")
    for name, path in files.items():
        _git(repo, "checkout", "-q", commits["results"])
        path.write_text("x = 2\n", encoding="utf-8")
        _git(repo, "commit", "-q", "-am", name)
        commits[name] = _git(repo, "rev-parse", "HEAD")
    monkeypatch.setattr(i2, "SOURCE_DIR", repo / "src" / "tomography")
    return commits


@pytest.mark.usefixtures("fake_sizes")
def test_analysis_refuses_fits_made_with_other_code(
    tmp_path: Path, code_history: dict[str, str]
) -> None:
    fit = code_history["fit"]
    runs = [
        _fake_fit_run(tmp_path / "fits", model, sha=fit)
        for model in i2.STAGE_CHECKPOINTS["A"]
    ]
    # The fit commit itself, and a later commit that only adds results.
    for name in ("fit", "results"):
        config, run_dir = _analysis_dir(
            tmp_path / name, *runs, sha=code_history[name]
        )
        i2.run(config, run_dir)
        assert (run_dir.path / "decision.json").exists()
    for name in ("src", "pyproject.toml", "uv.lock"):
        config, run_dir = _analysis_dir(
            tmp_path / name, *runs, sha=code_history[name]
        )
        with pytest.raises(ValueError, match="code changed") as error:
            i2.run(config, run_dir)
        assert fit in str(error.value)
        assert not (run_dir.path / "decision.json").exists()
    # A fit commit the local repository does not hold.
    unknown = [
        _fake_fit_run(tmp_path / "unknown", model, sha="c" * 40)
        for model in i2.STAGE_CHECKPOINTS["A"]
    ]
    config, run_dir = _analysis_dir(
        tmp_path / "unknown-fit", *unknown, sha=code_history["results"]
    )
    with pytest.raises(ValueError, match="not in the local repository"):
        i2.run(config, run_dir)
    assert not (run_dir.path / "decision.json").exists()
