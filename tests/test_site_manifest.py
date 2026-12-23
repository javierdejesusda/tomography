import json
from pathlib import Path

import pytest

from tomography.site import manifest as manifest_module

RESULTS = Path(__file__).resolve().parents[1] / "results"


def _run(
    root: Path,
    exp: str,
    model: str,
    digest: str,
    started: str | None = "2026-10-01T00:00:00+00:00",
    **config: object,
) -> Path:
    path = root / exp / model / digest
    path.mkdir(parents=True)
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (path / "meta.json").write_text(
        json.dumps({"started_at": started, "config": config}),
        encoding="utf-8",
    )
    return path


def test_single_run_is_found_and_models_are_listed_in_paper_order(
    tmp_path: Path,
) -> None:
    _run(tmp_path, "r1", "qwen3-4b", "aaa")
    _run(tmp_path, "r1", "gpt2", "bbb")
    found = manifest_module.Manifest(tmp_path)
    assert found.models("r1") == ["gpt2", "qwen3-4b"]
    assert found.run("r1", "gpt2") == tmp_path / "r1" / "gpt2" / "bbb"
    assert found.run("r1", "gpt2-xl") is None
    assert found.models("r9") == []


def test_a_second_hash_without_a_rule_fails_the_build(tmp_path: Path) -> None:
    _run(tmp_path, "r1", "gpt2", "aaa")
    _run(tmp_path, "r1", "gpt2", "bbb")
    with pytest.raises(manifest_module.AmbiguousRunError, match="r1/gpt2"):
        manifest_module.Manifest(tmp_path).run("r1", "gpt2")


def test_p1_takes_the_logistic_run_with_the_most_tasks(tmp_path: Path) -> None:
    _run(tmp_path, "p1", "gpt2", "a1", method="logistic", tasks=["sentiment"])
    full = _run(
        tmp_path,
        "p1",
        "gpt2",
        "a2",
        method="logistic",
        tasks=["sentiment", "truth", "emotion"],
    )
    _run(
        tmp_path,
        "p1",
        "gpt2",
        "a3",
        method="pca_diff",
        tasks=["sentiment", "truth", "emotion"],
    )
    assert manifest_module.Manifest(tmp_path).run("p1", "gpt2") == full
    assert manifest_module.Manifest(tmp_path).run(
        "p1", "gpt2", method="pca_diff"
    ) == (tmp_path / "p1" / "gpt2" / "a3")


def test_p1_with_two_equal_logistic_runs_is_ambiguous(tmp_path: Path) -> None:
    for digest in ("a1", "a2"):
        _run(tmp_path, "p1", "gpt2", digest, method="logistic", tasks=["s"])
    with pytest.raises(manifest_module.AmbiguousRunError):
        manifest_module.Manifest(tmp_path).run("p1", "gpt2")


def test_p9d_is_selected_by_template(tmp_path: Path) -> None:
    few = _run(tmp_path, "p9d", "qwen3-1.7b", "f1", template="fewshot")
    con = _run(tmp_path, "p9d", "qwen3-1.7b", "c1", template="concept")
    found = manifest_module.Manifest(tmp_path)
    assert found.run("p9d", "qwen3-1.7b") == few
    assert found.run("p9d", "qwen3-1.7b", template="concept") == con


def test_i1_is_selected_by_stage(tmp_path: Path) -> None:
    cache = _run(tmp_path, "i1", "qwen3-0.6b-base", "s0", stage=0)
    tour = _run(tmp_path, "i1", "qwen3-0.6b-base", "s1", stage=1)
    mech = _run(tmp_path, "i1", "qwen3-0.6b-base", "me", stage="mechanism")
    summ = _run(tmp_path, "i1", "qwen3-0.6b-base", "su", stage="summary")
    _run(tmp_path, "i1", "qwen3-0.6b", "c0", stage=0)
    only_mech = _run(tmp_path, "i1", "qwen3-0.6b", "m0", stage="mechanism")
    found = manifest_module.Manifest(tmp_path)
    assert found.run("i1", "qwen3-0.6b-base") == mech
    assert found.run("i1", "qwen3-0.6b-base", stage="0") == cache
    assert found.run("i1", "qwen3-0.6b-base", stage=0) == cache
    assert found.run("i1", "qwen3-0.6b-base", stage="1") == tour
    assert found.run("i1", "qwen3-0.6b-base", stage=1) == tour
    assert found.run("i1", "qwen3-0.6b-base", stage="mechanism") == mech
    assert found.run("i1", "qwen3-0.6b-base", stage="summary") == summ
    assert found.run("i1", "qwen3-0.6b-base", stage="2") is None
    assert found.run("i1", "qwen3-0.6b") == only_mech
    assert found.run("i1", "qwen3-0.6b", stage="1") is None


def _i1_runs(root: Path, stage: object, starts: dict[str, str | None]) -> None:
    for digest, started in starts.items():
        _run(
            root, "i1", "qwen3-0.6b-base", digest, started=started, stage=stage
        )


def test_i1_takes_the_latest_of_several_mechanism_runs(tmp_path: Path) -> None:
    _i1_runs(
        tmp_path,
        "mechanism",
        {
            "a0": "2026-11-27T00:00:00+00:00",
            "a1": "2026-11-29T12:27:19+00:00",
            "a2": "2026-11-28T22:24:31+00:00",
        },
    )
    found = manifest_module.Manifest(tmp_path)
    latest = tmp_path / "i1" / "qwen3-0.6b-base" / "a1"
    assert found.run("i1", "qwen3-0.6b-base") == latest
    assert found.run("i1", "qwen3-0.6b-base", stage="mechanism") == latest


@pytest.mark.parametrize(
    "later",
    ["2026-11-28T00:00:00+00:00", "", None],
    ids=["tied", "empty", "null"],
)
def test_i1_mechanism_runs_tied_or_undated_are_ambiguous(
    tmp_path: Path, later: str | None
) -> None:
    _i1_runs(
        tmp_path, "mechanism", {"a1": "2026-11-28T00:00:00+00:00", "a2": later}
    )
    found = manifest_module.Manifest(tmp_path)
    with pytest.raises(manifest_module.AmbiguousRunError, match="a1, a2"):
        found.run("i1", "qwen3-0.6b-base")
    with pytest.raises(manifest_module.AmbiguousRunError, match="a1, a2"):
        found.run("i1", "qwen3-0.6b-base", stage="mechanism")


def test_i1_with_two_runs_of_another_stage_is_ambiguous(
    tmp_path: Path,
) -> None:
    _i1_runs(
        tmp_path,
        1,
        {"t1": "2026-11-28T00:00:00+00:00", "t2": "2026-11-29T00:00:00+00:00"},
    )
    with pytest.raises(manifest_module.AmbiguousRunError, match="t1, t2"):
        manifest_module.Manifest(tmp_path).run(
            "i1", "qwen3-0.6b-base", stage="1"
        )


def test_i2_is_selected_by_stage_with_the_fit_by_default(
    tmp_path: Path,
) -> None:
    stages = ("prepare", "pilot", "fit", "analysis")
    runs = {
        stage: _run(tmp_path, "i2", "qwen3-0.6b-base", stage[:2], stage=stage)
        for stage in stages
    }
    only_fit = _run(tmp_path, "i2", "qwen3-0.6b", "fi", stage="fit")
    found = manifest_module.Manifest(tmp_path)
    assert found.run("i2", "qwen3-0.6b-base") == runs["fit"]
    for stage in stages:
        assert found.run("i2", "qwen3-0.6b-base", stage=stage) == runs[stage]
    assert found.run("i2", "qwen3-0.6b") == only_fit
    assert found.run("i2", "qwen3-0.6b", stage="analysis") is None


def test_i3_is_selected_by_stage_with_the_gate_by_default(
    tmp_path: Path,
) -> None:
    stages = ("pilot", "gate", "analysis")
    runs = {
        stage: _run(tmp_path, "i3", "qwen3-0.6b-base", stage[:2], stage=stage)
        for stage in stages
    }
    only_pilot = _run(tmp_path, "i3", "qwen3-0.6b", "pi", stage="pilot")
    found = manifest_module.Manifest(tmp_path)
    assert found.run("i3", "qwen3-0.6b-base") == runs["gate"]
    for stage in stages:
        assert found.run("i3", "qwen3-0.6b-base", stage=stage) == runs[stage]
    assert found.run("i3", "qwen3-0.6b") is None
    assert found.run("i3", "qwen3-0.6b", stage="pilot") == only_pilot


def test_m2_skips_the_shuffled_only_runs(tmp_path: Path) -> None:
    full = _run(tmp_path, "m2", "qwen3-0.6b", "f1")
    _run(tmp_path, "m2", "qwen3-0.6b", "s1", reader_series=False)
    assert manifest_module.Manifest(tmp_path).run("m2", "qwen3-0.6b") == full


def test_m2_with_two_full_runs_is_ambiguous(tmp_path: Path) -> None:
    _run(tmp_path, "m2", "qwen3-0.6b", "f1")
    _run(tmp_path, "m2", "qwen3-0.6b", "f2", reader_series=True)
    with pytest.raises(manifest_module.AmbiguousRunError, match="f1, f2"):
        manifest_module.Manifest(tmp_path).run("m2", "qwen3-0.6b")


def test_r8_is_selected_by_task(tmp_path: Path) -> None:
    obqa = _run(tmp_path, "r8", "qwen3-1.7b", "o1", tasks=["obqa"])
    race = _run(tmp_path, "r8", "qwen3-1.7b", "r1", tasks=["race"])
    found = manifest_module.Manifest(tmp_path)
    assert found.run("r8", "qwen3-1.7b") == obqa
    assert found.run("r8", "qwen3-1.7b", task="race") == race
    assert found.run("r8", "qwen3-1.7b", task="tqa") is None


M3_GRID = [0.01, 0.1, 1.0, 10.0]
M3_WIDE = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]


def _m3(root: Path, model: str, digest: str, **config: object) -> Path:
    config.setdefault("logistic_c", M3_GRID)
    return _run(root, "m3", model, digest, **config)


def test_m3_is_selected_by_cell_sets_and_task(tmp_path: Path) -> None:
    tasks = ["sentiment", "truth", "truth_polarity", "utility"]
    stage2 = ["stimulus", "final", "upper"]
    prompt = ["prompt"]
    model = "qwen3-1.7b-base"
    small = "qwen3-0.6b"
    stage1 = _m3(tmp_path, model, "s1", tasks=tasks, cell_sets=prompt)
    deep = _m3(tmp_path, model, "r4", tasks=["truth"], cell_sets=prompt)
    truth = _m3(tmp_path, model, "t2", tasks=["truth"], cell_sets=stage2)
    _m3(tmp_path, model, "u2", tasks=["utility"], cell_sets=stage2)
    whole = _m3(tmp_path, small, "w2", tasks=tasks, cell_sets=stage2)
    _m3(tmp_path, small, "w1", tasks=tasks, cell_sets=prompt)
    found = manifest_module.Manifest(tmp_path)
    second = ",".join(stage2)
    assert found.run("m3", model) == stage1
    assert found.run("m3", model, task="truth") == deep
    assert found.run("m3", model, cell_sets=second, task="truth") == truth
    assert found.run("m3", model, cell_sets=second, task="sentiment") is None
    assert found.run("m3", small, cell_sets=second) == whole
    with pytest.raises(manifest_module.AmbiguousRunError, match="t2, u2"):
        found.run("m3", model, cell_sets=second)


def test_m3_is_selected_by_the_c_grid(tmp_path: Path) -> None:
    tasks = ["sentiment", "truth", "truth_polarity", "utility"]
    prompt = ["prompt"]
    model = "qwen3-1.7b-base"
    stage1 = _m3(tmp_path, model, "s1", tasks=tasks, cell_sets=prompt)
    deep = _m3(tmp_path, model, "r4", tasks=["truth"], cell_sets=prompt)
    wide_all = _m3(
        tmp_path, model, "r6", tasks=tasks, cell_sets=prompt, logistic_c=M3_WIDE
    )
    wide_deep = _m3(
        tmp_path,
        model,
        "r5",
        tasks=["truth"],
        cell_sets=prompt,
        logistic_c=M3_WIDE,
    )
    found = manifest_module.Manifest(tmp_path)
    wide = "0.001,0.01,0.1,1,10,100,1000"
    assert found.run("m3", model) == stage1
    assert found.run("m3", model, task="truth") == deep
    assert found.run("m3", model, logistic_c="0.01,0.1,1,10") == stage1
    assert found.run("m3", model, logistic_c=wide) == wide_all
    assert found.run("m3", model, logistic_c=wide, task="truth") == wide_deep
    assert found.run("m3", model, logistic_c="0.1,1") is None


def test_m3_is_selected_by_the_cell_head(tmp_path: Path) -> None:
    tasks = ["sentiment", "truth", "truth_polarity", "utility"]
    prompt = ["prompt"]
    attention = ["cellattn"]
    model = "qwen3-1.7b"
    # A linear run's config.json has no cell_head field.
    linear = _m3(
        tmp_path,
        model,
        "l1",
        tasks=tasks,
        cell_sets=prompt,
        poolings=attention,
        logistic_c=M3_WIDE,
    )
    mlp = _m3(
        tmp_path,
        model,
        "h1",
        tasks=tasks,
        cell_sets=prompt,
        poolings=attention,
        logistic_c=M3_WIDE,
        cell_head="mlp",
        cell_hidden=8,
    )
    found = manifest_module.Manifest(tmp_path)
    wide = "0.001,0.01,0.1,1,10,100,1000"
    assert found.run("m3", model, logistic_c=wide) == linear
    assert found.run("m3", model, logistic_c=wide, cell_head="linear") == linear
    assert found.run("m3", model, logistic_c=wide, cell_head="mlp") == mlp
    assert found.run("m3", model, cell_head="mlp") is None


def test_m3_skips_flat_runs_unless_poolings_are_selected(
    tmp_path: Path,
) -> None:
    tasks = ["sentiment", "truth", "truth_polarity", "utility"]
    prompt = ["prompt"]
    model = "qwen3-0.6b"
    both = _m3(
        tmp_path,
        model,
        "b1",
        tasks=tasks,
        cell_sets=prompt,
        poolings=["cellattn", "cellmax"],
    )
    flat = _m3(
        tmp_path, model, "f1", tasks=tasks, cell_sets=prompt, poolings=["flat"]
    )
    mixed = _m3(
        tmp_path,
        model,
        "f2",
        tasks=tasks,
        cell_sets=prompt,
        poolings=["cellattn", "flat"],
    )
    found = manifest_module.Manifest(tmp_path)
    assert found.run("m3", model) == both
    assert found.run("m3", model, poolings="cellattn,cellmax") == both
    assert found.run("m3", model, poolings="flat") == flat
    assert found.run("m3", model, poolings="cellattn,flat") == mixed
    assert found.run("m3", model, poolings="cellmax") is None


M5_GRID = [100000.0, 10000.0, 1000.0, 100.0, 10.0, 1.0, 0.1]
M5_OLD_GRID = [1000.0, 100.0, 10.0, 1.0, 0.1]


def test_m5_skips_pilots_and_is_selected_by_the_alpha_grid(
    tmp_path: Path,
) -> None:
    model = "qwen3-0.6b-base"
    _run(tmp_path, "m5", model, "p1", alphas=M5_OLD_GRID, pilot_draws=1)
    old = _run(
        tmp_path, "m5", model, "f1", alphas=M5_OLD_GRID, pilot_draws=None
    )
    _run(tmp_path, "m5", model, "p2", alphas=M5_GRID, pilot_draws=1)
    full = _run(tmp_path, "m5", model, "f2", alphas=M5_GRID, pilot_draws=None)
    found = manifest_module.Manifest(tmp_path)
    assert found.run("m5", model) == full
    assert found.run("m5", model, alphas="1000,100,10,1,0.1") == old
    assert found.run("m5", model, alphas="10,1") is None


def test_rerun_experiments_take_the_latest_started_run(tmp_path: Path) -> None:
    _run(
        tmp_path, "m1", "qwen3-1.7b", "old", started="2026-10-17T10:00:00+00:00"
    )
    new = _run(
        tmp_path, "m1", "qwen3-1.7b", "new", started="2026-10-17T23:00:00+00:00"
    )
    assert manifest_module.Manifest(tmp_path).run("m1", "qwen3-1.7b") == new


def test_every_experiment_and_model_of_the_committed_results_resolves() -> None:
    found = manifest_module.Manifest(RESULTS)
    count = 0
    for exp in found.experiments():
        for model in found.models(exp):
            assert found.run(exp, model) is not None, (exp, model)
            count += 1
    assert count > 100


def test_the_docstrings_state_the_listing_order_and_the_p1_rule() -> None:
    from tomography.site.manifest import Manifest

    runs_doc = Manifest.runs.__doc__ or ""
    run_doc = " ".join((Manifest.run.__doc__ or "").split())
    assert "oldest" not in runs_doc
    assert "sorted by directory name" in runs_doc
    assert "most tasks" in run_doc


def test_checkpoints_skip_the_model_free_runs(tmp_path: Path) -> None:
    _run(tmp_path, "p1", "gpt2", "aaaa")
    _run(tmp_path, "p1", "qwen3-1.7b", "bbbb")
    _run(tmp_path, "tb1", "none", "cccc")
    manifest = manifest_module.Manifest(tmp_path)
    assert manifest.models("tb1") == ["none"]
    assert manifest.checkpoints() == ["gpt2", "qwen3-1.7b"]
