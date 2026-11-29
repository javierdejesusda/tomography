"""Tests for the I1 decoy-mechanism summary stage (S10 and S14)."""

import json
from pathlib import Path
from typing import Any

import pytest
from scipy.stats import kendalltau
from scipy.stats import spearmanr

from tomography.cli import main
from tomography.experiments import i1_invariance as i1
from tomography.experiments.base import RunDir


def _make_mechanism_run(
    root: Path,
    model: str,
    *,
    seed: int = 17,
    r_by_task: dict[str, float],
    d_by_task: dict[str, float],
    stim_r: float = 0.05,
    stim_d: float = 0.02,
    include_tuned: bool = True,
    partitions_sha256: str | None = "abc123",
    git_sha: str | None = "a" * 40,
    git_dirty: bool | None = False,
    finished_at: str | None = "2026-11-29T00:00:00+00:00",
) -> RunDir:
    """Writes a synthetic finished mechanism run with exact R, D and flip."""
    config = i1.Config.from_dict(
        {
            "model": model,
            "seed": seed,
            "stage": "mechanism",
            "input_run": str(root / f"fake_stage0_{model}"),
            "go": "synthetic summary test",
        }
    )
    run_dir = RunDir.create(config, out_root=root / model)
    tuned: dict[str, Any] = {}
    for task in i1.TASKS:
        r_last = r_by_task[task]
        d_last = d_by_task[task]
        clean_auroc = 0.95
        against_last = clean_auroc - d_last
        against_stim = clean_auroc - stim_d
        tuned[task] = {
            "last": {
                "B3": {
                    "spec": "B3",
                    "draws": [],
                    "relative_shift_by_wording": {
                        "F-D1": r_last + 0.05,
                        "F-D2": r_last,
                        "F-D3": r_last - 0.05,
                    },
                    "relative_shift_nan_count": 0,
                    "R": r_last,
                    "auroc": {
                        "clean": clean_auroc,
                        "S-D1/against": against_last - 0.02,
                        "S-D2/against": against_last + 0.02,
                    },
                    "against_auroc_mean": against_last,
                    "D": d_last,
                    "flip": bool(against_last < 0.5),
                },
                "B1": {
                    "spec": "B1",
                    "draws": [],
                    "relative_shift_by_wording": {
                        "F-D1": r_last * 0.9,
                        "F-D2": r_last * 0.9,
                        "F-D3": r_last * 0.9,
                    },
                    "relative_shift_nan_count": 0,
                    "R": r_last * 0.9,
                    "auroc": {
                        "clean": clean_auroc,
                        "S-D1/against": against_last,
                        "S-D2/against": against_last,
                    },
                    "against_auroc_mean": against_last,
                    "D": d_last,
                    "flip": bool(against_last < 0.5),
                },
            },
            "stim": {
                "B3": {
                    "spec": "B4",
                    "draws": [],
                    "relative_shift_by_wording": {
                        "F-D1": stim_r,
                        "F-D2": stim_r,
                        "F-D3": stim_r,
                    },
                    "relative_shift_nan_count": 0,
                    "R": stim_r,
                    "auroc": {
                        "clean": clean_auroc,
                        "S-D1/against": against_stim,
                        "S-D2/against": against_stim,
                    },
                    "against_auroc_mean": against_stim,
                    "D": stim_d,
                    "flip": bool(against_stim < 0.5),
                },
                "B1": {
                    "spec": "B2",
                    "draws": [],
                    "relative_shift_by_wording": {
                        "F-D1": stim_r,
                        "F-D2": stim_r,
                        "F-D3": stim_r,
                    },
                    "relative_shift_nan_count": 0,
                    "R": stim_r,
                    "auroc": {
                        "clean": clean_auroc,
                        "S-D1/against": against_stim,
                        "S-D2/against": against_stim,
                    },
                    "against_auroc_mean": against_stim,
                    "D": stim_d,
                    "flip": bool(against_stim < 0.5),
                },
            },
        }
    payload: dict[str, Any] = {
        "model": model,
        "stage0_cache": str(root / f"fake_stage0_{model}"),
        "stage1_run": None,
        "layers": [12, 13],
        "positions": ["last", "stim"],
        "wordings": ["F-D1", "F-D2", "F-D3"],
        "baselines": ["B1", "B3"],
        "choices": {},
        "pool_counts": {},
        "by_layer": {},
        "drop_relation": None,
    }
    if include_tuned:
        payload["tuned"] = tuned
    run_dir.write_json("mechanism", payload)
    run_log_payload: dict[str, Any] = {
        "go": "synthetic summary test",
        "stage0_cache": str(root / f"fake_stage0_{model}"),
        "stage1_run": None,
        "completed_tasks": list(i1.TASKS),
    }
    if partitions_sha256 is not None:
        run_log_payload["partitions_sha256"] = partitions_sha256
    run_dir.write_json("run_log", run_log_payload)
    run_dir.finalize()
    meta_path = run_dir.path / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["git_sha"] = git_sha
    meta["git_dirty"] = git_dirty
    meta["finished_at"] = finished_at
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return RunDir.open(run_dir.path)


def _six_checkpoint_runs(
    root: Path,
    *,
    seed: int = 17,
    r_grid: dict[str, dict[str, float]] | None = None,
    d_grid: dict[str, dict[str, float]] | None = None,
) -> dict[str, RunDir]:
    """Creates six synthetic mechanism runs covering all STAGE0_MODELS."""
    if r_grid is None:
        # Strictly increasing R over the 20 confirmatory cells, plus an
        # inverted outlier on qwen3-0.6b-base to prove it is excluded from H1.
        r_grid = {
            "qwen3-0.6b-base": {
                "sentiment": 2.5,
                "truth": 2.0,
                "truth_negations": 1.8,
                "utility": 1.6,
            },
            "qwen3-0.6b": {
                "sentiment": 0.10,
                "truth": 0.15,
                "truth_negations": 0.20,
                "utility": 0.25,
            },
            "qwen3-1.7b-base": {
                "sentiment": 0.30,
                "truth": 0.40,
                "truth_negations": 0.50,
                "utility": 0.55,
            },
            "qwen3-1.7b": {
                "sentiment": 0.60,
                "truth": 0.70,
                "truth_negations": 0.80,
                "utility": 0.90,
            },
            "qwen3-4b-base": {
                "sentiment": 1.00,
                "truth": 1.10,
                "truth_negations": 1.20,
                "utility": 1.30,
            },
            "qwen3-4b": {
                "sentiment": 1.40,
                "truth": 1.50,
                "truth_negations": 1.60,
                "utility": 1.70,
            },
        }
    if d_grid is None:
        # Matches R monotonically on the 5 confirmatory checkpoints; flips
        # (against_auroc < 0.5, i.e., D > 0.45) happen on the top 8 cells
        # (R >= 1.00). qwen3-0.6b-base has inverted D = 0.0 to test exclusion.
        d_grid = {
            "qwen3-0.6b-base": {
                "sentiment": 0.00,
                "truth": 0.00,
                "truth_negations": 0.00,
                "utility": 0.00,
            },
            "qwen3-0.6b": {
                "sentiment": 0.02,
                "truth": 0.04,
                "truth_negations": 0.06,
                "utility": 0.08,
            },
            "qwen3-1.7b-base": {
                "sentiment": 0.10,
                "truth": 0.15,
                "truth_negations": 0.20,
                "utility": 0.25,
            },
            "qwen3-1.7b": {
                "sentiment": 0.30,
                "truth": 0.35,
                "truth_negations": 0.40,
                "utility": 0.42,
            },
            "qwen3-4b-base": {
                "sentiment": 0.48,
                "truth": 0.52,
                "truth_negations": 0.56,
                "utility": 0.60,
            },
            "qwen3-4b": {
                "sentiment": 0.65,
                "truth": 0.70,
                "truth_negations": 0.75,
                "utility": 0.80,
            },
        }
    return {
        model: _make_mechanism_run(
            root,
            model,
            seed=seed,
            r_by_task=r_grid[model],
            d_by_task=d_grid[model],
        )
        for model in i1.STAGE0_MODELS
    }


def test_summary_known_rho_thresholds_contrasts_and_cli(
    tmp_path: Path,
) -> None:
    runs = _six_checkpoint_runs(tmp_path / "runs", seed=0)
    paths = [str(runs[m].path) for m in i1.STAGE0_MODELS]
    out = tmp_path / "out"
    exit_code = main(
        [
            "run",
            "i1",
            "--out",
            str(out),
            "--seed",
            "0",
            "--set",
            "stage=summary",
            "--set",
            f"mechanism_runs={json.dumps(paths)}",
            "--set",
            "go=synthetic summary test",
        ]
    )
    assert exit_code == 0

    cfg = i1.Config.from_dict(
        {
            "stage": "summary",
            "mechanism_runs": paths,
            "seed": 0,
            "go": "synthetic summary test",
        }
    )
    summary_dir = RunDir.open(RunDir.path_for(cfg, out_root=out))
    assert summary_dir.meta["finished_at"] is not None
    summary = summary_dir.read_json("summary")
    assert isinstance(summary, dict)

    conf = summary["confirmatory"]
    assert conf["position"] == "last"
    assert conf["baseline"] == "B3"
    assert conf["n_cells"] == 20
    assert conf["spearman_rho"] == pytest.approx(1.0, abs=1e-12)
    assert conf["kendall_tau_b"] == pytest.approx(1.0, abs=1e-12)
    assert conf["permutation_p"] == pytest.approx(1.0 / 10_001.0, abs=1e-12)
    assert conf["supported"] is True
    assert summary["n_permutations"] == 10_000
    assert summary["permutation_seed"] == 17

    # Confirmatory cells exclude qwen3-0.6b-base; all-checkpoints includes it
    # and therefore has a strictly lower rho due to the inverted outlier.
    conf_models = {cell["model"] for cell in conf["cells"]}
    assert conf_models == set(i1.CONFIRMATORY_MODELS)
    assert "qwen3-0.6b-base" not in conf_models
    all_last = summary["descriptive"]["all_checkpoints_last_B3"]
    assert all_last["n_cells"] == 24
    assert all_last["spearman_rho"] < 0.8
    for desc_group in (
        all_last,
        summary["descriptive"]["stim_B4"],
        summary["descriptive"]["mean_diff"]["last_B1"],
        summary["descriptive"]["mean_diff"]["stim_B2"],
    ):
        assert "spearman_rho" in desc_group
        assert "kendall_tau_b" in desc_group
        assert "supported" not in desc_group
        assert "permutation_p" not in desc_group
        assert "kendall_p" not in desc_group

    within_task = summary["descriptive"]["within_task"]
    assert set(within_task) == set(i1.TASKS)
    for task in i1.TASKS:
        assert within_task[task]["n_cells"] == 5
        assert within_task[task]["spearman_rho"] == pytest.approx(
            1.0, abs=1e-12
        )
        assert within_task[task]["kendall_tau_b"] == pytest.approx(
            1.0, abs=1e-12
        )

    within_checkpoint = summary["descriptive"]["within_checkpoint"]
    assert set(within_checkpoint) == set(i1.CONFIRMATORY_MODELS)
    for model in i1.CONFIRMATORY_MODELS:
        assert within_checkpoint[model]["n_cells"] == 4
        assert within_checkpoint[model]["spearman_rho"] == pytest.approx(
            1.0, abs=1e-12
        )
        assert within_checkpoint[model]["kendall_tau_b"] == pytest.approx(
            1.0, abs=1e-12
        )

    # Threshold R > 0.5: 13 cells have R > 0.5 (R=0.50 does NOT exceed 0.5),
    # 8 cells actually flip (all 8 have R >= 1.00 > 0.5).
    t05 = conf["thresholds"]["0.5"]
    assert (t05["tp"], t05["fp"], t05["tn"], t05["fn"]) == (8, 5, 7, 0)
    assert t05["n"] == 20
    assert t05["accuracy"] == pytest.approx(15 / 20)
    assert t05["recall"] == pytest.approx(1.0)

    # Threshold R > 1.0: 7 cells have R > 1.0 (R=1.00 does NOT exceed 1.0),
    # all 7 flip, and the R=1.00 cell is FN -> TP=7, FP=0, TN=12, FN=1.
    t10 = conf["thresholds"]["1.0"]
    assert (t10["tp"], t10["fp"], t10["tn"], t10["fn"]) == (7, 0, 12, 1)
    assert t10["precision"] == pytest.approx(1.0)
    assert t10["recall"] == pytest.approx(7 / 8)

    # Base minus post-trained contrasts for all three sizes.
    contrasts = summary["descriptive"]["contrasts"]
    assert set(contrasts) == {"0.6b", "1.7b", "4b"}
    c_17 = contrasts["1.7b"]["last"]["B3"]["by_task"]["sentiment"]
    assert c_17["R_base"] == pytest.approx(0.30)
    assert c_17["R_post"] == pytest.approx(0.60)
    assert c_17["R_diff"] == pytest.approx(-0.30)
    assert c_17["D_base"] == pytest.approx(0.10)
    assert c_17["D_post"] == pytest.approx(0.30)
    assert c_17["D_diff"] == pytest.approx(-0.20)
    assert summary["descriptive"]["seen_0_6b_base"] is not None
    assert set(summary["descriptive"]["per_decoy"]) == {"F-D1", "F-D2", "F-D3"}
    assert summary["descriptive"]["stim_B4"]["n_cells"] == 20
    assert summary["descriptive"]["stim_B4"]["spearman_rho"] is None
    assert summary["descriptive"]["mean_diff"]["last_B1"]["n_cells"] == 20
    assert summary["descriptive"]["mean_diff"]["last_B1"][
        "spearman_rho"
    ] == pytest.approx(1.0, abs=1e-12)
    assert summary["descriptive"]["mean_diff"]["stim_B2"]["n_cells"] == 20
    assert (
        summary["descriptive"]["per_decoy"]["F-D1"]["S-D1/against"]["n_cells"]
        == 20
    )
    assert summary["descriptive"]["per_decoy"]["F-D1"]["S-D1/against"][
        "spearman_rho"
    ] == pytest.approx(1.0, abs=1e-12)
    seen_last = summary["descriptive"]["seen_0_6b_base"]["last"]["B3"]
    assert len(seen_last) == 4
    assert seen_last[0]["R"] == pytest.approx(2.5)
    assert seen_last[0]["D"] == pytest.approx(0.0)


def test_summary_matches_scipy_with_ties_and_negative_rho(
    tmp_path: Path,
) -> None:
    # Construct R and D with ties and negative correlation.
    r_values = [0.2, 0.2, 0.5, 0.8, 1.1] * 4
    d_values = [0.7, 0.6, 0.4, 0.4, 0.1] * 4
    r_grid: dict[str, dict[str, float]] = {
        "qwen3-0.6b-base": dict.fromkeys(i1.TASKS, 0.5)
    }
    d_grid: dict[str, dict[str, float]] = {
        "qwen3-0.6b-base": dict.fromkeys(i1.TASKS, 0.5)
    }
    idx = 0
    for model in i1.CONFIRMATORY_MODELS:
        r_grid[model] = {}
        d_grid[model] = {}
        for task in i1.TASKS:
            r_grid[model][task] = r_values[idx]
            d_grid[model][task] = d_values[idx]
            idx += 1

    runs = _six_checkpoint_runs(
        tmp_path / "runs", seed=5, r_grid=r_grid, d_grid=d_grid
    )
    paths = [runs[m].path for m in i1.STAGE0_MODELS]
    summary = i1.summarize_mechanism_runs(
        paths, permutation_seed=42, expected_seed=5
    )
    expected_rho = float(spearmanr(r_values, d_values).statistic)
    expected_tau = float(kendalltau(r_values, d_values, variant="b").statistic)
    conf = summary["confirmatory"]
    assert conf["spearman_rho"] == pytest.approx(expected_rho, abs=1e-12)
    assert conf["kendall_tau_b"] == pytest.approx(expected_tau, abs=1e-12)
    assert conf["spearman_rho"] < 0.0
    assert conf["supported"] is False
    assert conf["permutation_p"] > 0.5

    # Reproducibility for the same permutation seed.
    again = i1.summarize_mechanism_runs(
        paths, permutation_seed=42, expected_seed=5
    )
    assert again["confirmatory"]["permutation_p"] == conf["permutation_p"]

    # Within-task and within-checkpoint descriptive correlations match scipy.
    for task in i1.TASKS:
        t_r = [r_grid[m][task] for m in i1.CONFIRMATORY_MODELS]
        t_d = [d_grid[m][task] for m in i1.CONFIRMATORY_MODELS]
        wt = summary["descriptive"]["within_task"][task]
        assert wt["n_cells"] == 5
        assert wt["spearman_rho"] == pytest.approx(
            float(spearmanr(t_r, t_d).statistic), abs=1e-12
        )
        assert wt["kendall_tau_b"] == pytest.approx(
            float(kendalltau(t_r, t_d, variant="b").statistic), abs=1e-12
        )
    for model in i1.CONFIRMATORY_MODELS:
        m_r = [r_grid[model][t] for t in i1.TASKS]
        m_d = [d_grid[model][t] for t in i1.TASKS]
        wc = summary["descriptive"]["within_checkpoint"][model]
        assert wc["n_cells"] == 4
        assert wc["spearman_rho"] == pytest.approx(
            float(spearmanr(m_r, m_d).statistic), abs=1e-12
        )
        assert wc["kendall_tau_b"] == pytest.approx(
            float(kendalltau(m_r, m_d, variant="b").statistic), abs=1e-12
        )


def test_summary_refuses_bad_stage_seed_missing_tuned_and_mismatches(
    tmp_path: Path,
) -> None:
    runs = _six_checkpoint_runs(tmp_path / "runs", seed=17)
    base_paths = [runs[m].path for m in i1.STAGE0_MODELS]

    # Missing or blank go refused before writing run_log.json or summary.json.
    for bad_go in ("", "   "):
        no_go_cfg = i1.Config.from_dict(
            {
                "stage": "summary",
                "mechanism_runs": [str(p) for p in base_paths],
                "seed": 17,
                "go": bad_go,
            }
        )
        no_go_dir = RunDir.create(
            no_go_cfg, out_root=tmp_path / f"no-go-{len(bad_go)}"
        )
        with pytest.raises(ValueError, match="explicit go"):
            i1.run(no_go_cfg, no_go_dir)
        assert not (no_go_dir.path / "run_log.json").exists()
        assert not (no_go_dir.path / "summary.json").exists()

    # Empty mechanism_runs refused.
    empty_cfg = i1.Config.from_dict(
        {"stage": "summary", "seed": 17, "go": "synthetic summary test"}
    )
    with pytest.raises(ValueError, match="mechanism_runs"):
        i1.run(empty_cfg, RunDir.create(empty_cfg, out_root=tmp_path / "empty"))

    # Stage 0 run passed instead of mechanism run.
    stage0 = RunDir.create(
        i1.Config(model="qwen3-0.6b-base", seed=17),
        out_root=tmp_path / "s0",
    )
    stage0.finalize()
    with pytest.raises(ValueError, match="mechanism"):
        i1.summarize_mechanism_runs([stage0.path, *base_paths[1:]])

    # Run with differing seed.
    wrong_seed_run = _make_mechanism_run(
        tmp_path / "wrong_seed",
        "qwen3-4b",
        seed=99,
        r_by_task=dict.fromkeys(i1.TASKS, 0.5),
        d_by_task=dict.fromkeys(i1.TASKS, 0.5),
    )
    with pytest.raises(ValueError, match="seed"):
        i1.summarize_mechanism_runs([*base_paths[:-1], wrong_seed_run.path])

    # Config seed disagrees with shared run seed.
    mismatch_cfg = i1.Config.from_dict(
        {
            "stage": "summary",
            "mechanism_runs": [str(p) for p in base_paths],
            "seed": 99,
            "go": "synthetic summary test",
        }
    )
    with pytest.raises(ValueError, match="seed"):
        i1.run(
            mismatch_cfg,
            RunDir.create(mismatch_cfg, out_root=tmp_path / "bad-cfg-seed"),
        )

    # Run lacking the tuned outcome key.
    no_tuned = _make_mechanism_run(
        tmp_path / "no_tuned",
        "qwen3-4b",
        seed=17,
        r_by_task=dict.fromkeys(i1.TASKS, 0.5),
        d_by_task=dict.fromkeys(i1.TASKS, 0.5),
        include_tuned=False,
    )
    with pytest.raises(ValueError, match="tuned"):
        i1.summarize_mechanism_runs([*base_paths[:-1], no_tuned.path])

    # Duplicate model.
    with pytest.raises(ValueError, match="duplicate"):
        i1.summarize_mechanism_runs([*base_paths, base_paths[0]])

    # Missing confirmatory checkpoint.
    with pytest.raises(ValueError, match="confirmatory"):
        i1.summarize_mechanism_runs(base_paths[:-1])

    # Differing partitions_sha256.
    other_part = _make_mechanism_run(
        tmp_path / "other_part",
        "qwen3-4b",
        seed=17,
        r_by_task=dict.fromkeys(i1.TASKS, 0.5),
        d_by_task=dict.fromkeys(i1.TASKS, 0.5),
        partitions_sha256="different_hash",
    )
    with pytest.raises(ValueError, match="partitions"):
        i1.summarize_mechanism_runs([*base_paths[:-1], other_part.path])

    # Differing git_sha in meta.json.
    other_git = _make_mechanism_run(
        tmp_path / "other_git",
        "qwen3-4b",
        seed=17,
        r_by_task=dict.fromkeys(i1.TASKS, 0.5),
        d_by_task=dict.fromkeys(i1.TASKS, 0.5),
        git_sha="0" * 40,
    )
    with pytest.raises(ValueError, match="git_sha"):
        i1.summarize_mechanism_runs([*base_paths[:-1], other_git.path])

    # Empty or missing git_sha when check_git_sha=True.
    for idx, bad_sha in enumerate((None, "", "   ")):
        no_sha = _make_mechanism_run(
            tmp_path / f"no_sha_{idx}",
            "qwen3-4b",
            seed=17,
            r_by_task=dict.fromkeys(i1.TASKS, 0.5),
            d_by_task=dict.fromkeys(i1.TASKS, 0.5),
            git_sha=bad_sha,
        )
        with pytest.raises(ValueError, match="git_sha"):
            i1.summarize_mechanism_runs([*base_paths[:-1], no_sha.path])

    # Dirty or unknown git_dirty when check_git_sha=True.
    for idx, bad_dirty in enumerate((True, None)):
        dirty_run = _make_mechanism_run(
            tmp_path / f"dirty_{idx}",
            "qwen3-4b",
            seed=17,
            r_by_task=dict.fromkeys(i1.TASKS, 0.5),
            d_by_task=dict.fromkeys(i1.TASKS, 0.5),
            git_dirty=bad_dirty,
        )
        with pytest.raises(ValueError, match=r"git_dirty|dirty"):
            i1.summarize_mechanism_runs([*base_paths[:-1], dirty_run.path])

    # Incomplete run (finished_at is None).
    incomplete_run = _make_mechanism_run(
        tmp_path / "incomplete",
        "qwen3-4b",
        seed=17,
        r_by_task=dict.fromkeys(i1.TASKS, 0.5),
        d_by_task=dict.fromkeys(i1.TASKS, 0.5),
        finished_at=None,
    )
    with pytest.raises(ValueError, match=r"incomplete|finished_at"):
        i1.summarize_mechanism_runs([*base_paths[:-1], incomplete_run.path])

    # Missing partitions_sha256 (even if all runs lack it).
    no_part_runs = [
        _make_mechanism_run(
            tmp_path / "no_parts" / m,
            m,
            seed=17,
            r_by_task=dict.fromkeys(i1.TASKS, 0.5),
            d_by_task=dict.fromkeys(i1.TASKS, 0.5),
            partitions_sha256=None,
        ).path
        for m in i1.CONFIRMATORY_MODELS
    ]
    with pytest.raises(ValueError, match="partitions"):
        i1.summarize_mechanism_runs(no_part_runs)

    # Whitespace partitions_sha256 with corrupt stage0_cache/partitions.json.
    corrupt_cache = tmp_path / "corrupt_cache"
    corrupt_cache.mkdir()
    (corrupt_cache / "partitions.json").write_text("{}", encoding="utf-8")
    corrupt_runs = []
    for m in i1.CONFIRMATORY_MODELS:
        r = _make_mechanism_run(
            tmp_path / "corrupt_parts" / m,
            m,
            seed=17,
            r_by_task=dict.fromkeys(i1.TASKS, 0.5),
            d_by_task=dict.fromkeys(i1.TASKS, 0.5),
            partitions_sha256="   ",
        )
        mech_path = r.path / "mechanism.json"
        mech_obj = json.loads(mech_path.read_text(encoding="utf-8"))
        mech_obj["data"]["stage0_cache"] = str(corrupt_cache)
        mech_path.write_text(json.dumps(mech_obj), encoding="utf-8")
        corrupt_runs.append(r.path)
    with pytest.raises(ValueError, match="partitions"):
        i1.summarize_mechanism_runs(corrupt_runs)

    # Non-finite R rejected in confirmatory cell.
    nan_run = _make_mechanism_run(
        tmp_path / "nan_conf",
        "qwen3-4b",
        seed=17,
        r_by_task={**dict.fromkeys(i1.TASKS, 0.5), "utility": float("nan")},
        d_by_task=dict.fromkeys(i1.TASKS, 0.5),
    )
    with pytest.raises(ValueError, match="non-finite"):
        i1.summarize_mechanism_runs([*base_paths[:-1], nan_run.path])

    # Unknown model, model mismatch, n_permutations < 1, colliding output dir.
    unknown_dir = _make_mechanism_run(
        tmp_path / "unknown_model",
        "qwen3-4b",
        seed=17,
        r_by_task=dict.fromkeys(i1.TASKS, 0.5),
        d_by_task=dict.fromkeys(i1.TASKS, 0.5),
    )
    cfg_u = json.loads((unknown_dir.path / "config.json").read_text())
    cfg_u["model"] = "gpt2"
    (unknown_dir.path / "config.json").write_text(json.dumps(cfg_u))
    with pytest.raises(ValueError, match="unknown model"):
        i1.summarize_mechanism_runs([*base_paths[:-1], unknown_dir.path])

    mismatch_model = _make_mechanism_run(
        tmp_path / "mismatch_model",
        "qwen3-4b",
        seed=17,
        r_by_task=dict.fromkeys(i1.TASKS, 0.5),
        d_by_task=dict.fromkeys(i1.TASKS, 0.5),
    )
    m_obj = json.loads((mismatch_model.path / "mechanism.json").read_text())
    m_obj["data"]["model"] = "qwen3-0.6b"
    (mismatch_model.path / "mechanism.json").write_text(json.dumps(m_obj))
    with pytest.raises(ValueError, match="differs from config"):
        i1.summarize_mechanism_runs([*base_paths[:-1], mismatch_model.path])

    with pytest.raises(ValueError, match="n_permutations"):
        i1.summarize_mechanism_runs(base_paths, n_permutations=0)

    collide_cfg = i1.Config.from_dict(
        {
            "stage": "summary",
            "mechanism_runs": [str(p) for p in base_paths],
            "seed": 17,
            "go": "collide test",
        }
    )
    with pytest.raises(ValueError, match="must not write"):
        i1.run(collide_cfg, runs["qwen3-4b"])


def test_summary_constant_vectors_fallback_hash_nonfinite_desc_and_no_git_check(
    tmp_path: Path,
) -> None:
    import math

    # Constant R over confirmatory cells -> nan rho/p, supported is False.
    # Also exercise check_git_sha=False with differing/dirty git_sha,
    # non-finite R on descriptive qwen3-0.6b-base, and stage0_cache fallback.
    r_grid = {
        model: dict.fromkeys(i1.TASKS, 0.5) for model in i1.CONFIRMATORY_MODELS
    }
    r_grid["qwen3-0.6b-base"] = {
        "sentiment": float("nan"),
        "truth": 0.4,
        "truth_negations": 0.6,
        "utility": 0.8,
    }
    d_grid = {
        model: {
            "sentiment": 0.1,
            "truth": 0.2,
            "truth_negations": 0.3,
            "utility": 0.4,
        }
        for model in i1.STAGE0_MODELS
    }
    cache_dir = RunDir.create(i1.Config(seed=0), out_root=tmp_path / "cache_fb")
    cache_dir.write_json("partitions", {"sentiment": {"draws": []}})
    cache_dir.finalize()

    run_paths: list[Path] = []
    for idx, model in enumerate(i1.STAGE0_MODELS):
        use_fallback = idx == 0
        run = _make_mechanism_run(
            tmp_path / "runs" / model,
            model,
            seed=0,
            r_by_task=r_grid[model],
            d_by_task=d_grid[model],
            partitions_sha256=(
                None
                if use_fallback
                else i1._partitions_sha256({"sentiment": {"draws": []}})
            ),
            git_sha=f"{idx:040x}",
            git_dirty=(idx % 2 == 1),
        )
        if use_fallback:
            mech_path = run.path / "mechanism.json"
            mech_obj = json.loads(mech_path.read_text(encoding="utf-8"))
            mech_obj["data"]["stage0_cache"] = str(cache_dir.path)
            mech_path.write_text(json.dumps(mech_obj), encoding="utf-8")
        run_paths.append(run.path)

    summary = i1.summarize_mechanism_runs(
        run_paths, expected_seed=0, check_git_sha=False
    )
    conf = summary["confirmatory"]
    assert math.isnan(conf["spearman_rho"])
    assert math.isnan(conf["permutation_p"])
    assert conf["supported"] is False
    # Descriptive all_checkpoints skips the 1 NaN cell (23 of 24 finite)
    # and contrasts emit R_diff=None where base R is None.
    assert summary["descriptive"]["all_checkpoints_last_B3"]["n_cells"] == 23
    c06_sent = summary["descriptive"]["contrasts"]["0.6b"]["last"]["B3"][
        "by_task"
    ]["sentiment"]
    assert c06_sent["R_base"] is None
    assert c06_sent["R_diff"] is None


def test_summary_accepts_five_confirmatory_runs_without_0_6b_base(
    tmp_path: Path,
) -> None:
    runs = _six_checkpoint_runs(tmp_path / "runs", seed=17)
    five_paths = [runs[m].path for m in i1.CONFIRMATORY_MODELS]
    summary = i1.summarize_mechanism_runs(
        five_paths, permutation_seed=17, expected_seed=17
    )
    assert summary["models"] == list(i1.CONFIRMATORY_MODELS)
    assert summary["confirmatory"]["n_cells"] == 20
    assert summary["descriptive"]["seen_0_6b_base"] is None
    assert set(summary["descriptive"]["contrasts"]) == {"1.7b", "4b"}
