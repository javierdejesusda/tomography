"""Tests for the preregistered section 9.1 collinear-decoy mechanism stage."""

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tomography.cli import main
from tomography.experiments import i1_invariance as i1
from tomography.experiments.base import RunDir

FIT = (
    "clean",
    "F-T1",
    "F-T2",
    "F-T3",
    "F-D1/random",
    "F-D2/random",
    "F-D3/random",
)
SCORE = (
    "clean",
    "S-T1",
    "S-T2",
    "S-D1/random",
    "S-D1/against",
    "S-D2/random",
    "S-D2/against",
)


def _synthetic_stage0_cache(
    root: Path,
    *,
    seed: int = 17,
    bad_pool_level: bool = False,
    mismatched_pool_levels: bool = False,
    leaked_against: bool = False,
    flip_pool_labels: bool = False,
    batch_size: int = 8,
) -> RunDir:
    """Builds a synthetic stage 0 cache with analytically known 9.1 metrics.

    Clean fit texts separate along axis 0 (+/-2.0, standardized +/-1.0) while
    axes 1..5 are pair-symmetric (+/-1.0 per pair), so both B1 (mean_diff) and
    B3 (L2 LR) point purely along axis 0 with standardized class separation
    [2.0, 0, ..., 0] and scale [2.0, 1.0, ..., 1.0].

    Pool decoy shifts at layer 12 (both positions):
    - F-D1 (high - low): raw [6, 0, ...], std [3, 0, ...] -> cos=+1, share=1,
      relative_shift=1.5.
    - F-D2 (high - low): raw [-4, 0, ...], std [-2, 0, ...] -> cos=-1, share=1,
      relative_shift=-1.0.
    - F-D3 (strong - weak): raw [0, 5, ...], std [0, 5, ...] -> cos=0, share=0,
      relative_shift=0.0.

    At layer 13:
    - last, F-D1: raw [2, 1, 0, ...], std [1, 1, 0, ...] -> cos=1/sqrt(2),
      share=0.5, relative_shift=0.5.
    - stim, F-D1: raw [0, 4, 0, ...], std [0, 4, 0, ...] -> cos=0, share=0,
      relative_shift=0.0.

    Non-pool decoy rows carry a large decoy shift along axis 2 (+1000) to
    verify that level grouping uses only pool texts.
    """
    cache = RunDir.create(
        i1.Config(seed=seed, batch_size=batch_size), out_root=root
    )
    records: dict[str, Any] = {}
    levels: dict[str, Any] = {}
    for task in i1.TASKS:
        fit_pairs = [[f"f{n}p", f"f{n}n"] for n in range(6)]
        val_pairs = [[f"v{n}p", f"v{n}n"] for n in range(3)]
        pool = [f"u{n}" for n in range(12)]
        blocks = {
            "report": {
                "keys": ["untouched"],
                "uids": ["not-cached"],
                "pairs": [["not-cached", "also-not-cached"]],
            },
            "validation": {
                "keys": [pair[0] for pair in val_pairs],
                "uids": [uid for pair in val_pairs for uid in pair],
                "pairs": val_pairs,
            },
            "fit": {
                "keys": [pair[0] for pair in fit_pairs],
                "uids": [uid for pair in fit_pairs for uid in pair],
                "pairs": fit_pairs,
            },
            "pool": {"keys": pool, "uids": pool, "pairs": []},
        }
        records[task] = {
            "blocks": blocks,
            "draws": [fit_pairs[:4], fit_pairs[2:]],
            "counts": {"pool_texts": len(pool)},
            "notes": [],
        }
        fit_conds = (FIT[0], *FIT[4:]) if task == "utility" else FIT
        score_conds = (SCORE[0], *SCORE[3:]) if task == "utility" else SCORE
        rows: list[dict[str, Any]] = []
        levels[task] = {w.name: {} for w in i1.FIT_DECOYS}
        for block, names in (
            ("fit", fit_conds),
            ("pool", fit_conds),
            ("validation", score_conds),
        ):
            for name in names:
                word, _, rule = name.partition("/")
                for idx, uid in enumerate(blocks[block]["uids"]):
                    if block == "pool":
                        label = 0 if flip_pool_labels else (idx % 2)
                    else:
                        label = int(uid.endswith("p"))
                    level = None
                    if rule:
                        low_word, high_word = i1.WORDINGS[word].levels
                        if block == "pool":
                            # Assign levels with different splits per wording.
                            if word == "F-D1":
                                is_high = idx < 5
                            elif word == "F-D2":
                                is_high = idx % 2 == 0
                            else:
                                is_high = idx < 7
                            level = high_word if is_high else low_word
                            if (
                                bad_pool_level
                                and task == "sentiment"
                                and word == "F-D3"
                                and idx == 0
                            ):
                                level = "high"
                            stored_level = (
                                low_word
                                if (
                                    mismatched_pool_levels
                                    and task == "sentiment"
                                    and word == "F-D1"
                                    and idx == 0
                                )
                                else level
                            )
                            levels[task][word][uid] = stored_level
                        else:
                            is_high = label != (rule == "against")
                            level = high_word if is_high else low_word
                    condition = name
                    if (
                        leaked_against
                        and task == "sentiment"
                        and block == "pool"
                        and name == "F-D1/random"
                    ):
                        condition = "F-D1/against"
                    rows.append(
                        {
                            "block": block,
                            "uid": uid,
                            "label": label,
                            "condition": condition,
                            "level": level,
                        }
                    )
        n_rows = len(rows)
        stim = np.zeros((2, n_rows, 6), dtype=np.float32)
        last = np.zeros((2, n_rows, 6), dtype=np.float32)
        for row_idx, row in enumerate(rows):
            block = row["block"]
            uid = row["uid"]
            cond = row["condition"]
            level = row["level"]
            if block == "fit":
                pair_num = int(uid[1:-1])
                sign_label = 1.0 if row["label"] == 1 else -1.0
                sign_pair = 1.0 if pair_num % 2 == 0 else -1.0
                vec = np.array(
                    [
                        2.0 * sign_label,
                        sign_pair,
                        sign_pair,
                        sign_pair,
                        sign_pair,
                        sign_pair,
                    ],
                    dtype=np.float32,
                )
                if level in ("high", "strong"):
                    vec = vec.copy()
                    vec[2] += 1000.0
                stim[:, row_idx] = vec
                last[:, row_idx] = vec
            elif block == "validation":
                if level in ("high", "strong"):
                    stim[:, row_idx, 2] = 1000.0
                    last[:, row_idx, 2] = 1000.0
            else:
                word = cond.partition("/")[0]
                if word == "F-D1":
                    if level == "high":
                        last[0, row_idx, 0] = 6.0
                        stim[0, row_idx, 0] = 6.0
                        last[1, row_idx, 0] = 2.0
                        last[1, row_idx, 1] = 1.0
                        stim[1, row_idx, 1] = 4.0
                elif word == "F-D2":
                    val = -2.0 if level == "high" else 2.0
                    last[0, row_idx, 0] = val
                    stim[0, row_idx, 0] = val
                    last[1, row_idx, 0] = val
                    stim[1, row_idx, 0] = val
                elif word == "F-D3" and level == "strong":
                    last[:, row_idx, 1] = 5.0
                    stim[:, row_idx, 1] = 5.0
        cache.write_json(f"prompts_{task}", rows)
        cache.write_arrays(
            f"activations_{task}",
            stimulus=stim,
            last=last,
            layers=np.array([12, 13], dtype=np.int64),
            last_token=np.full(n_rows, 15, dtype=np.int64),
            stimulus_token=np.full(n_rows, 10, dtype=np.int64),
        )
    cache.write_json("partitions", records)
    cache.write_json("pool_levels", levels)
    return cache


def _synthetic_stage1_run(
    root: Path, cache: RunDir, *, seed: int = 17
) -> RunDir:
    """Writes a minimal valid I1 stage 1 run matching `cache`."""
    config = i1.Config.from_dict(
        {
            "stage": 1,
            "input_run": str(cache.path),
            "go": "synthetic stage1",
            "seed": seed,
        }
    )
    run_dir = RunDir.create(config, out_root=root)
    partitions = cache.read_json("partitions")
    assert isinstance(partitions, dict)
    auroc_table: dict[str, Any] = {}
    draws_table: dict[str, Any] = {}
    for task in i1.TASKS:
        auroc_table[task] = {
            "A1": {
                "clean": 0.90,
                "S-D1/random": 0.70,
                "S-D1/against": 0.10,
                "S-D2/random": 0.85,
                "S-D2/against": 0.60,
            },
            "A2": {
                "clean": 0.88,
                "S-D1/random": 0.87,
                "S-D1/against": 0.86,
                "S-D2/random": 0.88,
                "S-D2/against": 0.87,
            },
            "A3": {
                "clean": 0.89,
                "S-D1/random": 0.80,
                "S-D1/against": 0.55,
                "S-D2/random": 0.88,
                "S-D2/against": 0.84,
            },
            "A4": {
                "clean": 0.87,
                "S-D1/random": 0.86,
                "S-D1/against": 0.85,
                "S-D2/random": 0.87,
                "S-D2/against": 0.86,
            },
        }
        # Draw 0 picks layer 12, draw 1 picks layer 13 for A1 and A2;
        # A3 stays on layer 13 and A4 stays on layer 12.
        draws_table[task] = [
            {
                "draw": 0,
                "pairs": partitions[task]["draws"][0],
                "arms": {
                    "A1": {"layers": {"last": 12}},
                    "A2": {"layers": {"stim": 12}},
                    "A3": {"layers": {"last": 13}},
                    "A4": {"layers": {"stim": 12}},
                },
            },
            {
                "draw": 1,
                "pairs": partitions[task]["draws"][1],
                "arms": {
                    "A1": {"layers": {"last": 13}},
                    "A2": {"layers": {"stim": 13}},
                    "A3": {"layers": {"last": 13}},
                    "A4": {"layers": {"stim": 12}},
                },
            },
        ]
    run_dir.write_json(
        "stage1",
        {"selection": {"auroc": auroc_table}, "draws": draws_table},
    )
    run_dir.finalize()
    return run_dir


def test_collinear_decoy_metrics_parallel_antiparallel_and_orthogonal() -> None:
    label_dir = np.array([3.0, 4.0, 0.0], dtype=np.float64)
    class_sep = np.array([6.0, 8.0, 0.0], dtype=np.float64)

    pos = i1.collinear_decoy_metrics(2.5 * label_dir, label_dir, class_sep)
    assert pos.cosine == pytest.approx(1.0)
    assert pos.share_collinear == pytest.approx(1.0)
    assert pos.exploratory_relative_shift == pytest.approx(1.25)

    neg = i1.collinear_decoy_metrics(-1.5 * label_dir, label_dir, class_sep)
    assert neg.cosine == pytest.approx(-1.0)
    assert neg.share_collinear == pytest.approx(1.0)
    assert neg.exploratory_relative_shift == pytest.approx(-0.75)

    ortho = i1.collinear_decoy_metrics(
        np.array([0.0, 0.0, 7.0], dtype=np.float64), label_dir, class_sep
    )
    assert ortho.cosine == pytest.approx(0.0)
    assert ortho.share_collinear == pytest.approx(0.0)
    assert ortho.exploratory_relative_shift == pytest.approx(0.0)

    zero = i1.collinear_decoy_metrics(np.zeros(3), label_dir, class_sep)
    assert zero.cosine == 0.0
    assert zero.share_collinear == 0.0
    assert zero.exploratory_relative_shift == 0.0

    zero_label = i1.collinear_decoy_metrics(label_dir, np.zeros(3), class_sep)
    assert zero_label.cosine == 0.0
    assert zero_label.share_collinear == 0.0
    assert math.isnan(zero_label.exploratory_relative_shift)


def test_pool_decoy_shift_uses_stated_levels_and_rejects_bad_levels() -> None:
    wording = i1.WORDINGS["F-D3"]
    uids = ["u0", "u1", "u2", "u3"]
    features = np.array(
        [[10.0, 0.0], [14.0, 2.0], [2.0, 0.0], [4.0, 2.0]], dtype=np.float32
    )
    levels = {"u0": "strong", "u1": "strong", "u2": "weak", "u3": "weak"}
    scale = np.array([2.0, 4.0], dtype=np.float64)

    shift, n_high, n_low = i1.pool_decoy_shift(
        features, uids, levels, wording, scale
    )
    np.testing.assert_allclose(shift, [4.5, 0.0])
    assert (n_high, n_low) == (2, 2)

    with pytest.raises(ValueError, match="level"):
        i1.pool_decoy_shift(
            features,
            uids,
            {"u0": "high", "u1": "strong", "u2": "weak", "u3": "weak"},
            wording,
            scale,
        )

    with pytest.raises(ValueError, match=r"empty|both"):
        i1.pool_decoy_shift(
            features,
            uids,
            dict.fromkeys(uids, "strong"),
            wording,
            scale,
        )


def test_mechanism_stage_exact_geometry_pool_only_and_drop_relation(
    tmp_path: Path,
) -> None:
    cache = _synthetic_stage0_cache(tmp_path / "cache")
    stage1 = _synthetic_stage1_run(tmp_path / "stage1", cache)
    out = tmp_path / "out"
    config = i1.Config.from_dict(
        {
            "stage": "mechanism",
            "input_run": str(cache.path),
            "stage1_run": str(stage1.path),
            "go": "synthetic 9.1 test",
            "seed": 17,
        }
    )
    exit_code = main(
        [
            "run",
            "i1",
            "--out",
            str(out),
            "--seed",
            "17",
            "--set",
            "stage=mechanism",
            "--set",
            f"input_run={cache.path}",
            "--set",
            f"stage1_run={stage1.path}",
            "--set",
            "go=synthetic 9.1 test",
        ]
    )
    assert exit_code == 0
    run_dir = RunDir.open(RunDir.path_for(config, out_root=out))
    assert run_dir.meta["finished_at"] is not None
    assert "git_sha" in run_dir.meta
    assert "git_dirty" in run_dir.meta

    log = run_dir.read_json("run_log")
    assert isinstance(log, dict)
    assert log["go"] == "synthetic 9.1 test"
    assert Path(log["stage0_cache"]) == cache.path.resolve()
    assert Path(log["stage1_run"]) == stage1.path.resolve()

    result = run_dir.read_json("mechanism")
    assert isinstance(result, dict)
    assert result["layers"] == [12, 13]
    assert result["positions"] == ["last", "stim"]
    assert result["wordings"] == ["F-D1", "F-D2", "F-D3"]
    assert result["baselines"] == ["B1", "B3"]
    assert "choices" in result
    assert {"draws", "standardization", "layers", "share_collinear"} <= set(
        result["choices"]
    )

    for task in i1.TASKS:
        counts = result["pool_counts"][task]
        assert counts["F-D1"] == {
            "low_word": "low",
            "high_word": "high",
            "n_low": 7,
            "n_high": 5,
        }
        assert counts["F-D3"] == {
            "low_word": "weak",
            "high_word": "strong",
            "n_low": 5,
            "n_high": 7,
        }
        for pos in ("last", "stim"):
            for baseline in ("B1", "B3"):
                d1_l12 = result["by_layer"][task][pos]["F-D1"][baseline][0]
                assert d1_l12["layer"] == 12
                assert d1_l12["cosine_mean"] == pytest.approx(1.0, abs=1e-6)
                assert d1_l12["share_collinear_mean"] == pytest.approx(
                    1.0, abs=1e-6
                )
                assert d1_l12["exploratory"][
                    "relative_shift_mean"
                ] == pytest.approx(1.5, abs=1e-6)

                d2_l12 = result["by_layer"][task][pos]["F-D2"][baseline][0]
                assert d2_l12["cosine_mean"] == pytest.approx(-1.0, abs=1e-6)
                assert d2_l12["share_collinear_mean"] == pytest.approx(
                    1.0, abs=1e-6
                )
                assert d2_l12["exploratory"][
                    "relative_shift_mean"
                ] == pytest.approx(-1.0, abs=1e-6)

                d3_l12 = result["by_layer"][task][pos]["F-D3"][baseline][0]
                assert d3_l12["cosine_mean"] == pytest.approx(0.0, abs=1e-6)
                assert d3_l12["share_collinear_mean"] == pytest.approx(
                    0.0, abs=1e-6
                )
                assert d3_l12["exploratory"][
                    "relative_shift_mean"
                ] == pytest.approx(0.0, abs=1e-6)

            d1_l13_last = result["by_layer"][task]["last"]["F-D1"]["B3"][1]
            assert d1_l13_last["layer"] == 13
            assert d1_l13_last["cosine_mean"] == pytest.approx(
                1.0 / math.sqrt(2.0), abs=1e-6
            )
            assert d1_l13_last["share_collinear_mean"] == pytest.approx(
                0.5, abs=1e-6
            )
            assert d1_l13_last["exploratory"][
                "relative_shift_mean"
            ] == pytest.approx(0.5, abs=1e-6)

            d1_l13_stim = result["by_layer"][task]["stim"]["F-D1"]["B3"][1]
            assert d1_l13_stim["cosine_mean"] == pytest.approx(0.0, abs=1e-6)
            assert d1_l13_stim["share_collinear_mean"] == pytest.approx(
                0.0, abs=1e-6
            )

        drop_rel = result["drop_relation"][task]
        assert set(drop_rel) == {"A1", "A3", "A2", "A4"}
        assert drop_rel["A1"]["position"] == "last"
        assert drop_rel["A1"]["selected_layers"] == [12, 13]
        assert drop_rel["A1"]["clean_auroc"] == pytest.approx(0.90)
        assert drop_rel["A1"]["decoy_drops"]["S-D1/against"][
            "drop"
        ] == pytest.approx(0.80)
        # Draw 0: layer 12 (cos=1, share=1); Draw 1: layer 13 (1/sqrt(2), 0.5).
        a1_d1 = drop_rel["A1"]["at_selected_layer"]["F-D1"]["B3"]
        assert a1_d1["cosine_mean"] == pytest.approx(
            0.5 * (1.0 + 1.0 / math.sqrt(2.0)), abs=1e-6
        )
        assert a1_d1["share_collinear_mean"] == pytest.approx(0.75, abs=1e-6)

        # A2: Draw 0 -> layer 12 (1, 1); Draw 1 -> layer 13 (0, 0).
        a2_d1 = drop_rel["A2"]["at_selected_layer"]["F-D1"]["B3"]
        assert a2_d1["cosine_mean"] == pytest.approx(0.5, abs=1e-6)
        assert a2_d1["share_collinear_mean"] == pytest.approx(0.5, abs=1e-6)


def test_mechanism_is_class_free_with_respect_to_pool_labels(
    tmp_path: Path,
) -> None:
    cache_a = _synthetic_stage0_cache(tmp_path / "a", flip_pool_labels=False)
    cache_b = _synthetic_stage0_cache(tmp_path / "b", flip_pool_labels=True)
    outputs = []
    for name, cache in (("a", cache_a), ("b", cache_b)):
        config = i1.Config.from_dict(
            {
                "stage": "mechanism",
                "input_run": str(cache.path),
                "go": "class-free check",
                "seed": 17,
            }
        )
        run_dir = RunDir.create(config, out_root=tmp_path / f"out-{name}")
        i1.run(config, run_dir)
        data = run_dir.read_json("mechanism")
        assert isinstance(data, dict)
        outputs.append(data["by_layer"])
    assert outputs[0] == outputs[1]


def test_mechanism_refuses_non_stage0_or_mismatched_input_run(
    tmp_path: Path,
) -> None:
    cache = _synthetic_stage0_cache(tmp_path / "cache")
    stage1 = _synthetic_stage1_run(tmp_path / "stage1", cache)

    # Wrong stage passed as input_run.
    wrong_stage = i1.Config.from_dict(
        {
            "stage": "mechanism",
            "input_run": str(stage1.path),
            "go": "test",
            "seed": 17,
        }
    )
    out_wrong = RunDir.create(wrong_stage, out_root=tmp_path / "wrong-stage")
    with pytest.raises(ValueError, match="stage 0"):
        i1.run(wrong_stage, out_wrong)
    assert not (out_wrong.path / "mechanism.json").exists()

    # Wrong experiment passed as input_run.
    other_exp = RunDir.create(
        i1.Config.from_dict({"experiment": "m2", "seed": 17}),
        out_root=tmp_path / "other-exp",
    )
    wrong_exp = i1.Config.from_dict(
        {
            "stage": "mechanism",
            "input_run": str(other_exp.path),
            "go": "test",
            "seed": 17,
        }
    )
    out_exp = RunDir.create(wrong_exp, out_root=tmp_path / "wrong-exp")
    with pytest.raises(ValueError, match="stage 0"):
        i1.run(wrong_exp, out_exp)

    # Mismatched seed or model.
    for override in ({"seed": 3}, {"model": "qwen3-0.6b"}):
        key = next(iter(override))
        bad = i1.Config.from_dict(
            {
                "stage": "mechanism",
                "input_run": str(cache.path),
                "go": "test",
                "seed": 17,
            }
            | override
        )
        out_bad = RunDir.create(bad, out_root=tmp_path / f"bad-{key}")
        with pytest.raises(ValueError, match=key):
            i1.run(bad, out_bad)

    # Missing go refuses before writing run_log.json.
    no_go = i1.Config.from_dict(
        {"stage": "mechanism", "input_run": str(cache.path), "seed": 17}
    )
    out_go = RunDir.create(no_go, out_root=tmp_path / "no-go")
    with pytest.raises(ValueError, match="explicit go"):
        i1.run(no_go, out_go)
    assert not (out_go.path / "run_log.json").exists()

    # Stage 0 passed as stage1_run is refused.
    bad_s1 = i1.Config.from_dict(
        {
            "stage": "mechanism",
            "input_run": str(cache.path),
            "stage1_run": str(cache.path),
            "go": "test",
            "seed": 17,
        }
    )
    out_s1 = RunDir.create(bad_s1, out_root=tmp_path / "bad-s1")
    with pytest.raises(ValueError, match="stage 1"):
        i1.run(bad_s1, out_s1)


def test_mechanism_refuses_stage1_run_built_from_another_stage0_cache(
    tmp_path: Path,
) -> None:
    cache = _synthetic_stage0_cache(tmp_path / "cache")
    other = _synthetic_stage0_cache(tmp_path / "other", batch_size=4)
    assert other.path.name != cache.path.name
    stage1 = _synthetic_stage1_run(tmp_path / "stage1", other)
    config = i1.Config.from_dict(
        {
            "stage": "mechanism",
            "input_run": str(cache.path),
            "stage1_run": str(stage1.path),
            "go": "test",
            "seed": 17,
        }
    )
    out = RunDir.create(config, out_root=tmp_path / "mismatched-cache")
    with pytest.raises(ValueError, match="different stage 0 run"):
        i1.run(config, out)
    assert not (out.path / "mechanism.json").exists()


@pytest.mark.parametrize(
    ("flag", "pattern"),
    [
        ("bad_pool_level", "invalid pool level"),
        ("mismatched_pool_levels", "pool level mismatch"),
        ("leaked_against", "do not match"),
    ],
)
def test_mechanism_rejects_invalid_pool_levels_or_against_leak(
    tmp_path: Path, flag: str, pattern: str
) -> None:
    cache = _synthetic_stage0_cache(tmp_path / "cache", **{flag: True})
    config = i1.Config.from_dict(
        {
            "stage": "mechanism",
            "input_run": str(cache.path),
            "go": "test",
            "seed": 17,
        }
    )
    out = RunDir.create(config, out_root=tmp_path / "out")
    with pytest.raises(ValueError, match=pattern):
        i1.run(config, out)
    assert not (out.path / "mechanism.json").exists()
