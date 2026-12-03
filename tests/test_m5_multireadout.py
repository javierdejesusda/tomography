"""CPU tests for M5 large-N incremental multi-readout experiment."""

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import hashlib
import itertools
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any
from typing import cast

import numpy as np
import pytest
import torch

from tomography import cli
from tomography.datasets.records import Example
from tomography.datasets.records import Split
from tomography.datasets.stimulus import StimulusSet
from tomography.experiments import m2_readers as m2
from tomography.experiments import m5_multireadout as experiment
from tomography.experiments.base import RunDir
from tomography.experiments.base import derive_seed
from tomography.experiments.variants import task_set
from tomography.experiments.variants import task_splits
from tomography.experiments.variants import template_variants
from tomography.model import LoadedModel
from tomography.reading import multireadout as mr
from tomography.reading import stats
from tomography.templates import ChatFormat


def _synthetic_sentiment(n_train: int = 80, n_val: int = 24) -> list[Example]:
    rows: list[Example] = []
    for i in range(n_train):
        label = i % 2
        text = (
            f"The movie is very good {i}"
            if label
            else f"She felt sad angry {i}"
        )
        rows.append(
            Example(uid=f"sst-tr-{i}", text=text, label=label, split="train")
        )
    for i in range(n_val):
        label = i % 2
        text = f"The movie is good {i}" if label else f"She felt sad {i}"
        rows.append(
            Example(uid=f"sst-va-{i}", text=text, label=label, split="val")
        )
    return rows


def _synthetic_utility(n_pairs: int = 40, n_eval: int = 12) -> list[Example]:
    rows: list[Example] = []
    # Overlapping scenarios across train pairs exercise cluster folds.
    split_counts: tuple[tuple[Split, int], ...] = (
        ("train", n_pairs),
        ("val", n_eval),
        ("test", n_eval),
    )
    for split, count in split_counts:
        for i in range(count):
            pair_id = f"ut-{split}-{i}"
            shared = f"She felt happy {i // 2}."
            other = f"She felt sad {i}."
            rows.append(
                Example(
                    uid=f"{pair_id}:a",
                    text=shared if i % 2 == 0 else other,
                    label=1,
                    split=split,
                    meta={"pair": pair_id},
                )
            )
            rows.append(
                Example(
                    uid=f"{pair_id}:b",
                    text=other if i % 2 == 0 else shared,
                    label=0,
                    split=split,
                    meta={"pair": pair_id},
                )
            )
    return rows


def _write_m2_baseline(
    root: Path,
    config: m2.Config,
    rows: list[list[Any]],
    *,
    legacy: bool = False,
) -> Path:
    payload = config.to_dict()
    if legacy:
        del payload["reader_series"]
    compact = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(compact.encode()).hexdigest()[:12]
    path = root / config.model / digest
    path.mkdir(parents=True)
    (path / "config.json").write_text(compact, encoding="utf-8")
    (path / "table.json").write_text(
        json.dumps({"columns": list(m2.COLUMNS), "rows": rows}),
        encoding="utf-8",
    )
    return path


def test_cli_discovers_m5_experiment() -> None:
    loaded = cli.load_experiment("m5")
    assert loaded.id == "m5"
    assert loaded.config_cls is experiment.Config
    assert loaded.run is experiment.run
    assert loaded.plot is experiment.plot


def test_effective_task_sizes_caps_cleanly() -> None:
    assert experiment.effective_task_sizes((64, 512, 2048), 1101) == (
        64,
        512,
        1024,
    )
    assert experiment.effective_task_sizes((64, 512, 2048), 10265) == (
        64,
        512,
        2048,
    )
    assert experiment.effective_task_sizes((64, 512, 2048), 200) == (64, 200)
    assert experiment.effective_task_sizes((64, 512), 64) == (64,)


def test_build_nested_draws_matches_m2_base_and_nests_strictly() -> None:
    examples = _synthetic_sentiment(n_train=100, n_val=20)
    task = m2._task("sentiment")
    splits = task_splits(task, {"sst2": examples}, seed=0)
    variants, _ = template_variants(task, ChatFormat("plain"), kinds=("paper",))
    paper = variants[0]

    nested = experiment.build_nested_draws(
        task,
        paper,
        splits.train,
        sizes=(8, 16, 32),
        draws_by_size=(3, 3, 2),
        seed=0,
    )
    assert list(nested) == [8, 16, 32]
    assert len(nested[8]) == 3
    assert len(nested[16]) == 3
    assert len(nested[32]) == 2

    for i in range(3):
        expected_base = task_set(
            task,
            paper,
            splits.train,
            n_pairs=8,
            seed=derive_seed(0, "train", i),
        )
        assert nested[8][i].uids == expected_base.uids
        assert nested[8][i].texts == expected_base.texts
        u8 = set(nested[8][i].uids)
        u16 = set(nested[16][i].uids)
        assert len(u8) == 16
        assert len(u16) == 32
        assert u8 < u16
        if i < 2:
            u32 = set(nested[32][i].uids)
            assert len(u32) == 64
            assert u16 < u32


def test_build_nested_draws_preserves_utility_pairs() -> None:
    examples = _synthetic_utility(n_pairs=36, n_eval=8)
    task = m2._task("utility")
    splits = task_splits(task, {"ethics_utility": examples}, seed=0)
    variants, _ = template_variants(task, ChatFormat("plain"), kinds=("paper",))
    nested = experiment.build_nested_draws(
        task,
        variants[0],
        splits.train,
        sizes=(8, 24),
        draws_by_size=(2, 2),
        seed=0,
    )
    for i in range(2):
        u8 = set(nested[8][i].uids)
        u24 = set(nested[24][i].uids)
        assert len(u8) == 16
        assert len(u24) == 48
        assert u8 < u24


def test_m2_gate_finds_config_and_checks_three_readouts(tmp_path: Path) -> None:
    cfg = experiment.Config(model="tiny")
    m2_cfg = cfg.m2_config()
    rows = [
        [
            "sentiment",
            "original",
            "logistic",
            readout,
            rule,
            "reader",
            [[1]],
            *([0.75] * 11),
            10,
        ]
        for readout in ("last", "max", "mean")
        for rule in ("best", "top_k")
    ]
    expected = _write_m2_baseline(tmp_path, m2_cfg, rows, legacy=True)
    _write_m2_baseline(
        tmp_path, dataclasses.replace(m2_cfg, reader_series=False), []
    )
    assert experiment.find_m2_run(cfg, tmp_path) == expected
    experiment.check_m2_equality(rows, rows)
    mutated: list[list[Any]] = [list(r) for r in rows]
    auroc_col = m2.COLUMNS.index("auroc")
    mutated[0][auroc_col] = float(mutated[0][auroc_col]) + 2e-6
    with pytest.raises(ValueError, match="auroc"):
        experiment.check_m2_equality(mutated, rows)


_GATE_KEY = ("sentiment", "original")
# Real report counts of the sentiment `original` condition at
# n_eval_pairs=256: the stored M2 row's pair accuracy times 2140 (10 seeds
# x 214 pairs), accuracy times 4280 and recall times 2140 are all integers.
_GATE_COUNTS = experiment.GateCounts(
    n_positive=214, n_negative=214, n_groups=214
)
_FLOAT_COLUMNS = m2.COLUMNS[7:-1]
# Fewest report items any seed calls positive; precision*C is integral.
_MIN_CALLED = 200


def _gate_rows(values: Sequence[float] | None = None) -> list[list[Any]]:
    floats = list(values) if values is not None else [0.75] * 11
    return [
        [
            *_GATE_KEY,
            "logistic",
            readout,
            rule,
            "reader",
            [[1]],
            *floats,
            10,
        ]
        for readout in ("last", "max", "mean")
        for rule in ("best", "top_k")
    ]


def _called(min_called: int | None) -> tuple[int, ...]:
    return () if min_called is None else (min_called,) * 10


def _counts(
    rows: Sequence[Sequence[Any]], min_called: int | None = _MIN_CALLED
) -> dict[tuple[str, str, str, str], experiment.GateCounts]:
    return {
        (row[0], row[1], row[3], row[4]): _GATE_COUNTS._replace(
            called=_called(min_called)
        )
        for row in rows
    }


def _shifted(
    rows: list[list[Any]], shifts: Mapping[str, float]
) -> list[list[Any]]:
    out = [list(r) for r in rows]
    for column, delta in shifts.items():
        index = m2.COLUMNS.index(column)
        for row in out:
            row[index] = float(row[index]) + delta
    return out


_ONE_FLIP = {
    "pair_accuracy": 1 / 214,
    "pair_lo": 1 / 214,
    "pair_hi": 1 / 214,
    "auroc": 1 / (214 * 214),
    "auroc_lo": 1 / (214 * 214),
    "auroc_hi": 1 / (214 * 214),
    "accuracy": 1 / 428,
    "recall": 1 / 214,
    "f1": 2 / 215,
    "tpr_at_fpr": 1 / 214,
}


@pytest.mark.parametrize("column", sorted(_ONE_FLIP))
def test_m2_gate_tolerates_one_near_tie_flip_per_seed(column: str) -> None:
    rows = _gate_rows()
    current = _shifted(rows, {column: _ONE_FLIP[column]})
    report = experiment.check_m2_equality(current, rows, counts=_counts(rows))
    assert report["passed"] is True
    summary = report["columns"][column]
    assert summary["max_delta"] == pytest.approx(_ONE_FLIP[column])
    assert summary["tolerance"] == pytest.approx(_ONE_FLIP[column])


@pytest.mark.parametrize("column", sorted(_ONE_FLIP))
def test_m2_gate_fails_on_two_flips_in_every_seed(column: str) -> None:
    rows = _gate_rows()
    current = _shifted(rows, {column: 2 * _ONE_FLIP[column]})
    with pytest.raises(ValueError, match=rf"{column}: .* \(tolerance "):
        experiment.check_m2_equality(current, rows, counts=_counts(rows))


def test_m2_gate_tolerates_one_precision_crossing_per_seed() -> None:
    rows = _gate_rows()
    current = _shifted(rows, {"precision": 1 / _MIN_CALLED})
    report = experiment.check_m2_equality(current, rows, counts=_counts(rows))
    assert report["passed"] is True
    precision = report["columns"]["precision"]
    assert precision["tolerance"] == pytest.approx(1 / _MIN_CALLED)
    assert report["rows"][0]["counts"]["called"] == (_MIN_CALLED,) * 10


def test_m2_gate_fails_on_two_precision_crossings_in_every_seed() -> None:
    rows = _gate_rows()
    current = _shifted(rows, {"precision": 2 / _MIN_CALLED})
    with pytest.raises(ValueError, match=r"precision: .* \(tolerance "):
        experiment.check_m2_equality(current, rows, counts=_counts(rows))


def test_m2_gate_summary_names_the_failing_row() -> None:
    rows = _gate_rows()
    counts = _counts(rows)
    tight = (rows[1][0], rows[1][1], rows[1][3], rows[1][4])
    counts[tight] = _GATE_COUNTS._replace(called=_called(400))
    current = [list(r) for r in rows]
    precision = m2.COLUMNS.index("precision")
    current[0][precision] += 0.004
    current[1][precision] += 0.003
    report = experiment.m2_gate_report(current, rows, counts=counts)
    summary = report["columns"]["precision"]
    assert summary["passed"] is False
    assert summary["key"] == ["sentiment", "original", "last", "best"]
    assert summary["failed_key"] == ["sentiment", "original", "last", "top_k"]
    assert report["columns"]["auroc"]["failed_key"] is None


@pytest.mark.parametrize(
    "counts",
    [
        experiment.GateCounts(0, 214, 214, (200,)),
        experiment.GateCounts(214, 0, 214, (200,)),
        experiment.GateCounts(214, 214, 0, (200,)),
    ],
)
def test_m2_gate_rejects_empty_report_counts(
    counts: experiment.GateCounts,
) -> None:
    with pytest.raises(ValueError, match="report counts"):
        experiment.gate_tolerances(counts)


def test_m2_gate_keeps_precision_strict_without_called_items() -> None:
    rows = _gate_rows()
    counts = _counts(rows, min_called=None)
    report = experiment.check_m2_equality(rows, rows, counts=counts)
    assert report["columns"]["precision"]["tolerance"] == 1e-6
    current = _shifted(rows, {"precision": 1e-3})
    with pytest.raises(ValueError, match="precision"):
        experiment.check_m2_equality(current, rows, counts=counts)


def test_m2_gate_fails_on_a_missing_row() -> None:
    rows = _gate_rows()
    with pytest.raises(ValueError, match=r"missing=.*'max', 'best'"):
        experiment.check_m2_equality(
            rows[:2] + rows[3:], rows, counts=_counts(rows)
        )


def test_m2_gate_fails_on_an_extra_row() -> None:
    rows = _gate_rows()
    with pytest.raises(ValueError, match=r"extra=.*'max', 'best'"):
        experiment.check_m2_equality(
            rows, rows[:2] + rows[3:], counts=_counts(rows)
        )


def test_m2_gate_fails_on_a_duplicate_row() -> None:
    rows = _gate_rows()
    with pytest.raises(ValueError, match="duplicate M2 gate row"):
        experiment.check_m2_equality(
            [*rows, rows[0]], rows, counts=_counts(rows)
        )


def test_m2_gate_keeps_n_seeds_exact_across_devices() -> None:
    rows = _gate_rows()
    current = [list(r) for r in rows]
    current[0][m2.COLUMNS.index("n_seeds")] = 9
    with pytest.raises(ValueError, match="n_seeds: 9 vs 10"):
        experiment.check_m2_equality(current, rows, counts=_counts(rows))


@pytest.mark.parametrize("missing", [float("nan"), None])
@pytest.mark.parametrize("side", ["current", "stored"])
def test_m2_gate_fails_on_a_one_sided_missing_value(
    missing: float | None, side: str
) -> None:
    rows = _gate_rows()
    holed = [list(r) for r in rows]
    holed[0][m2.COLUMNS.index("auroc")] = missing
    current, stored = (holed, rows) if side == "current" else (rows, holed)
    with pytest.raises(ValueError, match="auroc"):
        experiment.check_m2_equality(current, stored, counts=_counts(rows))
    report = experiment.m2_gate_report(holed, holed, counts=_counts(rows))
    assert report["passed"] is True


@pytest.mark.parametrize(
    ("device", "reference", "expected"),
    [
        ("cuda:0 (NVIDIA L4)", "cuda:0 (RTX 4070)", True),
        ("cuda:0 (RTX 4070)", "cuda:0 (RTX 4070)", False),
        (None, "cuda:0 (RTX 4070)", False),
        ("cuda:0 (NVIDIA L4)", None, False),
        ("", "cuda:0 (RTX 4070)", False),
        (None, None, False),
    ],
)
def test_m2_gate_is_cross_device_only_with_two_known_devices(
    device: str | None, reference: str | None, expected: bool
) -> None:
    assert experiment._cross_device(device, reference) is expected


def test_m2_gate_fails_on_a_systematic_shift() -> None:
    rows = _gate_rows()
    current = _shifted(rows, {column: 0.02 for column in _FLOAT_COLUMNS})
    with pytest.raises(ValueError, match="pair_accuracy"):
        experiment.check_m2_equality(current, rows, counts=_counts(rows))


def test_m2_gate_keeps_layers_exact_across_devices() -> None:
    rows = _gate_rows()
    current = [list(r) for r in rows]
    current[0][m2.COLUMNS.index("layers")] = [[2]]
    with pytest.raises(ValueError, match="layers"):
        experiment.check_m2_equality(current, rows, counts=_counts(rows))


def test_m2_gate_records_zero_delta_on_exact_rows() -> None:
    rows = _gate_rows()
    report = experiment.check_m2_equality(rows, rows, counts=_counts(rows))
    assert report["passed"] is True
    assert report["failure"] is None
    assert set(report["columns"]) == set(m2.COLUMNS[6:])
    for column, summary in report["columns"].items():
        assert summary["max_delta"] == 0.0, column
        assert summary["passed"] is True
    assert len(report["rows"]) == len(rows)


def test_m2_gate_without_counts_stays_strict_on_the_same_device() -> None:
    rows = _gate_rows()
    report = experiment.check_m2_equality(rows, rows)
    assert report["passed"] is True
    for column in _FLOAT_COLUMNS:
        assert report["columns"][column]["tolerance"] == 1e-6, column
    for column in ("auroc", "precision"):
        current = _shifted(rows, {column: 1 / _MIN_CALLED})
        with pytest.raises(ValueError, match=column):
            experiment.check_m2_equality(current, rows)


def test_m2_gate_passes_the_colab_l4_values() -> None:
    stored_values = [
        0.9528037383177569,
        0.9476635514018692,
        0.9574766355140187,
        0.9436173464931435,
        0.9402702201065595,
        0.9467573587212856,
        0.8677570093457945,
        0.8804915016500761,
        0.8518691588785046,
        0.8655676688548104,
        0.6018691588785047,
    ]
    stored = _gate_rows(stored_values)
    current = [list(r) for r in stored]
    auroc_col = m2.COLUMNS.index("auroc")
    current[1][auroc_col] = 0.9436195300899642
    with pytest.raises(ValueError, match="auroc"):
        experiment.check_m2_equality(current, stored)
    report = experiment.check_m2_equality(
        current, stored, counts=_counts(stored)
    )
    assert report["passed"] is True
    auroc = report["columns"]["auroc"]
    assert auroc["max_delta"] == pytest.approx(1 / (10 * 214 * 214))
    assert auroc["key"] == ["sentiment", "original", "last", "top_k"]


def _no_repeats(
    n: int = 214, min_called: int | None = _MIN_CALLED
) -> experiment.GateCounts:
    return experiment.GateCounts(n, n, n, _called(min_called))


def _precision_bound(called: int, crossing: int) -> float:
    if called < crossing:
        return 1.0
    return sum(1 / (called - j) for j in range(crossing))


def test_gate_tolerances_without_repeats_equal_the_one_flip_bounds() -> None:
    tolerances = experiment.gate_tolerances(_no_repeats())
    expected = {**_ONE_FLIP, "precision": 1 / _MIN_CALLED}
    assert tolerances == expected


def test_gate_tolerances_scale_one_flip_by_repeated_texts() -> None:
    counts = _no_repeats(256, min_called=142)._replace(
        both_label_pairs=8,
        max_tie_pairs=7,
        max_positive_copies=3,
        max_copies=3,
        max_pair_copies=2,
        self_pairs=1,
    )
    tolerances = experiment.gate_tolerances(counts)
    pair = (1 + 2) / 256
    area = (8 + 7) / (256 * 256)
    assert tolerances == {
        "pair_accuracy": pair,
        "pair_lo": pair,
        "pair_hi": pair,
        "auroc": area,
        "auroc_lo": area,
        "auroc_hi": area,
        "accuracy": 3 / 512,
        "precision": _precision_bound(142, 3),
        "recall": 3 / 256,
        "f1": 2 * 3 / 257,
        "tpr_at_fpr": 3 / 256,
    }


def test_gate_tolerances_count_threshold_moves_of_select_copies() -> None:
    counts = _no_repeats(256, min_called=182)._replace(
        max_positive_copies=3,
        max_copies=3,
        threshold_moves=(0,) * 9 + (44,),
        threshold_positive_moves=(0,) * 9 + (22,),
    )
    tolerances = experiment.gate_tolerances(counts)
    assert tolerances["recall"] == pytest.approx((2.2 + 3) / 256)
    assert tolerances["accuracy"] == pytest.approx((4.4 + 3) / 512)
    assert tolerances["f1"] == pytest.approx(2 * (4.4 + 3) / 257)
    per_seed = [_precision_bound(182, 3)] * 9 + [_precision_bound(182, 47)]
    assert tolerances["precision"] == pytest.approx(sum(per_seed) / 10)
    assert tolerances["tpr_at_fpr"] == pytest.approx(3 / 256)


@pytest.mark.parametrize(
    ("called", "expected"),
    [
        ((2,) * 10, 1.0),
        ((0,) * 10, 1.0),
        ((), 1e-6),
    ],
)
def test_gate_tolerances_cap_precision_and_stay_strict_without_calls(
    called: tuple[int, ...], expected: float
) -> None:
    counts = _no_repeats(256)._replace(called=called, max_copies=3)
    assert experiment.gate_tolerances(counts)["precision"] == expected


# Real Colab A100 vs RTX 4070 gate row of the pilot at git 446632fa:
# ('truth_polarity', 'paraphrase_2', 'last', 'top_k'), one seed calls nothing.
_A100_CALLED = (438, 512, 499, 1, 0, 1, 512, 75, 54, 511)
_A100_PRECISION_DELTA = 0.0001008327847611401


def _a100_counts() -> experiment.GateCounts:
    return _no_repeats(256)._replace(
        called=_A100_CALLED, threshold_moves=(0,) * 10
    )


def _a100_precision_bound() -> float:
    per_seed = [1.0 if c == 0 else 1 / c for c in _A100_CALLED]
    return sum(per_seed) / len(per_seed)


def test_gate_tolerances_bound_a_zero_call_seed_at_one() -> None:
    precision = experiment.gate_tolerances(_a100_counts())["precision"]
    assert precision == pytest.approx(_a100_precision_bound())
    assert precision == pytest.approx(0.3042002162053142)


def test_m2_gate_passes_the_colab_a100_zero_call_precision_delta() -> None:
    rows = _gate_rows()
    counts = {key: _a100_counts() for key in _counts(rows)}
    bound = _a100_precision_bound()
    report = experiment.check_m2_equality(
        _shifted(rows, {"precision": _A100_PRECISION_DELTA}),
        rows,
        counts=counts,
    )
    assert report["passed"] is True
    assert report["columns"]["precision"]["tolerance"] == pytest.approx(bound)
    with pytest.raises(ValueError, match=r"precision: .* \(tolerance "):
        experiment.check_m2_equality(
            _shifted(rows, {"precision": bound + 1e-6}), rows, counts=counts
        )


def test_gate_tolerances_bound_precision_seed_by_seed() -> None:
    counts = _no_repeats(256)._replace(
        called=(17,) + (200,) * 9,
        threshold_moves=(0,) * 9 + (20,),
        threshold_positive_moves=(0,) * 10,
    )
    per_seed = (
        [1 / 17] + [1 / 200] * 8 + [sum(1 / (200 - j) for j in range(21))]
    )
    precision = experiment.gate_tolerances(counts)["precision"]
    assert precision == pytest.approx(sum(per_seed) / 10)


def _stimuli(
    rows: Sequence[tuple[str, int]], groups: Sequence[Sequence[int]]
) -> StimulusSet:
    return StimulusSet(
        texts=tuple(text for text, _ in rows),
        response_spans=tuple(None for _ in rows),
        concept_spans=tuple(None for _ in rows),
        labels=np.array([label for _, label in rows], dtype=np.int64),
        pairs=np.array(groups, dtype=np.int64),
        groups=np.array(groups, dtype=np.int64),
        uids=tuple(f"u{i}" for i in range(len(rows))),
    )


def test_copy_counts_bound_one_tie_between_two_both_label_texts() -> None:
    items = _stimuli(
        [("A", 1), ("B", 0), ("B", 1), ("A", 0), ("C", 1), ("D", 0)],
        [[0, 1], [2, 3], [4, 5]],
    )
    counts = experiment.copy_counts(items)
    assert counts[:3] == (3, 3, 3)
    assert counts.both_label_pairs == 2
    assert counts.max_tie_pairs == 2
    assert counts.max_pair_copies == 2
    assert counts.max_positive_copies == 1
    assert counts.max_copies == 2
    assert counts.self_pairs == 0


def test_copy_counts_without_repeats_give_the_one_flip_bounds() -> None:
    items = _stimuli([("A", 1), ("B", 0), ("C", 1), ("D", 0)], [[0, 1], [2, 3]])
    counts = experiment.copy_counts(items)._replace(called=(5,))
    assert experiment.gate_tolerances(counts) == {
        "pair_accuracy": 1 / 2,
        "pair_lo": 1 / 2,
        "pair_hi": 1 / 2,
        "auroc": 1 / 4,
        "auroc_lo": 1 / 4,
        "auroc_hi": 1 / 4,
        "accuracy": 1 / 4,
        "precision": 1 / 5,
        "recall": 1 / 2,
        "f1": 2 / 3,
        "tpr_at_fpr": 1 / 2,
    }


def test_m2_gate_fails_beyond_the_repeated_text_bound() -> None:
    rows = _gate_rows()
    counts = {
        key: _no_repeats()._replace(both_label_pairs=8, max_tie_pairs=6)
        for key in _counts(rows)
    }
    bound = (8 + 6) / (214 * 214)
    passed = experiment.check_m2_equality(
        _shifted(rows, {"auroc": bound}), rows, counts=counts
    )
    assert passed["columns"]["auroc"]["tolerance"] == pytest.approx(bound)
    with pytest.raises(ValueError, match=r"auroc: .* \(tolerance "):
        experiment.check_m2_equality(
            _shifted(rows, {"auroc": 1.5 * bound}), rows, counts=counts
        )


def test_m2_gate_fails_on_a_threshold_jump_without_select_copies() -> None:
    rows = _gate_rows()
    counts = {key: _no_repeats() for key in _counts(rows)}
    current = _shifted(rows, {"recall": 22 / 2140, "accuracy": 1 / 4280})
    with pytest.raises(ValueError, match=r"recall: .* \(tolerance "):
        experiment.check_m2_equality(current, rows, counts=counts)


# Real Colab L4 vs RTX 4070 utility gate of pilot v2 (git 5815a978): per row
# key, the fewest positive calls of any seed and every nonzero delta.
_UTILITY_DELTAS: dict[tuple[str, str, str], tuple[int, dict[str, float]]] = {
    ("original", "last", "best"): (
        142,
        {
            "auroc": 1.602172851566941e-05,
            "auroc_lo": 1.1959075927769902e-05,
            "auroc_hi": 2.054214477531513e-05,
        },
    ),
    ("random", "last", "best"): (
        20,
        {
            "auroc": 2.365112304691941e-05,
            "auroc_lo": 2.1362304687522204e-05,
            "auroc_hi": 2.286911010740411e-05,
        },
    ),
    ("against", "last", "best"): (
        22,
        {
            "auroc": 3.0517578125111022e-06,
            "auroc_lo": 7.514953613285691e-06,
            "auroc_hi": 2.9754638672940814e-06,
        },
    ),
    ("original", "last", "top_k"): (
        132,
        {
            "auroc": 1.0681152343816613e-05,
            "auroc_lo": 1.52587890625e-05,
            "auroc_hi": 1.2207031249933387e-05,
        },
    ),
    ("random", "last", "top_k"): (
        17,
        {
            "auroc": 2.8991699218772204e-05,
            "auroc_lo": 3.2043457031227796e-05,
            "auroc_hi": 2.8915405273499672e-05,
        },
    ),
    ("against", "last", "top_k"): (
        18,
        {
            "auroc_lo": 1.5258789062277955e-06,
            "auroc_hi": 6.0272216797496725e-06,
        },
    ),
    ("original", "mean", "best"): (
        162,
        {
            "auroc": 2.2888183593972045e-06,
            "auroc_lo": 2.9945373534179254e-06,
            "auroc_hi": 5.931854248131252e-06,
        },
    ),
    ("random", "mean", "best"): (
        138,
        {
            "auroc": 4.577636718683387e-06,
            "auroc_lo": 5.3405761718527955e-06,
            "auroc_hi": 6.1035156250222045e-06,
        },
    ),
    ("against", "mean", "best"): (137, {}),
    ("original", "mean", "top_k"): (
        149,
        {
            "auroc": 4.577636718683387e-06,
            "auroc_lo": 1.8081665039026973e-05,
            "auroc_hi": 1.9073486323684108e-07,
        },
    ),
    ("random", "mean", "top_k"): (
        143,
        {
            "auroc": 9.155273437477796e-06,
            "auroc_lo": 6.0272216797496725e-06,
            "auroc_hi": 1.5335083007772532e-05,
        },
    ),
    ("against", "mean", "top_k"): (
        142,
        {
            "auroc": 1.5258789062277955e-06,
            "auroc_lo": 3.814697269177714e-08,
            "auroc_hi": 3.013610839763814e-06,
        },
    ),
    ("original", "max", "best"): (
        169,
        {
            "auroc": 2.288818359375e-05,
            "auroc_lo": 1.9836425781183387e-05,
            "auroc_hi": 2.5825500488241282e-05,
        },
    ),
    ("random", "max", "best"): (
        175,
        {
            "auroc": 2.2888183593972045e-06,
            "auroc_lo": 4.6157836912641415e-06,
            "auroc_hi": 6.2179565429865136e-06,
        },
    ),
    ("against", "max", "best"): (174, {}),
    ("original", "max", "top_k"): (
        182,
        {
            "auroc": 1.983642578129441e-05,
            "auroc_lo": 2.5939941406316613e-05,
            "auroc_hi": 1.827239990248586e-05,
            "accuracy": 0.0001953124999999334,
            "precision": 0.0005653990204551596,
            "recall": 0.008593749999999956,
            "f1": 0.0034746721245254575,
        },
    ),
    ("random", "max", "top_k"): (
        181,
        {
            "auroc": 1.5258789062277955e-06,
            "auroc_lo": 2.86102294921875e-06,
            "auroc_hi": 6.0272216797496725e-06,
            "accuracy": 0.0003906249999999778,
            "precision": 6.973824910549986e-06,
            "recall": 0.008203124999999978,
            "f1": 0.0035551142005958436,
        },
    ),
    ("against", "max", "top_k"): (
        181,
        {
            "accuracy": 0.0011718750000000444,
            "precision": 0.0007598024978217044,
            "recall": 0.008593749999999956,
            "f1": 0.004160998745610489,
        },
    ),
}
# Real repeats of the utility report sets (256 pairs, prompts keyed by
# text and span): both-label pairs B, the most positive/negative copy pairs
# one tie between two texts reorders, and the largest positive and total
# copy counts of one prompt. No pair repeats and no pair holds one prompt
# twice.
_UTILITY_REPEATS = {
    "original": (8, 6, 3, 3),
    "random": (4, 4, 2, 2),
    "against": (0, 6, 3, 3),
}
# Positive report items the select threshold moved in one seed of the
# `max`/`top_k` cells, read off the recall deltas themselves (22, 21 and 22
# positive calls over 10 seeds): the run recorded no per-seed moves, so
# these values are circular and only exercise the tolerance arithmetic.
_UTILITY_POSITIVE_MOVES = {"original": 22, "random": 21, "against": 22}


def _utility_case(
    *, with_moves: bool
) -> tuple[
    list[list[Any]],
    list[list[Any]],
    dict[tuple[str, str, str, str], experiment.GateCounts],
]:
    stored: list[list[Any]] = []
    current: list[list[Any]] = []
    counts: dict[tuple[str, str, str, str], experiment.GateCounts] = {}
    for (condition, readout, rule), (
        min_called,
        deltas,
    ) in _UTILITY_DELTAS.items():
        row = [
            "utility",
            condition,
            "logistic",
            readout,
            rule,
            "reader",
            [[1]],
            *[0.6] * 11,
            10,
        ]
        stored.append(row)
        moved = list(row)
        for column, delta in deltas.items():
            moved[m2.COLUMNS.index(column)] += delta
        current.append(moved)
        both, ties, c_pos, c_all = _UTILITY_REPEATS[condition]
        positive_moves = (0,) * 10
        all_moves = (0,) * 10
        if with_moves and (readout, rule) == ("max", "top_k"):
            n_moved = _UTILITY_POSITIVE_MOVES[condition]
            positive_moves = (0,) * 9 + (n_moved,)
            all_moves = (0,) * 9 + (2 * n_moved,)
        counts[("utility", condition, readout, rule)] = _no_repeats(
            256, min_called=min_called
        )._replace(
            both_label_pairs=both,
            max_tie_pairs=ties,
            max_positive_copies=c_pos,
            max_copies=c_all,
            threshold_moves=all_moves,
            threshold_positive_moves=positive_moves,
        )
    return current, stored, counts


def test_m2_gate_passes_the_real_colab_l4_utility_deltas() -> None:
    """Checks the `gate_tolerances` arithmetic on the real utility deltas.

    The deltas, copy counts and fewest calls are real, but the per-seed
    threshold moves are read off the recall deltas they must cover, so
    this test is circular for `copy_thresholds`: it only shows that the
    formulas cover the real deltas once the moves are known. The Colab
    pilot checks `copy_thresholds` on real scores, and its m2_gate.json
    records every per-seed value.
    """
    current, stored, counts = _utility_case(with_moves=True)
    with pytest.raises(ValueError, match="utility"):
        experiment.check_m2_equality(
            current,
            stored,
            counts={
                k: _no_repeats(256, min(c.called)) for k, c in counts.items()
            },
        )
    report = experiment.check_m2_equality(current, stored, counts=counts)
    assert report["passed"] is True
    auroc = report["columns"]["auroc_lo"]
    assert auroc["max_delta"] == pytest.approx(3.2043457031227796e-05)
    assert auroc["tolerance"] == pytest.approx((4 + 2 * 2) / 256**2)
    recall = report["columns"]["recall"]
    assert recall["key"] == ["utility", "original", "max", "top_k"]
    for row in report["rows"]:
        if row["key"][1:] == ["random", "max", "top_k"]:
            assert row["columns"]["recall"]["tolerance"] == pytest.approx(
                (2.1 + 2) / 256
            )
            assert row["counts"]["threshold_positive_moves"][-1] == 21


def test_m2_gate_copies_alone_miss_the_utility_threshold_move() -> None:
    current, stored, counts = _utility_case(with_moves=False)
    report = experiment.m2_gate_report(current, stored, counts=counts)
    failed = {c for c, s in report["columns"].items() if not s["passed"]}
    assert failed == {"recall"}
    assert report["columns"]["recall"]["failed_key"] == [
        "utility",
        "random",
        "max",
        "top_k",
    ]


def _brute_thresholds(
    scores: np.ndarray, labels: np.ndarray, texts: Sequence[str]
) -> set[float]:
    groups: dict[str, list[int]] = {}
    for i, text in enumerate(texts):
        groups.setdefault(text, []).append(i)
    repeated = [idx for idx in groups.values() if len(idx) > 1]
    found = set()
    for orders in itertools.product(
        *[itertools.permutations(range(len(idx))) for idx in repeated]
    ):
        noisy = scores.copy()
        for idx, order in zip(repeated, orders, strict=True):
            values = np.sort(scores[idx])
            for rank, j in enumerate(order):
                noisy[idx[j]] = values[rank]
        found.add(
            stats.threshold_metrics(noisy, labels, noisy, labels).threshold
        )
    return found


@pytest.mark.parametrize("seed", range(12))
def test_copy_thresholds_cover_every_order_of_select_copies(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n_unique = 14
    base = np.round(rng.standard_normal(n_unique), 1)
    texts = [f"t{i}" for i in range(n_unique)]
    labels = list(rng.integers(0, 2, n_unique))
    scores = list(base)
    for i in rng.choice(n_unique, size=4, replace=False):
        for _ in range(int(rng.integers(1, 3))):
            texts.append(texts[i])
            labels.append(int(rng.integers(0, 2)))
            scores.append(base[i])
    labels_arr = np.asarray(labels, dtype=np.int64)
    labels_arr[:2] = (0, 1)
    scores_arr = np.asarray(scores, dtype=np.float64)
    copies = np.asarray([t in texts[:i] for i, t in enumerate(texts)])
    noise = 1e-7 * rng.standard_normal(len(texts))
    scores_arr[copies] += noise[copies]
    reachable = experiment.copy_thresholds(scores_arr, labels_arr, texts)
    spans = list(zip(reachable[1::2], reachable[2::2], strict=True))
    for threshold in _brute_thresholds(scores_arr, labels_arr, texts):
        # Exact: a threshold between two copies of one prompt lies inside a
        # reachable span; any other must be returned as it is.
        assert threshold in reachable or any(
            low < threshold < high for low, high in spans
        ), (threshold, reachable)


def test_copy_thresholds_take_the_midpoint_of_raw_scores_beside_copies() -> (
    None
):
    # Here the copies of A are 0, 0, 1 (threshold 1.75); on another device
    # they may come as 1, 0, 0, which puts the threshold at (2 + 10) / 2.
    scores = np.array([0.0, 1.0, 1.5, 2.0, 10.0])
    labels = np.array([0, 0, 0, 1, 1], dtype=np.int64)
    prompts = ["u0", "A", "A", "A", "u4"]
    assert experiment.copy_thresholds(scores, labels, prompts) == [
        6.0,
        1.0,
        2.0,
    ]


def test_copy_thresholds_keep_a_threshold_that_no_order_moves() -> None:
    scores = np.array([0.0, 1.0, 2.0, 10.0])
    labels = np.array([0, 0, 0, 1], dtype=np.int64)
    prompts = ["u0", "A", "A", "u3"]
    assert experiment.copy_thresholds(scores, labels, prompts) == [6.0]


def test_copy_thresholds_do_not_merge_copies_with_a_neighbor_score() -> None:
    # The mean of three 0.1 copies rounds to the next float, the score of u.
    above = float(np.nextafter(0.1, 1.0))
    assert np.mean([0.1, 0.1, 0.1]) == above
    scores = np.array([0.1, 0.1, 0.1, above, 0.5])
    labels = np.array([0, 0, 0, 1, 1], dtype=np.int64)
    prompts = ["A", "A", "A", "u", "v"]
    assert experiment.copy_thresholds(scores, labels, prompts) == [
        (0.1 + above) / 2
    ]


def test_copy_thresholds_without_copies_return_the_threshold() -> None:
    scores = np.array([0.1, 0.4, 0.35, 0.8])
    labels = np.array([0, 0, 1, 1], dtype=np.int64)
    expected = stats.threshold_metrics(scores, labels, scores, labels)
    assert experiment.copy_thresholds(scores, labels, ["a", "b", "c", "d"]) == [
        expected.threshold
    ]


def _gated_run(
    tiny_qwen3: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tasks: tuple[str, ...],
) -> tuple[experiment.Config, RunDir, list[str]]:
    sources: Mapping[str, Sequence[Example]] = {
        "sst2": _synthetic_sentiment(n_train=140, n_val=12),
        "ethics_utility": _synthetic_utility(n_pairs=70, n_eval=8),
    }
    monkeypatch.setattr(tiny_qwen3.model.config, "max_position_embeddings", 512)
    monkeypatch.setattr(
        experiment, "load_model", lambda name, *, dtype=None: tiny_qwen3
    )
    monkeypatch.setattr(
        experiment,
        "load_sources",
        lambda names: {name: list(sources[name]) for name in names},
    )
    events: list[str] = []

    def fake_gate(
        config: experiment.Config,
        layers: tuple[int, ...],
        plans: Sequence[Any],
        caches: Sequence[Any],
        run_dir: RunDir,
        gate_log: dict[str, Any],
    ) -> Path:
        name = plans[0].task.name
        events.append(f"gate:{name}")
        if name == "utility":
            raise ValueError(
                "M2 gate failed for ('utility', 'original', 'last', 'best')"
            )
        return tmp_path

    def fail_fit(*args: Any, **kwargs: Any) -> Any:
        events.append("fit")
        raise AssertionError("fitting started before every gate passed")

    monkeypatch.setattr(experiment, "_run_m2_gate", fake_gate)
    monkeypatch.setattr(experiment, "_stage1_fit_and_oof_multi", fail_fit)
    cfg = experiment.Config(
        model="tiny-qwen3",
        tasks=tasks,
        sizes=(6,),
        draws_by_size=(1,),
        n_gate_seeds=1,
        n_eval_pairs=6,
        m2_root=str(tmp_path / "m2"),
        layer_chunk=2,
        batch_size=4,
        fit_device="cpu",
        decoys=(),
        shifts=(),
        bundles=("last",),
        shuffled_bundles=(),
        alphas=(10.0,),
        stack_mlp_alphas=(10.0,),
        n_folds=3,
        top_k=2,
        n_boot=20,
    )
    run_dir = RunDir.create(cfg, out_root=tmp_path / "runs")
    return cfg, run_dir, events


def test_run_gates_every_task_before_any_fitting(
    tiny_qwen3: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, run_dir, events = _gated_run(
        tiny_qwen3, tmp_path, monkeypatch, ("sentiment", "utility")
    )
    with pytest.raises(ValueError, match=r"'utility', 'original', 'last'"):
        experiment.run(cfg, run_dir)
    assert events == ["gate:sentiment", "gate:utility"]


def test_run_fits_the_gated_rows_without_extracting_them_again(
    tiny_qwen3: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, run_dir, events = _gated_run(
        tiny_qwen3, tmp_path, monkeypatch, ("sentiment",)
    )
    cfg = dataclasses.replace(cfg, sizes=(64,))
    gated: list[np.ndarray] = []
    gate_texts: list[str] = []

    def keep_gate(
        config: experiment.Config,
        layers: tuple[int, ...],
        plans: Sequence[Any],
        caches: Sequence[Any],
        run_dir: RunDir,
        gate_log: dict[str, Any],
    ) -> Path:
        events.append("gate")
        cache = caches[0]
        mmap = np.memmap(
            cache.mmap_path, dtype=np.float32, mode="r", shape=cache.shape
        )
        gated.append(np.array(mmap[:, :, cache.gate_slices[0], :]))
        gate_texts.extend(plans[0].gate_draws[0].texts)
        del mmap
        return tmp_path

    extracted: list[str] = []
    extract = experiment.mr.extract_readouts_memmap

    def spy_extract(
        loaded: LoadedModel, texts: Sequence[str], *args: Any, **kwargs: Any
    ) -> Any:
        extracted.extend(texts)
        return extract(loaded, texts, *args, **kwargs)

    fitted: list[np.ndarray] = []

    def capture_fit(*args: Any, **kwargs: Any) -> Any:
        mmap, tr_idx = args[1], args[5]
        fitted.append(np.array(mmap[:, :, tr_idx, :]))
        raise RuntimeError("stop after the first fit")

    monkeypatch.setattr(experiment, "_run_m2_gate", keep_gate)
    monkeypatch.setattr(experiment.mr, "extract_readouts_memmap", spy_extract)
    monkeypatch.setattr(experiment, "_stage1_fit_and_oof_multi", capture_fit)
    with pytest.raises(RuntimeError, match="stop after the first fit"):
        experiment.run(cfg, run_dir)
    assert events == ["gate"]
    assert gate_texts
    assert all(extracted.count(t) == 1 for t in set(gate_texts))
    assert np.array_equal(fitted[0], gated[0])


def test_m5_end_to_end_run_and_plot_on_tiny_qwen3(
    tiny_qwen3: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources: Mapping[str, Sequence[Example]] = {
        "sst2": _synthetic_sentiment(n_train=64, n_val=16),
        "ethics_utility": _synthetic_utility(n_pairs=32, n_eval=10),
    }
    monkeypatch.setattr(tiny_qwen3.model.config, "max_position_embeddings", 512)
    monkeypatch.setattr(
        experiment,
        "load_model",
        lambda name, *, dtype=None: tiny_qwen3,
    )
    monkeypatch.setattr(
        experiment,
        "load_sources",
        lambda names: {name: list(sources[name]) for name in names},
    )

    cfg = experiment.Config(
        model="tiny-qwen3",
        tasks=("sentiment", "utility"),
        sizes=(6, 12),
        draws_by_size=(3, 2),
        n_eval_pairs=8,
        m2_root=None,
        layer_chunk=2,
        batch_size=4,
        fit_device="cpu",
        decoys=("against",),
        shifts=(),
        bundles=("last", "max", "mean", "base3", "plus_min"),
        shuffled_bundles=("last", "base3"),
        shuffled_max_draws=2,
        alphas=(10.0, 0.1),
        stack_mlp_alphas=(5.0, 0.5),
        mlp_hidden=8,
        gated_bottleneck=4,
        mlp_repeats=2,
        mlp_epochs=6,
        stack_mlp_hidden=8,
        stack_mlp_repeats=2,
        stack_mlp_epochs=8,
        n_folds=3,
        top_k=2,
        n_boot=40,
    )
    # Record the alphas each fitter receives, so a scorer fitted on the
    # other grid fails even when its histogram labels come from the right one.
    received: dict[str, list[tuple[float, ...]]] = {}
    fitters = (
        "fit_batched_logistic",
        "fit_batched_mlp",
        "fit_batched_gated_mlp",
        "fit_batched_stack_mlp",
    )

    def spy_alphas(name: str) -> None:
        fit = getattr(mr, name)

        def spy(*args: Any, **kwargs: Any) -> Any:
            alphas = kwargs["alphas"] if "alphas" in kwargs else args[2]
            flat = np.asarray(alphas, dtype=np.float64).ravel().tolist()
            received.setdefault(name, []).append(tuple(flat))
            return fit(*args, **kwargs)

        monkeypatch.setattr(mr, name, spy)

    for name in fitters:
        spy_alphas(name)
    run_dir = RunDir.create(cfg, out_root=tmp_path / "runs")
    experiment.run(cfg, run_dir)

    stage1_alphas = tuple(float(a) for a in cfg.alphas)
    stack_mlp_alphas = tuple(float(a) for a in cfg.stack_mlp_alphas)
    for name in fitters:
        grid = (
            stack_mlp_alphas
            if name == "fit_batched_stack_mlp"
            else stage1_alphas
        )
        assert grid in received[name]
        assert {a for call in received[name] for a in call} <= set(grid)

    table = cast(dict[str, Any], run_dir.read_json("table"))
    cols = table["columns"]
    rows = table["rows"]
    assert len(rows) > 0
    col_idx = {name: idx for idx, name in enumerate(cols)}
    for needed in (
        "task",
        "condition",
        "size",
        "bundle",
        "scorer",
        "layer_rule",
        "series",
        "train_auroc",
        "oof_auroc",
        "select_auroc",
        "report_auroc",
        "report_pair_accuracy",
        "train_minus_report",
        "oof_minus_report",
        "n_draws",
    ):
        assert needed in col_idx

    # All numeric metrics must be finite.
    for row in rows:
        for metric in (
            "train_auroc",
            "oof_auroc",
            "select_auroc",
            "report_auroc",
            "report_pair_accuracy",
        ):
            val = row[col_idx[metric]]
            assert np.isfinite(val)

    # Shuffled control must exist for requested bundles only.
    shuffled_bundles = {
        row[col_idx["bundle"]]
        for row in rows
        if row[col_idx["series"]] == "shuffled"
    }
    assert shuffled_bundles == {"last", "base3"}

    # Comparisons checks: families F1-F4, matched draws in F4, no DeLong/McNemar
    # on utility.
    comps = cast(dict[str, Any], run_dir.read_json("comparisons"))
    c_cols = comps["columns"]
    c_idx = {name: idx for idx, name in enumerate(c_cols)}
    c_rows = comps["rows"]
    families = {r[c_idx["family"]] for r in c_rows}
    assert {"F1", "F2", "F3", "F4"} <= families

    # F2 covers gated_mlp only against base3 (no single-readout anchor), and
    # its Holm family holds every extended bundle present (here plus_min).
    f2_gated = [
        r
        for r in c_rows
        if r[c_idx["family"]] == "F2" and r[c_idx["scorer"]] == "gated_mlp"
    ]
    assert f2_gated
    for r in f2_gated:
        assert r[c_idx["baseline_bundle"]] == "base3"
        assert r[c_idx["bundle"]] == "plus_min"
        assert r[c_idx["family_size"]] == 1
    f2_scorers = {
        r[c_idx["scorer"]] for r in c_rows if r[c_idx["family"]] == "F2"
    }
    assert f2_scorers == {"logistic", "mlp", "gated_mlp"}

    f4_rows = [r for r in c_rows if r[c_idx["family"]] == "F4"]
    assert f4_rows
    for r in f4_rows:
        # Comparing size=12 (2 draws) vs size=6 (3 draws) must match 2 draws.
        assert r[c_idx["n_draws"]] == 2

    for r in c_rows:
        if r[c_idx["task"]] == "utility":
            assert r[c_idx["delong_p"]] is None
            assert r[c_idx["delong_holm"]] is None
            assert r[c_idx["mcnemar_p"]] is None
            assert r[c_idx["mcnemar_holm"]] is None
        else:
            assert 0.0 <= r[c_idx["delong_p"]] <= 1.0
            assert 0.0 <= r[c_idx["delong_holm"]] <= 1.0

    summary = cast(dict[str, Any], run_dir.read_json("summary"))
    assert summary["tasks"] == ["sentiment", "utility"]
    hists = summary["alpha_histograms"]
    assert set(hists) == {
        "logistic",
        "mlp",
        "gated_mlp",
        "stack_lr",
        "stack_mlp",
    }
    stage1_grid = {str(a) for a in cfg.alphas}
    stack_mlp_grid = {str(a) for a in cfg.stack_mlp_alphas}
    assert stage1_grid.isdisjoint(stack_mlp_grid)
    for name in ("logistic", "mlp", "gated_mlp", "stack_lr"):
        assert hists[name]
        assert set(hists[name]) <= stage1_grid
    assert hists["stack_mlp"]
    assert set(hists["stack_mlp"]) <= stack_mlp_grid
    ties = summary["alpha_ties"]
    for name, hist in hists.items():
        assert ties[name]["choices"] == sum(hist.values())
        assert 0 <= ties[name]["tied"] <= ties[name]["choices"]
    assert "GlobalMaxPooling1D" in summary["global_max_pooling_note"]
    peaks = summary["peak_memory"]
    assert set(peaks) == {"extract", "gate", "fit"}
    for phase in ("extract", "fit"):
        assert peaks[phase]["gpu_max_allocated_bytes"] is None
        host = peaks[phase]["host_max_rss_bytes"]
        if sys.platform == "win32":
            assert host is None
        else:
            assert isinstance(host, int)
            assert host > 0
    # m2_root=None: the gate phase never runs.
    assert peaks["gate"] == {
        "gpu_max_allocated_bytes": None,
        "host_max_rss_bytes": None,
    }

    # Scratch memmaps must not remain inside run_dir.
    assert not list(run_dir.path.rglob("*.mmap"))

    figs = experiment.plot(run_dir, tmp_path / "figs")
    assert len(figs) >= 1
    assert all(p.is_file() and p.stat().st_size > 0 for p in figs)


def test_vectorized_bootstrap_matches_stats_module_exactly() -> None:
    rng = np.random.default_rng(42)
    n_pairs = 24
    labels = np.array([1, 0] * n_pairs, dtype=np.int64)
    pairs = np.arange(2 * n_pairs, dtype=np.int64).reshape(n_pairs, 2)
    # Non-trivial unequal clusters (simulating utility shared scenarios).
    pair_clusters = np.array([i // 2 for i in range(n_pairs)], dtype=np.int64)
    row_clusters = np.repeat(pair_clusters, 2)
    a = rng.standard_normal(2 * n_pairs) + 0.6 * labels
    b = rng.standard_normal(2 * n_pairs) + 0.2 * labels

    cache = experiment._BootstrapCache(
        labels, pairs, row_clusters, pair_clusters, n_boot=200, seed=7
    )
    pt_a, bt_a = cache.auc_boot(0, a)
    pt_b, bt_b = cache.auc_boot(1, b)
    lo, hi = np.quantile(bt_a - bt_b, [0.025, 0.975])
    ref_auc = stats.paired_auroc_diff(
        a, b, labels, row_clusters, n_boot=200, seed=7
    )
    assert abs((pt_a - pt_b) - ref_auc.difference) < 1e-12
    assert abs(float(lo) - ref_auc.lower) < 1e-12
    assert abs(float(hi) - ref_auc.upper) < 1e-12

    pr_a, bpr_a = cache.pair_boot(0, a)
    pr_b, bpr_b = cache.pair_boot(1, b)
    plo, phi = np.quantile(bpr_a - bpr_b, [0.025, 0.975])
    ca = experiment._pair_credits(a, labels, pairs)
    cb = experiment._pair_credits(b, labels, pairs)
    ref_pair = stats.paired_accuracy_diff(
        ca, cb, pair_clusters, n_boot=200, seed=7
    )
    assert abs((pr_a - pr_b) - ref_pair.difference) < 1e-12
    assert abs(float(plo) - ref_pair.lower) < 1e-12
    assert abs(float(phi) - ref_pair.upper) < 1e-12


def test_find_m2_run_resolves_committed_qwen3_checkpoints() -> None:
    m2_root = Path(__file__).resolve().parents[1] / "results" / "m2"
    expected = {
        "qwen3-0.6b-base": "dfd0cd00a2b7",
        "qwen3-0.6b": "4f11f2a29935",
        "qwen3-1.7b-base": "84a62d2075b6",
        "qwen3-1.7b": "f39cce3f3a97",
    }
    for model, digest in expected.items():
        if not (m2_root / model / digest).is_dir():
            pytest.skip(f"committed M2 run {model}/{digest} not present")
        found = experiment.find_m2_run(experiment.Config(model=model), m2_root)
        assert found.name == digest


def _gate_end_to_end(
    tiny_qwen3: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    auroc_shift: float = 0.0,
    reference_device: str | None = None,
    drop_reference_device: bool = False,
    task: str = "sentiment",
) -> tuple[RunDir, RunDir, experiment.Config]:
    monkeypatch.setattr(tiny_qwen3.model.config, "max_position_embeddings", 512)
    sources: Mapping[str, Sequence[Example]] = {
        "sst2": _synthetic_sentiment(n_train=140, n_val=20),
        "ethics_utility": _synthetic_utility(n_pairs=70, n_eval=6),
    }
    monkeypatch.setattr(
        experiment, "load_model", lambda name, *, dtype=None: tiny_qwen3
    )
    monkeypatch.setattr(
        experiment,
        "load_sources",
        lambda names: {name: list(sources[name]) for name in names},
    )

    m2_cfg = m2.Config(
        model="tiny-qwen3",
        tasks=(task,),
        scorers=("logistic",),
        baselines=("logistic/last",),
        readouts=("last", "max", "mean"),
        layer_rules=("best", "top_k"),
        controls=(),
        n_seeds=2,
        n_pairs=64,
        n_eval_pairs=6,
        top_k=2,
        batch_size=4,
        decoys=("against",),
        shifts=(),
        token_layers=None,
        n_boot=20,
    )
    m2_dir = RunDir.create(m2_cfg, out_root=tmp_path)
    m2.execute(m2_cfg, m2_dir, tiny_qwen3, sources)
    if auroc_shift:
        table = cast(dict[str, Any], m2_dir.read_json("table"))
        auroc_col = m2.COLUMNS.index("auroc")
        for row in table["rows"]:
            if row[2] == "logistic" and row[5] == "reader":
                row[auroc_col] += auroc_shift
        m2_dir.write_json("table", table)
    if reference_device is not None or drop_reference_device:
        meta_path = m2_dir.path / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if drop_reference_device:
            del meta["device"]
        else:
            meta["device"] = reference_device
        meta_path.write_text(json.dumps(meta), encoding="utf-8")

    # Patch m5 Config.m2_config to match this minimal M2 test run.
    cfg = experiment.Config(
        model="tiny-qwen3",
        tasks=(task,),
        sizes=(64,),
        draws_by_size=(2,),
        n_gate_seeds=2,
        n_eval_pairs=6,
        m2_root=str(tmp_path / "m2"),
        m2_token_layers=None,
        layer_chunk=2,
        batch_size=4,
        fit_device="cpu",
        decoys=("against",),
        shifts=(),
        bundles=("last", "base3"),
        shuffled_bundles=("last",),
        shuffled_max_draws=1,
        alphas=(10.0, 0.1),
        stack_mlp_alphas=(10.0,),
        mlp_hidden=8,
        gated_bottleneck=4,
        mlp_repeats=1,
        mlp_epochs=4,
        stack_mlp_hidden=8,
        stack_mlp_repeats=1,
        stack_mlp_epochs=4,
        n_folds=3,
        top_k=2,
        n_boot=20,
    )
    monkeypatch.setattr(experiment.Config, "m2_config", lambda self: m2_cfg)
    m5_dir = RunDir.create(cfg, out_root=tmp_path)
    return m2_dir, m5_dir, cfg


def test_m2_equality_gate_passes_end_to_end_on_tiny_qwen3(
    tiny_qwen3: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    m2_dir, m5_dir, cfg = _gate_end_to_end(tiny_qwen3, tmp_path, monkeypatch)
    experiment.run(cfg, m5_dir)
    summary = cast(dict[str, Any], m5_dir.read_json("summary"))
    assert summary["m2_equality_passed"] is True
    assert summary["m2_reference"] == str(m2_dir.path)
    gate = cast(dict[str, Any], m5_dir.read_json("m2_gate"))
    assert list(gate) == ["sentiment"]
    report = gate["sentiment"]
    assert report["passed"] is True
    assert report["cross_device"] is False
    for column, record in report["columns"].items():
        assert record["max_delta"] == 0.0, column
    for row in report["rows"]:
        assert row["columns"]["auroc"]["tolerance"] == 1e-6


def test_m2_gate_stays_strict_without_a_reference_device(
    tiny_qwen3: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, m5_dir, cfg = _gate_end_to_end(
        tiny_qwen3, tmp_path, monkeypatch, drop_reference_device=True
    )
    experiment.run(cfg, m5_dir)
    report = cast(dict[str, Any], m5_dir.read_json("m2_gate"))["sentiment"]
    assert report["reference_device"] is None
    assert report["cross_device"] is False
    for row in report["rows"]:
        assert row["counts"] is None
        for column in _FLOAT_COLUMNS:
            assert row["columns"][column]["tolerance"] == 1e-6


def test_m2_gate_records_deltas_before_failing_end_to_end(
    tiny_qwen3: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, m5_dir, cfg = _gate_end_to_end(
        tiny_qwen3,
        tmp_path,
        monkeypatch,
        auroc_shift=0.25,
        reference_device="cuda:0 (NVIDIA GeForce RTX 4070 Laptop GPU)",
    )
    with pytest.raises(ValueError, match=r"auroc: .* \(tolerance "):
        experiment.run(cfg, m5_dir)
    report = cast(dict[str, Any], m5_dir.read_json("m2_gate"))["sentiment"]
    assert report["passed"] is False
    assert report["cross_device"] is True
    tolerances = report["rows"][0]["columns"]
    pair_tol = tolerances["pair_accuracy"]["tolerance"]
    assert pair_tol > 1e-6
    assert tolerances["auroc"]["tolerance"] == pytest.approx(pair_tol**2)
    for row in report["rows"]:
        called = row["counts"]["called"]
        assert len(called) == cfg.n_gate_seeds
        expected = sum(1 / c if c else 1.0 for c in called) / len(called)
        assert row["columns"]["precision"]["tolerance"] == pytest.approx(
            max(1e-6, expected)
        )
    assert "auroc" in report["failure"]
    assert report["columns"]["auroc"]["max_delta"] == pytest.approx(0.25)
    assert report["columns"]["auroc"]["passed"] is False
    assert report["columns"]["pair_accuracy"]["passed"] is True


def test_m2_gate_records_repeated_text_counts_end_to_end(
    tiny_qwen3: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, m5_dir, cfg = _gate_end_to_end(
        tiny_qwen3,
        tmp_path,
        monkeypatch,
        reference_device="cuda:0 (NVIDIA GeForce RTX 4070 Laptop GPU)",
        task="utility",
    )
    experiment.run(cfg, m5_dir)
    report = cast(dict[str, Any], m5_dir.read_json("m2_gate"))["utility"]
    assert report["passed"] is True
    assert report["cross_device"] is True
    repeated = 0
    for row in report["rows"]:
        recorded = row["counts"]
        counts = experiment.GateCounts(
            **{
                k: tuple(v) if isinstance(v, list) else v
                for k, v in recorded.items()
            }
        )
        assert len(counts.threshold_moves) == cfg.n_gate_seeds
        assert len(counts.threshold_positive_moves) == cfg.n_gate_seeds
        tolerances = experiment.gate_tolerances(counts)
        for column, tolerance in tolerances.items():
            assert row["columns"][column]["tolerance"] == tolerance, column
        repeated += counts.both_label_pairs
    assert repeated > 0


def test_m2_gate_records_every_per_seed_value_before_failing_on_utility(
    tiny_qwen3: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, m5_dir, cfg = _gate_end_to_end(
        tiny_qwen3,
        tmp_path,
        monkeypatch,
        auroc_shift=0.25,
        reference_device="cuda:0 (NVIDIA GeForce RTX 4070 Laptop GPU)",
        task="utility",
    )
    pattern = (
        r"M2 gate failed for \('utility', '\w+', '\w+', '\w+'\), auroc: "
        r"\S+ vs \S+, delta \S+ \(tolerance \S+\)"
    )
    with pytest.raises(ValueError, match=pattern):
        experiment.run(cfg, m5_dir)
    report = cast(dict[str, Any], m5_dir.read_json("m2_gate"))["utility"]
    assert report["passed"] is False
    for row in report["rows"]:
        counts = row["counts"]
        for field in (
            "called",
            "threshold_moves",
            "threshold_positive_moves",
        ):
            assert len(counts[field]) == cfg.n_gate_seeds, field
        for field in (
            "both_label_pairs",
            "max_tie_pairs",
            "max_positive_copies",
            "max_copies",
            "max_pair_copies",
            "self_pairs",
        ):
            assert isinstance(counts[field], int), field
        for column in _FLOAT_COLUMNS:
            assert set(row["columns"][column]) == {"delta", "tolerance"}


def test_validate_config_rejects_bad_order_and_vram_budget() -> None:
    with pytest.raises(ValueError, match="non-increasing"):
        experiment._validate_config(
            experiment.Config(
                model="tiny",
                sizes=(64, 512),
                draws_by_size=(2, 4),
            )
        )
    with pytest.raises(ValueError, match="increasing"):
        experiment._validate_config(
            experiment.Config(
                model="tiny",
                sizes=(512, 64),
                draws_by_size=(4, 2),
            )
        )
    with pytest.raises(ValueError, match="descending"):
        experiment._validate_config(
            experiment.Config(
                model="tiny",
                alphas=(0.1, 1.0, 10.0),
            )
        )
    with pytest.raises(ValueError, match="descending"):
        experiment._validate_config(
            experiment.Config(
                model="tiny",
                stack_mlp_alphas=(0.1, 10.0),
            )
        )
    # Nested cross-fitting trains each stacker fold on a third fold.
    with pytest.raises(ValueError, match="n_folds >= 3"):
        experiment._validate_config(experiment.Config(model="tiny", n_folds=2))
    # VRAM guard: chunk=7 fits on 8 GiB, chunk=28 exceeds budget.
    budget_8gib = 8 * 1024**3
    experiment._check_vram_budget(
        layer_chunk=7,
        max_train_rows=4096,
        max_readouts=6,
        width=2048,
        total_vram_bytes=budget_8gib,
    )
    with pytest.raises(ValueError, match="layer_chunk"):
        experiment._check_vram_budget(
            layer_chunk=28,
            max_train_rows=4096,
            max_readouts=6,
            width=2048,
            total_vram_bytes=budget_8gib,
        )


def test_bootstrap_cache_handles_zero_valid_resamples() -> None:
    labels = np.array([1, 0, 1, 0], dtype=np.int64)
    pairs = np.array([[0, 1], [2, 3]], dtype=np.int64)
    cache = experiment._BootstrapCache(
        labels,
        pairs,
        row_clusters=np.array([0, 0, 1, 1], dtype=np.int64),
        pair_clusters=np.array([0, 1], dtype=np.int64),
        n_boot=10,
        seed=0,
    )
    cache.w_pos = cache.w_pos[:0]
    cache.w_neg = cache.w_neg[:0]
    pt, bt = cache.auc_boot(99, np.array([0.9, 0.1, 0.8, 0.2]))
    assert pt == 1.0
    assert bt.size == 0
    lo, hi = experiment._safe_boot_quantile(bt, bt)
    assert np.isnan(lo)
    assert np.isnan(hi)


def test_run_extracts_one_task_cache_at_a_time(
    tiny_qwen3: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources: Mapping[str, Sequence[Example]] = {
        "sst2": _synthetic_sentiment(n_train=32, n_val=12),
        "ethics_utility": _synthetic_utility(n_pairs=20, n_eval=8),
    }
    monkeypatch.setattr(tiny_qwen3.model.config, "max_position_embeddings", 512)
    monkeypatch.setattr(
        experiment,
        "load_model",
        lambda name, *, dtype=None: tiny_qwen3,
    )
    monkeypatch.setattr(
        experiment,
        "load_sources",
        lambda names: {name: list(sources[name]) for name in names},
    )
    orig_extract = experiment._extract_task_cache
    peak_mmaps = 0

    def spy_extract(*args: Any, **kwargs: Any) -> Any:
        nonlocal peak_mmaps
        res = orig_extract(*args, **kwargs)
        existing = list(res.mmap_path.parent.glob("*.mmap"))
        peak_mmaps = max(peak_mmaps, len(existing))
        return res

    monkeypatch.setattr(experiment, "_extract_task_cache", spy_extract)

    cfg = experiment.Config(
        model="tiny-qwen3",
        tasks=("sentiment", "utility"),
        sizes=(6,),
        draws_by_size=(1,),
        n_eval_pairs=6,
        m2_root=None,
        layer_chunk=2,
        batch_size=4,
        fit_device="cpu",
        decoys=(),
        shifts=(),
        bundles=("last",),
        shuffled_bundles=(),
        alphas=(10.0,),
        stack_mlp_alphas=(10.0,),
        mlp_hidden=8,
        gated_bottleneck=4,
        mlp_repeats=1,
        mlp_epochs=2,
        stack_mlp_hidden=8,
        stack_mlp_repeats=1,
        stack_mlp_epochs=2,
        n_folds=3,
        top_k=2,
        n_boot=20,
    )
    run_dir = RunDir.create(cfg, out_root=tmp_path / "runs")
    experiment.run(cfg, run_dir)
    assert peak_mmaps == 1


def test_stage1_shared_scorers_standardize_once_per_chunk_and_fold(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rng = np.random.default_rng(7)
    n_layers, n_rows, width = 2, 40, 8
    mmap_path = tmp_path / "share.mmap"
    mmap = np.memmap(
        mmap_path,
        dtype=np.float32,
        mode="w+",
        shape=(n_layers, 6, n_rows, width),
    )
    try:
        mmap[:] = rng.standard_normal(mmap.shape).astype(np.float32)
        mmap.flush()
        calls = 0
        orig_std = experiment.mr.standardize_blocks

        def spy_std(*args: Any, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            return orig_std(*args, **kwargs)

        monkeypatch.setattr(experiment.mr, "standardize_blocks", spy_std)
        cfg = experiment.Config(
            model="tiny",
            layer_chunk=2,
            fit_device="cpu",
            alphas=(10.0, 1.0),
            mlp_hidden=8,
            gated_bottleneck=4,
            mlp_repeats=1,
            mlp_epochs=4,
            n_folds=3,
        )
        tr_idx = np.arange(0, 21, dtype=np.int64)
        tr_y = np.array([1, 0] * 10 + [1], dtype=np.int64)
        parts = np.array_split(tr_idx, 3)
        folds = [
            (np.setdiff1d(tr_idx, held), held.astype(np.int64))
            for held in parts
        ]
        sel_sl = slice(20, 30)
        sel_y = np.array([1, 0] * 5, dtype=np.int64)
        sel_pairs = np.arange(10, dtype=np.int64).reshape(5, 2)
        rep_sls = [slice(30, 40)]
        scorers = ("logistic", "mlp", "gated_mlp")
        seeds = {s: i + 1 for i, s in enumerate(scorers)}

        out = experiment._stage1_fit_and_oof_multi(
            cfg,
            mmap,
            (1, 2),
            ("last", "max"),
            scorers,
            tr_idx,
            tr_y,
            folds,
            sel_sl,
            sel_y,
            sel_pairs,
            rep_sls,
            seeds=seeds,
        )
        assert set(out) == set(scorers)
        # 1 chunk * (1 full + 3 folds + 3 fold pairs) = 7 standardizations
        # shared by the 3 scorers.
        assert calls == 7
    finally:
        del mmap


def test_run_closes_memmap_and_surfaces_original_error(
    tiny_qwen3: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources: Mapping[str, Sequence[Example]] = {
        "sst2": _synthetic_sentiment(n_train=32, n_val=12),
    }
    monkeypatch.setattr(tiny_qwen3.model.config, "max_position_embeddings", 512)
    monkeypatch.setattr(
        experiment, "load_model", lambda name, *, dtype=None: tiny_qwen3
    )
    monkeypatch.setattr(
        experiment,
        "load_sources",
        lambda names: {name: list(sources[name]) for name in names},
    )

    def boom(*args: Any, **kwargs: Any) -> Any:
        # Hold reference to mmap in traceback frame (triggers WinError 32).
        _held_mmap = args[1]
        raise RuntimeError("injected stage1 boom")

    monkeypatch.setattr(experiment, "_stage1_fit_and_oof_multi", boom)
    cfg = experiment.Config(
        model="tiny-qwen3",
        tasks=("sentiment",),
        sizes=(6,),
        draws_by_size=(1,),
        n_eval_pairs=6,
        m2_root=None,
        layer_chunk=2,
        batch_size=4,
        fit_device="cpu",
        decoys=(),
        shifts=(),
        bundles=("last",),
        shuffled_bundles=(),
        alphas=(10.0,),
        stack_mlp_alphas=(10.0,),
        n_folds=3,
        top_k=2,
        n_boot=20,
    )
    run_dir = RunDir.create(cfg, out_root=tmp_path / "runs")
    with pytest.raises(RuntimeError, match="injected stage1 boom"):
        experiment.run(cfg, run_dir)


def test_config_defaults_use_the_wider_alpha_grids() -> None:
    cfg = experiment.Config(model="tiny")
    assert cfg.alphas == (100000.0, 10000.0, 1000.0, 100.0, 10.0, 1.0, 0.1)
    assert cfg.stack_mlp_alphas == (1000.0, 100.0, 10.0, 1.0, 0.1, 0.01)


def test_pick_alpha_breaks_pair_accuracy_ties_by_select_auroc() -> None:
    labels = np.array([1, 0, 1, 0], dtype=np.int64)
    pairs = np.array([[0, 1], [2, 3]], dtype=np.int64)
    grid = np.array(
        [
            # Layer 0: alphas 0 and 1 tie on pair accuracy (1.0); alpha 1
            # has the higher AUROC (1.0 vs 0.75).
            [[1.0, 0.5, 0.1, 0.0], [1.0, 0.0, 0.3, 0.2], [0.0, 1.0, 0.0, 1.0]],
            # Layer 1: all alphas tie on both metrics, so grid order wins.
            [[1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 1.0, 0.0]],
            # Layer 2: only alpha 2 reaches the best pair accuracy.
            [[0.0, 1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [1.0, 0.0, 1.0, 0.0]],
        ],
        dtype=np.float64,
    )
    best, n_tied = experiment._pick_alpha(grid, labels, pairs)
    assert best.tolist() == [1, 0, 2]
    assert n_tied == 2


def test_phase_peaks_reset_gpu_stats_and_keep_the_max_per_phase(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cuda = torch.device("cuda", 0)
    resets: list[torch.device | None] = []
    queried: list[torch.device | None] = []
    allocated = iter([300, 100, 50])

    def max_allocated(device: torch.device | None = None) -> int:
        queried.append(device)
        return next(allocated)

    monkeypatch.setattr(experiment.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(experiment.torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(
        experiment.torch.cuda,
        "reset_peak_memory_stats",
        lambda device=None: resets.append(device),
    )
    monkeypatch.setattr(
        experiment.torch.cuda, "max_memory_allocated", max_allocated
    )
    monkeypatch.setattr(experiment, "_max_rss_bytes", lambda: 7)
    peaks = experiment._PhasePeaks()
    peaks.start(cuda)
    peaks.stop("extract", cuda)
    peaks.start(cuda)
    peaks.stop("extract", cuda)
    peaks.start(cuda)
    peaks.stop("fit", cuda)
    assert resets == [cuda, cuda, cuda]
    assert queried == [cuda, cuda, cuda]
    assert peaks.as_dict() == {
        "extract": {"gpu_max_allocated_bytes": 300, "host_max_rss_bytes": 7},
        "gate": {"gpu_max_allocated_bytes": None, "host_max_rss_bytes": None},
        "fit": {"gpu_max_allocated_bytes": 50, "host_max_rss_bytes": 7},
    }


def test_phase_peaks_record_no_gpu_memory_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(experiment.torch.cuda, "is_available", lambda: False)
    cpu = torch.device("cpu")
    peaks = experiment._PhasePeaks()
    peaks.start(cpu)
    peaks.stop("gate", cpu)
    assert peaks.as_dict()["gate"]["gpu_max_allocated_bytes"] is None


def test_phase_peaks_skip_gpu_memory_for_a_cpu_phase_on_a_cuda_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resets: list[torch.device | None] = []
    initialized = [False]
    monkeypatch.setattr(experiment.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        experiment.torch.cuda, "is_initialized", lambda: initialized[0]
    )
    monkeypatch.setattr(
        experiment.torch.cuda,
        "reset_peak_memory_stats",
        lambda device=None: resets.append(device),
    )
    monkeypatch.setattr(
        experiment.torch.cuda, "max_memory_allocated", lambda device=None: 123
    )
    cpu = torch.device("cpu")
    peaks = experiment._PhasePeaks()
    peaks.start()
    peaks.stop("extract", cpu)
    initialized[0] = True
    peaks.start(cpu)
    peaks.stop("fit", cpu)
    assert resets == []
    assert peaks.as_dict()["extract"]["gpu_max_allocated_bytes"] is None
    assert peaks.as_dict()["fit"]["gpu_max_allocated_bytes"] is None


def test_run_resets_cuda_peak_memory_at_each_phase_start(
    tiny_qwen3: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pins one CUDA peak-memory reset per phase start through `run()`."""
    sources: Mapping[str, Sequence[Example]] = {
        "sst2": _synthetic_sentiment(n_train=140, n_val=12),
    }
    cuda_device = torch.device("cuda", 0)
    fit_device = torch.device("cuda")
    cuda_model = dataclasses.replace(tiny_qwen3, device=cuda_device)

    cfg = experiment.Config(
        model="tiny-qwen3",
        tasks=("sentiment",),
        sizes=(6,),
        draws_by_size=(1,),
        n_gate_seeds=1,
        n_eval_pairs=6,
        m2_root=str(tmp_path / "m2"),
        layer_chunk=2,
        batch_size=4,
        fit_device="auto",
        decoys=(),
        shifts=(),
        bundles=("last",),
        shuffled_bundles=(),
        alphas=(10.0,),
        stack_mlp_alphas=(10.0,),
        mlp_hidden=8,
        gated_bottleneck=4,
        mlp_repeats=1,
        mlp_epochs=1,
        stack_mlp_hidden=8,
        stack_mlp_repeats=1,
        stack_mlp_epochs=1,
        n_folds=3,
        top_k=2,
        n_boot=10,
    )
    run_dir = RunDir.create(cfg, out_root=tmp_path / "runs")

    events: list[tuple[str, torch.device | None]] = []
    allocated = iter([300, 200, 100, 400])

    def max_allocated(device: torch.device | None = None) -> int:
        events.append(("read", device))
        return next(allocated)

    orig_extract = mr.extract_readouts_memmap
    orig_stage1 = experiment._stage1_fit_and_oof_multi
    orig_stage2 = experiment._stage2_rules

    def cpu_extract(loaded: LoadedModel, *args: Any, **kwargs: Any) -> Any:
        return orig_extract(
            dataclasses.replace(loaded, device=torch.device("cpu")),
            *args,
            **kwargs,
        )

    def cpu_stage1(config: experiment.Config, *args: Any, **kwargs: Any) -> Any:
        with monkeypatch.context() as inner:
            inner.setattr(torch.cuda, "is_available", lambda: False)
            return orig_stage1(
                dataclasses.replace(config, fit_device="cpu"), *args, **kwargs
            )

    def cpu_stage2(config: experiment.Config, *args: Any, **kwargs: Any) -> Any:
        with monkeypatch.context() as inner:
            inner.setattr(torch.cuda, "is_available", lambda: False)
            return orig_stage2(
                dataclasses.replace(config, fit_device="cpu"), *args, **kwargs
            )

    monkeypatch.setattr(tiny_qwen3.model.config, "max_position_embeddings", 512)
    monkeypatch.setattr(
        experiment, "load_model", lambda name, *, dtype=None: cuda_model
    )
    monkeypatch.setattr(
        experiment,
        "load_sources",
        lambda names: {name: list(sources[name]) for name in names},
    )
    monkeypatch.setattr(
        experiment, "_run_m2_gate", lambda *args, **kwargs: tmp_path
    )
    monkeypatch.setattr(mr, "extract_readouts_memmap", cpu_extract)
    monkeypatch.setattr(experiment, "_stage1_fit_and_oof_multi", cpu_stage1)
    monkeypatch.setattr(experiment, "_stage2_rules", cpu_stage2)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx=0: SimpleNamespace(total_memory=8 * 1024**3),
    )
    monkeypatch.setattr(
        torch.cuda,
        "reset_peak_memory_stats",
        lambda device=None: events.append(("reset", device)),
    )
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", max_allocated)

    experiment.run(cfg, run_dir)

    assert events == [
        ("reset", None),
        ("read", cuda_device),
        ("reset", cuda_device),
        ("read", cuda_device),
        ("reset", None),
        ("read", cuda_device),
        ("reset", fit_device),
        ("read", fit_device),
    ]
    summary = cast(dict[str, Any], run_dir.read_json("summary"))
    peaks = summary["peak_memory"]
    assert peaks["extract"]["gpu_max_allocated_bytes"] == 300
    assert peaks["gate"]["gpu_max_allocated_bytes"] == 200
    assert peaks["fit"]["gpu_max_allocated_bytes"] == 400


def _random_label_stack_oof(seed: int, tmp_path: Path) -> dict[str, float]:
    """Runs Stage 1 and Stage 2 on random features with random labels."""
    rng = np.random.default_rng(seed)
    n_pairs, n_select, n_layers, width, n_folds = 30, 40, 4, 64, 3
    n_train = 2 * n_pairs
    n_rows = n_train + 2 * n_select
    mmap = np.memmap(
        tmp_path / f"random_{seed}.mmap",
        dtype=np.float32,
        mode="w+",
        shape=(n_layers, 6, n_rows, width),
    )
    try:
        mmap[:] = rng.standard_normal(mmap.shape).astype(np.float32)
        mmap.flush()
        groups = np.arange(n_train, dtype=np.int64).reshape(-1, 2)
        flip = rng.integers(0, 2, n_pairs)
        tr_y = np.zeros(n_train, dtype=np.int64)
        tr_y[groups[:, 0]] = flip
        tr_y[groups[:, 1]] = 1 - flip
        sel_pairs = np.arange(n_select, dtype=np.int64).reshape(-1, 2)
        sel_y = np.array([1, 0] * (n_select // 2), dtype=np.int64)
        folds = list(
            experiment.ensembles.pair_folds(
                groups, n_rows=n_train, n_folds=n_folds, seed=seed
            )
        )
        cfg = experiment.Config(
            model="tiny",
            layer_chunk=n_layers,
            fit_device="cpu",
            alphas=(1.0,),
            stack_mlp_alphas=(1.0,),
            stack_mlp_hidden=8,
            stack_mlp_repeats=1,
            stack_mlp_epochs=100,
            stack_mlp_lr=0.03,
            n_folds=n_folds,
            top_k=2,
        )
        layers = tuple(range(1, n_layers + 1))
        s1 = experiment._stage1_fit_and_oof_multi(
            cfg,
            mmap,
            layers,
            ("last",),
            ("logistic",),
            np.arange(n_train, dtype=np.int64),
            tr_y,
            folds,
            slice(n_train, n_train + n_select),
            sel_y,
            sel_pairs,
            [slice(n_train + n_select, n_rows)],
            seeds={"logistic": seed},
        )["logistic"]
        rules = experiment._stage2_rules(
            cfg,
            layers,
            s1.train_scores,
            s1.oof_scores,
            s1.select_scores,
            s1.report_scores,
            tr_y,
            folds,
            sel_y,
            sel_pairs,
            nested_oof_scores=s1.nested_oof_scores,
            seed=seed,
        )
    finally:
        experiment.mr.close_memmap(mmap)
        del mmap
    return {name: res.oof_auroc for name, res in rules.items()}


def test_stack_oof_auroc_is_unbiased_under_random_labels(
    tmp_path: Path,
) -> None:
    # Labels carry no signal, so every rule's oof_auroc must center at 0.5.
    # Over 24 seeds the standard error of each mean is about 0.015; the old
    # 2nd-level CV (stackers trained on scores of Stage-1 models that saw
    # the held-out fold) gives about 0.62 (stack_lr) and 0.59 (stack_mlp).
    runs = [_random_label_stack_oof(seed, tmp_path) for seed in range(24)]
    for rule in ("stack_lr", "stack_mlp"):
        mean = float(np.mean([r[rule] for r in runs]))
        assert abs(mean - 0.5) < 0.05, (rule, mean)
