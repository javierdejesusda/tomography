from collections import Counter
from collections.abc import Mapping
import dataclasses

import numpy as np
import pytest

from tomography.datasets.records import Example
from tomography.datasets.records import Split
from tomography.experiments import i1_invariance as i1
from tomography.experiments import i2_text_reader as i2
from tomography.experiments.base import derive_seed

I1_SIZES = i1.BlockSizes(report=2, validation=2, fit=3, pool=4)
I2_SIZES: Mapping[str, i1.BlockSizes] = {
    "sentiment": i1.BlockSizes(report=2, validation=2, fit=8, pool=0),
    "truth_negations": i1.BlockSizes(report=2, validation=2, fit=5, pool=0),
    "utility": i1.BlockSizes(report=3, validation=2, fit=5, pool=0),
}


def _ex(
    uid: str, text: str, label: int, split: Split = "train", **meta: str
) -> Example:
    return Example(uid, text, label, split, meta)


def _sst(n: int, words: int, *, split: Split = "train") -> list[Example]:
    return [
        _ex(
            f"sst2-{split}-{i}",
            " ".join([f"w{i}x{j}" for j in range(words)]),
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
        row("train", n, f"g{n}a", f"g{n}b")
        row("train", n + 1, f"g{n}b", f"g{n}c")
    for n in range(60, 70):
        row("train", n, f"s{n}a", f"s{n}b")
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


def _partitions() -> dict[str, i2.I2Partition]:
    return i2.partition_tasks(_sources(), sizes=I2_SIZES)


def _i1_reference() -> dict[str, i1.TaskPartition]:
    return i2.i1_reference(_sources(), sizes=I1_SIZES)


def _blocks(part: i2.I2Partition) -> tuple[i1.Block, i1.Block, i1.Block]:
    return part.test, part.selection, part.reservoir


def _group_of_rows(examples: list[Example]) -> dict[str, str]:
    _, group_of = i1.link_utility_rows(examples)
    return group_of


def test_link_utility_rows_follows_chains_and_keys_by_first_row() -> None:
    rows = _utility()
    by_row, group_of = i1.link_utility_rows(rows)
    assert list(by_row) == list(dict.fromkeys(e.meta["pair"] for e in rows))
    assert group_of["ethics-util-train-1"] == "ethics-util-train-0"
    assert group_of["ethics-util-train-171"] == "ethics-util-train-71"
    assert group_of["ethics-util-test-383"] == "ethics-util-train-83"
    assert group_of["ethics-util-train-60"] == "ethics-util-train-60"


def test_report_and_validation_equal_i1() -> None:
    parts = _partitions()
    reference = _i1_reference()
    for task in ("sentiment", "truth_negations"):
        assert parts[task].test == reference[task].blocks["report"]
    for task in i2.TASKS:
        assert parts[task].selection == reference[task].blocks["validation"]


def test_fit_extends_the_i1_reservoir() -> None:
    parts = _partitions()
    reference = _i1_reference()
    for task in ("sentiment", "truth_negations"):
        fit = reference[task].blocks["fit"]
        reservoir = parts[task].reservoir
        assert len(reservoir.pairs) == I2_SIZES[task].fit
        assert reservoir.pairs[: len(fit.pairs)] == fit.pairs
        order = i1.hash_order(task, reservoir.keys, seed=0)
        assert list(reservoir.keys) == order


def test_utility_test_groups_are_train_only() -> None:
    rows = _utility()
    part = _partitions()["utility"]
    group_of = _group_of_rows(rows)
    splits: dict[str, set[str]] = {}
    for e in rows:
        splits.setdefault(group_of[str(e.meta["pair"])], set()).add(e.split)
    test = part.test
    assert len(test.pairs) == 3
    assert all(splits[key] == {"train"} for key in test.keys)
    candidates = [
        key
        for key, seen in splits.items()
        if seen == {"train"} and key not in part.selection.keys
    ]
    order = i2.i2_order("utility", candidates, seed=0)
    assert list(test.keys) == order[: len(test.keys)]
    assert order != i1.hash_order("utility", candidates, seed=0)
    rows_in_test = sum(
        e.label == 1 and group_of[str(e.meta["pair"])] in test.keys
        for e in rows
    )
    assert part.counts["test_group_pairs"] == rows_in_test
    assert part.counts["test_groups"] == len(test.keys)
    assert part.counts["candidate_groups"] == len(candidates)


def test_reservoir_is_disjoint_from_test() -> None:
    parts = _partitions()
    for task, part in parts.items():
        keys = [k for b in _blocks(part) for k in b.keys]
        assert len(keys) == len(set(keys)), task
        uids = [e.uid for b in _blocks(part) for e in b.examples]
        assert len(uids) == len(set(uids)), task
    utility = parts["utility"]
    assert all(e.split == "train" for e in utility.reservoir.examples)
    order = i1.hash_order("utility", utility.reservoir.keys, seed=0)
    assert list(utility.reservoir.keys) == order
    group_of = _group_of_rows(_utility())
    reservoir_groups = {
        group_of[str(e.meta["pair"])] for e in utility.reservoir.examples
    }
    assert reservoir_groups <= set(utility.reservoir.keys)
    assert not reservoir_groups & set(utility.test.keys)
    everything = dataclasses.replace(
        I2_SIZES["utility"], fit=utility.counts["remaining_pairs"]
    )
    full = i2.partition_utility(_utility(), sizes=everything)
    assert full.test == utility.test
    assert not set(full.reservoir.keys) & set(full.test.keys)
    assert not set(full.reservoir.keys) & set(full.selection.keys)
    texts = {e.text for e in full.test.examples}
    assert not texts & {e.text for e in full.reservoir.examples}


def test_truth_counts_subjects_and_within_subject_pairs() -> None:
    sources = _sources()
    part = _partitions()["truth_negations"]
    subjects = sources.subjects
    test = part.test
    assert part.counts["test_groups"] == len(test.keys)
    assert part.counts["test_groups"] == len(
        {subjects[e.uid] for e in test.examples}
    )
    within = sum(subjects[a] == subjects[b] for a, b in test.pairs)
    assert part.counts["test_pairs_within_one_subject"] == within
    per_subject = Counter(subjects[a] for a, _ in test.pairs)
    assert part.counts["test_subjects_with_two_pairs"] == sum(
        n == 2 for n in per_subject.values()
    )
    assert part.counts["reservoir_groups"] == len(part.reservoir.keys)


def test_fillable_pairs_count_what_the_rules_can_still_fill() -> None:
    sources = _sources()
    part = i2.partition_sentiment(sources.sst2, sizes=I2_SIZES["sentiment"])
    fillable = part.counts["fillable_pairs"]
    bigger = dataclasses.replace(I2_SIZES["sentiment"], fit=fillable)
    assert (
        len(i2.partition_sentiment(sources.sst2, sizes=bigger).reservoir.pairs)
        == fillable
    )
    too_big = dataclasses.replace(I2_SIZES["sentiment"], fit=fillable + 1)
    with pytest.raises(ValueError, match="fit block"):
        i2.partition_sentiment(sources.sst2, sizes=too_big)


def test_draws_are_prefixes_of_an_i2_permutation() -> None:
    part = _partitions()["sentiment"]
    sizes = ((3, 5), (8, 3))
    draws = i2.draws(part, sizes=sizes)
    assert list(draws) == [3, 8]
    assert [len(draws[3]), len(draws[8])] == [5, 3]
    reservoir = part.reservoir.pairs
    for d in range(5):
        order = np.random.default_rng(
            derive_seed(0, "i2", "draw", "sentiment", d)
        ).permutation(len(reservoir))
        assert draws[3][d] == tuple(reservoir[i] for i in order[:3])
    for d in range(3):
        assert draws[8][d][:3] == draws[3][d]
        assert set(draws[8][d]) == set(reservoir)
    assert draws == i2.draws(part, sizes=sizes)
    assert draws[3][0] != i2.draws(part, sizes=sizes, seed=1)[3][0]
    with pytest.raises(ValueError, match="reservoir"):
        i2.draws(part, sizes=((9, 1),))


def test_draw_sizes_follow_section_3_3() -> None:
    assert i2.DRAW_SIZES == {
        "sentiment": ((512, 5), (2048, 3)),
        "truth_negations": ((512, 5), (644, 3)),
        "utility": ((512, 5), (2048, 3)),
    }
    assert {t: s.fit for t, s in i2.I2_SIZES.items()} == {
        "sentiment": 2048,
        "truth_negations": 644,
        "utility": 2048,
    }
    for sizes in i2.I2_SIZES.values():
        assert (sizes.report, sizes.validation, sizes.pool) == (256, 200, 0)


def _observed(parts: dict[str, i2.I2Partition]) -> dict[str, dict[str, int]]:
    return {task: dict(part.counts) for task, part in parts.items()}


def test_prepare_passes_when_every_count_matches() -> None:
    sources = _sources()
    parts = i2.prepare_partitions(
        sources,
        sizes=I2_SIZES,
        i1_sizes=I1_SIZES,
        expected={},
    )
    expected = _observed(parts)
    again = i2.prepare_partitions(
        sources, sizes=I2_SIZES, i1_sizes=I1_SIZES, expected=expected
    )
    assert again == parts
    for key in ("test_groups_in_i1_fit", "test_groups_in_i1_pool"):
        assert key in parts["utility"].counts


def test_prepare_stops_on_a_count_mismatch() -> None:
    sources = _sources()
    parts = i2.partition_tasks(sources, sizes=I2_SIZES)
    expected = _observed(parts)
    expected["truth_negations"]["test_groups"] += 1
    with pytest.raises(ValueError, match=r"truth_negations: test_groups"):
        i2.prepare_partitions(
            sources, sizes=I2_SIZES, i1_sizes=I1_SIZES, expected=expected
        )
    missing = {"utility": {"no_such_count": 1}}
    with pytest.raises(ValueError, match="no_such_count"):
        i2.prepare_partitions(
            sources, sizes=I2_SIZES, i1_sizes=I1_SIZES, expected=missing
        )


def test_prepare_stops_when_a_block_differs_from_i1() -> None:
    sources = _sources()
    other = dataclasses.replace(I1_SIZES, validation=1)
    with pytest.raises(ValueError, match="validation"):
        i2.prepare_partitions(
            sources, sizes=I2_SIZES, i1_sizes=other, expected={}
        )


def test_expected_counts_are_those_of_sections_3_2_and_3_3() -> None:
    counts = i2.EXPECTED_COUNTS
    assert counts["sentiment"]["reservoir_pairs"] == 2048
    assert counts["sentiment"]["fillable_pairs"] == 21589
    assert counts["truth_negations"]["test_groups"] == 172
    assert counts["truth_negations"]["reservoir_pairs"] == 644
    assert counts["truth_negations"]["reservoir_groups"] == 638
    assert counts["truth_negations"]["fillable_pairs"] == 644
    utility = counts["utility"]
    assert (utility["test_groups"], utility["test_group_pairs"]) == (153, 259)
    assert (utility["test_pairs"], utility["selection_groups"]) == (256, 124)
    assert (utility["candidate_groups"], utility["candidate_pairs"]) == (
        5551,
        8775,
    )
    assert (utility["remaining_groups"], utility["remaining_pairs"]) == (
        5719,
        9803,
    )
    assert (utility["reservoir_pairs"], utility["reservoir_groups"]) == (
        2048,
        1288,
    )


def test_item_ids_list_the_three_blocks() -> None:
    part = _partitions()["utility"]
    ids = part.item_ids()
    assert list(ids) == ["test", "selection", "reservoir"]
    assert ids["test"]["pairs"] == [list(p) for p in part.test.pairs]


@pytest.mark.network
def test_real_partitions_reproduce_the_preregistered_counts() -> None:
    parts = i2.prepare_partitions(i2.load_sources(offline=True))
    assert {t: len(p.reservoir.pairs) for t, p in parts.items()} == {
        "sentiment": 2048,
        "truth_negations": 644,
        "utility": 2048,
    }
