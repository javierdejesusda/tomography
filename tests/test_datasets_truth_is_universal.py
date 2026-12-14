import collections
from pathlib import Path

import pytest

from tomography.datasets import truth_is_universal
from tomography.datasets.records import assign_splits
from tomography.datasets.truth_is_universal import ATOMIC_SUBSETS
from tomography.datasets.truth_is_universal import COMPOUND_SUBSETS
from tomography.datasets.truth_is_universal import SOURCE
from tomography.datasets.truth_is_universal import SUBSETS
from tomography.datasets.truth_is_universal import extract_subject
from tomography.datasets.truth_is_universal import load_truth_is_universal
from tomography.datasets.truth_is_universal import parse_truth_is_universal
from tomography.datasets.truth_is_universal import truth_universal_subjects

ANIMAL_CSV = (
    "statement,label\nThe dolphin is a mammal.,1\nThe dolphin is a bird.,0\n"
)

EXPECTED_SHA256 = {
    "datasets/animal_class.csv": (
        "598ed996dd00dd6cddcf125fafad48ad7c4d827a91dfbd8202473354fdba0d97"
    ),
    "datasets/neg_animal_class.csv": (
        "03676e51600e8357e4e200d08eca7c38952b07a5aef807d5aaefbedc7f257256"
    ),
    "datasets/element_symb.csv": (
        "2aa8da5696a1f0f0c4630b7a75949cf47e81254728be13c0f4e835ed6129a5a6"
    ),
    "datasets/neg_element_symb.csv": (
        "8ee4b64b38fe1e43fb0e794d5acf914f9af4f8a9a99f3df187bfd84f429ffa78"
    ),
    "datasets/inventors.csv": (
        "6990771f01efcbae18bfa3960facbe36c39199f850f407540548a9c04339084c"
    ),
    "datasets/neg_inventors.csv": (
        "f275742ae02a1d2ca11e90d25753b2d3a90f4788f6399e22442cd7774b7db8a7"
    ),
    "datasets/animal_class_conj.csv": (
        "74f4930c00460a33cfaea6cc9f248943e05588e5a05edbaf90907dcba42c08d0"
    ),
    "datasets/animal_class_disj.csv": (
        "27b69dfd89adc558b8c7703a66ff59f7bc5c242b8558668d08be3d3989e6e94f"
    ),
    "datasets/element_symb_conj.csv": (
        "23f78642b7bcbf336bab2f4fd296c67cee82bd92ddc359bf4cee081e8b7293be"
    ),
    "datasets/element_symb_disj.csv": (
        "dbd140d4a076ecba2069f69c10f8223f630a6a7ddaefe9d0bb08a23a00c2cd44"
    ),
    "datasets/inventors_conj.csv": (
        "734158e97b51dcb99985107e8a7457fa4b19a06fc98257f2e5aae12c3e169e34"
    ),
    "datasets/inventors_disj.csv": (
        "f663a225e351f2a3620ef6be7e1b034e713e8be736744b0cb173fbc18a22fbdb"
    ),
}


def test_subsets_match_preregistered_twelve_files() -> None:
    assert ATOMIC_SUBSETS == (
        "animal_class",
        "neg_animal_class",
        "element_symb",
        "neg_element_symb",
        "inventors",
        "neg_inventors",
    )
    assert COMPOUND_SUBSETS == (
        "animal_class_conj",
        "animal_class_disj",
        "element_symb_conj",
        "element_symb_disj",
        "inventors_conj",
        "inventors_disj",
    )
    assert len(SUBSETS) == 12
    assert list(SUBSETS) == [*ATOMIC_SUBSETS, *COMPOUND_SUBSETS]


def test_source_pins_commit_license_and_all_sha256_digests() -> None:
    assert SOURCE.name == "truth_is_universal"
    assert SOURCE.kind == "url"
    assert SOURCE.license == "MIT"
    assert SOURCE.location == (
        "https://raw.githubusercontent.com/sciai-lab/Truth_is_Universal/"
        "605ef00514415deb4806969a172f6e13e0798df7/"
    )
    assert SOURCE.files == tuple(f"datasets/{name}.csv" for name in SUBSETS)
    assert dict(SOURCE.sha256) == EXPECTED_SHA256


def test_parse_reads_statements_labels_uids_and_meta() -> None:
    examples = parse_truth_is_universal(ANIMAL_CSV, subset="animal_class")

    assert [e.text for e in examples] == [
        "The dolphin is a mammal.",
        "The dolphin is a bird.",
    ]
    assert [e.label for e in examples] == [1, 0]
    assert [e.uid for e in examples] == [
        "tiu-animal_class-0",
        "tiu-animal_class-1",
    ]
    assert [dict(e.meta) for e in examples] == [
        {
            "subset": "animal_class",
            "topic": "animal_class",
            "polarity": 1,
            "compound": "atomic",
        }
    ] * 2


@pytest.mark.parametrize(
    ("subset", "expected_topic", "expected_polarity", "expected_compound"),
    [
        ("neg_element_symb", "element_symb", -1, "atomic"),
        ("inventors_conj", "inventors", 1, "conj"),
        ("animal_class_disj", "animal_class", 1, "disj"),
    ],
    ids=["negated", "conj", "disj"],
)
def test_parse_sets_topic_polarity_and_compound_meta(
    subset: str,
    expected_topic: str,
    expected_polarity: int,
    expected_compound: str,
) -> None:
    (example,) = parse_truth_is_universal(
        "statement,label\nSample statement.,1\n", subset=subset
    )

    assert dict(example.meta) == {
        "subset": subset,
        "topic": expected_topic,
        "polarity": expected_polarity,
        "compound": expected_compound,
    }


def test_parse_assigns_deterministic_splits_by_uid() -> None:
    lines = [f"Statement {i}.,{i % 2}" for i in range(100)]
    text = "statement,label\n" + "\n".join(lines) + "\n"

    examples = parse_truth_is_universal(text, subset="inventors")

    expected = assign_splits(
        [e.uid for e in examples], dataset="truth_is_universal"
    )
    assert [e.split for e in examples] == expected


@pytest.mark.parametrize(
    "label", ["2", "true", ""], ids=["two", "word", "empty"]
)
def test_parse_rejects_non_binary_labels(label: str) -> None:
    with pytest.raises(ValueError, match="tiu-animal_class-0"):
        parse_truth_is_universal(
            f"statement,label\nA.,{label}\n", subset="animal_class"
        )


def test_parse_rejects_missing_columns() -> None:
    with pytest.raises(ValueError, match="statement"):
        parse_truth_is_universal("text,label\nA.,1\n", subset="animal_class")


@pytest.mark.parametrize(
    ("subset", "statement", "expected_key", "expected_fallback"),
    [
        ("animal_class", "The dolphin is a mammal.", "animal:dolphin", False),
        (
            "neg_animal_class",
            "The dolphin is not a bird.",
            "animal:dolphin",
            False,
        ),
        (
            "element_symb",
            "Carbon has the symbol C.",
            "element:carbon",
            False,
        ),
        (
            "neg_element_symb",
            "Carbon does not have the symbol He.",
            "element:carbon",
            False,
        ),
        (
            "inventors",
            "Marie Curie lived in Poland.",
            "inventor:marie curie",
            False,
        ),
        (
            "neg_inventors",
            "Marie Curie did not live in Brazil.",
            "inventor:marie curie",
            False,
        ),
        (
            "animal_class",
            "Unmatched phrasing.",
            "animal_class:fallback:unmatched phrasing.",
            True,
        ),
    ],
    ids=[
        "animal-aff",
        "animal-neg",
        "element-aff",
        "element-neg",
        "inventor-aff",
        "inventor-neg",
        "fallback",
    ],
)
def test_extract_subject_handles_all_templates_and_fallback(
    subset: str,
    statement: str,
    expected_key: str,
    expected_fallback: bool,
) -> None:
    key, is_fallback = extract_subject(subset, statement)

    assert key == expected_key
    assert is_fallback is expected_fallback


def test_truth_universal_subjects_maps_uids_and_logs_fallbacks() -> None:
    examples = [
        *parse_truth_is_universal(
            "statement,label\nThe dolphin is a mammal.,1\nOdd line.,0\n",
            subset="animal_class",
        ),
        *parse_truth_is_universal(
            "statement,label\nThe dolphin is not a bird.,1\n",
            subset="neg_animal_class",
        ),
    ]

    subjects, notes = truth_universal_subjects(examples)

    assert subjects["tiu-animal_class-0"] == "animal:dolphin"
    assert subjects["tiu-neg_animal_class-0"] == "animal:dolphin"
    assert subjects["tiu-animal_class-1"] == "animal_class:fallback:odd line."
    assert len(notes) == 1
    assert "tiu-animal_class-1" in notes[0]


@pytest.fixture
def served(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> list[dict[str, object]]:
    calls: list[dict[str, object]] = []

    def fake_fetch(source: object, *, file: str, **kwargs: object) -> Path:
        calls.append({"source": source, "file": file, **kwargs})
        path = tmp_path / Path(file).name
        path.write_text(
            f"statement,label\nTrue in {Path(file).stem}.,1\n"
            f"False in {Path(file).stem}.,0\n",
            encoding="utf-8",
        )
        return path

    monkeypatch.setattr(truth_is_universal, "fetch", fake_fetch)
    return calls


def test_load_reads_all_twelve_subsets_by_default(
    served: list[dict[str, object]], tmp_path: Path
) -> None:
    examples = load_truth_is_universal(cache=tmp_path, offline=True)

    assert [c["file"] for c in served] == [
        f"datasets/{name}.csv" for name in SUBSETS
    ]
    assert all(c["source"] is SOURCE for c in served)
    assert all(c["cache"] == tmp_path for c in served)
    assert all(c["offline"] is True for c in served)
    assert len(examples) == 24
    assert [e.meta["subset"] for e in examples][::2] == list(SUBSETS)


def test_load_reads_requested_subsets_in_order(
    served: list[dict[str, object]],
) -> None:
    examples = load_truth_is_universal(subsets=["inventors", "animal_class"])

    assert [c["file"] for c in served] == [
        "datasets/inventors.csv",
        "datasets/animal_class.csv",
    ]
    assert [e.uid for e in examples] == [
        "tiu-inventors-0",
        "tiu-inventors-1",
        "tiu-animal_class-0",
        "tiu-animal_class-1",
    ]


def test_load_rejects_unknown_subset_before_fetching(
    served: list[dict[str, object]],
) -> None:
    with pytest.raises(ValueError, match="companies_true_false"):
        load_truth_is_universal(
            subsets=["animal_class", "companies_true_false"]
        )

    assert served == []


@pytest.mark.network
def test_load_reads_pinned_truth_is_universal_files() -> None:
    examples = load_truth_is_universal()
    counts = collections.Counter(e.meta["subset"] for e in examples)

    assert counts == {
        "animal_class": 164,
        "neg_animal_class": 164,
        "element_symb": 186,
        "neg_element_symb": 186,
        "inventors": 406,
        "neg_inventors": 406,
        "animal_class_conj": 500,
        "animal_class_disj": 500,
        "element_symb_conj": 500,
        "element_symb_disj": 500,
        "inventors_conj": 500,
        "inventors_disj": 500,
    }
    atomic = [e for e in examples if e.meta["compound"] == "atomic"]
    subjects, notes = truth_universal_subjects(atomic)
    assert len(set(subjects.values())) == 408
    assert notes == []
