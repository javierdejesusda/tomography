"""Truth is Universal statement sets (Burger et al., NeurIPS 2024).

Twelve MIT-licensed CSV files are pinned at commit
`605ef00514415deb4806969a172f6e13e0798df7`: three unseen affirmative and
negated topic pairs (`animal_class`, `element_symb`, `inventors`) for the
internal I3 `truth_universal` task, plus their six compound conjunction and
disjunction files for external OOD evaluation.
"""

from collections.abc import Sequence
import csv
import io
from pathlib import Path
import re

from tomography.datasets.records import Example
from tomography.datasets.records import assign_splits
from tomography.datasets.sources import PinnedSource
from tomography.datasets.sources import fetch

ATOMIC_SUBSETS: tuple[str, ...] = (
    "animal_class",
    "neg_animal_class",
    "element_symb",
    "neg_element_symb",
    "inventors",
    "neg_inventors",
)

COMPOUND_SUBSETS: tuple[str, ...] = (
    "animal_class_conj",
    "animal_class_disj",
    "element_symb_conj",
    "element_symb_disj",
    "inventors_conj",
    "inventors_disj",
)

SUBSETS: tuple[str, ...] = (*ATOMIC_SUBSETS, *COMPOUND_SUBSETS)

_ANIMAL_RE = re.compile(r"^The (.+?) is (?:not )?a ")
_ELEMENT_RE = re.compile(r"^(.+?) (?:has|does not have) the symbol ")
_INVENTOR_RE = re.compile(r"^(.+?) (?:lived|did not live) in ")

SOURCE = PinnedSource(
    name="truth_is_universal",
    kind="url",
    location=(
        "https://raw.githubusercontent.com/sciai-lab/Truth_is_Universal/"
        "605ef00514415deb4806969a172f6e13e0798df7/"
    ),
    revision=None,
    files=tuple(f"datasets/{name}.csv" for name in SUBSETS),
    license="MIT",
    sha256={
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
    },
)


def _subset_meta(subset: str) -> dict[str, str | int | float | None]:
    if subset.endswith("_conj"):
        compound = "conj"
        base = subset.removesuffix("_conj")
    elif subset.endswith("_disj"):
        compound = "disj"
        base = subset.removesuffix("_disj")
    else:
        compound = "atomic"
        base = subset
    polarity = -1 if base.startswith("neg_") else 1
    topic = base.removeprefix("neg_")
    return {
        "subset": subset,
        "topic": topic,
        "polarity": polarity,
        "compound": compound,
    }


def extract_subject(subset: str, statement: str) -> tuple[str, bool]:
    """Extracts the canonical entity subject key from one atomic statement.

    Args:
        subset: Subset name, for example `animal_class` or `neg_inventors`.
        statement: Statement text.

    Returns:
        A pair `(subject_key, is_fallback)`. `is_fallback` is True only if the
        statement did not match its subset's frozen template regex.
    """
    cleaned = statement.strip()
    if subset in ("animal_class", "neg_animal_class"):
        match = _ANIMAL_RE.match(cleaned)
        if match is not None:
            return f"animal:{match.group(1).lower()}", False
    elif subset in ("element_symb", "neg_element_symb"):
        match = _ELEMENT_RE.match(cleaned)
        if match is not None:
            return f"element:{match.group(1).lower()}", False
    elif subset in ("inventors", "neg_inventors"):
        match = _INVENTOR_RE.match(cleaned)
        if match is not None:
            return f"inventor:{match.group(1).lower()}", False
    return f"{subset}:fallback:{cleaned.lower()}", True


def truth_universal_subjects(
    examples: Sequence[Example],
) -> tuple[dict[str, str], list[str]]:
    """Maps every atomic Truth is Universal example uid to its subject key.

    Args:
        examples: Examples parsed from `ATOMIC_SUBSETS`.

    Returns:
        A pair `(subjects, notes)` where `subjects` maps `uid -> subject_key`
        and `notes` logs any fallback match.
    """
    subjects: dict[str, str] = {}
    notes: list[str] = []
    for example in examples:
        subset = str(example.meta.get("subset", ""))
        key, is_fallback = extract_subject(subset, example.text)
        subjects[example.uid] = key
        if is_fallback:
            notes.append(f"{example.uid}: fallback subject key {key!r}")
    return subjects, notes


def parse_truth_is_universal(text: str, *, subset: str) -> list[Example]:
    """Parses one Truth is Universal CSV into examples.

    Args:
        text: File content with at least `statement` and `label` columns,
            where label 1 means the statement is true.
        subset: Subset name used in uids and metadata.

    Returns:
        Examples with uid `"tiu-<subset>-<row>"` and deterministic splits.

    Raises:
        ValueError: If required columns are missing or a label is not 0 or 1.
    """
    reader = csv.DictReader(io.StringIO(text, newline=""))
    if not {"statement", "label"} <= set(reader.fieldnames or ()):
        raise ValueError(
            f"{subset}: expected the columns statement and label, got "
            f"{reader.fieldnames}"
        )
    rows: list[tuple[str, str, int]] = []
    for row_index, row in enumerate(reader):
        uid = f"tiu-{subset}-{row_index}"
        if row["label"] not in ("0", "1"):
            raise ValueError(f"{uid}: label {row['label']!r} is not 0 or 1")
        rows.append((uid, row["statement"].strip(), int(row["label"])))
    splits = assign_splits([uid for uid, _, _ in rows], dataset=SOURCE.name)
    meta = _subset_meta(subset)
    return [
        Example(
            uid=uid,
            text=statement,
            label=label,
            split=split,
            meta=dict(meta),
        )
        for (uid, statement, label), split in zip(rows, splits, strict=True)
    ]


def load_truth_is_universal(
    *,
    subsets: Sequence[str] | None = None,
    cache: Path | None = None,
    offline: bool = False,
) -> list[Example]:
    """Loads pinned Truth is Universal statement sets.

    Args:
        subsets: Subset names from `SUBSETS` in requested order, or all twelve
            when None.
        cache: Cache directory; defaults to `sources.cache_dir()`.
        offline: If True, read only from the local cache.

    Returns:
        Examples parsed from each requested subset in order.

    Raises:
        ValueError: If any requested subset is not in `SUBSETS`.
    """
    names = SUBSETS if subsets is None else tuple(subsets)
    unknown = [name for name in names if name not in SUBSETS]
    if unknown:
        raise ValueError(f"unknown subsets {unknown}; choose from {SUBSETS}")
    examples: list[Example] = []
    for name in names:
        path = fetch(
            SOURCE, file=f"datasets/{name}.csv", cache=cache, offline=offline
        )
        text = path.read_bytes().decode("utf-8")
        examples.extend(parse_truth_is_universal(text, subset=name))
    return examples
