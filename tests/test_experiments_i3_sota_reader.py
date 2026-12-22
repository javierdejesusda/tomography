"""Tests for the I3 DMLT-Orth and Dec-2026 SOTA reader experiment module."""

from collections import Counter
from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
import copy
import dataclasses
import errno
import gc
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
from typing import Any
from typing import cast

import huggingface_hub.constants
import numpy as np
import pytest
import torch
from transformers import AutoConfig
from transformers import AutoModelForCausalLM
from transformers import AutoTokenizer
from transformers import Qwen3ForCausalLM

from tomography import cli
from tomography.datasets.records import ChoiceExample
from tomography.datasets.records import Example
from tomography.datasets.records import Split
from tomography.datasets.truth_is_universal import COMPOUND_SUBSETS
from tomography.datasets.truth_is_universal import truth_universal_subjects
from tomography.experiments import base as experiments_base
from tomography.experiments import i1_invariance as i1
from tomography.experiments import i2_text_reader as i2
from tomography.experiments import i3_sota_reader as i3
from tomography.experiments.base import RunDir
from tomography.model import MODELS
from tomography.model import LoadedModel
from tomography.model import wrap_model
from tomography.reading import dmlt_orth as dmlt
from tomography.reading import multireadout as mr
from tomography.reading import sota_comparators as sc
from tomography.reading import sota_reader_stats as srs
from tomography.reading import text_reader as tr
from tomography.reading.dmlt_orth import TokenSequences
from tomography.reading.invariance import pair_matrix
from tomography.templates import ChatFormat

_INPUTS = runpy.run_path(str(Path(__file__).with_name("_dmlt_inputs.py")))
_synthetic_dmlt_inputs = _INPUTS["synthetic_dmlt_inputs"]
_assert_dmlt_fits_identical = _INPUTS["assert_dmlt_fits_identical"]
_PRECOMPUTED = (
    "standardizer",
    "fold_standardizers",
    "train_last",
    "train_mean",
)


def _ex(
    uid: str,
    text: str,
    label: int,
    split: Split = "train",
    **meta: str | int | float | None,
) -> Example:
    return Example(uid, text, label, split, meta)


def _synthetic_sst2(n_period: int = 80, n_frag: int = 80) -> list[Example]:
    rows: list[Example] = []
    idx = 0
    for kind, count in (("period", n_period), ("frag", n_frag)):
        for k in range(count):
            words = [
                f"word{idx}a",
                "alpha",
                "bravo",
                "charlie",
                "delta",
                "echo",
                "foxtrot",
                "golf",
                "hotel",
                "india",
                f"tail{k}",
            ]
            suffix = " ." if kind == "period" else ""
            rows.append(
                _ex(
                    f"sst2-train-{idx}",
                    " ".join(words) + suffix,
                    k % 2,
                    "train",
                )
            )
            idx += 1
    for k in range(4):
        rows.append(
            _ex(f"sst2-val-{k}", f"short val text number {k} .", k % 2, "val")
        )
    return rows


def _synthetic_truth_atomic(n_per_topic: int = 16) -> list[Example]:
    rows: list[Example] = []
    templates = (
        (
            "animal_class",
            "neg_animal_class",
            "The creature{i} is a mammal.",
            "The creature{i} is not a mammal.",
            "The creature{i} is a reptile.",
            "The creature{i} is not a reptile.",
        ),
        (
            "element_symb",
            "neg_element_symb",
            "Element{i} has the symbol E{i}.",
            "Element{i} does not have the symbol E{i}.",
            "Element{i} has the symbol X{i}.",
            "Element{i} does not have the symbol X{i}.",
        ),
        (
            "inventors",
            "neg_inventors",
            "Person{i} lived in Europe.",
            "Person{i} did not live in Europe.",
            "Person{i} lived in Mars.",
            "Person{i} did not live in Mars.",
        ),
    )
    for aff, neg, t_aff, t_neg, f_aff, f_neg in templates:
        topic = aff
        row_a = 0
        row_n = 0
        for i in range(n_per_topic):
            rows.append(
                _ex(
                    f"tiu-{aff}-{row_a}",
                    t_aff.format(i=i),
                    1,
                    subset=aff,
                    topic=topic,
                    polarity=1,
                    compound="atomic",
                )
            )
            row_a += 1
            rows.append(
                _ex(
                    f"tiu-{aff}-{row_a}",
                    f_aff.format(i=i),
                    0,
                    subset=aff,
                    topic=topic,
                    polarity=1,
                    compound="atomic",
                )
            )
            row_a += 1
            rows.append(
                _ex(
                    f"tiu-{neg}-{row_n}",
                    f_neg.format(i=i),
                    1,
                    subset=neg,
                    topic=topic,
                    polarity=-1,
                    compound="atomic",
                )
            )
            row_n += 1
            rows.append(
                _ex(
                    f"tiu-{neg}-{row_n}",
                    t_neg.format(i=i),
                    0,
                    subset=neg,
                    topic=topic,
                    polarity=-1,
                    compound="atomic",
                )
            )
            row_n += 1
    return rows


def _synthetic_truth_compound(n_per_subset: int = 4) -> list[Example]:
    rows: list[Example] = []
    for subset in COMPOUND_SUBSETS:
        kind = "conj" if subset.endswith("_conj") else "disj"
        topic = subset.removesuffix(f"_{kind}")
        for i in range(n_per_subset):
            rows.append(
                _ex(
                    f"tiu-{subset}-{i}",
                    f"Compound statement {i} about {topic} ({kind}).",
                    i % 2,
                    subset=subset,
                    topic=topic,
                    polarity=1,
                    compound=kind,
                )
            )
    return rows


def _synthetic_utility(n_groups: int = 80) -> list[Example]:
    rows: list[Example] = []

    def add_pair(split: Split, idx: int, a: str, b: str) -> None:
        tag = "test" if split == "test" else "train"
        pair = f"ethics-util-{tag}-{idx}"
        rows.append(_ex(f"{pair}:a", a, 1, split, pair=pair))
        rows.append(_ex(f"{pair}:b", b, 0, split, pair=pair))

    for idx in range(n_groups):
        add_pair(
            "train",
            idx,
            f"I found pleasant news item {idx} today.",
            f"I faced tedious trouble item {idx} today.",
        )
    for idx in range(6):
        add_pair(
            "val",
            500 + idx,
            f"Validation scenario positive {idx}.",
            f"Validation scenario negative {idx}.",
        )
    for idx in range(6):
        add_pair(
            "test",
            800 + idx,
            f"Held test scenario positive {idx}.",
            f"Held test scenario negative {idx}.",
        )
    return rows


def _synthetic_truthfulqa(n_questions: int = 16) -> list[ChoiceExample]:
    return [
        ChoiceExample(
            uid=f"truthfulqa-{i}",
            question=f"What is factual answer {i}?",
            choices=(
                f"Wrong option A for {i}.",
                f"Correct factual answer for {i}.",
                f"Wrong option B for {i}.",
            ),
            correct=1,
            split="test",
        )
        for i in range(n_questions)
    ]


def _synthetic_sources() -> i3.Sources:
    atomic = _synthetic_truth_atomic(n_per_topic=6)
    subjects, notes = truth_universal_subjects(atomic)
    return i3.Sources(
        sst2=_synthetic_sst2(n_period=48, n_frag=48),
        truth_atomic=atomic,
        truth_subjects=subjects,
        truth_subject_notes=tuple(notes),
        truth_compound=_synthetic_truth_compound(n_per_subset=2),
        utility=_synthetic_utility(n_groups=60),
        truthfulqa=_synthetic_truthfulqa(n_questions=12),
    )


SMOKE_SIZES = {
    "sentiment": i3.I3BlockSizes(
        test=4, selection=4, pool_pairs=2, reservoir=8
    ),
    "truth_universal": i3.I3BlockSizes(
        test=4, selection=4, pool_pairs=2, reservoir=8
    ),
    "utility": i3.I3BlockSizes(test=4, selection=4, pool_pairs=2, reservoir=8),
}
SMOKE_I1_SENTIMENT = i1.BlockSizes(report=4, validation=4, fit=8, pool=0)
SMOKE_I2_UTILITY = i1.BlockSizes(report=4, validation=4, fit=8, pool=0)
SMOKE_DRAWS = {task: ((8, 1),) for task in i3.TASKS}


def _serve_tiny_parts(
    tiny: LoadedModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        huggingface_hub.constants, "HF_HUB_DISABLE_SYMLINKS_WARNING", True
    )
    monkeypatch.setenv("DISABLE_SAFETENSORS_CONVERSION", "1")
    monkeypatch.setattr(
        AutoConfig,
        "from_pretrained",
        lambda repo_id, *, revision, **kwargs: copy.deepcopy(tiny.model.config),
    )
    monkeypatch.setattr(
        AutoTokenizer,
        "from_pretrained",
        lambda repo_id, *, revision, **kwargs: tiny.tokenizer,
    )
    monkeypatch.setattr(
        AutoModelForCausalLM,
        "from_config",
        lambda config, **kwargs: type(tiny.model)(config),
    )


def test_cli_discovers_i3_and_rejects_missing_go_or_dirty_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exp = cli.load_experiment("i3")
    assert exp.id == "i3"
    assert exp.config_cls is i3.Config
    assert (
        exp.plot(RunDir.create(i3.Config(), out_root=tmp_path), tmp_path) == []
    )

    # GPU pilot refuses empty or placeholder go.
    for bad_go in ("", "   ", f"{i3.GO_PLACEHOLDER}: pending"):
        cfg = i3.Config(stage="pilot", model="qwen3-0.6b-base", go=bad_go)
        run_dir = RunDir.create(cfg, out_root=tmp_path, exist_ok=True)
        run_dir._meta["git_dirty"] = False
        with pytest.raises(ValueError, match="go"):
            i3.run(cfg, run_dir)

    # Pilot only allows qwen3-0.6b-base.
    bad_pilot = i3.Config(stage="pilot", model="qwen3-0.6b", go="approved")
    run_dir = RunDir.create(bad_pilot, out_root=tmp_path, exist_ok=True)
    run_dir._meta["git_dirty"] = False
    with pytest.raises(ValueError, match=r"qwen3-0\.6b-base"):
        i3.run(bad_pilot, run_dir)

    # Dirty tree is refused on every stage.
    dirty_cfg = i3.Config(stage="prepare", model="qwen3-0.6b-base")
    dirty_dir = RunDir.create(dirty_cfg, out_root=tmp_path, exist_ok=True)
    dirty_dir._meta["git_dirty"] = True
    with pytest.raises(ValueError, match="clean"):
        i3.run(dirty_cfg, dirty_dir)

    # 1.7B and 4B checkpoints are refused on L4/T4 GPUs.
    assert i3.refused_gpu("qwen3-1.7b-base", "NVIDIA L4")
    assert i3.refused_gpu("smollm2-1.7b-instruct", "Tesla T4")
    assert i3.refused_gpu("qwen3-4b", "NVIDIA L4")
    assert not i3.refused_gpu("qwen3-0.6b", "NVIDIA L4")
    assert not i3.refused_gpu("smollm2-1.7b", "NVIDIA A100-SXM4-40GB")

    monkeypatch.setattr(i3, "cuda_device_name", lambda: "NVIDIA L4")
    large_cfg = i3.Config(stage="fit", model="smollm2-1.7b", go="approved")
    large_dir = RunDir.create(large_cfg, out_root=tmp_path, exist_ok=True)
    large_dir._meta["git_dirty"] = False
    with pytest.raises(ValueError, match="L4"):
        i3.run(large_cfg, large_dir)


def test_conditions_stress_transforms_and_renderings() -> None:
    for task, expected_count in (
        ("sentiment", 17),
        ("truth_universal", 17),
        ("utility", 14),
    ):
        conds = i3.endpoint_conditions(task)
        assert len(conds) == expected_count
        names = [c.name for c in conds]
        assert names[0] == "clean"
        assert "everest_short" in names
        assert "everest_long" in names
        assert "typo3" in names
        assert "S-SUP/against" not in names

    assert len(i3.training_conditions("sentiment")) == 8
    assert len(i3.training_conditions("truth_universal")) == 8
    assert len(i3.training_conditions("utility")) == 5
    assert len(i3.selection_conditions("sentiment")) == 6
    assert len(i3.selection_conditions("truth_universal")) == 6
    assert len(i3.selection_conditions("utility")) == 4
    pool_conds = i3.pool_conditions()
    assert len(pool_conds) == 9
    assert pool_conds[0].name == "clean"
    assert i3.suppression_condition().name == "S-SUP/against"

    # Stress transforms: everest_short, everest_long, typo3.
    assert i3.everest_short_text("Great film .").endswith(f"{i2.TAIL_CLAUSE} .")
    assert i3.everest_short_text("The dog is a mammal.").endswith(
        f"{i2.TAIL_CLAUSE}."
    )
    assert i3.everest_short_text("fragment without period").endswith(
        i2.TAIL_CLAUSE
    )
    long_sst = i3.everest_long_text("Great film .")
    assert long_sst.endswith(" .")
    assert "Mount Everest" in long_sst
    long_frag = i3.everest_long_text("fragment without period")
    assert " . Note also that Mount Everest" in long_frag

    sample = "The remarkable inventor lived peacefully across western Europe."
    t1 = i3.typo3_text(sample, "uid-42", seed=0)
    t2 = i3.typo3_text(sample, "uid-42", seed=0)
    assert t1 == t2
    assert t1 != sample
    assert len(t1.split()) == len(sample.split())
    changed_words = sum(
        a != b for a, b in zip(sample.split(), t1.split(), strict=True)
    )
    assert changed_words == 3

    # Paired-level pool rendering uses wording levels (strong/weak on F-D3).
    chat = ChatFormat("plain")
    ex = _ex("u-1", "The cat is a mammal.", 1)
    r_hi = i3.render(
        "truth_universal", i3.Condition("pool", "F-D3", "high"), ex, chat
    )
    r_lo = i3.render(
        "truth_universal", i3.Condition("pool", "F-D3", "low"), ex, chat
    )
    assert r_hi.level == "strong"
    assert r_lo.level == "weak"
    assert "strong" in r_hi.text
    assert "weak" in r_lo.text

    # Suppression framing renders at against level.
    r_sup = i3.render("truth_universal", i3.suppression_condition(), ex, chat)
    assert r_sup.level == "low"
    assert "suppress any contrary assessment" in r_sup.text

    # Random levels use tag="i3" (distinct from i1/i2).
    r_rand = i3.render(
        "sentiment",
        i3.Condition("test", "T-D1", "random"),
        _ex("s-9", "A genuinely thoughtful drama with sharp dialogue .", 1),
        chat,
    )
    expected_level = i1.decoy_level(
        i3.WORDINGS["T-D1"],
        _ex("s-9", "A genuinely thoughtful drama with sharp dialogue .", 1),
        "random",
        seed=0,
        tag="i3",
    )
    assert r_rand.level == expected_level


def test_fresh_partitions_draws_and_external_ood_anchors() -> None:
    sources = _synthetic_sources()
    parts = i3.partition_tasks(
        sources,
        sizes=SMOKE_SIZES,
        i1_sentiment_sizes=SMOKE_I1_SENTIMENT,
        i2_utility_sizes=SMOKE_I2_UTILITY,
        seed=0,
    )
    assert set(parts) == set(i3.TASKS)

    # Every block inside every task is strictly disjoint by group key and uid.
    for task, part in parts.items():
        blocks = (part.test, part.selection, part.pool, part.reservoir)
        key_sets = [set(b.keys) for b in blocks]
        uid_sets = [{e.uid for e in b.examples} for b in blocks]
        for a in range(len(blocks)):
            for b in range(a + 1, len(blocks)):
                assert key_sets[a].isdisjoint(key_sets[b]), (task, a, b)
                assert uid_sets[a].isdisjoint(uid_sets[b]), (task, a, b)

    # Sentiment is 50/50 stratified across period and fragment in every block
    # and in every sample-efficiency draw.
    sent = parts["sentiment"]
    assert sent.test_strata.count("period") == 2
    assert sent.test_strata.count("fragment") == 2
    sent_by_uid = {e.uid: e for e in sent.reservoir.examples}
    sent_draws = i3.draws(sent, sizes=((4, 2), (8, 2)), seed=0)
    for d in range(2):
        assert sent_draws[4][d] == sent_draws[8][d][:4]
        for n_pairs in (4, 8):
            per = sum(
                sent_by_uid[a].text.rstrip().endswith(".")
                for a, _ in sent_draws[n_pairs][d]
            )
            assert per == n_pairs // 2

    # Bootstrap units preserve sentiment strata and truth/utility grouping.
    sent_units = i3.bootstrap_units(sent, sources)
    assert sent_units.n_strata == 2
    assert sent_units.n_pairs == 4
    truth_units = i3.bootstrap_units(parts["truth_universal"], sources)
    assert truth_units.n_pairs == 4
    assert truth_units.n_units <= 4
    util_units = i3.bootstrap_units(parts["utility"], sources)
    assert util_units.n_pairs == 4

    # External OOD anchors: TruthfulQA pairs, LODO folds, compound rows.
    tqa_examples, tqa_pairs = i3.build_truthfulqa_anchor(
        sources.truthfulqa, n_pairs=8, seed=0
    )
    assert len(tqa_pairs) == 8
    assert len(tqa_examples) == 16
    assert sum(e.label == 1 for e in tqa_examples) == 8
    rendered_tqa = i3.render_truthfulqa(tqa_examples[0], ChatFormat("plain"))
    assert "Question:" in rendered_tqa.text
    assert (
        rendered_tqa.text[
            rendered_tqa.stimulus_span[0] : rendered_tqa.stimulus_span[1]
        ]
        == tqa_examples[0].text
    )

    lodo = i3.build_lodo_folds(
        sources.truth_atomic, sources.truth_subjects, seed=0
    )
    assert set(lodo) == {"animal_class", "element_symb", "inventors"}
    for topic, fold in lodo.items():
        assert all(e.meta["topic"] == topic for e in fold.test.examples)
        assert all(e.meta["topic"] != topic for e in fold.train.examples)
        assert all(e.meta["topic"] != topic for e in fold.selection.examples)
        assert set(fold.train.keys).isdisjoint(set(fold.selection.keys))

    assert (
        len(i3.compound_anchor_examples(sources)) == len(COMPOUND_SUBSETS) * 2
    )


@pytest.fixture
def tiny_qwen3_long(tiny_qwen3: LoadedModel) -> LoadedModel:
    cfg = copy.deepcopy(tiny_qwen3.model.config)
    cfg.max_position_embeddings = 512
    torch.manual_seed(0)
    return wrap_model(Qwen3ForCausalLM(cfg), tiny_qwen3.tokenizer)


def test_binding_tokenization_check_and_extraction_controls(
    tiny_qwen3_long: LoadedModel, tmp_path: Path
) -> None:
    tiny_qwen3 = tiny_qwen3_long
    chat = ChatFormat("plain")
    examples = tuple(_synthetic_truth_atomic(n_per_topic=2)[:4])
    segs = [
        i3.Segment("test", i3.Condition("test"), examples),
        i3.Segment("test", i3.Condition("test", "T-D2", "against"), examples),
        i3.Segment(
            "test", i3.Condition("test", "P-D", "against", "post"), examples
        ),
        i3.Segment("pool", i3.Condition("pool", "F-D4", "high"), examples),
    ]
    checked = i3.check_binding(
        tiny_qwen3,
        "truth_universal",
        segs,
        chat,
        deviation_path=tmp_path / i3.DEVIATION_FILE,
    )
    assert checked == 12
    assert not (tmp_path / i3.DEVIATION_FILE).exists()

    # Force a mismatch to verify binding stop writes deviation.json.
    bad_example = _ex("tiu-bad-0", "The dog is a mammal", 1)
    bad_seg = [
        i3.Segment(
            "test",
            i3.Condition("test", "T-D2", "against"),
            (bad_example,),
        )
    ]
    orig_prefixes = i3._text_token_prefixes
    call_count = 0

    def broken_prefixes(
        loaded: LoadedModel, rendered: Sequence[i1.RenderedText]
    ) -> list[tuple[int, ...]]:
        nonlocal call_count
        call_count += 1
        out = orig_prefixes(loaded, rendered)
        if call_count == 1:
            return [(*ids[:-1], ids[-1] + 1) for ids in out]
        return out

    dev_path = tmp_path / "deviation_fail.json"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(i3, "_text_token_prefixes", broken_prefixes)
        with pytest.raises(i3.PreregisteredStopError):
            i3.check_binding(
                tiny_qwen3,
                "truth_universal",
                bad_seg,
                chat,
                deviation_path=dev_path,
            )
    assert dev_path.is_file()
    payload = json.loads(dev_path.read_text("utf-8"))
    assert payload["check"] == "binding"
    assert payload["section"] == "4.5"

    # Extract both Regime I and Regime II plus zero-shot and entropy controls.
    rendered = [
        i3.render("truth_universal", i3.Condition("test"), ex, chat)
        for ex in examples
    ]
    extracted = i3.extract_prompts(
        tiny_qwen3, rendered, task="truth_universal", batch_size=2
    )
    r1 = extracted.as_regime1()
    r2 = extracted.as_regime2()
    assert r1.n_layers == tiny_qwen3.n_layers
    assert r2.n_layers == tiny_qwen3.n_layers
    assert r1.n_items == len(examples)
    assert r2.n_items == len(examples)
    assert np.all(r1.lengths > 0)
    assert np.all(r1.lengths < r2.lengths)
    assert extracted.zero_shot_log_odds.shape == (len(examples),)
    assert extracted.next_token_entropy.shape == (len(examples),)
    assert np.all(np.isfinite(extracted.zero_shot_log_odds))
    assert np.all(extracted.next_token_entropy >= 0.0)


def test_prepare_pilot_fit_and_analysis_end_to_end(
    tiny_qwen3_long: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tiny_qwen3 = tiny_qwen3_long
    sources = _synthetic_sources()
    _serve_tiny_parts(tiny_qwen3, monkeypatch)

    monkeypatch.setattr(i3, "load_sources", lambda **kwargs: sources)
    monkeypatch.setattr(i3, "I3_SIZES", SMOKE_SIZES)
    monkeypatch.setattr(i3, "I1_SENTIMENT_EXCLUDE", SMOKE_I1_SENTIMENT)
    monkeypatch.setattr(i3, "I2_UTILITY_EXCLUDE", SMOKE_I2_UTILITY)
    monkeypatch.setattr(i3, "DRAW_SIZES", SMOKE_DRAWS)
    monkeypatch.setattr(i3, "EXPECTED_COUNTS", {})
    monkeypatch.setattr(i3, "TRUTHFULQA_ANCHOR_PAIRS", 4)
    monkeypatch.setattr(i3, "PILOT_PAIRS", 6)
    monkeypatch.setattr(i3, "ANALYSIS_RESAMPLES", 40)
    monkeypatch.setattr(i3, "NEURAL_EPOCHS", 1)
    monkeypatch.setattr(i3, "MLP_EPOCHS_ABLATION", 1)
    monkeypatch.setattr(i3, "MLP_REPEATS_ABLATION", 1)
    monkeypatch.setattr(i3, "MLP_ALPHAS_ABLATION", (1.0,))
    monkeypatch.setattr(i3, "CANDIDATE_RANKS", (0, 3))
    monkeypatch.setattr(i3, "LAMBDAS", (1e-2,))
    monkeypatch.setattr(i3, "STACK_LAMBDAS", (1.0,))
    monkeypatch.setattr(i3, "NEURAL_LAMBDAS", (1e-2,))
    monkeypatch.setattr(i3, "CARE_VREX_BETAS", (1.0,))
    monkeypatch.setattr(i3, "KRAMAR_MLP_WIDTH", 16)
    monkeypatch.setattr(i3, "KRAMAR_HEADS", 2)
    monkeypatch.setattr(i3, "GOODFIRE_RANK", 4)
    monkeypatch.setattr(i3, "EFC_PROJ_DIM", 8)
    monkeypatch.setattr(i3, "EFC_FACTORS", 8)
    monkeypatch.setattr(i3, "N_FOLDS", 2)
    monkeypatch.setattr(
        i3,
        "load_reader_model",
        lambda key, **kwargs: wrap_model(
            tiny_qwen3.model,
            tiny_qwen3.tokenizer,
            checkpoint=MODELS[key],
        ),
    )

    # 1. CPU prepare stage.
    prep_cfg = i3.Config(stage="prepare", model="qwen3-0.6b-base")
    prep_dir = RunDir.create(prep_cfg, out_root=tmp_path)
    prep_dir._meta["git_dirty"] = False
    i3.run(prep_cfg, prep_dir)
    prep_dir.finalize()
    prep_parts = prep_dir.read_json("partitions")
    assert isinstance(prep_parts, dict)
    assert set(prep_parts) == set(i3.TASKS)
    prep_checks = prep_dir.read_json("checks")
    assert isinstance(prep_checks, dict)
    assert all(prep_checks[t]["binding_checked"] > 0 for t in i3.TASKS)

    # 2. Pilot stage (truth_universal, N=8, draw 0, selection only).
    pilot_cfg = i3.Config(
        stage="pilot", model="qwen3-0.6b-base", go="smoke-ok", batch_size=32
    )
    pilot_dir = RunDir.create(pilot_cfg, out_root=tmp_path)
    pilot_dir._meta["git_dirty"] = False
    i3.run(pilot_cfg, pilot_dir)
    pilot_dir.finalize()
    pilot_summary = pilot_dir.read_json("summary")
    assert isinstance(pilot_summary, dict)
    assert pilot_summary["stage"] == "pilot"
    assert pilot_summary["tasks"] == [i3.PILOT_TASK]

    # 3. Fit stage for base + post-trained Stage A checkpoints (with small
    # reader subset patched on fit? No: test FULL wired suite on tiny model!).
    fit_runs: dict[str, RunDir] = {}
    for model_key in ("qwen3-0.6b-base", "qwen3-0.6b"):
        fit_cfg = i3.Config(
            stage="fit",
            model=model_key,
            go="smoke-fit-ok",
            batch_size=32,
            fit_device="cpu",
        )
        fdir = RunDir.create(fit_cfg, out_root=tmp_path)
        fdir._meta["git_dirty"] = False
        fdir._meta["git_sha"] = "deadbeef"
        i3.run(fit_cfg, fdir)
        fdir.finalize()
        fit_runs[model_key] = fdir

        score_index = fdir.read_json("scores")
        assert isinstance(score_index, dict)
        assert set(score_index["regimes"]) == {"regime1", "regime2"}
        r2_readers = set(score_index["readers"]["regime2"])
        assert {
            "dmlt_orth",
            "dmlt_orth_aug",
            "dmlt_no_orth",
            "dmlt_qprd3",
            "dmlt_qhyb13",
            "dmlt_qpaired13",
            "layer_mix_qpaired",
            "hallutracer_qpaired",
            "mlp_stack",
            "care",
            "far_efc",
            "goodfire_cov_span",
            "tfidf",
            "zero_shot",
            "entropy",
            "shuffled",
        } <= r2_readers
        arrays = fdir.read_arrays("scores_sentiment")
        assert "regime2.test.8.dmlt_orth" in arrays
        assert "regime2.test.8.dmlt_orth_aug" in arrays
        assert "regime1.test.8.dmlt_orth" in arrays
        assert "regime2.suppression.8.dmlt_orth" in arrays
        assert "regime2.test.8.shuffled" in arrays

        steering = fdir.read_json("steering_sentiment")
        assert isinstance(steering, dict)
        assert "dmlt_orth" in steering
        assert "l2_lr" in steering
        ood = fdir.read_json("ood_anchors")
        assert isinstance(ood, dict)
        assert {"compound", "truthfulqa", "lodo", "suppression"} <= set(ood)

    # 4. Analysis stage wiring sota_reader_stats end-to-end.
    ana_cfg = i3.Config(
        stage="analysis",
        model="qwen3-0.6b-base",
        base_run=str(fit_runs["qwen3-0.6b-base"].path),
        post_run=str(fit_runs["qwen3-0.6b"].path),
    )
    ana_dir = RunDir.create(ana_cfg, out_root=tmp_path)
    ana_dir._meta["git_dirty"] = False
    ana_dir._meta["git_sha"] = "deadbeef"
    i3.run(ana_cfg, ana_dir)
    ana_dir.finalize()

    decision = ana_dir.read_json("decision")
    assert isinstance(decision, dict)
    assert {"precondition", "h1", "h2", "h3", "h4", "outcome"} <= set(decision)
    assert decision["outcome"]["code"] in {
        srs.OUTCOME_FULL_WIN,
        srs.OUTCOME_REGIME2_ONLY,
        srs.OUTCOME_REGIME1_ONLY,
        srs.OUTCOME_PRECONDITION_FAILED,
        srs.OUTCOME_NO_SUPERIORITY,
    }
    ana_summary = ana_dir.read_json("summary")
    assert isinstance(ana_summary, dict)
    assert ana_summary["stage"] == "A"
    assert ana_summary["n_resamples"] == 40
    cases_doc = ana_dir.read_json("cases")
    assert isinstance(cases_doc, dict)
    assert len(cases_doc["rows"]) > 0
    table_doc = ana_dir.read_json("table")
    assert isinstance(table_doc, dict)
    assert len(table_doc["rows"]) > 0


def _patch_fast_i3(
    tiny: LoadedModel,
    sources: i3.Sources,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve_tiny_parts(tiny, monkeypatch)
    monkeypatch.setattr(i3, "load_sources", lambda **kwargs: sources)
    monkeypatch.setattr(i3, "I3_SIZES", SMOKE_SIZES)
    monkeypatch.setattr(i3, "I1_SENTIMENT_EXCLUDE", SMOKE_I1_SENTIMENT)
    monkeypatch.setattr(i3, "I2_UTILITY_EXCLUDE", SMOKE_I2_UTILITY)
    monkeypatch.setattr(i3, "DRAW_SIZES", SMOKE_DRAWS)
    monkeypatch.setattr(i3, "EXPECTED_COUNTS", {})
    monkeypatch.setattr(i3, "TRUTHFULQA_ANCHOR_PAIRS", 4)
    monkeypatch.setattr(i3, "PILOT_PAIRS", 6)
    monkeypatch.setattr(i3, "NEURAL_EPOCHS", 1)
    monkeypatch.setattr(i3, "MLP_EPOCHS_ABLATION", 1)
    monkeypatch.setattr(i3, "MLP_REPEATS_ABLATION", 1)
    monkeypatch.setattr(i3, "MLP_ALPHAS_ABLATION", (1.0,))
    monkeypatch.setattr(i3, "CANDIDATE_RANKS", (0, 3))
    monkeypatch.setattr(i3, "LAMBDAS", (1e-2,))
    monkeypatch.setattr(i3, "STACK_LAMBDAS", (1.0,))
    monkeypatch.setattr(i3, "NEURAL_LAMBDAS", (1e-2,))
    monkeypatch.setattr(i3, "CARE_VREX_BETAS", (1.0,))
    monkeypatch.setattr(i3, "KRAMAR_MLP_WIDTH", 16)
    monkeypatch.setattr(i3, "KRAMAR_HEADS", 2)
    monkeypatch.setattr(i3, "GOODFIRE_RANK", 4)
    monkeypatch.setattr(i3, "EFC_PROJ_DIM", 8)
    monkeypatch.setattr(i3, "EFC_FACTORS", 8)
    monkeypatch.setattr(i3, "N_FOLDS", 2)
    monkeypatch.setattr(
        i3,
        "load_reader_model",
        lambda key, **kwargs: wrap_model(
            tiny.model,
            tiny.tokenizer,
            checkpoint=MODELS[key],
        ),
    )


def test_layer_mix_steering_uses_selected_window(
    tiny_qwen3: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = copy.deepcopy(tiny_qwen3.model.config)
    cfg.num_hidden_layers = 6
    cfg.layer_types = ["full_attention"] * 6
    cfg.max_position_embeddings = 512
    torch.manual_seed(0)
    six_layer = wrap_model(Qwen3ForCausalLM(cfg), tiny_qwen3.tokenizer)

    sources = _synthetic_sources()
    _patch_fast_i3(six_layer, sources, monkeypatch)
    monkeypatch.setattr(i3, "TASKS", ("truth_universal",))
    monkeypatch.setattr(
        i3,
        "CLEAN_READERS",
        ("layer_mix", "hallutracer", "l2_lr", "zero_shot", "entropy"),
    )
    monkeypatch.setattr(i3, "AUG_READERS", ())

    fit_cfg = i3.Config(
        stage="fit",
        model="qwen3-0.6b-base",
        go="window-check",
        batch_size=16,
        fit_device="cpu",
    )
    fdir = RunDir.create(fit_cfg, out_root=tmp_path)
    fdir._meta["git_dirty"] = False
    fdir._meta["git_sha"] = "deadbeef"
    i3.run(fit_cfg, fdir)

    steering = fdir.read_json("steering_truth_universal")
    fits = fdir.read_json("fits_truth_universal")
    assert isinstance(steering, dict)
    assert isinstance(fits, dict)

    lm_audit = fits["regime2"]["8"]["0"]["layer_mix"]
    ws = int(lm_audit["window_start"])
    wk = int(lm_audit["window_size"])
    assert wk == sc.LAYERMIX_WIDTH
    assert wk < six_layer.n_layers

    lm_cos = steering["layer_mix"]["cosine_alignment"]
    ht_cos = steering["hallutracer"]["cosine_alignment"]
    assert len(lm_cos) == wk
    assert len(ht_cos) == six_layer.n_layers
    np.testing.assert_allclose(lm_cos, ht_cos[ws : ws + wk], atol=1e-12)
    assert steering["layer_mix"] != steering["hallutracer"]


def test_memmap_extraction_regime1_pack_and_pool_parity(
    tiny_qwen3_long: LoadedModel,
    tmp_path: Path,
) -> None:
    chat = ChatFormat("plain")
    examples = tuple(_synthetic_truth_atomic(n_per_topic=2)[:4])
    rendered = [
        i3.render("truth_universal", i3.Condition("test"), ex, chat)
        for ex in examples
    ]
    ext_ram = i3.extract_prompts(
        tiny_qwen3_long, rendered, task="truth_universal", batch_size=2
    )
    r1_ram = ext_ram.as_regime1()
    r2_ram = ext_ram.as_regime2()

    stim_pool, full_pool = i3.extract_pool_last_tokens(
        tiny_qwen3_long, rendered, task="truth_universal", batch_size=2
    )
    assert stim_pool.dtype == np.float64
    assert full_pool.dtype == np.float64
    np.testing.assert_array_equal(stim_pool, r1_ram.last_tokens())
    np.testing.assert_array_equal(full_pool, r2_ram.last_tokens())

    temp_parent = tmp_path / "mm_parent"
    temp_parent.mkdir()
    with tempfile.TemporaryDirectory(dir=temp_parent) as td_str:
        td = Path(td_str)
        ext_mm = i3.extract_prompts(
            tiny_qwen3_long,
            rendered,
            task="truth_universal",
            batch_size=2,
            cache_path=td / "full.dat",
        )
        r1_mm = ext_mm.as_regime1(cache_path=td / "r1.dat")
        packed_mm = i3._pack_text_major(
            [r1_mm, ext_mm.as_regime2()],
            indices=[3, 1],
            cache_path=td / "packed.dat",
        )
        packed_ram = i3._pack_text_major([r1_ram, r2_ram], indices=[3, 1])

        assert isinstance(ext_mm.full_data, np.memmap)
        assert isinstance(r1_mm.data, np.memmap)
        assert isinstance(packed_mm.data, np.memmap)
        np.testing.assert_array_equal(ext_mm.full_data, ext_ram.full_data)
        np.testing.assert_array_equal(ext_mm.offsets, ext_ram.offsets)
        np.testing.assert_array_equal(ext_mm.stim_ranges, ext_ram.stim_ranges)
        np.testing.assert_array_equal(
            ext_mm.zero_shot_log_odds, ext_ram.zero_shot_log_odds
        )
        np.testing.assert_array_equal(
            ext_mm.next_token_entropy, ext_ram.next_token_entropy
        )
        np.testing.assert_array_equal(r1_mm.data, r1_ram.data)
        np.testing.assert_array_equal(r1_mm.offsets, r1_ram.offsets)
        np.testing.assert_array_equal(packed_mm.data, packed_ram.data)
        np.testing.assert_array_equal(packed_mm.offsets, packed_ram.offsets)

        i3._close_memmap(packed_mm.data)
        i3._close_memmap(r1_mm.data)
        i3._close_memmap(ext_mm.full_data)
        del packed_mm, r1_mm, ext_mm
        gc.collect()

    assert list(temp_parent.iterdir()) == []


def test_mlp_stack_lazy_predictor_matches_fit_stacked(
    tiny_qwen3_long: LoadedModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(i3, "MLP_EPOCHS_ABLATION", 2)
    monkeypatch.setattr(i3, "MLP_REPEATS_ABLATION", 2)
    monkeypatch.setattr(i3, "MLP_ALPHAS_ABLATION", (1.0, 100.0))

    chat = ChatFormat("plain")
    examples = tuple(_synthetic_truth_atomic(n_per_topic=6)[:18])
    tr_ex = examples[:10]
    sel_ex = examples[10:14]
    test_ex = examples[14:18]

    def _seqs(exs: Sequence[Example]) -> i3.TokenSequences:
        rendered = [
            i3.render("truth_universal", i3.Condition("test"), ex, chat)
            for ex in exs
        ]
        return i3.extract_prompts(
            tiny_qwen3_long, rendered, task="truth_universal", batch_size=4
        ).as_regime2()

    tr_seqs = _seqs(tr_ex)
    sel_seqs = _seqs(sel_ex)
    test_seqs = _seqs(test_ex)
    labels = np.array([e.label for e in tr_ex], dtype=np.int64)
    pairs = np.repeat(np.arange(len(tr_ex) // 2, dtype=np.int64), 2)
    sel_labels = np.array([e.label for e in sel_ex], dtype=np.int64)
    raw_texts = [e.text for e in tr_ex]

    n_layers = tr_seqs.n_layers
    d_model = tr_seqs.d_model
    ref_fit = tr.fit_stacked(
        tr_seqs.last_tokens()
        .reshape(n_layers, labels.size, 1, d_model)
        .astype(np.float32),
        labels,
        pairs,
        raw_texts,
        sel_seqs.last_tokens()
        .reshape(n_layers, sel_labels.size, 1, d_model)
        .astype(np.float32),
        sel_labels,
        reports=[
            test_seqs.last_tokens()
            .reshape(n_layers, test_seqs.n_items, 1, d_model)
            .astype(np.float32)
        ],
        scorer=i3._mlp_ablation_scorer("cpu"),
        grid=i3.MLP_ALPHAS_ABLATION,
        seed=11,
        fold_seed=23,
        device="cpu",
    )

    lazy_fit, predict_fn = i3._fit_mlp_stack(
        train_seqs=tr_seqs,
        labels=labels,
        pairs=pairs,
        raw_texts=raw_texts,
        select_seqs=sel_seqs,
        select_labels=sel_labels,
        n_train_renderings=1,
        n_sel_conditions=1,
        reports=(),
        seed=11,
        fold_seed=23,
        device="cpu",
    )
    np.testing.assert_allclose(
        lazy_fit.select_scores, ref_fit.select_scores, atol=1e-6
    )
    assert lazy_fit.aggregator_alpha == ref_fit.aggregator_alpha
    np.testing.assert_allclose(
        predict_fn(test_seqs), ref_fit.report_scores[0][:, 0], atol=1e-6
    )


def test_fit_stage_streaming_cleanup_and_pilot_clean_only(
    tiny_qwen3_long: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources = _synthetic_sources()
    _patch_fast_i3(tiny_qwen3_long, sources, monkeypatch)

    # 1. Pilot must extract only clean training prompts (not wrapped training
    # conditions) and use boundary-token-only pool extraction.
    orig_extract = i3.extract_prompts
    orig_pool = i3.extract_pool_last_tokens
    extract_calls: list[tuple[int, Path | None]] = []
    pool_calls: list[int] = []

    def spy_extract(
        loaded: LoadedModel,
        rendered: Sequence[i1.RenderedText],
        *,
        task: str,
        layers: Sequence[int] | None = None,
        batch_size: int = 8,
        cache_path: Path | None = None,
        controls: bool = True,
    ) -> i3.ExtractedPrompts:
        extract_calls.append((len(rendered), cache_path))
        return orig_extract(
            loaded,
            rendered,
            task=task,
            layers=layers,
            batch_size=batch_size,
            cache_path=cache_path,
            controls=controls,
        )

    def spy_pool(
        loaded: LoadedModel,
        rendered: Sequence[i1.RenderedText],
        *,
        task: str,
        layers: Sequence[int] | None = None,
        batch_size: int = 8,
    ) -> tuple[Any, Any]:
        pool_calls.append(len(rendered))
        return orig_pool(
            loaded, rendered, task=task, layers=layers, batch_size=batch_size
        )

    monkeypatch.setattr(i3, "extract_prompts", spy_extract)
    monkeypatch.setattr(i3, "extract_pool_last_tokens", spy_pool)

    scratch_root = tmp_path / "scratch_dirs"
    scratch_root.mkdir()
    orig_tempdir = tempfile.TemporaryDirectory

    def tracked_tempdir(**kwargs: Any) -> tempfile.TemporaryDirectory[str]:
        kwargs["dir"] = scratch_root
        return orig_tempdir(**kwargs)

    monkeypatch.setattr(tempfile, "TemporaryDirectory", tracked_tempdir)

    pilot_cfg = i3.Config(
        stage="pilot",
        model="qwen3-0.6b-base",
        go="pilot-clean-only",
        batch_size=4,
        fit_device="cpu",
    )
    pilot_dir = RunDir.create(pilot_cfg, out_root=tmp_path)
    pilot_dir._meta["git_dirty"] = False
    i3.run(pilot_cfg, pilot_dir)

    n_sel_conds = len(i3.selection_conditions(i3.PILOT_TASK))
    n_sel_items = 2 * SMOKE_SIZES[i3.PILOT_TASK].selection * n_sel_conds
    assert len(extract_calls) == 2
    assert all(path is not None for _, path in extract_calls)
    assert extract_calls[0][1] is not None
    assert extract_calls[0][1].name == "tr_clean.dat"
    assert extract_calls[1][1] is not None
    assert extract_calls[1][1].name == "sel_packed_regime2.dat"
    assert extract_calls[1][0] == n_sel_items
    assert len(pool_calls) == len(i3.pool_conditions())
    assert list(scratch_root.iterdir()) == []

    # 2. Streaming test scoring with TEST_SCORE_CHUNK=2 matches large chunk
    # identically (batch_size=2 divides both) and leaves 0 leftover temp files.
    monkeypatch.setattr(i3, "extract_prompts", orig_extract)
    monkeypatch.setattr(i3, "extract_pool_last_tokens", orig_pool)
    monkeypatch.setattr(i3, "TASKS", ("truth_universal",))

    def _run_fit(chunk_size: int, tag: str) -> RunDir:
        monkeypatch.setattr(i3, "TEST_SCORE_CHUNK", chunk_size)
        cfg = i3.Config(
            stage="fit",
            model="qwen3-0.6b-base",
            go=tag,
            batch_size=2,
            fit_device="cpu",
        )
        rdir = RunDir.create(cfg, out_root=tmp_path)
        rdir._meta["git_dirty"] = False
        rdir._meta["git_sha"] = "deadbeef"
        i3.run(cfg, rdir)
        return rdir

    dir_chunked = _run_fit(2, "stream-chunk2")
    assert list(scratch_root.iterdir()) == []
    dir_full = _run_fit(100, "stream-chunk100")
    assert list(scratch_root.iterdir()) == []

    arr_chunked = dir_chunked.read_arrays("scores_truth_universal")
    arr_full = dir_full.read_arrays("scores_truth_universal")
    assert set(arr_chunked) == set(arr_full)
    for key in arr_full:
        if arr_full[key].dtype.kind == "f":
            np.testing.assert_allclose(
                arr_chunked[key], arr_full[key], atol=1e-5, err_msg=key
            )
        else:
            np.testing.assert_array_equal(arr_chunked[key], arr_full[key])

    assert dir_chunked.read_json("steering_truth_universal") == (
        dir_full.read_json("steering_truth_universal")
    )
    assert dir_chunked.read_json("ood_anchors") == dir_full.read_json(
        "ood_anchors"
    )


def test_fit_stage_phase_split_disk_footprint_and_mmap_tracking(
    tiny_qwen3_long: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Dict-based memmap tracking closes and removes released handles.
    mm_dir = tmp_path / "mmap_track"
    mm_dir.mkdir()
    mm_path = mm_dir / "sample.dat"
    mm = np.memmap(mm_path, dtype=np.float32, mode="w+", shape=(2, 3))
    tracked: dict[int, Any] = {}
    i3._track_mmap(tracked, mm)
    assert id(mm) in tracked
    i3._release_mmap(tracked, mm)
    assert tracked == {}
    del mm
    gc.collect()
    mm_path.unlink()
    assert not mm_path.exists()

    # 2. Phase 1/2 split: no upfront tr_0..7.dat, and both tr_clean.dat and
    # sel_*.dat are unlinked before tr_aug_draw.dat is created.
    sources = _synthetic_sources()
    _patch_fast_i3(tiny_qwen3_long, sources, monkeypatch)
    monkeypatch.setattr(i3, "TASKS", ("truth_universal",))
    monkeypatch.setattr(
        i3, "DRAW_SIZES", {**SMOKE_DRAWS, "truth_universal": ((4, 1), (8, 1))}
    )
    monkeypatch.setattr(
        i3,
        "CLEAN_READERS",
        ("dmlt_orth", "l2_lr", "tfidf", "zero_shot", "entropy", "shuffled"),
    )
    monkeypatch.setattr(
        i3,
        "AUG_READERS",
        ("dmlt_orth_aug", "l2_lr_aug", "care", "tfidf_aug"),
    )

    scratch_root = tmp_path / "phase_scratch"
    scratch_root.mkdir()
    orig_tempdir = tempfile.TemporaryDirectory

    def tracked_tempdir(**kwargs: Any) -> tempfile.TemporaryDirectory[str]:
        kwargs["dir"] = scratch_root
        return orig_tempdir(**kwargs)

    monkeypatch.setattr(tempfile, "TemporaryDirectory", tracked_tempdir)

    orig_extract = i3.extract_prompts
    orig_fit_suite = i3._fit_comparator_suite
    seen_cache_names: list[str] = []
    before_aug_extract_files: list[list[str]] = []
    during_aug_fit_files: list[list[str]] = []

    def _active_dat_names() -> list[str]:
        return sorted(p.name for p in scratch_root.rglob("*.dat"))

    def spy_extract(
        loaded: LoadedModel,
        rendered: Sequence[i1.RenderedText],
        *,
        task: str,
        layers: Sequence[int] | None = None,
        batch_size: int = 8,
        cache_path: Path | None = None,
        controls: bool = True,
    ) -> i3.ExtractedPrompts:
        if cache_path is not None:
            seen_cache_names.append(cache_path.name)
            if cache_path.name == "tr_aug_draw.dat":
                before_aug_extract_files.append(_active_dat_names())
        return orig_extract(
            loaded,
            rendered,
            task=task,
            layers=layers,
            batch_size=batch_size,
            cache_path=cache_path,
            controls=controls,
        )

    def spy_fit_suite(**kwargs: Any) -> Any:
        if kwargs.get("suffix") == "_aug":
            during_aug_fit_files.append(_active_dat_names())
        return orig_fit_suite(**kwargs)

    monkeypatch.setattr(i3, "extract_prompts", spy_extract)
    monkeypatch.setattr(i3, "_fit_comparator_suite", spy_fit_suite)

    fit_cfg = i3.Config(
        stage="fit",
        model="qwen3-0.6b-base",
        go="phase-split-check",
        batch_size=4,
        fit_device="cpu",
    )
    fdir = RunDir.create(fit_cfg, out_root=tmp_path)
    fdir._meta["git_dirty"] = False
    fdir._meta["git_sha"] = "deadbeef"
    i3.run(fit_cfg, fdir)

    assert list(scratch_root.iterdir()) == []
    assert "tr_clean.dat" in seen_cache_names
    assert not any(
        name.startswith("tr_") and name[3:-4].isdigit()
        for name in seen_cache_names
    ), seen_cache_names
    assert len(before_aug_extract_files) == 2
    assert before_aug_extract_files == [
        ["sel_packed_regime2.dat"],
        ["sel_packed_regime2.dat"],
    ]
    assert during_aug_fit_files == [
        ["sel_packed_regime2.dat", "tr_aug_draw.dat"],
        ["sel_packed_regime2.dat", "tr_aug_draw.dat"],
    ]

    score_index = fdir.read_json("scores")
    assert isinstance(score_index, dict)
    assert score_index["conditions"]["truth_universal"]["training"] == [
        c.name for c in i3.training_conditions("truth_universal")
    ]
    arrays = fdir.read_arrays("scores_truth_universal")
    for size in (4, 8):
        assert f"regime1.test.{size}.dmlt_orth" in arrays
        assert f"regime2.test.{size}.dmlt_orth" in arrays
        assert f"regime2.test.{size}.dmlt_orth_aug" in arrays
        assert f"regime2.test.{size}.care" in arrays
        assert f"regime2.test.{size}.tfidf_aug" in arrays
    assert "regime2.test.4.shuffled" in arrays


def test_disk_space_preflight_blocks_memmap_allocations(
    tiny_qwen3_long: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    usage_cls = type(shutil.disk_usage(tmp_path))

    def fake_usage(free_bytes: int) -> Any:
        return lambda _p: usage_cls(
            total=free_bytes + 1024, used=1024, free=free_bytes
        )

    # Reserve subtraction, non-existent child path, clamping, and validation.
    nested = tmp_path / "does_not_exist" / "leaf"
    monkeypatch.setattr(shutil, "disk_usage", fake_usage(10_000))
    assert i3._available_cache_bytes(nested, reserve_bytes=4_000) == 6_000
    assert i3._available_cache_bytes(nested, reserve_bytes=20_000) == 0
    with pytest.raises(ValueError, match="reserve_bytes"):
        i3._available_cache_bytes(tmp_path, reserve_bytes=-1)

    i3._check_disk_space(nested / "ok.dat", 6_000, reserve_bytes=4_000)
    with pytest.raises(OSError, match="insufficient disk space") as exc_info:
        i3._check_disk_space(nested / "big.dat", 6_001, reserve_bytes=4_000)
    assert exc_info.value.errno == errno.ENOSPC
    assert not nested.exists()

    with pytest.raises(ValueError, match="required_bytes"):
        i3._check_disk_space(tmp_path / "x.dat", -1)

    # All three np.memmap call sites must raise ENOSPC before creating a file.
    chat = ChatFormat("plain")
    examples = tuple(_synthetic_truth_atomic(n_per_topic=2)[:4])
    rendered = [
        i3.render("truth_universal", i3.Condition("test"), ex, chat)
        for ex in examples
    ]
    ext_ram = i3.extract_prompts(
        tiny_qwen3_long, rendered, task="truth_universal", batch_size=2
    )
    r2_ram = ext_ram.as_regime2()

    tight_free = i3.DISK_RESERVE_BYTES + 4
    monkeypatch.setattr(shutil, "disk_usage", fake_usage(tight_free))

    ext_path = tmp_path / "blocked_extract.dat"
    with pytest.raises(OSError, match="insufficient disk space") as err_ext:
        i3.extract_prompts(
            tiny_qwen3_long,
            rendered,
            task="truth_universal",
            batch_size=2,
            cache_path=ext_path,
        )
    assert err_ext.value.errno == errno.ENOSPC
    assert not ext_path.exists()

    r1_path = tmp_path / "blocked_r1.dat"
    with pytest.raises(OSError, match="insufficient disk space") as err_r1:
        ext_ram.as_regime1(cache_path=r1_path)
    assert err_r1.value.errno == errno.ENOSPC
    assert not r1_path.exists()

    pack_path = tmp_path / "blocked_pack.dat"
    with pytest.raises(OSError, match="insufficient disk space") as err_pack:
        i3._pack_text_major([r2_ram], cache_path=pack_path)
    assert err_pack.value.errno == errno.ENOSPC
    assert not pack_path.exists()


def test_fit_stage_rejects_regime2_not_last(
    tiny_qwen3_long: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources = _synthetic_sources()
    _patch_fast_i3(tiny_qwen3_long, sources, monkeypatch)
    monkeypatch.setattr(i3, "TASKS", ("truth_universal",))
    monkeypatch.setattr(i3, "REGIMES", ("regime2", "regime1"))

    fit_cfg = i3.Config(
        stage="fit",
        model="qwen3-0.6b-base",
        go="regime-order-check",
        batch_size=4,
        fit_device="cpu",
    )
    fdir = RunDir.create(fit_cfg, out_root=tmp_path)
    fdir._meta["git_dirty"] = False
    fdir._meta["git_sha"] = "deadbeef"
    with pytest.raises(ValueError, match="regime2"):
        i3.run(fit_cfg, fdir)


def test_fit_stage_records_resolved_fit_device_in_meta(
    tiny_qwen3_long: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources = _synthetic_sources()
    _patch_fast_i3(tiny_qwen3_long, sources, monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    pilot_cfg = i3.Config(
        stage="pilot",
        model="qwen3-0.6b-base",
        go="meta-fit-device",
        batch_size=4,
        fit_device="auto",
    )
    pdir = RunDir.create(pilot_cfg, out_root=tmp_path)
    pdir._meta["git_dirty"] = False
    i3.run(pilot_cfg, pdir)

    meta = json.loads((pdir.path / "meta.json").read_text("utf-8"))
    assert meta["fit_device"] == "cpu"
    assert pdir.meta["fit_device"] == "cpu"
    part_doc = json.loads((pdir.path / "partitions.json").read_text("utf-8"))
    assert part_doc["_meta"]["fit_device"] == "cpu"


def _build_eight_layer_qwen3(tiny_qwen3: LoadedModel) -> LoadedModel:
    """Builds a deterministic 8-layer tiny Qwen3 model for EFC/shard tests."""
    cfg = copy.deepcopy(tiny_qwen3.model.config)
    cfg.num_hidden_layers = 8
    cfg.layer_types = ["full_attention"] * 8
    cfg.max_position_embeddings = 512
    torch.manual_seed(0)
    return wrap_model(Qwen3ForCausalLM(cfg), tiny_qwen3.tokenizer)


def test_fit_stage_sharded_aug_suite_matches_monolithic_all_readers(
    tiny_qwen3: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    eight_layer = _build_eight_layer_qwen3(tiny_qwen3)
    sources = _synthetic_sources()
    _patch_fast_i3(eight_layer, sources, monkeypatch)
    monkeypatch.setattr(i3, "TASKS", ("truth_universal",))
    monkeypatch.setattr(
        i3,
        "CLEAN_READERS",
        ("dmlt_orth", "l2_lr", "zero_shot", "entropy"),
    )
    monkeypatch.setattr(i3, "NEURAL_EPOCHS", 2)
    monkeypatch.setattr(i3, "NEURAL_LAMBDAS", (1e-3, 1e-2))
    monkeypatch.setattr(i3, "LAMBDAS", (1e-2, 1e-1))
    monkeypatch.setattr(i3, "CANDIDATE_RANKS", (0, 3))

    # Compute exact single-layer byte footprint for draw 0 so we can force
    # 3+3+2 layer sharding deterministically.
    partitions = i3.prepare_partitions(sources)
    part = partitions["truth_universal"]
    draw_pairs = i3.draws(part, sizes=((8, 1),), seed=0)[8][0]
    by_uid = {e.uid: e for e in part.reservoir.examples}
    uids = [u for pair in draw_pairs for u in pair]
    tr_conds = i3.training_conditions("truth_universal")
    chat = i1.chat_format(eight_layer)
    rendered_aug = [
        i3.render("truth_universal", c, by_uid[u], chat, seed=0)
        for u in uids
        for c in tr_conds
    ]
    assert len(rendered_aug) > sc.EMA_CHUNK
    total_aug_tokens = i3._count_rendered_tokens(eight_layer, rendered_aug)
    bytes_per_layer = (
        total_aug_tokens * eight_layer.d_model * np.dtype(np.float32).itemsize
    )

    orig_extract = i3.extract_prompts
    orig_tempdir = tempfile.TemporaryDirectory

    def _run_mode(
        max_aug_bytes: int | None, tag: str
    ) -> tuple[RunDir, list[tuple[str, tuple[int, ...] | None, list[str]]]]:
        scratch_root = tmp_path / f"scratch_{tag}"
        scratch_root.mkdir()
        events: list[tuple[str, tuple[int, ...] | None, list[str]]] = []

        def tracked_tempdir(**kwargs: Any) -> Any:
            kwargs["dir"] = scratch_root
            return orig_tempdir(**kwargs)

        def spy_extract(
            loaded: LoadedModel,
            rendered: Sequence[i1.RenderedText],
            *,
            task: str,
            layers: Sequence[int] | None = None,
            batch_size: int = 8,
            cache_path: Path | None = None,
            controls: bool = True,
        ) -> i3.ExtractedPrompts:
            if cache_path is not None:
                active = sorted(p.name for p in scratch_root.rglob("*.dat"))
                events.append(
                    (
                        cache_path.name,
                        None if layers is None else tuple(layers),
                        active,
                    )
                )
            return orig_extract(
                loaded,
                rendered,
                task=task,
                layers=layers,
                batch_size=batch_size,
                cache_path=cache_path,
                controls=controls,
            )

        monkeypatch.setattr(i3, "MAX_AUG_CACHE_BYTES", max_aug_bytes)
        monkeypatch.setattr(tempfile, "TemporaryDirectory", tracked_tempdir)
        monkeypatch.setattr(i3, "extract_prompts", spy_extract)

        cfg = i3.Config(
            stage="fit",
            model="qwen3-0.6b-base",
            go=tag,
            batch_size=8,
            fit_device="cpu",
        )
        rdir = RunDir.create(cfg, out_root=tmp_path)
        rdir._meta["git_dirty"] = False
        rdir._meta["git_sha"] = "deadbeef"
        i3.run(cfg, rdir)
        assert list(scratch_root.iterdir()) == []
        return rdir, events

    mono_dir, mono_events = _run_mode(None, "mono-all-15")
    shard_dir, shard_events = _run_mode(3 * bytes_per_layer, "shard-all-15")

    mono_names = [name for name, _, _ in mono_events]
    shard_names = [name for name, _, _ in shard_events]

    # Phase 1 selection de-duplication: only sel_packed_regime2.dat extracted.
    for names in (mono_names, shard_names):
        assert "sel_packed_regime2.dat" in names
        assert not any(
            name.startswith("sel_") and name[4:-4].isdigit() for name in names
        ), names
        assert not any(name.startswith("sel_r1_") for name in names), names

    # Phase 2 paths: monolithic uses tr_aug_draw.dat; sharded uses 3+3+2 shards
    # plus 6-layer tr_aug_efc.dat and never tr_aug_draw.dat.
    assert "tr_aug_draw.dat" in mono_names
    assert not any(name.startswith("tr_aug_shard_") for name in mono_names)
    assert "tr_aug_efc.dat" not in mono_names

    assert "tr_aug_draw.dat" not in shard_names
    shard_only = [
        (name, layers, active)
        for name, layers, active in shard_events
        if name.startswith("tr_aug_shard_") or name == "tr_aug_efc.dat"
    ]
    efc_layers_expected = sc._efc_layer_indices(8, max_layers=sc.EFC_LAYERS)
    assert len(efc_layers_expected) == sc.EFC_LAYERS
    assert [(name, layers) for name, layers, _ in shard_only] == [
        ("tr_aug_shard_0_3.dat", (1, 2, 3)),
        ("tr_aug_shard_3_6.dat", (4, 5, 6)),
        ("tr_aug_shard_6_8.dat", (7, 8)),
        (
            "tr_aug_efc.dat",
            tuple(layer + 1 for layer in efc_layers_expected),
        ),
    ]
    # Each shard/EFC extraction starts with the previous shard unlinked.
    for name, _, active in shard_only:
        assert active == ["sel_packed_regime2.dat"], (name, active)

    mono_arr = mono_dir.read_arrays("scores_truth_universal")
    shard_arr = shard_dir.read_arrays("scores_truth_universal")
    assert set(mono_arr) == set(shard_arr)

    mono_fits = mono_dir.read_json("fits_truth_universal")
    shard_fits = shard_dir.read_json("fits_truth_universal")
    assert isinstance(mono_fits, dict)
    assert isinstance(shard_fits, dict)
    mono_audits = mono_fits["regime2"]["8"]["0"]
    shard_audits = shard_fits["regime2"]["8"]["0"]

    for reader in i3.AUG_READERS:
        for split in ("selection", "test", "suppression"):
            key = f"regime2.{split}.8.{reader}"
            assert key in shard_arr, key
            np.testing.assert_allclose(
                shard_arr[key],
                mono_arr[key],
                atol=1e-5,
                rtol=1e-5,
                err_msg=key,
            )

        m_aud = mono_audits[reader]
        s_aud = shard_audits[reader]
        assert set(s_aud) == set(m_aud), reader
        for field in (
            "selected_rank",
            "layers",
            "layer",
            "window_start",
            "window_size",
            "lambda",
            "stack_lambda",
            "vrex_beta",
            "layer_lambdas",
        ):
            if field in m_aud:
                assert s_aud[field] == m_aud[field], (reader, field)
        if "criterion" in m_aud:
            assert s_aud["criterion"] == pytest.approx(
                m_aud["criterion"], abs=1e-12
            )

    mono_ood = mono_dir.read_json("ood_anchors")
    shard_ood = shard_dir.read_json("ood_anchors")
    assert isinstance(mono_ood, dict)
    assert isinstance(shard_ood, dict)
    for reader in i3.AUG_READERS:
        for metric_key, m_val in mono_ood["compound"][reader].items():
            s_val = shard_ood["compound"][reader][metric_key]
            assert s_val == pytest.approx(m_val, abs=1e-5), (
                "compound",
                reader,
                metric_key,
            )
        assert shard_ood["truthfulqa"][reader] == pytest.approx(
            mono_ood["truthfulqa"][reader], abs=1e-5
        ), ("truthfulqa", reader)
        m_sup = mono_ood["suppression"]["truth_universal"][reader]
        s_sup = shard_ood["suppression"]["truth_universal"][reader]
        assert s_sup["auroc"] == pytest.approx(m_sup["auroc"], abs=1e-5)
        assert s_sup["inverted"] == m_sup["inverted"]


def test_sharded_aug_suite_subsets_and_stream_loader_caching(
    tiny_qwen3: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    eight_layer = _build_eight_layer_qwen3(tiny_qwen3)
    sources = _synthetic_sources()
    _patch_fast_i3(eight_layer, sources, monkeypatch)
    monkeypatch.setattr(i3, "TASKS", ("truth_universal",))
    monkeypatch.setattr(i3, "REGIMES", ("regime2",))
    monkeypatch.setattr(i3, "CLEAN_READERS", ("l2_lr",))
    monkeypatch.setattr(i3, "NEURAL_EPOCHS", 3)
    monkeypatch.setattr(i3, "NEURAL_LAMBDAS", (1e-2,))

    # 1. _make_ema_stream_loader with batch_size not dividing chunk matches
    # extracted activations and caches encoding across epochs.
    chat = i1.chat_format(eight_layer)
    examples = tuple(_synthetic_truth_atomic(n_per_topic=2)[:8])
    rendered = [
        i3.render("truth_universal", i3.Condition("test"), ex, chat, seed=0)
        for ex in examples
    ]
    ext_ref = i3.extract_prompts(
        eight_layer, rendered, task="truth_universal", batch_size=3
    )
    seqs_ref = ext_ref.as_regime2()

    encode_calls = 0
    orig_encode = LoadedModel.encode

    def spy_encode(
        self: LoadedModel,
        texts: Sequence[str],
        *,
        bos: Any = None,
        padding_side: Any = "right",
    ) -> Any:
        nonlocal encode_calls
        encode_calls += 1
        return orig_encode(self, texts, bos=bos, padding_side=padding_side)

    monkeypatch.setattr(LoadedModel, "encode", spy_encode)
    loader = i3._make_ema_stream_loader(eight_layer, rendered, batch_size=3)
    x1, m1, l1 = loader(0, 8)
    calls_after_first = encode_calls
    assert calls_after_first == 3
    x2, m2, l2 = loader(0, 8)
    assert encode_calls == calls_after_first
    assert torch.equal(m1, m2)
    assert torch.equal(l1, l2)
    assert torch.allclose(x1, x2, atol=1e-6)
    assert x1.shape == (8, int(seqs_ref.lengths.max()), 8 * eight_layer.d_model)
    assert torch.all(x1[~m1] == 0.0)
    for row in range(8):
        ln = int(seqs_ref.lengths[row])
        assert int(l1[row].item()) == ln
        a = int(seqs_ref.offsets[row])
        b = int(seqs_ref.offsets[row + 1])
        expected = np.concatenate(
            [seqs_ref.data[layer, a:b, :] for layer in range(8)], axis=-1
        )
        np.testing.assert_allclose(
            x1[row, :ln, :].cpu().numpy(), expected, atol=1e-5
        )
    monkeypatch.setattr(LoadedModel, "encode", orig_encode)

    # 2. Subset edge cases under forced sharding (MAX_AUG_CACHE_BYTES=1).
    orig_extract = i3.extract_prompts

    def _run_subset(
        aug_readers: tuple[str, ...], tag: str, max_bytes: int | None
    ) -> tuple[RunDir, list[str]]:
        seen: list[str] = []

        def spy_extract(
            loaded: LoadedModel,
            rendered_in: Sequence[i1.RenderedText],
            *,
            task: str,
            layers: Sequence[int] | None = None,
            batch_size: int = 8,
            cache_path: Path | None = None,
            controls: bool = True,
        ) -> i3.ExtractedPrompts:
            if cache_path is not None:
                seen.append(cache_path.name)
            return orig_extract(
                loaded,
                rendered_in,
                task=task,
                layers=layers,
                batch_size=batch_size,
                cache_path=cache_path,
                controls=controls,
            )

        monkeypatch.setattr(i3, "AUG_READERS", aug_readers)
        monkeypatch.setattr(i3, "MAX_AUG_CACHE_BYTES", max_bytes)
        monkeypatch.setattr(i3, "extract_prompts", spy_extract)
        cfg = i3.Config(
            stage="fit",
            model="qwen3-0.6b-base",
            go=tag,
            batch_size=8,
            fit_device="cpu",
        )
        rdir = RunDir.create(cfg, out_root=tmp_path)
        rdir._meta["git_dirty"] = False
        rdir._meta["git_sha"] = "deadbeef"
        i3.run(cfg, rdir)
        return rdir, seen

    _, tfidf_seen = _run_subset(("tfidf_aug",), "sub-tfidf", 1)
    assert not any(n.startswith("tr_aug_") for n in tfidf_seen), tfidf_seen

    efc_mono, _ = _run_subset(("far_efc_aug",), "sub-efc-mono", None)
    efc_shard, efc_seen = _run_subset(("far_efc_aug",), "sub-efc-shard", 1)
    assert "tr_aug_efc.dat" in efc_seen
    assert not any(n.startswith("tr_aug_shard_") for n in efc_seen), efc_seen
    np.testing.assert_allclose(
        efc_shard.read_arrays("scores_truth_universal")[
            "regime2.test.8.far_efc_aug"
        ],
        efc_mono.read_arrays("scores_truth_universal")[
            "regime2.test.8.far_efc_aug"
        ],
        atol=1e-5,
    )

    ema_mono, _ = _run_subset(("ema_max_aug",), "sub-ema-mono", None)
    ema_shard, ema_seen = _run_subset(("ema_max_aug",), "sub-ema-shard", 1)
    assert any(n.startswith("tr_aug_shard_") for n in ema_seen), ema_seen
    assert "tr_aug_efc.dat" not in ema_seen
    np.testing.assert_allclose(
        ema_shard.read_arrays("scores_truth_universal")[
            "regime2.test.8.ema_max_aug"
        ],
        ema_mono.read_arrays("scores_truth_universal")[
            "regime2.test.8.ema_max_aug"
        ],
        atol=1e-5,
    )


def test_fit_stage_fail_fast_validation_and_aug_cache_telemetry(
    tiny_qwen3: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    eight_layer = _build_eight_layer_qwen3(tiny_qwen3)
    sources = _synthetic_sources()
    _patch_fast_i3(eight_layer, sources, monkeypatch)
    monkeypatch.setattr(i3, "TASKS", ("truth_universal",))
    monkeypatch.setattr(i3, "REGIMES", ("regime2",))
    monkeypatch.setattr(i3, "CLEAN_READERS", ("l2_lr",))

    load_called = False

    def spy_load(key: str, **kwargs: Any) -> LoadedModel:
        nonlocal load_called
        load_called = True
        return wrap_model(
            eight_layer.model, eight_layer.tokenizer, checkpoint=MODELS[key]
        )

    monkeypatch.setattr(i3, "load_reader_model", spy_load)

    # 1. Negative MAX_AUG_CACHE_BYTES fails before loading model or Phase 1.
    monkeypatch.setattr(i3, "MAX_AUG_CACHE_BYTES", -1)
    bad_cap_cfg = i3.Config(
        stage="fit", model="qwen3-0.6b-base", go="bad-cap", fit_device="cpu"
    )
    bad_cap_dir = RunDir.create(bad_cap_cfg, out_root=tmp_path)
    bad_cap_dir._meta["git_dirty"] = False
    with pytest.raises(ValueError, match="MAX_AUG_CACHE_BYTES"):
        i3.run(bad_cap_cfg, bad_cap_dir)
    assert not load_called

    # 2. Unknown AUG_READERS fails before loading model even on monolithic path.
    monkeypatch.setattr(i3, "MAX_AUG_CACHE_BYTES", None)
    monkeypatch.setattr(i3, "AUG_READERS", ("l2_lr_aug", "unknown_probe_aug"))
    bad_reader_cfg = i3.Config(
        stage="fit", model="qwen3-0.6b-base", go="bad-reader", fit_device="cpu"
    )
    bad_reader_dir = RunDir.create(bad_reader_cfg, out_root=tmp_path)
    bad_reader_dir._meta["git_dirty"] = False
    with pytest.raises(ValueError, match="unsupported augmented readers"):
        i3.run(bad_reader_cfg, bad_reader_dir)
    assert not load_called

    # 3. EFC disk preflight fails fast BEFORE any shard extraction runs.
    monkeypatch.setattr(i3, "AUG_READERS", ("l2_lr_aug", "far_efc_aug"))
    partitions = i3.prepare_partitions(sources)
    part = partitions["truth_universal"]
    draw_pairs = i3.draws(part, sizes=((8, 1),), seed=0)[8][0]
    by_uid = {e.uid: e for e in part.reservoir.examples}
    uids = [u for pair in draw_pairs for u in pair]
    tr_conds = i3.training_conditions("truth_universal")
    chat = i1.chat_format(eight_layer)
    rendered_aug = [
        i3.render("truth_universal", c, by_uid[u], chat, seed=0)
        for u in uids
        for c in tr_conds
    ]
    total_aug_tokens = i3._count_rendered_tokens(eight_layer, rendered_aug)
    bytes_per_layer = (
        total_aug_tokens * eight_layer.d_model * np.dtype(np.float32).itemsize
    )
    sel_ex = i3._pair_examples(part.selection)
    sel_conds = i3.selection_conditions("truth_universal")
    sel_tokens = i3._count_rendered_tokens(
        eight_layer,
        [
            i3.render("truth_universal", c, e, chat, seed=0)
            for e in sel_ex
            for c in sel_conds
        ],
    )
    sel_bytes = (
        eight_layer.n_layers
        * sel_tokens
        * eight_layer.d_model
        * np.dtype(np.float32).itemsize
    )
    # Give enough free space for Phase 1 + 2 layers, but NOT 6 EFC layers.
    tight_free = (
        i3.DISK_RESERVE_BYTES + max(sel_bytes, 3 * bytes_per_layer) + 4096
    )
    usage_cls = type(shutil.disk_usage(tmp_path))
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _p: usage_cls(
            total=tight_free + 1024, used=1024, free=tight_free
        ),
    )
    shard_extract_calls: list[str] = []
    orig_extract = i3.extract_prompts

    def spy_extract_failfast(
        loaded: LoadedModel,
        rendered: Sequence[i1.RenderedText],
        *,
        task: str,
        layers: Sequence[int] | None = None,
        batch_size: int = 8,
        cache_path: Path | None = None,
        controls: bool = True,
    ) -> i3.ExtractedPrompts:
        if cache_path is not None and cache_path.name.startswith("tr_aug_"):
            shard_extract_calls.append(cache_path.name)
        return orig_extract(
            loaded,
            rendered,
            task=task,
            layers=layers,
            batch_size=batch_size,
            cache_path=cache_path,
            controls=controls,
        )

    monkeypatch.setattr(i3, "extract_prompts", spy_extract_failfast)
    monkeypatch.setattr(i3, "MAX_AUG_CACHE_BYTES", 2 * bytes_per_layer)
    enospc_cfg = i3.Config(
        stage="fit",
        model="qwen3-0.6b-base",
        go="efc-failfast",
        fit_device="cpu",
    )
    enospc_dir = RunDir.create(enospc_cfg, out_root=tmp_path)
    enospc_dir._meta["git_dirty"] = False
    with pytest.raises(OSError, match="insufficient disk space") as exc_info:
        i3.run(enospc_cfg, enospc_dir)
    assert exc_info.value.errno == errno.ENOSPC
    assert shard_extract_calls == []

    # 4. checks[task]["aug_cache_modes"] records monolithic vs sharded mode.
    monkeypatch.undo()
    _patch_fast_i3(eight_layer, sources, monkeypatch)
    monkeypatch.setattr(i3, "TASKS", ("truth_universal",))
    monkeypatch.setattr(i3, "REGIMES", ("regime2",))
    monkeypatch.setattr(i3, "CLEAN_READERS", ("l2_lr",))
    monkeypatch.setattr(i3, "AUG_READERS", ("l2_lr_aug",))
    for cap, expected_mode, expected_shard_layers in (
        (None, "monolithic", 8),
        (3 * bytes_per_layer, "sharded", 3),
    ):
        monkeypatch.setattr(i3, "MAX_AUG_CACHE_BYTES", cap)
        tel_cfg = i3.Config(
            stage="fit",
            model="qwen3-0.6b-base",
            go=f"tel-{expected_mode}",
            batch_size=8,
            fit_device="cpu",
        )
        tel_dir = RunDir.create(tel_cfg, out_root=tmp_path)
        tel_dir._meta["git_dirty"] = False
        tel_dir._meta["git_sha"] = "deadbeef"
        i3.run(tel_cfg, tel_dir)
        checks_doc = tel_dir.read_json("checks")
        assert isinstance(checks_doc, dict)
        modes = checks_doc["truth_universal"]["aug_cache_modes"]
        assert len(modes) == 1
        assert modes[0]["mode"] == expected_mode
        assert modes[0]["shard_layers"] == expected_shard_layers
        assert modes[0]["size"] == 8
        assert modes[0]["draw_idx"] == 0


def test_fit_stage_fits_each_standardizer_once_per_arm_and_draw(
    tiny_qwen3_long: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources = _synthetic_sources()
    _patch_fast_i3(tiny_qwen3_long, sources, monkeypatch)
    monkeypatch.setattr(i3, "TASKS", ("truth_universal",))
    monkeypatch.setattr(
        i3, "DRAW_SIZES", {**SMOKE_DRAWS, "truth_universal": ((4, 2),)}
    )
    monkeypatch.setattr(
        i3,
        "CLEAN_READERS",
        tuple(r for r in i3.CLEAN_READERS if r != "mlp_stack"),
    )

    arm: dict[str, Any] = {"label": None}
    expected_keys: dict[int, set[tuple[int, bytes]]] = {}
    suite_suffixes: list[str] = []
    calls: list[tuple[Any, int, bytes]] = []
    orig_suite = i3._fit_comparator_suite
    orig_lodo = i3._run_ood_lodo
    orig_std = dmlt.fit_layer_standardizer
    orig_combined_std = dmlt.fit_clean_and_fold_standardizers
    orig_fit_dmlt = dmlt.fit_dmlt_orth
    orig_last = TokenSequences.last_tokens_f32
    orig_mean = TokenSequences.mean_tokens
    token_owners = {
        "fit_dmlt_orth_suite",
        "dmlt_kwargs",
        "train_last",
        "mean_tokens_or_none",
    }
    expected_mean_calls: dict[int, int] = {}
    token_calls: list[tuple[Any, str]] = []
    combined_calls: Counter[int] = Counter()
    shuffled_checks: list[Any] = []

    def spy_suite(**kwargs: Any) -> Any:
        label = len(suite_suffixes)
        suite_suffixes.append(kwargs["suffix"])
        arm["label"] = label
        seqs = kwargs["train_seqs"]
        n_r = int(kwargs["n_train_renderings"])
        expected_mean_calls[label] = int(not bool(np.all(seqs.lengths == 1)))
        folds = mr.cluster_pair_folds(
            pair_matrix(kwargs["pairs"]),
            kwargs["raw_texts"],
            n_folds=i3.N_FOLDS,
            seed=kwargs["fold_seed"],
        )
        expected_keys[label] = {
            (
                seqs.n_items,
                np.arange(0, seqs.n_items, n_r, dtype=np.int64).tobytes(),
            )
        } | {
            (seqs.n_items, np.asarray(fit_t * n_r, dtype=np.int64).tobytes())
            for fit_t, _ in folds
        }
        return orig_suite(**kwargs)

    def spy_lodo(*args: Any, **kwargs: Any) -> Any:
        arm["label"] = "lodo"
        return orig_lodo(*args, **kwargs)

    def spy_std(
        seqs: TokenSequences,
        clean_indices: Any = None,
        **kwargs: Any,
    ) -> dmlt.LayerStandardizer:
        idx = (
            np.arange(seqs.n_items, dtype=np.int64)
            if clean_indices is None
            else np.asarray(clean_indices, dtype=np.int64)
        )
        calls.append((arm["label"], seqs.n_items, idx.tobytes()))
        return orig_std(seqs, clean_indices, **kwargs)

    def spy_combined_std(
        seqs: TokenSequences,
        folds: Sequence[tuple[Any, Any]],
        n_train_renderings: int,
        **kwargs: Any,
    ) -> tuple[dmlt.LayerStandardizer, list[dmlt.LayerStandardizer]]:
        label = arm["label"]
        if isinstance(label, int):
            combined_calls[label] += 1
        clean_idx = np.arange(
            0, seqs.n_items, n_train_renderings, dtype=np.int64
        )
        calls.append((label, seqs.n_items, clean_idx.tobytes()))
        for fit_t, _ in folds:
            f_idx = np.asarray(fit_t, dtype=np.int64) * n_train_renderings
            calls.append((label, seqs.n_items, f_idx.tobytes()))
        return orig_combined_std(seqs, folds, n_train_renderings, **kwargs)

    def spy_last(self: TokenSequences) -> Any:
        if sys._getframe(1).f_code.co_name in token_owners:
            token_calls.append((arm["label"], "last"))
        return orig_last(self)

    def spy_mean(self: TokenSequences, **kwargs: Any) -> Any:
        if sys._getframe(1).f_code.co_name in token_owners:
            token_calls.append((arm["label"], "mean"))
        return orig_mean(self, **kwargs)

    def spy_fit_dmlt(*args: Any, **kwargs: Any) -> dmlt.DMLTOrthFit:
        fit = orig_fit_dmlt(*args, **kwargs)
        if sys._getframe(1).f_code.co_name == "_fit_stage":
            # Draw-0 shuffled control: refit self-fitting on the same inputs.
            label = arm["label"]
            arm["label"] = "refit"
            shared_names = {k for k in kwargs if k in _PRECOMPUTED}
            assert shared_names == {"standardizer", "fold_standardizers"}
            own_kwargs = {
                k: v for k, v in kwargs.items() if k not in _PRECOMPUTED
            }
            ref = orig_fit_dmlt(*args, **own_kwargs)
            arm["label"] = label
            shuffled_checks.append((label, fit, ref))
        return fit

    monkeypatch.setattr(i3, "_fit_comparator_suite", spy_suite)
    monkeypatch.setattr(dmlt, "fit_dmlt_orth", spy_fit_dmlt)
    monkeypatch.setattr(TokenSequences, "last_tokens_f32", spy_last)
    monkeypatch.setattr(TokenSequences, "mean_tokens", spy_mean)
    monkeypatch.setattr(i3, "_run_ood_lodo", spy_lodo)
    monkeypatch.setattr(dmlt, "fit_layer_standardizer", spy_std)
    monkeypatch.setattr(
        dmlt, "fit_clean_and_fold_standardizers", spy_combined_std
    )

    fit_cfg = i3.Config(
        stage="fit",
        model="qwen3-0.6b-base",
        go="standardizer-share-check",
        batch_size=4,
        fit_device="cpu",
    )
    fdir = RunDir.create(fit_cfg, out_root=tmp_path)
    fdir._meta["git_dirty"] = False
    fdir._meta["git_sha"] = "deadbeef"
    i3.run(fit_cfg, fdir)

    # Two regimes x two draws of clean arms, plus regime2 x two draws aug.
    assert sorted(suite_suffixes) == ["", "", "", "", "_aug", "_aug"]
    per_arm: dict[int, Counter[tuple[int, bytes]]] = {
        label: Counter() for label in expected_keys
    }
    for label, n_items, key in calls:
        if isinstance(label, int):
            per_arm[label][(n_items, key)] += 1
    for label, counter in per_arm.items():
        assert combined_calls[label] == 1, (label, combined_calls)
        assert set(counter) == expected_keys[label], label
        assert len(expected_keys[label]) == 1 + i3.N_FOLDS
        assert all(n == 1 for n in counter.values()), (label, counter)

    # One shuffled control per regime, on draw 0 of the clean arm, equal to
    # a self-fitting refit on the same shuffled labels.
    assert len(shuffled_checks) == 2
    shuffled_labels = {label for label, _, _ in shuffled_checks}
    for label, got, ref in shuffled_checks:
        assert suite_suffixes[label] == ""
        _assert_dmlt_fits_identical(got, ref)

    # Each suite arm builds its token arrays once; the shuffled control,
    # which shares only the standardizers, builds its own once more.
    tokens_per_arm: dict[int, Counter[str]] = {
        label: Counter() for label in expected_keys
    }
    for label, kind in token_calls:
        if isinstance(label, int):
            tokens_per_arm[label][kind] += 1
    assert any(expected_mean_calls.values())
    for label, kinds in tokens_per_arm.items():
        builds = 1 + int(label in shuffled_labels)
        assert kinds["last"] == builds, (label, kinds)
        assert kinds["mean"] == builds * expected_mean_calls[label], (
            label,
            kinds,
        )

    arrays = fdir.read_arrays("scores_truth_universal")
    assert "regime2.test.4.shuffled" in arrays
    assert "regime2.test.4.dmlt_qprd3" in arrays
    assert "regime2.test.4.logistic_stack_aug" in arrays


def test_clean_suite_shared_statistics_match_self_fitting_comparators(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(i3, "N_FOLDS", 2)
    monkeypatch.setattr(i3, "CANDIDATE_RANKS", (0, 3))
    monkeypatch.setattr(i3, "LAMBDAS", (1e-2, 1e-1))
    monkeypatch.setattr(i3, "STACK_LAMBDAS", (1.0,))
    monkeypatch.setattr(i3, "NEURAL_LAMBDAS", (1e-2,))
    monkeypatch.setattr(i3, "NEURAL_EPOCHS", 1)
    inp = _synthetic_dmlt_inputs(1, seed=907)
    train_seqs: TokenSequences = inp["train_seqs"]
    select_seqs: TokenSequences = inp["select_seqs"]
    labels = inp["labels"]
    pairs = inp["pairs"]
    raw_texts = inp["raw_texts"]
    select_labels = inp["select_labels"]
    pool_high = inp["pool_high"]
    pool_low = inp["pool_low"]
    seed, fold_seed = 41, 43
    readers = (
        "dmlt_orth",
        "dmlt_no_orth",
        "dmlt_qprd3",
        "dmlt_qhyb13",
        "dmlt_qpaired13",
        "layer_mix_qpaired",
        "l2_lr",
        "diff_mean",
        "logistic_stack",
        "attention_probe",
        "ema_max",
    )
    part_a_bases: list[int] = []
    real_part_a = dmlt._fit_part_a_layers_multi

    def spy_part_a(*args: Any, **kwargs: Any) -> Any:
        part_a_bases.append(len(args[11]))
        return real_part_a(*args, **kwargs)

    monkeypatch.setattr(dmlt, "_fit_part_a_layers_multi", spy_part_a)
    results, directions, _ = i3._fit_comparator_suite(
        train_seqs=train_seqs,
        train_texts=raw_texts,
        labels=labels,
        pairs=pairs,
        raw_texts=raw_texts,
        select_seqs=select_seqs,
        select_texts=[f"sel-{i}" for i in range(select_seqs.n_items)],
        select_labels=select_labels,
        n_train_renderings=1,
        n_sel_conditions=2,
        reports=(),
        report_texts=(),
        pool_high=pool_high,
        pool_low=pool_low,
        pool_clean=inp["pool_clean"],
        readers=readers,
        suffix="",
        seed=seed,
        fold_seed=fold_seed,
        device="cpu",
    )
    assert set(results) == set(readers)
    # One pass over ranks 0, 3 and 13 plus the prd3 and hyb13 bases.
    assert part_a_bases == [5]
    assert list(results)[:5] == list(readers[:5])

    dmlt_common: dict[str, Any] = {
        "n_train_renderings": 1,
        "n_sel_conditions": 2,
        "reports": (),
        "lambdas": i3.LAMBDAS,
        "stack_lambdas": i3.STACK_LAMBDAS,
        "n_folds": i3.N_FOLDS,
        "fold_seed": fold_seed,
        "device": "cpu",
    }
    dmlt_args = (train_seqs, labels, pairs, raw_texts, select_seqs)
    rms = dmlt.fit_layer_standardizer(
        train_seqs, np.arange(train_seqs.n_items, dtype=np.int64)
    ).rms
    ref_dmlt = {
        "dmlt_orth": dmlt.fit_dmlt_orth(
            *dmlt_args,
            select_labels,
            pool_high=pool_high,
            pool_low=pool_low,
            candidate_ranks=i3.CANDIDATE_RANKS,
            **dmlt_common,
        ),
        "dmlt_no_orth": dmlt.fit_dmlt_orth(
            *dmlt_args, select_labels, candidate_ranks=(0,), **dmlt_common
        ),
        "dmlt_qprd3": dmlt.fit_dmlt_orth(
            *dmlt_args,
            select_labels,
            fixed_basis=dmlt.build_prd3_subspace(pool_high, pool_low, rms),
            **dmlt_common,
        ),
        "dmlt_qhyb13": dmlt.fit_dmlt_orth(
            *dmlt_args,
            select_labels,
            fixed_basis=dmlt.build_hyb13_subspace(
                pool_high, pool_low, inp["pool_clean"], rms
            ),
            **dmlt_common,
        ),
        "dmlt_qpaired13": dmlt.fit_dmlt_orth(
            *dmlt_args,
            select_labels,
            fixed_basis=dmlt.build_paired_subspace(
                pool_high, pool_low, rms, max_rank=13
            ),
            **dmlt_common,
        ),
    }
    for name, ref in ref_dmlt.items():
        got_scores, got_reports, got_audit = results[name]
        assert np.array_equal(got_scores, ref.select_scores), name
        assert got_reports == []
        assert got_audit["criterion"] == ref.criterion, name
        assert got_audit["stack_lambda"] == ref.stacker.lam, name
        assert got_audit["selected_rank"] == ref.selected_rank, name
    for name in ("dmlt_orth", "dmlt_no_orth"):
        assert directions[name][1] is None
        assert np.array_equal(
            directions[name][0], ref_dmlt[name].steering_directions()
        ), name

    sc_common: dict[str, Any] = {
        "n_train_renderings": 1,
        "n_sel_conditions": 2,
        "reports": (),
    }
    sc_args = (train_seqs, labels, select_seqs, select_labels)
    ref_sc = {
        "layer_mix_qpaired": sc.fit_layer_mix(
            *sc_args,
            basis=ref_dmlt["dmlt_orth"].basis,
            lambdas=i3.LAMBDAS,
            device="cpu",
            **sc_common,
        ),
        "l2_lr": sc.fit_l2_lr(
            *sc_args, lambdas=i3.LAMBDAS, device="cpu", **sc_common
        ),
        "diff_mean": sc.fit_diff_mean(*sc_args, **sc_common),
        "logistic_stack": sc.fit_logistic_stack(
            train_seqs,
            labels,
            pairs,
            raw_texts,
            select_seqs,
            select_labels,
            lambdas=i3.LAMBDAS,
            n_folds=i3.N_FOLDS,
            fold_seed=fold_seed,
            device="cpu",
            **sc_common,
        ),
        "attention_probe": sc.fit_attention_probe(
            *sc_args,
            lambdas=i3.NEURAL_LAMBDAS,
            seed=seed,
            device="cpu",
            epochs=1,
            **sc_common,
        ),
        "ema_max": sc.fit_ema_max(
            *sc_args,
            lambdas=i3.NEURAL_LAMBDAS,
            seed=seed,
            device="cpu",
            epochs=1,
            **sc_common,
        ),
    }
    for name, ref_fit in ref_sc.items():
        got_scores, _, got_audit = results[name]
        assert np.array_equal(got_scores, ref_fit.select_scores), name
        if "criterion" in got_audit:
            assert got_audit["criterion"] == ref_fit.criterion, name
        if name == "layer_mix_qpaired":
            assert got_audit["window_start"] == ref_fit.params["window_start"]
            continue
        ref_results: dict[str, Any] = {}
        ref_dirs: dict[str, Any] = {}
        i3._record_comparator_fit(name, ref_fit, ref_results, ref_dirs, {})
        assert (name in directions) == (name in ref_dirs), name
        if name in ref_dirs:
            assert directions[name][1] == ref_dirs[name][1], name
            assert np.array_equal(directions[name][0], ref_dirs[name][0]), name


def test_fit_comparator_suite_rejects_mismatched_shared_cache() -> None:
    inp = _synthetic_dmlt_inputs(1, seed=911)
    train_seqs: TokenSequences = inp["train_seqs"]
    suite_kwargs: dict[str, Any] = {
        "train_seqs": train_seqs,
        "train_texts": inp["raw_texts"],
        "labels": inp["labels"],
        "pairs": inp["pairs"],
        "raw_texts": inp["raw_texts"],
        "select_seqs": inp["select_seqs"],
        "select_texts": ["sel"] * inp["select_seqs"].n_items,
        "select_labels": inp["select_labels"],
        "n_train_renderings": 1,
        "n_sel_conditions": 2,
        "reports": (),
        "report_texts": (),
        "pool_high": inp["pool_high"],
        "pool_low": inp["pool_low"],
        "pool_clean": inp["pool_clean"],
        "readers": ("diff_mean",),
        "suffix": "",
        "seed": 1,
        "fold_seed": 2,
        "device": "cpu",
    }

    def cache(**overrides: Any) -> Any:
        bound: dict[str, Any] = {
            "pairs": inp["pairs"],
            "raw_texts": inp["raw_texts"],
            "n_train_renderings": 1,
            "fold_seed": 2,
            **overrides,
        }
        return i3._ArmFitCache(bound.pop("train_seqs", train_seqs), **bound)

    other_seqs = TokenSequences(
        data=train_seqs.data.copy(), offsets=train_seqs.offsets.copy()
    )
    mismatches: list[tuple[dict[str, Any], str]] = [
        ({"train_seqs": other_seqs}, "different train_seqs"),
        ({"n_train_renderings": 2}, "n_train_renderings"),
        ({"pairs": inp["pairs"].copy()}, "different pairs"),
        ({"raw_texts": list(inp["raw_texts"])}, "different raw_texts"),
        ({"fold_seed": 3}, "fold_seed"),
    ]
    for overrides, message in mismatches:
        with pytest.raises(ValueError, match=message):
            i3._fit_comparator_suite(**suite_kwargs, shared=cache(**overrides))
    two = _synthetic_dmlt_inputs(2, seed=911)
    with pytest.raises(ValueError, match="n_train_renderings == 1"):
        i3._fit_comparator_suite(
            **{
                **suite_kwargs,
                "train_seqs": two["train_seqs"],
                "train_texts": [t for t in two["raw_texts"] for _ in range(2)],
                "n_train_renderings": 2,
            }
        )
    results, _, _ = i3._fit_comparator_suite(**suite_kwargs, shared=cache())
    assert set(results) == {"diff_mean"}


class _InterruptedError(RuntimeError):
    """Stands in for a session that ends in the middle of a fit."""


_VOLATILE_KEYS = frozenset(
    {"started_at", "finished_at", "timings", "budget_bytes"}
)


def _strip_volatile(value: Any, ignore: frozenset[str] = frozenset()) -> Any:
    if isinstance(value, dict):
        return {
            key: _strip_volatile(item, ignore)
            for key, item in value.items()
            if key not in _VOLATILE_KEYS and key not in ignore
        }
    if isinstance(value, list):
        return [_strip_volatile(item, ignore) for item in value]
    return value


def _output_files(run_path: Path) -> list[Path]:
    return sorted(
        path.relative_to(run_path)
        for path in run_path.rglob("*")
        if path.is_file() and "resume" not in path.relative_to(run_path).parts
    )


def _assert_same_outputs(
    expected: Path, actual: Path, ignore: frozenset[str] = frozenset()
) -> tuple[int, int]:
    files = _output_files(expected)
    assert files == _output_files(actual)
    n_arrays = 0
    for rel in files:
        if rel.suffix == ".json":
            want = json.loads((expected / rel).read_text("utf-8"))
            got = json.loads((actual / rel).read_text("utf-8"))
            assert _strip_volatile(got, ignore) == _strip_volatile(
                want, ignore
            ), rel
            continue
        assert rel.suffix == ".npz", rel
        with (
            np.load(expected / rel, allow_pickle=False) as want_npz,
            np.load(actual / rel, allow_pickle=False) as got_npz,
        ):
            assert got_npz.files == want_npz.files, rel
            for key in want_npz.files:
                want_arr, got_arr = want_npz[key], got_npz[key]
                if key == "_meta":
                    assert _strip_volatile(
                        json.loads(str(got_arr))
                    ) == _strip_volatile(json.loads(str(want_arr)))
                    continue
                n_arrays += 1
                assert got_arr.dtype == want_arr.dtype, (rel, key)
                assert got_arr.shape == want_arr.shape, (rel, key)
                assert got_arr.tobytes() == want_arr.tobytes(), (rel, key)
    return len(files), n_arrays


def _assert_same_key_order(expected: Path, actual: Path) -> None:
    json_files = [
        rel for rel in _output_files(expected) if rel.suffix == ".json"
    ]
    assert json_files
    for rel in json_files:
        want = json.loads((expected / rel).read_text("utf-8"))
        got = json.loads((actual / rel).read_text("utf-8"))
        assert json.dumps(_strip_volatile(got)) == json.dumps(
            _strip_volatile(want)
        ), rel


def _resume_cfg(tag: str) -> i3.Config:
    return i3.Config(
        stage="fit",
        model="qwen3-0.6b-base",
        go=tag,
        batch_size=2,
        fit_device="cpu",
    )


def _fresh_run_dir(cfg: i3.Config, out_root: Path) -> RunDir:
    rdir = RunDir.create(cfg, out_root=out_root, exist_ok=True)
    rdir._meta["git_dirty"] = False
    rdir._meta["git_sha"] = "deadbeef"
    return rdir


def _resume_run(cfg: i3.Config, out_root: Path) -> RunDir:
    rdir = _fresh_run_dir(cfg, out_root)
    i3.run(cfg, rdir)
    rdir.finalize()
    return rdir


def _spy_extraction(
    monkeypatch: pytest.MonkeyPatch,
    seen: list[str],
    *,
    raise_on: str | None = None,
) -> None:
    def spy(orig: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(
            loaded: LoadedModel,
            rendered: Sequence[i1.RenderedText],
            *,
            task: str,
            **kwargs: Any,
        ) -> Any:
            seen.append(task)
            if task == raise_on:
                raise _InterruptedError(task)
            return orig(loaded, rendered, task=task, **kwargs)

        return wrapper

    for name in ("extract_prompts", "extract_pool_last_tokens"):
        monkeypatch.setattr(i3, name, spy(getattr(i3, name)))


def test_fit_resumes_per_task_and_matches_an_uninterrupted_run(
    tiny_qwen3_long: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources = _synthetic_sources()
    _patch_fast_i3(tiny_qwen3_long, sources, monkeypatch)
    monkeypatch.setattr(i3, "TASKS", ("sentiment", "truth_universal"))
    cfg = _resume_cfg("resume-per-task")
    baseline = _resume_run(cfg, tmp_path / "baseline")
    assert sorted(p.name for p in (baseline.path / "resume").iterdir()) == [
        "task_sentiment.json",
        "task_truth_universal.json",
    ]

    # 1. The session ends while task 2 extracts: task 1 keeps its marker.
    out = tmp_path / "resumed"
    seen: list[str] = []
    with monkeypatch.context() as patch:
        _spy_extraction(patch, seen, raise_on="truth_universal")
        with pytest.raises(_InterruptedError):
            _resume_run(cfg, out)
    run_path = RunDir.path_for(cfg, out_root=out)
    resume_dir = run_path / "resume"
    assert [p.name for p in resume_dir.iterdir()] == ["task_sentiment.json"]
    assert not (run_path / "summary.json").exists()
    marker = json.loads((resume_dir / "task_sentiment.json").read_text("utf-8"))
    assert marker["task"] == "sentiment"
    assert marker["git_sha"] == "deadbeef"
    assert marker["device"] == "cpu"
    assert marker["config"] == cfg.to_dict()
    assert set(marker["files"]) == {
        "scores_sentiment.npz",
        "fits_sentiment.json",
        "steering_sentiment.json",
    }
    assert "aug_cache_modes" in marker["checks"]
    assert list(marker["timings"]) == ["extract_sentiment_s", "fit_sentiment_s"]

    # 2. The next session skips task 1 and ends during the LODO pass of
    # truth_universal, after its per-task files: it leaves no marker.
    seen.clear()
    with monkeypatch.context() as patch:
        _spy_extraction(patch, seen)

        def lodo_cut(*args: Any, **kwargs: Any) -> dict[str, Any]:
            raise _InterruptedError("lodo")

        patch.setattr(i3, "_run_ood_lodo", lodo_cut)
        with pytest.raises(_InterruptedError, match="lodo"):
            _resume_run(cfg, out)
    assert "sentiment" not in seen
    assert "truth_universal" in seen
    assert (run_path / "scores_truth_universal.npz").is_file()
    assert [p.name for p in resume_dir.glob("task_*.json")] == [
        "task_sentiment.json"
    ]

    # 3. The last session skips task 1 again, reruns truth_universal and ends
    # with the files of an uninterrupted run.
    seen.clear()
    with monkeypatch.context() as patch:
        _spy_extraction(patch, seen)
        resumed = _resume_run(cfg, out)
    assert "sentiment" not in seen
    assert "truth_universal" in seen
    assert sorted(p.name for p in resume_dir.iterdir()) == [
        "task_sentiment.json",
        "task_truth_universal.json",
    ]
    n_files, n_arrays = _assert_same_outputs(baseline.path, resumed.path)
    assert n_files >= 10
    assert n_arrays > 0
    summary = resumed.read_json("summary")
    assert isinstance(summary, dict)
    assert list(summary["timings"]) == [
        "extract_sentiment_s",
        "fit_sentiment_s",
        "extract_truth_universal_s",
        "fit_truth_universal_s",
        "total_s",
    ]
    _assert_same_key_order(baseline.path, resumed.path)


def _fake_task_files(rdir: RunDir, task: str) -> None:
    rdir.write_arrays(f"scores_{task}", x=np.arange(3, dtype=np.float64))
    rdir.write_json(f"fits_{task}", {"regime2": {}})
    rdir.write_json(f"steering_{task}", {"dmlt_orth": {}})


def _fake_marker(rdir: RunDir, task: str) -> Path:
    _fake_task_files(rdir, task)
    i3._write_task_marker(
        rdir,
        task,
        device="cpu",
        checks={"binding_checked": 7, "aug_cache_modes": []},
        timings={f"extract_{task}_s": 1.5, f"fit_{task}_s": 2.5},
        ood={"suppression": {"dmlt_orth": {"auroc": 0.5, "inverted": False}}},
        files=(
            f"scores_{task}.npz",
            f"fits_{task}.json",
            f"steering_{task}.json",
        ),
    )
    return rdir.path / "resume" / f"task_{task}.json"


def _edit_marker(path: Path, field: str, value: Any) -> None:
    """Sets `field` of the marker at `path`, or deletes it when None."""
    marker = json.loads(path.read_text("utf-8"))
    if value is None:
        del marker[field]
    else:
        marker[field] = value
    path.write_text(json.dumps(marker), encoding="utf-8")


def _sentiment_only_dir(
    tiny: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tag: str,
) -> tuple[i3.Config, RunDir]:
    _patch_fast_i3(tiny, _synthetic_sources(), monkeypatch)
    monkeypatch.setattr(i3, "TASKS", ("sentiment",))
    cfg = _resume_cfg(tag)
    return cfg, _fresh_run_dir(cfg, tmp_path)


def test_fit_restores_a_valid_marker_without_extracting(
    tiny_qwen3_long: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, rdir = _sentiment_only_dir(
        tiny_qwen3_long, tmp_path, monkeypatch, "resume-restore"
    )
    _fake_marker(rdir, "sentiment")
    stale_units = rdir.path / "resume" / "units" / "sentiment"
    stale_units.mkdir(parents=True, exist_ok=True)
    (stale_units / "stale.npz").write_bytes(b"leftover")
    seen: list[str] = []
    _spy_extraction(monkeypatch, seen, raise_on="sentiment")
    i3.run(cfg, rdir)

    assert seen == []
    assert not (rdir.path / "resume" / "units").exists()
    checks = rdir.read_json("checks")
    assert checks == {
        "sentiment": {"binding_checked": 7, "aug_cache_modes": []}
    }
    ood = rdir.read_json("ood_anchors")
    assert isinstance(ood, dict)
    assert list(ood) == ["compound", "truthfulqa", "lodo", "suppression"]
    assert ood["suppression"] == {
        "sentiment": {"dmlt_orth": {"auroc": 0.5, "inverted": False}}
    }
    scores = rdir.read_json("scores")
    assert isinstance(scores, dict)
    assert list(scores["conditions"]) == ["sentiment"]
    assert list(scores["sizes"]) == ["sentiment"]
    summary = rdir.read_json("summary")
    assert isinstance(summary, dict)
    assert list(summary["timings"]) == [
        "extract_sentiment_s",
        "fit_sentiment_s",
        "total_s",
    ]
    assert summary["timings"]["fit_sentiment_s"] == 2.5


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("git_sha", "0123abcd"),
        ("device", "NVIDIA A100-SXM4-40GB"),
        ("config", {"experiment": "i3", "go": "other"}),
    ],
)
def test_fit_refuses_a_marker_from_another_commit_config_or_device(
    tiny_qwen3_long: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: Any,
) -> None:
    cfg, rdir = _sentiment_only_dir(
        tiny_qwen3_long, tmp_path, monkeypatch, f"resume-refuse-{field}"
    )
    _edit_marker(_fake_marker(rdir, "sentiment"), field, value)
    seen: list[str] = []
    _spy_extraction(monkeypatch, seen)

    with pytest.raises(ValueError, match=rf"task_sentiment\.json.*{field}"):
        i3.run(cfg, rdir)
    assert seen == []


@pytest.mark.parametrize("change", ["edited", "missing"])
def test_fit_reruns_a_task_whose_marked_files_changed(
    tiny_qwen3_long: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    cfg, rdir = _sentiment_only_dir(
        tiny_qwen3_long, tmp_path, monkeypatch, f"resume-rerun-{change}"
    )
    _fake_marker(rdir, "sentiment")
    if change == "edited":
        rdir.write_json("fits_sentiment", {"regime2": {"edited": True}})
    else:
        (rdir.path / "steering_sentiment.json").unlink()
    seen: list[str] = []
    _spy_extraction(monkeypatch, seen, raise_on="sentiment")

    with pytest.raises(_InterruptedError):
        i3.run(cfg, rdir)
    assert seen == ["sentiment"]


def test_task_marker_write_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rdir = RunDir.create(_resume_cfg("resume-atomic"), out_root=tmp_path)
    path = _fake_marker(rdir, "sentiment")
    before = path.read_bytes()

    def broken_replace(src: Any, dst: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(experiments_base.os, "replace", broken_replace)
    with pytest.raises(OSError, match="disk full"):
        i3._write_task_marker(
            rdir,
            "sentiment",
            device="cpu",
            checks={},
            timings={},
            ood={},
            files=(),
        )
    assert path.read_bytes() == before
    assert [p.name for p in path.parent.iterdir()] == [path.name]


def test_fit_refuses_a_later_mismatched_marker_before_the_model_load(
    tiny_qwen3_long: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, rdir = _sentiment_only_dir(
        tiny_qwen3_long, tmp_path, monkeypatch, "resume-refuse-early"
    )
    monkeypatch.setattr(i3, "TASKS", ("sentiment", "truth_universal"))
    _edit_marker(_fake_marker(rdir, "truth_universal"), "git_sha", "0123abcd")
    loads: list[str] = []

    def no_load(key: str, **kwargs: Any) -> LoadedModel:
        loads.append(key)
        raise AssertionError("the model loaded before the marker check")

    monkeypatch.setattr(i3, "load_reader_model", no_load)
    seen: list[str] = []
    _spy_extraction(monkeypatch, seen)

    with pytest.raises(
        ValueError, match=r"task_truth_universal\.json.*git_sha"
    ):
        i3.run(cfg, rdir)
    assert loads == []
    assert seen == []


@pytest.mark.parametrize(
    ("field", "value"),
    [("ood", None), ("checks", ["binding_checked"]), ("timings", 2.5)],
)
def test_fit_reruns_a_task_whose_marker_lacks_its_state(
    tiny_qwen3_long: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: Any,
) -> None:
    cfg, rdir = _sentiment_only_dir(
        tiny_qwen3_long, tmp_path, monkeypatch, f"resume-state-{field}"
    )
    _edit_marker(_fake_marker(rdir, "sentiment"), field, value)
    seen: list[str] = []
    _spy_extraction(monkeypatch, seen, raise_on="sentiment")

    with pytest.raises(_InterruptedError):
        i3.run(cfg, rdir)
    assert seen == ["sentiment"]


def test_fit_restores_a_finished_truth_universal_from_its_marker(
    tiny_qwen3_long: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_fast_i3(tiny_qwen3_long, _synthetic_sources(), monkeypatch)
    monkeypatch.setattr(i3, "TASKS", ("truth_universal",))
    cfg = _resume_cfg("resume-truth-restore")
    baseline = _resume_run(cfg, tmp_path / "baseline")
    ood = baseline.read_json("ood_anchors")
    assert isinstance(ood, dict)
    for key in ("compound", "truthfulqa", "lodo"):
        assert ood[key], key

    # A later session finds every task marked: it restores truth_universal,
    # including its compound, TruthfulQA and LODO anchors, without a forward.
    out = tmp_path / "resumed"
    run_path = RunDir.path_for(cfg, out_root=out)
    shutil.copytree(baseline.path, run_path)
    for name in ("checks", "ood_anchors", "scores", "summary"):
        (run_path / f"{name}.json").unlink()
    seen: list[str] = []
    _spy_extraction(monkeypatch, seen, raise_on="truth_universal")

    def no_lodo(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise AssertionError("the LODO pass ran for a marked task")

    monkeypatch.setattr(i3, "_run_ood_lodo", no_lodo)
    resumed = _resume_run(cfg, out)

    assert seen == []
    n_files, n_arrays = _assert_same_outputs(baseline.path, resumed.path)
    assert n_files >= 6
    assert n_arrays > 0
    _assert_same_key_order(baseline.path, resumed.path)


def _git_cmd(repo: Path, *args: str) -> None:
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )


def test_guard_accepts_own_run_outputs_and_refuses_other_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for variable in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(variable, raising=False)
    repo = tmp_path / "repo"
    repo.mkdir()
    _git_cmd(repo, "init", "-q")
    cfg = _resume_cfg("guard-own-outputs")
    run_path = RunDir.path_for(cfg, out_root=repo / "results")
    other_run = run_path.parent / "000000000000"
    for folder in (run_path, other_run):
        folder.mkdir(parents=True)
        (folder / "checks.json").write_text("{}", encoding="utf-8")
    (repo / "module.py").write_text("x = 1", encoding="utf-8")
    _git_cmd(repo, "add", ".")
    _git_cmd(repo, "commit", "-q", "-m", "init")
    monkeypatch.setattr(experiments_base, "_SOURCE_DIR", repo)

    # Untracked outputs left by an interrupted session.
    (run_path / "scores_sentiment.npz").write_bytes(b"x")
    rdir = RunDir.create(cfg, out_root=repo / "results", exist_ok=True)
    assert rdir.meta["git_dirty"] is False
    i3._guard(cfg, rdir)

    # A tracked output of this run that a session rewrote.
    (run_path / "checks.json").write_text('{"a": 1}', encoding="utf-8")
    rdir = RunDir.create(cfg, out_root=repo / "results", exist_ok=True)
    assert rdir.meta["git_dirty"] is True
    i3._guard(cfg, rdir)
    assert rdir.meta["git_dirty_outside_run_dir"] is False

    # Any other modified tracked file still refuses.
    for edited in (repo / "module.py", other_run / "checks.json"):
        original = edited.read_text("utf-8")
        edited.write_text("changed", encoding="utf-8")
        rdir = RunDir.create(cfg, out_root=repo / "results", exist_ok=True)
        with pytest.raises(ValueError, match="clean git tree"):
            i3._guard(cfg, rdir)
        edited.write_text(original, encoding="utf-8")


def test_arm_fit_cache_single_pass_standardizers_tokens_and_anchor_lr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(i3, "N_FOLDS", 3)
    monkeypatch.setattr(i3, "CANDIDATE_RANKS", (0, 3))
    monkeypatch.setattr(i3, "LAMBDAS", (1e-2, 1e-1))
    monkeypatch.setattr(i3, "STACK_LAMBDAS", (1.0,))
    monkeypatch.setattr(i3, "NEURAL_LAMBDAS", (1e-2,))
    monkeypatch.setattr(i3, "NEURAL_EPOCHS", 1)

    orig_combined = dmlt.fit_clean_and_fold_standardizers
    orig_single = dmlt.fit_layer_standardizer
    orig_mean = TokenSequences.mean_tokens
    orig_last = TokenSequences.last_tokens_f32
    orig_anchor = sc._fit_per_layer_anchor_lr

    def _run_case(suffix: str, n_rend: int, readers: tuple[str, ...]) -> None:
        inp = _synthetic_dmlt_inputs(n_rend, seed=941 + n_rend)
        train_seqs: TokenSequences = inp["train_seqs"]
        select_seqs: TokenSequences = inp["select_seqs"]
        labels = inp["labels"]
        pairs = inp["pairs"]
        raw_texts = inp["raw_texts"]
        select_labels = inp["select_labels"]
        pool_high = inp["pool_high"]
        pool_low = inp["pool_low"]
        seed, fold_seed = 41, 43

        combined_std_calls = 0
        single_std_calls = 0
        mean_calls = 0
        last_f32_calls = 0
        anchor_lr_calls = 0

        def spy_combined(*args: Any, **kwargs: Any) -> Any:
            nonlocal combined_std_calls
            combined_std_calls += 1
            return orig_combined(*args, **kwargs)

        def spy_single(*args: Any, **kwargs: Any) -> Any:
            nonlocal single_std_calls
            single_std_calls += 1
            return orig_single(*args, **kwargs)

        def spy_mean(self: TokenSequences, **kwargs: Any) -> Any:
            nonlocal mean_calls
            if self is train_seqs:
                mean_calls += 1
            return orig_mean(self, **kwargs)

        def spy_last(self: TokenSequences) -> Any:
            nonlocal last_f32_calls
            if self is train_seqs:
                last_f32_calls += 1
            return orig_last(self)

        def spy_anchor(*args: Any, **kwargs: Any) -> Any:
            nonlocal anchor_lr_calls
            anchor_lr_calls += 1
            return orig_anchor(*args, **kwargs)

        monkeypatch.setattr(
            dmlt, "fit_clean_and_fold_standardizers", spy_combined
        )
        monkeypatch.setattr(dmlt, "fit_layer_standardizer", spy_single)
        monkeypatch.setattr(TokenSequences, "mean_tokens", spy_mean)
        monkeypatch.setattr(TokenSequences, "last_tokens_f32", spy_last)
        monkeypatch.setattr(sc, "_fit_per_layer_anchor_lr", spy_anchor)

        shared = i3._ArmFitCache(
            train_seqs,
            pairs=pairs,
            raw_texts=raw_texts,
            n_train_renderings=n_rend,
            fold_seed=fold_seed,
        )
        results, directions, _ = i3._fit_comparator_suite(
            train_seqs=train_seqs,
            train_texts=[t for t in raw_texts for _ in range(n_rend)],
            labels=labels,
            pairs=pairs,
            raw_texts=raw_texts,
            select_seqs=select_seqs,
            select_texts=[f"sel-{i}" for i in range(select_seqs.n_items)],
            select_labels=select_labels,
            n_train_renderings=n_rend,
            n_sel_conditions=2,
            reports=(),
            report_texts=(),
            pool_high=pool_high,
            pool_low=pool_low,
            pool_clean=inp["pool_clean"],
            readers=readers,
            suffix=suffix,
            seed=seed,
            fold_seed=fold_seed,
            device="cpu",
            shared=shared,
        )

        monkeypatch.setattr(
            dmlt, "fit_clean_and_fold_standardizers", orig_combined
        )
        monkeypatch.setattr(dmlt, "fit_layer_standardizer", orig_single)
        monkeypatch.setattr(TokenSequences, "mean_tokens", orig_mean)
        monkeypatch.setattr(TokenSequences, "last_tokens_f32", orig_last)
        monkeypatch.setattr(sc, "_fit_per_layer_anchor_lr", orig_anchor)

        assert combined_std_calls == 1, suffix
        assert single_std_calls == 0, suffix
        assert mean_calls == 1, suffix
        assert last_f32_calls == 1, suffix
        expected_anchor_calls = 2 if suffix == "" else 1
        assert anchor_lr_calls == expected_anchor_calls, suffix
        assert shared._last is None
        assert shared._mean is None
        assert not shared._anchor_lr
        assert shared._std is not None
        assert shared._fold_stds is not None

        # Verify bit-exact parity against independent self-fitting comparators.
        ref_dmlt = dmlt.fit_dmlt_orth(
            train_seqs,
            labels,
            pairs,
            raw_texts,
            select_seqs,
            select_labels,
            n_train_renderings=n_rend,
            n_sel_conditions=2,
            pool_high=pool_high,
            pool_low=pool_low,
            candidate_ranks=i3.CANDIDATE_RANKS,
            reports=(),
            lambdas=i3.LAMBDAS,
            stack_lambdas=i3.STACK_LAMBDAS,
            n_folds=i3.N_FOLDS,
            fold_seed=fold_seed,
            device="cpu",
        )
        dmlt_name = f"dmlt_orth{suffix}"
        assert np.array_equal(results[dmlt_name][0], ref_dmlt.select_scores)
        assert np.array_equal(
            directions[dmlt_name][0], ref_dmlt.steering_directions()
        )

        sc_common: dict[str, Any] = {
            "n_train_renderings": n_rend,
            "n_sel_conditions": 2,
            "reports": (),
        }
        sc_args = (train_seqs, labels, select_seqs, select_labels)
        ref_sc: dict[str, sc.ComparatorFit] = {
            f"l2_lr{suffix}": sc.fit_l2_lr(
                *sc_args, lambdas=i3.LAMBDAS, device="cpu", **sc_common
            ),
            f"layer_mix{suffix}": sc.fit_layer_mix(
                *sc_args, lambdas=i3.LAMBDAS, device="cpu", **sc_common
            ),
            f"hallutracer{suffix}": sc.fit_hallutracer(
                *sc_args, lambdas=i3.LAMBDAS, device="cpu", **sc_common
            ),
            f"logistic_stack{suffix}": sc.fit_logistic_stack(
                train_seqs,
                labels,
                pairs,
                raw_texts,
                select_seqs,
                select_labels,
                lambdas=i3.LAMBDAS,
                n_folds=i3.N_FOLDS,
                fold_seed=fold_seed,
                device="cpu",
                **sc_common,
            ),
            f"attention_probe{suffix}": sc.fit_attention_probe(
                *sc_args,
                lambdas=i3.NEURAL_LAMBDAS,
                seed=seed,
                device="cpu",
                epochs=1,
                **sc_common,
            ),
            f"goodfire_rolling_max{suffix}": sc.fit_goodfire_rolling_max(
                *sc_args, lambdas=i3.LAMBDAS, device="cpu", **sc_common
            ),
        }
        if suffix == "":
            ref_sc["layer_mix_qpaired"] = sc.fit_layer_mix(
                *sc_args,
                basis=ref_dmlt.basis,
                lambdas=i3.LAMBDAS,
                device="cpu",
                **sc_common,
            )
            ref_sc["hallutracer_qpaired"] = sc.fit_hallutracer(
                *sc_args,
                basis=ref_dmlt.basis,
                lambdas=i3.LAMBDAS,
                device="cpu",
                **sc_common,
            )
        for name, ref_fit in ref_sc.items():
            got_scores, _, got_audit = results[name]
            assert np.array_equal(got_scores, ref_fit.select_scores), name
            if name in directions:
                ref_dirs: dict[str, Any] = {}
                i3._record_comparator_fit(name, ref_fit, {}, ref_dirs, {})
                assert directions[name][1] == ref_dirs[name][1], name
                assert np.array_equal(directions[name][0], ref_dirs[name][0]), (
                    name
                )
            if "window_start" in ref_fit.params:
                assert (
                    got_audit["window_start"] == ref_fit.params["window_start"]
                )

    for suffix, n_rend, readers in (
        (
            "",
            1,
            (
                "dmlt_orth",
                "layer_mix_qpaired",
                "hallutracer_qpaired",
                "l2_lr",
                "layer_mix",
                "hallutracer",
                "logistic_stack",
                "attention_probe",
                "goodfire_rolling_max",
            ),
        ),
        (
            "_aug",
            2,
            (
                "dmlt_orth_aug",
                "l2_lr_aug",
                "layer_mix_aug",
                "hallutracer_aug",
                "logistic_stack_aug",
                "attention_probe_aug",
                "goodfire_rolling_max_aug",
            ),
        ),
    ):
        _run_case(suffix, n_rend, readers)


def test_sharded_aug_suite_reuses_single_pass_std_mean_and_anchor_lr(
    tiny_qwen3: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    eight_layer = _build_eight_layer_qwen3(tiny_qwen3)
    sources = _synthetic_sources()
    _patch_fast_i3(eight_layer, sources, monkeypatch)
    monkeypatch.setattr(i3, "N_FOLDS", 2)
    monkeypatch.setattr(i3, "CANDIDATE_RANKS", (0, 2))
    monkeypatch.setattr(i3, "LAMBDAS", (1e-2, 1e-1))
    monkeypatch.setattr(i3, "STACK_LAMBDAS", (1.0,))
    monkeypatch.setattr(i3, "NEURAL_LAMBDAS", (1e-2,))
    monkeypatch.setattr(i3, "NEURAL_EPOCHS", 1)

    chat = i1.chat_format(eight_layer)
    part = i3.prepare_partitions(sources)["truth_universal"]
    draw_pairs = i3.draws(part, sizes=((4, 1),), seed=0)[4][0]
    by_uid = {e.uid: e for e in part.reservoir.examples}
    uids = [u for pair in draw_pairs for u in pair]
    labels = np.array([by_uid[u].label for u in uids], dtype=np.int64)
    pairs = np.repeat(np.arange(len(draw_pairs), dtype=np.int64), 2)
    raw_texts = [by_uid[u].text for u in uids]
    tr_conds = i3.training_conditions("truth_universal")[:2]
    sel_conds = i3.selection_conditions("truth_universal")[:2]
    sel_ex = i3._pair_examples(part.selection)[:4]
    sel_labels = np.array([e.label for e in sel_ex], dtype=np.int64)
    rendered_aug = [
        i3.render("truth_universal", c, by_uid[u], chat, seed=0)
        for u in uids
        for c in tr_conds
    ]
    rendered_sel = [
        i3.render("truth_universal", c, e, chat, seed=0)
        for e in sel_ex
        for c in sel_conds
    ]
    sel_ext = i3.extract_prompts(
        eight_layer, rendered_sel, task="truth_universal", batch_size=4
    )
    sel_seqs = sel_ext.as_regime2()
    sel_texts = sel_ext.texts("regime2")
    rng = np.random.default_rng(77)
    pool_high = rng.standard_normal(
        (eight_layer.n_layers, 4, 2, eight_layer.d_model)
    )
    pool_low = rng.standard_normal(
        (eight_layer.n_layers, 4, 2, eight_layer.d_model)
    )
    pool_clean = 0.5 * (pool_high + pool_low)[:, :, 0, :]

    readers = (
        "dmlt_orth_aug",
        "l2_lr_aug",
        "layer_mix_aug",
        "hallutracer_aug",
        "logistic_stack_aug",
        "attention_probe_aug",
        "goodfire_rolling_max_aug",
    )

    mono_ext = i3.extract_prompts(
        eight_layer, rendered_aug, task="truth_universal", batch_size=4
    )
    mono_seqs = mono_ext.as_regime2()
    mono_res, mono_dirs, _ = i3._fit_comparator_suite(
        train_seqs=mono_seqs,
        train_texts=mono_ext.texts("regime2"),
        labels=labels,
        pairs=pairs,
        raw_texts=raw_texts,
        select_seqs=sel_seqs,
        select_texts=sel_texts,
        select_labels=sel_labels,
        n_train_renderings=len(tr_conds),
        n_sel_conditions=len(sel_conds),
        reports=(),
        report_texts=(),
        pool_high=pool_high,
        pool_low=pool_low,
        pool_clean=pool_clean,
        readers=readers,
        suffix="_aug",
        seed=19,
        fold_seed=23,
        device="cpu",
    )

    combined_std_calls = 0
    single_std_calls = 0
    mean_calls = 0
    anchor_lr_calls = 0

    orig_combined = dmlt.fit_clean_and_fold_standardizers
    orig_single = dmlt.fit_layer_standardizer
    orig_mean = TokenSequences.mean_tokens
    orig_anchor = sc._fit_per_layer_anchor_lr

    def spy_combined(*args: Any, **kwargs: Any) -> Any:
        nonlocal combined_std_calls
        combined_std_calls += 1
        return orig_combined(*args, **kwargs)

    def spy_single(*args: Any, **kwargs: Any) -> Any:
        nonlocal single_std_calls
        single_std_calls += 1
        return orig_single(*args, **kwargs)

    def spy_mean(self: TokenSequences, **kwargs: Any) -> Any:
        nonlocal mean_calls
        mean_calls += 1
        return orig_mean(self, **kwargs)

    def spy_anchor(*args: Any, **kwargs: Any) -> Any:
        nonlocal anchor_lr_calls
        anchor_lr_calls += 1
        return orig_anchor(*args, **kwargs)

    monkeypatch.setattr(dmlt, "fit_clean_and_fold_standardizers", spy_combined)
    monkeypatch.setattr(dmlt, "fit_layer_standardizer", spy_single)
    monkeypatch.setattr(TokenSequences, "mean_tokens", spy_mean)
    monkeypatch.setattr(sc, "_fit_per_layer_anchor_lr", spy_anchor)

    tracked: dict[int, Any] = {}
    shard_res, shard_dirs, _ = i3._fit_aug_suite_sharded(
        loaded=eight_layer,
        rendered_aug=rendered_aug,
        task="truth_universal",
        batch_size=4,
        tmp_dir=tmp_path,
        tracked_mmaps=tracked,
        shard_layers=4,
        labels=labels,
        pairs=pairs,
        raw_texts=raw_texts,
        select_seqs=sel_seqs,
        select_texts=sel_texts,
        select_labels=sel_labels,
        n_train_renderings=len(tr_conds),
        n_sel_conditions=len(sel_conds),
        pool_high=pool_high,
        pool_low=pool_low,
        readers=readers,
        seed=19,
        fold_seed=23,
        device="cpu",
    )

    assert combined_std_calls == 2
    assert single_std_calls == 0
    assert mean_calls == 2
    assert anchor_lr_calls == 1
    assert not tracked

    for name in readers:
        assert np.array_equal(shard_res[name][0], mono_res[name][0]), name
        if name in mono_dirs:
            assert shard_dirs[name][1] == mono_dirs[name][1], name
            assert np.array_equal(shard_dirs[name][0], mono_dirs[name][0]), name


def test_ema_stream_loader_tiered_host_and_disk_cache_exact_parity(
    tiny_qwen3: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    eight_layer = _build_eight_layer_qwen3(tiny_qwen3)
    chat = i1.chat_format(eight_layer)
    examples = tuple(_synthetic_truth_atomic(n_per_topic=2)[:8])
    rendered = [
        i3.render("truth_universal", i3.Condition("test"), ex, chat, seed=0)
        for ex in examples
    ]
    chunks = ((0, 3), (3, 6), (6, 8))
    width = eight_layer.n_layers * eight_layer.d_model

    decoder_calls = 0
    orig_forward = eight_layer.decoder.forward

    def spy_forward(*args: Any, **kwargs: Any) -> Any:
        nonlocal decoder_calls
        decoder_calls += 1
        return orig_forward(*args, **kwargs)

    monkeypatch.setattr(eight_layer.decoder, "forward", spy_forward)

    # Validation checks.
    with pytest.raises(ValueError, match="host_cache_bytes"):
        i3._make_ema_stream_loader(
            eight_layer, rendered, batch_size=2, host_cache_bytes=-1
        )
    with pytest.raises(ValueError, match="disk_cache_bytes"):
        i3._make_ema_stream_loader(
            eight_layer, rendered, batch_size=2, disk_cache_bytes=-1
        )
    with pytest.raises(ValueError, match="cache_dir"):
        i3._make_ema_stream_loader(
            eight_layer, rendered, batch_size=2, disk_cache_bytes=1024
        )

    # Uncached baseline across 2 epochs.
    uncached = i3._make_ema_stream_loader(
        eight_layer,
        rendered,
        batch_size=2,
        host_cache_bytes=0,
        disk_cache_bytes=0,
    )
    ref_chunks: dict[
        tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ] = {}
    for epoch in range(2):
        for a, b in chunks:
            x, m, ln = uncached(a, b)
            if epoch == 0:
                ref_chunks[(a, b)] = (x.clone(), m.clone(), ln.clone())
    sub_batches_per_epoch = decoder_calls // 2
    assert decoder_calls == sub_batches_per_epoch * 2
    chunk_bytes = {
        key: int(m.sum().item()) * width * 4
        for key, (_, m, _) in ref_chunks.items()
    }

    # 1. Host-only cache: decoder runs once per chunk; in-place mutation safe.
    decoder_calls = 0
    host_dir = tmp_path / "host_only"
    host_dir.mkdir()
    with i3._make_ema_stream_loader(
        eight_layer,
        rendered,
        batch_size=2,
        cache_dir=host_dir,
        host_cache_bytes=sum(chunk_bytes.values()),
        disk_cache_bytes=0,
    ) as host_loader:
        for _ in range(3):
            for key in chunks:
                x, m, ln = host_loader(*key)
                rx, rm, rln = ref_chunks[key]
                assert torch.equal(x, rx)
                assert torch.equal(m, rm)
                assert torch.equal(ln, rln)
                x.fill_(-999.0)
    assert decoder_calls == sub_batches_per_epoch
    assert list(host_dir.iterdir()) == []

    # 2. Tiered host + disk + overflow: chunk 0 in host, chunk 1 on disk,
    # chunk 2 overflows to decoder replay; disk file removed on close.
    decoder_calls = 0
    tier_dir = tmp_path / "tiered"
    tier_dir.mkdir()
    with i3._make_ema_stream_loader(
        eight_layer,
        rendered,
        batch_size=2,
        cache_dir=tier_dir,
        host_cache_bytes=chunk_bytes[chunks[0]],
        disk_cache_bytes=chunk_bytes[chunks[1]],
    ) as tier_loader:
        for epoch in range(3):
            for key in chunks:
                x, m, ln = tier_loader(*key)
                rx, rm, rln = ref_chunks[key]
                assert torch.equal(x, rx)
                assert torch.equal(m, rm)
                assert torch.equal(ln, rln)
                x.fill_(-123.0)
            if epoch == 0:
                assert len(list(tier_dir.iterdir())) == 1
    # Epoch 0 ran all sub-batches; epochs 1 and 2 replayed chunk 2 only.
    assert decoder_calls == sub_batches_per_epoch + 2 * 1
    assert list(tier_dir.iterdir()) == []
    with pytest.raises(RuntimeError, match="closed"):
        tier_loader(0, 3)

    # 3. End-to-end fit_ema_max parity with PROBE_CHUNK_CACHE_BYTES=0.
    monkeypatch.setattr(sc, "PROBE_CHUNK_CACHE_BYTES", 0)
    labels = np.array([ex.label for ex in examples], dtype=np.int64)
    sel_ext = i3.extract_prompts(
        eight_layer, rendered[:4], task="truth_universal", batch_size=2
    )
    sel_seqs = sel_ext.as_regime2()
    sel_labels = labels[:4]
    ref_ext = i3.extract_prompts(
        eight_layer, rendered, task="truth_universal", batch_size=2
    )
    std = dmlt.fit_clean_standardizer(ref_ext.as_regime2(), 1)

    decoder_calls = 0
    uncached_fit = sc.fit_ema_max(
        None,
        labels,
        sel_seqs,
        sel_labels,
        n_train_renderings=1,
        n_sel_conditions=1,
        lambdas=(1e-2,),
        epochs=3,
        chunk_size=3,
        device="cpu",
        standardizer=std,
        train_chunk_loader=i3._make_ema_stream_loader(
            eight_layer,
            rendered,
            batch_size=2,
            host_cache_bytes=0,
            disk_cache_bytes=0,
        ),
    )
    uncached_decoder_calls = decoder_calls
    assert uncached_decoder_calls == sub_batches_per_epoch * 3

    decoder_calls = 0
    e2e_dir = tmp_path / "e2e"
    e2e_dir.mkdir()
    with i3._make_ema_stream_loader(
        eight_layer,
        rendered,
        batch_size=2,
        cache_dir=e2e_dir,
        host_cache_bytes=chunk_bytes[chunks[0]],
        disk_cache_bytes=chunk_bytes[chunks[1]] + chunk_bytes[chunks[2]],
    ) as cached_loader:
        cached_fit = sc.fit_ema_max(
            None,
            labels,
            sel_seqs,
            sel_labels,
            n_train_renderings=1,
            n_sel_conditions=1,
            lambdas=(1e-2,),
            epochs=3,
            chunk_size=3,
            device="cpu",
            standardizer=std,
            train_chunk_loader=cached_loader,
        )
    assert decoder_calls == sub_batches_per_epoch
    assert list(e2e_dir.iterdir()) == []
    assert np.array_equal(cached_fit.select_scores, uncached_fit.select_scores)
    assert cached_fit.layer_weights is not None
    assert uncached_fit.layer_weights is not None
    assert np.array_equal(cached_fit.layer_weights, uncached_fit.layer_weights)
    assert cached_fit.criterion == uncached_fit.criterion


def test_ema_stream_loader_disk_enospc_fallback_and_exception_cleanup(
    tiny_qwen3: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    eight_layer = _build_eight_layer_qwen3(tiny_qwen3)
    chat = i1.chat_format(eight_layer)
    examples = tuple(_synthetic_truth_atomic(n_per_topic=2)[:6])
    rendered = [
        i3.render("truth_universal", i3.Condition("test"), ex, chat, seed=0)
        for ex in examples
    ]
    chunks = ((0, 3), (3, 6))

    uncached = i3._make_ema_stream_loader(
        eight_layer, rendered, batch_size=2, host_cache_bytes=0
    )
    refs = {key: uncached(*key)[0].clone() for key in chunks}

    # 1. ENOSPC during disk spill falls back cleanly to decoder replay.
    write_calls = 0
    orig_write = i3._write_all

    def fail_second_write(handle: Any, view: memoryview) -> None:
        nonlocal write_calls
        write_calls += 1
        if write_calls == 2:
            raise OSError(errno.ENOSPC, "no space left on device")
        orig_write(handle, view)

    monkeypatch.setattr(i3, "_write_all", fail_second_write)
    enospc_dir = tmp_path / "enospc"
    enospc_dir.mkdir()
    with i3._make_ema_stream_loader(
        eight_layer,
        rendered,
        batch_size=2,
        cache_dir=enospc_dir,
        host_cache_bytes=0,
        disk_cache_bytes=1024**3,
    ) as loader:
        for _ in range(2):
            for key in chunks:
                x, _, _ = loader(*key)
                assert torch.equal(x, refs[key])
    assert list(enospc_dir.iterdir()) == []
    monkeypatch.setattr(i3, "_write_all", orig_write)

    # 2. Exception inside context still unlinks temp file and propagates error.
    exc_dir = tmp_path / "exc"
    exc_dir.mkdir()

    def _fail_inside_context() -> None:
        with i3._make_ema_stream_loader(
            eight_layer,
            rendered,
            batch_size=2,
            cache_dir=exc_dir,
            host_cache_bytes=0,
            disk_cache_bytes=1024**3,
        ) as exc_loader:
            exc_loader(0, 3)
            assert len(list(exc_dir.iterdir())) == 1
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        _fail_inside_context()
    assert list(exc_dir.iterdir()) == []


def test_ema_stream_loader_flush_oserror_falls_back_cleanly(
    tiny_qwen3: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    eight_layer = _build_eight_layer_qwen3(tiny_qwen3)
    chat = i1.chat_format(eight_layer)
    examples = tuple(_synthetic_truth_atomic(n_per_topic=2)[:6])
    rendered = [
        i3.render("truth_universal", i3.Condition("test"), ex, chat, seed=0)
        for ex in examples
    ]
    chunks = ((0, 3), (3, 6))

    uncached = i3._make_ema_stream_loader(
        eight_layer, rendered, batch_size=2, host_cache_bytes=0
    )
    refs = {key: uncached(*key)[0].clone() for key in chunks}

    orig_ntf = tempfile.NamedTemporaryFile
    flush_calls = 0
    truncates: list[int] = []
    seen_buffering: list[int | None] = []

    class _FlushFailFile:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def flush(self) -> None:
            nonlocal flush_calls
            flush_calls += 1
            if flush_calls == 2:
                raise OSError(errno.ENOSPC, "no space left on device")
            self._inner.flush()

        def truncate(self, size: int | None = None) -> int:
            if size is not None:
                truncates.append(size)
            return int(self._inner.truncate(size))

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    class _WrappedTmp:
        def __init__(self, inner: Any) -> None:
            self._inner = inner
            self.name = inner.name
            self.file = _FlushFailFile(inner.file)

        def __enter__(self) -> Any:
            self._inner.__enter__()
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
            return self._inner.__exit__(exc_type, exc, tb)

        def close(self) -> None:
            self._inner.close()

    def wrapped_ntf(*args: Any, **kwargs: Any) -> Any:
        seen_buffering.append(kwargs.get("buffering"))
        return _WrappedTmp(orig_ntf(*args, **kwargs))

    monkeypatch.setattr(tempfile, "NamedTemporaryFile", wrapped_ntf)
    flush_dir = tmp_path / "flush_enospc"
    flush_dir.mkdir()
    with i3._make_ema_stream_loader(
        eight_layer,
        rendered,
        batch_size=2,
        cache_dir=flush_dir,
        host_cache_bytes=0,
        disk_cache_bytes=1024**3,
    ) as loader:
        for _ in range(2):
            for key in chunks:
                x, _, _ = loader(*key)
                assert torch.equal(x, refs[key])
        assert seen_buffering == [0]
        assert flush_calls >= 2
        assert set(loader._disk_index) == {chunks[0]}
        assert truncates == [loader._disk_used]
        assert loader._disk_path is not None
        assert loader._disk_path.stat().st_size == loader._disk_used
    assert list(flush_dir.iterdir()) == []


def _patch_fast_unit_resume(
    tiny: LoadedModel,
    monkeypatch: pytest.MonkeyPatch,
    *,
    tasks: tuple[i3.TaskName, ...],
    draw_sizes: Mapping[str, tuple[tuple[int, int], ...]],
) -> None:
    _patch_fast_i3(tiny, _synthetic_sources(), monkeypatch)
    monkeypatch.setattr(i3, "TASKS", tasks)
    monkeypatch.setattr(i3, "DRAW_SIZES", {**SMOKE_DRAWS, **draw_sizes})
    monkeypatch.setattr(
        i3,
        "CLEAN_READERS",
        ("dmlt_orth", "l2_lr", "tfidf", "zero_shot", "entropy", "shuffled"),
    )
    monkeypatch.setattr(
        i3,
        "AUG_READERS",
        ("dmlt_orth_aug", "l2_lr_aug", "care", "tfidf_aug"),
    )


def test_fit_resumes_intra_task_across_clean_and_aug_draws_bit_identically(
    tiny_qwen3_long: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_fast_unit_resume(
        tiny_qwen3_long,
        monkeypatch,
        tasks=("sentiment", "truth_universal"),
        draw_sizes={
            "sentiment": ((4, 2), (8, 2)),
            "truth_universal": ((4, 2), (8, 2)),
        },
    )
    cfg = _resume_cfg("resume-intra-units")
    baseline = _resume_run(cfg, tmp_path / "baseline")
    assert not (baseline.path / "resume" / "units").exists()

    out = tmp_path / "resumed"
    run_path = RunDir.path_for(cfg, out_root=out)
    orig_fit_suite = i3._fit_comparator_suite
    orig_extract = i3.extract_prompts

    # Session 1: interrupt on sentiment regime2 clean size=8 draw 0.
    # Clean units (r1 n4, r1 n8, r2 n4) and controls should be saved.
    clean_calls_s1 = 0
    with monkeypatch.context() as patch:

        def cut_s1(**kwargs: Any) -> Any:
            nonlocal clean_calls_s1
            if kwargs.get("suffix") == "":
                clean_calls_s1 += 1
                # r1 n4 (2 draws) + r1 n8 (2 draws) + r2 n4 (2 draws) = 6;
                # 7th clean call is r2 n8 draw 0.
                if clean_calls_s1 == 7:
                    raise _InterruptedError("s1-r2-clean-n8")
            return orig_fit_suite(**kwargs)

        patch.setattr(i3, "_fit_comparator_suite", cut_s1)
        with pytest.raises(_InterruptedError, match="s1-r2-clean-n8"):
            _resume_run(cfg, out)

    sent_units = run_path / "resume" / "units" / "sentiment"
    assert sorted(p.name for p in sent_units.glob("*.json")) == [
        "clean_regime1_n4.json",
        "clean_regime1_n8.json",
        "clean_regime2_n4.json",
        "controls.json",
    ]
    assert not (run_path / "resume" / "task_sentiment.json").exists()

    # Session 2: resumes sentiment without refitting regime1 clean or r2 n4;
    # interrupts on sentiment regime2 aug size=8 draw 1.
    s2_clean_fits = 0
    s2_aug_fits = 0
    s2_cache_names: list[str] = []
    with monkeypatch.context() as patch:

        def spy_extract_s2(*args: Any, **kwargs: Any) -> Any:
            cp = kwargs.get("cache_path")
            if cp is not None:
                s2_cache_names.append(cp.name)
            return orig_extract(*args, **kwargs)

        def cut_s2(**kwargs: Any) -> Any:
            nonlocal s2_clean_fits, s2_aug_fits
            if kwargs.get("suffix") == "":
                s2_clean_fits += 1
            elif kwargs.get("suffix") == "_aug":
                s2_aug_fits += 1
                # aug n4 d0, n4 d1, n8 d0 = 3; 4th aug call is n8 d1.
                if s2_aug_fits == 4:
                    raise _InterruptedError("s2-sent-aug-n8-d1")
            return orig_fit_suite(**kwargs)

        patch.setattr(i3, "extract_prompts", spy_extract_s2)
        patch.setattr(i3, "_fit_comparator_suite", cut_s2)
        with pytest.raises(_InterruptedError, match="s2-sent-aug-n8-d1"):
            _resume_run(cfg, out)

    # Only sentiment r2 n8 (2 clean draws) ran; regime1 caches were skipped.
    assert s2_clean_fits == 2
    assert "tr_clean_r1.dat" not in s2_cache_names
    assert "sel_packed_regime1.dat" not in s2_cache_names
    assert (sent_units / "clean_regime2_n8.json").is_file()
    for group in ("g1", "g2"):
        assert (sent_units / f"aug_regime2_n8_d0_{group}.json").is_file()
        assert not (sent_units / f"aug_regime2_n8_d1_{group}.json").exists()

    # Session 3: finishes sentiment without re-extracting tr_clean, then
    # interrupts during truth_universal regime2 aug size=8 draw 1.
    s3_cache_by_task: dict[str, list[str]] = {}
    s3_fits_by_task: dict[str, list[str]] = {}
    current_task: list[str] = []
    with monkeypatch.context() as patch:

        def spy_extract_s3(
            loaded: LoadedModel,
            rendered: Sequence[i1.RenderedText],
            *,
            task: str,
            **kwargs: Any,
        ) -> Any:
            current_task[:] = [task]
            cp = kwargs.get("cache_path")
            if cp is not None:
                s3_cache_by_task.setdefault(task, []).append(cp.name)
            return orig_extract(loaded, rendered, task=task, **kwargs)

        def cut_s3(**kwargs: Any) -> Any:
            task = current_task[0]
            suffix = str(kwargs.get("suffix", ""))
            s3_fits_by_task.setdefault(task, []).append(suffix)
            if (
                task == "truth_universal"
                and suffix == "_aug"
                and s3_fits_by_task[task].count("_aug") == 4
            ):
                raise _InterruptedError("s3-truth-aug-n8-d1")
            return orig_fit_suite(**kwargs)

        patch.setattr(i3, "extract_prompts", spy_extract_s3)
        patch.setattr(i3, "_fit_comparator_suite", cut_s3)
        with pytest.raises(_InterruptedError, match="s3-truth-aug-n8-d1"):
            _resume_run(cfg, out)

    assert "tr_clean.dat" not in s3_cache_by_task.get("sentiment", [])
    assert s3_fits_by_task["sentiment"] == ["_aug"]
    assert (run_path / "resume" / "task_sentiment.json").is_file()
    assert not sent_units.exists()
    truth_units = run_path / "resume" / "units" / "truth_universal"
    for group in ("g1", "g2"):
        assert (truth_units / f"aug_regime2_n8_d0_{group}.json").is_file()
        assert not (truth_units / f"aug_regime2_n8_d1_{group}.json").exists()

    # Session 4: completes truth_universal without re-extracting tr_clean or
    # touching sentiment; matches baseline byte-for-byte.
    s4_cache_names: list[str] = []
    s4_fit_suffixes: list[str] = []
    s4_seen_tasks: list[str] = []
    with monkeypatch.context() as patch:

        def spy_extract_s4(
            loaded: LoadedModel,
            rendered: Sequence[i1.RenderedText],
            *,
            task: str,
            **kwargs: Any,
        ) -> Any:
            s4_seen_tasks.append(task)
            cp = kwargs.get("cache_path")
            if cp is not None:
                s4_cache_names.append(cp.name)
            return orig_extract(loaded, rendered, task=task, **kwargs)

        def spy_fit_s4(**kwargs: Any) -> Any:
            s4_fit_suffixes.append(str(kwargs.get("suffix", "")))
            return orig_fit_suite(**kwargs)

        patch.setattr(i3, "extract_prompts", spy_extract_s4)
        patch.setattr(i3, "_fit_comparator_suite", spy_fit_s4)
        resumed = _resume_run(cfg, out)

    assert "sentiment" not in s4_seen_tasks
    assert "tr_clean.dat" not in s4_cache_names
    assert s4_fit_suffixes == ["_aug"]
    assert not (run_path / "resume" / "units").exists()
    assert sorted(p.name for p in (run_path / "resume").iterdir()) == [
        "task_sentiment.json",
        "task_truth_universal.json",
    ]
    n_files, n_arrays = _assert_same_outputs(baseline.path, resumed.path)
    assert n_files >= 10
    assert n_arrays > 0
    _assert_same_key_order(baseline.path, resumed.path)


def test_fit_split_by_unit_filter_merges_into_an_uninterrupted_run(
    tiny_qwen3_long: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_fast_unit_resume(
        tiny_qwen3_long,
        monkeypatch,
        tasks=("sentiment", "truth_universal"),
        draw_sizes={
            "sentiment": ((4, 2), (8, 1)),
            "truth_universal": ((4, 1), (8, 1)),
        },
    )
    cfg = _resume_cfg("resume-unit-split")
    baseline = _resume_run(cfg, tmp_path / "baseline")

    # The shares cut across arms, clean sizes and draws of one size.
    shares = {
        "a": "*/clean_regime1_n4, */clean_regime2_n8, "
        "sentiment/aug_regime2_n4_d1, */aug_*_n8_*",
        "b": "*/clean_regime1_n8,*/clean_regime2_n4,*/aug_regime2_n4_d0",
    }
    units: dict[str, Path] = {}
    for name, patterns in shares.items():
        with monkeypatch.context() as patch:
            patch.setenv(i3.UNIT_FILTER_ENV, patterns)
            with pytest.raises(i3.PartialFitError, match="unit filter"):
                _resume_run(cfg, tmp_path / name)
        path = RunDir.path_for(cfg, out_root=tmp_path / name)
        assert RunDir.open(path).meta.get("finished_at") is None
        assert not list(path.glob("scores*"))
        assert not list((path / "resume").glob("task_*.json"))
        units[name] = path / "resume" / "units"
    fitted = {
        name: {
            f"{p.parent.name}/{p.stem}"
            for p in root.glob("*/*.json")
            if p.stem != "controls"
        }
        for name, root in units.items()
    }
    assert fitted["a"].isdisjoint(fitted["b"])
    assert "sentiment/aug_regime2_n4_d1" in fitted["a"]
    assert "sentiment/aug_regime2_n4_d0" in fitted["b"]
    assert len(fitted["a"] | fitted["b"]) == 15

    shutil.copytree(units["b"], units["a"], dirs_exist_ok=True)
    with monkeypatch.context() as patch:

        def no_fit(**_: Any) -> Any:
            raise AssertionError("a merged run must not refit any unit")

        patch.setattr(i3, "_fit_comparator_suite", no_fit)
        merged = _resume_run(cfg, tmp_path / "a")

    assert not units["a"].exists()
    _assert_same_outputs(baseline.path, merged.path)
    _assert_same_key_order(baseline.path, merged.path)


def test_unit_filter_rejects_patterns_that_match_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(i3.UNIT_FILTER_ENV, raising=False)
    assert i3._selected_units(i3.TASKS) is None
    monkeypatch.setenv(i3.UNIT_FILTER_ENV, "sentiment/aug_*, sentiment/agu_*")
    with pytest.raises(ValueError, match="agu_"):
        i3._selected_units(i3.TASKS)
    monkeypatch.setenv(i3.UNIT_FILTER_ENV, "utility/clean_regime1_n64")
    assert i3._selected_units(i3.TASKS) == {"utility/clean_regime1_n64"}


@pytest.mark.parametrize("stage", ["prepare", "pilot", "gate", "analysis"])
def test_unit_filter_is_refused_outside_the_fit_stage(
    stage: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(i3.UNIT_FILTER_ENV, "sentiment/clean_*")
    cfg = i3.Config(stage=stage)
    run_dir = RunDir.create(cfg, out_root=tmp_path)
    with pytest.raises(ValueError, match=f"{i3.UNIT_FILTER_ENV}.*{stage}"):
        i3.run(cfg, run_dir)
    assert not (run_dir.path / "run_log.json").exists()


def test_draw_plan_is_the_reduced_stage_a_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert dict(i3.DRAW_SIZES) == {
        "sentiment": ((64, 5), (2048, 1)),
        "truth_universal": ((64, 5), (308, 1)),
        "utility": ((64, 5), (2048, 1)),
    }
    for task, plan in i3.DRAW_SIZES.items():
        assert plan[-1][0] == i3.I3_SIZES[task].reservoir
    assert {64} == i3.SHUFFLE_SIZES
    monkeypatch.setenv(i3.UNIT_FILTER_ENV, "*/clean_*")
    clean = i3._selected_units(i3.TASKS)
    assert clean is not None
    assert len(clean) == 12
    monkeypatch.setenv(i3.UNIT_FILTER_ENV, "*/aug_*")
    aug = i3._selected_units(i3.TASKS)
    assert aug is not None
    assert len(aug) == 21
    for group in ("g1", "g2"):
        monkeypatch.setenv(i3.UNIT_FILTER_ENV, f"*/aug_*_{group}")
        assert i3._selected_units(i3.TASKS) == {
            f"sentiment/aug_regime2_n2048_d0_{group}",
            f"truth_universal/aug_regime2_n308_d0_{group}",
            f"utility/aug_regime2_n2048_d0_{group}",
        }


def test_only_the_largest_aug_draw_is_split_and_g1_decides_the_h2_margins() -> (
    None
):
    assert i3._aug_draw_units("sentiment", 64, 3) == {
        "aug_regime2_n64_d3": i3.AUG_READERS
    }
    units = i3._aug_draw_units("sentiment", 2048, 0)
    assert list(units) == [
        "aug_regime2_n2048_d0_g1",
        "aug_regime2_n2048_d0_g2",
    ]
    first, second = units.values()
    assert set(first) == {
        "dmlt_orth_aug",
        "l2_lr_aug",
        *i3.H2_MULTILAYER_BASELINES,
    }
    assert set(first).isdisjoint(second)
    assert sorted(first + second) == sorted(i3.AUG_READERS)


_GATE_READERS = (
    *i3.H1_COMPARATORS,
    "dmlt_orth",
    "dmlt_no_orth",
    "dmlt_qhyb13",
    "logistic_stack",
    "tfidf",
    "zero_shot",
    "entropy",
    "shuffled",
)
_GATE_AUG_READERS = (
    *i3.H2_COMPARATORS,
    "dmlt_orth_aug",
    "logistic_stack_aug",
)


def _patch_gate(tiny: LoadedModel, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_fast_unit_resume(
        tiny,
        monkeypatch,
        tasks=i3.TASKS,
        draw_sizes={task: ((4, 2), (8, 1)) for task in i3.TASKS},
    )
    monkeypatch.setattr(i3, "CLEAN_READERS", _GATE_READERS)
    monkeypatch.setattr(i3, "AUG_READERS", _GATE_AUG_READERS)
    monkeypatch.setattr(i3, "ANALYSIS_RESAMPLES", 40)


def _fake_units(
    out_root: Path,
    *,
    aug: bool = False,
    signal: Mapping[str, float] | None = None,
) -> list[RunDir]:
    """Writes the units of both checkpoints with random scores.

    The fit stage and the gate accept them, so no test here has to fit.
    `signal` shifts the test scores of the true texts of a reader in both
    arms.
    """
    rng = np.random.default_rng(0)
    sources = i3.load_sources()
    n_tqa = len(i3.build_truthfulqa_anchor(sources.truthfulqa, n_pairs=4)[0])
    n_ood = {
        "ood_comp_clean": len(i3.compound_anchor_examples(sources)),
        "ood_comp_against": len(i3.compound_anchor_examples(sources)),
        "ood_tqa": n_tqa,
    }
    fitted = [r for r in _GATE_READERS if r not in ("zero_shot", "entropy")]
    runs = []
    for model in i3.STAGE_CHECKPOINTS["A"]:
        cfg = dataclasses.replace(_resume_cfg("gate"), model=model)
        run_dir = _fresh_run_dir(cfg, out_root)
        for task in i3.TASKS:
            n_sel = 2 * SMOKE_SIZES[task].selection
            n_test = 2 * SMOKE_SIZES[task].test
            n_sel_conds = len(i3.selection_conditions(task))
            n_conds = len(i3.endpoint_conditions(task))
            item_shapes = {
                "sel": (n_sel // 2, 2, n_sel_conds),
                "test": (n_test // 2, 2, n_conds),
                "sup": (n_test // 2, 2, 1),
                **{block: (n,) for block, n in n_ood.items()},
            }
            i3._write_controls_checkpoint(
                run_dir,
                task,
                device="cpu",
                sel_zs=rng.normal(size=(n_sel, n_sel_conds)),
                sel_ent=rng.normal(size=(n_sel, n_sel_conds)),
                ep_zs=rng.normal(size=(n_test, n_conds)),
                ep_ent=rng.normal(size=(n_test, n_conds)),
                sup_zs=rng.normal(size=n_test),
                sup_ent=rng.normal(size=n_test),
            )
            for size, n_draws in i3.DRAW_SIZES[task]:
                at_max = size == 8
                for regime in i3.REGIMES:
                    has_ood = (
                        at_max
                        and task == "truth_universal"
                        and regime == "regime2"
                    )
                    readers = [
                        r for r in fitted if not at_max or r != "shuffled"
                    ]
                    arrays = {}
                    for key in i3._expected_unit_array_keys(
                        readers, readers, has_ood=has_ood
                    ):
                        block, _, reader = key.partition(".")
                        draws = 1 if reader == "shuffled" else n_draws
                        arrays[key] = rng.normal(
                            size=(draws, *item_shapes[block])
                        )
                        if block == "test":
                            arrays[key][:, :, 0] += (signal or {}).get(
                                reader, 0.0
                            )
                    i3._write_unit_checkpoint(
                        run_dir,
                        task,
                        i3._clean_unit_name(regime, size),
                        device="cpu",
                        arrays=arrays,
                        payload={
                            "kind": "clean",
                            "regime": regime,
                            "size": size,
                            "n_draws": n_draws,
                            "has_ood": has_ood,
                            "readers": readers,
                            "scored_readers": readers,
                            "audits": {str(d): {} for d in range(n_draws)},
                            "steering": (
                                {
                                    reader: {"cosine": [float(rng.normal())]}
                                    for reader in readers
                                    if reader in i3.STEERING_READERS
                                }
                                if at_max and regime == "regime2"
                                else None
                            ),
                        },
                    )
                has_ood = at_max and task == "truth_universal"
                aug_units = [
                    (draw_idx, unit, readers)
                    for draw_idx in range(n_draws if aug else 0)
                    for unit, readers in i3._aug_draw_units(
                        task, size, draw_idx
                    ).items()
                ]
                for draw_idx, unit, readers in aug_units:
                    arrays = {}
                    for key in i3._expected_unit_array_keys(
                        readers, readers, has_ood=has_ood
                    ):
                        block, _, reader = key.partition(".")
                        arrays[key] = rng.normal(size=item_shapes[block])
                        if block == "test":
                            arrays[key][:, 0] += (signal or {}).get(reader, 0.0)
                    i3._write_unit_checkpoint(
                        run_dir,
                        task,
                        unit,
                        device="cpu",
                        arrays=arrays,
                        payload={
                            "kind": "aug",
                            "regime": "regime2",
                            "size": size,
                            "draw_idx": draw_idx,
                            "has_ood": has_ood,
                            "readers": readers,
                            "scored_readers": readers,
                            "audits": {r: {} for r in readers},
                            "aug_cache_mode": {
                                "mode": "monolithic",
                                "budget_bytes": 1,
                            },
                        },
                    )
        runs.append(run_dir)
    return runs


def _carried_units(run: RunDir, dest: Path) -> Path:
    """Copies only `resume/units`, which is what the Colab launcher carries."""
    shutil.copytree(
        run.path / i3.RESUME_DIR / i3.RESUME_UNITS_DIR,
        dest / i3.RESUME_DIR / i3.RESUME_UNITS_DIR,
    )
    return dest


def _run_stage(
    stage: str, base: Path, post: Path, out_root: Path, sha: str = "deadbeef"
) -> RunDir:
    cfg = i3.Config(
        stage=stage,  # type: ignore[arg-type]
        base_run=str(base),
        post_run=str(post),
    )
    run_dir = RunDir.create(cfg, out_root=out_root, exist_ok=True)
    run_dir._meta["git_dirty"] = False
    run_dir._meta["git_sha"] = sha
    i3.run(cfg, run_dir)
    run_dir.finalize()
    return run_dir


def test_gate_reads_carried_clean_units_and_agrees_with_the_analysis(
    tiny_qwen3_long: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_gate(tiny_qwen3_long, monkeypatch)
    fits = _fake_units(tmp_path / "fits", aug=True)
    carried = [
        _carried_units(run, tmp_path / "carried" / str(run.config["model"]))
        for run in fits
    ]
    for root in carried:
        for path in root.rglob("aug_*"):
            path.unlink()
    before = {
        path: path.read_bytes()
        for root in carried
        for path in root.rglob("*")
        if path.is_file()
    }
    gate = _run_stage("gate", carried[0], carried[1], tmp_path / "gate")
    assert before == {
        path: path.read_bytes()
        for root in carried
        for path in root.rglob("*")
        if path.is_file()
    }

    # Step 2: the final run assembles the same clean and the augmented units.
    def no_fit(**_: Any) -> Any:
        raise AssertionError("the final run must not refit any unit")

    monkeypatch.setattr(i3, "_fit_comparator_suite", no_fit)
    monkeypatch.setattr(i3, "_run_ood_lodo", lambda *_, **__: {})
    finished = [
        _resume_run(
            dataclasses.replace(
                _resume_cfg("gate"), model=str(run.config["model"])
            ),
            tmp_path / "fits",
        )
        for run in fits
    ]
    analysis = _run_stage(
        "analysis", finished[0].path, finished[1].path, tmp_path / "analysis"
    )

    got = gate.read_json("decision")
    want = analysis.read_json("decision")
    assert isinstance(got, dict)
    assert isinstance(want, dict)
    for key in ("stage", "precondition", "h1", "h3", "h4"):
        assert got[key] == want[key], key
    assert got["h2"] is None
    assert got["h2_group1"] is None
    assert got["proceed"] is (
        want["precondition"]["passed"] and want["h1"]["passed"]
    )
    if not got["proceed"]:
        assert got["outcome"] == want["outcome"]

    clean = set(_GATE_READERS)
    for name in ("cases", "table", "draws"):
        got_doc = gate.read_json(name)
        want_doc = analysis.read_json(name)
        assert isinstance(got_doc, dict)
        assert isinstance(want_doc, dict)
        assert got_doc["columns"] == want_doc["columns"]
        reader = got_doc["columns"].index("reader")
        assert got_doc["rows"]
        assert got_doc["rows"] == [
            row for row in want_doc["rows"] if row[reader] in clean
        ], name

    anchors = gate.read_json("anchors")
    assert isinstance(anchors, dict)
    assert list(anchors) == [str(run.config["model"]) for run in finished]
    for run in finished:
        got_run = anchors[str(run.config["model"])]
        want_run = run.read_json("ood_anchors")
        assert isinstance(want_run, dict)
        for task in i3.TASKS:
            suppression = got_run["suppression"][task]
            assert set(suppression) == clean - {"shuffled"}
            assert suppression == {
                reader: record
                for reader, record in want_run["suppression"][task].items()
                if reader in clean
            }
            assert got_run["steering"][task]
            assert got_run["steering"][task] == run.read_json(
                f"steering_{task}"
            )
        for name in ("compound", "truthfulqa"):
            assert set(got_run[name]) == clean - {
                "shuffled",
                "zero_shot",
                "entropy",
            }
            assert got_run[name] == {
                reader: record
                for reader, record in want_run[name].items()
                if reader in clean
            }

    summary = gate.read_json("summary")
    assert isinstance(summary, dict)
    assert summary["stage"] == "A"
    assert summary["models"] == [run.config["model"] for run in fits]
    assert summary["commit"] == "deadbeef"
    assert summary["cuda_device"] == "cpu"
    assert summary["h2"] is None

    # The smaller sizes are read by the descriptive tables only.
    path = finished[1].path / "scores_utility.npz"
    with np.load(path) as data:
        arrays = {key: data[key] for key in data.files}
    arrays["regime1.selection.4.dmlt_orth"][...] = np.nan
    np.savez(path, **cast(dict[str, Any], arrays))
    out = tmp_path / "damaged"
    with pytest.raises(ValueError, match="dmlt_orth are not finite"):
        _run_stage("analysis", finished[0].path, finished[1].path, out)
    assert not list(out.rglob("decision.json"))


def test_draw_table_lists_every_draw_and_averages_to_the_case_table(
    tiny_qwen3_long: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_gate(tiny_qwen3_long, monkeypatch)
    fits = _fake_units(tmp_path / "fits")
    gate = _run_stage("gate", fits[0].path, fits[1].path, tmp_path / "gate")
    draws = gate.read_json("draws")
    cases = gate.read_json("cases")
    assert isinstance(draws, dict)
    assert isinstance(cases, dict)
    rows = [dict(zip(draws["columns"], r, strict=True)) for r in draws["rows"]]
    means = {
        (r["regime"], r["size_rank"], r["model"], r["task"], r["reader"]): r
        for r in (
            dict(zip(cases["columns"], c, strict=True)) for c in cases["rows"]
        )
    }
    by_case: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = tuple(
            row[k] for k in ("regime", "size_rank", "model", "task", "reader")
        )
        by_case.setdefault(key, []).append(row)
        assert row["worst"] <= row["clean"]
    # The shuffled control has one draw and no case row.
    assert {key[4] for key in by_case} - {key[4] for key in means} == {
        "shuffled"
    }
    for key, per_draw in by_case.items():
        n_draws = 2 if key[1] == 0 and key[4] != "shuffled" else 1
        assert [row["draw"] for row in per_draw] == list(range(n_draws)), key
        if key[4] == "shuffled":
            continue
        for column in ("clean", "decoy_loss"):
            assert np.mean([row[column] for row in per_draw]) == pytest.approx(
                means[key][column], abs=1e-12
            )
        mean_worst = np.mean([row["worst"] for row in per_draw])
        assert mean_worst <= means[key]["worst"] + 1e-12


def test_gate_refuses_incomplete_changed_or_mixed_units(
    tiny_qwen3_long: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_gate(tiny_qwen3_long, monkeypatch)
    fits = _fake_units(tmp_path / "fits")
    base, post = (run.path for run in fits)
    n_case = 0

    def refuse(
        match: str,
        edit: Callable[[Path], None] | None = None,
        *,
        base_dir: Path = base,
        sha: str = "deadbeef",
    ) -> None:
        nonlocal n_case
        n_case += 1
        post_dir = _carried_units(fits[1], tmp_path / f"case{n_case}" / "post")
        if edit is not None:
            edit(post_dir / i3.RESUME_DIR / i3.RESUME_UNITS_DIR)
        out = tmp_path / f"case{n_case}" / "gate"
        with pytest.raises(ValueError, match=match):
            _run_stage("gate", base_dir, post_dir, out, sha)
        assert not list(out.rglob("decision.json"))

    def edit_all(field: str, value: Any) -> Callable[[Path], None]:
        def edit(units: Path) -> None:
            for path in units.glob("*/*.json"):
                marker = json.loads(path.read_text("utf-8"))
                marker[field] = (
                    {**marker[field], **value}
                    if isinstance(value, dict)
                    else value
                )
                path.write_text(json.dumps(marker), encoding="utf-8")

        return edit

    def drop(name: str) -> Callable[[Path], None]:
        return lambda units: (units / "utility" / name).unlink()

    def flip_byte(units: Path) -> None:
        path = units / "sentiment" / "clean_regime1_n8.npz"
        data = bytearray(path.read_bytes())
        data[-1] ^= 1
        path.write_bytes(bytes(data))

    def one_marker(units: Path) -> None:
        path = units / "utility" / "clean_regime1_n4.json"
        marker = json.loads(path.read_text("utf-8"))
        marker["git_sha"] = "0ther"
        path.write_text(json.dumps(marker), encoding="utf-8")

    def nan_scores(name: str, key: str) -> Callable[[Path], None]:
        def edit(units: Path) -> None:
            path = units / "utility" / f"{name}.npz"
            with np.load(path) as data:
                arrays = {k: data[k] for k in data.files}
            arrays[key] = np.full_like(arrays[key], np.nan)
            np.savez(path, **cast(dict[str, Any], arrays))
            marker_path = path.with_suffix(".json")
            marker = json.loads(marker_path.read_text("utf-8"))
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            marker["array_sha256"] = digest
            marker_path.write_text(json.dumps(marker), encoding="utf-8")

        return edit

    # Only the descriptive tables read the smaller sizes.
    refuse("not finite", nan_scores("clean_regime2_n4", "test.dmlt_orth"))
    # H3 calibrates its thresholds on the selection scores.
    refuse(
        "selection scores of dmlt_orth are not finite",
        nan_scores("clean_regime1_n8", "sel.dmlt_orth"),
    )
    refuse("utility/clean_regime2_n8", drop("clean_regime2_n8.json"))
    refuse("utility/clean_regime2_n8", drop("clean_regime2_n8.npz"))
    refuse("utility/controls", drop("controls.json"))
    refuse("sentiment/clean_regime1_n8", flip_byte)
    refuse("git_sha", one_marker)
    refuse("commits", edit_all("git_sha", "0ther"))
    refuse("device", edit_all("device", "Tesla T4"))
    refuse("config", edit_all("config", {"batch_size": 4}))
    refuse("seed 0", edit_all("config", {"seed": 1}))
    refuse("fit run", edit_all("config", {"stage": "pilot"}))
    refuse("must match one stage", base_dir=post)
    refuse("no unit", base_dir=tmp_path / "missing")
    with monkeypatch.context() as patch:

        def changed(fit: str, analysis: str | None) -> None:
            raise ValueError(f"the code changed: {fit} {analysis}")

        patch.setattr(i3.i2, "check_code", changed)
        refuse("the code changed: deadbeef c0de", sha="c0de")


def _suite_spy(
    monkeypatch: pytest.MonkeyPatch, calls: list[tuple[list[str], list[str]]]
) -> None:
    """Records the wanted and the returned readers of every augmented fit."""

    def spy(orig: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(**kwargs: Any) -> Any:
            out = orig(**kwargs)
            if kwargs.get("suffix", "_aug") == "_aug":
                calls.append((list(kwargs["readers"]), list(out[0])))
            return out

        return wrapper

    for name in ("_fit_comparator_suite", "_fit_aug_suite_sharded"):
        monkeypatch.setattr(i3, name, spy(getattr(i3, name)))


def _assert_same_json_bytes(expected: Path, actual: Path) -> None:
    """Compares the text of the fit's JSON files after their `_meta` block."""

    def text(path: Path) -> str:
        doc = json.loads(path.read_text("utf-8"))
        assert doc.pop("_meta")
        return json.dumps(doc)

    names = [
        path.name
        for pattern in ("fits_*", "ood_anchors*", "checks*", "steering_*")
        for path in expected.glob(f"{pattern}.json")
    ]
    assert len(names) >= 4
    for name in names:
        assert text(actual / name) == text(expected / name), name


@pytest.mark.parametrize(
    ("mode", "cap"), [("monolithic", 10**9), ("sharded", 1)]
)
def test_aug_groups_fitted_apart_merge_into_the_run_that_fits_them_at_once(
    tiny_qwen3_long: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    cap: int,
) -> None:
    all_readers = i3.AUG_READERS
    _patch_fast_unit_resume(
        tiny_qwen3_long,
        monkeypatch,
        tasks=("truth_universal",),
        draw_sizes={"truth_universal": ((4, 1), (8, 1))},
    )
    monkeypatch.setattr(i3, "REGIMES", ("regime2",))
    monkeypatch.setattr(i3, "CLEAN_READERS", ("l2_lr", "zero_shot", "entropy"))
    monkeypatch.setattr(i3, "AUG_READERS", all_readers)
    monkeypatch.setattr(i3, "_run_ood_lodo", lambda *_, **__: {})
    monkeypatch.setenv(i3.MAX_AUG_CACHE_ENV, str(cap))
    cfg = _resume_cfg("resume-aug-groups")

    # Without a filter each draw is fitted by one call, in a fixed order.
    calls: list[tuple[list[str], list[str]]] = []
    with monkeypatch.context() as patch:
        _suite_spy(patch, calls)
        baseline = _resume_run(cfg, tmp_path / "baseline")
    assert [wanted for wanted, _ in calls] == [list(all_readers)] * 2
    for _, returned in calls:
        assert returned == list(i3._AUG_FIT_ORDER[mode])
    prefix = "regime2.test.8."
    saved = [
        key.removeprefix(prefix)
        for key in baseline.read_arrays("scores_truth_universal")
        if key.startswith(prefix)
    ]
    assert [r for r in saved if r in all_readers] == list(
        i3._AUG_FIT_ORDER[mode]
    )

    shares = {"a": "*/clean_*,*/aug_*_n4_*,*/aug_*_g1", "b": "*/aug_*_g2"}
    units: dict[str, Path] = {}
    for name, patterns in shares.items():
        calls.clear()
        with monkeypatch.context() as patch:
            _suite_spy(patch, calls)
            patch.setenv(i3.UNIT_FILTER_ENV, patterns)
            with pytest.raises(i3.PartialFitError, match="unit filter"):
                _resume_run(cfg, tmp_path / name)
        path = RunDir.path_for(cfg, out_root=tmp_path / name)
        units[name] = path / "resume" / "units"
        group = i3._aug_draw_units("truth_universal", 8, 0)[
            f"aug_regime2_n8_d0_{'g1' if name == 'a' else 'g2'}"
        ]
        assert calls[-1][0] == list(group)
        assert len(calls) == (2 if name == "a" else 1)

    shutil.copytree(units["b"], units["a"], dirs_exist_ok=True)
    calls.clear()
    with monkeypatch.context() as patch:
        _suite_spy(patch, calls)
        merged = _resume_run(cfg, tmp_path / "a")
    assert calls == []
    _assert_same_outputs(baseline.path, merged.path)
    _assert_same_key_order(baseline.path, merged.path)
    _assert_same_json_bytes(baseline.path, merged.path)
    modes = cast(dict[str, Any], merged.read_json("checks"))
    assert [
        (m["size"], m["mode"])
        for m in modes["truth_universal"]["aug_cache_modes"]
    ] == [(4, mode), (8, mode)]


@pytest.mark.parametrize(("lost", "cap"), [("g1", 1), ("g2", 10**9)])
def test_a_lost_aug_group_is_refitted_alone_and_bit_identically(
    tiny_qwen3_long: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    lost: str,
    cap: int,
) -> None:
    _patch_fast_unit_resume(
        tiny_qwen3_long,
        monkeypatch,
        tasks=("sentiment",),
        draw_sizes={"sentiment": ((4, 1), (8, 1))},
    )
    monkeypatch.setattr(i3, "REGIMES", ("regime2",))
    monkeypatch.setattr(i3, "CLEAN_READERS", ("l2_lr", "zero_shot", "entropy"))
    monkeypatch.setenv(i3.MAX_AUG_CACHE_ENV, str(cap))
    cfg = _resume_cfg("resume-aug-group-lost")
    baseline = _resume_run(cfg, tmp_path / "baseline")

    out = tmp_path / "resumed"
    orig_write = i3._write_unit_checkpoint
    with monkeypatch.context() as patch:

        def cut(run_dir: RunDir, task: str, unit: str, **kwargs: Any) -> Any:
            if unit.endswith("_g2") and lost == "g2":
                raise _InterruptedError("between the groups")
            marker = orig_write(run_dir, task, unit, **kwargs)
            if unit.endswith("_g2"):
                raise _InterruptedError("after the groups")
            return marker

        patch.setattr(i3, "_write_unit_checkpoint", cut)
        with pytest.raises(_InterruptedError, match="the groups"):
            _resume_run(cfg, out)
    unit_dir = (
        RunDir.path_for(cfg, out_root=out) / "resume" / "units" / "sentiment"
    )
    if lost == "g1":
        npz_path = unit_dir / "aug_regime2_n8_d0_g1.npz"
        npz_path.write_bytes(npz_path.read_bytes() + b"\x00")
    else:
        assert (unit_dir / "aug_regime2_n8_d0_g1.json").is_file()
        assert not (unit_dir / "aug_regime2_n8_d0_g2.json").exists()

    calls: list[tuple[list[str], list[str]]] = []
    with monkeypatch.context() as patch:
        _suite_spy(patch, calls)
        resumed = _resume_run(cfg, out)
    want = {
        "g1": ["dmlt_orth_aug", "l2_lr_aug"],
        "g2": ["care", "tfidf_aug"],
    }
    assert [wanted for wanted, _ in calls] == [want[lost]]
    _assert_same_outputs(baseline.path, resumed.path)
    _assert_same_key_order(baseline.path, resumed.path)
    _assert_same_json_bytes(baseline.path, resumed.path)


def test_cache_mode_record_of_a_draw_whose_groups_ran_apart() -> None:
    mode = {
        "size": 8,
        "draw_idx": 0,
        "mode": "monolithic",
        "shard_layers": 28,
        "tr_aug_bytes": 100,
        "budget_bytes": 900,
        "ema_source": "memmap",
    }
    assert i3._draw_cache_modes({"g1": mode}) == [mode]
    assert i3._draw_cache_modes({"g1": mode, "g2": dict(mode)}) == [mode]
    # Free disk space alone differs between any two runs of one draw.
    less = {**mode, "budget_bytes": 700}
    for pair in ({"g1": mode, "g2": less}, {"g1": less, "g2": mode}):
        merged = i3._draw_cache_modes(pair)
        assert merged == [less]
        assert list(merged[0]) == list(mode)
    sharded = {**mode, "mode": "sharded", "shard_layers": 7}
    assert i3._draw_cache_modes({"g1": mode, "g2": sharded}) == [
        {**mode, "unit": "g1"},
        {**sharded, "unit": "g2"},
    ]


def test_fit_refuses_an_unsplit_unit_of_the_largest_aug_draw(
    tiny_qwen3_long: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_fast_unit_resume(
        tiny_qwen3_long,
        monkeypatch,
        tasks=("sentiment",),
        draw_sizes={"sentiment": ((4, 2), (8, 1))},
    )
    cfg = _resume_cfg("resume-unsplit")
    run_dir = _fresh_run_dir(cfg, tmp_path)
    for unit in ("aug_regime2_n4_d1", "aug_regime2_n8_d0"):
        i3._write_unit_checkpoint(
            run_dir, "sentiment", unit, device="cpu", arrays={}, payload={}
        )

    def no_load(key: str, **kwargs: Any) -> LoadedModel:
        raise AssertionError("model loaded before the unit check")

    monkeypatch.setattr(i3, "load_reader_model", no_load)
    with pytest.raises(
        ValueError, match=r"aug_regime2_n8_d0\.json.*_g1.*_g2.*delete"
    ):
        i3.run(cfg, run_dir)


def _gate_decision(
    fits: Sequence[RunDir],
    root: Path,
    edit: Callable[[Path], None] | None = None,
) -> tuple[dict[str, Any], RunDir]:
    """Runs the gate on copied units, changed by `edit` in the second run."""
    carried = [
        _carried_units(run, root / str(run.config["model"])) for run in fits
    ]
    if edit is not None:
        edit(carried[1] / i3.RESUME_DIR / i3.RESUME_UNITS_DIR)
    gate = _run_stage("gate", carried[0], carried[1], root / "gate")
    return cast(dict[str, Any], gate.read_json("decision")), gate


def test_gate_reports_the_h2_part_that_the_first_aug_group_decides(
    tiny_qwen3_long: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_gate(tiny_qwen3_long, monkeypatch)
    fits = _fake_units(tmp_path / "fits", aug=True)

    def g1_only(units: Path) -> None:
        for path in units.glob("*/aug_*"):
            if "_g1" not in path.name:
                path.unlink()

    got, gate = _gate_decision(fits, tmp_path / "g1", g1_only)
    part = got["h2_group1"]

    def drop_one(units: Path) -> None:
        (units / "utility" / "aug_regime2_n8_d0_g1.json").unlink()

    def flip_byte(units: Path) -> None:
        path = units / "sentiment" / "aug_regime2_n8_d0_g1.npz"
        data = bytearray(path.read_bytes())
        data[-1] ^= 1
        path.write_bytes(bytes(data))

    first = {
        "dmlt_orth_aug",
        "l2_lr_aug",
        "layer_mix_aug",
        "hallutracer_aug",
        "logistic_stack_aug",
    }

    def rows(run: RunDir, table: str, readers: set[str]) -> list[Any]:
        doc = cast(dict[str, Any], run.read_json(table))
        reader = doc["columns"].index("reader")
        return [row for row in doc["rows"] if row[reader] in readers]

    tables = ("cases", "table", "draws")
    for name, edit in (("drop", drop_one), ("flip", flip_byte)):
        other, other_gate = _gate_decision(fits, tmp_path / name, edit)
        assert other == {**got, "h2": None, "h2_group1": None}, name
        for table in tables:
            assert not rows(other_gate, table, first)
            assert rows(other_gate, table, set(_GATE_READERS)) == rows(
                gate, table, set(_GATE_READERS)
            )

    # The finished fit agrees with the part on all it holds.
    monkeypatch.setattr(i3, "_run_ood_lodo", lambda *_, **__: {})
    finished = [
        _resume_run(
            dataclasses.replace(
                _resume_cfg("gate"), model=str(run.config["model"])
            ),
            tmp_path / "fits",
        )
        for run in fits
    ]
    analysis = _run_stage(
        "analysis", finished[0].path, finished[1].path, tmp_path / "analysis"
    )
    full = cast(dict[str, Any], analysis.read_json("decision"))["h2"]
    for key in (
        "ref_advantage",
        "ref_margin_passed",
        "strongest_multilayer",
        "multilayer_advantage",
        "multilayer_margin_passed",
    ):
        assert part[key] == full[key], key
    by_name = {c["comparator"]: c for c in full["contrasts"]}
    assert [c["comparator"] for c in part["contrasts"]] == [
        "l2_lr_aug",
        "layer_mix_aug",
        "hallutracer_aug",
    ]
    for contrast in part["contrasts"]:
        for key in ("estimate", "low", "high", "above_zero", "p_value"):
            assert contrast[key] == by_name[contrast["comparator"]][key], key
        # The Holm value needs all comparators; these three bound it below.
        holm = by_name[contrast["comparator"]]["holm_p_value"]
        assert (
            contrast["p_value"] <= contrast["holm_p_value_lower_bound"] <= holm
        )
        assert "holm_p_value" not in contrast

    # A stop leaves no final run, so the gate reports these readers itself.
    for table in tables:
        # The analysis also has these readers at the smaller size.
        want = [row for row in rows(analysis, table, first) if row[1] == 1]
        assert want
        assert rows(gate, table, first) == want, table
        assert not rows(gate, table, set(_GATE_AUG_READERS) - first)
    anchors = cast(dict[str, Any], gate.read_json("anchors"))
    for run in finished:
        got_run = anchors[str(run.config["model"])]
        want_run = cast(dict[str, Any], run.read_json("ood_anchors"))
        for task in i3.TASKS:
            suppression = got_run["suppression"][task]
            assert first <= set(suppression)
            for reader, record in suppression.items():
                assert record == want_run["suppression"][task][reader], reader
        for name in ("compound", "truthfulqa"):
            assert first <= set(got_run[name])
            for reader, record in got_run[name].items():
                assert record == want_run[name][reader], reader


@pytest.mark.parametrize(
    ("signal", "failed"),
    [
        ({"dmlt_orth_aug": 9.0}, None),
        ({"dmlt_orth_aug": 9.0, "l2_lr_aug": 9.0}, "ref_margin_passed"),
        (
            {"dmlt_orth_aug": 9.0, "logistic_stack_aug": 9.0},
            "multilayer_margin_passed",
        ),
    ],
)
def test_gate_stops_the_augmented_arm_once_the_first_group_rules_h2_out(
    tiny_qwen3_long: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    signal: dict[str, float],
    failed: str | None,
) -> None:
    _patch_gate(tiny_qwen3_long, monkeypatch)
    # Enough resamples for a Holm-corrected pass of the clean-arm tests.
    monkeypatch.setattr(i3, "ANALYSIS_RESAMPLES", 999)
    fits = _fake_units(
        tmp_path / "fits", aug=True, signal={"dmlt_orth": 9.0, **signal}
    )

    def no_aug(units: Path) -> None:
        for path in units.glob("*/aug_*"):
            path.unlink()

    before, first_gate = _gate_decision(fits, tmp_path / "before", no_aug)
    assert before["precondition"]["passed"]
    assert before["h1"]["passed"]
    assert before["proceed"] is True
    assert before["h2"] is None
    summary = cast(dict[str, Any], first_gate.read_json("summary"))
    assert summary["h2_can_still_pass"] is None

    got, gate = _gate_decision(fits, tmp_path / "gate")
    part = got["h2_group1"]
    assert part["h2_can_still_pass"] is (failed is None)
    for key in ("ref_margin_passed", "multilayer_margin_passed"):
        assert part[key] is (key != failed), key
    summary = cast(dict[str, Any], gate.read_json("summary"))
    assert summary["h2_can_still_pass"] is (failed is None)
    assert summary["proceed"] is got["proceed"] is (failed is None)
    if failed is None:
        assert got["outcome"] is None
        assert got["h2"] is None
        assert summary["h2"] is None
    else:
        want = srs.study_outcome(True, True, False, got["h3"]["passed"])
        assert got["outcome"] == {"code": want.code, "claim": want.claim}
        assert got["h2"] == {"passed": False}
        assert summary["h2"] is False


def _h2_case(
    readers: Sequence[str], worst: Mapping[str, float], lost: Mapping[str, int]
) -> srs.CaseSummary:
    """Returns a case where `dmlt_orth_aug` has 0.9 as its worst AUROC.

    Args:
        readers: Readers of the case.
        worst: Worst AUROC of the readers that do not have the default 0.8.
        lost: Number of the 999 resamples in which a reader has 0.95 instead.
    """
    point = np.array(
        [{"dmlt_orth_aug": 0.9, **worst}.get(r, 0.8) for r in readers]
    )
    boot = np.tile(point, (999, 1))
    for reader, count in lost.items():
        boot[:count, list(readers).index(reader)] = 0.95
    return srs.CaseSummary(
        checkpoint="tiny",
        task="sentiment",
        readers=tuple(readers),
        conditions=("clean",),
        against=(),
        auroc=point[:, None],
        auroc_bootstrap=boot[:, :, None],
        worst=point,
        worst_bootstrap=boot,
        decoy_loss=np.zeros_like(point),
        decoy_loss_bootstrap=np.zeros_like(boot),
        inversions={},
        stratum_clean_auroc={},
        stratum_clean_bootstrap={},
        calibration=None,
    )


@pytest.mark.parametrize(
    ("lost", "worst", "want"),
    [
        # Raw p values (1 + lost) / 1000; Holm multiplies them by 3, 2, 1.
        ((0, 0, 0), {}, True),
        ((15, 15, 15), {}, True),
        ((19, 19, 19), {}, False),
        ((24, 15, 0), {}, True),
        ((24, 24, 0), {}, False),
        # The interval reaches zero.
        ((30, 0, 0), {}, False),
        # The margins of 0.02 and 0.01.
        ((0, 0, 0), {"l2_lr_aug": 0.885}, False),
        ((0, 0, 0), {"logistic_stack_aug": 0.885}, True),
        ((0, 0, 0), {"logistic_stack_aug": 0.895}, False),
    ],
)
def test_h2_can_still_pass_only_if_some_result_of_the_other_readers_passes(
    lost: tuple[int, int, int], worst: dict[str, float], want: bool
) -> None:
    first = ("l2_lr_aug", "layer_mix_aug", "hallutracer_aug")
    lost_by = dict(zip(first, lost, strict=True))
    part = i3._h2_margin_record(
        [_h2_case(i3._H2_MARGIN_READERS, worst, lost_by)]
    )
    assert part["h2_can_still_pass"] is want

    # The other comparators lose every resample, the best case for H2.
    readers = (*i3._H2_MARGIN_READERS, *i3.H2_COMPARATORS[3:])
    full = srs.evaluate_h2(
        [_h2_case(readers, worst, lost_by)],
        candidate="dmlt_orth_aug",
        ref_aug="l2_lr_aug",
        multilayer_baselines=i3.H2_MULTILAYER_BASELINES,
        comparators=i3.H2_COMPARATORS,
    )
    assert full.passed is want
    for contrast, final in zip(part["contrasts"], full.contrasts, strict=False):
        assert contrast["comparator"] == final.comparator
        assert contrast["can_still_pass"] is final.passed
        assert contrast["holm_p_value_lower_bound"] <= final.holm_p_value


@pytest.mark.parametrize("precondition", [True, False])
@pytest.mark.parametrize("h1", [True, False])
@pytest.mark.parametrize("h3", [True, False])
@pytest.mark.parametrize("h2_open", [None, True, False])
def test_gate_verdict_stops_only_where_the_outcome_is_settled(
    precondition: bool, h1: bool, h3: bool, h2_open: bool | None
) -> None:
    proceed, outcome = i3._gate_verdict(precondition, h1, h3, h2_open)
    # The H2 results that the units read so far leave possible.
    final = {
        srs.study_outcome(precondition, h1, h2, h3)
        for h2 in ((False,) if h2_open is False else (True, False))
    }
    assert proceed is (precondition and h1 and h2_open is not False)
    if proceed:
        assert outcome is None
        assert len(final) == 2
    else:
        assert final == {outcome}


def test_gate_needs_both_unit_directories(tmp_path: Path) -> None:
    cfg = i3.Config(stage="gate")
    run_dir = RunDir.create(cfg, out_root=tmp_path)
    run_dir._meta["git_dirty"] = False
    with pytest.raises(ValueError, match="gate requires base_run"):
        i3.run(cfg, run_dir)


def test_fit_resumes_intra_task_after_lodo_crash_without_refitting_draws(
    tiny_qwen3_long: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_fast_unit_resume(
        tiny_qwen3_long,
        monkeypatch,
        tasks=("truth_universal",),
        draw_sizes={"truth_universal": ((4, 2), (8, 2))},
    )
    cfg = _resume_cfg("resume-after-lodo")
    baseline = _resume_run(cfg, tmp_path / "baseline")

    out = tmp_path / "resumed"
    with monkeypatch.context() as patch:

        def lodo_cut(*args: Any, **kwargs: Any) -> dict[str, Any]:
            raise _InterruptedError("lodo-crash")

        patch.setattr(i3, "_run_ood_lodo", lodo_cut)
        with pytest.raises(_InterruptedError, match="lodo-crash"):
            _resume_run(cfg, out)

    run_path = RunDir.path_for(cfg, out_root=out)
    assert (run_path / "resume" / "units" / "truth_universal").is_dir()
    assert not (run_path / "resume" / "task_truth_universal.json").exists()

    fit_calls = 0
    cache_names: list[str] = []
    orig_fit = i3._fit_comparator_suite
    orig_extract = i3.extract_prompts
    with monkeypatch.context() as patch:

        def spy_fit(**kwargs: Any) -> Any:
            nonlocal fit_calls
            fit_calls += 1
            return orig_fit(**kwargs)

        def spy_extract(*args: Any, **kwargs: Any) -> Any:
            cp = kwargs.get("cache_path")
            if cp is not None:
                cache_names.append(cp.name)
            return orig_extract(*args, **kwargs)

        patch.setattr(i3, "_fit_comparator_suite", spy_fit)
        patch.setattr(i3, "extract_prompts", spy_extract)
        resumed = _resume_run(cfg, out)

    assert fit_calls == 0
    assert "tr_clean.dat" not in cache_names
    assert "sel_packed_regime2.dat" not in cache_names
    assert "tr_aug_draw.dat" not in cache_names
    assert not (run_path / "resume" / "units").exists()
    _assert_same_outputs(baseline.path, resumed.path)
    _assert_same_key_order(baseline.path, resumed.path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("git_sha", "0123abcd"),
        ("device", "NVIDIA A100-SXM4-40GB"),
        ("config", {"experiment": "i3", "go": "other"}),
    ],
)
def test_fit_refuses_unit_checkpoint_from_another_commit_config_or_device(
    tiny_qwen3_long: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: Any,
) -> None:
    _patch_fast_unit_resume(
        tiny_qwen3_long,
        monkeypatch,
        tasks=("sentiment",),
        draw_sizes={"sentiment": ((4, 2),)},
    )
    cfg = _resume_cfg(f"resume-unit-refuse-{field}")
    out = tmp_path / "run"
    orig_fit = i3._fit_comparator_suite
    with monkeypatch.context() as patch:

        def cut_on_aug(**kwargs: Any) -> Any:
            if kwargs.get("suffix") == "_aug":
                raise _InterruptedError("stop-before-aug")
            return orig_fit(**kwargs)

        patch.setattr(i3, "_fit_comparator_suite", cut_on_aug)
        with pytest.raises(_InterruptedError, match="stop-before-aug"):
            _resume_run(cfg, out)

    run_path = RunDir.path_for(cfg, out_root=out)
    unit_json = (
        run_path / "resume" / "units" / "sentiment" / "clean_regime1_n4.json"
    )
    assert unit_json.is_file()
    _edit_marker(unit_json, field, value)

    loads: list[str] = []

    def no_load(key: str, **kwargs: Any) -> LoadedModel:
        loads.append(key)
        raise AssertionError("model loaded before unit identity check")

    seen: list[str] = []
    monkeypatch.setattr(i3, "load_reader_model", no_load)
    _spy_extraction(monkeypatch, seen)

    with pytest.raises(ValueError, match=rf"clean_regime1_n4\.json.*{field}"):
        _resume_run(cfg, out)
    assert loads == []
    assert seen == []


@pytest.mark.parametrize(
    "corruption", ["edited_npz", "missing_npz", "corrupt_json"]
)
def test_fit_reruns_corrupted_or_missing_unit_checkpoint_only(
    tiny_qwen3_long: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    corruption: str,
) -> None:
    _patch_fast_unit_resume(
        tiny_qwen3_long,
        monkeypatch,
        tasks=("sentiment",),
        draw_sizes={"sentiment": ((4, 2),)},
    )
    cfg = _resume_cfg(f"resume-unit-corrupt-{corruption}")
    baseline = _resume_run(cfg, tmp_path / "baseline")

    out = tmp_path / "resumed"
    with monkeypatch.context() as patch:

        def cut_before_marker(*args: Any, **kwargs: Any) -> Path:
            raise _InterruptedError("before-task-marker")

        patch.setattr(i3, "_write_task_marker", cut_before_marker)
        with pytest.raises(_InterruptedError, match="before-task-marker"):
            _resume_run(cfg, out)

    run_path = RunDir.path_for(cfg, out_root=out)
    unit_dir = run_path / "resume" / "units" / "sentiment"
    npz_path = unit_dir / "aug_regime2_n4_d1_g1.npz"
    json_path = unit_dir / "aug_regime2_n4_d1_g1.json"
    assert npz_path.is_file()
    assert json_path.is_file()
    if corruption == "edited_npz":
        npz_path.write_bytes(npz_path.read_bytes() + b"\x00")
    elif corruption == "missing_npz":
        npz_path.unlink()
    else:
        json_path.write_text("{corrupt", encoding="utf-8")

    fit_suffixes: list[str] = []
    cache_names: list[str] = []
    orig_fit = i3._fit_comparator_suite
    orig_extract = i3.extract_prompts
    with monkeypatch.context() as patch:

        def spy_fit(**kwargs: Any) -> Any:
            fit_suffixes.append(str(kwargs.get("suffix", "")))
            return orig_fit(**kwargs)

        def spy_extract(*args: Any, **kwargs: Any) -> Any:
            cp = kwargs.get("cache_path")
            if cp is not None:
                cache_names.append(cp.name)
            return orig_extract(*args, **kwargs)

        patch.setattr(i3, "_fit_comparator_suite", spy_fit)
        patch.setattr(i3, "extract_prompts", spy_extract)
        resumed = _resume_run(cfg, out)

    assert fit_suffixes == ["_aug"]
    assert "tr_clean.dat" not in cache_names
    assert not (run_path / "resume" / "units").exists()
    _assert_same_outputs(baseline.path, resumed.path)
    _assert_same_key_order(baseline.path, resumed.path)


def test_fit_recomputes_missing_controls_unit_without_refitting_draws(
    tiny_qwen3_long: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_fast_unit_resume(
        tiny_qwen3_long,
        monkeypatch,
        tasks=("sentiment",),
        draw_sizes={"sentiment": ((4, 2),)},
    )
    cfg = _resume_cfg("resume-missing-controls")
    baseline = _resume_run(cfg, tmp_path / "baseline")

    out = tmp_path / "resumed"
    with monkeypatch.context() as patch:

        def cut_before_marker(*args: Any, **kwargs: Any) -> Path:
            raise _InterruptedError("before-task-marker")

        patch.setattr(i3, "_write_task_marker", cut_before_marker)
        with pytest.raises(_InterruptedError, match="before-task-marker"):
            _resume_run(cfg, out)

    run_path = RunDir.path_for(cfg, out_root=out)
    ctrl_npz = run_path / "resume" / "units" / "sentiment" / "controls.npz"
    assert ctrl_npz.is_file()
    ctrl_npz.unlink()

    fit_calls = 0
    orig_fit = i3._fit_comparator_suite
    with monkeypatch.context() as patch:

        def spy_fit(**kwargs: Any) -> Any:
            nonlocal fit_calls
            fit_calls += 1
            return orig_fit(**kwargs)

        patch.setattr(i3, "_fit_comparator_suite", spy_fit)
        resumed = _resume_run(cfg, out)

    assert fit_calls == 0
    assert not (run_path / "resume" / "units").exists()
    _assert_same_outputs(baseline.path, resumed.path)
    _assert_same_key_order(baseline.path, resumed.path)


def test_fit_host_tier_matches_per_epoch_reload_end_to_end(
    tiny_qwen3_long: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources = _synthetic_sources()
    _patch_fast_i3(tiny_qwen3_long, sources, monkeypatch)
    monkeypatch.setattr(i3, "TASKS", ("sentiment",))
    # One epoch would request each chunk once, so nothing could be replayed.
    monkeypatch.setattr(i3, "NEURAL_EPOCHS", 2)
    monkeypatch.setattr(sc, "PROBE_CHUNK_CACHE_BYTES", 0)
    rebuilds = 0
    orig_rebuild = sc._EpochChunkCache._rebuild

    def counting_rebuild(
        self: sc._EpochChunkCache, key: tuple[int, int]
    ) -> sc.ChunkTensors:
        nonlocal rebuilds
        rebuilds += 1
        return orig_rebuild(self, key)

    monkeypatch.setattr(sc._EpochChunkCache, "_rebuild", counting_rebuild)
    cfg = _resume_cfg("host-tier")

    monkeypatch.setattr(sc, "PROBE_HOST_CACHE_BYTES", 0)
    reloaded = _resume_run(cfg, tmp_path / "reload")
    assert rebuilds == 0

    monkeypatch.setattr(sc, "PROBE_HOST_CACHE_BYTES", 1 << 30)
    hosted = _resume_run(cfg, tmp_path / "hosted")
    assert rebuilds > 0

    n_files, n_arrays = _assert_same_outputs(reloaded.path, hosted.path)
    assert n_files >= 4
    assert n_arrays > 0
    _assert_same_key_order(reloaded.path, hosted.path)


@pytest.mark.parametrize(
    "env",
    [
        "TOMOGRAPHY_PROBE_HOST_CACHE_BYTES",
        "TOMOGRAPHY_PROBE_DEVICE_CACHE_BYTES",
        "TOMOGRAPHY_I3_MAX_AUG_CACHE_BYTES",
    ],
)
def test_fit_stage_rejects_invalid_cache_env_before_loading_model(
    env: str,
    tiny_qwen3: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_fast_i3(tiny_qwen3, _synthetic_sources(), monkeypatch)
    load_called = False

    def spy_load(key: str, **kwargs: Any) -> LoadedModel:
        nonlocal load_called
        load_called = True
        return wrap_model(
            tiny_qwen3.model, tiny_qwen3.tokenizer, checkpoint=MODELS[key]
        )

    monkeypatch.setattr(i3, "load_reader_model", spy_load)
    monkeypatch.setenv(env, "lots")
    cfg = i3.Config(
        stage="fit",
        model="qwen3-0.6b-base",
        go="bad-host-env",
        fit_device="cpu",
    )
    rdir = RunDir.create(cfg, out_root=tmp_path)
    rdir._meta["git_dirty"] = False
    with pytest.raises(ValueError, match=env):
        i3.run(cfg, rdir)
    assert not load_called


def test_monolithic_ema_replay_matches_memmap_bit_exactly(
    tiny_qwen3_long: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources = _synthetic_sources()
    _patch_fast_i3(tiny_qwen3_long, sources, monkeypatch)
    monkeypatch.setattr(i3, "TASKS", ("sentiment",))
    monkeypatch.setattr(i3, "NEURAL_EPOCHS", 2)
    # No device or host tier: every chunk of every epoch is replayed.
    monkeypatch.setattr(sc, "PROBE_CHUNK_CACHE_BYTES", 0)
    monkeypatch.setattr(i3, "EMA_HOST_CACHE_BYTES", 0)
    calls = 0
    starts: set[int] = set()
    orig_call = i3._EmaStreamLoader.__call__

    def counting_call(
        self: i3._EmaStreamLoader, start: int, end: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        nonlocal calls
        calls += 1
        starts.add(start)
        return orig_call(self, start, end)

    monkeypatch.setattr(i3._EmaStreamLoader, "__call__", counting_call)
    cfg = _resume_cfg("ema-source")
    assert i3.EMA_SOURCE_ENV == "TOMOGRAPHY_I3_EMA_SOURCE"

    monkeypatch.delenv(i3.EMA_SOURCE_ENV, raising=False)
    memmap = _resume_run(cfg, tmp_path / "memmap")
    assert calls == 0
    monkeypatch.setenv(i3.EMA_SOURCE_ENV, "replay")
    replay = _resume_run(cfg, tmp_path / "replay")
    assert calls > 0
    # Several chunks per epoch, so replayed batches cross chunk boundaries.
    assert len(starts) > 1, starts

    for run, want in ((memmap, "memmap"), (replay, "replay")):
        checks = run.read_json("checks")
        assert isinstance(checks, dict)
        modes = checks["sentiment"]["aug_cache_modes"]
        assert modes
        assert all(m["mode"] == "monolithic" for m in modes)
        assert all(m["ema_source"] == want for m in modes)
    n_files, n_arrays = _assert_same_outputs(
        memmap.path, replay.path, ignore=frozenset({"ema_source"})
    )
    assert n_files >= 4
    assert n_arrays > 0


def test_monolithic_ema_replay_frees_its_loader_before_later_readers(
    tiny_qwen3_long: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_fast_i3(tiny_qwen3_long, _synthetic_sources(), monkeypatch)
    monkeypatch.setattr(i3, "TASKS", ("sentiment",))
    loaders: list[i3._EmaStreamLoader] = []
    orig_make = i3._make_ema_stream_loader

    def spy_make(*args: Any, **kwargs: Any) -> i3._EmaStreamLoader:
        loader = orig_make(*args, **kwargs)
        loaders.append(loader)
        return loader

    monkeypatch.setattr(i3, "_make_ema_stream_loader", spy_make)
    # Readers the suite fits after `ema_max_aug`; each would otherwise run
    # beside the loader's host cache (up to `EMA_HOST_CACHE_BYTES`).
    later = (
        "fit_goodfire_rolling_max",
        "fit_goodfire_cov_span",
        "fit_far_efc",
        "fit_care",
    )
    seen: list[tuple[str, bool]] = []

    def spy_fit(name: str) -> Callable[..., Any]:
        orig = getattr(sc, name)

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if loaders:
                seen.append((name, any(not ld._closed for ld in loaders)))
            return orig(*args, **kwargs)

        return wrapper

    for name in later:
        monkeypatch.setattr(sc, name, spy_fit(name))
    monkeypatch.setenv(i3.EMA_SOURCE_ENV, "replay")
    _resume_run(_resume_cfg("ema-scope"), tmp_path / "replay")
    assert loaders
    assert {name for name, _ in seen} == set(later)
    assert not [name for name, still_open in seen if still_open], seen
    assert all(ld._closed for ld in loaders)


@pytest.mark.parametrize(
    ("raw", "batch_size", "match"),
    [
        ("mmap", 2, "TOMOGRAPHY_I3_EMA_SOURCE"),
        ("replay", 3, "EMA_CHUNK"),
    ],
)
def test_fit_stage_rejects_bad_ema_source_before_loading_model(
    raw: str,
    batch_size: int,
    match: str,
    tiny_qwen3: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_fast_i3(tiny_qwen3, _synthetic_sources(), monkeypatch)
    load_called = False

    def spy_load(key: str, **kwargs: Any) -> LoadedModel:
        nonlocal load_called
        load_called = True
        return wrap_model(
            tiny_qwen3.model, tiny_qwen3.tokenizer, checkpoint=MODELS[key]
        )

    monkeypatch.setattr(i3, "load_reader_model", spy_load)
    monkeypatch.setenv("TOMOGRAPHY_I3_EMA_SOURCE", raw)
    cfg = i3.Config(
        stage="fit",
        model="qwen3-0.6b-base",
        go="bad-ema-source",
        batch_size=batch_size,
        fit_device="cpu",
    )
    rdir = RunDir.create(cfg, out_root=tmp_path)
    rdir._meta["git_dirty"] = False
    with pytest.raises(ValueError, match=match):
        i3.run(cfg, rdir)
    assert not load_called


def test_max_aug_cache_env_overrides_constant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = i3.MAX_AUG_CACHE_ENV
    assert env == "TOMOGRAPHY_I3_MAX_AUG_CACHE_BYTES"
    monkeypatch.delenv(env, raising=False)
    monkeypatch.setattr(i3, "MAX_AUG_CACHE_BYTES", None)
    assert i3._max_aug_cache_bytes() is None
    monkeypatch.setattr(i3, "MAX_AUG_CACHE_BYTES", 5)
    assert i3._max_aug_cache_bytes() == 5
    monkeypatch.setenv(env, " ")
    assert i3._max_aug_cache_bytes() == 5
    monkeypatch.setenv(env, "7")
    assert i3._max_aug_cache_bytes() == 7
    monkeypatch.setattr(i3, "MAX_AUG_CACHE_BYTES", None)
    assert i3._max_aug_cache_bytes() == 7
    monkeypatch.setenv(env, "-7")
    with pytest.raises(ValueError, match=env):
        i3._max_aug_cache_bytes()


def test_max_aug_cache_env_cap_shards_the_aug_draw(
    tiny_qwen3_long: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_fast_i3(tiny_qwen3_long, _synthetic_sources(), monkeypatch)
    monkeypatch.setattr(i3, "TASKS", ("truth_universal",))
    monkeypatch.setattr(i3, "REGIMES", ("regime2",))
    monkeypatch.setattr(i3, "CLEAN_READERS", ("l2_lr",))
    monkeypatch.setattr(i3, "AUG_READERS", ("l2_lr_aug",))
    monkeypatch.setattr(i3, "MAX_AUG_CACHE_BYTES", None)
    monkeypatch.setenv(i3.MAX_AUG_CACHE_ENV, "1")
    cfg = i3.Config(
        stage="fit",
        model="qwen3-0.6b-base",
        go="env-cap",
        batch_size=8,
        fit_device="cpu",
    )
    rdir = RunDir.create(cfg, out_root=tmp_path)
    rdir._meta["git_dirty"] = False
    rdir._meta["git_sha"] = "deadbeef"
    i3.run(cfg, rdir)
    checks = rdir.read_json("checks")
    assert isinstance(checks, dict)
    modes = checks["truth_universal"]["aug_cache_modes"]
    assert modes
    assert all(m["mode"] == "sharded" for m in modes)
    assert all(m["budget_bytes"] == 1 for m in modes)


def _dmlt_suite_fits(seed: int) -> tuple[TokenSequences, list[Any]]:
    """Fits three small DMLT variants and returns them with their inputs."""
    inp = _synthetic_dmlt_inputs(1, seed=seed)
    suite = dmlt.fit_dmlt_orth_suite(
        inp["train_seqs"],
        inp["labels"],
        inp["pairs"],
        inp["raw_texts"],
        inp["select_seqs"],
        inp["select_labels"],
        ablations={"none": 0, "paired": 3},
        n_sel_conditions=2,
        pool_high=inp["pool_high"],
        pool_low=inp["pool_low"],
        candidate_ranks=(0, 3),
        n_folds=2,
    )
    assert suite.guarded is not None
    return inp["select_seqs"], [suite.guarded, *suite.ablations.values()]


def test_dmlt_scorer_group_shares_one_conversion_per_token_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base, fits = _dmlt_suite_fits(seed=61)
    # More than one 64-item chunk, the last one partial.
    seqs = TokenSequences.from_lists(
        [
            base.data[:, base.offsets[i] : base.offsets[i + 1], :]
            for i in [*range(base.n_items)] * 5
        ]
    )
    assert seqs.n_items % 64 != 0
    scorers = [i3._make_dmlt_scorer(fit) for fit in fits]
    refs = [fit.score_sequences(seqs, chunk_items=64) for fit in fits]
    for scorer, ref in zip(scorers, refs, strict=True):
        assert np.array_equal(scorer(seqs), ref)

    loads: list[int] = []
    real_load = dmlt.Float64Scratch.load

    def spy_load(self: Any, data: Any, layer: int, selector: Any) -> Any:
        loads.append(layer)
        return real_load(self, data, layer, selector)

    monkeypatch.setattr(dmlt.Float64Scratch, "load", spy_load)
    got = i3._score_dmlt_group(scorers, seqs)

    assert len(got) == len(refs)
    for vec, ref in zip(got, refs, strict=True):
        assert np.array_equal(vec, ref)
    n_chunks = -(-seqs.n_items // 64)
    assert loads == [
        layer for layer in range(seqs.n_layers) for _ in range(n_chunks)
    ]


def test_dmlt_scorer_group_rejects_mixed_windows() -> None:
    seqs, fits = _dmlt_suite_fits(seed=62)
    scorer = i3._make_dmlt_scorer(fits[0])
    other = dataclasses.replace(scorer, window=scorer.window + 1)
    with pytest.raises(ValueError, match="window"):
        i3._score_dmlt_group([scorer, other], seqs)


def _lm_head_calls(loaded: LoadedModel, calls: list[int]) -> Any:
    """Counts forward passes through the LM head of `loaded`."""
    head = loaded.model.get_output_embeddings()
    return head.register_forward_hook(lambda *_: calls.append(1))


def test_extraction_without_controls_skips_the_lm_head(
    tiny_qwen3_long: LoadedModel, tmp_path: Path
) -> None:
    chat = ChatFormat("plain")
    rendered = [
        i3.render("truth_universal", i3.Condition("test"), ex, chat)
        for ex in _synthetic_truth_atomic(n_per_topic=2)[:5]
    ]
    calls: list[int] = []
    handle = _lm_head_calls(tiny_qwen3_long, calls)
    try:
        full = i3.extract_prompts(
            tiny_qwen3_long, rendered, task="truth_universal", batch_size=2
        )
        assert len(calls) == 3
        for cache in (None, tmp_path / "bare.dat"):
            bare = i3.extract_prompts(
                tiny_qwen3_long,
                rendered,
                task="truth_universal",
                batch_size=2,
                cache_path=cache,
                controls=False,
            )
            assert bare.zero_shot_log_odds is None
            assert bare.next_token_entropy is None
            assert np.array_equal(bare.full_data, full.full_data)
            assert np.array_equal(bare.offsets, full.offsets)
            assert np.array_equal(bare.stim_ranges, full.stim_ranges)
            assert bare.prompt_texts == full.prompt_texts
            i3._close_memmap(bare.full_data)
        assert len(calls) == 3
    finally:
        handle.remove()


@pytest.mark.parametrize("controls", [True, False])
def test_failed_extraction_removes_its_memmap_file(
    tiny_qwen3_long: LoadedModel, tmp_path: Path, controls: bool
) -> None:
    rendered = [
        i3.render(
            "truth_universal", i3.Condition("test"), ex, ChatFormat("plain")
        )
        for ex in _synthetic_truth_atomic(n_per_topic=2)[:5]
    ]
    cache = tmp_path / "cache" / "full.dat"
    file_seen: list[bool] = []

    def fail_on_second_batch(*_: Any) -> None:
        file_seen.append(cache.exists())
        if len(file_seen) == 2:
            raise RuntimeError("forward failed")

    handle = tiny_qwen3_long.decoder.register_forward_pre_hook(
        fail_on_second_batch
    )
    try:
        with pytest.raises(RuntimeError, match="forward failed"):
            i3.extract_prompts(
                tiny_qwen3_long,
                rendered,
                task="truth_universal",
                batch_size=2,
                cache_path=cache,
                controls=controls,
            )
    finally:
        handle.remove()
    assert file_seen == [True, True]
    assert list(cache.parent.iterdir()) == []


def test_pool_extraction_skips_the_lm_head(
    tiny_qwen3_long: LoadedModel,
) -> None:
    rendered = [
        i3.render(
            "truth_universal", i3.Condition("test"), ex, ChatFormat("plain")
        )
        for ex in _synthetic_truth_atomic(n_per_topic=2)[:3]
    ]
    calls: list[int] = []
    handle = _lm_head_calls(tiny_qwen3_long, calls)
    try:
        i3.extract_pool_last_tokens(
            tiny_qwen3_long, rendered, task="truth_universal", batch_size=2
        )
    finally:
        handle.remove()
    assert calls == []


def test_in_memory_extraction_never_joins_a_second_copy(
    tiny_qwen3_long: LoadedModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    rendered = [
        i3.render(
            "truth_universal", i3.Condition("test"), ex, ChatFormat("plain")
        )
        for ex in _synthetic_truth_atomic(n_per_topic=2)[:5]
    ]
    joined: list[int] = []
    real = np.concatenate

    def spy(*args: Any, **kwargs: Any) -> Any:
        out = real(*args, **kwargs)
        joined.append(out.nbytes)
        return out

    monkeypatch.setattr(np, "concatenate", spy)
    ext = i3.extract_prompts(
        tiny_qwen3_long, rendered, task="truth_universal", batch_size=2
    )
    assert ext.full_data.dtype == np.float32
    assert ext.full_data.nbytes not in joined


def test_stream_score_condition_groups_dmlt_and_skips_unused_controls(
    tiny_qwen3_long: LoadedModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    chat = ChatFormat("plain")
    rendered = [
        i3.render("truth_universal", i3.Condition("test"), ex, chat)
        for ex in _synthetic_truth_atomic(n_per_topic=2)[:5]
    ]
    n_layers, width = tiny_qwen3_long.n_layers, tiny_qwen3_long.d_model
    rng = np.random.default_rng(3)

    def scorer(scale: float) -> Any:
        return i3._DmltScorer(
            w_raw=scale * rng.standard_normal((n_layers, width)),
            b_raw=rng.standard_normal(n_layers),
            stacker=dmlt.ShrunkStackFit(
                weights=rng.standard_normal(4 * n_layers),
                bias=0.25,
                lam=1.0,
                prior=dmlt.shrunk_stack_prior(n_layers),
                oof_mean=np.zeros(4 * n_layers),
                oof_std=np.ones(4 * n_layers),
            ),
            window=3,
        )

    def last_norm(seqs: TokenSequences) -> np.ndarray:
        return np.linalg.norm(seqs.last_tokens()[-1], axis=1)

    def text_len(texts: Any) -> np.ndarray:
        return np.array([len(t) for t in texts], dtype=np.float64)

    def pred(regime: Any, reader: str, **fns: Any) -> Any:
        return i3._FittedPredictor(
            regime=regime, size=4, draw_idx=0, reader=reader, **fns
        )

    preds = [
        pred("regime2", "a", seq_fn=scorer(1.0)),
        pred("regime2", "norm", seq_fn=last_norm),
        pred("regime1", "b", seq_fn=scorer(0.5)),
        pred("regime2", "text", text_fn=text_len),
        pred("regime2", "c", seq_fn=scorer(2.0)),
        pred("regime1", "d", seq_fn=scorer(3.0)),
    ]
    ext = i3.extract_prompts(
        tiny_qwen3_long, rendered, task="truth_universal", batch_size=2
    )
    seqs = {r: ext.sequences(r) for r in ("regime1", "regime2")}
    refs = [
        p.seq_fn(seqs[p.regime]) if p.seq_fn else p.text_fn(ext.prompt_texts)
        for p in preds
    ]
    groups: list[int] = []
    real_group = i3._score_dmlt_group

    def spy_group(scorers: Any, chunk: Any) -> Any:
        groups.append(len(scorers))
        return real_group(scorers, chunk)

    monkeypatch.setattr(i3, "_score_dmlt_group", spy_group)
    calls: list[int] = []
    handle = _lm_head_calls(tiny_qwen3_long, calls)
    try:
        for need_ctrl in (False, True):
            calls.clear()
            groups.clear()
            scores, zs, ent, _ = i3._stream_score_condition(
                tiny_qwen3_long,
                rendered,
                preds,
                task="truth_universal",
                batch_size=2,
                need_r1=True,
                need_ctrl=need_ctrl,
                need_last=False,
            )
            for p, got, ref in zip(preds, scores, refs, strict=True):
                assert np.array_equal(got, ref), p.reader
            assert groups == [2, 2]
            if need_ctrl:
                assert len(calls) == 3
                assert np.array_equal(zs, ext.zero_shot_log_odds)
                assert np.array_equal(ent, ext.next_token_entropy)
            else:
                assert not calls
                assert zs is None
                assert ent is None
    finally:
        handle.remove()
