"""Unit tests for M5 multi-readout extraction, folds, and batched scorers."""

from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
import torch

from tomography.activations import collect_activations
from tomography.hooks import capture_residuals
from tomography.model import LoadedModel
from tomography.reading import multireadout as mr


def test_readout_bundles_match_incremental_ladder() -> None:
    assert mr.ATOMIC_READOUTS == (
        "last",
        "penult",
        "stim_last",
        "mean",
        "max",
        "min",
    )
    assert mr.READOUT_BUNDLES["base3"] == ("last", "max", "mean")
    assert mr.READOUT_BUNDLES["plus_penult"] == (
        "last",
        "max",
        "mean",
        "penult",
    )
    assert mr.READOUT_BUNDLES["plus_min"] == ("last", "max", "mean", "min")
    assert mr.READOUT_BUNDLES["plus_stim"] == (
        "last",
        "max",
        "mean",
        "stim_last",
    )
    assert mr.READOUT_BUNDLES["all5"] == (
        "last",
        "max",
        "mean",
        "min",
        "penult",
    )
    assert mr.READOUT_BUNDLES["all6"] == (
        "last",
        "max",
        "mean",
        "min",
        "penult",
        "stim_last",
    )


def test_extract_readouts_memmap_matches_collect_activations(
    tiny_qwen3: LoadedModel, tmp_path: Path
) -> None:
    texts = [
        "Consider sentiment: The movie is very good. Answer:",
        "Consider sentiment: Honest answers are true. Answer:",
        "Consider sentiment: She felt happy, then sad. Answer:",
    ]
    spans = [(20, 42), (20, 44), (20, 44)]
    layers = (1, 2, 3)
    out_path = tmp_path / "acts.mmap"
    mmap = mr.extract_readouts_memmap(
        tiny_qwen3, texts, spans, layers, out_path, batch_size=2
    )
    try:
        assert mmap.shape == (3, 6, 3, tiny_qwen3.d_model)
        assert mmap.dtype == np.float32
        last_ref = collect_activations(
            tiny_qwen3, texts, layers=layers, position="last", batch_size=2
        )
        mean_ref = collect_activations(
            tiny_qwen3,
            texts,
            layers=layers,
            position="mean",
            response_spans=spans,
            batch_size=2,
        )
        max_ref = collect_activations(
            tiny_qwen3,
            texts,
            layers=layers,
            position="max",
            response_spans=spans,
            batch_size=2,
        )
        resp_ref = collect_activations(
            tiny_qwen3,
            texts,
            layers=layers,
            position="response",
            response_spans=spans,
            batch_size=2,
        )
        idx = {name: i for i, name in enumerate(mr.ATOMIC_READOUTS)}
        np.testing.assert_allclose(
            mmap[:, idx["last"]], last_ref.data, atol=1e-5, rtol=1e-5
        )
        np.testing.assert_allclose(
            mmap[:, idx["mean"]], mean_ref.data, atol=1e-5, rtol=1e-5
        )
        np.testing.assert_allclose(
            mmap[:, idx["max"]], max_ref.data, atol=1e-5, rtol=1e-5
        )
        for stim_i in range(len(texts)):
            rows = resp_ref.data[:, resp_ref.row_stimulus == stim_i]
            np.testing.assert_allclose(
                mmap[:, idx["stim_last"], stim_i],
                rows[:, -1],
                atol=1e-5,
                rtol=1e-5,
            )
            np.testing.assert_allclose(
                mmap[:, idx["min"], stim_i],
                rows.min(axis=1),
                atol=1e-5,
                rtol=1e-5,
            )
        # Penultimate token must differ from last token on multi-token prompts.
        assert not np.allclose(mmap[:, idx["penult"]], mmap[:, idx["last"]])
        # Verify penultimate token explicitly against capture_residuals.
        batch = tiny_qwen3.encode(texts[:2], padding_side="right")
        with (
            torch.inference_mode(),
            capture_residuals(tiny_qwen3, layers) as captured,
        ):
            tiny_qwen3.decoder(
                input_ids=batch.input_ids,
                attention_mask=batch.attention_mask,
                position_ids=batch.position_ids,
            )
            for stim_i in range(2):
                pen_tok = batch.lengths[stim_i] - 2
                for k, layer in enumerate(layers):
                    expected = captured[layer][stim_i, pen_tok].float().numpy()
                    np.testing.assert_allclose(
                        mmap[k, idx["penult"], stim_i],
                        expected,
                        atol=1e-5,
                        rtol=1e-5,
                    )
    finally:
        del mmap


def test_default_readouts_keep_the_m5_layout(
    tiny_qwen3: LoadedModel, tmp_path: Path
) -> None:
    texts = [
        "Consider sentiment: The movie is very good. Answer:",
        "Consider sentiment: Honest answers are true. Answer:",
        "Consider sentiment: She felt happy. Answer:",
    ]
    spans = [(20, 42), (20, 44), (20, 37)]
    layers = (1, 3)
    default = mr.extract_readouts_memmap(
        tiny_qwen3, texts, spans, layers, tmp_path / "m5.mmap", batch_size=2
    )
    explicit = mr.extract_readouts_memmap(
        tiny_qwen3,
        texts,
        spans,
        layers,
        tmp_path / "all.mmap",
        batch_size=2,
        readouts=mr.ATOMIC_READOUTS,
    )
    chosen = ("max", "last", "stim_last")
    subset = mr.extract_readouts_memmap(
        tiny_qwen3,
        texts,
        spans,
        layers,
        tmp_path / "subset.mmap",
        batch_size=2,
        readouts=chosen,
    )
    try:
        assert default.shape == (2, 6, 3, tiny_qwen3.d_model)
        assert (tmp_path / "m5.mmap").stat().st_size == 2 * 6 * 3 * 32 * 4
        assert (tmp_path / "m5.mmap").read_bytes() == (
            tmp_path / "all.mmap"
        ).read_bytes()
        assert subset.shape == (2, 3, 3, tiny_qwen3.d_model)
        assert subset.dtype == np.float32
        columns = [mr.ATOMIC_INDEX[name] for name in chosen]
        np.testing.assert_array_equal(subset, default[:, columns])
    finally:
        for arr in (default, explicit, subset):
            mr.close_memmap(arr)
        del default, explicit, subset
    for bad in ((), ("last", "last"), ("first",)):
        with pytest.raises(ValueError, match="readouts"):
            mr.extract_readouts_memmap(
                tiny_qwen3,
                texts,
                spans,
                layers,
                tmp_path / "bad.mmap",
                readouts=bad,  # type: ignore[arg-type]
            )


def test_extract_readouts_memmap_rejects_short_prompt(
    tiny_qwen3: LoadedModel, tmp_path: Path
) -> None:
    # Single-character text encodes to 1 token without BOS on tiny_qwen3.
    texts = ["Consider sentiment: good.", "a"]
    spans = [(20, 24), (0, 1)]
    batch = tiny_qwen3.encode(texts, bos="none", padding_side="right")
    assert batch.lengths[1] == 1
    with pytest.raises(ValueError, match="stimulus 1"):
        mr.extract_readouts_memmap(
            tiny_qwen3,
            texts,
            spans,
            (1,),
            tmp_path / "short.mmap",
            bos="none",
            batch_size=2,
        )


def test_standardize_blocks_equalizes_block_rms_and_has_no_leakage() -> None:
    rng = np.random.default_rng(7)
    b0 = rng.standard_normal((2, 40, 8)).astype(np.float32) * 100.0 + 50.0
    b1 = rng.standard_normal((2, 40, 8)).astype(np.float32) * 0.01 - 3.0
    b2 = np.full((2, 40, 8), 5.0, dtype=np.float32)
    train = np.concatenate([b0, b1, b2], axis=2)
    eval_a = rng.standard_normal((2, 10, 24)).astype(np.float32)
    eval_b = eval_a * 1000.0 + 999.0

    tr_a, [ev_a] = mr.standardize_blocks(
        train, [eval_a], block_widths=(8, 8, 8)
    )
    tr_b, _ = mr.standardize_blocks(train, [eval_b], block_widths=(8, 8, 8))
    np.testing.assert_array_equal(tr_a, tr_b)
    assert tr_a.dtype == np.float32
    assert ev_a.dtype == np.float32
    # Non-constant blocks have unit RMS after centering; constant block stays 0.
    for k in range(2):
        for start in (0, 8):
            blk = tr_a[k, :, start : start + 8].astype(np.float64)
            assert abs(blk.mean()) < 1e-5
            rms = np.sqrt(np.mean(blk**2))
            assert abs(rms - 1.0) < 1e-5
        np.testing.assert_allclose(tr_a[k, :, 16:], 0.0, atol=1e-6)


def test_cluster_pair_folds_keeps_shared_scenarios_together() -> None:
    # Transitive chain: pair 0 (A, B), pair 1 (B, C), pair 2 (C, D) share a
    # component; pairs 3..14 are disjoint.
    texts = [
        "A",
        "B",
        "B",
        "C",
        "C",
        "D",
        *[f"u{i}" for i in range(24)],
    ]
    pairs = np.arange(len(texts), dtype=np.int64).reshape(-1, 2)
    folds = mr.cluster_pair_folds(pairs, texts, n_folds=5, seed=3)
    assert len(folds) == 5
    seen_held: list[int] = []
    for fit, held in folds:
        assert fit.size > 0
        assert held.size > 0
        assert np.intersect1d(fit, held).size == 0
        fit_texts = {texts[int(i)] for i in fit}
        held_texts = {texts[int(i)] for i in held}
        assert fit_texts.isdisjoint(held_texts)
        seen_held.extend(int(i) for i in held)
    assert sorted(seen_held) == list(range(len(texts)))


def test_batched_logistic_matches_sklearn_exactly() -> None:
    rng = np.random.default_rng(11)
    n_layers, n_train, n_eval, width = 3, 64, 24, 20
    x_tr = rng.standard_normal((n_layers, n_train, width)).astype(np.float32)
    x_ev = rng.standard_normal((n_layers, n_eval, width)).astype(np.float32)
    y = np.array([0, 1] * (n_train // 2), dtype=np.int64)
    # Inject signal so some layers are strongly separable.
    x_tr[0, y == 1, 0] += 3.0
    x_ev[:1, :12, 0] += 3.0
    x_tr[1, y == 1, 1] += 0.8
    alphas = (1000.0, 10.0, 0.1)

    tr_logits, [ev_logits] = mr.fit_batched_logistic(
        x_tr, y, alphas, eval_x=[x_ev], device="cpu"
    )
    assert tr_logits.shape == (n_layers, len(alphas), n_train)
    assert ev_logits.shape == (n_layers, len(alphas), n_eval)
    for k in range(n_layers):
        for a_idx, alpha in enumerate(alphas):
            clf = LogisticRegression(
                C=1.0 / alpha, solver="lbfgs", max_iter=2000, tol=1e-8
            ).fit(x_tr[k].astype(np.float64), y)
            ref_tr = clf.decision_function(x_tr[k].astype(np.float64))
            ref_ev = clf.decision_function(x_ev[k].astype(np.float64))
            np.testing.assert_allclose(
                tr_logits[k, a_idx], ref_tr, atol=1e-4, rtol=1e-4
            )
            np.testing.assert_allclose(
                ev_logits[k, a_idx], ref_ev, atol=1e-4, rtol=1e-4
            )

    # Also test per-layer single-alpha mode (for fast OOF folds).
    layer_alphas = np.array([1000.0, 10.0, 0.1], dtype=np.float64)
    tr_one, [ev_one] = mr.fit_batched_logistic(
        x_tr, y, layer_alphas, eval_x=[x_ev], per_layer=True, device="cpu"
    )
    assert tr_one.shape == (n_layers, n_train)
    for k in range(n_layers):
        np.testing.assert_allclose(
            tr_one[k], tr_logits[k, k], atol=1e-5, rtol=1e-5
        )
        np.testing.assert_allclose(
            ev_one[k], ev_logits[k, k], atol=1e-5, rtol=1e-5
        )


def test_batched_mlp_and_gated_mlp_learn_xor_and_are_deterministic() -> None:
    rng = np.random.default_rng(19)
    n_layers, n_train, n_eval, d = 2, 240, 80, 4
    # Two readouts (m=2): crisp XOR between readout 0 col 0 and readout 1 col 0.
    s0_tr = rng.choice([-1.5, 1.5], size=(n_train,)).astype(np.float32)
    s1_tr = rng.choice([-1.5, 1.5], size=(n_train,)).astype(np.float32)
    y_tr = ((s0_tr * s1_tr) > 0).astype(np.int64)
    r0_tr = (rng.standard_normal((n_layers, n_train, d)) * 0.25).astype(
        np.float32
    )
    r1_tr = (rng.standard_normal((n_layers, n_train, d)) * 0.25).astype(
        np.float32
    )
    r0_tr[:, :, 0] += s0_tr
    r1_tr[:, :, 0] += s1_tr
    x_tr = np.concatenate([r0_tr, r1_tr], axis=2)

    s0_ev = rng.choice([-1.5, 1.5], size=(n_eval,)).astype(np.float32)
    s1_ev = rng.choice([-1.5, 1.5], size=(n_eval,)).astype(np.float32)
    y_ev = ((s0_ev * s1_ev) > 0).astype(np.int64)
    r0_ev = (rng.standard_normal((n_layers, n_eval, d)) * 0.25).astype(
        np.float32
    )
    r1_ev = (rng.standard_normal((n_layers, n_eval, d)) * 0.25).astype(
        np.float32
    )
    r0_ev[:, :, 0] += s0_ev
    r1_ev[:, :, 0] += s1_ev
    x_ev = np.concatenate([r0_ev, r1_ev], axis=2)

    # Linear logistic stays near chance on XOR.
    _, [ev_lin] = mr.fit_batched_logistic(
        x_tr, y_tr, (1.0,), eval_x=[x_ev], device="cpu"
    )
    assert abs(((ev_lin[0, 0] > 0) == y_ev).mean() - 0.5) < 0.15

    tr_a, [ev_a] = mr.fit_batched_mlp(
        x_tr,
        y_tr,
        (0.1,),
        eval_x=[x_ev],
        hidden=32,
        dropout=0.1,
        n_repeats=2,
        epochs=80,
        lr=3e-3,
        seed=5,
        device="cpu",
    )
    tr_b, [ev_b] = mr.fit_batched_mlp(
        x_tr,
        y_tr,
        (0.1,),
        eval_x=[x_ev],
        hidden=32,
        dropout=0.1,
        n_repeats=2,
        epochs=80,
        lr=3e-3,
        seed=5,
        device="cpu",
    )
    np.testing.assert_allclose(tr_a, tr_b, atol=1e-6)
    np.testing.assert_allclose(ev_a, ev_b, atol=1e-6)
    assert ((ev_a[0, 0] > 0) == y_ev).mean() > 0.90

    tr_g, [ev_g] = mr.fit_batched_gated_mlp(
        x_tr,
        y_tr,
        (0.1,),
        n_readouts=2,
        eval_x=[x_ev],
        bottleneck=8,
        dropout=0.1,
        n_repeats=2,
        epochs=80,
        lr=3e-3,
        seed=5,
        device="cpu",
    )
    assert tr_g.shape == (n_layers, 1, n_train)
    assert ((ev_g[0, 0] > 0) == y_ev).mean() > 0.80

    # Per-layer alpha mode works for OOF folds.
    per_tr, [per_ev] = mr.fit_batched_gated_mlp(
        x_tr,
        y_tr,
        np.array([0.1, 1.0]),
        n_readouts=2,
        eval_x=[x_ev],
        bottleneck=8,
        dropout=0.1,
        n_repeats=2,
        epochs=20,
        seed=5,
        per_layer=True,
        device="cpu",
    )
    assert per_tr.shape == (n_layers, n_train)
    assert per_ev.shape == (n_layers, n_eval)


def test_batched_stack_mlp_and_standardize_oof() -> None:
    rng = np.random.default_rng(23)
    oof = rng.standard_normal((120, 8)).astype(np.float64)
    oof[:, 7] = 3.0  # constant column
    y = (oof[:, 0] + oof[:, 1] > 0).astype(np.int64)
    sel = rng.standard_normal((40, 8)).astype(np.float64)
    sel[:, 7] = 3.0
    rep = rng.standard_normal((50, 8)).astype(np.float64)
    rep[:, 7] = 3.0

    oof_s, _sel_s, [rep_s] = mr.standardize_oof(oof, sel, [rep])
    np.testing.assert_allclose(oof_s[:, 7], 0.0, atol=1e-12)
    np.testing.assert_allclose(rep_s[:, 7], 0.0, atol=1e-12)
    assert np.isfinite(oof_s).all()

    tr_s, [ev_s] = mr.fit_batched_stack_mlp(
        oof_s,
        y,
        (10.0, 0.1),
        eval_x=[rep_s],
        hidden=16,
        dropout=0.1,
        n_repeats=3,
        epochs=60,
        seed=0,
        device="cpu",
    )
    assert tr_s.shape == (2, 120)
    assert ev_s.shape == (2, 50)
    y_rep = (rep[:, 0] + rep[:, 1] > 0).astype(np.int64)
    assert ((ev_s[1] > 0) == y_rep).mean() > 0.85


def test_matmul_precision_guard_restores_previous_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    state = {"prec": "highest"}

    def fake_get() -> str:
        return state["prec"]

    def fake_set(val: str) -> None:
        calls.append(val)
        state["prec"] = val

    monkeypatch.setattr(torch, "get_float32_matmul_precision", fake_get)
    monkeypatch.setattr(torch, "set_float32_matmul_precision", fake_set)

    with mr._matmul_precision_guard(torch.device("cuda")):
        assert state["prec"] == "high"
    assert state["prec"] == "highest"
    assert calls == ["high", "highest"]


def test_extract_readouts_memmap_matches_m2_reduce_bit_for_bit(
    tiny_qwen3: LoadedModel, tmp_path: Path
) -> None:
    from tomography.experiments import m2_readers as m2

    # Multi-token span exercises float32 summation order against m2._reduce.
    body = " ".join(f"word{i}" for i in range(15))
    texts = [
        f"Consider sentiment: {body}. Answer:",
        f"Consider sentiment: happy sad {body}. Answer:",
    ]
    spans = [(20, len(t) - 9) for t in texts]
    layers = (1, 2, 3)
    cfg = m2.Config(model="tiny-qwen3", batch_size=2, token_layers=None)
    m2_out = m2._token_pass(
        tiny_qwen3, texts, spans, ["mean", "max"], layers, cfg
    )
    mmap = mr.extract_readouts_memmap(
        tiny_qwen3, texts, spans, layers, tmp_path / "det.mmap", batch_size=2
    )
    try:
        np.testing.assert_array_equal(
            mmap[:, mr.ATOMIC_INDEX["mean"]], m2_out["mean"].data
        )
        np.testing.assert_array_equal(
            mmap[:, mr.ATOMIC_INDEX["max"]], m2_out["max"].data
        )
    finally:
        del mmap


def test_standardize_blocks_device_arg_matches_cpu() -> None:
    rng = np.random.default_rng(13)
    tr = rng.standard_normal((3, 64, 16)).astype(np.float32) * 3.0 + 1.5
    ev = rng.standard_normal((3, 20, 16)).astype(np.float32) * 3.0 + 1.5
    tr_c, [ev_c] = mr.standardize_blocks(
        tr, [ev], block_widths=(8, 8), device="cpu"
    )
    tr_a, [ev_a] = mr.standardize_blocks(
        tr, [ev], block_widths=(8, 8), device="auto"
    )
    np.testing.assert_allclose(tr_a, tr_c, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(ev_a, ev_c, atol=1e-5, rtol=1e-5)


def _consistency_rows(
    rng: np.random.Generator,
    *,
    n_texts: int,
    n_renderings: int,
    n_layers: int = 2,
    d: int = 4,
    identical: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Builds shuffled rows: text signal in column 0, rendering noise after."""
    y_text = np.tile([0, 1], n_texts // 2).astype(np.int64)
    base = rng.standard_normal((n_layers, n_texts, 1, d)).astype(np.float32)
    base[:, :, 0, 0] += np.where(y_text == 1, 1.5, -1.5).astype(np.float32)
    shift = rng.standard_normal((n_layers, n_texts, n_renderings, d)).astype(
        np.float32
    )
    shift[..., 0] = 0.0
    if identical:
        shift[:] = 0.0
    x_grid = base + shift
    texts, renderings = np.meshgrid(
        np.arange(n_texts), np.arange(n_renderings), indexing="ij"
    )
    order = rng.permutation(n_texts * n_renderings)
    x = x_grid.reshape(n_layers, -1, d)[:, order]
    text_ids = (texts.reshape(-1)[order] * 7 + 3).astype(np.int64)
    rendering_ids = (renderings.reshape(-1)[order] * 2 + 10).astype(np.int64)
    y = y_text[texts.reshape(-1)[order]]
    return x, y, text_ids, rendering_ids, x_grid


def _within_text_residual(
    scores: np.ndarray, text_ids: np.ndarray, rendering_ids: np.ndarray
) -> float:
    """Returns the mean squared within-text residual `e(i, a)` of 5.4."""
    _, ti = np.unique(text_ids, return_inverse=True)
    _, ai = np.unique(rendering_ids, return_inverse=True)
    grid = np.zeros((ti.max() + 1, ai.max() + 1))
    grid[ti, ai] = scores
    c = grid - grid.mean(axis=0, keepdims=True)
    e = c - c.mean(axis=1, keepdims=True)
    return float((e * e).mean())


def test_penalty_matches_the_formula() -> None:
    rng = np.random.default_rng(41)
    n_b, n_k = 5, 4
    s = rng.standard_normal((2, 3, n_b, n_k))
    gamma = np.array([[0.1, 1.0, 10.0], [0.5, 2.0, 0.0]])

    expected = np.zeros((2, 3))
    for u in range(2):
        for v in range(3):
            total = 0.0
            for i in range(n_b):
                c_i = [
                    s[u, v, i, a] - sum(s[u, v, j, a] for j in range(n_b)) / n_b
                    for a in range(n_k)
                ]
                for a in range(n_k):
                    total += (c_i[a] - sum(c_i) / n_k) ** 2
            expected[u, v] = gamma[u, v] * total / (n_b * (n_k - 1))

    got = mr._consistency_penalty(
        torch.as_tensor(s, dtype=torch.float64),
        torch.as_tensor(gamma, dtype=torch.float64),
    )
    assert got.shape == (2, 3)
    np.testing.assert_allclose(got.numpy(), expected, rtol=1e-12, atol=1e-14)


def test_identical_renderings_give_zero_penalty() -> None:
    rng = np.random.default_rng(43)
    per_text = rng.standard_normal((2, 6, 1))
    per_rendering = rng.standard_normal((2, 1, 3))
    gamma = torch.full((2,), 10.0, dtype=torch.float64)
    for s in (np.broadcast_to(per_text, (2, 6, 3)), per_text + per_rendering):
        got = mr._consistency_penalty(
            torch.as_tensor(np.ascontiguousarray(s)), gamma
        )
        np.testing.assert_allclose(got.numpy(), 0.0, atol=1e-12)

    x, y, text_ids, rendering_ids, _ = _consistency_rows(
        rng, n_texts=40, n_renderings=3, identical=True
    )
    kwargs = {
        "text_ids": text_ids,
        "rendering_ids": rendering_ids,
        "hidden": 8,
        "dropout": 0.0,
        "n_repeats": 2,
        "epochs": 5,
        "seed": 3,
    }
    tr_lo, _ = mr.fit_batched_consistency_mlp(
        x, y, (1.0, 1.0), (0.0,), **kwargs
    )
    tr_hi, _ = mr.fit_batched_consistency_mlp(
        x, y, (1.0, 1.0), (10.0,), **kwargs
    )
    np.testing.assert_allclose(tr_hi, tr_lo, atol=1e-6)


def test_batches_hold_whole_texts(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(47)
    n_texts, n_k, epochs = 40, 3, 2
    x, y, text_ids, rendering_ids, _ = _consistency_rows(
        rng, n_texts=n_texts, n_renderings=n_k
    )
    # 120 rows: the batch of 5.2 is 64 rows, so B = 64 // 3 = 21 texts.
    assert mr._make_batch_size(n_texts * n_k) == 64
    expected_b = 21

    real_batches = mr._text_row_batches
    real_penalty = mr._consistency_penalty
    batch_log: list[np.ndarray] = []
    penalty_shapes: list[tuple[int, ...]] = []

    def spy_batches(*args: object, **kw: object) -> list[torch.Tensor]:
        out = real_batches(*args, **kw)  # type: ignore[arg-type]
        batch_log.extend(b.cpu().numpy() for b in out)
        return out

    def spy_penalty(logits: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
        penalty_shapes.append(tuple(logits.shape))
        return real_penalty(logits, gamma)

    monkeypatch.setattr(mr, "_text_row_batches", spy_batches)
    monkeypatch.setattr(mr, "_consistency_penalty", spy_penalty)
    mr.fit_batched_consistency_mlp(
        x,
        y,
        (1.0, 1.0),
        (0.1, 1.0),
        text_ids=text_ids,
        rendering_ids=rendering_ids,
        hidden=8,
        n_repeats=2,
        epochs=epochs,
    )

    assert [b.shape for b in batch_log] == [(21, 3), (19, 3)] * epochs
    for epoch in range(epochs):
        seen: list[int] = []
        for rows in batch_log[2 * epoch : 2 * epoch + 2]:
            for text_rows in rows:
                assert len(set(text_ids[text_rows].tolist())) == 1
                np.testing.assert_array_equal(
                    rendering_ids[text_rows], [10, 12, 14]
                )
                seen.append(int(text_ids[text_rows[0]]))
        assert sorted(seen) == sorted(set(text_ids.tolist()))
    # 2 layers, 2 gammas x 2 repeats, B texts, K renderings.
    assert penalty_shapes == [(2, 4, expected_b, n_k), (2, 4, 19, n_k)] * epochs

    # Never fewer than 2 texts per batch, never more than the texts held.
    assert mr._consistency_batch_texts(10_000, 1024) == 2
    assert mr._consistency_batch_texts(5, 2) == 5
    assert mr._consistency_batch_texts(256, 4) == 64


def test_penalty_enters_the_loss() -> None:
    rng = np.random.default_rng(53)
    x, y, text_ids, rendering_ids, _ = _consistency_rows(
        rng, n_texts=40, n_renderings=3
    )
    kwargs = {
        "text_ids": text_ids,
        "rendering_ids": rendering_ids,
        "hidden": 16,
        "n_repeats": 2,
        "epochs": 40,
        "lr": 3e-3,
        "seed": 1,
    }
    tr, [ev] = mr.fit_batched_consistency_mlp(
        x, y, (0.1, 1.0), (0.0, 10.0), eval_x=[x[:, :7]], **kwargs
    )
    assert tr.shape == (2, 2, 120)
    assert ev.shape == (2, 2, 7)
    for layer in range(2):
        loose = _within_text_residual(tr[layer, 0], text_ids, rendering_ids)
        tight = _within_text_residual(tr[layer, 1], text_ids, rendering_ids)
        assert tight < 0.5 * loose

    per_tr, [per_ev] = mr.fit_batched_consistency_mlp(
        x,
        y,
        (0.1, 1.0),
        (10.0, 0.0),
        eval_x=[x[:, :7]],
        per_layer=True,
        **kwargs,
    )
    swap_tr, _ = mr.fit_batched_consistency_mlp(
        x, y, (0.1, 1.0), (0.0, 10.0), per_layer=True, **kwargs
    )
    assert per_tr.shape == (2, 120)
    assert per_ev.shape == (2, 7)
    # Per layer, each network takes its own gamma: 10 tightens, 0 does not.
    tight_0 = _within_text_residual(per_tr[0], text_ids, rendering_ids)
    loose_0 = _within_text_residual(swap_tr[0], text_ids, rendering_ids)
    tight_1 = _within_text_residual(swap_tr[1], text_ids, rendering_ids)
    loose_1 = _within_text_residual(per_tr[1], text_ids, rendering_ids)
    assert tight_0 < 0.5 * loose_0
    assert tight_1 < 0.5 * loose_1

    with pytest.raises(ValueError, match="every rendering"):
        mr.fit_batched_consistency_mlp(
            x[:, 1:],
            y[1:],
            (0.1, 1.0),
            (1.0,),
            text_ids=text_ids[1:],
            rendering_ids=rendering_ids[1:],
        )
    y_bad = y.copy()
    first = np.flatnonzero(text_ids == text_ids[0])[0]
    y_bad[first] = 1 - y_bad[first]
    with pytest.raises(ValueError, match="label"):
        mr.fit_batched_consistency_mlp(
            x,
            y_bad,
            (0.1, 1.0),
            (1.0,),
            text_ids=text_ids,
            rendering_ids=rendering_ids,
        )


def test_fit_batched_mlp_unchanged() -> None:
    # Golden values recorded at 9913930f: the V-cons trainer must leave the
    # M5 scorer, its seeds and its batching bit for bit as they were.
    rng = np.random.default_rng(31)
    x = rng.standard_normal((2, 200, 3)).astype(np.float32)
    y = (x[0, :, 0] > 0).astype(np.int64)
    ev = rng.standard_normal((2, 10, 3)).astype(np.float32)
    kwargs = {"hidden": 8, "n_repeats": 2, "epochs": 3, "seed": 7}

    tr, [e] = mr.fit_batched_mlp(x, y, (10.0, 0.1), eval_x=[ev], **kwargs)
    np.testing.assert_allclose(
        tr[:, :, :3],
        [
            [
                [0.427951053, 1.023082227, 0.081621695],
                [-0.263266681, -0.722994536, -0.361392928],
            ],
            [
                [-0.097084075, 0.098161891, 0.39479696],
                [0.138586424, -0.153031781, -0.108363748],
            ],
        ],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        e[:, :, :3],
        [
            [
                [0.343409851, -0.054455996, -1.128119782],
                [-1.132050276, -0.479722321, -0.068783432],
            ],
            [
                [0.193060566, -0.04629299, 0.52639553],
                [0.484712556, 0.020802357, -0.622731304],
            ],
        ],
        atol=1e-6,
    )

    trp, [ep] = mr.fit_batched_mlp(
        x, y, np.array([10.0, 0.1]), eval_x=[ev], per_layer=True, **kwargs
    )
    np.testing.assert_allclose(
        trp[:, :3],
        [
            [-0.225555502, -0.092972606, 0.157522935],
            [-0.060378209, 0.371074326, -0.131793946],
        ],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        ep[:, :3],
        [
            [1.060972676, 0.370844327, 0.142069265],
            [-0.656370223, -0.018766042, 0.568797853],
        ],
        atol=1e-6,
    )
