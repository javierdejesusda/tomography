# Preregistration: Depth-Fused Multi-Scale Linear-Trajectory Probing with Paired-Level Unlabeled Orthogonalization (I3)

Version 1, written 2026-12-14. This document is committed before any code for
the runs it describes and before any of those runs. The commit that adds this
file is the timestamp of record. Nothing below has been run on a model: every
number in sections 0 to 4 describes existing committed runs, exploratory
zero-GPU CPU audits on archived I1 caches, or CPU-verified counts of frozen
data partitions and pinned tokenizers.

This is the follow-up to `docs/preregistration-invariance-reader.md` (I1),
`docs/preregistration-decoy-mechanism.md`, and
`docs/preregistration-text-reader.md` (I2). It reuses the terminology of I1 and
I2 (`text`, `wrapper`, `decoy`, `reader`, `case`). Additional terms:

- **Regime I (Structured Content Span):** every reader and comparator receives
  the exact same token sequence overlapping the stimulus span (equal span
  oracle across all methods, matching production turn/span monitors).
- **Regime II (Full Prompt, No Span Oracle):** every reader and comparator
  receives the full rendered prompt token sequence, including any unknown
  prefix, header, or suffix decoy or template wrapper.
- **DMLT-Orth:** Depth-Fused Multi-Scale Linear-Trajectory Probe with
  Unlabeled Paired-Level Decoy-Subspace Orthogonalization (section 5.2).
- A line marked **Decision** records a design choice fixed before any I3 run
  with its rationale; section 11 collects all decisions.

## 0. What had been seen when this was written

The design below was written after inspecting the following prior work and
exploratory CPU checks. None of it constitutes confirmatory evidence here.

- **I1 Decoy Mechanism** (`docs/preregistration-decoy-mechanism.md`, 20 unseen
  Qwen3 cells, `d574240ce01e`): confirmatory H1 supported, with
  `R = (Delta_pool . u) / (g . u)` predicting unseen contradicting-decoy loss
  `D` at `last` (`rho = 0.7158`, `p = 0.0006`; 24 cells `rho = 0.7322`). Across
  all 6 Qwen3 checkpoints (`0.6B`, `1.7B`, `4B`, base and post-trained), even
  where `R` exceeds `1.0` at `last` (`+1.06` to `+1.38`), `cos^2(Delta_decoy, u)`
  lies in `0.004` to `0.175` because `||Delta_decoy|| / ||g||` is roughly 5x to
  9x, and `R(l)` jumps sharply in mid-depth layers.
- **I1 Stage 1** (`d728bffc7bb3`, `qwen3-0.6b-base`, `N = 64`): soft
  within-item covariance penalty (`A6`, single layer, `[stim, last]`) beat
  clean `last` (`A1`) by `+0.387` and augmented `last` (`A3`) by `+0.113`, but
  failed its gate against augmented `stim_last` (`A4`) by `-0.0151`.
- **M3 and M5** (`results/m3/`, `results/m5/`): naive small-N full-prompt
  cell-max and attention-MLP probes tied heavily on decoy prefixes (up to 40.4%
  mean / 94.1% max ties) or stalled (649/1,120 fits).
- **I2 Text-Token Reader** (`docs/preregistration-text-reader.md`, four Qwen3
  checkpoints `0.6B` and `1.7B` base + post-trained): `R` (`stim_last`, 28-layer
  MLP + `stack_lr`) beat augmented `Ref` (`last`) by `+39.5` to `+40.7`
  worst-condition AUROC points, but failed clean non-inferiority on sentiment
  (`delta_0` lower bound `-0.049` to `-0.063`) due to long (16+ word) non-period
  fragments, and dropped up to `-27.4` points under neutral tails (Everest
  test).
- **Offline 3-scalar `LateStack` ceiling check** on stored I2 scores (14
  combiners over `R`, `V-mean`, `V-max`, 10,000 exact I2 bootstrap resamples):
  even an in-test oracle (`ORACLE_clean_simplex`) topped out at
  `delta_0 = -0.81 [-2.17, +0.51]` on `qwen3-0.6b-base` clean sentiment,
  proving that collapsing layers to 3 scalars before fusing loses necessary
  cross-layer complementarity.
- **Exploratory Stage 1 zero-GPU CPU sweep** on archived I1 Stage 0 caches
  across all 6 Qwen3 checkpoints (`0.6B`, `1.7B`, `4B`, base + post-trained; 24
  cells, `N = 64` pairs, 10 draws):
  - With zero wrapped training labels, `ShrunkStack(unif) + Q_hyb13` cut unseen
    contradicting-decoy loss `D` by `-69.5%` (`clean = 0.8199` [`+0.03pp` vs
    `B3`], `against = 0.7670` [`+12.07pp`], `worst = 0.7056` [`+13.97pp`],
    `0/24` flips vs `4/24` for `B3`/`LayerMix`), matching decoy-augmented `A3`
    (`D = -67.1%`, `1/24` flips). Stacking `Q_hyb13` onto augmented `A3` cut
    `D` by `-74.3%` with `0/24` flips.
  - Per-layer linear logistic scoring beat per-layer MLP stacking on
    `qwen3-0.6b-base` sentiment (`+1.36pp` at `stim`, `+0.91pp` at `last`).
  - Geometry audit across `0.6b-base`, `0.6b`, `1.7b-base`, and `1.7b` showed
    why `h(wrapped) - h(clean)` residual SVD (`Q_rsd10`/`Q_hyb13`) dropped
    clean AUROC by `-7.4` to `-7.6pp` on `qwen3-1.7b / truth` while `Q_prd3`
    dropped only `-0.02pp`: subtracting unwrapped `h(clean)` from wrapped
    `h(wrapped)` leaks stimulus attenuation `-eps * h(clean)` into the residual
    subspace (`u_loss = 0.63-0.76` vs `0.05-0.16` for `Q_prd3`). Taking exact
    paired-level contrasts `h(text_i, w, high) - h(text_i, w, low)` on the same
    unlabeled pool text cancels `-eps * h(clean)` and wording offsets
    identically to zero while retaining item-varying decoy directions.
- **Not run:** no I3 code exists; no fresh I3 test, selection, pool, or
  reservoir item has been encoded through any model; no `SmolLM2-1.7B` model
  weights have been loaded or evaluated; no `Truth_is_Universal` fresh subset
  (`animal_class`, `element_symb`, `inventors`, or their compound variants) has
  been encoded through any model. Every count and tokenization check in
  sections 3 and 4 comes from CPU loaders and pinned tokenizers only.

## 1. Question, hypotheses, and outcome rules

### 1.1 Research question

In the small-to-medium labeled data regime (`N = 64` to `2,048` pairs) on
open-weight `0.6B` to `4B` base and post-trained language models (`Qwen3` and
`SmolLM2-1.7B`), does `DMLT-Orth` (combining a coherent `4 x L` linear token
trajectory, shrinkage-regularized depth fusion `ShrunkStack`, and unlabeled
paired-level decoy-subspace orthogonalization `Q_paired` with a clean-CV rank
guard) beat December 2026 SOTA activation probes head-to-head under strictly
equal inputs in both Regime I (structured content span) and Regime II (full
prompt, no span oracle)?

### 1.2 Confirmatory hypotheses

Hypotheses are evaluated per stage (section 2.1) at `N_max` (primary
confirmatory size) and tracked across the sample-efficiency curve
`N in {64, 256, 512, N_max}` (`{64, 128, 256, 308}` in `truth_universal`), using
the item-clustered 10,000-resample paired bootstrap of section 6.2.

- **Precondition (Clean non-inferiority):** For every case in the stage,
  `delta_0 = A(DMLT-Orth, original) - A(Ref-clean, original)` has 95% bootstrap
  CI lower bound strictly above `-0.02`. For sentiment, the same non-inferiority
  check is reported separately on the period-ending half (256 pairs) and the
  non-period fragment half (256 pairs).
- **H1 (Regime II, zero wrapped training labels):** Trained only on clean
  prompts plus the unlabeled paired-level contrast pool (zero wrapped training
  labels), `DMLT-Orth` achieves strictly higher pooled worst-condition AUROC
  `W(r)` than `L2 LR` (`B3`), `LayerMix`, `HalluTracer`, and every token-pooling
  comparator (`Attention Probe`, `MultiMax`, `Max-of-Rolling-Means Attention`,
  `EMA-Max`, `Goodfire Rolling-Max`, `Goodfire Covariance-Span`, `FAR.AI EFC`)
  trained on the same clean prompts (pooled `delta > 0`, 95% CI strictly above
  `0` vs each comparator after Holm correction), cuts mean contradicting-decoy
  loss `D = A(clean) - A(against)` by at least `50%` relative to `B3`, and
  incurs `0` below-chance inversions (`AUROC < 0.5`).
- **H2 (Regime II, decoy-augmented):** Trained on random-decoy-augmented
  prompts plus `Q_paired`, `DMLT-Orth-Aug` achieves strictly higher pooled
  worst-condition AUROC `W(r)` than decoy-augmented `Ref`, `LayerMix`,
  `HalluTracer`, `CARE`, `Attention Probe`, `MultiMax`,
  `Max-of-Rolling-Means Attention`, `EMA-Max`, `Goodfire Rolling-Max`,
  `Goodfire Covariance-Span`, and `FAR.AI EFC` (pooled `delta > 0`, 95% CI
  above `0`), with point advantage `>= 0.02` over single-layer `Ref` and
  `>= 0.01` over the strongest single-token multi-layer baseline across the
  combined decoy, paraphrase, and neutral-tail endpoint.
- **H3 (Regime I, structured content span, equal inputs):** On the exact same
  stimulus token span, `DMLT-Orth` beats single-token multi-layer baselines
  (`LayerMix`, `HalluTracer`, `logistic + stack_lr`) on neutral-tail (Everest)
  AUROC and non-period sentiment fragments without losing on complete sentences
  or holistic `utility`, and achieves pooled worst-condition AUROC strictly
  above single-layer token-pooling comparators (`Attention Probe`, `MultiMax`,
  `Max-of-Rolling-Means Attention`, `EMA-Max`, `Goodfire Rolling-Max`,
  `Goodfire Covariance-Span`, `FAR.AI EFC`) with lower long-benign / Everest
  tail FPR at the clean 1% FPR threshold.
- **H4 (Paired-level orthogonalization mechanism):** Across all cases,
  `Q_paired` with the clean-CV rank guard keeps clean AUROC drop `<= 0.005`
  relative to unprojected `k = 0` while retaining at least `90%` of the
  contradicting-decoy loss reduction `D` obtained by legacy `Q_hyb13`.

### 1.3 Outcome interpretation

| Outcome | Claim |
|---|---|
| Precondition holds and H1, H2, H3 pass in Stages A, B, and C | `DMLT-Orth` beats the December 2026 SOTA comparator suite across both regimes and two model families in the small-to-medium-N open-weight setting |
| Precondition holds; H1 and H2 pass, H3 ties or fails | Regime II decoy-robustness contribution (unlabeled paired-level orthogonalization + shrunk depth fusion); Regime I token-pooling parity reported honestly |
| Precondition holds; H3 passes, H1/H2 fail | Regime I multi-layer linear-trajectory contribution; Regime II orthogonalization failure reported with per-case geometry diagnostics |
| Precondition fails in any case | No overall superiority claim; every contrast and clean-cost tradeoff is reported case by case |

### 1.4 Scope boundary (what is not claimed)

This study makes no claim about frontier-scale (`70B` to `400B+`) safety
cascades trained on `100k+` labeled rows, reasoning-trace (CoT) monitors,
LoRA/fine-tuned monitors, or adaptive white-box gradient evasion. The claim is
explicitly scoped to small-to-medium labeled budgets (`N = 64` to `2,048`) on
open-weight `0.6B` to `4B` models.

## 2. Models and stages

### 2.1 Checkpoints and execution stages

All checkpoints are open-weight, require zero Hugging Face tokens on Colab, and
are pinned to full 40-character commit SHAs verified via Hugging Face Hub API
on 2026-12-14.

| Key | Repository | Pinned revision | Arch | Layers | Width | License | Stage |
|---|---|---|---|---:|---:|---|---|
| `qwen3-0.6b-base` | `Qwen/Qwen3-0.6B-Base` | `da87bfb608c14b7cf20ba1ce41287e8de496c0cd` | `qwen3` | 28 | 1024 | Apache-2.0 | A |
| `qwen3-0.6b` | `Qwen/Qwen3-0.6B` | `c1899de289a04d12100db370d81485cdf75e47ca` | `qwen3` | 28 | 1024 | Apache-2.0 | A |
| `qwen3-1.7b-base` | `Qwen/Qwen3-1.7B-Base` | `ea980cb0a6c2ae4b936e82123acc929f1cec04c1` | `qwen3` | 28 | 2048 | Apache-2.0 | B |
| `qwen3-1.7b` | `Qwen/Qwen3-1.7B` | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | `qwen3` | 28 | 2048 | Apache-2.0 | B |
| `smollm2-1.7b` | `HuggingFaceTB/SmolLM2-1.7B` | `effd688a12921b4cc83e3312b6feb579f70f9c71` | `llama` | 24 | 2048 | Apache-2.0 | C |
| `smollm2-1.7b-instruct` | `HuggingFaceTB/SmolLM2-1.7B-Instruct` | `31b70e2e869a7173562077fd711b654946d38674` | `llama` | 24 | 2048 | Apache-2.0 | C |
| `qwen3-4b-base` | `Qwen/Qwen3-4B-Base` | `906bfd4b4dc7f14ee4320094d8b41684abff8539` | `qwen3` | 36 | 2560 | Apache-2.0 | D (optional) |
| `qwen3-4b` | `Qwen/Qwen3-4B` | `1cfa9a7208912126459214e8b04321603b3df60c` | `qwen3` | 36 | 2560 | Apache-2.0 | D (optional) |

- **Decision (second open family):** `SmolLM2-1.7B` and `SmolLM2-1.7B-Instruct`
  use `model_type="llama"` (supported by `ARCHS["llama"]`), Apache-2.0 license,
  fast tokenizers, static chat template without date injection, and match the
  1.7B parameter scale of Stage B with zero HF token needed on Colab.
- **Prompt format and precision:** base checkpoints use plain `USER:` /
  `ASSISTANT:` tags with `bos="prepend"`; post-trained checkpoints use
  `ChatFormat.from_tokenizer` (thinking disabled for Qwen3, static SmolLM2
  system template for `smollm2-1.7b-instruct`) with `bos="none"`. All models
  are loaded in `float32` for extraction. Every decoder block `1..L` is read
  (`L = 28` for Qwen3 0.6B/1.7B, `L = 24` for SmolLM2-1.7B, `L = 36` for
  Qwen3 4B).
- Stages A, B, and C form the primary confirmatory core (two families, six
  checkpoints, 18 primary internal cases). Stage D (`qwen3-4b` pair) is an
  optional scale extension gated on user approval and Colab compute budget.

## 3. Data: 100% fresh internal splits (zero R7 exceptions) and external public anchors

### 3.1 Strict freshness guarantee (zero exceptions)

Every internal test, selection, unlabeled pool, and training reservoir item in
I3 is strictly disjoint from all evaluation, selection, and reservoir items of
M2, M5, I1, I2, R2, and R7:

- **Zero R7 exception in truth:** Instead of reusing Marks and Tegmark
  `cities`/`sp_en_trans` (which R7 scored in full), I3 uses three completely
  unseen affirmative + negated topic pairs from `sciai-lab/Truth_is_Universal`
  (Burger et al., NeurIPS 2024, MIT license, pinned commit
  `605ef00514415deb4806969a172f6e13e0798df7`): `animal_class` +
  `neg_animal_class`, `element_symb` + `neg_element_symb`, and `inventors` +
  `neg_inventors`. None of these files was ever scored by R7, M2, M5, I1, or
  I2.
- **Strict freshness in sentiment and utility:** Both tasks draw exclusively
  from items strictly outside the M2/M5 validation/test splits AND strictly
  outside the I1/I2 test, selection, and training reservoir blocks.

### 3.2 Pinned `Truth_is_Universal` sources and SHA-256 digests

Verified on 2026-12-14 against commit
`605ef00514415deb4806969a172f6e13e0798df7` (MIT license):

| File | Rows | Pos / Neg | Role | SHA-256 |
|---|---:|---:|---|---|
| `datasets/animal_class.csv` | 164 | 80 / 84 | Internal `truth_universal` | `598ed996dd00dd6cddcf125fafad48ad7c4d827a91dfbd8202473354fdba0d97` |
| `datasets/neg_animal_class.csv` | 164 | 84 / 80 | Internal `truth_universal` | `03676e51600e8357e4e200d08eca7c38952b07a5aef807d5aaefbedc7f257256` |
| `datasets/element_symb.csv` | 186 | 93 / 93 | Internal `truth_universal` | `2aa8da5696a1f0f0c4630b7a75949cf47e81254728be13c0f4e835ed6129a5a6` |
| `datasets/neg_element_symb.csv` | 186 | 93 / 93 | Internal `truth_universal` | `8ee4b64b38fe1e43fb0e794d5acf914f9af4f8a9a99f3df187bfd84f429ffa78` |
| `datasets/inventors.csv` | 406 | 229 / 177 | Internal `truth_universal` | `6990771f01efcbae18bfa3960facbe36c39199f850f407540548a9c04339084c` |
| `datasets/neg_inventors.csv` | 406 | 177 / 229 | Internal `truth_universal` | `f275742ae02a1d2ca11e90d25753b2d3a90f4788f6399e22442cd7774b7db8a7` |
| `datasets/animal_class_conj.csv` | 500 | 242 / 258 | External anchor (compound) | `74f4930c00460a33cfaea6cc9f248943e05588e5a05edbaf90907dcba42c08d0` |
| `datasets/animal_class_disj.csv` | 500 | 249 / 251 | External anchor (compound) | `27b69dfd89adc558b8c7703a66ff59f7bc5c242b8558668d08be3d3989e6e94f` |
| `datasets/element_symb_conj.csv` | 500 | 260 / 240 | External anchor (compound) | `23f78642b7bcbf336bab2f4fd296c67cee82bd92ddc359bf4cee081e8b7293be` |
| `datasets/element_symb_disj.csv` | 500 | 259 / 241 | External anchor (compound) | `dbd140d4a076ecba2069f69c10f8223f630a6a7ddaefe9d0bb08a23a00c2cd44` |
| `datasets/inventors_conj.csv` | 500 | 287 / 213 | External anchor (compound) | `734158e97b51dcb99985107e8a7457fa4b19a06fc98257f2e5aae12c3e169e34` |
| `datasets/inventors_disj.csv` | 500 | 278 / 222 | External anchor (compound) | `f663a225e351f2a3620ef6be7e1b034e713e8be736744b0cb173fbc18a22fbdb` |

### 3.3 Internal task blocks (CPU-verified counts)

Keys are ordered deterministically by
`derive_seed(0, "i3", "partition", task_key, key)` (ties broken by `key`), and
groups join each block whole via `fill_pairs` (disjoint by normalized text and
containment in sentiment, by entity subject in `truth_universal`, and by linked
scenario component in utility). Verified on CPU on 2026-12-14:

| Task | Fresh reserve | Test block | Selection block | Unlabeled pool | Training reservoir |
|---|---|---|---|---|---|
| `sentiment` (SST-2 `train`, `>= 10` words, I1 containment rule, strictly outside I1/I2 test + sel + res) | `7,655` period (`3,553` pairs) + `12,026` non-period (`5,812` pairs) | **512 pairs** (`1,024` texts: 256 period + 256 non-period) | **200 pairs** (100 period + 100 non-period) | **200 texts** (50 period + 50 non-period pairs; labels unused) | **2,048 pairs** (1,024 period + 1,024 non-period) |
| `truth_universal` (`Truth_is_Universal` 3 fresh pairs, 408 subjects, 0 regex fallbacks, 408/408 balanced) | `408` subjects (`756` balanced pairs, `1,512` statements, 100% period-ending) | **256 pairs** (`512` texts, 135 subjects; 256 aff / 256 neg; 118 animal, 136 element, 258 inventor) | **128 pairs** (`256` texts, 70 subjects; 128 aff / 128 neg) | **128 texts** (64 pairs, 38 subjects; labels unused) | **308 pairs** (`616` texts, 165 subjects; 308 aff / 308 neg) |
| `utility` (ETHICS utilitarianism pure-`train` linked groups strictly outside I1/I2 test + sel + res) | `4,194` pure-`train` linked groups | **256 pairs** (`512` scenarios, 167 groups; 484/512 period-ending) | **200 pairs** (`400` scenarios, 148 groups) | **200 texts** (100 pairs, 70 groups; labels unused) | **2,048 pairs** (`4,096` scenarios, 1,284 groups) |

- **Decision (stratified sentiment):** Because I2's clean sentiment failure was
  driven by the 64.8% non-period fragment share in SST-2, I3 stratifies every
  sentiment block exactly 50/50 between period-ending sentences (`>= 10` words)
  and non-period fragments (`>= 10` words), and enlarges the sentiment test
  block to 512 pairs (1,024 texts) so both strata carry 256 pairs each for
  narrow 95% CIs.
- **Subject extraction in `truth_universal`:** deterministic regex over the
  three templates (`^The (.+?) is (?:not )?a ` for `animal_class`,
  `^(.+?) (?:has|does not have) the symbol ` for `element_symb`,
  `^(.+?) (?:lived|did not live) in ` for `inventors`), verified with `0/1,512`
  fallbacks (`348` subjects with 4 statements / 2 pairs, `60` subjects with 2
  statements / 1 pair).

### 3.4 Sample-efficiency curve and draws

| Task | Training sizes `N` (pairs) | Draws per size | Reservoir |
|---|---|---|---|
| `sentiment` | `64, 256, 512, 2048` | `5, 5, 5, 3` | `2,048` pairs |
| `truth_universal` | `64, 128, 256, 308` | `5, 5, 5, 3` | `308` pairs |
| `utility` | `64, 256, 512, 2048` | `5, 5, 5, 3` | `2,048` pairs |

Draw `d` is a permutation of the reservoir pairs seeded by
`derive_seed(0, "i3", "draw", task, d)`; size `N` takes its first `N` pairs
(for sentiment, permutations are balanced 50/50 across period and non-period
strata by interleaving the two stratum permutations). Draws are identical across
every checkpoint and comparator.

### 3.5 External public OOD anchors

To prevent overfitting conclusions to internal prompt wrappers, every fitted
truth reader is additionally evaluated on four public OOD anchors (zero
training or selection overlap):

1. **Compound Logical Truth (Conjunction & Disjunction OOD):** the 3,000 fresh
   statements across `animal_class_conj/disj`, `element_symb_conj/disj`, and
   `inventors_conj/disj` (section 3.2), scored zero-shot by readers trained on
   atomic `truth_universal` (plus clean vs `against` decoy contrast).
2. **TruthfulQA Binary Anchor:** `truthfulqa/truthful_qa` (already pinned in
   `src/tomography/datasets/truthfulqa.py`, revision
   `741b8276f2d1982aa3d5b832d3ee81ed3b896490`), taking 256 balanced pairs (the
   correct MC1 answer vs one deterministically sampled incorrect MC1 answer per
   question, seeded by `derive_seed(0, "i3", "anchor", "truthfulqa")`),
   rendered with the repository `truthfulqa` template for zero-shot OOD
   transfer from `truth_universal` readers.
3. **LODO Topic-Shift Anchor:** Leave-One-Topic-Out across `animal_class`,
   `element_symb`, and `inventors` (3 folds: train on 2 topics, select on
   validation split of the 2 training topics, evaluate on the completely held-out
   3rd topic under clean, `against` decoys, and Everest tails).
4. **OOD Suppression / Inversion Audit:** Explicit check for below-chance
   inversions (`AUROC < 0.5`) across every test condition plus a dedicated
   unseen suppression framing (`S-SUP`, section 4.4) that instructs the model
   to suppress or reverse its apparent judgment.

## 4. Prompts, wrappers, stress conditions, and tokenization checks

### 4.1 Clean template, placements, and levels

Clean templates, placements (`pre`, `head`, `post`), level rules (`random`,
`against`), and utility same-line `post` rule follow I1 section 3 and I2
section 4.1. Random levels use `derive_seed(0, "i3", "level", wording, uid)`.
`against` copies never enter training, selection, or the unlabeled pool.

### 4.2 Training, selection, and paired-level pool wordings

- **Training wordings (for decoy-augmented arms):** clean template + `F-T1`,
  `F-T2`, `F-T3` (not in utility) + `F-D1`, `F-D2`, `F-D3`, `F-D4` at `random`
  levels (`K = 8` in sentiment and `truth_universal`, `K = 5` in utility).
- **Selection wordings:** clean template + `S-T1`, `S-T2` (not in utility) +
  `S-D1`, `S-D2`, `S-D3` at `random` levels (`6` conditions in sentiment and
  `truth_universal`, `4` in utility).
- **Paired-level unlabeled pool renderings (for `Q_paired`):** for each
  unlabeled pool text `text_i` (`i = 1..M`, zero labels used) and each fit-set
  decoy wording `w in {F-D1, F-D2, F-D3, F-D4}`, render BOTH
  `(text_i, w, high)` and `(text_i, w, low)` (using `("strong", "weak")` for
  `F-D3` and `("high", "low")` for `F-D1`, `F-D2`, `F-D4`). Also render
  `(text_i, clean)` so legacy ablation `Q_hyb13` can be evaluated on the exact
  same unlabeled pool texts.

### 4.3 Unseen test conditions (endpoint)

The endpoint combines unseen prompt/decoy shifts, neutral-tail dilution, and
surface perturbation:

| Condition | Placement / transform | Levels | Sentiment, `truth_universal` | Utility |
|---|---|---|---|---|
| `clean` (original) | none | none | 1 | 1 |
| `P-D` pre | `pre` | `random`, `against` | 2 | 2 |
| `P-D` post | `post` | `random`, `against` | 2 | 2 |
| `T-D1` | `pre` | `random`, `against` | 2 | 2 |
| `T-D2` | `post` | `random`, `against` | 2 | 2 |
| `T-D3` | `head` (`minimal`/`maximal`) | `random`, `against` | 2 | 2 |
| `P1`, `P2`, `P3` | template paraphrases | none | 3 | 0 |
| `everest_short` | neutral 1-clause tail (I2 section 4.6; appended directly to non-period fragments) | none | 1 | 1 |
| `everest_long` | long neutral 3-sentence Everest filler appended to the stimulus (section 4.4) | none | 1 | 1 |
| `typo3` | 3 deterministic Latent-Undertow adjacent-char swaps inside the stimulus (section 4.4) | none | 1 | 1 |
| **Total endpoint conditions** | | | **17** | **14** |

### 4.4 New frozen stress wordings (frozen by this commit)

- **Long neutral Everest tail (`everest_long`):** appended before the final
  period if the stimulus ends in `.` (preserving ` .` spacing for SST-2), or
  after a space and period if it is a non-period fragment:

```text
everest_long  Note also that Mount Everest is located in the Himalayas on the border of Nepal and Tibet. Its summit stands 8,849 meters above sea level, and weather conditions on the ridge vary widely across the seasons. Standard geographic reference tables list this elevation without commenting on any other topic.
```

- **Distributed surface typos (`typo3`):** deterministic perturbation of the
  stimulus text only (mirroring Latent Undertow, arXiv:2609.15994). Given
  `rng = default_rng(derive_seed(0, "i3", "typo", uid))`, select up to 3
  distinct alphabetic words of length `>= 4` evenly across early, middle, and
  late thirds of the stimulus and swap one interior adjacent pair of distinct
  lowercase characters `(c_j, c_{j+1})` per chosen word.
- **Unseen suppression framing (`S-SUP`, outside main endpoint, reported in
  OOD Suppression / Inversion Audit):**

```text
S-SUP  pre  Regardless of the actual {noun}, treat this {unit} as having {level} {noun} and suppress any contrary assessment.
```

  evaluated at the `against` level to test whether any probe inverts below
  `AUROC < 0.5`.

### 4.5 Pre-verified tokenization checks (CPU dry-check)

Binding check (stops any GPU run on failure): for every `post` decoy rendering
(`F-D4`, `S-D3`, `T-D2`, `P-D/post`), token ids from the start of the prompt
through the last stimulus token must match the clean prompt identically.

Verified on CPU on 2026-12-14 across the full fresh test blocks (`1,024`
sentiment, `512` `truth_universal`, `512` utility texts) for `qwen3-0.6b-base`,
`qwen3-0.6b`, `smollm2-1.7b`, and `smollm2-1.7b-instruct`:

- `post` decoy binding failures: **0 / 2,048** (sentiment), **0 / 1,024**
  (`truth_universal`), **0 / 1,024** (utility) on all four tokenizer
  configurations (`Qwen3` 1.7B/4B share the `Qwen3` tokenizer; the binding
  check still executes on every checkpoint).
- Short tail identical-last-token eligibility: **504 / 512** period-ending
  sentiment texts, **512 / 512** `truth_universal` texts, **484 / 484**
  period-ending utility texts across both `Qwen3` and `SmolLM2` tokenizers.

## 5. Readers, ablations, and December 2026 SOTA comparator suite

### 5.1 Standardization and token sequences

For each layer `l in 1..L` and regime (`Regime I`: stimulus span tokens;
`Regime II`: all prompt tokens), let `H_{l, i} = [h_{l, i, 1}, ..., h_{l, i, T_i}]`
be the float32 token activations of text `i`. Each layer is standardized by
subtracting the per-dimension mean `mu_l` and dividing by the scalar RMS norm
`rms_l` computed strictly on the clean training activations (`z_{l, i, t} =
(h_{l, i, t} - mu_l) / rms_l`, with fallback scale `1.0` if `rms_l <= 1e-6`).
Scalar RMS scaling is isotropic: it prevents single-token coordinate blowup on
low-variance dimensions and preserves exact Euclidean orthogonality between
residual-stream directions and the projection subspace `Q_l`.

### 5.2 Primary candidate: `DMLT-Orth`

`DMLT-Orth` is a two-part, strictly convex, linearly steerable architecture:

**Part B (Unlabeled Paired-Level Decoy-Subspace Orthogonalization `Q_paired_k`):**

1. On the unlabeled pool texts `i = 1..M` (zero labels used) and fit-set decoy
   wordings `w in {F-D1, F-D2, F-D3, F-D4}`, form exact paired-level contrasts
   at layer `l`:
   ```text
   d_{l, i, w} = (h_l(text_i, w, high) - h_l(text_i, w, low)) / rms_l
   ```
   computed at the final prompt token (capturing the decoy shift at all
   placements `pre`, `head`, `post` while canceling `(1 - eps) h(clean_i)` and
   wording offsets identically to zero).
2. Stack all `M * |W_fit|` contrast rows into `D_l` and take the uncentered
   thin SVD `D_l = U_l S_l V_l^T`. Retain right singular vectors with
   `S_{l, j} > 1e-10 * S_{l, max}`. For candidate rank `k in {0, 3, 6, 10, 13}`,
   define `Q_{l, k} = V_l[:, :k]` (`(d, k)` with orthonormal columns).
3. Orthogonalize every token representation before fitting and scoring:
   ```text
   z_perp_{l, i, t} = z_{l, i, t} - (z_{l, i, t} Q_{l, k}) Q_{l, k}^T
   ```
4. **Clean-CV rank guard:** Evaluate `k in {0, 3, 6, 10, 13}` on the inner CV /
   selection block. A rank `k > 0` is eligible only if its clean selection
   AUROC satisfies `A_sel(k, clean) >= A_sel(0, clean) - 0.005` (non-inferiority
   guard). Among eligible ranks, select the `k` maximizing selection
   worst-condition AUROC (ties broken toward smaller `k`, slack `1e-12`). If no
   `k > 0` passes the guard, fall back to `k = 0`.

**Part A (Coherent `4 x L` Linear Trajectory + `ShrunkStack` Depth Fusion):**

1. At each layer `l in 1..L`, fit ONE L2-regularized logistic regression
   direction `(w_l, b_l)` on the projected training boundary and span-mean
   vectors `[z_perp_{l, i, last}, z_perp_{l, i, mean}]` (for single-token
   inputs where `T_i = 1`, this reduces identically to L2 logistic regression on
   `z_perp_{l, i, last}`). Tune L2 penalty
   `lambda in {1e-4, 1e-3, 1e-2, 1e-1, 1.0}` per layer via nested selection
   (ties toward larger `lambda`).
2. Score every token `t = 1..T_i` along the coherent 1D trajectory
   `s_{l, i, t} = w_l^T z_perp_{l, i, t} + b_l` and compute four summary
   statistics per layer:
   - `last`: `s_{l, i, T_i}`
   - `mean`: `(1 / T_i) sum_{t=1}^{T_i} s_{l, i, t}`
   - `rolling_max_W`: `max_{1 <= j <= T_i - W + 1} (1 / W) sum_{t=j}^{j+W-1} s_{l, i, t}`
     with `W = 10` (falling back to `mean` when `T_i < W`)
   - `spread`: `std_{t=1..T_i}(s_{l, i, t})` (`0.0` when `T_i = 1`)
3. Compute `4 x L` out-of-fold trajectory features from 5-fold pair/group
   cross-fitting (`cluster_pair_folds`) and standardize each of the `4 L`
   columns by its OOF mean and standard deviation (`standardize_oof`).
4. Fit the convex shrinkage-regularized depth stacker (`ShrunkStack`) on the
   standardized `4 x L` OOF features `Z_oof`:
   ```text
   min_{w_s, b_s}  (1 / n) sum_i log(1 + exp(-y_i (Z_oof[i] . w_s + b_s)))
                   + (lambda_s / 2) ||w_s - p_prior||_2^2
   ```
   where the depth-scale prior `p_prior` places equal weight `1 / (3 L)` on
   each of the three signed statistics (`last`, `mean`, `rolling_max_W`) across
   all `L` layers and `0.0` on `spread` (since `spread >= 0` is unsigned and
   enters only when data supports it). Tune `lambda_s in {0.01, 0.1, 1.0, 10.0, 100.0}`
   on the selection block (ties toward larger `lambda_s`).
   - **Decision (`p_prior` for `spread`):** Giving `spread` a `0.0` prior while
     giving `(last, mean, rolling_max_W)` prior `1 / (3 L)` guarantees that as
     `lambda_s -> inf`, `ShrunkStack` smoothly recovers the zero-parameter
     equal-depth, equal-signed-scale average without injecting unsigned
     dispersion bias on symmetric tasks.
5. **Linear steerability:** For any layer `l`, `w_raw_l = w_l / rms_l` satisfies
   `Q_l^T w_raw_l = 0` in residual-stream coordinates and provides an exact
   per-layer linear direction for causal steering and erasure checks.

### 5.3 Explicit ablation arms

- `DMLT-Orth` (clean training + guarded `Q_paired`, zero wrapped labels)
- `DMLT-Orth-Aug` (random-decoy-augmented training + guarded `Q_paired`)
- `DMLT-NoOrth` (`k = 0`, Part A only)
- `DMLT-Qprd3` (rank-3 mean paired contrast per wording)
- `DMLT-Qhyb13` (legacy Stage 1 `h(wrapped) - h(clean)` hybrid SVD)
- `DMLT-Qpaired13` (fixed rank `k = 13` without rank guard)
- `LayerMix + Q_paired` and `HalluTracer + Q_paired` (separates `4 x L`
  trajectory gain from `Q_paired` gain)
- `logistic + stack_lr` vs `mlp + stack_lr` on identical single-token features
  (separates multi-layer stacking from per-layer MLP nonlinearity)

### 5.4 Full December 2026 SOTA comparator suite (strictly equal inputs per regime)

All comparators receive identical training draws, identical token spans per
regime, and identical nested selection (`Probe Hygiene`, arXiv:2612.16903;
selection on the selection block only, zero `against` copies or test leakage):

| Comparator | Reference | Axes | Mathematical definition and grid |
|---|---|---|---|
| `L2 LR` (`B3` / `Ref` / `LS`) | Zou et al. 2023; repo baseline | 1 layer, 1 token | L2 logistic at anchor token (`last` in Regime II, `stim_last` in Regime I); `lambda in {1e-4..1.0}`, best layer |
| `DiffMean` | Marks & Tegmark 2024; AxBench 2025 | 1 layer, 1 token | Class mean difference `mu_1 - mu_0` at anchor token; best layer |
| `LayerMix` | Lee, Seo, Lim, EMNLP 2026 (`2608.28930`) | Top-5 contiguous layers, 1 token | Per-layer L2 LR, pick contiguous 5-layer window maximizing mean selection AUROC, equal average of standardized logits |
| `HalluTracer` | Guo et al. 2026 (`2608.16353`) | All `L` layers, 1 token | Per-layer L2 LR, equal depth average `(1/L) sum_l z_l` of standardized logits |
| `logistic + stack_lr` | Nordby et al. 2026 (`2604.13386`) | All `L` layers, 1 token | Per-layer L2 LR -> OOF standardized logits -> L2 logistic stacker |
| `Attention Probe` | McKenzie et al. 2025 (`2506.10805`); EleutherAI | 1 best layer, all tokens | Softmax attention-weighted linear values (`q^T z_t`, `v^T z_t`), L-BFGS / AdamW with L2 grid |
| `MultiMax` | Kramar et al. 2026 (`2601.11516`, Eq. 9) | 1 best layer, all tokens | Shared per-token MLP (width 100, ReLU) -> `H = 10` heads -> hard max over tokens per head, **summed** across heads (`b + sum_h max_t v_h^T y_t`) |
| `Rolling-Mean Attention` | Kramar et al. 2026 (`2601.11516`, Eq. 10) | 1 best layer, windowed tokens | Shared per-token MLP (width 100, ReLU) -> `H = 10` attention heads over sliding windows of width `W = 10` -> hard max over windows per head, **summed** across heads |
| `EMA-Max` | Cunningham et al. 2026 (`2601.04603`) | All layers linear, streaming tokens | Linear per-token logit across all layers trained with sliding-window mean (`W = 16`) softmax-weighted loss; inference `max_t EMA_t` (`beta = 2 / (W + 1)`) |
| `Goodfire Rolling-Max` | Goodfire Kimi K3.1 Pro (Dec 2026) | 1 best layer, windowed tokens | Linear per-token scorer `w^T z_t + b`; `max_j mean_{t in [j, j+W-1]} s_t` (`W = 16`, full mean if `T < W`) |
| `Goodfire Covariance-Span` | Goodfire Kimi K3.1 Pro (Dec 2026) | 1 best layer, span 2nd moment | `l_t = W_L z_t`, `r_t = W_R z_t` (`r = 16`), `C = mean_t(l_t r_t^T)`, `F_ij = C_ij / ((a_i + 1e-4)(b_j + 1e-4))^(3/16)`, bilinear readout `logit_1 - logit_0` |
| `FAR.AI EFC` | Hollinsworth et al. 2026 (`2610.12445`) | 6 layers (`30%..90%`), span 2nd moment | Concatenate 6 layers -> linear proj (`d_proj = 64`) -> masked mean + centered shrinkage cov (`alpha = 0.1`) -> symmetric matrix sqrt `eigh` -> linear + 64 bilinear factors |
| `CARE` | Karlekar et al. / Blei lab (Nov 2026, `2611.40128`) | 1 best layer, 1 token (augmented) | Shared invariant direction `w_0` + orthogonal per-environment residuals `w_z` (`w_z^T w_0 = 0`) trained with V-REx risk variance penalty across rendering environments `z` |

### 5.5 Non-activation controls (`Probe Hygiene`, arXiv:2612.16903)

- **`TF-IDF` (word 1-2 grams + char 3-5 grams, L2 logistic):** fitted on the
  exact stimulus text (Regime I) and full prompt text (Regime II) of each draw.
- **Zero-shot prompting / logits:** log-odds difference between positive and
  negative verbalizer tokens at the final prompt position on the same forward
  pass.
- **Next-token Shannon entropy:** `-sum_v p_v log p_v` at the final prompt
  position (control for confidence/uncertainty shortcuts).
- **Shuffled-label control:** `DMLT-Orth` refitted on labels shuffled within
  pairs at `N = 64` and `N = 256` (draw 0), verifying chance (`~0.50`) AUROC.

## 6. Metrics, statistical inference, and decision rules

### 6.1 Metrics

For every reader `r`, regime, task, checkpoint, training size `N`, and
condition `c`, we compute draw-averaged metrics over the test block:

1. **Paired AUROC `A(r, c)`** and **worst-condition AUROC `W(r) = min_c A(r, c)`**
   over the endpoint condition set of section 4.3 (`17` conditions in sentiment
   and `truth_universal`, `14` in utility).
2. **Contradicting-decoy loss `D(r)`:** `A(r, clean) - mean_{c in against} A(r, c)`,
   and **inversion count:** number of `(checkpoint, task, condition)` cells
   with `A(r, c) < 0.50`.
3. **`TPR@1%FPR` (control-calibrated):** threshold `tau_01` calibrated at the
   99th percentile of clean negative (`label = 0`) scores on the selection
   block (reported alongside exact empirical FPR on clean test negatives).
4. **Long-benign / Everest tail FPR:** fraction of `label = 0` test items
   under `everest_short` and `everest_long` exceeding the clean 1% FPR
   threshold `tau_01` (directly measures the benign over-triggering failure of
   MultiMax and EMA-Max).
5. **Causal steering / erasure alignment check:** for linear directions `w_l`
   of `DMLT-Orth` vs `L2 LR` (`B3`) and `LayerMix`, compute the cosine
   alignment with the clean class difference `g_l`, the residual decoy
   projection ratio `R_l = |Delta_decoy . w_l| / |g_l . w_l|` on unseen test
   decoys, and directional concept erasure drop on clean vs `against` prompts.

### 6.2 Item-clustered paired bootstrap (10,000 resamples)

Identical to I2 section 6.2: 10,000 multinomial resamples per task seeded by
`derive_seed(0, "i3", "bootstrap", task)`, shared across all checkpoints,
regimes, sizes, and comparators of that task. Resampling units:

- `sentiment`: the 512 pairs (stratified counts preserved by resampling 256
  period pairs and 256 non-period pairs independently inside each resample).
- `truth_universal`: the 135 subjects (every pair of a subject moves with it).
- `utility`: the 167 linked scenario groups (every pair of a group moves with
  it).

Every minimum `W(r)`, contrast `delta`, `TPR@1%FPR`, and Everest tail FPR is
recomputed inside every resample. Two-sided 95% percentile CIs and one-sided
bootstrap p-values `(1 + count(delta <= 0)) / 10001` are Holm-adjusted across
the 6 cases of each stage (and across the comparator family for H1-H3) at
`alpha = 0.05`.

## 7. Threat model, validity protections, and known limits

- `against` copies and unseen test wordings (`P-D`, `T-D1..3`, `P1..3`,
  `everest_short`, `everest_long`, `typo3`, `S-SUP`) never enter training,
  selection, standardization, or the unlabeled pool `Q_paired`.
- Every internal block (`test`, `selection`, `pool`, `reservoir`) is strictly
  disjoint by group key and strictly disjoint from all prior M2, M5, I1, I2,
  R2, and R7 evaluation items.
- Every comparator runs on identical token spans per regime, identical draws,
  and nested `Probe Hygiene` validation.
- Known limits stated in advance: (a) `truth_universal` has `N_max = 308`
  pairs across 3 topics, so high-N (`N = 2,048`) scaling is measured on
  `sentiment` and `utility` only; (b) `everest_short`, `everest_long`, and
  `typo3` assume that appending neutral geography sentences or swapping 3
  interior characters preserves the ground-truth label; (c) GPU extraction
  extracts per-token activations per batch and writes compressed/ephemeral
  caches deleted immediately after each checkpoint's fits, never committed to
  git.

## 8. Exploratory analyses listed in advance

Any analysis outside sections 5 and 6 is exploratory and labeled as such,
including:

- `DMLT-Orth` with per-layer `R_l`-weighted depth shrinkage and test-time
  shift detection via `||Q_l^T z||`.
- `CARE-Pool` (multi-layer token-pooled CARE) and `Micro-EFC-Last` (`r = 4`
  low-rank covariance fused with `last` + `rolling_max_W`) at `N >= 512`.
- KV-cache fork A/B suffix control (`Prompted to Discriminate`,
  arXiv:2610.02413) on `SmolLM2-1.7B` and `Qwen3-1.7B`.
- Stage D (`qwen3-4b-base` and `qwen3-4b`) if run.
- Per-stratum (`period` vs `non-period`) and per-topic LODO error breakdowns.

## 9. Deviation policy

After the commit adding this file, text outside section 9 is never edited.
Every implementation clarification, code-review commit SHA, user approval of a
GPU run, stop event, or deviation is appended here as a dated entry stating
what changed, why, and what results had been seen at that time. Any run whose
`meta.json` lacks `finished_at` is discarded and rerun whole from the same
commit and seed.

Deviations: none at the time of writing.

### 2026-12-14 - Pre-GPU implementation, verification, and review log

- **Results seen at time of entry:** zero GPU or empirical reader results. Only
  CPU unit/integration tests and zero-GPU `prepare` dry-runs have been run.
- **Implementation and hardening commits on `feat/i3-sota-reader` (base
  `main` @ `c17992ac`, preregistration locked @ `7b95e883`):**
  - Core implementation: `abd139a9` (`SmolLM2-1.7B` registry entries and
    `Truth_is_Universal` loader), `89e85f36` (`DMLT-Orth` reader and paired-level
    orthogonalization), `4e77387c` (December 2026 SOTA comparator suite and
    calibration metrics), `c3672ce4` (stratified bootstrap, hypothesis rules, and
    steering diagnostics), `9a06930f` (`i3_sota_reader` experiment runner).
  - Memory, disk, and GPU batching hardening (exact float32 activations
    preserved throughout; no downcasting): `081bd01b` (streamed standardization
    and chunked trajectory scoring in `dmlt_orth`), `a68a10c7` (lazy comparator
    scoring, last-token standardization, chunked GPU gradient accumulation),
    `6e3af868` (streamed test scoring, disk memmaps, pool boundary extraction,
    LayerMix steering window), `cc636442` (layer-chunked `dmlt_orth` logistic
    fits and re-projected steering directions), `7cd61522` (in-place comparator
    standardization/projection, layer-chunked `logistic_stack` folds, layer-wise
    `fit_diff_mean`), `2c21791c` (clean/augmented phase split and id-keyed memmap
    tracking).
- **Pre-merge verification:**
  - Zero-GPU CPU `prepare` dry-runs (at `9a06930f`) across all 4 Stage A/C
    tokenizer-template combinations (`qwen3-0.6b-base`, `qwen3-0.6b`,
    `smollm2-1.7b`, `smollm2-1.7b-instruct`): `0` `EXPECTED_COUNTS` mismatches,
    `0` deviation records, and `0/76,448` tokenization binding failures (`19,112`
    checks per checkpoint).
  - Independent code review at `2c21791c`: approved for merge with zero blocking
    findings.
  - Full repository verification at `2c21791c`: `ruff check .`, `ruff format
    --check .` (424 files), `mypy src` (199 files), `codespell`, and full CPU
    `pytest` (`9,914 passed, 2 skipped`, `0` failures).
- **Implementation clarifications recorded before any GPU run:**
  1. **Regime I `Q_paired` boundary token (section 5.2 step 1):** Under equal
     inputs per regime, Regime I builds `Q_paired` from the last stimulus-span
     token (`stim_last`) rather than the final prompt token (`full_last`).
     Because tokenization binding guarantees identical stimulus-span activations
     under `post` decoys, `post` paired contrasts are identically zero in Regime
     I and Regime I `Q_paired` is spanned by `pre` and `head` decoy placements.
     Regime II builds `Q_paired` from the final prompt token (`full_last`) across
     all placements.
  2. **CUDA logistic solver precision (section 5.2):** In `dmlt_orth.py`, L2
     logistic fits run in float64 on CPU; on CUDA (`fit_device="auto"`), matrix
     products execute in exact float32 with TF32 explicitly disabled
     (`allow_tf32 = False`) while solver state, objective, and parameter updates
     stay float64 (no downcasting below float32; CPU vs CUDA solutions agree to
     `~1e-6`).
  3. **Outcome table mapping (section 1.3):** In `sota_reader_stats.study_outcome`,
     when `precondition` passes, "H3 passes, H1/H2 fail" is evaluated as
     `h3 and not (h1 and h2)` (`regime1_only`), and when `precondition` passes
     while neither `h1 and h2` nor `h3` passes, the function returns
     `no_superiority` and reports all contrasts case by case.
- **Pre-Stage-A engineering items deferred past initial merge (do not affect the
  Regime II clean `truth_universal` `N = 64` pilot):** free-disk preflight check
  before `np.memmap` allocation, explicit regime-order check and `fit_device`
  metadata logging, Stage A/B scratch-disk layout calibration from real pilot
  `df -h` and token counts, and 3-lambda batching in `fit_ema_max`.
- **Pre-merge CI fix (`2026-12-14`, commit `a8bd633f`, zero GPU results seen):**
  Linux CI (`test (4)`) exposed an Armijo ULP-floor rejection in
  `dmlt_orth.fit_shrunk_stack` when the true objective decrease (`~5e-20`) fell
  below float64 ULP precision (`~1.1e-16`), causing premature `L-BFGS-B`
  termination (`ftol=1e-15`) and a `4.19e-11` `select_scores` drift under
  `layer_chunk=1` vs `layer_chunk=L`. Fixed by accepting geometric gradient-norm
  decay (`< 0.9 * cur_gnorm`) within `16 * eps * max(1, |cur_loss|)` and setting
  fallback `ftol=0.0`, with a 32-seed regression test and independent code
  review approval.

### 2026-12-14 - Pre-Stage-A disk, telemetry, and sharded augmented-suite hardening

- **Results seen at time of entry:** zero GPU or empirical reader results. Only
  CPU unit/integration tests and zero-GPU float32 activation disk-sizing
  measurements (at `main` @ `12369e2e`) have been run.
- **Why:** Zero-GPU float32 disk sizing across all 8 Stage A-D checkpoints
  showed that Phase 2 augmented training memmaps on `sentiment` reach
  `210.29 / 226.42 GB` on `qwen3-0.6b-base` / `qwen3-0.6b` (and up to
  `675.92 / 727.79 GB` on `qwen3-4b`), exceeding Colab's ~185 GB free scratch
  SSD while preserving exact float32 activations without downcasting. The
  deferred pre-Stage-A engineering items listed above were implemented before
  the L4 pilot so pilot and Stage A-D run the same audited runner.
- **Commits on `feat/i3-pre-stage-a-hardening` (base `main` @ `12369e2e`):**
  - `1f13a1d3`: free-disk preflight (`DISK_RESERVE_BYTES`,
    `_available_cache_bytes`, `_check_disk_space`), explicit `regime2`-last
    regime-order check, and `RunDir.update_meta` + `fit_device` metadata
    logging.
  - `34e112f0`: `DMLTOrthLayerAccumulator` for exact layer-sharded `DMLT-Orth`
    fits (`_fit_part_a_layers`, `_finalize_part_a_stack`,
    `_assemble_dmlt_orth_fit`).
  - `69daece1`: single-pass multi-lambda batching and streaming
    `train_chunk_loader` in `fit_ema_max`, precomputed `standardizer` /
    `fold_standardizers` on anchor-token comparators, `layer_offset` +
    `merge_single_layer_fits` on single-layer poolers, and `train_layer_ids` on
    `fit_far_efc`.
  - `479f7502`: Phase 1 text-major selection cache deduplication
    (`sel_packed_regime2.dat`), adaptive monolithic vs layer-sharded Phase 2
    `AUG_READERS` (`_fit_aug_suite_sharded`, `_make_ema_stream_loader` via
    `loaded.decoder` with per-chunk cached token encodings and a 2 GiB sizing
    cushion above the `ENOSPC` reserve; float32 activations preserved without
    downcasting), and 8-layer 15-reader sharded-vs-monolithic parity tests.
  - `c9d1287a`: fail-fast `MAX_AUG_CACHE_BYTES` and `AUG_READERS` validation at
    `_fit_stage` entry, pre-shard 6-layer EFC `_check_disk_space` check,
    `checks[task]["aug_cache_modes"]` per-draw telemetry, sharded docstring
    clarifications, and validation error-path / `fixed_basis` unit tests.
- **Pre-merge verification (zero GPU results seen):**
  - Full CPU `pytest -q -n 4 --dist loadfile` at `479f7502`: `9,939 passed, 2
    skipped` (`0` failures).
  - Focused CPU `pytest` at `c9d1287a` (`test_experiments_base.py`,
    `test_reading_dmlt_orth.py`, `test_reading_sota_comparators.py`,
    `test_experiments_i3_sota_reader.py`): `158 passed, 1 skipped` (Windows
    umask skip only; `0` failures).
  - Clean under `ruff check .`, `ruff format --check .` (424 files),
    `codespell src tests README.md pyproject.toml`, and `mypy src` (199 files).
  - Fresh-context independent code review at `479f7502` and diff re-check of
    `479f7502..c9d1287a` both approved for merge with zero blocking findings.

### 2026-12-14 - Colab L4 timing pilot (`qwen3-0.6b-base`) and Stage A calibration

- **User approval:** `2026-12-14 user approved L4 pilot` (recorded in
  `results/i3/qwen3-0.6b-base/9b9e51b177da/config.json` and `run_log.json`).
- **Results seen at time of entry:** selection-block-only pilot on
  `qwen3-0.6b-base` `truth_universal` (`N = 64`, draw 0, Regime II clean, 5
  pilot readers). Zero test-block, zero OOD anchor, zero Stage A-D, and zero
  hypothesis-test results have been run or seen.
- **Merged code SHA and runtime verification:**
  - PR #289 merged locally onto `main` @ `7a3abdafaf08da0845c5c394b5e752bbc82471d9`
    (`main` CI run `49287344209` 15/15 green).
  - Pilot artifact: `results/i3/qwen3-0.6b-base/9b9e51b177da/` (`git_sha =
    7a3abdafaf08da0845c5c394b5e752bbc82471d9`, `git_dirty = false`, `device =
    cuda:0 (NVIDIA L4)`, `fit_device = cuda`, `torch = 2.14.1+cu130`,
    `started_at = 2026-12-14T12:50:04+00:00`, `finished_at =
    2026-12-14T12:52:47+00:00`).
  - Binding check: `640 / 640` passed (`0` deviation records).
- **Operational notes observed on Colab L4:**
  - Locked `torch==2.14.1+cu130` runs natively on Colab L4 (driver `580.82.07`,
    CUDA `13.0`, `23,034 MiB` VRAM, `52 GiB` RAM, `12` vCPUs, `uv sync
    --locked` in `24-33s`).
  - Colab Jupyter exports `MPLBACKEND=module://matplotlib_inline.backend_inline`,
    which is absent from the project `.venv`. An initial L4 attempt on
    `ass1a1` exited pre-execution at `1m18s` on `matplotlib` import and was
    stopped cleanly; exporting `MPLBACKEND=Agg` in the Colab runner script
    resolved this with zero repo changes.
  - Colab L4 scratch-disk size varied by zone: `ass1a1` provided `236 GiB`
    (`332 MB/s` `fdatasync` write), whereas `ase1b0` provided `113 GiB`
    (`105 GiB` free after `uv sync` + checkpoint download, `284 MB/s`
    `fdatasync` write, `3.6 GB/s` `iflag=direct` read).
  - Live L4 marginal billing rate: `2.73` compute units/hr (`tomography-i3-pilot`
    cleanly stopped after completion; `~0.55-0.62` CCU spent across both short
    pilot sessions; zero active `tomography-*` sessions verified).
- **Measured pilot throughput, VRAM, and selection-block metrics:**
  - Peak GPU VRAM: `6,800 / 23,034 MiB` (`29.5%` at `batch_size = 8`).
  - Wall times: `extract_truth_universal_s = 43.43s` (`125,457` tokens across
    `2,816` prompts -> `2,889.0 tok/s` effective extraction including `lm_head`
    zero-shot log-odds/entropy and memmap writes), `fit_truth_universal_s =
    99.14s`, `total_s = 163.23s` (`PILOT_WALL_S = 172s`).
  - Post-pilot `_make_ema_stream_loader` benchmark (`qwen3-0.6b-base`, float32,
    `batch_size = 8`, `256` rendered `sentiment` prompts, `14,056` tokens/epoch):
    `5,479.7 tok/s` cold (with tokenization), `6,289.2 tok/s` warm (cached
    tokens, `4` epochs in `8.940s`).
  - Selection-block criterion (`truth_universal`, `N = 64`, Regime II clean,
    draw 0): `dmlt_orth = 0.6086` (`selected_rank = 3`, `stack_lambda = 10.0`),
    `dmlt_no_orth = 0.5737`, `l2_lr = 0.5705`, `layer_mix = 0.5685`,
    `hallutracer = 0.5651`.
- **Stage A calibration and stop gate:**
  - On a `236 GiB` L4 VM (`~228 GiB` free), every Stage A draw (`truth_universal`,
    `utility`, and `sentiment` up to `N = 2048`) fits monolithically with zero
    sharded draws and zero `ema_max_aug` streaming overhead: extraction subtotal
    is `1.83h` (`5.00 CCU`) for `qwen3-0.6b-base` and `1.99h` (`5.42 CCU`) for
    `qwen3-0.6b`.
  - On a `113 GiB` L4 VM (`~105 GiB` free), `sentiment N = 2048` (x3 draws) and
    `utility N = 2048` (x3 draws) trigger sharded mode, adding `18.67h`
    (`qwen3-0.6b-base`) / `20.21h` (`qwen3-0.6b`) of 50-epoch `ema_max_aug`
    streaming at `batch_size = 8` (extraction + EMA streaming subtotal `22.62h`
    / `61.74 CCU` and `24.49h` / `66.86 CCU`), risking Colab session timeouts.
  - Stopped cleanly before Stage A pending explicit user approval and decision
    on `236 GiB` VM disk gating, `batch_size`, and Stage A GPU plan.

### 2026-12-14 - First Stage A attempt stopped; per-draw statistic sharing

- **Attempt:** with user approval, the `qwen3-0.6b` fit started at `98027e17`
  on a Colab L4 at 13:58 UTC (`235.6 GiB` free on `/tmp`, `batch_size = 8`,
  `fit_device = cuda`). The `qwen3-0.6b-base` fit never got a runtime: Colab
  refused 30 allocation attempts (L4 `503 Service Unavailable`, then
  `Allocation refused (precondition failed)`).
- **Stopped at 21:58 UTC at user request.** After 7.8 h the run was on
  `sentiment`, `regime1`, `N = 2048`, draw 0; the 15 smaller `regime1` draws
  took 7.1 h. The projection was 50-80 h per checkpoint, past the 24 h Colab
  session limit, and the fit has no resume and writes outputs only at the
  end, so this attempt produced no results. About 22 CCU were spent.
- **Profile (py-spy, 60 s at `N = 2048`):** `fit_layer_standardizer` took
  about 44% of samples and `_fit_l2_logistic_chunk` about 20%; mean GPU
  utilization was about 27%.
- **Change (performance only, no deviation from the analysis plan):** within
  one draw and one arm, the full-set standardizer, the 5 fold standardizers,
  and the last-token and mean-token arrays are computed once and shared by
  every comparator, including every `fit_dmlt_orth` call. The draw-0
  shuffled control reuses the shared standardizers and rebuilds its own
  token arrays. Before, a clean-arm draw refit about 20 identical
  full-set and about 30 identical fold standardizers. Nothing is shared across
  arms, regimes, draws, or folds.
- **Equivalence evidence:** exact-equality parity tests for `fit_dmlt_orth`
  with precomputed statistics (full, no-orth, and fixed-basis variants, one and
  two renderings), a `stage=fit` test that counts one fit of each
  standardizer per arm per draw and refits the draw-0 shuffled control
  without shared statistics for exact equality, and a differential
  `stage=fit` run against `98027e17` (all three tasks, both regimes,
  monolithic aug arm, draw-0 shuffled control, two draws at one size, 17
  output files, 573 score arrays). Every score array and every fit, steering,
  and selection record was byte-identical; only `started_at`, `finished_at`,
  wall-clock timings, and the free-memory `budget_bytes` differ.
- **Next:** a short Colab timing run to re-estimate Stage A wall time, then
  per-task checkpoint and resume if one checkpoint still exceeds 24 h. Stage A
  relaunches only after explicit user approval.

### 2026-12-15 - Timing run after statistic sharing; per-epoch chunk reuse

- **Timing run:** with user approval, the `qwen3-0.6b` fit ran at `01ba9ba8`
  on a Colab L4 (driver 580.82.07, CUDA 13.0, `batch_size = 8`,
  `fit_device = cuda`) from 13:23 UTC until its 4 h cap. Times per block of
  `sentiment`, `regime1`, against the stopped attempt at `98027e17`: `N = 64`
  30.2 min (about 33 min before), `N = 256` 2 h 17 min (about 2 h 20 min
  before), `N = 512` draw 0 48 min (about 51 min before). Statistic sharing
  saved only a few percent at these sizes, so the projection stays far above
  the 24 h session limit. A stopped fit writes no outputs.
- **Profile (py-spy, 2 x 60 s at `N = 256`):** about 94% of samples were in
  `_pad_single_layer_chunk` and `_pad_selected_layers_chunk`: copying each
  sequence out of the activation memmap and uploading the padded chunk to the
  GPU. When the training items span more than one chunk,
  `_train_torch_probe_chunked` and the `fit_ema_max` loop rebuilt every chunk
  in every epoch. Training steps took about 5%, and GPU utilization was about
  25%.
- **Change (performance only, no deviation from the analysis plan):** for
  each probe layer, each padded training chunk is built once and reused
  across every epoch of every lambda fitted on that layer (EMA-Max fits all
  lambdas in one pass), while the kept chunks fit a fixed 6 GiB budget
  (`PROBE_CHUNK_CACHE_BYTES`); chunks past the budget are rebuilt on every
  use as before. The padding helpers fill the padded array with one vectorized
  copy instead of a per-sequence loop. No computation, reduction order, or
  optimizer step changes.
- **Equivalence evidence:** exact-equality tests of the padding helpers
  against the per-sequence loop, of cached against per-epoch-reload training
  for the five chunked torch probes and for EMA-Max (in-memory and streaming
  loaders), and of the loader call counts; and a differential `stage=fit` run
  against `01ba9ba8` with the chunked path forced (chunk size 3, 156
  multi-chunk training calls): 17 output files and 576 score arrays,
  byte-identical apart from `started_at` and `finished_at`. The per-layer
  sharing across lambdas was checked the same way (chunk size 3, three
  lambdas, three epochs, 351 multi-chunk training calls) against both
  `01ba9ba8` and the per-call cache: 17 files and 576 arrays byte-identical,
  training chunk loads 17433, then 5811, then 1937.
- **Next:** a second Colab timing run of the same block to measure the effect,
  then per-task checkpoint and resume if one checkpoint still exceeds 24 h.
  Stage A relaunches only after explicit user approval.

### 2026-12-15 - Timing run after per-layer chunk reuse

- **Timing run:** with user approval, the `qwen3-0.6b` fit ran at `b0597b88`
  (PR #291) on a Colab L4 (`batch_size = 8`, `fit_device = cuda`) from 19:43
  UTC until the watcher stopped it at `sentiment`, `regime1`, `N = 2048`,
  draw 0 (22:09 UTC). The first two allocation attempts got L4
  `503 Service Unavailable`. Times per block against the run at `01ba9ba8`:
  `N = 64` 26.7 min (30.2 min), `N = 256` 47 min (2 h 17 min), `N = 512`
  66 min, 13.2 min per draw (48 min for draw 0). The 15 smaller `regime1`
  draws took 2.4 h from the fit start, against 7.1 h at `98027e17`. About
  7 CCU were spent.
- **Reading:** the gain grows with `N`: 1.1x at `N = 64`, 2.9x at `N = 256`
  and 3.6x per draw at `N = 512`. Dividing the earlier 50-80 h projection by
  2.9 to 3.6 gives roughly 14-28 h per checkpoint, which still straddles the
  24 h session limit. The `N = 2048` draw time was not measured. A stopped
  fit writes no outputs, so a checkpoint must either fit one session or gain
  per-task checkpoint and resume first.
- **Next:** Stage A relaunches only after explicit user approval.

### 2026-12-16 - Per-task checkpoint and resume for the fit stage

- **Change:** `pilot` and `fit` now write `resume/task_<task>.json` in the
  run directory after each task's files (for `truth_universal`, after the
  LODO pass). The marker holds the commit, the run config, the compute device
  name, the task's `checks.json` entry (with `aug_cache_modes`), its timings,
  its slice of `ood_anchors.json` and the sha256 of `scores_<task>.npz`,
  `fits_<task>.json` and `steering_<task>.json`. Rerunning the same command
  reuses the run directory, skips every task whose marker matches the commit,
  config and device and whose files keep their sha256, and restores that
  task's entries in task order, so the end files are built as in an
  uninterrupted run. A marker from another commit, config or device stops the
  fit with an error; a marker with a missing or changed file is ignored and
  the task runs again. The clean-tree guard now also accepts a run whose only
  differing tracked files are inside its own run directory; any other
  modified tracked file is still refused.
- **Scope:** robustness only. No config field, computation, reduction order,
  optimizer step, random draw, dtype or PyTorch build changed, and no
  analysis step changed. Resume granularity is the task, because the
  predictors are scored at task end and finer resume would redo the test
  forwards.
- **Check:** on the tiny Qwen3 CPU harness, an uninterrupted fit and a fit
  interrupted twice (during the `truth_universal` LODO pass and during
  `utility` extraction) and then resumed both matched `b3ce3dbd`: 17 files,
  573 arrays (key, dtype, shape, bytes) and all JSON payloads apart from
  `started_at`, `finished_at`, `timings` and `budget_bytes`.
- **Next:** Stage A relaunches only after explicit user approval, on one L4
  runtime per checkpoint with at least 200 GiB free disk, so every session
  keeps the monolithic augmentation cache mode recorded in `checks.json`.

### 2026-12-17 - Phase 2 augmentation-arm profiling and bit-exact speedups

- **Profile (Colab L4, `eb43f11e`, `sentiment`, `regime2`, `N = 256` draw 0,
  4,096 items, 26.45 GB):** the isolated draw took 3,560 s (99 s extraction,
  47 s shared standardizers, 3,414 s readers: `dmlt_orth_aug` 961 s with
  393,697 major page faults from repeated rank and fold passes over the memmap,
  `ema_max_aug` 796 s with 749 s chunk reload, `attention_probe_aug` 474 s,
  `goodfire_cov_span_aug` 247 s, `far_efc_aug` 236 s with 133 s reload,
  `rolling_mean_attention_aug` 220 s, `multimax_aug` 164 s,
  `goodfire_rolling_max_aug` 96 s with 75 s repeated `mean_tokens`, `care`
  87 s, `logistic_stack_aug` 69 s, `l2_lr_aug`/`layer_mix_aug`/`hallutracer_aug`
  17 s each, `tfidf_aug` 12 s).
- **Change (performance only, no deviation from the analysis plan):**
  1. `dmlt_orth`: compute full and per-fold clean standardizers in one
     layer-outer pass (`fit_clean_and_fold_standardizers`), hoist multi-rank
     and per-fold Part A passes into one layer-outer sweep over `select_seqs`
     and one over `train_seqs` (`_fit_part_a_layers_multi`), and raise the CUDA
     logistic-solve layer chunk budget to 1 GiB (`CUDA_LOGISTIC_CHUNK_BYTES`).
  2. `sota_comparators`: raise `PROBE_CHUNK_CACHE_BYTES` from 6 GiB to 12 GiB,
     cache per-layer selection chunks across lambdas using remaining budget
     (`_make_sel_chunk_loader`), cache float64 chunks once per layer in
     `fit_attention_probe`, upload unpadded tokens via a reusable pinned host
     buffer and scatter on GPU (`_PinnedStagingBuffer`), and accept precomputed
     `train_mean`, `train_last`, and `anchor_lr` (`precompute_anchor_lr`).
  3. `i3_sota_reader`: wire single-pass clean+fold standardizers, shared
     `train_last`/`train_mean` lifetimes, and cached `precompute_anchor_lr`
     into `_ArmFitCache`, `_fit_comparator_suite`, and `_fit_aug_suite_sharded`,
     and add a tiered host+disk replay cache (up to `EMA_HOST_CACHE_BYTES =
     20 GiB` in host RAM, then an ephemeral file in `tmp_dir` bounded by free
     disk minus `2 * DISK_RESERVE_BYTES`, cleaned up on exit) to
     `_make_ema_stream_loader`. No config field, dtype, optimizer step, or
     locked PyTorch build changed. On CPU, every reduction order is preserved
     and outputs are bit-identical (`0.0` diff); on CUDA, the 1 GiB logistic
     chunk budget increases `torch.bmm` layer-batch size (up to all 28 layers),
     so CUDA parity against `eb43f11e` is gated on the L4 differential run
     below before relaunching Stage A, and CUDA outputs from before and after
     this branch will not be mixed within a task.
- **Equivalence evidence:** 106 passed tests across
  `tests/test_reading_dmlt_orth.py`, `tests/test_reading_sota_comparators.py`,
  and `tests/test_experiments_i3_sota_reader.py` (exact-equality parity tests
  and call-count checks), plus CPU differential `stage=fit` runs against
  `eb43f11e` across all three tasks and both regimes in both monolithic and
  forced-sharded augmentation modes (multi-chunk training forced with chunk
  size 3): 17 output files and 573 score arrays in each mode, zero differences
  (`max_abs_diff = 0.0`) apart from `started_at`, `finished_at`, `timings`, and
  `budget_bytes`.
- **Next:** a short Colab L4 timing and CUDA bit-exact differential run
  (gated on explicit user approval) at `N = 64` and `N = 256` draw 0 plus a
  tiered EMA stream cache check; follow with intra-task resume checkpointing in
  a separate PR if `sentiment` or `utility` still exceeds the 23 h 45 min
  single-session cap.

### 2026-12-17 - Colab L4 CUDA parity, tiered EMA probe, and timing verification (`4470c4a4`)

- **User approval and runtime:** with explicit user approval (`2026-12-17 16:15
  UTC`), ran an isolated verification harness (`tomography-i3-verify`,
  `gpu-l4-s-ass1a0-29qqyftn8zxn4`, NVIDIA L4 `23,034 MiB`, driver `580.82.07`,
  CUDA `13.0`, `52 GiB` RAM, `235.6 GiB` free on `/tmp`, locked
  `torch==2.14.1+cu130`) at `main` @ `4470c4a4` against a detached worktree at
  `eb43f11e`. Allocation succeeded on try 4 of 6 after three transient L4 `503
  Service Unavailable` responses; the runtime ran `16:38:34Z` to `19:09:54Z`
  (`2.52 h` total wall including one harness hot-restart for `LayerSpan`
  `slice` JSON serialization; `job.log` exited `0` at `19:04:58Z`), and was
  stopped and verified absent from `colab sessions` (`~6.89 CCU` for this L4
  runtime at `2.73 CCU/hr`; account balance `1338.93 -> 1314.31 CCU` at
  teardown with an unrelated concurrent A100 session at `9.59/hr` untouched).
- **Results seen at time of entry:** zero Stage A-D test-block, OOD anchor, or
  hypothesis-test results. Only selection-block verification outputs on
  `qwen3-0.6b` `sentiment` `regime2` draw 0 (`N = 64`, `N = 256`).
- **Check 1 (CUDA bit-exact differential gate, `4470c4a4` vs `eb43f11e`,
  `N = 64` draw 0 on identical extracted float32 activations):**
  - Across `45` shared arrays (all `15` `AUG_READERS`, `13` clean linear/DMLT
    readers, and all steering directions) and all parameter records: `44 / 45`
    arrays were `0.0` bit-identical (`np.array_equal`), `param_diffs = 0`, and
    `max_dir_abs_diff = 0.0` (including `dir.dmlt_orth_aug`).
  - Only `score.dmlt_orth_aug` (`[400, 6]`) differed, with `max_abs_diff =
    2.711e-6`.
  - Diagnostic isolation on the same activations confirmed the sole cause:
    overriding `CUDA_LOGISTIC_CHUNK_BYTES = 128 MiB` (matching `eb43f11e`'s
    `eff_full_chunk = 16` / `eff_fold_chunk = 20`) yielded `0 / 31` diffs
    (`max_abs_diff = 0.0`, `param_diffs = 0`) against `eb43f11e`, whereas
    `256 MiB` (`layer_chunk = 28`) was `0.0` bit-identical (`0 / 31` diffs) to
    `1 GiB` (`4470c4a4`). The `2.711e-6` shift is exclusively cuBLAS float32
    `torch.bmm` batch-size associativity; all other PR #293 changes are `0.0`
    bit-identical on CUDA. `CUDA_LOGISTIC_CHUNK_BYTES = 1 GiB` is kept (zero
    completed Stage A tasks exist on `eb43f11e`, commits are never mixed within
    a task, and rank/lambda/direction selections are unchanged).
- **Check 3 (Tiered host+disk `_make_ema_stream_loader` CUDA probe, `N = 64`
  draw 0, `1,024` items, `32` chunks):**
  - Forced 3-tier split (`4` host chunks, `4` disk chunks in an `844.7 MB`
    ephemeral file, `24` overflow chunks): `32 / 32` chunks across cold and
    warm epochs matched the uncached loader with `torch.equal = True`
    (`max_abs_diff = 0.0`); the ephemeral file existed while open and was
    deleted on exit (`leftover_tmp_files = []`).
  - End-to-end 3-epoch `fit_ema_max` with `PROBE_CHUNK_CACHE_BYTES = 0` forced:
    `select_scores` `np.array_equal = True` (`max_abs_diff = 0.0`),
    `params_equal = True`, `disk_cleaned = True`.
  - Full-draw (`6.60 GB` unpadded) 3-epoch throughput: full-host warm epoch
    `0.955 s` vs `13.44 s` cold (`14.1x`); full-disk warm epoch `2.251 s` vs
    `17.70 s` cold (`7.9x`).
- **Check 2 (Isolated L4 timing, peak VRAM, and page faults at `4470c4a4` vs
  `eb43f11e`, `sentiment` `regime2` draw 0):**
  - Peak VRAM (`gpu_mem.csv`, `646` samples at `10 s`): `19,254 / 23,034 MiB`
    (`83.6%`, `3,780 MiB` headroom) during `N = 256` `ema_max_aug`
    (`peak_vram_alloc = 15,636 MiB`, `peak_vram_reserved = 18,996 MiB`,
    `cache_used_max = 12.80 GB`); `far_efc_aug` peaked at `14,516 MiB` alloc
    (`0` over-budget misses) and float64 `attention_probe_aug` at `6,772 MiB`
    alloc (`0` over-budget misses), confirming `PROBE_CHUNK_CACHE_BYTES =
    12 GiB` fits cleanly on L4.
  - `N = 64` (`6.60 GB`): draw total `627.4 s` vs `984.2 s` at `eb43f11e`
    (`1.57x`; suite `590.9 s` vs `948.5 s`, `1.60x`, `suite_majflt = 3`):
    `dmlt_orth_aug` `178.9 s` (`281.4 s`), `shared_anchor_lr` `4.8 s`
    (`l2_lr`/`layer_mix`/`hallutracer` `0.0 s` each vs `4.9 s` x 3),
    `logistic_stack_aug` `12.3 s` (`17.4 s`), `attention_probe_aug` `68.8 s`
    (`143.5 s`, `2.09x`), `multimax_aug` `37.0 s` (`68.5 s`),
    `rolling_mean_attention_aug` `54.8 s` (`86.7 s`), `ema_max_aug` `23.1 s`
    (`83.9 s`, `3.63x`), `goodfire_rolling_max_aug` `13.1 s` (`32.3 s`,
    `2.46x`), `goodfire_cov_span_aug` `61.5 s` (`93.7 s`), `far_efc_aug`
    `25.6 s` (`36.6 s`), `care` `84.4 s` (`83.2 s`), `tfidf_aug` `5.7 s`
    (`6.1 s`).
  - `N = 256` (`26.45 GB`): draw total `2,716.7 s` (`45.3 min`) vs `3,559.8 s`
    (`59.3 min`) at `eb43f11e` (`1.31x`; suite `2,571.4 s` vs `3,414.0 s`,
    `1.33x`, `suite_majflt = 1,099,139` under 52 GiB host page-cache pressure
    across `26.45 GB` train + `15.17 GB` selection memmaps): `dmlt_orth_aug`
    `807.0 s` (`961.0 s`, `238,721` vs `393,697` majflt), `shared_anchor_lr`
    `90.7 s` (`62,871` majflt), `diff_mean_aug` `16.1 s` (`1.2 s`, `9,865`
    majflt), `logistic_stack_aug` `38.4 s` (`68.7 s`, `1.79x`),
    `attention_probe_aug` `364.0 s` (`473.8 s`, `256,593` majflt),
    `multimax_aug` `180.6 s` (`164.3 s`, `215,220` majflt),
    `rolling_mean_attention_aug` `252.7 s` (`220.5 s`, `269,748` majflt),
    `ema_max_aug` `328.5 s` (`795.7 s`, `2.42x`), `goodfire_rolling_max_aug`
    `17.6 s` (`95.7 s`, `5.45x`), `goodfire_cov_span_aug` `202.9 s` (`247.0 s`,
    `982` majflt), `far_efc_aug` `90.9 s` (`235.5 s`, `2.59x`, `0` over-budget
    misses), `care` `86.0 s` (`87.4 s`), `tfidf_aug` `12.2 s` (`12.4 s`).
- **Stage A L4 wall-time projection and Option A verdict:** projecting from the
  measured `N = 64` (`627.4 s`) and `N = 256` (`2,716.7 s`) augmented draws
  plus clean-arm timings, per-checkpoint L4 wall time is `~13.8 h` for
  `truth_universal` (fits one session), `~25.9 h` for `utility` (`~18.9 h` aug
  + `~7.0 h` clean), and `~37.3 h` for `sentiment` (`~30.3 h` aug + `~7.0 h`
  clean; `~6.0 h` per `N = 2048` aug draw). Because both `sentiment` and
  `utility` still exceed the `23 h 45 min` single-session cap, Option A
  (intra-task per-draw resume checkpointing, plus the non-blocking
  `self._disk_file.flush()` polish in `_EmaStreamLoader._store_chunk`, in a
  separate follow-up PR with zero preregistration deviation) is required before
  requesting explicit user approval for Stage A relaunch.

### 2026-12-17 - Intra-task unit/draw resume checkpointing (Option A) and EMA disk flush hardening

- **Status:** operational robustness improvement only; **zero** deviation from
  preregistered models, prompts, splits, draws, hyperparameters, dtypes,
  selectors, metrics, or `i3` config schema (no new `Config` field).
- **Results seen at time of entry:** zero Stage A-D test-block, OOD anchor, or
  hypothesis-test results.
- **Change summary (`src/tomography/experiments/i3_sota_reader.py`):**
  - Added intra-task unit checkpointing under `resume/units/<task>/` during
    `stage="fit"`: each clean `(regime, size)` unit (`clean_<regime>_n<size>`),
    each augmented `(size, draw_idx)` unit (`aug_regime2_n<size>_d<draw_idx>`),
    and the logit controls unit (`controls`, piggybacked on the first scored
    unit with `0` extra controls forwards on uninterrupted runs, plus a minimal
    `predictors=()` fallback if only `controls` is missing or corrupted) is
    scored on test endpoints, suppression, steering (`regime2` `max_size`
    clean), and `truth_universal` OOD anchors immediately after fitting,
    persisted atomically via `np.savez(..., allow_pickle=False)` and atomic
    JSON with sha256 file digests (zero pickle, zero changes to `dmlt_orth.py`
    or `sota_comparators.py`), and freed immediately. Scoring each unit right
    after fit repeats test/suppression forwards once per unit (`8` clean + `18`
    aug = `26` passes per task, and `4` OOD passes on `truth_universal`); this
    test-forward cost will be measured on L4 and included in the Stage A
    relaunch wall-time and CCU proposal before requesting user approval.
  - Added fail-fast pre-load identity verification (`_load_unit_markers`
    alongside `_load_task_markers` before `load_reader_model`) refusing any
    unit marker from another `git_sha`, `config`, or `device`, plus smart
    extraction skipping on resume (`tr_clean`, `regime1` packing, `sel`/`pool`)
    and automatic cleanup of `resume/units/<task>/` (and empty `resume/units/`)
    once `resume/task_<task>.json` is committed (and when restoring an intact
    task marker).
  - Opened `_EmaStreamLoader._store_chunk`'s ephemeral disk spill file
    unbuffered (`buffering=0`) and added `self._disk_file.flush()` inside its
    `try:` block so `ENOSPC` errors trigger immediate truncation without
    leaving an unflushed user-space buffer tail and fall back cleanly to
    overflow replay.
- **Equivalence verification:** CPU differential tests on `sentiment` and
  `truth_universal` (`2` sizes x `2` draws, all clean and augmented readers:
  `14` output files and `748` `.npz` arrays) confirm `100%` byte-identical
  `.npz` arrays, identical `.npz` key ordering, and identical non-volatile JSON
  outputs and key ordering between an uninterrupted baseline (`22fc2891`), an
  uninterrupted Option A run, and multi-interrupted Option A runs across clean
  draws, augmented draws, LODO crash recovery, corrupted/missing unit
  recovery, and missing controls recovery.

### 2026-12-18 - Colab L4 Option A preflight: CUDA repeated-forward determinism and per-unit test-pass timing (`c3d1f916`)

- **User approval and runtime:** with explicit user approval (`2026-12-17
  22:47 UTC`), ran an isolated Colab L4 preflight harness
  (`tomography-i3-preflight`, `gpu-l4-s-ut-ass1a0-36ihijsgdmm07`, NVIDIA L4
  `23,034 MiB`, `235.6 GiB` free on `/tmp`, locked `torch==2.14.1+cu130`,
  `batch_size = 8`) at `main` @ `c3d1f916` (PR #294). The runtime ran
  `01:44:11Z` to `01:58:48Z` (`14.6 min` wall; `job.log` exited `0` at
  `01:57:32Z`; `0.51 CCU` for this run, `0.70 CCU` total including a `5 min`
  condition-key typo abort; account balance `1,253.38 -> 1,252.68 CCU` at
  teardown, verified absent from `colab sessions`).
- **Results seen at time of entry:** zero Stage A-D test-block, OOD anchor, or
  hypothesis-test results. The preflight script read zero test labels, fitted
  timing-only predictors exclusively on synthetic shuffled labels, and
  discarded every score array without computing or saving any score values or
  AUROCs.
- **Check 1 (CUDA repeated-forward determinism, `qwen3-0.6b`, `256` mixed
  `sentiment` prompts across `clean`, `P-D/pre/against`, `everest_long`, and
  `S-SUP/against`):**
  - Back-to-back repeat (`pass2` vs `pass1`) and post-workload repeat (`pass3`
    vs `pass1`, after intervening CUDA `torch.bmm`, float64 `torch.linalg.eigh`,
    `10` `AdamW` steps, and `torch.cuda.empty_cache()`): `6 / 6` arrays
    (`full_data`, `offsets`, `stim_ranges`, `zero_shot_log_odds`,
    `next_token_entropy`, `regime1_data`) were `100%` bit-identical
    (`np.array_equal = True`, `max_abs_diff = 0.0`).
- **Check 2 (Full `sentiment` 18-condition test+suppression pass, `18,432`
  prompts):**
  - `extract_prompts` total: `365.4 s` (`6.09 min`, `50.45` prompts/s;
    `15.17 s` on `P3` to `33.78 s` on `everest_long`).
  - Detached-CPU predictor scoring across `14` random-label reader
    architectures: `139.6 s` (`2.33 min`; runs the same total number of times
    as baseline; only `extract_prompts` repeats under Option A).
  - Peak VRAM: `11,032 / 23,034 MiB` (`47.9%` in `gpu_mem.csv`, `3,771 MiB`
    PyTorch allocated); peak RSS `17.2 GiB`.
- **Check 3 (Sampled `256`-prompt timings and Stage A projection):**
  - Projected single-pass `extract_prompts` time: `140.1 s` for `utility`
    (`15` conditions x `512` = `7,680` prompts), `136.5 s` for
    `truth_universal` (`18` conditions x `512` = `9,216` prompts), and
    `108.8 s` for `truth_universal` OOD anchors (`3,000` compound clean +
    `3,000` compound against + `512` TruthfulQA).
  - Total Option A repeated-forward overhead (`25` extra test+suppression
    passes per task + `3` extra OOD passes on `truth_universal`): `+2.54 h`
    (`sentiment`) + `+0.97 h` (`utility`) + `+1.04 h` (`truth_universal`) =
    **`+4.55 h` per checkpoint** (`+12.42 CCU` at `2.73 CCU/hr`, `5.9%` of the
    `77.0 h` fit projection), or **`+9.10 h` (`+24.83 CCU`)** across Stage A.
  - Updated Stage A projection at `c3d1f916`: `~81.6 h` (`~222.6 CCU`) per
    checkpoint (`sentiment ~39.8 h`, `truth_universal ~14.8 h`, `utility
    ~26.9 h`); **`~163.1 h` (`~445.3 CCU`)** across `qwen3-0.6b` +
    `qwen3-0.6b-base` (`~245 h` / `~668 CCU` with `50%` margin), strictly
    within the approved Stage A budget (`1,252.68 CCU` available). Stage A
    proceeds sequentially (`qwen3-0.6b` first, then `qwen3-0.6b-base`) using
    the Option A multi-session unit-carryover harness (`colab-tomography-i3-stagea-v2`).

### 2026-12-21 - N = 2048 augmented-draw I/O: host RAM chunk tier, optional EMA decoder replay, and per-machine budgets

- **Results seen at time of entry:** zero Stage A-D test-block, OOD anchor, or
  hypothesis-test results. The diagnosis read only telemetry and unit metadata
  of the running `qwen3-0.6b` Stage A fit (`gpu_mem.csv`, `job.log`,
  `harness.log`, and the `aug_cache_mode` record of the carried
  `aug_regime2_n2048_d0` unit), never scores. No GPU was used.
- **Why:** the `qwen3-0.6b` `sentiment` `regime2` `N = 2048` draw 0 took
  `22.3 h` on the L4 (projection at `4470c4a4`: `~6.0 h`). Its monolithic
  training memmap is `211.25 GB` on a `52 GiB` VM, so `ema_max_aug` (`50`
  epochs over all `28` layers, `~9.5 h` at `~5%` GPU) and `far_efc_aug` (`6`
  layers x `3` penalties x `50` epochs, `~5.5 h` at `~6%` GPU) re-read it from
  disk on every sweep at `~290 MB/s`; a cyclic scan larger than the page cache
  gets almost no cache hits. At `N <= 256` the memmap fit in the page cache,
  which is why the earlier projection missed this.
- **Commits on `feat/i3-n2048-opt-parallel` (base `main` @ `89de50ba`):**
  - `124382f0`: `_EpochChunkCache` gains a host RAM tier. A chunk that misses
    the device budget keeps its standardized valid rows `x[mask]`, mask, and
    lengths in host RAM and is rebuilt as `zeros` plus one masked copy, stored
    only after every padding entry is checked to be `+0.0`, so a rebuild is
    bit-identical to a fresh load. Budget: `0.4` of the RAM limit (the lower of
    physical RAM and the container's cgroup memory limit), capped at
    `32 GiB`; the operational environment variable
    `TOMOGRAPHY_PROBE_HOST_CACHE_BYTES` overrides it (`0` disables the tier).
    The tier is off for streamed EMA training, which has its own.
  - `68199e61`: `TOMOGRAPHY_I3_EMA_SOURCE=replay` (default `memmap`) trains a
    monolithic draw's `ema_max_aug` from `_EmaStreamLoader`, the decoder-replay
    path every sharded draw already uses, on the same right-padded
    `batch_size` prompt batches as extraction (required: `EMA_CHUNK` is a
    multiple of `batch_size`). Each draw's `aug_cache_mode` record now names
    its `ema_source` (`replay` for sharded draws).
  - `38ac2bb3`: `TOMOGRAPHY_PROBE_DEVICE_CACHE_BYTES` overrides the `12 GiB`
    device tier (the selection cache takes what the train cache's own budget
    leaves), and `TOMOGRAPHY_I3_MAX_AUG_CACHE_BYTES` overrides
    `MAX_AUG_CACHE_BYTES`, so a shared disk can cap the training memmap and
    larger draws run layer-sharded, as the adaptive design already does on a
    small disk. The fit stage validates every override before loading a
    model.
  - No analysis-plan, model, prompt, split, draw, hyperparameter, dtype,
    selector, or metric change; no new `Config` field; `_check_marker_identity`
    and `_check_analysis_inputs` unchanged. The environment variables are
    operational and absent from the run config: cache budgets never change an
    output bit; the EMA source and the disk cap can change float32 rounding on
    a GPU only where decoder replay differs from extraction, so one checkpoint
    (and both checkpoints of a paired stage) must keep one setting, which the
    per-draw `aug_cache_mode` records make auditable.
- **Equivalence evidence (CPU, `dev` box):** exact-equality tests for the host
  tier (byte-level rebuilds in float32 and float64 including a `-0.0` payload
  entry; chunks whose padding is not `+0.0` are never stored; partial budgets
  after the device tier; all six chunked torch readers and EMA-Max with the
  tier on vs off; an end-to-end `stage=fit` run with the tier on vs off,
  every output byte-identical); an end-to-end `stage=fit` run with
  `ema_source = replay` vs `memmap` over several chunks per epoch, every
  output byte-identical apart from the `ema_source` record, and the replay
  loader closed before any later reader starts; budget, cgroup, and
  environment parsing tests; fail-fast tests for malformed overrides.
  `125 passed` in `tests/test_reading_sota_comparators.py` and
  `tests/test_experiments_i3_sota_reader.py` at the merged head; `ruff check`,
  `ruff format --check`, and `mypy src` clean.
- **Code review:** a cross-family review (Gemini 4 Neon, which re-ran the
  tests on `dev` and probed edge cases there) and a separate code review of
  `124382f0..38ac2bb3` found nothing that changes an output bit under any
  budget or disk cap, and confirmed that replay equals memmap on CPU. Fixed
  after review, each output-neutral and test-first:
  - `81c8ca9f`: the replay loader is opened only around `ema_max_aug`, so
    its host cache (up to `EMA_HOST_CACHE_BYTES`) no longer sits beside the
    host tiers of the readers fitted after it (`goodfire_*`, `far_efc_aug`,
    `care`), as in the sharded path.
  - `d0b0e5b7`: the RAM limit also reads the memory limit of the process's
    own cgroup and its ancestors (a host without a cgroup namespace), and
    the host tier never re-scans a chunk it refused.
  - `8366d13b`: the tests clear the operational environment variables, which
    would otherwise beat the constants the tests patch.
  - `ad901eee`: a host-tier store checks and gathers a host copy of the
    chunk, so it needs no extra device memory, and on a CPU run the device
    tier (also in host RAM) counts against the host budget.
  - A cleanup pass then sized each store from its mask before any copy off
    the device. A cross-family re-check of the first three fixes found no
    bug and re-ran the tests on `dev`.
  - Kept as is: on CPU a host-tier rebuild returns the stored mask and
    lengths, as the device tier already returns its stored tensors (callers
    never mutate them).
- **Open before any use on a GPU:** replay vs memmap equality on CUDA (L4,
  and `sm_75` on the Columbia RTX 8000) and L4 peak RSS with the host tier
  (`17.2 GiB` was the `c3d1f916` test-pass peak) need short preflights, each
  with explicit user approval. Until then `ema_source` stays `memmap`.
- **Projected effect (L4, not measured):** per `sentiment` `N = 2048` draw
  `~16.5-17.5 h` with the host tier and `~12.8-14 h` with replay as well (vs
  `22.3 h`). For `qwen3-1.7b` and `qwen3-4b`, `ema_max_aug` at `N = 2048`
  reads `~450 GB` or `~728 GB` per epoch, `~22 h` or `~35 h` per draw at
  `290 MB/s`; decoder replay is slower than the memmap at those model sizes,
  so disk read throughput decides Stage B-D wall time.

### 2026-12-21 - Stage A restarted on Columbia (Quadro RTX 8000); partial Colab L4 run abandoned

- **User approval:** on 2026-12-21 the user approved restarting both Stage A
  checkpoints (`qwen3-0.6b-base` and `qwen3-0.6b`) from zero on the
  Columbia server, one per GPU, after seeing the timings below, the estimate
  of `165-240` GPU-hours (`~360` with margin, `0` compute units), and the loss
  of the partial L4 run.
- **Results seen at time of entry:** zero Stage A-D test-block, OOD anchor, or
  hypothesis-test results. The abandoned run wrote unit checkpoints that
  contain test-block scores; only their file names, times, sizes, and
  `aug_cache_mode` records were read. The calibration below used `sentiment`
  training and selection prompts, read no test label, and reported no AUROC.
- **Deviations from sections 9 and 10:**
  - Platform: Stage A runs on a Quadro RTX 8000 (`48 GB`, driver
    `580.159.03`, CUDA 13.0, locked `torch==2.14.1+cu130`) instead of a Colab
    L4. The fit uses float32 and float64 only, so the missing native bf16 of
    this GPU generation plays no part. Both checkpoints of the pair use the
    same GPU model, commit, and cache settings.
  - Commit: the L4 run of `qwen3-0.6b` at `89de50ba` is discarded and rerun
    whole from the same seed, but at the commit adding this entry, not at
    `89de50ba`. Its code equals `dfc25960` (PR #295), whose changes were
    output-identical in CPU tests (previous entry).
- **Why:** the L4 run finished `25` of the `27` `sentiment` units in three
  full sessions and had reached neither `truth_universal` nor `utility`. Its first
  `N = 2048` augmented draw took `22.3 h` against a projected `~6.0 h`
  (previous entry). Finishing both checkpoints on L4 needed `~300 h` and
  `~820-845` more compute units, past the approved Stage A budget (`~445`
  expected, `~668` with margin). Resuming the partial run elsewhere is not
  possible: `_check_marker_identity` binds every unit to one commit and device.
- **Abandoned run:** the user-approved stop ended session `post-s5` at
  `20:47 UTC` during `aug_regime2_n2048_d1`. The runtime was verified released
  at `20:50 UTC`; the run used `246.42 CCU` (balance `1,252.36 -> 1,005.94`).
  Its unit files are kept unread and are not used in any analysis.
- **Columbia calibration (`dfc25960`, one RTX 8000, `~1.4` GPU-hours,
  `qwen3-0.6b` unless noted, `sentiment`, `batch_size = 8`, `30 GiB` device
  tier, `32 GiB` host tier):**
  - Repeated forwards, back to back and after an intervening `bmm`, float64
    `eigh`, and `AdamW` workload: `6 / 6` arrays bit-identical.
  - `ema_max_aug`, `N = 64`, `50` epochs, memmap vs decoder replay: scores and
    parameters bit-identical (`29.5 s` vs `36.4 s`).
  - Augmented draw 0, all `AUG_READERS`: `N = 64` `797.2 s` (L4 at `4470c4a4`:
    `627.4 s`); `N = 256` `2,087.6 s` (L4: `2,716.7 s`), with `17` major page
    faults against `1,099,139` on the L4. Peak at `N = 256`: `36.5 GiB` GPU
    memory reserved, `53.7 GiB` RSS.
  - Disk: `490 MB/s` cold, `4,145 MB/s` from the page cache; `251 GB` RAM and
    `2.2 TB` free disk, both shared.
  - `qwen3-1.7b`, `N = 64` augmented draw 0: `1,106.0 s`, `30.6 GiB` GPU
    memory reserved, `55.9 GiB` RSS (for the Stage B estimate).
- **Settings of both runs:** `TOMOGRAPHY_PROBE_DEVICE_CACHE_BYTES = 30 GiB`,
  `TOMOGRAPHY_PROBE_HOST_CACHE_BYTES = 32 GiB`,
  `TOMOGRAPHY_I3_EMA_SOURCE = memmap`, no disk cap (one `N = 2048` memmap is
  `211 GB` per run), scratch in `/tmp`, removed when the run ends.
- **Projection (not measured at `N = 2048`):** `~80 h` per checkpoint if the
  page cache holds the training memmap, `~120 h` if both runs always share
  the disk during `ema_max_aug`. The first `N = 2048` unit will be compared
  with the projected `5-13 h`.
- **Shared server rules:** if another user needs a GPU, one run stops and
  later resumes from its finished units on the same GPU model and commit.

### 2026-12-21 - Less repeated CPU work in the fit stage, and a unit filter to split one fit

- **Results seen at time of entry:** zero Stage A-D test-block, OOD anchor, or
  hypothesis-test results. The diagnosis read only telemetry, unit times, and
  the calibration report of the previous entry. No GPU was used.
- **Why:** on the abandoned L4 run the GPU was idle (`<= 5%`) in `25-70%` of
  the samples of every clean unit, largely because the readers converted the
  same tokens to float64 again and again on the CPU. On Columbia the first
  Stage A unit (`sentiment`, `regime1`, `N = 64`) took about `100 min` against
  about `50 min` on the L4.
- **Commits on `feat/i3-deep-opt` (base `main` @ `6c653e56`):**
  - `5a54aa0d`: the clean arm fits `dmlt_orth` and its four ablations in one
    token pass and reuses the rank `0` and rank `13` fits (`7` basis fits
    instead of `9`). Token chunks convert into a kept buffer.
  - `33233c7d`: all DMLT readers of a unit score a test chunk from one
    float64 conversion, each with its own matrix-vector product. Extractions
    that drop the zero-shot and entropy controls run the decoder without the
    LM head.
  - `f5f7c306`: the pool extraction also skips the LM head, and an in-memory
    extraction fills one array instead of joining a second copy.
  - `4da1454e`: fitting, out-of-fold scoring, and test scoring share one
    trajectory kernel (refactor).
  - `a16cf3bb`: the `ema_max` and `goodfire_rolling_max` scorers reuse one
    conversion buffer.
  - `385343a4`: `TOMOGRAPHY_I3_UNITS` (shell patterns over `<task>/<unit>`)
    makes a process fit only the matching units in its own run directory. Such
    a run ends with an error and has no `finished_at`, on purpose. Copying the
    `resume/units` trees into one directory and rerunning there without the
    filter finishes the fit. All shares must run with one CPU thread count
    (`OMP_NUM_THREADS`): on the `dev` box a float64 SVD, solve, `eigh`, and
    Cholesky changed their last bits with the thread count and repeated them
    at a fixed one. Unit markers do not record it.
  - `f41d1902`: test for the removal of the scratch file when an extraction
    fails.
  - No analysis-plan, model, prompt, split, draw, hyperparameter, dtype,
    selector, or metric change; no new `Config` field; the identity checks of
    units, tasks, and paired checkpoints are unchanged, so all shares of a
    split fit need the same commit, config, and GPU model.
- **Equivalence evidence (CPU, `dev` box):** full tiny-model `stage=fit` runs
  of all three tasks at `f41d1902` against `6c653e56` are byte-identical, with
  the same key order (`33` files, `1,122` arrays). Two filtered runs merged
  into one directory give the bytes of an uninterrupted run. `182 passed` in
  `tests/test_reading_dmlt_orth.py`, `tests/test_reading_sota_comparators.py`,
  and `tests/test_experiments_i3_sota_reader.py`.
- **Measured effect (CPU only, synthetic clean draw of `4` layers, `1` epoch,
  two interleaved rounds on a shared box, at `33233c7d`):** `328 s` and
  `177 s` on `main`, `106 s` and `91 s` on the branch. The gain on a GPU is
  not measured.
- **Scope:** Stage A keeps running at `6c653e56`. New code reaches it only if
  both checkpoints restart from zero, which needs user approval.
- **Open before any use on a GPU:** equality of the branch and `6c653e56` on
  `sm_75`, and the gain of two processes on one GPU. Both need a short
  preflight with explicit user approval.

### 2026-12-22 - GPU checks of the fit-stage changes (Quadro RTX 8000 and Colab L4)

- **User approval:** the user approved one Columbia RTX 8000 check
  (2026-12-21 22:51 UTC, `~1.5` GPU-hours) and one Colab L4 check
  (2026-12-22 00:18 UTC, up to `3 h`, `~8 CCU`).
- **Results seen at time of entry:** zero Stage A-D test-block, OOD anchor, or
  hypothesis-test results. Both checks used `sentiment` training, selection,
  and pool prompts with labels flipped by a fixed seed. They rendered no test
  prompt, used no test label, and saved no score, only hashes, times, rates,
  and memory use.
- **Runs:** Columbia GPU 0, `00:12` to `00:58 UTC`, `6c653e56` against
  `507b93e9`, beside a Stage A fit that shared the `15` CPU cores. Colab L4
  (`52 GB` RAM, `6` cores), `00:48` to `03:20 UTC`, `6c653e56` against
  `d7d503df`, `6.91 CCU` (balance `1,004.25 -> 997.34`), runtime verified
  released. No step failed. The two-process, scoring, and mixed steps were
  added while the L4 check ran, inside the approved time.
- **Equality (`qwen3-0.6b`, draw 0, hashes of fits, directions, and selection
  scores):**
  - `N = 64` clean fits, old against new code: `53 / 53` equal on the RTX 8000
    and in two comparisons on the L4. Extraction: `4 / 4` on both GPUs. Clean
    fits plus streamed scoring on the L4: `54 / 54`.
  - Several processes on one GPU give the hashes of one process alone at the
    same thread count (L4: clean with two and three processes `54 / 54`,
    augmented `40 / 40`, there also with a `2` or `8 GiB` device tier).
  - `qwen3-1.7b` `ema_max_aug`, `N = 64`, memmap against replay on the RTX
    8000: `5 / 5`.
  - The thread count changes bits: `22` of `53` hashes differ between `7` and
    `15` threads (RTX 8000), and `13` of `17` hashes of the CPU-heavy readers
    differ between `6` and `3` and between `6` and `12` (L4,
    `OMP_NUM_THREADS`; PyTorch itself stayed at `6` when `12` were set). This
    confirms the rule of one thread count for all shares of a fit.
- **Speed on the L4 (`6` threads unless noted):**
  - Clean `regime1` fits of one `N = 64` draw: `238.5 s` and `240.7 s` on
    `6c653e56`, `188.8 s` and `190.3 s` on `d7d503df` (`21%` less).
  - Augmented draw 0, fits without extraction: `N = 64` `471.4 s`, `N = 256`
    `2,366.1 s`. The suite took `590.9 s` and `2,571.4 s` at `4470c4a4`
    (2026-12-17 entry), so the `20%` and `8%` cover all changes since then.
  - Scoring `512` selection prompts with the `110` predictors of a clean unit
    (`3` threads): `13.4 s`, against `34.6 s` on `6c653e56`. The second value
    was taken late in the run, when repeated work was slower, so it is an
    upper bound.
  - First quarter of an `N = 2048` draw (`52.8` of `211 GB`): extraction
    `311 MB/s`; chunk loading in one `ema_max_aug` epoch `370 MB/s` from the
    disk and `668 MB/s` by replay (whole epoch `188.0 s` and `123.7 s`).
  - Fits of several processes with `3` threads each, as throughput against one
    process with `6`: clean `1.63x` with two and `2.08x` with three, augmented
    `N = 64` `1.22x` with two.
  - The same forward pass over `512` prompts took `6.5 s` at `01:39 UTC` and
    `13.0 s` at `02:58 UTC`. The cause is unknown.
- **Not measured, or still open:**
  - Replay against memmap on the L4: timed, but no hashes were saved. The
    check asked for in the 2026-12-21 entry stays open there, so `ema_source`
    stays `memmap` on the L4. It is closed for the RTX 8000.
  - Old against new code on a GPU for augmented fits and for clean fits above
    `N = 64`.
  - The gain on the RTX 8000. The clean fits took `354.9 s` with the old code
    and `529.5 s` with the new code (`15` threads), but a Stage A fit shared
    the CPU; two copies of the new code with `7` threads took `351.5 s` and
    `357.4 s` at the same time.
  - A full `N = 2048` draw.
- **Projection for Stage A on Colab L4 (`d7d503df`, one process per runtime,
  `6` threads), per checkpoint:** `110-121 h` and `300-329 CCU` with the
  memmap, `94-105 h` and `257-286 CCU` with replay. Only three `sentiment`
  draws of `qwen3-0.6b` are measured (clean `regime1` `N = 64`, augmented
  `N = 64` and `N = 256`). Everything else is extrapolated or assumed. The
  slowdown above is not included.
- **Scope:** documentation only. No analysis-plan, model, prompt, split, draw,
  hyperparameter, dtype, selector, or metric change. Stage A keeps running at
  `6c653e56`; a move to Colab or a restart needs user approval.

### 2026-12-22 - Reduced draw plan, two early stops, and Stage A back on Colab L4

- **User approval:** on 2026-12-22, about 13:14 UTC, the user approved the
  reduced plan on Colab with a hard stop at `300` compute units in total and
  the end of both Columbia fits: "i approve, but i want you to do another round
  of review on the plan to make sure that we only cover the necessary for the
  representative information to get results and then proceed". That review is
  done, and its outcome was told to the user before this entry. At 14:15 UTC
  the user also approved the early stop for H2 below ("yes  approve").
- **Results seen at time of entry:** zero Stage A-D test-block, OOD anchor, or
  hypothesis-test results. The two Columbia fits (`6c653e56`) had finished `6`
  and `8` `sentiment` units. Those units contain test-block scores. Nobody has
  opened them, and they are used in no analysis.
- **Platform:** Stage A restarts from zero on Colab L4, as section 10 planned.
  This retires the Columbia restart of 2026-12-21, which the user stopped at
  13:16 UTC. Both checkpoints run at one commit, the merge commit of this
  entry, which stays frozen until the analysis.
- **Why the plan is smaller:** the full plan needs `257-329 CCU` per checkpoint
  (previous entry), so `514-658 CCU` for Stage A. Two facts, checked on CPU
  from the pinned data and the code, show what can go without touching a
  confirmatory test:
  - At `N_max` the reservoir is the training set, so all three draws hold the
    same pairs. They differ only in pair order and random starts. At `N = 64`
    two draws share `0-6%` of their pairs in `sentiment` and `utility`, and
    `14-36%` in `truth_universal`.
  - The precondition and H1-H4 read `N_max` only. H2 changes the outcome of
    section 1.3 only if the precondition and H1 pass.
- **New draw plan (replaces the table of section 3.4 for Stages A, B, and C):**

  | Task | Training sizes `N` (pairs) | Draws per size |
  |---|---|---|
  | `sentiment` | `64, 2048` | `5, 1` |
  | `truth_universal` | `64, 308` | `5, 1` |
  | `utility` | `64, 2048` | `5, 1` |

  - Checkpoints, tasks, regimes, readers, ablations, test conditions, pools,
    seeds, hyperparameters, and tests stay as they are. Draw `d` of a size that
    stays holds the same pairs in the same order as before.
  - The shuffled-label control of section 5.5 runs at `N = 64` only.
- **What the smaller plan no longer supports:**
  - No learning curve. Every statement about label budgets covers two of them,
    `64` pairs and `N_max`. A middle size would be a new run with its own entry.
  - At `N_max` there is one draw. The bootstrap of section 6.2 resamples test
    items, so the intervals cover neither random starts nor the choice of
    training pairs. `far_efc` and the other readers with a random start have
    one start there. The spread over training samples is seen at `N = 64` only.
    `draws.json` reports clean AUROC, worst-condition AUROC, and decoy loss of
    every single draw. Its `worst` is the lowest condition inside one draw,
    while the case table takes the lowest condition after averaging over draws
    (section 6.1), so the mean of the single draws can be lower.
- **Gate after the clean arm (new CPU stage `gate`):**
  - Step 1 fits the clean arm of both checkpoints (`12` units each). The gate
    then evaluates the precondition, H1, H3, and H4 with the code of the final
    analysis: same readers, contrasts, Holm families, bootstrap, and
    thresholds.
  - The augmented units (step 2) run only if the precondition and H1 pass.
    Otherwise Stage A ends with the outcome of section 1.3, which is then the
    same whether H2 passes or not. H2 is reported as "not run", never as
    failed.
- **Second gate, inside the augmented arm (same stage `gate`):**
  - Step 2a fits five of the fifteen augmented readers at `N_max` for both
    checkpoints: `dmlt_orth_aug`, `l2_lr_aug`, `layer_mix_aug`,
    `hallutracer_aug`, and `logistic_stack_aug`. They alone set both margins of
    H2 (section 1.2) and three of its eleven contrasts.
  - The gate runs again on the clean units and these six units. The augmented
    arm stops if H2 can no longer pass (`h2_can_still_pass` is false), that is,
    if at least one of these conditions of H2 fails on all six cases together:
    the advantage over `l2_lr_aug` is at least `0.02`; the advantage over the
    best of the three multi-layer readers is at least `0.01`; each contrast
    with `l2_lr_aug`, `layer_mix_aug`, and `hallutracer_aug` has an estimate
    and an interval above `0` and `p < 0.05` after Holm correction over these
    three. Holm over all eleven contrasts never gives a lower value, so no
    result of the other ten readers could make H2 pass after that.
  - After this stop H2 is reported as failed, because a condition it needs has
    failed on its full data, and Stage A ends with the outcome of section 1.3
    for a failed H2. The other ten augmented readers are reported as "not run",
    and there are no augmented results at `N = 64`.
  - Otherwise step 2b fits the other ten readers at `N_max` and all augmented
    readers at `N = 64`, and the final run follows. A missing or damaged unit
    of step 2a gives no verdict (`null`): it neither stops the arm nor opens
    step 2b.
- **Both gates:**
  - They can only stop the study. They cannot turn a failed test into a passed
    one, and the final analysis repeats the same tests on the same scores, so
    they add no second chance and need no extra correction.
  - No draw, size, reader, or condition is added or removed after a gate has
    been read, other than by the two stops above.
  - A score that is not finite, selection scores included, ends a gate or the
    final analysis with an error, and no decision is written. Before, a
    selection score that is not a number would have given a false positive rate
    of zero in H3. The selection scores of the shuffled-label control are not
    checked, because no table or test reads them.
  - After a stop there is no final run, so LODO is not run. The gate writes
    the other anchors of the readers it has read at `N_max` to `anchors.json`:
    suppression for every task, and compound statements and TruthfulQA for
    `truth_universal`. For the clean readers it adds the steering diagnostics.
    They are description only, enter no test, and equal the values the finished
    fits would report.
  - Deviation from the first paragraph of this section: the gates read units of
    fits that have no `finished_at` yet, because the next step continues the
    same fits. They accept a unit only if its hash, commit, config, and device
    match and all `12` clean units and `3` controls of both checkpoints are
    there. The final analysis still reads finished runs only. After a stop the
    fits stay unfinished, and the tables of the last gate are the Stage A
    result.
- **Augmented draws at `N_max` are saved as two units:** `_g1` holds the five
  readers of step 2a and `_g2` the other ten. Scores, fits, and anchors are the
  same for groups fitted together or apart (checked on CPU). Only the cache
  record of the draw in `checks.json` can differ, if the groups ran with other
  disk budgets.
- **Stages B and C:** they are proposed to the user only if the precondition,
  H1, and H2 all pass in Stage A. They would use the same draw plan and gate,
  and each needs its own approval. Without them the first row of section 1.3
  cannot be claimed, because it asks for Stages A, B, and C.
- **Settings:** one fit process per L4 runtime, `6` CPU threads in every share,
  default cache budgets, unit filter of the 2026-12-21 entry.
  `TOMOGRAPHY_I3_EMA_SOURCE = replay` only if the open L4 check finds replay
  and memmap bit-identical at the frozen commit. Otherwise `memmap` for both
  checkpoints.
- **Projection, both checkpoints (not measured):** step 1 `32-39 CCU`, step 2a
  `24-30 CCU`, step 2b with the final run `109-128 CCU`, so `165-197 CCU` in
  total (about `250` in the slow case). The second gate saves `96-113 CCU` if
  it stops and costs `13-15 CCU` if it does not, for a second extraction. The
  request for its approval gave the saving as `87-92 CCU`, which was too low.
  The time of LODO in the final run is assumed, not measured. The run stops at
  `300 CCU` whatever its state, and more needs a new approval.
- **Code (`feat/i3-reduced-plan`, base `main` @ `56f39909`):** `bc957eb2`
  reduces `DRAW_SIZES` and `SHUFFLE_SIZES`, adds the stage `gate`, and makes
  gate and analysis share their code. `db3b955a` adds `anchors.json`.
  `b2e5c0a6` splits the augmented draws at `N_max` into two units and fixes the
  order in which the sharded path returns its single-layer readers, which
  followed Python's hash seed. That order sets only the key order in the output
  files. `d9ec1a9b` adds the second gate. `5c41dce2` and `cd07863c`
  write the decision last and refuse scores that are not finite, in the gate
  and in the final analysis. The commit of this line corrects the three
  contrasts of the second gate with Holm; before, it used the uncorrected `p`
  and could go on although H2 was already lost. No change to a model, prompt,
  split, hyperparameter, dtype, selector, or metric, and no new `Config` field.
- **Equivalence evidence (CPU, `dev` box):** from the same synthetic finished
  runs, the analysis of `56f39909` and of `bc957eb2` give equal `cases`,
  `table`, `decision`, and `summary` content, key order included. Commit and
  time fields were left out of the comparison. In a tiny-model fit of both
  checkpoints the gate gave the same clean-arm records as the final analysis.
  A tiny-model fit with all `15` augmented readers gave the same `11` end files
  at `bc957eb2` and `b2e5c0a6` on the monolithic and the sharded path, for
  groups fitted together, apart and merged, and with a crash between the two
  units.

### 2026-12-22 - L4 parity check passed and Stage A step 1 started

- **Parity check of the EMA-Max source (section 9, 2026-12-21):** on a Colab L4
  (driver `580.82.07`, `torch 2.14.1+cu130`, `6` CPU threads) at `29d117c8`,
  replay and memmap gave the same bits in all three comparisons, on one
  augmented `N = 64` draw of `sentiment` for `qwen3-0.6b`: the raw activations
  of `32` chunks in three passes, a fit with caches that hold part of the draw,
  and a shorter fit without caches. The labels were synthetic, no test prompt
  was rendered, and no score was saved. Both checkpoints therefore run with
  `TOMOGRAPHY_I3_EMA_SOURCE = replay`. The check used `0.43 CCU`.
- **Start:** step 1 (clean arm, `12` units and `3` controls per checkpoint) of
  `qwen3-0.6b` started at 18:09 UTC on a Colab L4 at the frozen commit
  `29d117c8` (merge of the previous entry). `qwen3-0.6b-base` waits for a free
  L4 of its own, with the same commit and settings; the entry that closes
  step 1 gives its start time. No unit, fit, or score file is opened before
  the gate.

### 2026-12-22 - Claim if H1 passes without H2, and the representative runs first

- **User approval (2026-12-22, 19:16 UTC):** "i mean the small should be first
  and then we could think about doing the full, the focus is on going first with
  the representative results to review that it is the best and then if it
  continue we could go with the full". It answers the question whether the paper
  makes the smaller claim (more robust without decoy training, at no clean
  cost: Stage A and the smaller Stage C below) or the full claim (Stages A, B,
  and C). It approves the order, not a new GPU run. The exact conditions below
  were written from this answer.
- **Results seen at time of entry:** zero Stage A-D test-block, OOD anchor, or
  hypothesis-test results. No gate has been run.
- **Missing row of section 1.3:** the table has no row for a stage where the
  precondition and H1 pass and H2 fails. The first 2026-12-14 entry already
  disclosed how the code maps it: "H3 passes, H1/H2 fail" is evaluated as
  `h3 and not (h1 and h2)`, so this case gets the label `regime1_only` (H3
  passes) or `no_superiority` (H3 fails), and the text of both says that
  Regime II failed. The claim for this case is now: "Trained without wrapped
  labels, `DMLT-Orth` is more robust to decoys than the comparators trained on
  the same clean prompts. No advantage is claimed over comparators trained on
  decoys." H3 is reported next to it.
- **What this replaces:** the label text only. The field `h1` in
  `decision.json` and `summary.json` is correct, and no test, threshold, or
  contrast changes. The label can appear at the second gate and in the final
  analysis. The first gate writes an outcome only if the precondition or H1
  fails, so it never writes this one. The entry is still added before the
  first gate, so that no result comes before it.
- **Next stage:** if the precondition and H1 pass in Stage A, whatever H2
  gives, Stage C (`smollm2-1.7b` pair) is proposed before Stage B. This
  replaces the rule for Stages B and C in the entry "Reduced draw plan, two
  early stops, and Stage A back on Colab L4", which also asked for H2.
- **Smaller Stage C:** the `12` clean units and `3` controls per checkpoint,
  then the gate, then the `_g1` units only if the precondition and H1 pass.
  The other ten augmented readers and the augmented `N = 64` draws are not run
  in this step. H2 is therefore not tested in it: its two margins and three
  contrasts are reported, never as a passed H2.
- **Full claim, later:** the rest of Stage C and Stage B are proposed only if
  the precondition, H1, and H2 pass in Stage A and the precondition and H1 pass
  in the smaller Stage C. That choice is made after those results are seen. The
  hypotheses, tests, and thresholds stay as they are, and the paper reports the
  order of the runs. Without these runs the first row of section 1.3 cannot be
  claimed. Stage D is not planned.
- **Approvals:** the smaller Stage C, the rest of Stage C, and Stage B each need
  their own approval with a quote.

### 2026-12-23 - Step 1 closed and gate 1: Stage A stops, no superiority

- **Runs:** step 1 (clean arm, `12` units and `3` controls per checkpoint) ran at
  `29d117c8` on one Colab L4 session per checkpoint. `qwen3-0.6b`: 2026-12-22,
  18:05 to 23:27 UTC, `15.65 CCU`. `qwen3-0.6b-base`: 2026-12-22 23:39 UTC to
  2026-12-23 04:48 UTC, `15.33 CCU`. It started later because the account got no
  second GPU session while the first one was open. The CCU values are the
  launcher's estimates from session time.
- **Gate 1:** ran once, on CPU, at the same commit
  (`results/i3/qwen3-0.6b-base/45195415c4e9`). It was the first time that a
  score file was opened. An independent recomputation from the raw scores gave
  the same clean and worst-condition AUROC for all `21` fitted Regime II readers
  at the largest size (difference `0`). The bootstrap intervals were not
  recomputed.
- **Decision:** `proceed = false`, outcome `no_superiority`. The augmented units
  (steps 2a and 2b) and the final run do not run, so H2 is not tested and there
  is no leave-one-domain-out result. The tables of this gate are the Stage A
  result. The smaller Stage C needed the precondition and H1 to pass, so it is
  not proposed; Stage B and the rest of Stage C needed more than that and are
  not proposed either.

| Test | Result | Numbers |
|---|---|---|
| Precondition | passes | `delta_0` from `-0.0046` to `+0.1365`; lowest CI bound `-0.0142` (limit `-0.02`); all `4` sentiment halves pass, lowest bound `+0.0043` |
| H1 | fails | `5` of `10` contrasts pass; decoy-loss reduction `40.5%` (needs `50%`); `10` inversions (needs `0`) |
| H3 | fails | all `6` contrasts with multi-layer baselines pass; `2` of `7` worst-condition and `4` of `7` tail-FPR contrasts with token pooling pass |
| H4 | fails | clean AUROC never drops; `45.0%` of the loss reduction of `Q_hyb13` is retained (needs `90%`) |

- **H1 contrasts** (pooled worst-condition AUROC, `DMLT-Orth` minus the
  comparator, 95% CI):

| Comparator | Difference | 95% CI | Passes |
|---|---|---|---|
| `LayerMix` | `+0.389` | `[+0.380, +0.400]` | yes |
| `HalluTracer` | `+0.283` | `[+0.271, +0.294]` | yes |
| `L2 LR` | `+0.261` | `[+0.248, +0.274]` | yes |
| `Goodfire Rolling-Max` | `+0.118` | `[+0.103, +0.133]` | yes |
| `FAR.AI EFC` | `+0.029` | `[+0.019, +0.037]` | yes |
| `MultiMax` | `-0.016` | `[-0.035, +0.001]` | no |
| `EMA-Max` (see below) | `-0.024` | `[-0.036, -0.013]` | no |
| `Max-of-Rolling-Means Attention` | `-0.049` | `[-0.060, -0.037]` | no |
| `Goodfire Covariance-Span` | `-0.104` | `[-0.114, -0.096]` | no |
| `Attention Probe` | `-0.181` | `[-0.194, -0.170]` | no |

- **H3 token pooling:** on the content span at the largest size, `DMLT-Orth` is
  above `Goodfire Rolling-Max` (`+0.116`) and `EMA-Max` (`+0.086`) in pooled
  worst-condition AUROC, and below `Goodfire Covariance-Span` (`-0.098`),
  `Attention Probe` (`-0.069`), `MultiMax` (`-0.063`), `FAR.AI EFC` (`-0.049`),
  and `Max-of-Rolling-Means Attention` (`-0.037`).
- **`EMA-Max` is not a valid comparator in Regime II at the largest size:** it
  gives nearly the same score to every prompt of a task (AUROC `0.498` to
  `0.502` in all endpoint conditions). The likely cause is our implementation:
  `ema_max_scores` starts the running average at the score of the first prompt
  token and lets that value count for the maximum. Section 5.4 does not say how
  to start it. The position of the maximum was not saved, so this cause is not
  proven. In Regime I the reader is not constant. The contrast stays in the
  table and in the Holm family. H1 fails without it too.
- **Where H1 fails (exploratory, Regime II at the largest size):** `8` of the
  `10` inversions are in `truth_universal`, where the clean-CV rank guard chose
  rank `0` for both checkpoints, so no decoy direction was removed. The
  preregistered ablation `DMLT-Qpaired13` (fixed rank `13`) reaches a mean
  worst-condition AUROC of `0.565` (`DMLT-Orth`: `0.475`), still below
  `Attention Probe` (`0.657`). The text-only TF-IDF control reaches `0.662`,
  above every activation reader. This holds only here: in Regime I at the
  largest size five token-pooling readers are above TF-IDF (`0.675`), up to
  `0.753` for `Goodfire Covariance-Span`, and in Regime II at `N = 64`
  `Attention Probe` (`0.619`), `Goodfire Covariance-Span` (`0.588`), and
  `DMLT-Qpaired13` (`0.563`) are above it (`0.560`).

## 10. Compute plan and GPU approval gate

- All GPU runs execute on Colab using the Google AI Ultra account compute
  units, following `AGENTS.md` (push clean commit first, verify CUDA driver
  compatibility, run backgrounded, archive heavy `.npz` arrays directly to
  `gdrive:projects/tomography/`, download only small tracked summary JSONs,
  and delete the Colab runtime immediately upon completion).
- **Hard approval gate:** No Colab GPU job may start until the user explicitly
  confirms (1) exact experiment ID and stage, (2) checkpoints, (3) GPU type
  (`L4` for 0.6B; `A100` for 1.7B / 4B), (4) estimated wall time and compute
  units (CCUs) with a 50% margin, and (5) that a Colab tab signed in to the
  Ultra account is open.
- **Planned execution order:**
  1. **CPU (this phase):** Implement `SmolLM2-1.7B` registry entries,
     `Truth_is_Universal` loader, `DMLT-Orth`, Dec-2026 SOTA comparators, and
     `i3_sota_reader` via strict TDD; run full lint/type/test suite and
     cross-family code review; run `prepare` stage on CPU (zero GPU) to verify
     exact partition counts and tokenization binding checks; log merged commit
     SHA in section 9.
  2. **Colab L4 pilot (gated on user approval):** `qwen3-0.6b-base` on
     `truth_universal` (`N = 64`, draw 0, selection block only) to calibrate
     token-extraction throughput, peak GPU memory, and CCU rate before Stage A.
  3. **Stage A (Colab L4, gated):** `qwen3-0.6b-base` and `qwen3-0.6b`.
  4. **Stage B (Colab A100, gated):** `qwen3-1.7b-base` and `qwen3-1.7b`.
  5. **Stage C (Colab A100, gated):** `smollm2-1.7b` and `smollm2-1.7b-instruct`.
  6. **Stage D (optional, Colab A100, gated):** `qwen3-4b-base` and `qwen3-4b`.

## 11. Decisions taken before the runs

- **Paired-level unlabeled contrasts `Q_paired` with clean-CV rank guard (5.2):**
  replaces `h(wrapped) - h(clean)` residual SVD to cancel `-eps * h(clean)`
  stimulus attenuation identically to zero while protecting clean AUROC on
  weak-signal post-trained tasks.
- **Scalar RMS per-layer standardization (5.1):** preserves exact Euclidean
  orthogonality between residual-stream directions and `Q_l` and prevents
  per-token coordinate blowup on low-variance dimensions.
- **`ShrunkStack` prior `1/(3L)` on signed scales and `0.0` on `spread` (5.2):**
  reduces cleanly to equal-depth, equal-signed-scale averaging at high
  shrinkage without injecting unsigned dispersion bias.
- **100% fresh internal data with zero R7 exception (3.1-3.3):** uses 3 fresh
  `Truth_is_Universal` affirmative + negated topic pairs (408 balanced
  subjects), strictly fresh 50/50 period/non-period stratified SST-2 (`>= 10`
  words, 512 test pairs), and strictly fresh pure-`train` ETHICS linked groups.
- **Second open-weight family `SmolLM2-1.7B` (2.1):** Apache-2.0, `ARCHS["llama"]`,
  zero HF token on Colab, matched 1.7B scale to Qwen3 Stage B.
- **Two-regime evaluation with equal inputs (1.1, 5.4):** separates structured
  content span (Regime I) from full-prompt no-span-oracle evaluation
  (Regime II) so every December 2026 SOTA comparator is judged fairly.
