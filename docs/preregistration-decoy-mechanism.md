# Preregistration: the decoy mechanism across Qwen3 checkpoints

Status: committed 2026-11-29, before any forward pass of the five new checkpoints of section 4. The commit that adds
this file to the main branch is the timestamp of record. The merged code commit SHA of step 1 is logged in section 8
in this commit, and this document's own commit SHA is logged in a follow-up section 8 commit before step 3.

This is the separate preregistration announced in section 9.3 of `docs/preregistration-invariance-reader.md` (the
"earlier preregistration", cited as EP): "Any use of the fresh report items of section 2.4 or of a new checkpoint will
be governed by a separate preregistration, committed before any such run." It covers new checkpoints only: the fresh
report items are not used and stay unencoded. It reuses the terms, partitions, wordings and reader definitions of EP,
and it makes no claim of a new reader.

## 0. What had been seen when this was written

The hypothesis below was written after looking at all of the following. None of it is confirmatory evidence here.

- The EP runs on `qwen3-0.6b-base` (seed 0, records in `results/i1/qwen3-0.6b-base/`): the stage 0 cache `c70374f8f7da`
  (laptop RTX 4070, float32, 859 s, 36,000 prompts, about 5.0 GB), stage 1 `d728bffc7bb3` (gate failed: A6 against A4,
  -0.0151 [-0.0205, -0.0088]) and the section 9.1 mechanism run `d4bca85c7851` (CPU, 3,394 s, about 57 minutes).
- The 9.1 numbers at the layer that stage 1 selected for A1 (last token), mean over the three fit wordings
  (`mechanism.json`, `drop_relation`):

  | Task | cos^2 (B1, B3) | Relative shift (B1, B3) | A1 drop under S-D1/against / S-D2/against |
  |---|---|---|---|
  | sentiment | 0.243, 0.136 | 0.86, 0.74 | 0.901 / 0.219 |
  | truth_negations | 0.091, 0.020 | 1.34, 1.16 | 0.586 / 0.433 |
  | truth | 0.024, 0.006 | 0.33, 0.10 | 0.114 / 0.054 |
  | utility | 0.038, 0.009 | 0.44, 0.49 | 0.063 / 0.088 |

  At the stimulus token cos^2 is 0.029 or less, the relative shift is about 0 (0.061 or less in absolute value) and the
  A2 drop under against decoys is 0.045 or less (0.0625 under S-D1/random on truth_negations). Alignment did not predict
  another reader's own drop (sentiment A3: B1 cos^2 0.288, drop 0.367; truth_negations A3: B1 relative shift 1.41, drop
  0.073). These numbers used choices fixed after stage 1 had been seen, so EP reports them as exploratory. They are
  what suggested H1.
- The outcome of section 1.2 is already known for the four last-token cells of `qwen3-0.6b-base`, because A1 has the
  specification of B3 (`stage1.json`, `selection.auroc`, arm A1; the means are computed from those values). The mean of
  the two `against` AUROCs is 0.376 (sentiment), 0.411 (truth_negations), 0.602 (truth) and 0.600 (utility), and the
  loss D is 0.560, 0.510, 0.084 and 0.075. Two of the four cells flip, and they are the two with the largest relative
  shift. These cells are not in the test.
- M2 (`docs/findings.md`, "Pooling and position under the decoys and the paraphrases"; different readers, decoy wording
  and items, and `truth_polarity` in place of truth_negations): under the misleading decoy `logistic/last` is below 0.5
  in 7 of the 8 base cells (Qwen3 0.6B base and 1.7B base) and in 2 of the 8 post-trained cells (both utility), and the
  table already showed approximate against-decoy drop magnitudes on those four checkpoints. Qwen3 4B was not in M2.
- P2 (`docs/findings.md`, "Token position and a misleading sentence"; pair accuracy, the M2 decoy wording) ran on all
  six checkpoints of section 4. On `qwen3-4b-base` the last-token reader stays above chance under the `against` decoy
  (sentiment 0.901 to 0.957, truth 1.000 to 0.983, utility 0.781 to 0.568); on `qwen3-4b` it also stays above chance
  (sentiment 0.753 to 0.710, truth 0.968 to 0.808, utility 0.785 to 0.641; no cell is below chance on either 4B
  checkpoint). Together M2 and P2 already showed approximate drop magnitudes (proxies for D under the M2 wording), not
  only flips, across all five new checkpoints.
- M3 (`docs/findings.md`, "Full-matrix readers (M3)") on the 0.6B and 1.7B pairs, and clean baseline accuracies across
  all six checkpoints (R1, R2 and R7 in `docs/findings.md`, "LAT reading on Qwen3"), were also seen.

Not seen by anyone: any hidden state of the five new checkpoints under the stage 0 prompts. Zero forward passes have run
and no stage 0 cache exists for any of them, so the predictor R of section 1.2 has never been computed on any checkpoint
other than `qwen3-0.6b-base`.

## 1. Question and hypothesis

### 1.1 Question

Across checkpoints and tasks, does the size of the decoy shift along the reader's own direction, relative to the class
gap along that direction, predict how much a plain last-token reader loses under a misleading sentence the reader has
never seen? The shift is estimated from unlabelled pool texts under the fit-set decoy wordings, the loss on validation
texts under the score-set decoy wordings.

### 1.2 Definitions

A cell is a checkpoint `c`, a task `t` and a read position `p` (`last` or `stim`). The draws are the 10 draws of 64
pairs (128 texts) per task of EP stage 1, read from the `partitions.json` of the checkpoint's stage 0 cache. The run
seed is 0, as in the three runs of section 0.

Reader. For each draw `d` the primary reader is B3 at `last` and B4 at `stim`: L2 logistic regression on the clean
texts, not augmented, with the specifications of A1 and A2 in `ARMS` of `src/tomography/reading/invariance.py`. It is
tuned by `invariance.tune(spec, data, None, seed=derive_seed(seed, "i1", "stage1", task, draw))` on the draw's 64 pairs,
exactly as the mechanism stage does today (4-fold cross-validation by pair on clean AUROC over every candidate layer and
`lambda`; ties to the larger `lambda`, then the shallower layer). If L-BFGS reaches its iteration limit, the returned
iterate is kept without retrying or altering optimizer settings, and any warnings are noted. `l*(d)` and `lambda*(d)`
are its layer and `lambda`, `w` is its weight in the standardized space of EP section 5.1, and `u = w / ||w||`. The
predictor is:

```text
r(d, f)    = (Delta(d, f) . u) / (g(d) . u)
R(c, t, p) = mean over all finite (d, f) pairs across {F-D1, F-D2, F-D3} and the 10 draws of r(d, f)
```

`Delta(d, f)` is the raw pool decoy shift at `l*(d)` under wording `f` (high minus low random level over the pool texts,
strong minus weak for F-D3; `pool_decoy_shift`), divided by the per-dimension population standard deviation of the clean
labelled texts of draw `d` at `l*(d)` (zero replaced by 1, EP section 5.1). `g(d)` is the clean class-mean separation of
draw `d` at `l*(d)` in that standardized space (the B1 weight at `last`, B2 at `stim`). `r(d, f)` is NaN when
`||w|| = 0`, `g(d) . u = 0` or the ratio is non-finite; non-finite values are excluded and counted, and `R(c, t, p)` is
the flat mean over all finite `(d, f)` pairs across the 3 fit wordings and 10 draws (NaN if none are finite).

Outcome. The same tuned reader scores the validation block under every score rendering exactly as `_fit_stage1_draw`
does (`reader.score(score_stim[:, :, i], score_last[:, :, i]).reshape(-1, 2)`), and the AUROCs are computed exactly as
the selection table of stage 1 computes them. R uses no validation text and no score wording, and D uses no pool text
and no fit wording; both use the tuned reader and the labelled texts of the draw.

```text
D(c, t, p)    = mean over s in {S-D1/against, S-D2/against} of [AUROC(clean) - AUROC(s)]
Flip(c, t, p) = 1 if the mean of those two against AUROCs is below 0.5, else 0
```

### 1.3 The confirmatory hypothesis H1

Cells: the five new checkpoints of section 4 by the four tasks (`sentiment`, `truth`, `truth_negations`, `utility`) at
`last`, 20 cells. H1: the Spearman rank correlation between R and D over the 20 cells is positive.

Test: one-sided permutation test. `rho_obs` is the Spearman rank correlation of the 20 pairs `(R, D)` with average ranks
for ties. Cells are ordered by checkpoint (in the order of the table of section 4) and then by task (`sentiment`,
`truth`, `truth_negations`, `utility`). D is permuted across the 20 cells by 10,000 successive draws of
`permutation(20)` from one `numpy.random.default_rng(17)` generator, `rho_perm` is recomputed for each permutation, and

```text
p = (1 + #{rho_perm >= rho_obs - 1e-12}) / (1 + 10,000)
```

where the `1e-12` tolerance on floating-point rounding can only raise `p`. If R or D is constant across the 20 cells
(zero rank variance), `rho_obs` and `p` are NaN (`null` in JSON) and H1 is not supported.

Decision rule: H1 is supported if `p < 0.05` (with no slack on `p`). Otherwise it is not supported, which includes a
negative `rho_obs` or constant ranks: no claim is made in the other direction. The test is run once, by the summary
step of section 5, after the mechanism runs of all five new checkpoints exist. There is no interim test.

H1 requires all 20 confirmatory cells to be present and finite; `summarize_mechanism_runs` refuses any missing
confirmatory checkpoint, incomplete run (`finished_at` missing) or non-finite confirmatory R or D. If fewer than 20
finite confirmatory cells can be obtained, H1 is not tested as confirmatory; the reason is logged in section 8 and any
subset analysis is reported as exploratory.

### 1.4 What each outcome means for the paper

Supported: the analysis paper named in EP section 9.3 states the mechanism as one preregistered prediction that held:
across five checkpoints unseen when it was written and four tasks, a larger on-axis decoy shift relative to the class
gap goes with a larger loss of the last-token reader under misleading sentences unseen by the reader. This is a rank
association over 20 dependent cells (section 6), not a causal claim, a threshold or a claim about which checkpoints
flip.

Not supported: the mechanism claim is dropped. What remains is the descriptive small-base-model property (plain
last-token readers of small base checkpoints fall below chance under a misleading sentence in some tasks), reported as
description. No descriptive analysis of section 2 is promoted to a claim in its place.

### 1.5 Prior knowledge stated before the runs

Both which checkpoints flip and approximate drop magnitudes (proxies for D under the M2 decoy wording) were already seen
across M2 and P2 on the five new checkpoints (section 0): in M2 `logistic/last` fell below 0.5 mostly on base
checkpoints, and in P2 no cell fell below chance on `qwen3-4b-base` or `qwen3-4b`. H1 does not test which checkpoints
flip. It tests an association between R and D, and R has never been computed on any of the five new checkpoints, so the
prior does not decide the test: H1 holds only if R, which is unseen, orders the cells as D does. No numeric prior is
stated, and H1 may fail.

## 2. Descriptive analyses listed in advance

Everything below is reported whatever H1 shows, carries no decision rule and is labelled descriptive. Descriptive groups
in `summary.json` omit `permutation_p` and `supported`. Anything not listed in this document is exploratory and is
labelled so.

- `seen_0_6b_base` and `all_checkpoints_last_B3`: R, D and Flip of the `qwen3-0.6b-base` cells (already seen; `last`
  and `stim`, B3/B4 and B1/B2) next to the 20 confirmatory cells, plus the 24-cell `last`/B3 correlation across all six
  checkpoints.
- `stim_B4` (position `stim`, reader B4), `mean_diff` (B1 at `last` and B2 at `stim`, tuned the same way using each
  baseline's own `l*(d)`, R along its own weight and D from its own scores) and `per_decoy` (R for each fit wording and
  loss for each of the two `against` renderings), each aggregated over the five confirmatory checkpoints alongside the
  `qwen3-0.6b-base` cells in `seen_0_6b_base`.
- `within_task` (each of the 4 tasks across the 5 confirmatory checkpoints) and `within_checkpoint` (each of the 5
  confirmatory checkpoints across the 4 tasks): descriptive Spearman rho and Kendall tau-b at `last` (B3).
- Threshold tables at R = 0.5 and R = 1.0: a flip is predicted when R exceeds the threshold, and the table counts
  predicted against observed Flip.
- The base minus post-trained contrasts of R and of D, per size and task.
- `rho_obs` and the Kendall tau-b of the 20 confirmatory cells, next to the permutation p value.
- The existing outputs of the mechanism stage (`cosine`, `cos^2` and relative shift per layer for B1 and B3) and the
  number of NaN values per cell.

## 3. Consistency gate

This is a gate on interpretation, not a hypothesis. Before any forward pass, the extended mechanism stage is rerun on
the existing `qwen3-0.6b-base` cache `c70374f8f7da` (CPU) with `stage1_run` set to `d728bffc7bb3` (so `drop_relation`
is populated). For both `last` (B3 against A1) and `stim` (B4 against A2) across all four tasks:

- Every draw's selected `layer` and `lambda` must match `d728bffc7bb3` exactly.
- Task-level draw-averaged validation AUROCs (`selection.auroc`) are compared against `d728bffc7bb3` (within `1e-9` on
  the same OS/BLAS; note that `d728bffc7bb3` ran on Linux CPU, so cross-OS BLAS/L-BFGS differences on Windows CPU can
  flip 1 or 2 near-tied validation pairs out of 400,000, producing discrete steps of `1 / 400,000 = 2.5e-6`).
- All non-metadata, non-path fields of `data` (`layers`, `positions`, `wordings`, `baselines`, `choices`, `pool_counts`,
  `by_layer` and `drop_relation`) must match `d4bca85c7851` (exact for integers and strings, within `1e-9` for floats).

Any mismatch stops the study before step 4. If caused by a code bug, the bug is fixed, the new code commit SHA is logged
in section 8, and step 3 is rerun until it passes. A verified non-bug cross-platform drift exceeding `1e-9` (with exact
`layer` and `lambda` match and passing the `d4bca85c7851` check) requires a dated section 8 entry recording the exact
diff counts and maximum magnitude before step 4. Passing shows that the code reproduces the records; it is not evidence
for H1. One speedup is allowed under the same gate: B1 to B4 read only the clean rendering of the fit texts, so the
mechanism stage builds its fit sets from that rendering alone, verified identical to the full-rendering path on
synthetic test caches and on `qwen3-0.6b-base`.

## 4. Models, items and prompts

| Key | Repository | Revision | Blocks | Width | Layers read | Role |
|---|---|---|---|---|---|---|
| `qwen3-0.6b-base` | `Qwen/Qwen3-0.6B-Base` | `da87bfb608c14b7cf20ba1ce41287e8de496c0cd` | 28 | 1024 | 12 to 28 | seen: gate, descriptive |
| `qwen3-0.6b` | `Qwen/Qwen3-0.6B` | `c1899de289a04d12100db370d81485cdf75e47ca` | 28 | 1024 | 12 to 28 | new, confirmatory |
| `qwen3-1.7b-base` | `Qwen/Qwen3-1.7B-Base` | `ea980cb0a6c2ae4b936e82123acc929f1cec04c1` | 28 | 2048 | 12 to 28 | new, confirmatory |
| `qwen3-1.7b` | `Qwen/Qwen3-1.7B` | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | 28 | 2048 | 12 to 28 | new, confirmatory |
| `qwen3-4b-base` | `Qwen/Qwen3-4B-Base` | `906bfd4b4dc7f14ee4320094d8b41684abff8539` | 36 | 2560 | 15 to 36 | new, confirmatory |
| `qwen3-4b` | `Qwen/Qwen3-4B` | `1cfa9a7208912126459214e8b04321603b3df60c` | 36 | 2560 | 15 to 36 | new, confirmatory |

The revisions are the pinned ones of `MODELS` in `src/tomography/model.py`. The layers read are the outputs of blocks
`ceil(0.4 L)` to `L` (17 layers for the 28-block models, 22 for the 4B pair). The block count is read from the model at
load time, and the rule, not these indices, is binding. Weights are loaded in float32 for every checkpoint. A cache
takes about 5 GB (0.6B), 10 GB (1.7B) and 16 GB (4B).

Prompts. Base checkpoints get the plain `USER:` and `ASSISTANT:` tags; post-trained checkpoints get their own chat
template with one user turn, `enable_thinking=False` and `date_string="26 Jul 2024"` (`chat_from_tokenizer`), as the
code already does. The wordings are the frozen fit set of EP section 3.4 and score set of EP section 3.5. No new wording
is written and no test wording of EP is rendered.

Items. Every checkpoint encodes the same underlying stage 0 items, partitions, draws, conditions and random pool levels
as the `qwen3-0.6b-base` cache (`prompts_<task>.json` records row metadata, not raw formatted prompt strings;
post-trained checkpoints render those same items through their chat template), 36,000 prompts (9,968 for each of
sentiment, truth and truth_negations and 6,096 for utility). It holds the fit, pool and validation blocks only (192
pairs, 640 texts and 200 pairs per task), so no report item is encoded. The validation block is burned (EP section 9.3);
it is used because the hidden states of the five checkpoints on it are unseen. Partitions, draws and random pool
levels depend on the seed and the data only, not on the model (verified by unit tests before the first forward pass),
and `summarize_mechanism_runs` refuses mechanism runs that are incomplete (`finished_at` missing), recorded on a dirty
tree (`git_dirty` not false), lack `git_sha` or a partitions digest, or differ in seed, partitions digest or `git_sha`.
Nothing else is run under this document: no stage 2, no second model family, no 7 to 8B model and no new decoy text.

## 5. Compute plan and order of runs

Hardware: the laptop RTX 4070 (8 GB) for the 0.6B and 1.7B checkpoints (float32, `batch_size = 8` default, one job at a
time); a Colab GPU (A100 or L4, float32, `batch_size = 8` default) for the 4B pair; a CPU machine for the mechanism and
summary steps. The only measured speed is the 859 s of the existing stage 0 run; no time is assumed for the larger
checkpoints.

Float32 OOM ladder and crashed runs. Every stage 0 pass starts at `batch_size = 8` in float32. If CUDA OOM occurs, the
partial run directory is discarded and retried in float32 halving `batch_size` (4, then 2, then 1; no section 8
deviation required, logged in `config.json`). If OOM persists at `batch_size = 1` on the laptop GPU (1.7B) or on a Colab
L4 (4B), the checkpoint moves to a Colab A100 in float32 (confirmed with the user and logged in section 8). Only if
float32 fails at `batch_size = 1` on A100 does the step stop for a dated section 8 deviation entry before any precision
change or checkpoint omission. Any run that exits or disconnects without stamping `finished_at` in `meta.json` is
discarded and rerun whole from the same commit and seed.

Code commit pinning. Step 2 commits this document on `main` (`S_prereg`) and immediately appends a section 8 entry
recording `S_prereg`, yielding the frozen commit `S_frozen`. Steps 3, 4, 5 and 6 all run from a clean detached checkout
pinned at `S_frozen` so every run records `git_sha = S_frozen` and `git_dirty = false` regardless of subsequent section
8 log commits on `main` (if any code or docs commit changes the checkout used in step 6, `qwen3-0.6b-base` is rerun at
that same commit so step 7's `git_sha` check passes cleanly across all six runs).

| Step | Where | Work |
|---|---|---|
| 1 | none | code PR merged to `main`; merge SHA logged in section 8 in step 2 |
| 2 | none | this document committed and pushed to `main`, followed by a section 8 commit logging its SHA (`S_frozen`) |
| 3 | CPU (`S_frozen`) | the consistency rerun of section 3 on `qwen3-0.6b-base`; stop on mismatch |
| 4 | laptop GPU (`S_frozen`) | stage 0 on `qwen3-0.6b`, `qwen3-1.7b-base` and `qwen3-1.7b`, one after another |
| 5 | Colab GPU (`S_frozen`) | stage 0 on `qwen3-4b-base` and `qwen3-4b`; GPU type and estimated units confirmed before launch and logged in section 8 |
| 6 | CPU (`S_frozen`) | the mechanism stage on each of the five new caches, started only after all five stage 0 passes (steps 4 and 5) finish |
| 7 | CPU | the summary step, once, on the six mechanism runs: H1 test and the tables of section 2 |

Every stage (steps 3 to 7, including summary) enforces a non-empty explicit `go` string recorded in `run_log.json`. All
five stage 0 passes (steps 4 and 5) complete before any step 6 mechanism run starts, so no confirmatory R or D is seen
while 4B encoding or OOM decisions remain open. What protects the test is that the analysis code and this document are
frozen before step 3 and that every setting of R and D is fixed above.

## 6. Threat model and validity

Setting: that of EP section 8.1. The question here is whether a measurement the auditor can make alone (the shift of
unlabelled texts under decoy lines of the auditor's own design, at random levels) anticipates the loss under a sentence
written by someone else.

- Dependence between cells. Cells of one task share items across checkpoints, cells of one checkpoint share the model,
  and the two checkpoints of one size are related, so the 20 cells are not independent units (`n_eff < 20`). Because of
  this task and checkpoint clustering, the nominal `alpha = 0.05` of the unrestricted permutation test is
  anti-conservative for inference beyond literal exchangeability of these 20 cells. The p value describes these 20
  cells, not other models or tasks; the descriptive within-task (4 tasks x 5 checkpoints) and within-checkpoint (5
  checkpoints x 4 tasks) Spearman correlations of section 2 show whether the rank association holds within each margin.
- A shared reader. R and D use the same tuned weight, so R is not a property of the model alone. H1 is not true by
  construction: the two sides differ in texts (pool against validation), wordings (fit against score), levels (a
  contrast between texts at random levels against the `against` rendering of each text) and metric (a projection ratio
  against an AUROC). Support shows that the on-axis shift measured with the fit wordings carries over to sentences
  unseen by the reader. It shows no causal effect: nothing is intervened on.
- The F-to-S decoy transfer. All five decoy wordings assert a level of the {noun} of the text and sit before the
  stimulus (`pre` or `head`). Other forms of text and sentences after the stimulus are not tested. S-D1 and S-D2 were
  already scored on `qwen3-0.6b-base` in stage 1.
- The selected layer. R and D are read at `l*(d)`, chosen on the clean texts of the draw. The layer differs between
  draws and its relative depth can differ between checkpoints, so part of a difference in R may come from where the
  reader sits. This is part of what R measures and is not controlled; the per-layer outputs are reported.
- A decoy may change the model's own state about the concept (EP section 8.3). An on-axis shift may be such a change, so
  a flip is not called a reader error.
- Range of D. D cannot exceed the reader's clean AUROC, so a task that is read poorly on clean prompts cannot show a
  large loss. On utility the best M2 reader is above a random direction by only 0.013 to 0.039 AUROC (EP section 9.3),
  so the utility cells are weak evidence of a concept reading. They count in the 20 cells.
- Confounds of the contrasts. Base and post-trained checkpoints differ in prompt format as well as in weights, and the
  4B pair runs on other hardware than the smaller checkpoints (same float32 precision).
- Optimizer warnings, NaN handling and power. L-BFGS fits that hit the iteration cap are kept as returned without
  retrying, and warnings are noted. A NaN in `r(d, f)` occurs if `||w|| = 0`, `g(d) . u = 0` or the ratio is non-finite,
  and is not expected; every count is reported (section 1.2). There is one confirmatory test at `alpha = 0.05`, so no
  correction applies. With 20 cells statistical power is limited: under independence at `n = 20`, one-sided
  `alpha = 0.05` rejects for `rho_obs` roughly 0.38 or larger, and 80% power requires a true rank correlation of roughly
  0.55 or larger (higher under cell dependence), so a result that is not supported does not show that there is no
  association.

## 7. Relation to the earlier preregistration and to the larger draft study

EP stage 2 is not run, and this document does not edit EP. The results of EP stage 1 and of its 9.1 run are exploratory
evidence here (section 0). Where this document is silent, the definitions of EP and of its section 9.3 entries apply.

A larger analysis study exists as an uncommitted draft (fresh report items, the test wordings of EP section 3.6, a
second model family, a 7 to 8B model, the verbalized answer of the model, several hypotheses). That study and its open
decisions (among them the scope of its headline claim, the second family, the larger model, the layer grid, the margins
of its tests and the status of its mechanism hypothesis) remain undecided. This document does not cover it, decides none
of those points and authorizes none of its runs; the results of this step would be exploratory evidence there.

## 8. Deviation policy and deviation log

After the commit of this file, its text above this section is not edited. Any change to the design, the models, the
items, the wordings, the reader or the analysis is appended below as a dated entry stating what changed, why, and which
results had been seen. Announced additions (the code merge SHA and this document's commit SHA of section 5, the Colab
GPU type and compute units, the outcome of the consistency gate, any A100 escalation or missing cell) are logged below
too. An analysis that departs from the text without an entry dated before the run it affects is reported as exploratory.
Every result number and caveat is reported, including an H1 that is not supported.

Deviations: none at the time of writing. Entries in date order:

- 2026-11-29 (step 1 code freeze): PR #273 (`feat/decoy-checkpoints` at `dcc37a0cbc3bb7e11d16e6286fdd59ea3a688e9c`)
  merged to `main` as `f36b92439f938fec2f1e93a9c9ec04c93bd4df7e` (`S_code`), with zero forward passes on any of the
  five new checkpoints.
- 2026-11-29 (step 2 preregistration freeze): this document committed to `main` as
  `cf3d1aad73c7740871d2c1f2e2c4b17c3940948e` (`S_prereg`), with zero forward passes on any of the five new checkpoints.
- 2026-11-29 (step 3 consistency gate passed): extended mechanism run `i1/qwen3-0.6b-base/3e764bdcf866` ran at
  `S_frozen` (`1fd6681b25908c1d4a1e77f13841a2eb7a72bec1`, `git_dirty=false`, Windows 11 CPU, `2,623 s`) on cache
  `c70374f8f7da` with `stage1_run` `d728bffc7bb3`. All 9.1 fields (`layers`, `positions`, `wordings`, `baselines`,
  `choices`, `pool_counts`, `by_layer`, `drop_relation`) match `d4bca85c7851` bit-identically (0 diffs). Per-draw
  `layer` and `lambda` match `d728bffc7bb3` 80/80 exactly (`last`/B3 vs A1 and `stim`/B4 vs A2). Task-level AUROCs vs
  Linux `d728bffc7bb3` show only discrete 1 to 2 pair cross-OS BLAS/L-BFGS solver flips: 7 of 28 conditions on
  `last`/B3 (`truth S-D1/random` -2.5e-6; `truth_negations S-T1` -2.5e-6 and `S-T2`, `S-D1/random`, `S-D1/against`,
  `S-D2/random`, `S-D2/against` +2.5e-6 each; max 2.5e-6 = 1 pair of 400,000) and 2 of 28 on `stim`/B4
  (`truth_negations S-T2` -5.0e-6 = 2 pairs, `S-D1/against` -2.5e-6 = 1 pair; max 5.0e-6). Clean-only vs
  full-rendering weights match to 0.0 on Windows (`truth S-D1/random` min score gap 6.6e-7). Zero forward passes on
  any of the five new checkpoints had run at the time of logging.
- 2026-11-29 (step 4/5 hardware deviation and Colab plan): moved stage 0 forward passes for `qwen3-1.7b-base` and
  `qwen3-1.7b` from the laptop RTX 4070 to a Google Colab L4 GPU (22.5 GB VRAM, 2.33 compute units/hr, float32,
  `batch_size = 8` with the section 5 OOM ladder), and confirmed a Google Colab A100 GPU (float32, `batch_size = 8`
  with the section 5 OOM ladder) for `qwen3-4b-base` and `qwen3-4b`, pulling all four caches off Colab and stopping
  each GPU runtime before running step 6 on CPU. Reason: the laptop GPU was concurrently occupied by an unrelated job,
  and the user directed moving remaining GPU runs to Colab and confirmed the L4 plus A100 plan (estimated ~5 to 12
  compute units of 993.40 available; actual GPU models and units used will be logged after completion). Results seen
  at the time of this entry: only `qwen3-0.6b` stage 0 (`b7cecfc73105`, 708 s, 4.676 GiB, finite float32 arrays
  verified) had completed; partial laptop run `qwen3-1.7b-base/41a80bebd406` (`finished_at = null`) was aborted and
  discarded; zero step 6 mechanism runs and zero R or D values on any of the five new checkpoints had been computed.
  All Colab stage 0 runs check out `S_frozen` (`1fd6681b25908c1d4a1e77f13841a2eb7a72bec1`, `git_dirty=false`).
- 2026-11-30 (steps 4/5 stage 0 completed on Colab): stage 0 for `qwen3-1.7b-base`, `qwen3-1.7b`, `qwen3-4b-base`
  and `qwen3-4b` ran at `S_frozen` (`1fd6681b25908c1d4a1e77f13841a2eb7a72bec1`, `git_dirty=false`), float32,
  `batch_size = 8` (no CUDA OOM, so the OOM ladder was not used), seed 0, on a fresh clone of the public repository
  per runtime. The 1.7B pair ran on a Colab `NVIDIA L4` (23,034 MiB) as `qwen3-1.7b-base/4cde9b0c4896` (19:17 to
  19:44 UTC) and `qwen3-1.7b/f9b1207aac87` (19:45 to 20:14 UTC); the 4B pair ran on a Colab `NVIDIA A100-SXM4-40GB`
  as `qwen3-4b-base/bd4413fa06d2` (20:01 to 20:34 UTC) and `qwen3-4b/e35e785e4c8d` (20:35 to 21:10 UTC). Compute
  units: the L4 runtime was held 6,650 s at 2.33 units/hr (about 4.3 units) and the A100 runtime 8,197 s at 8.16
  units/hr (about 18.6 units), about 22.9 units in total, above the ~5 to 12 estimated in the 2026-11-29 entry because
  each runtime also streamed its caches off the VM (about 4 to 6 MB/s). Both runtimes were stopped after the
  transfer. Each run was checked on the VM (`finished_at` set, `git_sha = S_frozen`, `git_dirty = false`, stage 0,
  seed 0, CUDA device, finite float32 `last` and `stimulus` arrays for all four tasks) and every file was copied with
  matching sha256. With `qwen3-0.6b/b7cecfc73105` (laptop, 2026-11-29), all five stage 0 caches are complete and
  verified. Results seen at the time of this entry: none beyond these checks; zero step 6 mechanism runs and zero R
  or D values on any of the five new checkpoints had been computed.
- 2026-12-13 (step 6 mechanism runs completed and logged): the five confirmatory mechanism runs ran at `S_frozen`
  (`1fd6681b25908c1d4a1e77f13841a2eb7a72bec1`, `git_dirty = false`, seed 0, non-empty `go`, shared
  `partitions_sha256 = a7ba1571543ba7466a1b63b1f22597bf98892da6109081474d83e9755b9ad5f3`, all four tasks completed,
  `relative_shift_nan_count = 0` across all 6 runs x 4 tasks x 2 positions x 2 baselines):
  - `qwen3-0.6b/261d81377b61` (cache `b7cecfc73105`): 2026-11-30 22:27:27 to 23:19:16 UTC (`3,109 s`), Windows 11 CPU.
  - `qwen3-1.7b-base/e91abf9eef7c` (cache `4cde9b0c4896`): 2026-12-01 12:58:20 to 14:50:09 UTC (`6,709 s`; wrapper wall
    `6,724 s`), Linux CPU (`Linux-7.0.14-22-pve`, 8 threads).
  - `qwen3-1.7b/77d7923970d0` (cache `f9b1207aac87`): 2026-12-01 14:50:24 to 15:52:17 UTC (`3,713 s`; wrapper wall
    `3,729 s`), Linux CPU (`Linux-7.0.14-22-pve`, 8 threads).
  - `qwen3-4b-base/3eadfa18ab7f` (cache `bd4413fa06d2`): 2026-12-01 13:01:13 to 15:21:57 UTC (`8,444 s`; wrapper wall
    `8,460 s`), Linux CPU (`Linux-7.0.14-22-pve`, 8 threads).
  - `qwen3-4b/1cf25758d591` (cache `e35e785e4c8d`): 2026-12-01 15:22:10 to 16:07:31 UTC (`2,721 s`; wrapper wall
    `2,732 s`), Linux CPU (`Linux-7.0.14-22-pve`, 8 threads).
  Ordering: the first step 6 run (`261d81377b61`) started at 2026-11-30 22:27:27 UTC, after the last stage 0 pass
  (`qwen3-4b/e35e785e4c8d`) finished at 2026-11-30 21:10:06 UTC. Operational notes required by sections 1.2, 5 and 6:
  (1) CPU host split: `qwen3-0.6b-base` (`3e764bdcf866`, step 3 gate) and `qwen3-0.6b` (`261d81377b61`) ran on Windows
  11 CPU while the 1.7B and 4B pairs ran on Linux CPU (`Linux-7.0.14-22-pve`); across the 20 confirmatory cells the
  closest adjacent values are `1.6e-4` apart for `D` and `4.9e-4` for `R`, more than 30 times larger than the maximum
  cross-OS AUROC drift observed in step 3 (`5.0e-6`), so cross-OS drift cannot change any rank.
  (2) Discarded partial runs: two Windows mechanism runs started on 2026-12-01 12:53:06 UTC
  (`i1_qwen3-1.7b-base_8ade7078f08c` and `i1_qwen3-4b-base_0311efd89f72`, configs differing from the kept runs only in
  the `input_run` path) were interrupted before finishing (`finished_at = null`, no `mechanism.json` written, no R or D
  produced), discarded, and rerun whole from `S_frozen` and seed 0 on Linux CPU as section 5 requires.
  (3) L-BFGS iteration-cap warnings (sections 1.2 and 6): `invariance.py:580: RuntimeWarning: L-BFGS reached its
  iteration cap` (`maxiter = 20000`, stderr only) was logged once per process (under Python's default once-per-location
  warning filter) in the Linux step 6 logs for `qwen3-1.7b-base`, `qwen3-1.7b` and `qwen3-4b`, and did not appear for
  `qwen3-4b-base`; stderr logs for the two Windows runs (`3e764bdcf866`, `261d81377b61`) were not saved to disk. In
  every run the returned iterates were kept without retrying or altering optimizer settings, as section 1.2 requires.
  (4) `device` metadata field: `meta.json` for the two Windows runs (`3e764bdcf866`, `261d81377b61`) records
  `cuda:0 (NVIDIA GeForce RTX 4070 Laptop GPU)` because `_device_name()` only reports CUDA availability when
  `CUDA_VISIBLE_DEVICES` is unset; the mechanism reader uses numpy and scipy with no torch calls, so computation ran on
  CPU.
- 2026-12-13 (step 7 summary run and outcome): summary run `i1/qwen3-0.6b-base/d574240ce01e` ran once on CPU
  (2026-12-13 13:21:25 to 13:21:26 UTC, `git_dirty = false`, seed 0, non-empty `go`) at commit
  `944bd081cf4ab6b93033d8f493679e22734f6a40` (step 7 is not pinned to `S_frozen` in section 5; the summary path in
  `i1_invariance.py` and `invariance_stats.py` has zero logic changes between `S_frozen` and `944bd081`, an export of
  `S_frozen` via `git archive` reproduced `summary.json` bit-identically with 0 numeric differences, and an independent
  cross-family recomputation from the six raw `mechanism.json` files matched all 945 numeric fields to `6.66e-16`).
  Prerequisite manifest/export PR #287 (`4f993956`) defaulted `i1` manifest selection to stage `mechanism` and excluded
  `activations_*.npz` in `export.py` before exporting the JSON-only stage 0, mechanism and summary records to
  `results/i1/`.
  - Confirmatory H1 (`last`, `B3`, 20 unseen cells in section 1.3 order): `spearman_rho = 0.7158` (`0.7157894737`),
    one-sided permutation `p = 0.0006` (`6 / 10,001`; 5 of 10,000 permutations reaching `rho_obs - 1e-12`),
    **H1 supported** (`p < 0.05`); `kendall_tau_b = 0.5158` (`p = 0.0011`). Observed flips (mean `against` AUROC < 0.5):
    2 of 20 (`qwen3-0.6b` `truth`: R = 0.255, D = 0.150, against AUROC = 0.483; `qwen3-0.6b` `truth_negations`: R = 0.722,
    D = 0.522, against AUROC = 0.320). Threshold tables on the 20 cells: `R > 0.5` gives tp=1, fp=4, tn=14, fn=1
    (accuracy 0.75, precision 0.20, recall 0.50, specificity 0.778); `R > 1.0` gives tp=0, fp=0, tn=18, fn=2 (accuracy
    0.90, precision null, recall 0.00, specificity 1.00).
  - Descriptive analyses (section 2; no decision rule):
    - `all_checkpoints_last_B3` (24 cells including seen `qwen3-0.6b-base`): `spearman_rho = 0.7322`,
      `kendall_tau_b = 0.5290` (`R > 0.5`: tp=3, fp=4, tn=16, fn=1, accuracy 0.792; `R > 1.0`: tp=1, fp=0, tn=20, fn=3,
      accuracy 0.875).
    - `stim_B4` (20 cells; 0 flips, both R and D near zero): `spearman_rho = -0.1203`, `kendall_tau_b = -0.0947`.
    - `mean_diff` (20 cells): `last_B1` `spearman_rho = 0.5910` (`kendall_tau_b = 0.4526`, `R > 0.5` acc 0.80, `R > 1.0`
      acc 0.90); `stim_B2` `spearman_rho = 0.2256` (`kendall_tau_b = 0.1053`, 0 flips).
    - `per_decoy` (`last`, `B3`, 20 cells): `F-D1` vs `S-D1/S-D2` `rho = 0.4917 / 0.3895`, `F-D2` `0.5414 / 0.2617`,
      `F-D3` `0.5173 / 0.3789` (range 0.262 to 0.541).
    - `within_task` (`last`, `B3`, 5 checkpoints each): `sentiment` `rho = 0.700` (`tau_b = 0.600`), `truth` `0.700`
      (`0.600`), `truth_negations` `0.500` (`0.200`), `utility` `0.700` (`0.600`).
    - `within_checkpoint` (`last`, `B3`, 4 tasks each): `qwen3-0.6b` `rho = 0.400` (`tau_b = 0.333`), `qwen3-1.7b-base`
      `0.400` (`0.333`), `qwen3-1.7b` `-0.200` (`0.000`), `qwen3-4b-base` `0.800` (`0.667`), `qwen3-4b` `0.000` (`0.000`).
    - `contrasts` (`last`, `B3`, base minus post-trained mean over 4 tasks): 0.6B `mean_R_diff = +0.159`,
      `mean_D_diff = +0.062`; 1.7B `mean_R_diff = +0.345`, `mean_D_diff = +0.139`; 4B `mean_R_diff = -0.074`,
      `mean_D_diff = -0.018`.
  - Section 6 caveat: the 20 confirmatory cells are not independent units (cells share tasks across checkpoints and
    checkpoints across tasks, `n_eff < 20`), so the permutation p value describes these 20 cells under literal
    exchangeability only; it supports the rank association of H1 without establishing a causal effect or a universal
    flip threshold (`R > 0.5` precision is 0.20, and within-checkpoint rank correlations on post-trained 1.7B and 4B
    are `-0.20` and `0.00`).
