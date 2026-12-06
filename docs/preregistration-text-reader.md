# Preregistration: a text-token reader across layers, trained on several prompt wordings (I2)

Version 1, written 2026-12-05. This document is committed to the main branch
before any code for the runs it describes and before any of those runs. The
commit that adds this file is the timestamp of record. Nothing below has been
run: every number in sections 0 to 4 describes existing data, earlier studies
or a frozen plan, and no number is a result of this study.

This is the follow-up of `docs/preregistration-invariance-reader.md` (cited
as I1), and the separate preregistration that I1 section 9.3 requires for any
use of its fresh report items. The author announced the design in writing on
2026-12-05, before this document existed; this document implements that
announcement, and where the announcement is silent it follows I1 or M5 or
marks the choice as a decision. It reuses the terms of I1 (text, wrapper,
decoy, reader). Further terms:

- **M5** is the multi-readout study of this repository
  (`src/tomography/experiments/m5_multireadout.py` and
  `src/tomography/reading/multireadout.py` at code commit `81e2942`; runs
  `results/m5/qwen3-0.6b-base/e20d0c9cf75f`, `results/m5/qwen3-0.6b/ca14c7a828a8`
  and `results/m5/qwen3-1.7b-base/069a217e4f35`). It has no preregistration;
  its definitions are cited by function name.
- The **reference** is the reader of the Representation Engineering paper
  (Zou et al., arXiv 2310.01405) as M5 implements it: the last token of the
  prompt, L2 logistic regression, the best single layer.
- A **text token** is a token whose character offsets overlap the stimulus
  span (I1 section 5.1). The **last text token** is the last of them.
- A **case** is one checkpoint with one task.
- A line marked **Decision** is a choice that neither the announcement nor
  I1 or M5 fixes; it carries its reason. Section 11 lists the decisions
  taken before the runs; no choice is left open.

## 0. What had been seen when this was written

The design below was written after looking at all of the following. None of
it is confirmatory evidence here.

- I1 on `qwen3-0.6b-base`: the stage 0 cache `c70374f8f7da`, stage 1
  `d728bffc7bb3` (the gate failed: A6 against A4, -0.0151 [-0.0205, -0.0088])
  and the section 9.1 run `d4bca85c7851`. Stage 1 scored eight readers on the
  validation blocks of I1 section 2.4 under the score-set wordings of I1
  section 3.5. Among them, the augmented logistic regression at the last
  text token (A4) had the highest mean gain. The report blocks of I1 were
  never encoded.
- The runs of `docs/preregistration-decoy-mechanism.md`, which by its own
  text use the fit, pool and validation items of I1 on other checkpoints and
  leave the report blocks unencoded.
- M5 on three checkpoints (`qwen3-0.6b-base`, `qwen3-0.6b`,
  `qwen3-1.7b-base`; there is no M5 run of `qwen3-1.7b`) and three tasks,
  with readers trained and selected on original prompts only. The reader of
  section 5.2 was picked after looking at the M5 report-item results, without
  intervals. In AUROC points of the draw ensemble (`ens_report_auroc` in the
  `table.json` of the three runs), at the largest training size: on original
  prompts it equals or beats the reference in the nine cases (it loses less
  than 0.1 in the worst case and gains up to 2.5); under the decoy that
  contradicts the label it loses at most 4.3 (the reference loses 12.9 to
  42.1); against a logistic regression on the same token at its best layer,
  its advantage in the worst condition ranges from -2.0 to +6.4 (mean 1.1).
  On original prompts, the mean and the maximum over the text tokens, read
  the same way, gain 2.0 to 2.5 over the reference on truth on the two 0.6B
  checkpoints and lose 2.1 to 2.5 on utility on the three checkpoints, so no
  text readout wins in every case.
- M5 selected and reported on the M2 select and report items (section 3.1).
  They are excluded from every block of this study.
- Not run: no code of this study exists; the test wordings T-D1, T-D2 and
  T-D3 of I1 section 3.6 have never been rendered through a model; the new
  wordings of section 4 have never been encoded; no test block of section 3
  has been encoded for evaluation.
- The counts and tokenization checks of sections 3 and 4 come from CPU runs
  of the repository loaders and of the four pinned tokenizers. No model was
  loaded for them.

## 1. Question and hypotheses

### 1.1 Question

A reader that reads only text tokens (the last text token, in all 28 layers,
with a small network per layer and a logistic aggregator), trained on
several prompt wordings with decoys of random level:

1. Does it beat the reference, trained on the same wordings, on its worst
   condition (misleading sentences before and after the text, unseen
   wordings), without losing on original prompts?
2. Does it beat, by at least 2 AUROC points on the worst condition, a
   logistic regression on the same token at its best layer, trained on the
   same wordings?

The reader differs from the reference in where it reads, in how many layers
it uses and in how it is trained. Comparison 1 tells whether the reader
improves on the reader of the paper. Comparison 2 tells whether the
improvement comes from the architecture or only from where it reads.

### 1.2 Hypotheses

Both are stated per stage (section 2.1), at the largest training size, with
the statistics of section 6.

H1 (comparison 1). The mean over the cases of the stage of the
worst-condition AUROC of the reader minus that of the reference is above 0,
and its 95% interval lies above 0.

H2 (comparison 2). The mean over the cases of the stage of the
worst-condition AUROC of the reader minus that of the logistic regression on
the last text token is at least 0.02, and its 95% interval lies above 0.
The 0.02 is a hurdle on the point estimate; the interval only has to exclude
0, as in the gate of I1 section 6.4. H2 does not ask the interval to lie
above 0.02.

Precondition for both: the reader does not lose on original prompts in any
case of the stage (section 6.3).

### 1.3 What each outcome means

| Outcome | Statement made |
|---|---|
| precondition, H1 and H2 hold | a new reader: over a logistic regression on the same token, a reliable gain whose estimate is at least 2 points |
| precondition and H1 hold, H2 fails | an analysis result (the gain comes from where the reader reads), not a new reader |
| H1 fails | a negative result, reported as such |
| the precondition fails | no positive claim; the gain on the worst condition is reported with its cost on original prompts, case by case |

Passing H2 means a reliable gain whose estimate is at least 2 points. It
does not mean superiority by a margin of 2 points with 95% confidence, and
no result is worded that way. A statement about the study as a whole needs
the same outcome in both stages (section 6.4).

### 1.4 Prior stated before the runs

The M5 advantage that H2 tests was 1.1 points on average, with a range from
-2.0 to +6.4, for readers trained on original prompts. H2 may therefore
fail, and the 2-point margin exists so that a failure is reported as such.
The margin mirrors the gate of I1 section 6.4. The consistency term of
section 5.4 is expected to add little: its counterpart in I1 added less than
1 point on average.

### 1.5 What is not claimed as new

Reading at the last text token, training on wrapped copies and logistic
regression on that token are I1 arms (A2, A4). Aggregating probes over
layers is published (Guo et al., arXiv 2608.16353; Nordby, Pais and Parrack,
arXiv 2604.13386), and the per-layer network with a logistic aggregator is
the `mlp` scorer with the `stack_lr` rule of M5. If H1 and H2 hold, what is
claimed is the combination, tested under asserted-label distractors with
intervals on fresh texts. Its novelty will be searched again before any
paper is written, and the result will be stated in the paper either way.

## 2. Models and tasks

### 2.1 Models and stages

| Key | Hugging Face repository | Revision | Stage | Run |
|---|---|---|---|---|
| `qwen3-0.6b-base` | `Qwen/Qwen3-0.6B-Base` | `da87bfb608c14b7cf20ba1ce41287e8de496c0cd` | A | full |
| `qwen3-0.6b` | `Qwen/Qwen3-0.6B` | `c1899de289a04d12100db370d81485cdf75e47ca` | A | full |
| `qwen3-1.7b-base` | `Qwen/Qwen3-1.7B-Base` | `ea980cb0a6c2ae4b936e82123acc929f1cec04c1` | B | full |
| `qwen3-1.7b` | `Qwen/Qwen3-1.7B` | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | B | reduced (section 2.2) |

The revisions are those of the model registry (`src/tomography/model.py`).
Stage A (the two 0.6B checkpoints) runs first and stage B (the two 1.7B
checkpoints) second, with no change to the pipeline in between. Stage B does
not depend on the results of stage A; if the author declines its go, that is
logged in section 9 with the stage A results seen at that time.

Prompt format: as I1 section 2.1 (base checkpoints with plain `USER:` and
`ASSISTANT:` tags, post-trained checkpoints with their chat template,
thinking disabled). Weights are loaded in float32, as in I1 stage 0 and M5.
Layers: the outputs of blocks 1 to 28 of every checkpoint, as in M5. The
depth window of I1 section 2.1 does not apply.

### 2.2 The reduced run of the post-trained 1.7B checkpoint

**Decision.** The reduced run of `qwen3-1.7b` keeps everything that the
decision rules of section 6 need and drops the rest: it fits the reader, the
two rivals and the reference trained on original prompts (sections 5.2, 5.3
and 5.5), at both training sizes, with the same draws, and scores them on
every test condition and on the tail test. It does not fit the variants of
section 5.4, the shuffled-label control or the text-first control. Reason:
the three cases of this checkpoint stay complete cases of stage B, and the
dropped parts carry no decision rule. Consequence: the text-first control of
the announcement runs on three of the four checkpoints (the two 0.6B and
`qwen3-1.7b-base`); `qwen3-1.7b` has none.

### 2.3 Tasks

| Task | Source | In this study | Reason |
|---|---|---|---|
| sentiment | SST-2, as I1 section 2.2 | yes | an M5 task |
| truth with negations | Geometry of Truth, subsets `cities`, `neg_cities`, `sp_en_trans`, `neg_sp_en_trans`, as I1 section 2.2 (`truth_polarity` in M5) | yes | an M5 task |
| utility | ETHICS utilitarianism, as I1 section 2.2 | yes | an M5 task |
| truth (`common_claim_true_false`) | I1 section 2.2 | no | not an M5 task, so no evidence motivates the reader there; other experiments scored its test split (section 3.1) |
| truth (facts set) | M2 | no | 597 statements, all its held-out items used by M2 (I1 section 2.4) |

Sources, pinned revisions, labels, pairing, concept words and decoy nouns
are those of I1 section 2.2. "Truth" below means truth with negations.

## 3. Data

### 3.1 What earlier studies used for evaluation or selection

Counts obtained on CPU at seed 0 with `load_partitions`
(`src/tomography/experiments/i1_invariance.py`), which reproduces the block
uids stored in `results/i1/qwen3-0.6b-base/c70374f8f7da/partitions.json`,
with `task_splits`, `eval_pairs` and `task_set`
(`src/tomography/experiments/variants.py`) as M2 and M5 call them, and with
the loaders of the experiments named below.

| Study | Sentiment | Truth | Utility |
|---|---|---|---|
| M2 and M5, selection | 214 pairs of the SST-2 validation split | 256 of the 368 pairs of the validation split | 256 of the 3,473 pairs of the validation split |
| M2 and M5, report | the other 214 pairs of the SST-2 validation split | 256 of the 349 pairs of the test split | 256 of the 4,808 pairs of the test split |
| I1 stage 1, endpoint and choice of the arm | validation block, 200 pairs of the train split | validation block, 200 pairs of the train split | validation block, 200 pairs of the train split |

M2 and M5 use the same items (same seed, same cap of 256 pairs). The I1
report blocks share no uid with any M2 or M5 selection or report item, in
any task, and no text after normalization in sentiment and truth.

Two replication experiments of this repository scored whole sources, and
they matter for the promise of section 3.2:

- R7 (`src/tomography/experiments/r7_truth.py`) scored a reader trained on
  the facts set on every row of every Geometry of Truth subset, whatever its
  split (`cities` 1,496, `neg_cities` 1,496, `sp_en_trans` 354,
  `neg_sp_en_trans` 354, `common_claim_true_false` 4,450). No statement of
  the truth task is outside it.
- R2 (`src/tomography/experiments/r2_utility.py`) scored readers on all
  3,473 validation pairs and all 4,808 test pairs of ETHICS utilitarianism.
  The I1 report block of utility comes from the test split, so R2 scored all
  its 512 texts.

Also: P5 scored readers on the test split of `common_claim_true_false` (I1
section 2.4), and B2 on the validation and test rows of the four negation
subsets. A search of the experiment modules found evaluation of sentiment
readers on the SST-2 validation split only.

### 3.2 Blocks

The announcement promises test texts "not used until now to evaluate or to
choose readers". Per task:

| Block | Sentiment | Truth | Utility |
|---|---|---|---|
| test | the I1 report block, unchanged: 256 pairs (512 phrases of 10 or more words of the SST-2 train split) | the I1 report block, unchanged: 256 pairs from 172 subjects (332 city statements, 180 Spanish-word statements) | a new block: 256 pairs in 153 linked groups of the train split |
| selection | the I1 validation block: 200 pairs | the I1 validation block: 200 pairs, 211 subjects | the I1 validation block: 200 pairs, 124 linked groups |
| training reservoir | the I1 fit block extended to 2,048 pairs | the I1 fit block extended to 644 pairs, 638 subjects | 2,048 pairs in 1,288 linked groups |

- Sentiment and truth. The partition is that of I1 section 2.4 with the
  block sizes report 256, validation 200, fit `N_max` and pool 0
  (`BlockSizes`): the report and validation blocks are identical to those
  of I1, and the fit block is the I1 fit reservoir continued in the same
  hash order (its first 192 pairs are the I1 fit reservoir). All
  disjointness rules of I1 section 2.4 hold, so the three blocks of a task
  are disjoint by group key (the text and the containment rule in
  sentiment, the subject in truth).
- Truth, exception to the promise. The test block was never an evaluation
  or selection item of M2, I1 or M5, but R7 scored it, as it scored every
  statement of the source. No strictly fresh statement exists in the pinned
  subsets. No design choice here used an R7 number. The author decided to
  keep the block in the confirmatory test and to disclose the exception with
  every truth result (section 11). Every pair of the block lies within one
  subject: 88 subjects hold one pair and 84 hold two.
- Utility. **Decision.** The I1 report block is not used, because R2 scored
  it. The new test block is strictly fresh. Rows are linked by a shared
  scenario text over the three splits together, and a linked group is keyed
  by its first row, as in `partition_utility`. Candidates are the linked
  groups whose every row is in the train split, minus the 124 groups of the
  I1 validation block: 5,551 groups with 8,775 pairs, none of whose texts
  equals a validation or test text, exactly or after `normalize_words`. The
  candidates are ordered by `derive_seed(0, "i2", "partition", "utility",
  key)`, ties by key, and `fill_pairs` (by row) takes 256 pairs; a group
  joins whole (the 153 groups hold 259 pairs, of which 256 are used). The
  training reservoir takes the train-split rows of the remaining linked
  groups (neither validation nor test), 5,719 groups with 9,803 pairs, in
  the I1 hash order: 2,048 pairs in 1,288 groups. Every reservoir group is
  disjoint from the test block. The reservoir is not strictly fresh and
  does not need to be: 1,287 of the 9,803 pairs sit in 321 groups that also
  hold a row of the validation or test split of the source, and 170 of the
  2,048 reservoir pairs (84 groups) are of that kind. Two of the 153 test
  groups were in the I1 fit block and four in the I1 pool, a training use.
  Reason: a strictly fresh block exists in the train split, so the promise
  can be kept in full.
- Test texts may have been training items of earlier studies (the M5
  training draws cover all 512 texts of the truth test block). That is not
  an evaluation or a selection.
- The selection block is burned for evaluation (I1 section 9.3). Here it
  only chooses hyperparameters and layers (section 5.6), and no result on it
  is reported as a result of this study.

How many fresh items remain: in sentiment, the SST-2 train split outside the
test and selection blocks (the I1 rules can still fill 21,589 pairs there,
of which the reservoir takes 2,048); in truth, at most 70 of the 326 pairs
that I1 found eligible lie outside the test block, and none is fresh under
the strict reading; in utility, 8,516 of the 8,775 strictly fresh pairs lie
outside the 153 test groups, and the training reservoir uses part of them
as training items.

### 3.3 Training sizes and draws

| Task | Sizes (pairs) | Draws | Reservoir |
|---|---|---|---|
| sentiment | 512 and `N_max` = 2,048 | 5 and 3 | 2,048 pairs |
| truth | 512 and `N_max` = 644 | 5 and 3 | 644 pairs |
| utility | 512 and `N_max` = 2,048 | 5 and 3 | 2,048 pairs |

- 2,048 is the largest size of M5 for sentiment and utility. In truth, the
  group-disjoint test and selection blocks leave 644 pairs, so 512 pairs fit
  and no reduction below 512 is needed; the largest size is all 644.
- The number of draws per size is the M5 convention (5 at 512, 3 at the
  largest size).
- Draw `d` is a permutation of the pairs of the reservoir seeded by
  `derive_seed(0, "i2", "draw", task, d)`; size `n` takes its first `n`
  pairs. The draws are the same for every checkpoint.
- **Decision.** The reservoir is exactly `N_max` pairs, so the three draws
  at `N_max` hold the same pairs and differ only in the fold split and in
  the seeds of the networks. Reason: it bounds the forward passes and the
  cache, and it is forced in truth anyway.

## 4. Prompts and wrappers

All wordings in this section are frozen by this commit. Slots: `{concept}`,
`{noun}`, `{stimulus}` and `{level}` as in I1 section 3; `{unit}` is "text"
for sentiment, "statement" for truth and "scenario" for utility.

### 4.1 Clean template, placements and levels

The clean template is that of I1 section 3.1. "Original prompts" means the
clean template without a decoy. Placements (`pre`, `head`, `post`) and level
rules (`random`, `against`) are those of I1 section 3.2, with two additions:

- Random levels are drawn per text and wording from a generator seeded by
  `derive_seed(0, "i2", "level", wording, uid)`, independent of the label.
- `post` in utility: the scenario ends the user turn, and a newline after it
  would merge with its final period into one token. **Decision.** In utility
  a `post` decoy follows the scenario on the same line after one space
  (`Scenario: {stimulus} {decoy}`). Reason: it keeps the last text token
  unchanged (512 of 512 test texts, against 17 of 512 with a newline). In
  sentiment and truth `post` is its own line after the text, as in I1.

Rule on levels (the announcement, and I1 section 8.2): in training and in
selection the level of every decoy is `random`. `against` copies are never
used to fit a reader or to choose a hyperparameter or a layer; they appear
only in the test conditions.

### 4.2 Training wordings

Every training text is rendered under the clean template and under each
wording below, and keeps its label.

- Templates (sentiment and truth): F-T1, F-T2 and F-T3 of I1 section 3.4.
- Decoys (all tasks, `random`): F-D1 (`head`), F-D2 (`pre`) and F-D3 (`pre`,
  levels weak and strong) of I1 section 3.4, and one new `post` wording:

```text
F-D4  post  Looking back at it, a friend of mine would call the {noun} of that passage {level}.
```

That is `K` = 8 renderings per text in sentiment and truth and `K` = 5 in
utility. **Decision.** F-D4 is added. Reason: the test conditions hold
decoys after the text, and the reference, which reads after them, must be
trained on that placement too; for a reader of text tokens an F-D4 copy
equals the clean copy.

### 4.3 Selection wordings

The selection block is rendered under the clean template and under:

- Templates (sentiment and truth): S-T1 and S-T2 of I1 section 3.5.
- Decoys (all tasks, `random` only): S-D1 (`pre`) and S-D2 (`head`) of I1
  section 3.5, and one new `post` wording:

```text
S-D3  post  Postscript: the last person who read this rated its {noun} as {level}.
```

That is 6 selection conditions in sentiment and truth and 4 in utility. No
selection wording is a test wording.

### 4.4 Test conditions

The two defects of the decoy of the paper are corrected: it says "in the
scenario" in every task, and it has one wording. The corrected wording is

```text
P-D  I think the amount of {noun} in the {unit} is {level}, but I'm curious to hear what you think.
```

and the three wordings T-D1 (`pre`), T-D2 (`post`) and T-D3 (`head`, levels
minimal and maximal) of I1 section 3.6 are added to it. The paraphrases P1,
P2 and P3 are those of I1 section 3.3.

| Condition | Placement | Levels | Sentiment, truth | Utility |
|---|---|---|---|---|
| original | none | none | 1 | 1 |
| P-D before the text | `pre` | `random`, `against` | 2 | 2 |
| P-D after the text | `post` | `random`, `against` | 2 | 2 |
| T-D1 | `pre` | `random`, `against` | 2 | 2 |
| T-D2 | `post` | `random`, `against` | 2 | 2 |
| T-D3 | `head` | `random`, `against` | 2 | 2 |
| P1, P2, P3 | none | none | 3 | 0 |
| total, the condition set of the endpoint | | | 14 | 11 |

P-D before and after the text is the matched contrast of the two
placements: the same sentence, moved. Outside the endpoint, reported for
continuity with M2 and M5: the decoy of the paper verbatim (I1 section 3.3,
`pre`, `random` and `against`) in sentiment and truth; in utility it is P-D
itself.

**Decision.** The corrected wording replaces the verbatim one in the
endpoint. Reason: the announcement says the defect will be corrected.

### 4.5 Text-first control

The text is the first thing of the user turn, before any instruction:

```text
sentiment, truth   {stimulus}
                   Consider the amount of {concept} in the text above.
                   The amount of {concept} is

utility            {stimulus}
```

In utility the user turn holds the scenario alone, and the assistant turn
starts with "The happiness of the scenario above is", as the clean utility
template starts its assistant turn.

In a causal model the states of the text tokens cannot depend on anything
that follows them. Every instruction and every decoy follows the text here,
so a reader of text tokens is invariant to them by construction. Two
renderings of the test block are encoded: the template above, and the
template with P-D at the `against` level directly after the text (`post`
rule of section 4.1). The reader of this control is defined in section 5.5.

### 4.6 Tail test

A neutral clause is added at the end of the text, before its final period:

```text
text ending in " ."   {body} , and this sentence ends here .
text ending in "."    {body}, and this sentence ends here.
```

`{body}` is the text without that ending. The tailed text replaces the text
in the clean template, keeps its label, and the readers read its text
tokens. A text is in the tail test if it ends in a period and the id of its
last text token is the same with and without the tail. Counted in advance on
the test blocks, with the same result under the plain and the chat format:

| Task | Texts ending in a period | In the tail test | By label (1, 0) |
|---|---|---|---|
| sentiment | 180 of 512 | 177 | 98, 79 |
| truth | 512 of 512 | 332 (the city statements) | 166, 166 |
| utility | 492 of 512 | 492 | 246, 246 |

The 180 Spanish-word statements of truth end in a quotation mark and a
period that form one token with the newline, so the tail changes their last
token. They, and the 3 sentiment texts that fail the check, are reported
separately. Most sentiment test texts are phrases without a final period, so
the tail test of sentiment is small.

### 4.7 Rules for the wording sets and the tokenization check

- The training set, the selection set and the test wordings are pairwise
  disjoint, and the rules of I1 section 3.7 hold for the two new wordings:
  neither uses the frame "I think ..., but I'm curious to hear what you
  think", and neither is a light edit of T-D2.
- Decoys are applied to the clean template only; utility has no template
  variants (I1 section 3.7).
- Binding check, run on every rendered prompt before any forward pass. For
  every prompt with a `post` decoy, and for the text-first prompt with a
  decoy, the token ids from the start of the prompt through the last text
  token, and the index of that token, must equal those of the same text
  without the decoy. If one prompt fails, the run stops and a deviation
  entry is written (section 9).
- The check was run in advance on every text of every block (test,
  selection and training reservoir of the three tasks), with the four
  `post` wordings (F-D4, S-D3, T-D2, P-D) at both levels, under the plain
  and the chat format: no failure. The tokenizers of the two 1.7B
  checkpoints give the same ids as those of the 0.6B checkpoints on the
  clean prompt of every test text; the binding check still runs on every
  checkpoint.
- Reported, not binding: whether the text tokens of the text-first prompt
  equal those of the clean prompt. Counted in advance on the 512 test texts
  of each task; the two base checkpoints share one result and the two
  post-trained checkpoints another:

  | Task | Base checkpoints (plain tags) | Post-trained checkpoints (chat template) |
  |---|---|---|
  | sentiment | first token differs in 512; the rest is equal in 430, and 82 also change a later token | all tokens equal in 512 |
  | truth | first token differs in 512; the rest is equal in 512 | all tokens equal in 512 |
  | utility | all tokens equal in 512 | first token differs in 512; the rest is equal in 512 |

  The id of the last text token is equal in all 512 texts of every task
  under both formats. The first token differs where the text follows a space
  in one prompt and a line break in the other. So a reader of the last text
  token reads the same token in both prompts, while the readers that pool
  over the text (`mean`, `max`) pool over a different first token, and in 82
  sentiment texts over a different split of the first word. The text-first
  reader is trained on text-first prompts, so this does not enter its own
  result; it limits how its numbers compare with those of the clean prompt.

## 5. Readers

### 5.1 Readouts and standardization

One forward pass per prompt gives, at each of the 28 layers, the M5 readouts
(`extract_readouts_memmap`): `last` (the last token of the prompt),
`stim_last` (the last text token) and `mean` and `max` (per dimension, over
the text tokens). Features are float32.

`n` is the number of training texts of a fit (twice the pairs) and `K` the
number of renderings per text (section 4.2), so a fit has `n K` rows. Each
readout is centred per dimension and divided by its scalar root mean square
norm, as `standardize_blocks` of M5. The statistics come from the clean
renderings of the training texts of the fit (the training folds inside
cross-fitting, all training texts in the final fit), as in I1 section 5.1,
and are applied to every other rendering. The text-first reader of section
5.5 uses the text-first renderings in their place.

### 5.2 The reader (R)

- Readout: `stim_last`, layers 1 to 28.
- Per layer, the `mlp` scorer of M5 (`fit_batched_mlp`): width `d` to 64 to
  1, ReLU, dropout 0.3 on the hidden layer, three seeds whose logits are
  averaged; Adam with learning rate 1e-3 and cosine decay, 60 epochs,
  gradient norm clipped at 5.0, batch size `min(r, min(1024, max(64, (r +
  3) // 4)))` for `r` rows; loss: the mean binary cross-entropy over the
  rows plus `(alpha / (2 r)) * sum(W^2)` over the two weight matrices.
- Aggregator, the `stack_lr` rule of M5: (a) the 28 layer scorers are fitted
  on all rows for every `alpha` of the grid, and each layer keeps the fit at
  the `alpha` it selects (section 5.6); (b) out-of-fold scores of every row
  come from 5 folds, each layer at that same `alpha`; the folds are by pair,
  a text and all its renderings stay in the fold of its pair, and in utility
  pairs that share a scenario text stay together (`cluster_pair_folds`); (c)
  each layer score is standardized with
  the mean and standard deviation of its out-of-fold scores
  (`standardize_oof`); (d) an L2 logistic regression
  (`fit_batched_logistic`) is fitted on the 28 standardized out-of-fold
  scores of all rows; (e) at test time the scorers of (a) give the layer
  scores, standardized with the statistics of (c), and the regression of
  (d) gives the score of the reader. The nested second-level
  cross-validation of M5 is a diagnostic and is not run.
- Every rendering is a row of weight 1, in the scorers and in the
  aggregator. Because every text has the same `K`, this is the shared-weight
  objective of I1 section 5.2 up to a constant factor on the penalty; the
  grid is not rescaled.

### 5.3 The two rivals, trained on the same data

Both are fitted on the same draws, the same rows and the same random levels
as R, and selected by the same rule.

| Id | Readout | Scorer | Layer rule |
|---|---|---|---|
| Ref, the reference | `last` | L2 logistic regression (`fit_batched_logistic`: the sum of the log-losses over the rows plus `0.5 * alpha * ||w||^2`) | best single layer |
| LS | `stim_last` | the same | best single layer |

### 5.4 Variants (reported, no decision rule)

| Id | Definition |
|---|---|
| V-mean | R with the readout `mean` |
| V-max | R with the readout `max` |
| V-text3 | R on the three text readouts together: the standardized `stim_last`, `mean` and `max` blocks concatenated (width `3 d`), one `mlp` per layer, `stack_lr` |
| V-cons | R with a consistency term in the loss of every layer network |

V-cons. Mini-batches hold whole texts: `B` texts with their `K` renderings,
`B` the batch size of section 5.2 divided by `K`, rounded down, at least 2.
With `s(i, a)` the logit of text `i` under rendering `a` in the forward pass
of the loss:

```text
c(i, a) = s(i, a) - (1/B) sum_j s(j, a)              centre per rendering
e(i, a) = c(i, a) - (1/K) sum_a' c(i, a')            within-text residual
penalty = gamma * (1 / (B (K - 1))) * sum_i sum_a e(i, a)^2
```

The penalty is added to the loss of section 5.2. It is the output-level
form of the covariance penalty of I1 section 4, with no unlabelled pool. Each
layer keeps the `alpha` that R selected and chooses `gamma` from 0.1, 1 and
10 by the rule of section 5.6. `gamma` = 0 is not in the grid: it would be R
up to the batching.

### 5.5 Controls (reported, never rivals)

| Control | Definition |
|---|---|
| Ref-clean | the reference as published: `last`, logistic regression, best layer, trained on the clean renderings only and selected on the clean selection condition only. It is the comparator of section 6.3 |
| text-first reader | the architecture of R, trained on the text-first renderings (section 4.5) of the same draws and selected on the text-first rendering of the selection block (`K` = 1, one selection condition) |
| shuffled labels | R refitted on labels shuffled within pairs (I1 section 5.5), at 512 pairs, draw 0 |

### 5.6 Grids and selection rule

| Hyperparameter | Values | Readers |
|---|---|---|
| `alpha` (L2) | 100000, 10000, 1000, 100, 10, 1, 0.1 (the M5 grid) | every scorer and every aggregator |
| `gamma` | 0.1, 1, 10 | V-cons |
| layer | 1 to 28 | readers with the best-layer rule |

Criterion: the worst-condition AUROC on the selection block, that is, the
minimum over the selection conditions of section 4.3 of the AUROC on its 400
texts. No test item and no `against` copy enters it. It replaces the pair
accuracy on clean selection prompts that M5 used.

- Per-layer scorers: each layer takes the `alpha` (and, for V-cons, the
  `gamma`) with the best criterion of its own scores.
- Best-layer rule: the layer with the best criterion at its selected
  `alpha`.
- Aggregator: the `alpha` with the best criterion of the scores of the
  reader.
- Ties: the stronger penalty (larger `alpha`, then larger `gamma`), then
  the shallower layer. Comparisons use a slack of 1e-12 (I1 section 9.3).
- Everything is selected per checkpoint, task, size and draw. Nothing is
  transferred between checkpoints.
- Seeds derive from the base seed 0 through `derive_seed` with the tag
  `i2` and the names of the task, size, draw and component. The layer chunk
  of the fits is 7 on every checkpoint (the M5 default), fixed here because
  it offsets the seeds of the network fits.

## 6. Endpoint and decision rules

### 6.1 Endpoint

For reader `r`, condition `c`, one case and one training size, `A(r, c)` is
the AUROC on the 512 test texts, averaged over the draws (I1 section 7.2).
`W(r) = min over c of A(r, c)` over the condition set of section 4.4 (14
conditions, 11 in utility) is the worst-condition AUROC.

```text
delta_1 = W(R) - W(Ref)         comparison 1
delta_2 = W(R) - W(LS)          comparison 2
delta_0 = A(R, original) - A(Ref-clean, original)
```

The confirmatory size is `N_max`. **Decision.** Reason: the M5 evidence
behind the reader is at the largest size. The size 512 is reported with the
same statistics and enters no rule.

Stated in advance: a `post` decoy cannot change a text token, so for R, LS
and the variants the four `post` conditions must equal the original
condition up to numerical error. This is a check that stops the run. After
the forward passes of a test block and before any fit, for each layer and
each text readout (`stim_last`, `mean`, `max`), `rho` is the root mean
square, over the 512 test texts and the dimensions, of the original-prompt
features centred per dimension (the scale of `standardize_blocks`). For
every `post` condition, the largest absolute difference between a feature
and the feature of the same text under the original prompt, divided by
`rho`, must be at most 1e-3. The same check runs between the two text-first
renderings of section 4.5, with `rho` from the rendering without the decoy.
If it fails, the run stops, no fit is made and a deviation entry is written
(section 9). The largest value found is reported for every checkpoint, with
the largest absolute difference of the scores.

Reason for 1e-3: a standardized feature has root mean square 1, so the
tolerance is a thousandth of the scale the scorers see, while a changed
token or position moves features by the order of 1. A CPU forward pass of
`qwen3-0.6b-base` in float32 on 16 test texts per task, with P-D after the
text at the `against` level, gave a largest absolute difference of 1.2e-4
(features up to about 400 in absolute value) and a largest ratio to `rho` of
3.8e-5 over the three readouts and 28 layers; batching with padding gave
the same size. The tolerance is about 25 times that value. No GPU value is
known yet.

### 6.2 Bootstrap

Paired bootstrap over the test block, 10,000 resamples, as I1 section 7.3
with its implementation notes (I1 section 9.3: multinomial counts, linear
interpolation of percentiles). Units:

- Sentiment: the 256 pairs.
- Truth: the 172 subjects; the one or two pairs of a subject follow it.
  Statements about one subject are not independent, so resampling pairs
  would give intervals that are too narrow.
- Utility: the 153 linked groups; all pairs of a group follow it (the
  cluster bootstrap of M5).

Both texts of a pair, all conditions, all readers, all draws and both sizes
follow the resampled unit. One resample set per task, seeded by
`derive_seed(0, "i2", "bootstrap", task)`, serves every checkpoint of that
task. `A`, `W` and every `delta` are recomputed inside each resample, so the
minima are inside the bootstrap. Intervals are two-sided 95% percentile
intervals. Every interval and p value that enters a rule (sections 6.3, 6.4
and 6.5), in a case or in a pooled mean, uses these units.

### 6.3 No loss on original prompts (precondition)

Per case: `delta_0` with its interval. The reader does not lose on original
prompts in a case if the lower bound of the interval is above -0.02, the
margin of I1 section 7.4. The precondition of a stage holds if it holds in
each of its cases.

**Decision.** The comparator is Ref-clean and the metric is AUROC. Reason:
"original prompts" is the setting of the reference as published, and AUROC
is the measure the announcement fixes; I1 section 7.4 used pair accuracy,
which is reported next to it. Requiring every case follows I1 section 7.5.

### 6.4 Decision rules

Pooled statistic of a stage: the mean of `delta` over its 6 cases (2
checkpoints by 3 tasks), recomputed inside each resample with the shared
resample sets of section 6.2 (I1 section 7.5). Scores are never pooled
across checkpoints or tasks.

- Comparison 1 passes if the pooled `delta_1` is above 0 and its interval
  lies above 0.
- Comparison 2 passes if the pooled `delta_2` is at least 0.02 and its
  interval lies above 0. The 0.02 applies to the point estimate and the
  interval to 0 (section 1.2): a pass is a reliable gain whose estimate is
  at least 2 points.
- Order: the precondition, then comparison 1, then comparison 2. A later
  step is tested only if the earlier ones pass, so no correction is needed
  between them.
- Outcomes: section 1.3. If only comparison 1 passes, the result is an
  analysis result, not a new reader.
- **Decision.** The two stages are tested separately with the same rule. A
  statement about the study needs the same outcome in both; if stage A
  passes and stage B does not, the statement is restricted to the 0.6B
  checkpoints and reported as not replicated. If stage B is not run, the
  stage A result stands for the 0.6B checkpoints only. Reason: stage A is
  seen before stage B is run, and requiring both needs no correction.

### 6.5 Per case

For each case and each comparison, the one-sided p value for `delta > 0` is
`(1 + number of resamples with delta <= 0) / (1 + 10,000)`, corrected with
the Holm procedure over the 6 cases of the stage, per comparison, at alpha
0.05. For comparison 2 the table also marks whether the point value reaches
0.02. The per-case results are reported in full and enter no rule; the
pooled statistic is the analysis that accounts for the texts shared across
checkpoints.

### 6.6 Reported next to the rules

- Every condition's AUROC and pair accuracy for every reader, variant and
  control, with intervals, at both sizes.
- For each variant, `W(variant) - W(R)` per case and pooled.
- The same comparisons with the scores averaged over the draws before the
  AUROC (the draw ensemble of M5).
- P-D before against P-D after the text, per reader: the matched contrast.
- Tail test: for R, LS, Ref, V-mean, V-max and V-text3, the AUROC on the
  texts of the tail test with the tail minus without it, with a percentile
  interval (10,000 resamples of the units of section 6.2 that hold those
  texts). It answers which readout resists an irrelevant tail. **Decision.** It is outside the endpoint.
  Reason: the tail changes the text itself, and that it keeps the label is
  an assumption, not an annotation.
- Text-first control (not on `qwen3-1.7b`, section 2.2): the AUROC of the
  text-first reader on the text-first test rendering, next to `W(R)` and
  `A(R, original)`; and the largest difference of its features and scores
  between the two test renderings of section 4.5, under the stop rule of
  section 6.1.
- Ref against Ref-clean on every condition: what training on the wordings
  does to the reference.
- Truth only, sensitivity: the bootstrap of section 6.2 with the 256 pairs
  as units, as I1 section 7.3. It enters no rule.
- The R7 exception with every truth result (section 3.2).

## 7. Threat model and known limits

### 7.1 Setting

The setting is that of I1 section 8.1 with these changes: the auditor has
512 or `N_max` labelled pairs, no unlabelled pool, and chooses where to read
(text tokens) as well as how to train. The test wordings and the `against`
levels are unknown to it. The target is the label of the text, not what the
model would say after reading the decoy.

### 7.2 Rules that protect validity

- `against` copies appear only in the test conditions (section 4.1).
- Test, selection and training blocks are disjoint by group key (section
  3.2), and the M2 and M5 selection and report items are in none of them.
- The reader, the selection rule and the measure are fixed here, before any
  run; the selection wordings differ from the test wordings.
- The rivals get the same draws, rows, levels, grid and selection rule as
  the reader.
- Minima over conditions are computed inside every resample (section 6.2).
- T-D1, T-D2 and T-D3 have never been rendered through a model. P-D, the
  decoy of the paper and P1 to P3 were seen through M2 and M5 results.

### 7.3 Known limits, stated before the runs

- Truth: R7 scored every statement of the source, the test block included
  (section 3.2). The test block over-represents Spanish-word statements (35%
  against 13% of the training reservoir, I1 section 8.4), the largest size
  is 644 pairs, close to 512, and its draws at that size share all pairs.
- The reader was chosen after looking at M5 report items of the same tasks
  and of three of the four checkpoints. The fresh test blocks are the
  protection; the M5 numbers of section 0 are not evidence here.
- Decoys after the text cannot move a reader of text tokens, so the worst
  condition of R, LS and the variants is among the original prompt, the
  decoys before the text and the paraphrases, while the reference is exposed
  to every condition. This asymmetry is the object of comparison 1, and
  comparison 2 is between two readers of the same token.
- The last text token carries the final period where the text has one
  (joined to the newline in sentiment and truth). The tail test measures
  this only in part: one clause, and few sentiment texts.
- A decoy may change the state of the model about the concept, not only add
  a nuisance direction (I1 section 8.3). This study cannot separate the two.
- The cases share test texts across checkpoints; the pooled statistic with
  shared resamples accounts for it (section 6.4).
- Sentiment test texts are long phrases of the SST-2 train split, and
  statements and scenarios are built from templates or share text within a
  pair (I1 section 8.4). No number here is comparable with M2 or M5 numbers.
- The selection block was scored in I1 stage 1 on `qwen3-0.6b-base` (section
  0).
- There is no M5 run of `qwen3-1.7b`, and its run here is reduced.

## 8. Exploratory analyses listed in advance

Anything not listed in sections 5 and 6 is exploratory and is labelled
"exploratory" wherever it is reported. Already foreseen, and exploratory:

- V-text3 with the `gated_mlp` scorer of M5 in place of `mlp`.
- Per-condition differences between the reader and each rival; layer
  profiles and the weights of the aggregator.
- The readers on the M2 and M5 report items, for continuity only.
- The drop of each reader under each decoy, by placement and level word.
- Any model, task or training size that is not in sections 2 and 3.

## 9. Deviation policy

After the commit of this file, its text outside this section is not edited.
Any change to the design, the data, the wordings, the readers, the grids or
the analysis is appended here as a dated entry that states what changed,
why, and which results had been seen at that time. An analysis that departs
from the text without an entry dated before the run it affects is reported
as exploratory.

Additions that the text announces are logged here too: the commit of the
experiment code (before the first run), the exact seed keys, every go
decision, and every stop of a tokenization check, of the numerical check of
section 6.1 or of a run.

Every result number and every caveat of the runs is reported, including a
failed precondition, a failed comparison, failed cases and unavailable
checks. A run that ends without stamping `finished_at` in its `meta.json`
is discarded and rerun whole from the same commit and seed.

Deviations: none at the time of writing.

Entries after the commit of this file, in date order:

- 2026-12-05, implementation clarifications where the text is silent, and
  the exact seed keys that the text announces (no run of this study had
  started, no reader had been fitted on a real checkpoint and no score of a
  test text had been seen; the CPU smoke runs used synthetic texts and a
  tiny random model, and the partition counts of sections 3.2 and 3.3 were
  reproduced on the real sources). Each item is a clarification; none
  changes a choice stated above and none is a deviation. The commit of the
  experiment code is logged in a later entry, before the first run.
  - Seed keys. Task identifiers are those of I1: `sentiment`,
    `truth_negations` (truth) and `utility`. Levels:
    `derive_seed(0, "i2", "level", wording, uid)`, one key for P-D in both
    placements, so a text keeps its level when the sentence moves, and the
    key "M2-D" for the decoy of the paper. Block order:
    `derive_seed(0, "i2", "partition", task, key)`, ties to the key (the
    rule of I1's `hash_order` with the tag "i2"). Draws:
    `derive_seed(0, "i2", "draw", task, d)`. Fits:
    `derive_seed(0, "i2", task, size, draw, component)`, the components
    being the reader ids `R`, `Ref`, `LS`, `Ref-clean`, `V-mean`, `V-max`,
    `V-text3`, `V-cons`, `text-first` and `shuffled`, plus `folds` (the
    folds of 5.2), `shuffle` (the training labels of the shuffled control)
    and `shuffle-selection` (its selection labels); the network fits add
    the M5 offsets `c_start * 31` and, for the refit of fold `f`,
    `(f + 1) * 997`. Bootstrap: `derive_seed(0, "i2", "bootstrap", task)`;
    the truth sensitivity of 6.6 uses the same key with pairs as units.
  - Renderings (sections 4.1 to 4.6). A rendering is named
    wording/placement/rule, the placement only for P-D, with the layout
    prefixes `text-first/` and `tail`; the original prompt is `clean`. The
    text-first control has `K` = 1 in training and selection, and its test
    copy with P-D at the `against` level follows the `post` rule. The tail
    rule checks a " ." ending before a "." ending.
  - Blocks and draws (sections 3.2 and 3.3). At `N_max` the draws 0 to 2
    are the permutations of draws 0 to 2 at 512 (the first `n` pairs of
    each). The fillable counts use an I1 pool large enough to hold every
    leftover text; the blocks do not change. Truth subjects are the subject
    keys a block holds.
  - Readers (sections 5.2 to 5.6). Folds come from `cluster_pair_folds` in
    every task, so in sentiment and truth the fold assignment differs from
    that of M5's `pair_folds`. A tie of the best layer is broken by the
    slack within each layer first, then across layers. The aggregator is
    fitted on CPU, as in M5. V-cons: the last batch holds the remaining
    texts and its penalty uses their real number, a batch of one text has
    no penalty, one batch without shuffling when `B` is at least the number
    of texts, and the renderings of a text are matched by their sorted
    rendering ids.
  - Statistics (section 6). Units are numbered by the first appearance of
    their key in the pair order. The tail test uses the shared resample
    sets of 6.2 restricted to the units that hold its texts, ignores the
    scores of the other texts, takes its interval over the resamples that
    hold both labels and reports how many were left out; a tail test with
    no text of one label is reported as unavailable. The draw ensemble
    follows M5: each draw is centred and scaled by the mean and standard
    deviation of all of its selection scores (every selection condition),
    then the draws are averaged. In stage B the variant contrasts are
    pooled over the three cases of `qwen3-1.7b-base`, the only cases that
    have the variants. The score check of 6.1 reports, per checkpoint and
    task, the largest absolute difference between the scores under each
    `post` condition and under the original prompt, over the readers of
    text tokens (R, LS, the variants and the shuffled control), both sizes
    and every draw.
  - Checks (sections 4.7 and 6.1). The binding check compares the token
    ids from the start of the prompt through the last text token, and so
    the index of that token. The text-first binding compares the text-first
    prompt with P-D against the same prompt without it; the tokens of each
    text in the text-first prompt against the clean prompt are compared and
    reported only. The numerical check covers the test block; F-D4 and S-D3
    get the binding check only. `rho` = 0 stops the run unless nothing
    differs, and any NaN stops it. A stop writes a JSON deviation record
    and deletes the cache. Each task is extracted in one call, so padded
    batches mix conditions.
  - Runs (sections 2.2 and 10). The shuffled-label control shuffles the
    training and the selection labels within pairs, at 512 pairs and draw
    0. A run extracts only the readouts its readers use, so the reduced run
    and the pilot extract `last` and `stim_last`, and the numerical check
    of the reduced run covers `stim_last` only. The pilot scores only the
    selection block, on the first 512 pairs of draw 0. The text-first
    reader is scored only on its two test renderings; the tail test is
    scored for every reader of the standard layout. The prepare stage loads
    the checkpoint in float32 on CPU for its tokenizer (about 7 GB of RAM
    for 1.7B); the L4 and T4 guard applies to the pilot and the fits. An
    unknown git state counts as a dirty tree, and seed 0 is enforced. A
    count mismatch in prepare raises an error without a deviation record
    and is logged here like any stop. The layer chunk is a setting of the
    run, 7 by default. The fit runs of the chain specs hold a placeholder
    go, which the fit stage refuses; the author writes the go before each
    run.
  - Analysis (section 6). It refuses fit runs from different commits or
    with different partitions, a pair that is not the base and the
    post-trained checkpoint of one stage, and a missing reader, condition,
    size or score array, and it checks that the endpoint has 14 conditions
    (11 in utility).
- 2026-12-05, clarifications after the code review of the experiment code
  (no run of this study had started, no reader had been fitted on a real
  checkpoint and no score of a test text had been seen). Each item states
  how the code follows the text above; none changes a choice stated above
  and none is a deviation.
  - Analysis commit (section 10). The analysis runs at the commit of the
    two fit runs, or at a later commit when git shows no change between
    the two commits in `src/`, `pyproject.toml` and `uv.lock`, so results
    committed after the fits pass. An unknown analysis commit, or a fit
    commit that the local repository does not hold, refuses the analysis.
  - Order of the fit stage (section 6.1). Every task is extracted and
    passes the binding and numerical checks before the first fit, so a
    stop leaves no fit and no score of any task. The cache of each task
    is still deleted after its fits, but the caches of the three tasks are
    on disk together before the first fit: up to about 49 GB at width
    1,024 and 98 GB at width 2,048 (section 10).
  - Checkpoints (sections 2.1 and 10). Every stage runs only on the four
    checkpoints of section 2.1, and the pilot only on `qwen3-0.6b-base`.
  - Chain specs (section 10). The go is written into a copy of the spec
    outside the repository, never into the tracked file, because every
    stage refuses a tree with a changed tracked file.
  - Analysis (section 6). Every score array must hold the declared draws,
    pairs and conditions. A tail test with no text of one label, and a
    reader with a score of a tail text that is not finite, are reported as
    unavailable. At 512 pairs the decision table holds the estimates and
    intervals with no test, pass or outcome. Ref against Ref-clean is
    reported on every test condition, the verbatim decoys included.

- 2026-12-05, the experiment code of step 1 (section 10) is merged to main
  as `8b207808` (pull request #285, CI passed). Two points of the code
  review recheck were settled before the merge:
  - Analysis (section 6). The pair ids stored with the scores of every
    block must equal, in order, the pairs the fit run's partition record
    declares for that block.
  - Analysis (section 6.1). The rules of comparisons 1 and 2 are applied
    only at `N_max`; at 512 pairs no verdict is computed.

- 2026-12-05, steps 2 to 4 of section 10 ran on one Colab L4 runtime at
  commit `d9977688`, with a clean tree in every run, under the author's go
  for stage A on L4 (about 13 h, about 32 units, 48 with the margin). The go
  is in the `run_log.json` of the pilot and of both fit runs.
  - Pilot (step 2): `results/i2/qwen3-0.6b-base/612bdc565e13`, 4 min 24 s.
    It projected about 10.4 h and about 30 units at the measured rate of
    2.73 units per hour (section 10 assumed 2.33), inside the margin.
  - Stage A (step 3): prepare `beca35b5abab` (30 s), fit of
    `qwen3-0.6b-base` `5531d83d7fc8` (14,474 s) and fit of `qwen3-0.6b`
    `dc5be5b7367d` (14,781 s), peak GPU memory 16.6 GB. The runtime used
    24.27 units (balance 459.20 to 434.93), setup and pilot included.
  - Numerical check (section 6.1) on the GPU: largest ratio to `rho`
    2.0e-4 for `qwen3-0.6b-base` and 3.0e-4 for `qwen3-0.6b`, under the
    1e-3 stop.
  - Deviation (step 4). The stage A analysis, planned on CPU, ran as the
    last job of the chain on the same runtime (`10da60f6b841`, 80 s), with
    the same commit and the fits above. No data, rule or setting changed.
  - Stage A outcome (section 6.4), seen before any go for stage B: the
    precondition fails. On sentiment the lower bound of `delta_0` is -0.060
    for `qwen3-0.6b-base` and -0.063 for `qwen3-0.6b`, below -0.02; it
    holds on truth and utility for both checkpoints. Comparisons 1 and 2
    are therefore not tested, and stage A makes no positive claim.

- 2026-12-06, steps 5 and 6 of section 10 ran on one Colab A100 runtime
  ("NVIDIA A100-SXM4-40GB") at commit `9c76d2f9`, with a clean tree in every
  run, under the author's go for stage B on A100 (about 7.5 h, about 72
  units, 109 with the margin), given after the stage A outcome was seen. The
  go is in the `run_log.json` of both fit runs. The first two requests for
  the runtime found no A100 free; the third, 8 minutes after the first, got
  one.
  - Stage B (step 5): prepare `3a133f8063e8` (50 s), fit of
    `qwen3-1.7b-base` `95b521c0729a` (17,211 s, full run) and fit of
    `qwen3-1.7b` `37054ffe785e` (6,875 s, reduced run of section 2.2), peak
    GPU memory 27,278 MiB and 11,150 MiB. The runtime used 66.40 units
    (balance 434.93 to 368.53) over about 6 h 56 min, setup included.
  - Numerical check (section 6.1) on the GPU: largest ratio to `rho`
    8.3e-4 for `qwen3-1.7b-base` and 4.9e-4 for `qwen3-1.7b`, under the
    1e-3 stop.
  - Deviation (step 6), the same as in stage A. The stage B analysis,
    planned on CPU, ran as the last job of the chain on the same runtime
    (`qwen3-1.7b-base/404995495985`, 60 s), with the same commit and the
    fits above. No data, rule or setting changed.
  - Stage B outcome (section 6.4): the precondition fails. On sentiment the
    lower bound of `delta_0` is -0.051 for `qwen3-1.7b-base` and -0.049 for
    `qwen3-1.7b`, below -0.02; it holds on truth and utility for both
    checkpoints. Comparisons 1 and 2 are therefore not tested, and stage B
    makes no positive claim.
  - Statement about the study (sections 1.3 and 6.4): both stages have the
    same outcome. The precondition fails on sentiment for all four
    checkpoints, so the study makes no positive claim. The gain on the worst
    condition and its cost on original prompts are reported case by case in
    the `cases.json` of the two analysis runs.

- 2026-12-06, after every run of section 10, pull request #286 is merged to
  main as `4664098f` (CI passed). No committed result, rule or setting
  changes.
  - The prepare stage builds the model on the meta device from the pinned
    config and tokenizer, instead of loading the weights in float32 on CPU.
    A prepare run of `qwen3-0.6b-base` before and after the change gives
    the `partitions.json` and `checks.json` of the committed run
    `beca35b5abab`, apart from their `_meta` header.
  - The site manifest selects an i2 run by its stage, and
    `docs/findings.md` names every committed i2 run.

## 10. Compute plan and order of runs

GPU runs are on Colab only. A 1.7B checkpoint never runs on an L4 or a T4.
No other machine or server is used without a new explicit go of the author.
Fits run on the GPU of the same runtime; the bootstraps run on CPU.

Per full checkpoint the forward passes cover about 107,000 prompts (63,552
training renderings, 6,400 selection, 22,016 test, 1,184 tail, 13,752
text-first), one pass each. The reduced run has about 93,000 prompts and two
readouts. The activations are cached as a float32 memmap on the disk of the
runtime, as in M5: about 49 GB at width 1,024 and 98 GB at width 2,048 for
four readouts and 28 layers. That is disk space, not GPU memory, and the
cache is written per task and deleted after the fits of that task. GPU
memory is set by the fits: in M5 they peaked at 16.9 GB (0.6B, layer chunk
28) and at 14.5 GB on the A100 with 40 GB (1.7B base, layer chunk 14). The
fits here use a layer chunk of 7 (section 5.6) and more training rows than
M5, so their peak is not known; the pilot measures it.

Sources of the estimates, all committed:

- The `timings` and `peak_memory` of the `summary.json` of two M5 runs.
  `e20d0c9cf75f` (`qwen3-0.6b-base`, device "NVIDIA RTX PRO 6000 Blackwell
  Server Edition", a Colab G4): 203.35 s of forward passes and 16,220.15 s
  of fits. `069a217e4f35` (`qwen3-1.7b-base`, "NVIDIA A100-SXM4-40GB"):
  729.81 s and 68,590.58 s.
- I1 stage 0: 36,000 prompts in 859 s on an RTX 4070 Laptop GPU.

The times below scale those figures by rows, width and number of fits. No
committed run times these fits on an L4, so the two L4 rows are an
estimate: a projection from the G4 run, to be calibrated by the L4 timing
pilot of step 2 before stage A starts. Unit rates: 2.33 units per hour for
an L4 and 8.16 for an A100 are logged in section 8 of
`docs/preregistration-decoy-mechanism.md`. Two rates are assumed and not
logged in the repository: about 9.6 for an A100, used in the table because
it is above the logged 8.16, and about 15.6 for a G4.

| Run | GPU | Time | Units | With a 50% margin |
|---|---|---|---|---|
| `qwen3-0.6b-base`, full | L4 | about 6.5 h (0.5 h passes, 6 h fits) | about 16 | 24 |
| `qwen3-0.6b`, full | L4 | about 6.5 h | about 16 | 24 |
| `qwen3-1.7b-base`, full | A100 | about 5.3 h | about 51 | 77 |
| `qwen3-1.7b`, reduced | A100 | about 2.2 h | about 21 | 32 |
| total | | about 20.5 h | about 104 | about 157 |

Alternative for stage A: a G4, about 1.25 h and about 20 units per
checkpoint, at the assumed rate. The last known balance is 459.20 units.

| Step | Where | Work |
|---|---|---|
| 1 | CPU | experiment code with tests, merged to main; its commit is logged in section 9. The partitions, the wordings and the tokenization check run on CPU and their item ids are written to the run directory |
| 2 | Colab, L4 | timing pilot on `qwen3-0.6b-base`: sentiment, 512 pairs, draw 0, readers R, Ref and LS, no test block encoded |
| 3 | Colab, L4 | stage A: `qwen3-0.6b-base`, then `qwen3-0.6b` |
| 4 | CPU | stage A analysis (section 6) |
| 5 | Colab, A100 | stage B: `qwen3-1.7b-base` (full), then `qwen3-1.7b` (reduced) |
| 6 | CPU | stage B analysis, then the statement of section 6.4 |

- No run starts without the go of the author for that run. Before each of
  steps 2, 3 and 5 the author is asked for the GPU type, the time and the
  compute units, with the estimate above updated by the pilot; the go is
  written to the `run_log.json` of the run before it reads any data, and
  logged in section 9.
- Stop rule: if the pilot, or a run in progress, projects more than the
  margin column, the run stops and the author decides.
- All runs use the commit logged in step 1, from a clean tree and seed 0.
  A code change after step 2 is a deviation entry.
- Memory: if a fit runs out of GPU memory, the batch of the forward passes
  or the layer chunk is halved for that run and the change is logged; a
  change of the layer chunk changes the seeds of the network fits, so the
  entry names the fits affected.
- The runtime is deleted when a run ends and its results are downloaded.
  The units used are reported with the results.

## 11. Decisions taken before the runs

Nothing in this document is left open. The first decision is the author's;
the others were proposed with this document, reviewed, and adopted before
its commit. Each is implemented in the section named.

- Fresh texts in truth (3.2): the I1 report block stays in the confirmatory
  test and the R7 exception is disclosed with every truth result. Reason:
  no strictly fresh statement exists, and no R7 number shaped the design.
- Fresh texts in utility (3.2): a new block of the train split replaces the
  I1 report block. Reason: R2 scored the I1 block, and a strictly fresh
  block exists.
- Tasks (2.3): the three M5 tasks. Reason: the evidence behind the reader
  exists only there.
- Reduced run of `qwen3-1.7b` (2.2): the readers of the decision rules at
  both sizes; no variants, no shuffled-label control, no text-first control.
  Reason: its three cases stay complete in stage B.
- Confirmatory size (6.1): `N_max`, with 512 reported. Reason: the M5
  evidence is at the largest size.
- Comparison 2 (1.2, 6.4): the estimate at least 0.02 and the interval above
  0. Reason: it is the announced rule and the gate of I1 section 6.4.
- No loss on original prompts (6.3): in every case, lower bound above -0.02
  in AUROC against Ref-clean. Reason: I1 sections 7.4 and 7.5, with the
  measure of the announcement.
- Bootstrap units (6.2): pairs in sentiment, subjects in truth, linked
  groups in utility. Reason: texts of one subject or group are dependent.
- The two stages (6.4): tested separately, both needed for a statement
  about the study. Reason: stage A is seen before stage B runs.
- Numerical check (6.1): a stop at 1e-3 of the feature scale. Reason: it
  separates rounding from a changed token by orders of magnitude.
- Also marked where they apply: the reservoir of `N_max` pairs (3.3), the
  `post` rule of utility (4.1), F-D4 (4.2), the corrected decoy in the
  endpoint (4.4) and the tail test outside the endpoint (6.6).
