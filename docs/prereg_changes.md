# Pre-registration change log

The research questions and hypotheses in `AGENTS.md` are fixed after week 2. Any later
change to a hypothesis, threshold, filter, or the analysis plan is logged here with a
date and a reason, **before** looking at the results it would affect.

Never tune thresholds or drop items to make a hypothesis pass. A failed hypothesis is a
valid result.

| Date | What changed | Old | New | Reason | Who |
| --- | --- | --- | --- | --- | --- |
| 2026-11-04 | Initial provisional thresholds committed in `configs/` (no data seen) | — | see `configs/exposure.yaml`, `configs/event_study.yaml`, `configs/benchmarks.yaml` | Repository setup. To be fixed on the development split before any main-split result. | repo setup |
| 2026-11-15 | infini-gram request rate in `configs/exposure.yaml` | 5 per second | 2 per second, with back-off | The public API rate-limited (429) after about 2,000 queries. Operational only; no threshold or result affected. | pilot run |
| 2026-11-30 | Event-study item set and development split (`configs/event_study.yaml: split`, `event_study.lambada_split`) | not specified | Exposed: the 1,107 dated LAMBADA passages (the timing filter then keeps 877). Clean pool: 1,600 of the 3,984 LAMBADA passages not found in the Pile, seeded. Development split: a seeded 20% of each; main split: the rest. | Exposure is almost all in LAMBADA and its copies come from books, so clean comparisons are drawn from LAMBADA too. A fixed development split lets the analysis code and thresholds be written before the main results are seen (AGENTS.md). Decided before any study scores exist. | James |

## Analysis freeze (2026-12-01, before any main-split analysis)

Written after running the analysis on the development split (221 exposed, 320 clean LAMBADA passages,
Pythia 410M, 30 checkpoints) and before running anything on the main split (whose scores were being
computed but not analysed). Development results that were seen: event study, mean post-read effect
−0.03 nats (95% CI −0.13 to +0.07, n = 173), pre-trend +0.00 (−0.10 to +0.11, not flagged); IRT with
dose and ability terms by full NUTS, effect at one copy −0.03 (−0.24 to +0.18).

| What | Old | New (frozen) | Reason |
| --- | --- | --- | --- |
| IRT fitting for the main analysis (`configs/irt.yaml: stage`) | SVI for intervals, NUTS on a 300-item subset to confirm | Full NUTS on every item (4 chains, 1,000 warm-up, 1,000 samples), dose and ability terms on | On dev the step-4 check failed: NUTS intervals were 1.6 to 5.2 times wider than mean-field SVI's (120-item subset). Full NUTS on all dev items ran in 83 s with split R-hat ≤ 1.01, so the confirmation method can be used throughout. SVI and the subset check are still reported. |
| Reported exposure effect | `delta_0` | The effect at 1, 2 and 3 copies at average ability, `delta_0 + delta_1 log(1+n)`, plus each `delta` | Every exposed item has n ≥ 1, so `delta_0` alone is the effect at zero copies, an extrapolation. The model formula is unchanged. |
| Share of progress M | study sample only | Study sample and reweighted to LAMBADA's real mix (1,107 dated exposed, 3,984 clean), steps 512 to 143,000 | The clean pool is a 1,600-passage subsample, so the study sample over-represents exposure. |

Decision rules, fixed now:

- **H1** holds if normalised accuracy (reweighted to LAMBADA's mix) and normalised standard-2PL ability
  first reach 50%, or 90%, of their total gain over the 30 checkpoints two or more checkpoints apart.
- **H2** holds if the mean of `d_i(k)` over k = 0..8 has a 95% bootstrap interval above zero and the
  pre-trend is not flagged. `Effect(0)` and the naive before/after change are reported beside it.
- **H3** holds if the effect at one copy and `delta_1` both have 95% intervals above zero.
- **H4** holds if `delta_2`'s 95% interval excludes zero.
- **H5** is not testable yet (no paraphrases); it is reported as not run.
- Strata by t0 (three equal-count bins) are reported for H2; no stratum is used to change a verdict.

The main split is analysed once with these settings. Any later change is reported as post hoc.

Added the same day, before any main-split analysis and before the audit below was run:

- **Missed-exposure audit** (`exposure.audit_clean`). Every clean-pool passage is searched for its
  first 13 words, 13 words from its middle, and its last 8 words ending in the answer. Reported: the
  share found per window with 95% Wilson intervals. Robustness check: the event study is rerun with the
  clean passages found by either 13-word window removed from the matching pool. The 8-word window is
  reported only, since short phrases also match by chance. The main estimate is not changed by the audit.
- **H5** is evaluated only if H2 holds: transfer can only be measured for a gain that exists. If H2 does
  not hold, H5 is reported as not testable in this design.

Added the same day, still before any main-split analysis (the audit's counts were seen; no study
result on the main split was):

- **Placebo test** (`event_study.run --placebo`). Each clean passage is given the first-read step of a
  randomly drawn exposed passage (seeded permutation) and run through the same event study against the
  other clean passages. The method is valid only if this placebo effect's 95% interval includes zero.
- **Minimum detectable effect.** For the H2 statistic, the effect size the design detects with 80% power
  at the 5% level, MDE = 2.80 × the bootstrap standard error, and the two one-sided 90% bound, so a null
  result states which effects it rules out. No equivalence margin is chosen after the fact.
- **Identification, stated.** No anticipation holds by construction (a checkpoint cannot depend on
  batches it has not trained on); parallel trends is tested by the pre-trend test and the placebo.

## Phase 0 go / no-go decision

To be decided by the team at the end of week 1 (AGENTS.md, Phase 0 step 4). Evidence from the
CPU pilot (2026-11-15, Pythia 410M standard; `docs/pilot.md`, `docs/step_mapping.md`):

| Benchmark | Confirmed items found | Dated to a training step | Pass the timing filter |
| --- | --- | --- | --- |
| SciQ, ARC-Easy, PIQA (all 5,214) | 2 (question and answer); 14 with the question alone | 14 of 14 | 2 confirmed; 11 of the 14 |
| LAMBADA (seeded sample of 500 of 5,153) | 117 (last 13 words, ending in the answer word) | 114 of 117 | **94** |

- Confirmed exposed items passing the timing filter: **877 for LAMBADA, counted**, plus 2 from
  SciQ / ARC-Easy / PIQA. The 500-passage sample had estimated about 969 (94 of 500, 95% Wilson
  interval 805 to 1,157 when scaled to 5,153 passages). Measured for the standard 410M run; the
  timing filter uses the 30 study checkpoints in `configs/models.yaml`.
- **Counted directly, complete (2026-11-17):** all 5,153 LAMBADA passages searched; **1,169**
  (22.7%, 95% CI 21.6 to 23.9%) have their last 13 words in the Pile; 1,107 are dated to a
  training step (1,736 of 1,902 copies confirmed inside a training batch); **877 pass the timing
  filter** (17.0% of LAMBADA, 95% CI 16.0 to 18.1%). 168 were first read in the first 10% of
  training and 62 in the last 10%. Copies per passage: 1 to 14, mostly 1 (608) or 2 (439).
- Threshold: 200 (`configs/exposure.yaml: go_no_go.min_confirmed_after_timing_filter`)
- What the rule implies: the count is above 200, so the pre-registered fallback (move the
  `likely` tier in, drop `delta_2`) is **not** triggered. Nearly all exposed items come from
  LAMBADA, so the event study and the exposure IRT model would in practice be LAMBADA analyses;
  SciQ, ARC-Easy and PIQA serve mostly as clean comparison items.
- Things the team should weigh before deciding:
  - Copies per item are few (1 to 5, mostly 1 or 2; 184 of 198 copies confirmed in a training
    batch), so H3's dose term `delta_1` will be estimated from a narrow range.
  - The deduplicated runs are not yet countable (`docs/step_mapping.md`, still open).
  - Copies are almost all in BookCorpus2 and Books3, so exposure is confounded with "comes from a
    book in the Pile"; matched clean items should be drawn from LAMBADA passages too.
- Decision: **TBD (team)**. Nothing in the hypotheses or thresholds has been changed.

## Proposed additions (to decide and log before the week-2 freeze)

Two additions came out of the team discussion on 2026-11-07. Neither is pre-registered yet;
if adopted, each needs a hypothesis and threshold written here before any result it affects
is looked at.

1. **Seed check.** Compare each exposed passage with itself across the 10 Pythia training runs
   (the original plus 9 PolyPythias reruns, sizes up to 410M), which read it at different
   steps. Feasibility (2026-11-15, `docs/step_mapping.md`): all 128 found pilot items are
   dated in every run; median spread of first-read step 112,925 steps; 80% of LAMBADA
   first-read variance is within passage.
2. **Planted-question test.** Continue training a small Pythia from a mid-training checkpoint
   with chosen questions inserted at known steps and copy counts, and check the event study
   recovers the planted effect and estimate how much missed copies shrink it. Not started.

## Benchmark above-chance check

To be filled in during week 1 (AGENTS.md, Phase 0 step 2). One row per candidate.

| Benchmark | Chance | Final-checkpoint accuracy (pythia-410m) | Keep / drop |
| --- | --- | --- | --- |
| TriviaQA | 0 | TBD (not in published results) | TBD |
| SQuAD | 0 | TBD (not in published results) | TBD |
| LAMBADA | 0 | 0.516 (published); 0.518 ours on the 500-passage sample | keep, provisional |
| ARC-Easy | 0.25 | 0.521 (published) | keep, provisional |
| SciQ | 0.25 | 0.811 (published) | keep, provisional |
| PIQA | 0.5 | 0.668 (published) | keep, provisional |

"Published" numbers are EleutherAI's zero-shot results for `pythia-410m` at step 143000 (Pythia
repository, commit `a19eecb`; `python -m evals.pythia_published`). Under the rule in
`configs/benchmarks.yaml` all four pass for all six study models, and MMLU passes for none, which
confirms its exclusion. Logged 2026-11-04; to be confirmed with our own evaluation in week 1.

## 2026-12-01: exploratory IRT placebo, added after the main results (not pre-registered)

**What.** `src/irt/placebo.py` fits the simplest exposure IRT model (one shared delta, NUTS, 2 chains of
500 + 500) twice with identical settings: on the main split's real first-read steps, and on never-read
passages only, half of them given the fake first-read steps of the event-study placebo.

**Why.** On the main split the frozen exposure IRT model gave a small negative effect of reading at one
copy (95% interval below zero), while the model-free event study found none. A model with one curve per
item could read differences in how two groups of passages learn as an effect of reading. The placebo has
no reading at all, so its delta measures that bias directly.

**Status.** Exploratory. It was added after the main IRT result was seen, so it cannot change any
pre-registered verdict: H3 and H4 are reported by their frozen rules whatever it shows. The paper
labels it as exploratory.

## 2026-12-01: positive control at the sequence level (exploratory, added after the main results)

**What.** The main split is re-scored at the same 30 checkpoints with `evals.score_cpu --span`, which also
saves `span_logp`, the mean log-probability per token of each passage's final 13-word window (the window
found in the Pile and verified inside the training batch), and `seq_logp`, the same over the whole
passage. The frozen event-study procedure (matching on the outcome's mean before 10% of training, window,
bootstrap, pre-trend test and placebo) is then run on `span_logp` in place of the answer word's `logp`,
with no other change. `seq_logp` is reported alongside.

**Why.** The answer-word effect of reading is null. A grader can fairly ask whether the design could have
seen memorisation at all. Lesci et al. (2024) measure memorisation as the change in a training sequence's
own log-likelihood; the copied window is exactly such a sequence. If reading leaves a detectable trace on
the copied text but not on the answer, the null is about benchmark scoring, not about a blind design.

**Status.** Exploratory: decided after the main results were seen, labelled as such in the paper, and it
cannot change any pre-registered verdict. Whatever it shows is reported.

**Result (main split, recorded after the run, no setting changed).** Post-read change −0.004 nats per token
(95% CI −0.013 to +0.006, n = 704). On this outcome the design's own checks fail: pre-trend −0.010
(−0.018 to −0.002, flagged) and placebo +0.010 (+0.001 to +0.020, n = 640). Per AGENTS.md the estimate is
not read causally; the paper reports it as descriptive and says the control cannot separate a forgotten
read from a trace too small to see.

## 2026-12-02: hand-validation sample drawn (pre-registered task, protocol fixed before any label)

**What.** The Phase 1 hand validation was planned but not done when the paper was written. The sample is now
drawn: 100 confirmed and 100 clean study passages, seed 20261202, both splits (`docs/validation/`). The labelling
rules, the precision measure (both labellers correct, 95% Wilson interval) and Cohen's kappa are fixed in
`docs/validation/README.md` and `src/exposure/validation_sheet.py` before anyone labels.

**Why.** It is the last pre-registered step not yet done, and the paper reports its absence as a limitation.

**Status.** No threshold, item set or result changes. Precision per tier will be reported as found.

## 2026-12-03: deduplicated-run dating (pre-registered secondary check, method only)

**What.** AGENTS.md Phase 1 step 4 asks for t0 and n in both the standard and the deduplicated runs; only the
standard run had been dated, because a found copy (a standard Pile document) could not be located in the
deduplicated Pile. The deduplicated Pile keeps the standard documents' order and drops each kept document's final
end-of-document token, so its document lengths align, in order, with the standard lengths minus one: all
134,318,121 deduplicated documents align and the alignment ends on the last standard document, and 40 random
pairs are token-identical. `src/exposure/date_dedup.py` maps every found copy through this alignment, finds its
samples in the rebuilt deduplicated training order, and verifies each in the deduplicated training file, exactly
as for the standard run.

**Status.** Dating only. No deduplicated scores or effects are computed; AGENTS.md keeps the deduplicated run a
secondary check of dose, because deduplication changed the whole data distribution. Nothing in the paper changes.

## 2026-12-04: semantic "likely" tier for the clean pool (pre-registered task, method fixed before any similarity)

**What.** AGENTS.md Phase 1 steps 2-3 define a `likely` tier (high semantic similarity to a Pile passage, no
exact match) and Phase 4 step 1 a sensitivity check that adds it to each side in turn. It had not been built:
the study's clean passages are those whose last 13 words are not in the Pile. `src/exposure/likely_tier.py`
builds it for the 1,600 clean-pool passages with the settings already in `configs/exposure.yaml`, unchanged:
8-word windows every 4 words; every window found 1 to 20 times has all its occurrences fetched (about 200
index tokens of context each); windows found more than 20 times are common phrases that name no source and
are counted but not fetched; `all-mpnet-base-v2` cosine similarity between the passage and each fetched
context; tier by `tiering.assign_tier` with likely >= 0.85, clean < 0.50, ambiguous in between.

**Order.** Run on the development split first; the main split is run with the same code. No threshold is
changed after any similarity is seen; if the run is too slow, only the order or the number of passages per
day changes, never the rule.

**Pre-registered use (Phase 4 step 1).** The frozen event study rerun (a) with `likely` and `ambiguous`
passages removed from the matching pool, and (b) with `likely` passages removed from the controls and added
to the treated side at the training step of their best-matching document's first read, if that document can
be dated. Reported as found, beside the main estimate; cannot change any H1-H5 verdict.

## 2026-12-04: punctuation miss in the exact search (measurement error found on the development split)

**What was found.** Piloting the likely tier on three development-split clean passages, two had near-verbatim
Books3 copies in the Pile that the exact search missed (lambada-1054, lambada-1072). The cause is punctuation:
LAMBADA writes quotes and apostrophes as curly characters (U+2018/2019/201C/201D), and these Books3 copies write
them straight. Across all 5,153 passages, a last-13-word window with no quote mark is found in the Pile 42.9% of
the time (n = 1,780), one with straight quotes only 20.2% (n = 1,993), and one with a curly quote 0.1% (n =
1,380). Those 1,380 passages were effectively not searched, so they all count as clean. This is missed
exposure of the kind every write-up already warns about, but larger than the audit measured, because the audit
windows have the same problem. It biases every effect toward zero and makes the overlap shares lower bounds.

**Correction, fixed before any corrected count is seen.** `src/exposure/quote_recheck.py` re-counts every
searched window that contains a curly quote or an ellipsis character, after mapping ‘ ’ to ', “ ” to " and …
to "...". A window is found if the original or the normalised form is in the Pile. It is run for the last-13
window of all 5,153 passages and for the audit's first-13 and middle-13 windows of the 1,600 clean-pool
passages. Dashes and accented letters (40 and 5 windows) are left as they are.

**Use.** (1) Table 1's LAMBADA overlap is reported both as searched and corrected. (2) The missed-exposure audit
is recomputed with the corrected windows, and the frozen event study is rerun with every clean-pool passage that
any corrected window finds removed from the controls (the pre-registered `--audit` robustness check, with the
corrected flags). (3) Newly found passages are not added to the treated group until they are dated and scored
with the frozen pipeline, which is a separate, logged step. The frozen main analysis and its verdicts stay as
registered; the corrected results are reported beside them as a correction, whatever they show.

**Result (2026-12-04).** `exposure.quote_recheck` re-counted 2,235 windows whose punctuation changed. Last-13
windows with a curly quote are now found 20.7% of the time (286 of 1,383, against 2 as searched), close to the
rate for windows with straight quotes. LAMBADA overlap rises from 22.7% (21.6-23.8) to **28.2% (27.0-29.4)** of
5,153 passages. In the 1,600-passage clean pool, the missed-exposure audit rises from 294 (18.4%) to **418
(26.1%, 24.0-28.3)** passages found by some 13-word window; 122 of them by their last-13 window. The frozen
event study with all 418 removed from the controls (`event_study.run --audit-quotes`):

| Split | Primary statistic, as registered | Audit (as searched) | Audit (corrected) | n |
| --- | --- | --- | --- | --- |
| main | -0.04 (-0.09 to +0.01) | -0.04 (-0.10 to +0.01) | -0.05 (-0.10 to +0.01) | 704 |
| dev | -0.03 (-0.13 to +0.07) | -0.06 (-0.16 to +0.05) | -0.05 (-0.15 to +0.05) | 173 |

The worst-case attenuation factor at the corrected share is 1/(1 - 0.261) = 1.35, which maps the main interval
to -0.13 to +0.02 nats. No verdict changes. The paper's overlap figure and audit share are lower bounds as
printed and need the corrected values; the 122 + 162 newly found passages are not yet dated or scored.

**Likely tier.** Paused after three development passages: the punctuation miss explains the near-verbatim
copies it was finding, and with the windows corrected it is rerun on the remaining clean passages as logged.

## 2026-12-06: dating and scoring the passages the punctuation fix found (correction, method fixed before any date or score)

**Which passages.** The 284 LAMBADA passages whose last-13 window is absent from the Pile as searched and present
once curly quotes are straightened (`data/exposure/quote_recheck.parquet`, window `last13`, count 0 and
count_norm > 0). 122 are in the 1,600-passage clean pool (32 development, 90 main) and were scored as clean
controls; 162 are outside it and have never been scored.

**Dating.** `exposure.date_items --source lambada_quotes` dates them with the frozen pipeline, unchanged except that
the infini-gram query and the token needle are the normalised window, the form that is in the Pile. Only a copy
verified inside its training batch dates a passage, and the timing filter is the registered one.

**Split for the 162.** They get a development / main assignment by the registered rule: a seeded 20% draw
(`split.dev_fraction`, `numpy.random.default_rng(split.seed)` over the passages sorted by number), drawn before any
of them is scored. The 122 keep the split they already have.

**Scoring.** The 162 are scored at the same 30 checkpoints with the frozen scorer (`evals.score_cpu --tag
lambada_quotes`); nothing already scored is rescored.

**Corrected analysis.** `event_study.run --split <split> --corrected` reruns the frozen event study (same window,
matching, bootstrap, pre-trend test and primary statistic) with corrected groups: exposed = the registered dated
passages plus the newly dated ones; clean controls = the clean pool minus every passage any corrected window finds
(the 418 of the `--audit-quotes` check), so no newly found passage stays a control. A newly found passage that is not
dated is in neither group, as in the registered design. Development split first, main after. It is reported beside
the registered result as a correction, whatever it shows; the registered verdicts are not replaced.

**Result (2026-12-06).** 265 of the 284 passages are dated in a verified training batch (93%; 95% for the passages
found as searched) and 212 pass the timing filter. The 162 never-scored passages were split 32 development, 130 main,
and scored at the 30 checkpoints. The frozen event study with corrected groups (`event_study.run --corrected`;
primary statistic, item bootstrap):

| Split | As registered | Audit (corrected) | Corrected groups | Pre-trend, corrected groups |
| --- | --- | --- | --- | --- |
| dev | -0.03 (-0.13 to +0.07), n = 173 | -0.05 (-0.15 to +0.05), n = 173 | -0.04 (-0.13 to +0.05), n = 221 | -0.02 (-0.11 to +0.08), not flagged |
| main | -0.04 (-0.09 to +0.01), n = 704 | -0.05 (-0.10 to +0.01), n = 704 | **-0.02 (-0.07 to +0.03), n = 868** | -0.01 (-0.06 to +0.04), not flagged |

Main-split controls: 1,190 clean passages (90 moved to the exposed group), 242 of them dropped as found by a corrected
window, 948 used. No verdict changes: H2 needs the interval above zero, and it is not. Adding the 164 newly exposed
main passages moves the estimate toward zero, not away from it. The registered result stands as registered; this
row is reported beside it. Missed exposure that no 13-word window finds (paraphrase, other punctuation) still biases
every estimate toward zero.

## 2026-12-07: likely tier resumed after the punctuation fix (method change, before any similarity is seen)

Two changes to the 2026-12-04 likely-tier method, both forced by the punctuation miss; thresholds, window size,
stride, fetch cap, embedding model and the pre-registered use are unchanged.

1. **Passages.** The tier is built for the clean-pool passages that no corrected 13-word window finds (1,182 of
   1,600: 234 development, 948 main), which are exactly the controls of the corrected analysis. The other 418
   are already counted as found and are out of the controls; giving them a similarity score would change nothing.
2. **Punctuation.** Each passage's text is normalised (curly quotes and apostrophes straightened, ellipsis
   character to "...", as `exposure.quote_recheck.normalise`) before it is cut into 8-word windows and embedded, so
   that the windows can match the Pile's books at all.

The three development passages searched on 2026-12-04 were lost with the container's data and are searched again
with the rest. Development split first; the main split with the same code after.

**Sensitivity check (a), how it is run (2026-12-07, before any event-study result with it).** Because the tier is
built on the corrected controls, check (a) is `event_study.run --split <split> --likely`: the corrected analysis
(`--corrected`) with every `likely` or `ambiguous` passage also removed from the controls. Development split first.
Check (b), likely passages moved to the treated side, needs their best-matching documents dated first and comes
after. A code fix found on the development split, before any similarity was used in a result: passages with no
candidate carried a missing similarity that pandas turns into NaN, which the tier rule read as "ambiguous"; it is now
read as "no candidate", which the registered rule makes `clean` (tests/test_exposure.py).

**Result (2026-12-07), likely tier and sensitivity check (a).** Tier of the 1,182 corrected controls (registered
thresholds: likely >= 0.85, clean < 0.50):

| Split | clean | ambiguous | likely |
| --- | --- | --- | --- |
| dev | 200 | 30 | 4 |
| main | 793 | 112 | 43 |

Check (a), the corrected analysis with likely and ambiguous passages removed from the controls (primary statistic,
item bootstrap):

| Split | Corrected groups | Check (a) | Controls used | Pre-trend, check (a) |
| --- | --- | --- | --- | --- |
| dev | -0.04 (-0.13 to +0.05), n = 221 | -0.06 (-0.15 to +0.03), n = 221 | 200 of 234 | -0.01 (-0.10 to +0.08), not flagged |
| main | -0.02 (-0.07 to +0.03), n = 868 | **-0.02 (-0.06 to +0.03), n = 868** | 793 of 948 | -0.02 (-0.06 to +0.03), not flagged |

No verdict changes. Removing the 155 main-split controls that look like the Pile moves the estimate by less than
0.01 and the interval still covers zero, so near-duplicate controls are not what holds the effect at zero. Check (b),
likely passages moved to the treated side, is next and needs their best-matching documents dated first.

## 2026-12-08: sensitivity check (b), how it is run (fixed before any check (b) date or effect is seen)

Check (b) as registered on 2026-12-04: `likely` passages leave the controls and join the treated side at the
training step of their best-matching document's first read, if that document can be dated. Details, all fixed now:

1. **Which document.** The candidate with the highest similarity in the likely tier (`best_doc`, an infini-gram
   document of `v4_piletrain_llama`), and only that one; other copies of its window are not dated.
2. **Dating.** As `exposure.date_items`: the 8-word window that retrieved that document is the needle; Pythia's
   document is the nearest one holding the needle's GPT-NeoX tokens (`pile_order.find_neox_docs`); its training
   samples are read and a sample counts only if the needle is in it (verified). `t0` is the first verified step.
   `src/exposure/date_likely.py`, resumable, writes `data/exposure/lambada_likely_first_exposure.parquet`.
3. **Groups.** On top of the corrected analysis (`--corrected`), `event_study.run --split <split> --likely-treated`
   moves every dated `likely` passage to the exposed group with that `t0`, subject to the same timing filter as
   every exposed passage. A `likely` passage that is not dated, or fails the timing filter, is in neither group.
   `ambiguous` passages stay in the controls, as registered (check (a) is the one that drops them).
4. **Order.** Development split (4 likely passages) first; the main split (43) with the same code after.
   Reported beside the main estimate; cannot change any H1-H5 verdict.

**Development result (2026-12-08), check (b).** Of the 4 development `likely` passages, 3 have their best-matching
document dated (one document was found in Pythia's data but the window was in none of its training samples, so it
is not dated and leaves the controls); 2 pass the timing filter and join the exposed group.

| Split | Corrected groups | Check (a) | Check (b) | Pre-trend, check (b) |
| --- | --- | --- | --- | --- |
| dev | -0.04 (-0.13 to +0.05), n = 221 | -0.06 (-0.15 to +0.03), n = 221 | -0.05 (-0.13 to +0.04), n = 223 | -0.02 (-0.12 to +0.07), not flagged |

Code fixed on the development split; the main split is run with it unchanged.

**Main result (2026-12-08), check (b).** Of the 43 main `likely` passages, 38 have their best-matching document
dated and 31 pass the timing filter; the 5 undated leave the controls.

| Split | Corrected groups | Check (a) | Check (b) | Pre-trend, check (b) |
| --- | --- | --- | --- | --- |
| main | -0.02 (-0.07 to +0.03), n = 868 | -0.02 (-0.06 to +0.03), n = 868 | **-0.01 (-0.06 to +0.03), n = 899** | -0.02 (-0.07 to +0.03), not flagged |

No verdict changes. Both registered sensitivity checks of the likely tier leave the estimate within 0.01 of the
corrected one, with intervals covering zero.

## 2026-12-10: second model size, Pythia 1.4B (exploratory extension, fixed before any 1.4B score exists)

**Why.** AGENTS.md lists 410M, 1.4B and 2.8B; the study so far is 410M only, and the paper names larger models as
the open question. Hand validation, the other open step, waits on two people. Every standard Pythia model reads
the same data in the same order, so each passage's first read (`t0`), copy counts, split, tiers and matching rule
carry over unchanged; only scores are new.

**What, all fixed now.** `EleutherAI/pythia-1.4b` (standard data) is scored with the frozen CPU scorer
(`evals.score_cpu --model EleutherAI/pythia-1.4b`) on the same items and the same 30 checkpoints. The frozen event
study is rerun unchanged for that model: as registered, with the placebo, and with the corrected groups once the
162 newly found passages are scored too. Matching uses the 1.4B model's own early-training difficulty, by the
registered rule. Development split first; the main split with the same code after. Reported beside the 410M
estimates as an exploratory extension, added after the main results were seen; it cannot change any H1-H5
verdict, which stay those of the registered 410M analysis. 2.8B and the deduplicated models are not started.

**Development split result (2026-12-10).** Scored on all 30 checkpoints (final accuracy 0.621, against 0.543 for 410M
on the same passages); frozen event study, no code or threshold changed except the `--model` file naming.
`figures.paper_numbers.post_effect` gained a `model` argument to read these files; the 410M dev numbers it returns
are unchanged.

| Model | Registered, mean of k = 0..8 | Pre-trend | Placebo |
| --- | --- | --- | --- |
| 410M | -0.03 (-0.13 to +0.07), n = 173 | not flagged | +0.01 (-0.09 to +0.11), n = 160 |
| 1.4B | +0.05 (-0.03 to +0.14), n = 173 | +0.01 (-0.07 to +0.09), not flagged | +0.04 (-0.03 to +0.12), n = 160 |

On dev, the 1.4B estimate is no larger than its own placebo, and both intervals cover zero. The code is now fixed
for the main split: the 162 quote passages and the 2,166 main-split passages are being scored with the same command,
and the main split is read only after both finish.

**Development split, corrected groups (2026-12-10).** The 162 quote passages are scored for 1.4B
(`event_study.corrected --assemble --split dev --model pythia-1.4b`, then `event_study.run` with each flag):

| Group | 410M | 1.4B | 1.4B pre-trend |
| --- | --- | --- | --- |
| Corrected | -0.04 (-0.13 to +0.05), n = 221 | +0.04 (-0.03 to +0.12), n = 221 | -0.01 (-0.08 to +0.07), not flagged |
| Check (a), near copies dropped | -0.06 (-0.15 to +0.03), n = 221 | +0.04 (-0.04 to +0.12), n = 221 | -0.01 (-0.08 to +0.07), not flagged |
| Check (b), near copies moved | -0.05 (-0.13 to +0.04), n = 223 | +0.04 (-0.03 to +0.12), n = 223 | -0.01 (-0.08 to +0.07), not flagged |

The corrected groups move the 1.4B dev estimate by at most 0.01; every interval covers zero.

**Main split result (2026-12-12).** Scored on all 30 checkpoints (final accuracy 0.599, against 0.490 for 410M on
the same passages). Run with the code fixed on dev on 2026-12-10, with nothing changed; this is the first look at
any 1.4B main-split number. Mean of k = 0..8, 95% item-bootstrap intervals:

| Group | 410M | 1.4B | 1.4B pre-trend (all) |
| --- | --- | --- | --- |
| Registered | -0.04 (-0.09 to +0.01), n = 704 | +0.03 (-0.01 to +0.08), n = 704 | +0.03 (-0.03 to +0.08), not flagged |
| Placebo | +0.04 (-0.02 to +0.10), n = 640 | +0.04 (-0.01 to +0.08), n = 640 | -0.00 (-0.05 to +0.05), not flagged |
| Corrected | -0.02 (-0.07 to +0.03), n = 868 | +0.04 (-0.00 to +0.08), n = 868 | +0.02 (-0.03 to +0.06), not flagged |
| Check (a), near copies dropped | -0.02 (-0.06 to +0.03), n = 868 | +0.04 (+0.00 to +0.09), n = 868 | +0.02 (-0.03 to +0.06), not flagged |
| Check (b), near copies moved | -0.01 (-0.06 to +0.03), n = 899 | +0.03 (-0.01 to +0.07), n = 899 | +0.01 (-0.03 to +0.06), not flagged |

Reading, written before any further analysis. For 1.4B the registered estimate (+0.03) is the same size as its own
placebo (+0.04), in which clean passages get fake first reads. One of the five rows (check (a), +0.043, interval
+0.003 to +0.085) just excludes zero; it is one of five overlapping groups with no multiplicity correction, and it
does not exceed the placebo, so it is not read as an exposure effect. In the registered 1.4B run the earliest-`t0`
third has a flagged pre-trend (+0.11, +0.00 to +0.21), so that stratum is not read causally; the pooled pre-trend
is not flagged. The second model size therefore shows no exposure jump beyond what fake first reads produce, as
for 410M. Exploratory; no H1-H5 verdict changes.

## 2026-12-14: third model size, Pythia 2.8B (exploratory extension, fixed before any 2.8B score exists)

**Why.** AGENTS.md lists 410M, 1.4B and 2.8B; 410M (registered) and 1.4B (exploratory, 2026-12-10 to 12-12) are
done. Hand validation still waits on two people.

**What, all fixed now.** Exactly the 1.4B protocol, with nothing changed: `EleutherAI/pythia-2.8b` (standard data)
scored with the frozen CPU scorer in float32 on the same passages and the same 30 checkpoints; the frozen event
study (`event_study.run --model pythia-2.8b`) as registered, with the placebo and with the corrected and near-copy
groups; development split first, the main split read only after the dev numbers are logged. A memory check on
20 development passages at the final checkpoint (scratch tag, deleted afterwards, not analysed) comes first,
because float32 weights take about 11 GB of the machine's 15 GB. If it does not fit, the extension stops and is
reported as not run; no lower precision is substituted, since the other sizes were scored in float32. Reported
beside 410M and 1.4B as exploratory; it cannot change any H1-H5 verdict. The deduplicated models are not started.

**Memory check result (2026-12-14): not run.** Pythia 2.8B in float32 scored 20 development passages at step
143,000 with peak memory about 15.2 GB of 16 GB; on 100 passages the kernel killed it for lack of memory (exit
137, about 15.1 GB used when killed). The scorer already runs one passage at a time, so no setting lowers the
peak further, and the rule above forbids lower precision. The 2.8B extension is therefore stopped and reported
as not run. Scratch scores were deleted unread. Even had it fitted, 20 passages took 43 s, about 50 CPU hours for
both splits. A machine with at least 24 GB of memory, or a GPU, would allow it with the same protocol.

## 2026-12-15: deduplicated run, Pythia 410M-deduped (pre-registered secondary check, fixed before any score)

**Why.** AGENTS.md keeps the deduplicated run as the secondary check of dose; its dating was done on 2026-12-03
(`exposure.date_dedup`). 410M-deduped fits in memory and costs about 3.5 CPU hours.

**What, all fixed now.** `EleutherAI/pythia-410m-deduped` scored with the frozen CPU scorer on the same passages
and the same 30 checkpoints (`evals.score_cpu --model EleutherAI/pythia-410m-deduped`). `event_study.assemble
--model pythia-410m-deduped` takes each passage's first read and copy count from the deduplicated dating
(`lambada_dedup_first_exposure.parquet`, `lambada_dedup_dates.parquet`) instead of the standard one. Tiers:
clean passages stay clean; a confirmed passage with a verified deduplicated date stays confirmed with that date;
a confirmed passage with no verified deduplicated date (dev 18 of 221, main 58 of 886) is set aside, on neither
side. The registered timing filter is applied to the deduplicated dates (dev 164, main 669 pass before matching).
The frozen event study then runs unchanged, as registered and with the placebo; matching uses the deduplicated
model's own early difficulty by the registered rule. The corrected and near-copy groups are not run: their extra
passages are dated only in the standard run. Development split first; main read only after the dev numbers are
logged. Reported as AGENTS.md's secondary check beside the standard run; because deduplication changed the whole
data distribution it does not change any H1-H5 verdict, and the standard run's copy count stays the main dose
measure.

**Development split result (2026-12-15).** Scored on all 30 checkpoints (final accuracy 0.505, against 0.543 for
standard 410M on the same passages). Tiers after the deduplicated dating: 203 confirmed, 18 set aside, 320 clean.
Frozen event study, nothing changed:

| Run | Registered, mean of k = 0..8 | Pre-trend | Placebo |
| --- | --- | --- | --- |
| 410M standard | -0.03 (-0.13 to +0.07), n = 173 | not flagged | +0.01 (-0.09 to +0.11), n = 160 |
| 410M deduplicated | -0.01 (-0.10 to +0.09), n = 164 | -0.04 (-0.15 to +0.08), not flagged | +0.06 (-0.06 to +0.17), n = 160 |

Both intervals cover zero and no timing stratum is flagged. The code is now fixed for the main split, which is
read only after its scoring finishes.

**Main split result (2026-12-15).** Scored on all 30 checkpoints with the code fixed on dev (final accuracy 0.500,
against 0.490 for standard 410M on the same passages; 3.6 CPU hours with dev). Frozen event study, nothing changed:

| Run | Registered, mean of k = 0..8 | Pre-trend | Placebo |
| --- | --- | --- | --- |
| 410M standard | -0.04 (-0.09 to +0.01), n = 704 | not flagged | +0.04 (-0.02 to +0.10), n = 640 |
| 410M deduplicated | -0.03 (-0.08 to +0.02), n = 669 | -0.03 (-0.07 to +0.02), not flagged | +0.05 (-0.01 to +0.10), n = 640 |

No timing stratum is flagged (terciles -0.03, -0.01, -0.04, all intervals cover zero). The secondary check agrees
with the standard run: no post-exposure rise on the deduplicated model either, and the estimate sits below the
placebo. Missed exposure biases this toward zero, as in the main run. Exploratory and secondary; no H1-H5 verdict
changes.

## 2026-12-17: deduplicated run at the second size, Pythia 1.4B-deduped (exploratory, fixed before any score exists)

**Why.** AGENTS.md lists the `-deduped` version of every model size. 410M-deduped is done (2026-12-15) and
1.4B fits in memory (2.8B does not, 2026-12-14), so 1.4B-deduped is the last deduplicated model this machine
can run. It costs about 10 CPU hours across both splits.

**What, all fixed now.** Exactly the 410M-deduped procedure of 2026-12-15, with only the model changed:
`evals.score_cpu --model EleutherAI/pythia-1.4b-deduped` on the same passages and the same 30 checkpoints;
`event_study.assemble --model pythia-1.4b-deduped` takes read dates and copy counts from the deduplicated dating
(both deduplicated models read the same data in the same order), sets aside confirmed passages with no verified
deduplicated date, and the frozen event study runs unchanged, as registered and with the placebo. No corrected or
near-copy groups. Development split first; main read only after the dev numbers are logged. Reported beside the
other three models as exploratory; it does not change any H1-H5 verdict.

**Development split result (2026-12-17).** Scored on all 30 checkpoints in 2.5 hours (final accuracy 0.634,
against 0.621 for standard 1.4B on the same passages). Tiers as for 410M-deduped: 203 confirmed, 18 set aside,
320 clean. Frozen event study, nothing changed:

| Run | Registered, mean of k = 0..8 | Pre-trend | Placebo |
| --- | --- | --- | --- |
| 1.4B standard | +0.05 (-0.03 to +0.14), n = 173 | not flagged | +0.04 (-0.03 to +0.12), n = 160 |
| 1.4B deduplicated | +0.00 (-0.09 to +0.09), n = 164 | -0.03 (-0.12 to +0.06), not flagged | +0.07 (-0.02 to +0.17), n = 160 |

The interval covers zero, the estimate is below the placebo, and no timing stratum is flagged. The code is now
fixed for the main split, which is read only after its scoring finishes.

**Main split result (2026-12-17).** Scored on all 30 checkpoints with the code fixed on dev, in 10.3 hours (final
accuracy 0.604, against 0.599 for standard 1.4B on the same passages). Frozen event study, nothing changed:

| Run | Registered, mean of k = 0..8 | Pre-trend | Placebo |
| --- | --- | --- | --- |
| 1.4B standard | +0.03 (-0.01 to +0.08), n = 704 | not flagged (one stratum flagged) | +0.04 (-0.01 to +0.08), n = 640 |
| 1.4B deduplicated | +0.05 (+0.002 to +0.09), n = 669 | -0.00 (-0.05 to +0.05), not flagged | +0.03 (-0.02 to +0.07), n = 640 |

No timing stratum is flagged (terciles +0.00, -0.02, +0.01). The interval excludes zero, narrowly. Read with the
rule used for the 1.4B near-copy check (2026-12-12): this is one of many exploratory estimates with no
multiplicity correction, and its own placebo gives +0.03 with fake read dates, so the excess over the placebo is
about +0.02 nats and the two intervals overlap almost entirely. It is reported as it is, the second exploratory
estimate whose interval excludes zero (after the 1.4B check dropping near copies), and not read as an exposure
effect. Across the four models the estimates are
-0.04 and -0.03 (410M, standard and deduplicated) and +0.03 and +0.05 (1.4B), each beside a placebo of +0.03 to
+0.05. No H1-H5 verdict changes.
