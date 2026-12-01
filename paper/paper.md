---
title: "Seen or Solved? Dating When a Language Model Read Its Test Questions, and What Reading Them Did"
author: "UofT AI Project X 2026, Research stream · code and data: github.com/Eternal128/ProjectX"
date: "Working draft, {{DATE}}. Results marked as pending are not yet run; nothing in them is estimated."
---

<div class="abstract">

## Abstract

Benchmark curves over training are how the field answers "what is progress?" for language models, yet
a score can rise because the model became more capable or because it read the test items during
training. Static contamination checks say whether an item appears in the training data; they cannot
say when it was read or what reading it did to the score. Pythia's training data and its exact
training order are public, so we find LAMBADA, SciQ, ARC-Easy, PIQA and TriviaQA items in the Pile,
trace every copy to the 1,024-sequence batch that trained on it, and date each item's first exposure to
the training step. Under 1% of the multiple-choice and trivia questions appear in the Pile, but 22.7%
of LAMBADA passages do (1,169 of 5,153; 95% CI 21.6 to 23.9%), and we date 1,107 of them, verifying
1,736 of 1,902 copies byte for byte inside the training batch. In a pilot on Pythia 410M, passages the
model had read were not answered more accurately at the final checkpoint (48.7% vs 52.7%, intervals
overlapping). {{ABSTRACT_RESULT}} We describe an event study around each passage's first exposure,
following Lesci et al. (2024), and an exposure-aware item response model, both pre-registered, and
release the dating pipeline.

</div>

## Introduction

Pythia 2.8B's accuracy on SciQ climbs from 21.9% to 82.9% in its first 13,000 training steps, about
9% of training, and adds only 5.3 more points over the remaining 91% (Biderman et al., 2023a). Curves
like this are how we read progress in language models. But Pythia learned from the Pile (Gao et al.,
2020), a public collection of web text, books and papers, and benchmark items circulate on the web.
If part of a curve's rise is the model recalling questions it read, the curve overstates what the
model can do on questions it has never seen, and the overstatement can grow or shrink as training goes
on.

Contamination checks ask whether a test item occurs in the training data (Brown et al., 2020; Dodge
et al., 2021; Sainz et al., 2023; Elazar et al., 2024) or whether a model behaves as if it saw it
(Golchin and Surdeanu, 2024; Oren et al., 2024). They do not say *when* the model read the item, whether
reading it changed the model's answer, or how much of a progress curve such reading adds up to. Lesci
et al. (2024) estimate memorisation causally for Pythia's training sequences with a
difference-in-differences design; benchmark items, and their effect on measured progress, remain
unstudied.

**Because Pythia's training data and its order are public, we can date the moment each benchmark item
was first read and measure what reading it did to the model's score.**

Our contributions:

- **Exposure dating at the step level.** We search the Pile for 5,214 multiple-choice items and all
  5,153 LAMBADA passages, map each copy from its Pile document to Pythia's training sample and step,
  and confirm the copy inside the actual training batch. We date 1,107 LAMBADA passages and show the
  same passage is read at very different steps across ten training runs (Section 3, Figures 2 and 3).
- **A measured, small amount of exposure for most benchmarks.** Under 1% of SciQ, ARC-Easy, PIQA and
  TriviaQA questions appear in the Pile, against 22.7% of LAMBADA passages (Section 3.3, Table 1).
- **The effect of reading on the score.** An event study around each passage's first read, with a
  pre-trend test and matched clean passages, and an exposure item response model with its
  counterfactual curve (Sections 4 and 5, Figures 5 and 6). {{CONTRIB_RESULT}}

<figure>
<img src="figures/teaser.svg" alt="LAMBADA accuracy over training for passages found in the Pile and not found">
<figcaption>Figure 1. {{TEASER_CAPTION}}</figcaption>
</figure>

## Related work

**Contamination.** GPT-3's authors measured overlap between benchmarks and training data and its effect
on scores (Brown et al., 2020); later work documented test sets inside web corpora (Dodge et al., 2021;
Elazar et al., 2024), called for per-benchmark contamination reports (Sainz et al., 2023), and detected
contamination from model behaviour alone (Golchin and Surdeanu, 2024; Oren et al., 2024). Controlled
studies insert test data into pre-training and measure the gain (Magar and Schwartz, 2022; Jiang et al.,
2024; Zhou et al., 2023). We instead use the natural, dated exposure in a public training run, so the
"insertion" is the one the model actually received.

**Memorisation in Pythia.** Biderman et al. (2023b) study which training sequences Pythia reproduces
verbatim; Carlini et al. (2023) relate memorisation to model size, duplication and context; Tirumala
et al. (2022) follow memorisation through training. Lesci et al. (2024) estimate the causal effect of
training on a sequence with a difference-in-differences design across Pythia checkpoints; our event
study adapts their design to benchmark items, scored the way the benchmark scores them.

**Item response theory for evaluation.** Maia Polo et al. (2024) use item response theory (IRT) to
evaluate language models on fewer items; we add an exposure term to a two-parameter logistic model
(Embretson and Reise, 2000) so ability and recall are estimated together.

**Measuring progress.** Schaeffer et al. (2023) show that apparent jumps in ability can come from the
choice of metric; Mirzadeh et al. (2025) show scores fall when familiar problems are reworded. Both
question whether benchmark gains are the capability they appear to be; we ask how much of the gain is
the model having read the test.

## Setting and data

### Pythia and its training order

Pythia is a suite of models trained on the Pile in one fixed, published order, each step a batch of
1,024 sequences of 2,049 tokens, for 143,000 steps, with 154 checkpoints saved (Biderman et al.,
2023a). We study Pythia 410M, trained on the standard (not deduplicated) Pile. EleutherAI's
PolyPythias rerun the 410M model with nine further data-order seeds (van der Wal et al., 2025), which we
use to date the same items in ten runs.

### Benchmarks and scoring

We use benchmarks published before the Pile (end of 2020) on which the model scores clearly above
chance: LAMBADA (Paperno et al., 2016), SciQ (Welbl et al., 2017), ARC-Easy (Clark et al., 2018) and
PIQA (Bisk et al., 2020), with a 500-question sample of TriviaQA (Joshi et al., 2017) for the Pile
search only. Multiple-choice items are scored as the evaluation harness does (Gao et al., 2023): the
choice with the highest summed log-probability. A LAMBADA passage is correct when every token of the
final word is the model's top prediction. For every item and checkpoint we store correctness $y$ and the
log-probability of the right answer, $\log p$. Our scoring reproduces EleutherAI's published accuracy
for Pythia 410M within 0.4 points on SciQ, ARC-Easy and PIQA at all ten checkpoints we compared
(Table 1).

<table>
<caption>Table 1. Benchmarks, scoring check and how much of each is in the Pile. Accuracy is Pythia 410M
at step 143,000 (ours / EleutherAI's published). "Found" is the share of searchable items whose
13-word window occurs in the Pile, with 95% Wilson intervals; LAMBADA counts all 5,153 passages.</caption>
<thead><tr><th>Benchmark</th><th class="num">Items</th><th class="num">Chance</th><th class="num">Accuracy</th><th class="num">Found in the Pile</th><th class="num">Dated</th></tr></thead>
<tbody>
<tr><td>LAMBADA</td><td class="num">5,153</td><td class="num">0</td><td class="num">51.8 / 51.6<sup>a</sup></td><td class="num">1,169 (22.7%, 21.6 to 23.9)</td><td class="num">1,107</td></tr>
<tr><td>SciQ</td><td class="num">1,000</td><td class="num">25</td><td class="num">81.5 / 81.1</td><td class="num">4 of 449 (0.9%, 0.4 to 2.3)</td><td class="num">all found</td></tr>
<tr><td>ARC-Easy</td><td class="num">2,376</td><td class="num">25</td><td class="num">51.9 / 52.1</td><td class="num">8 of 1,554 (0.5%, 0.3 to 1.0)</td><td class="num">all found</td></tr>
<tr><td>PIQA</td><td class="num">1,838</td><td class="num">50</td><td class="num">66.7 / 66.8</td><td class="num">1 of 121 (0.8%, 0.1 to 4.5)</td><td class="num">all found</td></tr>
<tr><td>TriviaQA</td><td class="num">500</td><td class="num">0</td><td class="num">not scored</td><td class="num">4 of 500 (0.8%); 0 with the answer</td><td class="num">n/a</td></tr>
</tbody></table>

<p style="font-size:8.5pt">a. On a seeded 500-passage sample; EleutherAI's figure is on all 5,153.
Most PIQA goals (1,042) and some SciQ and ARC-Easy questions are too short to search with a 13-word
window and are left out of the denominators.</p>

### Finding test items in the Pile

We query the infini-gram index of the Pile (Liu et al., 2024) with long n-grams: the first and last 13
words of each question, and for LAMBADA the last 13 words of the passage ending in the answer word, so
a hit means the passage and its answer were in the training data. Whole-question exact matches find 14
of the 5,214 SciQ, ARC-Easy and PIQA questions, two of them with the answer nearby. Exact matching
misses reworded copies, so every share here is a lower bound (Section 7).

<figure>
<img src="figures/coverage.svg" alt="Share of each benchmark found in the Pile" style="width:72%">
<figcaption>Figure 2. LAMBADA is the only benchmark with substantial exposure: about a quarter of
its passages are in the Pile, against under 1% of the question-answering benchmarks (500-item samples
for LAMBADA and TriviaQA here; 95% Wilson intervals).</figcaption>
</figure>

### Dating each read to a training step

infini-gram returns a document in the Pile, not a training step. We locate the same document in
Pythia's tokenised Pile and follow GPT-NeoX's index maps (the document order, the sample boundaries
and the shuffle, seed 1234) from document to the 2,049-token training sample that holds the copy, and
from the sample to its position in training; step $=\lfloor \text{position}/1024\rfloor+1$. We rebuilt
the index maps from per-document token counts with GPT-NeoX's own recipe; our rebuild is byte-identical
to EleutherAI's published files. Every dated copy is then **checked inside the training sample itself**
by reading those 2,049 tokens from the preshuffled training data: 1,736 of 1,902 LAMBADA copies are
confirmed there (the rest fall after training ends or across a sample boundary). An item's first
exposure $t_0$ is the earliest step among its confirmed copies, and $n$ counts confirmed copies read by
a given checkpoint. For the ten-run comparison we rebuilt the PolyPythias' index maps the same way; one
published file (seed 2) was damaged, and our rebuild agrees with every intact entry.

The result is 1,107 dated LAMBADA passages (Figure 3). 877 of them pass the pre-registered timing filter:
at least three of the 30 study checkpoints before $t_0$, and $t_0$ between 10% and 90% of training.
That is more than four times the pre-registered minimum of 200, so the fallback in our plan (widening
the exposure definition) was not needed. Copies per passage are few: 1 to 14, mostly one (608 passages)
or two (439), and almost all come from Books3 and BookCorpus2.

<figure>
<img src="figures/dates.svg" alt="Histogram of first-read steps" style="width:72%">
<figcaption>Figure 3. First reads are spread across all of training, so most dated passages can be
studied before and after their read: 877 of 1,107 fall in the usable window (shaded).</figcaption>
</figure>

<figure>
<img src="figures/seeds.svg" alt="First-read step of ten passages in ten training runs" style="width:72%">
<figcaption>Figure 4. The same passage is read at very different points in different training runs.
Across the 128 found items dated in all ten 410M runs, the median spread between the earliest and latest
first read is 112,925 steps, and 80% of the variance in first-read step lies within a passage across
runs. This makes the read time close to random with respect to the passage.</figcaption>
</figure>

## Method

<figure>
<img src="figures/method.svg" alt="The pipeline in four steps">
<figcaption>Figure 5. The pipeline: find each item in the Pile, date the step that read it, score the
model at checkpoints around that step, and compare with matched passages it never read.</figcaption>
</figure>

### Study items and the development split

The event study and the IRT model use LAMBADA, the only benchmark with enough exposed items. Exposed
items are the 1,107 dated passages; the timing filter keeps 877. Because copies come almost entirely
from books, clean comparison items are drawn from LAMBADA too: a seeded pool of 1,600 of the 3,984
passages not found in the Pile. Passages found but not dated are left out. A seeded 20% of each group
(221 exposed, 320 clean) forms a development split on which all analysis code and thresholds are
written and fixed before the remaining 80% is analysed once. We score every study item at 30
checkpoints, denser early in training (steps 512 to 143,000).

### Event study

Following Lesci et al. (2024), we compare each exposed passage with itself before and after its first
read, against matched clean passages over the same checkpoints. Event time $k$ counts checkpoints from
the read: $k=0$ is the first checkpoint at or after $t_0$, and $k=-1$ the last one before it. Each
exposed passage $i$ is matched to the five clean passages with the closest mean $\log p$ over the
checkpoints before 10% of training, which every kept $t_0$ follows, so matching is never affected by
exposure. With $C(i)$ the matches,

$$d_i(k)=\big[\log p_i(k)-\log p_i(-1)\big]-\frac{1}{|C(i)|}\sum_{c\in C(i)}\big[\log p_c(k)-\log p_c(-1)\big],\qquad \text{Effect}(k)=\frac{1}{N}\sum_i d_i(k).$$

We report $\text{Effect}(k)$ for $k=-5,\dots,8$ with 95% intervals from 2,000 bootstrap resamples of
exposed passages. **Pre-trend test:** the mean of $d_i(k)$ over $k\le -2$; if its interval excludes zero,
exposed passages were already diverging before the read and we do not read that group's estimate
causally. Results are also reported in three strata of $t_0$. The event study uses $\log p$ only; the
IRT model uses $y$ only.

Because read times differ across passages, this is a staggered design. Each passage's change is
measured against its own clean matches over the same checkpoints, which avoids comparisons against
already-exposed units that bias two-way fixed-effects estimators in staggered designs (Callaway and
Sant'Anna, 2021; Sun and Abraham, 2021).

### Exposure item response model

For item $i$ and checkpoint $t$ of one model,

$$P(y_{it}=1)=\sigma\!\big(a_i\,(\theta_t-b_i+\delta_{it}E_{it})\big),\qquad \delta_{it}=\delta_0+\delta_1\log(1+n_{it})+\delta_2\,\theta_t,$$

where $\theta_t\sim\mathcal N(0,1)$ is the ability at checkpoint $t$, $b_i$ the item's difficulty,
$a_i>0$ its discrimination, and $E_{it}=1$ once the item has been read before checkpoint $t$. The
model is fitted in stages, each moving on only when the previous one passes: a single shared $\delta$
by maximum a posteriori, checked by recovering known parameters from simulated data; then the dose
($\delta_1$) and ability ($\delta_2$) terms, again with recovery; then stochastic variational inference
in NumPyro (Phan et al., 2019) for intervals. A standard two-parameter model without the exposure term
is fitted for comparison. The share of progress due to exposure between two checkpoints is
$M=(\Delta\text{Acc}_\text{observed}-\Delta\text{Acc}_{E=0})/\Delta\text{Acc}_\text{observed}$, where
$\Delta\text{Acc}_{E=0}$ is the predicted change with every $E$ set to 0.

## Results

### Pilot: read passages are not answered better

In a pilot on a seeded sample of 500 LAMBADA passages scored at ten checkpoints, the 117 passages found
in the Pile were not answered more accurately than the 383 not found: 48.7% (95% CI 39.3 to 58.1)
against 52.7% (48.0 to 57.7) at step 143,000, with overlapping intervals at every checkpoint. This
compares different passages, so it is descriptive: found passages may be harder, and many were read late.
The event study below compares each passage with itself.

### Does reading a passage cause a jump?

{{EVENT_RESULT}}

### How large is the effect, and does it grow with copies?

{{IRT_RESULT}}

### How much of measured progress is exposure?

{{SHARE_RESULT}}

### Does the effect depend on ability?

{{H4_RESULT}}

### Do accuracy and ability agree on when progress happens?

{{H1_RESULT}}

### Does the effect transfer to reworded passages?

H5 needs paraphrases of a sample of exposed passages, scored at the same checkpoints. It has not been
run, and we make no claim about it.

## Robustness

{{ROBUST_STRATA}}

{{AUDIT_RESULT}}

{{NUTS_CHECK}}

{{ROBUST_SPLIT}}

<div class="pending">Not yet run: the deduplicated 410M model (its dates are not computed) and the
ten-run comparison as a second test of the read's effect.</div>

## Discussion and limitations

**Missed exposure biases effects toward zero.** Exact 13-word matching misses reworded, reformatted or
partial copies, so some "clean" passages were in fact read. Any effect we estimate is therefore a lower
bound on the effect of reading, and any share of progress a lower bound on exposure's share.

**Exposure is concentrated in one benchmark.** Under 1% of SciQ, ARC-Easy, PIQA and TriviaQA questions
appear in the Pile, so for those benchmarks exposure cannot explain much of the progress curve at all;
the causal analysis is a LAMBADA analysis. LAMBADA's passages come from novels, and so do nearly all of
their copies in the Pile: being exposed is confounded with "comes from a book the Pile contains", which
is why clean comparisons are drawn from LAMBADA and matched on early difficulty.

**Scale and runs.** We study one size (410M) on CPU hardware; larger Pythia models and the deduplicated
runs are planned. Copy counts are low (mostly one or two), so the dose term is estimated over a narrow
range.

**Hand validation.** Each dated copy is verified byte for byte inside its training sample, which makes
false exposure dates unlikely for the confirmed tier. The planned hand validation of tier precision,
including how many "clean" passages have reworded copies, has not yet been run.

## Conclusion

{{CONCLUSION}}

<div class="refs">

## References {.unnumbered}

Biderman, S. et al. (2023a). Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling. ICML 2023. https://proceedings.mlr.press/v202/biderman23a.html

Biderman, S., Prashanth, U. S., Sutawika, L., Schoelkopf, H., Anthony, Q., Purohit, S., Raff, E. (2023b). Emergent and Predictable Memorization in Large Language Models. NeurIPS 2023.

Bisk, Y., Zellers, R., Le Bras, R., Gao, J., Choi, Y. (2020). PIQA: Reasoning about Physical Commonsense in Natural Language. AAAI 2020.

Brown, T. B. et al. (2020). Language Models are Few-Shot Learners. NeurIPS 2020.

Callaway, B., Sant'Anna, P. H. C. (2021). Difference-in-Differences with multiple time periods. Journal of Econometrics 225(2):200–230.

Carlini, N., Ippolito, D., Jagielski, M., Lee, K., Tramèr, F., Zhang, C. (2023). Quantifying Memorization Across Neural Language Models. ICLR 2023.

Clark, P., Cowhey, I., Etzioni, O., Khot, T., Sabharwal, A., Schoenick, C., Tafjord, O. (2018). Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge. arXiv:1803.05457.

Dodge, J. et al. (2021). Documenting Large Webtext Corpora: A Case Study on the Colossal Clean Crawled Corpus. EMNLP 2021.

Elazar, Y. et al. (2024). What's In My Big Data? ICLR 2024.

Embretson, S. E., Reise, S. P. (2000). Item Response Theory for Psychologists. Lawrence Erlbaum Associates.

Gao, L. et al. (2020). The Pile: An 800GB Dataset of Diverse Text for Language Modeling. arXiv:2101.00027.

Gao, L. et al. (2023). A framework for few-shot language model evaluation. Zenodo, v0.4.0. doi:10.5281/zenodo.10256836.

Golchin, S., Surdeanu, M. (2024). Time Travel in LLMs: Tracing Data Contamination in Large Language Models. ICLR 2024.

Jiang, M., Liu, K. Z., Zhong, M., Schaeffer, R., Ouyang, S., Han, J., Koyejo, S. (2024). Investigating Data Contamination for Pre-training Language Models. arXiv:2401.06059.

Joshi, M., Choi, E., Weld, D. S., Zettlemoyer, L. (2017). TriviaQA: A Large Scale Distantly Supervised Challenge Dataset for Reading Comprehension. ACL 2017.

Lesci, P., Meister, C., Hofmann, T., Vlachos, A., Pimentel, T. (2024). Causal Estimation of Memorisation Profiles. ACL 2024. https://aclanthology.org/2024.acl-long.834/

Liu, J., Min, S., Zettlemoyer, L., Choi, Y., Hajishirzi, H. (2024). Infini-gram: Scaling Unbounded n-gram Language Models to a Trillion Tokens. COLM 2024.

Magar, I., Schwartz, R. (2022). Data Contamination: From Memorization to Exploitation. ACL 2022 (short papers).

Maia Polo, F., Weber, L., Choshen, L., Sun, Y., Xu, G., Yurochkin, M. (2024). tinyBenchmarks: evaluating LLMs with fewer examples. ICML 2024.

Mirzadeh, I., Alizadeh, K., Shahrokhi, H., Tuzel, O., Bengio, S., Farajtabar, M. (2025). GSM-Symbolic: Understanding the Limitations of Mathematical Reasoning in Large Language Models. ICLR 2025.

Oren, Y., Meister, N., Chatterji, N., Ladhak, F., Hashimoto, T. B. (2024). Proving Test Set Contamination in Black-Box Language Models. ICLR 2024.

Paperno, D. et al. (2016). The LAMBADA dataset: Word prediction requiring a broad discourse context. ACL 2016.

Phan, D., Pradhan, N., Jankowiak, M. (2019). Composable Effects for Flexible and Accelerated Probabilistic Programming in NumPyro. arXiv:1912.11554.

Sainz, O., Campos, J. A., García-Ferrero, I., Etxaniz, J., Lopez de Lacalle, O., Agirre, E. (2023). NLP Evaluation in trouble: On the Need to Measure LLM Data Contamination for each Benchmark. Findings of EMNLP 2023.

Schaeffer, R., Miranda, B., Koyejo, S. (2023). Are Emergent Abilities of Large Language Models a Mirage? NeurIPS 2023.

Sun, L., Abraham, S. (2021). Estimating dynamic treatment effects in event studies with heterogeneous treatment effects. Journal of Econometrics 225(2):175–199.

Tirumala, K., Markosyan, A., Zettlemoyer, L., Aghajanyan, A. (2022). Memorization Without Overfitting: Analyzing the Training Dynamics of Large Language Models. NeurIPS 2022.

van der Wal, O., Lesci, P., Müller-Eberstein, M., Saphra, N., Schoelkopf, H., Zuidema, W., Biderman, S. (2025). PolyPythias: Stability and Outliers across Fifty Language Model Pre-Training Runs. ICLR 2025.

Welbl, J., Liu, N. F., Gardner, M. (2017). Crowdsourcing Multiple Choice Science Questions. W-NUT 2017.

Zhou, K. et al. (2023). Don't Make Your LLM an Evaluation Benchmark Cheater. arXiv:2311.01964.

</div>

<div class="appendix-start"></div>

## Appendix A: settings and pre-registration {.unnumbered}

All settings live in `configs/` and every output records its config hash and git commit. Thresholds and
hypotheses were written before results (`docs/prereg_changes.md`). Changes so far: the infini-gram
request rate was lowered from 5 to 2 per second after rate limiting (operational, no result affected);
the event-study item set and development split were fixed on 30 November 2026, before any study score
existed. {{FREEZE_NOTE}}

Pre-registered hypotheses: H1, IRT ability and raw accuracy disagree on when progress speeds up or
stalls. H2, the log-probability of the right answer rises sharply right after exposure relative to
matched clean items, with no pre-trend. H3, the exposure term is positive and grows with copy count.
H4, the effect changes with ability. H5, gains transfer only partly to paraphrases.

Reproduction: `python -m event_study.lambada_split`, `python -m evals.score_cpu --tag lambada_<split>`,
`python -m event_study.assemble --split <split>`, `python -m event_study.run --split <split>`,
`python -m irt.run --split <split>`, `python -m figures.paper_figs`, `python paper/build.py`.
