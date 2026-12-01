---
title: "Seen or Solved? Dating When a Language Model Read Its Test Questions, and Measuring What Reading Them Did"
author: "UofT AI Project X 2026, Research stream · code, data and pre-registration: github.com/Eternal128/ProjectX"
date: "{{DATE}}"
---

<div class="abstract">

## Abstract {.unnumbered}

{{ABSTRACT}}

</div>

## Introduction

Pythia 2.8B's accuracy on SciQ climbs from 21.9% to 82.9% in its first 13,000 training steps, about
9% of training, and adds only 5.3 more points over the remaining 91% (Biderman et al., 2023a). Curves
like this are how the field answers "what is progress?" for language models. But a test score can rise
for two different reasons: the model got better at the task, or the model read the test during
training and remembered it. Pythia learned from the Pile (Gao et al., 2020), a public collection of
web text, books and papers, and test questions travel on the web. A curve that mixes the two reasons
overstates what the model can do on questions it has never seen.

Existing contamination checks ask whether a test item appears in the training data (Brown et al.,
2020; Dodge et al., 2021; Sainz et al., 2023; Elazar et al., 2024), or whether a model behaves as if it
saw it (Golchin and Surdeanu, 2024; Oren et al., 2024). Neither says *when* the model read an item or
*whether reading it changed the answer*. Appearing in the data is not the same as being learned: a
single pass over one copy, among 300 billion tokens, may leave no trace. The question that matters for
reading a progress curve is causal: **what did reading the test item do to the model's score on it?**

**Because Pythia's training data and the exact order it was read in are public, we can date the
moment each test item was first read and compare the model's answer just before and just after.**
The training order is a seeded shuffle that knows nothing about test sets, so the step at which a
test passage is read is, in effect, assigned at random. That turns one training run into a natural
experiment with thousands of treated passages, each with its own treatment date.

Our contributions:

- **Step-level exposure dating, verified.** We search the Pile for 5,214 multiple-choice questions and
  all 5,153 LAMBADA passages, trace every copy from its Pile document to the training sample and step
  that contained it, and confirm the copy byte for byte inside that sample. We date 1,107 LAMBADA
  passages and show that the same passage is read at very different steps in ten training runs
  (Section 4; Figures 3 and 4).
- **A precise picture of what is in the training data.** Under 1% of SciQ, ARC-Easy, PIQA and TriviaQA
  questions appear in the Pile, against 22.7% of LAMBADA passages, and an audit finds a further 18% of
  the remaining LAMBADA passages through other windows (Sections 4 and 7; Table 1).
- **The causal effect of reading on the score, with its limits.** A pre-registered event study with
  matched controls, a pre-trend test, a placebo test and a power analysis, and an exposure-aware item
  response model with full Bayesian uncertainty, which together measure the effect of reading and the
  share of measured progress it explains (Sections 5 and 6; Figures 6 and 7; Table 2). {{CONTRIB_RESULT}}

<figure>
<img src="figures/teaser.svg" alt="LAMBADA accuracy over training for passages found in the Pile and not found">
<figcaption>Figure 1. {{TEASER_CAPTION}}</figcaption>
</figure>

## Related work

**Contamination.** GPT-3's authors measured overlap between benchmarks and training data and how much
it changed scores (Brown et al., 2020). Later work documented test sets inside web corpora (Dodge et al.,
2021; Elazar et al., 2024), asked for contamination reports per benchmark (Sainz et al., 2023), and
detected contamination from a model's behaviour alone (Golchin and Surdeanu, 2024; Oren et al., 2024).
Controlled studies insert test data into pre-training on purpose and measure the gain (Magar and
Schwartz, 2022; Jiang et al., 2024; Zhou et al., 2023). We study the exposure a public model actually
received, at the step it received it, without retraining anything.

**Memorisation in Pythia.** Biderman et al. (2023b) ask which training sequences Pythia reproduces word
for word; Carlini et al. (2023) relate memorisation to model size, duplication and context; Tirumala et
al. (2022) follow it through training. Closest to us, **Lesci et al. (2024)** estimate the causal effect
of training on a sequence with a difference-in-differences design across Pythia checkpoints. We adapt
their design to test items scored the way their benchmark scores them, and ask what the effect means for
measured progress.

**Item response theory for evaluation.** Maia Polo et al. (2024) use item response theory (IRT) to
evaluate language models on fewer items. We add an exposure term to a two-parameter logistic model
(Embretson and Reise, 2000), so that a model's ability and its recall of read items are estimated
together.

**Is benchmark progress real?** Schaeffer et al. (2023) show that apparent jumps in ability can come from
the choice of metric, and Mirzadeh et al. (2025) that scores fall when familiar problems are reworded.
Both ask whether gains are the capability they appear to be. We ask a narrower question with a causal
answer: how much of the gain is the model having read the test.

## A natural experiment inside a training run

This section states exactly what we estimate and what has to be true for the estimate to mean what we
say. The method itself follows in Section 5.

**Setting.** Pythia is trained for 143,000 steps; each step reads one batch of 1,024 sequences of 2,049
tokens, in a fixed published order (Biderman et al., 2023a). Checkpoints saved at 154 steps let us score
the model as it was at each of them. For a test passage $i$, let $t_{0,i}$ be the first step whose batch
contained a copy of it, and let $Y_{it}$ be the log-probability the model gives to the passage's
correct final word at checkpoint $t$.

**What we want to know.** Imagine two versions of training that differ only in whether passage $i$'s
copies were in the batches. Write $Y_{it}(1)$ for the score in the version where it was read and
$Y_{it}(0)$ for the version where it was not. The effect of reading, $k$ checkpoints after the read, is

$$\tau(k)=\mathbb{E}\big[\,Y_{i,\,t_{0,i}+k}(1)-Y_{i,\,t_{0,i}+k}(0)\,\big],$$

averaged over the passages that were read. *In plain words: how much more confident is the model in
the right answer because it read the passage, compared with the same model had it not?* We never see
both versions, so $Y_{it}(0)$ after the read has to be inferred. Three assumptions make that possible.

**(A1) No anticipation.** A checkpoint saved at step $t$ has trained only on batches $1,\dots,t$, so it
cannot be affected by a passage read later. *This holds by construction*: before $t_{0,i}$,
$Y_{it}=Y_{it}(0)$ exactly.

**(A2) Parallel trends, given matching.** Had passage $i$ not been read, its score would have changed
over the same checkpoints like the scores of clean passages that started equally hard. *This is the
assumption that can fail*: for example, if read passages come from kinds of books the model gets better
at faster for other reasons. It cannot be proven, but it makes two predictions we test: read passages
should not already be pulling ahead before their read (the **pre-trend test**), and passages that were
*not* read, given a fake read date, should show no effect (the **placebo test**).

**(A3) Correct exposure.** Passages we call exposed were read at $t_{0,i}$, and passages we call clean
were not read. Exposed passages are confirmed inside the training batch itself (Section 4.3), so the
first half holds closely. The second half does not hold exactly: exact search misses reworded or partial
copies, so some "clean" passages were read. That biases any effect toward zero; Section 7 measures how
many clean passages are affected and how large the bias can be.

**Why the read date is as good as random.** The training order is produced by a seeded random shuffle
of fixed-length samples, chosen before training and blind to test sets. Whether a LAMBADA passage lands
at step 20,000 or step 100,000 therefore has nothing to do with the passage itself. We check this
directly: in ten Pythia 410M runs that differ only in their shuffle seed (van der Wal et al., 2025),
80% of the variation in a passage's first-read step is *within* the passage, across runs (Figure 4). The
remaining risk to (A2) is therefore not *when* a passage is read but *which* passages are in the Pile at
all, which matching on early difficulty and drawing controls from the same benchmark address.

## Data and exposure dating

### Model and benchmarks

We study Pythia 410M trained on the standard Pile. We use benchmarks released before the Pile (end of
2020) on which the model scores clearly above chance: LAMBADA (Paperno et al., 2016), SciQ (Welbl et
al., 2017), ARC-Easy (Clark et al., 2018) and PIQA (Bisk et al., 2020), with a 500-question sample of
TriviaQA (Joshi et al., 2017) for the search only. Multiple-choice items are scored as the evaluation
harness does (Gao et al., 2023): the choice with the highest summed log-probability. A LAMBADA passage
is answered correctly when every token of its final word is the model's top prediction. For every item
and checkpoint we store correctness $y$ and the log-probability of the right answer $\log p$. Our
scoring matches EleutherAI's published accuracy for Pythia 410M within 0.4 points on SciQ, ARC-Easy and
PIQA at all ten checkpoints we compared (Table 1).

<table>
<caption>Table 1. The benchmarks, a check of our scoring, and how much of each is in the Pile. Accuracy is
Pythia 410M at step 143,000, ours / EleutherAI's published. "Found" counts searchable items whose
13-word window occurs in the Pile, with 95% Wilson intervals; LAMBADA counts all 5,153 passages.</caption>
<thead><tr><th>Benchmark</th><th class="num">Items</th><th class="num">Chance</th><th class="num">Accuracy</th><th class="num">Found in the Pile</th><th class="num">Dated</th></tr></thead>
<tbody>
<tr><td>LAMBADA</td><td class="num">5,153</td><td class="num">0</td><td class="num">51.8 / 51.6<sup>a</sup></td><td class="num">1,169 (22.7%, 21.6 to 23.9)</td><td class="num">1,107</td></tr>
<tr><td>SciQ</td><td class="num">1,000</td><td class="num">25</td><td class="num">81.5 / 81.1</td><td class="num">4 of 449 (0.9%, 0.4 to 2.3)</td><td class="num">all</td></tr>
<tr><td>ARC-Easy</td><td class="num">2,376</td><td class="num">25</td><td class="num">51.9 / 52.1</td><td class="num">8 of 1,554 (0.5%, 0.3 to 1.0)</td><td class="num">all</td></tr>
<tr><td>PIQA</td><td class="num">1,838</td><td class="num">50</td><td class="num">66.7 / 66.8</td><td class="num">1 of 121 (0.8%, 0.1 to 4.5)</td><td class="num">all</td></tr>
<tr><td>TriviaQA</td><td class="num">500</td><td class="num">0</td><td class="num">not scored</td><td class="num">4 of 500 (0.8%); 0 with the answer</td><td class="num">n/a</td></tr>
</tbody></table>

<p style="font-size:8.5pt">a. On a seeded 500-passage sample; EleutherAI's figure is on all 5,153.
Most PIQA goals (1,042) and some SciQ and ARC-Easy questions are too short to search with a 13-word
window and are left out of the denominators.</p>

### Finding test items in the Pile

We query the infini-gram index of the Pile (Liu et al., 2024) with long word sequences: the first and
last 13 words of each question and, for LAMBADA, the last 13 words of the passage ending in the answer
word, so a hit means the passage *and its answer* were in the training data. Thirteen words of running
prose almost never repeat by chance, so a hit is a copy. Exact matching misses reworded copies, so every
share here is a lower bound; Section 7 measures how much is missed.

<figure>
<img src="figures/coverage.svg" alt="Share of each benchmark found in the Pile" style="width:72%">
<figcaption>Figure 2. LAMBADA is the only benchmark with substantial exposure: about a quarter of its
passages are in the Pile, against under 1% of the question-answering benchmarks (500-item samples for
LAMBADA and TriviaQA; 95% Wilson intervals).</figcaption>
</figure>

### Dating each read to a training step, and checking it

Infini-gram returns a document in the Pile, not a training step. To get the step we reproduce how
Pythia's trainer turned documents into batches. GPT-NeoX concatenates the tokenised documents in a
shuffled order, cuts the stream into samples of 2,049 tokens, and shuffles the samples (seed 1234). We
rebuilt these index maps from per-document token counts with GPT-NeoX's own recipe; **our rebuild is
byte-identical to EleutherAI's published files.** A copy's training position then gives its step,
$\text{step}=\lfloor\text{position}/1024\rfloor+1$.

A mapping like this is easy to get subtly wrong, so every dated copy is **checked in the training data
itself**: we read the 2,049 tokens Pythia actually trained on at that position and confirm the passage
is there. 1,736 of 1,902 LAMBADA copies pass (the rest fall after training ends or across a sample
boundary, and are not used). A passage's first read $t_0$ is the earliest step among its confirmed
copies; $n_{it}$ counts confirmed copies read by checkpoint $t$.

*A worked example.* LAMBADA passage 4532 ends "...Elliot looked over the top of his menu, first at me,
then at **Vee**". Its last 13 words occur in two Books3 documents of the Pile. The first, document
67,794,464 in the search index, is document 67,793,537 in Pythia's ordering, which places the copy in
training sample 141,174,904, at training position 21,273,018, read at **step 20,775**; the text is there,
byte for byte, in that batch. The model's checkpoints before and after step 20,775 are our comparison.

The result is 1,107 dated LAMBADA passages (Figure 3). 877 pass the pre-registered timing filter (at
least three of our 30 checkpoints before $t_0$, and $t_0$ between 10% and 90% of training), more than
four times the pre-registered minimum of 200. Copies per passage are few: 1 to 14, mostly one (608
passages) or two (439), almost all from Books3 and BookCorpus2. For the ten-run comparison we rebuilt
the nine PolyPythia runs' index maps the same way; one published file (seed 2) was damaged, and our
rebuild agrees with every intact entry.

<figure>
<img src="figures/dates.svg" alt="Histogram of first-read steps" style="width:72%">
<figcaption>Figure 3. First reads are spread over all of training, so most dated passages can be
observed both before and after their read: 877 of 1,107 fall in the usable window (shaded).</figcaption>
</figure>

<figure>
<img src="figures/seeds.svg" alt="First-read step of ten passages in ten training runs" style="width:72%">
<figcaption>Figure 4. The same passage is read at very different points in ten training runs that differ
only in their shuffle seed. Across 128 found items dated in all ten 410M runs, the median spread between
the earliest and latest first read is 112,925 steps, and 80% of the variance in first-read step is within
a passage. The read date is set by the shuffle, not by the passage.</figcaption>
</figure>

## Method

<figure>
<img src="figures/method.svg" alt="The pipeline in four steps">
<figcaption>Figure 5. The pipeline: find each item in the Pile, date the step that read it, score the
model at checkpoints around that step, and compare with matched passages it never read.</figcaption>
</figure>

### Study design and pre-registration

The causal analysis uses LAMBADA, the only benchmark with enough exposed items. Treated passages are the
1,107 dated ones; the timing filter keeps 877. Because their copies come from books, controls come from
LAMBADA too: a seeded pool of 1,600 of the 3,984 passages not found in the Pile. Every study passage is
scored at 30 checkpoints from step 512 to 143,000, denser early. Hypotheses and thresholds were
registered before any data was seen, and every later change is logged with its date and reason
(Appendix A). **All analysis code and decision rules were written on a development split** (a seeded 20%
of passages: 221 treated, 320 controls) **and frozen before the main split (the other 80%) was analysed
once.** The development split then serves as a second, independent replication (Section 7).

### Event study

We follow Lesci et al. (2024). Event time $k$ counts checkpoints from the read: $k=0$ is the first
checkpoint at or after $t_{0,i}$, $k=-1$ the last one before it. Each treated passage $i$ is matched to the
five control passages $C(i)$ with the closest mean $\log p$ over the checkpoints before 10% of training.
Every kept $t_0$ comes after that window, so the matching variable cannot be affected by the read. The
effect for passage $i$ at event time $k$ is its change since $k=-1$ minus its matches' change over the
same checkpoints:

$$d_i(k)=\big[\log p_i(k)-\log p_i(-1)\big]-\frac{1}{|C(i)|}\sum_{c\in C(i)}\big[\log p_c(k)-\log p_c(-1)\big],\qquad \widehat{\tau}(k)=\frac{1}{N}\sum_{i=1}^{N} d_i(k).$$

*In plain words: did the right answer get more likely after the read than it did, over the same stretch
of training, for passages the model never read?* Subtracting the controls removes everything the model
learns in general between two checkpoints. Because each passage is compared only with never-read
controls over its own checkpoints, the estimator avoids the bias that standard two-way fixed-effects
regressions suffer when units are treated at different times (Callaway and Sant'Anna, 2021; Sun and
Abraham, 2021).

**The primary statistic** for H2 is the average effect over the nine checkpoints from the read onward,
$\bar\tau=\frac{1}{9}\sum_{k=0}^{8}\widehat\tau(k)$, with a 95% interval from 2,000 bootstrap resamples of
passages. **Pre-trend test:** the average of $d_i(k)$ over $k\le-2$; if its interval excludes zero,
treated passages were already diverging and the estimate is not read causally. **Placebo test:** half of
the control passages, chosen at random, are given the read dates of random treated passages and compared
with the other half; a valid design must find nothing. **Power:** the minimum detectable effect at 80%
power and 5% significance is $2.8$ standard errors of $\bar\tau$. We also report the **naive** before/after
change of the treated passages without controls, to show what the controls remove.

### Exposure item response model

The event study measures change in confidence. To ask how much of the *accuracy* curve reading explains,
we model correctness directly. For passage $i$ at checkpoint $t$,

$$P(y_{it}=1)=\sigma\!\big(a_i\,(\theta_t-b_i+\delta_{it}E_{it})\big),\qquad \delta_{it}=\delta_0+\delta_1\log(1+n_{it})+\delta_2\,\theta_t .$$

$\theta_t$ is the model's ability at checkpoint $t$ (prior $\mathcal N(0,1)$, which fixes the scale), $b_i$
the passage's difficulty, $a_i>0$ how sharply it separates weaker from stronger checkpoints, and
$E_{it}=1$ once the passage has been read. *In plain words: reading a passage makes it act as if it were
$\delta$ units easier, where one unit is the spread of ability across checkpoints; $\delta_1$ asks whether
more copies help more, and $\delta_2$ whether reading helps a stronger model more.* Every read passage has
at least one copy, so we report the effect at one, two and three copies, $\delta_0+\delta_1\log(1+n)$ at
average ability, not $\delta_0$ alone, which would describe an unread passage. A standard two-parameter
model without the exposure term is fitted for comparison.

**Fitting.** The model was first fitted to simulated data with known parameters, and recovered them, with
and without the dose and ability terms (Appendix B). On the development split, intervals from mean-field
variational inference proved 1.5 to 5 times narrower than those from full Markov chain Monte Carlo, so
every interval we report comes from the No-U-Turn sampler (NUTS) on all passages: four chains of 1,000
warm-up and 1,000 retained draws in NumPyro (Phan et al., 2019), with split $\hat R\le1.01$ required.

**Share of progress.** The share of the accuracy gain between the first and last checkpoint that the
model attributes to reading is $M=(\Delta\mathrm{Acc}_{\mathrm{observed}}-\Delta\mathrm{Acc}_{E=0})/\Delta\mathrm{Acc}_{\mathrm{observed}}$,
where $\Delta\mathrm{Acc}_{E=0}$ is the predicted gain with every $E$ set to zero. The study sample holds
more read passages than LAMBADA does, so $M$ is also reweighted to LAMBADA's real mix (1,107 read, 3,984
not), with an interval from 400 posterior draws.

### Decision rules

Each hypothesis has one pre-registered test (Appendix A). **H1**: normalised accuracy and normalised IRT
ability reach half, or 90%, of their total gain two or more checkpoints apart. **H2**: $\bar\tau$'s interval
lies above zero and the pre-trend test passes. **H3**: the effect at one copy and $\delta_1$ both have
intervals above zero. **H4**: $\delta_2$'s interval excludes zero. **H5** (transfer to reworded passages)
is tested only if H2 holds.

## Results

### Does reading a passage raise the model's confidence in its answer?

{{EVENT_RESULT}}

{{TABLE2}}

### Does reading make a passage easier, and more so with more copies?

{{IRT_RESULT}}

### How much of measured progress is reading?

{{SHARE_RESULT}}

### Does the effect depend on ability?

{{H4_RESULT}}

### Do accuracy and ability agree on when progress happens?

{{H1_RESULT}}

### Does the effect transfer to reworded passages?

{{H5_RESULT}}

## Robustness and threats to validity

{{ROBUST_STRATA}}

{{AUDIT_RESULT}}

{{ATTEN_RESULT}}

{{ROBUST_SPLIT}}

{{NUTS_CHECK}}

**Not yet run:** the deduplicated 410M model (its read dates need the deduplicated training data) and
larger models; the ten training runs as a second natural experiment, comparing one passage with itself
across runs that read it at different times.

## Discussion

{{DISCUSSION}}

**Limitations.** *Missed exposure* biases every effect toward zero; the audit bounds the bias (Section 7).
*One benchmark carries the causal analysis*: the others are almost absent from the Pile, which is itself
a finding about them, but means our causal claim is about LAMBADA's story passages. *One model size*, 410M,
on CPU hardware: memorisation grows with size (Carlini et al., 2023), so larger Pythia models may differ.
*Few copies*: most passages were read once or twice, so the dose term is estimated over a narrow range.
*Hand validation* of the exposure tiers by two people, part of our plan, has not been done; byte-level
confirmation inside the training batch makes false exposure dates for the treated passages unlikely.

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

## Appendix A: pre-registration and every change {.unnumbered}

Hypotheses (registered before data): **H1**, IRT ability and raw accuracy disagree on when progress speeds
up or stalls. **H2**, the log-probability of the right answer rises sharply right after exposure relative
to matched clean items, with no pre-trend. **H3**, the exposure term is positive and grows with copy count.
**H4**, the effect changes with ability. **H5**, gains transfer only partly to paraphrases.

Changes, each logged before the results it affects (`docs/prereg_changes.md`): (1) the search request
rate, lowered after rate limiting, which affects no result; (2) the study item set and the development
split, fixed before any study score existed; (3) at the freeze, after the development analysis and before
any main-split analysis: full NUTS in place of variational inference for all intervals (the planned check
failed), the effect reported at one to three copies, $M$ reweighted to LAMBADA's mix, and the decision
rules above; (4) the same day, still before the main analysis: the missed-exposure audit, the placebo test
and the minimum detectable effect, and the rule that H5 is tested only if H2 holds.

One analysis was added **after** the main results were seen, and is labelled exploratory wherever it appears:
(5) an IRT placebo (`src/irt/placebo.py`), fitting the simplest exposure model to never-read passages given
fake read dates and, with the same settings, to the real read dates. It was prompted by the main split's
negative IRT estimate and cannot change any pre-registered verdict.

## Appendix B: checks of the method on simulated data {.unnumbered}

`tests/test_irt_recovery.py` simulates checkpoints and passages from the exposure model with known
parameters and checks that maximum a posteriori fitting recovers them: a shared $\delta$; $\delta$ near zero
when there is no exposure effect; the dose and ability terms; and the counterfactual share $M$. The test
suite also checks the step mapping against a port of GPT-NeoX's own index-building code, the
copy counting, the split, and the difference-in-differences estimator on constructed data.

## Appendix C: settings and reproduction {.unnumbered}

All settings are in `configs/`, and every output records its config hash and git commit. Event window
$k=-5,\dots,8$; five matches per treated passage, with replacement; 2,000 bootstrap resamples; three strata
of $t_0$. IRT priors: $\theta\sim\mathcal N(0,1)$, $b\sim\mathcal N(0,2)$, $\log a\sim\mathcal N(0,0.5)$, each
$\delta\sim\mathcal N(0,1)$. Reproduction, from the repository root:
`python -m event_study.lambada_split`; `python -m evals.score_cpu --tag lambada_<split>`;
`python -m event_study.assemble --split <split>`; `python -m event_study.run --split <split>` (and
`--placebo`, `--audit`); `python -m irt.run --split <split>`; `python -m irt.nuts_check --split <split>`; `python -m irt.placebo --split <split> --which real|placebo` (exploratory);
`python -m figures.paper_numbers --split <split>`; `python -m figures.paper_figs`; `python paper/build.py`.

## Appendix D: glossary {.unnumbered}

**Checkpoint**: a saved copy of the model partway through training. **Step**: one update of the model on
one batch of 1,024 training sequences; Pythia trains for 143,000. **The Pile**: the public collection of
text Pythia was trained on. **Exposure, read**: a copy of the test passage was in a batch the model trained
on. **Log-probability ($\log p$)**: how likely the model thinks the right answer is, on a log scale; 0 means
certain, and an increase of 0.1 means about 10% more likely. **Nat**: the unit of $\log p$. **Event study**:
comparing each treated unit before and after its own treatment date against untreated units. **Pre-trend**:
treated units already diverging before treatment, which would make the comparison unfair. **Placebo**:
running the analysis where there should be no effect, to check that it finds none. **Item response theory
(IRT)**: a model in which each test item has a difficulty and each test taker an ability. **NUTS**: a
Markov chain Monte Carlo method that draws from the full posterior. **$\hat R$**: agreement between
independent chains; near 1 means they agree.
