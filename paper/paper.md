---
title: "Seen or Solved? Dating When a Language Model Read Its Test Questions, and Measuring What Reading Them Did"
author:
  - "James William Hanzell · Brady Li"
  - "University of Toronto · Project X 2026 Research Stream"
---

::: cols

::: abstract
## Abstract

Contamination audits count how much of a benchmark appears in the training data and treat that overlap
as inflation of the score. But overlap is not impact, and only impact changes what a progress curve
means. We measure impact directly in Pythia 410M, whose training data and training order are public. We
locate 5,214 multiple-choice questions and all 5,153 LAMBADA passages in the Pile and date every copy to
the training step that read it, verified byte for byte inside that batch. A seeded shuffle decides when
each passage is read, so each read is a natural experiment: chance, not choice, sets which passages are
read and when. Overlap is large for LAMBADA ({{A_OVL}} as searched, {{A_OVL_Q}} once curly quotes are matched) and near zero for the multiple-choice sets (under 1%).
Impact is near zero. In an analysis fixed before we saw the data, we compare {{A_N_EV}} read passages
with difficulty-matched unread ones, before and after each read. The first read changes the model's
log-probability of the answer word, a measure of how strongly it predicts that word, by {{A_DID}} nats
(95% CI {{A_DID_CI}}). A nat is the unit of log-probability; 0.01 nats is about a 1% change in
probability. Both checks pass: read passages were not already pulling ahead before the read (no
pre-trend), and unread passages given fake read dates show no effect (a null placebo). Gains above
{{A_TOST_UP}} nats are ruled out. {{SPAN_ABSTRACT}} An item response model, which rates each passage's
difficulty and each checkpoint's ability, attributes {{A_M}} ({{A_M_CI}}) of LAMBADA's accuracy gain to
exposure, and a held-out split replicates the result. At one or two reads, overlap is not inflation.
:::

<p class="affil"></p>
<p class="affil-text">Code, data, pre-registration and every figure: <a href="https://github.com/Eternal128/ProjectX">github.com/Eternal128/ProjectX</a>.
Copyright 2026 by the author(s).</p>

## Introduction

Pythia 2.8B's SciQ accuracy climbs from 21.9% to 82.9% in its first 13,000 training steps, 9% of training,
and adds only 5.3 points over the remaining 91% (Biderman et al., 2023a). Curves like this are how the
field answers *what is progress?* for language models. Yet a score can rise for two reasons: the model
acquired the skill, or it read the test during pretraining and recalled it. Test sets circulate on the
web, and web text is most of what models train on (Gao et al., 2020; Dodge et al., 2021; Elazar et al.,
2024). A curve that mixes both reasons overstates what the model can do on questions it has never seen.

Contamination audits answer a different question. They ask *whether* a test item occurs in the training
data (Brown et al., 2020; Sainz et al., 2023) or whether a model behaves as if it did (Golchin & Surdeanu,
2024; Oren et al., 2024; Shi et al., 2024), and report the overlap as a threat to the score. Overlap is
an upper bound on contamination, not a measure of it: an item read once among 300 billion tokens may leave
no trace, and an audit that counts it as inflation misdiagnoses the curve. Three quantities are routinely
conflated: **overlap** (is the item in the data?), **construction** (could it be, given when the benchmark
was released and how it was built?) and **lift** (did reading it raise the score?). Only lift changes what
a progress curve means, and it is causal: **what did reading a test item do to the model's score on it?**

**Because Pythia's training data and the order it was read in are public, the moment each test item was
first read can be dated to the optimizer step, and the model's answer compared just before and just
after.** The order is a seeded shuffle that is blind to test sets, so a training run becomes a natural
experiment with hundreds of treated items, each with its own treatment date. Our contributions:

- **Verified step-level exposure dating.** We reproduce Pythia's data pipeline byte for byte, trace 1,736
  copies of LAMBADA passages to the batch that contained them, and show that the same passage is read
  at very different steps in ten training runs (Section 4; Table 1; Figure 2).
- **A pre-registered causal estimate of the effect of reading.** An event study compares each read passage with unread passages that were equally hard early in training, with a pre-trend check, a placebo and a power analysis. An item response model asks how much of the accuracy curve reading explains. Both were analysed once, on a held-out split (Sections 5 and 6; Figure 1; Table 2).
- **Overlap without lift.** More than a fifth of LAMBADA is in the Pile, yet the first read changes the answer's
  log-probability by {{A_DID}} nats ({{A_DID_CI}}, n = {{A_N_EV}}) and exposure explains {{A_M}} of the
  accuracy gain. {{SPAN_CONTRIB}} Correcting the exposure labels for missed copies moves the estimate toward
  zero, to {{A_CORR_DID}} ({{A_CORR_DID_CI}}) (Sections 6 and 7; Tables 2 and 3).

<figure class="wide"><img src="figures/results.svg" alt="Main results">
<figcaption>Reading a passage does not raise the model's confidence in its answer or its accuracy.
**(a)** Event study (main split, {{A_N_EV}} read passages): change in log-probability of the answer word for read passages minus matched unread passages, by checkpoint (a saved snapshot of the model) relative to the first read (dashed); 95% bootstrap bands (uncertainty from resampling passages). **(b)** The same design on the
copied 13-word window itself, mean nats per token (exploratory positive control, Appendix A). **(c)**
Observed LAMBADA accuracy of the study passages and the exposure IRT model's prediction with every
exposure removed; the two curves are nearly indistinguishable.</figcaption>
</figure>

## Related Work

**Contamination: occurrence and effect.** The standard view is that train–test overlap leads to an
overestimation of models' generalisation (Cheng et al., 2025). Overlap has been measured since GPT-3
(Brown et al., 2020) and documented in web corpora (Dodge et al., 2021; Elazar et al., 2024). Detection without data access relies on model behaviour: guided prompting (Golchin & Surdeanu,
2024), exchangeability tests, which ask whether a model prefers a test set's original item order (Oren et al., 2024), and low-probability token statistics such as Min-K%, the average log-probability of a text's least likely tokens (Shi et al., 2024); on Pythia, such membership signals are close to chance (Duan et al., 2024). Whether contamination *matters* has been studied by inserting test data into
pretraining on purpose: Magar & Schwartz (2022) find that BERT-scale models can exploit contaminated
examples, and that the gain depends on model size and on how often an example is repeated; Jiang et al.
(2024) find that contamination inserted into GPT-2-scale pretraining raises scores and that common n-gram definitions of contamination (shared runs of n words) are inadequate. Bordt et al. (2025) find that such contamination can be forgotten when training runs far beyond the compute-optimal token budget (the amount of data that makes best use of a fixed compute budget). These designs change training; we measure the exposure a public model
actually received, at the step it received it.

**Memorisation dynamics.** Verbatim memorisation grows log-linearly with model size, with the number of
duplicates and with context length (Carlini et al., 2023), and is hard to predict from smaller or earlier
models (Biderman et al., 2023b). It develops during training, and larger models memorise faster and forget
less (Tirumala et al., 2022); examples seen early are forgotten as training continues (Jagielski et al.,
2023). Injecting facts into OLMo checkpoints, Chang et al. (2024) find that each exposure raises a fact's
probability at once and that the gain then decays as a power law in training steps. Closest to us, **Lesci et al. (2024)** estimate the causal effect of training on a sequence with a difference-in-differences design (the trained sequences' change minus that of comparable untrained ones) across Pythia checkpoints, finding that memorisation is larger in larger
models and is driven by data order and learning rate. We adapt their design from training sequences to
*benchmark items scored as their benchmark scores them*, and ask what the effect means for measured progress.

**Evaluation and progress.** Item response theory (IRT) models each item's difficulty and each model's
ability (Embretson & Reise, 2000) and has been used to evaluate language models on fewer items (Maia
Polo et al., 2024). Apparent jumps in ability can be artefacts of the metric (Schaeffer et al., 2023), and
scores drop when familiar problems are reworded (Mirzadeh et al., 2025). We add an exposure term to a two-parameter IRT model (each item has a difficulty and a discrimination, how sharply it separates weaker from stronger models) so that ability and recall of read items are estimated jointly.

## A Natural Experiment Inside a Training Run

**Setting.** Pythia trains for 143,000 steps; step $s$ reads one batch of 1,024 sequences of 2,049 tokens
in a fixed, published order, and 154 checkpoints are released (Biderman et al., 2023a). For test passage
$i$, let $t_{0,i}$ be the first step whose batch contains a copy, and $Y_{it}$ the log-probability the
checkpoint at step $t$ assigns to the passage's answer word.

**Estimand.** With $Y_{it}(1)$ and $Y_{it}(0)$ the potential outcomes with and without the passage's copies
in training, the effect of reading $k$ checkpoints after the read, averaged over read passages, is
$$\tau(k)=\mathbb{E}\big[\,Y_{i,\,t_{0,i}+k}(1)-Y_{i,\,t_{0,i}+k}(0)\,\big].$$
*In words:* how much more confident the model is in the right answer, $k$ checkpoints after reading the
passage, than the same model would have been had it never read it. Identification (what must hold for this comparison to measure a causal effect) rests on three assumptions. **(A1) No anticipation** holds by construction: a checkpoint has
trained only on earlier batches, so $Y_{it}=Y_{it}(0)$ for $t<t_{0,i}$. **(A2) Parallel trends given
matching:** absent the read, a passage's score would have evolved like that of unread passages that were
equally hard early in training. A2 is untestable but implies two testable predictions: read passages do
not diverge before their read (pre-trend test), and unread passages given fake read dates show no effect
(placebo test). **(A3) Correct exposure:** treated passages were read at $t_{0,i}$ (verified in the batch,
Section 4), and controls were never read. The second half fails when exact search misses reworded or
partial copies, which biases the estimate toward zero; Section 7 bounds the bias.

**Why the read date is as good as random.** The training order is a seeded shuffle of fixed-length
samples, fixed before training and blind to test sets. In ten Pythia 410M runs that differ only in the
shuffle seed (van der Wal et al., 2025), 80% of the variance in a passage's first-read step lies *within*
the passage, across runs (Figure 2b). The residual threat to A2 is therefore not *when* a passage is read
but *which* passages are in the Pile, which matching on early-training difficulty and drawing controls
from the same benchmark address.

## Dating Exposure

**Models and benchmarks.** We study Pythia 410M on benchmarks public before the Pile (end of 2020) on
which it scores above chance (Table 1). Multiple-choice items are scored as the evaluation harness does
(Gao et al., 2023); a LAMBADA passage is correct when every token of its final word is the top
prediction. Our scores match EleutherAI's published accuracies within 0.4 points at all ten checkpoints
compared.

<table>
<caption>Benchmarks, our accuracy against EleutherAI's (Pythia 410M, step 143,000), and the share whose
13-word window occurs in the Pile (95% Wilson interval, a confidence interval suited to proportions). Chance is 0, 25, 25 and 50% for LAMBADA, SciQ,
ARC-Easy and PIQA.</caption>
<thead><tr><th>Benchmark</th><th class="num">Items</th><th class="num">Acc. ours / pub.</th><th class="num">In the Pile, %</th><th class="num">Dated</th></tr></thead>
<tbody>
<tr><td>LAMBADA</td><td class="num">5,153</td><td class="num">51.8 / 51.6</td><td class="num">22.7 (21.6–23.9)<sup>c</sup></td><td class="num">1,107</td></tr>
<tr><td>SciQ</td><td class="num">1,000</td><td class="num">81.5 / 81.1</td><td class="num">0.9 (0.4–2.3)</td><td class="num">4</td></tr>
<tr><td>ARC-Easy</td><td class="num">2,376</td><td class="num">51.9 / 52.1</td><td class="num">0.5 (0.3–1.0)</td><td class="num">8</td></tr>
<tr><td>PIQA</td><td class="num">1,838</td><td class="num">66.7 / 66.8</td><td class="num">0.8 (0.1–4.5)</td><td class="num">1</td></tr>
<tr><td>TriviaQA</td><td class="num">500</td><td class="num">not scored</td><td class="num">0.8 (0.3–2.0)<sup>b</sup></td><td class="num">0</td></tr>
</tbody></table>
<p class="tnote">LAMBADA accuracy on a seeded 500-passage sample. Items too short for a 13-word window
(most PIQA goals) are excluded from the denominators. <sup>b</sup>Question found; none with its answer.
<sup>c</sup>As searched. LAMBADA writes quotes as curly characters; matching them to the Pile's straight quotes
finds {{A_OVL_Q_NEW}} more passages, {{A_OVL_Q}} ({{A_OVL_Q_CI}}) in all (Section 7).</p>

**Finding copies.** We query the infini-gram index of the Pile (an exact-phrase search engine over the corpus; Liu et al., 2024) with 13-word windows:
the first and last 13 words of each question and, for LAMBADA, the last 13 words ending in the answer word,
so a hit means the passage *and its answer* were in the data. Thirteen words of running prose rarely
repeat by chance; exact matching misses reworded copies, so every share is a lower bound.

**From document to step.** Infini-gram returns a Pile document, not a training step. GPT-NeoX
concatenates tokenised documents in a shuffled order, cuts the stream into 2,049-token samples and
shuffles the samples (seed 1234). We rebuilt these index maps from per-document token counts with
GPT-NeoX's own recipe; **the rebuild is byte-identical to EleutherAI's published files.** A copy at
training position $p$ is read at step $\lfloor p/1024\rfloor+1$. Because such mappings fail silently,
every dated copy is **verified in the training data**: we read the 2,049 tokens Pythia trained on at that
position and confirm the passage is there. 1,736 of 1,902 LAMBADA copies pass; the rest fall after the
last step or across a sample boundary. For example, passage 4532 (". . . first at me, then at **Vee**")
occurs in a Books3 document that lands in training sample 141,174,904, read at **step 20,775**, where the
text is present byte for byte. $t_{0,i}$ is the earliest verified copy and $n_{it}$ the number of verified
copies read by step $t$.

**Coverage.** 1,107 LAMBADA passages are dated (Figure 2a); 877 pass the pre-registered timing filter
(three or more of our 30 checkpoints before $t_0$, and $t_0$ within 10–90% of training), over four times
the pre-registered minimum of 200. Copies are few: 1 to 14 per passage, mostly one (608) or two (439),
almost all from Books3 and BookCorpus2. The multiple-choice benchmarks are nearly absent from the Pile,
so LAMBADA carries the causal analysis.

<figure class="wide"><img src="figures/data.svg" alt="Dating exposure">
<figcaption>Exposure is spread across training and set by the shuffle. **(a)** First-read step of the
1,107 dated LAMBADA passages; 877 fall in the pre-registered window (blue). **(b)** First-read steps of
ten passages in ten Pythia 410M runs differing only in shuffle seed (blue: the standard run). Across 128
items dated in all ten runs, the median range is 112,925 steps and 80% of the variance is within item.</figcaption>
</figure>

## Method

**Design.** Treated units are dated LAMBADA passages; controls are a seeded pool of 1,600 of the 3,984
passages not found in the Pile, drawn from the same benchmark because exposed copies come from books.
Every study passage is scored at 30 checkpoints from step 512 to 143,000, denser early. Hypotheses and
thresholds were registered before data collection and every change is logged (Appendix A). **All analysis
code and decision rules were written on a development split (a seeded 20%: 221 treated, 320 controls) and
frozen before the main split (the other 80%) was analysed, once.**

**Event study.** Following Lesci et al. (2024), event time $k$ counts checkpoints from the read ($k=0$ is
the first checkpoint at or after $t_{0,i}$). Each treated passage is matched to the five controls $C(i)$
with the closest mean $\log p$ before 10% of training, a window that precedes every kept $t_0$. The
passage-level effect and its average are
$$\begin{aligned}d_i(k)&=\Delta_i(k)-\frac{1}{|C(i)|}\sum_{c\in C(i)}\Delta_c(k),\\ \widehat\tau(k)&=\frac1N\sum_{i=1}^{N} d_i(k),\end{aligned}$$
where $\Delta_j(k)=\log p_j(k)-\log p_j(-1)$ is passage $j$'s change since the checkpoint before the read.
*In words:* did the answer become more likely after the read than it did, over the same stretch of
training, for equally hard passages the model never read? Comparing each passage only with never-read controls over its
own checkpoints avoids a known bias of the standard panel regression, two-way fixed effects, when units are treated at different times (Callaway & Sant'Anna, 2021; Sun & Abraham, 2021). The **primary statistic**, written $\bar\tau$, is the average of these estimates over the first nine checkpoints from the read ($k=0,\dots,8$). Its 95% interval comes from 2,000 bootstrap resamples: we redraw passages with replacement and recompute. The **pre-trend** check is the same average over checkpoints before the read ($k\le-2$); it should be zero. The **placebo** gives half of the controls the read dates of random treated passages and compares them with the other half; it should also be zero. The **minimum detectable effect** is the smallest true effect the study would catch four times in five (80% power at the 5% level): 2.8 standard errors of the primary statistic. The **naive** baseline is the read passages' own before/after change, with no controls.

**Exposure item response model.** To ask how much of the *accuracy* curve reading explains, we model
correctness $y_{it}$ directly:
$$\begin{aligned}P(y_{it}=1)&=\sigma\big(a_i(\theta_t-b_i+\delta_{it}E_{it})\big),\\ \delta_{it}&=\delta_0+\delta_1\log(1+n_{it})+\delta_2\,\theta_t,\end{aligned}$$
*In words:* each checkpoint has an **ability** $\theta_t$, and each passage a **difficulty** $b_i$ and a **discrimination** $a_i$, how sharply it separates weaker from stronger checkpoints. The logistic function $\sigma$ turns ability minus difficulty into a probability of a correct answer. The **exposure switch** $E_{it}$ turns on once the passage has been read, and the **exposure effect** $\delta_{it}$ then makes the passage easier, in units of ability: an effect of 1 makes a read passage easier by one standard deviation of ability across checkpoints. The effect has a base part $\delta_0$, a **dose term** $\delta_1$ for extra copies, and an **ability term** $\delta_2$ that lets the effect change as the model improves. Since every read passage has at least one copy, we report the exposure effect at one, two and three copies, for a checkpoint of average ability. The model recovered known parameters on simulated data (Appendix B). On the development split, a fast approximation (mean-field SVI) gave intervals {{A_NUTS_WMIN}} to {{A_NUTS_WMAX}} times too narrow. All intervals therefore come from full NUTS sampling of the posterior, the range of parameter values consistent with the data: 4 chains of 1,000 draws each, in NumPyro (Phan et al., 2019). The **exposure share** $M=(\Delta\mathrm{Acc}_{\mathrm{obs}}-\Delta\mathrm{Acc}_{E=0})/\Delta\mathrm{Acc}_{\mathrm{obs}}$ from step
512 to 143,000: the share of the accuracy gain that disappears when the fitted model is told that no
passage was ever read. It is reweighted to LAMBADA's true mix (1,107 read, 3,984 unread). A standard 2PL model (the same model with no exposure term) is the baseline.

**Decision rules (frozen).** **H1** accuracy and 2PL ability reach 50% or 90% of their gain ≥2
checkpoints apart; **H2** the primary statistic's interval is above zero with no pre-trend; **H3** the one-copy effect and the dose term both have intervals above zero; **H4** the ability term's interval excludes zero; **H5** (transfer
to paraphrases) is tested only if H2 holds.

## Results


**Reading leaves no detectable jump (H2 not supported).** Over the nine checkpoints from the read, the
answer word's log-probability changes by {{A_DID}} nats (95% CI {{A_DID_CI}}, n = {{A_N_EV}}) relative to
matched controls (Figure 1a; Table 2). At the first checkpoint after the read the estimate is {{A_K0}}
({{A_K0_CI}}). The pre-trend statistic is {{A_PRE}} ({{A_PRE_CI}}) and the placebo {{A_PLAC}}
({{A_PLAC_CI}}, n = {{A_N_PLAC}}), so the design passes both of its checks. Power is adequate: the minimum detectable effect is {{A_MDE}} nats, and the 90% interval of an equivalence test (which asks whether an effect is small enough to ignore), {{A_TOST}}, excludes average gains above
{{A_TOST_UP}} nats, a {{A_TOST_UP}}-nat ceiling equal to a ~1% relative rise in the answer's probability.
The naive before/after change of read passages, {{A_NAIVE}} ({{A_NAIVE_CI}}), is entirely the model's
general improvement over the same checkpoints.

{{SPAN_RESULT}}

<table>
<caption>Main estimates against their baselines (main split). Event-study rows: mean change in answer
log-probability over $k=0,\dots,8$ (nats). IRT rows: logits, for a checkpoint of average ability; one logit multiplies the odds of a correct answer by 2.7. Intervals are 95%, from the bootstrap or the posterior.</caption>
<thead><tr><th>Estimate</th><th class="num">Value</th><th class="num">95% interval</th><th class="num">n</th></tr></thead>
<tbody>
<tr><td>Naive before/after, no controls</td><td class="num">{{A_NAIVE}}</td><td class="num">{{A_NAIVE_CI}}</td><td class="num">{{A_N_EV}}</td></tr>
<tr><td><b>Event study (H2)</b></td><td class="num"><b>{{A_DID}}</b></td><td class="num">{{A_DID_CI}}</td><td class="num">{{A_N_EV}}</td></tr>
<tr><td>Pre-trend, before the read</td><td class="num">{{A_PRE}}</td><td class="num">{{A_PRE_CI}}</td><td class="num">{{A_N_EV}}</td></tr>
<tr><td>Placebo, fake read dates</td><td class="num">{{A_PLAC}}</td><td class="num">{{A_PLAC_CI}}</td><td class="num">{{A_N_PLAC}}</td></tr>
<tr><td>IRT effect, 1 copy (H3)</td><td class="num">{{A_E1}}</td><td class="num">{{A_E1_CI}}</td><td class="num">{{A_N_IRT}}</td></tr>
<tr><td>IRT effect, 3 copies</td><td class="num">{{A_E3}}</td><td class="num">{{A_E3_CI}}</td><td class="num">{{A_N_IRT}}</td></tr>
<tr><td>Dose term $\delta_1$ (H3)</td><td class="num">{{A_D1}}</td><td class="num">{{A_D1_CI}}</td><td class="num">{{A_N_IRT}}</td></tr>
<tr><td>Ability term $\delta_2$ (H4)</td><td class="num">{{A_D2}}</td><td class="num">{{A_D2_CI}}</td><td class="num">{{A_N_IRT}}</td></tr>
<tr><td>Exposure share $M$</td><td class="num">{{A_M}}</td><td class="num">{{A_M_CI}}</td><td class="num">LAMBADA</td></tr>
<tr><td>Log-lik./answer: exposure IRT vs 2PL</td><td class="num" colspan="2">{{A_LL_EXP}} vs {{A_LL_2PL}}</td><td class="num">{{A_N_OBS}}</td></tr>
</tbody></table>

**No gain in accuracy at any copy count (H3 not supported).** The effect at one copy is {{A_E1}} logits
({{A_E1_CI}}), {{A_E2}} ({{A_E2_CI}}) at two and {{A_E3}} ({{A_E3_CI}}) at three; the dose term $\delta_1$ is {{A_D1}} ({{A_D1_CI}}). The sampler converged: the largest split $\hat R$, which is 1.00 when independent chains agree, is {{A_RHAT}}. The exposure
term barely improves fit over the 2PL baseline (mean log-likelihood, how well each model predicts the observed answers, {{A_LL_EXP}} vs {{A_LL_2PL}} per answer).
No specification shows a gain; the small negative one-copy estimate is not robust across specifications
or splits (Section 7).

**Exposure explains almost none of the progress.** Reweighted to LAMBADA's composition, accuracy rises
from {{A_ACC0}} at step 512 to {{A_ACC1}}, and the exposure-removed counterfactual tracks it almost
exactly (Figure 1c). The exposure share $M$ is {{A_M}} ({{A_M_CI}}, 400 posterior draws).

**H4 passes its rule, with the sign opposite to memorisation.** The ability term $\delta_2$ is {{A_D2}} ({{A_D2_CI}}). Its interval excludes zero, so H4 is supported as registered; the effect *falls* as ability rises. Ability rises with
training and $E$ switches on only after the read, so in one run the ability term cannot be separated from time since the read; we report it and do not interpret it further.

**Accuracy and ability agree on timing (H1 not supported).** Reweighted accuracy reaches half its gain at
step {{A_H1_A50}} and 90% at step {{A_H1_A90}}; 2PL ability at steps {{A_H1_T50}} and {{A_H1_T90}}
({{A_H1_D50}} and {{A_H1_D90}} checkpoints apart). On LAMBADA, plain accuracy is a faithful progress curve.
**H5 is not tested:** the pre-registered rule tests transfer to paraphrases only when there is a gain to
transfer.

## Robustness and Threats to Validity

<table>
<caption>Robustness of the primary statistic (nats, 95% interval), of the IRT sign, and the copied-text positive control (nats per token).</caption>
<thead><tr><th>Check</th><th class="num">Estimate</th><th class="num">95% interval</th><th class="num">n</th></tr></thead>
<tbody>
<tr><td>Main split (primary)</td><td class="num">{{A_DID}}</td><td class="num">{{A_DID_CI}}</td><td class="num">{{A_N_EV}}</td></tr>
<tr><td>Development split (replication)</td><td class="num">{{A_DEV_DID}}</td><td class="num">{{A_DEV_DID_CI}}</td><td class="num">{{A_DEV_N}}</td></tr>
<tr><td>Controls cleaned by audit</td><td class="num">{{A_AUD_DID}}</td><td class="num">{{A_AUD_DID_CI}}</td><td class="num">{{A_N_EV}}</td></tr>
<tr><td>Worst-case attenuation, corrected share (factor {{A_ATTQ}})<sup>‡</sup></td><td class="num">—</td><td class="num">{{A_ATTQ_CI}}</td><td class="num">{{A_N_EV}}</td></tr>
<tr><td>Corrected groups: quote-matched copies dated and moved<sup>‡</sup></td><td class="num">{{A_CORR_DID}}</td><td class="num">{{A_CORR_DID_CI}}</td><td class="num">{{A_CORR_N}}</td></tr>
<tr><td>Near copies dropped from the controls<sup>‡</sup></td><td class="num">{{A_LIKA_DID}}</td><td class="num">{{A_LIKA_DID_CI}}</td><td class="num">{{A_LIKA_N}}</td></tr>
<tr><td>Near copies moved to the read side<sup>‡</sup></td><td class="num">{{A_LIKB_DID}}</td><td class="num">{{A_LIKB_DID_CI}}</td><td class="num">{{A_LIKB_N}}</td></tr>
<tr><td>Pythia 1.4B, same passages and read dates<sup>†</sup></td><td class="num">{{A_B14_DID}}</td><td class="num">{{A_B14_DID_CI}}</td><td class="num">{{A_B14_N}}</td></tr>
<tr><td>Pythia 1.4B, placebo read dates<sup>†</sup></td><td class="num">{{A_B14_PLAC_DID}}</td><td class="num">{{A_B14_PLAC_DID_CI}}</td><td class="num">{{A_B14_PLAC_N}}</td></tr>
<tr><td>Pythia 410M on deduplicated data, its own read dates<sup>†</sup></td><td class="num">{{A_DD_DID}}</td><td class="num">{{A_DD_DID_CI}}</td><td class="num">{{A_DD_N}}</td></tr>
<tr><td>Pythia 410M on deduplicated data, placebo read dates<sup>†</sup></td><td class="num">{{A_DD_PLAC_DID}}</td><td class="num">{{A_DD_PLAC_DID_CI}}</td><td class="num">{{A_DD_PLAC_N}}</td></tr>
<tr><td>Pythia 1.4B on deduplicated data, its own read dates<sup>†</sup></td><td class="num">{{A_DD14_DID}}</td><td class="num">{{A_DD14_DID_CI}}</td><td class="num">{{A_DD14_N}}</td></tr>
<tr><td>Pythia 1.4B on deduplicated data, placebo read dates<sup>†</sup></td><td class="num">{{A_DD14_PLAC_DID}}</td><td class="num">{{A_DD14_PLAC_DID_CI}}</td><td class="num">{{A_DD14_PLAC_N}}</td></tr>
<tr><td>Positive control: copied 13-word window<sup>†</sup></td><td class="num">{{A_SPAN_DID}}</td><td class="num">{{A_SPAN_CI}}</td><td class="num">{{A_SPAN_N}}</td></tr>
<tr><td>IRT 1 copy, development split</td><td class="num">{{A_DEV_E1}}</td><td class="num">{{A_DEV_E1_CI}}</td><td class="num">—</td></tr>
<tr><td>IRT, one shared exposure effect, real dates<sup>†</sup></td><td class="num">{{A_PLI_REAL}}</td><td class="num">{{A_PLI_REAL_CI}}</td><td class="num">{{A_N_IRT}}</td></tr>
<tr><td>IRT, one shared exposure effect, placebo dates<sup>†</sup></td><td class="num">{{A_PLI_FAKE}}</td><td class="num">{{A_PLI_FAKE_CI}}</td><td class="num">{{A_PLI_N}}</td></tr>
</tbody></table>
<p class="tnote">† Exploratory, added after the main results were seen (Appendix A); cannot change any verdict.
‡ Corrections for missed exposure, method logged before each was run, after the main results (Appendix A);
reported beside the registered estimate, cannot change any verdict.</p>

**Second split.** The development split, analysed first and never pooled, gives {{A_DEV_DID}} nats
({{A_DEV_DID_CI}}, n = {{A_DEV_N}}) and a one-copy IRT effect of {{A_DEV_E1}} ({{A_DEV_E1_CI}}), consistent
with the main split (Table 3). **Timing strata.** Pre-trends in thirds of $t_0$ (passages grouped by when they were read) are {{A_STRATA}} nats,
early to late, none flagged.

**Missed exposure.** Exact search can label a read passage clean. Searching all {{A_AUD_N}} control-pool
passages for two further 13-word windows (first and middle) flags {{A_AUD_K}} ({{A_AUD_P}}; {{A_AUD_CI}}),
and dropping them leaves the estimate unchanged ({{A_AUD_DID}}, {{A_AUD_DID_CI}}). The audit itself missed
more. LAMBADA writes quotes and apostrophes as curly characters and the Pile's copies of the same books mostly
write them straight, so a window holding a curly quote was almost never found. Matching the quote marks
raises LAMBADA's overlap from {{A_OVL}} to {{A_OVL_Q}} ({{A_OVL_Q_CI}}) and the audit's share of the control
pool to {{A_AUDQ_P}} ({{A_AUDQ_K}} passages; {{A_AUDQ_CI}}). If that share of the controls had been read, with
the same effect, the estimate would shrink by at most a factor of {{A_ATTQ}}, which maps the interval to
{{A_ATTQ_CI}} nats. We then measured the correction rather than bound it: newly found passages that could
be dated join the read group, and every passage a corrected window finds leaves the controls. The estimate
moves toward zero, to {{A_CORR_DID}} ({{A_CORR_DID_CI}}, n = {{A_CORR_N}}; pre-trend {{A_CORR_PRE}}).

**Near copies.** A passage with no exact match can still be a near copy. A semantic tier, fixed before any
similarity was seen (8-word windows, sentence-embedding cosine similarity, likely at 0.85 or above, clean
below 0.50), marks {{A_LIK_K}} of the {{A_LIK_N}} remaining controls likely and {{A_AMB_K}} ambiguous.
Dropping both gives {{A_LIKA_DID}} ({{A_LIKA_DID_CI}}); moving the likely passages to the read side, at the
step their best-matching document was first read, gives {{A_LIKB_DID}} ({{A_LIKB_DID_CI}}, n = {{A_LIKB_N}};
pre-trend {{A_LIKB_PRE}}). Copies that no window finds, such as paraphrases, still bias every estimate toward
zero, but every measured correction leaves an interval that covers zero.

**A second model size.** Every standard Pythia model reads the same data in the same order, so the passages,
read dates and matching rule carry over unchanged to Pythia 1.4B, about three and a half times larger (final
accuracy {{A_B14_ACC}} on these passages). We reran the frozen event study on it, planned before any of its
scores existed and run on the development split first. It gives {{A_B14_DID}} nats ({{A_B14_DID_CI}}, n =
{{A_B14_N}}; pre-trend {{A_B14_PRE}}), the same size as its own placebo ({{A_B14_PLAC_DID}},
{{A_B14_PLAC_DID_CI}}), and the corrected groups give {{A_B14_CORR_DID}} ({{A_B14_CORR_DID_CI}}). The pooled
pre-trend passes, but {{A_B14_PRE_FLAGGED}} of the three timing strata (the earliest reads) is flagged, so that
stratum is not read causally. The larger model shows no lift beyond what fake read dates produce.

**Deduplicated training data.** Pythia 410M was also trained on a deduplicated Pile, which removes most
repeated documents and reads its data in a different order. Its read dates therefore come from a separate
dating of the same passages in that run's order; a passage read in the standard run but with no verified read
in the deduplicated run is set aside rather than used as a control. On this model (final accuracy
{{A_DD_ACC}}) the frozen event study gives {{A_DD_DID}} nats ({{A_DD_DID_CI}}, n = {{A_DD_N}}; pre-trend
{{A_DD_PRE}}, no timing stratum flagged), below its own placebo ({{A_DD_PLAC_DID}}, {{A_DD_PLAC_DID_CI}}).
Pythia 1.4B on the same deduplicated data (final accuracy {{A_DD14_ACC}}) gives {{A_DD14_DID}} nats
({{A_DD14_DID_CI}}, n = {{A_DD14_N}}; pre-trend {{A_DD14_PRE}}, no stratum flagged). Its interval narrowly
excludes zero, but its placebo with fake read dates gives {{A_DD14_PLAC_DID}} ({{A_DD14_PLAC_DID_CI}}), so the
excess over the placebo is about 0.02 nats, and it is one of many exploratory estimates with no correction for
multiplicity; we report it and do not read it as an exposure effect. The plan names the deduplicated runs as a
secondary check on dose only, because deduplication changed the whole data distribution and not just the
number of copies. In none of the four models does the estimate lie above its placebo's interval.

**IRT specification check.** The small negative one-copy estimate in the frozen model is secondary to
the event study and not robust: the development split gives {{A_DEV_E1}} ({{A_DEV_E1_CI}}), and the simplest exposure model, with one shared exposure effect, gives {{A_PLI_REAL}} ({{A_PLI_REAL_CI}}) on the real read
dates. The same model is unbiased on {{A_PLI_N}} never-read passages given fake read dates
({{A_PLI_FAKE}}, {{A_PLI_FAKE_CI}}). The sign therefore appears only once the dose and ability terms are
added, and no specification shows a gain.

**One late checkpoint.** At the ninth checkpoint from the read ($k=8$, n = 496) the event-study interval lies below zero. With 13
correlated intervals at 95%, one exclusion is expected about half the time; the pre-registered statistic
is the window mean.

## Discussion

**Overlap, construction and lift.** The three quantities separate cleanly here (Table 1, Figure 1). By
*construction*, SciQ and PIQA were written by crowdworkers and ARC from exam collections, and under 1% of
their items (and of a TriviaQA sample) occur in the Pile: for them, near-zero overlap is guarantee enough. By *overlap*, LAMBADA looks
compromised: {{A_OVL}} of its passages, drawn from books, are in the training data ({{A_OVL_Q}} once quote marks are matched). By *lift*, it is not:
each read passage, compared with itself before its read and with matched passages, shows no jump, and
removing exposure from the fitted model leaves the accuracy curve intact. An overlap audit would flag
LAMBADA's curve as inflated by over a quarter; the causal estimate says its progress is generalisation.
For reading a progress curve, the question is not whether the test was seen but whether seeing it moved
the score, and with a public data order that can be measured, not assumed.

**Why one or two reads leave no mark.** Three regularities predict a small effect here. *Dose:*
memorisation rises steeply with duplicate count and model size (Carlini et al., 2023; Biderman et al.,
2023b), and most passages were read once or twice. *Forgetting:* the gain from one exposure is immediate and then
decays (Jagielski et al., 2023; Chang et al., 2024; Lesci et al., 2024), and Pythia 410M is trained on
roughly 35 times its compute-optimal token budget, the regime in which Bordt et al. (2025) find
contamination forgotten. Our first post-read checkpoint comes a median {{A_GAP}} steps
({{A_GAP_TOK}}B tokens) after the read, and the estimate there, {{A_K0}} ({{A_K0_CI}}), allows at most a
small trace by then. *Task:* a LAMBADA answer is the word the whole
passage points to, so a model that can read the passage gains little from having seen it. {{SPAN_DISCUSS}}
The null is consistent with controlled studies that find gains when test items are inserted repeatedly
(Magar & Schwartz, 2022; Jiang et al., 2024): what matters is the dose, and here the dose is low.

**Limitations and next steps.** The registered causal claim covers one model (Pythia 410M; exploratory reruns on 1.4B and on both sizes trained on deduplicated data show no lift beyond their placebos, Table 3), one benchmark (LAMBADA, the only
one with enough overlap) and low doses (1 to 3 copies for most passages), and it concerns *lasting* lift: a bump shorter than
our checkpoint spacing (median {{A_GAP}} steps, IQR {{A_GAP_IQR}}) would not be seen. Two measurement
limits apply:
exact search misses reworded copies, which biases estimates toward zero and which the audit bounds
(Table 3), and the hand validation of exposure tiers (100 passages per tier, drawn) is not yet labelled, though byte-level verification
in the batch makes false treatment dates unlikely. Each extension reuses the verified dating pipeline and
the frozen analysis unchanged: Pythia 2.8B and high-copy items locate the dose at which lift
begins; and the ten shuffle seeds, which read the same
passage at different steps, compare a passage with itself across runs; Pythia's 1,000-step checkpoints
allow a dense grid around each read to resolve transient lift.

## Conclusion

Overlap is not inflation. Because Pythia's training order is public and set by a seeded shuffle, the step
at which it reads each test passage is a random treatment date, and one training run becomes a natural
experiment. A pre-registered analysis of {{A_N_EV}} read LAMBADA passages finds that one or two reads do not
raise Pythia 410M's score: average gains above {{A_TOST_UP}} nats are excluded and exposure explains {{A_M}}
of measured progress, although more than a fifth of the benchmark is in its training data. Contamination audits
should report lift, not only overlap; the dating pipeline, the pre-registration and every number here are
rebuilt from the repository by one command each.

<div class="refs">

## References {.unnumbered}

Biderman, S., Schoelkopf, H., Anthony, Q., et al. (2023a). Pythia: A suite for analyzing large language models across training and scaling. *ICML*.

Biderman, S., Prashanth, U. S., Sutawika, L., Schoelkopf, H., Anthony, Q., Purohit, S., & Raff, E. (2023b). Emergent and predictable memorization in large language models. *NeurIPS*.

Bisk, Y., Zellers, R., Le Bras, R., Gao, J., & Choi, Y. (2020). PIQA: Reasoning about physical commonsense in natural language. *AAAI*.

Bordt, S., Srinivas, S., Boreiko, V., & von Luxburg, U. (2025). How much can we forget about data contamination? *ICML*. arXiv:2410.03249.

Brown, T. B., et al. (2020). Language models are few-shot learners. *NeurIPS*.

Callaway, B., & Sant'Anna, P. H. C. (2021). Difference-in-differences with multiple time periods. *Journal of Econometrics*, 225(2), 200–230.

Carlini, N., Ippolito, D., Jagielski, M., Lee, K., Tramèr, F., & Zhang, C. (2023). Quantifying memorization across neural language models. *ICLR*.

Chang, H., Park, J., Ye, S., Yang, S., Seo, Y., Chang, D.-S., & Seo, M. (2024). How do large language models acquire factual knowledge during pretraining? *NeurIPS*. arXiv:2406.11813.

Cheng, Y., Chang, Y., & Wu, Y. (2025). A survey on data contamination for large language models. arXiv:2502.14425.

Clark, P., et al. (2018). Think you have solved question answering? Try ARC, the AI2 reasoning challenge. arXiv:1803.05457.

Dodge, J., et al. (2021). Documenting large webtext corpora: A case study on the Colossal Clean Crawled Corpus. *EMNLP*.

Duan, M., Suri, A., Mireshghallah, N., Min, S., Shi, W., Zettlemoyer, L., Tsvetkov, Y., Choi, Y., Evans, D., & Hajishirzi, H. (2024). Do membership inference attacks work on large language models? *COLM*. arXiv:2402.07841.

Elazar, Y., et al. (2024). What's in my big data? *ICLR*.

Embretson, S. E., & Reise, S. P. (2000). *Item Response Theory for Psychologists*. Lawrence Erlbaum.

Gao, L., et al. (2020). The Pile: An 800GB dataset of diverse text for language modeling. arXiv:2101.00027.

Gao, L., et al. (2023). A framework for few-shot language model evaluation. Zenodo, doi:10.5281/zenodo.10256836.

Golchin, S., & Surdeanu, M. (2024). Time travel in LLMs: Tracing data contamination in large language models. *ICLR*.

Jagielski, M., et al. (2023). Measuring forgetting of memorized training examples. *ICLR*.

Jiang, M., Liu, K. Z., Zhong, M., Schaeffer, R., Ouyang, S., Han, J., & Koyejo, S. (2024). Investigating data contamination for pre-training language models. arXiv:2401.06059.

Joshi, M., Choi, E., Weld, D. S., & Zettlemoyer, L. (2017). TriviaQA: A large scale distantly supervised challenge dataset for reading comprehension. *ACL*.

Lesci, P., Meister, C., Hofmann, T., Vlachos, A., & Pimentel, T. (2024). Causal estimation of memorisation profiles. *ACL*.

Liu, J., Min, S., Zettlemoyer, L., Choi, Y., & Hajishirzi, H. (2024). Infini-gram: Scaling unbounded n-gram language models to a trillion tokens. *COLM*.

Magar, I., & Schwartz, R. (2022). Data contamination: From memorization to exploitation. *ACL*.

Maia Polo, F., Weber, L., Choshen, L., Sun, Y., Xu, G., & Yurochkin, M. (2024). tinyBenchmarks: Evaluating LLMs with fewer examples. *ICML*.

Mirzadeh, I., Alizadeh, K., Shahrokhi, H., Tuzel, O., Bengio, S., & Farajtabar, M. (2025). GSM-Symbolic: Understanding the limitations of mathematical reasoning in large language models. *ICLR*.

Oren, Y., Meister, N., Chatterji, N., Ladhak, F., & Hashimoto, T. B. (2024). Proving test set contamination in black-box language models. *ICLR*.

Paperno, D., et al. (2016). The LAMBADA dataset: Word prediction requiring a broad discourse context. *ACL*.

Phan, D., Pradhan, N., & Jankowiak, M. (2019). Composable effects for flexible and accelerated probabilistic programming in NumPyro. arXiv:1912.11554.

Sainz, O., et al. (2023). NLP evaluation in trouble: On the need to measure LLM data contamination for each benchmark. *Findings of EMNLP*.

Schaeffer, R., Miranda, B., & Koyejo, S. (2023). Are emergent abilities of large language models a mirage? *NeurIPS*.

Shi, W., Ajith, A., Xia, M., Huang, Y., Liu, D., Blevins, T., Chen, D., & Zettlemoyer, L. (2024). Detecting pretraining data from large language models. *ICLR*.

Sun, L., & Abraham, S. (2021). Estimating dynamic treatment effects in event studies with heterogeneous treatment effects. *Journal of Econometrics*, 225(2), 175–199.

Tirumala, K., Markosyan, A., Zettlemoyer, L., & Aghajanyan, A. (2022). Memorization without overfitting: Analyzing the training dynamics of large language models. *NeurIPS*.

van der Wal, O., Lesci, P., Müller-Eberstein, M., Saphra, N., Schoelkopf, H., Zuidema, W., & Biderman, S. (2025). PolyPythias: Stability and outliers across fifty language model pre-training runs. *ICLR*.

Welbl, J., Liu, N. F., & Gardner, M. (2017). Crowdsourcing multiple choice science questions. *W-NUT*.

</div>

<div class="appendix">

## Pre-registration and Every Change {.unnumbered}

Hypotheses (registered before data): **H1** IRT ability and raw accuracy disagree on when progress
speeds up or stalls; **H2** the answer's log-probability rises sharply right after exposure relative to
matched clean items, with no pre-trend; **H3** the exposure term is positive and grows with copy count;
**H4** the effect changes with ability; **H5** gains transfer only partly to paraphrases.

Changes, each logged before the results it affects (`docs/prereg_changes.md`): (1) the search request
rate, lowered after rate limiting (no effect on results); (2) the study item set and the development
split, fixed before any study score existed; (3) at the freeze, after the development analysis and before
any main-split analysis: full NUTS instead of variational inference for all intervals (the planned check
failed), the effect reported at one to three copies, the exposure share reweighted to LAMBADA's mix, and the decision
rules; (4) the same day, still before the main analysis: the missed-exposure audit, the placebo test, the
minimum detectable effect, and the rule that H5 is tested only if H2 holds. Two analyses were added
**after** the main results were seen and are labelled exploratory: (5) the IRT placebo
(`src/irt/placebo.py`; one shared exposure effect; NUTS with 2 chains, each 500 warm-up and 500 kept draws) on never-read passages
with fake read dates and, with identical settings, on the real dates; (6) the positive control, the frozen
event study rerun unchanged on the mean per-token log-probability of each passage's copied 13-word window
(`evals.score_cpu --span`, `event_study.run --outcome span`), reported whatever it showed. Three corrections for missed exposure followed, each with its method logged before it was run and each
reported beside the registered estimate: (7) curly quotes, found on the development split while building the
semantic tier, re-counted with straight quotes (`exposure.quote_recheck`), the newly found passages dated and
scored with the frozen pipeline and moved to the read group (`event_study.run --corrected`); (8) the
pre-registered semantic tier (`exposure.likely_tier`) and its sensitivity check dropping likely and ambiguous
passages from the controls (`--likely`); (9) the check moving likely passages to the read side at their
best-matching document's first read (`exposure.date_likely`, `--likely-treated`). A second model size was then
planned, logged before any of its scores existed, and is also exploratory: (10) the frozen event study rerun
unchanged on Pythia 1.4B, with the same passages, read dates and checkpoints, development split first
(`evals.score_cpu --model EleutherAI/pythia-1.4b`, `event_study.run --model pythia-1.4b`). The secondary
check on the deduplicated run, named in the plan from the start, had its method logged before any of its scores
existed: (11) the frozen event study rerun unchanged on Pythia 410M-deduped and then 1.4B-deduped, with read dates and copy counts from
the deduplicated run's own order, passages with no verified deduplicated read set aside, development split first
(`event_study.assemble --model pythia-410m-deduped`, `event_study.run --model pythia-410m-deduped`, and the same with `pythia-1.4b-deduped`).

## Checks on Simulated Data {.unnumbered}

`tests/test_irt_recovery.py` simulates checkpoints and items from the exposure model with known
parameters and checks that MAP fitting recovers a shared exposure effect, an effect near zero when nothing was read, the dose and ability terms, and the exposure share. The suite also checks the step mapping against
GPT-NeoX's index-building code, copy counting, the split, the placebo frame and the difference-in-differences
estimator on constructed data.

## Settings and Reproduction {.unnumbered}

All settings are in `configs/`; every output records its config hash and git commit. Event window
$k=-5,\dots,8$; five matches per treated passage, with replacement; 2,000 bootstrap resamples; three $t_0$
strata. Priors, all normal with mean 0: standard deviation 1 for ability $\theta$, 2 for difficulty $b$, 0.5 for log discrimination $\log a$, and 1 for each exposure term $\delta$. Reproduction from the repository root: `event_study.lambada_split`;
`evals.score_cpu --tag lambada_<split>`; `event_study.assemble --split <split>`; `event_study.run --split
<split>` (and `--placebo`, `--audit`); `irt.run`; `irt.nuts_check`; `irt.placebo --which real|placebo`;
`figures.paper_numbers`; `figures.paper_figs`; `paper/build.py`. Seeds: scoring 1234, split and bootstrap 0, IRT 0,
validation sample 20261202.

## Paper Checklist {.unnumbered}

**Compute.** Everything ran on one 4-core CPU machine with 16 GB of memory and no GPU. Scoring 30
checkpoints took 2.7 hours of wall-clock time on the main split and 0.8 hours on the development split
(scoring logs); Pythia 1.4B took 10.9 hours across both splits and the newly found passages, Pythia 410M-deduped 3.6 hours and Pythia 1.4B-deduped 12.8 hours across both splits. The rebuilt training-order maps take 8.2 GB of disk. **Assets and licences.** Pythia 410M and 1.4B, standard
and deduplicated, and their code (Apache 2.0); the Pile (custom terms on its Hugging Face card), read through infini-gram's
public API and EleutherAI's pre-shuffled token files; LAMBADA (EleutherAI's copy, MIT), SciQ (CC BY-NC 3.0),
ARC (CC BY-SA 4.0), TriviaQA (Apache 2.0); PIQA's source states no licence. We release code, configurations
and per-passage records, no model or new dataset. **Human subjects and language models.** Hand validation
is done by the two authors; no participants are recruited. No language model other than the Pythia
checkpoints under study is part of the method. **Broader impact.** The method tells benchmark users when
overlap with training data moves a score and when it does not. The main risk is over-reading a null: it
covers low-dose exposure in small models (410M and 1.4B) and does not license ignoring contamination at higher doses
or scales. Every training document we point to is already public.

</div>

:::
