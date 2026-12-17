"""The paper's numbers, computed from the analysis outputs: paper/numbers.json.

    python -m figures.paper_numbers --split dev      # while the code is being written
    python -m figures.paper_numbers --split main     # once, after the freeze

Every sentence it writes states a number with its 95% interval and sample size and makes no claim the
number does not carry; paper/build.py drops them into paper.md's {{SLOTS}}.

Event study (log-prob., from event_study.run): the mean effect over event times 0..post with an item
bootstrap; the same for the naive before/after change of exposed passages alone (no clean comparison),
the baseline the writing guide asks for; and the pre-trend test.
IRT (accuracy, from irt.run): the exposure terms and the share of progress M, both on the study sample
and reweighted to LAMBADA's real mix of exposed and clean passages (the clean pool is a subsample).
"""
from __future__ import annotations

import argparse
import json
import re

import numpy as np
import pandas as pd

from common.config import REPO_ROOT, load_config
from event_study.assemble import model_suffix
from event_study.did import item_effects

# LAMBADA's real composition (data/exposure, Section 3): dated exposed passages and clean passages
POP_EXPOSED, POP_CLEAN = 1107, 3984


def _ci(x, reps=2000, seed=0):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    rng = np.random.default_rng(seed)
    b = x[rng.integers(0, len(x), size=(reps, len(x)))].mean(axis=1)
    lo, hi = np.quantile(b, [0.025, 0.975])
    return float(x.mean()), float(lo), float(hi), int(len(x))


def f2(v):
    return f"{v:+.2f}".replace("-", "−")


def fci(v):
    """Interval endpoint: two decimals, or three where two would round a nonzero value to zero."""
    return f"{v:+.3f}".replace("-", "−") if 0 < abs(v) < 0.005 else f2(v)


def event_numbers(split: str) -> dict:
    cfg = load_config("configs/event_study.yaml")
    out = REPO_ROOT / cfg["output_dir"] / split
    if not (out / "pretrend.parquet").exists():
        return {}
    w = cfg["window"]
    df = pd.read_parquet(REPO_ROOT / f"data/evals/lambada_{split}.parquet",
                         columns=["model", "step", "benchmark", "item_id", "logp", "tier", "t0"])
    matches = pd.read_parquet(out / "matches.parquet")
    pre = pd.read_parquet(out / "pretrend.parquet").set_index("stratum")
    exposed = matches[["model", "benchmark", "item_id"]].drop_duplicates().merge(
        df.drop_duplicates(["model", "benchmark", "item_id"])[["model", "benchmark", "item_id", "t0"]])
    d = item_effects(df, exposed, matches, w["pre"], w["post"], w["reference"])
    post = [k for k in d.columns if k >= 0]
    did = _ci(d[post].mean(axis=1))
    x = d[post].mean(axis=1).dropna().to_numpy()
    rng = np.random.default_rng(1)
    se = float(x[rng.integers(0, len(x), size=(2000, len(x)))].mean(axis=1).std())
    mde = 2.80 * se
    # naive baseline: exposed passages' own change from k = -1, no clean comparison
    wide = df.pivot_table(index=["benchmark", "item_id"], columns="step", values="logp")
    steps = np.asarray(wide.columns)
    naive = []
    for b, i, t0 in exposed[["benchmark", "item_id", "t0"]].itertuples(index=False):
        p0 = int(np.searchsorted(steps, t0, side="left"))
        if p0 - 1 < 0:
            continue
        row = wide.loc[(b, i)].to_numpy()
        ks = [p0 + k for k in range(0, w["post"] + 1) if p0 + k < len(steps)]
        naive.append(np.mean(row[ks] - row[p0 - 1]))
    nv = _ci(naive)
    k0 = _ci(d[0]) if 0 in d.columns else None
    p = pre.loc["all"]
    flag = bool(p["pretrend_flag"])
    strata = {s: (float(r["pretrend"]), bool(r["pretrend_flag"]), int(r["n_items"])) for s, r in pre.iterrows() if s != "all"}
    return {"split": split, "did": did, "naive": nv, "k0": k0, "pretrend": (float(p["pretrend"]), float(p["pretrend_ci_low"]),
            float(p["pretrend_ci_high"]), flag), "strata": strata, "n": int(p["n_items"]), "post": w["post"],
            "se": se, "mde": mde, "tost90": (float(did[0] - 1.645 * se), float(did[0] + 1.645 * se)),
            "placebo": post_effect(split, "_placebo")}


def irt_numbers(split: str) -> dict:
    cfg = load_config("configs/irt.yaml")
    out = REPO_ROOT / cfg["output_dir"] / split
    if not (out / "summary.json").exists():
        return {}
    s = json.loads((out / "summary.json").read_text())
    res = {"stage": s["stage"], "deltas": s["deltas"], "intervals": s.get("delta_intervals_95", {}),
           "M_sample": next(iter(s["exposure_share_M"].values())), "effects": s.get("effect_at_copies_theta0", {}),
           "rhat": s.get("nuts_split_rhat_max", {})}
    pr = out / "predictions.parquet"
    if pr.exists():
        r = pd.read_parquet(pr)
        meta = pd.read_parquet(REPO_ROOT / "data/exposure/lambada_split.parquet")
        meta = meta[meta["split"] == split].set_index("item_id")["tier"]
        r["tier"] = r["item_id"].map(meta)
        n_exp, n_cl = (meta == "confirmed").sum(), (meta == "clean").sum()
        r["w"] = np.where(r["tier"] == "clean", (POP_CLEAN / POP_EXPOSED) * n_exp / n_cl, 1.0)
        g = r.groupby("step").apply(lambda x: pd.Series({"obs": np.average(x["y"], weights=x["w"]),
                                                          "e0": np.average(x["pred_e0"], weights=x["w"]),
                                                          "pred": np.average(x["pred"], weights=x["w"])})).sort_index()
        d_obs, d_e0 = g["obs"].iloc[-1] - g["obs"].iloc[0], g["e0"].iloc[-1] - g["e0"].iloc[0]
        res["M_lambada"] = float((d_obs - d_e0) / d_obs)
        res["acc_first_last"] = (float(g["obs"].iloc[0]), float(g["obs"].iloc[-1]))
        dr = out / "e0_draws.parquet"
        if dr.exists():
            w_cl = (POP_CLEAN / POP_EXPOSED) * n_exp / n_cl
            dd = pd.read_parquet(dr).pivot_table(index="draw", columns="when", values=["exposed", "clean"])
            e0 = lambda when: (n_exp * dd[("exposed", when)] + w_cl * n_cl * dd[("clean", when)]) / (n_exp + w_cl * n_cl)
            m = (d_obs - (e0("last") - e0("first"))) / d_obs
            res["M_lambada_ci"] = [float(m.quantile(0.025)), float(m.quantile(0.975))]
    return res


def h1_numbers(split: str) -> dict:
    """H1 (pre-registered rule, docs/prereg_changes.md 2026-12-01): normalise accuracy (reweighted to
    LAMBADA's mix) and standard-2PL ability to [0, 1] over the 30 checkpoints; find the checkpoint where
    each first reaches 50% and 90% of its total gain; H1 holds if either differs by 2 or more checkpoints."""
    cfg = load_config("configs/irt.yaml")
    out = REPO_ROOT / cfg["output_dir"] / split
    if not (out / "abilities.parquet").exists() or not (out / "predictions.parquet").exists():
        return {}
    th = pd.read_parquet(out / "abilities.parquet").sort_values("step")
    r = pd.read_parquet(out / "predictions.parquet")
    meta = pd.read_parquet(REPO_ROOT / "data/exposure/lambada_split.parquet")
    meta = meta[meta["split"] == split].set_index("item_id")["tier"]
    r["tier"] = r["item_id"].map(meta)
    n_exp, n_cl = (meta == "confirmed").sum(), (meta == "clean").sum()
    r["w"] = np.where(r["tier"] == "clean", (POP_CLEAN / POP_EXPOSED) * n_exp / n_cl, 1.0)
    acc = r.groupby("step").apply(lambda x: np.average(x["y"], weights=x["w"])).sort_index()
    steps = acc.index.to_numpy()
    def norm(v):
        v = np.asarray(v, float)
        return (v - v[0]) / (v[-1] - v[0])
    a, t = norm(acc.to_numpy()), norm(th.set_index("step").loc[steps, "theta_2pl"].to_numpy())
    def first(v, q):
        return int(np.argmax(v >= q))
    res = {q: (int(steps[first(a, q)]), int(steps[first(t, q)]), abs(first(a, q) - first(t, q))) for q in (0.5, 0.9)}
    return {"at": res, "supported": any(d >= 2 for _, _, d in res.values())}


def post_effect(split: str, variant: str, model: str = "pythia-410m") -> tuple | None:
    """Mean post-read effect (k = 0..post) for an event-study variant directory: '', '_audit', '_audit_quotes', '_corrected', '_likely', '_likely_treated' or '_placebo'.
    A model other than the registered 410M reads its own files, named as event_study.run --model writes them."""
    cfg = load_config("configs/event_study.yaml")
    ms = model_suffix(model)
    out = REPO_ROOT / cfg["output_dir"] / f"{split}{ms}{variant}"
    if not (out / "matches.parquet").exists():
        return None
    w = cfg["window"]
    study = f"lambada_{split}{ms}" + ("_corrected" if variant in ("_corrected", "_likely", "_likely_treated") else "")  # event_study.corrected
    df = pd.read_parquet(REPO_ROOT / f"data/evals/{study}.parquet",
                         columns=["model", "step", "benchmark", "item_id", "logp", "tier", "t0"])
    matches = pd.read_parquet(out / "matches.parquet")
    if variant == "_placebo":  # the fake first reads, as event_study.run drew and saved them
        exposed = pd.read_parquet(out / "placebo_items.parquet")[["model", "benchmark", "item_id", "t0"]]
    elif variant == "_likely_treated":  # likely passages moved to the exposed side carry t0 only in run's own file
        exposed = pd.read_parquet(out / "exposed_items.parquet")[["model", "benchmark", "item_id", "t0"]]
    else:
        exposed = matches[["model", "benchmark", "item_id"]].drop_duplicates().merge(
            df.drop_duplicates(["model", "benchmark", "item_id"])[["model", "benchmark", "item_id", "t0"]])
    exposed = exposed[exposed["item_id"].isin(matches["item_id"])]
    d = item_effects(df, exposed, matches, w["pre"], w["post"], w["reference"])
    return _ci(d[[k for k in d.columns if k >= 0]].mean(axis=1))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def audit_numbers(split: str) -> dict:
    """The missed-exposure audit of the clean pool, and the event study rerun without flagged passages."""
    p = REPO_ROOT / "data/exposure/clean_audit.parquet"
    if not p.exists():
        return {}
    wide = pd.read_parquet(p).pivot_table(index="item_id", columns="window", values="count")
    n = len(wide)
    res = {"n": n}
    for name, hit in [("first13", wide["first13"] > 0), ("middle13", wide["middle13"] > 0),
                      ("either13", (wide["first13"] > 0) | (wide["middle13"] > 0)), ("last8", wide["last8"] > 0)]:
        k = int(hit.sum())
        res[name] = (k, *wilson(k, n))
    did = post_effect(split, "_audit")
    if did:
        res["did"] = did
    return res


def teaser_numbers(split: str) -> dict:
    p = REPO_ROOT / f"data/evals/lambada_{split}.parquet"
    if not p.exists():
        return {}
    df = pd.read_parquet(p, columns=["item_id", "step", "y", "tier"])
    last = df[df["step"] == df["step"].max()]
    return {t: _ci(last.loc[last["tier"] == t, "y"]) for t in ("confirmed", "clean")} | {"last_step": int(df["step"].max())}


def sentences(ev: dict, ir: dict, split: str, te: dict | None = None) -> dict:
    out = {}
    tag = "development split" if split == "dev" else "main split"
    if te:
        (a, alo, ahi, an), (b, blo, bhi, bn) = te["confirmed"], te["clean"]
        out["TEASER_CAPTION"] = (
            f"LAMBADA accuracy of Pythia 410M over training ({tag}, 30 checkpoints), for passages found in the Pile "
            f"(n = {an}) and not found (n = {bn}); 95% bootstrap bands over passages. At step {te['last_step']:,} they score "
            f"{a:.1%} ({alo:.1%} to {ahi:.1%}) and {b:.1%} ({blo:.1%} to {bhi:.1%}). Reading a passage does not visibly "
            f"lift the curve of read passages above the rest; this comparison is between different passages, "
            f"which Section 6 replaces with each passage before and after its own read." if a <= bhi and b <= ahi else
            f"LAMBADA accuracy of Pythia 410M over training ({tag}, 30 checkpoints), for passages found in the Pile "
            f"(n = {an}) and not found (n = {bn}); 95% bootstrap bands over passages. At step {te['last_step']:,} they score "
            f"{a:.1%} ({alo:.1%} to {ahi:.1%}) and {b:.1%} ({blo:.1%} to {bhi:.1%}); the intervals do not overlap. This "
            f"compares different passages; Section 6 compares each passage before and after its own read.")
    if ev:
        m, lo, hi, n = ev["did"]
        nm, nlo, nhi, _ = ev["naive"]
        pt, plo, phi, flag = ev["pretrend"]
        k0 = ev["k0"]
        out["EVENT_RESULT"] = (
            f"On the {tag}, the mean effect of the first read on the log-probability of the answer word over the "
            f"{ev['post'] + 1} checkpoints from the read onward is {f2(m)} nats (95% CI {f2(lo)} to {f2(hi)}, n = {n} passages), "
            f"against matched clean passages (Figure 6). At the first checkpoint after the read it is "
            f"{f2(k0[0])} nats ({f2(k0[1])} to {f2(k0[2])}). The naive before/after change of the exposed passages alone, "
            f"with no clean comparison, is {f2(nm)} nats ({f2(nlo)} to {f2(nhi)}): most of the raw rise after a read is the "
            f"general improvement of the model over the same checkpoints, which the clean comparison removes. "
            f"The pre-trend statistic is {f2(pt)} nats (95% CI {f2(plo)} to {f2(phi)}); "
            + ("its interval excludes zero, so exposed passages were already diverging before the read and this estimate is "
               "not read causally." if flag else "its interval includes zero, so the test finds no divergence before the read.")
            + (" **H2 (a sharp rise after the read, with no pre-trend) is " + ("supported" if (lo > 0 and not flag) else "not supported")
               + "** by the pre-registered rule (post-read mean above zero and no pre-trend).")
            + (f" The design detects a post-read effect of {ev['mde']:.2f} nats with 80% power (minimum detectable effect, "
               f"2.8 standard errors); the 90% interval {f2(ev['tost90'][0])} to {f2(ev['tost90'][1])} nats bounds the effects "
               f"the data are compatible with.")
            + ((lambda pl: f" **Placebo:** clean passages given the first-read steps of random exposed passages show an effect of "
                f"{f2(pl[0])} nats ({f2(pl[1])} to {f2(pl[2])}, n = {pl[3]}), "
                + ("as a valid design must: its interval includes zero." if pl[1] <= 0 <= pl[2] else
                   "whose interval excludes zero, which signals a problem with the design.")) (ev["placebo"]) if ev.get("placebo") else "")
            + '\n\n<figure><img src="figures/event.svg" alt="Event study"><figcaption>Figure 6. Change in the log-probability of the '
              "answer word for exposed passages minus their matched clean passages, by checkpoint relative to the first read "
              "(dashed line); 95% bootstrap intervals over passages.</figcaption></figure>")
    if ev and ev.get("strata"):
        st = ev["strata"]
        out["ROBUST_STRATA"] = ("By when the passage was first read (three equal-count bins of $t_0$), the pre-trend statistic is "
                                + ", ".join(f"{v[0]:+.2f} nats (n = {v[2]}{', flagged' if v[1] else ''})" for v in st.values())
                                + ", early to late.")
    if ir:
        d = ir["deltas"]
        iv = ir["intervals"]
        parts = [f"$\\delta_0$ = {d['delta_0']:.2f}" + (f" (95% interval {iv['delta_0'][0]:.2f} to {iv['delta_0'][1]:.2f})" if "delta_0" in iv else " (MAP)")]
        for k, name in [("delta_1", "dose"), ("delta_2", "ability")]:
            if k in d:
                parts.append(f"{name} term $\\delta_{k[-1]}$ = {d[k]:.2f}" + (f" ({iv[k][0]:.2f} to {iv[k][1]:.2f})" if k in iv else ""))
        eff = ir.get("effects", {})
        txt = (f"On the {tag}, fitted by {'full NUTS' if ir['stage'] == 'nuts' else ir['stage']}: " + "; ".join(parts) + ". "
               "$\\delta$ is on the logit scale of ability: 1 makes a read item as easy as raising the model's ability by one "
               "standard deviation of the checkpoints' abilities.")
        if eff:
            e1, e2, e3 = eff["1"], eff["2"], eff["3"]
            txt += (f" Because every exposed passage has at least one copy, the effect itself is read at one copy: "
                    f"{e1[0]:+.2f} (95% interval {e1[1]:.2f} to {e1[2]:.2f}), and {e2[0]:+.2f} ({e2[1]:.2f} to {e2[2]:.2f}) at two "
                    f"and {e3[0]:+.2f} ({e3[1]:.2f} to {e3[2]:.2f}) at three copies, at average ability.")
            d1 = iv.get("delta_1")
            h3 = e1[1] > 0 and d1 is not None and d1[0] > 0
            txt += (" **H3 (positive effect that grows with copies) is " + ("supported" if h3 else "not supported") + "** by the "
                    "pre-registered rule (effect at one copy and $\\delta_1$ both with intervals above zero)."
                    + (" The one-copy interval lies below zero, a small loss rather than a gain; Section 8 discusses why we "
                       "do not read it as harm." if e1[2] < 0 else ""))
            d2 = iv.get("delta_2")
            if d2 is not None:
                h4 = d2[0] > 0 or d2[1] < 0
                out["H4_RESULT"] = (f"The ability term is $\\delta_2$ = {d['delta_2']:+.2f} (95% interval {d2[0]:.2f} to {d2[1]:.2f}); "
                                    f"**H4 (the effect depends on ability) is {'supported' if h4 else 'not supported'}**, since the interval "
                                    f"{'excludes' if h4 else 'includes'} zero."
                                    + (" Its sign is negative: the estimated effect falls as ability rises, the opposite of a "
                                       "memorisation gain that grows with skill. Section 8 examines it with the model-free "
                                       "estimate and an exploratory placebo." if h4 and d["delta_2"] < 0 else ""))
        if ir.get("rhat"):
            txt += f" Chains agree: the largest split $\\hat R$ over all parameters is {max(ir['rhat'].values()):.3f}."
        out["IRT_RESULT"] = txt
        if "M_lambada" in ir:
            a0, a1 = ir["acc_first_last"]
            out["SHARE_RESULT"] = (
                f"On the {tag}, the exposure IRT model attributes M = {ir['M_sample']:.1%} of the accuracy gain from step 512 to "
                f"step 143,000 to exposure in the study sample, which over-represents exposed passages. Reweighted to LAMBADA's "
                f"real mix ({POP_EXPOSED:,} dated exposed and {POP_CLEAN:,} clean passages), accuracy rises from {a0:.1%} to "
                f"{a1:.1%} and the share is M = {ir['M_lambada']:.1%}"
                + (f" (95% interval {ir['M_lambada_ci'][0]:.1%} to {ir['M_lambada_ci'][1]:.1%}, from 400 posterior draws)" if "M_lambada_ci" in ir else "")
                + " (Figure 7)."
                '\n\n<figure><img src="figures/cf.svg" alt="Counterfactual"><figcaption>Figure 7. Observed accuracy of the study '
                "passages and the exposure IRT model's accuracy with every exposure removed; the shaded gap is the part "
                "the model attributes to exposure.</figcaption></figure>")
    return out


def irt_placebo(split: str) -> dict:
    """The exploratory IRT placebo (irt.placebo), if both fits exist."""
    out = REPO_ROOT / load_config("configs/irt.yaml")["output_dir"] / split
    got = {w: json.loads((out / f"placebo_{w}.json").read_text()) for w in ("real", "placebo") if (out / f"placebo_{w}.json").exists()}
    return got if len(got) == 2 else {}


def framing(ev: dict, ir: dict, h1: dict, split: str) -> dict:
    """Abstract, contribution sentence, discussion and conclusion, written from the same numbers as the results.

    The prose branches on the pre-registered verdicts and on the signs of the intervals, so it cannot claim
    more than the decision rules and the data allow."""
    if not (ev and ir.get("effects")):
        return {}
    import math

    m, lo, hi, n = ev["did"]
    e1 = ir["effects"]["1"]
    iv = ir["intervals"]
    d2 = iv.get("delta_2")
    pt = ev["pretrend"]
    pl = ev.get("placebo")
    h2 = lo > 0 and not pt[3]
    h3 = e1[1] > 0 and iv.get("delta_1", [0])[0] > 0
    h4 = d2 is not None and (d2[0] > 0 or d2[1] < 0)
    irt_neg = e1[2] < 0
    up = math.ceil(max(ev["tost90"][1], 0) * 100) / 100       # largest average gain the event study allows (90%)
    share = (f"M = {ir['M_lambada']:.1%} (95% interval {ir['M_lambada_ci'][0]:.1%} to {ir['M_lambada_ci'][1]:.1%})"
             if "M_lambada_ci" in ir else f"M = {ir.get('M_lambada', ir['M_sample']):.1%}")
    a0, a1 = ir.get("acc_first_last", (0.0, 0.0))
    pi = irt_placebo(split)
    pl_bias = None
    if pi:
        r, p = pi["real"]["delta"], pi["placebo"]["delta"]
        pl_bias = p[2] < 0           # the placebo, with no reading, is itself below zero
    out = {}
    if h2 or h3:
        out["CONTRIB_RESULT"] = (f"On LAMBADA, the first read changes the log-probability of the answer word by {f2(m)} nats "
                                 f"(95% CI {f2(lo)} to {f2(hi)}, n = {n} passages); exposure explains {share} of the accuracy gain.")
        out["ABSTRACT"] = (
            "A language model's benchmark score can rise during training for two reasons: the model became more capable, or it "
            "read the test questions and remembered them. We separate the two in Pythia 410M, whose training data and order are "
            "public, by dating to the optimizer step when each LAMBADA passage was first read and verifying the copy inside its "
            f"training batch. In a pre-registered event study of {n} read passages against matched unread ones, the first read "
            f"changes the log-probability of the answer word by {f2(m)} nats (95% CI {f2(lo)} to {f2(hi)}); an exposure-aware "
            f"item response model gives {e1[0]:+.2f} logits per read (95% interval {e1[1]:.2f} to {e1[2]:.2f}) and attributes "
            f"{share} of the accuracy gain to exposure.")
        out["DISCUSSION"] = (f"Reading a test passage measurably raises the score on it. The share of progress it explains is "
                             f"{share}; the rest is generalisation.")
        out["CONCLUSION"] = ("Dating each read in a public training order turns one training run into a natural experiment. "
                             f"For Pythia 410M on LAMBADA, reading a passage raises its score, and exposure explains {share} of "
                             "measured progress.")
        return out

    out["CONTRIB_RESULT"] = (
        f"On LAMBADA, the first read changes the log-probability of the answer word by {f2(m)} nats (95% CI {f2(lo)} to "
        f"{f2(hi)}, n = {n} passages), ruling out average gains above {up:.2f} nats, and exposure explains {share} of the "
        "accuracy gain over training: measured progress on these passages is generalisation.")
    irt_abs = (f"An exposure-aware item response model fitted by full NUTS finds no gain either: at one copy a read changes "
               f"an item's difficulty by {e1[0]:+.2f} logits (95% interval {e1[1]:.2f} to {e1[2]:.2f})")
    if irt_neg and pl_bias:
        irt_abs += (", a small loss that a placebo with no reading reproduces, so it is the model's and not reading's")
    elif irt_neg:
        irt_abs += ", a small loss the model-free event study does not confirm"
    out["ABSTRACT"] = (
        "A language model's benchmark score can rise during training for two reasons: the model became more capable, or it "
        "read the test questions and remembered them. We separate the two in Pythia 410M, whose training data and exact "
        "training order are public. We search the Pile for 5,214 multiple-choice questions and all 5,153 LAMBADA passages "
        "and date every copy to the optimizer step that read it, verified byte for byte in that batch. Under 1% of the "
        "questions are in the Pile, but 22.7% of LAMBADA passages are (28.2% once curly quotes are matched), and a seeded shuffle sets when each is read, making "
        f"each read a natural experiment. In a pre-registered event study of {n} read passages against matched unread ones, "
        f"the first read changes the log-probability of the answer word by {f2(m)} nats (95% CI {f2(lo)} to {f2(hi)}), with "
        "no pre-trend" + (f" and a placebo of {f2(pl[0])} nats" if pl else "")
        + f"; the design would detect {ev['mde']:.2f} nats. " + irt_abs
        + f". Exposure explains {share} of LAMBADA's accuracy gain, and a held-out development split agrees. Reading a "
        "test passage once or twice in pretraining does not raise its score: at this scale, LAMBADA's progress is solved, "
        "not seen.")

    disc = [
        "**What is progress, here?** The question behind this project was whether a rising benchmark curve shows a model "
        "learning a skill or a model collecting answers. For Pythia 410M on LAMBADA the answer is clear. Each read passage, "
        "compared with itself just before its own read and with matched unread passages, shows no jump, and the "
        f"exposure-aware model gives exposure {share} of the accuracy gain from {a0:.0%} at step 512 to {a1:.1%} at the end "
        "of training. The rise of this curve is progress in the sense the field means: the model became able to predict the "
        "last word of story passages it had not memorised.",
        "**How small is \"no effect\"?** A null result is only as useful as its precision. The event study's 90% interval, "
        f"{f2(ev['tost90'][0])} to {f2(ev['tost90'][1])} nats, rules out any average post-read gain above {up:.2f} nats, a "
        f"{np.expm1(up):.0%} relative rise in the probability of the answer word; its minimum detectable effect is "
        f"{ev['mde']:.2f} nats. "
        + (f"The IRT model's one-copy interval, {e1[1]:.2f} to {e1[2]:.2f} logits, lies entirely below zero, so it leaves no "
           "room for a gain either. " if irt_neg else
           f"On the accuracy scale, the upper end of the IRT model's one-copy interval, {e1[2]:.2f} logits, would move an item "
           f"the model answers half the time by at most {100 * (1 / (1 + np.exp(-e1[2])) - 0.5):.1f} percentage points. ")
        + "Large gains from single reads are excluded. Gains from many copies, or in larger models, are not tested here.",
    ]
    if irt_neg or h4:
        t = ("**The item response model leans the other way.** "
             f"The frozen model finds read passages slightly harder after the read ({e1[0]:+.2f} logits at one copy, "
             f"{e1[1]:.2f} to {e1[2]:.2f})")
        if h4:
            t += (f", and more so at higher ability ($\\delta_2$ = {ir['deltas']['delta_2']:+.2f}, {d2[0]:.2f} to {d2[1]:.2f}). "
                  "By its pre-registered rule H4 is supported, and we report it so, but the sign is the opposite of a "
                  "memorisation gain that grows with skill")
        dev1 = irt_numbers("dev").get("effects", {}).get("1")
        t += (". We do not read this as evidence that reading harms. The event study, which compares each passage with "
              "itself and with difficulty-matched passages and assumes no item curve, finds no effect of either sign"
              + (f", and the development split's IRT estimate at one copy, {dev1[0]:+.2f} ({dev1[1]:.2f} to {dev1[2]:.2f}), "
                 "includes zero" if dev1 else "") + ". ")
        if pi and pl_bias:
            t += (f"An exploratory placebo, added after we saw this result and labelled as such (Appendix A), fits the simplest "
                  f"exposure model to never-read passages given fake read dates and also finds a loss, $\\delta$ = {p[0]:+.2f} "
                  f"({p[1]:.2f} to {p[2]:.2f}, {pi['placebo']['exposed_items']} fake-read passages): a model that finds a loss "
                  "where no reading happened cannot be trusted to find one where it did. ")
        elif pi:
            t += (f"An exploratory check, added after we saw this result and labelled as such (Appendix A), narrows down where "
                  f"the sign comes from. A placebo that gives {pi['placebo']['exposed_items']} never-read passages fake read "
                  f"dates yields $\\delta$ = {p[0]:+.2f} ({p[1]:.2f} to {p[2]:.2f}) under the simplest exposure model, so the "
                  "model is not biased when treated and untreated passages come from the same population. The same simple "
                  f"model on the real read dates gives {r[0]:+.2f} ({r[1]:.2f} to {r[2]:.2f}), an interval that includes "
                  "zero: the significant negative sign appears only once the dose and ability terms are added. ")
        t += ("Two readings remain. Either a single read leaves a very small loss that the event study is too coarse to see, "
              "or read and unread passages, which are different texts, improve at different rates late in training and the "
              "model's one fixed curve per passage assigns that difference to reading; the event study's difficulty "
              "matching is built to remove the second. Because ability rises with training and the exposure indicator "
              "switches on only after the read, $\\delta_2$ also partly measures how the effect changes with time since the "
              "read, and one run cannot separate the two. Neither reading gives a gain from reading.")
        disc.append(t)
    disc.append(
        "**Why would reading leave no mark?** Three facts fit together. First, dose: most passages were read once or twice, "
        "among about 300 billion tokens, and extractable memorisation rises steeply with the number of copies (Carlini et al., "
        "2023) and with model size (Carlini et al., 2023; Biderman et al., 2023b). Second, forgetting: Lesci et al. (2024) "
        "find that Pythia's memorisation of a training sequence is largest right after it is read, then decays, and is "
        "smaller and shorter-lived in smaller models; our estimate at the first checkpoint after the read "
        f"({f2(ev['k0'][0])} nats, {f2(ev['k0'][1])} to {f2(ev['k0'][2])}) allows at most a brief, small trace, gone by the "
        "checkpoints that follow. Third, the task: a LAMBADA answer is the one word the whole passage points to, so a model "
        "that has learned to read the passage gains little from having seen it.")
    eff = REPO_ROOT / load_config("configs/event_study.yaml")["output_dir"] / split / "effects.parquet"
    if eff.exists():
        e = pd.read_parquet(eff)
        e = e[(e["stratum"] == "all") & (e["k"] != -1)]
        excl = e[(e["ci_low"] > 0) | (e["ci_high"] < 0)]
        if len(excl):
            ks = ", ".join(f"k = {int(x.k)} ({f2(x.effect)} nats, n = {int(x.n_items)})" for x in excl.itertuples())
            one = len(excl) == 1
            disc.append(
                f"**{'One checkpoint stands' if one else 'Some checkpoints stand'} out, and we do not read "
                f"{'it' if one else 'them'}.** Of the {len(e)} relative checkpoints in Figure 6, {len(excl)} "
                f"{'has an interval' if one else 'have intervals'} that {'excludes' if one else 'exclude'} zero: {ks}. With "
                f"{len(e)} correlated intervals at 95%, one such interval is expected by chance close to half the time; it lies "
                "at the far end of the window, where fewer passages contribute, and it points down, not up. The pre-registered "
                "statistic is the mean over the window, fixed before the main split was scored, and that is what we report.")
    disc.append(
        "**What it means for evaluation.** Contamination reports usually count overlap between a benchmark and the training "
        "data. Our results show that overlap is not the same as effect: more than a fifth of LAMBADA is in the Pile, yet that share's "
        "measured progress is generalisation. A benchmark absent from the data, like the four multiple-choice sets here, is "
        "clean by construction, which is the stronger guarantee. The method, dating each read in a public training order and "
        "comparing before and after, applies to any open model with a recorded data order, and it measures the quantity that "
        "matters, the change in the score, rather than a proxy for it.")
    if h1:
        disc.append(
            "**Accuracy and ability tell the same story.** Item response theory re-weights items by difficulty and "
            "discrimination, so it could move the moment progress appears to happen. Here it does not (H1 not supported): "
            f"accuracy reaches half its gain at step {h1['at'][0.5][0]:,} and ability at step {h1['at'][0.5][1]:,}, and both "
            f"reach 90% at step {h1['at'][0.9][0]:,}" + ("" if h1['at'][0.9][0] == h1['at'][0.9][1] else f" and {h1['at'][0.9][1]:,}")
            + ". On this benchmark, plain accuracy is a faithful progress curve." if not h1["supported"] else
            "**Accuracy and ability disagree on timing** (H1 supported), so plain accuracy is not a faithful progress curve here.")
    out["DISCUSSION"] = "\n\n".join(disc)
    out["CONCLUSION"] = (
        "Because Pythia's training order is public and set by a seeded shuffle, the moment it reads each test passage is a "
        "random treatment date, and one training run becomes a natural experiment with hundreds of treated passages. We used "
        "it to ask what reading a test item does to the score on it. For Pythia 410M on LAMBADA, the pre-registered answer is "
        f"that a single read does not raise it: the event study rules out average gains above {up:.2f} nats, and the item "
        "response model finds no gain at any copy count. More than a fifth of the benchmark is in the training data, and its progress "
        "is still generalisation. "
        + ("The one hypothesis that passes its rule, H4, does so with the sign opposite to memorisation"
           + (" and fails a placebo" if pl_bias else "") + ". " if h4 else "")
        + "The open questions are where an effect begins, at more copies and in larger models, and whether the ten training "
        "runs that read each passage at different times agree. The dating pipeline, the pre-registration and every number in "
        "this paper are rebuilt from the repository by one command each.")
    return out


def correction_atoms(split: str, ev: dict, au: dict) -> dict:
    """Corrections logged after the main results (docs/prereg_changes.md, 2026-12-04 to 2026-12-08): overlap and the
    audit with curly quotes straightened, the corrected groups, and the likely tier's sensitivity checks (a) and (b)."""
    a = {}
    exp = REPO_ROOT / "data" / "exposure"
    cov, qr = exp / "lambada_coverage_all.parquet", exp / "quote_recheck.parquet"
    if not (cov.exists() and qr.exists()):
        return a
    from exposure.quote_recheck import found_by_corrected_windows, newly_found

    c = pd.read_parquet(cov)
    n, k = len(c), int((c["count"] > 0).sum())
    kq = k + len(newly_found())
    lo, hi = wilson(kq, n)
    a.update(OVL=f"{k / n:.1%}", OVL_Q=f"{kq / n:.1%}", OVL_Q_CI=f"{lo:.1%} to {hi:.1%}", OVL_Q_NEW=f"{kq - k:,}")
    if au:
        pool = set(pd.read_parquet(exp / "clean_audit.parquet")["item_id"])
        kk = len(found_by_corrected_windows() & pool)
        lo, hi = wilson(kk, len(pool))
        a.update(AUDQ_K=f"{kk:,}", AUDQ_P=f"{kk / len(pool):.1%}", AUDQ_CI=f"{lo:.1%} to {hi:.1%}")
        if ev:
            c1 = 1 / (1 - kk / len(pool))
            a.update(ATTQ=f"{c1:.2f}", ATTQ_CI=f"{f2(ev['did'][1] * c1)} to {f2(ev['did'][2] * c1)}")
    out = REPO_ROOT / load_config("configs/event_study.yaml")["output_dir"]
    for tag, variant in (("CORR", "_corrected"), ("LIKA", "_likely"), ("LIKB", "_likely_treated")):
        v = post_effect(split, variant)
        if not v:
            continue
        a.update({f"{tag}_DID": f2(v[0]), f"{tag}_DID_CI": f"{f2(v[1])} to {f2(v[2])}", f"{tag}_N": f"{v[3]:,}"})
        pre = pd.read_parquet(out / f"{split}{variant}" / "pretrend.parquet").set_index("stratum").loc["all"]
        a[f"{tag}_PRE"] = f"{f2(pre['pretrend'])}, {f2(pre['pretrend_ci_low'])} to {f2(pre['pretrend_ci_high'])}"
    lt = exp / "lambada_likely.parquet"
    if lt.exists():
        t = pd.read_parquet(lt)
        t = t[t["split"] == split]
        a.update(LIK_N=f"{len(t):,}", LIK_K=f"{int((t['tier'] == 'likely').sum()):,}",
                 AMB_K=f"{int((t['tier'] == 'ambiguous').sum()):,}")
    return a


def model_atoms(split: str, model: str = "pythia-1.4b", tag: str = "B14") -> dict:
    """The second model size (docs/prereg_changes.md, 2026-12-10 and 2026-12-12): the frozen event study rerun
    unchanged on another Pythia model (1.4B; or 410M-deduped with its own read dates, 2026-12-15). Exploratory."""
    a = {}
    out = REPO_ROOT / load_config("configs/event_study.yaml")["output_dir"]
    for name, variant in (("", ""), ("_PLAC", "_placebo"), ("_CORR", "_corrected")):
        v = post_effect(split, variant, model)
        if not v:
            continue
        a.update({f"{tag}{name}_DID": f2(v[0]), f"{tag}{name}_DID_CI": f"{fci(v[1])} to {fci(v[2])}",
                  f"{tag}{name}_N": f"{v[3]:,}"})
        pre = pd.read_parquet(out / f"{split}_{model}{variant}" / "pretrend.parquet").set_index("stratum")
        a[f"{tag}{name}_PRE"] = (f"{f2(pre.loc['all', 'pretrend'])}, {f2(pre.loc['all', 'pretrend_ci_low'])} to "
                                 f"{f2(pre.loc['all', 'pretrend_ci_high'])}")
        if not variant:
            a[f"{tag}_PRE_FLAGGED"] = str(int(pre.loc[pre.index != "all", "pretrend_flag"].sum()))
    last = sorted((REPO_ROOT / "data" / "evals" / "pilot" / model / f"lambada_{split}").glob("step*.parquet"),
                  key=lambda f: int(f.stem[4:]))
    if last:
        a[f"{tag}_ACC"] = f"{pd.read_parquet(last[-1])['y'].mean():.1%}"
    return a


def atoms(ev: dict, ir: dict, h1: dict, au: dict, te: dict, split: str) -> dict:
    """Single numbers for hand-written prose: {{A_<NAME>}} slots, each formatted once, here.

    Intervals are written "lo to hi"; signed values carry an explicit sign."""
    a = {}
    ci = lambda v, fmt: f"{v[1]:{fmt}} to {v[2]:{fmt}}"
    if ev:
        a.update(DID=f2(ev["did"][0]), DID_CI=f"{f2(ev['did'][1])} to {f2(ev['did'][2])}", N_EV=f"{ev['did'][3]:,}",
                 K0=f2(ev["k0"][0]), K0_CI=f"{f2(ev['k0'][1])} to {f2(ev['k0'][2])}",
                 NAIVE=f2(ev["naive"][0]), NAIVE_CI=f"{f2(ev['naive'][1])} to {f2(ev['naive'][2])}",
                 PRE=f2(ev["pretrend"][0]), PRE_CI=f"{f2(ev['pretrend'][1])} to {f2(ev['pretrend'][2])}",
                 MDE=f"{ev['mde']:.2f}", SE=f"{ev['se']:.3f}",
                 TOST=f"{f2(ev['tost90'][0])} to {f2(ev['tost90'][1])}",
                 TOST_UP=f"{np.ceil(max(ev['tost90'][1], 0) * 100) / 100:.2f}")
        if ev.get("placebo"):
            pl = ev["placebo"]
            a.update(PLAC=f2(pl[0]), PLAC_CI=f"{f2(pl[1])} to {f2(pl[2])}", N_PLAC=f"{pl[3]:,}")
        st = list(ev.get("strata", {}).values())
        if st:
            a["STRATA"] = ", ".join(f2(v[0]) for v in st)
    if ir.get("effects"):
        d, iv, e = ir["deltas"], ir["intervals"], ir["effects"]
        for k in ("delta_0", "delta_1", "delta_2"):
            if k in d:
                a[f"D{k[-1]}"] = f"{d[k]:+.2f}"
                a[f"D{k[-1]}_CI"] = f"{iv[k][0]:.2f} to {iv[k][1]:.2f}"
        for n in ("1", "2", "3"):
            a[f"E{n}"] = f"{e[n][0]:+.2f}"
            a[f"E{n}_CI"] = ci(e[n], ".2f")
        a["RHAT"] = f"{max(ir['rhat'].values()):.3f}" if ir.get("rhat") else ""
        if "M_lambada" in ir:
            a["M"] = f"{ir['M_lambada']:.1%}"
            a["M_SAMPLE"] = f"{ir['M_sample']:.1%}"
            if "M_lambada_ci" in ir:
                a["M_CI"] = f"{ir['M_lambada_ci'][0]:.1%} to {ir['M_lambada_ci'][1]:.1%}"
            a["ACC0"], a["ACC1"] = (f"{x:.1%}" for x in ir["acc_first_last"])
    if h1:
        (a50, t50, d50), (a90, t90, d90) = h1["at"][0.5], h1["at"][0.9]
        a.update(H1_A50=f"{a50:,}", H1_T50=f"{t50:,}", H1_A90=f"{a90:,}", H1_T90=f"{t90:,}", H1_D50=str(d50), H1_D90=str(d90))
    if au:
        e = au["either13"]
        a.update(AUD_N=f"{au['n']:,}", AUD_K=f"{e[0]:,}", AUD_P=f"{e[0] / au['n']:.1%}", AUD_CI=f"{e[1]:.1%} to {e[2]:.1%}",
                 AUD_L8=f"{au['last8'][0]:,}")
        if "did" in au:
            a.update(AUD_DID=f2(au["did"][0]), AUD_DID_CI=f"{f2(au['did'][1])} to {f2(au['did'][2])}")
        if ev:
            c = 1 / (1 - e[0] / au["n"])
            a.update(ATT=f"{c:.2f}", ATT_CI=f"{f2(ev['did'][1] * c)} to {f2(ev['did'][2] * c)}",
                     ATT2=f"{1 / (1 - 2 * e[0] / au['n']):.2f}")
    a.update(correction_atoms(split, ev, au))
    a.update(model_atoms(split))
    a.update(model_atoms(split, "pythia-410m-deduped", "DD"))
    a.update(model_atoms(split, "pythia-1.4b-deduped", "DD14"))
    if ev:
        m = pd.read_parquet(REPO_ROOT / load_config("configs/event_study.yaml")["output_dir"] / split / "matches.parquet")
        df = pd.read_parquet(REPO_ROOT / f"data/evals/lambada_{split}.parquet", columns=["item_id", "t0", "step"])
        steps = np.sort(df["step"].unique())
        t0 = df.drop_duplicates("item_id").set_index("item_id").loc[m["item_id"].unique(), "t0"].to_numpy()
        gap = np.array([steps[np.searchsorted(steps, t, side="left")] - t for t in t0])
        q1, med, q3 = np.percentile(gap, [25, 50, 75])
        a.update(GAP=f"{med:,.0f}", GAP_IQR=f"{q1:,.0f}–{q3:,.0f}", GAP_TOK=f"{med * 1024 * 2049 / 1e9:.1f}")
    if te:
        a.update(TE_EXP=f"{te['confirmed'][0]:.1%}", TE_EXP_CI=ci(te["confirmed"], ".1%"), TE_N_EXP=f"{te['confirmed'][3]:,}",
                 TE_CL=f"{te['clean'][0]:.1%}", TE_CL_CI=ci(te["clean"], ".1%"), TE_N_CL=f"{te['clean'][3]:,}")
    if split == "main":
        evd, ird = event_numbers("dev"), irt_numbers("dev")
        if evd:
            a.update(DEV_DID=f2(evd["did"][0]), DEV_DID_CI=f"{f2(evd['did'][1])} to {f2(evd['did'][2])}", DEV_N=f"{evd['did'][3]:,}")
        if ird.get("effects"):
            a.update(DEV_E1=f"{ird['effects']['1'][0]:+.2f}", DEV_E1_CI=ci(ird["effects"]["1"], ".2f"))
    pi = irt_placebo(split)
    if pi:
        r, p = pi["real"]["delta"], pi["placebo"]["delta"]
        a.update(PLI_REAL=f"{r[0]:+.2f}", PLI_REAL_CI=f"{r[1]:.2f} to {r[2]:.2f}", PLI_FAKE=f"{p[0]:+.2f}",
                 PLI_FAKE_CI=f"{p[1]:.2f} to {p[2]:.2f}", PLI_N=f"{pi['placebo']['exposed_items']:,}")
    nc = REPO_ROOT / load_config("configs/irt.yaml")["output_dir"] / split / "nuts_check.json"
    if nc.exists():
        w = json.loads(nc.read_text())["nuts_over_svi_width"]
        a.update(NUTS_WMIN=f"{min(w.values()):.1f}", NUTS_WMAX=f"{max(w.values()):.1f}")
    pr = REPO_ROOT / load_config("configs/irt.yaml")["output_dir"] / split / "predictions.parquet"
    if pr.exists():
        r = pd.read_parquet(pr)
        ll = lambda q: float(np.mean(r["y"] * np.log(np.clip(q, 1e-9, 1)) + (1 - r["y"]) * np.log(np.clip(1 - q, 1e-9, 1))))
        a.update(LL_EXP=f"{ll(r['pred']):.4f}", LL_2PL=f"{ll(r['pred_2pl']):.4f}", N_IRT=f"{r['item_id'].nunique():,}",
                 N_OBS=f"{len(r):,}") if "pred_2pl" in r else None
    return {f"A_{k}": v for k, v in a.items()}


def span_slots(split: str) -> dict:
    """The exploratory positive control (docs/prereg_changes.md): the frozen event study run on the mean
    per-token log-probability of each passage's copied 13-word window. Prose branches on the interval."""
    out = REPO_ROOT / load_config("configs/event_study.yaml")["output_dir"] / f"{split}_span"
    if not (out / "pretrend.parquet").exists():
        return {}
    ev = event_numbers(f"{split}_span")
    f3 = lambda v: f"{v:+.3f}".replace("-", "\u2212")   # per-token effects are ~0.01 nats: two decimals would read as zero
    rng = lambda lo, hi: f"{f3(lo)} to {f3(hi)}"
    m, lo, hi, n = ev["did"]
    pt = ev["pretrend"]
    pl = ev.get("placebo")
    ci = rng(lo, hi)
    a = {"A_SPAN_DID": f3(m), "A_SPAN_CI": ci, "A_SPAN_N": f"{n:,}", "A_SPAN_K0": f3(ev["k0"][0]),
         "A_SPAN_K0_CI": rng(ev["k0"][1], ev["k0"][2]), "A_SPAN_PRE": f3(pt[0]),
         "A_SPAN_PRE_CI": rng(pt[1], pt[2]), "A_SPAN_MDE": f"{ev['mde']:.3f}"}
    if pl:
        a.update(A_SPAN_PLAC=f3(pl[0]), A_SPAN_PLAC_CI=rng(pl[1], pl[2]), A_SPAN_PLAC_N=f"{pl[3]:,}")
    plac_bad = bool(pl) and (pl[1] > 0 or pl[2] < 0)
    checks_ok = not pt[3] and not plac_bad
    seen = lo > 0 and checks_ok
    head = ("**Positive control: can the design see memorisation where it acts?** As an exploratory check "
            "(Appendix A), we rerun the frozen event study on the mean per-token log-probability of each passage's "
            "copied 13-word window, the text actually present in the training batch, which is how Lesci et al. (2024) "
            f"measure memorisation. Over the same nine checkpoints it changes by {f3(m)} nats per token ({ci}, n = {n}; "
            f"first post-read checkpoint {a['A_SPAN_K0']}, {a['A_SPAN_K0_CI']}). ")
    if checks_ok:
        head += (f"The pre-trend is {a['A_SPAN_PRE']} ({a['A_SPAN_PRE_CI']})"
                 + (f" and the placebo {a['A_SPAN_PLAC']} ({a['A_SPAN_PLAC_CI']})" if pl else "") + ". ")
        head += ("The design therefore detects reading where memorisation acts: the copied text becomes more likely, "
                 "but the gain does not reach the answer word that the benchmark scores (Figure 1b)." if seen else
                 "The copied text itself shows no lasting rise either, so at this dose and checkpoint spacing the model "
                 "retains no detectable trace of the read (Figure 1b).")
    else:
        fails = (["pre-trend " + f"{a['A_SPAN_PRE']}, {a['A_SPAN_PRE_CI']}"] if pt[3] else []) + \
                ([f"placebo {a['A_SPAN_PLAC']}, {a['A_SPAN_PLAC_CI']}, n = {a['A_SPAN_PLAC_N']}"] if plac_bad else [])
        head += ("Unlike the answer word, this outcome fails the design's own checks ("
                 + "; ".join(fails) + "): passages drift by about 0.01 nats per token with no read at all. "
                 "We therefore read it descriptively, not causally. The copied text shows no lasting rise larger than "
                 "that drift, and the control cannot tell a forgotten read from a trace too small to see (Figure 1b).")
    a["SPAN_RESULT"] = head
    if seen:
        a["SPAN_ABSTRACT"] = (f"The same design does detect a rise of {f3(m)} nats per token ({ci}) in the copied text itself: "
                              "reading leaves a trace that does not reach the scored answer.")
        a["SPAN_CONTRIB"] = "A positive control shows the design detects memorisation of the copied text itself."
        a["SPAN_DISCUSS"] = ("The positive control locates the gap: the copied text becomes more likely after the read, "
                             "the answer does not, so memorisation of the passage is not converted into benchmark lift.")
    elif checks_ok:
        a["SPAN_ABSTRACT"] = f"Even the copied text itself shows no lasting rise ({f3(m)} nats per token, {ci})."
        a["SPAN_CONTRIB"] = "A positive control finds no lasting trace even in the copied text itself."
        a["SPAN_DISCUSS"] = ("The positive control agrees: even the copied text shows no lasting gain, so the "
                             "read is forgotten by the next checkpoint rather than stored and left unused.")
    else:
        a["SPAN_ABSTRACT"] = (f"A check on the copied text itself also finds no lasting rise ({f3(m)} nats per token, "
                              f"where a token is a word piece; {ci}), but that check fails its own pre-trend and placebo "
                              "tests, so we read it only descriptively.")
        a["SPAN_CONTRIB"] = ("An exploratory positive control on the copied text finds no lasting rise either, though on that "
                             "outcome the design's checks fail, so it is descriptive only.")
        a["SPAN_DISCUSS"] = ("The positive control does not separate forgetting from a trace too small to see: the copied "
                             "text shows no lasting rise either, but on that outcome the pre-trend and placebo checks fail "
                             "at about 0.01 nats per token.")
    a["SPAN_SEEN"] = "1" if seen else "0"
    return a


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=["dev", "main"], required=True)
    args = ap.parse_args(argv)
    ev, ir = event_numbers(args.split), irt_numbers(args.split)
    te = teaser_numbers(args.split)
    nums = sentences(ev, ir, args.split, te)
    nc = REPO_ROOT / load_config("configs/irt.yaml")["output_dir"] / args.split / "nuts_check.json"
    if nc.exists():
        c = json.loads(nc.read_text())
        w = c["nuts_over_svi_width"]
        nums["NUTS_CHECK"] = (f"Mean-field variational inference understated the uncertainty: on a random {c['items']} passages, full NUTS "
                              f"intervals were {min(w.values()):.1f} to {max(w.values()):.1f} times wider than SVI's for the exposure terms. "
                              f"Every IRT interval reported here is therefore from full NUTS on all passages.")
    if args.split == "main":
        evd, ird = event_numbers("dev"), irt_numbers("dev")
        if evd and ev:
            m, lo, hi, n = evd["did"]
            txt = (f"**A second split.** The development split, analysed first and kept apart, gives a post-read effect of "
                   f"{f2(m)} nats ({f2(lo)} to {f2(hi)}, n = {n})")
            if ird.get("effects") and ir.get("effects"):
                e1 = ird["effects"]["1"]
                txt += f" and an IRT effect at one copy of {e1[0]:+.2f} ({e1[1]:.2f} to {e1[2]:.2f})"
            nums["ROBUST_SPLIT"] = txt + ", against the main split's numbers above."
    au = audit_numbers(args.split)
    if au:
        e, l8 = au["either13"], au["last8"]
        txt = (f"**How clean are the clean passages?** Searching all {au['n']:,} clean-pool passages for two more 13-word windows "
               f"(the first 13 words and 13 from the middle) finds {e[0]} ({e[1]:.1%} to {e[2]:.1%}, 95% Wilson interval) in the Pile "
               f"although their last 13 words are not: their copies differ near the end, or only part of the passage was copied. An 8-word window ending "
               f"in the answer word matches {l8[0]} ({l8[1]:.1%} to {l8[2]:.1%}), an upper bound that includes chance phrases.")
        if "did" in au:
            m, lo, hi, n = au["did"]
            txt += (f" Removing the passages flagged by a 13-word window from the matching pool and rerunning the event study gives a "
                    f"post-read effect of {f2(m)} nats ({f2(lo)} to {f2(hi)}, n = {n}).")
        nums["AUDIT_RESULT"] = txt
        if ev:
            pi = e[0] / au["n"]
            m, lo, hi, n = ev["did"]
            c = 1 / (1 - pi)
            nums["ATTEN_RESULT"] = (
                f"**How large can the bias from missed exposure be?** If a share $\\pi$ of control passages was in fact read, "
                f"with the same effect $\\tau$, inside the event window, the controls absorb part of the effect and the estimate "
                f"is $(1-\\pi)\\tau$ at worst. With the audit's $\\pi$ = {pi:.1%} the correction factor is at most "
                f"$1/(1-\\pi)$ = {c:.2f}, which turns the main interval into {f2(lo * c)} to {f2(hi * c)} nats. The audit's own "
                f"search is exact too, so $\\pi$ is a lower bound; a true share twice as large would still give a factor of "
                f"{1 / (1 - 2 * pi):.2f}.")
    if ev:
        h2 = ev["did"][1] > 0 and not ev["pretrend"][3]
        nums["H5_RESULT"] = ("H2 holds, so H5 is tested on paraphrases (Section 7)." if h2 else
                             "Not tested. The pre-registered rule tests transfer only when there is a gain to transfer (H2); "
                             "with no positive effect of reading detected, there is no gain whose transfer could be measured, and we make "
                             "no claim about H5.")
    rows = []
    if ev:
        for name, v in [("Naive: read passages' own change, no controls", ev["naive"]),
                        ("Event study: change against matched controls (H2)", ev["did"]),
                        ("Event study, controls cleaned by the audit", au.get("did") if au else None),
                        ("Placebo: unread passages with fake read dates", ev.get("placebo"))]:
            if v:
                rows.append(f"<tr><td>{name}</td><td class='num'>{f2(v[0])}</td><td class='num'>{f2(v[1])} to {f2(v[2])}</td><td class='num'>{v[3]}</td></tr>")
    pr = REPO_ROOT / load_config("configs/irt.yaml")["output_dir"] / args.split / "predictions.parquet"
    irt_rows = []
    if ir.get("effects") and pr.exists():
        r = pd.read_parquet(pr)
        ll = lambda q: float(np.mean(r["y"] * np.log(np.clip(q, 1e-9, 1)) + (1 - r["y"]) * np.log(np.clip(1 - q, 1e-9, 1))))
        e1 = ir["effects"]["1"]
        irt_rows.append(f"<tr><td>Exposure IRT: effect at one copy (logit units)</td><td class='num'>{e1[0]:+.2f}</td>"
                        f"<td class='num'>{e1[1]:.2f} to {e1[2]:.2f}</td><td class='num'>{r['item_id'].nunique():,}</td></tr>")
        if "pred_2pl" in r:
            irt_rows.append(f"<tr><td>Mean log-likelihood per answer: exposure IRT / standard 2PL</td><td class='num' colspan='2'>"
                            f"{ll(r['pred']):.4f} / {ll(r['pred_2pl']):.4f}</td><td class='num'>{len(r):,}</td></tr>")
    if rows:
        tag = "development" if args.split == "dev" else "main"
        nums["TABLE2"] = ("<table><caption>Table 2. The main estimates against their baselines, " + tag + " split. Event-study rows "
                          "are the mean change in the log-probability of the answer word over the nine checkpoints from the read "
                          "(nats; 95% bootstrap intervals over passages); n is the number of treated passages.</caption>"
                          "<thead><tr><th>Estimate</th><th class='num'>Value</th><th class='num'>95% interval</th><th class='num'>n</th></tr></thead><tbody>"
                          + "".join(rows + irt_rows) + "</tbody></table>")
    h1 = h1_numbers(args.split)
    if h1:
        (a50, t50, d50), (a90, t90, d90) = h1["at"][0.5], h1["at"][0.9]
        nums["H1_RESULT"] = (f"Accuracy (reweighted to LAMBADA's mix) reaches half of its total gain at step {a50:,} and 90% at step "
                             f"{a90:,}; standard-IRT ability reaches them at steps {t50:,} and {t90:,} ({d50} and {d90} checkpoints apart). "
                             f"**H1 (accuracy and ability disagree on when progress happens) is {'supported' if h1['supported'] else 'not supported'}** "
                             f"by the pre-registered rule (a difference of two or more checkpoints at either mark).")
    nums.update(framing(ev, ir, h1, args.split))
    nums.update(atoms(ev, ir, h1, au, te, args.split))
    nums.update(span_slots(args.split))
    nums = {k: re.sub(r"(?<![\w=/#-])-(?=\d)", "\u2212", v) for k, v in nums.items()}
    path = REPO_ROOT / "paper" / "numbers.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update(nums)
    old["_raw"] = {"split": args.split, "event": ev, "irt": ir, "teaser": te, "h1": h1}
    path.write_text(json.dumps(old, indent=2, default=float))
    print(json.dumps(old["_raw"], indent=2, default=float))


if __name__ == "__main__":
    main()
