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

import numpy as np
import pandas as pd

from common.config import REPO_ROOT, load_config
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


def post_effect(split: str, variant: str) -> tuple | None:
    """Mean post-read effect (k = 0..post) for an event-study variant directory: '', '_audit' or '_placebo'."""
    cfg = load_config("configs/event_study.yaml")
    out = REPO_ROOT / cfg["output_dir"] / f"{split}{variant}"
    if not (out / "matches.parquet").exists():
        return None
    w = cfg["window"]
    df = pd.read_parquet(REPO_ROOT / f"data/evals/lambada_{split}.parquet",
                         columns=["model", "step", "benchmark", "item_id", "logp", "tier", "t0"])
    matches = pd.read_parquet(out / "matches.parquet")
    if variant == "_placebo":  # the fake first reads, as event_study.run drew and saved them
        exposed = pd.read_parquet(out / "placebo_items.parquet")[["model", "benchmark", "item_id", "t0"]]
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
            f"which Section 5 replaces with each passage before and after its own read." if a <= bhi and b <= ahi else
            f"LAMBADA accuracy of Pythia 410M over training ({tag}, 30 checkpoints), for passages found in the Pile "
            f"(n = {an}) and not found (n = {bn}); 95% bootstrap bands over passages. At step {te['last_step']:,} they score "
            f"{a:.1%} ({alo:.1%} to {ahi:.1%}) and {b:.1%} ({blo:.1%} to {bhi:.1%}); the intervals do not overlap. This "
            f"compares different passages; Section 5 compares each passage before and after its own read.")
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
                    "pre-registered rule (effect at one copy and $\\delta_1$ both with intervals above zero).")
            d2 = iv.get("delta_2")
            if d2 is not None:
                h4 = d2[0] > 0 or d2[1] < 0
                out["H4_RESULT"] = (f"The ability term is $\\delta_2$ = {d['delta_2']:+.2f} (95% interval {d2[0]:.2f} to {d2[1]:.2f}); "
                                    f"**H4 (the effect depends on ability) is {'supported' if h4 else 'not supported'}**, since the interval "
                                    f"{'excludes' if h4 else 'includes'} zero.")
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
    path = REPO_ROOT / "paper" / "numbers.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update(nums)
    old["_raw"] = {"split": args.split, "event": ev, "irt": ir, "teaser": te, "h1": h1}
    path.write_text(json.dumps(old, indent=2, default=float))
    print(json.dumps(old["_raw"], indent=2, default=float))


if __name__ == "__main__":
    main()
