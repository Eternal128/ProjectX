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
            float(p["pretrend_ci_high"]), flag), "strata": strata, "n": int(p["n_items"]), "post": w["post"]}


def irt_numbers(split: str) -> dict:
    cfg = load_config("configs/irt.yaml")
    out = REPO_ROOT / cfg["output_dir"] / split
    if not (out / "summary.json").exists():
        return {}
    s = json.loads((out / "summary.json").read_text())
    res = {"stage": s["stage"], "deltas": s["deltas"], "intervals": s.get("delta_intervals_95", {}),
           "M_sample": next(iter(s["exposure_share_M"].values()))}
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
            + '\n\n<figure><img src="figures/event.svg" alt="Event study"><figcaption>Figure 6. Change in the log-probability of the '
              "answer word for exposed passages minus their matched clean passages, by checkpoint relative to the first read "
              "(dashed line); 95% bootstrap intervals over passages.</figcaption></figure>")
    if ir:
        d = ir["deltas"]
        iv = ir["intervals"]
        parts = [f"$\\delta_0$ = {d['delta_0']:.2f}" + (f" (95% interval {iv['delta_0'][0]:.2f} to {iv['delta_0'][1]:.2f})" if "delta_0" in iv else " (MAP)")]
        for k, name in [("delta_1", "dose"), ("delta_2", "ability")]:
            if k in d:
                parts.append(f"{name} term $\\delta_{k[-1]}$ = {d[k]:.2f}" + (f" ({iv[k][0]:.2f} to {iv[k][1]:.2f})" if k in iv else ""))
        out["IRT_RESULT"] = (f"On the {tag}, stage `{ir['stage']}`: " + "; ".join(parts) + ". $\\delta$ is on the logit scale of "
                             "ability: a value of 1 makes a read item as easy as raising the model's ability by one standard "
                             "deviation of the checkpoints' abilities.")
        if "M_lambada" in ir:
            a0, a1 = ir["acc_first_last"]
            out["SHARE_RESULT"] = (
                f"On the {tag}, the exposure IRT model attributes M = {ir['M_sample']:.1%} of the accuracy gain from step 512 to "
                f"step 143,000 to exposure in the study sample, which over-represents exposed passages. Reweighted to LAMBADA's "
                f"real mix ({POP_EXPOSED:,} dated exposed and {POP_CLEAN:,} clean passages), accuracy rises from {a0:.1%} to "
                f"{a1:.1%} and the share is M = {ir['M_lambada']:.1%} (Figure 7)."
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
    path = REPO_ROOT / "paper" / "numbers.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update(nums)
    old["_raw"] = {"split": args.split, "event": ev, "irt": ir, "teaser": te}
    path.write_text(json.dumps(old, indent=2, default=float))
    print(json.dumps(old["_raw"], indent=2, default=float))


if __name__ == "__main__":
    main()
