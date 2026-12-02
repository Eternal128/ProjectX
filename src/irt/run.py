"""Fit IRT models on data/evals and write data/results/irt/.

    python -m irt.run --config configs/irt.yaml

Fits the configured exposure-IRT stage and the standard 2PL for comparison,
then writes accuracy curves with the exposure-removed counterfactual.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from common.config import REPO_ROOT, load_config, provenance, write_parquet
from irt.counterfactual import accuracy_curves, exposure_share
from irt.data import from_eval_frame
from irt.fit import fit_map, fit_nuts, fit_svi
from irt.models import ModelSpec, Priors, linear_predictor


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/irt.yaml")
    ap.add_argument("--split", choices=["dev", "main"], default=None,
                    help="LAMBADA study split: reads data/evals/lambada_<split>.parquet, writes <output_dir>/<split>/")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.split:
        cfg["evals_path"] = f"data/evals/lambada_{args.split}.parquet"
        cfg["output_dir"] = f"{cfg['output_dir']}/{args.split}"
    df = pd.read_parquet(cfg["evals_path"], columns=["model", "step", "benchmark", "item_id", "y", "t0", "n"])
    data = from_eval_frame(df)

    priors = Priors.from_config(cfg)
    spec = ModelSpec(exposure=True, dose=cfg["terms"]["dose"], ability=cfg["terms"]["ability"], priors=priors)
    base = ModelSpec(exposure=False, priors=priors)  # standard 2PL for comparison

    m = cfg["map"]
    if cfg["stage"] in ("svi", "nuts"):
        if cfg["stage"] == "svi":
            s = cfg["svi"]
            samples = fit_svi(data, spec, s["steps"], s["learning_rate"], s["posterior_samples"], cfg["seed"])
        else:  # full NUTS on every item: chosen on the development split, where SVI's intervals were too narrow
            nu = cfg["nuts"]
            samples = fit_nuts(data, spec, nu["num_warmup"], nu["num_samples"], nu["num_chains"], cfg["seed"])
        params = {k: v.mean(axis=0) for k, v in samples.items() if k != "y"}
        intervals = {k: np.quantile(v, [0.025, 0.975]).tolist() for k, v in samples.items() if k.startswith("delta")}
        # the exposure effect at 1, 2 and 3 copies, at the average checkpoint ability (theta = 0): every
        # exposed item has n >= 1, so delta_0 alone (n = 0) is an extrapolation and not reported as the effect
        d0 = samples["delta_0"].reshape(-1)
        d1 = samples["delta_1"].reshape(-1) if "delta_1" in samples else np.zeros_like(d0)
        derived = {}
        for n in (1, 2, 3):
            e = d0 + d1 * np.log1p(n)
            derived[str(n)] = [float(e.mean()), *np.quantile(e, [0.025, 0.975]).tolist()]
    else:
        params = fit_map(data, spec, m["steps"], m["learning_rate"], cfg["seed"])
        intervals, derived = {}, {}
    params_2pl = fit_map(data, base, m["steps"], m["learning_rate"], cfg["seed"])

    curves = accuracy_curves(params, data, spec)
    curves_2pl = accuracy_curves(params_2pl, data, base).rename(columns={"acc_predicted": "acc_predicted_2pl"})
    curves = curves.merge(curves_2pl[["model", "step", "acc_predicted_2pl"]], on=["model", "step"])
    shares = {mdl: exposure_share(g["acc_observed"].to_numpy(), g["acc_e0"].to_numpy())
              for mdl, g in curves.groupby("model")}

    prov = provenance(cfg, args.config)
    out = cfg["output_dir"]
    write_parquet(curves, f"{out}/accuracy_curves.parquet", prov)
    theta = pd.DataFrame({"model": [a[0] for a in data.ability_ids], "step": [a[1] for a in data.ability_ids],
                          "theta": params["theta"], "theta_2pl": params_2pl["theta"]})
    write_parquet(theta, f"{out}/abilities.parquet", prov)
    # per-row predictions with and without exposure, so the share of progress can be reweighted to a
    # population whose exposure rate differs from the study sample's (the clean pool is a subsample)
    arr = data.arrays()
    zero = np.zeros_like(arr["E"])
    pred = 1 / (1 + np.exp(-np.asarray(linear_predictor(params, arr["item"], arr["ability"], arr["E"], arr["n"], spec))))
    pred_e0 = 1 / (1 + np.exp(-np.asarray(linear_predictor(params, arr["item"], arr["ability"], zero, zero, spec))))
    rows = pd.DataFrame({"item_id": [str(data.item_ids[i]).split("::")[-1] for i in arr["item"]],
                         "model": [data.ability_ids[j][0] for j in arr["ability"]],
                         "step": [data.ability_ids[j][1] for j in arr["ability"]],
                         "y": arr["y"], "E": arr["E"], "pred": pred, "pred_e0": pred_e0,
                         "pred_2pl": 1 / (1 + np.exp(-np.asarray(linear_predictor(params_2pl, arr["item"], arr["ability"], zero, zero, base))))})
    write_parquet(rows, f"{out}/predictions.parquet", prov)
    if intervals:  # posterior draws of the exposure-removed accuracy at the first and last checkpoint, by group,
        # so the share of progress gets an interval (figures.paper_numbers reweights the groups)
        rng = np.random.default_rng(cfg["seed"])
        n_draw = len(next(iter(samples.values())))
        exposed_item = df.assign(e=pd.to_numeric(df["t0"], errors="coerce").notna()).groupby(
            df["benchmark"].astype(str) + "::" + df["item_id"].astype(str))["e"].any()
        is_exp = exposed_item.reindex(data.item_ids).to_numpy()
        steps_ab = np.array([s_ for _, s_ in data.ability_ids])
        first, last = steps_ab.min(), steps_ab.max()
        draws = []
        for j in rng.choice(n_draw, size=min(400, n_draw), replace=False):
            pj = {k: v[j] for k, v in samples.items() if k != "y"}
            for when, st in (("first", first), ("last", last)):
                m = steps_ab[arr["ability"]] == st
                e0 = 1 / (1 + np.exp(-np.asarray(linear_predictor(pj, arr["item"][m], arr["ability"][m], zero[m], zero[m], spec))))
                ex = is_exp[arr["item"][m]]
                draws.append({"draw": int(j), "when": when, "exposed": float(e0[ex].mean()), "clean": float(e0[~ex].mean())})
        write_parquet(pd.DataFrame(draws), f"{out}/e0_draws.parquet", prov)
    summary = {"provenance": prov, "stage": cfg["stage"], "exposure_share_M": shares,
               "deltas": {k: float(v) for k, v in params.items() if k.startswith("delta")},
               "delta_intervals_95": intervals, "effect_at_copies_theta0": derived}
    if cfg["stage"] == "nuts":
        from irt import fit as _fit

        summary["nuts_split_rhat_max"] = _fit.LAST_NUTS_RHAT
    (REPO_ROOT / out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
