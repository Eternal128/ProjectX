"""Exploratory placebo for the exposure IRT model (added after the main results; docs/prereg_changes.md).

    python -m irt.placebo --split main --which real
    python -m irt.placebo --split main --which placebo

The frozen exposure IRT model gave a small negative effect of reading on the main split, while the
model-free event study found none. A placebo separates "reading lowers the score" from "the model's
fixed item curves misread how different passages learn". It fits the simplest exposure model (one
shared delta, no dose or ability term) by NUTS twice, with identical settings:

  real     the study passages with their real first-read steps
  placebo  only never-read (clean) passages; the half that the event-study placebo gave fake read steps
           (data/results/event_study/<split>_placebo/placebo_items.parquet) count as "exposed" from then on

No passage in the placebo was read, so its delta is the model's bias under no effect. Writes
<output_dir>/<split>/placebo_<which>.json with the posterior mean and 95% interval of delta.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from common.config import REPO_ROOT, load_config
from irt.data import from_eval_frame
from irt.fit import fit_nuts
from irt.models import ModelSpec, Priors


def placebo_frame(df: pd.DataFrame, fake: pd.DataFrame) -> pd.DataFrame:
    """Clean passages only, with the fake first-read steps; real t0 and copy counts are dropped."""
    out = df[df["tier"] == "clean"].drop(columns=["t0", "n"])
    out = out.merge(fake[["benchmark", "item_id", "t0"]], on=["benchmark", "item_id"], how="left")
    out["n"] = np.where(out["t0"].notna(), 1.0, 0.0)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/irt.yaml")
    ap.add_argument("--split", choices=["dev", "main"], required=True)
    ap.add_argument("--which", choices=["real", "placebo"], required=True)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--samples", type=int, default=500)
    ap.add_argument("--chains", type=int, default=2)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    df = pd.read_parquet(REPO_ROOT / f"data/evals/lambada_{args.split}.parquet",
                         columns=["model", "step", "benchmark", "item_id", "y", "t0", "n", "tier"])
    if args.which == "placebo":
        es = load_config("configs/event_study.yaml")["output_dir"]
        fake = pd.read_parquet(REPO_ROOT / es / f"{args.split}_placebo" / "placebo_items.parquet")
        df = placebo_frame(df, fake)
    data = from_eval_frame(df)
    spec = ModelSpec(exposure=True, dose=False, ability=False, priors=Priors.from_config(cfg))
    s = fit_nuts(data, spec, args.warmup, args.samples, args.chains, cfg["seed"])
    d = np.asarray(s["delta_0"]).reshape(-1)
    from irt import fit as _fit

    out = {"which": args.which, "items": int(data.n_items), "exposed_items": int(df.loc[df["t0"].notna(), "item_id"].nunique()),
           "delta": [float(d.mean()), *np.quantile(d, [0.025, 0.975]).tolist()],
           "settings": {"warmup": args.warmup, "samples": args.samples, "chains": args.chains, "seed": cfg["seed"]},
           "nuts_split_rhat_max": _fit.LAST_NUTS_RHAT}
    path = REPO_ROOT / cfg["output_dir"] / args.split / f"placebo_{args.which}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
