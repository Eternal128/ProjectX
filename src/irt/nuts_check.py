"""Check the SVI intervals with full NUTS on a random subset of items (AGENTS.md, fitting order step 4).

    python -m irt.nuts_check --split dev

Fits the configured exposure model to the same seeded subset of items (configs/irt.yaml:
nuts.item_subset_size) twice, by SVI and by NUTS, and writes both sets of 95% intervals for the
exposure terms and the effect at 1 to 3 copies to <output_dir>/<split>/nuts_check.json. Mean-field SVI
tends to give intervals that are too narrow; the paper reports the ratio of interval widths.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from common.config import REPO_ROOT, load_config
from irt.data import from_eval_frame
from irt.fit import fit_nuts, fit_svi
from irt.models import ModelSpec, Priors


def summarise(samples: dict) -> dict:
    out = {k: [float(np.mean(v)), *np.quantile(v, [0.025, 0.975]).tolist()]
           for k, v in samples.items() if k.startswith("delta")}
    d0 = np.asarray(samples["delta_0"]).reshape(-1)
    d1 = np.asarray(samples.get("delta_1", np.zeros_like(d0))).reshape(-1)
    for n in (1, 2, 3):
        e = d0 + d1 * np.log1p(n)
        out[f"effect_{n}_copies"] = [float(e.mean()), *np.quantile(e, [0.025, 0.975]).tolist()]
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/irt.yaml")
    ap.add_argument("--split", choices=["dev", "main"], required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    df = pd.read_parquet(REPO_ROOT / f"data/evals/lambada_{args.split}.parquet",
                         columns=["model", "step", "benchmark", "item_id", "y", "t0", "n"])
    items = np.array(sorted(df["item_id"].unique()))
    rng = np.random.default_rng(cfg["seed"])
    keep = rng.choice(items, size=min(cfg["nuts"]["item_subset_size"], len(items)), replace=False)
    data = from_eval_frame(df[df["item_id"].isin(keep)])
    spec = ModelSpec(exposure=True, dose=cfg["terms"]["dose"], ability=cfg["terms"]["ability"], priors=Priors.from_config(cfg))
    s, nu = cfg["svi"], cfg["nuts"]
    svi = summarise(fit_svi(data, spec, s["steps"], s["learning_rate"], s["posterior_samples"], cfg["seed"]))
    nuts = summarise(fit_nuts(data, spec, nu["num_warmup"], nu["num_samples"], nu["num_chains"], cfg["seed"]))
    width = {k: (nuts[k][2] - nuts[k][1]) / (svi[k][2] - svi[k][1]) for k in svi}
    from irt import fit as _fit

    out = {"items": int(len(keep)), "svi": svi, "nuts": nuts, "nuts_over_svi_width": width,
           "nuts_split_rhat_max": _fit.LAST_NUTS_RHAT}
    path = REPO_ROOT / cfg["output_dir"] / args.split / "nuts_check.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
