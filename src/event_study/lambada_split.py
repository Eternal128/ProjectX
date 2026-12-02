"""Fix the LAMBADA event-study items and their development / main split, before any scores exist.

    python -m event_study.lambada_split

Exposed items are the LAMBADA passages dated to a training step (data/exposure/
lambada_all_first_exposure.parquet, t0 known); the event study's own timing filter decides later
which of them it keeps. Clean items are passages whose last 13 words are not in the Pile; a seeded
pool of them is scored as the matching pool (copies of exposed passages come almost all from
books, so clean comparisons come from LAMBADA too, never from other benchmarks). Passages found in
the Pile but not dated are left out of both groups.

The development split (configs/event_study.yaml: split.dev_fraction, seeded) is where the analysis
code and thresholds are written and fixed; the main split is not analysed until they are
(AGENTS.md, Conventions). Writes:
  data/exposure/lambada_split.parquet   item_id, tier, t0, n, split
  data/raw/items_lambada_dev.jsonl      the items to score for the development split
  data/raw/items_lambada_main.jsonl     the items to score for the main split
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from common.config import REPO_ROOT, load_config, provenance, write_parquet
from evals.benchmarks import load_items


def build(items: list[dict], first: pd.DataFrame, dev_fraction: float, clean_pool: int, seed: int) -> pd.DataFrame:
    """One row per study item: tier (confirmed or clean), t0, n (verified copies), split (dev or main)."""
    found = {f"lambada-{i}" for i in first["item_id"].astype(str)}
    dated = first.dropna(subset=["t0"]).copy()
    dated["item_id"] = "lambada-" + dated["item_id"].astype(str)
    exposed = pd.DataFrame({"item_id": dated["item_id"], "tier": "confirmed",
                            "t0": dated["t0"].astype(int), "n": dated["copies_verified"].astype(int)})
    clean_ids = sorted((it["item_id"] for it in items if it["item_id"] not in found), key=lambda s: int(s.split("-")[1]))
    rng = np.random.default_rng(seed)
    pool = sorted(rng.choice(clean_ids, size=min(clean_pool, len(clean_ids)), replace=False).tolist(),
                  key=lambda s: int(s.split("-")[1]))
    clean = pd.DataFrame({"item_id": pool, "tier": "clean", "t0": pd.NA, "n": 0})
    out = []
    for g in (exposed.sort_values("item_id", key=lambda s: s.str.split("-").str[1].astype(int)), clean):
        g = g.reset_index(drop=True)
        dev = np.zeros(len(g), dtype=bool)
        dev[rng.permutation(len(g))[: int(round(dev_fraction * len(g)))]] = True
        out.append(g.assign(split=np.where(dev, "dev", "main")))
    df = pd.concat(out, ignore_index=True)
    df["benchmark"] = "lambada"
    df["t0"] = df["t0"].astype("Int64")
    return df[["benchmark", "item_id", "tier", "t0", "n", "split"]]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/event_study.yaml")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    sp = cfg["split"]
    items = load_items(REPO_ROOT / "data" / "raw" / "items_lambada.jsonl")
    first = pd.read_parquet(REPO_ROOT / "data" / "exposure" / "lambada_all_first_exposure.parquet")
    df = build(items, first, sp["dev_fraction"], sp["clean_pool"], sp["seed"])
    write_parquet(df, "data/exposure/lambada_split.parquet", provenance(cfg, args.config))
    by_id = {it["item_id"]: it for it in items}
    for split in ("dev", "main"):
        path = REPO_ROOT / "data" / "raw" / f"items_lambada_{split}.jsonl"
        with path.open("w") as f:
            for i in df.loc[df["split"] == split, "item_id"]:
                f.write(json.dumps(by_id[i]) + "\n")
    print(df.groupby(["split", "tier"]).size().unstack().to_string())


if __name__ == "__main__":
    main()
