"""Join the LAMBADA study scores with their exposure dates: data/evals/lambada_<split>.parquet.

    python -m event_study.assemble --split dev

Reads data/evals/pilot/<model>/lambada_<split>/step*.parquet (evals.score_cpu --tag lambada_<split>)
and data/exposure/lambada_split.parquet, and fills the eval schema's exposure columns:
tier, t0 (first-exposure step) and n, the running copy count at each checkpoint (verified copies
read at or before that step, from data/exposure/lambada_all_dates.parquet).
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from common.config import REPO_ROOT, provenance, write_parquet
from evals.schema import EVAL_COLUMNS


def running_copies(dates: pd.DataFrame, items: pd.Series, steps: list[int]) -> pd.DataFrame:
    """n per (item_id, step): verified copies whose training step is at or before the checkpoint."""
    v = dates[dates["verified"] & (dates["step"] > 0)].copy()
    v["item_id"] = "lambada-" + v["item_id"].astype(str)
    by_item = v.groupby("item_id")["step"].apply(lambda s: np.sort(s.to_numpy()))
    rows = []
    for i in items:
        b = by_item.get(i, np.array([], dtype=int))
        rows += [(i, s, int(np.searchsorted(b, s, side="right"))) for s in steps]
    return pd.DataFrame(rows, columns=["item_id", "step", "n"])


def dedup_tiers(meta: pd.DataFrame, first: pd.DataFrame) -> pd.DataFrame:
    """Study tiers for a deduplicated model: clean stays clean; a confirmed passage takes its deduplicated first
    read (first: exposure.date_dedup output, item_id as a bare number); one with no verified deduplicated date is
    set aside as "ambiguous" (a schema tier), on neither side of the event study."""
    f = first[first["t0"].notna()].copy()
    f["item_id"] = "lambada-" + f["item_id"].astype(str)
    out = meta.drop(columns=["t0"]).merge(f[["item_id", "t0"]], on="item_id", how="left")
    out["t0"] = out["t0"].round().astype("Int64")
    conf = out["tier"] == "confirmed"
    out.loc[conf & out["t0"].isna(), "tier"] = "ambiguous"
    out.loc[~conf, "t0"] = pd.NA
    return out


def model_suffix(model: str) -> str:
    """File-name suffix of a model's study files: none for the registered 410M, "_<model>" for any other
    (docs/prereg_changes.md, 2026-12-10)."""
    return "" if model == "pythia-410m" else f"_{model}"


def assemble(split: str, model: str = "pythia-410m", outcome: str = "answer") -> pd.DataFrame:
    """``outcome`` "answer" keeps logp, the answer word's log-probability; "span" and "seq" put the mean
    per-token log-probability of the copied 13-word window or of the whole passage in its place
    (evals.score_cpu --span --tag lambada_<split>_span; the exploratory positive control)."""
    tag = f"lambada_{split}" if outcome == "answer" else f"lambada_{split}_span"
    files = sorted((REPO_ROOT / "data" / "evals" / "pilot" / model / tag).glob("step*.parquet"))
    if not files:
        raise SystemExit(f"no scores for split {split}: run evals.score_cpu --tag {tag}")
    df = pd.concat([pd.read_parquet(f) for f in files]).drop(columns=["tier", "t0", "n"])
    if outcome != "answer":
        df["logp"] = df[f"{outcome}_logp"]
    meta = pd.read_parquet(REPO_ROOT / "data" / "exposure" / "lambada_split.parquet")
    meta = meta[meta["split"] == split]
    dates_file = "lambada_all_dates.parquet"
    if "deduped" in model:  # docs/prereg_changes.md, 2026-12-15: first reads and copies from the deduplicated run
        first = pd.read_parquet(REPO_ROOT / "data" / "exposure" / "lambada_dedup_first_exposure.parquet")
        meta = dedup_tiers(meta, first)
        dates_file = "lambada_dedup_dates.parquet"
    df = df.merge(meta[["item_id", "tier", "t0"]], on="item_id", how="inner")
    dates = pd.read_parquet(REPO_ROOT / "data" / "exposure" / dates_file, columns=["item_id", "step", "verified"])
    n = running_copies(dates, meta["item_id"], sorted(df["step"].unique().tolist()))
    df = df.merge(n, on=["item_id", "step"], how="left")
    return df[EVAL_COLUMNS].sort_values(["item_id", "step"]).reset_index(drop=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=["dev", "main"], required=True)
    ap.add_argument("--model", default="pythia-410m")
    ap.add_argument("--outcome", choices=["answer", "span", "seq"], default="answer")
    args = ap.parse_args(argv)
    df = assemble(args.split, args.model, args.outcome)
    out = (f"data/evals/lambada_{args.split}" + ("" if args.outcome == "answer" else f"_{args.outcome}")
           + model_suffix(args.model) + ".parquet")
    write_parquet(df, out, provenance({"split": args.split, "model": args.model}))
    steps = df.groupby("item_id")["step"].nunique()
    print(f"wrote {out}: {df['item_id'].nunique()} items, {df['step'].nunique()} checkpoints "
          f"(items with every checkpoint: {(steps == steps.max()).sum()})")


if __name__ == "__main__":
    main()
