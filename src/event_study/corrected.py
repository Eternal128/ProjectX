"""Corrected event-study groups after the punctuation miss (docs/prereg_changes.md, 2026-12-04 and 2026-12-06).

    python -m event_study.corrected --draw                 # split for the never-scored newly found passages
    python -m event_study.corrected --assemble --split dev # then main; needs the dating and the scores below

284 LAMBADA passages are found in the Pile only once curly quotes are straightened (exposure.quote_recheck).
122 were in the clean pool, keep their split and are already scored; 162 were never scored. --draw gives
those 162 a development / main split by the registered rule (split.dev_fraction, a fresh
numpy.random.default_rng(split.seed), passages sorted by number), writes data/exposure/lambada_quotes_split.parquet
and data/raw/items_lambada_quotes.jsonl, and they are then scored with
`evals.score_cpu --items data/raw/items_lambada_quotes.jsonl --tag lambada_quotes`.

--assemble writes data/evals/lambada_<split>_corrected.parquet, the registered study file with:
  - every newly found passage that `exposure.date_items --source lambada_quotes` dated relabelled (pool passages)
    or added (the 162) as "confirmed" with its first-read step t0;
  - newly found passages that are not dated left out, as undated found passages are in the registered design.
`event_study.run --split <split> --corrected` reads it and drops from the clean controls every passage any
corrected window finds, as --audit-quotes does.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from common.config import REPO_ROOT, load_config, provenance, write_parquet
from evals.benchmarks import load_items
from evals.schema import EVAL_COLUMNS

EXP = REPO_ROOT / "data" / "exposure"


def draw_split(ids: list[str], dev_fraction: float, seed: int) -> pd.DataFrame:
    """The registered rule of event_study.lambada_split, for one group: a seeded dev_fraction of it is "dev"."""
    ids = sorted(ids, key=lambda s: int(s.split("-")[1]))
    rng = np.random.default_rng(seed)
    dev = np.zeros(len(ids), dtype=bool)
    dev[rng.permutation(len(ids))[: int(round(dev_fraction * len(ids)))]] = True
    return pd.DataFrame({"item_id": ids, "split": np.where(dev, "dev", "main")})


def new_ids() -> list[str]:
    from exposure.quote_recheck import newly_found

    return [f"lambada-{i}" for i, _, _ in newly_found()]


def draw(cfg: dict) -> pd.DataFrame:
    split = pd.read_parquet(EXP / "lambada_split.parquet")
    outside = [i for i in new_ids() if i not in set(split["item_id"])]
    sp = cfg["split"]
    df = draw_split(outside, sp["dev_fraction"], sp["seed"])
    write_parquet(df, "data/exposure/lambada_quotes_split.parquet", provenance(cfg, "configs/event_study.yaml"))
    by_id = {it["item_id"]: it for it in load_items(REPO_ROOT / "data" / "raw" / "items_lambada.jsonl")}
    with (REPO_ROOT / "data" / "raw" / "items_lambada_quotes.jsonl").open("w") as f:
        for i in df["item_id"]:
            f.write(json.dumps(by_id[i]) + "\n")
    print(df["split"].value_counts().to_string())
    return df


def corrected_frame(study: pd.DataFrame, extra: pd.DataFrame, first: pd.DataFrame) -> pd.DataFrame:
    """study: the registered study file of one split; extra: scores of that split's never-scored newly found
    passages; first: lambada_quotes first exposures (item_id as a number, t0). Returns the corrected file."""
    dated = first.dropna(subset=["t0"])
    t0 = dict(zip("lambada-" + dated["item_id"].astype(str), dated["t0"].astype(int)))
    new = set("lambada-" + first["item_id"].astype(str))
    df = pd.concat([study, extra], ignore_index=True)
    df = df[~df["item_id"].isin(new - set(t0))].copy()  # newly found, not dated: in neither group
    hit = df["item_id"].isin(set(t0))
    df.loc[hit, "tier"] = "confirmed"
    df["t0"] = df["t0"].astype("Int64")
    df.loc[hit, "t0"] = df.loc[hit, "item_id"].map(t0).astype("Int64")
    return df[EVAL_COLUMNS].sort_values(["item_id", "step"]).reset_index(drop=True)


def likely_treated(items: pd.DataFrame, likely: set[str], first: pd.DataFrame) -> pd.DataFrame:
    """Sensitivity check (b) (docs/prereg_changes.md, 2026-12-08). items: one row per passage (item_id, tier, t0);
    likely: the split's `likely` passages; first: exposure.date_likely first exposures (item_id, t0). A dated likely
    passage becomes `confirmed` at its t0 (the timing filter is applied later, as for every exposed passage); an
    undated one is removed, so it is in neither group."""
    dated = first.dropna(subset=["t0"])
    t0 = {i: int(t) for i, t in zip(dated["item_id"], dated["t0"]) if i in likely}
    out = items[~items["item_id"].isin(likely - set(t0))].copy()
    hit = out["item_id"].isin(set(t0))
    out.loc[hit, "tier"] = "confirmed"
    out["t0"] = out["t0"].astype("Int64")
    out.loc[hit, "t0"] = out.loc[hit, "item_id"].map(t0).astype("Int64")
    return out


def assemble(split: str, model: str = "pythia-410m") -> pd.DataFrame:
    from event_study.assemble import model_suffix

    study = pd.read_parquet(REPO_ROOT / "data" / "evals" / f"lambada_{split}{model_suffix(model)}.parquet")
    first = pd.read_parquet(EXP / "lambada_quotes_first_exposure.parquet")
    which = pd.read_parquet(EXP / "lambada_quotes_split.parquet")
    files = sorted((REPO_ROOT / "data" / "evals" / "pilot" / model / "lambada_quotes").glob("step*.parquet"))
    if not files:
        raise SystemExit("no scores for the newly found passages: run evals.score_cpu --tag lambada_quotes")
    extra = pd.concat([pd.read_parquet(f) for f in files])
    extra = extra[extra["item_id"].isin(which.loc[which["split"] == split, "item_id"])]
    extra = extra.assign(tier="clean", t0=pd.NA, n=0)  # placeholders; dated ones are relabelled below
    return corrected_frame(study, extra[EVAL_COLUMNS], first)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draw", action="store_true")
    ap.add_argument("--assemble", action="store_true")
    ap.add_argument("--split", choices=["dev", "main"])
    ap.add_argument("--model", default="pythia-410m", help="model whose scores to join (2026-12-10: pythia-1.4b)")
    args = ap.parse_args(argv)
    cfg = load_config("configs/event_study.yaml")
    if args.draw:
        draw(cfg)
    if args.assemble:
        from event_study.assemble import model_suffix

        df = assemble(args.split, args.model)
        out = f"data/evals/lambada_{args.split}{model_suffix(args.model)}_corrected.parquet"
        write_parquet(df, out, provenance({"split": args.split, "correction": "2026-12-06"}))
        items = df.drop_duplicates("item_id")
        print(f"wrote {out}: {len(items)} passages, {items['tier'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
