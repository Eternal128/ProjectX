"""Date the best-matching Pile document of every `likely` passage (sensitivity check (b)).

    python -m exposure.date_likely --split dev|main

docs/prereg_changes.md, 2026-12-08. For each passage the likely tier marks `likely`, only its
best-matching candidate document is dated, as exposure.date_items dates a copy:

  infini-gram document (best_doc) -> Pythia's document holding the 8-word window that retrieved it
                                  -> the training samples that hold that document
                                  -> training step, verified by reading the sample

Progress is appended per passage to data/exposure/lambada_likely_dates_part.jsonl, so a stopped run
resumes. Writes data/exposure/lambada_likely_first_exposure.parquet (item_id, split, t0,
copies_verified, passes_timing) for every passage dated so far.
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from common.config import REPO_ROOT, load_config, provenance, write_parquet
from exposure.date_items import needle_of, passes_timing
from exposure.step_mapping import first_exposure_step

EXP = REPO_ROOT / "data" / "exposure"
PART = EXP / "lambada_likely_dates_part.jsonl"
OUT = EXP / "lambada_likely_first_exposure.parquet"


def likely_targets(split: str) -> list[dict]:
    """{item_id, split, ig_doc, query} for every `likely` passage of the split, from the likely tier's resume file."""
    from exposure.likely_tier import PART as TIER_PART, tiers

    t = tiers()
    keep = set(t.loc[(t["tier"] == "likely") & (t["split"] == split), "item_id"])
    best = {}
    for line in TIER_PART.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r["item_id"] in keep and r.get("best"):
                best[r["item_id"]] = r["best"]  # last record wins, as in tiers()
    return [{"item_id": i, "split": split, "ig_doc": int(b["doc_ix"]), "query": b["query"]}
            for i, b in sorted(best.items())]


def first_exposures(rows: list[dict], cfg: dict, models: dict) -> pd.DataFrame:
    """One row per dated passage: t0 is the first verified step (None if no sample verified)."""
    out = []
    for item_id, g in pd.DataFrame(rows).groupby("item_id", sort=True):
        v = g[g["verified"]].drop_duplicates(["neox_doc", "sample"])
        t0 = first_exposure_step((v["step"] - 1).to_numpy())
        out.append({"item_id": item_id, "split": g["split"].iloc[0], "copies_verified": int(len(v)), "t0": t0,
                    "passes_timing": passes_timing(t0, models["checkpoints"], models["training"]["total_steps"], cfg)})
    return pd.DataFrame(out, columns=["item_id", "split", "copies_verified", "t0", "passes_timing"])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/exposure.yaml")
    ap.add_argument("--split", choices=["dev", "main"], required=True)
    args = ap.parse_args(argv)
    from transformers import AutoTokenizer

    from exposure.pile_order import (BATCH, TRAINED_SAMPLES, TokenizedPile, TrainingOrder, find_neox_docs,
                                     find_subsequence, read_training_sample)

    cfg = load_config(args.config)
    models = load_config("configs/models.yaml")
    done = {}
    if PART.exists():
        for line in PART.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["item_id"]] = rec["rows"]
    todo = [t for t in likely_targets(args.split) if t["item_id"] not in done]
    print(f"{len(todo)} likely passages of split {args.split} to date ({len(done)} dated before)", flush=True)
    if todo:
        tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-410m", cache_dir=REPO_ROOT / "data" / "hf_cache_tok")
        pile, order = TokenizedPile(), TrainingOrder()
        for k, t in enumerate(todo):
            needle = needle_of(tok, t["query"])
            base = {"item_id": t["item_id"], "split": t["split"], "ig_doc": t["ig_doc"]}
            rows = []
            for doc in find_neox_docs(pile, t["ig_doc"], needle):
                for sample in order.samples_of_doc(doc):
                    pos = order.training_position(sample)
                    trained = pos < TRAINED_SAMPLES
                    ok = trained and bool(find_subsequence(read_training_sample(pos), needle))
                    rows.append({**base, "neox_doc": doc, "sample": sample, "position": pos,
                                 "step": pos // BATCH + 1 if trained else -1, "verified": ok})
            if not rows:
                rows = [{**base, "neox_doc": -1, "sample": -1, "position": -1, "step": -1, "verified": False}]
            with PART.open("a") as fh:
                fh.write(json.dumps({"item_id": t["item_id"], "rows": rows}, default=int) + "\n")
            done[t["item_id"]] = rows
            print(f"{k + 1}/{len(todo)} {t['item_id']}: {sum(r['verified'] for r in rows)} verified training samples",
                  flush=True)

    first = first_exposures([r for rows in done.values() for r in rows], cfg, models)
    write_parquet(first, str(OUT.relative_to(REPO_ROOT)), provenance({"source": "lambada_likely"}, args.config))
    s = first[first["split"] == args.split]
    print(f"split {args.split}: dated {int(s['t0'].notna().sum())} of {len(s)}; {int(s['passes_timing'].sum())} pass the timing filter")


if __name__ == "__main__":
    main()
