"""The semantic "likely" tier for the clean LAMBADA pool (AGENTS.md, Phase 1 steps 2-3; Phase 4 step 1).

    PYTHONPATH=src python -m exposure.likely_tier --split dev        # development split first
    PYTHONPATH=src python -m exposure.likely_tier --split main       # then the main split
    PYTHONPATH=src python -m exposure.likely_tier --summarise        # tiers for both, once both are done

2026-12-07 (docs/prereg_changes.md): built for the clean-pool passages no corrected 13-word window finds, with
the passage text's curly quotes and ellipses normalised (exposure.quote_recheck.normalise) before windowing.

A clean study passage has no exact copy of its last 13 words (ending in the answer word) in the Pile, but a
reworded or partial copy would be missed. Following AGENTS.md and configs/exposure.yaml, each clean-pool passage
(data/exposure/lambada_split.parquet, tier "clean") is cut into short word windows (retrieval.short_ngram_tokens
words, every retrieval.stride_tokens words). Each window is counted in the Pile with infini-gram. A window found
1 to retrieval.max_docs_per_query times is specific enough to point at a source, so every one of its occurrences
is fetched with the surrounding text (about 200 index tokens). A window found more often is a common phrase
that names no source, and is recorded but not fetched. Each fetched passage and the LAMBADA passage are embedded
with embedding.model, and the passage's score is the highest cosine similarity over its candidates. The tier rule
is tiering.assign_tier with the thresholds in configs/exposure.yaml, fixed before this was run:

  likely     max similarity >= tiers.likely_min_similarity (0.85), no exact match
  clean      max similarity <  tiers.clean_max_similarity (0.50), or no candidate at all
  ambiguous  in between

Progress is appended per passage to data/exposure/lambada_likely_part.jsonl, so a stopped run resumes;
--summarise writes data/exposure/lambada_likely.parquet. Missed exposure still biases effects toward zero.
"""
from __future__ import annotations

import argparse
import ast
import json

import numpy as np
import pandas as pd

from common.config import REPO_ROOT, load_config, provenance, write_parquet
from exposure.ngrams import ngrams
from exposure.retrieval import InfiniGramClient
from exposure.search_items import clean_text
from exposure.tiering import TierThresholds, assign_tier

PART = REPO_ROOT / "data" / "exposure" / "lambada_likely_part.jsonl"
OUT = "data/exposure/lambada_likely.parquet"
DISP_LEN = 200  # index tokens of context fetched around each occurrence (about twice a LAMBADA passage)


def passages() -> pd.DataFrame:
    """Clean-pool passages no corrected 13-word window finds, text with punctuation normalised
    (docs/prereg_changes.md, 2026-12-07)."""
    from exposure.quote_recheck import found_by_corrected_windows, normalise

    items = {}
    for line in (REPO_ROOT / "data" / "raw" / "items_lambada.jsonl").read_text().splitlines():
        r = json.loads(line)
        items[r["item_id"]] = normalise(clean_text(r["prompt"] + r["choices"][r["answer"]]))
    split = pd.read_parquet(REPO_ROOT / "data" / "exposure" / "lambada_split.parquet")
    pool = split[(split["tier"] == "clean") & ~split["item_id"].isin(found_by_corrected_windows())]
    pool = pool[["item_id", "split"]].sort_values("item_id").reset_index(drop=True)
    pool["text"] = pool["item_id"].map(items)
    return pool


def span_text(doc: dict) -> str:
    spans = doc.get("spans")
    if isinstance(spans, str):
        spans = ast.literal_eval(spans)
    parts = []
    for s in spans or []:
        parts.append(s[0] if isinstance(s, (list, tuple)) else str(s))
    return " ".join("".join(parts).split())


def candidates(client: InfiniGramClient, text: str, cfg: dict) -> dict:
    r = cfg["retrieval"]
    cap = int(r["max_docs_per_query"])
    rec = {"queries": 0, "found": 0, "common": 0, "cands": []}
    seen = set()
    for q in ngrams(text, int(r["short_ngram_tokens"]), int(r["stride_tokens"])):
        rec["queries"] += 1
        c = client.count(q)
        if c == 0:
            continue
        rec["found"] += 1
        if c > cap:
            rec["common"] += 1
            continue
        hit = client.find(q)
        ranks = [(s, k) for s, (lo, hi) in enumerate(hit.get("segment_by_shard", [])) for k in range(lo, hi)][:cap]
        for s, rank in ranks:
            d = client.request("get_doc_by_rank", query=q, s=s, rank=rank, max_disp_len=DISP_LEN)
            t = span_text(d)
            key = (int(d.get("doc_ix", -1)), t[:80])
            if t and key not in seen:
                seen.add(key)
                rec["cands"].append({"doc_ix": key[0], "query": q, "text": t})
    return rec


def score(text: str, cands: list[dict], model: str, batch: int) -> tuple[float | None, int]:
    from exposure.embedding import embed

    if not cands:
        return None, -1
    v = embed([text] + [c["text"] for c in cands], model, batch)
    sims = v[1:] @ v[0]
    k = int(np.argmax(sims))
    return float(sims[k]), k


def run(split: str, limit: int | None, cfg: dict) -> None:
    client = InfiniGramClient.from_config(cfg)
    done = set()
    if PART.exists():
        done = {json.loads(x)["item_id"] for x in PART.read_text().splitlines() if x.strip()}
    pool = passages()
    pool = pool[pool["split"] == split] if split != "all" else pool
    todo = pool[~pool["item_id"].isin(done)]
    if limit:
        todo = todo.head(limit)
    emb = cfg["embedding"]
    for k, p in enumerate(todo.itertuples(index=False)):
        rec = candidates(client, p.text, cfg)
        sim, best = score(p.text, rec["cands"], emb["model"], int(emb["batch_size"]))
        out = {"item_id": p.item_id, "split": p.split, "queries": rec["queries"], "found": rec["found"],
               "common": rec["common"], "candidates": len(rec["cands"]), "max_similarity": sim,
               "best": rec["cands"][best] if best >= 0 else None}
        with PART.open("a") as fh:
            fh.write(json.dumps(out) + "\n")
        print(f"{k + 1}/{len(todo)} {p.item_id}: {rec['found']}/{rec['queries']} windows found, {rec['common']} common, "
              f"{len(rec['cands'])} candidates, max sim {sim if sim is None else round(sim, 3)}", flush=True)


def tiers(cfg: dict | None = None) -> pd.DataFrame:
    """item_id, split, max_similarity, tier for every passage searched so far (from the resume file)."""
    th = TierThresholds.from_config(cfg or load_config("configs/exposure.yaml"))
    rows = [json.loads(x) for x in PART.read_text().splitlines() if x.strip()]
    df = pd.DataFrame(rows).drop_duplicates("item_id", keep="last")
    df["tier"] = [assign_tier(False, s, th) for s in df["max_similarity"]]
    return df


def summarise(cfg: dict) -> pd.DataFrame:
    th = TierThresholds.from_config(cfg)
    df = tiers(cfg)
    df["best_text"] = [b["text"] if b else "" for b in df["best"]]
    df["best_doc"] = [b["doc_ix"] if b else -1 for b in df["best"]]
    df = df.drop(columns=["best"])
    write_parquet(df, OUT, provenance({"thresholds": th.__dict__, "retrieval": cfg["retrieval"],
                                       "embedding": cfg["embedding"]}, "configs/exposure.yaml"))
    print(df.groupby("split")["tier"].value_counts().unstack(fill_value=0))
    return df


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["dev", "main", "all"], default="dev")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--summarise", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config("configs/exposure.yaml")
    summarise(cfg) if args.summarise else run(args.split, args.limit, cfg)


if __name__ == "__main__":
    main()
