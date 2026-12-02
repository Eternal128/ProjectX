"""How clean are the "clean" LAMBADA passages? A missed-exposure audit of the matching pool.

    python -m exposure.audit_clean

A passage is "clean" when its last 13 words, ending in the answer word, are not in the Pile. A copy
that differs anywhere in those 13 words (a changed name, a dropped quote mark) is missed, and so is a
copy of only part of the passage. Missed copies make some clean passages exposed and bias every effect
toward zero. This audit searches each passage of the clean pool (data/exposure/lambada_split.parquet)
for three more windows, with the same text cleaning as the original search:

  first13   the passage's first 13 words
  middle13  13 words from the middle of the passage
  last8     the last 8 words, ending in the answer word (shorter, so some hits are chance phrases)

and writes data/exposure/clean_audit.parquet (one row per passage and window, with the count).
A 13-word window of novel prose is long enough that a hit almost always means the passage itself is
in the Pile; the 8-word window is reported separately because it is not. Pre-registered use
(docs/prereg_changes.md, 2026-12-01): the share flagged, with 95% Wilson intervals, and an event-study
rerun without the clean passages flagged by a 13-word window, as a robustness check.
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from common.config import REPO_ROOT, load_config, provenance, write_parquet
from exposure.probe_coverage import LAMBADA_URL, download
from exposure.retrieval import InfiniGramClient
from exposure.search_items import clean_text


def windows(text: str) -> dict[str, str]:
    w = text.split()
    if len(w) < 26:
        return {}
    mid = len(w) // 2
    return {"first13": " ".join(w[:13]), "middle13": " ".join(w[mid - 6: mid + 7]), "last8": " ".join(w[-8:])}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/exposure.yaml")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    client = InfiniGramClient.from_config(cfg)
    lam = [json.loads(x) for x in download(LAMBADA_URL, "lambada_test_en.jsonl").read_text().splitlines() if x.strip()]
    split = pd.read_parquet(REPO_ROOT / "data" / "exposure" / "lambada_split.parquet")
    pool = split[split["tier"] == "clean"]
    rows = []
    for k, (item_id, sp) in enumerate(pool[["item_id", "split"]].itertuples(index=False)):
        w = windows(clean_text(lam[int(item_id.split("-")[1])]["text"]))
        for name, q in w.items():
            rows.append({"item_id": item_id, "split": sp, "window": name, "query": q, "count": client.count(q)})
        if k % 100 == 0:
            print(f"{k} of {len(pool)} passages", flush=True)
    df = pd.DataFrame(rows)
    write_parquet(df, "data/exposure/clean_audit.parquet", provenance({"lambada": LAMBADA_URL}, args.config))
    wide = df.pivot_table(index="item_id", columns="window", values="count")
    for name in ("first13", "middle13", "last8"):
        print(f"{name}: {(wide[name] > 0).sum()} of {len(wide)} clean passages found")
    print(f"either 13-word window: {((wide['first13'] > 0) | (wide['middle13'] > 0)).sum()} of {len(wide)}")


if __name__ == "__main__":
    main()
