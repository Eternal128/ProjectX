"""Re-count the exact-search windows that contain curly quotes (docs/prereg_changes.md, 2026-12-04).

    PYTHONPATH=src python -m exposure.quote_recheck

LAMBADA writes quotes and apostrophes as curly characters; its Books3 copies in the Pile mostly write them
straight, so a 13-word window containing one was almost never found (0.1% against 43% for windows with no quote
mark). This re-counts, with ‘ ’ -> ', “ ” -> " and … -> "...", every window that contains one of those
characters: the last-13 window of all 5,153 passages (exposure.probe_coverage --lambada-all) and the audit's
first-13 and middle-13 windows of the 1,600 clean-pool passages (exposure.audit_clean). The query text is built
exactly as in those two scripts; only the punctuation changes. A window is found if either form is in the Pile.

Writes data/exposure/quote_recheck.parquet: item_id ("lambada-<i>"), window, count (as searched),
count_norm (normalised form; equal to count when nothing changed), found (either > 0).
"""
from __future__ import annotations

import json

import pandas as pd

from common.config import REPO_ROOT, load_config, provenance, write_parquet
from exposure.audit_clean import windows as audit_windows
from exposure.probe_coverage import LAMBADA_URL, download, windows as cov_windows
from exposure.retrieval import InfiniGramClient
from exposure.search_items import clean_text

MAP = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})


def normalise(q: str) -> str:
    return q.translate(MAP).replace("…", "...")


def found_by_corrected_windows() -> set[str]:
    """Passages any corrected 13-word window finds: the audit's first-13 / middle-13 hits as searched plus every
    window quote_recheck finds (the set event_study.run --audit-quotes drops from the controls)."""
    aud = pd.read_parquet(REPO_ROOT / "data" / "exposure" / "clean_audit.parquet")
    q = pd.read_parquet(REPO_ROOT / "data" / "exposure" / "quote_recheck.parquet")
    hit = set(aud.loc[aud["window"].isin(["first13", "middle13"]) & (aud["count"] > 0), "item_id"])
    return hit | set(q.loc[q["found"], "item_id"])


def newly_found() -> list[tuple[str, int, str]]:
    """(item number, copies, normalised last-13 query) for every passage whose last-13 window is absent as
    searched and present once normalised, sorted by number. Built exactly as main() builds the window."""
    q = pd.read_parquet(REPO_ROOT / "data" / "exposure" / "quote_recheck.parquet")
    q = q[(q["window"] == "last13") & (q["count"] == 0) & (q["count_norm"] > 0)]
    lam = [json.loads(x) for x in download(LAMBADA_URL, "lambada_test_en.jsonl").read_text().splitlines() if x.strip()]
    out = []
    for item, c in zip(q["item_id"], q["count_norm"]):
        i = int(item.split("-")[1])
        out.append((str(i), int(c), normalise(clean_text(cov_windows(clean_text(lam[i]["text"]))["last"]))))
    return sorted(out, key=lambda t: int(t[0]))


def main() -> None:
    cfg = load_config("configs/exposure.yaml")
    client = InfiniGramClient.from_config(cfg)
    lam = [json.loads(x) for x in download(LAMBADA_URL, "lambada_test_en.jsonl").read_text().splitlines() if x.strip()]
    cov = pd.read_parquet(REPO_ROOT / "data" / "exposure" / "lambada_coverage_all.parquet")
    cov = cov[cov["check"] == "window_last"].set_index("item_id")["count"]
    aud = pd.read_parquet(REPO_ROOT / "data" / "exposure" / "clean_audit.parquet")
    aud = aud.set_index(["item_id", "window"])["count"]
    pool = pd.read_parquet(REPO_ROOT / "data" / "exposure" / "lambada_split.parquet")
    pool = set(pool.loc[pool["tier"] == "clean", "item_id"])

    jobs = []
    for i, r in enumerate(lam):
        w = cov_windows(clean_text(r["text"]))
        if w:
            jobs.append((f"lambada-{i}", "last13", clean_text(w["last"]), int(cov[str(i)])))
        if f"lambada-{i}" in pool:
            for name, q in audit_windows(clean_text(r["text"])).items():
                if name != "last8":
                    jobs.append((f"lambada-{i}", name, q, int(aud[(f"lambada-{i}", name)])))
    rows = []
    for k, (item, window, q, n) in enumerate(jobs):
        qn = normalise(q)
        nn = client.count(qn) if qn != q else n
        rows.append({"item_id": item, "window": window, "changed": qn != q, "count": n, "count_norm": nn,
                     "found": (n > 0) or (nn > 0)})
        if k % 500 == 0:
            print(f"{k} of {len(jobs)} windows", flush=True)
    df = pd.DataFrame(rows)
    write_parquet(df, "data/exposure/quote_recheck.parquet",
                  provenance({"map": "curly quotes -> straight, ellipsis -> ...", "lambada": LAMBADA_URL},
                             "configs/exposure.yaml"))
    for w, g in df.groupby("window"):
        ch = g[g["changed"]]
        print(f"{w}: {len(g)} windows, {int(ch['changed'].sum())} changed; found as searched {int((g['count'] > 0).sum())}, "
              f"after correction {int(g['found'].sum())} (of the changed: {int((ch['count'] > 0).sum())} -> "
              f"{int(ch['found'].sum())})")


if __name__ == "__main__":
    main()
