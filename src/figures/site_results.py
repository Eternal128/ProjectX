"""Export the final results for the website: data/results -> site/data/final.json.

    PYTHONPATH=src python -m figures.site_results

Writes the event-study curve (answer word, main split), the copied-text positive control, the accuracy
counterfactual, and the headline numbers the page quotes, all read from data/results and paper/numbers.json
(itself rebuilt by figures.paper_numbers). The page draws its charts from this file; nothing is typed by hand.
"""
from __future__ import annotations

import json

import pandas as pd

from common.config import REPO_ROOT, load_config


def _event(split: str) -> list | None:
    p = REPO_ROOT / load_config("configs/event_study.yaml")["output_dir"] / split / "effects.parquet"
    if not p.exists():
        return None
    e = pd.read_parquet(p)
    e = e[e["stratum"] == "all"].sort_values("k")
    return [[int(r.k), round(float(r.effect), 4), round(float(r.ci_low), 4), round(float(r.ci_high), 4), int(r.n_items)]
            for r in e.itertuples()]


def _cf(split: str) -> list | None:
    p = REPO_ROOT / load_config("configs/irt.yaml")["output_dir"] / split / "accuracy_curves.parquet"
    if not p.exists():
        return None
    c = pd.read_parquet(p).sort_values("step")
    return [[int(r.step), round(float(r.acc_observed), 4), round(float(r.acc_e0), 4)] for r in c.itertuples()]


def _lambada_coverage() -> dict | None:
    """Share of all 5,153 LAMBADA passages whose final 13-word window is in the Pile, with a 95% Wilson interval
    (the paper's Table 1; the pilot chart used a 500-passage sample)."""
    p = REPO_ROOT / "data" / "exposure" / "lambada_coverage_all.parquet"
    if not p.exists():
        return None
    d = pd.read_parquet(p)
    d = d[d["check"] == "window_last"]
    n, k = len(d), int((d["count"] > 0).sum())
    z, ph = 1.959964, k / n
    c = (ph + z * z / (2 * n)) / (1 + z * z / n)
    h = z * ((ph * (1 - ph) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return {"benchmark": "lambada", "check": "13-word window found", "found": k, "items": n,
            "share": round(ph, 4), "ci_low": round(c - h, 4), "ci_high": round(c + h, 4)}


def main() -> None:
    nums = json.loads((REPO_ROOT / "paper" / "numbers.json").read_text())
    keys = ["A_DID", "A_DID_CI", "A_N_EV", "A_PRE", "A_PRE_CI", "A_PLAC", "A_PLAC_CI", "A_TOST_UP", "A_M", "A_M_CI",
            "A_DEV_DID", "A_DEV_DID_CI", "A_DEV_N", "A_SPAN_DID", "A_SPAN_CI", "A_E1", "A_E1_CI", "A_GAP", "A_ATT"]
    out = {"event": _event("main"), "span": _event("main_span"), "cf": _cf("main"), "lambada_coverage": _lambada_coverage(),
           "numbers": {k: nums[k] for k in keys if k in nums}}
    dest = REPO_ROOT / "site" / "data" / "final.json"
    dest.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    print("wrote", dest, f"({dest.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
