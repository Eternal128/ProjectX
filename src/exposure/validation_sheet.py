"""Build the hand-validation sheets for the exposure tiers (AGENTS.md, Phase 1 step 6).

    PYTHONPATH=src python -m exposure.validation_sheet            # write the two sheets
    PYTHONPATH=src python -m exposure.validation_sheet --score    # precision and agreement once both people have labelled

Two people label a seeded random sample of 100 study passages per tier, independently:

- confirmed: each passage beside the training text Pythia read at its first verified copy (decoded from the exact
  2,049 training tokens at that position). Label: is this the same passage, including its answer word?
- clean: each passage with the counts our exact search found for its 13-word windows. The labeller searches the
  Pile (infini-gram, index v4_piletrain_llama) for two shorter phrases of their own choosing. Label: does the
  passage, with its answer, appear in the Pile?

Precision per tier is the share labelled correct (yes for confirmed, no for clean), with a 95% Wilson interval;
agreement is Cohen's kappa. Sheets are written to docs/validation/ (small, committed); the labels are filled into
the label_A and label_B columns by hand.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from common.config import REPO_ROOT, load_config

OUT = REPO_ROOT / "docs" / "validation"
_CFG = load_config("configs/exposure.yaml")["hand_validation"]
SEED = int(_CFG["seed"])  # 20261202, as logged in docs/prereg_changes.md
PER_TIER = int(_CFG["items_per_tier"])
CONTEXT = 70  # tokens of training text shown on each side of the match


def _items() -> dict:
    items = {}
    for line in (REPO_ROOT / "data" / "raw" / "items_lambada.jsonl").read_text().splitlines():
        r = json.loads(line)
        items[r["item_id"]] = r["prompt"] + r["choices"][r["answer"]]
    return items


def _sample(split: pd.DataFrame, tier: str) -> pd.DataFrame:
    pool = split[split["tier"] == tier].sort_values("item_id")
    return pool.sample(n=min(PER_TIER, len(pool)), random_state=SEED).reset_index(drop=True)


def build() -> None:
    from transformers import AutoTokenizer

    from exposure.date_items import needle_of
    from exposure.pile_order import read_training_sample

    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-410m", cache_dir=REPO_ROOT / "data" / "hf_cache_tok")
    split = pd.read_parquet(REPO_ROOT / "data" / "exposure" / "lambada_split.parquet")
    dates = pd.read_parquet(REPO_ROOT / "data" / "exposure" / "lambada_all_dates.parquet")
    dates = dates[dates["verified"]]
    items = _items()
    OUT.mkdir(parents=True, exist_ok=True)

    rows = []
    for i, r in _sample(split, "confirmed").iterrows():
        text = items[r["item_id"]]
        first = dates[dates["item_id"] == r["item_id"].removeprefix("lambada-")].sort_values("position").iloc[0]
        sample = read_training_sample(int(first["position"]))
        needle = needle_of(tok, " ".join(text.split()[-13:]))
        hit = _find(sample, needle)
        lo, hi = max(hit - CONTEXT, 0), min(hit + len(needle) + CONTEXT, len(sample))
        ctx = tok.decode(sample[lo:hi].tolist()) if hit >= 0 else "(match not found in the decoded sample)"
        rows.append({"id": f"C{i + 1:03d}", "item_id": r["item_id"], "step": int(first["step"]),
                     "pile_set": first["pile_set"], "passage_end": " ".join(text.split()[-60:]),
                     "training_text": " ".join(ctx.split()), "label_A": "", "label_B": "", "note": ""})
    pd.DataFrame(rows).to_csv(OUT / "confirmed_sheet.csv", index=False)

    audit = pd.read_parquet(REPO_ROOT / "data" / "exposure" / "clean_audit.parquet")
    rows = []
    for i, r in _sample(split, "clean").iterrows():
        a = audit[audit["item_id"] == r["item_id"]]
        found = "; ".join(f"{w}: {int(c)}" for w, c in zip(a["window"], a["count"])) or "last: 0"
        rows.append({"id": f"K{i + 1:03d}", "item_id": r["item_id"], "passage": " ".join(items[r["item_id"]].split()),
                     "exact_search_counts": found, "phrases_searched": "", "label_A": "", "label_B": "", "note": ""})
    pd.DataFrame(rows).to_csv(OUT / "clean_sheet.csv", index=False)
    print(f"wrote {OUT / 'confirmed_sheet.csv'} and {OUT / 'clean_sheet.csv'} ({PER_TIER} rows each, seed {SEED})")


def _find(hay: np.ndarray, needle: np.ndarray) -> int:
    n = len(needle)
    for k in range(len(hay) - n + 1):
        if hay[k] == needle[0] and np.array_equal(hay[k:k + n], needle):
            return k
    return -1


def _wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return c - h, c + h


def _kappa(a: pd.Series, b: pd.Series) -> float:
    cats = sorted(set(a) | set(b))
    po = float((a == b).mean())
    pe = sum(float((a == c).mean()) * float((b == c).mean()) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def score() -> dict:
    """Precision per tier (both labellers agree the tier is right) and Cohen's kappa; needs both columns filled."""
    out = {}
    for tier, file, correct in (("confirmed", "confirmed_sheet.csv", "yes"), ("clean", "clean_sheet.csv", "no")):
        d = pd.read_csv(OUT / file, dtype=str).fillna("")
        d = d[(d["label_A"] != "") & (d["label_B"] != "")]
        a, b = d["label_A"].str.strip().str.lower(), d["label_B"].str.strip().str.lower()
        ok = int(((a == correct) & (b == correct)).sum())
        lo, hi = _wilson(ok, len(d))
        out[tier] = {"labelled": len(d), "precision": ok / len(d) if len(d) else None, "ci": [lo, hi],
                     "kappa": _kappa(a, b) if len(d) else None, "disagreements": int((a != b).sum())}
    (OUT / "precision.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--score", action="store_true", help="compute precision and agreement from the filled sheets")
    args = ap.parse_args(argv)
    score() if args.score else build()


if __name__ == "__main__":
    main()
