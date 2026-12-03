"""Date LAMBADA passages in the deduplicated Pythia run (AGENTS.md, Phase 1 step 4: t0 and n for both runs).

    PYTHONPATH=src python -m exposure.index_maps --deduped      # once: rebuild the deduplicated training order
    PYTHONPATH=src python -m exposure.date_dedup                # resumable; writes data/exposure/lambada_dedup_*.parquet

The step that was open (docs/step_mapping.md): infini-gram indexes the standard Pile, so a found copy is a standard
document, and the deduplicated Pile numbers its 134,318,121 documents differently. Deduplication kept documents in
their original order, and each kept document is its standard document without the final end-of-document token.
So the deduplicated document lengths are an ordered subsequence of (standard length - 1), and a greedy walk aligns
every one of them; the walk ends on the last standard document, and 40 random pairs read back token-identical
(`dedup_to_standard`, checked by tests/test_lambada_study.py on the cached sizes when present).

Each standard copy found for a passage (data/exposure/lambada_all_dates.parquet) is mapped to its deduplicated
document if that document was kept; its training samples come from the rebuilt deduplicated maps (the run reads
about 1.5 epochs, so a document can be read twice), and every copy is verified by reading the exact 2,049 tokens
at that position of the deduplicated training file and finding the passage there, as for the standard run.
"""
from __future__ import annotations

import argparse
import json
import threading

import numpy as np
import pandas as pd

from common.config import REPO_ROOT, load_config, provenance, write_parquet
from exposure.date_items import needle_of, passes_timing, targets
from exposure.pile_order import (BATCH, DEDUP_IDXMAP, DEDUP_PRESHUFFLED, TRAINED_SAMPLES, TokenizedPile,
                                 TrainingOrder, find_subsequence, read_training_sample)
from exposure.step_mapping import first_exposure_step

MAPS = REPO_ROOT / "data" / "step_mapping"


def align_sizes(standard: np.ndarray, deduped: np.ndarray) -> tuple[np.ndarray, int]:
    """Standard index of each deduplicated document: the greedy ordered match of deduped[j] == standard[i] - 1.
    Returns the map and how many deduplicated documents were matched (all of them when the order is kept)."""
    try:
        import numba

        walk = numba.njit(_walk)
    except ImportError:  # pure Python is correct but slow on the full 210M documents
        walk = _walk
    return walk(np.asarray(standard, dtype=np.int32), np.asarray(deduped, dtype=np.int32))


def _walk(s, d):
    m = np.full(len(d), -1, np.int64)
    j = 0
    for i in range(len(s)):
        if j < len(d) and s[i] - 1 == d[j]:
            m[j] = i
            j += 1
    return m, j


def dedup_to_standard() -> np.ndarray:
    path = MAPS / "dedup_to_standard.npy"
    if not path.exists():
        m, j = align_sizes(np.load(MAPS / "standard_sizes.npy"), np.load(MAPS / "deduped_sizes.npy"))
        assert j == len(m), f"only {j} of {len(m)} deduplicated documents aligned: the order assumption fails"
        np.save(path, m)
    return np.load(path, mmap_mode="r")


def samples_with_passage(order: TrainingOrder, pile: TokenizedPile, doc: int, needle: np.ndarray) -> list[int]:
    """The training samples that hold the passage, not every sample of its document. A Books3 document is a whole
    book, about 50 samples, so reading them all costs ~66 reads a passage; instead read the deduplicated document
    once, find where the passage starts in it, and keep, for each pass over the data, the one sample whose span
    covers that token. A passage cut by a sample boundary then fails verification, exactly as in the standard run."""
    toks, _ = pile.window(doc, doc + 1)
    offsets = find_subsequence(toks, needle)
    if not offsets:
        return order.samples_of_doc(doc)  # not found by exact tokens: fall back to every sample, as before
    starts = np.asarray(order.sample_idx)
    out = []
    for p in order.doc_position(doc).tolist():
        cands = order.samples_of_doc_at(p)
        for o in offsets:
            k = [s for s in cands if (starts[s, 0] < p) or (starts[s, 0] == p and starts[s, 1] <= o)]
            if k:
                out.append(max(k))
    return sorted(set(out))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    from concurrent.futures import ThreadPoolExecutor

    from transformers import AutoTokenizer

    cfg = load_config("configs/exposure.yaml")
    models = load_config("configs/models.yaml")
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-410m", cache_dir=REPO_ROOT / "data" / "hf_cache_tok")
    to_std = np.asarray(dedup_to_standard())
    order = TrainingOrder(MAPS / "deduped_seed1234", name="")
    pile = TokenizedPile(DEDUP_IDXMAP, 82)
    std_rows = pd.read_parquet(REPO_ROOT / "data" / "exposure" / "lambada_all_dates.parquet")
    std_rows = std_rows[std_rows["neox_doc"] >= 0].drop_duplicates(["item_id", "neox_doc"])
    todo = targets("lambada_all")

    part = REPO_ROOT / "data" / "exposure" / "lambada_dedup_dates_part.jsonl"
    done = {}
    if part.exists():
        for line in part.read_text().splitlines():
            rec = json.loads(line)
            done[rec["item_id"]] = rec["rows"]
    lock = threading.Lock()

    def date_one(t: dict) -> list[dict]:
        if t["item_id"] in done:
            return done[t["item_id"]]
        needle = needle_of(tok, t["query"])
        out = []
        for doc in sorted(set(std_rows.loc[std_rows["item_id"] == t["item_id"], "neox_doc"].astype(int))):
            j = int(np.searchsorted(to_std, doc))
            kept = j < len(to_std) and int(to_std[j]) == doc
            base = {"benchmark": "lambada", "item_id": t["item_id"], "neox_doc": doc, "dedup_doc": j if kept else -1}
            if not kept:
                out.append({**base, "sample": -1, "position": -1, "step": -1, "verified": False})
                continue
            for sample in samples_with_passage(order, pile, j, needle):
                pos = order.training_position(sample)
                trained = pos < TRAINED_SAMPLES
                ok = trained and bool(find_subsequence(read_training_sample(pos, DEDUP_PRESHUFFLED), needle))
                out.append({**base, "sample": sample, "position": pos, "step": pos // BATCH + 1 if trained else -1,
                            "verified": ok})
        with lock, part.open("a") as fh:
            fh.write(json.dumps({"item_id": t["item_id"], "rows": out}, default=int) + "\n")
        n_ok = len({r["position"] for r in out if r["verified"]})
        print(f"lambada {t['item_id']}: {len({r['neox_doc'] for r in out})} standard docs, "
              f"{sum(r['dedup_doc'] >= 0 for r in out)} rows kept, {n_ok} verified", flush=True)
        return out

    _ = order._doc_positions  # build once before the threads
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = [r for out in pool.map(date_one, todo) for r in out]

    dates = pd.DataFrame(rows).drop_duplicates(["item_id", "dedup_doc", "sample"]).reset_index(drop=True)
    prov = provenance({"run": "deduplicated", "alignment": "dedup_to_standard (ordered, length - 1)"},
                      "configs/exposure.yaml")
    write_parquet(dates, "data/exposure/lambada_dedup_dates.parquet", prov)
    per_item = []
    for t in todo:
        v = dates[(dates["item_id"] == t["item_id"]) & dates["verified"]]
        t0 = first_exposure_step((v["step"] - 1).to_numpy())
        per_item.append({"benchmark": "lambada", "item_id": t["item_id"], "copies_verified": int(len(v)), "t0": t0,
                         "passes_timing": passes_timing(t0, models["checkpoints"], models["training"]["total_steps"], cfg)})
    first = pd.DataFrame(per_item)
    write_parquet(first, "data/exposure/lambada_dedup_first_exposure.parquet", prov)
    dated = first["t0"].notna()
    print(f"deduplicated run: dated {int(dated.sum())} of {len(first)} passages; "
          f"{int(first['passes_timing'].sum())} pass the timing filter")


if __name__ == "__main__":
    main()
