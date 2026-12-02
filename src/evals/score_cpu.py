"""Score every benchmark item at Pythia checkpoints on CPU (pilot).

    python -m evals.score_cpu --model EleutherAI/pythia-410m --steps 512 2000 ... [--limit N]

For each item and each answer choice, computes the summed log-probability of the choice
given the prompt, exactly as lm-evaluation-harness does for multiple-choice tasks. Then:
  y    = 1 if the highest-scoring choice is the correct one (lm-eval "acc")
  logp = log-probability of the correct choice
Writes data/evals/pilot/<model>/step<N>.parquet in the evaluation-table schema, one
checkpoint at a time, and deletes each downloaded checkpoint afterwards to save disk.
Reruns skip checkpoints that are already scored.

This is the CPU pilot (Pythia 410M, a subset of checkpoints). The full study uses
`evals.run_checkpoint` with lm-evaluation-harness on a GPU.
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common.config import REPO_ROOT, provenance, write_parquet
from evals.benchmarks import load_items
from evals.schema import EVAL_COLUMNS


def span_start(tok, prompt: str, words: int = 13) -> int:
    """Index of the first prompt token of the passage's final ``words``-word window (the window that was
    searched for in the Pile and verified in the training batch), counting the answer word as one word."""
    enc = tok(prompt, return_offsets_mapping=True)
    w = prompt.split()
    keep = w[-(words - 1):]                       # the answer word is the 13th
    char = len(prompt.rstrip()) - len(" ".join(keep))
    return next(k for k, (a, b) in enumerate(enc["offset_mapping"]) if b > char)


def score_items(model, tok, items, batch_tokens: int = 6000, span: bool = False) -> list[dict]:
    """Score each item. With ``span``, also the mean log-probability per token of the passage's final
    13-word window (``span_logp``) and of the whole passage (``seq_logp``), for the correct choice:
    the sequence-level memorisation measure of the positive control (docs/prereg_changes.md)."""
    import torch

    # every (item, choice) is one sequence: prompt + continuation
    seqs = []
    starts = {}
    for i, it in enumerate(items):
        ctx = tok(it["prompt"]).input_ids
        if span:
            starts[i] = span_start(tok, it["prompt"])
        for j, ch in enumerate(it["choices"]):
            cont = tok(ch).input_ids
            ids = (ctx + cont)[-2048:]
            seqs.append((i, j, ids, len(cont)))
    order = sorted(range(len(seqs)), key=lambda k: len(seqs[k][2]))
    body, head = model.base_model, model.get_output_embeddings()
    ll = np.zeros(len(seqs))
    greedy = np.zeros(len(seqs), dtype=bool)
    span_ll = np.full(len(seqs), np.nan)
    seq_ll = np.full(len(seqs), np.nan)
    k = 0
    with torch.inference_mode():
        while k < len(order):
            maxlen = len(seqs[order[k]][2])
            bs = 1
            while k + bs < len(order) and (bs + 1) * len(seqs[order[k + bs]][2]) <= batch_tokens:
                bs += 1
            idx = order[k:k + bs]
            maxlen = max(len(seqs[t][2]) for t in idx)
            batch = torch.full((len(idx), maxlen), tok.pad_token_id or 0, dtype=torch.long)
            for r, t in enumerate(idx):
                ids = seqs[t][2]
                batch[r, :len(ids)] = torch.tensor(ids)
            # run the transformer, then the output layer only at the answer positions: the same
            # numbers as model(batch).logits there, without a (batch x length x 50k) tensor
            hidden = body(input_ids=batch).last_hidden_state
            for r, t in enumerate(idx):
                ids, ncont = seqs[t][2], seqs[t][3]
                n = len(ids)
                pos = torch.arange(n - ncont - 1, n - 1)
                tgt = torch.tensor(ids[n - ncont:])
                logits = head(hidden[r, pos]).float()
                ll[t] = torch.log_softmax(logits, dim=-1)[torch.arange(ncont), tgt].sum().item()
                greedy[t] = bool((logits.argmax(-1) == tgt).all())
                i_item, j_choice = seqs[t][0], seqs[t][1]
                if span and j_choice == items[i_item]["answer"]:
                    every = torch.log_softmax(head(hidden[r, : n - 1]).float(), dim=-1)[torch.arange(n - 1), torch.tensor(ids[1:])]
                    cut = max(starts[i_item] - 1, 0)   # every[j] predicts ids[j + 1]; LAMBADA passages are never truncated
                    span_ll[t] = every[cut:].mean().item()
                    seq_ll[t] = every.mean().item()
            k += bs
    by_item: dict[int, list[float]] = {}
    greedy_of: dict[tuple[int, int], bool] = {}
    for t, (i, j, _, _) in enumerate(seqs):
        by_item.setdefault(i, []).append(ll[t])
        greedy_of[(i, j)] = bool(greedy[t])
    rows = []
    for i, it in enumerate(items):
        scores = by_item[i]
        # multiple choice: right if the correct choice scores highest; greedy tasks (LAMBADA):
        # right if every token of the answer is the model's top prediction
        y = greedy_of[(i, it["answer"])] if it.get("greedy") else int(np.argmax(scores)) == it["answer"]
        row = {"benchmark": it["benchmark"], "item_id": it["item_id"], "y": int(y), "logp": float(scores[it["answer"]])}
        if span:
            t = next(t for t, (a, b, _, _) in enumerate(seqs) if a == i and b == it["answer"])
            row["span_logp"], row["seq_logp"] = float(span_ll[t]), float(seq_ll[t])
        rows.append(row)
    return rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="EleutherAI/pythia-410m")
    ap.add_argument("--steps", type=int, nargs="+", required=True)
    ap.add_argument("--limit", type=int, default=None, help="first N items per benchmark (smoke test)")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--keep-cache", action="store_true")
    ap.add_argument("--items", default=None, help="item file (default data/raw/items.jsonl)")
    ap.add_argument("--span", action="store_true", help="also save span_logp and seq_logp (positive control)")
    ap.add_argument("--tag", default=None, help="write to data/evals/pilot/<model>/<tag>/ (e.g. lambada)")
    args = ap.parse_args(argv)

    import torch
    from transformers import AutoTokenizer, GPTNeoXForCausalLM

    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(1234)
    items = load_items(args.items) if args.items else load_items()
    if args.limit:
        counts: dict[str, int] = {}
        kept = []
        for it in items:
            counts[it["benchmark"]] = counts.get(it["benchmark"], 0) + 1
            if counts[it["benchmark"]] <= args.limit:
                kept.append(it)
        items = kept
    name = args.model.split("/")[-1]
    out_dir = REPO_ROOT / "data" / "evals" / "pilot" / name
    if args.tag:
        out_dir = out_dir / args.tag
    if args.limit:  # smoke tests go aside so they never block or mix with the full run
        out_dir = out_dir / "smoke"
    # a tagged run gets its own cache, so its cleanup never touches another run's download
    cache = REPO_ROOT / "data" / ("hf_cache" if not args.tag else f"hf_cache_{args.tag}")
    tok = AutoTokenizer.from_pretrained(args.model, revision=f"step{args.steps[-1]}", cache_dir=cache)
    prov = provenance({"model": args.model, "steps": args.steps, "limit": args.limit, "n_items": len(items)})
    for step in args.steps:
        out = out_dir / f"step{step}.parquet"
        if out.exists():
            print(f"step{step}: already scored")
            continue
        t0 = time.time()
        model = GPTNeoXForCausalLM.from_pretrained(args.model, revision=f"step{step}", cache_dir=cache, torch_dtype=torch.float32)
        model.eval()
        rows = score_items(model, tok, items, span=args.span)
        df = pd.DataFrame(rows)
        df["model"], df["data_version"], df["step"] = name, ("deduped" if "deduped" in name else "standard"), step
        df["tier"], df["t0"], df["n"] = None, None, None
        write_parquet(df[EVAL_COLUMNS + (["span_logp", "seq_logp"] if args.span else [])], out, prov)
        acc = df.groupby("benchmark")["y"].mean().round(3).to_dict()
        print(f"step{step}: {len(df)} items in {time.time() - t0:.0f}s, accuracy {acc}", flush=True)
        del model
        if not args.keep_cache:
            # newer huggingface_hub versions keep files in a shared cache/blobs folder, older ones per model
            for d in [cache / "blobs", *cache.glob(f"models--{args.model.replace('/', '--')}/blobs")]:
                shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()
