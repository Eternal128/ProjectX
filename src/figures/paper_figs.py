"""Figures for the paper, each rebuilt from data/ by one command: paper/figures/<name>.svg.

    python -m figures.paper_figs            # every figure whose inputs exist
    python -m figures.paper_figs teaser     # one figure

teaser   LAMBADA accuracy over training, passages found in the Pile vs not (Figure 1)
method   the pipeline: find in the Pile, date the step, score checkpoints, compare (Figure 4)
coverage share of each benchmark found in the Pile, 95% Wilson intervals
dates    first-read step of every dated LAMBADA passage, with the timing filter's window
seeds    the same passages' first-read step in the 10 training runs
event    event study: exposed minus matched clean change in log-probability (Figure 2)
cf       observed accuracy and the exposure-removed counterfactual from the exposure IRT model (Figure 3)

Colours are the Okabe-Ito palette (colour-blind safe); series are labelled directly.
"""
from __future__ import annotations

import argparse
import os
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.config import REPO_ROOT, load_config

OUT = REPO_ROOT / "paper" / "figures"
BLUE, ORANGE, VERM, GREEN, GREY = "#0072B2", "#E69F00", "#D55E00", "#009E73", "#7f7f7f"
TOTAL = 143000
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"], "font.size": 8.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "svg.fonttype": "path"})


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight")
    if os.environ.get("PAPER_FIG_PNG"):  # a raster copy to look at, outside the repository
        fig.savefig(pathlib.Path(os.environ["PAPER_FIG_PNG"]) / f"{name}.png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    print("wrote", OUT / f"{name}.svg")


def _boot(y, reps=1000, seed=0):
    rng = np.random.default_rng(seed)
    m = y[rng.integers(0, len(y), size=(reps, len(y)))].mean(axis=1)
    return np.quantile(m, [0.025, 0.975])


def _study_frame():
    """The 30-checkpoint LAMBADA study scores: main split when analysed, else the development split."""
    for split in ("main", "dev"):
        p = REPO_ROOT / "data" / "evals" / f"lambada_{split}.parquet"
        if p.exists():
            return split, pd.read_parquet(p)
    return None, None


def teaser(ax=None):
    split, df = _study_frame()
    if df is None:
        return
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(5.2, 2.4))
    for tier, col, lab in [("confirmed", BLUE, "Found in the Pile"), ("clean", GREY, "Not found")]:
        g = df[df["tier"] == tier]
        n = g["item_id"].nunique()
        rows = [(s, gs["y"].mean(), *_boot(gs["y"].to_numpy(float))) for s, gs in g.groupby("step")]
        s, m, lo, hi = map(np.array, zip(*rows))
        ax.fill_between(s, lo, hi, color=col, alpha=0.18, lw=0)
        ax.plot(s, m, color=col, lw=1.6)
        ax.text(s[-1] * 1.08, m[-1], f"{lab} (n = {n})", color=col, va="center", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("Training step (log scale)")
    ax.set_ylabel("LAMBADA accuracy")
    ax.set_ylim(0, 0.75)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_title(f"Pythia 410M, {split} split, 30 checkpoints", fontsize=8.5, loc="left")
    if own:
        _save(fig, "teaser")
    return True


def method(ax=None):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6.2, 1.35))
    ax.set_xlim(-1, 101), ax.set_ylim(0, 24), ax.axis("off")
    boxes = [("1. Search the Pile", "last 13 words of each\npassage (infini-gram)"),
             ("2. Date the read", "document → sample\n→ training step $t_0$"),
             ("3. Score", "log-prob. and accuracy\nat 30 checkpoints"),
             ("4. Compare", "before vs after $t_0$,\nagainst matched\nclean passages")]
    w, gap = 22, 4.6
    for i, (t, s) in enumerate(boxes):
        x = i * (w + gap)
        ax.add_patch(matplotlib.patches.FancyBboxPatch((x, 2), w, 20, boxstyle="round,pad=0,rounding_size=2",
                                                       fc="#eef4fa" if i != 3 else "#fdf1e3", ec=BLUE if i != 3 else ORANGE, lw=0.8))
        ax.text(x + w / 2, 16.5, t, ha="center", va="center", fontsize=8, weight="bold")
        ax.text(x + w / 2, 8.5, s, ha="center", va="center", fontsize=6.8)
        if i < 3:
            ax.annotate("", xy=(x + w + gap - 0.6, 12), xytext=(x + w + 0.6, 12),
                        arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#333"))
    _save(fig, "method")


def coverage(ax=None):
    p = REPO_ROOT / "data" / "exposure" / "probe_coverage.parquet"
    if not p.exists():
        return
    from exposure.probe_coverage import summarise

    c = summarise(pd.read_parquet(p))
    rows = [("LAMBADA", c.query("benchmark == 'lambada'").iloc[0]), ("SciQ", c.query("benchmark == 'sciq'").iloc[0]),
            ("PIQA", c.query("benchmark == 'piqa'").iloc[0]), ("ARC-Easy", c.query("benchmark == 'arc_easy'").iloc[0]),
            ("TriviaQA", c.query("benchmark == 'triviaqa' and check == 'question found'").iloc[0])]
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(4.2, 1.8))
    for i, (name, r) in enumerate(rows):
        col = BLUE if name == "LAMBADA" else GREY
        ax.barh(i, r["share"], color=col, height=0.55)
        ax.plot([r["ci_low"], r["ci_high"]], [i, i], color="#222", lw=0.9)
        ax.text(max(r["share"], r["ci_high"]) + 0.006, i, f"{r['share']:.1%} ({int(r['found']):,}/{int(r['items']):,})", va="center", fontsize=7.5)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 0.36)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Share found in the Pile (13-word window)")
    if own:
        _save(fig, "coverage")
    return True


def dates(ax=None):
    p = REPO_ROOT / "data" / "exposure" / "lambada_all_first_exposure.parquet"
    if not p.exists():
        return
    tf = load_config("configs/exposure.yaml")["timing_filter"]
    t0 = pd.read_parquet(p)["t0"].dropna().to_numpy()
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(4.2, 1.8))
    ax.axvspan(tf["t0_min_fraction"] * TOTAL, tf["t0_max_fraction"] * TOTAL, color=BLUE, alpha=0.08, lw=0)
    bins = np.linspace(0, TOTAL, 41)
    inside = (t0 >= tf["t0_min_fraction"] * TOTAL) & (t0 <= tf["t0_max_fraction"] * TOTAL)
    ax.hist([t0[inside], t0[~inside]], bins=bins, stacked=True, color=[BLUE, GREY], rwidth=0.85)
    ax.set_xlabel("First-read training step")
    ax.set_ylabel("Passages")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    ax.text(0.5, 0.95, f"{inside.sum():,} of {len(t0):,} in the usable window", transform=ax.transAxes, ha="center", va="top", fontsize=7.5)
    if own:
        _save(fig, "dates")
    return True


def seeds(ax=None):
    p = REPO_ROOT / "data" / "exposure" / "seed_first_exposure.parquet"
    if not p.exists():
        return
    f = pd.read_parquet(p)
    runs = f["seed"].nunique()
    full = f.dropna(subset=["t0"]).groupby(["benchmark", "item_id"]).filter(lambda g: len(g) == runs)
    s0 = full[full["seed"] == 0].sort_values("t0").reset_index(drop=True)
    picks = [s0.iloc[int(q * (len(s0) - 1))] for q in np.linspace(0.05, 0.95, 10)]
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(4.2, 1.9))
    for i, r in enumerate(picks):
        g = full[(full["benchmark"] == r["benchmark"]) & (full["item_id"] == r["item_id"])]
        ax.plot([g["t0"].min(), g["t0"].max()], [i, i], color="#ccc", lw=1, zorder=1)
        ax.scatter(g.loc[g["seed"] != 0, "t0"], [i] * (runs - 1), s=9, color=GREY, zorder=2)
        ax.scatter(g.loc[g["seed"] == 0, "t0"], [i], s=16, color=BLUE, zorder=3)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, TOTAL)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    ax.set_xlabel("First-read step in each training run (blue: the standard run)")
    if own:
        _save(fig, "seeds")
    return True


def event(split=None, ax=None, ylabel="Effect on log-prob. (nats)"):
    cfg = load_config("configs/event_study.yaml")
    for sp in ([split] if split else ["main", "dev"]):
        d = REPO_ROOT / cfg["output_dir"] / sp
        if (d / "effects.parquet").exists():
            break
    else:
        return
    eff = pd.read_parquet(d / "effects.parquet")
    pre = pd.read_parquet(d / "pretrend.parquet")
    e = eff[eff["stratum"] == "all"].sort_values("k")
    n = int(pre.loc[pre["stratum"] == "all", "n_items"].iloc[0])
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(4.6, 2.2))
    ax.axhline(0, color="#999", lw=0.7)
    ax.axvline(-0.5, color="#999", lw=0.7, ls="--")
    ax.fill_between(e["k"], e["ci_low"], e["ci_high"], color=BLUE, alpha=0.2, lw=0)
    ax.plot(e["k"], e["effect"], color=BLUE, marker="o", ms=3, lw=1.4)
    ax.text(-0.35, ax.get_ylim()[0], " first read", fontsize=7.5, va="bottom", color="#555")
    ax.set_xlabel("Checkpoints relative to the first read ($k$)")
    ax.set_ylabel(ylabel)
    if own:
        ax.set_title(f"Pythia 410M, LAMBADA, {sp} split, n = {n} exposed passages", fontsize=8.5, loc="left")
    if own:
        _save(fig, "event")
    return True


def cf(split=None, ax=None):
    cfg = load_config("configs/irt.yaml")
    for sp in ([split] if split else ["main", "dev"]):
        p = REPO_ROOT / cfg["output_dir"] / sp / "accuracy_curves.parquet"
        if p.exists():
            break
    else:
        return
    c = pd.read_parquet(p).sort_values("step")
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(4.6, 2.2))
    ax.fill_between(c["step"], c["acc_e0"], c["acc_observed"], color=ORANGE, alpha=0.25, lw=0)
    ax.plot(c["step"], c["acc_observed"], color=BLUE, lw=1.6, label="Observed")
    ax.plot(c["step"], c["acc_e0"], color=ORANGE, lw=1.4, ls="--", label="Exposure removed (model)")
    ax.set_xscale("log")
    ax.set_xlabel("Training step (log scale)")
    ax.set_ylabel("Accuracy")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.legend(frameon=False, fontsize=7.5)
    if own:
        _save(fig, "cf")
    return True


def _panels(name, draws, size, letters=True):
    fig, axes = plt.subplots(1, len(draws), figsize=size, gridspec_kw={"wspace": 0.42})
    ok = [d(ax=a) for d, a in zip(draws, axes)]
    if not all(ok):
        plt.close(fig)
        return
    for a, letter in zip(axes, "abc"):
        a.text(-0.16, 1.06, f"({letter})", transform=a.transAxes, fontsize=9, fontweight="bold", va="bottom")
    _save(fig, name)


def data_fig():
    """Figure 2: when passages are read (a) and how the read date moves across shuffle seeds (b)."""
    _panels("data", [dates, seeds], (6.4, 1.95))


def results_fig():
    """Figure 1: the event study on the answer word (a), the positive control on the copied 13-word window
    when it has been run (b), and the exposure-removed accuracy curve (last panel)."""
    span = (REPO_ROOT / load_config("configs/event_study.yaml")["output_dir"] / "main_span" / "effects.parquet").exists()
    if span:
        ctl = lambda ax=None: event("main_span", ax=ax, ylabel="Effect on copied text (nats/token)")
        _panels("results", [lambda ax=None: event("main", ax=ax), ctl, cf], (7.2, 2.05))
    else:
        _panels("results", [event, cf], (6.4, 2.1))


FIGS = {"teaser": teaser, "method": method, "coverage": coverage, "dates": dates, "seeds": seeds, "event": event, "cf": cf, "data": data_fig, "results": results_fig}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", default=list(FIGS), help=", ".join(FIGS))
    args = ap.parse_args(argv)
    for n in args.names:
        FIGS[n]()


if __name__ == "__main__":
    main()
