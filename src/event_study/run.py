"""Run the event study from data/evals and write data/results/event_study/.

    python -m event_study.run --config configs/event_study.yaml

Per model and per t0 stratum. Exposed = confirmed items passing the timing filter.
"""
from __future__ import annotations

import argparse

import pandas as pd

from common.config import load_config, provenance, write_parquet
from event_study.did import estimate, item_effects
from event_study.matching import base_difficulty, match_clean
from exposure.step_mapping import passes_timing_filter


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/event_study.yaml")
    ap.add_argument("--split", choices=["dev", "main"], default=None,
                    help="LAMBADA study split: reads data/evals/lambada_<split>.parquet, writes <output_dir>/<split>/")
    ap.add_argument("--outcome", choices=["answer", "span", "seq"], default="answer",
                    help="span/seq: the exploratory positive control (event_study.assemble --outcome); writes <split>_<outcome>/")
    ap.add_argument("--audit", action="store_true",
                    help="robustness: drop clean passages the missed-exposure audit found by a 13-word window "
                         "(data/exposure/clean_audit.parquet); writes to <output_dir>/<split>_audit/")
    ap.add_argument("--audit-quotes", action="store_true",
                    help="correction (docs/prereg_changes.md, 2026-12-04): as --audit, and also drop clean passages found "
                         "once curly quotes are straightened (data/exposure/quote_recheck.parquet); writes <split>_audit_quotes/")
    ap.add_argument("--corrected", action="store_true",
                    help="correction (docs/prereg_changes.md, 2026-12-06): newly found passages that are dated join the exposed "
                         "group (event_study.corrected --assemble), controls dropped as --audit-quotes; writes <split>_corrected/")
    ap.add_argument("--likely", action="store_true",
                    help="sensitivity check (a) (docs/prereg_changes.md, 2026-12-07): as --corrected, and also drop clean "
                         "passages the likely tier marks likely or ambiguous (exposure.likely_tier); writes <split>_likely/")
    ap.add_argument("--likely-treated", action="store_true",
                    help="sensitivity check (b) (docs/prereg_changes.md, 2026-12-08): as --corrected, and likely passages whose "
                         "best-matching document is dated (exposure.date_likely) join the exposed group; undated ones leave "
                         "the controls; writes <split>_likely_treated/")
    ap.add_argument("--model", default="pythia-410m",
                    help="whose study files to read (event_study.assemble --model); any model but the registered 410M "
                         "is the exploratory extension of docs/prereg_changes.md, 2026-12-10, and writes <split>_<model>...")
    ap.add_argument("--placebo", action="store_true",
                    help="validity check: a seeded half of the clean passages get the first-read steps of random exposed "
                         "passages and are compared with the other half; writes to <output_dir>/<split>_placebo/")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.split:
        from event_study.assemble import model_suffix

        suffix = ("" if args.outcome == "answer" else f"_{args.outcome}") + model_suffix(args.model)
        args.corrected = args.corrected or args.likely or args.likely_treated
        args.audit_quotes = args.audit_quotes or args.corrected
        cfg["evals_path"] = f"data/evals/lambada_{args.split}{suffix}" + ("_corrected" if args.corrected else "") + ".parquet"
        cfg["output_dir"] = (f"{cfg['output_dir']}/{args.split}{suffix}" + ("_audit" if args.audit else "") + ("_likely" if args.likely else "_likely_treated" if args.likely_treated else "_corrected" if args.corrected else "_audit_quotes" if args.audit_quotes else "")
                             + ("_placebo" if args.placebo else ""))
    models_cfg = load_config(cfg["models_config"])
    tf = load_config(cfg["exposure_config"])["timing_filter"]
    total = models_cfg["training"]["total_steps"]

    df = pd.read_parquet(cfg["evals_path"], columns=["model", "step", "benchmark", "item_id", "logp", "tier", "t0"])
    items = df.drop_duplicates(["model", "benchmark", "item_id"])[["model", "benchmark", "item_id", "tier", "t0"]]
    steps_by_model = df.groupby("model")["step"].apply(lambda s: sorted(s.unique()))
    if args.likely_treated:
        from event_study.corrected import likely_treated
        from exposure.date_likely import OUT as LIKELY_DATES
        from exposure.likely_tier import tiers

        t = tiers()
        likely = set(t.loc[(t["split"] == args.split) & (t["tier"] == "likely"), "item_id"])
        first = pd.read_parquet(LIKELY_DATES) if LIKELY_DATES.exists() else pd.DataFrame(columns=["item_id", "t0"])
        if likely - set(first["item_id"]):
            raise SystemExit(f"{len(likely - set(first['item_id']))} likely passages of split {args.split} not dated: "
                             f"run exposure.date_likely --split {args.split}")
        n0 = len(items)
        items = likely_treated(items, likely, first)
        moved = items["item_id"].isin(likely)
        print(f"likely treated: {int(moved.sum())} of {len(likely)} likely passages dated and relabelled confirmed "
              f"(the timing filter below decides which are exposed), {n0 - len(items)} undated removed")
    exposed = items[(items["tier"] == "confirmed") & items.apply(
        lambda r: passes_timing_filter(None if pd.isna(r["t0"]) else int(r["t0"]), steps_by_model[r["model"]],
                                       total, tf["min_checkpoints_before_t0"], tf["t0_min_fraction"],
                                       tf["t0_max_fraction"]), axis=1)]
    clean = items[items["tier"] == "clean"]
    if args.audit or args.audit_quotes:
        aud = pd.read_parquet("data/exposure/clean_audit.parquet")
        hit = set(aud.loc[aud["window"].isin(["first13", "middle13"]) & (aud["count"] > 0), "item_id"])
        if args.audit_quotes:
            q = pd.read_parquet("data/exposure/quote_recheck.parquet")
            hit |= set(q.loc[q["found"], "item_id"])
        print(f"audit: dropping {len(clean[clean['item_id'].isin(hit)])} of {len(clean)} clean passages")
        clean = clean[~clean["item_id"].isin(hit)]
    if args.likely:
        from exposure.likely_tier import tiers

        t = tiers()
        t = t[t["split"] == args.split]
        missing = set(clean["item_id"]) - set(t["item_id"])
        if missing:
            raise SystemExit(f"likely tier not finished for {len(missing)} control passages of split {args.split}")
        drop = set(t.loc[t["tier"].isin(["likely", "ambiguous"]), "item_id"])
        print(f"likely tier: dropping {len(clean[clean['item_id'].isin(drop)])} of {len(clean)} clean passages")
        clean = clean[~clean["item_id"].isin(drop)]

    diff = base_difficulty(df, cfg["matching"]["difficulty_max_step_fraction"] * total)
    if args.placebo:
        import numpy as np

        rng = np.random.default_rng(cfg["seed"])
        order = rng.permutation(len(clean))
        fake = clean.iloc[order[: len(clean) // 2]].copy()
        fake["t0"] = rng.choice(exposed["t0"].to_numpy(), size=len(fake), replace=True)
        clean = clean.iloc[order[len(clean) // 2:]]
        exposed = fake
        print(f"placebo: {len(exposed)} clean passages with fake first reads, {len(clean)} controls")
        write_parquet(exposed, f"{cfg['output_dir']}/placebo_items.parquet", provenance(cfg, args.config))
    if args.likely_treated:  # the exposed group with its moved passages' t0, for figures.paper_numbers
        write_parquet(exposed, f"{cfg['output_dir']}/exposed_items.parquet", provenance(cfg, args.config))
    matches = match_clean(diff, exposed, clean, cfg["matching"]["clean_matches_per_item"])

    w, bs = cfg["window"], cfg["bootstrap"]
    effects, summary = [], []
    for model, exp_m in exposed.groupby("model"):
        exp_m = exp_m.copy()
        exp_m["t0_stratum"] = pd.qcut(exp_m["t0"], cfg["t0_strata"], labels=False, duplicates="drop")
        strata = [("all", exp_m)] + [(f"t0_q{int(q)}", g) for q, g in exp_m.groupby("t0_stratum")]
        for name, grp in strata:
            d = item_effects(df[df["model"] == model], grp, matches[matches["model"] == model],
                             w["pre"], w["post"], w["reference"])
            res = estimate(d, bs["reps"], bs["level"], w["reference"], cfg["seed"])
            effects.append(res.effects.assign(model=model, stratum=name))
            summary.append({"model": model, "stratum": name, "n_items": len(d),
                            "pretrend": res.pretrend, "pretrend_ci_low": res.pretrend_ci[0],
                            "pretrend_ci_high": res.pretrend_ci[1], "pretrend_flag": res.pretrend_flag})

    prov = provenance(cfg, args.config)
    write_parquet(pd.concat(effects), f"{cfg['output_dir']}/effects.parquet", prov)
    write_parquet(pd.DataFrame(summary), f"{cfg['output_dir']}/pretrend.parquet", prov)
    write_parquet(matches, f"{cfg['output_dir']}/matches.parquet", prov)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
