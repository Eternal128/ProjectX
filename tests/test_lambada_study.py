"""The LAMBADA event-study split and the running copy count."""
import numpy as np
import pandas as pd

from event_study.assemble import running_copies
from event_study.lambada_split import build


def _items(n):
    return [{"benchmark": "lambada", "item_id": f"lambada-{i}"} for i in range(n)]


def test_split_groups_are_disjoint_seeded_and_sized():
    first = pd.DataFrame({"item_id": [str(i) for i in range(30)],
                          "t0": [1000.0 + i for i in range(25)] + [np.nan] * 5,
                          "copies_verified": [1] * 30})
    a = build(_items(200), first, dev_fraction=0.2, clean_pool=100, seed=0)
    b = build(_items(200), first, dev_fraction=0.2, clean_pool=100, seed=0)
    pd.testing.assert_frame_equal(a, b)
    assert a["item_id"].is_unique
    assert (a["tier"] == "confirmed").sum() == 25          # dated only
    assert (a["tier"] == "clean").sum() == 100             # the pool
    found = {f"lambada-{i}" for i in range(30)}
    assert not set(a.loc[a["tier"] == "clean", "item_id"]) & found   # found but undated: in neither group
    for tier, n in [("confirmed", 25), ("clean", 100)]:
        g = a[a["tier"] == tier]
        assert (g["split"] == "dev").sum() == round(0.2 * n)


def test_running_copies_counts_reads_at_or_before_each_checkpoint():
    dates = pd.DataFrame({"item_id": ["7", "7", "7", "8"], "step": [100, 300, -1, 50],
                          "verified": [True, True, True, False]})
    n = running_copies(dates, pd.Series(["lambada-7", "lambada-8"]), [99, 100, 299, 300, 400])
    got = n[n["item_id"] == "lambada-7"]["n"].tolist()
    assert got == [0, 1, 1, 2, 2]                          # step -1 (never trained) is not a copy
    assert n[n["item_id"] == "lambada-8"]["n"].eq(0).all()  # unverified copies do not count


def test_irt_placebo_frame_uses_only_clean_passages_with_fake_dates():
    import pandas as pd

    from irt.placebo import placebo_frame

    df = pd.DataFrame({"model": "m", "benchmark": "lambada", "step": [1, 2, 1, 2, 1, 2],
                       "item_id": ["a", "a", "b", "b", "c", "c"], "y": [0, 1, 0, 1, 1, 1],
                       "tier": ["confirmed", "confirmed", "clean", "clean", "clean", "clean"],
                       "t0": [2.0, 2.0, None, None, None, None], "n": [1.0, 1.0, None, None, None, None]})
    fake = pd.DataFrame({"benchmark": ["lambada"], "item_id": ["b"], "t0": [2]})
    out = placebo_frame(df, fake)
    assert set(out["item_id"]) == {"b", "c"}
    assert out.loc[out["item_id"] == "b", "t0"].tolist() == [2, 2]
    assert out.loc[out["item_id"] == "c", "t0"].isna().all()
    assert out.loc[out["item_id"] == "b", "n"].tolist() == [1.0, 1.0]


def test_span_start_covers_the_last_13_words():
    import glob

    import pytest

    transformers = pytest.importorskip("transformers")
    from common.config import REPO_ROOT
    from evals.score_cpu import span_start

    caches = glob.glob(str(REPO_ROOT / "data" / "hf_cache*"))
    tok = None
    for c in caches:
        try:
            tok = transformers.AutoTokenizer.from_pretrained("EleutherAI/pythia-410m", cache_dir=c, local_files_only=True)
            break
        except Exception:
            continue
    if tok is None:
        pytest.skip("no cached Pythia tokenizer")
    prompt = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen"
    s = span_start(tok, prompt)
    window = tok.decode(tok(prompt).input_ids[s:]).split()
    assert window == prompt.split()[-12:]          # the answer word completes the 13-word window


def test_validation_sheet_scoring_helpers():
    from exposure.validation_sheet import _find, _kappa, _wilson
    import numpy as np
    import pandas as pd

    lo, hi = _wilson(95, 100)
    assert 0.88 < lo < 0.90 and 0.97 < hi < 0.99
    a = pd.Series(["yes", "yes", "no", "no"])
    assert _kappa(a, a) == 1.0
    assert abs(_kappa(a, pd.Series(["yes", "no", "yes", "no"]))) < 1e-9
    assert _find(np.array([5, 1, 2, 3, 9]), np.array([2, 3])) == 2
    assert _find(np.array([5, 1, 2]), np.array([7])) == -1


def test_dedup_alignment_matches_kept_documents_in_order():
    import numpy as np
    from exposure.date_dedup import align_sizes

    # standard lengths include the end-of-document token; deduplication drops documents 1 and 3 and that token
    standard = np.array([5, 3, 8, 2, 8, 4])
    m, j = align_sizes(standard, np.array([4, 7, 7, 3]))
    assert j == 4 and m.tolist() == [0, 2, 4, 5]


def test_dedup_alignment_on_the_cached_sizes_covers_every_document():
    import numpy as np
    import pytest
    from common.config import REPO_ROOT

    p = REPO_ROOT / "data" / "step_mapping" / "dedup_to_standard.npy"
    if not p.exists():
        pytest.skip("alignment not built (python -m exposure.date_dedup)")
    m = np.load(p, mmap_mode="r")
    assert len(m) == 134_318_121 and int(m[-1]) == 210_604_983
    assert bool(np.all(np.diff(m[:5_000_000]) > 0))


def test_quote_normalise_maps_curly_quotes_and_ellipsis():
    from exposure.quote_recheck import normalise

    assert normalise("“You shouldn’t…”") == '"You shouldn\'t..."'
    assert normalise("plain 'text' here") == "plain 'text' here"


def test_likely_span_text_joins_infini_gram_spans():
    from exposure.likely_tier import span_text

    assert span_text({"spans": "[['a b ', None], ['c', 0], [' d', None]]"}) == "a b c d"
    assert span_text({"spans": [["x  y", None]]}) == "x y"
    assert span_text({}) == ""
