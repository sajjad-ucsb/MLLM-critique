"""
op_removal_impact.py — How much of the test set survives if OP-authored
comments are excluded from the human-critique pool?

Two scenarios:
  (A) naive drop   — remove OP critiques from the existing top-3, no refill.
                     Posts fall to 2 or 1 references.
  (B) refill       — re-run the data_prep selection on the same cached raw
                     comments with OP excluded, then take top-3 by score.
                     A post survives only if it still has >=3 non-OP
                     qualifying comments.

Mirrors the filters in data_prep.py::step_filter (bot strings, >=5 words).
"""

import json
from pathlib import Path

import pandas as pd

RAW_JSONL    = Path("data/raw/rpcd_raw_test.jsonl")
PROCESSED    = Path("data/processed/rpcd_filtered.parquet")
TEST_IDS     = Path("data/splits/test_ids.txt")
AUTHOR_CACHE = Path("data/raw/post_authors.json")
OUT_JSON     = Path("outputs/results/op_removal_impact.json")

# identical to data_prep.py
BOT_STRINGS = ["[deleted]", "[removed]", "I am a bot", "AutoModerator",
               "Your post has been marked as abandoned"]
MIN_COMMENT_WORDS = 5
TOP_K = 3

NULL_AUTHORS = {"[deleted]", "[removed]", "", "automoderator"}


def norm(a):
    return a.casefold().strip() if isinstance(a, str) else ""


def clean_comment(body):
    if not isinstance(body, str) or any(s in body for s in BOT_STRINGS):
        return None
    t = body.strip()
    return t if len(t.split()) >= MIN_COMMENT_WORDS else None


def main():
    test_ids = set(TEST_IDS.read_text().split())
    authors = json.loads(AUTHOR_CACHE.read_text())
    df = pd.read_parquet(PROCESSED)
    df = df[df.post_id.isin(test_ids)].reset_index(drop=True)

    raw = {}
    with open(RAW_JSONL) as f:
        for line in f:
            r = json.loads(line)
            if r["post_id"] in test_ids:
                raw[r["post_id"]] = r.get("comments", [])

    rows = []
    for _, r in df.iterrows():
        pid = r["post_id"]
        op = norm(authors.get(pid, ""))
        decidable = op not in NULL_AUTHORS

        pool = []
        for c in raw.get(pid, []):
            t = clean_comment(c.get("body", ""))
            if t:
                pool.append({"text": t, "author": norm(c.get("author", "")),
                             "score": c.get("score", 0)})

        n_pool = len(pool)
        n_pool_nonop = sum(1 for c in pool if c["author"] != op) if decidable else n_pool

        # scenario A: how many of the current top-3 were OP-authored
        by_text = {}
        for c in pool:
            by_text.setdefault(c["text"], c)
        n_op_in_top3 = 0
        if decidable:
            for crit in r["human_critiques"]:
                c = by_text.get(crit.strip())
                if c is not None and c["author"] == op:
                    n_op_in_top3 += 1

        rows.append({"post_id": pid, "decidable": decidable,
                     "comment_count": r["comment_count"],
                     "n_pool": n_pool, "n_pool_nonop": n_pool_nonop,
                     "n_op_in_top3": n_op_in_top3,
                     "n_left_naive": 3 - n_op_in_top3,
                     "n_left_refill": min(3, n_pool_nonop)})

    d = pd.DataFrame(rows)
    dec = d[d.decidable]

    summary = {
        "n_test_posts": len(d),
        "n_decidable": len(dec),
        "n_undecidable_deleted_op": int((~d.decidable).sum()),

        "A_naive_drop": {
            "posts_below_3_refs": int((dec.n_left_naive < 3).sum()),
            "posts_with_3": int((dec.n_left_naive == 3).sum()),
            "posts_with_2": int((dec.n_left_naive == 2).sum()),
            "posts_with_1": int((dec.n_left_naive == 1).sum()),
            "posts_with_0": int((dec.n_left_naive == 0).sum()),
            "pct_below_3": round(100 * (dec.n_left_naive < 3).mean(), 2),
        },

        "B_refill_from_pool": {
            "posts_surviving_with_3": int((dec.n_left_refill == 3).sum()),
            "posts_dropped_below_3": int((dec.n_left_refill < 3).sum()),
            "posts_with_2": int((dec.n_left_refill == 2).sum()),
            "posts_with_1": int((dec.n_left_refill == 1).sum()),
            "posts_with_0": int((dec.n_left_refill == 0).sum()),
            "pct_dropped": round(100 * (dec.n_left_refill < 3).mean(), 2),
            "n_posts_where_refill_rescues": int(
                ((dec.n_left_naive < 3) & (dec.n_left_refill == 3)).sum()),
        },
    }

    # breakdown by original slack
    bd = {}
    for k in [3, 4, 5]:
        s = dec[dec.comment_count == k]
        bd[f"comment_count_{k}"] = {
            "posts": len(s),
            "dropped_after_refill": int((s.n_left_refill < 3).sum()),
        }
    s = dec[dec.comment_count >= 6]
    bd["comment_count_ge6"] = {"posts": len(s),
                               "dropped_after_refill": int((s.n_left_refill < 3).sum())}
    summary["by_original_comment_count"] = bd

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
