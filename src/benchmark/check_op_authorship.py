"""
check_op_authorship.py — Verify whether any `human_critiques` are actually
comments written by the original poster (OP) rather than by a third-party critic.

Motivation: human annotators in the similarity study reported that some
"human critiques" read as the image poster's own replies, not as critiques.
r/photocritique requires submitters to participate in their own thread, so an
OP top-level comment can be scooped into the top-3-by-score selection made in
`data_prep.py::step_filter`.

The fetch step in `data_prep.py` stored `author` for every comment but never
stored the submission's author, so OP-authorship cannot be determined from
local files alone. This script re-fetches submission metadata (author only)
from the Arctic-Shift archive and joins it against the locally cached comments.

    python src/benchmark/check_op_authorship.py            # fetch (cached) + analyse
    python src/benchmark/check_op_authorship.py --no-fetch # analyse from cache only

Outputs:
    outputs/results/op_authorship.json      summary counts
    outputs/results/op_authored_critiques.csv  flagged rows for inspection
    data/raw/post_authors.json              cached post_id -> author
"""

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

PROCESSED    = Path("data/processed/rpcd_filtered.parquet")
TEST_IDS     = Path("data/splits/test_ids.txt")
RAW_JSONL    = Path("data/raw/rpcd_raw_test.jsonl")
AUTHOR_CACHE = Path("data/raw/post_authors.json")
OUT_JSON     = Path("outputs/results/op_authorship.json")
OUT_CSV      = Path("outputs/results/op_authored_critiques.csv")

ARCTIC_POSTS = "https://arctic-shift.photon-reddit.com/api/posts/ids?ids={ids}"
BATCH        = 500
SLEEP        = 1.0
HEADERS      = {"User-Agent": "academic-research/0.1"}

# Authors that carry no identity — OP-authorship is undecidable for these.
NULL_AUTHORS = {"[deleted]", "[removed]", "", None, "AutoModerator"}


def norm(a):
    """Reddit usernames are unique case-insensitively."""
    return a.casefold().strip() if isinstance(a, str) else ""


def fetch_post_authors(ids: list[str]) -> dict[str, str]:
    """Fetch submission authors from Arctic-Shift, resuming from cache."""
    cache = json.loads(AUTHOR_CACHE.read_text()) if AUTHOR_CACHE.exists() else {}
    todo = [i for i in ids if i not in cache]
    print(f"post authors: {len(cache)} cached, {len(todo)} to fetch")

    for start in range(0, len(todo), BATCH):
        batch = todo[start:start + BATCH]
        r = requests.get(ARCTIC_POSTS.format(ids=",".join(batch)),
                         headers=HEADERS, timeout=90)
        if r.status_code != 200:
            print(f"  HTTP {r.status_code} on batch at {start} — stopping fetch",
                  file=sys.stderr)
            break
        for p in r.json().get("data", []):
            cache[p.get("id", "")] = p.get("author", "")
        print(f"  fetched {min(start + BATCH, len(todo))}/{len(todo)}")
        AUTHOR_CACHE.write_text(json.dumps(cache))
        time.sleep(SLEEP)

    AUTHOR_CACHE.write_text(json.dumps(cache))
    return cache


def build_comment_index() -> dict[str, list[dict]]:
    """post_id -> list of {text, author, score} from the locally cached raw fetch."""
    idx = {}
    with open(RAW_JSONL) as f:
        for line in f:
            rec = json.loads(line)
            idx[rec["post_id"]] = [
                {"text": (c.get("body") or "").strip(),
                 "author": c.get("author", ""),
                 "score": c.get("score", 0)}
                for c in rec.get("comments", [])
            ]
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-fetch", action="store_true",
                    help="analyse from cached authors only")
    args = ap.parse_args()

    test_ids = TEST_IDS.read_text().split()
    df = pd.read_parquet(PROCESSED)
    df = df[df["post_id"].isin(set(test_ids))].reset_index(drop=True)
    print(f"test posts: {len(df)}")

    authors = (json.loads(AUTHOR_CACHE.read_text()) if args.no_fetch
               else fetch_post_authors(test_ids))
    comments = build_comment_index()

    rows, unmatched, undecidable_posts = [], 0, 0
    per_post_flags = {}

    for _, r in df.iterrows():
        pid = r["post_id"]
        op = authors.get(pid)
        if norm(op) in {norm(a) for a in NULL_AUTHORS}:
            undecidable_posts += 1
            per_post_flags[pid] = None      # cannot decide
            continue

        clist = comments.get(pid, [])
        by_text = {}
        for c in clist:
            by_text.setdefault(c["text"], c)   # first wins on duplicate text

        n_op = 0
        for i, crit in enumerate(r["human_critiques"]):
            c = by_text.get(crit.strip())
            if c is None:
                unmatched += 1
                continue
            if norm(c["author"]) == norm(op):
                n_op += 1
                rows.append({
                    "post_id": pid,
                    "critique_idx": i,
                    "op_author": op,
                    "comment_score": c["score"],
                    "n_words": len(crit.split()),
                    "post_title": r["post_title"][:120],
                    "critique": crit.replace("\n", " ")[:600],
                })
        per_post_flags[pid] = n_op

    decided = {k: v for k, v in per_post_flags.items() if v is not None}
    n_decided = len(decided)
    posts_with_op = sum(1 for v in decided.values() if v > 0)
    total_critiques = n_decided * 3

    summary = {
        "n_test_posts": len(df),
        "n_posts_decidable": n_decided,
        "n_posts_undecidable_deleted_op": undecidable_posts,
        "n_critiques_decidable": total_critiques,
        "n_critiques_unmatched_in_raw": unmatched,
        "posts_with_at_least_one_op_critique": posts_with_op,
        "pct_posts_affected": round(100 * posts_with_op / n_decided, 2) if n_decided else 0,
        "op_authored_critiques": len(rows),
        "pct_critiques_affected": round(100 * len(rows) / total_critiques, 2) if total_critiques else 0,
        "posts_by_n_op_critiques": {
            str(k): sum(1 for v in decided.values() if v == k) for k in (0, 1, 2, 3)
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)

    print(json.dumps(summary, indent=2))
    print(f"\nwrote {OUT_JSON} and {OUT_CSV} ({len(rows)} flagged critiques)")


if __name__ == "__main__":
    main()
