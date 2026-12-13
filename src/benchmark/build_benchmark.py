"""
build_benchmark.py — Rebuild the benchmark with OP-authored comments
excluded from the human-reference pool.

Human annotators found that some `human_critiques` were written by the image's
own poster (context notes, EXIF dumps, thanks) rather than by a third-party
critic. `data_prep.py::step_filter` never checked authorship, so an OP top-level
comment could be selected as a "human reference".

This script re-runs the original selection with one extra predicate — the
comment author must not be the submitter — and keeps only posts that still
yield three references. Reference count is held at exactly three because a
variable count biases the max-mapping and the leave-one-out ceiling
asymmetrically (see src/evaluation/ref_count_bias.py).

Posts whose OP account is deleted are excluded: authorship is undecidable
there, so they cannot be certified clean.

Model generations are unaffected — prompts condition only on title, body and
image — so only evaluation needs re-running, not generation.

    python src/benchmark/build_benchmark.py

Outputs:
    data/processed/rpcd_filtered_op_clean.parquet
    data/splits/test_ids_op_clean.txt
    outputs/results/op_clean_build_report.json
"""

import json
import re
from pathlib import Path

import pandas as pd

RAW_JSONL    = Path("data/raw/rpcd_raw_test.jsonl")
PROCESSED    = Path("data/processed/rpcd_filtered.parquet")
TEST_IDS     = Path("data/splits/test_ids.txt")
AUTHOR_CACHE = Path("data/raw/post_authors.json")

OUT_PARQUET  = Path("data/processed/rpcd_filtered_op_clean.parquet")
OUT_IDS      = Path("data/splits/test_ids_op_clean.txt")
OUT_REPORT   = Path("outputs/results/op_clean_build_report.json")

# identical to data_prep.py::step_filter
BOT_STRINGS = ["[deleted]", "[removed]", "I am a bot", "AutoModerator",
               "Your post has been marked as abandoned"]
MIN_COMMENT_WORDS = 5
TOP_K = 3

NULL_AUTHORS = {"[deleted]", "[removed]", "", "automoderator"}

# Moderator removal/warning notices. data_prep.py's BOT_STRINGS only catches
# literal "AutoModerator" / "I am a bot" / the abandoned-post message, so
# human-moderator notices survived into the reference set. These patterns were
# validated at 100% precision (8/8 true positives, 0 false positives) against
# the 3,699 references of the OP-clean set — deliberately narrow, so a genuine
# critique that merely mentions a subreddit rule is not caught.
MOD_PATTERNS = [
    r"thank(s| you)( so much)? for (your |the )?submission",
    r"(your|this) post has been removed",
    r"has been removed for (violating|the following)",
    r"does not comply with our rules",
    r"violates the following rule",
    r"please review the rules",
    r"please be mindful of rule",
    r"going to leave this post up",
    r"please resubmit",
    r"this action was performed automatically",
    r"i am a bot",
    r"contact the moderators",
]
MOD_RE = re.compile("|".join(MOD_PATTERNS), re.I)


def norm(a):
    return a.casefold().strip() if isinstance(a, str) else ""


def clean_comment(body):
    if not isinstance(body, str) or any(s in body for s in BOT_STRINGS):
        return None
    if MOD_RE.search(body):
        return None
    t = body.strip()
    return t if len(t.split()) >= MIN_COMMENT_WORDS else None


def main():
    test_ids = set(TEST_IDS.read_text().split())
    authors  = json.loads(AUTHOR_CACHE.read_text())

    df = pd.read_parquet(PROCESSED)
    df = df[df.post_id.isin(test_ids)].reset_index(drop=True)

    raw = {}
    with open(RAW_JSONL) as f:
        for line in f:
            r = json.loads(line)
            if r["post_id"] in test_ids:
                raw[r["post_id"]] = r.get("comments", [])

    rows = []
    stats = {"input_posts": len(df), "excluded_undecidable_op": 0,
             "excluded_too_few_nonop": 0, "kept": 0,
             "kept_unchanged": 0, "kept_refilled": 0}

    for _, r in df.iterrows():
        pid = r["post_id"]
        op = norm(authors.get(pid, ""))

        if op in NULL_AUTHORS:
            stats["excluded_undecidable_op"] += 1
            continue

        # rebuild the qualifying pool exactly as data_prep did, minus OP
        pool = []
        for c in raw.get(pid, []):
            t = clean_comment(c.get("body", ""))
            if t and norm(c.get("author", "")) != op:
                pool.append({"text": t, "score": c.get("score", 0),
                             "author": c.get("author", "")})

        # de-duplicate identical comment bodies (the same text occasionally
        # appears under two comment ids); keep the highest-scored instance,
        # otherwise a post can carry fewer than three *distinct* references
        pool = sorted(pool, key=lambda x: x["score"], reverse=True)
        seen, deduped = set(), []
        for c in pool:
            if c["text"] not in seen:
                seen.add(c["text"])
                deduped.append(c)
        pool = deduped

        # stable sort by score, same as data_prep
        top = sorted(pool, key=lambda x: x["score"], reverse=True)[:TOP_K]
        if len(top) < TOP_K:
            stats["excluded_too_few_nonop"] += 1
            continue

        new_refs = [c["text"] for c in top]
        changed = new_refs != list(r["human_critiques"])
        stats["kept"] += 1
        stats["kept_refilled" if changed else "kept_unchanged"] += 1

        rows.append({
            "post_id":            pid,
            "post_title":         r["post_title"],
            "post_body":          r["post_body"],
            "image_url":          r["image_url"],
            "image_local_path":   r["image_local_path"],
            "human_critiques":    new_refs,
            "comment_count":      r["comment_count"],      # original pool size
            "comment_count_nonop": len(pool),
            "refs_changed":       changed,
            "op_author":          authors.get(pid, ""),
        })

    out = pd.DataFrame(rows)

    # ---- integrity checks -------------------------------------------------
    checks = {
        "all_have_3_refs":     bool((out.human_critiques.apply(len) == 3).all()),
        "no_empty_refs":       bool(out.human_critiques.apply(
                                   lambda cs: all(c.strip() for c in cs)).all()),
        "no_duplicate_refs":   bool(out.human_critiques.apply(
                                   lambda cs: len(set(cs)) == 3).all()),
        "unique_post_ids":     bool(out.post_id.is_unique),
        "all_images_present":  bool(out.image_local_path.apply(
                                   lambda p: bool(p) and Path(p).exists()).all()),
        "subset_of_original":  bool(set(out.post_id) <= test_ids),
    }

    # verify no surviving reference is OP-authored
    op_leak = 0
    for _, r in out.iterrows():
        op = norm(r["op_author"])
        by_text = {}
        for c in raw.get(r["post_id"], []):
            t = clean_comment(c.get("body", ""))
            if t:
                by_text.setdefault(t, norm(c.get("author", "")))
        op_leak += sum(1 for c in r["human_critiques"] if by_text.get(c.strip()) == op)
    checks["op_authored_refs_remaining"] = op_leak
    checks["mod_notice_refs_remaining"] = int(out.human_critiques.apply(
        lambda cs: sum(1 for c in cs if MOD_RE.search(c))).sum())

    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    OUT_IDS.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)

    out.to_parquet(OUT_PARQUET, index=False)
    OUT_IDS.write_text("\n".join(out.post_id.tolist()))

    report = {"stats": stats, "checks": checks,
              "output_parquet": str(OUT_PARQUET), "output_ids": str(OUT_IDS),
              "n_posts": len(out)}
    OUT_REPORT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
