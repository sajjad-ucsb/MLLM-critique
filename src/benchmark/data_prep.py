"""
data_prep.py — Download and filter RPCD using PullPush (no credentials needed).

PullPush (api.pullpush.io) is a community-run archive of Reddit with the same
API shape as the original Pushshift. No auth required.

Steps (run in order):
    python src/benchmark/data_prep.py --step fetch    # fetch posts+comments for test IDs → raw JSON
    python src/benchmark/data_prep.py --step filter   # apply quality filters → parquet
    python src/benchmark/data_prep.py --step verify   # HEAD-check image URLs, write test_ids.txt
    python src/benchmark/data_prep.py --step stats    # print dataset statistics

All steps are resumable — already-fetched posts are skipped.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_DIR = Path("outputs/logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_DIR / "data_prep.log"),
    ],
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
RAW_DIR      = Path("data/raw")
PROCESSED    = Path("data/processed/rpcd_filtered.parquet")
SPLITS_DIR   = Path("data/splits")
TEST_IDS_CSV = Path("data/raw/Aestheval/aestheval/data/reddit/test_ids.csv")
RAW_JSONL    = RAW_DIR / "rpcd_raw_test.jsonl"

PULLPUSH_SUBMISSION = "https://api.pullpush.io/reddit/search/submission/?ids={ids}"
PULLPUSH_COMMENT    = "https://api.pullpush.io/reddit/search/comment/?link_id={post_id}&limit=100"

BATCH_SIZE   = 20      # IDs per PullPush submission request
RATE_SLEEP   = 1.5     # seconds between requests
MAX_RETRIES  = 3

BOT_STRINGS = [
    "[deleted]", "[removed]",
    "I am a bot", "AutoModerator",
    "Your post has been marked as abandoned",
]

MIN_COMMENT_WORDS  = 5
MIN_POST_WORDS     = 10
TOP_K              = 3


# ---------------------------------------------------------------------------
# HTTP helper
# ---------------------------------------------------------------------------

def get_json(url: str, retries: int = MAX_RETRIES) -> dict | None:
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=30)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 429:
                wait = 30 * (attempt + 1)
                log.warning("Rate limited — sleeping %ds", wait)
                time.sleep(wait)
            else:
                log.warning("HTTP %d for %s", r.status_code, url[:80])
                time.sleep(RATE_SLEEP * 2)
        except Exception as e:
            log.warning("Request error (attempt %d/%d): %s", attempt + 1, retries, e)
            time.sleep(RATE_SLEEP * 2)
    return None


# ---------------------------------------------------------------------------
# Step 1: fetch
# ---------------------------------------------------------------------------

def is_bot_text(text: str) -> bool:
    if not isinstance(text, str):
        return True
    return any(s in text for s in BOT_STRINGS)


def fetch_posts(ids: list[str]) -> list[dict]:
    """Fetch submission metadata for a batch of IDs via PullPush."""
    url = PULLPUSH_SUBMISSION.format(ids=",".join(ids))
    data = get_json(url)
    if data is None:
        return []
    return data.get("data", [])


def fetch_comments(post_id: str) -> list[dict]:
    """Fetch first-level comments for a submission via PullPush."""
    url = PULLPUSH_COMMENT.format(post_id=post_id)
    data = get_json(url)
    if data is None:
        return []
    raw = data.get("data", [])
    # Keep only first-level comments (parent_id starts with t3_)
    return [c for c in raw if str(c.get("parent_id", "")).startswith("t3_")]


def step_fetch():
    """Download posts and their comments for all test IDs, save to JSONL."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    ids = pd.read_csv(TEST_IDS_CSV, header=None, names=["id"])["id"].tolist()
    log.info("Total test IDs: %d", len(ids))

    # Resume: skip already-fetched IDs
    done = set()
    if RAW_JSONL.exists():
        with open(RAW_JSONL) as f:
            for line in f:
                rec = json.loads(line)
                done.add(rec["post_id"])
        log.info("Resuming: %d already fetched", len(done))

    todo = [i for i in ids if i not in done]
    log.info("Fetching %d remaining posts", len(todo))

    with open(RAW_JSONL, "a") as fout:
        for start in tqdm(range(0, len(todo), BATCH_SIZE), desc="Fetching submissions"):
            batch = todo[start : start + BATCH_SIZE]
            posts = fetch_posts(batch)
            time.sleep(RATE_SLEEP)

            for post in posts:
                pid = post.get("id", "")
                if not pid:
                    continue

                comments = fetch_comments(pid)
                time.sleep(RATE_SLEEP)

                record = {
                    "post_id":    pid,
                    "title":      post.get("title", ""),
                    "selftext":   post.get("selftext", ""),
                    "url":        post.get("url", ""),
                    "score":      post.get("score", 0),
                    "num_comments": post.get("num_comments", 0),
                    "created_utc": post.get("created_utc", 0),
                    "comments": [
                        {
                            "id":     c.get("id", ""),
                            "body":   c.get("body", ""),
                            "score":  c.get("score", 0),
                            "author": c.get("author", ""),
                        }
                        for c in comments
                    ],
                }
                fout.write(json.dumps(record) + "\n")

            fout.flush()

    log.info("Fetch complete. Raw JSONL: %s", RAW_JSONL)


# ---------------------------------------------------------------------------
# Step 2: filter
# ---------------------------------------------------------------------------

def is_image_url(url: str) -> bool:
    if not isinstance(url, str):
        return False
    lowered = url.lower()
    # Accept i.redd.it, imgur, and direct image extensions
    image_hosts = ["i.redd.it", "i.imgur.com", "imgur.com/"]
    image_exts  = [".jpg", ".jpeg", ".png", ".gif", ".webp"]
    has_host = any(h in lowered for h in image_hosts)
    has_ext  = any(lowered.endswith(e) for e in image_exts)
    return has_host or has_ext


def clean_comment(body: str) -> str | None:
    """Return cleaned comment text, or None if it should be dropped."""
    if not isinstance(body, str):
        return None
    if is_bot_text(body):
        return None
    text = body.strip()
    if len(text.split()) < MIN_COMMENT_WORDS:
        return None
    return text


def step_filter():
    """Apply quality filters and build rpcd_filtered.parquet."""
    if not RAW_JSONL.exists():
        log.error("Raw JSONL not found — run --step fetch first.")
        sys.exit(1)

    with open(RAW_JSONL) as f:
        raw_records = [json.loads(l) for l in f]
    log.info("Loaded %d raw records", len(raw_records))

    stats = {
        "loaded":           len(raw_records),
        "no_image_url":     0,
        "deleted_post":     0,
        "short_post":       0,
        "too_few_comments": 0,
        "passed":           0,
    }

    rows = []
    for rec in raw_records:
        # Image URL check
        if not is_image_url(rec.get("url", "")):
            stats["no_image_url"] += 1
            continue

        # Deleted / removed post body
        selftext = rec.get("selftext", "") or ""
        if selftext in ("[deleted]", "[removed]"):
            selftext = ""

        title = rec.get("title", "") or ""
        full_text = f"{title} {selftext}".strip()
        if len(full_text.split()) < MIN_POST_WORDS:
            stats["short_post"] += 1
            continue

        # Filter and sort comments
        good_comments = []
        for c in rec.get("comments", []):
            cleaned = clean_comment(c.get("body", ""))
            if cleaned:
                good_comments.append({"text": cleaned, "score": c.get("score", 0)})

        # Top-3 by upvote score — need at least 3 qualifying comments
        top_k = sorted(good_comments, key=lambda x: x["score"], reverse=True)[:TOP_K]
        if len(top_k) < TOP_K:
            stats["too_few_comments"] += 1
            continue

        stats["passed"] += 1
        rows.append({
            "post_id":          rec["post_id"],
            "post_title":       title,
            "post_body":        selftext,
            "image_url":        rec["url"],
            "image_local_path": "",
            "human_critiques":  [c["text"] for c in top_k],
            "comment_count":    len(good_comments),
        })

    log.info("Filter stats:")
    for k, v in stats.items():
        log.info("  %-22s %d", k, v)

    PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_parquet(PROCESSED, index=False)
    log.info("Saved %d posts to %s", len(df), PROCESSED)


# ---------------------------------------------------------------------------
# Step 3: verify image URLs + write test_ids.txt
# ---------------------------------------------------------------------------

def head_ok(url: str, timeout: int = 10) -> bool:
    try:
        r = requests.head(url, timeout=timeout, allow_redirects=True)
        ct = r.headers.get("content-type", "")
        return r.status_code == 200 and "image" in ct
    except Exception:
        return False


def step_verify(target: int = 1000):
    """HEAD-check image URLs; write test_ids.txt with first `target` valid posts."""
    if not PROCESSED.exists():
        log.error("Parquet not found — run --step filter first.")
        sys.exit(1)

    df = pd.read_parquet(PROCESSED)
    log.info("Candidate posts after filter: %d", len(df))

    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    valid_ids = []
    checked = 0
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Verifying images"):
        checked += 1
        if head_ok(row["image_url"]):
            valid_ids.append(row["post_id"])
        if len(valid_ids) >= target:
            break

    log.info("Checked %d candidates to find %d valid images (decay=%.1f%%)",
             checked, len(valid_ids), 100 * (1 - len(valid_ids) / checked))

    if len(valid_ids) < 800:
        log.warning("WARNING: only %d valid posts — below 800 threshold.", len(valid_ids))

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    (SPLITS_DIR / "test_ids.txt").write_text("\n".join(valid_ids))
    log.info("Saved %d test IDs to %s", len(valid_ids), SPLITS_DIR / "test_ids.txt")


# ---------------------------------------------------------------------------
# Step 4: download images
# ---------------------------------------------------------------------------

IMAGES_DIR = RAW_DIR / "images"


def download_image(post_id: str, url: str, timeout: int = 20) -> Path | None:
    """Download image to data/raw/images/{post_id}.jpg. Returns path or None on failure."""
    dest = IMAGES_DIR / f"{post_id}.jpg"
    if dest.exists():
        return dest
    try:
        r = requests.get(url, timeout=timeout, stream=True)
        if r.status_code != 200:
            return None
        ct = r.headers.get("content-type", "")
        if "image" not in ct:
            return None
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=65536):
                f.write(chunk)
        return dest
    except Exception as e:
        log.warning("Failed to download %s: %s", post_id, e)
        return None


def step_download():
    """Download images for all test IDs to data/raw/images/."""
    test_ids_path = SPLITS_DIR / "test_ids.txt"
    if not test_ids_path.exists():
        log.error("test_ids.txt not found — run --step verify first.")
        sys.exit(1)
    if not PROCESSED.exists():
        log.error("Parquet not found — run --step filter first.")
        sys.exit(1)

    test_ids = set(test_ids_path.read_text().splitlines())
    df = pd.read_parquet(PROCESSED)
    df = df[df["post_id"].isin(test_ids)].reset_index(drop=True)
    log.info("Downloading images for %d test posts", len(df))

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    ok, fail = 0, 0
    local_paths = {}
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Downloading images"):
        path = download_image(row["post_id"], row["image_url"])
        if path:
            ok += 1
            local_paths[row["post_id"]] = str(path)
        else:
            fail += 1

    log.info("Downloaded: %d  Failed: %d", ok, fail)

    # Write image paths back into parquet
    df["image_local_path"] = df["post_id"].map(local_paths).fillna("")
    full_df = pd.read_parquet(PROCESSED)
    full_df.loc[full_df["post_id"].isin(df["post_id"]), "image_local_path"] = \
        full_df["post_id"].map(local_paths).fillna("")
    full_df.to_parquet(PROCESSED, index=False)
    log.info("Updated image_local_path in parquet.")


# ---------------------------------------------------------------------------
# Step 5: stats
# ---------------------------------------------------------------------------

def step_stats():
    """Print dataset statistics."""
    if not PROCESSED.exists():
        log.error("Parquet not found — run --step filter first.")
        sys.exit(1)

    df = pd.read_parquet(PROCESSED)
    print(f"\n{'='*50}")
    print(f"  RPCD Filtered Dataset Stats")
    print(f"{'='*50}")
    print(f"  Total posts          : {len(df):,}")
    print(f"  Comment count — mean : {df['comment_count'].mean():.1f}")
    print(f"  Comment count — median: {df['comment_count'].median():.0f}")
    print(f"  Comment count — max  : {df['comment_count'].max()}")
    print(f"  Avg critique length (words):")
    avg_len = df["human_critiques"].apply(
        lambda cs: sum(len(c.split()) for c in cs) / len(cs)
    ).mean()
    print(f"    {avg_len:.1f} words per critique")
    print(f"  Image URL hosts:")
    hosts = df["image_url"].str.extract(r"https?://([^/]+)")[0].value_counts()
    for host, cnt in hosts.items():
        print(f"    {host:30s} {cnt:,}")
    print(f"{'='*50}\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", choices=["fetch", "filter", "verify", "download", "stats"],
                        required=True)
    parser.add_argument("--target", type=int, default=1000,
                        help="Target number of verified test posts (default: 1000)")
    args = parser.parse_args()

    if args.step == "fetch":
        step_fetch()
    elif args.step == "filter":
        step_filter()
    elif args.step == "verify":
        step_verify(target=args.target)
    elif args.step == "download":
        step_download()
    elif args.step == "stats":
        step_stats()


if __name__ == "__main__":
    main()
