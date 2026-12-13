"""
aspect_judge.py — LLM-as-Judge aspect engagement scoring using GPT-4o.

For each (post, critique) pair, calls GPT-4o with the image and critique and
scores engagement depth on 0–3 per aspect across 7 photographic dimensions.

Usage:
    # Test on 10 posts — model critiques
    python src/behavior/aspect_judge.py \\
        --responses outputs/responses/Qwen2-VL-7B-Instruct_focused.jsonl \\
        --output    outputs/judge/Qwen2-VL-7B-Instruct_focused.jsonl \\
        --max-posts 10

    # Human critiques (reads from parquet, no --responses needed)
    python src/behavior/aspect_judge.py \\
        --human \\
        --output outputs/judge/human.jsonl \\
        --max-posts 200
"""

import argparse
import asyncio
import base64
import json
import logging
import os
import re
import sys
from pathlib import Path

import pandas as pd
from openai import AsyncOpenAI

LOG_DIR  = Path("outputs/logs")
JUDGE_DIR = Path("outputs/judge")
LOG_DIR.mkdir(parents=True, exist_ok=True)
JUDGE_DIR.mkdir(parents=True, exist_ok=True)

ASPECTS = ["composition", "lighting", "color", "exposure", "technique", "mood", "subject"]

COST_PER_CALL_USD = 0.005  # approximate for gpt-4o with image

JUDGE_PROMPT = """\
You are evaluating a photography critique posted on r/photocritique.

A user posted this image with the title: "{title}"{body_section}

The critique below is one comment on this post.

CRITIQUE:
{critique}

For each of the seven aspects below, rate how substantively the critique \
engages with that aspect using this scale:

0 = Not mentioned at all
1 = Surface mention only (names the aspect without specifics, e.g., \
"good composition" or "nice colors")
2 = Specific observation about this image (references visible elements: \
e.g., "the leading line of the railing draws the eye toward the subject")
3 = Specific observation plus actionable insight or detailed analysis \
(e.g., "the leading line works but the subject is placed too centrally; \
moving it to the right intersection would strengthen the composition")

Aspects to score:
- Composition (framing, balance, placement, leading lines)
- Lighting (light direction, quality, shadows, highlights)
- Color (color choices, palette, saturation, color relationships)
- Exposure (brightness, dynamic range, clipping)
- Technique (focus, sharpness, depth of field, camera settings)
- Mood (emotional impact, atmosphere, story)
- Subject (the main subject, framing of subject, subject treatment)

Respond in this EXACT format with no other text:
COMPOSITION: [0/1/2/3] - [one sentence explanation]
LIGHTING: [0/1/2/3] - [one sentence explanation]
COLOR: [0/1/2/3] - [one sentence explanation]
EXPOSURE: [0/1/2/3] - [one sentence explanation]
TECHNIQUE: [0/1/2/3] - [one sentence explanation]
MOOD: [0/1/2/3] - [one sentence explanation]
SUBJECT: [0/1/2/3] - [one sentence explanation]"""

_ASPECT_RE = re.compile(
    r"^(COMPOSITION|LIGHTING|COLOR|EXPOSURE|TECHNIQUE|MOOD|SUBJECT):\s*([0-3])\s*-\s*(.+)$",
    re.IGNORECASE | re.MULTILINE,
)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def _setup_loggers():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    err_handler = logging.FileHandler(LOG_DIR / "judge_errors.log")
    err_handler.setLevel(logging.WARNING)
    err_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(err_handler)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_image_b64(path: str) -> str | None:
    p = Path(path)
    if not p.exists():
        log.warning("Image not found: %s", path)
        return None
    with open(p, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _parse_response(text: str) -> tuple[dict[str, int], dict[str, str]] | None:
    matches = _ASPECT_RE.findall(text)
    if len(matches) < 7:
        return None
    scores, explanations = {}, {}
    for aspect_raw, score_raw, explanation in matches:
        key = aspect_raw.lower()
        scores[key] = int(score_raw)
        explanations[key] = explanation.strip()
    if set(scores.keys()) != set(ASPECTS):
        return None
    return scores, explanations


def _build_work_items(df: pd.DataFrame, args) -> list[dict]:
    """Build list of (post_id, critique_idx, critique_text, ...) dicts."""
    items = []

    if args.human:
        for _, row in df.iterrows():
            crits = list(row["human_critiques"]) if row["human_critiques"] is not None else []
            for idx, c in enumerate(crits):
                if c and str(c).strip():
                    items.append({
                        "post_id":       row["post_id"],
                        "critique_idx":  idx,
                        "critique_text": str(c).strip(),
                        "image_path":    row["image_local_path"],
                        "title":         row["post_title"],
                        "body":          str(row.get("post_body") or "").strip(),
                        "source":        "human",
                    })
    else:
        resp_map: dict[str, list[str]] = {}
        with open(args.responses) as f:
            for line in f:
                d = json.loads(line)
                resp_map[d["post_id"]] = d["critiques"]

        post_lookup = df.set_index("post_id")
        for pid, crits in resp_map.items():
            if pid not in post_lookup.index:
                continue
            row = post_lookup.loc[pid]
            for idx, c in enumerate(crits):
                if c and str(c).strip():
                    items.append({
                        "post_id":       pid,
                        "critique_idx":  idx,
                        "critique_text": str(c).strip(),
                        "image_path":    row["image_local_path"],
                        "title":         row["post_title"],
                        "body":          str(row.get("post_body") or "").strip(),
                        "source":        "model",
                    })

    return items


# ---------------------------------------------------------------------------
# Judge call
# ---------------------------------------------------------------------------

async def _judge_one(
    client: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    item: dict,
    gpt_model: str,
    delay: float = 0.0,
) -> dict | None:
    post_id     = item["post_id"]
    critique_idx = item["critique_idx"]

    b64 = _load_image_b64(item["image_path"])
    if b64 is None:
        log.warning("Skipping %s/%d — image missing", post_id, critique_idx)
        return None

    ext = Path(item["image_path"]).suffix.lower().lstrip(".")
    mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"

    body_section = f"\n\nPost description: {item['body']}" if item["body"] else ""
    prompt_text = JUDGE_PROMPT.format(
        title=item["title"],
        body_section=body_section,
        critique=item["critique_text"],
    )

    async with semaphore:
        if delay > 0:
            await asyncio.sleep(delay)
        try:
            response = await client.chat.completions.create(
                model=gpt_model,
                temperature=0,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{mime};base64,{b64}",
                                    "detail": "low",
                                },
                            },
                            {"type": "text", "text": prompt_text},
                        ],
                    }
                ],
                max_tokens=300,
            )
        except Exception as e:
            log.error("API error post=%s idx=%d: %s", post_id, critique_idx, e)
            return None

    raw = response.choices[0].message.content or ""
    parsed = _parse_response(raw)
    if parsed is None:
        log.warning("Parse failed post=%s idx=%d | raw: %s", post_id, critique_idx, raw[:200])
        # save a refused record so this item is not retried on future runs
        return {
            "post_id":       post_id,
            "critique_idx":  critique_idx,
            "critique_text": item["critique_text"],
            "source":        item["source"],
            "status":        "refused",
            "scores":        None,
            "explanations":  None,
        }

    scores, explanations = parsed
    return {
        "post_id":       post_id,
        "critique_idx":  critique_idx,
        "critique_text": item["critique_text"],
        "source":        item["source"],
        "status":        "ok",
        "scores":        scores,
        "explanations":  explanations,
    }


# ---------------------------------------------------------------------------
# Main async runner
# ---------------------------------------------------------------------------

async def _run(args):
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        sys.exit("OPENAI_API_KEY not set.")

    client    = AsyncOpenAI(api_key=api_key)
    semaphore = asyncio.Semaphore(10)

    # load dataset
    df = pd.read_parquet(args.parquet)
    if args.post_ids:
        wanted = set(Path(args.post_ids).read_text().splitlines())
        df = df[df["post_id"].isin(wanted)].reset_index(drop=True)
    else:
        test_ids = set(Path(args.test_ids).read_text().splitlines())
        df = df[df["post_id"].isin(test_ids)].reset_index(drop=True)
        if args.max_posts:
            df = df.head(args.max_posts)
    log.info("Posts: %d", len(df))

    # build all work items
    items = _build_work_items(df, args)

    # load already-done (post_id, critique_idx) pairs for caching
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    done: set[tuple[str, int]] = set()
    if output_path.exists():
        with open(output_path) as f:
            for line in f:
                try:
                    d = json.loads(line)
                    done.add((d["post_id"], d["critique_idx"]))
                except json.JSONDecodeError:
                    pass
    log.info("Already judged: %d", len(done))

    pending = [it for it in items if (it["post_id"], it["critique_idx"]) not in done]
    n_pending = len(pending)

    print(f"\nTotal items : {len(items)}")
    print(f"Already done: {len(done)}")
    print(f"To judge    : {n_pending}")
    print(f"Est. cost   : ${n_pending * COST_PER_CALL_USD:.2f}\n")

    if n_pending == 0:
        print("Nothing to do.")
        return

    # open output file in append mode — each result written immediately
    write_lock = asyncio.Lock()
    n_success = 0
    n_refused = 0
    n_fail    = 0

    async def process(item):
        nonlocal n_success, n_refused, n_fail
        result = await _judge_one(client, semaphore, item, args.gpt_model, args.delay)
        if result:
            async with write_lock:
                with open(output_path, "a") as f:
                    f.write(json.dumps(result) + "\n")
            if result.get("status") == "refused":
                n_refused += 1
            else:
                n_success += 1
        else:
            n_fail += 1
        return result

    tasks = [asyncio.create_task(process(it)) for it in pending]

    # tqdm progress via as_completed
    from tqdm import tqdm as _tqdm
    with _tqdm(total=n_pending, desc="Judging") as pbar:
        for coro in asyncio.as_completed(tasks):
            await coro
            pbar.update(1)

    print(f"\nDone. Success: {n_success} | Refused: {n_refused} | API errors: {n_fail}")
    print(f"Results saved to {output_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    _setup_loggers()
    parser = argparse.ArgumentParser(description="GPT-4o LLM-as-Judge for photo critique aspects")
    parser.add_argument("--parquet",   default="data/processed/rpcd_filtered_op_clean.parquet")
    parser.add_argument("--test-ids",  default="data/splits/test_ids_op_clean.txt", dest="test_ids")
    parser.add_argument("--post-ids",  default=None, dest="post_ids",
                        help="Path to file with specific post IDs to judge (one per line). "
                             "Overrides --max-posts.")
    parser.add_argument("--responses", default=None,
                        help="Model JSONL file. Omit when using --human.")
    parser.add_argument("--human",     action="store_true",
                        help="Judge human critiques from parquet instead of model responses.")
    parser.add_argument("--output",    required=True,
                        help="Output JSONL path (e.g. outputs/judge/human.jsonl)")
    parser.add_argument("--max-posts", type=int, default=None, dest="max_posts",
                        help="Limit number of posts (useful for testing).")
    parser.add_argument("--gpt-model", default="gpt-4o", dest="gpt_model",
                        help="OpenAI model to use (default: gpt-4o).")
    parser.add_argument("--concurrency", type=int, default=1,
                        help="Max parallel API calls (default: 1).")
    parser.add_argument("--delay", type=float, default=5.0,
                        help="Seconds to wait between calls (default: 5.0). "
                             "Only effective with --concurrency 1.")
    args = parser.parse_args()

    if not args.human and not args.responses:
        parser.error("Provide --responses for model critiques or --human for human critiques.")

    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
