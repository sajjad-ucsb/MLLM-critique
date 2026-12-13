"""
judge_similarity.py — GPT-4o-as-judge similarity rating on the same rows
given to human annotators (outputs/annotation/sheet.csv).

Mirrors the human annotation task exactly: same image, same post title/body,
same critique_a/critique_b (still blinded — GPT never sees a_source/b_source
from key.csv), same 1-5 similarity scale and instructions.

Usage:
    python src/judges/judge_similarity.py --output outputs/annotation/judge_similarity_gpt4o.jsonl
"""

import argparse
import asyncio
import base64
import csv
import json
import logging
import os
import re
import sys
from pathlib import Path

from openai import AsyncOpenAI

LOG_DIR = Path("outputs/logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

COST_PER_CALL_USD = 0.005  # approximate for gpt-4o with image

JUDGE_PROMPT = """\
You are comparing two photography critiques of the same photo, posted on r/photocritique.

A user posted this image with the title: "{title}"{body_section}

Below are two critiques of this photo, labeled A and B.

CRITIQUE A:
{critique_a}

CRITIQUE B:
{critique_b}

Rate how similar Critique A and Critique B are in substance on a 1-5 scale. \
Focus on whether they discuss the same things about the photo — same \
observations, same conclusions, same suggestions. Ignore differences in \
length, style, vocabulary, and formatting.

1 = Completely different. They discuss entirely different aspects, reach \
different conclusions, or would lead the photographer to make different changes.
2 = Mostly different. Some shared observations but most of the content differs.
3 = Half similar. Roughly equal mix of shared and differing observations.
4 = Mostly similar. Most observations and conclusions match; differ on a \
few minor points.
5 = Nearly identical in substance. Same observations, same conclusions, \
same suggestions — even if phrased very differently.

Respond in this EXACT format with no other text:
SCORE: [1-5] - [one sentence explanation]"""

# Leading whitespace and an en/em dash are both common; some models also
# emit the line mid-paragraph, so do not anchor hard to the line start.
_SCORE_RE = re.compile(r"^[\s*#]*SCORE:?\s*\**\s*([1-5])\s*\**\s*[-–—:]+\s*(.+)$",
                       re.IGNORECASE | re.MULTILINE)


def _load_image_b64(path: Path) -> str | None:
    if not path.exists():
        log.warning("Image not found: %s", path)
        return None
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _parse_response(text: str) -> tuple[int, str] | None:
    m = _SCORE_RE.search(text)
    if not m:
        return None
    return int(m.group(1)), m.group(2).strip()


def _load_sheet_rows(sheet_path: Path) -> list[dict]:
    with open(sheet_path, newline="") as f:
        return list(csv.DictReader(f))


def _uses_modern_params(model: str) -> bool:
    """gpt-5.x and the o-series take max_completion_tokens and reject temperature."""
    m = model.lower()
    return m.startswith(("gpt-5", "o1", "o3", "o4"))


def _build_prompt(row: dict) -> str:
    """The similarity prompt for one sheet row; shared by every provider."""
    body_section = f"\n\nPost description: {row['post_body']}" if row["post_body"] else ""
    return JUDGE_PROMPT.format(
        title=row["post_title"],
        body_section=body_section,
        critique_a=row["critique_a"],
        critique_b=row["critique_b"],
    )


JUDGE_PROVIDERS = {
    "openai": {"key_env": "OPENAI_API_KEY", "base_url": None},
    # OpenRouter fronts Gemini and the open-weight models behind an
    # OpenAI-compatible endpoint and bills per token, avoiding the daily request
    # cap that repeatedly interrupted the direct Gemini endpoint.
    "openrouter": {"key_env": "OPENROUTER_API_KEY",
                   "base_url": "https://openrouter.ai/api/v1"},
    "gemini": {"key_env": "GEMINI_API_KEY",
               "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/"},
    "anthropic": {"key_env": "ANTHROPIC_API_KEY", "base_url": None},
}

# Claude bills images by pixel count and has no `detail: "low"` knob, so the
# full-resolution uploads here would cost ~4,800 image tokens each and some
# exceed the 5 MB per-image limit. Downscaling client-side is required.
ANTHROPIC_MAX_SIDE = 768

_ANTHROPIC_SCHEMA = {
    "type": "object",
    "properties": {
        "score": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        "reason": {"type": "string"},
    },
    "required": ["score", "reason"],
    "additionalProperties": False,
}


def _downscaled_image_b64(path: Path, max_side: int = ANTHROPIC_MAX_SIDE):
    from io import BytesIO
    from PIL import Image
    if not path.exists():
        return None, None
    with Image.open(path) as im:
        im = im.convert("RGB")
        scale = max_side / max(im.size)
        if scale < 1:
            im = im.resize((max(1, int(im.width * scale)),
                            max(1, int(im.height * scale))), Image.LANCZOS)
        buf = BytesIO()
        im.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("utf-8"), "image/jpeg"


async def _judge_one_anthropic(row, images_dir, semaphore, client, model, delay):
    row_id = row["row_id"]
    b64, mime = _downscaled_image_b64(images_dir / row["image_filename"])
    if b64 is None:
        return None
    prompt_text = _build_prompt(row)
    async with semaphore:
        if delay > 0:
            await asyncio.sleep(delay)
        try:
            resp = await client.messages.create(
                model=model,
                max_tokens=args_max_tokens[0],
                # Thinking is on by default on Opus 5 and counts against
                # max_tokens; a small budget would be consumed entirely by it.
                thinking={"type": "disabled"},
                output_config={"format": {"type": "json_schema",
                                          "schema": _ANTHROPIC_SCHEMA}},
                messages=[{"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64",
                                                 "media_type": mime, "data": b64}},
                    {"type": "text", "text": prompt_text},
                ]}],
            )
        except Exception as e:
            log.error("API error row=%s: %s", row_id, e)
            return None
    if resp.stop_reason == "refusal":
        return {"row_id": row_id, "status": "refused", "score": None, "reason": None}
    raw = next((b.text for b in resp.content if b.type == "text"), "")
    try:
        d = json.loads(raw)
        return {"row_id": row_id, "status": "ok",
                "score": int(d["score"]), "reason": d.get("reason", "")}
    except Exception:
        parsed = _parse_response(raw)
        if parsed is None:
            log.warning("Parse failed row=%s | raw: %s", row_id, raw[:160])
            return {"row_id": row_id, "status": "refused", "score": None, "reason": None}
        return {"row_id": row_id, "status": "ok", "score": parsed[0], "reason": parsed[1]}


# Filled from --max-tokens at start-up; reasoning judges need headroom because
# hidden reasoning is billed against this limit.
args_max_tokens = [400]


async def _judge_one(
    client: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    row: dict,
    images_dir: Path,
    gpt_model: str,
    delay: float,
) -> dict | None:
    row_id = row["row_id"]
    image_path = images_dir / row["image_filename"]

    b64 = _load_image_b64(image_path)
    if b64 is None:
        log.warning("Skipping row %s — image missing", row_id)
        return None

    ext = image_path.suffix.lower().lstrip(".")
    mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"

    prompt_text = _build_prompt(row)

    async with semaphore:
        if delay > 0:
            await asyncio.sleep(delay)
        try:
            messages = [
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
            ]
            kw = {"model": gpt_model, "messages": messages}
            if _uses_modern_params(gpt_model):
                # reasoning models bill hidden reasoning against this budget, so
                # the 100-token cap that suffices for GPT-4o returns nothing
                kw["max_completion_tokens"] = args_max_tokens[0]
            else:
                kw["temperature"] = 0
                kw["max_tokens"] = args_max_tokens[0]
            response = await client.chat.completions.create(**kw)
        except Exception as e:
            log.error("API error row=%s: %s", row_id, e)
            return None

    raw = response.choices[0].message.content or ""
    parsed = _parse_response(raw)
    if parsed is None:
        log.warning("Parse failed row=%s | raw: %s", row_id, raw[:200])
        return {"row_id": row_id, "status": "refused", "score": None, "explanation": None}

    score, explanation = parsed
    return {"row_id": row_id, "status": "ok", "score": score, "explanation": explanation}


async def _run(args):
    prov = JUDGE_PROVIDERS[args.provider]
    api_key = os.environ.get(prov["key_env"])
    if not api_key:
        sys.exit(f"{prov['key_env']} not set (needed for provider {args.provider!r}).")
    args_max_tokens[0] = args.max_tokens
    log.info("similarity judge provider=%s model=%s", args.provider, args.gpt_model)

    if args.provider == "anthropic":
        from anthropic import AsyncAnthropic
        client = AsyncAnthropic(api_key=api_key)
    else:
        client = AsyncOpenAI(api_key=api_key, base_url=prov["base_url"])
    semaphore = asyncio.Semaphore(args.concurrency)

    sheet_path = Path(args.sheet)
    images_dir = Path(args.images_dir)
    rows = _load_sheet_rows(sheet_path)
    if args.max_rows:
        rows = rows[: args.max_rows]
    log.info("Rows: %d", len(rows))

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    if output_path.exists():
        with open(output_path) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["row_id"])
                except json.JSONDecodeError:
                    pass
    log.info("Already judged: %d", len(done))

    pending = [r for r in rows if r["row_id"] not in done]
    n_pending = len(pending)

    print(f"\nTotal rows  : {len(rows)}")
    print(f"Already done: {len(done)}")
    print(f"To judge    : {n_pending}")
    print(f"Est. cost   : ${n_pending * COST_PER_CALL_USD:.2f}\n")

    if n_pending == 0:
        print("Nothing to do.")
        return

    write_lock = asyncio.Lock()
    n_success = n_refused = n_fail = 0

    async def process(row):
        nonlocal n_success, n_refused, n_fail
        if args.provider == "anthropic":
            result = await _judge_one_anthropic(
                row, images_dir, semaphore, client, args.gpt_model, args.delay)
        else:
            result = await _judge_one(
                client, semaphore, row, images_dir, args.gpt_model, args.delay)
        if result:
            async with write_lock:
                with open(output_path, "a") as f:
                    f.write(json.dumps(result) + "\n")
            if result["status"] == "refused":
                n_refused += 1
            else:
                n_success += 1
        else:
            n_fail += 1
        return result

    tasks = [asyncio.create_task(process(r)) for r in pending]

    from tqdm import tqdm as _tqdm
    with _tqdm(total=n_pending, desc="Judging") as pbar:
        for coro in asyncio.as_completed(tasks):
            await coro
            pbar.update(1)

    print(f"\nDone. Success: {n_success} | Refused: {n_refused} | API errors: {n_fail}")
    print(f"Results saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="GPT-4o-as-judge similarity rating, same rows as human annotation sheet")
    parser.add_argument("--sheet",      default="outputs/annotation/sheet.csv")
    parser.add_argument("--images-dir", default="outputs/annotation/images", dest="images_dir")
    parser.add_argument("--output",     default="outputs/annotation/judge_similarity_gpt4o.jsonl")
    parser.add_argument("--max-rows",   type=int, default=None, dest="max_rows",
                        help="Limit number of rows (useful for testing).")
    parser.add_argument("--gpt-model",  default="gpt-4o", dest="gpt_model")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--provider", default="openai", choices=sorted(JUDGE_PROVIDERS))
    parser.add_argument("--max-tokens", type=int, default=400, dest="max_tokens",
                        help="reasoning judges need headroom; hidden reasoning "
                             "counts against this limit")
    parser.add_argument("--delay",      type=float, default=5.0,
                        help="Seconds to wait between calls (default: 5.0). "
                             "Only effective with --concurrency 1.")
    args = parser.parse_args()
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
