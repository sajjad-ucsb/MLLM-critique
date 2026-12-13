"""
judge_usefulness.py — GPT-4o-as-judge pairwise usefulness comparison on
the same rows given to human annotators (outputs/annotation/sheet.csv).

Same image, same post title/body, same critique_a/critique_b (still blinded —
GPT never sees a_source/b_source from key.csv), but instead of rating
similarity, GPT picks which critique would be more useful to the photographer.

Usage:
    python src/judges/judge_usefulness.py --output outputs/annotation/judge_usefulness_gpt4o.jsonl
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

# Anthropic is a separate SDK, not an OpenAI-compatible endpoint: different
# client, different message shape, and no `detail: "low"` image knob. Imported
# lazily in _judge_row_anthropic so the OpenAI/Gemini paths keep working if the
# anthropic package is absent.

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
You are evaluating photography critiques on r/photocritique.

A user posted this image with the title: "{title}"{body_section}

Two critiques were written for this post:

Critique A: {critique_a}

Critique B: {critique_b}

Which critique would be more useful to the photographer? Consider:
- Specificity to THIS image (vs. generic advice)
- Whether it offers actionable feedback
- Whether it engages with what's actually visible in the image

Respond in this EXACT format with no other text:
CHOICE: [A/B/Tie]"""

_CHOICE_RE = re.compile(r"^CHOICE:\s*(A|B|Tie)\s*$", re.IGNORECASE | re.MULTILINE)


def _load_image_b64(path: Path) -> str | None:
    if not path.exists():
        log.warning("Image not found: %s", path)
        return None
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _parse_response(text: str) -> str | None:
    m = _CHOICE_RE.search(text)
    if not m:
        return None
    return m.group(1).capitalize() if m.group(1).lower() == "tie" else m.group(1).upper()


def _load_sheet_rows(sheet_path: Path) -> list[dict]:
    with open(sheet_path, newline="") as f:
        return list(csv.DictReader(f))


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

    body_section = f"\n\nPost description: {row['post_body']}" if row["post_body"] else ""
    prompt_text = JUDGE_PROMPT.format(
        title=row["post_title"],
        body_section=body_section,
        critique_a=row["critique_a"],
        critique_b=row["critique_b"],
    )

    async with semaphore:
        if delay > 0:
            await asyncio.sleep(delay)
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
        kwargs = {"model": gpt_model, "messages": messages}
        if _uses_modern_params(gpt_model):
            # gpt-5.x / o-series reject temperature and max_tokens; they take
            # max_completion_tokens and decode at a fixed temperature.
            kwargs["max_completion_tokens"] = args_max_tokens[0]
        else:
            kwargs["temperature"] = 0
            kwargs["max_tokens"] = args_max_tokens[0]
        try:
            response = await client.chat.completions.create(**kwargs)
        except Exception as e:
            log.error("API error row=%s: %s", row_id, e)
            return None

    raw = response.choices[0].message.content or ""
    choice = _parse_response(raw)
    if choice is None:
        log.warning("Parse failed row=%s | raw: %s", row_id, raw[:200])
        return {"row_id": row_id, "status": "refused", "choice": None}

    return {"row_id": row_id, "status": "ok", "choice": choice}


# Judge back-ends. Gemini exposes an OpenAI-compatible endpoint, so a second
# judge from a different vendor needs only a base_url and key swap. Running two
# judges of different lineage is what lets the self-preference explanation for
# the usefulness result be tested rather than assumed.
# Filled from --max-tokens at start-up. Reasoning judges (e.g. Gemini 3.x Pro)
# spend hundreds of hidden tokens before emitting the verdict, so the 20-token
# budget that suffices for GPT-4o yields an empty completion and a false
# "refused".
args_max_tokens = [20]


def _uses_modern_params(model: str) -> bool:
    """gpt-5.x and the o-series use max_completion_tokens and reject temperature."""
    m = model.lower()
    return m.startswith(("gpt-5", "o1", "o3", "o4"))

# Claude bills images by pixel count and has no `detail: "low"` equivalent, so a
# full-resolution r/photocritique upload (median 12 MP here) would cost ~4,800
# image tokens instead of GPT-4o's flat 85, and 7% of the files exceed the 5 MB
# per-image limit outright. Downscaling client-side is therefore required, not an
# optimisation. 768px on the long edge is ~680 tokens and preserves everything a
# judge needs to assess whether a critique engages with what is visible.
ANTHROPIC_MAX_SIDE = 768

# Structured outputs pin the verdict to a three-way enum. Two reasons: it removes
# the free-text parse that "CHOICE: X" needs, and with thinking disabled Claude
# can occasionally leak internal XML into the visible response, which would break
# that parse.
_ANTHROPIC_SCHEMA = {
    "type": "object",
    "properties": {"choice": {"type": "string", "enum": ["A", "B", "Tie"]}},
    "required": ["choice"],
    "additionalProperties": False,
}


def _downscaled_image_b64(path: Path, max_side: int = ANTHROPIC_MAX_SIDE):
    """Return (base64 JPEG, media_type) scaled so the long edge is <= max_side."""
    from io import BytesIO
    from PIL import Image

    if not path.exists():
        log.warning("Image not found: %s", path)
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


async def _judge_row_anthropic(row, images_dir, semaphore, client, model, delay):
    row_id = row["row_id"]
    b64, mime = _downscaled_image_b64(images_dir / row["image_filename"])
    if b64 is None:
        log.warning("Skipping row %s — image missing", row_id)
        return None

    body_section = f"\n\nPost description: {row['post_body']}" if row["post_body"] else ""
    prompt_text = JUDGE_PROMPT.format(
        title=row["post_title"], body_section=body_section,
        critique_a=row["critique_a"], critique_b=row["critique_b"],
    )

    async with semaphore:
        if delay > 0:
            await asyncio.sleep(delay)
        try:
            resp = await client.messages.create(
                model=model,
                max_tokens=args_max_tokens[0],
                # Thinking is ON by default on Opus 5 and counts against
                # max_tokens; left enabled, a small budget is consumed entirely
                # by thinking and returns no verdict. Disabling is accepted at
                # effort "high" or below (400 at xhigh/max).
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
        log.warning("Refusal row=%s", row_id)
        return {"row_id": row_id, "status": "refused", "choice": None}

    raw = next((b.text for b in resp.content if b.type == "text"), "")
    try:
        choice = json.loads(raw)["choice"]
    except (json.JSONDecodeError, KeyError, TypeError):
        choice = _parse_response(raw)
    if choice is None:
        log.warning("Parse failed row=%s | raw: %s", row_id, raw[:200])
        return {"row_id": row_id, "status": "refused", "choice": None}
    return {"row_id": row_id, "status": "ok", "choice": choice}


JUDGE_PROVIDERS = {
    "anthropic": {"key_env": "ANTHROPIC_API_KEY", "base_url": None},
    "openai": {"key_env": "OPENAI_API_KEY", "base_url": None},
    # OpenRouter fronts the same models behind an OpenAI-compatible endpoint and
    # bills per token, so it sidesteps the 250-request daily cap that repeatedly
    # blocked the direct Gemini endpoint mid-run.
    "openrouter": {"key_env": "OPENROUTER_API_KEY",
                   "base_url": "https://openrouter.ai/api/v1"},
    "gemini": {"key_env": "GEMINI_API_KEY",
               "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/"},
}


async def _run(args):
    prov = JUDGE_PROVIDERS[args.provider]
    api_key = os.environ.get(prov["key_env"])
    if not api_key:
        sys.exit(f"{prov['key_env']} not set (needed for provider {args.provider!r}).")
    log.info("judge provider=%s model=%s", args.provider, args.gpt_model)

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
            result = await _judge_row_anthropic(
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
    parser = argparse.ArgumentParser(description="GPT-4o-as-judge pairwise usefulness comparison, same rows as human annotation sheet")
    parser.add_argument("--sheet",      default="outputs/annotation/sheet.csv")
    parser.add_argument("--images-dir", default="outputs/annotation/images", dest="images_dir")
    parser.add_argument("--output",     default="outputs/annotation/judge_usefulness_gpt4o.jsonl")
    parser.add_argument("--max-rows",   type=int, default=None, dest="max_rows",
                        help="Limit number of rows (useful for testing).")
    parser.add_argument("--gpt-model",  default="gpt-4o", dest="gpt_model")
    parser.add_argument("--max-tokens", type=int, default=20, dest="max_tokens",
                        help="Completion budget. Keep 20 for GPT-4o; use ~2000 "
                             "for reasoning judges that think before answering.")
    parser.add_argument("--provider",   default="openai",
                        choices=sorted(JUDGE_PROVIDERS),
                        help="Judge back-end. 'gemini' uses the OpenAI-compatible "
                             "Generative Language endpoint.")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--delay",      type=float, default=5.0,
                        help="Seconds to wait between calls (default: 5.0). "
                             "Only effective with --concurrency 1.")
    args = parser.parse_args()
    args_max_tokens[0] = args.max_tokens
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
