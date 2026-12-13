"""
generate_api.py — Critique generation for API-served MLLMs (OpenAI-compatible).

Used for the larger models in the paper: Qwen3.5-397B-A17B and Gemma-4-31B
(served by the National Research Platform, NRP), Kimi-K2.6 (OpenRouter) and
GPT-5.5 (OpenAI). Any OpenAI-compatible endpoint can be added to PROVIDERS.

Mirrors src/generation/generate_local.py exactly: same prompt templates, same conditions, same
decoding settings (temperature 0.5, top_p 0.9), same three-critiques-per-post
protocol, and the same output format, so responses drop straight into
src/evaluation/score.py without changes.

Two deliberate differences from the local models, both worth reporting:
  * Reasoning traces are disabled (chat_template_kwargs.enable_thinking=False).
    None of the five local models do explicit reasoning, so leaving it on would
    compare different inference regimes — and it costs ~4x the latency.
  * Images are downscaled to a 1344px long edge before upload — the same
    MAX_IMAGE_SIZE cap src/generation/generate_local.py applies before handing images to the
    local processors. This matters: Qwen3.5-VL consumes every pixel it is given
    (155 / 413 / 1205 visual tokens at a 448 / 768 / 1344 px edge), so a smaller
    cap would quietly starve it of detail relative to the local baselines.
    Gemma-4 normalises to a fixed ~290-token budget and is insensitive.

Credentials come from the provider's environment variable (NRP_API_KEY,
OPENROUTER_API_KEY or OPENAI_API_KEY). NRP_BASE_URL overrides the NRP endpoint.

    export NRP_API_KEY=...
    python src/generation/generate_api.py --model qwen3 --condition focused
    python src/generation/generate_api.py --model gemma --condition matched60 --concurrency 8

Resumable: post_ids already present in the output file are skipped.
"""

import argparse
import asyncio
import base64
import io
import json
import logging
import os
import re
import sys
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

LOG_DIR = Path("outputs/logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout),
              logging.FileHandler(LOG_DIR / "generate_api.log")],
)
log = logging.getLogger(__name__)

RESPONSES_DIR = Path("outputs/responses")

# Provider routing. NRP serves open-weight models behind an OpenAI-compatible
# gateway; OpenAI itself is the same client with a different base URL and key.
# Two behavioural differences matter:
#   * enable_thinking is an NRP/vLLM chat-template flag — OpenAI rejects unknown
#     extra_body keys, so it is only sent to NRP.
#   * OpenAI charges by image detail level and defaults to a low-resolution
#     encoding; "high" is required for parity with the 1344px local pipeline.
PROVIDERS = {
    "nrp": {
        "base_url": os.environ.get("NRP_BASE_URL", "https://ellm.nrp-nautilus.io/v1"),
        "key_env": "NRP_API_KEY",
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        "image_detail": None,
    },
    # OpenRouter fronts open-weight models behind the same OpenAI-compatible
    # interface. It bills per token rather than imposing a daily request cap,
    # which is what makes a full eight-condition run practical here.
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "key_env": "OPENROUTER_API_KEY",
        "extra_body": None,
        "image_detail": "high",
    },
    "openai": {
        "base_url": os.environ.get("OPENAI_BASE_URL") or None,
        "key_env": "OPENAI_API_KEY",
        "extra_body": None,
        "image_detail": "high",
    },
}

# decoding settings copied from src/generation/generate_local.py so the comparison is like-for-like
TEMPERATURE = 0.5
TOP_P = 0.9
SEED = 42
N_CRITIQUES = 3

# Where the endpoint's model id differs from the CLI alias.
ENDPOINT_NAMES = {"kimi": "moonshotai/kimi-k2.6"}

# alias -> (provider, output filename stem). The alias is what the endpoint expects.
MODEL_STEMS = {
    "qwen3":           ("nrp",    "Qwen3.5-397B-A17B"),
    "qwen3-small":     ("nrp",    "Qwen3.6-27B"),
    "gemma":           ("nrp",    "Gemma-4-31B"),
    "gemma4-12b":      ("nrp",    "Gemma-4-12B"),
    "gemma-small-e4b": ("nrp",    "Gemma-4-E4B"),
    "gpt-4o":          ("openai", "GPT-4o"),
    "gpt-5.5":         ("openai", "GPT-5.5"),
    "kimi":            ("openrouter", "Kimi-K2.6"),
}


def _uses_modern_params(model: str) -> bool:
    """gpt-5.x / o-series take max_completion_tokens and reject temperature."""
    m = model.lower()
    return m.startswith(("gpt-5", "o1", "o3", "o4"))

# token budgets mirror MAX_NEW_TOKENS_* in src/generation/generate_local.py
MAX_TOKENS = {
    "initial": 512, "short": 200, "focused": 200, "bare": 512,
    "natural": 600, "3in1": 600, "matched60": 160, "matched45": 130,
}

# conditions that ask for all three critiques in a single response
MULTI = {"natural", "3in1"}


def build_prompt(condition: str, title: str, body: str) -> str:
    from src.generation.prompts import (format_initial, format_initial_short,
                             format_initial_focused, format_initial_natural,
                             format_initial_3in1, format_initial_bare,
                             format_initial_matched60, format_initial_matched45)
    fns = {
        "initial": format_initial, "short": format_initial_short,
        "focused": format_initial_focused, "natural": format_initial_natural,
        "3in1": format_initial_3in1, "bare": format_initial_bare,
        "matched60": format_initial_matched60, "matched45": format_initial_matched45,
    }
    return fns[condition](title, body)


def parse_three(text: str) -> list[str]:
    """Same splitting rule as src/generation/generate_local.py::_parse_three_critiques."""
    parts = re.split(r"\*{0,2}Critique\s+[123][:\.]?\*{0,2}\s*", text, flags=re.IGNORECASE)
    parts = [re.sub(r"^\*+\s*", "", p).strip() for p in parts]
    parts = [p for p in parts if len(p.split()) >= 3]
    if len(parts) < 3:                      # fall back to a numbered list
        alt = re.split(r"(?:^|\n)\s*[123][\.:\)]\s*", text)
        alt = [p.strip() for p in alt if len(p.split()) >= 3]
        if len(alt) >= len(parts):
            parts = alt
    while len(parts) < 3:
        parts.append(parts[-1] if parts else "")
    return parts[:3]


def derangement(items: list, seed: int = SEED) -> list:
    """Permutation with no fixed point — same rule in every grounding run (seed 42)."""
    import random as _random
    rng = _random.Random(seed)
    out = list(items)
    for _ in range(1000):
        rng.shuffle(out)
        if all(a != b for a, b in zip(items, out)):
            return out
    return items[1:] + items[:1]


def encode_image(path: str, max_edge: int) -> str:
    im = Image.open(path).convert("RGB")
    im.thumbnail((max_edge, max_edge))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


class RatePacer:
    """
    Spaces request starts to stay under a provider's tokens-per-minute cap.

    OpenAI enforces TPM, not RPM, and a high-detail image is ~1.1k input tokens,
    so a 30k TPM tier allows only ~23 calls/min. Without pacing the retries all
    collide with the same limit and calls are dropped with empty text — which is
    silently written to the output file. Pacing is far safer than back-off alone.
    """

    def __init__(self, rpm: float):
        self.interval = 60.0 / rpm if rpm and rpm > 0 else 0.0
        self._lock = asyncio.Lock()
        self._next = 0.0

    async def wait(self):
        if not self.interval:
            return
        async with self._lock:
            now = asyncio.get_event_loop().time()
            start = max(now, self._next)
            self._next = start + self.interval
            delay = start - now
        if delay > 0:
            await asyncio.sleep(delay)


async def call_model(client, model, prompt, b64, max_tokens, seed,
                     extra_body=None, image_detail=None, retries=8,
                     pacer=None):
    """One chat completion. Returns (text, served_model)."""
    content = [{"type": "text", "text": prompt}]
    if b64 is not None:
        image_url = {"url": f"data:image/jpeg;base64,{b64}"}
        if image_detail:
            image_url["detail"] = image_detail
        content.append({"type": "image_url", "image_url": image_url})
    for attempt in range(retries):
        if pacer is not None:
            await pacer.wait()
        try:
            kw = {"model": model, "messages": [{"role": "user", "content": content}]}
            if _uses_modern_params(model):
                # these models decode at a fixed temperature and bill hidden
                # reasoning tokens against the completion budget
                kw["max_completion_tokens"] = max_tokens
            else:
                kw.update(max_tokens=max_tokens, temperature=TEMPERATURE,
                          top_p=TOP_P, seed=seed)
            if extra_body:
                kw["extra_body"] = extra_body
            r = await client.chat.completions.create(**kw)
            return (r.choices[0].message.content or "").strip(), (r.model or model)
        except Exception as e:
            is_rate = "429" in repr(e) or "RateLimit" in type(e).__name__
            wait = min(2 ** attempt * (4 if is_rate else 1), 90)
            if attempt == retries - 1:
                log.error("giving up after %d attempts: %s", retries, repr(e)[:200])
                return "", model
            await asyncio.sleep(wait)
    return "", model


async def run(args):
    from openai import AsyncOpenAI

    provider_name, stem = MODEL_STEMS[args.model]
    endpoint_model = ENDPOINT_NAMES.get(args.model, args.model)
    prov = PROVIDERS[provider_name]
    key = os.environ.get(prov["key_env"])
    if not key:
        log.error("%s is not set (needed for provider %r)",
                  prov["key_env"], provider_name)
        sys.exit(1)
    log.info("provider=%s base_url=%s image_detail=%s",
             provider_name, prov["base_url"] or "<openai default>",
             prov["image_detail"])
    arm = {"correct": "", "shuffled": "_shuffled", "none": "_textonly"}[args.image_mode]
    out_path = RESPONSES_DIR / f"{stem}{arm}_{args.condition}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.parquet)
    ids = [i for i in Path(args.test_ids).read_text().split() if i]
    df = df[df.post_id.isin(set(ids))].reset_index(drop=True)

    done = set()
    if out_path.exists():
        with open(out_path) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["post_id"])
                except Exception:
                    pass
    # Derange over the full post list (not just `todo`) so the wrong-image
    # assignment is identical no matter where a resumed run picks up.
    wrong_image = {}
    if args.image_mode == "shuffled":
        ids = df.post_id.tolist()
        paths = df.image_local_path.tolist()
        wrong_image = dict(zip(ids, derangement(paths, SEED)))
        log.info("shuffled arm: %d wrong-image assignments, 0 fixed points",
                 len(wrong_image))

    todo = [r for _, r in df.iterrows() if r.post_id not in done]
    log.info("%s / %s — %d posts done, %d to go → %s",
             args.model, args.condition, len(done), len(todo), out_path)
    if not todo:
        log.info("nothing to do"); return

    client = AsyncOpenAI(api_key=key, base_url=prov["base_url"],
                         timeout=300.0, max_retries=0)
    sem = asyncio.Semaphore(args.concurrency)
    pacer = RatePacer(args.rpm)
    if args.rpm:
        log.info("pacing at %.0f requests/min (%.2fs apart)", args.rpm, 60.0 / args.rpm)
    max_tokens = args.max_tokens or MAX_TOKENS[args.condition]
    log.info("token budget: %d", max_tokens)
    lock = asyncio.Lock()
    fout = open(out_path, "a")
    bar = tqdm(total=len(todo), desc=f"{stem}_{args.condition}")

    async def one_post(row):
        async with sem:
            img_path = wrong_image.get(row.post_id, row.image_local_path)
            if args.image_mode == "none":
                b64 = None
            else:
                try:
                    b64 = encode_image(img_path, args.max_edge)
                except Exception as e:
                    log.error("image failed %s: %s", row.post_id, e)
                    return
            prompt = build_prompt(args.condition, row.post_title, row.post_body)

            if args.condition in MULTI:
                raw, served = await call_model(
                    client, endpoint_model, prompt, b64, max_tokens, SEED,
                    extra_body=prov["extra_body"], image_detail=prov["image_detail"],
                    pacer=pacer)
                critiques = parse_three(raw)
            else:
                outs = await asyncio.gather(*[
                    call_model(client, endpoint_model, prompt, b64, max_tokens, SEED + i,
                               extra_body=prov["extra_body"],
                               image_detail=prov["image_detail"], pacer=pacer)
                    for i in range(args.n_critiques)])
                critiques = [t for t, _ in outs]
                served = outs[0][1] if outs else endpoint_model

            if all(not c.strip() for c in critiques):
                # every attempt failed (usually sustained rate limiting); do not
                # write the post, so a resumed run retries it instead of baking
                # in empty references
                log.warning("all critiques empty for %s — not recording", row.post_id)
                return
            rec = {"post_id": row.post_id, "critiques": critiques,
                   "served_model": served, "image_mode": args.image_mode}
            if args.image_mode == "shuffled":
                rec["wrong_image"] = img_path
            async with lock:
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                bar.update(1)

    await asyncio.gather(*[one_post(r) for r in todo])
    bar.close(); fout.close()

    n_empty = 0
    with open(out_path) as f:
        for line in f:
            r = json.loads(line)
            if any(not c.strip() for c in r["critiques"]):
                n_empty += 1
    log.info("done → %s (%d records with an empty critique)", out_path, n_empty)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODEL_STEMS),
                    help="endpoint alias")
    ap.add_argument("--condition", required=True, choices=list(MAX_TOKENS))
    ap.add_argument("--parquet", default="data/processed/rpcd_filtered_op_clean.parquet")
    ap.add_argument("--test_ids", default="data/splits/test_ids_op_clean.txt")
    ap.add_argument("--n_critiques", type=int, default=N_CRITIQUES)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-tokens", dest="max_tokens", type=int, default=None,
                    help="override the per-condition budget; reasoning models "
                         "need headroom because hidden reasoning is billed and "
                         "counted against this limit")
    ap.add_argument("--rpm", type=float, default=0,
                    help="cap request starts per minute (0 = unlimited). For a "
                         "30k TPM OpenAI tier with high-detail images use ~20.")
    ap.add_argument("--image-mode", dest="image_mode", default="correct",
                    choices=["correct", "shuffled", "none"],
                    help="Grounding arms: 'correct' = the post's own image; "
                         "'shuffled' = a deranged (wrong) image with correct "
                         "text; 'none' = text-only, no image at all. The "
                         "text-only arm separates residual similarity caused by "
                         "shared post text from model house style.")
    ap.add_argument("--max_edge", type=int, default=1344,
                    help="longest image edge before upload; matches MAX_IMAGE_SIZE "
                         "in src/generation/generate_local.py so every model receives the same "
                         "pre-cap and applies its own preprocessing")
    args = ap.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
