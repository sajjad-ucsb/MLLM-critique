"""
generate_controls_local.py — Shuffled-image and text-only generation for the local MLLMs.

Produces the two control arms of the three-arm grounding analysis:

    --image-mode shuffled   wrong (deranged) image, correct post text
    --image-mode none       no image at all, correct post text

The text-only arm separates residual correct-vs-shuffled similarity that comes
from the shared post text from similarity that reflects a model-specific
critiquing style.

Model loading, image handling and the with-image generation path are reused
from src/generation/generate_local.py; only the
text-only forward pass is reimplemented per model family, since every
_gen_* function in generate_local.py requires an image.

    python src/grounding/generate_controls_local.py --model Qwen/Qwen2-VL-7B-Instruct \
        --condition short --image-mode none

Resumable: post_ids already in the output file are skipped.
"""

import argparse
import json
import logging
import random
import sys
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.generation.generate_local import (
    RESPONSES_DIR, SEED, TEMPERATURE, TOP_P,
    MAX_NEW_TOKENS, MAX_NEW_TOKENS_SHORT, MAX_NEW_TOKENS_FOCUSED,
    _open_image, load_model, generate_one, _generate_kwargs,
    _internvl_preprocess,
)
from src.generation.prompts import (format_initial, format_initial_short,
                         format_initial_focused)

LOG_DIR = Path("outputs/logs/grounding")
LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

TOKENS = {"initial": MAX_NEW_TOKENS, "short": MAX_NEW_TOKENS_SHORT,
          "focused": MAX_NEW_TOKENS_FOCUSED}
PROMPTS = {"initial": format_initial, "short": format_initial_short,
           "focused": format_initial_focused}


def derangement(items: list, seed: int = SEED) -> list:
    """Permutation with no fixed point — same rule in every grounding run (seed 42)."""
    rng = random.Random(seed)
    out = list(items)
    for _ in range(1000):
        rng.shuffle(out)
        if all(a != b for a, b in zip(items, out)):
            return out
    return items[1:] + items[:1]


def gen_textonly(mtype, model, processor, prompt: str, max_new_tokens: int) -> str:
    """Generate with no image. Mirrors generate_local.py's per-family paths."""
    if mtype == "internvl":
        cfg = dict(max_new_tokens=max_new_tokens, do_sample=True,
                   temperature=TEMPERATURE, top_p=TOP_P, repetition_penalty=1.1)
        with torch.no_grad():
            # pixel_values=None and no <image> tag is InternVL's text-only mode
            return model.chat(processor, None, prompt, cfg).strip()

    messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]

    if mtype == "qwen2vl":
        text = processor.apply_chat_template(messages, tokenize=False,
                                             add_generation_prompt=True)
        inputs = processor(text=[text], images=None, videos=None,
                           padding=True, return_tensors="pt").to(model.device)
    elif mtype in ("llava", "llava_onevision", "llama_vision"):
        text = processor.apply_chat_template(messages, add_generation_prompt=True)
        kw = {"add_special_tokens": False} if mtype == "llama_vision" else {}
        inputs = processor(images=None, text=text, return_tensors="pt", **kw).to(model.device)
    else:
        inputs = processor(text=prompt, return_tensors="pt").to(model.device)

    input_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(**inputs, **_generate_kwargs(max_new_tokens),
                             pad_token_id=processor.tokenizer.eos_token_id)
    return processor.batch_decode(out[:, input_len:], skip_special_tokens=True)[0].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--condition", required=True, choices=list(TOKENS))
    ap.add_argument("--image-mode", dest="image_mode", required=True,
                    choices=["shuffled", "none"])
    ap.add_argument("--parquet", default="data/processed/rpcd_filtered_op_clean.parquet")
    ap.add_argument("--test_ids", default="data/splits/test_ids_op_clean.txt")
    ap.add_argument("--n_critiques", type=int, default=3)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    stem = args.tag or args.model.split("/")[-1]
    arm = "shuffled" if args.image_mode == "shuffled" else "textonly"
    out_path = RESPONSES_DIR / f"{stem}_{arm}_{args.condition}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.parquet)
    ids = set(Path(args.test_ids).read_text().split())
    df = df[df.post_id.isin(ids)].reset_index(drop=True)

    # derange over the full post list so assignment is stable across resumes
    wrong = {}
    if args.image_mode == "shuffled":
        wrong = dict(zip(df.post_id, derangement(df.image_local_path.tolist(), SEED)))
        fixed = sum(1 for p, w in wrong.items() if w.endswith(f"{p}.jpg"))
        log.info("shuffled: %d assignments, %d fixed points", len(wrong), fixed)

    done = set()
    if out_path.exists():
        with open(out_path) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["post_id"])
                except json.JSONDecodeError:
                    pass
    todo = df[~df.post_id.isin(done)]
    log.info("%s / %s / %s — %d done, %d to go → %s",
             stem, args.condition, arm, len(done), len(todo), out_path)
    if todo.empty:
        return

    mtype, model, processor = load_model(args.model)
    fmt = PROMPTS[args.condition]
    max_new = TOKENS[args.condition]

    with open(out_path, "a") as fout:
        for _, row in tqdm(todo.iterrows(), total=len(todo), desc=f"{stem}_{arm}_{args.condition}"):
            prompt = fmt(row.post_title, row.post_body)
            critiques = []
            for i in range(args.n_critiques):
                try:
                    if args.image_mode == "none":
                        txt = gen_textonly(mtype, model, processor, prompt, max_new)
                    else:
                        img = _open_image(wrong[row.post_id])
                        txt = generate_one(mtype, model, processor, img, prompt,
                                           seed=SEED + i, max_new_tokens=max_new)
                    critiques.append(txt)
                except Exception as e:
                    log.error("failed post=%s sample=%d: %s", row.post_id, i, e)
                    critiques.append("")
            if all(not c.strip() for c in critiques):
                log.warning("all critiques empty for %s — not recording", row.post_id)
                continue
            rec = {"post_id": row.post_id, "critiques": critiques,
                   "image_mode": args.image_mode}
            if args.image_mode == "shuffled":
                rec["wrong_image"] = wrong[row.post_id]
            fout.write(json.dumps(rec) + "\n")
            fout.flush()

    log.info("done → %s", out_path)


if __name__ == "__main__":
    main()
