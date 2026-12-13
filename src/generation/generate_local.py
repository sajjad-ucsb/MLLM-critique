"""
generate_local.py — VLM inference for RPCD critique generation.

Supports: Qwen2-VL, LLaVA-1.6, Llama-3.2-Vision. Model type is auto-detected
from the model ID. Generates 3 independent critique samples per post.
Fully resumable — skips already-generated post IDs.

Usage:
    python src/generation/generate_local.py --model Qwen/Qwen2-VL-7B-Instruct
    python src/generation/generate_local.py --model llava-hf/llava-v1.6-mistral-7b-hf
    python src/generation/generate_local.py --model meta-llama/Llama-3.2-11B-Vision-Instruct
    python src/generation/generate_local.py --model Qwen/Qwen2-VL-7B-Instruct --max_posts 10
"""

import argparse
import json
import logging
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

LOG_DIR = Path("outputs/logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_DIR / "generate.log"),
    ],
)
log = logging.getLogger(__name__)

DEFAULT_MODEL  = "Qwen/Qwen2-VL-7B-Instruct"
N_CRITIQUES    = 3
TEMPERATURE    = 0.5
TOP_P          = 0.9
MAX_NEW_TOKENS         = 512
MAX_NEW_TOKENS_SHORT   = 200   # 50-150 word critiques matching human distribution
MAX_NEW_TOKENS_FOCUSED = 200   # 50-150 word critiques, no aspect hints
MAX_NEW_TOKENS_BARE    = 512   # bare prompt, no length constraint
# Length-matched conditions. Kept generous relative to the requested word
# count so the constraint stays a soft, natural-language one — truncating
# mid-sentence would confound 'model wrote short' with 'we cut it off'.
MAX_NEW_TOKENS_MATCHED60 = 160  # 30-60 word critiques
MAX_NEW_TOKENS_MATCHED45 = 130  # 20-45 word critiques
MAX_NEW_TOKENS_NATURAL = 600   # 3 critiques, 50-150 words each, numbered
MAX_NEW_TOKENS_3IN1    = 600   # ~200 tokens × 3 critiques (50-150 words each)
SEED                = 42
RESPONSES_DIR  = Path("outputs/responses")
MAX_IMAGE_SIZE = 1344   # cap UltraHD images before passing to any VLM


def _dtype():
    return torch.bfloat16 if torch.cuda.is_available() else torch.float32


def _model_type(model_id: str) -> str:
    mid = model_id.lower()
    if "qwen2-vl" in mid or "qwen2vl" in mid:
        return "qwen2vl"
    if "onevision" in mid:
        return "llava_onevision"
    if "llava" in mid:
        return "llava"
    if "llama" in mid and "vision" in mid:
        return "llama_vision"
    if "internvl" in mid:
        return "internvl"
    return "generic"


def _open_image(image_path: str) -> Image.Image:
    img = Image.open(image_path).convert("RGB")
    img.thumbnail((MAX_IMAGE_SIZE, MAX_IMAGE_SIZE), Image.LANCZOS)
    return img


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(model_id: str):
    """Load model + processor. Returns (model_type, model, processor)."""
    mtype = _model_type(model_id)
    dtype = _dtype()
    log.info("Model type detected: %s", mtype)

    if mtype == "qwen2vl":
        from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
        processor = AutoProcessor.from_pretrained(
            model_id,
            min_pixels=256 * 28 * 28,
            max_pixels=1280 * 28 * 28,
        )
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_id, dtype=dtype, device_map="auto",
        )

    elif mtype == "llava":
        from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration
        processor = LlavaNextProcessor.from_pretrained(model_id)
        model = LlavaNextForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=dtype, device_map="auto",
        )

    elif mtype == "llama_vision":
        from transformers import MllamaForConditionalGeneration, AutoProcessor
        processor = AutoProcessor.from_pretrained(model_id)
        if processor.tokenizer.pad_token is None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token
        model = MllamaForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=dtype, device_map="auto",
            attn_implementation="eager",
        )

    elif mtype == "llava_onevision":
        from transformers import LlavaOnevisionForConditionalGeneration, AutoProcessor
        processor = AutoProcessor.from_pretrained(model_id)
        model = LlavaOnevisionForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=dtype, device_map="auto",
        )

    elif mtype == "internvl":
        from transformers import AutoModel, AutoTokenizer
        # processor slot holds the tokenizer — kept uniform with other model types
        processor = AutoTokenizer.from_pretrained(
            model_id, trust_remote_code=True, use_fast=False,
        )
        model = AutoModel.from_pretrained(
            model_id, torch_dtype=dtype, device_map="auto",
            trust_remote_code=True, low_cpu_mem_usage=True,
        )

    else:
        from transformers import AutoProcessor, AutoModelForVision2Seq
        processor = AutoProcessor.from_pretrained(model_id)
        model = AutoModelForVision2Seq.from_pretrained(
            model_id, torch_dtype=dtype, device_map="auto",
        )

    model.eval()
    log.info("Loaded: %s", model_id)
    return mtype, model, processor


# ---------------------------------------------------------------------------
# Generation — one critique per call
# ---------------------------------------------------------------------------

def generate_one(mtype: str, model, processor,
                 image: Image.Image, prompt: str, seed: int,
                 max_new_tokens: int = MAX_NEW_TOKENS) -> str:
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    if mtype == "qwen2vl":
        return _gen_qwen2vl(model, processor, image, prompt, max_new_tokens)
    elif mtype == "llava":
        return _gen_llava(model, processor, image, prompt, max_new_tokens)
    elif mtype == "llama_vision":
        return _gen_llama_vision(model, processor, image, prompt, max_new_tokens)
    elif mtype == "llava_onevision":
        return _gen_llava_onevision(model, processor, image, prompt, max_new_tokens)
    elif mtype == "internvl":
        return _gen_internvl(model, processor, image, prompt, max_new_tokens)
    else:
        return _gen_generic(model, processor, image, prompt, max_new_tokens)


def _generate_kwargs(max_new_tokens: int = MAX_NEW_TOKENS):
    return dict(
        max_new_tokens=max_new_tokens,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        do_sample=True,
        repetition_penalty=1.1,
    )


def _gen_qwen2vl(model, processor, image: Image.Image, prompt: str, max_new_tokens: int = MAX_NEW_TOKENS) -> str:
    from qwen_vl_utils import process_vision_info
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text",  "text": prompt},
    ]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs,
                       padding=True, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(**inputs, **_generate_kwargs(max_new_tokens),
                             pad_token_id=processor.tokenizer.eos_token_id)
    return processor.batch_decode(out[:, input_len:], skip_special_tokens=True)[0].strip()


def _gen_llava(model, processor, image: Image.Image, prompt: str, max_new_tokens: int = MAX_NEW_TOKENS) -> str:
    conversation = [{"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": prompt},
    ]}]
    prompt_text = processor.apply_chat_template(conversation, add_generation_prompt=True)
    inputs = processor(images=image, text=prompt_text, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(**inputs, **_generate_kwargs(max_new_tokens),
                             pad_token_id=processor.tokenizer.eos_token_id)
    return processor.decode(out[0][input_len:], skip_special_tokens=True).strip()


def _gen_llava_onevision(model, processor, image: Image.Image, prompt: str, max_new_tokens: int = MAX_NEW_TOKENS) -> str:
    conversation = [{"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": prompt},
    ]}]
    prompt_text = processor.apply_chat_template(conversation, add_generation_prompt=True)
    inputs = processor(images=image, text=prompt_text,
                       return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(**inputs, **_generate_kwargs(max_new_tokens),
                             pad_token_id=processor.tokenizer.eos_token_id)
    return processor.decode(out[0][input_len:], skip_special_tokens=True).strip()


def _gen_llama_vision(model, processor, image: Image.Image, prompt: str, max_new_tokens: int = MAX_NEW_TOKENS) -> str:
    from transformers import GenerationConfig, RepetitionPenaltyLogitsProcessor
    messages = [{"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": prompt},
    ]}]
    input_text = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(images=image, text=input_text,
                       add_special_tokens=False, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]
    # repetition_penalty can't be passed directly: the prompt's image token id is
    # outside the LM head's vocab range, so the default processor's torch.gather
    # over the full sequence goes out-of-bounds. prompt_ignore_length makes it skip
    # the prompt (image token included) and only penalize generated tokens.
    gen_cfg = GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        pad_token_id=processor.tokenizer.pad_token_id,
    )
    logits_processor = [RepetitionPenaltyLogitsProcessor(penalty=1.1, prompt_ignore_length=input_len)]
    with torch.no_grad():
        out = model.generate(**inputs, generation_config=gen_cfg, logits_processor=logits_processor)
    return processor.decode(out[0][input_len:], skip_special_tokens=True).strip()



def _internvl_preprocess(image: Image.Image, input_size: int = 448, max_num: int = 6):
    """Dynamic tiling preprocessing as used in InternVL inference examples."""
    import torchvision.transforms as T
    from torchvision.transforms.functional import InterpolationMode

    transform = T.Compose([
        T.Lambda(lambda img: img.convert("RGB")),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    w, h = image.size
    aspect = w / h
    candidates = sorted(
        {(i, j) for n in range(1, max_num + 1)
         for i in range(1, n + 1) for j in range(1, n + 1) if 1 <= i * j <= max_num},
        key=lambda r: r[0] * r[1],
    )
    cols, rows = min(candidates, key=lambda r: abs(r[0] / r[1] - aspect))

    resized = image.resize((input_size * cols, input_size * rows), Image.BICUBIC)
    tiles = [
        transform(resized.crop((c * input_size, r * input_size,
                                (c + 1) * input_size, (r + 1) * input_size)))
        for r in range(rows) for c in range(cols)
    ]
    # thumbnail tile
    thumb = image.copy()
    thumb.thumbnail((input_size, input_size), Image.BICUBIC)
    canvas = Image.new("RGB", (input_size, input_size))
    canvas.paste(thumb, ((input_size - thumb.width) // 2, (input_size - thumb.height) // 2))
    tiles.append(transform(canvas))
    return torch.stack(tiles)


def _gen_internvl(model, processor, image: Image.Image, prompt: str, max_new_tokens: int = MAX_NEW_TOKENS) -> str:
    # processor is the tokenizer for InternVL
    pixel_values = _internvl_preprocess(image).to(dtype=model.dtype, device=model.device)
    gen_config = dict(
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        repetition_penalty=1.1,
    )
    with torch.no_grad():
        response = model.chat(processor, pixel_values, f"<image>\n{prompt}", gen_config)
    return response.strip()


def _gen_generic(model, processor, image: Image.Image, prompt: str, max_new_tokens: int = MAX_NEW_TOKENS) -> str:
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(**inputs, **_generate_kwargs())
    return processor.decode(out[0][input_len:], skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# Parsing helper for 3-in-1 mode
# ---------------------------------------------------------------------------

def _parse_three_critiques(text: str) -> list[str]:
    """Split a 3-in-1 response (Critique 1:/2:/3: format) into three critiques.
    Handles optional markdown bold markers e.g. **Critique 1:**
    """
    import re
    parts = re.split(r"\*{0,2}Critique\s+[123][:\.]?\*{0,2}\s*", text, flags=re.IGNORECASE)
    # strip any remaining leading asterisks/whitespace from each part
    parts = [re.sub(r"^\*+\s*", "", p).strip() for p in parts]
    parts = [p for p in parts if len(p.split()) >= 3]
    while len(parts) < 3:
        parts.append(parts[-1] if parts else "")
    return parts[:3]


def _parse_numbered_critiques(text: str) -> list[str]:
    """Split a natural-prompt response (1. / 2. / 3. format) into three critiques."""
    import re
    parts = re.split(r"(?:^|\n)\s*[123][\.:\)]\s*", text)
    parts = [p.strip() for p in parts if p.strip()]
    while len(parts) < 3:
        parts.append(parts[-1] if parts else "")
    return parts[:3]


# ---------------------------------------------------------------------------
# Main generation loop
# ---------------------------------------------------------------------------

def generate_responses(posts: list[dict], mtype: str, model, processor,
                       output_path: Path, n_critiques: int = N_CRITIQUES,
                       three_in_one: bool = False, short: bool = False,
                       focused: bool = False, natural: bool = False,
                       bare: bool = False, matched60: bool = False,
                       matched45: bool = False):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    done = set()
    if output_path.exists():
        with open(output_path) as f:
            for line in f:
                rec = json.loads(line)
                done.add(rec["post_id"])
        log.info("Resuming: %d posts already done", len(done))

    todo = [p for p in posts if p["post_id"] not in done]
    log.info("Generating for %d posts → %s (three_in_one=%s, short=%s, focused=%s, "
             "natural=%s, matched60=%s, matched45=%s)",
             len(todo), output_path, three_in_one, short, focused, natural,
             matched60, matched45)

    from src.generation.prompts import (format_initial, format_initial_short,
                             format_initial_3in1, format_initial_focused,
                             format_initial_natural, format_initial_bare,
                             format_initial_matched60, format_initial_matched45)

    with open(output_path, "a") as fout:
        for post in tqdm(todo, desc="Generating"):
            image_path = post.get("image_local_path", "")
            if not image_path or not Path(image_path).exists():
                log.warning("Image not found for %s — skipping", post["post_id"])
                continue

            image = _open_image(image_path)

            if three_in_one:
                prompt = format_initial_3in1(post["post_title"], post["post_body"])
                try:
                    torch.manual_seed(SEED); random.seed(SEED); np.random.seed(SEED)
                    raw = generate_one(mtype, model, processor, image, prompt,
                                       seed=SEED, max_new_tokens=MAX_NEW_TOKENS_3IN1)
                    critiques = _parse_three_critiques(raw)
                except Exception as e:
                    log.error("Generation failed post=%s: %s", post["post_id"], e)
                    critiques = ["", "", ""]
            elif natural:
                prompt = format_initial_natural(post["post_title"], post["post_body"])
                try:
                    torch.manual_seed(SEED); random.seed(SEED); np.random.seed(SEED)
                    raw = generate_one(mtype, model, processor, image, prompt,
                                       seed=SEED, max_new_tokens=MAX_NEW_TOKENS_NATURAL)
                    critiques = _parse_three_critiques(raw)
                except Exception as e:
                    log.error("Generation failed post=%s: %s", post["post_id"], e)
                    critiques = ["", "", ""]
            else:
                if matched60:
                    prompt = format_initial_matched60(post["post_title"], post["post_body"])
                    tok_limit = MAX_NEW_TOKENS_MATCHED60
                elif matched45:
                    prompt = format_initial_matched45(post["post_title"], post["post_body"])
                    tok_limit = MAX_NEW_TOKENS_MATCHED45
                elif focused:
                    prompt = format_initial_focused(post["post_title"], post["post_body"])
                    tok_limit = MAX_NEW_TOKENS_FOCUSED
                elif short:
                    prompt = format_initial_short(post["post_title"], post["post_body"])
                    tok_limit = MAX_NEW_TOKENS_SHORT
                elif bare:
                    prompt = format_initial_bare(post["post_title"], post["post_body"])
                    tok_limit = MAX_NEW_TOKENS_BARE
                else:
                    prompt = format_initial(post["post_title"], post["post_body"])
                    tok_limit = MAX_NEW_TOKENS
                critiques = []
                for i in range(n_critiques):
                    try:
                        text = generate_one(mtype, model, processor,
                                            image, prompt, seed=SEED + i,
                                            max_new_tokens=tok_limit)
                        critiques.append(text)
                    except Exception as e:
                        log.error("Generation failed post=%s sample=%d: %s",
                              post["post_id"], i, e)
                        critiques.append("")

            fout.write(json.dumps({"post_id": post["post_id"],
                                   "critiques": critiques}) + "\n")
            fout.flush()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",       default=DEFAULT_MODEL)
    parser.add_argument("--parquet",     default="data/processed/rpcd_filtered_op_clean.parquet")
    parser.add_argument("--test_ids",    default="data/splits/test_ids_op_clean.txt")
    parser.add_argument("--max_posts",   type=int, default=None)
    parser.add_argument("--n_critiques",  type=int, default=N_CRITIQUES)
    parser.add_argument("--three_in_one", action="store_true",
                        help="Generate all 3 critiques in a single pass")
    parser.add_argument("--short", action="store_true",
                        help="Use length-constrained prompt (50-150 words, max 200 tokens)")
    parser.add_argument("--focused", action="store_true",
                        help="Use focused prompt (50-150 words, no aspect hints)")
    parser.add_argument("--natural", action="store_true",
                        help="Use natural prompt (3 critiques as comments, numbered)")
    parser.add_argument("--bare", action="store_true",
                        help="Use bare prompt (minimal, single critique, no hints)")
    parser.add_argument("--matched60", action="store_true",
                        help="Length-matched prompt, 30-60 words (targets human mean)")
    parser.add_argument("--matched45", action="store_true",
                        help="Length-matched prompt, 20-45 words (targets human median)")
    parser.add_argument("--tag", default=None,
                        help="Override the model-name portion of the output filename "
                             "(e.g. 'Llama-3.2-11B-Vision-Instruct-reppen'), so re-runs "
                             "with code changes don't overwrite prior results.")
    args = parser.parse_args()

    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

    df = pd.read_parquet(args.parquet)
    test_ids = set(Path(args.test_ids).read_text().splitlines())
    df = df[df["post_id"].isin(test_ids)].reset_index(drop=True)
    if args.max_posts:
        df = df.head(args.max_posts)
    log.info("Test posts: %d", len(df))

    model_name = args.tag or args.model.split("/")[-1]
    if args.three_in_one:
        suffix = "3in1"
    elif args.short:
        suffix = "short"
    elif args.focused:
        suffix = "focused"
    elif args.natural:
        suffix = "natural"
    elif args.bare:
        suffix = "bare"
    elif args.matched60:
        suffix = "matched60"
    elif args.matched45:
        suffix = "matched45"
    else:
        suffix = "initial"
    output_path = RESPONSES_DIR / f"{model_name}_{suffix}.jsonl"

    mtype, model, processor = load_model(args.model)
    generate_responses(df.to_dict("records"), mtype, model, processor,
                       output_path, n_critiques=args.n_critiques,
                       three_in_one=args.three_in_one,
                       short=args.short, focused=args.focused,
                       natural=args.natural, bare=args.bare,
                       matched60=args.matched60, matched45=args.matched45)
    log.info("Done. Responses saved to %s", output_path)


if __name__ == "__main__":
    main()
