"""
build_sheets.py — Build human-annotation sheets for similarity rating.

Samples 100 test posts, and for each of 2 VLMs (Qwen2-VL-7B-Instruct, InternVL3-8B)
picks the (VLM critique, human critique) pair with the max sentence-cosine
"bertscore" (src/evaluation/metrics.py — matches the metric reported in the paper).
Produces a blinded annotation sheet, a key file for later analysis, and
instructions for annotators.

Usage:
    python src/annotation/build_sheets.py
"""

import os
import argparse
import csv
import json
import random
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.evaluation.metrics import bertscore_batch  # noqa: E402

# Models whose critiques are paired against a human critique. Override with
# ANNOT_MODELS="a b c" to add or swap models without editing this file.
MODELS = os.environ.get(
    "ANNOT_MODELS",
    "Qwen2-VL-7B-Instruct InternVL3-8B Qwen3.5-397B-A17B"
).split()
N_POSTS = int(os.environ.get("ANNOT_N_POSTS", 100))
SAMPLE_SEED = 42

INSTRUCTIONS = """# Photo Critique Similarity Annotation

Thank you for helping with this annotation task.

## What you'll do

You will see 300 rows in the spreadsheet. Each row has:
- A photo (look it up by `image_filename` in the `images/` folder)
- A post title and body (what the photographer wrote when sharing the photo)
- Two critiques (labeled A and B) of that photo

Your job: rate how similar Critique A and Critique B are **in substance** on a 1-5 scale.

## The scale

Focus on whether the two critiques discuss the same things about the photo — same observations, same conclusions, same suggestions. Ignore differences in length, style, vocabulary, and formatting.

- **1 = Completely different.** They discuss entirely different aspects, reach different conclusions, or would lead the photographer to make different changes.
- **2 = Mostly different.** Some shared observations but most of the content differs.
- **3 = Half similar.** Roughly equal mix of shared and differing observations.
- **4 = Mostly similar.** Most observations and conclusions match; differ on a few minor points.
- **5 = Nearly identical in substance.** Same observations, same conclusions, same suggestions — even if phrased very differently.

## What to look for

**Substance matters, surface doesn't.** Two critiques saying "the lighting is too flat — try shooting at golden hour" and "harsh midday light flattens the scene; magic-hour light would work better" should score 5. They say the same thing differently.

**Specific observations are what to compare.** If both critiques notice "the subject is centered too tightly," that's a shared observation. If one notices the centering and the other talks about color palette, those are different observations.

**Both A and B might be mediocre.** That's fine. The question is whether they're mediocre in the same way. Two generic "good composition" critiques would score 5 (both saying nothing substantive). A specific critique vs a generic one would score lower.

## Process

For each row:
1. Look at the image (open the file named in `image_filename`)
2. Read the post title and body for context
3. Read Critique A
4. Read Critique B
5. Decide your similarity score (1-5)
6. Optional: add a short note if something stood out

Save the spreadsheet when done.

## Time estimate

About 30-60 seconds per row. 300 rows total = roughly 3-4 hours. Take breaks.

## Questions?

Reach out if anything is unclear.
"""


def load_vlm_responses(model_name: str, responses_dir: Path,
                       condition: str = "focused") -> dict:
    path = responses_dir / f"{model_name}_{condition}.jsonl"
    out = {}
    with open(path) as f:
        for line in f:
            rec = json.loads(line)
            out[rec["post_id"]] = rec["critiques"]
    return out


def select_best_pair(vlm_critiques: list, human_critiques: list) -> tuple:
    """Return (vlm_idx, human_idx, max_bertscore) over the 3x3 grid."""
    pairs = [(i, j) for i in range(len(vlm_critiques)) for j in range(len(human_critiques))]
    candidates = [vlm_critiques[i] for i, _ in pairs]
    references = [human_critiques[j] for _, j in pairs]
    scores = bertscore_batch(candidates, references)
    best_k = max(range(len(pairs)), key=lambda k: scores[k])
    vlm_idx, human_idx = pairs[best_k]
    return vlm_idx, human_idx, scores[best_k]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", default="data/processed/rpcd_filtered_op_clean.parquet")
    parser.add_argument("--responses-dir", default="outputs/responses")
    parser.add_argument("--images-src-dir", default="data/raw/images")
    parser.add_argument("--out-dir", default="outputs/annotation")
    parser.add_argument("--condition", default="focused",
                        help="prompt condition whose critiques are paired against "
                             "the human references (e.g. focused, matched60)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only process the first N sampled posts (for previewing before the full run).")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.parquet)
    test_ids = set(df["post_id"])
    for model in MODELS:
        path = Path(args.responses_dir) / f"{model}_{args.condition}.jsonl"
        if not path.exists():
            raise FileNotFoundError(path)

    vlm_by_model = {m: load_vlm_responses(m, Path(args.responses_dir), args.condition)
                    for m in MODELS}
    test_ids &= set.intersection(*(set(v.keys()) for v in vlm_by_model.values()))

    rng = random.Random(SAMPLE_SEED)
    sampled_post_ids = rng.sample(sorted(test_ids), N_POSTS)
    full_sample = list(sampled_post_ids)
    if args.limit is not None:
        sampled_post_ids = sampled_post_ids[:args.limit]

    df_indexed = df.set_index("post_id")

    rows = []
    key_rows = []
    row_id = 1

    for post_id in sampled_post_ids:
        post_row = df_indexed.loc[post_id]
        human_critiques = list(post_row["human_critiques"])
        post_title = post_row["post_title"]
        post_body = post_row["post_body"]
        image_src = Path(post_row["image_local_path"])
        image_filename = f"post_{post_id}{image_src.suffix}"

        for model in MODELS:
            vlm_critiques = vlm_by_model[model][post_id]
            vlm_idx, human_idx, max_score = select_best_pair(vlm_critiques, human_critiques)

            vlm_text = vlm_critiques[vlm_idx]
            human_text = human_critiques[human_idx]

            row_rng = random.Random(row_id)
            vlm_is_a = row_rng.random() < 0.5
            critique_a = vlm_text if vlm_is_a else human_text
            critique_b = human_text if vlm_is_a else vlm_text
            a_source = "vlm" if vlm_is_a else "human"
            b_source = "human" if vlm_is_a else "vlm"

            rows.append({
                "row_id": row_id,
                "image_filename": image_filename,
                "post_title": post_title,
                "post_body": post_body,
                "critique_a": critique_a,
                "critique_b": critique_b,
                "score": "",
                "notes": "",
            })

            key_rows.append({
                "row_id": row_id,
                "post_id": post_id,
                "model_name": model,
                "vlm_critique_idx": vlm_idx,
                "human_critique_idx": human_idx,
                "a_source": a_source,
                "b_source": b_source,
                "bertscore": max_score,
            })

            row_id += 1

        if not image_src.exists():
            raise FileNotFoundError(image_src)
        shutil.copy(image_src, images_dir / image_filename)

    sheet_path = out_dir / "sheet.csv"
    with open(sheet_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "row_id", "image_filename", "post_title", "post_body",
            "critique_a", "critique_b", "score", "notes",
        ])
        writer.writeheader()
        writer.writerows(rows)

    key_path = out_dir / "key.csv"
    with open(key_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "row_id", "post_id", "model_name", "vlm_critique_idx",
            "human_critique_idx", "a_source", "b_source", "bertscore",
        ])
        writer.writeheader()
        writer.writerows(key_rows)

    instructions_path = out_dir / "instructions.md"
    with open(instructions_path, "w") as f:
        f.write(INSTRUCTIONS)

    print(f"Wrote {len(rows)} rows to {sheet_path}")
    print(f"Wrote {len(key_rows)} rows to {key_path}")
    print(f"Wrote instructions to {instructions_path}")
    print(f"Copied {len(sampled_post_ids)} images to {images_dir}")
    print(f"Full sample (100 post_ids): {full_sample}")


if __name__ == "__main__":
    main()
