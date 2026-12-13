"""
self_similarity.py — Intra-post diversity: how similar are the 3 critiques
a model generates for the same post to each other?

For each (model, condition) we compute:
  - mean pairwise ROUGE-L among the 3 critiques per post, averaged over posts
  - mean pairwise cosine similarity (same embedding model as bertscore_batch)

Lower score = more diverse outputs.

Usage:
    python src/behavior/self_similarity.py
    python src/behavior/self_similarity.py --latex
"""

import argparse
import json
import logging
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

RESPONSES_DIR = Path("outputs/responses")
RESULTS_DIR   = Path("outputs/results")

CONDITIONS = ["initial", "short", "focused", "natural", "3in1", "bare",
              # length-matched variants: the same plain
              # prompt as `focused`, capped near the human word range.
              "matched60", "matched45"]

MODELS = {
    "Qwen2-VL-7B":   "Qwen2-VL-7B-Instruct",
    "LLaVA-1.6":     "llava-v1.6-mistral-7b-hf",
    "LLaVA-OV":      "llava-onevision-qwen2-7b-ov-hf",
    "Llama-3.2-11B": "Llama-3.2-11B-Vision-Instruct",
    "InternVL3-8B":  "InternVL3-8B",
    "Qwen3.5-397B":  "Qwen3.5-397B-A17B",
    "Gemma-4-31B":   "Gemma-4-31B",
}

# Llama's multi-critique runs use the repetition-penalty variant. Asked for three
# critiques in one pass, the base model degenerates and repeats itself, which
# would be reported as low diversity for the wrong reason. The published table
# uses the -reppen responses for these two conditions only; every other cell,
# including Llama's four single-critique conditions, uses the base model.
STEM_OVERRIDES = {
    ("Llama-3.2-11B", "natural"): "Llama-3.2-11B-Vision-Instruct-reppen",
    ("Llama-3.2-11B", "3in1"):    "Llama-3.2-11B-Vision-Instruct-reppen",
}


def load_critiques(model_stem: str, condition: str, test_ids: set | None = None):
    """(post_id, [c1, c2, c3]) for benchmark posts with at least 3 critiques.

    Response files predate the OP-clean rebuild and can still hold all 1,693
    original posts. Without the test_ids filter a model is measured on 1,693
    posts while the human row uses the 1,227 that survived, putting the two
    sides of the table on different post sets.
    """
    path = RESPONSES_DIR / f"{model_stem}_{condition}.jsonl"
    if not path.exists():
        return []
    posts = []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            if test_ids is not None and d["post_id"] not in test_ids:
                continue
            crits = d.get("critiques", [])
            if len(crits) >= 3:
                posts.append((d["post_id"], crits[:3]))
    return posts


@lru_cache(maxsize=1)
def _rouge_scorer():
    """Built once. Constructing a RougeScorer per call rebuilds the Porter
    stemmer every time, which dominates runtime over ~10^5 pairs."""
    from rouge_score import rouge_scorer
    return rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def rouge_l_score(a: str, b: str) -> float:
    return _rouge_scorer().score(a, b)["rougeL"].fmeasure


def mean_pairwise_rouge(posts) -> float:
    scores = []
    for _, crits in posts:
        for c1, c2 in combinations(crits, 2):
            scores.append(rouge_l_score(c1, c2))
    return float(np.mean(scores)) if scores else float("nan")


def mean_pairwise_bertscore(posts) -> float:
    from sentence_transformers import SentenceTransformer, util
    model = SentenceTransformer("all-mpnet-base-v2")

    # flatten all critiques, track which pairs to compare
    all_texts = []
    pair_indices = []
    offset = 0
    for _, crits in posts:
        idx = list(range(offset, offset + len(crits)))
        for i, j in combinations(idx, 2):
            pair_indices.append((i, j))
        all_texts.extend(crits)
        offset += len(crits)

    log.info("  Encoding %d texts ...", len(all_texts))
    embs = model.encode(all_texts, convert_to_tensor=True, batch_size=128, show_progress_bar=True)

    scores = [float(util.cos_sim(embs[i], embs[j]).item()) for i, j in pair_indices]
    return float(np.mean(scores)) if scores else float("nan")


def load_human_posts(parquet: str = "data/processed/rpcd_filtered_op_clean.parquet",
                     test_ids_path: str = "data/splits/test_ids_op_clean.txt"):
    """Returns list of (post_id, [c1, c2, ...]) for posts with ≥2 human critiques."""
    import pandas as pd
    df = pd.read_parquet(parquet)
    test_ids = set(Path(test_ids_path).read_text().splitlines())
    df = df[df["post_id"].isin(test_ids)].reset_index(drop=True)
    posts = []
    for _, row in df.iterrows():
        raw = row["human_critiques"]
        crits = [c for c in (list(raw) if raw is not None else []) if c and str(c).strip()]
        if len(crits) >= 2:
            posts.append((row["post_id"], crits))
    return posts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",   default="outputs/results/self_similarity.json")
    parser.add_argument("--latex", action="store_true", help="Print LaTeX table")
    parser.add_argument("--rouge_only", action="store_true",
                        help="Skip BERTScore (faster, no GPU needed)")
    parser.add_argument("--parquet", default="data/processed/rpcd_filtered_op_clean.parquet")
    parser.add_argument("--test_ids", default="data/splits/test_ids_op_clean.txt")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    keep = set(Path(args.test_ids).read_text().split())
    log.info("benchmark post set: %d ids from %s", len(keep), args.test_ids)

    out_path = Path(args.out)
    if out_path.exists():
        with open(out_path) as f:
            results = json.load(f)
        log.info("Loaded existing results from %s", out_path)
    else:
        results = {}

    for label, stem in MODELS.items():
        if label not in results:
            results[label] = {}
        for cond in CONDITIONS:
            if cond in results[label]:
                log.info("Skipping %s / %s (already computed)", label, cond)
                continue
            use = STEM_OVERRIDES.get((label, cond), stem)
            posts = load_critiques(use, cond, keep)
            if not posts:
                log.warning("No data for %s / %s", label, cond)
                results[label][cond] = None
                continue

            log.info("Processing %s / %s (%d posts) ...", label, cond, len(posts))

            rl = mean_pairwise_rouge(posts)
            log.info("  ROUGE-L: %.4f", rl)

            if args.rouge_only:
                results[label][cond] = {"rouge_l": rl, "n_posts": len(posts)}
            else:
                bs = mean_pairwise_bertscore(posts)
                log.info("  BERTScore: %.4f", bs)
                results[label][cond] = {"rouge_l": rl, "bertscore": bs, "n_posts": len(posts)}

    # ---- human self-similarity ----
    if "Human" in results and (args.rouge_only or "bertscore" in results["Human"].get("all_conditions", {})):
        log.info("Skipping Human (already computed)")
        human_entry = results["Human"]["all_conditions"]
    else:
        log.info("Computing human self-similarity ...")
        human_posts = load_human_posts(args.parquet, args.test_ids)
        log.info("  Posts with ≥2 human critiques: %d", len(human_posts))
        human_rl = mean_pairwise_rouge(human_posts)
        log.info("  Human ROUGE-L: %.4f", human_rl)
        if args.rouge_only:
            human_entry = {"rouge_l": human_rl, "n_posts": len(human_posts)}
        else:
            human_bs = mean_pairwise_bertscore(human_posts)
            log.info("  Human BERTScore: %.4f", human_bs)
            human_entry = {"rouge_l": human_rl, "bertscore": human_bs, "n_posts": len(human_posts)}
        results["Human"] = {"all_conditions": human_entry}

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    log.info("Saved to %s", args.out)

    # ---- print tables ----
    header = f"{'Model':<16}" + "".join(f"{c:>12}" for c in CONDITIONS) + f"{'Human':>12}"

    print("\n=== Mean pairwise ROUGE-L (lower = more diverse) ===")
    print(header)
    print("-" * len(header))
    for label in MODELS:
        row = f"{label:<16}"
        for cond in CONDITIONS:
            entry = results[label].get(cond)
            row += f"{entry['rouge_l']:>12.4f}" if entry else f"{'—':>12}"
        row += f"{'—':>12}"
        print(row)
    human_rl_val = human_entry["rouge_l"]
    print(f"{'Human':<16}" + f"{'—':>12}" * len(CONDITIONS) + f"{human_rl_val:>12.4f}")

    if not args.rouge_only:
        print("\n=== Mean pairwise BERTScore (lower = more diverse) ===")
        print(header)
        print("-" * len(header))
        for label in MODELS:
            row = f"{label:<16}"
            for cond in CONDITIONS:
                entry = results[label].get(cond)
                row += f"{entry['bertscore']:>12.4f}" if entry else f"{'—':>12}"
            row += f"{'—':>12}"
            print(row)
        human_bs_val = human_entry["bertscore"]
        print(f"{'Human':<16}" + f"{'—':>12}" * len(CONDITIONS) + f"{human_bs_val:>12.4f}")

    if args.latex:
        _print_latex(results, human_entry, args.rouge_only)


def _print_latex(results, human_entry, rouge_only: bool):
    models = list(MODELS.keys())
    cond_labels = {"initial": "Open-Hinted", "short": "Capped-Hinted",
                   "focused": "Capped-Plain", "natural": "Multi-Plain",
                   "3in1": "Multi-Hinted"}

    def fmt(v):
        return f"{v:.3f}" if v is not None else "---"

    metrics = ["rouge_l"] if rouge_only else ["rouge_l", "bertscore"]
    metric_names = {"rouge_l": "ROUGE-L", "bertscore": "BERTScore"}

    for metric in metrics:
        ncols = len(CONDITIONS) + 1  # +1 for Human column
        col_spec = "l" + "c" * ncols
        print(f"\n% {metric_names[metric]} — lower = more diverse")
        print(f"\\begin{{tabular}}{{{col_spec}}}")
        print("\\toprule")
        header = "Model & " + " & ".join(cond_labels[c] for c in CONDITIONS) + " & Human \\\\"
        print(header)
        print("\\midrule")
        for label in models:
            vals = []
            for cond in CONDITIONS:
                entry = results[label].get(cond)
                vals.append(fmt(entry[metric] if entry else None))
            vals.append("---")
            print(f"{label} & " + " & ".join(vals) + " \\\\")
        print("\\midrule")
        human_val = fmt(human_entry.get(metric))
        human_dashes = ["---"] * len(CONDITIONS)
        print(f"Human & " + " & ".join(human_dashes) + f" & {human_val} \\\\")
        print("\\bottomrule")
        print("\\end{tabular}")


if __name__ == "__main__":
    main()
