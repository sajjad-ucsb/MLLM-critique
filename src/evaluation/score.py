"""
score.py — 3×3 max-mapping evaluation of model critiques against human references.

For each post:
  - Build a 3×3 matrix: scores[i,j] = metric(vlm_critique[i], human_critique[j])
  - Take row-wise max, then mean across rows → post-level score
  - Average across all test posts → dataset-level score

Usage:
    python src/evaluation/score.py \
        --responses outputs/responses/Qwen2-VL-7B-Instruct_initial.jsonl \
        --output    outputs/results/baseline_Qwen2-VL-7B-Instruct.json
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

LOG_DIR = Path("outputs/logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_DIR / "evaluate.log"),
    ],
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Core evaluation
# ---------------------------------------------------------------------------

def score_matrix(vlm_critiques: list[str], human_critiques: list[str],
                 metric_fn) -> np.ndarray:
    """Pairwise similarity matrix, scores[i, j] = metric(vlm[i], human[j])."""
    scores = np.zeros((len(vlm_critiques), len(human_critiques)))
    for i, v in enumerate(vlm_critiques):
        for j, h in enumerate(human_critiques):
            try:
                scores[i, j] = metric_fn(v, h) if v and h else 0.0
            except Exception as e:
                log.warning("metric_fn failed (%s, %s): %s", v[:30], h[:30], e)
                scores[i, j] = 0.0
    return scores


def reduce_matrix(scores: np.ndarray) -> float:
    """Max-mapping aggregation: row-wise max, then mean."""
    return float(scores.max(axis=1).mean())


def evaluate_post(vlm_critiques: list[str], human_critiques: list[str],
                  metric_fn) -> float:
    """3×3 max-mapping: build similarity matrix, row-max, mean."""
    return reduce_matrix(score_matrix(vlm_critiques, human_critiques, metric_fn))


def evaluate_dataset(responses_path: Path, dataset_path: Path,
                     metric_fns: dict, split: str = "test",
                     matrices_path: Path = None) -> dict:
    """
    Average evaluate_post across all test posts.

    Args:
        responses_path: JSONL with {post_id, critiques: [str, str, str]}
        dataset_path:   parquet with post_id, human_critiques columns
        metric_fns:     {name: callable(candidate, reference) -> float}
        split:          unused (kept for API symmetry with CMV project)

    Returns:
        {metric_name: {"mean": float, "n_posts": int}}
    """
    # Load VLM responses
    vlm = {}
    with open(responses_path) as f:
        for line in f:
            rec = json.loads(line)
            vlm[rec["post_id"]] = rec["critiques"]
    log.info("Loaded VLM responses for %d posts", len(vlm))

    # Load dataset
    df = pd.read_parquet(dataset_path)
    test_ids = set(vlm.keys())
    df = df[df["post_id"].isin(test_ids)].reset_index(drop=True)
    log.info("Evaluating %d posts", len(df))

    results  = {name: [] for name in metric_fns}
    # Keep the raw pairwise matrices. Every alternative aggregation the paper
    # may need later — equal-reference-count max-mapping, one-to-one (Hungarian)
    # matching, per-post confidence intervals, length-stratified breakdowns — is
    # a different reduction of these same numbers, so saving them here avoids
    # re-running the expensive neural metrics for each new analysis.
    matrices = {name: [] for name in metric_fns}
    kept_ids = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Evaluating posts"):
        pid = row["post_id"]
        vlm_crits = vlm.get(pid, [])
        human_crits = list(row["human_critiques"]) if row["human_critiques"] is not None else []

        if not vlm_crits or not human_crits:
            continue

        ok = False
        for name, fn in metric_fns.items():
            try:
                m = score_matrix(vlm_crits, human_crits, fn)
                results[name].append(reduce_matrix(m))
                matrices[name].append(m)
                ok = True
            except Exception as e:
                log.error("Metric %s failed on post %s: %s", name, pid, e)
                matrices[name].append(np.full((len(vlm_crits), len(human_crits)), np.nan))
        if ok:
            kept_ids.append(pid)

    if matrices_path is not None:
        save_matrices(matrices_path, kept_ids, matrices)

    return {
        name: {
            "mean":    float(np.mean(scores)) if scores else 0.0,
            "n_posts": len(scores),
        }
        for name, scores in results.items()
    }


def save_matrices(path: Path, post_ids: list[str], matrices: dict) -> None:
    """Store pairwise matrices as an .npz, NaN-padded to a common shape."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"post_ids": np.array(post_ids, dtype=object)}
    for name, mats in matrices.items():
        if not mats:
            continue
        r = max(m.shape[0] for m in mats)
        c = max(m.shape[1] for m in mats)
        stacked = np.full((len(mats), r, c), np.nan, dtype=np.float32)
        for k, m in enumerate(mats):
            stacked[k, :m.shape[0], :m.shape[1]] = m
        arrays[name] = stacked
    np.savez_compressed(path, **arrays)
    log.info("Saved pairwise matrices to %s", path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--responses", required=True)
    parser.add_argument("--output",    required=True)
    parser.add_argument("--parquet",   default="data/processed/rpcd_filtered_op_clean.parquet")
    parser.add_argument("--metrics",   nargs="+",
                        default=["rouge_l", "bertscore", "bleurt"],
                        choices=["rouge_l", "bertscore", "bertscore_real", "bleurt"])
    parser.add_argument("--no_matrices", action="store_true",
                        help="skip saving the pairwise similarity matrices")
    args = parser.parse_args()

    from src.evaluation.metrics import rouge_l, bertscore, bertscore_real, bleurt
    all_fns = {"rouge_l": rouge_l, "bertscore": bertscore,
               "bertscore_real": bertscore_real, "bleurt": bleurt}
    metric_fns = {m: all_fns[m] for m in args.metrics}

    out_path = Path(args.output)
    # matrices land in <output_dir>/matrices/<output_stem>.npz unless disabled
    matrices_path = None
    if not args.no_matrices:
        matrices_path = out_path.parent / "matrices" / f"{out_path.stem}.npz"

    scores = evaluate_dataset(
        responses_path=Path(args.responses),
        dataset_path=Path(args.parquet),
        metric_fns=metric_fns,
        matrices_path=matrices_path,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        with open(out_path) as f:
            out = json.load(f)
        out["metrics"].update(scores)
    else:
        out = {
            "responses_path": args.responses,
            "n_test_posts":   scores[args.metrics[0]]["n_posts"],
            "metrics":        scores,
        }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\n{'='*50}")
    print(f"  Results: {Path(args.responses).stem}")
    print(f"{'='*50}")
    print(f"  {'Metric':<12}  {'Mean':>8}")
    for name, s in scores.items():
        print(f"  {name:<12}  {s['mean']:>8.4f}  (n={s['n_posts']})")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    main()
