"""
human_baseline.py — Human inter-annotator agreement as an upper-bound ceiling.

For each post, treats each human critique as a candidate and scores it against
the remaining human critiques (leave-one-out). Uses row-wise max then mean —
the same 3×3 max-mapping logic as VLM evaluation — so the ceiling is directly
comparable to VLM scores.

Usage:
    python src/evaluation/human_baseline.py
    python src/evaluation/human_baseline.py --metrics rouge_l bertscore bleurt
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
        logging.FileHandler(LOG_DIR / "human_baseline.log"),
    ],
)
log = logging.getLogger(__name__)


def ceiling_matrix(human_critiques: list[str], metric_fn) -> np.ndarray:
    """
    Leave-one-out pairwise scores: row i is candidate human_critiques[i] scored
    against every *other* human critique. Shape (n, n-1); NaN where a critique
    is empty. Keeping the raw matrix lets confidence intervals, length-stratified
    breakdowns and reference-count analyses be recomputed without re-scoring.
    """
    n = len(human_critiques)
    if n < 2:
        return np.full((max(n, 1), 1), np.nan)

    m = np.full((n, n - 1), np.nan)
    for i, candidate in enumerate(human_critiques):
        if not candidate:
            continue
        refs = [h for j, h in enumerate(human_critiques) if j != i]
        for k, ref in enumerate(refs):
            if not ref:
                continue
            try:
                m[i, k] = metric_fn(candidate, ref)
            except Exception as e:
                log.warning("metric_fn failed: %s", e)
                m[i, k] = 0.0
    return m


def reduce_ceiling(m: np.ndarray) -> float:
    """Row-wise max then mean, ignoring rows that are entirely NaN."""
    if m.size == 0 or np.all(np.isnan(m)):
        return float("nan")
    with np.errstate(all="ignore"):
        rows = np.nanmax(m, axis=1)
    rows = rows[~np.isnan(rows)]
    return float(rows.mean()) if rows.size else float("nan")


def ceiling_post(human_critiques: list[str], metric_fn) -> float:
    """
    Leave-one-out max-mapping over human critiques.
    Each human critique is treated as a candidate; references are the remaining ones.
    Row-wise max then mean — same aggregation shape as evaluate_post(), though
    note the candidate consumes one of its own references, so the reference count
    is n-1 here against n for a model critique.
    """
    return reduce_ceiling(ceiling_matrix(human_critiques, metric_fn))


def compute_ceiling(dataset_path: Path, metric_fns: dict,
                    test_ids_path: Path = None,
                    matrices_path: Path = None) -> dict:
    df = pd.read_parquet(dataset_path)

    if test_ids_path and test_ids_path.exists():
        test_ids = set(test_ids_path.read_text().split())
        df = df[df["post_id"].isin(test_ids)].reset_index(drop=True)

    log.info("Computing human ceiling for %d posts", len(df))

    results  = {name: [] for name in metric_fns}
    matrices = {name: [] for name in metric_fns}
    kept_ids = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Human ceiling"):
        human_crits = row["human_critiques"]
        human_crits = list(human_crits) if human_crits is not None else []
        if len(human_crits) < 2:
            continue

        kept_ids.append(row["post_id"])
        for name, fn in metric_fns.items():
            m = ceiling_matrix(human_crits, fn)
            matrices[name].append(m)
            score = reduce_ceiling(m)
            if not np.isnan(score):
                results[name].append(score)

    if matrices_path is not None:
        save_ceiling_matrices(matrices_path, kept_ids, matrices)

    out = {}
    for name, scores in results.items():
        a = np.asarray(scores, dtype=float)
        if a.size:
            sem = float(a.std(ddof=1) / np.sqrt(a.size)) if a.size > 1 else 0.0
            out[name] = {
                "mean":    float(a.mean()),
                "std":     float(a.std(ddof=1)) if a.size > 1 else 0.0,
                "sem":     sem,
                "ci95":    [float(a.mean() - 1.96 * sem), float(a.mean() + 1.96 * sem)],
                "n_posts": int(a.size),
            }
        else:
            out[name] = {"mean": 0.0, "std": 0.0, "sem": 0.0,
                         "ci95": [0.0, 0.0], "n_posts": 0}
    return out


def save_ceiling_matrices(path: Path, post_ids: list[str], matrices: dict) -> None:
    """Store leave-one-out matrices as an .npz, NaN-padded to a common shape."""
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
    log.info("Saved leave-one-out matrices to %s", path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet",   default="data/processed/rpcd_filtered_op_clean.parquet")
    parser.add_argument("--test_ids",  default="data/splits/test_ids_op_clean.txt")
    parser.add_argument("--output",    default="outputs/results/human_baseline.json")
    parser.add_argument("--metrics",   nargs="+",
                        default=["rouge_l", "bertscore", "bleurt"],
                        choices=["rouge_l", "bertscore", "bertscore_real", "bleurt"])
    parser.add_argument("--no_matrices", action="store_true",
                        help="skip saving the leave-one-out matrices")
    args = parser.parse_args()

    from src.evaluation.metrics import rouge_l, bertscore, bertscore_real, bleurt
    all_fns = {"rouge_l": rouge_l, "bertscore": bertscore,
               "bertscore_real": bertscore_real, "bleurt": bleurt}
    metric_fns = {m: all_fns[m] for m in args.metrics}

    out_path = Path(args.output)
    matrices_path = None
    if not args.no_matrices:
        matrices_path = out_path.parent / "matrices" / f"{out_path.stem}.npz"

    scores = compute_ceiling(
        dataset_path=Path(args.parquet),
        metric_fns=metric_fns,
        test_ids_path=Path(args.test_ids),
        matrices_path=matrices_path,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        with open(out_path) as f:
            out = json.load(f)
        out["metrics"].update(scores)
    else:
        out = {"n_posts": scores[args.metrics[0]]["n_posts"], "metrics": scores}
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\n{'='*50}")
    print(f"  Human Ceiling (leave-one-out, max-mapping)")
    print(f"{'='*50}")
    print(f"  {'Metric':<12}  {'Mean':>8}  {'Std':>8}")
    for name, s in scores.items():
        print(f"  {name:<12}  {s['mean']:>8.4f}  {s['std']:>8.4f}  (n={s['n_posts']})")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    main()
