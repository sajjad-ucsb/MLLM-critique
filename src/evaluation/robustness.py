"""
robustness.py — Aggregation-robustness analyses, computed from the
saved pairwise matrices (no GPU, no re-scoring).

Each model cell stores a (n_posts, 3, 3) matrix of model-critique x human-critique
similarities; the human baseline stores (n_posts, 3, 2) leave-one-out scores.
Every aggregation below is a different reduction of those same numbers.

  1. equal-reference-count   Models take a row-max over 3 human references while
                             a leave-one-out human candidate has only 2, because
                             it consumes one of its own. Scoring the model side
                             over every 2-reference subset removes that advantage.

  2. one-to-one matching     Row-max allows all three model critiques to select
                             the same human reference, which rewards models that
                             repeat themselves. Hungarian assignment forces a
                             bijection. On the human side the equivalent is the
                             best derangement (each critique matched to a
                             different other critique).

  3. confidence intervals    Per-post scores give a CI for every cell.

  4. length stratification   Posts split into terciles by human critique length;
                             the model-vs-human gap recomputed inside each.
                             Model output length is roughly constant within a
                             condition, so the terciles vary the length *mismatch*.

    python src/evaluation/robustness.py --condition focused
"""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

MATRICES = Path("outputs/results_op_clean/matrices")
CLEAN_PARQ = Path("data/processed/rpcd_filtered_op_clean.parquet")
OUT = Path("outputs/results/robustness.json")

MODELS = [
    ("Qwen2-VL-7B",          "Qwen2-VL-7B-Instruct"),
    ("LLaVA-1.6-Mistral-7B", "llava-v1.6-mistral-7b-hf"),
    ("LLaVA-OneVision-7B",   "llava-onevision-qwen2-7b-ov-hf"),
    ("InternVL3-8B",         "InternVL3-8B"),
    ("Llama-3.2-11B-Vision", "Llama-3.2-11B-Vision-Instruct"),
    ("Qwen3.5-397B-A17B",    "Qwen3.5-397B-A17B"),
    ("Gemma-4-31B",          "Gemma-4-31B"),
    ("Kimi-K2.6",            "Kimi-K2.6"),
    ("GPT-5.5",              "GPT-5.5"),
]


def ci(v):
    v = np.asarray(v, float)
    se = v.std(ddof=1) / np.sqrt(len(v))
    return float(v.mean()), float(1.96 * se)


def model_rowmax(M):
    """Published aggregation: row-max over all 3 refs, mean over rows."""
    return np.nanmax(M, axis=2).mean(axis=1)


def model_rowmax_k2(M):
    """Row-max over each 2-reference subset, averaged over the 3 subsets."""
    outs = [np.nanmax(M[:, :, list(c)], axis=2).mean(axis=1)
            for c in combinations(range(M.shape[2]), 2)]
    return np.mean(outs, axis=0)


def model_hungarian(M):
    """Optimal one-to-one assignment of model critiques to distinct references."""
    out = np.empty(M.shape[0])
    for i, m in enumerate(M):
        a = np.nan_to_num(m, nan=0.0)
        r, c = linear_sum_assignment(-a)
        out[i] = a[r, c].mean()
    return out


def human_rowmax(H):
    """Leave-one-out row-max: already best-of-2 by construction."""
    return np.nanmax(H, axis=2).mean(axis=1)


def human_hungarian(H):
    """
    Best derangement among the three human critiques. H[i] holds candidate i's
    scores against the other two critiques in ascending index order, so it is
    expanded back to a 3x3 with an excluded diagonal before assignment.
    """
    n = H.shape[0]
    out = np.empty(n)
    for i, h in enumerate(H):
        full = np.full((3, 3), -1e9)
        for r in range(3):
            others = [j for j in range(3) if j != r]
            for k, j in enumerate(others):
                full[r, j] = np.nan_to_num(h[r, k], nan=0.0)
        r_, c_ = linear_sum_assignment(-full)
        out[i] = full[r_, c_].mean()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default="focused")
    ap.add_argument("--metrics", nargs="+",
                    default=["rouge_l", "bertscore", "bertscore_real", "bleurt"])
    args = ap.parse_args()

    hz = np.load(MATRICES / "human_baseline.npz", allow_pickle=True)
    hids = list(hz["post_ids"])

    df = pd.read_parquet(CLEAN_PARQ).set_index("post_id")
    hlen = {p: np.mean([len(c.split()) for c in df.loc[p, "human_critiques"]])
            for p in hids}
    lens = np.array([hlen[p] for p in hids])
    q1, q2 = np.quantile(lens, [1 / 3, 2 / 3])
    bucket = np.where(lens <= q1, "short", np.where(lens <= q2, "medium", "long"))
    print(f"human-length terciles: short <={q1:.0f}w  medium <={q2:.0f}w  long >{q2:.0f}w")
    print(f"posts per bucket: " +
          "  ".join(f"{b}={int((bucket==b).sum())}" for b in ["short", "medium", "long"]))

    report = {"condition": args.condition, "terciles": [float(q1), float(q2)],
              "models": {}, "human": {}}

    for metric in args.metrics:
        H = hz[metric]
        h_rm, h_hg = human_rowmax(H), human_hungarian(H)
        m, e = ci(h_rm)
        report["human"].setdefault(metric, {})["rowmax"] = {"mean": m, "ci": e}
        m2, e2 = ci(h_hg)
        report["human"][metric]["one_to_one"] = {"mean": m2, "ci": e2}
        for b in ["short", "medium", "long"]:
            mm, ee = ci(h_rm[bucket == b])
            report["human"][metric][f"bucket_{b}"] = {"mean": mm, "ci": ee}

    for label, stem in MODELS:
        f = MATRICES / f"{stem}_{args.condition}.npz"
        if not f.exists():
            continue
        z = np.load(f, allow_pickle=True)
        assert list(z["post_ids"]) == hids, f"post order mismatch for {label}"
        entry = {}
        for metric in args.metrics:
            M = z[metric]
            rm, k2, hg = model_rowmax(M), model_rowmax_k2(M), model_hungarian(M)
            d = {}
            for name, v in [("rowmax", rm), ("equal_k2", k2), ("one_to_one", hg)]:
                mu, e = ci(v)
                d[name] = {"mean": mu, "ci": e}
            for b in ["short", "medium", "long"]:
                mu, e = ci(rm[bucket == b])
                d[f"bucket_{b}"] = {"mean": mu, "ci": e}
            entry[metric] = d
        report["models"][label] = entry

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prev = json.loads(OUT.read_text()) if OUT.exists() else {}
    prev[args.condition] = report
    OUT.write_text(json.dumps(prev, indent=2))
    print(f"\nwrote {OUT} ({len(report['models'])} models, {len(args.metrics)} metrics)")


if __name__ == "__main__":
    main()
