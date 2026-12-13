"""
compare_bertscore.py — Image-grounding comparisons under BERTScore.

src/grounding/compare_sbert.py answers the same question with SBERT cosine, which is a
single embedding dot product and therefore cheap. The appendix table reports
BERTScore instead, because a coarse embedding cosine returns a high number for
any two texts about photography; a token-level metric is the stricter check, and
the paper's claim is that the grounding effect survives it.

Four comparisons per post, each reduced the same way as everywhere else in the
paper (row-wise max over references, then mean over rows):

    C_vs_H   correct-image critique   vs human references
    S_vs_H   shuffled-image critique  vs the correct image's human references
    T_vs_H   text-only critique       vs human references
    C_vs_S   a model's own correct    vs its shuffled-image critiques

Sharding: --group G --ngroups N processes every N-th (model, condition) cell, so
several GPUs can run disjoint slices concurrently and merge into one JSON.

    CUDA_VISIBLE_DEVICES=0 python src/grounding/compare_bertscore.py --group 0 --ngroups 4
"""

import argparse
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

RESPONSES = Path("outputs/responses")
PARQUET = Path("data/processed/rpcd_filtered_op_clean.parquet")
OUT = Path("outputs/results/grounding_bertscore.json")

MODELS = ["Qwen2-VL-7B-Instruct", "llava-v1.6-mistral-7b-hf",
          "llava-onevision-qwen2-7b-ov-hf", "InternVL3-8B",
          "Llama-3.2-11B-Vision-Instruct", "Qwen3.5-397B-A17B", "Gemma-4-31B",
          # focused only; cells without all three arms are skipped
          "Kimi-K2.6", "GPT-5.5"]
CONDITIONS = ["short", "initial", "focused"]
PAIRS = [("C", "H"), ("S", "H"), ("T", "H"), ("C", "S")]


def load_jsonl(path):
    if not path.exists():
        return None
    out = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            out[r["post_id"]] = r["critiques"]
    return out


def maxmap(scores, n_cand, n_ref):
    """Row-wise max over references, then mean over candidate rows."""
    return float(np.asarray(scores).reshape(n_cand, n_ref).max(axis=1).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", type=int, default=0)
    ap.add_argument("--ngroups", type=int, default=1)
    ap.add_argument("--out", default=None)
    # Qwen3.5 and Gemma-4 had all three arms generated on the full benchmark,
    # the other models on a 500-post subset. Pass
    # --test_ids data/splits/test_ids_op_clean_g500.txt to put every row on it.
    ap.add_argument("--test_ids", default=None)
    args = ap.parse_args()

    from src.evaluation.metrics import bertscore_real_batch

    keep = None
    if args.test_ids:
        keep = set(Path(args.test_ids).read_text().split())
        print(f"restricting to {len(keep)} posts from {args.test_ids}")

    human = {r.post_id: list(r.human_critiques)
             for r in pd.read_parquet(PARQUET).itertuples()}

    cells = [(m, c) for m, c in product(MODELS, CONDITIONS)]
    cells = [c for i, c in enumerate(cells) if i % args.ngroups == args.group]
    print(f"shard {args.group}/{args.ngroups}: {len(cells)} cells")

    report = {}
    for model, cond in cells:
        C = load_jsonl(RESPONSES / f"{model}_{cond}.jsonl")
        S = load_jsonl(RESPONSES / f"{model}_shuffled_{cond}.jsonl")
        T = load_jsonl(RESPONSES / f"{model}_textonly_{cond}.jsonl")
        if not all((C, S, T)):
            print(f"  [skip] {model}_{cond}: missing an arm")
            continue
        pids = set(C) & set(S) & set(T) & set(human)
        if keep is not None:
            pids &= keep
        pids = sorted(pids)
        if not pids:
            print(f"  [skip] {model}_{cond}: no common posts")
            continue

        # One flat batch across every post and every comparison: BERTScore
        # amortises far better over a single large call than per-post calls.
        arms = {"C": C, "S": S, "T": T, "H": human}
        cand, ref, index = [], [], []
        for pid in pids:
            for a, b in PAIRS:
                A, B = arms[a][pid], arms[b][pid]
                index.append((pid, a, b, len(cand), len(A), len(B)))
                for x in A:
                    for y in B:
                        cand.append(x)
                        ref.append(y)
        print(f"  {model}_{cond}: {len(pids)} posts, {len(cand):,} pairs")
        flat = bertscore_real_batch(cand, ref)

        per = {f"{a}_vs_{b}": [] for a, b in PAIRS}
        for pid, a, b, off, na, nb in index:
            per[f"{a}_vs_{b}"].append(maxmap(flat[off:off + na * nb], na, nb))

        entry = {"n_posts": len(pids)}
        for k, v in per.items():
            v = np.asarray(v)
            se = v.std(ddof=1) / np.sqrt(len(v))
            entry[k] = {"mean": round(float(v.mean()), 4),
                        "ci95": [round(float(v.mean() - 1.96 * se), 4),
                                 round(float(v.mean() + 1.96 * se), 4)]}
        report[f"{model}_{cond}"] = entry
        print("    " + "  ".join(f"{k} {entry[k]['mean']:+.4f}" for k in per))

    out = Path(args.out) if args.out else OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    merged = json.loads(out.read_text()) if out.exists() else {}
    merged.update(report)
    out.write_text(json.dumps(merged, indent=2))
    print(f"wrote {out} ({len(merged)} cells total)")


if __name__ == "__main__":
    main()
