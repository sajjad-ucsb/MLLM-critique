"""
baseline_reference_count.py — How does the human agreement baseline depend on the
number of human critiques per post?

A confidence interval answers how precisely the baseline is estimated given
three critiques per post. It says nothing about what the baseline would be with
four or five. That is a bias question and it can be answered directly: the benchmark keeps only the top three
qualifying non-OP comments, but many posts had more available.

For posts with at least K qualifying comments we take the top K by community
score, compute the leave-one-out max-mapping baseline using exactly K critiques,
and repeat for each K. Holding the post set fixed across K is essential, since
posts with many comments are not a random sample; every curve below is computed
on the same posts.

    python src/evaluation/baseline_reference_count.py --max-k 6

Writes outputs/results/baseline_reference_count.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

RAW_JSONL = Path("data/raw/rpcd_raw_test.jsonl")
CLEAN_PARQ = Path("data/processed/rpcd_filtered_op_clean.parquet")
AUTHORS = Path("data/raw/post_authors.json")
OUT = Path("outputs/results/baseline_reference_count.json")

# identical filters to src/benchmark/build_benchmark.py
BOT = ["[deleted]", "[removed]", "I am a bot", "AutoModerator",
       "Your post has been marked as abandoned"]
import re
MOD_RE = re.compile("|".join([
    r"thank(s| you)( so much)? for (your |the )?submission",
    r"(your|this) post has been removed", r"has been removed for (violating|the following)",
    r"does not comply with our rules", r"violates the following rule",
    r"please review the rules", r"please be mindful of rule",
    r"going to leave this post up", r"please resubmit",
    r"this action was performed automatically", r"i am a bot",
    r"contact the moderators"]), re.I)
NULL = {"[deleted]", "[removed]", "", "automoderator"}


def norm(a):
    return a.casefold().strip() if isinstance(a, str) else ""


def clean(body):
    if not isinstance(body, str) or any(s in body for s in BOT):
        return None
    if MOD_RE.search(body):
        return None
    t = body.strip()
    return t if len(t.split()) >= 5 else None


def loo_maxmap(sim):
    """Leave-one-out max-mapping over a KxK symmetric similarity matrix."""
    k = sim.shape[0]
    m = sim.copy()
    np.fill_diagonal(m, -np.inf)
    return float(m.max(axis=1).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-k", type=int, default=6, dest="max_k")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--metrics", nargs="+",
                    default=["sbert_cos", "rouge_l", "bertscore_real", "bleurt"])
    args = ap.parse_args()

    keep = set(pd.read_parquet(CLEAN_PARQ).post_id)
    authors = json.loads(AUTHORS.read_text())

    pools = {}
    with open(RAW_JSONL) as f:
        for line in f:
            r = json.loads(line)
            pid = r["post_id"]
            if pid not in keep:
                continue
            op = norm(authors.get(pid, ""))
            if op in NULL:
                continue
            seen, cs = set(), []
            for c in sorted(r.get("comments", []), key=lambda c: c.get("score", 0),
                            reverse=True):
                t = clean(c.get("body", ""))
                if t and norm(c.get("author", "")) != op and t not in seen:
                    seen.add(t)
                    cs.append(t)
            if len(cs) >= args.max_k:
                pools[pid] = cs[:args.max_k]

    print(f"posts with at least {args.max_k} non-OP qualifying comments: {len(pools)}")

    pids = sorted(pools)
    K = args.max_k
    pairs = [(i, j) for i in range(K) for j in range(i + 1, K)]   # 15 for K=6

    def matrices_for(metric):
        """Full KxK symmetric similarity matrix per post, computed once."""
        if metric == "sbert_cos":
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer("all-mpnet-base-v2")
            texts, index = [], {}
            for p in pids:
                index[p] = len(texts)
                texts.extend(pools[p])
            E = model.encode(texts, batch_size=args.batch_size, convert_to_numpy=True,
                             normalize_embeddings=True, show_progress_bar=True)
            return [E[index[p]:index[p] + K] @ E[index[p]:index[p] + K].T for p in pids]

        # pairwise metrics: batch every unique pair across all posts at once
        A = [pools[p][i] for p in pids for i, _ in pairs]
        B = [pools[p][j] for p in pids for _, j in pairs]
        if metric == "rouge_l":
            from src.evaluation.metrics import rouge_l
            scores = [rouge_l(a, b) for a, b in tqdm(list(zip(A, B)), desc="rouge_l")]
        elif metric == "bertscore_real":
            from src.evaluation.metrics import bertscore_real_batch
            scores = bertscore_real_batch(A, B)
        elif metric == "bleurt":
            from src.evaluation.metrics import bleurt_batch
            scores = bleurt_batch(A, B)
        else:
            raise ValueError(metric)
        out, t = [], 0
        for _ in pids:
            M = np.zeros((K, K))
            for (i, j) in pairs:
                M[i, j] = M[j, i] = scores[t]; t += 1
            out.append(M)
        return out

    report = {"n_posts": len(pids), "max_k": K, "metrics": {}}
    for metric in args.metrics:
        print(f"\n=== {metric} ===")
        mats = matrices_for(metric)
        entry, curves = {}, {}
        for k in range(2, K + 1):
            v = np.asarray([loo_maxmap(M[:k, :k]) for M in mats])
            se = v.std(ddof=1) / np.sqrt(len(v))
            curves[k] = v
            entry[str(k)] = {"mean": float(v.mean()), "sem": float(se),
                             "ci95": [float(v.mean() - 1.96 * se),
                                      float(v.mean() + 1.96 * se)]}
            print(f"  K={k}: {v.mean():+.4f}  (95% CI +/- {1.96*se:.4f})")
        for k in range(3, K + 1):
            d = curves[k].mean() - curves[k - 1].mean()
            entry[str(k)]["gain_over_previous"] = float(d)
        print("  gains: " + "  ".join(
            f"{k-1}->{k} {curves[k].mean()-curves[k-1].mean():+.4f}" for k in range(3, K + 1)))
        report["metrics"][metric] = entry

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
