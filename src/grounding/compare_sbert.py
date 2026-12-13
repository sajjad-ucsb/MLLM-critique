"""
compare_sbert.py — Three-arm image-grounding analysis.

Compares, for one model and condition:
    C  correct image + post text     (the normal generation)
    S  shuffled/wrong image + text
    T  no image at all, text only

The T arm is what separates the two explanations for why S-vs-human similarity
stays high: shared conditioning on the post text, versus a model-specific
critiquing style that is largely independent of the input. If S is close to T, the
shuffled arm was effectively text-only and residual similarity is text-driven.
If S sits well above T, the wrong image still contributes something.

Scores use the paper's `bertscore` (cosine over mean-pooled all-mpnet-base-v2
embeddings) with the same 3x3 max-mapping used everywhere else. Every text is
embedded once and similarities are taken from those vectors, which is
mathematically identical to the pairwise metric but far faster.

    python src/grounding/compare_sbert.py --model Gemma-4-31B --condition focused
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

RESPONSES = Path("outputs/responses")
PARQUET = Path("data/processed/rpcd_filtered_op_clean.parquet")
OUT = Path("outputs/results/grounding_three_arm.json")

# text-only responses where the model refuses because no image was supplied
REFUSAL = re.compile(
    r"didn't attach|did not attach|no image|not attached|unable to see|can't see|"
    r"cannot see|upload the photo|without the image|image is missing|provide the image",
    re.I)


def load(stem: str) -> dict:
    p = RESPONSES / f"{stem}.jsonl"
    if not p.exists():
        return {}
    return {json.loads(l)["post_id"]: json.loads(l)["critiques"] for l in open(p)}


def maxmap(A: np.ndarray, B: np.ndarray) -> float:
    """Row-wise max then mean over a cosine-similarity block."""
    return float((A @ B.T).max(axis=1).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Gemma-4-31B")
    ap.add_argument("--condition", default="focused")
    ap.add_argument("--batch-size", type=int, default=64)
    # The API-served models had all three arms generated on the full benchmark
    # while the local models used a 500-post subset. Restricting every cell to
    # that subset keeps one table comparable across rows.
    ap.add_argument("--test_ids", default=None)
    args = ap.parse_args()

    m, c = args.model, args.condition
    arms = {"correct": load(f"{m}_{c}"),
            "shuffled": load(f"{m}_shuffled_{c}"),
            "textonly": load(f"{m}_textonly_{c}")}
    for k, v in arms.items():
        print(f"  {k:9s} {len(v)} posts")

    df = pd.read_parquet(PARQUET).set_index("post_id")
    posts = set(df.index) & set.intersection(*(set(v) for v in arms.values() if v))
    if args.test_ids:
        keep = set(Path(args.test_ids).read_text().split())
        posts &= keep
        print(f"  restricted to {len(keep)} ids from {args.test_ids}")
    posts = sorted(posts)
    print(f"  posts common to all arms: {len(posts)}")

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-mpnet-base-v2")

    # embed every text once
    texts, index = [], {}
    for pid in posts:
        for name in ["correct", "shuffled", "textonly"]:
            index[(pid, name)] = (len(texts), len(arms[name][pid]))
            texts.extend(arms[name][pid])
        hs = list(df.loc[pid, "human_critiques"])
        index[(pid, "human")] = (len(texts), len(hs))
        texts.extend(hs)
    print(f"  embedding {len(texts)} critiques ...")
    E = model.encode(texts, batch_size=args.batch_size, convert_to_numpy=True,
                     normalize_embeddings=True, show_progress_bar=True)

    def blk(pid, name):
        s, n = index[(pid, name)]
        return E[s:s + n]

    rows = []
    for pid in posts:
        C, S, T, H = (blk(pid, k) for k in ["correct", "shuffled", "textonly", "human"])
        rows.append({
            "post_id": pid,
            "C_vs_H": maxmap(C, H), "S_vs_H": maxmap(S, H), "T_vs_H": maxmap(T, H),
            "C_vs_S": maxmap(C, S), "C_vs_T": maxmap(C, T), "S_vs_T": maxmap(S, T),
            "textonly_refusal": any(REFUSAL.search(x) for x in arms["textonly"][pid]),
        })
    r = pd.DataFrame(rows)

    def stat(col, sub=None):
        v = (r if sub is None else r[sub])[col].values
        se = v.std(ddof=1) / np.sqrt(len(v))
        return {"mean": round(float(v.mean()), 4),
                "ci95": [round(float(v.mean() - 1.96 * se), 4),
                         round(float(v.mean() + 1.96 * se), 4)],
                "n": int(len(v))}

    keys = ["C_vs_H", "S_vs_H", "T_vs_H", "C_vs_S", "C_vs_T", "S_vs_T"]
    out = {"model": m, "condition": c, "n_posts": len(r),
           "textonly_refusal_rate": round(float(r.textonly_refusal.mean()), 4),
           "all": {k: stat(k) for k in keys},
           "excluding_textonly_refusals": {k: stat(k, ~r.textonly_refusal) for k in keys}}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prev = json.loads(OUT.read_text()) if OUT.exists() else {}
    prev[f"{m}_{c}"] = out
    OUT.write_text(json.dumps(prev, indent=2))

    print(f"\n{m} / {c}   n={len(r)} posts   "
          f"text-only refusal rate {100*out['textonly_refusal_rate']:.1f}%")
    print("\n  similarity to HUMAN critiques (higher = closer to humans)")
    for k in ["C_vs_H", "S_vs_H", "T_vs_H"]:
        s = out["all"][k]
        print(f"    {k:8s} {s['mean']:.4f}  95% CI [{s['ci95'][0]:.4f}, {s['ci95'][1]:.4f}]")
    print("\n  agreement BETWEEN arms (higher = input mattered less)")
    for k in ["C_vs_S", "C_vs_T", "S_vs_T"]:
        s = out["all"][k]
        print(f"    {k:8s} {s['mean']:.4f}  95% CI [{s['ci95'][0]:.4f}, {s['ci95'][1]:.4f}]")
    print(f"\n  wrote {OUT}")


if __name__ == "__main__":
    main()
