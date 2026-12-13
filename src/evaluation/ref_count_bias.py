"""
ref_count_bias.py — What happens to the evaluation when a post carries only
two human references instead of three?

Both `evaluate_post` and `ceiling_post` take a row-wise MAX over the available
references, so dropping a reference can only lower a score. The two are not
penalised equally, though:

    post with 3 refs :  model = max over 3   |  ceiling = max over 2 (LOO)
    post with 2 refs :  model = max over 2   |  ceiling = max over 1 (LOO)

The ceiling always runs one reference short of the model. This script measures
the size of that asymmetry by taking the clean 3-reference posts and re-scoring
them with one reference held out (averaged over all 3 hold-out choices).

Uses ROUGE-L: CPU-only and cheap.

    python src/evaluation/ref_count_bias.py --responses outputs/responses/<file>.jsonl
"""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from rouge_score import rouge_scorer
from tqdm import tqdm

PROCESSED = Path("data/processed/rpcd_filtered.parquet")
CLEAN_IDS = Path("data/splits/test_ids_op_clean.txt")
OUT_JSON  = Path("outputs/results/ref_count_bias.json")

_SCORER = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def rl(c, r):
    return _SCORER.score(r, c)["rougeL"].fmeasure


def model_score(vlm, refs):
    """evaluate_post logic: row-max over refs, mean over vlm critiques."""
    m = np.array([[rl(v, h) if v and h else 0.0 for h in refs] for v in vlm])
    return float(m.max(axis=1).mean())


def ceiling_score(refs):
    """ceiling_post logic: leave-one-out, row-max, mean."""
    if len(refs) < 2:
        return np.nan
    rows = []
    for i, cand in enumerate(refs):
        others = [h for j, h in enumerate(refs) if j != i]
        rows.append(max(rl(cand, o) for o in others))
    return float(np.mean(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses",
                    default="outputs/responses/Qwen2-VL-7B-Instruct_focused.jsonl")
    ap.add_argument("--limit", type=int, default=400,
                    help="posts to sample (ROUGE-L is CPU-bound)")
    args = ap.parse_args()

    vlm = {}
    with open(args.responses) as f:
        for line in f:
            r = json.loads(line)
            vlm[r["post_id"]] = r["critiques"]

    df = pd.read_parquet(PROCESSED)
    if CLEAN_IDS.exists():
        keep = set(CLEAN_IDS.read_text().split())
        df = df[df.post_id.isin(keep)]
    df = df[df.post_id.isin(vlm)].reset_index(drop=True)
    df = df[df.human_critiques.apply(len) == 3].reset_index(drop=True)
    if args.limit and len(df) > args.limit:
        df = df.sample(args.limit, random_state=42).reset_index(drop=True)
    print(f"posts: {len(df)}  responses: {Path(args.responses).stem}")

    m3, m2, c3, c2 = [], [], [], []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="scoring"):
        refs = list(row["human_critiques"])
        v = vlm[row["post_id"]]

        m3.append(model_score(v, refs))
        c3.append(ceiling_score(refs))

        # average over the 3 ways of dropping one reference
        sub = list(combinations(range(3), 2))
        m2.append(np.mean([model_score(v, [refs[i] for i in s]) for s in sub]))
        c2.append(np.mean([ceiling_score([refs[i] for i in s]) for s in sub]))

    m3, m2, c3, c2 = map(np.array, (m3, m2, c3, c2))
    out = {
        "responses": args.responses,
        "n_posts": len(df),
        "metric": "rouge_l",
        "model_3ref": round(float(m3.mean()), 4),
        "model_2ref": round(float(m2.mean()), 4),
        "model_drop_abs": round(float((m3 - m2).mean()), 4),
        "model_drop_pct": round(float(100 * (m3 - m2).mean() / m3.mean()), 2),
        "ceiling_3ref": round(float(c3.mean()), 4),
        "ceiling_2ref": round(float(c2.mean()), 4),
        "ceiling_drop_abs": round(float((c3 - c2).mean()), 4),
        "ceiling_drop_pct": round(float(100 * (c3 - c2).mean() / c3.mean()), 2),
        "gap_3ref": round(float((c3 - m3).mean()), 4),
        "gap_2ref": round(float((c2 - m2).mean()), 4),
        "gap_shrink_pct": round(
            float(100 * ((c3 - m3).mean() - (c2 - m2).mean()) / (c3 - m3).mean()), 2),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
