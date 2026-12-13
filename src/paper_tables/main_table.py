"""
main_table.py — Build the main-paper table (tab:main): critique
-human similarity under the primary CAPPED-PLAIN condition on the 1,227-post
benchmark. The human row is the leave-one-out human agreement baseline.

    python src/paper_tables/main_table.py
"""

import json
from pathlib import Path

import numpy as np

RESULTS = Path("outputs/results_op_clean")
RESPONSES = Path("outputs/responses")
CLEAN_IDS = Path("data/splits/test_ids_op_clean.txt")
CLEAN_PARQ = Path("data/processed/rpcd_filtered_op_clean.parquet")
OUT = Path("outputs/results/table_main_op_clean.tex")

CONDITION = "focused"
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
METRICS = ["rouge_l", "bertscore", "bertscore_real", "bleurt"]


def main():
    keep = set(CLEAN_IDS.read_text().split())
    rows = []
    for label, stem in MODELS:
        f = RESULTS / f"{stem}_{CONDITION}.json"
        if not f.exists():
            print(f"  skipping {label}: no result"); continue
        m = json.loads(f.read_text())["metrics"]
        words = []
        with open(RESPONSES / f"{stem}_{CONDITION}.jsonl") as fh:
            for line in fh:
                r = json.loads(line)
                if r["post_id"] in keep:
                    words.extend(len(c.split()) for c in r["critiques"])
        rows.append({"label": label, "words": float(np.mean(words)),
                     **{k: m[k]["mean"] for k in METRICS}})

    ceil = json.loads((RESULTS / "human_baseline.json").read_text())["metrics"]
    cdf = __import__("pandas").read_parquet(CLEAN_PARQ)
    human_words = float(np.mean([len(c.split())
                                 for cs in cdf.human_critiques for c in cs]))

    # best model per metric (higher is better for all four, BLEURT included)
    best = {k: max(r[k] for r in rows) for k in METRICS}

    def cell(v, k, nd):
        s = f"{v:.{nd}f}" if v >= 0 else f"$-{abs(v):.{nd}f}$"
        if abs(v - best[k]) < 1e-12:
            s = (r"\textbf{" + f"{v:.{nd}f}" + "}") if v >= 0 else \
                (r"$\mathbf{-" + f"{abs(v):.{nd}f}" + "}$")
        return s

    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{Critique--human similarity under the primary \textsc{Capped-Plain}",
         r"condition ($N{=}1{,}227$, 3$\times$3 max-mapping) on the OP-clean benchmark,",
         r"from which comments written by the submitting user, duplicate comment bodies",
         r"and moderator notices are excluded. Bold marks the best model per metric.",
         r"\emph{Human agreement} is the leave-one-out score among the three human",
         r"critiques per post; models exceed it on SBERT-cos and BLEURT, so it bounds",
         r"how much two humans agree rather than how well a critique can score.}",
         r"\label{tab:main}",
         r"\resizebox{0.48\textwidth}{!}{%", r"\small",
         r"\begin{tabular}{lccccc}", r"\toprule",
         r"Model & Words & ROUGE-L & SBERT-cos & BERTScore & BLEURT \\", r"\midrule"]
    for r in rows:
        L.append("%-20s & %5.1f & %s & %s & %s & %s \\\\" % (
            r["label"], r["words"],
            cell(r["rouge_l"], "rouge_l", 3),
            cell(r["bertscore"], "bertscore", 3),
            cell(r["bertscore_real"], "bertscore_real", 4),
            cell(r["bleurt"], "bleurt", 3)))
    L += [r"\midrule",
          r"\textit{Human agreement} & %5.1f & %.3f & %.3f & %.4f & $-%.3f$ \\" % (
              human_words, ceil["rouge_l"]["mean"], ceil["bertscore"]["mean"],
              ceil["bertscore_real"]["mean"], abs(ceil["bleurt"]["mean"])),
          r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}"]

    tex = "\n".join(L) + "\n"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(tex)
    print(tex)


if __name__ == "__main__":
    main()
