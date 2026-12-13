"""
appendix_tables.py — Build the appendix similarity tables
(tab:full-similarity, tab:length-matched) on the 1,227-post benchmark.

Uses the Llama -reppen generations for Multi-Hinted/Multi-Plain and restricts
the word-count column to the 1,227 benchmark posts.

    python src/paper_tables/appendix_tables.py

Outputs:
    outputs/results/results_table_op_clean.csv   tidy per-cell numbers
    outputs/results/table_a4_main.tex            six prompt conditions
    outputs/results/table_a4_matched.tex         length-matched conditions
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT_DIR     = Path("outputs/results")
RESULTS_NEW = Path("outputs/results_op_clean")
RESPONSES   = Path("outputs/responses")
CLEAN_IDS   = Path("data/splits/test_ids_op_clean.txt")
CLEAN_PARQ  = Path("data/processed/rpcd_filtered_op_clean.parquet")

# display label -> response/result file stem
MODELS = {
    "Qwen2-VL-7B":            "Qwen2-VL-7B-Instruct",
    "LLaVA-1.6-Mistral-7B":   "llava-v1.6-mistral-7b-hf",
    "LLaVA-OneVision-7B":     "llava-onevision-qwen2-7b-ov-hf",
    "InternVL3-8B":           "InternVL3-8B",
    "Llama-3.2-11B-Vision":   "Llama-3.2-11B-Vision-Instruct",
    # API-served models (src/generation/generate_api.py)
    "Qwen3.5-397B-A17B":      "Qwen3.5-397B-A17B",
    "Gemma-4-31B":            "Gemma-4-31B",
}

# table row order (differs from the CSV's internal order)
CONDITIONS = [
    ("bare",    "Unguided"),
    ("initial", "Open-Hinted"),
    ("short",   "Capped-Hinted"),
    ("focused", "Capped-Plain"),
    ("3in1",    "Multi-Hinted"),
    ("natural", "Multi-Plain"),
    # length-matched conditions: CAPPED-PLAIN with only
    # the word range changed, targeting the human mean (54) and median (36)
    ("matched60", "Matched-60"),
    ("matched45", "Matched-45"),
]

STEM_OVERRIDES = {
    ("Llama-3.2-11B-Vision", "3in1"):    "Llama-3.2-11B-Vision-Instruct-reppen",
    ("Llama-3.2-11B-Vision", "natural"): "Llama-3.2-11B-Vision-Instruct-reppen",
}

METRICS = ["rouge_l", "bertscore", "bertscore_real", "bleurt"]


def load_metrics(d: Path, stem: str, cond: str) -> dict:
    p = d / f"{stem}_{cond}.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text()).get("metrics", {})


def get(md: dict, k: str):
    return md[k]["mean"] if k in md else float("nan")


def word_mean(stem: str, cond: str, keep: set) -> float:
    """Mean critique length, restricted to the clean post set."""
    p = RESPONSES / f"{stem}_{cond}.jsonl"
    if not p.exists():
        return float("nan")
    words = []
    with open(p) as f:
        for line in f:
            r = json.loads(line)
            if r["post_id"] in keep:
                words.extend(len(c.split()) for c in r["critiques"])
    return float(np.mean(words)) if words else float("nan")


def fmt_plain(v, nd):
    return "---" if np.isnan(v) else f"{v:.{nd}f}"


def fmt_signed(v, nd):
    """Match the paper's \\phantom{-} alignment for signed columns."""
    if np.isnan(v):
        return "---"
    if v < 0:
        return f"$-{abs(v):.{nd}f}$"
    return f"$\\phantom{{-}}{v:.{nd}f}$"


def main():
    keep = set(CLEAN_IDS.read_text().split())
    n_clean = len(keep)

    rows = []
    for label, stem in MODELS.items():
        for cond, cond_label in CONDITIONS:
            s = STEM_OVERRIDES.get((label, cond), stem)
            new = load_metrics(RESULTS_NEW, s, cond)
            row = {
                "model": label, "condition": cond, "condition_label": cond_label,
                "word_mean": word_mean(s, cond, keep),
            }
            for m in METRICS:
                row[f"{m}"] = get(new, m)
            rows.append(row)
    df = pd.DataFrame(rows)

    # ---- human ceiling ----------------------------------------------------
    ceil_new = json.loads((RESULTS_NEW / "human_baseline.json").read_text())["metrics"] \
        if (RESULTS_NEW / "human_baseline.json").exists() else {}
    cdf = pd.read_parquet(CLEAN_PARQ)
    human_words = float(np.mean([len(c.split())
                                 for cs in cdf.human_critiques for c in cs]))

    df.to_csv(OUT_DIR / "results_table_op_clean.csv", index=False)

    # ---- LaTeX ------------------------------------------------------------
    # In the length-matched table the three rows are the *same* CAPPED-PLAIN
    # prompt with only the word range changed, so label them by their cap rather
    # than with separate condition names.
    CAP_LABELS = {"Capped-Plain": r"Capped-Plain (50--150)",
                  "Matched-60":   r"Capped-Plain (30--60)",
                  "Matched-45":   r"Capped-Plain (20--45)"}

    def emit(cond_subset, label, caption_lines, out_name, relabel=None):
        L = [r"\begin{table}[t]", r"\centering", r"\footnotesize",
             r"\setlength{\tabcolsep}{4.5pt}", r"\caption{"]
        L += caption_lines
        L += [r"}", r"\label{" + label + r"}",
              r"\begin{tabular}{lrrrrr}", r"\toprule",
              r"Condition & Words & ROUGE-L & SBERT-cos & BERTScore & BLEURT \\",
              r"\midrule"]
        labels = [c[1] for c in cond_subset]
        for i, (model_label, _) in enumerate(MODELS.items()):
            L.append(r"\multicolumn{6}{l}{\textbf{" + model_label + r"}} \\")
            sub = df[(df.model == model_label) & (df.condition_label.isin(labels))]
            sub = sub.set_index("condition_label").loc[labels].reset_index()
            for _, r in sub.iterrows():
                name = (relabel or {}).get(r.condition_label, r.condition_label)
                L.append("%-22s & %5s & %s & %s & %s & %s \\\\" % (
                    name, fmt_plain(r.word_mean, 1),
                    fmt_plain(r.rouge_l, 3), fmt_plain(r.bertscore, 3),
                    fmt_signed(r.bertscore_real, 4), fmt_signed(r.bleurt, 3)))
            if i < len(MODELS) - 1:
                L.append(r"\addlinespace")
        L += [r"\midrule",
              r"\textbf{Human} & %5s & %s & %s & %s & %s \\" % (
                  fmt_plain(human_words, 1),
                  fmt_plain(get(ceil_new, "rouge_l"), 3),
                  fmt_plain(get(ceil_new, "bertscore"), 3),
                  fmt_signed(get(ceil_new, "bertscore_real"), 4),
                  fmt_signed(get(ceil_new, "bleurt"), 3)),
              r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        tex = "\n".join(L) + "\n"
        (OUT_DIR / out_name).write_text(tex)
        return tex

    ORIGINAL = [c for c in CONDITIONS if not c[0].startswith("matched")]
    MATCHED  = [c for c in CONDITIONS if c[0] == "focused" or c[0].startswith("matched")]

    tex_main = emit(
        ORIGINAL, "tab:full-similarity",
        [r"Critique--human similarity for all seven models under the six prompt",
         r"conditions of the main study (3$\times$3 max-mapping), computed on the",
         r"OP-clean benchmark of " + f"{n_clean:,}" + r" posts, in which comments written by the",
         r"submitting user, duplicate comment bodies and moderator notices are excluded",
         r"from the human references. \emph{Words} is the mean critique length.",
         r"ROUGE-L and SBERT-cos are positive by construction, while baseline-rescaled",
         r"BERTScore centers unrelated text at zero and BLEURT is calibrated for",
         r"translation-grade equivalence, so values near zero and negative respectively",
         r"are expected. \emph{Human} is the leave-one-out agreement baseline among the",
         r"three human critiques per post."],
        "table_a4_main.tex")

    tex_matched = emit(
        MATCHED, "tab:length-matched",
        [r"Effect of the output-length budget. \textsc{Capped-Plain} (50--150 words) is",
         r"repeated from Table~\ref{tab:full-similarity} as a reference; \textsc{Matched-60}",
         r"and \textsc{Matched-45} are the same prompt with only the word range changed,",
         r"targeting the human mean (54 words) and median (36 words) respectively.",
         r"Shortening the budget raises every similarity metric without altering the",
         r"model, and under the matched budgets the models exceed the human agreement",
         r"baseline on BERTScore, indicating that reference-based similarity on this",
         r"task is strongly driven by length compatibility rather than critique",
         r"content alone. Computed on the same " + f"{n_clean:,}" + r" OP-clean posts."],
        "table_a4_matched.tex", relabel=CAP_LABELS)

    print(tex_main)
    print(tex_matched)

    print(f"\nn_clean_posts={n_clean}  human_words={human_words:.1f}")


if __name__ == "__main__":
    main()
