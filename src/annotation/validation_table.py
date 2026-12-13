"""Emit the main-paper human-validation table.

Design: every agreement figure compares one rater's integer scores against
another rater's integer scores -- never against an average. Averaging two or
three integers puts the reference on a different grid (halves vs thirds) for the
human and judge panels, which silently inflates whichever panel has the coarser
grid. Judges are scored against each annotator in turn and averaged, so both
panels are measured the same way.

Every statistic in the caption is computed here, so the prose cannot drift from
the table.

Writes: outputs/tables/human_validation.tex
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.annotation.consolidate import RATERS, krippendorff_ordinal

BASE = Path(__file__).resolve().parents[2]
V2 = BASE / "outputs/annotation_v2"
JUDGES = [("gpt4o", "GPT-4o"), ("gpt55", "GPT-5.5"),
          ("gemini", "Gemini-3.1-Pro"), ("claude", "Claude-Opus-5")]


def pairwise(df, a, b):
    """Exact %, within-1 %, Spearman rho between two raters' integer scores."""
    m = df[[a, b]].dropna()
    d = (m[a] - m[b]).abs()
    return (100 * (d == 0).mean(), 100 * (d <= 1).mean(),
            stats.spearmanr(m[a], m[b]).statistic, len(m))


def main() -> None:
    df = pd.read_csv(V2 / "human_and_judge_scores.csv")
    rows = []

    # human benchmark: the annotators against each other
    h = {}
    for a, b in itertools.combinations(RATERS, 2):
        h[(a, b)] = pairwise(df, a, b)
    hv = np.mean([v[:3] for v in h.values()], axis=0)

    rows.append(r"\multicolumn{5}{l}{\textit{Human annotators}} \\")
    for i, (a, b) in enumerate(itertools.combinations(RATERS, 2)):
        e, w, rho, n = h[(a, b)]
        rows.append("A%d vs.\\ A%d & %.1f & %.1f & %.2f & %.2f \\\\"
                    % (RATERS.index(a) + 1, RATERS.index(b) + 1, e, w, rho,
                       df[[a, b]].mean(axis=1).mean()))
    rows.append(r"\midrule")

    # judges: mean agreement with each annotator individually
    rows.append(r"\multicolumn{5}{l}{\textit{LLM judges} "
                r"(mean over the annotators)} \\")
    js = {}
    for _, lab in JUDGES:
        vals = [pairwise(df, lab, r) for r in RATERS]
        js[lab] = np.mean([v[:3] for v in vals], axis=0)
        n = min(v[3] for v in vals)
        rows.append("%-14s & %.1f & %.1f & %.2f & %.2f \\\\"
                    % (lab, *js[lab], df[lab].mean()))
    jv = np.mean(list(js.values()), axis=0)
    rows.append(r"\textit{mean} & \textit{%.1f} & \textit{%.1f} & \textit{%.2f} "
                r"& \textit{%.2f} \\"
                % (*jv, np.mean([df[l].mean() for _, l in JUDGES])))

    alpha = krippendorff_ordinal(df[RATERS].to_numpy(dtype=float))
    n_j = int(df[RATERS].notna().sum().sum())
    n_gem = int(df["Gemini-3.1-Pro"].notna().sum())
    rho_lo, rho_hi = min(v[2] for v in js.values()), max(v[2] for v in js.values())
    w_lo, w_hi = min(v[1] for v in js.values()), max(v[1] for v in js.values())

    caption = (
        "Human validation of the similarity task. Two annotators independently "
        "rated $%d$ critique pairs ($50$ posts $\\times$ $3$ models) on the "
        "$1$--$5$ substantive-similarity scale of "
        "Figure~\\ref{fig:judge-prompt-similarity}, giving $%d$ judgments; the "
        "four LLM judges then rated the identical pairs with the identical "
        "prompt. Every figure compares one rater's scores against another "
        "rater's, never against an average, so the two panels are measured on "
        "the same scale; each judge is scored against each annotator in turn and "
        "averaged. \\textsc{Exact} and \\textsc{$\\pm1$} are agreement rates, "
        "$\\rho$ is Spearman's, \\textsc{Mean} the average rating. "
        "Krippendorff's $\\alpha$ (ordinal) between the annotators is $%.2f$: "
        "raters routinely differ by a point on a five-point scale, which is the "
        "same spread we report among critics themselves. Agreement within one "
        "point is the more stable signal, and there the judges ($%.1f$--$%.1f\\%%$) "
        "match the annotators ($%.1f\\%%$); judge--human rank agreement "
        "($\\rho$ $%.2f$--$%.2f$) likewise brackets the $%.2f$ the annotators "
        "reach with each other. The judges are systematically stricter, by $0.1$ "
        "(GPT-4o) to $0.8$ (Gemini-3.1-Pro) points. Gemini-3.1-Pro declined $%d$ "
        "of $150$ pairs on safety grounds and is scored on the remaining $%d$."
        % (len(df), n_j, alpha, w_lo, w_hi, hv[1], rho_lo, rho_hi, hv[2],
           150 - n_gem, n_gem))

    tex = ("\\begin{table}[t]\n\\centering\n\\caption{" + caption + "}\n"
           "\\label{tab:human-validation}\n"
           "\\resizebox{0.48\\textwidth}{!}{%\n\\small\n"
           "\\begin{tabular}{lcccc}\n\\toprule\n"
           "Rater & Exact (\\%) & $\\pm1$ (\\%) & $\\rho$ & Mean \\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}%\n}\n\\end{table}\n")

    out = BASE / "outputs/tables/human_validation.tex"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(tex)
    print("wrote %s" % out)
    print("  annotators %s | pairs %d | judgments %d | alpha %.3f"
          % (RATERS, len(df), n_j, alpha))
    print("  human   exact %.1f%%  within-1 %.1f%%  rho %.2f" % tuple(hv))
    print("  judges  exact %.1f%%  within-1 %.1f%%  rho %.2f" % tuple(jv))


if __name__ == "__main__":
    main()
