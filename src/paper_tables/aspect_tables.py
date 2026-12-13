"""
aspect_tables.py — Rebuild the two aspect-coverage tables on the OP-clean
benchmark.

Both tables are lexicon-based counts over already-generated critiques, so they
need no API calls: only the human reference set changed (comments written by the
submitting user are now excluded), plus two models added.

Table 4 gains a third block. The paper compares Capped-Plain against
Capped-Hinted to show that naming the aspects inflates coverage; adding
Capped-Plain at the human word range separates that effect from the length
effect, since a model writing 60 words rather than 150 has less room to cover
seven aspects regardless of what the prompt asks for.

    python src/paper_tables/aspect_tables.py

Writes outputs/tables/table4_aspect_coverage.tex and table5_aspect_multi.tex
"""

import json
from pathlib import Path

RESULTS = Path("outputs/results")
OUT = Path("outputs/tables")

ASPECTS = ["composition", "lighting", "color", "exposure", "technique", "mood",
           "subject"]
HEADS = ["Comp.", "Light.", "Color", "Expo.", "Tech.", "Mood", "Subj."]

MODELS = {
    "Qwen2-VL-7B-Instruct": "Qwen2-VL-7B",
    "llava-v1.6-mistral-7b-hf": "LLaVA-1.6-Mistral-7B",
    "llava-onevision-qwen2-7b-ov-hf": "LLaVA-OneVision-7B",
    "InternVL3-8B": "InternVL3-8B",
    "Llama-3.2-11B-Vision-Instruct": "Llama-3.2-11B-Vision",
    "Qwen3.5-397B-A17B": "Qwen3.5-397B",
    "Gemma-4-31B": "Gemma-4-31B",
}


def load(cond):
    return json.loads((RESULTS / f"aspect_coverage_opclean_{cond}.json").read_text())


def row(label, vals, avg=False):
    cells = " & ".join(f"{v:.1f}" for v in vals)
    if avg:
        cells += f" & {sum(vals) / len(vals):.1f}"
    return f"{label:<20} & {cells} \\\\"


# GPT-5.5, the one closed-weight model, was run in the primary condition only.
GPT_ONLY = {"focused": [("Kimi-K2.6", "Kimi-K2.6"),
                        ("GPT-5.5", "GPT-5.5")]}


def block(cond, want_avg):
    d = load(cond)
    out = []
    for stem, label in list(MODELS.items()) + GPT_ONLY.get(cond, []):
        key = f"{stem}_{cond}"
        if key not in d:
            print(f"  [warn] missing {key}")
            continue
        out.append(row(label, [100 * d[key][a] for a in ASPECTS], want_avg))
    return out


def human_row(want_avg):
    d = load("focused")
    hk = next(k for k in d if k.lower().startswith("human"))
    return row(r"\textit{Human}", [100 * d[hk][a] for a in ASPECTS], want_avg)


def table(caption, label, blocks, want_avg):
    ncol = len(ASPECTS) + (1 if want_avg else 0)
    heads = HEADS + ([r"\textit{Avg.}"] if want_avg else [])
    L = [r"\begin{table}[t]", r"\centering", r"\caption{" + caption + r"}",
         r"\label{" + label + r"}",
         r"\resizebox{0.47\textwidth}{!}{%",
         r"\begin{tabular}{l" + "c" * ncol + r"}", r"\toprule",
         "& " + " & ".join(heads) + r" \\", r"\midrule",
         human_row(want_avg), r"\midrule"]
    for i, (cond, name) in enumerate(blocks):
        L.append(r"\multicolumn{%d}{l}{\textit{%s}} \\" % (ncol + 1, name))
        L.append(r"\midrule")
        L += block(cond, want_avg)
        if i < len(blocks) - 1:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"]
    return "\n".join(L)


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    t4 = table(
        "Aspect coverage (\\%) by condition on the OP-clean benchmark "
        "($N{=}1{,}227$). Each cell is the fraction of critiques that address "
        "the given aspect, averaged over posts. \\textit{Human} is the "
        "reference baseline, now excluding comments written by the submitting "
        "user. \\textsc{Capped-Plain} omits the aspect list; "
        "\\textsc{Capped-Hinted} includes it; both cap length at 50--150 words. "
        "The third block holds the plain prompt fixed and cuts the word budget "
        "to the human range, separating the effect of naming the aspects from "
        "the effect of having room to cover them.",
        "tab:aspect-coverage",
        [("focused", "Capped-Plain (50--150)"),
         ("short", "Capped-Hinted (50--150)"),
         ("matched60", "Capped-Plain (30--60)")],
        want_avg=False)

    t5 = table(
        "Aspect coverage (\\%) under the multi-critique conditions on the "
        "OP-clean benchmark ($N{=}1{,}227$). Each cell is the fraction of "
        "critiques that address the given aspect. \\textit{Human} is the "
        "reference baseline. \\textsc{Multi-Plain} and \\textsc{Multi-Hinted} "
        "both produce three critiques in a single pass, without and with an "
        "explicit aspect hint respectively. \\textit{Avg.} is the mean across "
        "the seven aspects.",
        "tab:aspect-coverage-multi",
        [("natural", "Multi-Plain"), ("3in1", "Multi-Hinted")],
        want_avg=True)

    (OUT / "table4_aspect_coverage.tex").write_text(t4 + "\n")
    (OUT / "table5_aspect_multi.tex").write_text(t5 + "\n")
    print(f"wrote {OUT}/table4_aspect_coverage.tex and table5_aspect_multi.tex")
    print(t4)
    print()
    print(t5)


if __name__ == "__main__":
    main()
