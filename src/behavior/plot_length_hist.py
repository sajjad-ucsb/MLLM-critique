"""
plot_length_hist.py — Word-count histograms per model, one subplot per prompt condition.

Usage:
    python src/behavior/plot_length_hist.py
    python src/behavior/plot_length_hist.py --out outputs/figures/length_hist.png
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

RESPONSES_DIR = Path("outputs/responses")
FIGURES_DIR   = Path("outputs/figures")

CONDITIONS = ["initial", "short", "focused", "bare", "natural", "3in1",
              "matched60", "matched45"]

CONDITION_LABELS = {
    "initial": "Open-Hinted",
    "short":   "Capped-Hinted",
    "focused": "Capped-Plain",
    "natural": "Multi-Plain",
    "3in1":    "Multi-Hinted",
    "bare":    "Unguided",
    "matched60": "Capped-Plain (30-60)",
    "matched45": "Capped-Plain (20-45)",
}

MODELS = {
    "Qwen2-VL-7B":   "Qwen2-VL-7B-Instruct",
    "LLaVA-1.6":     "llava-v1.6-mistral-7b-hf",
    "LLaVA-OV":      "llava-onevision-qwen2-7b-ov-hf",
    "Llama-3.2-11B": "Llama-3.2-11B-Vision-Instruct",
    "InternVL3-8B":  "InternVL3-8B",
    "Qwen3.5-397B":  "Qwen3.5-397B-A17B",
    "Gemma-4-31B":   "Gemma-4-31B",
}

# Llama's 3in1/natural were regenerated with a repetition penalty fix —
# use those files for this model+condition instead of the original ones.
STEM_OVERRIDES = {
    ("Llama-3.2-11B", "3in1"):    "Llama-3.2-11B-Vision-Instruct-reppen",
    ("Llama-3.2-11B", "natural"): "Llama-3.2-11B-Vision-Instruct-reppen",
}

CONDITION_COLORS = {
    "initial": "#4C72B0",
    "short":   "#DD8452",
    "focused": "#55A868",
    "natural": "#C44E52",
    "3in1":    "#8172B2",
    "bare":    "#937860",
    "matched60": "#64B5CD",
    "matched45": "#DA8BC3",
}


def load_words(model_stem: str, condition: str,
               test_ids: set | None = None) -> list[int]:
    """Word counts for benchmark posts only.

    Response files predate the OP-clean rebuild and can still hold all 1,693
    original posts; without the filter a model's distribution is drawn from a
    different post set than the human reference it is plotted against.
    """
    path = RESPONSES_DIR / f"{model_stem}_{condition}.jsonl"
    if not path.exists():
        return []
    words = []
    with open(path) as f:
        for line in f:
            rec = json.loads(line)
            if test_ids is not None and rec["post_id"] not in test_ids:
                continue
            for c in rec["critiques"]:
                words.append(len(c.split()))
    return words


def load_human_words(parquet: str = "data/processed/rpcd_filtered_op_clean.parquet",
                     test_ids: set | None = None) -> list[int]:
    df = pd.read_parquet(parquet)
    if test_ids is not None:
        df = df[df["post_id"].isin(test_ids)]
    words = []
    for crits in df["human_critiques"]:
        if crits is not None:
            for c in crits:
                words.append(len(c.split()))
    return words


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",     default="outputs/figures/length_hist.png")
    parser.add_argument("--bins",    type=int, default=40)
    parser.add_argument("--parquet", default="data/processed/rpcd_filtered_op_clean.parquet")
    parser.add_argument("--test_ids", default="data/splits/test_ids_op_clean.txt")
    # The full 7x8 grid is unreadable at page width, so the appendix splits it
    # by whether the prompt states a word budget: the uncapped conditions show
    # how long models run unprompted, the capped ones how they respond to a
    # stated range.
    parser.add_argument("--conditions", nargs="+", default=None,
                        help="subset of CONDITIONS to plot, in order")
    parser.add_argument("--panel-w", type=float, default=3.5)
    parser.add_argument("--panel-h", type=float, default=3.0)
    parser.add_argument("--xlim",   type=int, default=600)
    args = parser.parse_args()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    keep = set(Path(args.test_ids).read_text().split()) if args.test_ids else None
    conds = args.conditions or CONDITIONS
    human_words = load_human_words(args.parquet, keep)
    n_models = len(MODELS)
    n_conds  = len(conds)

    fig, axes = plt.subplots(n_models, n_conds,
                             figsize=(args.panel_w * n_conds, args.panel_h * n_models),
                             sharey=False, sharex=True)
    fig.suptitle("Critique Length Distribution (words per critique)", fontsize=14, y=1.01)

    bins = np.linspace(0, args.xlim, args.bins + 1)

    for row, (label, stem) in enumerate(MODELS.items()):
        for col, cond in enumerate(conds):
            ax = axes[row][col]
            words = load_words(STEM_OVERRIDES.get((label, cond), stem), cond, keep)

            if words:
                ax.hist(words, bins=bins, color=CONDITION_COLORS[cond],
                        alpha=0.75, edgecolor="none")
                ax.axvline(np.mean(words), color="black", lw=1.2,
                           linestyle="--", label=f"μ={np.mean(words):.0f}")

            # human reference line
            ax.axvline(np.mean(human_words), color="gray", lw=1,
                       linestyle=":", alpha=0.8, label="human μ")

            if row == 0:
                ax.set_title(CONDITION_LABELS[cond], fontsize=11)
            if col == 0:
                ax.set_ylabel(label, fontsize=10)
            ax.set_xlim(0, args.xlim)
            ax.legend(fontsize=7, loc="upper right")
            ax.tick_params(labelsize=8)

    fig.text(0.5, -0.01, "Words per critique", ha="center", fontsize=11)
    plt.tight_layout()
    plt.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
