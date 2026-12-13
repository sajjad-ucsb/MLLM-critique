"""
plot_length_1x5.py — 1×5 word-count histogram:
  [Human | Gemma Capped-Plain | Qwen3.5 Capped-Plain | Gemma Unguided | Qwen3.5 Unguided]

Usage:
    python src/behavior/plot_length_1x5.py
    python src/behavior/plot_length_1x5.py --out outputs/figures/length_hist_1x5.png
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESPONSES_DIR = Path("outputs/responses")
FIGURES_DIR   = Path("outputs/figures")

GEMMA_STEM = "Gemma-4-31B"
QWEN3_STEM = "Qwen3.5-397B-A17B"

PANELS = [
    # (title,                        stem,        condition, color)
    ("Human",                        None,        None,      "#4C72B0"),
    ("Gemma-4-31B — Capped-Plain",   GEMMA_STEM,  "focused", "#55A868"),
    ("Qwen3.5-397B — Capped-Plain",  QWEN3_STEM,  "focused", "#55A868"),
    ("Gemma-4-31B — Unguided",       GEMMA_STEM,  "bare",    "#937860"),
    ("Qwen3.5-397B — Unguided",      QWEN3_STEM,  "bare",    "#937860"),
]


def load_words(stem: str, condition: str,
               test_ids: set | None = None) -> list[int]:
    """Word counts for benchmark posts only; see plot_length_hist.load_words."""
    path = RESPONSES_DIR / f"{stem}_{condition}.jsonl"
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
    parser.add_argument("--out",  default="outputs/figures/length_hist_1x5.pdf")
    parser.add_argument("--bins", type=int, default=40)
    parser.add_argument("--parquet", default="data/processed/rpcd_filtered_op_clean.parquet")
    parser.add_argument("--test_ids", default="data/splits/test_ids_op_clean.txt")
    parser.add_argument("--xlim", type=int, default=600)
    args = parser.parse_args()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    keep = set(Path(args.test_ids).read_text().split()) if args.test_ids else None
    human_words = load_human_words(args.parquet, keep)
    bins = np.linspace(0, args.xlim, args.bins + 1)
    human_mean = np.mean(human_words)

    fig, axes = plt.subplots(1, 5, figsize=(18, 3.5), sharey=False, sharex=True)

    for ax, (title, stem, cond, color) in zip(axes, PANELS):
        words = human_words if stem is None else load_words(stem, cond, keep)

        if words:
            ax.hist(words, bins=bins, color=color, alpha=0.75, edgecolor="none")
            mu = np.mean(words)
            ax.axvline(mu, color="black", lw=1.4, linestyle="--",
                       label=f"μ={mu:.0f}")

        if stem is not None:
            ax.axvline(human_mean, color="gray", lw=1, linestyle=":",
                       alpha=0.8, label=f"human μ={human_mean:.0f}")

        ax.set_title(title, fontsize=11)
        ax.set_xlim(0, args.xlim)
        ax.legend(fontsize=8, loc="upper right")
        ax.tick_params(labelsize=8)
        ax.set_xlabel("Words per critique", fontsize=9)

    axes[0].set_ylabel("Count", fontsize=10)
    plt.tight_layout()
    plt.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
