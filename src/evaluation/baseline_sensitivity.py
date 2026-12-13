"""
baseline_sensitivity.py — Sensitivity of the leave-one-out human agreement
baseline, given that each post has only three human critiques.

Three separate questions, which a single confidence interval does not cover:

  1. per-image dispersion   How noisy is the estimate for one image? Very: the
                            per-image standard deviation is large.
  2. precision of the mean  How stable is the reported number? The paper reports
                            a mean over ~1,200 images, so the standard error is
                            small. Reported as a normal-approximation interval
                            and as a nonparametric bootstrap over images.
  3. reference-count bias   How would the baseline change with more than three
                            critiques per post? Recomputing it with one
                            reference instead of two shows the direction: the
                            quantity grows with the number of references, so
                            three critiques give a downward-biased estimate of
                            human agreement rather than an unstable one.

    python src/evaluation/baseline_sensitivity.py
"""

import json
from pathlib import Path

import numpy as np

MATRICES = Path("outputs/results_op_clean/matrices/human_baseline.npz")
OUT = Path("outputs/results/baseline_sensitivity.json")
METRICS = ["rouge_l", "bertscore", "bertscore_real", "bleurt"]
LABEL = {"rouge_l": "ROUGE-L", "bertscore": "SBERT-cos",
         "bertscore_real": "BERTScore", "bleurt": "BLEURT"}
B = 10000
SEED = 42


def main():
    z = np.load(MATRICES, allow_pickle=True)
    rng = np.random.default_rng(SEED)
    report = {}

    print(f"human agreement baseline, n = {z['rouge_l'].shape[0]} posts, "
          f"{B:,} bootstrap resamples\n")
    print("%-11s %8s %8s %8s %-22s %-22s %9s" % (
        "metric", "mean", "per-img", "SE", "95% CI (normal)",
        "95% CI (bootstrap)", "k=1 ref"))

    for m in METRICS:
        H = z[m]                                  # (n, 3, 2)
        per_post = np.nanmax(H, axis=2).mean(axis=1)   # best-of-2, published
        k1 = np.nanmean(H, axis=(1, 2))                # single reference

        mean = per_post.mean()
        sd = per_post.std(ddof=1)
        se = sd / np.sqrt(len(per_post))
        lo_n, hi_n = mean - 1.96 * se, mean + 1.96 * se

        idx = rng.integers(0, len(per_post), size=(B, len(per_post)))
        boot = per_post[idx].mean(axis=1)
        lo_b, hi_b = np.percentile(boot, [2.5, 97.5])

        report[m] = {
            "mean": float(mean), "per_image_sd": float(sd), "sem": float(se),
            "ci95_normal": [float(lo_n), float(hi_n)],
            "ci95_bootstrap": [float(lo_b), float(hi_b)],
            "mean_one_reference": float(k1.mean()),
            "gain_from_second_reference": float(mean - k1.mean()),
            "n": int(len(per_post)),
        }
        print("%-11s %8.4f %8.4f %8.4f [%8.4f, %8.4f] [%8.4f, %8.4f] %9.4f" % (
            LABEL[m], mean, sd, se, lo_n, hi_n, lo_b, hi_b, k1.mean()))

    print("\nreference-count sensitivity (how the baseline grows with references):")
    for m in METRICS:
        r = report[m]
        print("  %-11s 1 reference %.4f  ->  2 references %.4f   (+%.4f)" % (
            LABEL[m], r["mean_one_reference"], r["mean"],
            r["gain_from_second_reference"]))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
