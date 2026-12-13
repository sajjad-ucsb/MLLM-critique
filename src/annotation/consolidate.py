"""Consolidate the completed annotator sheets and report agreement.

Input : outputs/annotation_v2/completed/*.xlsx  (one tab per annotator)
Output: outputs/annotation_v2/human_scores.csv  (row_id, per-annotator, mean)

Every pair count and agreement statistic quoted in the paper is computed here
rather than written by hand.
"""
import glob
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[2]
V2 = BASE / "outputs/annotation_v2"
# One tab per annotator in the completed workbook. The paper analyses two
# independent annotators; any tab listed in EXCLUDED is loaded into the raw CSV
# but never scored.
RATERS = ["Annotator1", "Annotator2"]
EXCLUDED: list[str] = []


def load() -> pd.DataFrame:
    xl = pd.ExcelFile(glob.glob(str(V2 / "completed/*.xlsx"))[0])
    out = None
    for r in RATERS + EXCLUDED:
        df = xl.parse(r)
        col = next(c for c in df.columns
                   if str(c).lower().startswith("score") or str(c) == "Score")
        sub = df[["row_id", col]].rename(columns={col: r})
        sub[r] = pd.to_numeric(sub[r], errors="coerce")
        out = sub if out is None else out.merge(sub, on="row_id")
    key = pd.read_csv(V2 / "key.csv")[["row_id", "post_id", "model_name"]]
    return out.merge(key, on="row_id")


def krippendorff_ordinal(M: np.ndarray) -> float:
    """Krippendorff's alpha for ordinal data; M is items x raters, NaN = missing."""
    vals = np.arange(1, 6)
    # coincidence matrix over pairs of ratings within the same item
    O = np.zeros((5, 5))
    for row in M:
        r = row[~np.isnan(row)]
        m = len(r)
        if m < 2:
            continue
        for a, b in itertools.permutations(r, 2):
            O[int(a) - 1, int(b) - 1] += 1.0 / (m - 1)
    n = O.sum()
    nc = O.sum(axis=1)

    def delta(c, k):
        """Ordinal metric: squared distance through the marginal ranks."""
        lo, hi = min(c, k), max(c, k)
        s = nc[lo:hi + 1].sum() - (nc[lo] + nc[hi]) / 2.0
        return s ** 2

    D = np.array([[delta(c, k) for k in range(5)] for c in range(5)])
    Do = (O * D).sum() / n
    De = 0.0
    for c in range(5):
        for k in range(5):
            if c != k:
                De += nc[c] * nc[k] * D[c, k]
    De /= n * (n - 1)
    return 1.0 - Do / De if De else float("nan")


def main() -> None:
    df = load()
    M = df[RATERS].to_numpy(dtype=float)
    df["human_mean"] = np.nanmean(M, axis=1)
    df.to_csv(V2 / "human_scores.csv", index=False)

    n_items = len(df)
    n_judg = int((~np.isnan(M)).sum())
    print("pairs evaluated      : %d  (%d posts x %d models)"
          % (n_items, df.post_id.nunique(), df.model_name.nunique()))
    print("annotators           : %d   judgments: %d/%d"
          % (len(RATERS), n_judg, n_items * len(RATERS)))
    print("complete triples     : %d" % int((~np.isnan(M)).all(axis=1).sum()))
    print()
    for r in RATERS:
        v = df[r].dropna()
        print("  %-9s n=%3d  mean %.2f  sd %.2f" % (r, len(v), v.mean(), v.std()))
    print()

    print("pairwise agreement")
    ex, w1, rho = [], [], []
    for a, b in itertools.combinations(RATERS, 2):
        m = df[[a, b]].dropna()
        d = (m[a] - m[b]).abs()
        e, o = (d == 0).mean(), (d <= 1).mean()
        s = m[a].corr(m[b], method="spearman")
        ex.append(e); w1.append(o); rho.append(s)
        print("  %-9s vs %-9s exact %4.1f%%  within-1 %5.1f%%  rho %.2f"
              % (a, b, 100 * e, 100 * o, s))
    print("  %-22s exact %4.1f%%  within-1 %5.1f%%  rho %.2f"
          % ("mean", 100 * np.mean(ex), 100 * np.mean(w1), np.mean(rho)))
    print()
    print("Krippendorff alpha (ordinal): %.3f" % krippendorff_ordinal(M))
    print()
    print("human mean score by model")
    for m, g in df.groupby("model_name"):
        print("  %-24s %.2f" % (m, g.human_mean.mean()))
    print("\nwrote %s" % (V2 / "human_scores.csv"))


if __name__ == "__main__":
    main()
