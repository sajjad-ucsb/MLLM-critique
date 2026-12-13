"""Validate krippendorff_ordinal against Krippendorff's canonical example.

Reference data (Content Analysis, 3rd ed.): 3 observers x 15 units, values 1-4.
Published values: nominal 0.743, ordinal 0.815, interval 0.849.
"""
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.annotation.consolidate import krippendorff_ordinal

n = np.nan
data = np.array([
    [n, n, n, n, n, 3, 4, 1, 2, 1, 1, 3, 3, n, 3],
    [1, n, 2, 1, 3, 3, 4, 3, n, n, n, n, n, n, n],
    [n, n, 2, 1, 3, 4, 4, n, 2, 1, 1, 3, 3, n, 4],
], dtype=float).T  # items x raters

got = krippendorff_ordinal(data)
print("ordinal alpha: got %.3f   expected 0.815   %s"
      % (got, "OK" if abs(got - 0.815) < 0.01 else "MISMATCH"))
