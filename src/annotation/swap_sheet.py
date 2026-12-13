"""Write a copy of an annotation sheet with critique A and B swapped.

Used for the position-bias check on the usefulness judge: a judge whose verdict
follows the critique rather than the slot should flip its A/B answer.

    python src/annotation/swap_sheet.py outputs/annotation_clean/sheet.csv
    # -> outputs/annotation_clean/sheet_swapped.csv
"""
import sys
from pathlib import Path

import pandas as pd

def main():
    src = Path(sys.argv[1])
    df = pd.read_csv(src)
    df[["critique_a", "critique_b"]] = df[["critique_b", "critique_a"]].values
    out = src.with_name(src.stem + "_swapped.csv")
    df.to_csv(out, index=False)
    print(f"wrote {out} ({len(df)} rows)")


if __name__ == "__main__":
    main()
