"""
aspect_coverage.py — Per-aspect coverage analysis of photo critiques.

Keyword-based classifier tags each critique with which photographic aspects it
covers: composition, lighting, color, exposure, technique, mood, subject.
Computes coverage frequency per model and for human critiques.

Usage:
    python src/behavior/aspect_coverage.py                        # all response files
    python src/behavior/aspect_coverage.py --suffix initial       # only *_initial.jsonl
    python src/behavior/aspect_coverage.py --files outputs/responses/Qwen2-VL-7B-Instruct_initial.jsonl
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

RESPONSES_DIR = Path("outputs/responses")
RESULTS_DIR   = Path("outputs/results")

# ---------------------------------------------------------------------------
# Keyword taxonomy
# ---------------------------------------------------------------------------

ASPECTS: dict[str, list[str]] = {
    "composition": [
        "composition", "framing", "frame", "rule of thirds", "leading line",
        "symmetr", "balance", "foreground", "background", "depth",
        "perspective", "crop", "angle", "negative space", "diagonal",
        "centered", "off.center", "horizon", "layering", "overlap",
        "visual weight", "placement", "arrange",
    ],
    "lighting": [
        "lighting", r"\blight\b", "shadow", "highlight", "backlit",
        "rim light", "natural light", "artificial light", "sunlight",
        "golden hour", "flash", "lamp", "illuminat", "silhouette",
        "hard light", "soft light", "diffuse", "direction of light",
    ],
    "color": [
        r"\bcolor\b", r"\bcolour\b", "hue", "saturation", "tone", "tint",
        "vibrant", "muted", "warm", "cool", "palette", "monochrome",
        "black.and.white", r"\bb&w\b", "sepia", "faded", "desaturat",
        "colorful", "colour grading", "color grading",
    ],
    "exposure": [
        "exposure", "overexposed", "underexposed", "blown.out", "blown out",
        "clipped", "histogram", r"\bstop\b", r"\bEV\b", "dynamic range",
        "highlights clipped", "shadows clipped", "correctly exposed",
        "well.exposed",
    ],
    "technique": [
        "sharpness", "sharp", r"\bfocus\b", "depth of field", r"\bdof\b",
        "bokeh", r"\bblur\b", "noise", "grain", r"\bISO\b", "aperture",
        "shutter", "f.stop", r"\blens\b", "vignette", "chromatic aberration",
        "distortion", "motion blur", "long exposure", "handheld", "tripod",
        "post.process", "edit", "retouch",
    ],
    "mood": [
        "mood", "emotion", "feeling", "atmosphere", "storytelling", "story",
        "narrative", "impact", "evocative", "melanchol", "joyful", "serene",
        "dramatic", "tension", "energy", r"\bvibe\b", "intimacy", "powerful",
        "compelling", "captivat", "engage",
    ],
    "subject": [
        "subject", "portrait", "landscape", "still life", r"\banimal\b",
        "wildlife", "street", "architecture", "object", "focal point",
        "eye contact", r"\bpose\b", "expression", "person", "people",
        "model", "face", "figure", "character",
    ],
}

# Pre-compile patterns for speed
_PATTERNS: dict[str, list[re.Pattern]] = {
    aspect: [re.compile(kw, re.IGNORECASE) for kw in keywords]
    for aspect, keywords in ASPECTS.items()
}


def tag_critique(text: str) -> dict[str, bool]:
    """Return {aspect: bool} for each aspect."""
    return {
        aspect: any(p.search(text) for p in patterns)
        for aspect, patterns in _PATTERNS.items()
    }


def coverage_stats(critiques: list[str]) -> dict[str, float]:
    """Fraction of critiques covering each aspect."""
    if not critiques:
        return {a: 0.0 for a in ASPECTS}
    tags = [tag_critique(c) for c in critiques]
    return {
        aspect: float(np.mean([t[aspect] for t in tags]))
        for aspect in ASPECTS
    }


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_vlm_critiques(path: Path, test_ids: set[str] | None = None) -> list[str]:
    """Critiques for the benchmark posts only.

    Response files predate the OP-clean rebuild and can still hold all 1,693
    original posts. Without the test_ids filter a model is scored on 1,693 posts
    while the human baseline is scored on the 1,227 that survived, which silently
    compares the two sides on different post sets.
    """
    critiques = []
    with open(path) as f:
        for line in f:
            rec = json.loads(line)
            if test_ids is not None and rec["post_id"] not in test_ids:
                continue
            critiques.extend(rec["critiques"])
    return critiques


def load_human_critiques(parquet: Path, test_ids: set[str]) -> list[str]:
    df = pd.read_parquet(parquet)
    df = df[df["post_id"].isin(test_ids)]
    critiques = []
    for row in df["human_critiques"]:
        if row is not None:
            critiques.extend(list(row))
    return critiques


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def print_table(results: dict[str, dict[str, float]]):
    aspects = list(ASPECTS.keys())
    col_w = 12
    name_w = 42

    header = f"{'Model':<{name_w}}" + "".join(f"{a:>{col_w}}" for a in aspects)
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for name, stats in results.items():
        row = f"{name:<{name_w}}" + "".join(f"{stats[a]*100:>{col_w}.1f}" for a in aspects)
        print(row)
    print("=" * len(header))
    print(f"{'(% of critiques covering aspect)':<{name_w}}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet",   default="data/processed/rpcd_filtered_op_clean.parquet")
    parser.add_argument("--test_ids",  default="data/splits/test_ids_op_clean.txt")
    parser.add_argument("--suffix",    default=None,
                        help="Filter response files by suffix (e.g. initial, short, 3in1)")
    parser.add_argument("--files",     nargs="*", default=None,
                        help="Explicit list of response JSONL files")
    parser.add_argument("--output",    default="outputs/results/aspect_coverage.json")
    args = parser.parse_args()

    test_ids = set(Path(args.test_ids).read_text().splitlines())

    # Collect response files
    if args.files:
        paths = [Path(p) for p in args.files]
    elif args.suffix:
        paths = sorted(RESPONSES_DIR.glob(f"*_{args.suffix}.jsonl"))
    else:
        paths = sorted(RESPONSES_DIR.glob("*.jsonl"))

    results: dict[str, dict[str, float]] = {}

    # Human baseline
    print("Loading human critiques...")
    human_crits = load_human_critiques(Path(args.parquet), test_ids)
    results["human"] = coverage_stats(human_crits)
    print(f"  {len(human_crits)} human critiques tagged")

    # VLM models
    for path in paths:
        name = path.stem
        print(f"Loading {name}...")
        crits = load_vlm_critiques(path, test_ids)
        results[name] = coverage_stats(crits)
        print(f"  {len(crits)} critiques tagged")

    # Save
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {args.output}")

    print_table(results)


if __name__ == "__main__":
    main()
