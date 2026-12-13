"""
build_sheets_v2.py — Rebuild the human similarity-annotation sheet at the
50-posts-per-model size reported in the paper, on the OP-clean benchmark.

Why a rebuild: the original sheet was drawn from the pre-clean benchmark, so
some of its posts no longer exist and some of its pairs showed an
original-poster comment as the "human critique". Both are removed here.

Selection (preserves as much completed annotation as possible):
  * keep every post from the FIRST 50 whose pair survives — i.e. the post is in
    the OP-clean benchmark AND neither model's pair used an OP-authored
    critique. Both annotators already graded these.
  * top up to 50 posts from the SECOND 50 in original sheet order. Only the
    annotator who stopped at 50 posts needs to grade these.

Existing rows are copied VERBATIM — same critique text, same A/B assignment — so
previously recorded scores stay valid. Only the newly added model's rows and the
top-up posts are blank.

A third model (Qwen3.5-397B) is added for all 50 posts, paired with the clean
human references using the same max-cosine rule as build_sheets.py.

    python src/annotation/build_sheets_v2.py

Outputs (outputs/annotation_v2/):
    sheet.xlsx   blinded sheet, one score column per annotator
    key.csv      row_id -> post_id / model / indices / provenance
    images/      the 50 post images
"""

import json
import random
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.evaluation.metrics import bertscore_batch  # noqa: E402

BASE       = Path(".")
OLD_SHEET  = BASE / "outputs/annotation/sheet.csv"
OLD_KEY    = BASE / "outputs/annotation/key.csv"
# completed first-round annotation workbook (not distributed: contains annotator scores)
SCORES_XLSX = BASE / "outputs/annotation/scores.xlsx"
SCORES_SHEET = "Annotator1"
CLEAN_PARQ = BASE / "data/processed/rpcd_filtered_op_clean.parquet"
ORIG_PARQ  = BASE / "data/processed/rpcd_filtered.parquet"
CLEAN_IDS  = BASE / "data/splits/test_ids_op_clean.txt"
OP_FLAGGED = BASE / "outputs/results/op_authored_critiques.csv"
IMAGES_SRC = BASE / "data/raw/images"
OUT_DIR    = BASE / "outputs/annotation_v2"

N_POSTS = 50
NEW_MODEL = "Qwen3.5-397B-A17B"
MODEL_ORDER = ["Qwen2-VL-7B-Instruct", "InternVL3-8B", NEW_MODEL]
# existing annotators keep their column; a blank column is added for a third
ANNOTATORS = ["Annotator1", "Annotator2", "Annotator3"]


def select_posts(m: pd.DataFrame) -> list[str]:
    order = {p: i for i, p in enumerate(dict.fromkeys(m.sort_values("row_id").post_id))}
    m = m.assign(rank=m.post_id.map(order))
    g = m.groupby("post_id").agg(rank=("rank", "first"),
                                 in_clean=("in_clean", "all"),
                                 no_op=("is_op", lambda s: (~s).all()))
    usable = g[g.in_clean & g.no_op]
    first = usable[usable["rank"] < 50].sort_values("rank")
    need = N_POSTS - len(first)
    second = usable[usable["rank"] >= 50].sort_values("rank").head(need)
    print(f"  kept from first 50 : {len(first)} posts (already graded by both)")
    print(f"  added from second 50: {len(second)} posts (second annotator must grade)")
    return list(first.index) + list(second.index)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "images").mkdir(exist_ok=True)

    sheet = pd.read_csv(OLD_SHEET)
    key = pd.read_csv(OLD_KEY)
    scores = pd.read_excel(SCORES_XLSX, sheet_name=SCORES_SHEET)
    score_cols = [c for c in scores.columns if str(c).lower().startswith("score")]
    scores = scores[["row_id"] + score_cols + (["notes"] if "notes" in scores else [])]

    m = sheet.merge(key, on="row_id").merge(scores, on="row_id", how="left")
    clean = set(CLEAN_IDS.read_text().split())
    flag = pd.read_csv(OP_FLAGGED)
    op = set(zip(flag.post_id, flag.critique_idx))
    m["is_op"] = [(p, i) in op for p, i in zip(m.post_id, m.human_critique_idx)]
    m["in_clean"] = m.post_id.isin(clean)

    print("selecting posts:")
    sel = select_posts(m)
    assert len(sel) == N_POSTS, len(sel)

    cdf = pd.read_parquet(CLEAN_PARQ).set_index("post_id")
    new_resp = {json.loads(l)["post_id"]: json.loads(l)["critiques"]
                for l in open(BASE / f"outputs/responses/{NEW_MODEL}_focused.jsonl")}

    rows, key_rows = [], []
    rid = 1
    for post_id in sel:
        post = cdf.loc[post_id]
        human = list(post["human_critiques"])
        img_name = f"post_{post_id}.jpg"

        for model in MODEL_ORDER:
            if model != NEW_MODEL:
                # carry the original row over untouched so its scores remain valid
                src = m[(m.post_id == post_id) & (m.model_name == model)].iloc[0]
                row = {"row_id": rid, "image_filename": img_name,
                       "post_title": src.post_title, "post_body": src.post_body,
                       "critique_a": src.critique_a, "critique_b": src.critique_b}
                for a in ANNOTATORS:
                    col = f"score-{a}"
                    row[col] = src[col] if col in src.index and pd.notna(src.get(col)) else ""
                row["notes"] = src["notes"] if "notes" in src.index and pd.notna(src.get("notes")) else ""
                key_rows.append({"row_id": rid, "post_id": post_id, "model_name": model,
                                 "vlm_critique_idx": src.vlm_critique_idx,
                                 "human_critique_idx": src.human_critique_idx,
                                 "a_source": src.a_source, "b_source": src.b_source,
                                 "bertscore": src.bertscore, "provenance": "carried",
                                 "orig_row_id": int(src.row_id)})
            else:
                vlm = new_resp[post_id]
                pairs = [(i, j) for i in range(len(vlm)) for j in range(len(human))]
                sc = bertscore_batch([vlm[i] for i, _ in pairs],
                                     [human[j] for _, j in pairs])
                k = max(range(len(pairs)), key=lambda t: sc[t])
                vi, hi = pairs[k]
                rng = random.Random(f"{post_id}|{model}")
                vlm_is_a = rng.random() < 0.5
                row = {"row_id": rid, "image_filename": img_name,
                       "post_title": post["post_title"], "post_body": post["post_body"],
                       "critique_a": vlm[vi] if vlm_is_a else human[hi],
                       "critique_b": human[hi] if vlm_is_a else vlm[vi]}
                for a in ANNOTATORS:
                    row[f"score-{a}"] = ""
                row["notes"] = ""
                key_rows.append({"row_id": rid, "post_id": post_id, "model_name": model,
                                 "vlm_critique_idx": vi, "human_critique_idx": hi,
                                 "a_source": "vlm" if vlm_is_a else "human",
                                 "b_source": "human" if vlm_is_a else "vlm",
                                 "bertscore": sc[k], "provenance": "new",
                                 "orig_row_id": ""})
            rows.append(row)
            rid += 1

        src_img = IMAGES_SRC / f"{post_id}.jpg"
        if src_img.exists():
            shutil.copy(src_img, OUT_DIR / "images" / img_name)

    cols = (["row_id", "image_filename", "post_title", "post_body",
             "critique_a", "critique_b"]
            + [f"score-{a}" for a in ANNOTATORS] + ["notes"])
    out = pd.DataFrame(rows)[cols]
    out.to_excel(OUT_DIR / "sheet.xlsx", index=False)
    out.to_csv(OUT_DIR / "sheet.csv", index=False)
    pd.DataFrame(key_rows).to_csv(OUT_DIR / "key.csv", index=False)

    print(f"\nwrote {len(out)} rows ({N_POSTS} posts x {len(MODEL_ORDER)} models)")
    for a in ANNOTATORS:
        filled = (out[f"score-{a}"].astype(str).str.strip() != "").sum()
        print(f"  score-{a:<12} pre-filled {filled:3d} / {len(out)}  -> {len(out)-filled} to grade")


if __name__ == "__main__":
    main()
