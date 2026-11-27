"""Load raw CSVs, fix data-quality issues, assign group ids, save data/processed/pairs.parquet.

Data-quality steps (numbers are printed and copied into DATA.md):
  1. Exact duplicate rows removed.
  2. Same (resume, JD) pair with conflicting labels -> dropped (can't know the truth).
  3. Near-duplicate documents (same JD re-posted with whitespace/punctuation edits)
     share a group id, so group-aware splits cannot leak them across folds.
  4. Text cleaning (glued headers, unicode) happens in matcher.text.clean_text.
"""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from matcher.text import group_key  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
LABELS = {"No Fit": 0, "Potential Fit": 1, "Good Fit": 2}
LABEL_NAMES = ["Unsuitable", "Partially Suitable", "Suitable"]


def main():
    raw = os.path.join(ROOT, "data", "raw")
    tr = pd.read_csv(os.path.join(raw, "train.csv")).assign(split="train")
    te = pd.read_csv(os.path.join(raw, "test.csv")).assign(split="test")
    df = pd.concat([tr, te], ignore_index=True)
    stats = {"raw_rows": {"train": len(tr), "test": len(te)}}

    df = df.rename(columns={"resume_text": "resume", "job_description_text": "jd"})
    df["y"] = df["label"].map(LABELS)
    assert df["y"].notna().all(), "unexpected label value"

    before = len(df)
    df = df.drop_duplicates(subset=["resume", "jd", "label", "split"])
    stats["exact_duplicates_removed"] = before - len(df)

    n_lab = df.groupby(["resume", "jd"])["y"].transform("nunique")
    stats["conflicting_label_rows_removed"] = int((n_lab > 1).sum())
    df = df[n_lab == 1]
    before = len(df)
    df = df.drop_duplicates(subset=["resume", "jd"])  # same pair in both splits
    stats["same_pair_both_splits_removed"] = before - len(df)

    # Group ids based on a whitespace/punctuation-insensitive key.
    for col, gid in [("resume", "resume_id"), ("jd", "jd_id")]:
        keys = df[col].map(group_key)
        df[gid] = keys.astype("category").cat.codes
        stats[f"unique_{col}_texts"] = int(df[col].nunique())
        stats[f"unique_{col}_groups"] = int(df[gid].nunique())

    # Leakage audit between official splits.
    tr_j = set(df.loc[df.split == "train", "jd_id"]); te_j = set(df.loc[df.split == "test", "jd_id"])
    tr_r = set(df.loc[df.split == "train", "resume_id"]); te_r = set(df.loc[df.split == "test", "resume_id"])
    stats["jd_groups_in_both_splits"] = len(tr_j & te_j)
    stats["resume_groups_in_both_splits"] = len(tr_r & te_r)
    # Near-duplicate JDs that appear in BOTH splits leak information; move those test rows
    # out of the test set (they are dropped rather than silently kept).
    leak = df["split"].eq("test") & df["jd_id"].isin(tr_j)
    stats["test_rows_dropped_for_jd_leak"] = int(leak.sum())
    df = df[~leak]

    stats["final_rows"] = df["split"].value_counts().to_dict()
    stats["final_label_counts"] = {s: df[df.split == s]["label"].value_counts().to_dict() for s in ["train", "test"]}
    df = df.reset_index(drop=True)
    df["pair_id"] = df.index
    out = os.path.join(ROOT, "data", "processed")
    os.makedirs(out, exist_ok=True)
    df[["pair_id", "split", "resume", "jd", "label", "y", "resume_id", "jd_id"]].to_parquet(
        os.path.join(out, "pairs.parquet"), index=False)
    with open(os.path.join(out, "data_quality.json"), "w") as f:
        json.dump(stats, f, indent=2, default=int)
    print(json.dumps(stats, indent=2, default=int))


if __name__ == "__main__":
    main()
