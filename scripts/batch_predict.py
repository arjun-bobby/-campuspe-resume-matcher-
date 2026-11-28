"""Score a CSV of (resume, job description) pairs.

Usage:
    python scripts/batch_predict.py pairs.csv predictions.csv [--resume-col resume] [--jd-col job_description]

Writes the input columns plus pred_score, pred_label, the 3 probabilities, matched / missing items and warnings.
If the input has a `label` column (Suitable / Partially Suitable / Unsuitable), macro-F1 and accuracy are printed.
"""
import argparse
import json
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from matcher import predict  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input_csv")
    ap.add_argument("output_csv")
    ap.add_argument("--resume-col", default="resume")
    ap.add_argument("--jd-col", default="job_description")
    a = ap.parse_args()
    df = pd.read_csv(a.input_csv)
    rows, t0 = [], time.perf_counter()
    for r, j in zip(df[a.resume_col], df[a.jd_col]):
        o = predict(r, j)  # never raises; odd inputs come back with warnings
        rows.append({"pred_score": o["score"], "pred_label": o["label"],
                     **{f"p_{k}": v for k, v in o["probabilities"].items()},
                     "matched_skills": "; ".join(o["matched_skills"]),
                     "missing_mandatory": json.dumps(o["missing_mandatory_requirements"]),
                     "experience_status": o["experience_assessment"]["status"],
                     "qualification_status": o["qualification_assessment"]["status"],
                     "input_valid": o["input_valid"], "warnings": " | ".join(o["explanation"]["warnings"])})
    out = pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    out.to_csv(a.output_csv, index=False)
    print(f"{len(out)} pairs scored in {time.perf_counter() - t0:.1f}s -> {a.output_csv}")
    if "label" in df.columns:
        from sklearn.metrics import accuracy_score, f1_score
        print("macro-F1 %.4f  accuracy %.4f" % (f1_score(df["label"], out["pred_label"], average="macro"),
                                                accuracy_score(df["label"], out["pred_label"])))


if __name__ == "__main__":
    main()
