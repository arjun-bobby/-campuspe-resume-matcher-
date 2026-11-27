"""Pick the final model from repeated grouped CV and save models/model.joblib.

Selection rule (train split only, test never used): highest mean repeated-CV macro-F1
using the score cut-offs (exactly how predict() assigns labels).
"""
import json
import os
import sys

import joblib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.evaluate import make  # noqa: E402
from scripts.train import FEATURES, load  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def main():
    rep = json.load(open(os.path.join(ROOT, "reports", "repeated_cv.json")))
    exp = {e["name"]: e for e in json.load(open(os.path.join(ROOT, "reports", "experiments.json")))["experiments"]}
    best = max(rep, key=lambda r: r["macro_f1_score_cuts_mean"])
    e = exp[best["name"]]
    df, inter = load()
    m = df.split.eq("train").to_numpy()
    d = df[m]
    model = make(e["family"], e["config"]).fit(d[FEATURES], inter[m], d.y.to_numpy())
    fz = joblib.load(os.path.join(ROOT, "data", "processed", "featurizer_trainsplit.pkl"))
    artefact = {"featurizer": fz, "model": model, "explainer": model, "cuts": e["cuts"],
                "feature_names": FEATURES, "family": e["family"], "name": e["name"], "config": e["config"],
                "cv_macro_f1": best["macro_f1_score_cuts_mean"], "repeated_cv": best,
                "trained_on": "official train split (6,228 pairs)",
                "label_names": ["Unsuitable", "Partially Suitable", "Suitable"]}
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    joblib.dump(artefact, os.path.join(ROOT, "models", "model.joblib"), compress=3)
    print("final model:", e["name"], e["config"], "cuts", e["cuts"], "repeated-CV", best)


if __name__ == "__main__":
    main()
