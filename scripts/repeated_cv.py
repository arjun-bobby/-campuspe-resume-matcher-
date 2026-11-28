"""Repeated grouped CV for the top candidate of each family (train split only).

Why: single 5-fold CV differences of ~0.01 macro-F1 between the families were smaller
than the fold-to-fold noise, so the single-run ranking was not reliable. This repeats
GroupKFold-by-JD with 5 different shuffles (25 fits per model) and reports mean +- std.
Output: reports/repeated_cv.json
"""
import json
import os
import sys

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from matcher.models import expected_score, score_to_label  # noqa: E402
from scripts.evaluate import make  # noqa: E402
from scripts.train import FEATURES, load, tune_cuts  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
SEEDS = [0, 1, 2, 3, 4]


def main():
    exp = json.load(open(os.path.join(ROOT, "reports", "experiments.json")))
    df, inter = load()
    m = df.split.eq("train").to_numpy()
    d, I = df[m].reset_index(drop=True), inter[m]
    X, y, g = d[FEATURES], d.y.to_numpy(), d.jd_id.to_numpy()
    # top-2 single-CV configs of each learned family
    cands = []
    for fam in ["logreg", "lightgbm", "ordinal_lgbm", "mlp_hybrid"]:
        es = sorted([e for e in exp["experiments"] if e["family"] == fam], key=lambda e: -e["macro_f1"])
        cands += es[:2]
    cands.append(next(e for e in exp["experiments"] if e["name"] == exp["single_cv_pick"]["name"]))
    seen, results = set(), []
    for e in cands:
        if e["name"] in seen:
            continue
        seen.add(e["name"])
        f1s, f1_cuts, aucs, gaps = [], [], [], []
        for seed in SEEDS:
            oof = np.zeros((len(y), 3)); tr_f1 = []
            for a, b in GroupKFold(5, shuffle=True, random_state=seed).split(X, y, g):
                mdl = make(e["family"], e["config"]).fit(X.iloc[a], I[a], y[a])
                oof[b] = mdl.predict_proba(X.iloc[b], I[b])
                tr_f1.append(f1_score(y[a], mdl.predict_proba(X.iloc[a], I[a]).argmax(1), average="macro"))
            f1 = f1_score(y, oof.argmax(1), average="macro")
            s = expected_score(oof)
            f1c = f1_score(y, score_to_label(s, tune_cuts(s, y)), average="macro")
            f1s.append(f1); f1_cuts.append(f1c)
            aucs.append(roc_auc_score(y, oof, multi_class="ovr")); gaps.append(np.mean(tr_f1) - f1)
        r = {"name": e["name"], "family": e["family"],
             "macro_f1_mean": round(float(np.mean(f1s)), 4), "macro_f1_std": round(float(np.std(f1s)), 4),
             "macro_f1_score_cuts_mean": round(float(np.mean(f1_cuts)), 4),
             "auc_mean": round(float(np.mean(aucs)), 4), "gap_mean": round(float(np.mean(gaps)), 4)}
        results.append(r)
        print(r, flush=True)
    with open(os.path.join(ROOT, "reports", "repeated_cv.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
