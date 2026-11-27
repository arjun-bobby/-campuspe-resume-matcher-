"""Run all experiments with GroupKFold-by-JD cross-validation, then train the final model.

Outputs
  reports/experiments.json          every experiment + config + metrics (machine readable)
  reports/experiments_table.md      the comparison table pasted into EXPERIMENTS.md
  reports/oof_predictions.parquet   out-of-fold probabilities of the selected model

Validation strategy: the official test split has *no JD in common* with train, and
CampusPe's hidden set will contain new JDs too, so folds are grouped by JD. A
random row split would put the same JD in train and validation and inflate scores.
The official test split is NOT touched here - see scripts/evaluate.py.
"""
import itertools
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from matcher.features import FEATURE_NAMES  # noqa: E402
from matcher.models import (SEED, HybridMLP, LGBMModel, LogRegModel, MajorityBaseline, OrdinalLGBM,  # noqa: E402
                            SimilarityThresholdBaseline, expected_score, score_to_label)

ROOT = os.path.join(os.path.dirname(__file__), "..")
PROC = os.path.join(ROOT, "data", "processed")
REPORTS = os.path.join(ROOT, "reports")
N_FOLDS = 5
# Round-1 ablation showed resume/JD *length* carried real CV signal (dropping it cost
# ~0.05 macro-F1). Length is a property of how a dataset's JDs were written, not of
# candidate fit, so it is a shortcut that will not transfer to CampusPe's JDs.
# Decision: exclude it from all models; its effect is still reported as an ablation.
LENGTH_FEATURES = ["log_resume_len", "log_jd_len"]
POOL_FEATURES = ["emb_pct_resume_pool", "emb_pct_jd_pool", "tfidf_pct_resume_pool", "tfidf_pct_jd_pool"]
FEATURES = [f for f in FEATURE_NAMES if f not in LENGTH_FEATURES]


def load():
    pairs = pd.read_parquet(os.path.join(PROC, "pairs.parquet"))
    feats = pd.read_parquet(os.path.join(PROC, "features.parquet"))
    inter = np.load(os.path.join(PROC, "interaction.npy"))
    df = pairs.merge(feats, on="pair_id")
    assert (df["pair_id"].to_numpy() == np.arange(len(df))).all()
    return df, inter


def metrics(y, proba, pred):
    out = {
        "macro_f1": f1_score(y, pred, average="macro"),
        "accuracy": accuracy_score(y, pred),
        "macro_precision": precision_score(y, pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y, pred, average="macro"),
    }
    if proba is not None and len(np.unique(proba.round(6), axis=0)) > 3:  # skip one-hot rule baselines
        out["roc_auc_ovr"] = roc_auc_score(y, proba, multi_class="ovr", average="macro")
        p = np.clip(proba, 1e-6, 1)
        out["log_loss"] = log_loss(y, p / p.sum(1, keepdims=True), labels=[0, 1, 2])
    return {k: round(float(v), 4) for k, v in out.items()}


def fast_macro_f1(y, pred, k=3):
    cm = np.bincount(y * k + pred, minlength=k * k).reshape(k, k)
    tp = np.diag(cm)
    denom = cm.sum(0) + cm.sum(1)
    return float(np.mean(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0)))


def tune_cuts(score, y):
    """Two score cut-offs that maximise macro-F1 (grid over 1-point steps)."""
    best = (-1, (33.0, 66.0))
    for a in range(5, 95):
        for b in range(a + 1, 96):
            f = fast_macro_f1(y, np.digitize(score, [a, b]))
            if f > best[0]:
                best = (f, (float(a), float(b)))
    return best[1]


def cross_validate(make_model, X, inter, y, groups):
    """Return OOF probabilities and mean train-fold macro-F1 (for the overfitting gap)."""
    oof = np.zeros((len(y), 3))
    train_f1 = []
    for tr, va in GroupKFold(n_splits=N_FOLDS).split(X, y, groups):
        m = make_model().fit(X.iloc[tr], inter[tr], y[tr])
        oof[va] = m.predict_proba(X.iloc[va], inter[va])
        train_f1.append(f1_score(y[tr], m.predict_proba(X.iloc[tr], inter[tr]).argmax(1), average="macro"))
    return oof, float(np.mean(train_f1))


def run(name, family, config, make_model, X, inter, y, groups, log):
    t0 = time.time()
    oof, train_f1 = cross_validate(make_model, X, inter, y, groups)
    pred = oof.argmax(1)
    res = metrics(y, oof, pred)
    res["train_macro_f1"] = round(train_f1, 4)
    res["gap_train_minus_cv"] = round(train_f1 - res["macro_f1"], 4)
    # Score-threshold labelling (what predict() uses) evaluated on the same OOF scores.
    score = expected_score(oof)
    cuts = tune_cuts(score, y)
    res["macro_f1_score_cuts"] = round(float(f1_score(y, score_to_label(score, cuts), average="macro")), 4)
    res["seconds"] = round(time.time() - t0, 1)
    entry = {"name": name, "family": family, "config": config, "cuts": cuts, **res}
    log.append(entry)
    print(f"{name:45s} cvF1={res['macro_f1']:.4f} trainF1={train_f1:.4f} "
          f"auc={res.get('roc_auc_ovr', float('nan')):.4f} ({res['seconds']}s)", flush=True)
    return entry, oof


def main():
    np.random.seed(SEED)
    df, inter_all = load()
    tr = df["split"].eq("train").to_numpy()
    d, inter = df[tr].reset_index(drop=True), inter_all[tr]
    X, y, groups = d[FEATURES], d["y"].to_numpy(), d["jd_id"].to_numpy()
    log, oofs = [], {}

    # ---- baselines
    run("B0 majority class", "baseline", {}, MajorityBaseline, X, inter, y, groups, log)
    run("B1 embedding-cosine thresholds", "baseline", {"feature": "emb_cos"},
        lambda: SimilarityThresholdBaseline("emb_cos"), X, inter, y, groups, log)
    run("B2 TF-IDF-cosine thresholds", "baseline", {"feature": "tfidf_cos"},
        lambda: SimilarityThresholdBaseline("tfidf_cos"), X, inter, y, groups, log)
    run("B3 mandatory-skill-coverage thresholds", "baseline", {"feature": "mand_coverage"},
        lambda: SimilarityThresholdBaseline("mand_coverage"), X, inter, y, groups, log)

    # ---- M1 logistic regression: grid over C and class weighting
    best_lr = None
    for C, cw in itertools.product([0.01, 0.1, 1.0, 10.0], [None, "balanced"]):
        e, o = run(f"M1 logreg C={C} cw={cw}", "logreg", {"C": C, "class_weight": cw},
                   lambda: LogRegModel(C=C, class_weight=cw), X, inter, y, groups, log)
        if best_lr is None or e["macro_f1"] > best_lr[0]["macro_f1"]:
            best_lr = (e, o)
    oofs["logreg"] = best_lr

    # ---- M2 LightGBM: random search (25 configs)
    rng = np.random.RandomState(SEED)
    space = {"num_leaves": [7, 15, 31, 63], "learning_rate": [0.02, 0.05, 0.1],
             "n_estimators": [100, 200, 400, 800], "min_child_samples": [10, 30, 60, 120],
             "reg_lambda": [0.0, 1.0, 5.0, 20.0], "colsample_bytree": [0.5, 0.8, 1.0],
             "class_weight": [None, "balanced"]}
    gb_runs = []
    for i in range(25):
        cfg = {k: v[rng.randint(len(v))] for k, v in space.items()}
        e, o = run(f"M2 lightgbm #{i:02d}", "lightgbm", cfg, lambda: LGBMModel(**cfg), X, inter, y, groups, log)
        gb_runs.append((e, o))
    # Selection rule: among configs within 0.01 macro-F1 of the best CV score, take the one
    # with the smallest train-vs-CV gap (prefer the less over-fitted model).
    top = max(e["macro_f1"] for e, _ in gb_runs)
    best_gb = min([r for r in gb_runs if r[0]["macro_f1"] >= top - 0.01], key=lambda r: r[0]["gap_train_minus_cv"])
    oofs["lightgbm"] = best_gb

    # ---- M4 ordinal LightGBM (round 3): same search space, with / without monotone constraints
    rng = np.random.RandomState(SEED + 1)
    ord_runs = []
    for i in range(12):
        cfg = {k: v[rng.randint(len(v))] for k, v in space.items() if k != "class_weight"}
        for mono in (True, False):
            c = {**cfg, "monotone": mono}
            e, o = run(f"M4 ordinal-lgbm #{i:02d} monotone={mono}", "ordinal_lgbm", c,
                       lambda: OrdinalLGBM(**c), X, inter, y, groups, log)
            ord_runs.append((e, o))
    top = max(e["macro_f1"] for e, _ in ord_runs)
    oofs["ordinal_lgbm"] = min([r for r in ord_runs if r[0]["macro_f1"] >= top - 0.01],
                               key=lambda r: r[0]["gap_train_minus_cv"])

    # ---- M3 hybrid MLP on embedding interactions + engineered features
    best_mlp = None
    for hidden, alpha in itertools.product([(64,), (256,), (256, 64)], [1e-4, 1e-2, 1e-1]):
        e, o = run(f"M3 mlp hidden={hidden} alpha={alpha}", "mlp_hybrid", {"hidden": hidden, "alpha": alpha},
                   lambda: HybridMLP(hidden=hidden, alpha=alpha), X, inter, y, groups, log)
        if best_mlp is None or e["macro_f1"] > best_mlp[0]["macro_f1"]:
            best_mlp = (e, o)
    oofs["mlp_hybrid"] = best_mlp
    # Ablation: same MLP on embeddings ONLY (is the engineered layer useful?)
    bh, ba = tuple(best_mlp[0]["config"]["hidden"]), best_mlp[0]["config"]["alpha"]
    run(f"A1 mlp embeddings-only hidden={bh} alpha={ba}", "ablation", {"hidden": bh, "alpha": ba, "engineered": False},
        lambda: HybridMLP(hidden=bh, alpha=ba, use_engineered=False), X, inter, y, groups, log)

    # ---- Ablations on the best LightGBM config: drop feature groups
    gb_cfg = best_gb[0]["config"]
    groups_of_features = {
        "no_pool_percentile_features (=round-1 feature set)": POOL_FEATURES,
        "no_text_similarity": ["emb_cos", "emb_best_chunk", "tfidf_cos"],
        "no_skill_features": ["n_jd_skills", "n_mandatory", "n_preferred", "n_resume_skills", "mand_matched",
                              "mand_coverage", "pref_coverage", "tech_coverage", "skill_jaccard"],
        "no_experience_education": ["resume_years", "jd_years", "years_gap", "meets_years",
                                    "resume_degree", "jd_degree", "degree_gap"],
    }
    for gname, cols in groups_of_features.items():
        keep = [c for c in FEATURES if c not in cols]
        run(f"A2 lightgbm best cfg, {gname}", "ablation", {**gb_cfg, "features": keep},
            lambda: LGBMModel(**gb_cfg), X[keep], inter, y, groups, log)
    run("A3 lightgbm best cfg, WITH length features (shortcut check)", "ablation",
        {**gb_cfg, "features": FEATURE_NAMES}, lambda: LGBMModel(**gb_cfg), d[FEATURE_NAMES], inter, y, groups, log)

    # ---- provisional pick from single-run CV (final choice is made in finalize.py using
    # repeated CV, because single-run differences of ~0.01 were within fold noise)
    family_best = {k: v[0] for k, v in oofs.items()}
    top = max(v["macro_f1"] for v in family_best.values())
    final_family = min([k for k, v in family_best.items() if v["macro_f1"] >= top - 0.01],
                       key=lambda k: family_best[k]["gap_train_minus_cv"])
    final = family_best[final_family]
    print("single-CV provisional pick:", final_family, final["name"], final["macro_f1"])

    os.makedirs(REPORTS, exist_ok=True)
    with open(os.path.join(REPORTS, "experiments.json"), "w") as f:
        json.dump({"n_train_pairs": int(len(y)), "n_folds": N_FOLDS, "cv": "GroupKFold by jd_id",
                   "single_cv_pick": final, "experiments": log}, f, indent=2, default=str)
    cols = ["name", "macro_f1", "macro_f1_score_cuts", "accuracy", "macro_precision", "macro_recall",
            "roc_auc_ovr", "log_loss", "train_macro_f1", "gap_train_minus_cv"]
    table = pd.DataFrame(log)[cols]
    with open(os.path.join(REPORTS, "experiments_table.md"), "w") as f:
        f.write(table.to_markdown(index=False, floatfmt=".4f"))

    # OOF predictions of each family's best model (used for error analysis / EDA of errors)
    oof_df = d[["pair_id", "y", "jd_id", "resume_id"]].copy()
    for fam, (_, o) in oofs.items():
        for k in range(3):
            oof_df[f"{fam}_p{k}"] = o[:, k]
    oof_df.to_parquet(os.path.join(REPORTS, "oof_predictions.parquet"), index=False)



if __name__ == "__main__":
    main()
