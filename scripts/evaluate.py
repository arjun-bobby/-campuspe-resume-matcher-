"""Final evaluation on the held-out official test split (JDs never seen in training).

Outputs reports/evaluation.json, reports/error_cases.md and figures in reports/figures/.
Sections:
  1. Test metrics of every model family (each refit on the full train split)
  2. Confusion matrix, ROC curves, calibration of the final model
  3. Train vs CV vs test gap
  4. Per-category breakdown (JD family, resume family, missing information)
  5. Cold-start check: resumes AND JDs both unseen
  6. Highest-confidence errors (for manual error analysis)
  7. Synthetic stress test through the public predict() function + latency
"""
import json
import os
import sys
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import (classification_report, confusion_matrix, f1_score, roc_auc_score,  # noqa: E402
                             roc_curve)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from matcher.features import parse_jd, parse_resume  # noqa: E402
from matcher.models import (HybridMLP, LGBMModel, LogRegModel, MajorityBaseline, OrdinalLGBM,  # noqa: E402
                            SimilarityThresholdBaseline, expected_score, score_to_label)
from scripts.train import FEATURES, load, metrics  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
REPORTS = os.path.join(ROOT, "reports")
FIG = os.path.join(REPORTS, "figures")
LABELS = ["Unsuitable", "Partially Suitable", "Suitable"]
SEED = 42


def make(family, cfg):
    if family == "logreg":
        return LogRegModel(C=cfg["C"], class_weight=cfg["class_weight"])
    if family == "lightgbm":
        return LGBMModel(**{k: v for k, v in cfg.items() if k != "features"})
    if family == "ordinal_lgbm":
        return OrdinalLGBM(**cfg)
    if family == "mlp_hybrid":
        return HybridMLP(hidden=tuple(cfg["hidden"]), alpha=cfg["alpha"])
    raise ValueError(family)


def block_metrics(y, proba, cuts):
    score = expected_score(proba)
    pred = score_to_label(score, cuts)
    m = metrics(y, proba, pred)
    m["n"] = int(len(y))
    return m, pred, score


def main():
    out = {}
    exp = json.load(open(os.path.join(REPORTS, "experiments.json")))
    art = joblib.load(os.path.join(ROOT, "models", "model.joblib"))
    df, inter = load()
    trm, tem = df.split.eq("train").to_numpy(), df.split.eq("test").to_numpy()
    tr, te = df[trm].reset_index(drop=True), df[tem].reset_index(drop=True)
    Xtr, Xte, ytr, yte = tr[FEATURES], te[FEATURES], tr.y.to_numpy(), te.y.to_numpy()
    Itr, Ite = inter[trm], inter[tem]

    # ---- 1. every family's best config, refit on full train, scored on test
    by_name = {e["name"]: e for e in exp["experiments"]}
    # candidates = every model that went through repeated CV (top-2 per family + baselines)
    rep = json.load(open(os.path.join(REPORTS, "repeated_cv.json")))
    best_per_family = {r["name"]: by_name[r["name"]] for r in rep}
    rows = []
    candidates = [("B0 majority class", MajorityBaseline()),
                  ("B2 TF-IDF-cosine thresholds", SimilarityThresholdBaseline("tfidf_cos"))]
    candidates += [(n, make(e["family"], e["config"])) for n, e in best_per_family.items()]
    test_probas = {}
    for name, model in candidates:
        model.fit(Xtr, Itr, ytr)
        p = model.predict_proba(Xte, Ite)
        cuts = by_name[name]["cuts"]
        m, _, _ = block_metrics(yte, p, cuts)
        m["argmax_macro_f1"] = round(float(f1_score(yte, p.argmax(1), average="macro")), 4)
        m["cv_macro_f1"] = by_name[name]["macro_f1"]
        m["repeated_cv_macro_f1_cuts"] = next((r["macro_f1_score_cuts_mean"] for r in rep if r["name"] == name), None)
        rows.append({"model": name, **m})
        test_probas[name] = p
        print(name, m, flush=True)
    out["test_comparison"] = rows

    # ---- 2. final model diagnostics (the saved artefact itself)
    p = art["model"].predict_proba(Xte, Ite)
    m, pred, score = block_metrics(yte, p, art["cuts"])
    out["final_model"] = {"name": art["name"], "cuts": art["cuts"], **m}
    out["classification_report"] = classification_report(yte, pred, target_names=LABELS, output_dict=True)
    cm = confusion_matrix(yte, pred)
    out["confusion_matrix"] = cm.tolist()
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.imshow(cm, cmap="Blues")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="black")
    ax.set_xticks(range(3), LABELS, rotation=15); ax.set_yticks(range(3), LABELS)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title("Confusion matrix - test split")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "eval_confusion_matrix.png"), dpi=120); plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for k in range(3):
        fpr, tpr, _ = roc_curve(yte == k, p[:, k])
        ax[0].plot(fpr, tpr, label=f"{LABELS[k]} (AUC={roc_auc_score(yte == k, p[:, k]):.3f})")
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8); ax[0].legend(); ax[0].set_title("ROC one-vs-rest (test)")
    out["calibration"] = {}
    for k in range(3):
        frac, mean_p = calibration_curve(yte == k, p[:, k], n_bins=10, strategy="quantile")
        ece = float(np.mean(np.abs(frac - mean_p)))
        out["calibration"][LABELS[k]] = {"mean_abs_gap_quantile_bins": round(ece, 4),
                                         "brier": round(float(np.mean((p[:, k] - (yte == k)) ** 2)), 4)}
        ax[1].plot(mean_p, frac, "o-", label=f"{LABELS[k]} (gap={ece:.3f})")
    ax[1].plot([0, 1], [0, 1], "k--", lw=0.8); ax[1].legend(); ax[1].set_xlabel("predicted probability")
    ax[1].set_ylabel("observed frequency"); ax[1].set_title("Calibration (test)")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "eval_roc_calibration.png"), dpi=120); plt.close()

    # score distribution per true label
    fig, ax = plt.subplots(figsize=(7, 4))
    for k, c in zip(range(3), ["#d9534f", "#f0ad4e", "#5cb85c"]):
        ax.hist(score[yte == k], bins=30, alpha=0.5, density=True, color=c, label=LABELS[k])
    for c in art["cuts"]:
        ax.axvline(c, color="k", ls="--")
    ax.set_xlabel("score (0-100)"); ax.legend(); ax.set_title("Test score distribution by true label (dashed = cut-offs)")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "eval_score_distribution.png"), dpi=120); plt.close()

    # ---- 3. gap
    ptr = art["model"].predict_proba(Xtr, Itr)
    out["gap"] = {"train_macro_f1_refit": round(float(f1_score(ytr, score_to_label(expected_score(ptr), art["cuts"]),
                                                               average="macro")), 4),
                  "cv_macro_f1": by_name[art["name"]]["macro_f1_score_cuts"],
                  "repeated_cv_macro_f1": art["repeated_cv"]["macro_f1_score_cuts_mean"],
                  "test_macro_f1": m["macro_f1"]}

    # ---- 4. per-category
    te["pred"], te["score"] = pred, score
    te["jd_states_years"] = np.where(te.jd_years.notna(), "JD states years", "JD no years")
    te["resume_years_known"] = np.where(te.resume_years.notna(), "resume years parsed", "resume years missing")
    te["resume_degree_known"] = np.where(te.resume_degree.notna(), "resume degree found", "resume degree missing")
    te["same_family"] = np.where(te.same_domain == 1, "same job family", "different job family")
    cats = {}
    for col in ["jd_domain", "resume_domain", "same_family", "jd_states_years", "resume_years_known",
                "resume_degree_known"]:
        cats[col] = {}
        for val, g in te.groupby(col):
            if len(g) >= 20:
                cats[col][val] = {"n": int(len(g)), "macro_f1": round(float(f1_score(g.y, g.pred, average="macro")), 4),
                                  "accuracy": round(float((g.y == g.pred).mean()), 4),
                                  "share_suitable_true": round(float((g.y == 2).mean()), 4)}
    out["per_category"] = cats

    # ---- 5. cold start: hold out 25% of TEST resumes, drop them from training, refit
    rng = np.random.RandomState(SEED)
    test_res = np.array(sorted(te.resume_id.unique()))
    held = set(rng.choice(test_res, size=len(test_res) // 4, replace=False))
    tr_mask = ~tr.resume_id.isin(held).to_numpy()
    te_mask = te.resume_id.isin(held).to_numpy()
    cold = make(art["family"], art["config"]).fit(Xtr[tr_mask], Itr[tr_mask], ytr[tr_mask])
    pc = cold.predict_proba(Xte[te_mask], Ite[te_mask])
    warm_m, _, _ = block_metrics(yte[te_mask], p[te_mask], art["cuts"])
    cold_m, _, _ = block_metrics(yte[te_mask], pc, art["cuts"])
    out["cold_start"] = {"held_out_resume_groups": len(held), "train_rows_after_removal": int(tr_mask.sum()),
                         "same_test_rows": int(te_mask.sum()),
                         "warm_model_macro_f1": warm_m["macro_f1"], "cold_model_macro_f1": cold_m["macro_f1"],
                         "warm_auc": warm_m.get("roc_auc_ovr"), "cold_auc": cold_m.get("roc_auc_ovr")}

    # ---- 6. most confident errors
    te["p_max"] = p.max(1)
    errs = te[te.pred != te.y].copy()
    errs["severity"] = (errs.pred - errs.y).abs()
    errs = errs.sort_values(["severity", "p_max"], ascending=False)
    picks = pd.concat([errs[(errs.y == 2) & (errs.pred == 0)].head(3), errs[(errs.y == 0) & (errs.pred == 2)].head(3),
                       errs[(errs.y == 1)].head(2), errs[(errs.pred == 1)].head(2)]).drop_duplicates("pair_id")
    lines = ["# Highest-confidence test errors (auto-generated by scripts/evaluate.py)\n"]
    for _, r in picks.iterrows():
        res, jd = parse_resume(r.resume), parse_jd(r.jd)
        lines.append(f"## pair {r.pair_id}: true={LABELS[r.y]} predicted={LABELS[r.pred]} score={r.score:.1f}\n")
        lines.append(f"- JD title: {jd['title']!r} | JD family: {r.jd_domain} | resume family: {r.resume_domain}")
        lines.append(f"- years: resume={r.resume_years} JD={r.jd_years} | degree: resume={r.resume_degree} JD={r.jd_degree}")
        lines.append(f"- mandatory skills matched {int(r.mand_matched)}/{int(r.n_mandatory)}: "
                     f"{sorted(jd['mandatory'] & res['skills'])} | missing: {sorted(jd['mandatory'] - res['skills'])[:10]}")
        lines.append(f"- emb_cos={r.emb_cos:.3f} tfidf_cos={r.tfidf_cos:.3f} emb_pct_resume_pool={r.emb_pct_resume_pool:.2f}")
        lines.append(f"- other labels this resume got in train: "
                     f"{tr[tr.resume_id == r.resume_id].label.value_counts().to_dict()}")
        lines.append(f"- other labels this JD got in test: {te[te.jd_id == r.jd_id].label.value_counts().to_dict()}")
        lines.append(f"\nResume start: {res['text'][:350]!r}\n\nJD start: {jd['text'][:350]!r}\n")
    with open(os.path.join(REPORTS, "error_cases.md"), "w") as f:
        f.write("\n".join(lines))

    # ---- 7. synthetic stress test via the public API
    from matcher import predict
    syn = pd.read_csv(os.path.join(ROOT, "data", "synthetic", "stress_cases.csv"))
    t0 = time.time()
    preds = [predict(r, j) for r, j in zip(syn.resume, syn.jd)]
    latency = (time.time() - t0) / len(syn)
    syn["pred"] = [o["label"] for o in preds]
    syn["score"] = [o["score"] for o in preds]
    syn["exp_status"] = [o["experience_assessment"]["status"] for o in preds]
    syn["qual_status"] = [o["qualification_assessment"]["status"] for o in preds]
    lab = {n: i for i, n in enumerate(LABELS)}
    out["synthetic"] = {
        "n": int(len(syn)), "macro_f1": round(float(f1_score(syn.label.map(lab), syn.pred.map(lab), average="macro")), 4),
        "accuracy": round(float((syn.label == syn.pred).mean()), 4),
        "by_scenario": {s: {"accuracy": round(float((g.label == g.pred).mean()), 4),
                            "mean_score": round(float(g.score.mean()), 1),
                            "pred_counts": g.pred.value_counts().to_dict()} for s, g in syn.groupby("scenario")},
        "by_role_mean_score": syn.pivot_table(index="role", columns="scenario", values="score").round(1).to_dict(orient="index"),
        "missing_info_reported_as_not_stated": {
            "experience": round(float((syn[syn.scenario == "missing_info"].exp_status == "not_stated").mean()), 4),
            "qualification": round(float((syn[syn.scenario == "missing_info"].qual_status == "not_stated").mean()), 4)},
        "mean_latency_seconds_per_predict": round(latency, 3),
    }
    syn.drop(columns=["resume", "jd"]).to_csv(os.path.join(REPORTS, "synthetic_predictions.csv"), index=False)

    with open(os.path.join(REPORTS, "evaluation.json"), "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(json.dumps({k: v for k, v in out.items() if k != "classification_report"}, indent=2, default=str))


if __name__ == "__main__":
    main()
