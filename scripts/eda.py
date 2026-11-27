"""Exploratory data analysis. Saves charts to reports/figures/ and numbers to reports/eda_stats.json.

The written interpretation of these numbers is in reports/EDA.md.
Run after featurize.py.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.model_selection import GroupKFold, KFold  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from matcher.features import FEATURE_NAMES  # noqa: E402
from matcher.models import LGBMModel  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
PROC = os.path.join(ROOT, "data", "processed")
FIG = os.path.join(ROOT, "reports", "figures")
LABELS = ["Unsuitable", "Partially Suitable", "Suitable"]
COLORS = ["#d9534f", "#f0ad4e", "#5cb85c"]
stats = {}


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, name), dpi=120)
    plt.close()


def main():
    os.makedirs(FIG, exist_ok=True)
    df = pd.read_parquet(os.path.join(PROC, "pairs.parquet")).merge(
        pd.read_parquet(os.path.join(PROC, "features.parquet")), on="pair_id")
    tr = df[df.split == "train"].copy()

    # ---------- F1: class balance + per-JD label concentration
    stats["label_share_train"] = tr["y"].value_counts(normalize=True).sort_index().round(4).tolist()
    jd_good = tr.groupby("jd_id")["y"].agg(lambda s: (s == 2).mean())
    jd_n = tr.groupby("jd_id").size()
    stats["jd_pairs_median"] = float(jd_n.median())
    stats["jd_share_zero_good"] = round(float((jd_good == 0).mean()), 4)
    stats["jd_share_all_same_label"] = round(float((tr.groupby("jd_id")["y"].nunique() == 1).mean()), 4)
    res_n = tr.groupby("resume_id").size()
    stats["resume_pairs_median"] = float(res_n.median())
    stats["resume_pairs_max"] = int(res_n.max())
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    tr["y"].map(dict(enumerate(LABELS))).value_counts().reindex(LABELS).plot.bar(ax=ax[0], color=COLORS)
    ax[0].set_title("F1a. Label distribution (train pairs)"); ax[0].set_ylabel("pairs"); ax[0].tick_params(axis="x", rotation=0)
    ax[1].hist(jd_good[jd_n >= 5], bins=20, color="#337ab7")
    ax[1].set_title("F1b. Share of 'Suitable' per JD (JDs with >=5 pairs)")
    ax[1].set_xlabel("fraction of the JD's candidates labelled Suitable"); ax[1].set_ylabel("JDs")
    save("f1_labels_and_jd_concentration.png")

    # ---------- F2: similarity features vs label (overlap)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for a, col in zip(ax, ["emb_cos", "tfidf_cos", "mand_coverage"]):
        data = [tr.loc[tr.y == k, col].dropna() for k in range(3)]
        a.boxplot(data, tick_labels=["Unsuit.", "Partial", "Suit."], showfliers=False)
        rho, p = spearmanr(tr[col], tr["y"], nan_policy="omit")
        stats[f"spearman_{col}"] = [round(float(rho), 4), float(p)]
        a.set_title(f"F2. {col} by label (Spearman rho={rho:.2f})")
    save("f2_similarity_by_label.png")
    stats["median_by_label"] = {c: tr.groupby("y")[c].median().round(4).tolist()
                                for c in ["emb_cos", "tfidf_cos", "mand_coverage", "skill_jaccard"]}

    # ---------- F3: misleading relationship - more experience is NOT more suitable
    tr["years_bin"] = pd.cut(tr["resume_years"], [0, 2, 5, 8, 12, 20, 50],
                             labels=["0-2", "2-5", "5-8", "8-12", "12-20", "20+"])
    yb = pd.crosstab(tr["years_bin"], tr["y"], normalize="index").round(4)
    stats["label_share_by_resume_years"] = yb.to_dict(orient="index")
    tr["gap_bin"] = pd.cut(tr["years_gap"], [-50, -3, -0.01, 3, 8, 50],
                           labels=["<-3 (under)", "-3..0", "0..3", "3..8", ">8 (over)"])
    gb = pd.crosstab(tr["gap_bin"], tr["y"], normalize="index").round(4)
    stats["label_share_by_years_gap"] = gb.to_dict(orient="index")
    stats["spearman_resume_years"] = round(float(spearmanr(tr["resume_years"], tr["y"], nan_policy="omit")[0]), 4)
    stats["spearman_years_gap"] = round(float(spearmanr(tr["years_gap"], tr["y"], nan_policy="omit")[0]), 4)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    yb.plot.bar(stacked=True, ax=ax[0], color=COLORS, legend=False)
    ax[0].set_title("F3a. Label mix by resume years of experience"); ax[0].tick_params(axis="x", rotation=0)
    gb.plot.bar(stacked=True, ax=ax[1], color=COLORS)
    ax[1].legend(LABELS, fontsize=8); ax[1].set_title("F3b. Label mix by (resume years - JD years)")
    ax[1].tick_params(axis="x", rotation=15)
    save("f3_experience_misleading.png")

    # ---------- F4: domain agreement - cross-domain pairs are rarely suitable
    top = ["software", "data", "finance", "business", "engineering", "cloud"]
    sub = tr[tr.resume_domain.isin(top) & tr.jd_domain.isin(top)]
    heat = sub.pivot_table(index="resume_domain", columns="jd_domain", values="y",
                           aggfunc=lambda s: (s == 2).mean()).reindex(index=top, columns=top)
    cnt = sub.pivot_table(index="resume_domain", columns="jd_domain", values="y", aggfunc="size").reindex(index=top, columns=top)
    stats["suitable_rate_same_domain"] = round(float((tr.loc[tr.same_domain == 1, "y"] == 2).mean()), 4)
    stats["suitable_rate_cross_domain"] = round(float((tr.loc[tr.same_domain == 0, "y"] == 2).mean()), 4)
    stats["jd_domain_counts"] = tr.drop_duplicates("jd_id")["jd_domain"].value_counts().to_dict()
    stats["resume_domain_counts"] = tr.drop_duplicates("resume_id")["resume_domain"].value_counts().to_dict()
    fig, ax = plt.subplots(figsize=(7, 5.5))
    im = ax.imshow(heat.to_numpy(dtype=float), cmap="RdYlGn", vmin=0, vmax=0.6)
    ax.set_xticks(range(len(top)), top, rotation=30); ax.set_yticks(range(len(top)), top)
    for i in range(len(top)):
        for j in range(len(top)):
            v, n = heat.iat[i, j], cnt.iat[i, j]
            if pd.notna(v):
                ax.text(j, i, f"{v:.2f}\nn={int(n)}", ha="center", va="center", fontsize=7)
    ax.set_xlabel("JD domain"); ax.set_ylabel("resume domain")
    ax.set_title("F4. Share 'Suitable' by resume x JD domain")
    plt.colorbar(im, ax=ax)
    save("f4_domain_heatmap.png")

    # ---------- F5: missing information is common and not random
    miss = pd.DataFrame({
        "JD states years": tr["jd_years"].notna(),
        "JD states degree": tr["jd_degree"].notna(),
        "resume degree found": tr["resume_degree"].notna(),
        "JD has preferred skills": tr["n_preferred"] > 0,
    })
    stats["share_present"] = miss.mean().round(4).to_dict()
    rates = {c: [(tr.loc[miss[c], "y"] == 2).mean(), (tr.loc[~miss[c], "y"] == 2).mean()] for c in miss}
    stats["suitable_rate_present_vs_missing"] = {k: [round(float(a), 4), round(float(b), 4)] for k, (a, b) in rates.items()}
    fig, ax = plt.subplots(figsize=(9, 4))
    xs = np.arange(len(rates))
    ax.bar(xs - 0.2, [v[0] for v in rates.values()], 0.4, label="field present", color="#337ab7")
    ax.bar(xs + 0.2, [v[1] for v in rates.values()], 0.4, label="field missing", color="#aaaaaa")
    for i, c in enumerate(miss):
        ax.text(i, 0.01, f"present {miss[c].mean():.0%}", ha="center", fontsize=7, color="white")
    ax.set_xticks(xs, list(rates)); ax.set_ylabel("share Suitable")
    ax.set_title("F5. Missingness of parsed fields and the Suitable rate"); ax.legend()
    save("f5_missing_information.png")

    # ---------- F6: length is a spurious signal
    stats["spearman_log_resume_len"] = round(float(spearmanr(tr["log_resume_len"], tr["y"])[0]), 4)
    stats["spearman_log_jd_len"] = round(float(spearmanr(tr["log_jd_len"], tr["y"])[0]), 4)
    stats["spearman_n_resume_skills"] = round(float(spearmanr(tr["n_resume_skills"], tr["y"])[0]), 4)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, col in zip(ax, ["log_jd_len", "n_resume_skills"]):
        for k in range(3):
            a.hist(tr.loc[tr.y == k, col], bins=30, alpha=0.5, density=True, color=COLORS[k], label=LABELS[k])
        a.set_title(f"F6. {col} by label (rho={stats['spearman_' + col]:.2f})"); a.legend(fontsize=7)
    save("f6_length_spurious.png")

    # ---------- F7: leakage - random row split vs JD-grouped split
    X, y = tr[FEATURE_NAMES].reset_index(drop=True), tr["y"].to_numpy()
    g = tr["jd_id"].to_numpy()
    res = {}
    for name, splitter, groups in [("random KFold", KFold(5, shuffle=True, random_state=42), None),
                                   ("GroupKFold by JD", GroupKFold(5), g)]:
        pred = np.zeros(len(y), int)
        for a, b in splitter.split(X, y, groups):
            m = LGBMModel().fit(X.iloc[a], None, y[a])
            pred[b] = m.predict_proba(X.iloc[b], None).argmax(1)
        res[name] = round(float(f1_score(y, pred, average="macro")), 4)
    stats["leakage_cv_macro_f1"] = res
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(list(res), list(res.values()), color=["#d9534f", "#5cb85c"])
    for i, v in enumerate(res.values()):
        ax.text(i, v + 0.005, f"{v:.3f}", ha="center")
    ax.set_ylim(0, max(res.values()) + 0.1); ax.set_ylabel("macro-F1 (default LightGBM)")
    ax.set_title("F7. Same model, two CV schemes")
    save("f7_leakage_split.png")

    with open(os.path.join(ROOT, "reports", "eda_stats.json"), "w") as f:
        json.dump(stats, f, indent=2, default=str)
    print(json.dumps(stats, indent=2, default=str))


if __name__ == "__main__":
    main()
