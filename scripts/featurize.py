"""Compute features for every pair once and cache them (data/processed/features.parquet).

Run after prepare_data.py. Takes a few minutes on CPU (embedding ~1k documents).
"""
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from matcher.embeddings import EmbeddingCache  # noqa: E402
from matcher.features import parse_jd, parse_resume  # noqa: E402
from matcher.pipeline import PairFeaturizer  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
PROC = os.path.join(ROOT, "data", "processed")


def main():
    t0 = time.time()
    df = pd.read_parquet(os.path.join(PROC, "pairs.parquet"))
    train = df[df.split == "train"]
    # TF-IDF vocabulary from TRAINING documents only (leakage guard).
    cache = EmbeddingCache(os.path.join(PROC, "emb_cache.npz"))
    train_res = [parse_resume(t)["text"] for t in train["resume"].unique()]
    train_jds = [parse_jd(t)["text"] for t in train["jd"].unique()]
    fz = PairFeaturizer().fit(train_res, train_jds, cache)
    X, inter, res_parsed, jd_parsed = fz.transform_frame(df, cache)
    cache.save()

    # Per-document metadata used by EDA and per-category evaluation.
    meta = pd.DataFrame({
        "pair_id": df["pair_id"],
        "resume_domain": df["resume"].map(lambda t: res_parsed[t]["domain"]),
        "jd_domain": df["jd"].map(lambda t: jd_parsed[t]["domain"]),
        "jd_title": df["jd"].map(lambda t: jd_parsed[t]["title"]),
        "years_source": df["resume"].map(lambda t: res_parsed[t]["years_source"] or "none"),
    })
    out = pd.concat([meta, X], axis=1)
    out.to_parquet(os.path.join(PROC, "features.parquet"), index=False)
    np.save(os.path.join(PROC, "interaction.npy"), inter.astype(np.float32))
    joblib.dump(fz, os.path.join(PROC, "featurizer_trainsplit.pkl"))
    print(out.describe().T.round(3).to_string())
    print(f"done in {time.time() - t0:.0f}s; X={X.shape}, interaction={inter.shape}")


if __name__ == "__main__":
    main()
