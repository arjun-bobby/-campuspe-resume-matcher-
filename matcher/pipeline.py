"""PairFeaturizer: the single object that turns raw text pairs into model inputs.

The SAME class is used by training scripts and by predict(), so there is no
train/serve skew. Only the TF-IDF vocabulary is learned, and it is fitted on
the training split only (never on validation/test documents).
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .embeddings import EmbeddingCache, embed_document
from .features import FEATURE_NAMES, embedding_interaction, pair_features, parse_jd, parse_resume


class PairFeaturizer:
    def __init__(self, max_features: int = 30000):
        self.tfidf = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2,
                                     max_features=max_features, ngram_range=(1, 2))

    def fit(self, train_resumes, train_jds, cache=None):
        """Fit TF-IDF on cleaned TRAINING documents and store reference pools.

        The pools (training resumes / training JDs, as embeddings and TF-IDF rows) are
        unlabeled; they only let us express a similarity as a percentile.
        """
        self.tfidf.fit(list(train_resumes) + list(train_jds))
        emb = cache.get if cache is not None else embed_document
        self.pool_res_emb = np.vstack([emb(t)[0] for t in train_resumes]).astype(np.float32)
        self.pool_jd_emb = np.vstack([emb(t)[0] for t in train_jds]).astype(np.float32)
        self.pool_res_tfidf = self.tfidf.transform(train_resumes)
        self.pool_jd_tfidf = self.tfidf.transform(train_jds)
        return self

    def _tfidf_cos(self, a: str, b: str) -> float:
        m = self.tfidf.transform([a, b])  # rows are L2-normalised
        return float(m[0].multiply(m[1]).sum())

    def _pool_features(self, res_text, jd_text, res_emb, jd_emb, emb_cos, tfidf_cos):
        """Percentile of this pair's similarity among (pool resumes x this JD) and (this resume x pool JDs)."""
        r_vec, j_vec = self.tfidf.transform([res_text]), self.tfidf.transform([jd_text])
        return {
            "emb_pct_resume_pool": float((self.pool_res_emb @ jd_emb[0] < emb_cos).mean()),
            "emb_pct_jd_pool": float((self.pool_jd_emb @ res_emb[0] < emb_cos).mean()),
            "tfidf_pct_resume_pool": float(((self.pool_res_tfidf @ j_vec.T).toarray().ravel() < tfidf_cos).mean()),
            "tfidf_pct_jd_pool": float(((self.pool_jd_tfidf @ r_vec.T).toarray().ravel() < tfidf_cos).mean()),
        }

    def featurize_parsed(self, res, jd, res_emb, jd_emb):
        tcos = self._tfidf_cos(res["text"], jd["text"])
        ecos = float(res_emb[0] @ jd_emb[0])
        pool = self._pool_features(res["text"], jd["text"], res_emb, jd_emb, ecos, tcos)
        feats = pair_features(res, jd, res_emb, jd_emb, tcos, pool)
        return feats, embedding_interaction(res_emb, jd_emb)

    def transform_one(self, resume_raw: str, jd_raw: str):
        """Used at inference time. Returns (parsed_resume, parsed_jd, feature_dict, interaction_vec)."""
        res, jd = parse_resume(resume_raw), parse_jd(jd_raw)
        res_emb, jd_emb = embed_document(res["text"]), embed_document(jd["text"])
        feats, inter = self.featurize_parsed(res, jd, res_emb, jd_emb)
        return res, jd, feats, inter

    def transform_frame(self, df: pd.DataFrame, cache: EmbeddingCache):
        """Batch version for training: parses each unique document once."""
        res_parsed = {t: parse_resume(t) for t in df["resume"].unique()}
        jd_parsed = {t: parse_jd(t) for t in df["jd"].unique()}
        rows, inters = [], []
        for r_raw, j_raw in zip(df["resume"], df["jd"]):
            res, jd = res_parsed[r_raw], jd_parsed[j_raw]
            f, inter = self.featurize_parsed(res, jd, cache.get(res["text"]), cache.get(jd["text"]))
            rows.append(f)
            inters.append(inter)
        X = pd.DataFrame(rows, columns=FEATURE_NAMES, index=df.index)
        return X, np.vstack(inters), res_parsed, jd_parsed
