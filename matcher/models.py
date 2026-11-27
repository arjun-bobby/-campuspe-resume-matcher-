"""Model wrappers with one common interface: fit(X, inter, y) / predict_proba(X, inter).

X      = DataFrame of engineered features (FEATURE_NAMES, may contain NaN = unknown)
inter  = ndarray of embedding interaction features [u*v, |u-v|] (768-d)
Wrappers keep training and inference code identical for every model family.
"""
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42


class MajorityBaseline:
    """Always predicts the training class distribution (accuracy = majority share)."""
    name = "majority"

    def fit(self, X, inter, y):
        self.prior_ = np.bincount(y, minlength=3) / len(y)
        return self

    def predict_proba(self, X, inter):
        return np.tile(self.prior_, (len(X), 1))


class SimilarityThresholdBaseline:
    """Classic ATS-style rule: one similarity number, two cut-offs tuned on training data.

    Not ML in a meaningful sense - it is the bar every learned model has to beat.
    """
    name = "similarity_threshold"

    def __init__(self, feature="emb_cos"):
        self.feature = feature

    def fit(self, X, inter, y):
        from sklearn.metrics import f1_score
        s = X[self.feature].fillna(X[self.feature].median()).to_numpy()
        qs = np.quantile(s, np.linspace(0.05, 0.95, 37))
        best = (-1, None)
        for i, a in enumerate(qs):
            for b in qs[i + 1:]:
                pred = np.digitize(s, [a, b])
                f = f1_score(y, pred, average="macro")
                if f > best[0]:
                    best = (f, (a, b))
        self.cuts_ = best[1]
        return self

    def predict_proba(self, X, inter):
        s = X[self.feature].fillna(0).to_numpy()
        pred = np.digitize(s, self.cuts_)
        return np.eye(3)[pred]  # hard rule -> one-hot "probabilities"


class LogRegModel:
    """Multinomial logistic regression on engineered features (+ missing indicators)."""
    name = "logreg"

    def __init__(self, C=1.0, class_weight=None):
        self.C, self.class_weight = C, class_weight

    def fit(self, X, inter, y):
        self.columns_ = list(X.columns)
        self.pipe_ = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(),
            LogisticRegression(C=self.C, class_weight=self.class_weight, max_iter=2000, random_state=SEED),
        )
        self.pipe_.fit(X, y)
        return self

    def predict_proba(self, X, inter):
        return self.pipe_.predict_proba(X[self.columns_])

    def contributions(self, X):
        """Per-feature contribution to (Suitable logit - Unsuitable logit), standardised units."""
        imp, sc, lr = self.pipe_.steps[0][1], self.pipe_.steps[1][1], self.pipe_.steps[2][1]
        z = sc.transform(imp.transform(X[self.columns_]))
        w = lr.coef_[2] - lr.coef_[0]
        names = list(imp.get_feature_names_out(self.columns_))
        return names, z * w


class LGBMModel:
    """Gradient-boosted trees on engineered features. NaN is handled natively (learned split)."""
    name = "lightgbm"

    def __init__(self, **params):
        self.params = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=30,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0)
        self.params.update(params)

    def fit(self, X, inter, y):
        self.columns_ = list(X.columns)
        self.clf_ = LGBMClassifier(objective="multiclass", random_state=SEED, n_jobs=4, verbose=-1, **self.params)
        self.clf_.fit(X, y)
        return self

    def predict_proba(self, X, inter):
        return self.clf_.predict_proba(X[self.columns_])

    def contributions(self, X):
        """TreeSHAP contributions to (Suitable - Unsuitable) raw score."""
        c = self.clf_.booster_.predict(X[self.columns_], pred_contrib=True)
        k = len(self.columns_) + 1  # +1 bias column per class
        return self.columns_, c[:, 2 * k:3 * k - 1] - c[:, 0:k - 1]


class HybridMLP:
    """Small neural net on [embedding interaction (768) + scaled engineered features]."""
    name = "mlp_hybrid"

    def __init__(self, hidden=(128,), alpha=1e-3, use_engineered=True):
        self.hidden, self.alpha, self.use_engineered = hidden, alpha, use_engineered

    def _matrix(self, X, inter, fit=False):
        if not self.use_engineered:
            return inter
        if fit:
            self.prep_ = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
            self.prep_.fit(X)
        return np.hstack([inter, self.prep_.transform(X[self.columns_])])

    def fit(self, X, inter, y):
        self.columns_ = list(X.columns)
        M = self._matrix(X, inter, fit=True)
        self.clf_ = MLPClassifier(hidden_layer_sizes=self.hidden, alpha=self.alpha, early_stopping=True,
                                  validation_fraction=0.15, n_iter_no_change=15, max_iter=400,
                                  random_state=SEED)
        self.clf_.fit(M, y)
        return self

    def predict_proba(self, X, inter):
        return self.clf_.predict_proba(self._matrix(X, inter))


def expected_score(proba):
    """0-100 score = 100 * E[suitability], with Unsuitable=0, Partial=0.5, Suitable=1."""
    proba = np.asarray(proba)
    return 100.0 * (0.5 * proba[:, 1] + proba[:, 2])


def score_to_label(score, cuts):
    """Map score to class with two cut-offs (keeps label and score consistent)."""
    return np.digitize(score, cuts)


# Features where "more" should never make a candidate LESS suitable. Used as monotone
# constraints: this encodes domain knowledge, limits over-fitting to noisy labels and
# makes behaviour on unfamiliar inputs predictable (more matching skills can't hurt).
# Experience/degree features are deliberately left unconstrained: EDA showed heavy
# over-qualification is associated with "No Fit".
MONOTONE_UP = {"emb_cos", "emb_best_chunk", "tfidf_cos", "mand_matched", "mand_coverage", "pref_coverage",
               "tech_coverage", "skill_jaccard", "domain_cos", "same_domain", "emb_pct_resume_pool",
               "emb_pct_jd_pool", "tfidf_pct_resume_pool", "tfidf_pct_jd_pool"}


class OrdinalLGBM:
    """Ordinal classifier (Frank & Hall 2001): two binary LightGBMs for P(y>=1) and P(y>=2).

    Respects the order Unsuitable < Partial < Suitable, which plain multiclass ignores,
    and allows monotone constraints (binary objective).
    """
    name = "ordinal_lgbm"

    def __init__(self, monotone=True, **params):
        self.monotone = monotone
        self.params = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=30,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0)
        self.params.update(params)

    def fit(self, X, inter, y):
        self.columns_ = list(X.columns)
        mono = [1 if (self.monotone and c in MONOTONE_UP) else 0 for c in self.columns_]
        self.models_ = []
        for k in (1, 2):
            m = LGBMClassifier(objective="binary", random_state=SEED, n_jobs=4, verbose=-1,
                               monotone_constraints=mono, **self.params)
            m.fit(X, (y >= k).astype(int))
            self.models_.append(m)
        return self

    def predict_proba(self, X, inter):
        Xc = X[self.columns_]
        p1 = self.models_[0].predict_proba(Xc)[:, 1]
        p2 = np.minimum(self.models_[1].predict_proba(Xc)[:, 1], p1)  # enforce P(y>=2) <= P(y>=1)
        return np.column_stack([1 - p1, p1 - p2, p2])

    def contributions(self, X):
        """Sum of TreeSHAP log-odds contributions of both binary models (towards 'more suitable')."""
        Xc = X[self.columns_]
        c = sum(m.booster_.predict(Xc, pred_contrib=True)[:, :-1] for m in self.models_)
        return self.columns_, c
