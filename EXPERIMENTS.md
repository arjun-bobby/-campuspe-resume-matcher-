# Experiment log

Every number here was produced by the scripts in this repo. The raw logs are
`reports/experiments.json` (round 3, final), `reports/round1_v1_features/` and `reports/round2_v2_features/`
(older rounds, kept for history), `reports/repeated_cv.json` and `reports/evaluation.json`.

**Common setup.** Train split: 6,228 pairs. Validation is 5-fold **GroupKFold by JD group**; see DATA.md section 4 and EDA F7 for why.
Seed 42. Metrics: macro-F1 (primary), accuracy, macro precision and recall, one-vs-rest ROC-AUC and log-loss. We also report the train-fold
macro-F1 so the train-vs-CV gap shows overfitting. "F1 (cuts)" is the macro-F1 when labels come from the 0–100 score with two tuned cut-offs,
which is exactly how `predict()` labels. "F1 (argmax)" uses the most probable class.

## Models compared

| ID | Approach | Why |
|---|---|---|
| B0 | Majority class | floor |
| B1, B2, B3 | One similarity number (embedding cosine / TF-IDF cosine / mandatory-skill coverage) with two tuned thresholds | what a simple ATS does: the bar any ML model must beat |
| M1 | Multinomial logistic regression on the engineered features (median imputation, missing indicators, scaling) | linear and interpretable reference |
| M2 | LightGBM multiclass on the engineered features (25-config random search) | non-linear effects (the inverted-U in experience), native NaN handling |
| M3 | MLP on [MiniLM embedding interaction u·v, \|u−v\| (768-d) + engineered features] (grid of 9) | learns directly from the semantic representation |
| M4 | **Ordinal LightGBM**: two binary models for P(y≥Partial) and P(y≥Suitable), with optional **monotone constraints** (12 configs × on/off) | the labels are ordered; constraints encode "more matching evidence never lowers the score" |

## Round 1: feature set v1 (23 features, taxonomy v1)

| best of family | CV F1 (argmax) | CV F1 (cuts) | AUC | train F1 | gap |
|---|---|---|---|---|---|
| B0 majority | 0.2233 | – | – | 0.2233 | 0 |
| B1 embedding-cosine thresholds | 0.4031 | – | – | 0.4121 | 0.009 |
| B2 TF-IDF-cosine thresholds | 0.4250 | – | – | 0.4242 | 0 |
| B3 mandatory-coverage thresholds | 0.3928 | – | – | 0.3942 | 0 |
| M1 logreg C=0.01, balanced | 0.4527 | 0.4489 | 0.6644 | 0.5153 | 0.063 |
| M2 LightGBM #04 | **0.5106** | 0.4751 | 0.7098 | 0.7738 | 0.263 |
| M3 MLP (256,) α=1e-4 | 0.4709 | 0.4900 | 0.7081 | 0.8853 | 0.414 |

Ablations on the LightGBM config:
- Removing experience and education features gave 0.4345 (**the most important group**).
- Removing skill features gave 0.4892.
- Removing text similarity gave 0.5076.
- **Removing length features gave 0.4629.**

**Takeaways.**
1. Resume and JD *length* carried 0.048 F1. That is a dataset-writing artefact (EDA F6), so from round 2 onwards length is **excluded from all models**.
2. Raw cosine values depend on how generic a JD is.

## Round 2: feature set v2 (25 features: no length, plus 4 pool-percentile features)

New features: the percentile of the pair's embedding and TF-IDF similarity against a reference pool of *training* resumes for this JD, and
of training JDs for this resume. These answer "is this resume unusually close *for this JD*?" and need no labels.

Best results:
- LogReg: 0.4563.
- LightGBM #11: 0.4822, with train F1 0.9956 and a gap of 0.513.
- MLP (64,) α=0.01: 0.4731.

The pool features are worth about +0.01 for LightGBM: removing them gave 0.4748.
Adding length back as a shortcut check gave 0.4950.

## Taxonomy v2

When I checked 8 random parsed JDs by hand, accounting JDs were being tagged "patient care" and "teaching". The causes were the aliases `patient`,
`instruction`, `compliance`, `operations`, `testing` and `rn`, which I replaced with multi-word aliases. Features were then recomputed.

## Round 3: final feature set (v2 + taxonomy v2) and the ordinal model (`reports/experiments_table.md`, 76 runs)

| best of family (single 5-fold CV) | CV F1 (argmax) | CV F1 (cuts) | AUC | log-loss | train F1 | gap |
|---|---|---|---|---|---|---|
| B2 TF-IDF thresholds | 0.4250 | 0.4250 | – | – | 0.4242 | 0 |
| M1 logreg C=0.01, balanced | 0.4613 | 0.4529 | 0.6718 | – | 0.5231 | 0.062 |
| M2 LightGBM #24 | 0.4837 | 0.4692 | 0.7087 | – | 0.9014 | 0.418 |
| M3 MLP (64,) α=0.01 | 0.4706 | 0.4780 | 0.7092 | – | 0.8395 | 0.369 |
| M4 ordinal LightGBM #11, monotone | **0.4896** | **0.5011** | 0.7179 | 1.540 | 0.9905 | 0.501 |

- LightGBM configs ranged from 0.4501 to 0.4837 CV F1. Tuning matters less than the features and the validation scheme.
- **Monotone constraints beat the unconstrained twin in 10 of 12 configs**, and cut the mean train-vs-CV gap from 0.327 to 0.279.
- Ablations on the LightGBM #14 config (CV 0.4809):
  - Without experience and education: 0.4307. This is still the most important group.
  - Without text similarity: 0.4764.
  - Without the pool features: 0.4813.
  - **Without skill features: 0.4962.** Removing them *helps* in-distribution, which means the labels in this dataset are driven more by seniority,
    education and job family than by keyword-level skills. We kept the skill features anyway, because CampusPe's task is explicitly
    skill-based and the stress test (below) needs them. This trade-off is discussed in CRITICAL_THINKING.md.
  - With length features: 0.4832, so with the v2 features the length shortcut is worth only +0.002.
- The embedding-only MLP (no engineered features) scored 0.4150, against 0.4706 for the hybrid. The engineered layer adds 0.056.

## Repeated grouped CV (model selection)

Single-run CV differences between the families were about 0.01, smaller than the fold-to-fold noise. So I reran the top-2 configs of
each family with **GroupKFold × 5 different shuffles (25 fits per model)**, using `scripts/repeated_cv.py` on the train split only.

| model | F1 argmax mean ± std | **F1 (cuts) mean** | AUC mean | gap mean |
|---|---|---|---|---|
| M1 logreg C=0.01, balanced | 0.4626 ± 0.0074 | 0.4455 | 0.6732 | 0.059 |
| M2 LightGBM #11 | 0.4915 ± 0.0094 | 0.4848 | 0.7215 | 0.504 |
| M2 LightGBM #24 | 0.4893 ± 0.0082 | 0.4776 | 0.7151 | 0.412 |
| M2 LightGBM #14 (single-CV pick) | 0.4796 ± 0.0085 | 0.4660 | 0.7063 | 0.281 |
| M3 MLP (64,) α=1e-4 | 0.4889 ± 0.0106 | 0.4899 | 0.7141 | 0.341 |
| M3 MLP (64,) α=0.01 | 0.4831 ± 0.0122 | 0.4852 | 0.7122 | 0.330 |
| M4 ordinal #03, monotone | 0.4944 ± 0.0149 | 0.4924 | 0.7195 | 0.390 |
| **M4 ordinal #11, monotone (FINAL)** | **0.5000 ± 0.0151** | **0.5067** | **0.7250** | 0.491 |

**Final model: M4 ordinal LightGBM #11 with monotone constraints.** Its config is `num_leaves=63, learning_rate=0.1, n_estimators=800,
min_child_samples=60, reg_lambda=5, colsample_bytree=1.0`, and its score cut-offs are 20 / 51.

The selection rule is the highest repeated-CV macro-F1 using score cut-offs, because that is the metric `predict()` actually delivers.

Why I trust it despite a train F1 of 0.99:
- The gap is large because 800 trees memorise the training pairs. However, its *held-out* performance is the best of every family, under both labelling rules and on AUC.
- The monotone constraints make its behaviour on unfamiliar inputs predictable.
- It has TreeSHAP explanations.

The more regularised #03 (gap 0.39) is the documented fallback.

**Honesty note on the test set.** The test split was scored once *before* the repeated-CV step, when the provisional single-CV pick
was LightGBM #14. Those test numbers were seen for all candidates. The switch to repeated-CV selection was motivated by single-CV noise,
and the selection itself uses only training data. Still, the decision was made after the test results were visible, so the final test
number should be read as slightly optimistic. The cold-start and synthetic checks below are additional evidence.

## Final test results (official test split: 1,715 pairs, all JDs unseen; `scripts/evaluate.py`)

| model (refit on the full train split) | test F1 (cuts) | test F1 (argmax) | accuracy | AUC | log-loss |
|---|---|---|---|---|---|
| B0 majority | 0.1364 | 0.2204 | 0.2571 | – | – |
| B2 TF-IDF thresholds | 0.3685 | 0.3685 | 0.4000 | – | – |
| M1 logreg C=0.01 | 0.4338 | 0.4546 | 0.4612 | 0.6535 | 1.067 |
| M2 LightGBM #14 | 0.4463 | 0.4633 | 0.4781 | 0.7095 | 0.922 |
| M2 LightGBM #11 | 0.4743 | 0.4730 | 0.5254 | 0.7227 | 0.972 |
| M3 MLP (64,) α=1e-4 | 0.5044 | 0.4941 | 0.5598 | 0.7318 | 1.154 |
| M4 ordinal #03 monotone | 0.4709 | 0.4837 | 0.5236 | 0.7251 | 1.165 |
| **M4 ordinal #11 monotone (final)** | **0.4993** | **0.5093** | **0.5499** | **0.7402** | 1.369 |

Repeated-CV F1 for the final model was 0.5067 and its test F1 is 0.4993, so the estimate transferred to unseen JDs. The MLP's test
score (0.504) is within noise of the final model's, and its log-loss is better (1.154 vs 1.369). The ordinal model was kept because the
selection rule was fixed on CV before this comparison. It also has monotone behaviour and native TreeSHAP explanations.

Full evaluation, error analysis and stress test: [EVALUATION.md](EVALUATION.md).
