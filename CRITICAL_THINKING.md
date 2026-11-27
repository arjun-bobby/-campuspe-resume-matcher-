# Critical thinking

Each answer points to evidence from this project. File references are in brackets.

## 1. How would you verify whether a model reporting 98 % accuracy is reliable?

I would treat 98 % as a red flag until these checks pass:

1. **Compare against the trivial baseline and use class-aware metrics.** Here, always predicting "Unsuitable" already gives 50.4 %
   accuracy but only 0.22 macro-F1 [EDA F1]. On a 95/5 dataset, 98 % accuracy can mean almost nothing. Report macro-F1, per-class
   recall and a confusion matrix.
2. **Check the split for leakage.** The *same* LightGBM scores 0.695 macro-F1 with random K-fold and 0.480 when grouped by JD [EDA F7].
   We also found a near-duplicate JD posted in both the official train and test splits (44 rows removed), and 439 resume groups shared
   between them [DATA.md §3]. When I held those resumes out entirely, macro-F1 fell from 0.539 to 0.448 [EVALUATION §2]. Most "98 %"
   results in matching problems come from exactly this kind of leakage.
3. **Look for shortcut features.** Run ablations. JD *length* alone was worth 0.048 F1 in round 1 [EXPERIMENTS round 1]. A shortcut like
   that inflates scores without generalising.
4. **Check stability.** Use repeated CV with different seeds. Our fold-to-fold std is about 0.015, so differences under 0.015 are noise
   [EXPERIMENTS, repeated CV].
5. **Test out of distribution.** Use new resumes and JDs, other job families, and hand-built stress cases [EVALUATION §7], and check calibration.
   A 98 %-accurate model that says 99 for a rejected candidate (error #3) is not reliable.
6. **Audit the labels.** If the labels come from a heuristic, a model can reach 98 % by re-learning that heuristic. That is agreement with
   the labeller, not with recruiters.

## 2. How would you identify the root cause of incorrect predictions?

1. **Rank errors by severity and confidence.** Start with off-by-two errors at high confidence (`reports/error_cases.md`).
2. **For each error, check each pipeline stage in order.** Raw text, then cleaned text, then parsed fields (skills, years, degree, mandatory
   set), then features, then per-feature TreeSHAP contributions (`predict()` returns the top factors), then the label.
   This is how I found that error #1 came from parsing "past 20 years… Digital Experiences" as a 20-year requirement, and that error #2 came
   from company-description skills being counted as mandatory.
3. **Compare with neighbours.** What labels did the same JD give its other candidates, and what labels did the same resume get elsewhere?
   Error #6's JD rated 64 of 83 candidates Unsuitable and none Suitable. That is a label-prior issue, not a feature bug.
4. **Slice the metrics.** Look at job family, same vs different family, and missing fields [EVALUATION §4]. This showed that same-family pairs
   (0.454) are the real weakness, not cross-family ones (0.519).
5. **Run ablations.** They show which feature groups the model relies on. The fact that dropping skill features *raised* CV F1 told me the
   labels depend more on seniority, education and job family than on keywords.

Each error then goes into one bucket: extraction bug, weighting/confidence, or label noise/prior. Each bucket has a different fix
[EVALUATION §5–6].

## 3. How would you improve performance without collecting additional data?

These are ordered by evidence and cost:

- **Better features from the same text** (already shown to work). Pool-percentile features added about +0.01 [round 2]. Fixing the over-broad
  taxonomy aliases changed the data quality, as the logged runs show. Next would be section-aware requirement extraction, IDF-weighted
  skills and the stricter years regex [EVALUATION §6].
- **Use the structure of the labels.** Treating the problem as *ordinal* with monotone constraints gave the best model. It beat its
  unconstrained twin in 10 of 12 configs and cut the overfitting gap from 0.327 to 0.279 [EXPERIMENTS round 3].
- **Better validation and selection.** Repeated grouped CV showed that the single-CV pick (LightGBM #14, 0.466) was not the best model (0.507).
- **Tune the decision layer.** Score cut-offs tuned for macro-F1, and probability calibration (isotonic on out-of-fold predictions) to fix
  the over-confidence [EVALUATION §3].
- **Ensembling.** The MLP (test 0.504) and the ordinal GBM (0.499) are different model types, so averaging them is a cheap next experiment.
- **Make more use of existing data.** The dataset is many-to-many. Pairwise or ranking objectives (for each JD, rank its candidates) use the
  JD context that pointwise classification ignores. A small cross-encoder could also be fine-tuned on the same pairs if a GPU were available.
- **Clean the labels.** Find pairs whose label disagrees with near-identical pairs, as with the 6 conflicting pairs we dropped, then review
  or down-weight them.

## 4. How would your solution handle unseen skills, job roles and candidate profiles?

- **Unseen skills:** the taxonomy only recognises about 120 canonical skills. Unknown skills (for example LangChain or RAG) are not listed
  as matched or missing, but they still count through the TF-IDF and MiniLM embedding similarity and the pool percentiles. In the stress
  test, the unseen **LLM Application Engineer** role was still ranked correctly: strong 98.6, partial 81.4, weak 1.9 [EVALUATION §7].
  When a JD contains no known skills, `predict()` warns that it is relying on text similarity only.
- **Unseen roles:** validation and test JDs are always unseen (GroupKFold by JD), so every reported number is for new JDs. Families that
  barely exist in training (healthcare, sales) were tested synthetically. The Registered Nurse and Sales Executive roles still ranked strong
  above weak.
- **Unseen candidates:** the cold-start experiment, with no resume seen in training, gives macro-F1 0.448 against 0.539 warm. That is the
  realistic expectation for brand-new candidates [EVALUATION §2].
- **Missing information:** missing years or degree become NaN, a state the model learned separately, and are reported as `not_stated`. In all 27
  synthetic missing-info cases they were reported as not stated, and none was marked Unsuitable.
- **Degenerate input:** empty, very short or None inputs return a valid dict with warnings and low confidence (`tests/test_predict.py`).
- **No retraining needed:** the artefact contains the featuriser (TF-IDF vocabulary, reference pools) and the model. The embedding model is
  downloaded once and cached.
- **Known gaps:** Indian degree names are parsed (B.Tech, MCA) but never appeared in training labels, and fresher profiles are under-represented
  (the median candidate has about 8 years).

## 5. How would you monitor model performance and detect degradation after deployment?

1. **Log every prediction:** inputs (hashed or redacted), features, probabilities, score, label and model version.
2. **Input drift:** compare feature distributions weekly against the training reference (`features.parquet`), using PSI or KS per feature.
   Track the share of JDs with no recognised skills, the share of `not_stated` experience, and embedding-similarity distributions. A rise in
   "no skills recognised" means the taxonomy is ageing, for example when new roles appear.
3. **Output drift:** track the score histogram and label mix per job family. A sudden change in the Suitable rate is a warning signal even
   without labels.
4. **Delayed ground truth:** recruiter actions (shortlisted, interviewed, hired) give labels. Compute rolling macro-F1, AUC and calibration
   per family, and alert when a metric drops by more than the CV noise band (about 2 × 0.015 = 0.03).
5. **Golden set:** run `data/synthetic/stress_cases.csv` and the pytest suite in CI on every model or taxonomy change. Ranking order and the
   "missing ≠ mismatch" behaviour must not regress.
6. **Fairness slices:** monitor outcomes by seniority band, since over-qualification is a learned bias, and by college tier or region where
   available.
7. **Retraining policy:** retrain when drift or delayed-label metrics cross thresholds. Always compare the challenger against the current
   model on the same grouped split before promoting it.

## 6. The three most significant limitations, and how I would address them

1. **Label quality and provenance.** The labels' origin is unknown. 59 % of JDs have no Suitable candidate and 13 % give everyone the same
   label [EDA F1]. The best model reaches 0.50 macro-F1, and Partial vs Suitable is close to chance (F1 0.336 vs 0.415). The skill-feature
   ablation *improving* CV (0.4962 vs 0.4809) shows the labels do not follow skill match closely. **Fix:** re-annotate a stratified sample
   of about 300 pairs with two raters and a rubric, measure agreement, and train or evaluate on that. If agreement is low, the task needs a
   clearer label definition before more modelling.
2. **Domain and population shift.** The training data is long US resumes in about 6 white-collar families, with a median of about 8 years of
   experience. CampusPe's users are mostly Indian students and freshers. The cold-start drop (0.539 → 0.448) and the weak synthetic *partial*
   accuracy (22 %) show the limits of transfer. **Fix:** collect or synthesise campus-style profiles and JDs, add Indian education
   normalisation to the labelled data, and evaluate per segment before trusting scores for freshers.
3. **Rule-based extraction and over-confident scores.** Skills, years and requirements come from regexes and a hand-built taxonomy. Error #1
   (the "20 years" parse), error #2 (boilerplate skills) and error #5 (`plc` from "automation") are all extraction failures. Probabilities
   are over-confident (Brier 0.17–0.22, log-loss 1.37). **Fix:** section-aware parsing, a larger taxonomy with embedding-based fuzzy skill
   matching (for example against ESCO/O*NET, both openly licensed), and isotonic calibration. Measure each with the methods in
   EVALUATION §6.
