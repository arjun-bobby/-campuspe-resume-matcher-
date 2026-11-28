# Evaluation and error analysis

Source: `scripts/evaluate.py` produces `reports/evaluation.json`, `reports/error_cases.md`, `reports/synthetic_predictions.csv` and `reports/figures/eval_*.png`.
Final model: ordinal LightGBM #11 with monotone constraints, trained on the 6,228 train pairs. Labels come from the score with cut-offs at 20 and 51.

## 1. Headline (official test split, 1,715 pairs, every JD unseen)

| metric | value |
|---|---|
| macro-F1 (labels as `predict()` returns them) | **0.4993** |
| accuracy | 0.5499 |
| macro precision / recall | 0.5029 / 0.4980 |
| ROC-AUC (one-vs-rest, macro) | 0.7402 |
| log-loss | 1.369 |
| majority baseline macro-F1 / TF-IDF rule baseline macro-F1 | 0.1364 / 0.3685 |

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| Unsuitable | 0.783 | 0.714 | 0.747 | 847 |
| Partially Suitable | 0.313 | 0.363 | 0.336 | 441 |
| Suitable | 0.413 | 0.417 | 0.415 | 427 |

Confusion matrix (rows = true, columns = predicted: Unsuitable / Partial / Suitable):

![confusion matrix](reports/figures/eval_confusion_matrix.png)

```
Unsuitable   605  190   52
Partial       80  160  201
Suitable      88  161  178
```

The model is good at separating **Unsuitable from the rest**: only 52 of 847 Unsuitable pairs are called Suitable. It is close to chance
**between Partial and Suitable**, as EDA F2 predicted, since both classes have the same median skill coverage.

## 2. Over- and under-fitting

| stage | macro-F1 |
|---|---|
| train (refit model on its own training data) | 0.8949 |
| single 5-fold grouped CV | 0.5011 |
| repeated grouped CV (5 × 5) | 0.5067 ± 0.015 (argmax 0.5000) |
| test (unseen JDs) | 0.4993 |

- The train-to-CV gap is large: the model memorises the training pairs. However, CV and test agree to within 0.007, so the CV
  estimate is trustworthy and the gap does not hurt generalisation to new JDs.
- More regularised configs had smaller gaps but *lower* CV scores. Examples are logreg (gap 0.06, CV 0.46) and LightGBM #14 (gap 0.28, CV 0.48).
  So the model is not under-fitting the signal. The ceiling comes from label noise and missing information, not model capacity.
- **Cold start** (`evaluation.json:cold_start`): I held out 109 test resume groups, removed every training pair containing them
  (4,846 training rows left) and refit. On the same 401 test pairs, macro-F1 fell from 0.5386 (resumes seen in training) to **0.4479**,
  and AUC from 0.7663 to 0.6799. **Part of the official test score comes from having seen the same resumes with other JDs.**
  0.45 is the more realistic expectation for CampusPe's hidden data, where both sides are new.

## 3. Calibration

![ROC and calibration](reports/figures/eval_roc_calibration.png)

![score distribution](reports/figures/eval_score_distribution.png)

| class | mean \|observed − predicted\| (10 quantile bins) | Brier |
|---|---|---|
| Unsuitable | 0.099 | 0.171 |
| Partially Suitable | 0.170 | 0.220 |
| Suitable | 0.188 | 0.221 |

The probabilities are **over-confident**. The 800-tree model pushes P towards 0 or 1, which is why its log-loss (1.369) is worse than
LightGBM #14's (0.922) even though it ranks better. The score is still useful for *ranking* candidates, but "score 95" should not be read
as "95 % likely suitable". The fix is isotonic or temperature calibration on out-of-fold predictions; see the recommendations.

## 4. Performance by category (test, groups with ≥ 20 pairs)

| slice | n | macro-F1 | accuracy |
|---|---|---|---|
| JD family: finance | 198 | 0.602 | 0.717 |
| JD family: software | 490 | 0.508 | 0.553 |
| JD family: business analysis | 586 | 0.485 | 0.536 |
| JD family: engineering | 93 | 0.481 | 0.538 |
| JD family: data | 299 | 0.444 | 0.478 |
| JD family: cloud | 49 | 0.403 | 0.469 |
| resume family: finance / software / data / engineering / business | 210 / 645 / 335 / 95 / 425 | 0.549 / 0.509 / 0.485 / 0.466 / 0.460 | |
| resume and JD in a **different** job family | 957 | 0.519 | 0.624 |
| resume and JD in the **same** job family | 758 | **0.454** | 0.457 |
| JD states required years / does not | 1377 / 338 | 0.506 / 0.474 | |
| resume years parsed / missing | 1687 / 28 | 0.499 / 0.550 (n is small) | |
| resume degree found / missing | 1453 / 262 | 0.494 / 0.526 | |

Readings:
1. Finance is the easiest family because its vocabulary is distinctive. Data and cloud JDs are hardest because they overlap with software.
2. **Within-family pairs are the hard case** (0.454). Rejecting an accountant for a Java job is easy. Ranking three Java developers is not.
3. Missing information does not collapse performance, because missing values are modelled as their own state.

## 5. Error analysis (most confident test errors, from `reports/error_cases.md`)

| # | pair | true → predicted (score) | what happened | root cause |
|---|---|---|---|---|
| 1 | 7681 | Suitable → Unsuitable (0.4) | The JD's required years were parsed as **20**, from *"For the past 20 years, we have powered many Digital Experiences…"*. The window contains "Experiences", so the regex accepted it. The resume's 11.6 years then looked like a confirmed shortfall. | **Parser bug.** It is 1 of the 4 JDs (of 350) with ≥ 12 parsed years. |
| 2 | 7576, 7105 | Suitable / Partial → Unsuitable (0.1, 0.0) | A Business Analyst JD whose extracted "mandatory" skills include `mechanical engineering`, `ci/cd` and `banking`. These come from the *company description* ("IT infrastructure provider supporting industries including banking…"), not the requirements. Coverage looked like 1/5. | **Boilerplate counted as requirements.** Skill extraction does not separate "About us" text from "Requirements" when the JD has no headers. |
| 3 | 6706, 6246 | Unsuitable → Suitable (99.5, 98.5) | Two finance resumes (~3.3 years, bachelor's) for a finance JD. 6–8 of 14 mandatory skills matched and the embedding percentile was 0.87. The JD's other test candidates were 15 Partial and 8 Unsuitable, with none Suitable. The JD centres on NetSuite reporting, but the resumes only show QuickBooks or general accounting. | **Equal weight for every skill** (generic "accounting" counts as much as the key tool), plus **over-confidence**: a score of 99 for a pair the labeller rejected. |
| 4 | 6994 | Unsuitable → Suitable (98.0) | JD: 15+ years, bachelor's, Java / Kafka / Kubernetes / microservices. Resume: 17 years, **associate degree**, none of those four technologies, but a very high semantic percentile (0.98) from generic IT wording. | The model over-trusts seniority and semantic similarity and **under-weights missing core technologies and the degree shortfall**. This matches the ablation where skill features added little on this dataset. |
| 5 | 7182 | Partial → Unsuitable (0.1) | JPMorgan Software Engineer II asking for 2 years. The candidate has 13 years. The model applied the over-qualification pattern it learned (EDA F3: > 8 years over → 91 % Unsuitable). Also, `plc` was falsely extracted from "automation". | A **learned bias** (over-qualification) applied too strongly, plus one taxonomy false positive. |
| 6 | 6942 | Unsuitable → Partial (50.7) | Java Developer JD, 4/5 mandatory skills matched, high TF-IDF (0.19). This JD's test candidates were 64 Unsuitable, 19 Partial and 0 Suitable, a very strict labeller for this JD. | **JD-level label prior** that cannot be predicted from one pair (EDA F1). This is arguably label noise rather than a model error. |
| 7 | 7840 | Suitable → Unsuitable (0.1) | An engineering JD where no skill was recognised (0 mandatory). The resume is a marketing-company founder. The JD rated 23 of its 33 test candidates Suitable. | **Taxonomy gap plus a lenient JD**. With no recognised skills the model falls back on job-family mismatch. |

**Patterns.**
- Errors 1, 2 and 5 are *feature-extraction* errors. They are fixable and measurable.
- Errors 3 and 4 are *weighting and confidence* errors.
- Errors 6 and 7 are *label-prior or noise* cases. The same JD is strict or lenient in ways no single-pair model can see.

## 6. Recommended improvements, each with how to measure it

1. **Tighten the years regex.** Require "experience" within about 5 tokens *after* the number, and reject "past/last N years".
   Measure: hand-check the 4 JDs with ≥ 12 parsed years plus 30 random JDs (current precision: 1 known false positive out of 4 high values),
   then rerun CV.
2. **Section-aware requirement extraction.** Drop "About us/Benefits" paragraphs and only take mandatory skills from requirement sections
   when they exist. Measure: precision of mandatory skills on 30 hand-labelled JDs, and the CV macro-F1 change.
3. **Weight skills by specificity** (IDF over training JDs), and add a "missing core technology" count. Measure: CV macro-F1 and the
   synthetic *partial* scenario accuracy (currently 22 %).
4. **Calibrate** with isotonic regression on out-of-fold predictions. Measure: test Brier and log-loss (currently 0.171–0.221 and 1.369).
5. **Re-annotate 100 test pairs** with 2 human raters to measure label noise. If inter-rater agreement is around 0.5 macro-F1, the
   current model is near the ceiling and the effort should go to data, not models.

## 7. Synthetic stress test (108 hand-designed pairs, never used in training; `reports/synthetic_predictions.csv`)

These are run through the public `predict()` function. Mean latency is **0.073 s per prediction** on CPU (8 cores; 0.078 s in an earlier identical run).

| scenario (true label) | accuracy | mean score | predictions |
|---|---|---|---|
| strong (Suitable) | **1.00** | 93.5 | 27 Suitable |
| missing_info: no years and no degree written (Suitable) | **1.00** | 80.0 | 27 Suitable |
| weak: unrelated profile (Unsuitable) | **0.93** | 7.3 | 25 Unsuitable, 2 Partial |
| partial: half the mandatory skills (Partial) | 0.22 | 67.5 | 21 Suitable, 6 Partial |

Overall: macro-F1 0.714, accuracy 0.787.

- **Ranking is right for every role.** The mean score of strong candidates is above that of partial candidates for all 9 roles, and far above weak candidates.
  This includes the unseen **LLM Application Engineer** role, whose core skills (LangChain, RAG, vector databases) are not in the taxonomy.
  Its scores were strong 98.6, partial 81.4 and weak 1.9.
- **Missing vs mismatch:** for all 27 missing-info cases, `experience_assessment.status` and `qualification_assessment.status` were
  `"not_stated"` (100 %). None was reported as a confirmed mismatch, and none was scored down to Unsuitable.
- **Weakness:** "half the skills" candidates are scored too high. The Partial band (20–51) learned from the public data is narrow, and the
  monotone model rewards the skills that *are* present. This is the same Partial-vs-Suitable confusion seen on the real test set.
