# Exploratory data analysis: findings

Every number below comes from `scripts/eda.py` (`reports/eda_stats.json`) and is computed on the **train split only** (6,228 pairs).
The charts are in `reports/figures/`.

### F1. Labels are imbalanced and depend heavily on the JD (`f1_labels_and_jd_concentration.png`)

![f1_labels_and_jd_concentration.png](figures/f1_labels_and_jd_concentration.png)

- The class split is 50.4 % Unsuitable, 25.0 % Partially Suitable and 24.7 % Suitable, so accuracy is misleading. Always predicting "Unsuitable"
  gets 50 % accuracy but a macro-F1 of only 0.22, which is why macro-F1 is our main metric.
- **59.1 % of JDs have no Suitable candidate at all**, and 13.0 % of JDs give every candidate the same label. Much of the label is
  explained by *which JD* a pair belongs to, so it is a JD-level confounder. This is why every split is grouped by JD.

### F2. Text similarity is only a weak signal, and Partial vs Suitable barely differ (`f2_similarity_by_label.png`)

![f2_similarity_by_label.png](figures/f2_similarity_by_label.png)

- Spearman correlation with the ordinal label: embedding cosine 0.257, TF-IDF cosine 0.271 and mandatory-skill coverage 0.198.
  All have p < 1e-50, so the signal is real but weak.
- Median embedding cosine is 0.443, 0.493 and 0.514 for Unsuitable, Partial and Suitable, and the boxes overlap heavily.
- Median mandatory-skill coverage is 0.200, 0.333 and 0.333. **Partial and Suitable are indistinguishable on skill coverage**,
  which predicts the main error mode (the Partial class has the lowest F1 in evaluation).

### F3. Misleading relationship: more experience does not mean more suitable (`f3_experience_misleading.png`)

![f3_experience_misleading.png](figures/f3_experience_misleading.png)

- The overall Spearman correlation between resume years and the label is **-0.067**, which looks like "experience is irrelevant".
- It is actually an inverted U. If the resume has 0 to 3 years *more* than the JD asks for, only 25.2 % of pairs are Unsuitable.
  If it is more than 3 years short, 57.6 % are. If it is **more than 8 years over the requirement, 91.2 % are Unsuitable**.
- A linear correlation hides this completely. This is why we use trees and an explicit `years_gap` feature, and why
  `predict()` flags possible over-qualification. Experience and education features are the most important feature
  group: dropping them lowers CV macro-F1 from 0.481 to 0.431 (EXPERIMENTS.md, ablation A2).

### F4. Job-family agreement matters, and it is asymmetric (`f4_domain_heatmap.png`)

![f4_domain_heatmap.png](figures/f4_domain_heatmap.png)

- Same-family pairs are Suitable 33.8 % of the time, against 18.0 % for cross-family pairs.
- Software resumes for finance JDs are Suitable in 0.00 % of 225 pairs. Finance resumes for software JDs are Suitable in 8 % of 112.
  Software resumes for cloud JDs are Suitable in 43 % of 190 pairs, above the 33.8 % same-family average. Families transfer one way more than the other.

### F5. Missing information is common, not random, and must not be read as "bad" (`f5_missing_information.png`)

![f5_missing_information.png](figures/f5_missing_information.png)

- Only 70.8 % of pairs have a JD that states required years, and 56.1 % one that states a degree. A degree was found in 85.1 % of resumes.
- When the JD states years, 27.3 % of pairs are Suitable, against 18.3 % when it does not.
- Resumes **without** a detectable degree are *more* often Suitable (30.2 % vs 23.7 %). Imputing a missing degree as 0
  would therefore push the model the wrong way. Missing values stay NaN, the linear models get missing-indicator columns, and
  `predict()` reports "not_stated" separately from "confirmed_mismatch".

### F6. Length is a spurious signal (`f6_length_spurious.png`)

![f6_length_spurious.png](figures/f6_length_spurious.png)

- Spearman correlation with the label: log resume length 0.003, log JD length 0.029 and number of resume skills 0.060. On its own, length is useless.
- Yet in experiment round 1, LightGBM *used* JD length non-linearly, and removing the length features cost 0.048 CV macro-F1.
  Length reflects how this dataset's postings were written, not candidate fit, so we treat it as a shortcut and exclude it
  from every model from round 2 onwards. The cost is reported as an ablation.

### F7. Leakage: the validation scheme changes the answer more than the model does (`f7_leakage_split.png`)

![f7_leakage_split.png](figures/f7_leakage_split.png)

- The same default LightGBM scores a **macro-F1 of 0.695 with random 5-fold CV and 0.480 with GroupKFold by JD**.
- With a random split, the model sees the same JD's other candidates during training and learns the JD's label prior. CampusPe's
  hidden set will contain new JDs, so 0.48 is the honest number and 0.70 would have been a misleading headline.
