# CampusPe AI/ML assignment: resume to job-description suitability

`predict(resume, job_description)` returns a 0–100 match score, a label (Suitable / Partially Suitable / Unsuitable),
matched skills, missing mandatory requirements, experience and qualification assessments, and an explanation.
It is a learned model: an ordinal LightGBM with monotone constraints over engineered features (skills, experience,
education, job family, TF-IDF and MiniLM-embedding similarity). It runs fully locally, with no paid APIs and no LLM calls.

## Results at a glance (all numbers come from runs in this repo)

| | macro-F1 | accuracy | ROC-AUC |
|---|---|---|---|
| Majority baseline (test) | 0.136 | 0.257 | – |
| TF-IDF-similarity rule baseline (test) | 0.369 | 0.400 | – |
| Logistic regression (test) | 0.434 | 0.461 | 0.654 |
| LightGBM multiclass (test, best repeated-CV config) | 0.474 | 0.525 | 0.723 |
| Hybrid MLP on embeddings + features (test) | 0.504 | 0.560 | 0.732 |
| **Final: ordinal LightGBM, monotone (test, 1,715 pairs, all JDs unseen)** | **0.499** | **0.550** | **0.740** |
| Final, repeated grouped CV on train (5×5) | 0.507 | – | 0.725 |
| Final, cold start (resume *and* JD unseen, 401 pairs) | 0.448 | – | 0.680 |
| Synthetic stress test (108 hand-built pairs, via `predict()`) | 0.714 | 0.787 | – |

These are modest numbers, and the docs explain why: the labels are noisy and JD-dependent, and Partial vs Suitable is
nearly indistinguishable in the data. The leakage-prone random split would have reported 0.695 instead of 0.48 for the same model.

| Document | Contents |
|---|---|
| [DATA.md](DATA.md) | sources, licences, labels, data-quality fixes, splits and leakage, biases, synthetic generator |
| [reports/EDA.md](reports/EDA.md) | 7 findings with charts in `reports/figures/` |
| [EXPERIMENTS.md](EXPERIMENTS.md) | experiment log: 3 rounds, 76 CV runs, ablations, repeated CV, model selection |
| [EVALUATION.md](EVALUATION.md) | test metrics, confusion matrix, calibration, per-category results, cold start, 7 analysed errors, stress test |
| [CRITICAL_THINKING.md](CRITICAL_THINKING.md) | answers to the 6 questions, with evidence |

## Setup

Requires Python 3.13 (tested with 3.13.5) on Linux or macOS, CPU only.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The trained model `models/model.joblib` (about 8 MB) is committed, so **no training is needed to use `predict()` or the UI**. On first use,
the free embedding model `sentence-transformers/all-MiniLM-L6-v2` (about 90 MB) downloads from the Hugging Face Hub and is cached. After that it loads offline.

## Use it

```python
from matcher import predict
out = predict(resume_text, job_description_text)   # JSON-serialisable dict
print(out["score"], out["label"], out["missing_mandatory_requirements"])
```

**UI (Streamlit):** upload a PDF or TXT resume, or paste the text, then paste the JD and click Evaluate.

```bash
streamlit run app.py            # opens http://localhost:8501
```

Sample inputs are in `samples/`. Tests: `python -m pytest -q tests/`.

### Output fields and what the score means

- `score`: 100 × (0.5 × P(Partially Suitable) + 1.0 × P(Suitable)), the model's *expected suitability*. It is a relative fit estimate
  for ranking, **not** a hiring probability. The probabilities are over-confident (EVALUATION §3).
- `label`: the score bucket. **< 20 = Unsuitable, 20–51 = Partially Suitable, ≥ 51 = Suitable.** The cut-offs were tuned for macro-F1 on
  cross-validation, and using them means the label never contradicts the score.
- `probabilities`: the three class probabilities.
- `matched_skills` / `missing_preferred_skills`: canonical skills from the taxonomy (`matcher/taxonomy.py`).
- `missing_mandatory_requirements`: a list of `{requirement, status, detail}` entries. **This is where missing information and confirmed
  mismatches are kept apart:**
  - `not_found_in_resume`: the skill is not evidenced. Text cannot prove someone lacks a skill.
  - `not_stated`: the resume gives no years or degree, so the information is missing. The model treats it as unknown (NaN), not as zero.
  - `confirmed_mismatch`: both sides state a value and the resume is below the requirement (for example 1.0 years vs 2+).
- `experience_assessment` / `qualification_assessment`: required vs candidate values, a status (`meets`, `confirmed_mismatch`,
  `not_stated` or `not_required`) and a one-line summary. Heavy over-qualification is flagged.
- `explanation`: a summary sentence, the top positive and negative factors (TreeSHAP), information gaps, warnings (for example very short
  input or no recognised skills) and a confidence level.

## Reproduce everything

```bash
./run_all.sh     # about 20-25 min on 8 CPU cores
```

This downloads the data (with a SHA-256 check), cleans it, builds features, runs EDA and all experiments, runs repeated CV, selects and
saves the final model, then evaluates it and runs the tests. Seeds are fixed at 42, and library versions are pinned in `requirements.txt`.
`reports/round1_v1_features/` and `reports/round2_v2_features/` are the logs of the two earlier rounds, made with earlier
feature and taxonomy versions as described in EXPERIMENTS.md. `run_all.sh` regenerates round 3, which is the final round.

## Project layout

```
matcher/            importable package
  text.py           cleaning (glued headers, unicode), near-duplicate keys
  taxonomy.py       ~120 canonical skills, aliases, job families
  parsing.py        years of experience, degree level, mandatory vs preferred requirements
  embeddings.py     MiniLM chunked document embeddings and cache
  features.py       27 pair features computed, 25 used (length excluded); NaN = unknown
  pipeline.py       PairFeaturizer, shared by training and inference (no train/serve skew)
  models.py         baselines, LogReg, LightGBM, ordinal LightGBM, MLP, score -> label
  inference.py      predict() and the output contract
scripts/            download_data, prepare_data, featurize, eda, train, repeated_cv, finalize, evaluate
data/synthetic/     stress-test generator and its 108 cases (data/raw and data/processed are git-ignored)
models/model.joblib final artefact (featuriser + model + cut-offs)
reports/            EDA.md, figures/, experiments*.json/md, repeated_cv.json, evaluation.json, error_cases.md
app.py              Streamlit UI
tests/              pytest smoke tests for predict()
```

## Assumptions

- The public dataset's labels (No Fit / Potential Fit / Good Fit) map to Unsuitable / Partially Suitable / Suitable and are taken as ground truth.
  Their provenance is undocumented (DATA.md §5).
- A skill in a JD counts as **mandatory** unless its sentence or section is marked preferred ("preferred", "a plus", "nice to have"…).
- "Current" or "Present" in a resume means the latest year written in that resume.
- The required degree is the lowest degree level the JD mentions.
- Input is English plain text. PDF text extraction uses `pypdf`, so scanned PDFs without a text layer are not supported (the UI warns).

## Limitations (details in CRITICAL_THINKING.md §6 and EVALUATION.md)

1. **Accuracy ceiling.** Test macro-F1 is about 0.50, and 0.45 when both resume and JD are new. Partial vs Suitable is close to chance.
   This looks like label noise and JD-specific strictness rather than model capacity.
2. **Domain shift.** The training data is US white-collar resumes (finance, software, business analysis, data) with a median of about 8 years
   of experience. Freshers and campus profiles are under-represented. A short fresher resume with the right skills scores high even when the
   JD asks for 2+ years, because missing experience is treated as unknown rather than as a shortfall.
3. **Rule-based extraction.** The taxonomy and regexes miss unknown skills (similarity features partly compensate) and make some errors.
   For example, "for the past 20 years" was parsed as a 20-year requirement, and company boilerplate was counted as requirements.
4. **Over-confident probabilities** (log-loss 1.37), so the score should be used to rank candidates, not as a probability.
5. **Licence.** The public dataset declares no licence, so it is downloaded rather than redistributed.
6. **Fairness.** Names are not redacted before embedding. Years of experience correlates with age, and the model learned that heavy
   over-qualification is linked to "No Fit".

## AI-usage disclosure

AI coding assistants were used to help write code, scripts and documentation drafts for this project. I validated all outputs
independently:
- Every metric in the docs was produced by running the scripts here and was cross-checked against the JSON reports.
- Parser outputs were inspected by hand on random samples, which is how the "Current", "MS Excel" and taxonomy-alias bugs were found and fixed.
- Leakage was tested explicitly (random vs grouped CV, cold-start).
- `predict()` is covered by tests and hand-written cases.

No AI or LLM service is called at prediction time, and no paid API is required. The only pretrained model used is the open-source
all-MiniLM-L6-v2 sentence encoder, which runs locally.
