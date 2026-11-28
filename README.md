# CampusPe AI/ML assignment: resume to job-description suitability

**Problem.** Given a resume and a job description (JD) as plain text, estimate how suitable the candidate is. The output is a
0–100 score, a label (Suitable / Partially Suitable / Unsuitable), the matched skills, missing mandatory requirements,
experience and qualification assessments, and an explanation. The model must stay reliable on profiles and JDs it has never seen.

**Approach.** Rule-based parsers turn both texts into explainable signals: skills, mandatory vs preferred requirements, years of
experience, degree level and job family. These are combined with TF-IDF and local MiniLM-embedding similarity. An
**ordinal LightGBM with monotone constraints**, trained on 6,228 public labelled pairs and validated with splits grouped by JD,
makes the decision. Everything runs locally: no paid APIs and no LLM calls.

## Contents

1. [Results summary](#results-summary)
2. [Where each assignment requirement is answered](#where-each-assignment-requirement-is-answered)
3. [Setup (Linux / macOS / Windows)](#setup)
4. [Use it: `predict()` and the UI](#use-it)
5. [Output fields and what the score means](#output-fields-and-what-the-score-means)
6. [Robustness and determinism](#robustness-and-determinism)
7. [Performance: latency and memory](#performance-latency-and-memory)
8. [How evaluators can batch-test](#how-evaluators-can-batch-test)
9. [Reproduce everything](#reproduce-everything)
10. [Project layout](#project-layout)
11. [Assumptions](#assumptions)
12. [Limitations](#limitations)
13. [AI-usage disclosure](#ai-usage-disclosure)

## Results summary

All numbers come from runs in this repo (`reports/evaluation.json`, `reports/repeated_cv.json`).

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

Key takeaways:
- These are modest numbers, and the docs explain why. The labels are noisy and depend on the JD: 59 % of JDs rate no candidate
  Suitable. Partial vs Suitable is nearly indistinguishable in the data.
- **Leakage matters more than the choice of model.** A random row split reports 0.695 macro-F1 for the same model. The JD-grouped split gives 0.48.
- Unsuitable is separated well (F1 0.747). Of 847 Unsuitable test pairs, only 52 are called Suitable.
- Missing information is reported as `not_stated`, never as a mismatch. This held for all 27 synthetic missing-info cases.
- Warm latency is about 0.07 s per prediction on CPU (p95 0.11 s). The first call takes about 5.5 s because it loads the models ([details](#performance-latency-and-memory)).

| Leakage check (EDA F7) | Experience is non-linear (EDA F3) | Test confusion matrix |
|---|---|---|
| ![leakage](reports/figures/f7_leakage_split.png) | ![experience](reports/figures/f3_experience_misleading.png) | ![confusion](reports/figures/eval_confusion_matrix.png) |

## Where each assignment requirement is answered

| Assignment section | Where |
|---|---|
| A. Research and dataset preparation: sources, labels, assumptions, biases, data-quality fixes | [DATA.md](DATA.md) |
| B. Data analysis: 7 findings with charts, including misleading correlations and leakage | [reports/EDA.md](reports/EDA.md), [reports/figures/](reports/figures/) |
| C. Preprocessing and features: parsing, missing values, leakage prevention, justification | [DATA.md §3–4](DATA.md), [EXPERIMENTS.md](EXPERIMENTS.md), code in [matcher/](matcher/) |
| D. Modelling: 4 baselines + 4 model families, tuning, ablations, repeated CV, final selection | [EXPERIMENTS.md](EXPERIMENTS.md), [reports/experiments_table.md](reports/experiments_table.md) |
| E. Evaluation: F1, precision, recall, AUC, calibration, train/CV/test gap, per-category results, cold start, **7 analysed errors**, improvements | [EVALUATION.md](EVALUATION.md), [reports/error_cases.md](reports/error_cases.md) |
| 3. Input/output, score meaning, missing vs mismatch, `predict()`, basic UI | [below](#use-it), [matcher/inference.py](matcher/inference.py), [app.py](app.py) |
| 4. Critical thinking: the 6 questions | [CRITICAL_THINKING.md](CRITICAL_THINKING.md) |
| 5. Unseen inputs without retraining | committed artefact [models/model.joblib](models/model.joblib), [CRITICAL_THINKING.md §4](CRITICAL_THINKING.md) |
| 6–7. Reproducibility, trained model, dependencies, assumptions, limitations, AI disclosure | this README, [requirements.txt](requirements.txt), [run_all.sh](run_all.sh) |

## Setup

**Requires Python 3.12 or newer** (64-bit, CPU only). Python 3.11 will not work, because the pinned `numpy==2.5.5` needs Python 3.12+.
Tested with Python 3.12.16 and 3.13.5 on Linux, and Python 3.12 on Windows.

Linux / macOS:

```bash
python3.12 -m venv .venv          # or any python >= 3.12
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

The first install downloads about 1 GB (the CPU build of PyTorch, plus LightGBM, Streamlit and so on). The trained model `models/model.joblib`
(about 8 MB) is committed, so **no training is needed to use `predict()` or the UI**. On first use, the free embedding model
`sentence-transformers/all-MiniLM-L6-v2` (about 90 MB) downloads once from the Hugging Face Hub and is cached. After that it loads offline.

## Use it

```python
from matcher import predict
out = predict(resume_text, job_description_text)   # JSON-serialisable dict
print(out["score"], out["label"], out["missing_mandatory_requirements"])
```

Quick check with the bundled samples:

```bash
python -c "from matcher import predict; print(predict(open('samples/resume_good_data_analyst.txt').read(), open('samples/jd_data_analyst.txt').read())['label'])"
```

**UI (Streamlit):** upload a PDF or TXT resume, or paste the text, then paste the JD and click **Evaluate**.

```bash
streamlit run app.py            # opens http://localhost:8501  (same command on Windows, inside the activated venv)
```

Sample inputs are in [samples/](samples/). Tests: `python -m pytest -q tests/` (8 tests: output contract, missing vs mismatch, odd inputs, determinism).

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
- `input_valid`: `False` when the resume or the JD contains no letters at all (empty, whitespace, digits or symbols only). The output
  is then still a valid dict: score 0, label Unsuitable, `confidence: low` and an `Insufficient input: ...` note. It is not a real prediction.

## Robustness and determinism

`predict()` is built not to crash on unexpected input. Before any parsing, every input is sanitised:
- `None` becomes `""`, `bytes` are decoded as UTF-8 (invalid bytes replaced), and any other type goes through `str()`.
- Control characters are stripped. Unicode (accents, emoji, Devanagari, CJK) is kept.
- Input longer than 40,000 characters is truncated, with a warning. Before this cap, a 1 MB resume took about 8 s.
- When fewer than half of the letters are Latin, a warning says the text may not be English, because the parsers and taxonomy are English-only.
- Empty or letter-free input returns the `input_valid: False` result described above, instead of a misleading score.

`tests/test_predict.py` runs 12 odd-input cases through `predict()` and checks each returns a complete, JSON-serialisable dict:
empty, whitespace, one word, digits only, symbols, emoji, Hindi, Chinese, a resume with no sections, a ~1 MB resume, `None` and bytes.

**Determinism.** Inference has no randomness: the embedding model runs in eval mode and the LightGBM predictions are fixed. The same
inputs give a byte-identical output. A test checks this within one process. Hashing the JSON output of two separate Python processes
gave the same SHA-256.

## Performance: latency and memory

Measured with `python scripts/benchmark.py` (output in [reports/benchmark.json](reports/benchmark.json)) on Linux x86-64, 8 CPUs,
Python 3.13.5, CPU only, with the embedding model already cached on disk:

| Measure | Value |
|---|---|
| `import matcher` | 0.01 s (models load lazily) |
| Cold: first `predict()` in a new process (loads MiniLM + LightGBM) | 5.5 s |
| Warm: mean / median / p95 over 324 calls | 0.068 s / 0.048 s / 0.107 s |
| One 25,000-character resume (warm) | 0.34 s |
| Peak memory (RSS) after first call / after the whole benchmark | 600 MB / 728 MB |
| Model artefact on disk | 8.3 MB (plus about 90 MB for MiniLM in the Hugging Face cache) |

Times depend on the machine. Peak RSS is read with Python's `resource` module, which does not exist on Windows, so it is reported as `null` there.

## How evaluators can batch-test

Score a CSV of pairs with the included script. The script prints macro-F1 and accuracy when the CSV also has a `label` column
(Suitable / Partially Suitable / Unsuitable).

```bash
python scripts/batch_predict.py my_pairs.csv predictions.csv --resume-col resume --jd-col job_description
# example with the bundled stress-test cases:
python scripts/batch_predict.py data/synthetic/stress_cases.csv predictions.csv --jd-col jd
# -> 108 pairs scored in 10.1s ... macro-F1 0.7139  accuracy 0.7870
```

Or loop over `predict()` directly:

```python
import pandas as pd
from matcher import predict

df = pd.read_csv("my_pairs.csv")                        # columns: resume, job_description
outs = [predict(r, j) for r, j in zip(df["resume"], df["job_description"])]
df["score"] = [o["score"] for o in outs]
df["label_pred"] = [o["label"] for o in outs]
df["missing_mandatory"] = ["; ".join(m["requirement"] for m in o["missing_mandatory_requirements"]) for o in outs]
df.to_csv("predictions.csv", index=False)
```

## Reproduce everything

```bash
./run_all.sh     # about 25 min on 8 CPU cores
```

This downloads the data (with a SHA-256 check), cleans it, builds features, runs EDA and all experiments, runs repeated CV, selects and
saves the final model, then evaluates it and runs the tests. Seeds are fixed at 42, and library versions are pinned in `requirements.txt`.
`reports/round1_v1_features/` and `reports/round2_v2_features/` are the logs of the two earlier rounds, made with earlier
feature and taxonomy versions as described in EXPERIMENTS.md. `run_all.sh` regenerates round 3, which is the final round.

**Verified from a clean clone.** I cloned the repo into a temporary folder, created a fresh venv, installed `requirements.txt` and ran
`./run_all.sh` end to end. All tests passed, and the data-quality, EDA and test-set numbers (every row of `test_comparison` in
`reports/evaluation.json`) came out identical. The only differences were in the fourth decimal: repeated-CV macro-F1 of the final model
was 0.5068 vs 0.5067, and one non-selected LightGBM config moved by 0.0001. They come from multi-threaded LightGBM floating-point summation
order and do not change any decision. The retrained `model.joblib` is not byte-identical, but its test predictions are the same.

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
  batch_predict.py  score a CSV of resume/JD pairs (for evaluators)
  benchmark.py      latency and memory measurement -> reports/benchmark.json
data/synthetic/     stress-test generator and its 108 cases (data/raw and data/processed are git-ignored)
models/model.joblib final artefact (featuriser + model + cut-offs)
reports/            EDA.md, figures/, experiments*.json/md, repeated_cv.json, evaluation.json, error_cases.md
app.py              Streamlit UI
tests/              pytest tests for predict(): contract, missing vs mismatch, odd inputs, determinism
```

## Assumptions

- The public dataset's labels (No Fit / Potential Fit / Good Fit) map to Unsuitable / Partially Suitable / Suitable and are taken as ground truth.
  Their provenance is undocumented (DATA.md §5).
- A skill in a JD counts as **mandatory** unless its sentence or section is marked preferred ("preferred", "a plus", "nice to have"…).
- "Current" or "Present" in a resume means the latest year written in that resume.
- The required degree is the lowest degree level the JD mentions.
- Input is English plain text. PDF text extraction uses `pypdf`, so scanned PDFs without a text layer are not supported (the UI warns).

## Limitations

Details are in [CRITICAL_THINKING.md §6](CRITICAL_THINKING.md) and [EVALUATION.md](EVALUATION.md).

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
