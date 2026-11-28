#!/usr/bin/env bash
# Reproduce every artefact from scratch (CPU, roughly 25 minutes).
set -euo pipefail
cd "$(dirname "$0")"
python scripts/download_data.py          # raw CSVs + SHA-256 check
python scripts/prepare_data.py           # cleaning, dedup, group ids -> data/processed/pairs.parquet
python scripts/featurize.py              # features + embeddings cache
python scripts/eda.py                    # reports/figures/f*.png, reports/eda_stats.json
python data/synthetic/make_synthetic.py  # stress-test cases
python scripts/train.py                  # all experiments -> reports/experiments*.{json,md}
python scripts/repeated_cv.py            # 5x5 grouped CV of top candidates
python scripts/finalize.py               # models/model.joblib
python scripts/evaluate.py               # test metrics, errors, stress test
python scripts/benchmark.py              # latency + memory -> reports/benchmark.json
python -m pytest -q tests/
