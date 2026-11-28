"""Latency and memory benchmark for predict(). Output: reports/benchmark.json

cold  = first predict() in a fresh process (loads model artefact + MiniLM encoder)
warm  = every later call, measured over the 108 synthetic stress pairs (repeated 3x)
Memory = peak resident set size of the process (Linux/macOS via `resource`).
Run:  python scripts/benchmark.py
"""
import json
import os
import platform
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
ROOT = os.path.join(os.path.dirname(__file__), "..")


def peak_rss_mb():
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(r / 1024 / (1024 if sys.platform == "darwin" else 1), 1)  # KB on Linux, bytes on macOS
    except ImportError:  # Windows
        return None


def main():
    import pandas as pd
    t0 = time.perf_counter()
    from matcher import predict
    syn = pd.read_csv(os.path.join(ROOT, "data", "synthetic", "stress_cases.csv"))
    t1 = time.perf_counter()
    predict(syn.resume[0], syn.jd[0])
    cold = time.perf_counter() - t1
    rss_after_load = peak_rss_mb()
    times = []
    for _ in range(3):
        for r, j in zip(syn.resume, syn.jd):
            s = time.perf_counter()
            predict(r, j)
            times.append(time.perf_counter() - s)
    long_resume = open(os.path.join(ROOT, "samples", "resume_good_data_analyst.txt")).read() * 60  # ~25k chars
    s = time.perf_counter()
    predict(long_resume, syn.jd[0])
    long_t = time.perf_counter() - s
    times.sort()
    out = {
        "platform": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}, {os.cpu_count()} CPUs",
        "import_seconds": round(t1 - t0, 2),
        "cold_first_predict_seconds": round(cold, 2),
        "warm_calls": len(times),
        "warm_mean_seconds": round(sum(times) / len(times), 4),
        "warm_p50_seconds": round(times[len(times) // 2], 4),
        "warm_p95_seconds": round(times[int(len(times) * 0.95)], 4),
        "long_resume_25k_chars_seconds": round(long_t, 3),
        "peak_rss_mb_after_first_predict": rss_after_load,
        "peak_rss_mb_end": peak_rss_mb(),
        "model_artefact_mb": round(os.path.getsize(os.path.join(ROOT, "models", "model.joblib")) / 1e6, 1),
    }
    with open(os.path.join(ROOT, "reports", "benchmark.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
