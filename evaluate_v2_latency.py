"""
evaluate_v2_latency.py -- end-to-end latency of the deployed decision (config.VERDICT_MODEL, v3 by default) on this machine
===============================================================================
Protocol (fixed before running):
  * 50 DEV claims (seed 11) from all dev rows with a claim > 10 chars; query = evaluate_v2.make_query.
  * One untimed warm-up call (model loading), then each claim is verified once with
    backend.verdict.verify_claim using the backend/config.py defaults (the app path; nothing excluded).
  * Reported: mean, median, 90th percentile and max wall-clock seconds per claim, CPU only.
  * Translation for display (backend/app.py) is NOT included; it is a network call to Google.
Output: eval_v2/latency_v2.json
"""
import json
import os
import random
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import evaluate_v2 as v2  # noqa: E402
from backend import config  # noqa: E402
from backend.verdict import verify_claim  # noqa: E402


def main():
    df, _ = v2.load_base()
    rows = [i for i in range(len(df)) if df.split[i] == "dev" and len(df.claim[i].strip()) > 10]
    rows = random.Random(11).sample(rows, 50)
    verify_claim(v2.make_query(df.claim[rows[0]]))   # warm-up (loads all models), not timed
    times, methods = [], []
    for i in rows:
        t0 = time.perf_counter()
        r = verify_claim(v2.make_query(df.claim[i]))
        times.append(time.perf_counter() - t0)
        methods.append(r["method"])
    t = np.array(times)
    res = {"n": len(t), "mean_s": float(t.mean()), "median_s": float(np.median(t)),
           "p90_s": float(np.percentile(t, 90)), "max_s": float(t.max()),
           "method_counts": {m: methods.count(m) for m in set(methods)},
           "config": {"verdict_model": config.VERDICT_MODEL, "use_reranker": config.USE_RERANKER, "match_threshold": config.MATCH_THRESHOLD,
                      "stance_threshold": config.STANCE_THRESHOLD},
           "note": "CPU only, this machine; excludes Google Translate display step"}
    with open(os.path.join(v2.OUT_ROOT, "latency_v2.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
