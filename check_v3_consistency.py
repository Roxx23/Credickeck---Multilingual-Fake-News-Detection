"""Sanity check: the app path (backend.verdict.verify_claim, v3) gives the same verdict as evaluate_v3.py
for the first 20 DEV claims of the evidence cache (same 'unseen' exclusion). Not a result; prints matches."""
import json, os, sys
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import evaluate_v2 as v2
import evaluate_v3 as e3
from backend import verdict_v3
from backend.verdict import verify_claim

df, gold = v2.load_base()
recs = e3.load("dev")[:20]
model = verdict_v3.load_model()
exp = [x[0] for x in e3.predict_all(model, recs)]
got = []
for r in recs:
    out = verify_claim(r["query"], exclude=gold[r["row_id"]])
    got.append({"FAKE": "FALSE", "MISLEADING": "MISLEADING", "TRUE": "TRUE"}.get(out["verdict"], "ABSTAIN"))
same = sum(a == b for a, b in zip(exp, got))
res = {"n": len(recs), "same": same, "pairs": list(zip(exp, got))}
json.dump(res, open(os.path.join(v2.OUT_ROOT, "v3", "consistency_check.json"), "w"), indent=2)
print(res)
