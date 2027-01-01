# S6E12 final day: no training, runs in about a minute.
#   submission.csv        the 0.84634 public file, copied byte for byte
#   submission_hedge.csv  half that ranking, half your own stack (second final pick)
# The public file is Sameer Shaikh's work ("Employee Attrition: Where Blending Helps").
import os, shutil
from hashlib import sha256
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata

ROOT = Path(os.environ.get("INPUT_DIR", "/kaggle/input"))
V44_SHA = "7fc29bc1d3d05599e0775f72f89d87ac2003d2c832e8100f0782e553d408daba"
csvs = sorted(ROOT.rglob("*.csv"))
subs = [p for p in csvs if p.name in ("submission.csv", "best_dec29_submission.csv")]

best = next((p for p in subs if sha256(p.read_bytes()).hexdigest() == V44_SHA), None)
if best is None:
    best = next((p for p in subs if p.name == "best_dec29_submission.csv"), None) or \
           next((p for p in subs if "where-blending-helps" in str(p)), None)
    assert best, "Add the output of employee-attrition-where-blending-helps"
    print("WARNING: not the exact version I inspected, check its public score")
shutil.copyfile(best, "submission.csv")
print("submission.csv <-", best)

a = pd.read_csv("submission.csv", float_precision="round_trip")
assert len(a) == 299867 and a.id.is_unique and a.attrition.between(0, 1).all()

stack = next((p for p in csvs if p.name == "submission_stack.csv"), None)
if stack:
    s = pd.read_csv(stack).set_index("id").attrition.reindex(a.id).to_numpy()
    assert np.isfinite(s).all()
    nz = lambda v: ndtri((rankdata(v, method="ordinal") - 0.5) / len(v))
    out = np.empty(len(a))
    out[np.argsort(0.5 * nz(a.attrition) + 0.5 * nz(s), kind="stable")] = np.sort(a.attrition)
    pd.DataFrame({"id": a.id, "attrition": out}).to_csv("submission_hedge.csv", index=False, float_format="%.17g")
    print("submission_hedge.csv <- half public, half", stack)
else:
    other = next((p for p in csvs if p.name == "submission_honest_private_hedge.csv"), None)
    if other:
        shutil.copyfile(other, "submission_hedge.csv")
        print("submission_hedge.csv <- the author's hedge file", other)
    else:
        print("no hedge: attach your submission_stack.csv")
