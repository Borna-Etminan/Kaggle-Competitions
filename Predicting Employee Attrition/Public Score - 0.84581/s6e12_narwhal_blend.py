# Small rank blend: public NARWHAL 0.84581 file + your own stack. No training, CPU only.
from hashlib import sha256
from pathlib import Path
import os
import numpy as np, pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata, spearmanr

ROOT = Path(os.environ.get("INPUT_DIR", "/kaggle/input"))
# checksum printed in the notebook for its 0.84581 submission.csv
SHA = "5aec997bb14ad911a635edf7ee39dc7b0df33667758ca021ad2ef4724b2591b6"

csvs = [p for p in ROOT.rglob("*.csv") if p.name.startswith("submission")]
anchors = [p for p in csvs if sha256(p.read_bytes()).hexdigest() == SHA]
if not anchors:
    anchors = [p for p in csvs if "narwhal-public-sota" in str(p) and p.name == "submission.csv"]
    assert anchors, "Attach the output of s6e12-narwhal-public-sota"
    print("WARNING: checksum differs, this may be another version of the notebook")
stacks = [p for p in csvs if p.name == "submission_stack.csv"] or list(Path(".").glob("submission_stack.csv"))
assert stacks, "Attach submission_stack.csv from your earlier run"
print("anchor:", anchors[0], "\nstack :", stacks[0])

a = pd.read_csv(anchors[0])
s = pd.read_csv(stacks[0]).set_index("id").attrition.reindex(a.id).to_numpy()
assert np.isfinite(s).all()

nz = lambda v: ndtri((rankdata(v) - 0.5) / len(v))
za, zs = nz(a.attrition), nz(s)
print(f"Spearman(anchor, stack) = {spearmanr(za, zs)[0]:.5f}")

for name, w in (("submission.csv", 0.01), ("submission_w02.csv", 0.02)):
    out = np.empty(len(a))
    out[np.argsort((1 - w) * za + w * zs, kind="stable")] = np.sort(a.attrition)
    pd.DataFrame({"id": a.id, "attrition": out}).to_csv(name, index=False, float_format="%.17g")
    print(name, "stack weight", w)
