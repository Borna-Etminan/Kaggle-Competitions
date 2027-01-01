# S6E12: rebuild the 0.84622 ranking from FU JUNHAO's "Five Rank Fits" dataset (V3), plus trial variants.
# Method and fitted arrays: FU JUNHAO, "S6E12 0.84622 Public LB Rank Ensemble".
# Inputs: competition data + fujunhao919/s6e12-five-rank-fits. CPU, internet off.
import os
from hashlib import sha256
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.special import ndtri

ROOT = Path(os.environ.get("INPUT_DIR", "/kaggle/input"))

def find(name):
    p = next(ROOT.rglob(name), None)
    assert p, f"{name} not found: add the dataset fujunhao919/s6e12-five-rank-fits (latest version)"
    return p

comp = next((p for p in ROOT.rglob("sample_submission.csv") if "playground-series-s6e12" in p.parts), None)
assert comp, "add the competition data"
sample = pd.read_csv(comp)
n = len(sample)
assert np.array_equal(sample.id, np.arange(699689, 999556))

folder = find("projected_fits.npz").parent

def archive(name, digest):
    path = folder / name
    assert sha256(path.read_bytes()).hexdigest() == digest, f"{name}: different dataset version"
    with np.load(path, allow_pickle=False) as data:
        out = dict(data)
    assert all(a.shape[-1] == n and np.isfinite(a).all() for a in out.values())
    return out

fits = archive("projected_fits.npz", "efecf47162b9c8d3eb2b2d97e4627690ce9d716611338da5f4ec4a6a0e6c450a")
old = archive("five_fits.npz", "121af1d9a47a0b48ae2f347c0e4e20aad2d6d9589430690149ad0bfc20966f4b")
grid = old["probability_grid"]
assert (np.diff(grid) > 0).all()

def score(strength):
    return fits["center"] + strength * (fits["correction_29"] + fits["correction_30"]) / 2

def position(x):
    return x.argsort(kind="stable").argsort()

def write(name, x):
    out = sample.copy()
    out["attrition"] = grid[position(x)]
    assert out.attrition.between(0, 1).all() and out.attrition.is_unique
    out.to_csv(name, index=False, lineterminator="\n")

# 1) exact 0.84622 ranking, checked against the author's digest
H = score(0.70)
digest = sha256(H.argsort(kind="stable").astype("<i4").tobytes()).hexdigest()
assert digest == "70842734e1c7800671827631868fdc2ae04f6d8be6cfca52546020d543bf4353"
write("submission.csv", H)
print("submission.csv = verified 0.84622 ranking")

# 2) trials: same direction, stronger or weaker (never scored as far as we know)
base = position(H)
for s in (0.55, 0.85, 1.00):
    name = f"submission_s{int(round(s * 100)):03d}.csv"
    write(name, score(s))
    print(f"{name}: mean rank move {np.abs(position(score(s)) - base).mean():.1f}")

# 3) optional: a very small share of your own stack
stack_file = next(ROOT.rglob("submission_stack.csv"), None)
if stack_file:
    s = pd.read_csv(stack_file).set_index("id").attrition.reindex(sample.id).to_numpy()
    assert np.isfinite(s).all()
    nz = lambda v: ndtri((rankdata(v) - 0.5) / len(v))
    write("submission_mystack.csv", 0.995 * nz(H) + 0.005 * nz(s))
    print("submission_mystack.csv: 0.5% of your stack")
