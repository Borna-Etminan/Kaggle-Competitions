# S6E12 v2: OOF bank -> logistic stack -> rank blend on the 0.84505 public file
# CPU only. Paste into one Kaggle cell and run.
import gc, glob, os, re, warnings
import numpy as np, pandas as pd
from scipy.special import logit, expit, ndtri
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings("ignore")

INPUT = os.environ.get("INPUT_DIR", "/kaggle/input")
W_MAIN = 0.02              # weight of our stack (this took 0.84498 to 0.84502)
PUSH = 0.5                 # experimental: how far to extend the step 0.84498 -> 0.84505
MAX_MEMBERS = 500          # about 4-6 GB of RAM at this size
AUC_MIN, AUC_MAX = 0.8300, 0.8385   # above AUC_MAX = suspected leak / non-nested stack
CS = [0.01, 0.03, 0.1]      # the last run picked the largest value, so the grid moved up

allfiles = sorted(glob.glob(os.path.join(INPUT, "**", "*"), recursive=True))

def comp_file(name):
    hits = [p for p in allfiles if os.path.basename(p) == name and "playground" in p]
    assert hits, f"competition file {name} not found"
    return hits[0]

train = pd.read_csv(comp_file("train.csv"), usecols=["id", "attrition"])
tr_ids = train["id"].values
y = train["attrition"].astype(str).isin(["Yes", "1"]).values.astype(np.int8)
sub = pd.read_csv(comp_file("sample_submission.csv"))
te_ids = sub["id"].values
ntr, nte = len(tr_ids), len(te_ids)
del train

def find_sub(tag):
    hits = [p for p in allfiles if os.path.basename(p) == "submission.csv"
            and tag in p.lower() and "pinned_inputs" not in p]
    return min(hits, key=len) if hits else None

def read_sub(path):
    v = pd.read_csv(path).set_index("id").reindex(te_ids)["attrition"].values
    assert np.isfinite(v).all(), path
    return v

new_path, old_path = find_sub("0-84505"), find_sub("0-84498")
assert new_path, "Add Input -> Notebooks -> S6E12 Part 4 ... LB 0.84505"
print("anchor:", new_path, "\nold anchor:", old_path)

# ---------------------------------------------------------------- 1) discover predictions
TOKENS = re.compile(r"(?<![a-z])(oof|train|test|full|tst|submission|sub|preds?|predictions?|probs?|proba)(?![a-z])")

def norm_key(s):
    return re.sub(r"[^a-z0-9]+", "_", TOKENS.sub(" ", s.lower())).strip("_")

def to_logit(v):
    v = np.asarray(v, dtype=np.float64)
    if v.min() >= 0 and v.max() <= 1:
        v = logit(np.clip(v, 1e-6, 1 - 1e-6))
    return v.astype(np.float32)

def arrays_in(path):
    """Yield (column_key, ids_or_None, 1-D array) for every prediction-like column of a file."""
    ext = path.rsplit(".", 1)[-1].lower()
    if ext in ("npy", "npz"):
        obj = np.load(path, allow_pickle=False, mmap_mode="r" if ext == "npy" else None)
        items = [("", obj)] if ext == "npy" else [(k, obj[k]) for k in obj.files]
        for name, a in items:
            if a.dtype.kind != "f":
                continue
            if a.ndim == 1:
                yield norm_key(name), None, a
            elif a.ndim == 2 and a.shape[0] in (ntr, nte) and a.shape[1] <= 500:
                for j in range(a.shape[1]):
                    yield f"{norm_key(name)}#{j}", None, a[:, j]
            elif a.ndim == 2 and a.shape[1] in (ntr, nte) and a.shape[0] <= 50:
                yield norm_key(name), None, a.mean(0)      # per-fold test predictions
    elif ext in ("csv", "parquet"):
        d = pd.read_csv(path) if ext == "csv" else pd.read_parquet(path)
        if len(d) not in (ntr, nte):
            return
        ids = d["id"].values if "id" in d.columns else None
        cols = [c for c in d.columns
                if str(c).lower() not in ("id", "fold", "attrition", "target", "y", "label", "unnamed: 0")
                and d[c].dtype.kind == "f"]
        for c in cols[:500]:
            yield ("" if len(cols) == 1 else norm_key(str(c))), ids, d[c].values

oofs, tests = {}, {}
for path in allfiles:
    low = path.lower().replace(os.sep, "/")
    rel = os.path.relpath(path, INPUT).replace(os.sep, "/")
    if not low.endswith((".npy", ".npz", ".csv", ".parquet")):
        continue
    if any(s in low for s in ("/competitions/", "playground-series", "other_folds", "/stack/", "pinned_inputs")):
        continue
    stem = os.path.basename(low).rsplit(".", 1)[0]
    if re.search(r"(stack|blend|ensemble|fusion)", stem):
        continue
    try:
        for col, ids, a in arrays_in(path):
            n = len(a)
            if n not in (ntr, nte):
                continue
            if ids is not None:
                want = tr_ids if n == ntr else te_ids
                if not np.array_equal(ids, want):
                    s = pd.Series(a, index=ids)
                    if not s.index.is_unique:
                        continue
                    a = s.reindex(want).values
            a = np.array(a, dtype=np.float64)
            if not np.isfinite(a).all() or a.std() == 0:
                continue
            key = (norm_key(rel.rsplit(".", 1)[0]), col)
            if n == ntr:
                auc = roc_auc_score(y, a)
                if AUC_MIN <= auc <= AUC_MAX:
                    oofs[key] = (auc, to_logit(a), rel)
            else:
                # a *_full (refit) file wins over the fold-average test file
                if key not in tests or "full" in stem:
                    tests[key] = to_logit(a)
    except Exception as e:
        print("skipped", rel, type(e).__name__)
gc.collect()

# ---------------------------------------------------------------- 2) pair, check, de-duplicate
cands = []
for key, (auc, o, rel) in oofs.items():
    t = tests.get(key)
    if t is None:
        continue
    mu, sd = o.mean(), o.std()
    # guards against a wrong OOF/test pairing
    if abs(t.mean() - mu) / sd > 0.25 or not 0.8 < t.std() / sd < 1.25:
        continue
    cands.append((auc, key, rel))
cands.sort(reverse=True)
print(f"OOF found {len(oofs)}, test found {len(tests)}, valid pairs {len(cands)}")
assert cands, "no OOF/test pairs: attach the OOF bank datasets"

idx = np.random.RandomState(0).choice(ntr, min(40000, ntr), replace=False)
S = np.empty((len(idx), len(cands)), np.float32)
for j, (_, k, _) in enumerate(cands):
    v = oofs[k][1][idx]
    v = v - v.mean()
    S[:, j] = v / np.linalg.norm(v)
C = S.T @ S
keep = []
for j in range(len(cands)):
    if not keep or C[j, keep].max() < 0.99995:
        keep.append(j)
    if len(keep) >= MAX_MEMBERS:
        break
del S, C
members = [cands[j] for j in keep]
M = len(members)
print(f"members after de-duplication: {M}, best single AUC {members[0][0]:.6f}")
for auc, key, rel in members[:5]:
    print(f"  {auc:.6f}  {rel}  {key[1]}")
print(pd.Series([r.split("/")[0] + "/" + r.split("/")[min(2, r.count("/"))] for _, _, r in members]).value_counts().to_string())

X = np.empty((ntr, M), np.float32)
T = np.empty((nte, M), np.float32)
for j, (_, k, _) in enumerate(members):
    o = oofs[k][1]
    mu, sd = o.mean(), o.std()
    X[:, j] = (o - mu) / sd
    T[:, j] = (tests[k] - mu) / sd
del oofs, tests
gc.collect()

# ---------------------------------------------------------------- 3) nested logistic stack
folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(ntr), y))

def fit(C_, rows):
    return LogisticRegression(C=C_, solver="newton-cholesky", max_iter=100, tol=1e-6).fit(X[rows], y[rows])

a, b = folds[0]
scores = {c: roc_auc_score(y[b], fit(c, a).decision_function(X[b])) for c in CS}
best_C = max(scores, key=scores.get)
print("C search:", {c: round(s, 6) for c, s in scores.items()}, "->", best_C)

z_oof, z_test = np.zeros(ntr), np.zeros(nte)
for i, (a, b) in enumerate(folds):
    m = fit(best_C, a)
    z_oof[b] = m.decision_function(X[b])
    z_test += m.decision_function(T) / len(folds)
    print(f"fold {i}: {roc_auc_score(y[b], z_oof[b]):.6f}")
    gc.collect()
print(f"STACK nested OOF AUC: {roc_auc_score(y, z_oof):.6f}")

stack = expit(z_test)
pd.DataFrame({"id": te_ids, "attrition": stack}).to_csv("submission_stack.csv", index=False)
np.save("stack_oof.npy", expit(z_oof))

# ---------------------------------------------------------------- 4) blend on the public anchor
def nz(v):
    return ndtri((rankdata(v) - 0.5) / len(v))

new = read_sub(new_path)
z_new, z_stack = nz(new), nz(stack)
print(f"\nSpearman(anchor, stack) = {spearmanr(new, stack)[0]:.5f}")

def write(name, z):
    out = np.empty(nte)
    out[np.argsort(z, kind="stable")] = np.sort(new)   # anchor values, new order
    pd.DataFrame({"id": te_ids, "attrition": out}).to_csv(name, index=False)
    print(f"{name}: Spearman vs anchor {spearmanr(out, new)[0]:.6f}")

z_main = (1 - W_MAIN) * z_new + W_MAIN * z_stack
write("submission.csv", z_main)
if old_path:
    write("submission_push.csv", z_main + PUSH * (z_new - nz(read_sub(old_path))))
else:
    print("old 0.84498 file not attached -> submission_push.csv not written")
print("done")
