# S6E12: one script for every input. Uses whatever is attached; CPU only.
#   submission.csv        public-score version (almost entirely the best public file)
#   submission_hedge.csv  half public files, half your own stack (second final pick)
#   submission_stack.csv  your stack alone
import gc, glob, os, re, warnings
from hashlib import sha256
import numpy as np, pandas as pd
from scipy.special import logit, expit, ndtri
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings("ignore")

INPUT = os.environ.get("INPUT_DIR", "/kaggle/input")
MAX_MEMBERS = 500
AUC_MIN, AUC_MAX = 0.8300, 0.8385
CS = [0.01, 0.03, 0.1]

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

def train_stack():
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

    return stack

# ---------------------------------------------------------------- A) your stack
saved = [p for p in allfiles if os.path.basename(p) == "submission_stack.csv"]
if saved:
    stack = pd.read_csv(saved[0]).set_index("id").reindex(te_ids)["attrition"].values
    print("stack: reused", saved[0])
else:
    print("stack: training from the attached OOF datasets")
    stack = train_stack()
assert np.isfinite(stack).all()

# ---------------------------------------------------------------- B) public rankings
csvs = [p for p in allfiles if os.path.basename(p) == "submission.csv" and "pinned_inputs" not in p]
digests = {p: sha256(open(p, "rb").read()).hexdigest() for p in csvs}

def by_sha(h):
    return next((p for p, d in digests.items() if d == h), None)

def by_path(*tags):
    return next((p for p in csvs if all(t in p.lower() for t in tags)), None)

def read(p):
    if p is None:
        return None
    v = pd.read_csv(p).set_index("id").reindex(te_ids)["attrition"].values
    assert np.isfinite(v).all(), p
    return v

# name: (ranking, weight). Newest file dominates: older ones are its ancestors.
public = {
    "lb84624": (read(by_sha("1911213dd57e1514b50f32b0c45ba3f56b561503aa956c44e70950a08b94b550")
                     or by_path("who-carries", "0-84624")), 0.985),
    "lb84600": (read(by_sha("094d0708812f6426ecf8b65238f1fcf21cefdc8eaab06d9bb67a445aeb174497")), 0.003),
    "lb84581": (read(by_sha("5aec997bb14ad911a635edf7ee39dc7b0df33667758ca021ad2ef4724b2591b6")), 0.002),
    "lb84505": (read(by_path("0-84505")), 0.001),
}
npz = next((p for p in allfiles if os.path.basename(p) == "projected_fits.npz"), None)
if npz:
    with np.load(npz) as f:
        H = f["center"] + 0.70 * (f["correction_29"] + f["correction_30"]) / 2
    public["lb84622"] = (H, 0.006)
public = {k: v for k, v in public.items() if v[0] is not None}
best = next((k for k in ("lb84624", "lb84622", "lb84600", "lb84581", "lb84505") if k in public), None)
assert best, "attach the Who Carries the Stack output or the Five Rank Fits dataset"
if best != "lb84624":
    print("WARNING: the 0.84624 file is missing, using", best, "as the base")
    public[best] = (public[best][0], 0.985)

def nz(v):
    return ndtri((rankdata(v, method="ordinal") - 0.5) / len(v))

total = sum(w for _, w in public.values()) + 0.003
z_pub = sum(w * nz(v) for v, w in public.values()) / sum(w for _, w in public.values())
z_stack = nz(stack)
z_main = sum(w * nz(v) for v, w in public.values()) / total + 0.003 / total * z_stack
z_hedge = 0.5 * z_pub + 0.5 * z_stack
for k, (v, w) in public.items():
    print(f"used {k}: weight {w / total:.3f}")
print(f"used your stack: weight {0.003 / total:.3f}")

values = np.arange(1, nte + 1) / (nte + 1)
base_z = nz(public[best][0])
for name, z in (("submission.csv", z_main), ("submission_hedge.csv", z_hedge), ("submission_stack.csv", z_stack)):
    out = np.empty(nte)
    out[np.argsort(z, kind="stable")] = values
    pd.DataFrame({"id": te_ids, "attrition": out}).to_csv(name, index=False)
    print(f"{name}: Spearman vs base {spearmanr(z, base_z)[0]:.6f}")
