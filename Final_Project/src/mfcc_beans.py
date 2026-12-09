"""MFCC features following the BEANS recipe (Hagiwara et al., 2023): audio at 44.1 kHz, 20 MFCCs,
50 ms window, 10 ms hop, mean/std/min/max over time -> 80 dims. Used with an SVM.
Cached in results/emb_mfcc_beans.npz. Official split + paired repeated CV against AST (same folds)."""
import json
import numpy as np, pandas as pd, librosa
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from data import ROOT, load_split
from grouped_eval import load

RES = ROOT / "results"; SR = 44100


def feat(w, sr):
    m = librosa.feature.mfcc(y=w.astype(np.float32), sr=sr, n_mfcc=20, n_fft=int(0.05 * sr), hop_length=int(0.01 * sr))
    return np.r_[m.mean(1), m.std(1), m.min(1), m.max(1)]


cache = RES / "emb_mfcc_beans.npz"
if cache.exists():
    Z = dict(np.load(cache))
else:
    Z = {}
    for s in ("train", "valid", "test"):
        d = load_split(s, target_sr=SR, max_seconds=10)
        Z[s] = np.stack(Parallel(-2)(delayed(feat)(w, sr) for w, sr in zip(d.wav, d.sr)))
        print(s, Z[s].shape, flush=True)
    np.savez(cache, **Z)

c = pd.read_csv(RES / "eda_clips.csv"); y = {s: c[c.split == s].label.values for s in ("train", "valid", "test")}
svm = lambda C: make_pipeline(StandardScaler(), SVC(C=C, kernel="rbf"))
va = {C: accuracy_score(y["valid"], svm(C).fit(Z["train"], y["train"]).predict(Z["valid"])) for C in (0.1, 1, 10, 100, 1000)}
C = max(va, key=va.get); p = svm(C).fit(Z["train"], y["train"]).predict(Z["test"])
out = {"C": C, "valid": va, "test_acc": accuracy_score(y["test"], p), "test_f1": f1_score(y["test"], p, average="macro")}
print(json.dumps(out, indent=1), flush=True)

# paired CV vs AST (SVM, C=10) on identical folds
clips, feats, _ = load()
Y, g = clips.label.values, clips.group.values
order = {f: i for i, f in enumerate(pd.concat([c[c.split == s] for s in ("train", "valid", "test")]).file)}
allm = np.concatenate([Z[s] for s in ("train", "valid", "test")])
keepidx = [i for i, f in enumerate(pd.concat([c[c.split == s] for s in ("train", "valid", "test")], ignore_index=True).file)]
# `load()` filters rows; recompute the same filtering to align features
full = pd.concat([c[c.split == s] for s in ("train", "valid", "test")], ignore_index=True)
k1 = ~full.file.duplicated(keep=False).values
sub = full[k1].reset_index(drop=True); ng = sub.assign(group=sub.file.str[:5]).groupby("label").group.nunique()
k2 = sub.label.isin(ng[ng >= 2].index).values
M = allm[k1][k2]; A = feats["AST"]; X0 = feats["MFCC"]
assert len(M) == len(Y) == len(A)
def run(F, Cc, a, b): return accuracy_score(Y[b], svm(Cc).fit(F[a], Y[a]).predict(F[b]))
for n, cls in [("random", StratifiedKFold), ("grouped", StratifiedGroupKFold)]:
    folds = [(a, b) for r in range(5) for a, b in cls(5, shuffle=True, random_state=r).split(M, Y, g)]
    R = {k: np.array(Parallel(-2)(delayed(run)(F, Cc, a, b) for a, b in folds)) for k, F, Cc in
         [("MFCC16k", X0, 10), ("MFCC_BEANS", M, C), ("AST", A, 10)]}
    d = R["AST"] - R["MFCC_BEANS"]
    out["cv_" + n] = {k: [float(v.mean()), float(v.std(ddof=1))] for k, v in R.items()}
    out["cv_" + n]["AST-MFCC_BEANS"] = [float(d.mean()), float(d.std(ddof=1)), int((d > 0).sum()), int(d.size)]
    print(n, json.dumps(out["cv_" + n]), flush=True)
(RES / "mfcc_beans.json").write_text(json.dumps(out, indent=2))
