"""MFCC + SVM (RBF kernel), the classifier from the week-6 class. Writes results/svm_baseline.json."""
import json
import time
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import pandas as pd
from data import ROOT
from grouped_eval import load

RES = ROOT / "results"
svm = lambda C: make_pipeline(StandardScaler(), SVC(C=C, kernel="rbf"))

c = pd.read_csv(RES / "eda_clips.csv")
z = np.load(RES / "emb_mfcc.npz")
y = {s: c[c.split == s].label.values for s in ("train", "valid", "test")}
t = time.time()
va = {C: accuracy_score(y["valid"], svm(C).fit(z["train"], y["train"]).predict(z["valid"])) for C in (0.1, 1, 10, 100)}
C = max(va, key=va.get)
p = svm(C).fit(z["train"], y["train"]).predict(z["test"])
out = {"C": C, "valid": va, "test_acc": accuracy_score(y["test"], p), "test_f1": f1_score(y["test"], p, average="macro"), "seconds": time.time() - t}
clips, feats, _ = load()
Y, g, X = clips.label.values, clips.group.values, feats["MFCC"]
for n, cls in [("random", StratifiedKFold), ("grouped", StratifiedGroupKFold)]:
    a = [accuracy_score(Y[b], svm(C).fit(X[tr], Y[tr]).predict(X[b]))
         for r in range(5) for tr, b in cls(5, shuffle=True, random_state=r).split(X, Y, g)]
    out[n] = [float(np.mean(a)), float(np.std(a, ddof=1))]
print(json.dumps(out, indent=1))
(RES / "svm_baseline.json").write_text(json.dumps(out, indent=2))

# fair comparison: same SVM on AST features, and paired differences on identical folds
A = np.load(RES / "emb_ast.npz")
va = {C2: accuracy_score(y["valid"], svm(C2).fit(A["train"], y["train"]).predict(A["valid"])) for C2 in (0.1, 1, 10, 100)}
Ca = max(va, key=va.get)
pa = svm(Ca).fit(A["train"], y["train"]).predict(A["test"])
out["AST_SVM"] = {"C": Ca, "test_acc": accuracy_score(y["test"], pa), "test_f1": f1_score(y["test"], pa, average="macro")}
from sklearn.linear_model import LogisticRegression
lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
for n, cls in [("random", StratifiedKFold), ("grouped", StratifiedGroupKFold)]:
    R = {k: [] for k in ("MFCC_LR", "MFCC_SVM", "AST_LR", "AST_SVM")}
    for r in range(5):
        for tr, b in cls(5, shuffle=True, random_state=r).split(X, Y, g):
            for k, m, F in [("MFCC_LR", lr(), X), ("MFCC_SVM", svm(C), X), ("AST_LR", lr(), feats["AST"]), ("AST_SVM", svm(Ca), feats["AST"])]:
                R[k].append(accuracy_score(Y[b], m.fit(F[tr], Y[tr]).predict(F[b])))
    R = {k: np.array(v) for k, v in R.items()}
    out["cv_" + n] = {k: [float(v.mean()), float(v.std(ddof=1))] for k, v in R.items()}
    for a_, b_ in [("AST_LR", "MFCC_LR"), ("AST_SVM", "MFCC_SVM"), ("AST_LR", "MFCC_SVM")]:
        d = R[a_] - R[b_]
        out["cv_" + n][f"{a_}-{b_}"] = [float(d.mean()), float(d.std(ddof=1)), int((d > 0).sum())]
print(json.dumps({k: out[k] for k in ("AST_SVM", "cv_random", "cv_grouped")}, indent=1))
(RES / "svm_baseline.json").write_text(json.dumps(out, indent=2))
