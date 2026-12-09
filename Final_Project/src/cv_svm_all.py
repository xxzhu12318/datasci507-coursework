"""Random vs tape-grouped 5-fold CV (5 repeats, identical folds) for metadata tree, BEANS-recipe MFCC,
AST and CLAP, all with the same RBF-SVM (C=10) except the tree. Writes results/cv_svm_all.json and
figures/fig_cv_svm.png. Needs results/emb_mfcc_beans.npz from mfcc_beans.py."""
import json, time
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from data import ROOT
from grouped_eval import load

RES, FIG = ROOT / "results", ROOT / "figures"
SPL = ("train", "valid", "test")
c = pd.read_csv(RES / "eda_clips.csv")
full = pd.concat([c[c.split == s] for s in SPL], ignore_index=True)
Z = np.load(RES / "emb_mfcc_beans.npz"); allm = np.concatenate([Z[s] for s in SPL])
k1 = ~full.file.duplicated(keep=False).values
sub = full[k1].reset_index(drop=True); ng = sub.assign(g=sub.file.str[:5]).groupby("label").g.nunique()
k2 = sub.label.isin(ng[ng >= 2].index).values
clips, feats, _ = load(); Y, g = clips.label.values, clips.group.values
F = {"Metadata\n(tree)": feats["metadata (sr+dur)"], "MFCC 44.1 kHz\n(BEANS recipe)": allm[k1][k2], "AST": feats["AST"], "CLAP": feats["CLAP"]}
assert all(len(v) == len(Y) for v in F.values())
def model(n): return DecisionTreeClassifier(min_samples_leaf=2, random_state=0) if n.startswith("Meta") else make_pipeline(StandardScaler(), SVC(C=10))
def run(n, a, b): return float((model(n).fit(F[n][a], Y[a]).predict(F[n][b]) == Y[b]).mean())
out = {}
for sp, cls in [("random", StratifiedKFold), ("grouped", StratifiedGroupKFold)]:
    folds = [(a, b) for r in range(5) for a, b in cls(5, shuffle=True, random_state=r).split(Y, Y, g)]
    R = {n: np.array(Parallel(-2)(delayed(run)(n, a, b) for a, b in folds)) for n in F}
    out[sp] = {n.replace("\n", " "): [float(v.mean()), float(v.std(ddof=1))] for n, v in R.items()}
    for a_, b_ in [("AST", "MFCC 44.1 kHz\n(BEANS recipe)")]:
        d = R[a_] - R[b_]; out[sp]["AST minus MFCC44"] = [float(d.mean()), float(d.std(ddof=1)), int((d > 0).sum()), int(d.size)]
    print(sp, json.dumps(out[sp]), flush=True)
(RES / "cv_svm_all.json").write_text(json.dumps(out, indent=2))
names = list(F); x = np.arange(len(names)); w = .38
fig, ax = plt.subplots(figsize=(6.4, 3.3))
for k, (sp, col, lab) in enumerate([("random", "#3b6ea8", "random folds"), ("grouped", "#d9822b", "tape-grouped folds")]):
    m = [out[sp][n.replace("\n", " ")][0] for n in names]; s = [out[sp][n.replace("\n", " ")][1] for n in names]
    ax.bar(x + (k - .5) * w, m, w, yerr=s, color=col, capsize=3, label=lab)
    for xi, mi, si in zip(x + (k - .5) * w, m, s): ax.text(xi, mi + si + .015, f"{mi:.2f}", ha="center", fontsize=8)
ax.set_xticks(x, names, fontsize=8); ax.set_ylim(0, 1.05); ax.set_ylabel("5-fold CV accuracy"); ax.legend(fontsize=8, loc="upper left")
ax.spines[["top", "right"]].set_visible(False); fig.tight_layout(); fig.savefig(FIG / "fig_cv_svm.png", dpi=200)
