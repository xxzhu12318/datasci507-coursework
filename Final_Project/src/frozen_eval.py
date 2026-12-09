"""Hand-crafted and frozen-embedding baselines on the shared tape-grouped folds (folds.py).

Models (all RBF-SVM except the metadata tree):
  metadata tree (log sample rate, log duration)  -- no audio at all
  MFCC 44.1 kHz, BEANS recipe (80-d)             -- emb_mfcc_beans.npz
  frozen AST pooled embedding (768-d)            -- emb_ast.npz
  frozen CLAP audio embedding (512-d)            -- emb_clap.npz
For each outer fold, the SVM C (or the tree's min_samples_leaf) is chosen by macro-F1 on the inner
validation tapes; the model is trained on the training tapes only, exactly like the CNN and the
fine-tuned AST, so every model sees the same data. Writes results/oof_frozen.csv (out-of-fold
predictions) and prints per-fold accuracy.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from folds import RES, SPL, K, load_clean, split_idx

df = load_clean()
y = df.label.values


def emb(name):
    z = np.load(RES / f"emb_{name}.npz")
    return np.concatenate([z[s] for s in SPL])[df.row.values]


FEATS = {
    "metadata_tree": (np.c_[np.log(df.sr), np.log(df.duration_s)],
                      [lambda v: DecisionTreeClassifier(min_samples_leaf=v, random_state=0)], [1, 2, 5, 10]),
    "mfcc44_svm": (emb("mfcc_beans"), None, None),
    "ast_frozen_svm": (emb("ast"), None, None),
    "clap_frozen_svm": (emb("clap"), None, None),
}
SVM_GRID = [0.1, 1, 10, 100]


def make(name, v):
    if name == "metadata_tree":
        return DecisionTreeClassifier(min_samples_leaf=v, random_state=0)
    return make_pipeline(StandardScaler(), SVC(C=v, kernel="rbf"))


out = df[["file", "label", "tape", "fold"]].copy()
for name, (X, _, grid) in FEATS.items():
    grid = grid or SVM_GRID
    pred = np.empty(len(df), dtype=object)
    accs, picks = [], []
    for k in range(K):
        tr, va, te = split_idx(df, k)
        best = max(grid, key=lambda v: f1_score(y[va], make(name, v).fit(X[tr], y[tr]).predict(X[va]), average="macro"))
        pred[te] = make(name, best).fit(X[tr], y[tr]).predict(X[te])
        accs.append(accuracy_score(y[te], pred[te])); picks.append(best)
    out[name] = pred
    print(f"{name:16s} acc {np.mean(accs):.3f} ± {np.std(accs, ddof=1):.3f}  per fold {np.round(accs, 3)}  chosen {picks}")
out.to_csv(RES / "oof_frozen.csv", index=False)
