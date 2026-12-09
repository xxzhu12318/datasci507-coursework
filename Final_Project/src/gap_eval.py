"""AST-vs-MFCC accuracy gap: repeated, paired, tape-grouped CV (same folds for both features).

Usage: python gap_eval.py [lr|svm]. Writes results/gap_eval.json (lr) or gap_eval_svm.json. Needs the cached embeddings from baselines.py and controlled.py.
"""
import json
import sys
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data import ROOT

RES = ROOT / "results"
SPL = ("train", "valid", "test")
REPEATS = 5
CLF = sys.argv[1] if len(sys.argv) > 1 else "lr"


def acc(X, y, a, b, clf):
    m = make_pipeline(StandardScaler(), SVC(C=10, kernel="rbf") if clf == "svm" else LogisticRegression(C=0.1, max_iter=3000))
    return float((m.fit(X[a], y[a]).predict(X[b]) == y[b]).mean())


def main():
    c = pd.read_csv(RES / "eda_clips.csv")
    c = pd.concat([c[c.split == s] for s in SPL], ignore_index=True)
    z = lambda k: np.load(RES / f"emb_{k}.npz")
    c0 = {n: np.concatenate([z(k)[s] for s in SPL]) for n, k in [("MFCC", "mfcc"), ("AST", "ast"), ("CLAP", "clap")]}
    f = z("c1_fixed1s")
    c1 = {n: f[n] for n in ("MFCC", "AST", "CLAP")}
    n16 = c[c.sr >= 16000].label.value_counts()
    sub = ((c.sr >= 16000) & c.label.isin(n16[n16 >= 10].index)).values
    assert sub.sum() == 1334
    out = {}
    for pool, mask in [("all", np.ones(len(c), bool)), ("subset", sub)]:
        m = c[mask].reset_index(drop=True)
        keep = ~m.file.duplicated(keep=False).values
        tape = m.file.str[:5]
        ng = tape[keep].groupby(m.label[keep]).nunique()
        keep &= m.label.isin(ng[ng >= 2].index).values
        y, g = m.label.values[keep], tape.values[keep]
        for cond, feats in [("C0", c0), ("C1", c1)]:
            F = {n: X[mask][keep] for n, X in feats.items()}
            for split, cls in [("random", StratifiedKFold), ("grouped", StratifiedGroupKFold)]:
                folds = [[(a, b) for a, b in cls(5, shuffle=True, random_state=r).split(y, y, g)] for r in range(REPEATS)]
                jobs = [(n, r, a, b) for n in F for r in range(REPEATS) for a, b in folds[r]]
                v = Parallel(-2)(delayed(acc)(F[n], y, a, b, CLF) for n, r, a, b in jobs)
                R = {n: np.array([x for x, j in zip(v, jobs) if j[0] == n]).reshape(REPEATS, 5) for n in F}
                d = R["AST"] - R["MFCC"]
                k = f"{pool}|{cond}|{split}"
                out[k] = {"n": int(len(y)), **{n: float(R[n].mean()) for n in F},
                          "gap": float(d.mean()), "gap_sd_folds": float(d.std(ddof=1)),
                          "gap_by_repeat": d.mean(1).round(4).tolist(), "folds_AST_wins": int((d > 0).sum()), "folds": int(d.size)}
                print(k, out[k], flush=True)
    (RES / ("gap_eval.json" if CLF == "lr" else "gap_eval_svm.json")).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
