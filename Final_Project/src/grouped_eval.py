"""Leakage-aware evaluation: random vs. recording-grouped cross-validation.

The official BEANS split is random at the clip level, so clips cut from the same
source tape land in both train and test. Here we pool train+valid+test, drop
exact duplicate files (some appear twice with *different* labels), and compare

  * StratifiedKFold        (random clips, like the official split)
  * StratifiedGroupKFold   (groups = Watkins tape prefix, first 5 chars of file id)

for the metadata shortcut, MFCC, AST and CLAP linear probes, all using cached
features from baselines.py. Writes results/grouped_eval.json and figures/fig3_grouped.png.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from data import ROOT

RES, FIG = ROOT / "results", ROOT / "figures"
SPL = ("train", "valid", "test")
SEED = 0


def load():
    clips = pd.read_csv(RES / "eda_clips.csv")
    clips = pd.concat([clips[clips.split == s] for s in SPL], ignore_index=True)
    feats = {"metadata (sr+dur)": np.c_[np.log(clips.sr), np.log(clips.duration_s)]}
    for name, key in [("MFCC", "mfcc"), ("AST", "ast"), ("CLAP", "clap")]:
        z = np.load(RES / f"emb_{key}.npz")
        feats[name] = np.concatenate([z[s] for s in SPL])
    # remove every copy of a file that appears more than once (conflicting labels)
    keep = ~clips.file.duplicated(keep=False).values
    clips = clips[keep].reset_index(drop=True)
    feats = {k: v[keep] for k, v in feats.items()}
    clips["group"] = clips.file.str[:5]
    # need >=2 groups per class for grouped CV to be meaningful
    ng = clips.groupby("label").group.nunique()
    ok = clips.label.isin(ng[ng >= 2].index).values
    return clips[ok].reset_index(drop=True), {k: v[ok] for k, v in feats.items()}, ng


def model_for(name):
    if name.startswith("metadata"):
        return DecisionTreeClassifier(min_samples_leaf=2, random_state=SEED)
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000, random_state=SEED))


def cv(X, y, groups, splitter):
    accs, f1s = [], []
    for tr, te in splitter.split(X, y, groups):
        p = model_for(cv.name).fit(X[tr], y[tr]).predict(X[te])
        accs.append(accuracy_score(y[te], p)); f1s.append(f1_score(y[te], p, average="macro"))
    return float(np.mean(accs)), float(np.std(accs)), float(np.mean(f1s))


def main():
    clips, feats, ng = load()
    y, g = clips.label.values, clips.group.values
    out = {"n_clips": len(clips), "n_classes": int(clips.label.nunique()), "n_groups": int(clips.group.nunique()),
           "classes_dropped_single_group": sorted(ng[ng < 2].index.tolist()), "results": {}}
    for name, X in feats.items():
        cv.name = name
        r = cv(X, y, g, StratifiedKFold(5, shuffle=True, random_state=SEED))
        gr = cv(X, y, g, StratifiedGroupKFold(5, shuffle=True, random_state=SEED))
        out["results"][name] = {"random_acc": r[0], "random_acc_sd": r[1], "random_f1": r[2],
                                "grouped_acc": gr[0], "grouped_acc_sd": gr[1], "grouped_f1": gr[2]}
        print(f"{name:18s} random acc {r[0]:.3f}±{r[1]:.3f}   grouped acc {gr[0]:.3f}±{gr[1]:.3f}")
    (RES / "grouped_eval.json").write_text(json.dumps(out, indent=2))

    names = list(out["results"])
    x = np.arange(len(names)); w = 0.38
    R = out["results"]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.bar(x - w / 2, [R[n]["random_acc"] for n in names], w, yerr=[R[n]["random_acc_sd"] for n in names],
           label="random clip split (like official)", color="#3b6ea8", capsize=3)
    ax.bar(x + w / 2, [R[n]["grouped_acc"] for n in names], w, yerr=[R[n]["grouped_acc_sd"] for n in names],
           label="recording-grouped split", color="#d9822b", capsize=3)
    for i, n in enumerate(names):
        ax.text(i - w / 2, R[n]["random_acc"] + R[n]["random_acc_sd"] + 0.02, f"{R[n]['random_acc']:.2f}", ha="center", fontsize=8)
        ax.text(i + w / 2, R[n]["grouped_acc"] + R[n]["grouped_acc_sd"] + 0.02, f"{R[n]['grouped_acc']:.2f}", ha="center", fontsize=8)
    ax.axhline(1 / out["n_classes"], ls=":", c="gray", lw=1); ax.text(len(names) - 0.5, 1 / out["n_classes"] + 0.01, "chance", fontsize=8, c="gray", ha="right")
    ax.set_xticks(x, names); ax.set_ylabel("5-fold CV accuracy"); ax.set_ylim(0, 1.05)
    ax.set_title("Accuracy drops when clips from the same tape cannot leak across folds", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(FIG / "fig3_grouped.png", dpi=200)


if __name__ == "__main__":
    main()
