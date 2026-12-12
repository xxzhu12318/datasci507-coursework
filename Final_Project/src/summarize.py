"""Collect every model's out-of-fold predictions on the shared tape-grouped folds and make the
final table and figures.

Inputs : results/oof_frozen.csv (frozen_eval.py), results/nn/<model>_fold<k>{.json,_pred.csv} (train_nn.py)
Outputs: results/final_table.csv / .json   accuracy and macro-F1, mean ± s.d. over the 5 folds,
                                           plus paired fold differences against MFCC + SVM
         results/per_species_recall.csv
         figures/fig5_tape_folds.png       accuracy and macro-F1 per model
         figures/fig6_curves.png           CNN and AST train/val loss per fold
         figures/fig7_confusion.png        confusion matrices, MFCC + SVM vs best learned model
"""
import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

from folds import K, RES, load_clean

FIG = RES.parent / "figures"
NAMES = {"metadata_tree": "Metadata tree", "mfcc44_svm": "MFCC + SVM", "cnn": "CNN (scratch)",
         "clap_frozen_svm": "CLAP frozen + SVM", "ast_frozen_svm": "AST frozen + SVM", "ast_top": "AST fine-tuned (last 2 layers)",
         "ast": "AST fine-tuned (all layers)"}

df = load_clean()
P = pd.read_csv(RES / "oof_frozen.csv")
for m in ("cnn", "ast_top", "ast"):
    parts = [RES / "nn" / f"{m}_fold{k}_pred.csv" for k in range(K)]
    if all(p.exists() for p in parts):
        q = pd.concat([pd.read_csv(p) for p in parts])
        P = P.merge(q[["file", "pred"]].rename(columns={"pred": m}), on="file", how="left")
models = [m for m in NAMES if m in P]

rows, per_fold = [], {}
for m in models:
    a = [accuracy_score(P.label[P.fold == k], P[m][P.fold == k]) for k in range(K)]
    f = [f1_score(P.label[P.fold == k], P[m][P.fold == k], average="macro") for k in range(K)]
    per_fold[m] = (np.array(a), np.array(f))
    rows.append({"model": NAMES[m], "acc_mean": np.mean(a), "acc_sd": np.std(a, ddof=1),
                 "f1_mean": np.mean(f), "f1_sd": np.std(f, ddof=1), "acc_pooled": accuracy_score(P.label, P[m])})
T = pd.DataFrame(rows)
base = per_fold["mfcc44_svm"][0]
T["acc_minus_mfcc"] = [float(np.mean(per_fold[m][0] - base)) for m in models]
T["folds_better_than_mfcc"] = [int((per_fold[m][0] > base).sum()) for m in models]
T.to_csv(RES / "final_table.csv", index=False)
(RES / "final_table.json").write_text(json.dumps({"table": rows, "per_fold_acc": {m: v[0].tolist() for m, v in per_fold.items()},
                                                  "per_fold_f1": {m: v[1].tolist() for m, v in per_fold.items()}}, indent=1))
print(T.round(3).to_string(index=False))

labels = sorted(df.label.unique())
R = pd.DataFrame({NAMES[m]: recall_score(P.label, P[m], labels=labels, average=None, zero_division=0) for m in models}, index=labels)
R.insert(0, "n_clips", df.label.value_counts().reindex(labels).values)
R.insert(1, "n_tapes", df.groupby("label").tape.nunique().reindex(labels).values)
R.to_csv(RES / "per_species_recall.csv")

# error analysis by tape: accuracy vs. number of training tapes of the true species, per-tape accuracy,
# and whether errors go to species recorded at a similar sampling rate (x/÷1.5 of the clip's own rate)
ntr = {k: df[df.fold != k].groupby("label").tape.nunique() for k in range(K)}
P["n_train_tapes"] = [ntr[f].get(l, 0) for f, l in zip(P.fold, P.label)]
BINS, BLAB = [0, 1, 2, 4, 100], ["1", "2", "3-4", "5+"]
P["tape_bin"] = pd.cut(P.n_train_tapes, BINS, labels=BLAB)
srmed, fsr = df.groupby("label").sr.median(), df.set_index("file").sr
sim = lambda labs, files: float((np.abs(np.log(srmed[labs].values / fsr.loc[files].values)) < np.log(1.5)).mean())
prior = df.label.value_counts(normalize=True)
chance_sim = float(np.mean([sum(prior[l2] * (abs(np.log(srmed[l2] / s)) < np.log(1.5)) for l2 in prior.index if l2 != l)
                            / (1 - prior[l]) for l, s in zip(df.label, df.sr)]))
E = {"clips_per_bin": P.tape_bin.value_counts().reindex(BLAB).astype(int).to_dict(),
     "chance_frac_similar_sr_among_wrong_species": chance_sim, "models": {}}
for m in models:
    ok = P[m] == P.label
    pt = ok.groupby(P.tape).mean()
    w = P[~ok]
    E["models"][NAMES[m]] = {"acc_by_train_tapes": ok.groupby(P.tape_bin, observed=False).mean().round(3).to_dict(),
                             "tapes_acc0": float((pt == 0).mean()), "tapes_acc_ge_0.8": float((pt >= .8).mean()),
                             "errors_to_similar_sr_species": sim(w[m], w.file)}
(RES / "error_analysis.json").write_text(json.dumps(E, indent=1))
print(json.dumps(E, indent=1))

fig, ax = plt.subplots(figsize=(3.5, 2.6))
for m in models:
    v = E["models"][NAMES[m]]["acc_by_train_tapes"]
    ax.plot(BLAB, [v[b] for b in BLAB], marker="o", ms=3, lw=1.2, label=NAMES[m])
ax.set_xlabel("training tapes of the true species"); ax.set_ylabel("accuracy on unseen tapes")
ax.set_ylim(0, 1); ax.legend(fontsize=6, frameon=False); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "fig8_tapes.png", dpi=200)

# fig 5: accuracy and macro-F1 per model (mean ± s.d. over folds, dots = folds)
fig, ax = plt.subplots(figsize=(5, 3))
x, w = np.arange(len(models)), 0.38
for j, (key, col, lab) in enumerate([(0, "#3b6ea8", "accuracy"), (1, "#d9822b", "macro-F1")]):
    mu = [per_fold[m][key].mean() for m in models]; sd = [per_fold[m][key].std(ddof=1) for m in models]
    ax.bar(x + (j - .5) * w, mu, w, yerr=sd, capsize=3, color=col, label=lab)
    for xi, m in zip(x + (j - .5) * w, models):
        ax.plot([xi] * K, per_fold[m][key], "k.", ms=3, alpha=.6)
ax.set_xticks(x, [NAMES[m].replace(" + ", "\n+ ").replace(" (", "\n(").replace(" fine", "\nfine").replace(" frozen", "\nfrozen").replace(" layers)", ")") for m in models], fontsize=7)
ax.set_ylim(0, 0.8); ax.set_ylabel("tape-grouped 5-fold score"); ax.legend(fontsize=8, frameon=False, ncol=2, loc="upper left")
ax.spines[["top", "right"]].set_visible(False); fig.tight_layout(); fig.savefig(FIG / "fig5_tape_folds.png", dpi=200)

# fig 6: learning curves
nn_models = [m for m in ("cnn", "ast") if m in P]
if nn_models:
    fig, axs = plt.subplots(1, len(nn_models), figsize=(2.6 * len(nn_models), 2.4), squeeze=False)
    for ax, m in zip(axs[0], nn_models):
        for k in range(K):
            h = json.loads((RES / "nn" / f"{m}_fold{k}.json").read_text())
            e = [r["epoch"] for r in h["history"]]
            ax.plot(e, [r["train_loss"] for r in h["history"]], color="#3b6ea8", lw=1, alpha=.7, label="train" if k == 0 else None)
            ax.plot(e, [r["val_loss"] for r in h["history"]], color="#d9822b", lw=1, alpha=.7, label="validation" if k == 0 else None)
            ax.plot(h["best_epoch"], h["history"][h["best_epoch"] - 1]["val_loss"], "k.", ms=5)
        ax.set_title(NAMES[m], fontsize=9); ax.set_xlabel("epoch"); ax.set_ylabel("cross-entropy")
        ax.legend(fontsize=7, frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "fig6_curves.png", dpi=200)

# fig 7: confusion matrices (row-normalised), MFCC vs best model by mean accuracy
best = max([m for m in models if m != "mfcc44_svm"], key=lambda m: per_fold[m][0].mean())
fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.3), sharey=True)
names = [l.replace("_", " ") for l in labels]
for ax, m in zip(axs, ("mfcc44_svm", best)):
    C = confusion_matrix(P.label, P[m], labels=labels, normalize="true")
    ax.imshow(C, cmap="Blues", vmin=0, vmax=1)
    ax.set_title(f"{NAMES[m]} (acc {accuracy_score(P.label, P[m]):.2f})", fontsize=8)
    # x axis: species numbers; y axis: number and name (keeps the panels compact)
    ax.set_xticks(range(len(labels)), [str(i + 1) for i in range(len(labels))], fontsize=4.5, rotation=90)
    ax.set_yticks(range(len(labels)), [f"{n} ({i + 1})" for i, n in enumerate(names)], fontsize=5)
    ax.tick_params(length=1.5, pad=1)
    ax.set_xlabel("predicted species (number)", fontsize=7)
axs[0].set_ylabel("true species", fontsize=7)
fig.tight_layout(w_pad=0.5); fig.savefig(FIG / "fig7_confusion.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
print("best learned model:", NAMES[best])
