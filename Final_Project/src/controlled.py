"""Controlled re-run: remove the clip-duration and recording-bandwidth cues.

Conditions (all features: MFCC stats, AST embedding, CLAP embedding)
  C0  original      first <=10 s of each clip (as in baselines.py). AST pads short clips with a
                    constant value and CLAP loops them, so the input reveals clip length.
  C1  fixed-length  exactly one 1.0-s window per clip (the loudest one). Clips shorter than
                    1 s are padded with a phase-randomized surrogate of themselves (same
                    spectrum and RMS, no temporal structure), so every model input has the same
                    length and padding cannot encode duration.
  C2  C1 + band-matched   only clips whose native sample rate is >= 16 kHz (classes with >=10
                    such clips), all band-limited to 0-8 kHz. Every input then has identical
                    bandwidth, so the "empty upper spectrum" of low-rate recordings is gone.

For each condition we report:
  * official BEANS split: test accuracy / macro-F1 (probe C chosen on valid)
  * 5-fold CV on the de-duplicated pool: random folds vs. tape-grouped folds
  * leak diagnostics: R^2 of predicting log(duration) and log(native sr) from the features
    (ridge regression, tape-grouped 5-fold CV). High R^2 = the cue is still encoded.

Writes results/controlled.json and figures/fig4_controlled.png.
"""
from __future__ import annotations

import json

import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import accuracy_score, f1_score, r2_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from baselines import ast_embed, clap_embed, mfcc_feats, probe
from data import ROOT, iter_split

RES, FIG = ROOT / "results", ROOT / "figures"
SPL = ("train", "valid", "test")
SR, WIN = 16000, 1.0
SEED = 0
FEATS = ("MFCC", "AST", "CLAP")


# ---------------------------------------------------------------- windowing
def surrogate_pad(x: np.ndarray, n: int, rng) -> np.ndarray:
    """Pad x to length n with a phase-randomized surrogate that has x's spectrum and RMS."""
    if len(x) >= n:
        return x[:n]
    mag = np.abs(np.fft.rfft(x, n=n))
    phase = rng.uniform(0, 2 * np.pi, len(mag))
    s = np.fft.irfft(mag * np.exp(1j * phase), n=n)
    s *= (np.sqrt(np.mean(x**2)) + 1e-12) / (np.sqrt(np.mean(s**2)) + 1e-12)
    out = s.astype(np.float32)
    out[: len(x)] = x
    return out


def loudest_start(x: np.ndarray, n: int, hop: int) -> int:
    if len(x) <= n:
        return 0
    c = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    e = (c[n:] - c[:-n])[::hop]  # energy of every window starting at multiples of hop
    return int(np.argmax(e)) * hop


def build_windows():
    """Return meta DataFrame + 1-s windows at 16 kHz and 48 kHz (native-band and band-limited)."""
    rng = np.random.default_rng(SEED)
    n16, n48 = int(WIN * SR), int(WIN * 48000)
    meta, w16, w48_native, w48_band = [], [], [], []
    for split in SPL:
        for fname, label, wav, sr in iter_split(split):
            x16 = librosa.resample(wav, orig_sr=sr, target_sr=SR) if sr != SR else wav
            st = loudest_start(x16, n16, hop=SR // 10)
            seg16 = surrogate_pad(x16[st : st + n16], n16, rng)
            # same time span from the native signal, resampled to 48 kHz (keeps native band)
            st_n, len_n = int(st / SR * sr), int(WIN * sr)
            nat = wav[st_n : st_n + len_n]
            nat48 = librosa.resample(nat, orig_sr=sr, target_sr=48000) if sr != 48000 else nat
            w48_native.append(surrogate_pad(nat48.astype(np.float32), n48, rng))
            w48_band.append(librosa.resample(seg16, orig_sr=SR, target_sr=48000)[:n48].astype(np.float32))
            w16.append(seg16.astype(np.float32))
            meta.append(dict(split=split, file=fname, label=label, sr=sr, duration_s=len(wav) / sr))
    return pd.DataFrame(meta), w16, w48_native, w48_band


def embed_all(w16, w48, labels, device, tag):
    path = RES / f"emb_{tag}.npz"
    if path.exists():
        return dict(np.load(path))
    df16 = pd.DataFrame({"wav": w16, "sr": SR})
    out = {"MFCC": mfcc_feats(df16), "AST": ast_embed(df16, device)}
    out["CLAP"], _ = clap_embed(pd.DataFrame({"wav": w48}), labels, device)
    np.savez(path, **out)
    return out


def c0_features():
    out = {}
    for name, key in [("MFCC", "mfcc"), ("AST", "ast"), ("CLAP", "clap")]:
        z = np.load(RES / f"emb_{key}.npz")
        out[name] = np.concatenate([z[s] for s in SPL])
    return out


# ---------------------------------------------------------------- evaluation
def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000, random_state=SEED))


def evaluate(meta: pd.DataFrame, X: np.ndarray) -> dict:
    y = meta.label.values
    tr, va, te = [(meta.split == s).values for s in SPL]
    p, C = probe(X[tr], y[tr], X[va], y[va], X[te])
    res = {"official_test_acc": accuracy_score(y[te], p), "official_test_f1": f1_score(y[te], p, average="macro")}

    # pooled CV on de-duplicated clips, classes with >=2 tapes
    keep = ~meta.file.duplicated(keep=False).values
    m, Xk = meta[keep].reset_index(drop=True), X[keep]
    m["group"] = m.file.str[:5]
    ng = m.groupby("label").group.nunique()
    ok = m.label.isin(ng[ng >= 2].index).values
    m, Xk = m[ok].reset_index(drop=True), Xk[ok]
    yk, g = m.label.values, m.group.values
    for name, splitter in [("random", StratifiedKFold(5, shuffle=True, random_state=SEED)),
                           ("grouped", StratifiedGroupKFold(5, shuffle=True, random_state=SEED))]:
        accs = [accuracy_score(yk[b], lr().fit(Xk[a], yk[a]).predict(Xk[b])) for a, b in splitter.split(Xk, yk, g)]
        res[f"{name}_cv_acc"], res[f"{name}_cv_sd"] = float(np.mean(accs)), float(np.std(accs))

    # leak diagnostics: can the features predict clip duration / native sample rate?
    for target, t in [("duration", np.log(m.duration_s.values)), ("sample_rate", np.log(m.sr.values))]:
        pred = np.zeros_like(t)
        for a, b in GroupKFold(5).split(Xk, t, g):
            reg = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 12))).fit(Xk[a], t[a])
            pred[b] = reg.predict(Xk[b])
        res[f"leak_r2_{target}"] = float(r2_score(t, pred)) if t.std() > 0 else float("nan")
    res["n_clips_cv"], res["n_classes_cv"] = int(len(m)), int(m.label.nunique())
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(SEED)
    meta, w16, w48n, w48b = build_windows()
    labels = sorted(meta[meta.split == "train"].label.unique())

    # band-matched subset: native sr >= 16 kHz, classes with >= 10 such clips
    hi = meta.sr >= 16000
    cnt = meta[hi].label.value_counts()
    sub = (hi & meta.label.isin(cnt[cnt >= 10].index)).values

    F0 = c0_features()
    F1 = embed_all(w16, w48n, labels, device, "c1_fixed1s")
    idx = np.where(sub)[0]
    F2 = embed_all([w16[i] for i in idx], [w48b[i] for i in idx], labels, device, "c2_fixed1s_band8k")

    meta_sub = meta[sub].reset_index(drop=True)
    meta_x = lambda mm: np.c_[np.log(mm.sr), np.log(mm.duration_s)]
    from sklearn.tree import DecisionTreeClassifier
    def meta_acc(mm):
        tr, te = (mm.split == "train").values, (mm.split == "test").values
        t = DecisionTreeClassifier(min_samples_leaf=2, random_state=SEED).fit(meta_x(mm)[tr], mm.label[tr])
        return round(accuracy_score(mm.label[te], t.predict(meta_x(mm)[te])), 4)

    out = {"settings": {"window_s": WIN, "sr": SR, "subset_rule": "native sr >= 16 kHz, classes with >= 10 clips",
                        "n_all": int(len(meta)), "n_subset": int(sub.sum()),
                        "n_classes_all": int(meta.label.nunique()), "n_classes_subset": int(meta_sub.label.nunique())},
           "metadata_tree_test_acc": {"all": meta_acc(meta), "subset": meta_acc(meta_sub)},
           "results": {}}
    runs = [("C0 original", "all", meta, F0), ("C1 fixed 1 s", "all", meta, F1),
            ("C0 original", "subset", meta_sub, {k: v[sub] for k, v in F0.items()}),
            ("C1 fixed 1 s", "subset", meta_sub, {k: v[sub] for k, v in F1.items()}),
            ("C2 fixed 1 s + band 0-8 kHz", "subset", meta_sub, F2)]
    for cond, pool, mm, F in runs:
        for feat in FEATS:
            r = evaluate(mm, F[feat])
            out["results"][f"{pool} | {cond} | {feat}"] = r
            print(f"{pool:6s} | {cond:28s} | {feat:4s} | test {r['official_test_acc']:.3f} | "
                  f"rand {r['random_cv_acc']:.3f} | grp {r['grouped_cv_acc']:.3f} | "
                  f"R2 dur {r['leak_r2_duration']:.2f} sr {r['leak_r2_sample_rate']:.2f}", flush=True)
    (RES / "controlled.json").write_text(json.dumps(out, indent=2))
    plot(out)


def plot(out):
    R = out["results"]
    panels = [("all", ["C0 original", "C1 fixed 1 s"], f"(a) all clips, {out['settings']['n_classes_all']} species"),
              ("subset", ["C0 original", "C1 fixed 1 s", "C2 fixed 1 s + band 0-8 kHz"],
               f"(b) native sr ≥ 16 kHz, {out['settings']['n_classes_subset']} species")]
    colors = {"C0 original": "#9bb7d4", "C1 fixed 1 s": "#3b6ea8", "C2 fixed 1 s + band 0-8 kHz": "#d9822b"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw={"width_ratios": [1, 1.3, 1]})
    for ax, (pool, conds, title) in zip(axes[:2], panels):
        x = np.arange(len(FEATS)); w = 0.8 / len(conds)
        for j, c in enumerate(conds):
            for k, metric in enumerate(["random_cv_acc", "grouped_cv_acc"]):
                vals = [R[f"{pool} | {c} | {f}"][metric] for f in FEATS]
                ax.bar(x + (j - (len(conds) - 1) / 2) * w, vals, w * 0.95, color=colors[c],
                       alpha=1.0 if metric == "grouped_cv_acc" else 0.35,
                       label=(c + (" (grouped)" if metric == "grouped_cv_acc" else " (random)")) if pool == "subset" else None)
        ax.set_xticks(x, FEATS); ax.set_ylim(0, 1); ax.set_ylabel("5-fold CV accuracy"); ax.set_title(title, fontsize=10)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.36, 0))
    # leak diagnostics on the all-clips pool
    ax = axes[2]; x = np.arange(len(FEATS)); w = 0.2
    for j, (c, tgt, col) in enumerate([("C0 original", "duration", "#9bb7d4"), ("C1 fixed 1 s", "duration", "#3b6ea8"),
                                        ("C0 original", "sample_rate", "#e8b98a"), ("C1 fixed 1 s", "sample_rate", "#d9822b")]):
        ax.bar(x + (j - 1.5) * w, [R[f"all | {c} | {f}"][f"leak_r2_{tgt}"] for f in FEATS], w * 0.95, color=col,
               label=f"{c}: {tgt.replace('_', ' ')}")
    ax.axhline(0, c="k", lw=0.6); ax.set_xticks(x, FEATS); ax.set_ylabel("R² (tape-grouped CV)")
    ax.set_title("(c) Can the features predict duration / sample rate?", fontsize=10); ax.legend(fontsize=7)
    fig.tight_layout(rect=[0, 0.12, 1, 1]); fig.savefig(FIG / "fig4_controlled.png", dpi=200)


if __name__ == "__main__":
    import sys
    if "--plot-only" in sys.argv:
        plot(json.loads((RES / "controlled.json").read_text()))
    else:
        main()
