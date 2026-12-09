"""Preliminary baselines on BEANS Watkins (official train/valid/test splits).

  0. majority class
  1. metadata-only shortcut: decision tree on (log sample rate, log duration)
  2. MFCC summary statistics + logistic regression
  3. AST (AudioSet-finetuned) frozen embeddings + logistic regression (linear probe)
  4. CLAP zero-shot with text prompts ("the sound of a <species>")

Usage:  python src/baselines.py [--max-seconds 10] [--device mps]
Writes results/baselines.json, results/pred_<model>.csv and caches embeddings in results/emb_*.npz.
"""
from __future__ import annotations

import argparse
import json
import time

import librosa
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from data import ROOT, load_split

RES = ROOT / "results"
AST_ID = "MIT/ast-finetuned-audioset-10-10-0.4593"
CLAP_ID = "laion/clap-htsat-unfused"
SEED = 0


def metrics(y, p):
    return {"acc": round(accuracy_score(y, p), 4), "macro_f1": round(f1_score(y, p, average="macro"), 4)}


def native_meta(split):
    df = pd.read_csv(RES / "eda_clips.csv")
    d = df[df.split == split]
    return np.c_[np.log(d.sr), np.log(d.duration_s)], d.label.values


def mfcc_feats(df):
    out = []
    for w, sr in zip(df.wav, df.sr):
        m = librosa.feature.mfcc(y=w, sr=sr, n_mfcc=40, n_fft=512, hop_length=160)
        d = librosa.feature.delta(m) if m.shape[1] >= 9 else np.zeros_like(m)
        out.append(np.r_[m.mean(1), m.std(1), d.mean(1), d.std(1)])
    return np.array(out)


@torch.no_grad()
def ast_embed(df, device, bs=16):
    from transformers import ASTFeatureExtractor, ASTModel
    fe = ASTFeatureExtractor.from_pretrained(AST_ID)
    model = ASTModel.from_pretrained(AST_ID).to(device).eval()
    embs = []
    for i in range(0, len(df), bs):
        batch = list(df.wav.iloc[i : i + bs])
        x = fe(batch, sampling_rate=16000, return_tensors="pt").to(device)
        embs.append(model(**x).pooler_output.float().cpu().numpy())
    return np.concatenate(embs)


@torch.no_grad()
def clap_embed(df, labels, device, bs=16):
    from transformers import ClapModel, ClapProcessor
    proc = ClapProcessor.from_pretrained(CLAP_ID)
    model = ClapModel.from_pretrained(CLAP_ID).to(device).eval()
    prompts = [f"the sound of a {l.replace('_', ' ').replace(',', '')}" for l in labels]
    t = proc(text=prompts, return_tensors="pt", padding=True).to(device)
    temb = model.get_text_features(**t)
    temb = getattr(temb, "pooler_output", temb)
    temb = torch.nn.functional.normalize(temb, dim=-1).cpu().numpy()
    aembs = []
    for i in range(0, len(df), bs):
        batch = list(df.wav.iloc[i : i + bs])
        a = proc(audio=batch, sampling_rate=48000, return_tensors="pt").to(device)
        e = model.get_audio_features(**a)
        e = getattr(e, "pooler_output", e)
        aembs.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
    return np.concatenate(aembs), temb


def probe(Xtr, ytr, Xva, yva, Xte):
    """Logistic-regression probe; C chosen on the validation split."""
    best = None
    for C in [0.01, 0.1, 1, 10]:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, random_state=SEED))
        clf.fit(Xtr, ytr)
        f = f1_score(yva, clf.predict(Xva), average="macro")
        if best is None or f > best[0]:
            best = (f, C, clf)
    return best[2].predict(Xte), best[1]


def cached(name, fn):
    path = RES / f"emb_{name}.npz"
    if path.exists():
        return {k: v for k, v in np.load(path).items()}
    out = fn()
    np.savez(path, **out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-seconds", type=float, default=10.0)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()
    torch.manual_seed(SEED)
    results, preds, timing = {}, {}, {}

    # 0/1. majority + metadata shortcut
    Xtr, ytr = native_meta("train")
    Xte, yte = native_meta("test")
    maj = pd.Series(ytr).value_counts().index[0]
    results["majority"] = metrics(yte, [maj] * len(yte))
    tree = DecisionTreeClassifier(min_samples_leaf=2, random_state=SEED).fit(Xtr, ytr)
    preds["metadata_tree"] = tree.predict(Xte)
    results["metadata_tree (sr+duration only)"] = metrics(yte, preds["metadata_tree"])

    # 2-3. 16 kHz models
    t0 = time.time()
    s16 = {s: load_split(s, target_sr=16000, max_seconds=args.max_seconds) for s in ("train", "valid", "test")}
    timing["load+resample_16k_s"] = round(time.time() - t0, 1)
    y = {s: s16[s].label.values for s in s16}
    labels = sorted(set(y["train"]))

    t0 = time.time()
    F = cached("mfcc", lambda: {s: mfcc_feats(s16[s]) for s in s16})
    preds["mfcc_logreg"], C = probe(F["train"], y["train"], F["valid"], y["valid"], F["test"])
    results["mfcc_logreg"] = {**metrics(y["test"], preds["mfcc_logreg"]), "C": C}
    timing["mfcc_s"] = round(time.time() - t0, 1)

    t0 = time.time()
    E = cached("ast", lambda: {s: ast_embed(s16[s], args.device) for s in s16})
    preds["ast_probe"], C = probe(E["train"], y["train"], E["valid"], y["valid"], E["test"])
    results["ast_linear_probe"] = {**metrics(y["test"], preds["ast_probe"]), "C": C}
    timing["ast_embed+probe_s"] = round(time.time() - t0, 1)
    del s16

    # 4. CLAP at 48 kHz
    t0 = time.time()
    s48 = {s: load_split(s, target_sr=48000, max_seconds=args.max_seconds) for s in ("train", "valid", "test")}
    def _clap():
        out = {}
        for s in s48:
            a, t = clap_embed(s48[s], labels, args.device)
            out[s], out["text"] = a, t
        return out
    Cl = cached("clap", _clap)
    zs = np.array(labels)[(Cl["test"] @ Cl["text"].T).argmax(1)]
    preds["clap_zeroshot"] = zs
    results["clap_zero_shot"] = metrics(y["test"], zs)
    preds["clap_probe"], C = probe(Cl["train"], y["train"], Cl["valid"], y["valid"], Cl["test"])
    results["clap_linear_probe"] = {**metrics(y["test"], preds["clap_probe"]), "C": C}
    timing["clap_s"] = round(time.time() - t0, 1)

    out = {"results_test": results, "timing": timing, "device": args.device,
           "max_seconds": args.max_seconds, "n_test": int(len(yte)), "n_classes": len(labels)}
    (RES / "baselines.json").write_text(json.dumps(out, indent=2))
    pd.DataFrame({"label": y["test"], **{k: v for k, v in preds.items()}}).to_csv(RES / "pred_test.csv", index=False)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
