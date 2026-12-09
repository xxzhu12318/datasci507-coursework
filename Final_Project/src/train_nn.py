"""Train a neural model on the shared tape-grouped folds (folds.py), one outer fold at a time.

  --model cnn : small CNN trained from scratch on the cached 128-bin log-mel input
  --model ast     : fine-tune MIT/ast-finetuned-audioset-10-10-0.4593 (all layers, new 29-way head)
  --model ast_top : same, but only the last 2 of the 12 transformer layers, the final layer norm
                    and the head are trained; embeddings and layers 0-9 stay frozen (eval mode)

Both read results/fbank16k.npy (cache_fbank.py), so they see identical inputs. Training uses the
training tapes, early stopping / checkpoint selection uses macro-F1 on the inner validation tapes,
and the outer test tapes are touched once, with the selected checkpoint.
Regularisation: SpecAugment-style time and frequency masking, dropout, label smoothing, weight
decay, early stopping.

Writes results/nn/<model>_fold<k>.json (per-epoch train/val loss and val macro-F1, test metrics)
and results/nn/<model>_fold<k>_pred.csv (test predictions).

Usage:  python src/train_nn.py --model cnn --folds 0 1 2 3 4
"""
from __future__ import annotations

import argparse
import copy
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset

from baselines import AST_ID
from folds import RES, load_clean, split_idx

OUT = RES / "nn"
CFG = {  # per-model hyper-parameters (fixed before looking at any test fold)
    "cnn": dict(bs=32, lr=1e-3, wd=1e-2, epochs=60, patience=10),
    "ast": dict(bs=8, lr=2e-5, head_lr=1e-3, wd=1e-2, epochs=12, patience=3),
    "ast_top": dict(bs=8, lr=1e-4, head_lr=1e-3, wd=1e-2, epochs=12, patience=3, n_train_layers=2),
}
N_AST_LAYERS = 12


class FbankSet(Dataset):
    def __init__(self, X, y, idx, train):
        self.X, self.y, self.idx, self.train = X, y, idx, train

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        x = torch.from_numpy(self.X[self.idx[i]].astype(np.float32))  # (1024 frames, 128 mel)
        if self.train:  # SpecAugment: 2 time masks (<=96 frames), 2 frequency masks (<=24 bins)
            for _ in range(2):
                w = np.random.randint(0, 97); t0 = np.random.randint(0, 1024 - w + 1); x[t0:t0 + w] = 0
                w = np.random.randint(0, 25); f0 = np.random.randint(0, 128 - w + 1); x[:, f0:f0 + w] = 0
        return x, self.y[self.idx[i]]


class SmallCNN(nn.Module):
    """4 conv blocks (32-64-128-256 channels), global average pooling, dropout, linear head (~1.2 M params)."""

    def __init__(self, n_classes, drop=0.3):
        super().__init__()
        layers, c_in = [], 1
        for c in (32, 64, 128, 256):
            layers += [nn.Conv2d(c_in, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(),
                       nn.Conv2d(c, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(), nn.MaxPool2d(2)]
            c_in = c
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(256, n_classes))

    def forward(self, x):  # x: (B, T, F)
        h = self.features(x.unsqueeze(1))
        return self.head(h.mean(dim=(2, 3)))


def build(model, n_classes):
    if model == "cnn":
        return SmallCNN(n_classes)
    from transformers import ASTForAudioClassification
    m = ASTForAudioClassification.from_pretrained(
        AST_ID, num_labels=n_classes, ignore_mismatched_sizes=True,
        hidden_dropout_prob=0.1, attention_probs_dropout_prob=0.1)
    if model == "ast_top":  # freeze everything except the last layers, final layer norm and head
        keep = [f"audio_spectrogram_transformer.layers.{i}." for i in range(N_AST_LAYERS - CFG[model]["n_train_layers"], N_AST_LAYERS)]
        for n, p in m.named_parameters():
            p.requires_grad = n.startswith("classifier") or "audio_spectrogram_transformer.layernorm" in n \
                or any(s in n for s in keep)
    return m


def logits(m, x):
    out = m(x)
    return out.logits if hasattr(out, "logits") else out


@torch.no_grad()
def evaluate(m, loader, device):
    m.eval(); ps, ys, loss = [], [], 0.0
    for x, y in loader:
        z = logits(m, x.to(device)).float().cpu()
        loss += F.cross_entropy(z, y, reduction="sum").item()
        ps.append(z.argmax(1)); ys.append(y)
    p, y = torch.cat(ps).numpy(), torch.cat(ys).numpy()
    return loss / len(y), p, y


def run_fold(model, k, X, y, df, classes, device):
    cfg = CFG[model]
    torch.manual_seed(k); np.random.seed(k)
    tr, va, te = split_idx(df, k)
    dl = lambda idx, train: DataLoader(FbankSet(X, y, idx, train), batch_size=cfg["bs"], shuffle=train, num_workers=0)
    Ltr, Lva, Lte = dl(tr, True), dl(va, False), dl(te, False)
    m = build(model, len(classes)).to(device)
    if model.startswith("ast"):
        head = [p for n, p in m.named_parameters() if n.startswith("classifier")]
        body = [p for n, p in m.named_parameters() if not n.startswith("classifier") and p.requires_grad]
        print(f"[{model}] trainable parameters: {sum(p.numel() for p in body + head) / 1e6:.1f} M", flush=True)
        opt = torch.optim.AdamW([{"params": body, "lr": cfg["lr"]}, {"params": head, "lr": cfg["head_lr"]}], weight_decay=cfg["wd"])
    else:
        opt = torch.optim.AdamW(m.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=max(1, cfg["patience"] // 3))
    hist, best, best_state, wait = [], -1.0, None, 0
    for ep in range(cfg["epochs"]):
        t0 = time.time(); m.train(); tl, n = 0.0, 0
        if model == "ast_top":  # frozen part runs in eval mode (no dropout), like a fixed feature extractor
            ast = m.audio_spectrogram_transformer
            ast.embeddings.eval()
            for layer in ast.layers[:N_AST_LAYERS - cfg["n_train_layers"]]:
                layer.eval()
        for x, yy in Ltr:
            x, yy = x.to(device), yy.to(device)
            loss = F.cross_entropy(logits(m, x), yy, label_smoothing=0.1)
            opt.zero_grad(); loss.backward(); opt.step()
            tl += loss.item() * len(yy); n += len(yy)
        vl, vp, vy = evaluate(m, Lva, device)
        vf1 = f1_score(vy, vp, average="macro"); vacc = accuracy_score(vy, vp)
        sched.step(vf1)
        hist.append({"epoch": ep + 1, "train_loss": tl / n, "val_loss": vl, "val_acc": vacc, "val_f1": vf1, "sec": time.time() - t0})
        print(f"[{model} fold {k}] ep {ep + 1:2d} train {tl / n:.3f}  val loss {vl:.3f} acc {vacc:.3f} f1 {vf1:.3f}  ({time.time() - t0:.0f}s)", flush=True)
        if vf1 > best:
            best, wait = vf1, 0
            best_state = {kk: v.detach().to("cpu", copy=True) for kk, v in m.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg["patience"]:
                break
    m.load_state_dict(best_state)
    _, tp, ty = evaluate(m, Lte, device)
    res = {"model": model, "fold": k, "cfg": cfg, "best_val_f1": best,
           "best_epoch": int(np.argmax([h["val_f1"] for h in hist]) + 1), "history": hist,
           "test_acc": accuracy_score(ty, tp), "test_f1": f1_score(ty, tp, average="macro"),
           "n_train": len(tr), "n_val": len(va), "n_test": len(te)}
    OUT.mkdir(exist_ok=True)
    (OUT / f"{model}_fold{k}.json").write_text(json.dumps(res, indent=1))
    pd.DataFrame({"file": df.file.values[te], "label": classes[ty], "pred": classes[tp]}).to_csv(OUT / f"{model}_fold{k}_pred.csv", index=False)
    print(f"[{model} fold {k}] TEST acc {res['test_acc']:.3f} f1 {res['test_f1']:.3f} (best epoch {res['best_epoch']})", flush=True)
    del m, opt
    if device == "mps":
        torch.mps.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(CFG), required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true", help="2 epochs on 64 clips, to test the pipeline")
    args = ap.parse_args()
    df = load_clean()
    classes = np.array(sorted(df.label.unique()))
    y = np.searchsorted(classes, df.label.values)
    X = np.load(RES / "fbank16k.npy", mmap_mode="r")
    if args.smoke:
        CFG[args.model].update(epochs=2)
        df = df.groupby("fold").head(40).reset_index(drop=True)
        sel = load_clean().reset_index().merge(df[["file"]], on="file")["index"].values
        X, y = np.asarray(X[sel]), y[sel]
    for k in args.folds:
        run_fold(args.model, k, X, y, df, classes, args.device)


if __name__ == "__main__":
    main()
