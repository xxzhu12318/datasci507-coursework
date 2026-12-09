"""Cleaned label table and tape-grouped folds shared by every final-report model.

Cleaning (same rule as grouped_eval.load):
  * drop every copy of a file name that occurs more than once (25 names, conflicting labels)
  * drop species recorded on a single tape (Leopard_Seal, Melon_Headed_Whale): they cannot be
    tested on an unseen tape.
Result: 1,579 clips, 29 species, 146 tapes.

Outer folds: StratifiedGroupKFold(5, shuffle, seed 0), groups = tape id (first 5 chars of file name).
Inner validation (for early stopping / choosing C): inside each outer training set, one
StratifiedGroupKFold(5, seed 0) fold of whole tapes. So no tape in the outer test fold is ever
seen during training or model selection.

Run directly to write results/clips_clean.csv (file, label, tape, orig_split, row, fold, and
val_k = True if the clip is in the inner validation set when fold k is the test fold).
`row` indexes the concatenated train+valid+test order used by all embedding caches.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from data import ROOT

RES = ROOT / "results"
SPL = ("train", "valid", "test")
K, SEED = 5, 0


def build() -> pd.DataFrame:
    c = pd.read_csv(RES / "eda_clips.csv")
    full = pd.concat([c[c.split == s] for s in SPL], ignore_index=True)
    full["row"] = np.arange(len(full))
    full = full[~full.file.duplicated(keep=False)].copy()
    full["tape"] = full.file.str[:5]
    nt = full.groupby("label").tape.nunique()
    full = full[full.label.isin(nt[nt >= 2].index)].reset_index(drop=True)
    df = full[["file", "label", "tape", "split", "row", "sr", "duration_s"]].rename(columns={"split": "orig_split"})
    y, g = df.label.values, df.tape.values
    df["fold"] = -1
    for k, (_, te) in enumerate(StratifiedGroupKFold(K, shuffle=True, random_state=SEED).split(y, y, g)):
        df.loc[te, "fold"] = k
    for k in range(K):
        tr = np.where(df.fold != k)[0]
        # among the 5 inner tape folds, take the first one that leaves every species in training
        cands = list(StratifiedGroupKFold(K, shuffle=True, random_state=SEED).split(y[tr], y[tr], g[tr]))
        cover = [len(set(y[tr][a])) for a, _ in cands]
        _, va = cands[int(np.argmax(cover))]
        df[f"val_{k}"] = False
        df.loc[tr[va], f"val_{k}"] = True
    return df


def load_clean() -> pd.DataFrame:
    p = RES / "clips_clean.csv"
    return pd.read_csv(p) if p.exists() else build()


def split_idx(df: pd.DataFrame, k: int):
    """Return (train, val, test) row positions in df for outer fold k."""
    te = np.where(df.fold == k)[0]
    va = np.where(df[f"val_{k}"])[0]
    tr = np.where((df.fold != k) & ~df[f"val_{k}"])[0]
    return tr, va, te


if __name__ == "__main__":
    df = build()
    df.to_csv(RES / "clips_clean.csv", index=False)
    print(len(df), "clips,", df.label.nunique(), "species,", df.tape.nunique(), "tapes")
    for k in range(K):
        tr, va, te = split_idx(df, k)
        assert not set(df.tape.iloc[te]) & set(df.tape.iloc[np.r_[tr, va]])
        assert not set(df.tape.iloc[va]) & set(df.tape.iloc[tr])
        miss = set(df.label.iloc[te]) - set(df.label.iloc[tr])
        print(f"fold {k}: train {len(tr)}  val {len(va)}  test {len(te)}  "
              f"test species unseen in train: {len(miss)}")
