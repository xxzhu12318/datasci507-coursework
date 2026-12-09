"""Exploratory data analysis + data-quality checks for BEANS Watkins.

Outputs:
  results/eda_clips.csv      one row per clip (split, label, sr, duration, quality flags)
  results/eda_summary.json   aggregate statistics
  figures/fig1_dataset.png   class distribution / duration / sample-rate overview
  figures/fig2_spectrograms.png  example spectrograms for several species
"""
from __future__ import annotations

import json
from collections import Counter

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import ROOT, SPLITS, iter_split

RES = ROOT / "results"
FIG = ROOT / "figures"
RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)


def clip_stats():
    rows, examples = [], {}
    for split in SPLITS:
        for fname, label, wav, sr in iter_split(split):
            peak = float(np.abs(wav).max()) if wav.size else 0.0
            rms = float(np.sqrt(np.mean(wav**2))) if wav.size else 0.0
            rows.append(
                dict(
                    split=split, file=fname, label=label, sr=sr,
                    duration_s=len(wav) / sr,
                    peak=peak, rms_db=20 * np.log10(rms + 1e-12),
                    clipped_frac=float(np.mean(np.abs(wav) >= 0.999)),
                    silent=rms < 1e-4,
                    dc_offset=float(wav.mean()),
                )
            )
            if split == "train" and label not in examples and len(wav) / sr >= 1.0:
                examples[label] = (wav, sr)
    return pd.DataFrame(rows), examples


def main():
    df, examples = clip_stats()
    df.to_csv(RES / "eda_clips.csv", index=False)

    main_splits = df[df.split != "train_low"]
    # Leakage check: Watkins file names encode the source tape/recording in the
    # first 5 characters; count recording IDs shared between train and test.
    df["rec_id"] = df.file.str[:5]
    tr, te = set(df[df.split == "train"].rec_id), set(df[df.split == "test"].rec_id)
    dup_files = main_splits.file.duplicated().sum()

    summary = {
        "n_clips": {s: int((df.split == s).sum()) for s in SPLITS},
        "n_classes": int(main_splits.label.nunique()),
        "class_counts_train": df[df.split == "train"].label.value_counts().to_dict(),
        "imbalance_ratio_train": float(
            df[df.split == "train"].label.value_counts().max()
            / df[df.split == "train"].label.value_counts().min()
        ),
        "sample_rates": {str(k): int(v) for k, v in Counter(main_splits.sr).most_common()},
        "duration_s": main_splits.duration_s.describe().round(3).to_dict(),
        "total_hours": round(main_splits.duration_s.sum() / 3600, 3),
        "n_clipped_clips(>1% samples at full scale)": int((main_splits.clipped_frac > 0.01).sum()),
        "n_silent_clips": int(main_splits.silent.sum()),
        "n_duplicate_filenames_across_splits": int(dup_files),
        "recording_ids_shared_train_test": len(tr & te),
        "recording_ids_test_total": len(te),
    }
    (RES / "eda_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    # ---- Figure 1: dataset overview
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.2), gridspec_kw={"width_ratios": [2.2, 1, 1]})
    counts = df[df.split == "train"].label.value_counts().sort_values()
    ax[0].barh([l.replace("_", " ") for l in counts.index], counts.values, color="#3b6ea8")
    ax[0].set_xlabel("# training clips")
    ax[0].set_title(f"(a) Class distribution, train split ({len(counts)} species)")
    ax[0].tick_params(axis="y", labelsize=7)
    d = main_splits.duration_s.clip(upper=main_splits.duration_s.quantile(0.99))
    ax[1].hist(d, bins=40, color="#3b6ea8")
    ax[1].set_xlabel("clip duration (s)"); ax[1].set_ylabel("# clips"); ax[1].set_yscale("log")
    ax[1].set_title("(b) Clip duration")
    ax[2].hist(main_splits.sr, bins=np.logspace(np.log10(500), np.log10(2e5), 30), color="#3b6ea8")
    ax[2].set_xscale("log"); ax[2].set_xlabel("native sample rate (Hz, log)"); ax[2].set_ylabel("# clips")
    ax[2].set_title(f"(c) Sample rate ({main_splits.sr.nunique()} distinct values)")
    fig.tight_layout(); fig.savefig(FIG / "fig1_dataset.png", dpi=200); plt.close(fig)

    # ---- Figure 2: example spectrograms
    pick = [l for l in counts.index[::-1] if l in examples][::4][:6]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6))
    for a, lab in zip(axes.ravel(), pick):
        wav, sr = examples[lab]
        wav = wav[: int(3 * sr)]
        n_fft = int(min(1024, 2 ** np.floor(np.log2(sr * 0.04))))  # ~40 ms window
        hop = n_fft // 4
        S = librosa.amplitude_to_db(np.abs(librosa.stft(wav, n_fft=n_fft, hop_length=hop)), ref=np.max)
        librosa.display.specshow(S, sr=sr, hop_length=hop, x_axis="time", y_axis="linear", ax=a, cmap="magma")
        a.set_title(f"{lab.replace('_', ' ')} (sr={sr} Hz)", fontsize=10)
        a.set_ylabel("Hz"); a.set_xlabel("s")
    fig.tight_layout(); fig.savefig(FIG / "fig2_spectrograms.png", dpi=180); plt.close(fig)


if __name__ == "__main__":
    main()
