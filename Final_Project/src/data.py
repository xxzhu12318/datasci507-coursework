"""Data loading utilities for the BEANS Watkins marine-mammal dataset.

The Hugging Face dataset `DBD-research-group/beans_watkins` stores each clip as
raw WAV bytes inside parquet files. We decode them with soundfile, keep the
native sample rate for statistics, and resample on demand for models.
"""
from __future__ import annotations

import io
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "beans_watkins" / "data"
SPLITS = ("train", "valid", "test", "train_low")


def _split_files(split: str) -> list[Path]:
    files = sorted(DATA_DIR.glob(f"{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"No parquet files for split '{split}' in {DATA_DIR}. Run:\n"
            "  hf download DBD-research-group/beans_watkins --repo-type dataset "
            "--local-dir data/beans_watkins"
        )
    return files


def iter_split(split: str):
    """Yield (filename, label, waveform[float32 mono], sample_rate)."""
    for f in _split_files(split):
        tbl = pq.read_table(f, columns=["path", "label"])
        for row in tbl.to_pylist():
            audio = row["path"]
            wav, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32", always_2d=True)
            yield audio["path"], row["label"], wav.mean(axis=1), sr


def load_split(split: str, target_sr: int | None = None, max_seconds: float | None = None):
    """Return a DataFrame with columns file, label, sr, wav (optionally resampled/cropped)."""
    rows = []
    for fname, label, wav, sr in iter_split(split):
        if target_sr is not None and sr != target_sr:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)
            sr = target_sr
        if max_seconds is not None:
            wav = wav[: int(max_seconds * sr)]
        rows.append({"file": fname, "label": label, "sr": sr, "wav": wav})
    return pd.DataFrame(rows)
