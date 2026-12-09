"""Cache the AST input features (128-bin log-mel filterbank, 10 ms hop, 1024 frames = 10.24 s,
AudioSet-normalised) for the 1,579 cleaned clips. The same tensor feeds the CNN trained from
scratch and the fine-tuned AST, so both models see identical inputs.
Clips are resampled to 16 kHz and cropped to the first 10 s, as in baselines.py.
Writes results/fbank16k.npy (float16, N x 1024 x 128), rows in the order of results/clips_clean.csv.
"""
import numpy as np
from transformers import ASTFeatureExtractor

from data import load_split
from folds import RES, SPL, load_clean
from baselines import AST_ID

df = load_clean()
fe = ASTFeatureExtractor.from_pretrained(AST_ID)
wavs = {}
for s in SPL:
    d = load_split(s, target_sr=16000, max_seconds=10)
    for f, w in zip(d.file, d.wav):
        wavs.setdefault(f, w)  # duplicated names are removed from df anyway
X = np.zeros((len(df), 1024, 128), np.float16)
for i, f in enumerate(df.file):
    X[i] = fe(wavs[f], sampling_rate=16000, return_tensors="np")["input_values"][0]
np.save(RES / "fbank16k.npy", X)
print(X.shape, float(X[:50].astype(np.float32).mean()), float(X[:50].astype(np.float32).std()))
