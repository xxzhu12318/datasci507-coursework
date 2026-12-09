"""CLAP zero-shot with LLM-written call descriptions instead of bare species names.

The proposal planned to test whether richer text prompts help CLAP zero-shot. The descriptions
below were drafted with an LLM assistant (Claude) from general knowledge of each species' typical
vocalisations and were not tuned on any data. Three prompt sets are compared on the official test split
(31 species) and on the cleaned tape-grouped pool (29 species), using the cached CLAP audio
embeddings (emb_clap.npz, from baselines.py):
  name      "the sound of a <species>"              (as in baselines.py)
  group     "the sound of a <species>, a <dolphin|whale|seal|walrus>"
  describe  "<species>: <LLM-written call description>"
Writes results/clap_prompts.json.
"""
import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

from baselines import CLAP_ID
from folds import RES, SPL, load_clean

DESC = {
    "Atlantic_Spotted_Dolphin": "high-pitched whistles and rapid echolocation clicks of a dolphin",
    "Bearded_Seal": "long descending warbling trills of a seal under Arctic ice",
    "Beluga,_White_Whale": "chirps, whistles and squeals, a high-pitched 'sea canary' chatter",
    "Bottlenose_Dolphin": "frequency-modulated signature whistles and click trains of a dolphin",
    "Bowhead_Whale": "low-frequency moans and complex songs of a large Arctic whale",
    "Clymene_Dolphin": "high-pitched whistles and clicks of a small oceanic dolphin",
    "Common_Dolphin": "many overlapping whistles and clicks from a large dolphin school",
    "False_Killer_Whale": "loud whistles and clicks of a large dark oceanic dolphin",
    "Fin,_Finback_Whale": "very low-frequency repeated pulses around 20 Hz, a deep thump",
    "Frasers_Dolphin": "whistles and clicks of a small oceanic dolphin school",
    "Grampus,_Rissos_Dolphin": "buzzes, clicks and whistles of a grey dolphin",
    "Harp_Seal": "grunts, chirps and trills of seals on pack ice",
    "Humpback_Whale": "long melodic song with moans, groans and whoops of a large whale",
    "Killer_Whale": "pulsed calls, screams and whistles of an orca pod",
    "Leopard_Seal": "low eerie trills and moans of an Antarctic seal",
    "Long-Finned_Pilot_Whale": "whistles and pulsed calls of a social toothed whale",
    "Melon_Headed_Whale": "whistles and burst pulses of a small toothed whale",
    "Minke_Whale": "low-frequency pulse trains and grunts of a small baleen whale",
    "Narwhal": "clicks, buzzes and whistles of an Arctic tusked whale",
    "Northern_Right_Whale": "low upsweep calls and moans of a large baleen whale",
    "Pantropical_Spotted_Dolphin": "high-pitched whistles and clicks of a tropical dolphin",
    "Ross_Seal": "siren-like sweeping calls of an Antarctic seal",
    "Rough-Toothed_Dolphin": "whistles and clicks of a tropical dolphin",
    "Short-Finned_Pacific_Pilot_Whale": "whistles and pulsed calls of a social toothed whale",
    "Southern_Right_Whale": "low upsweep calls and moans of a large baleen whale",
    "Sperm_Whale": "slow loud regular clicks, codas of a deep-diving whale",
    "Spinner_Dolphin": "whistles, clicks and burst pulses of a spinning dolphin school",
    "Striped_Dolphin": "high-pitched whistles and clicks of an oceanic dolphin",
    "Walrus": "knocks, bell-like tones and whistles of a walrus",
    "White-beaked_Dolphin": "whistles and clicks of a North Atlantic dolphin",
    "White-sided_Dolphin": "whistles and clicks of a fast North Atlantic dolphin",
}


def group(l):
    l = l.lower()
    return "dolphin" if "dolphin" in l else "seal" if "seal" in l else "walrus" if "walrus" in l else "whale"


def name(l):
    return l.replace("_", " ").replace(",", "")


@torch.no_grad()
def text_emb(prompts):
    from transformers import ClapModel, ClapProcessor
    proc = ClapProcessor.from_pretrained(CLAP_ID)
    model = ClapModel.from_pretrained(CLAP_ID).eval()
    t = proc(text=prompts, return_tensors="pt", padding=True)
    e = model.get_text_features(**t)
    e = getattr(e, "pooler_output", e)
    return torch.nn.functional.normalize(e, dim=-1).numpy()


Z = np.load(RES / "emb_clap.npz")
eda = pd.read_csv(RES / "eda_clips.csv")
labels = sorted(eda[eda.split == "train"].label.unique())
assert set(labels) == set(DESC), set(labels) ^ set(DESC)
sets = {"name": [f"the sound of a {name(l)}" for l in labels],
        "group": [f"the sound of a {name(l)}, a {group(l)}" for l in labels],
        "describe": [f"{name(l)}: {DESC[l]}" for l in labels]}
T = {k: text_emb(v) for k, v in sets.items()}

out = {"n_species_official": len(labels)}
yt = eda[eda.split == "test"].label.values
df = load_clean()
allA = np.concatenate([Z[s] for s in SPL])[df.row.values]
keep = np.isin(labels, df.label.unique())
for k, E in T.items():
    p = np.array(labels)[(Z["test"] @ E.T).argmax(1)]
    pc = np.array(labels)[keep][(allA @ E[keep].T).argmax(1)]
    out[k] = {"official_test_acc": accuracy_score(yt, p), "official_test_f1": f1_score(yt, p, average="macro"),
              "clean_pool_acc": accuracy_score(df.label, pc), "clean_pool_f1": f1_score(df.label, pc, average="macro"),
              "group_acc_official": float(np.mean([group(a) == group(b) for a, b in zip(yt, p)])),
              "example_prompt": sets[k][labels.index("Humpback_Whale")]}
out["chance_acc_31"] = 1 / 31
out["group_majority_official"] = float(pd.Series([group(l) for l in yt]).value_counts(normalize=True).iloc[0])
(RES / "clap_prompts.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
