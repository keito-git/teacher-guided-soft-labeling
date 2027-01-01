"""Stage 0: build fixed train/dev/test splits for P11 (GoEmotions-Ekman, crowd-enVent, ISEAR).

Test sets are real data only and are never used for any selection.
Two training regimes per dataset: full, and low (at most LOW_PER_CLASS examples per class, drawn from full train).
Usage: python code/s0_prepare_data.py <out dir>   (CPU only; reads the lab's local copies of the corpora)
"""
import os
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

# Local copies of the public corpora (see README for where to obtain them)
RAW = os.environ.get("P11_RAW", "data/raw")
GOEMO_RAW = [f"{RAW}/goemotions/goemotions_{i}.csv" for i in (1, 2, 3)]
ENVENT = f"{RAW}/crowd_envent/corpus/crowd-enVent_generation.tsv"
ISEAR = f"{RAW}/isear/isear.csv"
SEED = 0
LOW_PER_CLASS = 100

# Ekman mapping released with GoEmotions (data/ekman_mapping.json in google-research/goemotions)
EKMAN = {
    "anger": ["anger", "annoyance", "disapproval"],
    "disgust": ["disgust"],
    "fear": ["fear", "nervousness"],
    "joy": ["joy", "amusement", "approval", "excitement", "gratitude", "love", "optimism", "relief",
            "pride", "admiration", "desire", "caring"],
    "sadness": ["sadness", "disappointment", "embarrassment", "grief", "remorse"],
    "surprise": ["surprise", "realization", "confusion", "curiosity"],
    "neutral": ["neutral"],
}


def goemotions() -> pd.DataFrame:
    raw = pd.concat([pd.read_csv(p) for p in GOEMO_RAW])
    raw = raw[~raw.example_very_unclear]
    fine = [c for cats in EKMAN.values() for c in cats]
    # a fine label is kept when at least two raters chose it (the GoEmotions "simplified" rule)
    votes = raw.groupby("id")[fine].sum()
    text = raw.groupby("id").text.first()
    rows = []
    for i, v in votes.iterrows():
        ek = {e for e, cats in EKMAN.items() if any(v[c] >= 2 for c in cats)}
        if len(ek) == 1:  # single-label subset
            rows.append((text[i], ek.pop()))
    return pd.DataFrame(rows, columns=["text", "label"])


def envent() -> pd.DataFrame:
    d = pd.read_csv(ENVENT, sep="\t", usecols=["emotion", "generated_text"])
    return d.rename(columns={"generated_text": "text", "emotion": "label"}).dropna()


def isear() -> pd.DataFrame:
    return pd.read_csv(ISEAR)[["text", "label"]].dropna()


def split(df: pd.DataFrame, name: str, out: str) -> None:
    df = df.drop_duplicates("text").reset_index(drop=True)
    tr, rest = train_test_split(df, test_size=0.2, stratify=df.label, random_state=SEED)
    dev, te = train_test_split(rest, test_size=0.5, stratify=rest.label, random_state=SEED)
    low = tr.groupby("label", group_keys=False).apply(
        lambda g: g.sample(min(len(g), LOW_PER_CLASS), random_state=SEED))
    os.makedirs(f"{out}/{name}", exist_ok=True)
    for part, d in (("train_full", tr), ("train_low", low), ("dev", dev), ("test", te)):
        d.to_csv(f"{out}/{name}/{part}.csv", index=False)
    print(name, {p: len(d) for p, d in (("train_full", tr), ("train_low", low), ("dev", dev), ("test", te))},
          "classes", df.label.nunique())


if __name__ == "__main__":
    out = sys.argv[1]
    split(goemotions(), "goemo_ekman", out)
    split(envent(), "envent", out)
    split(isear(), "isear", out)
