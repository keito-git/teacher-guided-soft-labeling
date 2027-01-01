"""Baseline: EDA (Wei and Zou, 2019) on the real training rows. CPU only.

Operations per augmented copy: synonym replacement, random insertion, random swap, random deletion,
each with rate alpha (default 0.1, the paper's recommended value). Labels are the source labels (hard).
Output CSV (text, label) for train_clf --add.
Usage: python code/b_eda.py --data data/<name> --regime low --n_aug 4 --out added_eda.csv
"""
import argparse
import random

import pandas as pd
from nltk.corpus import wordnet
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

STOP = set(ENGLISH_STOP_WORDS)


def synonyms(w):
    out = {l.name().replace("_", " ") for s in wordnet.synsets(w) for l in s.lemmas()}
    out.discard(w)
    return list(out)


def sr(words, n, rng):
    cand = [w for w in set(words) if w.lower() not in STOP and synonyms(w)]
    rng.shuffle(cand)
    for w in cand[:n]:
        s = rng.choice(synonyms(w))
        words = [s if x == w else x for x in words]
    return words


def ri(words, n, rng):
    words = list(words)
    for _ in range(n):
        cand = [w for w in words if synonyms(w)]
        if not cand:
            break
        words.insert(rng.randrange(len(words) + 1), rng.choice(synonyms(rng.choice(cand))))
    return words


def rs(words, n, rng):
    words = list(words)
    for _ in range(n):
        if len(words) < 2:
            break
        i, j = rng.sample(range(len(words)), 2)
        words[i], words[j] = words[j], words[i]
    return words


def rd(words, p, rng):
    if len(words) == 1:
        return words
    kept = [w for w in words if rng.random() > p]
    return kept or [rng.choice(words)]


def eda(text, alpha, n_aug, rng):
    words = text.split()
    n = max(1, int(alpha * len(words)))
    ops = [lambda w: sr(w, n, rng), lambda w: ri(w, n, rng), lambda w: rs(w, n, rng), lambda w: rd(w, alpha, rng)]
    return [" ".join(ops[k % 4](words)) for k in range(n_aug)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--regime", default="low")
    ap.add_argument("--n_aug", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    tr = pd.read_csv(f"{a.data}/train_{a.regime}.csv")
    rows = [(t, l) for x, l in zip(tr.text, tr.label) for t in eda(str(x), a.alpha, a.n_aug, rng)]
    df = pd.DataFrame(rows, columns=["text", "label"]).drop_duplicates("text")
    df = df[~df.text.isin(set(tr.text))]
    df.to_csv(a.out, index=False)
    print("saved", a.out, len(df))


if __name__ == "__main__":
    main()
