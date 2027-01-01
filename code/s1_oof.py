"""Control: out-of-fold teacher soft labels for the REAL training rows (self-distillation without generated text).

prepare : write K fold dirs data/<name>_oof<k>/ whose train_<regime>.csv holds the other folds and
          heldout.csv the fold itself (dev/test/train_full are copied so labels and dev are unchanged).
assemble: collect p_extra.npy of each fold run (trained with --predict_csv heldout.csv) into one
          npy aligned with data/<name>/train_<regime>.csv, for train_clf --soft_real.
Usage: python code/s1_oof.py prepare  --data data/isear --regime low --k 5
       python code/s1_oof.py assemble --data data/isear --regime low --k 5 --runs results/s1/isear/oof --out oof.npy
"""
import argparse
import os
import shutil

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


def folds(tr, k):
    return list(StratifiedKFold(k, shuffle=True, random_state=0).split(tr, tr.label))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "assemble"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--regime", default="low")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--runs")
    ap.add_argument("--out")
    a = ap.parse_args()
    tr = pd.read_csv(f"{a.data}/train_{a.regime}.csv")
    fs = folds(tr, a.k)
    if a.cmd == "prepare":
        for i, (fit, held) in enumerate(fs):
            d = f"{a.data}_oof{i}"
            os.makedirs(d, exist_ok=True)
            for f in ("dev.csv", "test.csv", "train_full.csv"):
                shutil.copy(f"{a.data}/{f}", d)
            tr.iloc[fit].to_csv(f"{d}/train_{a.regime}.csv", index=False)
            tr.iloc[held].to_csv(f"{d}/heldout.csv", index=False)
        print("prepared", a.k, "folds")
        return
    P = None
    for i, (_, held) in enumerate(fs):
        p = np.load(f"{a.runs}/f{i}/p_extra.npy")
        P = np.zeros((len(tr), p.shape[1]), np.float32) if P is None else P
        P[held] = p
    np.save(a.out, P)
    print("saved", a.out, P.shape)


if __name__ == "__main__":
    main()
