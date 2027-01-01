"""E5 (2026-12-30, KBS): other draws of the small real training sets.
For draw d, train_low = at most 100 rows per class drawn from the same train_full with random_state=d
(as code/s0_prepare_data.py with SEED=d), and train_r50 / train_r25 are nested subsets of it
(as code/run_s10_regime.sh, random_state=0). Dev and test are the original, unchanged files.
Writes data/<ds>_d<d>/{train_full,train_low,train_r50,train_r25,dev,test}.csv.
Usage: python code/e5_split.py <d> [<d> ...]   (CPU only; run from the project root)
"""
import os
import shutil
import sys

import pandas as pd

LOW_PER_CLASS = 100
for d in map(int, sys.argv[1:]):
    for ds in ["isear", "envent", "goemo_ekman"]:
        src, out = f"data/{ds}", f"data/{ds}_d{d}"
        if os.path.exists(f"{out}/train_r25.csv"):
            print("done already", out); continue
        os.makedirs(out, exist_ok=True)
        for part in ("train_full", "dev", "test"):
            shutil.copy(f"{src}/{part}.csv", f"{out}/{part}.csv")
        tr = pd.read_csv(f"{src}/train_full.csv")
        low = tr.groupby("label", group_keys=False).apply(
            lambda g: g.sample(min(len(g), LOW_PER_CLASS), random_state=d))
        low.to_csv(f"{out}/train_low.csv", index=False)
        sizes = {"low": len(low)}
        for k in (25, 50):
            sub = low.groupby("label", group_keys=False).apply(lambda g: g.sample(min(len(g), k), random_state=0))
            sub.to_csv(f"{out}/train_r{k}.csv", index=False)
            sizes[f"r{k}"] = len(sub)
        orig = set(pd.read_csv(f"{src}/train_low.csv").text)
        print(out, sizes, "overlap of train_low with the original draw:", round(low.text.isin(orig).mean(), 3))
