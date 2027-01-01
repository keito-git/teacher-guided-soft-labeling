"""s16 second Qwen set labels (2026-12-18 restore; same steps as run_s16_qwen2x.sh).
Usage: python code/r_label_s16.py <O = results/s16/<ds>/<reg>> <main Qwen mix csv>
"""
import json
import sys

import numpy as np
import pandas as pd

O, main = sys.argv[1:3]
labels = json.load(open(f"{O}/teacher/s0/result.json"))["labels"]
K = len(labels); pc = [f"p_{l}" for l in labels]
P = np.mean([np.load(f"{O}/teacher/s{s}/p_extra.npy") for s in range(3)], 0)
new = pd.read_csv(f"{O}/gen/uniform.csv")
assert len(new) == len(P)
new[pc] = 0.75 * P + 0.25 * np.eye(K)[[labels.index(x) for x in new.target]]
t = pd.concat([pd.read_csv(main)[["text", "target"] + pc], new[["text", "target"] + pc]], ignore_index=True)
t["text"] = t["text"].astype(str)
t.to_csv(f"{O}/gen/qwen2x_mix0.75.csv", index=False)
I = np.eye(K)[[labels.index(x) for x in t.target]]
t[pc] = 0.25 * I + 0.75 / K
t.to_csv(f"{O}/gen/qwen2x_ls0.75.csv", index=False)
print(O, "main+new", len(t), "teacher argmax = target (new):", round(float((np.array(labels)[P.argmax(1)] == new.target).mean()), 3))
