"""E3 (2026-12-27, KBS external review): separate how confident the teacher is from how reliable it is.
SLATE uses q = 0.25 e_y + 0.75 p_T(x). Here p_T(y|x), the teacher probability of the intended label, is replaced by
a class-wise calibrated probability fitted on real development texts (Platt scaling per class:
P(label = y | logit p_T(y|x)) by logistic regression), and the other labels keep the teacher's shape:
  p~(y|x) = sigma(a_y * logit p_T(y|x) + b_y),  p~(k|x) = p_T(k|x) (1 - p~(y|x)) / (1 - p_T(y|x)) for k != y,
  q = 0.25 e_y + 0.75 p~(x).
The calibration uses only half A of the development set (fixed split, seed 27), so that the variant can be selected
on half B without reusing the texts it was fitted on.
p_T = mean of the three matched-update teachers of s24 (results/s24/<ds>/<reg>/gen/tsteps_soft.csv and teacher/s*/p_dev.npy).
Usage: python code/e3_build.py <ds> <reg>
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ds, reg = sys.argv[1:3]
O = f"results/e3/{ds}/{reg}/gen"
os.makedirs(O, exist_ok=True)
soft = pd.read_csv(f"results/s24/{ds}/{reg}/gen/tsteps_soft.csv")
pc = [c for c in soft if c.startswith("p_")]
labels = [c[2:] for c in pc]
K = len(labels)
dev = pd.read_csv(f"data/{ds}/dev.csv").label.values
Pd = np.mean([np.load(f"results/s24/{ds}/{reg}/teacher/s{s}/p_dev.npy") for s in range(3)], 0)
rng = np.random.default_rng(27)
half_a = np.zeros(len(dev), bool)
half_a[rng.permutation(len(dev))[: len(dev) // 2]] = True
np.save(f"{O}/dev_half_a.npy", half_a)

logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
coef = {}
for j, l in enumerate(labels):
    x = logit(Pd[half_a, j])[:, None]
    z = (dev[half_a] == l).astype(int)
    m = LogisticRegression(C=1e6, max_iter=1000).fit(x, z) if 0 < z.sum() < len(z) else None
    coef[l] = (float(m.coef_[0, 0]), float(m.intercept_[0])) if m is not None else (1.0, 0.0)

PT = soft[pc].to_numpy()
E = np.eye(K)[[labels.index(t) for t in soft.target]]
py = (PT * E).sum(1)
a = np.array([coef[t][0] for t in soft.target])
b = np.array([coef[t][1] for t in soft.target])
pcal = 1 / (1 + np.exp(-(a * logit(py) + b)))
scale = (1 - pcal) / np.clip(1 - py, 1e-6, None)
Pt = PT * (1 - E) * scale[:, None] + E * pcal[:, None]
Pt /= Pt.sum(1, keepdims=True)
q = 0.25 * E + 0.75 * Pt
o = soft[["text", "target"]].copy()
o[pc] = q
o.to_csv(f"{O}/calib_mix0.75.csv", index=False)
info = {"coef": coef, "mean_pT_y": float(py.mean()), "mean_pcal_y": float(pcal.mean()),
        "dev_half_a": int(half_a.sum()), "n": len(o)}
json.dump(info, open(f"{O}/info.json", "w"), indent=1)
print(ds, reg, "mean p_T(y|x) %.3f -> calibrated %.3f" % (py.mean(), pcal.mean()))
