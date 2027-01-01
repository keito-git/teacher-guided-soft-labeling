"""s24: relabel the multi3 pool with teachers trained for matched updates (mean of 3 seeds).
Usage: python code/s24_label.py <ds> <reg>
Writes results/s24/<ds>/<reg>/gen/tsteps_{soft,mix0.75,mix0.9}.csv (same rows as the s15 pool), and
pool_mix0.9.csv with the original 10-epoch teachers (p_T recovered from the mix0.75 labels, as code/s22_build.py),
so that the mixture is also tried at the smoothing weight 0.9 (pool_ls0.9 in s22).
"""
import json
import sys

import numpy as np
import pandas as pd

ds, reg = sys.argv[1:3]
O = f"results/s24/{ds}/{reg}"
pool = pd.read_csv(f"results/s15/{ds}/{reg}/gen/multi3_mix0.75.csv")
labels = json.load(open(f"{O}/teacher/s0/result.json"))["labels"]
P = np.mean([np.load(f"{O}/teacher/s{s}/p_extra.npy") for s in range(3)], 0)
assert len(P) == len(pool)
oh = np.eye(len(labels))[[labels.index(x) for x in pool.target]]
pc = [f"p_{l}" for l in labels]
PT = (pool[pc].to_numpy() - 0.25 * oh) / 0.75
assert PT.min() > -1e-6 and np.allclose(PT.sum(1), 1, atol=1e-4)
PT = np.clip(PT, 0, None); PT /= PT.sum(1, keepdims=True)
for name, Q in [("tsteps_soft", P), ("tsteps_mix0.75", 0.75 * P + 0.25 * oh), ("tsteps_mix0.9", 0.9 * P + 0.1 * oh),
                ("pool_mix0.9", 0.9 * PT + 0.1 * oh)]:
    o = pool.copy()
    for i, l in enumerate(labels):
        o[f"p_{l}"] = Q[:, i]
    o.to_csv(f"{O}/gen/{name}.csv", index=False)
print(O, len(pool), "teacher argmax = target:", round(float((np.array(labels)[P.argmax(1)] == pool.target).mean()), 3),
      "mean max prob:", round(float(P.max(1).mean()), 3))
