"""s15 pool (2026-12-18 restore; same steps as run_s15_multigen.sh): Qwen, OLMo-2, Granite-3.3 rows in this order.
Usage: python code/r_pool_s15.py <outdir> <qwen mix csv> <olmo2 mix csv> <granite33 mix csv>
"""
import os
import sys

import numpy as np
import pandas as pd

O, srcs = sys.argv[1], sys.argv[2:]
os.makedirs(O, exist_ok=True)
ts = [pd.read_csv(s) for s in srcs]
pc = [c for c in ts[0] if c.startswith("p_")]
assert all([c for c in t if c.startswith("p_")] == pc for t in ts)
t = pd.concat([x[["text", "target"] + pc] for x in ts], ignore_index=True)
t["text"] = t["text"].astype(str)
labels = [c[2:] for c in pc]
K = len(labels)
I = np.eye(K)[[labels.index(x) for x in t.target]]


def save(name, Q):
    o = t.copy(); o[pc] = Q; o.to_csv(f"{O}/{name}.csv", index=False)


save("multi3_mix0.75", t[pc].to_numpy())
save("multi3_ls0.75", 0.25 * I + 0.75 / K)
save("multi3_hard", I)
print(O, [len(x) for x in ts], len(t))
