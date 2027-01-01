"""E5 pool and labels for one cell (2026-12-30, KBS).
  pool  <C>            : <C>/gen/pool.csv = Qwen, OLMo-2, Granite-3.3 uniform texts in this order (as code/r_pool_s15.py)
  label <C> <K teachers>: mean teacher p_T on the pool -> <C>/gen/{slate,ls0.75,hard}.csv
                          slate = 0.25 e_y + 0.75 p_T; ls0.75 = 0.25 e_y + 0.75 / K; hard = e_y
"""
import json
import sys

import numpy as np
import pandas as pd

GENS = ["qwen", "olmo2", "granite33"]
mode, C = sys.argv[1], sys.argv[2]
if mode == "pool":
    ts = [pd.read_csv(f"{C}/{g}/uniform.csv") for g in GENS]
    t = pd.concat([x[["text", "target"]] for x in ts], ignore_index=True)
    t["text"] = t["text"].astype(str)
    t.to_csv(f"{C}/gen/pool.csv", index=False)
    print(C, "pool", [len(x) for x in ts], len(t))
else:
    nt = int(sys.argv[3])
    pool = pd.read_csv(f"{C}/gen/pool.csv")
    labels = json.load(open(f"{C}/teacher/s0/result.json"))["labels"]
    P = np.mean([np.load(f"{C}/teacher/s{s}/p_extra.npy") for s in range(nt)], 0)
    assert len(P) == len(pool)
    K = len(labels)
    oh = np.eye(K)[[labels.index(x) for x in pool.target]]
    for name, Q in [("slate", 0.25 * oh + 0.75 * P), ("ls0.75", 0.25 * oh + 0.75 / K), ("hard", oh)]:
        o = pool.copy()
        for i, l in enumerate(labels):
            o[f"p_{l}"] = Q[:, i]
        o.to_csv(f"{C}/gen/{name}.csv", index=False)
    print(C, len(pool), "teacher argmax = target:", round(float((np.array(labels)[P.argmax(1)] == pool.target).mean()), 3),
          "mean max prob:", round(float(P.max(1).mean()), 3))
