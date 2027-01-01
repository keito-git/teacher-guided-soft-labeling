"""s25 (2026-12-23, external review 3): labels for the pool built from the matched-update teachers of s24.
p_T = mean of the three s24 teachers (results/s24/<ds>/<reg>/gen/tsteps_soft.csv); p_T10 = 10-epoch teacher recovered
from the s15 mix labels, as in code/s22_build.py. All outputs keep the rows of the pool.
  mixing weight : tsteps_hard (alpha 0), tsteps_mix0.25, tsteps_mix0.5 (0.75 = s24, alpha 1 = s24 tsteps_soft)
  decomposition : tsteps_confunif, tsteps_lsmatch, tsteps_fixedrel, tsteps_shuf (same definitions as s22, with p_T)
  temperature   : t10sharp_mix0.75 (p_T10 sharpened to the mean normalized entropy of p_T),
                  tstflat_mix0.75 (p_T flattened to the mean normalized entropy of p_T10)
  equal size    : tsteps_size1_Q, tsteps_size1_QOG (rows of s22 size1_*, relabeled with the p_T mixture)
Usage: python code/s25_build.py <ds> <reg>
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ds, reg = sys.argv[1:3]
O = f"results/s25/{ds}/{reg}/gen"
os.makedirs(O, exist_ok=True)
rng = np.random.default_rng(25)
pool = pd.read_csv(f"results/s15/{ds}/{reg}/gen/multi3_mix0.75.csv")
soft = pd.read_csv(f"results/s24/{ds}/{reg}/gen/tsteps_soft.csv")
assert (pool.text.astype(str).values == soft.text.astype(str).values).all()
pc = [c for c in pool if c.startswith("p_")]
labels = [c[2:] for c in pc]
K = len(labels)
E = np.eye(K)[[labels.index(x) for x in pool.target]]
PT = soft[pc].to_numpy()
PT10 = np.clip((pool[pc].to_numpy() - 0.25 * E) / 0.75, 0, None); PT10 /= PT10.sum(1, keepdims=True)
G = f"results/s1/{ds}/gen" if reg == "low" else f"results/s10/{ds}/{reg}/gen"
S13 = f"results/s13/{ds}/{reg}"
n_src = [len(pd.read_csv(f)) for f in (f"{G}/uniform_mix0.75.csv", f"{S13}/olmo2/gen/uniform_mix0.75.csv",
                                        f"{S13}/granite33/gen/uniform_mix0.75.csv")]
assert sum(n_src) == len(pool)
gen = np.repeat(["Q", "O", "G"], n_src)


def save(name, P, df=pool):
    o = df[["text", "target"]].copy()
    o[pc] = P
    o.to_csv(f"{O}/{name}.csv", index=False)


def nent(P):
    return float((-(P * np.log(np.clip(P, 1e-12, 1))).sum(1) / np.log(K)).mean())


def temper(P, target):
    """Rescale log-probabilities by 1/T, with T found by bisection so that the mean normalized entropy hits target."""
    L = np.log(np.clip(P, 1e-12, 1))
    f = lambda T: np.exp(L / T - (L / T).max(1, keepdims=True)) / np.exp(L / T - (L / T).max(1, keepdims=True)).sum(1, keepdims=True)
    lo, hi = 1e-3, 1e3
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if nent(f(mid)) < target else (lo, mid)
    return f(np.sqrt(lo * hi)), float(np.sqrt(lo * hi))


save("tsteps_hard", E)
for a in (0.25, 0.5):
    save(f"tsteps_mix{a}", a * PT + (1 - a) * E)
py = (PT * E).sum(1)
qy = 0.25 + 0.75 * py
cy = pd.Series(qy).groupby(pool.target.values).transform("mean").to_numpy()
rest_unif = (1 - E) / (K - 1)
off = PT * (1 - E); off = off / np.maximum(off.sum(1, keepdims=True), 1e-12)
save("tsteps_lsmatch", cy[:, None] * E + (1 - cy)[:, None] * rest_unif)
save("tsteps_confunif", qy[:, None] * E + (1 - qy)[:, None] * rest_unif)
save("tsteps_fixedrel", cy[:, None] * E + (1 - cy)[:, None] * off)
PS = PT.copy()
for _, ix in pd.DataFrame({"g": gen, "t": pool.target.values}).groupby(["g", "t"]).indices.items():
    PS[ix] = PT[rng.permutation(ix)]
save("tsteps_shuf", 0.75 * PS + 0.25 * E)
h, h10 = nent(PT), nent(PT10)
P1, T1 = temper(PT10, h)
P2, T2 = temper(PT, h10)
save("t10sharp_mix0.75", 0.75 * P1 + 0.25 * E)
save("tstflat_mix0.75", 0.75 * P2 + 0.25 * E)
key = pool.text.astype(str).str.lower().str.strip() + "\t" + pool.target
first = pd.Series(np.arange(len(pool)), index=key)[~key.duplicated().values]
M = 0.75 * PT + 0.25 * E
for nm in ("Q", "QOG"):
    s = pd.read_csv(f"results/s22/{ds}/{reg}/gen/size1_{nm}.csv")
    ix = first.loc[s.text.astype(str).str.lower().str.strip() + "\t" + s.target].to_numpy()
    save(f"tsteps_size1_{nm}", M[ix], pool.iloc[ix])
acc = lambda P: float((P.argmax(1) == E.argmax(1)).mean())
info = {"n": len(pool), "nent_T": h, "nent_T10": h10, "T_sharpen_T10": T1, "T_flatten_T": T2,
        "nent_after": [nent(P1), nent(P2)], "agree_T": acc(PT), "agree_T10": acc(PT10), "agree_T10sharp": acc(P1),
        "agree_Tflat": acc(P2)}
json.dump(info, open(f"{O}/info.json", "w"), indent=1)
print(ds, reg, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in info.items()}))
