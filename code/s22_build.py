"""Stage 22 data builder (2026-12-18, external review 1): label decomposition, size-matched generator mixes,
and equal-size teacher-confidence bins, all from existing generated texts (no new generation).

Inputs per cell (dataset x regime):
  pool  = results/s15/<ds>/<reg>/gen/multi3_mix0.75.csv  (Qwen, OLMo-2, Granite rows in this order)
  q2    = results/s16/<ds>/<reg>/gen/qwen2x_mix0.75.csv   (main Qwen rows, then a second Qwen set)
Teacher distribution p_T is recovered from the mix labels: p_T = (q - 0.25 e) / 0.75.
Outputs: results/s22/<ds>/<reg>/gen/<name>.csv (text, target, p_<label> columns).

Usage: python code/s22_build.py <ds> <reg>
"""
import os
import sys

import numpy as np
import pandas as pd

ds, reg = sys.argv[1:3]
G = f"results/s1/{ds}/gen" if reg == "low" else f"results/s10/{ds}/{reg}/gen"
S13 = f"results/s13/{ds}/{reg}"
O = f"results/s22/{ds}/{reg}/gen"
os.makedirs(O, exist_ok=True)
rng = np.random.default_rng(22)

pool = pd.read_csv(f"results/s15/{ds}/{reg}/gen/multi3_mix0.75.csv")
pool["text"] = pool["text"].astype(str)
pc = [c for c in pool if c.startswith("p_")]
labels = [c[2:] for c in pc]
K = len(labels)
n_src = [len(pd.read_csv(f)) for f in (f"{G}/uniform_mix0.75.csv", f"{S13}/olmo2/gen/uniform_mix0.75.csv",
                                        f"{S13}/granite33/gen/uniform_mix0.75.csv")]
assert sum(n_src) == len(pool), (n_src, len(pool))
pool["gen"] = np.repeat(["Q", "O", "G"], n_src)
E = np.eye(K)[[labels.index(x) for x in pool.target]]
Q = pool[pc].to_numpy()
PT = (Q - 0.25 * E) / 0.75
assert PT.min() > -1e-6 and np.allclose(PT.sum(1), 1, atol=1e-4)
PT = np.clip(PT, 0, None); PT /= PT.sum(1, keepdims=True)
py = (PT * E).sum(1)  # teacher probability of the intended label


def save(name, df, P):
    o = df[["text", "target"]].copy()
    o[pc] = P
    o.to_csv(f"{O}/{name}.csv", index=False)
    return len(o)


# ---- 1. Label decomposition on the full pool (same texts as C4) ----
qy = 0.25 + 0.75 * py  # intended-label mass of the mix label, per text
cy = pd.Series(qy).groupby(pool.target.values).transform("mean").to_numpy()  # class mean of that mass
rest_unif = (1 - E) / (K - 1)
off = PT * (1 - E); off = off / np.maximum(off.sum(1, keepdims=True), 1e-12)  # teacher shape over other labels
for eps in (0.5, 0.9):
    save(f"pool_ls{eps}", pool, (1 - eps) * E + eps / K)
save("pool_soft", pool, PT)
save("pool_targmax", pool, np.eye(K)[PT.argmax(1)])
save("pool_lsmatch", pool, cy[:, None] * E + (1 - cy)[:, None] * rest_unif)    # class-mean mass, uniform rest
save("pool_confunif", pool, qy[:, None] * E + (1 - qy)[:, None] * rest_unif)   # per-text mass, uniform rest
save("pool_fixedrel", pool, cy[:, None] * E + (1 - cy)[:, None] * off)         # class-mean mass, teacher rest
PS = PT.copy()
for _, ix in pool.groupby(["gen", "target"]).indices.items():  # shuffle p_T within generator x intended label
    PS[ix] = PT[rng.permutation(ix)]
save("pool_shuf", pool, 0.75 * PS + 0.25 * E)

# ---- 2. Size-matched generator mixes (mix labels), exact duplicates removed ----
key = pool.text.str.lower().str.strip()
keep = ~key.duplicated()
cnt = pool[keep].groupby(["gen", "target"]).size().unstack(0).fillna(0).astype(int)  # rows: label, cols: gen


def draw(gens, n_per_label):
    """Rows of the given generators, equal share per generator within each intended label."""
    idx = []
    for lab, n in n_per_label.items():
        share = np.full(len(gens), n // len(gens)); share[:n % len(gens)] += 1
        for g, m in zip(rng.permutation(gens), share):
            cand = np.flatnonzero(keep & (pool.gen == g) & (pool.target == lab))
            idx += list(rng.choice(cand, m, replace=False))
    return np.array(sorted(idx))


n1 = cnt.min(1)  # per-label size of one generator set
for gens in (["Q"], ["O"], ["G"], ["Q", "O"], ["Q", "G"], ["O", "G"], ["Q", "O", "G"]):
    ix = draw(gens, n1)
    print(ds, reg, "size1", "".join(gens), save("size1_" + "".join(gens), pool.iloc[ix], Q[ix]))

# size 2: two generator sets' worth; one-generator arm = main Qwen + a second Qwen set (s16)
q2 = pd.read_csv(f"results/s16/{ds}/{reg}/gen/qwen2x_mix0.75.csv")
q2["text"] = q2["text"].astype(str)
q2 = q2[~q2.text.str.lower().str.strip().duplicated()].reset_index(drop=True)
n2 = np.minimum(2 * n1, q2.groupby("target").size().reindex(n1.index).fillna(0).astype(int))
ix2 = []
for lab, n in n2.items():
    ix2 += list(rng.choice(np.flatnonzero(q2.target == lab), n, replace=False))
ix2 = np.array(sorted(ix2))
print(ds, reg, "size2", "QQ", save("size2_QQ", q2.iloc[ix2], q2[pc].to_numpy()[ix2]))
for gens in (["Q", "O"], ["Q", "G"], ["O", "G"], ["Q", "O", "G"]):
    ix = draw(gens, n2)
    print(ds, reg, "size2", "".join(gens), save("size2_" + "".join(gens), pool.iloc[ix], Q[ix]))

# ---- 3. Equal-size teacher-confidence bins (mix labels), one third of the pool per bin ----
tert = np.zeros(len(pool), int)
for lab in labels:
    ix = np.flatnonzero(pool.target == lab)
    r = np.argsort(np.argsort(py[ix])) / len(ix)
    tert[ix] = np.minimum((r * 3).astype(int), 2)  # 0 low, 1 mid, 2 high
for b, nm in enumerate(["low", "mid", "high"]):
    ix = np.flatnonzero(tert == b)
    print(ds, reg, "conf", nm, save(f"conf_{nm}", pool.iloc[ix], Q[ix]), "mean p_y %.3f" % py[ix].mean())
ix = []
for lab in labels:  # random third, same per-label counts as the bins
    cand = np.flatnonzero(pool.target == lab)
    ix += list(rng.choice(cand, int(np.sum((pool.target == lab) & (tert == 1))), replace=False))
ix = np.array(sorted(ix))
print(ds, reg, "conf", "rand", save("conf_rand", pool.iloc[ix], Q[ix]), "mean p_y %.3f" % py[ix].mean())
