"""E6 (2026-12-31, KBS external review 2): label variants on the E5 pools, built from the saved E5 teacher outputs.
Each variant keeps the form 0.25 e_y + 0.75 q and changes only q:
  pt_unif   : q_y = p_T(y) of each text, the rest spread evenly (as "Per-text mass, uniform rest")
  rank_unif : q_y = within-class rank of p_T(y), mapped to (0, 1) as (rank - 0.5) / n; the rest spread evenly
  rank_mean : as rank_unif, but mapped linearly to the widest range that keeps the class mean of p_T(y)
  single    : q = p_T of one teacher (seed 0) instead of the mean of three
Ranks are taken within the intended class over the whole pool; the probability values of p_T(y) are not used by the
rank variants (rank_mean uses only the class mean).
Usage: python code/e6_label.py <C = results/e5/d<d>/<ds>/<reg>>   (writes <C>/gen/{pt_unif,rank_unif,rank_mean,single}.csv)
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

C = sys.argv[1]
pool = pd.read_csv(f"{C}/gen/pool.csv")
labels = json.load(open(f"{C}/teacher/s0/result.json"))["labels"]
T = [np.load(f"{C}/teacher/s{s}/p_extra.npy") for s in range(3)]
P = np.mean(T, 0)
K = len(labels)
yi = np.array([labels.index(x) for x in pool.target])
oh = np.eye(K)[yi]
py = P[np.arange(len(P)), yi]


def with_rest(qy):
    q = np.repeat(((1 - qy) / (K - 1))[:, None], K, 1)
    q[np.arange(len(q)), yi] = qy
    return q


ru, rm = np.zeros(len(P)), np.zeros(len(P))
for k in range(K):
    idx = np.where(yi == k)[0]
    if len(idx) == 0:
        continue
    u = (rankdata(py[idx]) - 0.5) / len(idx)
    ru[idx] = u
    mk = py[idx].mean()
    rm[idx] = (2 * mk - 1) + (2 - 2 * mk) * u if mk >= 0.5 else 2 * mk * u
Q = {"pt_unif": with_rest(py), "rank_unif": with_rest(ru), "rank_mean": with_rest(rm), "single": T[0]}
for name, q in Q.items():
    o = pool.copy()
    lab = 0.25 * oh + 0.75 * q
    assert np.allclose(lab.sum(1), 1, atol=1e-5) and lab.min() > -1e-9
    for i, l in enumerate(labels):
        o[f"p_{l}"] = lab[:, i]
    o.to_csv(f"{C}/gen/{name}.csv", index=False)
print(C, len(pool), "class-mean p_T(y)", np.round([py[yi == k].mean() for k in range(K)], 2).tolist(),
      "corr(rank_mean, p_T(y)) %.3f" % np.corrcoef(rm, py)[0, 1])
