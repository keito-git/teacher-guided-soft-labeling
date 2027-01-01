"""E6 paired statistics: each label variant minus SLATE (E5 runs) on test macro-F1, paired by (draw, dataset, regime, seed).
Usage: python code/e6_stats.py <results dir>
"""
import glob
import json
import sys

import numpy as np

M = sys.argv[1]
R = {}
for f in glob.glob(f"{M}/e5/d*/*/*/*/s*/result.json"):
    p = f.split("/")
    d, ds, reg, c, s = p[-6], p[-5], p[-4], p[-3], p[-2]
    if c != "teacher":
        R[(d, ds, reg, c, s)] = json.load(open(f))["test_macro_f1"]
for v in ["pt_unif", "rank_mean", "rank_unif", "single", "ls0.75"]:
    x, per = [], {}
    for k, a in R.items():
        if k[3] != v:
            continue
        b = R.get(k[:3] + ("slate", k[4]))
        if b is None:
            continue
        x.append(a - b)
        per.setdefault(k[1], []).append(a - b)
        per.setdefault(k[2], []).append(a - b)
    x = np.array(x)
    if len(x) < 2:
        print(v, "n =", len(x)); continue
    se = x.std(ddof=1) / np.sqrt(len(x))
    print(f"{v:10s} - SLATE: {x.mean():+.4f} [{x.mean() - 1.96 * se:+.4f}, {x.mean() + 1.96 * se:+.4f}] "
          f"above {(x > 0).sum()}/{len(x)} | " +
          " ".join(f"{k} {np.mean(w):+.3f}" for k, w in sorted(per.items())))
# rank variants against the per-text mass with uniform rest (same rest, only the value of q_y differs)
for v in ["rank_mean", "rank_unif"]:
    x = np.array([R[k] - R[k[:3] + ("pt_unif", k[4])] for k in R if k[3] == v and k[:3] + ("pt_unif", k[4]) in R])
    if len(x) > 1:
        se = x.std(ddof=1) / np.sqrt(len(x))
        print(f"{v:10s} - pt_unif: {x.mean():+.4f} [{x.mean() - 1.96 * se:+.4f}, {x.mean() + 1.96 * se:+.4f}] "
              f"above {(x > 0).sum()}/{len(x)}")
