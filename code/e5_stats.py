"""E5 paired statistics: SLATE minus each baseline on test macro-F1, paired by (draw, dataset, regime, seed).
Usage: python code/e5_stats.py <results dir>   (reads <results>/e5/d*/<ds>/<reg>/<cond>/s*/result.json)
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
cells = sorted({k[:3] for k in R})
for base in ["real_steps", "ls0.75", "hard"]:
    diffs, per = [], {}
    for cl in cells:
        for s in [f"s{i}" for i in range(1, 6)]:
            a, b = R.get(cl + ("slate", s)), R.get(cl + (base, s))
            if a is None or b is None:
                continue
            diffs.append(a - b)
            per.setdefault(cl[1], []).append(a - b)
            per.setdefault(cl[0], []).append(a - b)
    x = np.array(diffs)
    if len(x) < 2:
        continue
    se = x.std(ddof=1) / np.sqrt(len(x))
    print(f"SLATE - {base}: {x.mean():+.4f} [{x.mean() - 1.96 * se:+.4f}, {x.mean() + 1.96 * se:+.4f}] "
          f"wins {(x > 0).sum()}/{len(x)} | " +
          " ".join(f"{k} {np.mean(v):+.3f}({int((np.array(v) > 0).sum())}/{len(v)})" for k, v in sorted(per.items())))
print("cells with slate results:", len({k[:3] for k in R if k[3] == "slate"}), "of 18")
