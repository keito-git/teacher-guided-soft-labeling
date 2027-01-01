"""C1 analysis: per-seed paired differences (method = uniform_soft vs. each condition).

Reports mean difference, 95% t-interval and a two-sided sign test, for dev and test macro-F1,
using only seeds present for both conditions.
Usage: python code/c1_paired.py [--root results/c1]
"""
import argparse
import glob
import json
import os

import numpy as np
from scipy import stats

METHOD = "uniform_soft"


def load(root):
    r = {}
    for f in glob.glob(f"{root}/*/*/s*/result.json"):
        ds, cond, s = f.split(os.sep)[-4:-1]
        j = json.load(open(f))
        r[(ds, cond, int(s[1:]))] = (j["dev_macro_f1"], j["test_macro_f1"])
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/c1")
    a = ap.parse_args()
    r = load(a.root)
    for ds in sorted({k[0] for k in r}):
        print(f"== {ds}")
        for cond in sorted({k[1] for k in r if k[0] == ds} - {METHOD}):
            seeds = sorted(s for (d, c, s) in r if d == ds and c == cond and (ds, METHOD, s) in r)
            out = [f"{cond:13s} n={len(seeds)}"]
            for m, name in ((0, "dev"), (1, "test")):
                d = np.array([r[(ds, METHOD, s)][m] - r[(ds, cond, s)][m] for s in seeds])
                if len(d) < 2:
                    out.append(f"{name} -"); continue
                h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
                pos, neg = int((d > 0).sum()), int((d < 0).sum())
                p = stats.binomtest(pos, pos + neg).pvalue if pos + neg else 1.0
                out.append(f"{name} {d.mean():+.3f} [{d.mean() - h:+.3f},{d.mean() + h:+.3f}] {pos}/{len(d)} p={p:.3f}")
            print("  ".join(out))


if __name__ == "__main__":
    main()
