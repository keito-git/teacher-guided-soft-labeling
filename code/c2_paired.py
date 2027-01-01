"""C2 analysis: per-seed paired differences of uniform_mix0.75 vs. each condition, per dataset x regime.

low regime: comparison conditions from results/c1, method from results/c2/<ds>/low.
r25/r50: all conditions from results/c2/<ds>/<reg>.
Reports means, mean difference, 95% t-interval, wins and a two-sided sign test (dev and test macro-F1).
Usage: python code/c2_paired.py
"""
import glob
import json
import os

import numpy as np
from scipy import stats

METHOD = "uniform_mix0.75"


def load():
    r = {}
    for f in glob.glob("results/c1/*/*/s*/result.json"):
        ds, cond, s = f.split(os.sep)[-4:-1]
        j = json.load(open(f))
        r[(ds, "low", cond, int(s[1:]))] = (j["dev_macro_f1"], j["test_macro_f1"])
    for f in glob.glob("results/c2/*/*/*/s*/result.json"):
        ds, reg, cond, s = f.split(os.sep)[-5:-1]
        j = json.load(open(f))
        r[(ds, reg, cond, int(s[1:]))] = (j["dev_macro_f1"], j["test_macro_f1"])
    return r


def main():
    r = load()
    for ds in sorted({k[0] for k in r}):
        for reg in ("r25", "r50", "low"):
            ms = [k[3] for k in r if k[:3] == (ds, reg, METHOD)]
            if not ms:
                continue
            mm = np.mean([r[(ds, reg, METHOD, s)] for s in ms], axis=0)
            print(f"== {ds} {reg}  {METHOD} n={len(ms)} mean dev {mm[0]:.3f} test {mm[1]:.3f}")
            for cond in sorted({k[2] for k in r if k[:2] == (ds, reg)} - {METHOD}):
                seeds = sorted(s for s in ms if (ds, reg, cond, s) in r)
                cm = np.mean([r[(ds, reg, cond, s)] for s in seeds], axis=0) if seeds else (np.nan, np.nan)
                out = [f"  {cond:16s} n={len(seeds)} mean {cm[0]:.3f}/{cm[1]:.3f}"]
                for m, name in ((0, "dev"), (1, "test")):
                    d = np.array([r[(ds, reg, METHOD, s)][m] - r[(ds, reg, cond, s)][m] for s in seeds])
                    if len(d) < 2:
                        out.append(f"{name} -"); continue
                    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
                    pos, neg = int((d > 0).sum()), int((d < 0).sum())
                    p = stats.binomtest(pos, pos + neg).pvalue if pos + neg else 1.0
                    out.append(f"{name} {d.mean():+.3f} [{d.mean() - h:+.3f},{d.mean() + h:+.3f}] {pos}/{len(d)} p={p:.3f}")
                print("  ".join(out))


if __name__ == "__main__":
    main()
