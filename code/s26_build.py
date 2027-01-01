"""s26 (2026-12-24, external review 4, item 3): agreement-dependent mixing weight with the matched-update teacher.
alpha = 0.5 when the teacher's top class is the intended label (keep more of the prompt), alpha = 0.9 when it is not
(follow the teacher). The rule is fixed in advance; it is checked on seed-0 development data before seeds 1-3.
Usage: python code/s26_build.py <ds> <reg>  -> results/s25/<ds>/<reg>/gen/tsteps_agree.csv"""
import sys
import numpy as np
import pandas as pd
ds, reg = sys.argv[1:3]
g = pd.read_csv(f"results/s24/{ds}/{reg}/gen/tsteps_soft.csv")
pc = [c for c in g if c.startswith("p_")]; labs = [c[2:] for c in pc]
P = g[pc].to_numpy(); E = np.eye(len(labs))[[labs.index(t) for t in g.target]]
agree = P.argmax(1) == E.argmax(1)
a = np.where(agree, 0.5, 0.9)[:, None]
o = g[["text", "target"]].copy(); o[pc] = a * P + (1 - a) * E
o.to_csv(f"results/s25/{ds}/{reg}/gen/tsteps_agree.csv", index=False)
print(ds, reg, "agree", round(float(agree.mean()), 3), "mean alpha", round(float(a.mean()), 3))
