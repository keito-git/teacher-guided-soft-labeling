"""KBS external review 2 (2026-12-31): recovery in harmful classes with disjoint seeds, and transfer to new draws.
  S1 split recovery: select harmful points (smoothing below real-only, harm9 = pool_ls0.9 - real_steps < 0) on seeds
     1-5, then measure SLATE - real_steps, ls0.75 - real_steps, ls0.9 - real_steps and SLATE - ls0.75 on seeds 6-10
     only (and the reverse split). Same runs as code/harm_robust.py (R5 there averaged both halves for selection and
     evaluation).
  S2 transfer: points harmful on the original draw (all seeds 1-10) are compared, on the two E5 draws (seeds 1-5),
     with the other points: SLATE - ls0.75, SLATE - real_steps, ls0.75 - real_steps. Nothing on the E5 draws is
     used for the selection.
Unit = dataset x size x class (81 points). Usage: python code/harm_recovery_split.py <results dir> <e5 dir> <data dir>
"""
import glob
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

RES, E5, DATA = sys.argv[1:4]
P = {"new": "c8/{}/{}/tsteps_mix0.75", "ls0.9": "c8/{}/{}/pool_ls0.9", "ls0.75": "c4/{}/{}/multi3_ls0.75",
     "steps": "c6/{}/{}/real_steps"}
Q = {"new": "slate", "ls0.75": "ls0.75", "steps": "real_steps"}
A, B = [1, 2, 3, 4, 5], [6, 7, 8, 9, 10]


def per_class(files, y, labs):
    return {f.split("/")[-2]: f1_score(y, np.array(labs)[np.load(f).argmax(1)], labels=labs, average=None,
                                       zero_division=0) for f in files}


rows = []
for ds in ["isear", "envent", "goemo_ekman"]:
    y = pd.read_csv(f"{DATA}/{ds}/test.csv").label.values
    labs = sorted(pd.read_csv(f"{DATA}/{ds}/train_r25.csv").label.unique())
    for reg in ["r25", "r50", "low"]:
        F = {c: per_class(glob.glob(f"{RES}/{p.format(ds, reg)}/s*/p_test.npy"), y, labs) for c, p in P.items()}
        m = lambda c, ss: np.mean([F[c][f"s{s}"] for s in ss], 0)
        G = {}
        for c, q in Q.items():  # key by draw and seed
            G[c] = {}
            for f in glob.glob(f"{E5}/d*/{ds}/{reg}/{q}/s*/p_test.npy"):
                G[c][f.split("/")[-6] + f.split("/")[-2]] = f1_score(
                    y, np.array(labs)[np.load(f).argmax(1)], labels=labs, average=None, zero_division=0)
        keys = sorted(set.intersection(*[set(v) for v in G.values()]))
        e = lambda c: np.mean([G[c][k] for k in keys], 0)
        for i, l in enumerate(labs):
            r = dict(ds=ds, reg=reg, cls=l, n_e5=len(keys))
            for h, S, T in (("A", A, B), ("B", B, A)):
                r[f"harm9_{h}"] = (m("ls0.9", S) - m("steps", S))[i]
                r[f"newreal_eval{h}"] = (m("new", T) - m("steps", T))[i]
                r[f"ls75real_eval{h}"] = (m("ls0.75", T) - m("steps", T))[i]
                r[f"ls9real_eval{h}"] = (m("ls0.9", T) - m("steps", T))[i]
                r[f"gain_eval{h}"] = (m("new", T) - m("ls0.75", T))[i]
            r["harm9_all"] = (m("ls0.9", A + B) - m("steps", A + B))[i]
            r["e5_gain"] = (e("new") - e("ls0.75"))[i]
            r["e5_newreal"] = (e("new") - e("steps"))[i]
            r["e5_lsreal"] = (e("ls0.75") - e("steps"))[i]
            rows.append(r)
d = pd.DataFrame(rows)
print("S1 split recovery (selection seeds -> disjoint evaluation seeds)")
for h in ("A", "B"):
    s = d[d[f"harm9_{h}"] < 0]
    o = d[d[f"harm9_{h}"] >= 0]
    print(f"  select on {'1-5' if h == 'A' else '6-10'}: {len(s)} harmful points ({s.ds.value_counts().to_dict()}); "
          f"on the other seeds SLATE > real-only at {(s[f'newreal_eval{h}'] > 0).sum()}/{len(s)}, "
          f"SLATE-real {s[f'newreal_eval{h}'].mean():+.4f}, ls0.9-real {s[f'ls9real_eval{h}'].mean():+.4f}, "
          f"ls0.75-real {s[f'ls75real_eval{h}'].mean():+.4f}, SLATE-ls0.75 {s[f'gain_eval{h}'].mean():+.4f} "
          f"(other points {o[f'gain_eval{h}'].mean():+.4f})")
s, o = d[d.harm9_all < 0], d[d.harm9_all >= 0]
print(f"S2 transfer to E5 draws (n per point = {d.n_e5.min()}-{d.n_e5.max()} draw-seed pairs): "
      f"{len(s)} points harmful on the original draw ({s.ds.value_counts().to_dict()})")
for c in ("e5_gain", "e5_newreal", "e5_lsreal"):
    print(f"  {c}: harmful {s[c].mean():+.4f} (positive {(s[c] > 0).sum()}/{len(s)}) vs other {o[c].mean():+.4f}")
for ds_, g in s.groupby("ds"):
    print(f"  {ds_}: e5_gain {g.e5_gain.mean():+.4f}, e5_newreal {g.e5_newreal.mean():+.4f}, e5_lsreal {g.e5_lsreal.mean():+.4f}")
from scipy.stats import spearmanr
print("  Spearman(original harm9_all, E5 teacher gain) over 81 points: %+.2f" % spearmanr(d.harm9_all, d.e5_gain)[0])
print("  Spearman(E5 ls0.75-real, E5 teacher gain): %+.2f (same seeds, descriptive only)" % spearmanr(d.e5_lsreal, d.e5_gain)[0])
d.to_csv(f"{RES}/s25/harm_recovery_split.csv", index=False)
print("DONE")
