"""KBS external review (2026-12-27): robustness of the class-level link between the harm of generated texts and
the teacher gain (Figure 4). Same split-run design as code/harm_split.py (no run on both axes), plus:
  R1 the same smoothing strength on both axes (harm = ls0.75 - real_steps; gain = SLATE - ls0.75),
  R2 partial Spearman controlling for the real-only class F1,
  R3 ranks within each dataset x size cell (removes dataset and size effects),
  R4 without GoEmotions-Ekman,
  R5 recovery: in the harmful classes, is SLATE above real-only training (matched updates)?
  R6 dependence: the 81 points are 27 classes x 3 sizes, so CIs come from a bootstrap over the 27 classes,
     and p-values from permuting classes within each dataset (sizes of a class move together).
Run from the project root: python code/harm_robust.py"""
import glob

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import f1_score

P = {"new": "c8/{}/{}/tsteps_mix0.75", "ls0.9": "c8/{}/{}/pool_ls0.9", "ls0.75": "c4/{}/{}/multi3_ls0.75",
     "steps": "c6/{}/{}/real_steps"}
A, B = [1, 2, 3, 4, 5], [6, 7, 8, 9, 10]
rows = []
for ds in ["isear", "envent", "goemo_ekman"]:
    y = pd.read_csv(f"data/{ds}/test.csv").label.values
    labs = sorted(pd.read_csv(f"data/{ds}/train_r25.csv").label.unique())
    for reg in ["r25", "r50", "low"]:
        F = {c: {int(f.split("/")[-2][1:]): f1_score(y, np.array(labs)[np.load(f).argmax(1)], labels=labs,
                                                       average=None, zero_division=0)
                 for f in glob.glob(f"results/{p.format(ds, reg)}/s*/p_test.npy")} for c, p in P.items()}
        m = lambda c, ss: np.mean([F[c][s] for s in ss], 0)
        for i, l in enumerate(labs):
            r = dict(ds=ds, reg=reg, cls=l)
            for h, g in (("A", "B"), ("B", "A")):
                S, T = (A, B) if h == "A" else (B, A)
                r[f"harm9_{h}"] = (m("ls0.9", S) - m("steps", S))[i]
                r[f"harm75_{h}"] = (m("ls0.75", S) - m("steps", S))[i]
                r[f"real_{h}"] = m("steps", S)[i]
                r[f"gain_{g}"] = (m("new", T) - m("ls0.75", T))[i]
                r[f"newreal_{g}"] = (m("new", T) - m("steps", T))[i]
            rows.append(r)
d = pd.DataFrame(rows)
d["key"] = d.ds + "/" + d.cls


def partial_spearman(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)
    return np.corrcoef(res(rx), res(ry))[0, 1]


def within_cell(x, y, cell):
    rx = pd.Series(x).groupby(cell.values).rank(pct=True).values
    ry = pd.Series(y).groupby(cell.values).rank(pct=True).values
    return np.corrcoef(rx, ry)[0, 1]


def stat(df, kind, hx):
    out = []
    for h, g in (("A", "B"), ("B", "A")):
        x, y = df[f"{hx}_{h}"].values, df[f"gain_{g}"].values
        if kind == "plain":
            out.append(spearmanr(x, y)[0])
        elif kind == "partial_real":
            out.append(partial_spearman(x, y, df[f"real_{h}"].values))
        elif kind == "within_cell":
            out.append(within_cell(x, y, df.ds + df.reg))
    return float(np.mean(out))  # mean of the two split directions


rng = np.random.default_rng(0)


def boot_ci(df, kind, hx, n=2000):
    keys = df.key.unique()
    vals = []
    for _ in range(n):
        ks = rng.choice(keys, len(keys), replace=True)
        b = pd.concat([df[df.key == k] for k in ks], ignore_index=True)
        try:
            vals.append(stat(b, kind, hx))
        except Exception:
            pass
    return np.nanpercentile(vals, [2.5, 97.5])


def perm_p(df, kind, hx, n=2000):
    """Permute the gain columns between classes of the same dataset, keeping each class's three sizes together."""
    obs = stat(df, kind, hx)
    cnt = 0
    for _ in range(n):
        q = df.copy()
        for ds, sub in df.groupby("ds"):
            cls = sub.cls.unique()
            mp = dict(zip(cls, rng.permutation(cls)))
            for g in ("gain_A", "gain_B"):
                src = sub.set_index(["reg", "cls"])[g]
                q.loc[sub.index, g] = [src[(r, mp[c])] for r, c in zip(sub.reg, sub.cls)]
        cnt += stat(q, kind, hx) <= obs
    return (cnt + 1) / (n + 1)


print(f"n points {len(d)}, classes {d.key.nunique()}")
for label, df in (("all", d), ("no GoEmotions", d[d.ds != "goemo_ekman"])):
    for hx in ("harm9", "harm75"):
        for kind in ("plain", "partial_real", "within_cell"):
            s = stat(df, kind, hx)
            lo, hi = boot_ci(df, kind, hx, n=1000)
            p = perm_p(df, kind, hx, n=1000)
            print(f"[{label:13s}] harm={hx:6s} {kind:12s} rho {s:+.2f} class-bootstrap 95% [{lo:+.2f}, {hi:+.2f}] "
                  f"within-dataset class permutation p={p:.4f}")
for hx in ("harm9", "harm75"):
    d["harm"] = (d[f"{hx}_A"] + d[f"{hx}_B"]) / 2
    d["gain"] = (d.gain_A + d.gain_B) / 2
    d["newreal"] = (d.newreal_A + d.newreal_B) / 2
    h = d[d.harm < 0]
    print(f"R5 harm={hx}: {len(h)} harmful points ({h.key.nunique()} classes; by dataset {h.groupby('ds').size().to_dict()}); "
          f"mean teacher gain {h.gain.mean():+.4f} vs {d[d.harm >= 0].gain.mean():+.4f} elsewhere; "
          f"SLATE above real-only in {(h.newreal > 0).sum()}/{len(h)}; mean SLATE-real {h.newreal.mean():+.4f} "
          f"(smoothing-real {h.harm.mean():+.4f})")
d.to_csv("results/s25/harm_robust.csv", index=False)
print("DONE_HR")
