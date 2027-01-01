"""Review 4 check (2026-12-24): is the teacher gain larger in classes where generated texts with smoothing do not help?
Split-run test so that no run enters both sides: harm = ls0.9 - real_steps on seeds 1-5; gain = SLATE - ls0.75 on
seeds 6-10 (and the reverse split). Unit = dataset x size x class (n = 81)."""
import glob, numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import f1_score
P = {"new": "c8/{}/{}/tsteps_mix0.75", "ls0.9": "c8/{}/{}/pool_ls0.9", "ls0.75": "c4/{}/{}/multi3_ls0.75", "steps": "c6/{}/{}/real_steps"}
rows = []
for ds in ["isear", "envent", "goemo_ekman"]:
    y = pd.read_csv(f"data/{ds}/test.csv").label.values
    labs = sorted(pd.read_csv(f"data/{ds}/train_r25.csv").label.unique())
    for reg in ["r25", "r50", "low"]:
        F = {c: {int(f.split("/")[-2][1:]): f1_score(y, np.array(labs)[np.load(f).argmax(1)], labels=labs, average=None, zero_division=0)
                 for f in glob.glob(f"results/{p.format(ds, reg)}/s*/p_test.npy")} for c, p in P.items()}
        m = lambda c, ss: np.mean([F[c][s] for s in ss], 0)
        A, B = [1, 2, 3, 4, 5], [6, 7, 8, 9, 10]
        for i, l in enumerate(labs):
            rows.append(dict(ds=ds, reg=reg, cls=l,
                             harmA=(m("ls0.9", A) - m("steps", A))[i], gainB=(m("new", B) - m("ls0.75", B))[i],
                             harmB=(m("ls0.9", B) - m("steps", B))[i], gainA=(m("new", A) - m("ls0.75", A))[i]))
d = pd.DataFrame(rows)
for h, g in [("harmA", "gainB"), ("harmB", "gainA")]:
    r, p = spearmanr(d[h], d[g]); print(f"{h} vs {g}: spearman {r:+.2f} p={p:.4f} n={len(d)}; within ds " +
          " ".join(f"{k}:{spearmanr(s[h], s[g])[0]:+.2f}" for k, s in d.groupby('ds')))
d["harm"] = (d.harmA + d.harmB) / 2; d["gain"] = (d.gainA + d.gainB) / 2
print("classes where smoothing pool is below real-only (harm<0):", int((d.harm < 0).sum()), "of", len(d))
print(" mean teacher gain there %.4f, elsewhere %.4f" % (d.gain[d.harm < 0].mean(), d.gain[d.harm >= 0].mean()))
print(d[d.harm < 0].groupby("ds").size())
d.to_csv("results/s25/harm_split.csv", index=False); print("DONE_HS")
