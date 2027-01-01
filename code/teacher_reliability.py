"""KBS external review (2026-12-27): per-class reliability of the matched-update teachers and the class-level gain.
For each dataset x size x class, from the mean of the three s24 teachers:
  dev_prec / dev_rec / dev_f1 : teacher precision, recall, F1 of the class on the development set (real labels),
  dev_conf                    : mean teacher probability of the class on dev texts predicted as that class,
  overconf = dev_conf - dev_prec (confidence minus how often such predictions are right),
  gen_conf                    : mean p_T(y|x) on the pooled generated texts with intended label y.
Each is related to the teacher gain (SLATE - LS0.75, test, seeds 1-10) from results/s25/harm_robust.csv,
with Spearman over the 81 points and ranks within each dataset x size cell.
Run from the project root after code/harm_robust.py."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

h = pd.read_csv("results/s25/harm_robust.csv")
h["gain"] = (h.gain_A + h.gain_B) / 2
h["harm75"] = (h.harm75_A + h.harm75_B) / 2
rows = []
for ds in ["isear", "envent", "goemo_ekman"]:
    dev = pd.read_csv(f"data/{ds}/dev.csv").label.values
    for reg in ["r25", "r50", "low"]:
        labs = sorted(pd.read_csv(f"data/{ds}/train_{reg}.csv").label.unique())
        P = np.mean([np.load(f"results/s24/{ds}/{reg}/teacher/s{s}/p_dev.npy") for s in range(3)], 0)
        pred = np.array(labs)[P.argmax(1)]
        soft = pd.read_csv(f"results/s24/{ds}/{reg}/gen/tsteps_soft.csv")
        for i, l in enumerate(labs):
            tp = ((pred == l) & (dev == l)).sum()
            prec = tp / max((pred == l).sum(), 1)
            rec = tp / max((dev == l).sum(), 1)
            conf = P[pred == l, i].mean() if (pred == l).any() else np.nan
            g = soft[soft.target == l]
            rows.append(dict(ds=ds, reg=reg, cls=l, dev_prec=prec, dev_rec=rec,
                             dev_f1=2 * prec * rec / max(prec + rec, 1e-12), dev_conf=conf, overconf=conf - prec,
                             gen_conf=g[f"p_{l}"].mean(), n_gen=len(g)))
t = pd.DataFrame(rows).merge(h[["ds", "reg", "cls", "gain", "harm75"]], on=["ds", "reg", "cls"])
cell = t.ds + t.reg
for c in ["dev_prec", "dev_rec", "dev_f1", "dev_conf", "overconf", "gen_conf", "harm75"]:
    r = spearmanr(t[c], t.gain, nan_policy="omit")[0]
    rx = t[c].groupby(cell).rank(pct=True); ry = t.gain.groupby(cell).rank(pct=True)
    print(f"{c:9s} vs teacher gain: spearman {r:+.2f}; within dataset x size {np.corrcoef(rx, ry)[0, 1]:+.2f}; "
          f"mean {t[c].mean():.3f}")
t.to_csv("results/s25/teacher_reliability.csv", index=False)
print("DONE_TR")
