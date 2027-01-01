"""E3 selection on the tuning seed: calibrated-teacher mixture vs SLATE (s24 tsteps_mix0.75/s0) on development half B
(the half not used for calibration), and on the whole development set. Run from the project root."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

rows = []
for ds in ["isear", "envent", "goemo_ekman"]:
    y = pd.read_csv(f"data/{ds}/dev.csv").label.values
    for reg in ["r25", "r50", "low"]:
        labs = sorted(pd.read_csv(f"data/{ds}/train_{reg}.csv").label.unique())
        hb = ~np.load(f"results/e3/{ds}/{reg}/gen/dev_half_a.npy")
        r = dict(ds=ds, reg=reg)
        for c, f in (("slate", f"results/s24/{ds}/{reg}/tsteps_mix0.75/s0/p_dev.npy"),
                     ("calib", f"results/e3/{ds}/{reg}/calib_mix0.75/s0/p_dev.npy")):
            try:
                pr = np.array(labs)[np.load(f).argmax(1)]
            except FileNotFoundError:
                pr = None
            r[f"{c}_B"] = f1_score(y[hb], pr[hb], labels=labs, average="macro", zero_division=0) if pr is not None else np.nan
            r[f"{c}_all"] = f1_score(y, pr, labels=labs, average="macro", zero_division=0) if pr is not None else np.nan
        rows.append(r)
d = pd.DataFrame(rows).dropna()
for part in ("B", "all"):
    x = d[f"calib_{part}"] - d[f"slate_{part}"]
    print(f"dev {part}: calib - SLATE {x.mean():+.4f} wins {(x > 0).sum()}/{len(x)}  per cell " +
          " ".join(f"{a[:4]}-{b}:{v:+.3f}" for a, b, v in zip(d.ds, d.reg, x)))
print("DONE_E3")
