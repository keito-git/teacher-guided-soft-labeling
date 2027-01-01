"""Review 4, item 3 (2026-12-24): does the disagreement between the intended label and the matched-update teacher on the
generated texts of a class predict how much the teacher mixture (c8 tsteps_mix0.75) gains over smoothing (c8 pool_ls0.9,
c4 multi3_ls0.75) in that class? Unit = dataset x size x class; per-class test F1 averaged over seeds 1-10."""
import glob, numpy as np, pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import f1_score
rows = []
for ds in ["isear", "envent", "goemo_ekman"]:
    test = pd.read_csv(f"data/{ds}/test.csv"); y = test.label.values
    for reg in ["r25", "r50", "low"]:
        g = pd.read_csv(f"results/s24/{ds}/{reg}/gen/tsteps_soft.csv")
        pc = [c for c in g if c.startswith("p_")]; labs = [c[2:] for c in pc]
        P = g[pc].to_numpy(); arg = np.array(labs)[P.argmax(1)]
        py = P[np.arange(len(g)), [labs.index(t) for t in g.target]]
        F = {}
        for c, p in {"new": "c8/{}/{}/tsteps_mix0.75", "ls0.9": "c8/{}/{}/pool_ls0.9", "ls0.75": "c4/{}/{}/multi3_ls0.75", "steps": "c6/{}/{}/real_steps"}.items():
            F[c] = np.mean([f1_score(y, np.array(labs)[np.load(f).argmax(1)], labels=labs, average=None, zero_division=0)
                            for f in glob.glob(f"results/{p.format(ds, reg)}/s*/p_test.npy") if not f.endswith("/s0/p_test.npy")], 0)
        for i, l in enumerate(labs):
            m = g.target.values == l
            rows.append(dict(ds=ds, reg=reg, cls=l, dis=float((arg[m] != l).mean()), conf=float(py[m].mean()),
                             inflow=float((arg[~m] == l).mean()), g9=F["new"][i] - F["ls0.9"][i], g75=F["new"][i] - F["ls0.75"][i],
                             ls_vs_steps=F["ls0.9"][i] - F["steps"][i]))
d = pd.DataFrame(rows); d.to_csv("results/s25/disagree_gain.csv", index=False)
print(d.groupby("ds")[["dis", "conf", "g9", "g75", "ls_vs_steps"]].mean().round(3))
for x in ["dis", "conf", "inflow"]:
    for t in ["g9", "g75"]:
        r, p = spearmanr(d[x], d[t]); r2, p2 = pearsonr(d[x], d[t])
        print(f"all cells {x:6s} vs {t}: spearman {r:+.2f} (p={p:.3f}) pearson {r2:+.2f} (n={len(d)})")
        within = [spearmanr(s[x], s[t])[0] for _, s in d.groupby("ds")]
        print(f"   within dataset spearman: " + " ".join(f"{v:+.2f}" for v in within))
r, p = spearmanr(d["ls_vs_steps"], d["g9"]); print(f"harm of smoothing vs steps -> teacher gain: spearman {r:+.2f} p={p:.3f}")
print("DONE_DG")
