"""Review-v2 item 4: descriptive analysis of generation-intent vs. teacher disagreement on generated texts.

For each dataset x regime, reads the teacher-labeled generated set (uniform_soft.csv: target + p_<label>)
and reports agreement rate, teacher confidence, entropy, teacher prob of the target, and top confused pairs.
Usage: python code/r1_disagreement.py > results/r1_disagreement.txt
"""
import collections

import numpy as np
import pandas as pd

for ds in ["isear", "envent", "goemo_ekman"]:
    for reg in ["r25", "r50", "low"]:
        f = f"results/s1/{ds}/gen/uniform_soft.csv" if reg == "low" else f"results/s10/{ds}/{reg}/gen/uniform_soft.csv"
        t = pd.read_csv(f)
        pc = [c for c in t if c.startswith("p_")]
        labels = [c[2:] for c in pc]
        P = t[pc].to_numpy()
        tgt = np.array([labels.index(x) for x in t.target])
        am = P.argmax(1)
        agree = am == tgt
        conf = P.max(1)
        ent = -(P * np.log(np.clip(P, 1e-12, 1))).sum(1) / np.log(len(labels))
        pt = P[np.arange(len(P)), tgt]
        pairs = collections.Counter((labels[a], labels[b]) for a, b, g in zip(tgt, am, agree) if not g)
        print(f"== {ds} {reg} n={len(t)} K={len(labels)} agree={agree.mean():.3f}")
        for name, m in (("agree", agree), ("disagree", ~agree)):
            print(f"  {name:8s} n={m.sum():4d} conf={conf[m].mean():.3f} normH={ent[m].mean():.3f} p_target={pt[m].mean():.3f}")
        q = np.quantile(conf[~agree], [0.25, 0.5, 0.75])
        print(f"  disagree conf quartiles {q.round(3).tolist()}  share(conf>=.7)={np.mean(conf[~agree] >= .7):.3f}")
        print("  top intent->teacher:", ", ".join(f"{a}->{b}:{c}" for (a, b), c in pairs.most_common(5)))
