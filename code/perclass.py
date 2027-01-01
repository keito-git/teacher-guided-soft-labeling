"""Per-class test F1 of SLATE (c8 tsteps_mix0.75) vs pool ls0.9 (c8) and ls0.75 (c4), paired over seeds 1-10 and sizes.
GoEmotions-Ekman also without the neutral class (macro-F1 over the six emotions)."""
import glob, numpy as np, pandas as pd
from sklearn.metrics import f1_score
for ds in ["isear", "envent", "goemo_ekman"]:
    test = pd.read_csv(f"data/{ds}/test.csv"); labs = sorted(pd.read_csv(f"data/{ds}/train_r25.csv").label.unique())
    y = test.label.values
    R = {}
    for c, p in {"new": "c8/{}/*/tsteps_mix0.75", "ls0.9": "c8/{}/*/pool_ls0.9", "ls0.75": "c4/{}/*/multi3_ls0.75", "steps": "c6/{}/*/real_steps"}.items():
        for f in glob.glob(f"results/{p.format(ds)}/s*/p_test.npy"):
            pp = f.split("/"); s = int(pp[-2][1:])
            if s: R.setdefault(c, {})[(pp[2], s)] = np.array(labs)[np.load(f).argmax(1)]
    keys = sorted(set.intersection(*[set(v) for v in R.values()]))
    print(f"== {ds} pairs {len(keys)}")
    for b in ["ls0.9", "ls0.75", "steps"]:
        d = np.array([f1_score(y, R["new"][k], labels=labs, average=None, zero_division=0) - f1_score(y, R[b][k], labels=labs, average=None, zero_division=0) for k in keys])
        print(f" new-{b:6s} " + " ".join(f"{l[:7]}:{v:+.3f}" for l, v in zip(labs, d.mean(0))))
    if "neutral" in labs:
        emo = [l for l in labs if l != "neutral"]
        for b in ["ls0.9", "ls0.75"]:
            d = np.array([f1_score(y, R["new"][k], labels=emo, average="macro", zero_division=0) - f1_score(y, R[b][k], labels=emo, average="macro", zero_division=0) for k in keys])
            m = y != "neutral"
            d2 = np.array([f1_score(y[m], R["new"][k][m], labels=emo, average="macro", zero_division=0) - f1_score(y[m], R[b][k][m], labels=emo, average="macro", zero_division=0) for k in keys])
            print(f" no-neutral new-{b}: macroF1 over 6 emotions {d.mean():+.4f} wins {(d>0).sum()}/{len(d)}; neutral texts removed {d2.mean():+.4f}")
        for c in ["new", "ls0.9", "ls0.75"]:
            print(f"  {c} share predicted neutral {np.mean([(R[c][k]=='neutral').mean() for k in keys]):.3f} (true {(y=='neutral').mean():.3f})")
print("DONE_PC")
