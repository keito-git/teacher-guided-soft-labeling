"""Score existing crowd-enVent test predictions against writer labels and reader-majority labels (texts with validation)."""
import glob, json, numpy as np, pandas as pd
from sklearn.metrics import f1_score
v = pd.read_csv("data/raw_envent/crowd-enVent_validation.tsv", sep="\t")
g = pd.read_csv("data/raw_envent/crowd-enVent_generation.tsv", sep="\t")
test = pd.read_csv("data/envent/test.csv")
labs = sorted(pd.read_csv("data/envent/train_r25.csv").label.unique())
print("labels", labs)
print("reader labels", sorted(v.emotion.unique()))
t2id = dict(zip(g.generated_text, g.text_id))
maj = v.groupby("text_id").emotion.agg(lambda s: s.value_counts().index[0])
norm = {"noemo": "no-emotion"}
idx, rl = [], []
for i, t in enumerate(test.text):
    tid = t2id.get(t)
    if tid in maj.index:
        idx.append(i); rl.append(norm.get(maj[tid], maj[tid]))
idx = np.array(idx); print("test texts with reader labels", len(idx))
wl = test.label.values[idx]; rl = np.array(rl)
print("reader==writer on these", (wl == rl).mean())
conds = {"steps": "c6/envent/*/real_steps", "ls0.75": "c4/envent/*/multi3_ls0.75", "old": "c4/envent/*/multi3_mix0.75",
         "ls0.9": "c8/envent/*/pool_ls0.9", "new": "c8/envent/*/tsteps_mix0.75"}
out = {}
for c, p in conds.items():
    for f in glob.glob(f"results/{p}/s*/p_test.npy"):
        parts = f.split("/"); s = int(parts[-2][1:])
        if s == 0: continue
        pr = np.load(f)[idx].argmax(1); pred = np.array(labs)[pr]
        out.setdefault(c, {})[(parts[2], s)] = (f1_score(wl, pred, labels=labs, average="macro", zero_division=0),
                                               f1_score(rl, pred, labels=labs, average="macro", zero_division=0),
                                               (pred == wl).mean(), (pred == rl).mean())
common = set.intersection(*[set(d) for d in out.values()])
print("pairs", len(common))
for c in conds:
    a = np.array([out[c][k] for k in sorted(common)])
    print(f"{c:7s} writerF1 {a[:,0].mean():.4f} readerF1 {a[:,1].mean():.4f} writerAcc {a[:,2].mean():.4f} readerAcc {a[:,3].mean():.4f}")
for b in ["steps", "ls0.75", "ls0.9", "old"]:
    for j, n in [(0, "writerF1"), (1, "readerF1"), (2, "writerAcc"), (3, "readerAcc")]:
        d = np.array([out["new"][k][j] - out[b][k][j] for k in sorted(common)])
        print(f"new-{b:6s} {n:9s} {d.mean():+.4f} [{d.mean()-1.96*d.std(ddof=1)/np.sqrt(len(d)):+.4f},{d.mean()+1.96*d.std(ddof=1)/np.sqrt(len(d)):+.4f}] wins {(d>0).sum()}/{len(d)}")
