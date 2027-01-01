"""s25 reader analysis (2026-12-24): crowd-enVent students scored against the writer (prompted) label and the reader
plurality label on the same 834 texts (data/envent_reader/reader.csv; ties excluded for the reader label).
Also the mean probability given to the reader votes (soft agreement). Paired over seeds 1-10 and the three sizes.
Usage: python code/s25_reader_analyze.py"""
import glob, json, numpy as np, pandas as pd
from sklearn.metrics import f1_score
rd = pd.read_csv("data/envent_reader/reader.csv")
labs = json.load(open(glob.glob("results/s25r/envent/*/*/s*/result.json")[0]))["labels"]
W = rd.writer.values; R = rd.reader.values; nt = rd.tie.values == 0
V = rd[[f"v_{l}" for l in labs]].to_numpy()
agree = W == R
CONDS = ["real_steps", "tsteps_hard", "multi3_ls0.75", "pool_ls0.9", "multi3_mix0.75", "tsteps_mix0.25", "tsteps_mix0.5",
         "tsteps_mix0.75", "tsteps_soft"]
S = {}
for c in CONDS:
    for f in glob.glob(f"results/s25r/envent/*/{c}/s*/p_extra.npy"):
        p = f.split("/"); P = np.load(f); pred = np.array(labs)[P.argmax(1)]
        S.setdefault(c, {})[(p[3], int(p[5][1:]))] = {
            "writer": f1_score(W, pred, labels=labs, average="macro", zero_division=0),
            "reader": f1_score(R[nt], pred[nt], labels=labs, average="macro", zero_division=0),
            "soft": float((P * V).sum(1).mean()),
            "writer_dis": float((pred[~agree] == W[~agree]).mean()), "reader_dis": float((pred[~agree & nt] == R[~agree & nt]).mean())}
print("texts", len(rd), "non-tie", int(nt.sum()), "writer!=reader", int((~agree).sum()))
keys = sorted(set.intersection(*[set(v) for v in S.values()])) if len(S) == len(CONDS) else []
print("conditions with runs:", {c: len(S.get(c, {})) for c in CONDS}, "common pairs", len(keys))
if not keys:
    keys = sorted(set.intersection(*[set(S[c]) for c in S]))
M = ["writer", "reader", "soft", "writer_dis", "reader_dis"]
print("mean over common pairs:", len(keys))
for c in S:
    print(f"  {c:16s} " + " ".join(f"{m} {np.mean([S[c][k][m] for k in keys]):.4f}" for m in M))
def pair(a, b):
    if a not in S or b not in S: return
    ks = sorted(set(S[a]) & set(S[b]))
    for m in M:
        d = np.array([S[a][k][m] - S[b][k][m] for k in ks]); h = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
        print(f"  {a} - {b} [{m}] n={len(d)} {d.mean():+.4f} [{d.mean()-h:+.4f},{d.mean()+h:+.4f}] wins {(d>0).sum()}/{len(d)}")
for b in ["multi3_ls0.75", "pool_ls0.9", "multi3_mix0.75", "real_steps", "tsteps_hard"]:
    pair("tsteps_mix0.75", b)
pair("pool_ls0.9", "tsteps_hard"); pair("tsteps_soft", "tsteps_hard")
print("alpha sweep (matched teacher), mean over each condition's own pairs:")
for c in ["tsteps_hard", "tsteps_mix0.25", "tsteps_mix0.5", "tsteps_mix0.75", "tsteps_soft"]:
    if c in S: print(f"  {c:16s} n={len(S[c])} " + " ".join(f"{m} {np.mean([v[m] for v in S[c].values()]):.4f}" for m in M))
