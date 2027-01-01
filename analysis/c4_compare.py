"""Compare the C4 rerun (regenerated pool) with the old C4 and with one-generator runs, seeds 1-10."""
import json, glob, os, sys
import numpy as np
NEW = os.path.join(os.environ.get("P11_RUNS", "runs"), "mirror_32762/results")
OLD = os.path.join(os.environ.get("P11_RUNS", "runs"), "snap_20261217_v1/x/results")
DS = ["isear", "envent", "goemo_ekman"]; REG = ["r25", "r50", "low"]

def load(root, groups, cond):
    out = {}
    for g in groups:
        for f in glob.glob(f"{root}/{g}/*/*/{cond}/s*/result.json"):
            p = f.split("/"); ds, reg, s = p[-5], p[-4], int(p[-2][1:])
            if s == 0: continue
            r = json.load(open(f)); out[(ds, reg, s)] = (r["dev_macro_f1"], r["test_macro_f1"])
    return out

def paired(a, b, name):
    k = sorted(set(a) & set(b))
    if not k: print(name, "no pairs"); return
    for j, sp in [(0, "dev"), (1, "test")]:
        d = np.array([a[x][j] - b[x][j] for x in k]); h = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
        print(f"{name:34s} {sp:4s} n={len(d):3d} {d.mean():+.4f} [{d.mean()-h:+.4f},{d.mean()+h:+.4f}] wins {int((d>0).sum())}/{len(d)}")

def means(a, name):
    k = sorted(a); t = np.array([a[x][1] for x in k]); print(f"{name:34s} n={len(k)} mean test {t.mean():.4f} dev {np.mean([a[x][0] for x in k]):.4f}")

nm, nl = load(NEW, ["c4"], "multi3_mix0.75"), load(NEW, ["c4"], "multi3_ls0.75")
om, ol = load(OLD, ["c4"], "multi3_mix0.75"), load(OLD, ["c4"], "multi3_ls0.75")
sm, sl = load(OLD, ["c2", "c3"], "uniform_mix0.75"), load(OLD, ["c3", "r1"], "ls0.75")
real = load(OLD, ["c2", "c3"], "real")
seeds = set(s for (_, _, s) in nm)
f = lambda d: {k: v for k, v in d.items() if k in nm or (k[0], k[1], k[2]) in nl}
print("seeds in new mix:", sorted(seeds), "new ls:", sorted(set(s for (_, _, s) in nl)))
for d, n in [(nm, "new pool mix"), (om, "old pool mix"), (nl, "new pool ls"), (ol, "old pool ls"), (sm, "one-gen mix"), (sl, "one-gen ls"), (real, "real")]: means(d, n)
paired(nm, om, "new pool mix - old pool mix")
paired(nl, ol, "new pool ls - old pool ls")
paired(nm, sm, "pool mix - one-gen mix (new)")
paired(om, sm, "pool mix - one-gen mix (old)")
paired(nl, sl, "pool ls - one-gen ls (new)")
paired(nm, nl, "pool mix - pool ls (new)")
paired(om, ol, "pool mix - pool ls (old)")
paired(nm, real, "pool mix - real (new)")
big = lambda d: {k: v for k, v in d.items() if k[1] != "r25"}
paired(big(nm), big(nl), "pool mix - pool ls, 50/100 (new)")
paired(big(om), big(ol), "pool mix - pool ls, 50/100 (old)")
print("per cell test, new mix / old mix / one-gen mix, new ls / old ls")
for ds in DS:
    for reg in REG:
        g = lambda d: np.mean([v[1] for k, v in d.items() if k[0] == ds and k[1] == reg and k in nm]) if nm else np.nan
        print(f"  {ds:12s} {reg:4s} {g(nm):.3f} {g(om):.3f} {g(sm):.3f} | {g(nl):.3f} {g(ol):.3f}")
