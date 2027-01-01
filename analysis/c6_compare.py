"""C6: SLATE (pooled mixture) versus real-only training with matched update counts, seeds 1-10."""
import json, glob, os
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
        d = np.array([a[x][j] - b[x][j] for x in k]); h = 1.96 * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan
        print(f"{name:40s} {sp:4s} n={len(d):3d} {d.mean():+.4f} [{d.mean()-h:+.4f},{d.mean()+h:+.4f}] wins {int((d>0).sum())}/{len(d)}")

rs = load(NEW, ["c6"], "real_steps")
pm, pl = load(NEW, ["c4"], "multi3_mix0.75"), load(NEW, ["c4"], "multi3_ls0.75")
sm = load(OLD, ["c2", "c3"], "uniform_mix0.75")
real = load(OLD, ["c2", "c3"], "real")
C1 = os.path.join(os.environ.get("P11_RUNS", "runs"), "inc_20261213_1550_31709/base/c1")
for f in glob.glob(f"{C1}/*/real/s*/result.json"):  # 100-per-class real-only, seeds 1-4
    p = f.split("/"); s = int(p[-2][1:])
    if s == 0: continue
    r = json.load(open(f)); real[(p[-4], "low", s)] = (r["dev_macro_f1"], r["test_macro_f1"])
print("real_steps runs:", len(rs), "seeds", sorted(set(s for _, _, s in rs)))
paired(pm, rs, "SLATE pool - real_steps")
paired(pl, rs, "pool smoothing - real_steps")
paired(sm, rs, "one-gen mix - real_steps")
paired(rs, real, "real_steps - real 10ep")
for reg in REG:
    f = lambda d: {k: v for k, v in d.items() if k[1] == reg}
    paired(f(pm), f(rs), f"SLATE - real_steps [{reg}]")
for ds in DS:
    f = lambda d: {k: v for k, v in d.items() if k[0] == ds}
    paired(f(pm), f(rs), f"SLATE - real_steps [{ds}]")
print("per cell test: real10 / real_steps / one-gen mix / pool ls / SLATE / SLATE-rs (wins)")
for ds in DS:
    for reg in REG:
        k = [x for x in rs if x[0] == ds and x[1] == reg]
        if not k: continue
        g = lambda d: np.mean([d[x][1] for x in k if x in d])
        w = sum(pm[x][1] > rs[x][1] for x in k if x in pm)
        print(f"  {ds:12s} {reg:4s} n={len(k):2d} {g(real):.3f} {g(rs):.3f} {g(sm):.3f} {g(pl):.3f} {g(pm):.3f} {g(pm)-g(rs):+.3f} ({w}/{len(k)})")
