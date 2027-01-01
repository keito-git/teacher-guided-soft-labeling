"""s24 seed-0 dev: teachers trained for matched updates (tsteps_*) and pool mixture alpha=0.9, vs the pool (C4 s0) and s22 ls0.9."""
import json, os
import numpy as np
NEW = os.path.join(os.environ.get("P11_RUNS", "runs"), "mirror_32762/results")
CELLS = [(d, r) for r in ["r25", "r50", "low"] for d in ["isear", "envent", "goemo_ekman"]]
g = lambda p: json.load(open(p)) if os.path.exists(p) else None
def cond(path):
    out = {}
    for d, r in CELLS:
        x = g(path.format(d=d, r=r))
        if x: out[(d, r)] = (x["dev_macro_f1"], x["test_macro_f1"])
    return out
ref = cond(NEW + "/c4/{d}/{r}/multi3_mix0.75/s0/result.json")
C = {"pool ls0.9 (s22)": cond(NEW + "/s22/{d}/{r}/pool_ls0.9/result.json")}
for c in ["tsteps_mix0.75", "pool_mix0.9", "tsteps_mix0.9", "tsteps_soft"]:
    C[c] = cond(NEW + "/s24/{d}/{r}/%s/s0/result.json" % c)
print(f"pool (SLATE) seed0 dev mean {np.mean([v[0] for v in ref.values()]):.4f} n={len(ref)}")
for n, a in C.items():
    k = [c for c in CELLS if c in a and c in ref]
    dd = np.array([a[c][0] - ref[c][0] for c in k]); dt = np.array([a[c][1] - ref[c][1] for c in k])
    r25 = np.mean([a[c][0] - ref[c][0] for c in k if c[1] == "r25"]); oth = np.mean([a[c][0] - ref[c][0] for c in k if c[1] != "r25"])
    print(f"{n:18s} n={len(k)} dev {np.mean([a[c][0] for c in k]):.4f} diff {dd.mean():+.4f} up {int((dd>0).sum())}/{len(k)} [r25 {r25:+.4f} | 50/100 {oth:+.4f}] (test diff {dt.mean():+.4f})")
    print("   per cell dev diff:", " ".join(f"{c[0][:2]}{c[1]}:{a[c][0]-ref[c][0]:+.3f}" for c in k))
# teacher dev: matched-update teachers vs original 10-epoch teachers
print("--- teachers (mean of seeds 0-2, dev)")
for d, r in CELLS:
    t = [g(f"{NEW}/s24/{d}/{r}/teacher/s{s}/result.json") for s in range(3)]
    t = [x["dev_macro_f1"] for x in t if x]
    print(f"{d:12s} {r:4s} tsteps teacher dev {np.mean(t):.4f} (n={len(t)})")
