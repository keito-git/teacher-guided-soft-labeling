"""C9 (2026-12-26): one generator (Qwen) with matched-update teachers; plus C8: new headline (pool mixture, matched-update teachers) and pool ls0.9 on seeds 1-10, paired with C4/C6 conditions."""
import json, glob, os
import numpy as np
NEW = os.path.join(os.environ.get("P11_RUNS", "runs"), "mirror_32762/results")
OLD = os.path.join(os.environ.get("P11_RUNS", "runs"), "snap_20261217_v1/x/results")
C1 = os.path.join(os.environ.get("P11_RUNS", "runs"), "inc_20261213_1550_31709/base/c1")
DS = ["isear", "envent", "goemo_ekman"]; REG = ["r25", "r50", "low"]
def load(pat, key):
    out = {}
    for f in glob.glob(pat):
        p = f.split("/"); s = int(p[-2][1:])
        if s == 0: continue
        r = json.load(open(f)); out[key(p) + (s,)] = (r["dev_macro_f1"], r["test_macro_f1"])
    return out
k5 = lambda p: (p[-5], p[-4])
C = {"new": load(f"{NEW}/c8/*/*/tsteps_mix0.75/s*/result.json", k5),
     "ls0.9": load(f"{NEW}/c8/*/*/pool_ls0.9/s*/result.json", k5),
     "old": load(f"{NEW}/c4/*/*/multi3_mix0.75/s*/result.json", k5),
     "ls0.75": load(f"{NEW}/c4/*/*/multi3_ls0.75/s*/result.json", k5),
     "steps": load(f"{NEW}/c6/*/*/real_steps/s*/result.json", k5)}
real = {}
for g in ["c2", "c3"]: real.update(load(f"{OLD}/{g}/*/*/real/s*/result.json", k5))
real.update(load(f"{C1}/*/real/s*/result.json", lambda p: (p[-4], "low")))
C["real10"] = real
C["onegen"] = {}
for g in ["c2", "c3"]: C["onegen"].update(load(f"{OLD}/{g}/*/*/uniform_mix0.75/s*/result.json", k5))
C["onegen_t"] = load(f"{NEW}/c9/*/*/onegen_tsteps_mix0.75/s*/result.json", k5)
def paired(a, b, name, filt=lambda k: True):
    k = sorted(x for x in set(C[a]) & set(C[b]) if filt(x))
    for j, sp in [(0, "dev"), (1, "test")]:
        d = np.array([C[a][x][j] - C[b][x][j] for x in k]); h = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
        print(f"{name:34s} {sp:4s} n={len(d):3d} {d.mean():+.4f} [{d.mean()-h:+.4f},{d.mean()+h:+.4f}] wins {int((d>0).sum())}/{len(d)}")
print("onegen_t n", len(C["onegen_t"]))
for a,b in [("new","onegen_t"),("onegen_t","onegen"),("onegen_t","steps"),("onegen_t","ls0.75"),("new","onegen")]:
    paired(a,b,f"{a} - {b}")
for g in DS: paired("new","onegen_t",f"new - onegen_t [{g}]",lambda k,g=g:k[0]==g)
for g in DS: paired("onegen_t","onegen",f"onegen_t - onegen [{g}]",lambda k,g=g:k[0]==g)
for c in ["onegen","onegen_t","new","steps"]:
    k=sorted(set(C[c])&set(C["onegen_t"])); print(c,"mean test %.4f dev %.4f"%(np.mean([C[c][x][1] for x in k]),np.mean([C[c][x][0] for x in k])))
for c in ["onegen_t"]:
    for g in DS:
      for r in REG:
        v=[C[c][x][1] for x in C[c] if x[0]==g and x[1]==r]; print(c,g,r,"%.3f"%np.mean(v),len(v))
raise SystemExit
print("seeds new:", sorted({k[2] for k in C["new"]}), "n", len(C["new"]), "ls0.9 n", len(C["ls0.9"]))
for b in ["steps", "real10", "old", "ls0.9", "ls0.75", "onegen"]:
    paired("new", b, f"new - {b}")
paired("ls0.9", "steps", "ls0.9 - steps")
for g in REG: paired("new", "steps", f"new - steps [{g}]", lambda k, g=g: k[1] == g)
for g in DS: paired("new", "steps", f"new - steps [{g}]", lambda k, g=g: k[0] == g)
for g in REG: paired("new", "ls0.9", f"new - ls0.9 [{g}]", lambda k, g=g: k[1] == g)
print("per cell test means (common seeds): real10 steps onegen ls0.75 old ls0.9 new")
common = set(C["new"]) & set(C["ls0.9"]) & set(C["steps"]) & set(C["real10"]) & set(C["old"]) & set(C["ls0.75"]) & set(C["onegen"])
for r in REG:
    for d in DS:
        ks = [k for k in common if k[:2] == (d, r)]
        print(f"  {d:12s} {r:4s} n={len(ks)} " + " ".join(f"{np.mean([C[c][k][1] for k in ks]):.3f}" for c in ["real10","steps","onegen","ls0.75","old","ls0.9","new"]))
for c in ["real10","steps","onegen","ls0.75","old","ls0.9","new"]:
    print(f"  mean {c:7s} test {np.mean([C[c][k][1] for k in common]):.4f} dev {np.mean([C[c][k][0] for k in common]):.4f}")
# 2026-12-24: per-dataset comparisons against smoothing and the 10-epoch teacher mixture (manuscript Sections 5.3 and 5.5).
for b in ["ls0.75", "ls0.9", "old"]:
    for g in DS: paired("new", b, f"new - {b} [{g}]", lambda k, g=g: k[0] == g)
