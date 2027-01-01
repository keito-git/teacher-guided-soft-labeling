"""Seed-0 development comparison of s22 (label decomposition, size-matched generator mixes, confidence thirds)
and s23 (coverage selection) against the regenerated pool (C4 seed 0). Test scores printed for reference only."""
import json, glob, os
import numpy as np
NEW = os.path.join(os.environ.get("P11_RUNS", "runs"), "mirror_32762/results")
OLD = os.path.join(os.environ.get("P11_RUNS", "runs"), "snap_20261217_v1/x/results")
CELLS = [(d, r) for r in ["r25", "r50", "low"] for d in ["isear", "envent", "goemo_ekman"]]

def get(p):
    return json.load(open(p)) if os.path.exists(p) else None

def cond(stage, c):
    out = {}
    for d, r in CELLS:
        x = get(f"{NEW}/{stage}/{d}/{r}/{c}/result.json") if stage != "c4" else get(f"{NEW}/c4/{d}/{r}/{c}/s0/result.json")
        if x: out[(d, r)] = (x["dev_macro_f1"], x["test_macro_f1"])
    return out

def real0():
    out = {}
    for d, r in CELLS:
        p = f"{OLD}/s1/{d}/real/result.json" if r == "low" else f"{OLD}/s10/{d}/{r}/real/result.json"
        x = get(p)
        if x: out[(d, r)] = (x["dev_macro_f1"], x["test_macro_f1"])
    return out

ref = cond("c4", "multi3_mix0.75")
lsref = cond("c4", "multi3_ls0.75")
print(f"reference pool mix seed0: n={len(ref)} dev {np.mean([v[0] for v in ref.values()]):.4f}")
def row(name, a, b=ref):
    k = [c for c in CELLS if c in a and c in b]
    if not k: return
    dd = np.array([a[c][0] - b[c][0] for c in k]); dt = np.array([a[c][1] - b[c][1] for c in k])
    by = lambda g: np.mean([a[c][0] - b[c][0] for c in k if (c[1] == "r25") == g]) if any((c[1] == "r25") == g for c in k) else np.nan
    print(f"{name:16s} n={len(k)} dev {np.mean([a[c][0] for c in k]):.4f} diff {dd.mean():+.4f} up {int((dd>0).sum())}/{len(k)}"
          f"  [r25 {by(True):+.4f} | 50/100 {by(False):+.4f}]   (test diff {dt.mean():+.4f})")
print("--- vs pool mix (seed 0, dev)")
row("pool ls0.75", lsref)
for c in ["pool_ls0.5", "pool_ls0.9", "pool_soft", "pool_targmax", "pool_lsmatch", "pool_confunif", "pool_fixedrel", "pool_shuf"]:
    row(c, cond("s22", c))
print("--- confidence thirds (each 1/3 of pool)")
for c in ["conf_low", "conf_mid", "conf_high", "conf_rand"]:
    row(c, cond("s22", c))
print("--- coverage (same size as thirds), vs conf_rand")
cr = cond("s22", "conf_rand")
for c in ["cov_near", "cov_gap", "cov_far"]:
    row(c, cond("s23", c), cr)
print("--- size-matched generator mixes, vs size1_Q / size2_QQ")
s1q, s2q = cond("s22", "size1_Q"), cond("s22", "size2_QQ")
for c in ["size1_O", "size1_G", "size1_QO", "size1_QG", "size1_OG", "size1_QOG"]:
    row(c, cond("s22", c), s1q)
for c in ["size2_QO", "size2_QG", "size2_OG", "size2_QOG"]:
    row(c, cond("s22", c), s2q)
print("--- real-only with matched updates vs real 10 epochs (seed 0), and pool vs real_steps")
rs, r0 = cond("s22", "real_steps"), real0()
row("real_steps", rs, r0)
row("pool - real_steps", ref, rs)
