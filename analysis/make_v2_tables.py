"""Aggregate all numbers for ACL draft v2 (2026-12-19): as make_v1_tables.py, but C4 (pooled) runs come from C4NEW,
the rerun on the regenerated pool (container 32762).

Inputs (local copies of the server results; nothing is retrained here):
  BASE = $P11_RUNS/inc_20261213_1550_31709/base   (c1: low-regime real/soft/hard/baselines, seeds 0-4)
  SNAP = $P11_RUNS/snap_20261217_v1/x/results     (c2, c3, c4, s1, s10, s13-s21; pulled 2026-12-17)
Protocol: seed 0 = tuning/selection on dev only; seeds 1-10 = evaluation (C3, C4).
Outputs: 03_解析/v1_20261217/{numbers.json, summary.txt}
Usage: python code/make_v2_tables.py BASE SNAP OUTDIR C4NEW
"""
import json
import os
import sys

import numpy as np

BASE, SNAP, OUT, C4NEW = sys.argv[1:5]
DS = ["isear", "envent", "goemo_ekman"]
REGS = ["r25", "r50", "low"]
EVAL = range(1, 11)
KEYS = ["dev_macro_f1", "test_macro_f1"]


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def single(ds, reg, cond, s):
    """Single-generator (Qwen2.5-7B) runs; conditions real, uniform_soft, uniform_hard, uniform_mix0.75, ls0.75, teacher_hard."""
    if s >= 5 or cond in ("ls0.75", "teacher_hard"):
        return load(f"{SNAP}/c3/{ds}/{reg}/{cond}/s{s}/result.json")
    if reg == "low" and cond != "uniform_mix0.75":
        return load(f"{BASE}/c1/{ds}/{cond}/s{s}/result.json")
    return load(f"{SNAP}/c2/{ds}/{reg}/{cond}/s{s}/result.json")


def pooled(ds, reg, cond, s):
    """Three-generator pool (C4); cond multi3_mix0.75 or multi3_ls0.75."""
    return load(f"{C4NEW}/c4/{ds}/{reg}/{cond}/s{s}/result.json")


def baseline(ds, cond, s):
    """Low-regime augmentation baselines (C1, seeds 0-4)."""
    return load(f"{BASE}/c1/{ds}/{cond}/s{s}/result.json")


def seed0(stage_path):
    return load(f"{SNAP}/{stage_path}/result.json")


num = {}
lines = []
P = lines.append

# ---- 1. Main table: per-cell mean/std over seeds 1-10 (test and dev)
ROWS = [("real", single, "real"), ("hard", single, "uniform_hard"), ("soft", single, "uniform_soft"),
        ("teacher_hard", single, "teacher_hard"), ("ls_single", single, "ls0.75"), ("mix_single", single, "uniform_mix0.75"),
        ("ls_pooled", pooled, "multi3_ls0.75"), ("mix_pooled", pooled, "multi3_mix0.75")]
main = {}
for name, fn, cond in ROWS:
    for reg in REGS:
        for ds in DS:
            for k in KEYS:
                v = [r[k] for s in EVAL if (r := fn(ds, reg, cond, s)) is not None]
                main[f"{name}|{ds}|{reg}|{k}"] = (float(np.mean(v)), float(np.std(v, ddof=1)), len(v))
num["main"] = main
P("== Main table, test macro-F1 mean (std) over seeds 1-10, n")
for name, _, _ in ROWS:
    P(name.ljust(14) + " ".join("%s-%s %.3f(%.3f,n%d)" % ((ds[:4], reg) + main[f"{name}|{ds}|{reg}|test_macro_f1"])
                                 for reg in REGS for ds in DS))
for k in KEYS:
    P(f"-- grand mean over 9 cells ({k})")
    for name, _, _ in ROWS:
        P("  " + name.ljust(14) + "%.4f" % np.mean([main[f"{name}|{ds}|{reg}|{k}"][0] for reg in REGS for ds in DS]))


# ---- 2. Paired comparisons (same seed), seeds 1-10, 90 pairs
def paired(fa, ca, fb, cb, k):
    d, per = [], {}
    for reg in REGS:
        for ds in DS:
            dd = []
            for s in EVAL:
                a, b = fa(ds, reg, ca, s), fb(ds, reg, cb, s)
                if a is not None and b is not None:
                    dd.append(a[k] - b[k])
            per[f"{ds}|{reg}"] = (float(np.mean(dd)), int(sum(x > 0 for x in dd)), int(sum(x < 0 for x in dd)), len(dd))
            d += dd
    d = np.array(d)
    se = d.std(ddof=1) / np.sqrt(len(d))
    return {"mean": float(d.mean()), "ci95": [float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se)],
            "wins": int((d > 0).sum()), "losses": int((d < 0).sum()), "n": len(d), "per_cell": per, "diffs": d.tolist()}


PAIRS = {
    "mix_single-real": (single, "uniform_mix0.75", single, "real"),
    "mix_single-soft": (single, "uniform_mix0.75", single, "uniform_soft"),
    "mix_single-hard": (single, "uniform_mix0.75", single, "uniform_hard"),
    "mix_single-teacher_hard": (single, "uniform_mix0.75", single, "teacher_hard"),
    "mix_single-ls_single": (single, "uniform_mix0.75", single, "ls0.75"),
    "mix_pooled-mix_single": (pooled, "multi3_mix0.75", single, "uniform_mix0.75"),
    "mix_pooled-ls_pooled": (pooled, "multi3_mix0.75", pooled, "multi3_ls0.75"),
    "ls_pooled-ls_single": (pooled, "multi3_ls0.75", single, "ls0.75"),
    "mix_pooled-real": (pooled, "multi3_mix0.75", single, "real"),
}
num["paired"] = {}
P("\n== Paired differences over seeds 1-10 (mean, 95% normal CI, wins/losses/n)")
for name, args in PAIRS.items():
    for k in KEYS:
        r = paired(*args, k)
        num["paired"][f"{name}|{k}"] = r
        P(f"{name.ljust(26)} {k[:4]} {r['mean']:+.4f} [{r['ci95'][0]:+.4f},{r['ci95'][1]:+.4f}] "
          f"wins {r['wins']} losses {r['losses']} n {r['n']}")

# ---- 2b. Teacher mixture minus smoothing, split by data size (post hoc; r25 teacher is near uniform)
num["paired_subset"] = {}
P("\n== Teacher mixture minus smoothing by regime group (post hoc)")
for name in ["mix_single-ls_single", "mix_pooled-ls_pooled"]:
    for k in KEYS:
        d = np.array(num["paired"][f"{name}|{k}"]["diffs"]).reshape(3, 3, 10)  # regime x dataset x seed
        for grp, idx in (("r25", [0]), ("r50+low", [1, 2])):
            x = d[idx].ravel()
            se = x.std(ddof=1) / np.sqrt(len(x))
            r = {"mean": float(x.mean()), "ci95": [float(x.mean() - 1.96 * se), float(x.mean() + 1.96 * se)],
                 "wins": int((x > 0).sum()), "n": len(x)}
            num["paired_subset"][f"{name}|{grp}|{k}"] = r
            P(f"  {name} {grp} {k[:4]}: {r['mean']:+.4f} [{r['ci95'][0]:+.4f},{r['ci95'][1]:+.4f}] wins {r['wins']}/{r['n']}")
# difference of differences (pooled gap minus single gap), paired by cell and seed
for k in KEYS:
    a = np.array(num["paired"][f"mix_pooled-ls_pooled|{k}"]["diffs"])
    b = np.array(num["paired"][f"mix_single-ls_single|{k}"]["diffs"])
    x = a - b
    se = x.std(ddof=1) / np.sqrt(len(x))
    num["paired_subset"][f"gap_pooled-minus-gap_single|all|{k}"] = {"mean": float(x.mean()),
                                                                   "ci95": [float(x.mean() - 1.96 * se), float(x.mean() + 1.96 * se)]}
    P(f"  (pooled gap - single gap) {k[:4]}: {x.mean():+.4f} [{x.mean() - 1.96 * se:+.4f},{x.mean() + 1.96 * se:+.4f}]")

# ---- 3. Baselines, low regime, seeds 1-4 (C1 has seeds 0-4; seed 0 is the tuning seed)
BL = ["real", "eda", "bt", "hmix_smote", "hmix_mixup", "boundary_soft", "unl_soft", "unl_gold", "uniform_soft", "uniform_hard"]
num["baselines"] = {}
P("\n== Low-regime baselines, test macro-F1 mean (std) over seeds 1-4; mix rows over the same seeds")
for ds in DS:
    for c in BL + ["mix_single", "mix_pooled"]:
        for k in KEYS:
            if c == "mix_single":
                v = [single(ds, "low", "uniform_mix0.75", s)[k] for s in range(1, 5)]
            elif c == "mix_pooled":
                v = [pooled(ds, "low", "multi3_mix0.75", s)[k] for s in range(1, 5)]
            else:
                v = [r[k] for s in range(1, 5) if (r := baseline(ds, c, s)) is not None]
            num["baselines"][f"{c}|{ds}|{k}"] = (float(np.mean(v)), float(np.std(v, ddof=1)), len(v)) if v else None
    P(ds + ": " + "  ".join("%s %.3f(%.3f,n%d)" % ((c,) + num["baselines"][f"{c}|{ds}|test_macro_f1"])
                            for c in BL + ["mix_single", "mix_pooled"] if num["baselines"][f"{c}|{ds}|test_macro_f1"]))
# paired wins of pooled mix over each baseline (seeds 1-4, 3 datasets = 12 pairs)
num["baseline_paired"] = {}
for c in BL:
    for k in KEYS:
        d = []
        for ds in DS:
            for s in range(1, 5):
                b = baseline(ds, c, s)
                a = pooled(ds, "low", "multi3_mix0.75", s)
                if a and b:
                    d.append(a[k] - b[k])
        if d:
            num["baseline_paired"][f"{c}|{k}"] = {"mean": float(np.mean(d)), "wins": int(sum(x > 0 for x in d)), "n": len(d)}
            P(f"  pooled mix - {c} {k[:4]}: {np.mean(d):+.4f} wins {sum(x > 0 for x in d)}/{len(d)}")

# ---- 4. Alpha selection, seed 0 dev, mean over 9 cells
ALPHA = {"0.00": "uniform_hard", "0.25": "uniform_mix0.25", "0.50": "uniform_mix05", "0.75": "uniform_mix0.75", "1.00": "uniform_soft"}
num["alpha"] = {}
P("\n== Alpha (seed 0, dev mean over 9 cells; low from s1, r25/r50 from s10)")
for a, c in ALPHA.items():
    v = []
    for reg in REGS:
        for ds in DS:
            r = seed0(f"s1/{ds}/{c}") if reg == "low" else seed0(f"s10/{ds}/{reg}/{c}")
            if r:
                v.append(r["dev_macro_f1"])
    num["alpha"][a] = (float(np.mean(v)), len(v))
    P(f"  alpha {a}: {np.mean(v):.4f} (n {len(v)})")

# ---- 5. Seed-0 dev exploration (relative to single mix and to pooled mix, both seed 0)
def mix_single0(ds, reg):
    return seed0(f"c2/{ds}/{reg}/uniform_mix0.75/s0")


VARIANTS = {  # name: (path template, description)
    "multi3_mix (s15)": "s15/{ds}/{reg}/multi3_mix0.75",
    "multi3_ls (s15)": "s15/{ds}/{reg}/multi3_ls0.75",
    "multi3_hard (s15)": "s15/{ds}/{reg}/multi3_hard",
    "qwen2x_mix (s16)": "s16/{ds}/{reg}/qwen2x_mix0.75",
    "qwen2x_ls (s16)": "s16/{ds}/{reg}/qwen2x_ls0.75",
    "multi4_qwen2 (s17)": "s17/{ds}/{reg}/multi4_mix0.75",
    "sel75 (s18)": "s18/{ds}/{reg}/sel75_mix0.75",
    "sel50 (s18)": "s18/{ds}/{reg}/sel50_mix0.75",
    "teacher2 (s19)": "s19/{ds}/{reg}/t2_mix0.75",
    "falcon3_alone (s20)": "s20/{ds}/{reg}/falcon3_mix0.75",
    "multi4_falcon3 (s20)": "s20/{ds}/{reg}/multi4d_mix0.75",
    "qwendiv_mix (s21)": "s21/{ds}/{reg}/qwendiv_mix0.75",
    "multi3div_mix (s21)": "s21/{ds}/{reg}/multi3div_mix0.75",
}
num["explore"] = {}
P("\n== Seed-0 dev: mean over 9 cells of (variant - single mix) and (variant - pooled mix), cells up / n")
for name, t in VARIANTS.items():
    ds_single, ds_pool, per = [], [], {}
    for reg in REGS:
        for ds in DS:
            r = seed0(t.format(ds=ds, reg=reg))
            b = mix_single0(ds, reg)
            m = seed0(f"s15/{ds}/{reg}/multi3_mix0.75")
            if r and b and m:
                ds_single.append(r["dev_macro_f1"] - b["dev_macro_f1"])
                ds_pool.append(r["dev_macro_f1"] - m["dev_macro_f1"])
                per[f"{ds}|{reg}"] = (r["dev_macro_f1"], r["test_macro_f1"])
    num["explore"][name] = {"vs_single": ds_single, "vs_pooled": ds_pool, "per_cell": per}
    P(f"  {name.ljust(22)} vs single {np.mean(ds_single):+.4f} ({sum(x > 0 for x in ds_single)}/{len(ds_single)})"
      f"  vs pooled {np.mean(ds_pool):+.4f} ({sum(x > 0 for x in ds_pool)}/{len(ds_pool)})")
# qwendiv vs qwen2x (same amount, plain prompts)
d = [seed0(f"s21/{ds}/{reg}/qwendiv_mix0.75")["dev_macro_f1"] - seed0(f"s16/{ds}/{reg}/qwen2x_mix0.75")["dev_macro_f1"]
     for reg in REGS for ds in DS]
num["explore_qwendiv_vs_qwen2x"] = d
P(f"  qwendiv - qwen2x: {np.mean(d):+.4f} ({sum(x > 0 for x in d)}/9)")

# ---- 6. Other generators alone (s13) and DeBERTa (s14), seed 0
num["s13"] = {}
P("\n== s13 other generators (seed 0): dev/test per cell, labels soft/hard/mix0.75")
for g in ["olmo2", "granite33"]:
    for lab in ["uniform_soft", "uniform_hard", "uniform_mix0.75"]:
        for reg in REGS:
            for ds in DS:
                r = seed0(f"s13/{ds}/{reg}/{g}/{lab}")
                num["s13"][f"{g}|{lab}|{ds}|{reg}"] = (r["dev_macro_f1"], r["test_macro_f1"]) if r else None
    for lab in ["uniform_soft", "uniform_hard", "uniform_mix0.75"]:
        v = [num["s13"][f"{g}|{lab}|{ds}|{reg}"] for reg in REGS for ds in DS]
        v = [x for x in v if x]
        P(f"  {g} {lab}: dev {np.mean([x[0] for x in v]):.4f} test {np.mean([x[1] for x in v]):.4f} n {len(v)}")
for lab in ["uniform_soft", "uniform_hard", "uniform_mix0.75", "real"]:
    v = [(r["dev_macro_f1"], r["test_macro_f1"]) for reg in REGS for ds in DS
         if (r := (single(ds, reg, lab, 0) if lab != "real" or reg != "low" else baseline(ds, "real", 0))) is not None]
    P(f"  qwen {lab} (seed 0): dev {np.mean([x[0] for x in v]):.4f} test {np.mean([x[1] for x in v]):.4f} n {len(v)}")
    num["s13"][f"qwen|{lab}|mean"] = (float(np.mean([x[0] for x in v])), float(np.mean([x[1] for x in v])), len(v))
num["s14"] = {}
P("\n== s14 DeBERTa-v3-base (seed 0)")
for lab in ["real", "uniform_soft", "uniform_hard", "uniform_mix0.75"]:
    v = []
    for reg in REGS:
        for ds in DS:
            r = seed0(f"s14/{ds}/{reg}/{lab}")
            num["s14"][f"{lab}|{ds}|{reg}"] = (r["dev_macro_f1"], r["test_macro_f1"]) if r else None
            if r:
                v.append((r["dev_macro_f1"], r["test_macro_f1"]))
    P(f"  {lab}: dev {np.mean([x[0] for x in v]):.4f} test {np.mean([x[1] for x in v]):.4f} n {len(v)}")
for g in ["olmo2", "granite33"]:
    for other in ["uniform_soft", "uniform_hard"]:
        w = sum(num["s13"][f"{g}|uniform_mix0.75|{ds}|{reg}"][0] > num["s13"][f"{g}|{other}|{ds}|{reg}"][0]
                for reg in REGS for ds in DS)
        P(f"  {g}: mix > {other} on dev in {w}/9 cells")
for other in ["uniform_soft", "uniform_hard", "real"]:
    w = sum(num["s14"][f"uniform_mix0.75|{ds}|{reg}"][0] > num["s14"][f"{other}|{ds}|{reg}"][0] for reg in REGS for ds in DS)
    P(f"  DeBERTa: mix > {other} on dev in {w}/9 cells")

# ---- 7. C5 status (pending)
n5 = sum(os.path.exists(f"{SNAP}/c5/{ds}/{reg}/multi3div_mix0.75/s{s}/result.json") for ds in DS for reg in REGS for s in EVAL)
num["c5_done"] = n5
P(f"\n== C5 (multi3div, seeds 1-10) runs present in snapshot: {n5}/90 (pending; not reported as a result)")

os.makedirs(OUT, exist_ok=True)
json.dump(num, open(f"{OUT}/numbers.json", "w"), indent=1)
open(f"{OUT}/summary.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
