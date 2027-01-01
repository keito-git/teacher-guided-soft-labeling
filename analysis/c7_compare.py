"""C7: SMOTE/mixup with matched updates, plus the 25- and 100-per-class baseline tables (test, seeds 1-4)."""
import json, os
import numpy as np
NEW = os.path.join(os.environ.get("P11_RUNS", "runs"), "mirror_32762/results")
C1 = os.path.join(os.environ.get("P11_RUNS", "runs"), "inc_20261213_1550_31709/base/c1")
DS = ["isear", "envent", "goemo_ekman"]; SEEDS = [1, 2, 3, 4]
g = lambda p: json.load(open(p))["test_macro_f1"] if os.path.exists(p) else None
def path(reg, ds, c, s):
    if c == "real_steps": return f"{NEW}/c6/{ds}/{reg}/real_steps/s{s}/result.json"
    if c == "slate": return f"{NEW}/c4/{ds}/{reg}/multi3_mix0.75/s{s}/result.json"
    if c.endswith("_steps"): return f"{NEW}/c7/{ds}/{reg}/{c}/s{s}/result.json"
    return f"{C1}/{ds}/{c}/s{s}/result.json" if reg == "low" else f"{NEW}/bl25/{ds}/{c}/s{s}/result.json"
ROWS = ["real", "real_steps", "eda", "bt", "hmix_smote", "hmix_smote_steps", "hmix_mixup", "hmix_mixup_steps",
        "boundary_soft", "unl_soft", "unl_gold", "slate"]
for reg in ["r25", "low"]:
    print(f"== {reg}: mean (std, n) per dataset | SLATE minus row: mean, wins")
    for c in ROWS:
        cells, d = [], []
        for ds in DS:
            v = [x for s in SEEDS if (x := g(path(reg, ds, c, s))) is not None]
            cells.append(f"{np.mean(v):.3f}({np.std(v, ddof=1):.3f},n{len(v)})" if len(v) > 1 else "  -  ")
            for s in SEEDS:
                a, b = g(path(reg, ds, "slate", s)), g(path(reg, ds, c, s))
                if a is not None and b is not None: d.append(a - b)
        pr = f"{np.mean(d):+.4f} {sum(x > 0 for x in d)}/{len(d)}" if d and c != "slate" else ""
        print(f"  {c:18s} " + "  ".join(cells) + "  | " + pr)
