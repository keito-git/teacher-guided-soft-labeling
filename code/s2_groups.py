"""Stage 2: group-level selection of generated texts by dev-loss gain (dev only, never test).

split  : write one CSV per group (target, other) of a labeled generated file.
select : read the real-only run and one run per group (real + that group), compute dev NLL and
         macro-F1 from the saved p_dev.npy, and merge the groups whose dev NLL is lower than real-only.
Usage:
  python code/s2_groups.py split  --gen gen_soft.csv --outdir groups/
  python code/s2_groups.py select --data data/<name> --base <real-only run> --groups groups/ --runs runs/
                                  --out selected.csv
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def dev_scores(data, run):
    labels = json.load(open(f"{run}/result.json"))["labels"]
    idx = {l: i for i, l in enumerate(labels)}
    y = np.array([idx[l] for l in pd.read_csv(f"{data}/dev.csv").label])
    p = np.load(f"{run}/p_dev.npy")
    nll = float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())
    return nll, float(f1_score(y, p.argmax(1), average="macro"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["split", "select"])
    ap.add_argument("--gen")
    ap.add_argument("--outdir")
    ap.add_argument("--data")
    ap.add_argument("--base")
    ap.add_argument("--groups")
    ap.add_argument("--runs")
    ap.add_argument("--out")
    a = ap.parse_args()

    if a.cmd == "split":
        os.makedirs(a.outdir, exist_ok=True)
        g = pd.read_csv(a.gen)
        g["other"] = g.other.fillna("none")
        for (t, o), d in g.groupby(["target", "other"]):
            d.to_csv(f"{a.outdir}/{t}__{o}.csv", index=False)
            print(f"{t}__{o}", len(d))
        return

    b_nll, b_f1 = dev_scores(a.data, a.base)
    rows, keep = [], []
    for f in sorted(glob.glob(f"{a.groups}/*.csv")):
        name = os.path.basename(f)[:-4]
        run = f"{a.runs}/{name}"
        if not os.path.exists(f"{run}/result.json"):
            continue
        nll, f1 = dev_scores(a.data, run)
        rows.append({"group": name, "dev_nll": nll, "dev_f1": f1, "nll_gain": b_nll - nll, "f1_gain": f1 - b_f1})
        if nll < b_nll:
            keep.append(pd.read_csv(f))
    rep = pd.DataFrame(rows).sort_values("nll_gain", ascending=False)
    print(f"real-only dev nll {b_nll:.4f} f1 {b_f1:.4f}")
    print(rep.round(4).to_string(index=False))
    rep.to_csv(f"{a.out[:-4]}_report.csv", index=False)
    if keep:
        pd.concat(keep).to_csv(a.out, index=False)
    print("selected groups", len(keep), "of", len(rows), "texts", sum(len(k) for k in keep))


if __name__ == "__main__":
    main()
