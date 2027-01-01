"""Stage 1: attach labels to generated texts.

  soft   : mean of teacher probabilities (p_extra.npy from real-only runs with --predict_csv)
  hard   : the requested target label (generation-intent label)
  agree  : soft, but drop rows whose teacher argmax is neither the target nor the paired class
Output CSV has p_<label> columns (soft/agree) or a label column (hard); train_clf reads either.
Usage: python code/s1_label.py --gen gen.csv --teachers runA runB ... --scheme soft --out added.csv
"""
import argparse
import json

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True)
    ap.add_argument("--teachers", nargs="*", default=[])
    ap.add_argument("--scheme", choices=["soft", "hard", "agree"], default="soft")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    g = pd.read_csv(a.gen)
    if a.scheme == "hard":
        g.assign(label=g.target)[["text", "label", "target", "other"]].to_csv(a.out, index=False)
        print("saved", a.out, len(g)); return
    labels = json.load(open(f"{a.teachers[0]}/result.json"))["labels"]
    P = np.mean([np.load(f"{t}/p_extra.npy") for t in a.teachers], 0)
    assert len(P) == len(g)
    for i, l in enumerate(labels):
        g[f"p_{l}"] = P[:, i]
    if a.scheme == "agree":
        top = np.array(labels)[P.argmax(1)]
        g = g[(top == g.target) | (top == g.other.fillna(""))]
    g.to_csv(a.out, index=False)
    print("saved", a.out, len(g), "teacher argmax = target:",
          round(float((np.array(labels)[P.argmax(1)] == pd.read_csv(a.gen).target).mean()), 3))


if __name__ == "__main__":
    main()
