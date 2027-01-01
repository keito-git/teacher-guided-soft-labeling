"""Stage 1: pick the most confused emotion pairs from a real-only learner's dev predictions.

Pair score = symmetric off-diagonal confusion rate: (C[a,b] / n_a + C[b,a] / n_b) / 2.
Only dev data is used (never test).
Usage: python code/s1_pairs.py --data data/<name> --run results/s0/real_hard/<name>/<regime> --k 5 --out pairs.json
"""
import argparse
import json

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    labels = json.load(open(f"{a.run}/result.json"))["labels"]
    idx = {l: i for i, l in enumerate(labels)}
    y = np.array([idx[l] for l in pd.read_csv(f"{a.data}/dev.csv").label])
    pred = np.load(f"{a.run}/p_dev.npy").argmax(1)
    L = len(labels)
    C = np.zeros((L, L))
    np.add.at(C, (y, pred), 1)
    rate = C / np.maximum(C.sum(1, keepdims=True), 1)
    pairs = [(labels[i], labels[j], (rate[i, j] + rate[j, i]) / 2)
             for i in range(L) for j in range(i + 1, L)]
    pairs.sort(key=lambda t: -t[2])
    out = [{"a": p, "b": q, "score": round(float(s), 4)} for p, q, s in pairs[:a.k]]
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
