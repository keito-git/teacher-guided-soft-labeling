"""s13 teacher labels for regenerated OLMo-2 / Granite-3.3 texts (2026-12-18 restore; same steps as run_s13_gens.sh).
  concat <C>: write <C>/predict.csv = olmo2 texts then granite33 texts
  label  <C>: mean of 3 real-only teachers -> uniform_soft / uniform_hard / uniform_mix0.75 per generator
"""
import json
import sys

import numpy as np
import pandas as pd

mode, C = sys.argv[1:3]
gens = ["olmo2", "granite33"]
if mode == "concat":
    pd.concat([pd.read_csv(f"{C}/{g}/gen/uniform.csv") for g in gens]).to_csv(f"{C}/predict.csv", index=False)
    sys.exit()
labels = json.load(open(f"{C}/teacher/s0/result.json"))["labels"]
P = np.mean([np.load(f"{C}/teacher/s{s}/p_extra.npy") for s in range(3)], 0)
o = 0
for g in gens:
    G = pd.read_csv(f"{C}/{g}/gen/uniform.csv")
    p = P[o:o + len(G)]; o += len(G)
    soft = G.copy()
    for i, l in enumerate(labels):
        soft[f"p_{l}"] = p[:, i]
    soft.to_csv(f"{C}/{g}/gen/uniform_soft.csv", index=False)
    G.assign(label=G.target)[["text", "label", "target", "other"]].to_csv(f"{C}/{g}/gen/uniform_hard.csv", index=False)
    mix = soft.copy()
    oh = np.eye(len(labels))[[labels.index(x) for x in G.target]]
    mix[[f"p_{l}" for l in labels]] = 0.75 * p + 0.25 * oh
    mix.to_csv(f"{C}/{g}/gen/uniform_mix0.75.csv", index=False)
    print(C, g, len(G), "teacher argmax = target:", round(float((np.array(labels)[p.argmax(1)] == G.target).mean()), 3))
assert o == len(P)
