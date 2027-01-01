"""Stage 23 builder (2026-12-18, external review 1, item 5.1): select generated texts by coverage of what the
real training set lacks, versus nearness to it, at the same size as the teacher-confidence thirds of s22.

Embeddings: sentence-transformers/all-mpnet-base-v2 (mean pooling, L2-normalised), computed here with
transformers only. Selection uses only the real training texts of the regime and the generated pool;
dev and test texts are embedded for later analysis only.

Per intended label (size = the s22 conf_rand count for that label), mix labels kept:
  cov_near   texts most similar to their nearest real training text of the same label
  cov_gap    greedy k-center: repeatedly add the text farthest from the real texts and the texts already
             chosen (same label), among texts that pass two guards computed without any teacher:
             (a) density: distance to the 10th nearest generated text of the same label is below its 90th
                 percentile (drops isolated outliers);
             (b) consistency: the text is closer to the centroid of generated texts of its own label than to
                 the centroid of any other label.
  cov_far    the same greedy k-center without the guards
Outputs: results/s23/<ds>/<reg>/gen/<name>.csv and results/s23/<ds>/<reg>/emb_*.npy

Usage: python code/s23_cover.py <ds> <reg>
"""
import os
import sys

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

ds, reg = sys.argv[1:3]
O = f"results/s23/{ds}/{reg}"
os.makedirs(f"{O}/gen", exist_ok=True)
ENC = "sentence-transformers/all-mpnet-base-v2"


@torch.no_grad()
def embed(texts, tok, model, bs=128):
    out = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], truncation=True, max_length=128, padding=True, return_tensors="pt").to("cuda")
        h = model(**b).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1).float()
        e = (h * m).sum(1) / m.sum(1)
        out.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


pool = pd.read_csv(f"results/s15/{ds}/{reg}/gen/multi3_mix0.75.csv")
pool["text"] = pool["text"].astype(str)
pc = [c for c in pool if c.startswith("p_")]
real = pd.read_csv(f"data/{ds}/train_{reg}.csv")
sets = {"pool": list(pool.text), "real": list(real.text.astype(str))}
if not os.path.exists(f"{O}/emb_pool.npy"):
    tok = AutoTokenizer.from_pretrained(ENC)
    model = AutoModel.from_pretrained(ENC).cuda().eval()
    for split in ("dev", "test"):
        sets[split] = list(pd.read_csv(f"data/{ds}/{split}.csv").text.astype(str))
    for k, v in sets.items():
        np.save(f"{O}/emb_{k}.npy", embed(v, tok, model))
    del model; torch.cuda.empty_cache()
X = np.load(f"{O}/emb_pool.npy"); R = np.load(f"{O}/emb_real.npy")

conf_rand = pd.read_csv(f"results/s22/{ds}/{reg}/gen/conf_rand.csv")
n_lab = conf_rand.target.value_counts()
labels = sorted(pool.target.unique())
cent = {l: X[(pool.target == l).values].mean(0) for l in labels}
C = np.stack([cent[l] / np.linalg.norm(cent[l]) for l in labels])


def kcenter(cand, seeds, n):
    """Greedy k-center: pick n rows of X[cand], each time the one farthest from seeds and picks so far."""
    d = 1 - (X[cand] @ seeds.T).max(1)
    picked = []
    for _ in range(n):
        j = int(np.argmax(d)); picked.append(cand[j])
        d = np.minimum(d, 1 - X[cand] @ X[cand[j]]); d[j] = -1
    return picked


sel = {"cov_near": [], "cov_gap": [], "cov_far": []}
stats = []
for li, l in enumerate(labels):
    ix = np.flatnonzero((pool.target == l).values)
    n = int(n_lab[l])
    Rl = R[(real.label == l).values]
    near = (X[ix] @ Rl.T).max(1)
    sel["cov_near"] += list(ix[np.argsort(-near)[:n]])
    S = X[ix] @ X[ix].T
    np.fill_diagonal(S, -np.inf)
    d10 = 1 - np.sort(S, 1)[:, -10]
    dense = d10 <= np.quantile(d10, 0.9)
    own = (X[ix] @ C.T).argmax(1) == li
    ok = ix[dense & own]
    if len(ok) < n:  # fall back to the densest consistent rows if the guards leave too few
        ok = ix[np.argsort(d10 - 10 * own)[:n]]
    sel["cov_gap"] += kcenter(ok, Rl, n)
    sel["cov_far"] += kcenter(ix, Rl, n)
    stats.append((l, n, len(ix), int(dense.sum()), int(own.sum()), int((dense & own).sum())))
print(ds, reg, "label n pool dense own both:", stats)
Q = pool[pc].to_numpy()
for name, ix in sel.items():
    ix = np.array(sorted(ix))
    assert len(set(ix)) == len(ix)
    o = pool.iloc[ix][["text", "target"]].copy(); o[pc] = Q[ix]
    o.to_csv(f"{O}/gen/{name}.csv", index=False)
    md = 1 - np.max(X[ix] @ R.T, 1)
    print(ds, reg, name, len(o), "mean dist to nearest real %.3f" % md.mean())
