# Second worker v2 (2026-12-12): low regime in reverse order; skips only finished cells (result.json), so OOM-killed cells are redone.
# Review-v2 exploration (seed 0, 10 epochs, 9 cells): label-source controls on the same Qwen generations.
#   teacher_hard        onehot(argmax p_T)                         (review item 2)
#   ls{0.1,0.25,0.5,0.75} intent onehot with label smoothing eps    (review item 3)
#   dis_{intent,thard,soft}  agree rows keep mix0.75; rows where argmax p_T != target get
#                        intent onehot / teacher onehot / teacher soft    (review item 4)
#   ratio{1,2,4}         mix0.75 labels, generated rows subsampled to k x #real rows (review item 7)
# Choice on dev only. Outputs: results/r1/<ds>/<reg>/<cond>.
export HF_HOME=${P11_ROOT:-.}/hf HF_HUB_OFFLINE=1 PYTHONPATH=${P11_ROOT:-.}/pylib
cd ${P11_ROOT:-.}
set -e
for reg in low; do
  for ds in goemo_ekman envent isear; do
    if [ $reg = low ]; then G=results/s1/$ds/gen; else G=results/s10/$ds/$reg/gen; fi
    O=results/r1/$ds/$reg; mkdir -p $O/gen
    python - $G $O/gen data/$ds/train_$reg.csv <<'PY'
import sys
import numpy as np
import pandas as pd
G, O, real = sys.argv[1:4]
t = pd.read_csv(f"{G}/uniform_soft.csv")
pc = [c for c in t if c.startswith("p_")]
labels = [c[2:] for c in pc]
K = len(labels)
P = t[pc].to_numpy()
tgt = np.array([labels.index(x) for x in t.target])
I = np.eye(K)[tgt]
TH = np.eye(K)[P.argmax(1)]
MIX = 0.75 * P + 0.25 * I
dis = P.argmax(1) != tgt
def save(name, Q, rows=None):
    o = t.copy(); o[pc] = Q
    if rows is not None: o = o.iloc[rows]
    o.to_csv(f"{O}/{name}.csv", index=False)
save("teacher_hard", TH)
for e in (0.1, 0.25, 0.5, 0.75):
    save(f"ls{e}", (1 - e) * I + e / K)
for name, Q in (("dis_intent", I), ("dis_thard", TH), ("dis_soft", P)):
    save(name, np.where(dis[:, None], Q, MIX))
n_real = len(pd.read_csv(real))
rng = np.random.default_rng(0)
for k in (1, 2, 4):
    m = min(k * n_real, len(t))
    save(f"ratio{k}", MIX, np.sort(rng.choice(len(t), m, replace=False)))
print(G, "n_gen", len(t), "n_real", n_real, "disagree", round(dis.mean(), 3))
PY
    for c in ratio4 ratio2 ratio1 dis_soft dis_thard dis_intent ls0.75 ls0.5 ls0.25 ls0.1 teacher_hard; do
      [ -e $O/$c/result.json ] && continue
      nice -n 19 python code/train_clf.py --data data/$ds --regime $reg --epochs 10 --seed 0 --add $O/gen/$c.csv --out $O/$c
    done
  done
done
