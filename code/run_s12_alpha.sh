# Stage 12 exploration (seed 0, 10 epochs): label mix alpha * teacher soft + (1 - alpha) * one-hot target,
# alpha in {0.25, 0.75}, for r25 / r50 / low (100 per class). alpha = 0.5 is stage 11 / s8. Choice on dev only.
export HF_HOME=${P11_ROOT:-.}/hf HF_HUB_OFFLINE=1 PYTHONPATH=${P11_ROOT:-.}/pylib
cd ${P11_ROOT:-.}
set -e
for reg in r25 r50 low; do
  for ds in isear envent goemo_ekman; do
    if [ $reg = low ]; then R=results/s1/$ds; else R=results/s10/$ds/$reg; fi
    G=$R/gen
    for al in 0.25 0.75; do
      python - $G $al <<'PY'
import sys
import numpy as np
import pandas as pd
G, al = sys.argv[1], float(sys.argv[2])
t = pd.read_csv(f"{G}/uniform_soft.csv")
pc = [c for c in t if c.startswith("p_")]
labels = [c[2:] for c in pc]
o = t.copy()
o[pc] = al * t[pc].to_numpy() + (1 - al) * np.eye(len(labels))[[labels.index(x) for x in t.target]]
o.to_csv(f"{G}/uniform_mix{al}.csv", index=False)
PY
      nice -n 19 python code/train_clf.py --data data/$ds --regime $reg --epochs 10 --seed 0 --add $G/uniform_mix$al.csv --out $R/uniform_mix$al
    done
  done
done
