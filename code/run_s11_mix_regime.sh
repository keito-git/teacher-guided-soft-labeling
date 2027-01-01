# Stage 11 exploration (seed 0, 10 epochs): 0.5 * teacher soft + 0.5 * one-hot generation target
# for the r25 / r50 regimes of stage 10. Tests whether one label mix works across teacher quality
# (soft wins with good teachers, hard wins with weak ones). Choice on dev only.
export HF_HOME=${P11_ROOT:-.}/hf HF_HUB_OFFLINE=1 PYTHONPATH=${P11_ROOT:-.}/pylib
cd ${P11_ROOT:-.}
set -e
for k in 25 50; do
  for ds in isear envent goemo_ekman; do
    R=results/s10/$ds/r$k; G=$R/gen
    python - $G <<'PY'
import sys
import numpy as np
import pandas as pd
G = sys.argv[1]
t = pd.read_csv(f"{G}/uniform_soft.csv")
pc = [c for c in t if c.startswith("p_")]
labels = [c[2:] for c in pc]
o = t.copy()
o[pc] = 0.5 * t[pc].to_numpy() + 0.5 * np.eye(len(labels))[[labels.index(x) for x in t.target]]
o.to_csv(f"{G}/uniform_mix05.csv", index=False)
PY
    nice -n 19 python code/train_clf.py --data data/$ds --regime r$k --epochs 10 --seed 0 --add $G/uniform_mix05.csv --out $R/uniform_mix05
  done
done
