# Stage 8 exploration (low regime, 10 epochs, seed 0): label sources for the uniform generated texts.
#   mix05   : 0.5 * teacher ensemble + 0.5 * one-hot generation target
#   llm     : zero-shot Qwen label distribution
#   ens     : 0.5 * teacher ensemble + 0.5 * zero-shot Qwen
# Choice on dev only.
export HF_HOME=${P11_ROOT:-.}/hf HF_HUB_OFFLINE=1 PYTHONPATH=${P11_ROOT:-.}/pylib
cd ${P11_ROOT:-.}
for ds in isear envent goemo_ekman; do
  D=data/$ds; R=results/s1/$ds; G=$R/gen
  nice -n 19 python code/s3_llm_label.py --data $D --gen $G/uniform.csv --out $G/uniform_llm.csv || { echo "llm labels failed for $ds"; continue; }
  python - $G <<'PY'
import sys
import numpy as np
import pandas as pd
G = sys.argv[1]
t = pd.read_csv(f"{G}/uniform_soft.csv"); m = pd.read_csv(f"{G}/uniform_llm.csv")
assert (t.text.values == m.text.values).all()
pc = [c for c in t if c.startswith("p_")]
labels = [c[2:] for c in pc]
onehot = np.eye(len(labels))[[labels.index(x) for x in t.target]]
for name, P in (("mix05", 0.5 * t[pc].to_numpy() + 0.5 * onehot),
                ("ens", 0.5 * t[pc].to_numpy() + 0.5 * m[pc].to_numpy())):
    o = t.copy(); o[pc] = P; o.to_csv(f"{G}/uniform_{name}.csv", index=False)
print("built mix05 and ens", len(t))
PY
  for k in mix05 llm ens; do
    nice -n 19 python code/train_clf.py --data $D --regime low --epochs 10 --seed 0 --add $G/uniform_$k.csv --out $R/uniform_$k
  done
done
