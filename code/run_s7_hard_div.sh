# Stage 7 exploration (low regime, 10 epochs, seed 0). Two levers on the uniform generated texts:
#  (a) teacher-entropy split: train on the most uncertain half vs the most certain half of uniform_soft
#      (does the gain come from hard or easy synthetic texts?)
#  (b) diversity: regenerate uniform texts at temperature 1.2 (same prompts budget), teacher-soft labels.
# Choice on dev only.
export HF_HOME=${P11_ROOT:-.}/hf HF_HUB_OFFLINE=1 PYTHONPATH=${P11_ROOT:-.}/pylib
cd ${P11_ROOT:-.}
set -e
declare -A NU=([isear]=57 [envent]=31 [goemo_ekman]=57)
for ds in isear envent goemo_ekman; do
  D=data/$ds; R=results/s1/$ds; G=$R/gen
  python - $G <<'PY'
import sys
import numpy as np
import pandas as pd
G = sys.argv[1]
d = pd.read_csv(f"{G}/uniform_soft.csv")
P = d[[c for c in d if c.startswith("p_")]].to_numpy()
h = -(P * np.log(np.clip(P, 1e-12, 1))).sum(1)
o = np.argsort(h)
half = len(d) // 2
d.iloc[o[half:]].to_csv(f"{G}/uniform_soft_hient.csv", index=False)
d.iloc[o[:half]].to_csv(f"{G}/uniform_soft_loent.csv", index=False)
print("entropy split", half, "median", round(float(np.median(h)), 3))
PY
  for k in hient loent; do
    nice -n 19 python code/train_clf.py --data $D --regime low --epochs 10 --seed 0 --add $G/uniform_soft_$k.csv --out $R/uniform_soft_$k
  done
  nice -n 19 python code/s1_generate.py --data $D --regime low --mode uniform --n_prompts ${NU[$ds]} --temperature 1.2 --out $G/uniform_t12.csv
  for s in 0 1 2; do
    nice -n 19 python code/train_clf.py --data $D --regime low --epochs 10 --seed $s --predict_csv $G/uniform_t12.csv --out $R/teacher_t12/s$s
  done
  python code/s1_label.py --gen $G/uniform_t12.csv --teachers $R/teacher_t12/s0 $R/teacher_t12/s1 $R/teacher_t12/s2 --scheme soft --out $G/uniform_t12_soft.csv
  nice -n 19 python code/train_clf.py --data $D --regime low --epochs 10 --seed 0 --add $G/uniform_t12_soft.csv --out $R/uniform_t12_soft
done
