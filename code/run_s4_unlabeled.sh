# Stage 4 control (low regime, 10 epochs, 1 seed): is LLM text better than the same amount of
# unlabeled REAL text? Sample real train_full rows outside train_low (n = #uniform texts),
# label them with the same real-only teacher ensemble (soft), and train real + those rows.
# unl_gold uses their gold labels as a reference point (needs human labels; not a method).
export HF_HOME=${P11_ROOT:-.}/hf HF_HUB_OFFLINE=1 PYTHONPATH=${P11_ROOT:-.}/pylib
cd ${P11_ROOT:-.}
set -e
for ds in isear envent goemo_ekman; do
  D=data/$ds; R=results/s1/$ds; G=$R/gen
  python - $ds <<'PY'
import sys
import pandas as pd
ds = sys.argv[1]
full = pd.read_csv(f"data/{ds}/train_full.csv")
low = set(pd.read_csv(f"data/{ds}/train_low.csv").text)
n = len(pd.read_csv(f"results/s1/{ds}/gen/uniform.csv"))
pool = full[~full.text.isin(low)].drop_duplicates("text")
u = pool.sample(n=min(n, len(pool)), random_state=0)
u.assign(target=u.label, other="")[["text", "target", "other"]].to_csv(f"results/s1/{ds}/gen/unl.csv", index=False)
u[["text", "label"]].to_csv(f"results/s1/{ds}/gen/unl_gold.csv", index=False)
print(ds, "unlabeled real rows", len(u))
PY
  for s in 0 1 2; do
    nice -n 19 python code/train_clf.py --data $D --regime low --epochs 10 --seed $s --predict_csv $G/unl.csv --out $R/teacher_unl/s$s
  done
  python code/s1_label.py --gen $G/unl.csv --teachers $R/teacher_unl/s0 $R/teacher_unl/s1 $R/teacher_unl/s2 --scheme soft --out $G/unl_soft.csv
  for k in unl_soft unl_gold; do
    nice -n 19 python code/train_clf.py --data $D --regime low --epochs 10 --seed 0 --add $G/$k.csv --out $R/$k
  done
done
