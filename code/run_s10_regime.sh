# Stage 10 exploration (1 seed, 10 epochs): does the method hold at smaller data sizes?
# Regimes r25 / r50 = 25 / 50 examples per class, nested subsets of train_low (100 per class).
# Per regime: uniform generation with few-shot examples from that regime only, 3 real-only teachers
# trained on that regime, then real / uniform_soft / uniform_hard with seed 0. Dev is the selection metric.
export HF_HOME=${P11_ROOT:-.}/hf HF_HUB_OFFLINE=1 PYTHONPATH=${P11_ROOT:-.}/pylib
cd ${P11_ROOT:-.}
set -e
declare -A NU=([isear]=57 [envent]=31 [goemo_ekman]=57)
for k in 25 50; do
  for ds in isear envent goemo_ekman; do
    D=data/$ds; reg=r$k; R=results/s10/$ds/$reg; mkdir -p $R/gen
    [ -f $D/train_$reg.csv ] || python - $D $k <<'PY'
import sys
import pandas as pd
D, k = sys.argv[1], int(sys.argv[2])
lo = pd.read_csv(f"{D}/train_low.csv")
sub = lo.groupby("label", group_keys=False).apply(lambda g: g.sample(min(len(g), k), random_state=0))
sub.to_csv(f"{D}/train_r{k}.csv", index=False)
print(D, "r%d" % k, len(sub))
PY
    nice -n 19 python code/s1_generate.py --data $D --regime $reg --mode uniform --n_prompts ${NU[$ds]} --out $R/gen/uniform.csv
    for s in 0 1 2; do
      nice -n 19 python code/train_clf.py --data $D --regime $reg --epochs 10 --seed $s --predict_csv $R/gen/uniform.csv --out $R/teacher/s$s
    done
    python code/s1_label.py --gen $R/gen/uniform.csv --teachers $R/teacher/s0 $R/teacher/s1 $R/teacher/s2 --scheme soft --out $R/gen/uniform_soft.csv
    python code/s1_label.py --gen $R/gen/uniform.csv --scheme hard --out $R/gen/uniform_hard.csv
    for lab in soft hard; do
      nice -n 19 python code/train_clf.py --data $D --regime $reg --epochs 10 --seed 0 --add $R/gen/uniform_$lab.csv --out $R/uniform_$lab
    done
  done
done
