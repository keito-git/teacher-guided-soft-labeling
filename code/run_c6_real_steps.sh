# C6 (2026-12-20): real texts only, trained for the same number of updates as the pooled run of the same cell
# (as results/s22/*/*/real_steps at seed 0, where it closed most of the gap to the pool). Evaluation seeds 1-10.
# E = round(10 * ceil((#real + #pool) / 32) / ceil(#real / 32)), same formula as code/run_r_b.sh.
# Starts after W4 (PID 1139329) exits, so P11 keeps at most two GPU jobs.
export HF_HOME=${P11_ROOT:-.}/hf HF_HUB_OFFLINE=1 PYTHONPATH=${P11_ROOT:-.}/pylib
cd ${P11_ROOT:-.}
while kill -0 1139329 2>/dev/null; do sleep 300; done
set -e
for s in 1 2 3 4 5 6 7 8 9 10; do
  for reg in r25 r50 low; do
    for ds in isear envent goemo_ekman; do
      E=$(python -c "
import math, pandas as pd
r = len(pd.read_csv('data/$ds/train_$reg.csv')); p = len(pd.read_csv('results/s15/$ds/$reg/gen/multi3_mix0.75.csv'))
print(round(10 * math.ceil((r + p) / 32) / math.ceil(r / 32)))")
      nice -n 19 python code/train_clf.py --data data/$ds --regime $reg --epochs $E --seed $s --out results/c6/$ds/$reg/real_steps/s$s
    done
  done
done
