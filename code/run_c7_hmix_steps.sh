# C7 (2026-12-20): hidden-state SMOTE and mixup baselines trained for the same number of updates as the pooled
# run of the same cell. They see only the real texts, so with 10 epochs they get far fewer updates than SLATE,
# like real-only training before C6. Same E formula as code/run_c6_real_steps.sh.
# Regimes low (100 per class) and r25, seeds 0-4 as the other augmentation baselines.
# Starts after W5 (PID 1224278) exits, so P11 keeps at most two GPU jobs.
export HF_HOME=${P11_ROOT:-.}/hf HF_HUB_OFFLINE=1 PYTHONPATH=${P11_ROOT:-.}/pylib
cd ${P11_ROOT:-.}
while kill -0 1224278 2>/dev/null; do sleep 300; done
set -e
for reg in low r25; do
  for s in 1 2 3 4 0; do
    for ds in isear envent goemo_ekman; do
      E=$(python -c "
import math, pandas as pd
r = len(pd.read_csv('data/$ds/train_$reg.csv')); p = len(pd.read_csv('results/s15/$ds/$reg/gen/multi3_mix0.75.csv'))
print(round(10 * math.ceil((r + p) / 32) / math.ceil(r / 32)))")
      for m in smote mixup; do
        nice -n 19 python code/train_clf.py --data data/$ds --regime $reg --epochs $E --seed $s --mix $m --out results/c7/$ds/$reg/hmix_${m}_steps/s$s
      done
    done
  done
done
