# s24 (2026-12-20, seed 0, development only): teachers trained for the same number of updates as the pooled run
# (real-only training improved a lot with matched updates in C6, so the 10-epoch teachers may be under-trained too).
# Three teacher seeds per cell label the unchanged multi3 pool; students use 10 epochs as all pooled runs.
# Then C7: matched-update SMOTE / mixup baselines (code/run_c7_hmix_steps.sh).
# Starts after W5 (PID 1224278) exits, so P11 keeps at most two GPU jobs.
export HF_HOME=${P11_ROOT:-.}/hf HF_HUB_OFFLINE=1 PYTHONPATH=${P11_ROOT:-.}/pylib
cd ${P11_ROOT:-.}
while kill -0 1224278 2>/dev/null; do sleep 300; done
set -e
for reg in r25 r50 low; do
  for ds in isear envent goemo_ekman; do
    O=results/s24/$ds/$reg; mkdir -p $O/gen
    E=$(python -c "
import math, pandas as pd
r = len(pd.read_csv('data/$ds/train_$reg.csv')); p = len(pd.read_csv('results/s15/$ds/$reg/gen/multi3_mix0.75.csv'))
print(round(10 * math.ceil((r + p) / 32) / math.ceil(r / 32)))")
    for s in 0 1 2; do
      nice -n 19 python code/train_clf.py --data data/$ds --regime $reg --epochs $E --seed $s \
        --predict_csv results/s15/$ds/$reg/gen/multi3_mix0.75.csv --out $O/teacher/s$s
    done
    test -e $O/gen/pool_mix0.9.csv || python code/s24_label.py $ds $reg
    for c in tsteps_mix0.75 pool_mix0.9 tsteps_mix0.9 tsteps_soft; do
      nice -n 19 python code/train_clf.py --data data/$ds --regime $reg --epochs 10 --seed 0 \
        --add $O/gen/$c.csv --out $O/$c/s0
    done
  done
done
sed 's/^while kill -0 1224278.*$//' code/run_c7_hmix_steps.sh > /tmp/run_c7_now.sh
bash /tmp/run_c7_now.sh
