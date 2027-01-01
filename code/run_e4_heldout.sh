# E4 (2026-12-28, KBS external review, plan F "high"): held-out real texts labeled by teachers trained for matched updates.
# The baseline in tab_baselines labels held-out real texts (unl.csv; results/bl25 for r25, results/s1 for low) with 10-epoch
# teachers. Here the three teachers are trained for the same number of updates as the s24 teachers (E from the s15 pool size),
# label the same held-out texts (soft, mean of 3), and students train for 10 epochs on seeds 0-5.
# Seed 0 = development; seeds 1-5 pair with results/s25n SLATE (same software environment, torch 2.8).
# Usage: bash code/run_e4_heldout.sh <regime r25|low>
export HF_HOME=${P11_ROOT:-.}/hf HF_HUB_OFFLINE=1 PYTHONPATH=${P11_ROOT:-.}/pylib_torch:${P11_ROOT:-.}/pylib P11_MIN_FREE_GB=12
cd ${P11_ROOT:-.}
set -e
reg=$1
for ds in isear envent goemo_ekman; do
  if [ $reg = r25 ]; then G=results/bl25/$ds/gen; else G=results/s1/$ds/gen; fi
  O=results/e4/$ds/$reg; mkdir -p $O/gen
  E=$(python -c "
import math, pandas as pd
r = len(pd.read_csv('data/$ds/train_$reg.csv')); p = len(pd.read_csv('results/s15/$ds/$reg/gen/multi3_mix0.75.csv'))
print(round(10 * math.ceil((r + p) / 32) / math.ceil(r / 32)))")
  echo "$ds $reg teacher epochs $E"
  for s in 0 1 2; do
    test -e $O/teacher/s$s/result.json || nice -n 19 python code/train_clf.py --data data/$ds --regime $reg --epochs $E --seed $s \
      --predict_csv $G/unl.csv --out $O/teacher/s$s < /dev/null
  done
  test -e $O/gen/unl_tsteps_soft.csv || python code/s1_label.py --gen $G/unl.csv --teachers $O/teacher/s0 $O/teacher/s1 $O/teacher/s2 \
    --scheme soft --out $O/gen/unl_tsteps_soft.csv
done
for s in 0 1 2 3 4 5; do
  for ds in isear envent goemo_ekman; do
    O=results/e4/$ds/$reg
    test -e $O/unl_tsteps_soft/s$s/result.json || nice -n 19 python code/train_clf.py --data data/$ds --regime $reg --epochs 10 --seed $s \
      --add $O/gen/unl_tsteps_soft.csv --out $O/unl_tsteps_soft/s$s < /dev/null
  done
done
echo "$(date) e4 $reg done"
