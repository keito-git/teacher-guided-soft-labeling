# Restore worker B (2026-12-18); see code/run_r_a.sh.
# B: Granite-3.3 generation -> (wait for OLMo-2 texts) s13 teachers and labels -> s15 pool -> C4 seeds 1-5
#    -> (wait for s22 data) s22b generator/size runs and the real-only run with matched updates.
export HF_HOME=${P11_ROOT:-.}/hf HF_HUB_OFFLINE=1 PYTHONPATH=${P11_ROOT:-.}/pylib
cd ${P11_ROOT:-.}
set -e
declare -A NU=([isear]=57 [envent]=31 [goemo_ekman]=57)
for reg in r25 r50 low; do
  for ds in isear envent goemo_ekman; do
    C=results/s13/$ds/$reg; mkdir -p $C/granite33/gen
    nice -n 19 python code/s1_generate.py --data data/$ds --regime $reg --mode uniform --n_prompts ${NU[$ds]} \
      --gen ibm-granite/granite-3.3-8b-instruct --out $C/granite33/gen/uniform.csv
  done
done
until [ $(ls results/s13/*/*/olmo2/gen/uniform.csv 2>/dev/null | wc -l) -ge 9 ]; do sleep 300; done
for reg in r25 r50 low; do
  for ds in isear envent goemo_ekman; do
    D=data/$ds; C=results/s13/$ds/$reg
    if [ ! -e $C/granite33/gen/uniform_mix0.75.csv ]; then
      python code/r_label_s13.py concat $C
      for s in 0 1 2; do
        nice -n 19 python code/train_clf.py --data $D --regime $reg --epochs 10 --seed $s --predict_csv $C/predict.csv --out $C/teacher/s$s
      done
      python code/r_label_s13.py label $C
    fi
    if [ $reg = low ]; then G=results/s1/$ds/gen; else G=results/s10/$ds/$reg/gen; fi
    test -e results/s15/$ds/$reg/gen/multi3_mix0.75.csv || python code/r_pool_s15.py results/s15/$ds/$reg/gen \
      $G/uniform_mix0.75.csv $C/olmo2/gen/uniform_mix0.75.csv $C/granite33/gen/uniform_mix0.75.csv
  done
done
bash code/run_c4_seeds.sh "1 2 3 4 5"
until [ $(ls results/s22/*/*/gen/conf_rand.csv 2>/dev/null | wc -l) -ge 9 ]; do sleep 300; done
for c in size1_Q size1_O size1_G size1_QO size1_QG size1_OG size1_QOG size2_QQ size2_QO size2_QG size2_OG size2_QOG; do
  for reg in r25 r50 low; do
    for ds in isear envent goemo_ekman; do
      nice -n 19 python code/train_clf.py --data data/$ds --regime $reg --epochs 10 --seed 0 \
        --add results/s22/$ds/$reg/gen/$c.csv --out results/s22/$ds/$reg/$c
    done
  done
done
for reg in r25 r50 low; do
  for ds in isear envent goemo_ekman; do
    E=$(python -c "
import math, pandas as pd
r = len(pd.read_csv('data/$ds/train_$reg.csv')); p = len(pd.read_csv('results/s15/$ds/$reg/gen/multi3_mix0.75.csv'))
print(round(10 * math.ceil((r + p) / 32) / math.ceil(r / 32)))")
    nice -n 19 python code/train_clf.py --data data/$ds --regime $reg --epochs $E --seed 0 --out results/s22/$ds/$reg/real_steps
  done
done
