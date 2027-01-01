# E5 (2026-12-30, KBS, 31431 container): does SLATE hold for other draws of the small real training set?
# Fixed configuration from the paper (no selection here): per cell (draw x dataset x regime),
#   1) uniform generation with Qwen2.5-7B, OLMo-2-7B, Granite-3.3-8B, few-shot examples from that draw only
#      (as code/run_s10_regime.sh and code/run_s13_gens.sh: same prompts, per-class prompt counts, seed 0),
#   2) pool of the three sets (as code/r_pool_s15.py),
#   3) three real-only teachers (seeds 0-2) with matched updates E = round(10 ceil((r+p)/32) / ceil(r/32)) (as run_s24.sh),
#   4) students, evaluation seeds 1-5: slate (alpha 0.75), ls0.75, hard (10 epochs, as all pooled runs)
#      and real_steps (real texts only, E epochs, as run_c6_real_steps.sh).
# All conditions of a draw run in this environment, so the comparisons are paired within one environment.
# Usage: bash code/run_e5_redraw.sh <dataset> <draw> [<draw> ...]   (one chain per dataset)
export HF_HOME=${P11_ROOT:-.}/hf HF_HUB_OFFLINE=1 PYTHONPATH=${P11_ROOT:-.}/pylib_torch:${P11_ROOT:-.}/pylib P11_MIN_FREE_GB=12
cd ${P11_ROOT:-.}
set -e
declare -A NU=([isear]=57 [envent]=31 [goemo_ekman]=57)
declare -A GM=([qwen]=Qwen/Qwen2.5-7B-Instruct [olmo2]=allenai/OLMo-2-1124-7B-Instruct [granite33]=ibm-granite/granite-3.3-8b-instruct)
ds=$1; shift
for d in "$@"; do
  D=data/${ds}_d$d
  for reg in r25 r50 low; do
    C=results/e5/d$d/$ds/$reg; mkdir -p $C/gen
    for g in qwen olmo2 granite33; do
      mkdir -p $C/$g
      nice -n 19 python code/s1_generate.py --data $D --regime $reg --mode uniform --n_prompts ${NU[$ds]} \
        --gen ${GM[$g]} --out $C/$g/uniform.csv < /dev/null
    done
    test -e $C/gen/pool.csv || python code/e5_label.py pool $C
    E=$(python -c "
import math, pandas as pd
r = len(pd.read_csv('$D/train_$reg.csv')); p = len(pd.read_csv('$C/gen/pool.csv'))
print(round(10 * math.ceil((r + p) / 32) / math.ceil(r / 32)))")
    echo "$C E=$E"
    for s in 0 1 2; do
      test -e $C/teacher/s$s/result.json || nice -n 19 python code/train_clf.py --data $D --regime $reg --epochs $E --seed $s \
        --predict_csv $C/gen/pool.csv --out $C/teacher/s$s < /dev/null
    done
    test -e $C/gen/slate.csv || python code/e5_label.py label $C 3
    for s in 1 2 3 4 5; do
      for c in slate ls0.75 hard; do
        test -e $C/$c/s$s/result.json || nice -n 19 python code/train_clf.py --data $D --regime $reg --epochs 10 --seed $s \
          --add $C/gen/$c.csv --out $C/$c/s$s < /dev/null
      done
      test -e $C/real_steps/s$s/result.json || nice -n 19 python code/train_clf.py --data $D --regime $reg --epochs $E --seed $s \
        --out $C/real_steps/s$s < /dev/null
    done
  done
done
echo "$(date) E5 chain $ds done"
