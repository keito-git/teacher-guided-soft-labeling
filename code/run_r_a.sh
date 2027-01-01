# Restore worker A (2026-12-18). Container 31709 was reset and lost the OLMo-2 / Granite-3.3 texts (8 cells) and the
# second Qwen set (s16). Same code, same seeds and revisions as before; GPU sampling may not give identical texts,
# so C4 is rerun on the regenerated pool (PI 2026-12-18). Worker B: code/run_r_b.sh.
# A: OLMo-2 generation -> second Qwen set (s16) + its teachers -> (wait for pools) s22/s23 data -> C4 seeds 6-10
#    -> s23 coverage runs -> s22a label/confidence runs.
export HF_HOME=${P11_ROOT:-.}/hf HF_HUB_OFFLINE=1 PYTHONPATH=${P11_ROOT:-.}/pylib
cd ${P11_ROOT:-.}
set -e
declare -A NU=([isear]=57 [envent]=31 [goemo_ekman]=57)
for reg in r25 r50 low; do
  for ds in isear envent goemo_ekman; do
    C=results/s13/$ds/$reg; mkdir -p $C/olmo2/gen
    nice -n 19 python code/s1_generate.py --data data/$ds --regime $reg --mode uniform --n_prompts ${NU[$ds]} \
      --gen allenai/OLMo-2-1124-7B-Instruct --out $C/olmo2/gen/uniform.csv
  done
done
for reg in r25 r50 low; do
  for ds in isear envent goemo_ekman; do
    D=data/$ds; O=results/s16/$ds/$reg; mkdir -p $O/gen
    if [ $reg = low ]; then G=results/s1/$ds/gen; else G=results/s10/$ds/$reg/gen; fi
    nice -n 19 python code/s1_generate.py --data $D --regime $reg --mode uniform --n_prompts ${NU[$ds]} --seed 1 --out $O/gen/uniform.csv
    for s in 0 1 2; do
      nice -n 19 python code/train_clf.py --data $D --regime $reg --epochs 10 --seed $s --predict_csv $O/gen/uniform.csv --out $O/teacher/s$s
    done
    test -e $O/gen/qwen2x_mix0.75.csv || python code/r_label_s16.py $O $G/uniform_mix0.75.csv
  done
done
until [ $(ls results/s15/*/*/gen/multi3_mix0.75.csv 2>/dev/null | wc -l) -ge 9 ]; do sleep 300; done
for reg in r25 r50 low; do
  for ds in isear envent goemo_ekman; do
    test -e results/s22/$ds/$reg/gen/conf_rand.csv || python code/s22_build.py $ds $reg
    test -e results/s23/$ds/$reg/gen/cov_far.csv || nice -n 19 python code/s23_cover.py $ds $reg
  done
done
bash code/run_c4_seeds.sh "6 7 8 9 10"
for c in cov_gap cov_near cov_far; do
  for reg in r25 r50 low; do
    for ds in isear envent goemo_ekman; do
      nice -n 19 python code/train_clf.py --data data/$ds --regime $reg --epochs 10 --seed 0 \
        --add results/s23/$ds/$reg/gen/$c.csv --out results/s23/$ds/$reg/$c
    done
  done
done
for c in conf_high conf_rand conf_mid conf_low pool_lsmatch pool_confunif pool_fixedrel pool_shuf pool_soft pool_targmax pool_ls0.5 pool_ls0.9; do
  for reg in r25 r50 low; do
    for ds in isear envent goemo_ekman; do
      nice -n 19 python code/train_clf.py --data data/$ds --regime $reg --epochs 10 --seed 0 \
        --add results/s22/$ds/$reg/gen/$c.csv --out results/s22/$ds/$reg/$c
    done
  done
done
