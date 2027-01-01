# C4 rerun on the regenerated pool (PI 2026-12-18): multi3_mix0.75 and multi3_ls0.75 for the given evaluation seeds.
# Same settings as the original code/run_c4_multigen.sh (lost with container 31709). Outputs: results/c4/<ds>/<reg>/<cond>/s<seed>.
# Usage: bash code/run_c4_seeds.sh "1 2 3 4 5"
export HF_HOME=${P11_ROOT:-.}/hf HF_HUB_OFFLINE=1 PYTHONPATH=${P11_ROOT:-.}/pylib
cd ${P11_ROOT:-.}
set -e
for c in multi3_mix0.75 multi3_ls0.75; do
  for s in $1; do
    for reg in r25 r50 low; do
      for ds in isear envent goemo_ekman; do
        nice -n 19 python code/train_clf.py --data data/$ds --regime $reg --epochs 10 --seed $s \
          --add results/s15/$ds/$reg/gen/$c.csv --out results/c4/$ds/$reg/$c/s$s
      done
    done
  done
done
