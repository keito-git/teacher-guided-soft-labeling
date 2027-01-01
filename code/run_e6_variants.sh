# E6 (2026-12-31, KBS external review 2): label variants on the E5 pools (code/e6_label.py), students on seeds 1-5,
# 10 epochs as all pooled runs, paired with the E5 runs of SLATE in the same environment (31431 container).
# Analysis only: no variant replaces SLATE (no development selection on these draws).
# Usage: bash code/run_e6_variants.sh <dataset>   (one chain per dataset)
export HF_HOME=${P11_ROOT:-.}/hf HF_HUB_OFFLINE=1 PYTHONPATH=${P11_ROOT:-.}/pylib_torch:${P11_ROOT:-.}/pylib P11_MIN_FREE_GB=12
cd ${P11_ROOT:-.}
set -e
ds=$1
for d in 1 2; do
  for reg in r25 r50 low; do
    C=results/e5/d$d/$ds/$reg
    test -e $C/gen/single.csv || python code/e6_label.py $C
  done
done
for s in 1 2 3 4 5; do
  for c in rank_mean pt_unif rank_unif single; do
    for d in 1 2; do
      for reg in r25 r50 low; do
        C=results/e5/d$d/$ds/$reg
        test -e $C/$c/s$s/result.json || nice -n 19 python code/train_clf.py --data data/${ds}_d$d --regime $reg --epochs 10 \
          --seed $s --add $C/gen/$c.csv --out $C/$c/s$s < /dev/null
      done
    done
  done
done
echo "$(date) E6 chain $ds done"
