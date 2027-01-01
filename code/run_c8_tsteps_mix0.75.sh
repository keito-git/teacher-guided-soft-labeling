# C8 (2026-12-22): seeds 1-10 for the two conditions tied best on seed-0 dev (s24 tsteps_mix0.75 0.580145, s22 pool_ls0.9 0.580141).
# Students: 10 epochs on real + pooled texts, same as C4. Skips runs that already have result.json.
export HF_HOME=${P11_ROOT:-.}/hf HF_HUB_OFFLINE=1 PYTHONPATH=${P11_ROOT:-.}/pylib
cd ${P11_ROOT:-.}
for s in 1 2 3 4 5 6 7 8 9 10; do
  for reg in r25 r50 low; do
    for ds in isear envent goemo_ekman; do
      O=results/c8/$ds/$reg/tsteps_mix0.75/s$s
      test -e $O/result.json && continue
      nice -n 19 python code/train_clf.py --data data/$ds --regime $reg --epochs 10 --seed $s --add results/s24/$ds/$reg/gen/tsteps_mix0.75.csv --out $O
    done
  done
done
echo "$(date) c8 tsteps_mix0.75 done"
