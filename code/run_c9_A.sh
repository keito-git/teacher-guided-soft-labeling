# C9 (2026-12-22): one generator (Qwen) with matched-update teacher labels, so the pooling effect is measured with the
# new headline teacher. Seed 0 dev plus seeds 1-10. Waits for its C8 worker (PID 1644239) so P11 keeps two GPU jobs.
export HF_HOME=${P11_ROOT:-.}/hf HF_HUB_OFFLINE=1 PYTHONPATH=${P11_ROOT:-.}/pylib
cd ${P11_ROOT:-.}
while kill -0 1644239 2>/dev/null; do sleep 120; done
for reg in r25 r50 low; do for ds in isear envent goemo_ekman; do
  test -e results/c9/$ds/$reg/gen/onegen_tsteps_mix0.75.csv || python code/c9_make.py $ds $reg
done; done
for s in 0 1 2 3 4 5; do for reg in r25 r50 low; do for ds in isear envent goemo_ekman; do
  O=results/c9/$ds/$reg/onegen_tsteps_mix0.75/s$s
  test -e $O/result.json && continue
  nice -n 19 python code/train_clf.py --data data/$ds --regime $reg --epochs 10 --seed $s --add results/c9/$ds/$reg/gen/onegen_tsteps_mix0.75.csv --out $O
done; done; done
echo "$(date) c9 A done"
