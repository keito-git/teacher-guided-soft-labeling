# Stage 10b: real-only reference runs (seed 0) for the r25 / r50 regimes of stage 10.
export HF_HOME=${P11_ROOT:-.}/hf HF_HUB_OFFLINE=1 PYTHONPATH=${P11_ROOT:-.}/pylib
cd ${P11_ROOT:-.}
set -e
for k in 25 50; do
  for ds in isear envent goemo_ekman; do
    nice -n 19 python code/train_clf.py --data data/$ds --regime r$k --epochs 10 --seed 0 --out results/s10/$ds/r$k/real
  done
done
