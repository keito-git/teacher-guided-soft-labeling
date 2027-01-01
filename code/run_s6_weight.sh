# Stage 6 exploration (low regime, 10 epochs, seed 0): loss weight of the generated rows
# (uniform_soft; real rows keep weight 1). Runs after the stage-5 baselines. Choice on dev only.
export HF_HOME=${P11_ROOT:-.}/hf HF_HUB_OFFLINE=1 PYTHONPATH=${P11_ROOT:-.}/pylib
cd ${P11_ROOT:-.}
while kill -0 169201 2>/dev/null; do sleep 60; done
set -e
for ds in isear envent goemo_ekman; do
  R=results/s1/$ds
  for w in 0.5 0.25; do
    nice -n 19 python code/train_clf.py --data data/$ds --regime low --epochs 10 --seed 0 \
      --add $R/gen/uniform_soft.csv --add_weight $w --out $R/uniform_soft_w$w
  done
done
