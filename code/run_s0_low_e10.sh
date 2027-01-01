# Stage 0b: low regime needs more epochs (dev F1 still rising at epoch 4). Runs after run_s0.sh ends.
export HF_HOME=${P11_ROOT:-.}/hf HF_HUB_OFFLINE=1 PYTHONPATH=${P11_ROOT:-.}/pylib
cd ${P11_ROOT:-.}
while pgrep -f "bash code/run_s0.sh" >/dev/null; do sleep 60; done
for ds in isear envent goemo_ekman; do
  nice -n 19 python code/train_clf.py --data data/$ds --regime low --seed 0 --epochs 10 --out results/s0/real_hard_e10/$ds/low --save_probs
done
