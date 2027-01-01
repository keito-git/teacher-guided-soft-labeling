# Stage 0: real-only hard-label baseline, RoBERTa-base, seed 0, 3 datasets x 2 regimes. Waits for a free GPU.
export HF_HOME=${P11_ROOT:-.}/hf HF_HUB_OFFLINE=1 PYTHONPATH=${P11_ROOT:-.}/pylib
cd ${P11_ROOT:-.}
for ds in isear envent goemo_ekman; do for rg in low full; do
  nice -n 19 python code/train_clf.py --data data/$ds --regime $rg --seed 0 --out results/s0/real_hard/$ds/$rg --save_probs
done; done
