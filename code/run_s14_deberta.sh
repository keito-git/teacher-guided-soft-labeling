# Stage 14 (ACL, seed 0, 10 epochs): second classifier family. DeBERTa-v3-base (weights converted to
# safetensors in models/deberta-v3-base) with the Qwen2.5-7B generated texts and the RoBERTa teacher labels.
# Conditions per cell: real / uniform_soft / uniform_hard / uniform_mix0.75.
export HF_HOME=${P11_ROOT:-.}/hf HF_HUB_OFFLINE=1 PYTHONPATH=${P11_ROOT:-.}/pylib
cd ${P11_ROOT:-.}
set -e
M=models/deberta-v3-base
for reg in r25 r50 low; do
  for ds in isear envent goemo_ekman; do
    if [ $reg = low ]; then G=results/s1/$ds/gen; else G=results/s10/$ds/$reg/gen; fi
    R=results/s14/$ds/$reg
    nice -n 19 python code/train_clf.py --model $M --data data/$ds --regime $reg --epochs 10 --seed 0 --out $R/real
    for lab in soft hard mix0.75; do
      nice -n 19 python code/train_clf.py --model $M --data data/$ds --regime $reg --epochs 10 --seed 0 \
        --add $G/uniform_$lab.csv --out $R/uniform_$lab
    done
  done
done
