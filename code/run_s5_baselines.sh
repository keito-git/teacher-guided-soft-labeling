# Stage 5 baselines (low regime, 10 epochs, seed 0), run after the unlabeled-real control:
# hidden-state SMOTE (EmbSMOTE inside RoBERTa), hidden-state mixup, and back-translation (Qwen EN-DE-EN).
export HF_HOME=${P11_ROOT:-.}/hf HF_HUB_OFFLINE=1 PYTHONPATH=${P11_ROOT:-.}/pylib
cd ${P11_ROOT:-.}
while kill -0 148888 2>/dev/null; do sleep 60; done
set -e
for ds in isear envent goemo_ekman; do
  D=data/$ds; R=results/s1/$ds
  for m in smote mixup; do
    nice -n 19 python code/train_clf.py --data $D --regime low --epochs 10 --seed 0 --mix $m --out $R/hmix_$m
  done
  n=$(python -c "import pandas as pd, math; print(math.ceil(2000 / len(pd.read_csv('$D/train_low.csv'))))")
  nice -n 19 python code/b_backtrans.py --data $D --regime low --n_aug $n --out data/added/bt_${ds}_low.csv
  nice -n 19 python code/train_clf.py --data $D --regime low --epochs 10 --seed 0 --add data/added/bt_${ds}_low.csv --out $R/bt
done
