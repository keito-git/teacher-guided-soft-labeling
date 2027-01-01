# Confirmation C1 (low regime, 10 epochs, seeds 0-4): the fixed method and all controls/baselines
# on three datasets. Method = uniform generated texts + teacher-ensemble soft labels (uniform_soft).
# Dev-best checkpoint per run; test is reported only.
export HF_HOME=${P11_ROOT:-.}/hf HF_HUB_OFFLINE=1 PYTHONPATH=${P11_ROOT:-.}/pylib
cd ${P11_ROOT:-.}
set -e
for s in 0 1 2 3 4; do
  for ds in isear envent goemo_ekman; do
    D=data/$ds; G=results/s1/$ds/gen; O=results/c1/$ds
    run() { nice -n 19 python code/train_clf.py --data $D --regime low --epochs 10 --seed $s --out $O/$1/s$s "${@:2}"; }
    run real
    run uniform_soft --add $G/uniform_soft.csv
    run uniform_hard --add $G/uniform_hard.csv
    run boundary_soft --add $G/boundary_soft.csv
    run unl_soft --add $G/unl_soft.csv
    run unl_gold --add $G/unl_gold.csv
    run eda --add data/added/eda_${ds}_low.csv
    run bt --add data/added/bt_${ds}_low.csv
    run hmix_smote --mix smote
    run hmix_mixup --mix mixup
  done
done
