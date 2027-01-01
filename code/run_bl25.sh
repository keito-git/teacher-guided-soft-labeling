# Augmentation baselines with 25 real texts per class (review item, 2026-12-19), same methods as run_c1_5seed.sh:
# EDA (made off-server with code/b_eda.py, n_aug = ceil(2000 / #real)), back-translation (Qwen EN-DE-EN, same n_aug rule),
# hidden-state SMOTE and mixup, held-out real texts with teacher-soft or gold labels (n = size of the multi3 pool, capped
# by what train_full has outside train_r25), and real texts only. 10 epochs; seed 0 = development, seeds 1-10 = evaluation.
# Starts after worker A (PID 945765) exits, so P11 keeps at most two GPU jobs.
export HF_HOME=${P11_ROOT:-.}/hf HF_HUB_OFFLINE=1 PYTHONPATH=${P11_ROOT:-.}/pylib
cd ${P11_ROOT:-.}
while kill -0 945765 2>/dev/null; do sleep 300; done
set -e
for ds in isear envent goemo_ekman; do
  D=data/$ds; O=results/bl25/$ds; G=$O/gen; mkdir -p $G
  n=$(python -c "import pandas as pd, math; print(math.ceil(2000 / len(pd.read_csv('$D/train_r25.csv'))))")
  nice -n 19 python code/b_backtrans.py --data $D --regime r25 --n_aug $n --out data/added/bt_${ds}_r25.csv
  test -e $G/unl.csv || python - $ds <<'PY'
import sys
import pandas as pd
ds = sys.argv[1]
full = pd.read_csv(f"data/{ds}/train_full.csv")
r25 = set(pd.read_csv(f"data/{ds}/train_r25.csv").text)
n = len(pd.read_csv(f"results/s15/{ds}/r25/gen/multi3_mix0.75.csv"))
pool = full[~full.text.isin(r25)].drop_duplicates("text")
u = pool.sample(n=min(n, len(pool)), random_state=0)
u.assign(target=u.label, other="")[["text", "target", "other"]].to_csv(f"results/bl25/{ds}/gen/unl.csv", index=False)
u[["text", "label"]].to_csv(f"results/bl25/{ds}/gen/unl_gold.csv", index=False)
print(ds, "held-out real rows", len(u), "of pool size", n)
PY
  for s in 0 1 2; do
    nice -n 19 python code/train_clf.py --data $D --regime r25 --epochs 10 --seed $s --predict_csv $G/unl.csv --out $O/teacher_unl/s$s
  done
  test -e $G/unl_soft.csv || python code/s1_label.py --gen $G/unl.csv --teachers $O/teacher_unl/s0 $O/teacher_unl/s1 $O/teacher_unl/s2 --scheme soft --out $G/unl_soft.csv
done
for s in 0 1 2 3 4 5 6 7 8 9 10; do
  for ds in isear envent goemo_ekman; do
    D=data/$ds; G=results/bl25/$ds/gen; O=results/bl25/$ds
    run() { nice -n 19 python code/train_clf.py --data $D --regime r25 --epochs 10 --seed $s --out $O/$1/s$s "${@:2}"; }
    run real
    run eda --add data/added/eda_${ds}_r25.csv
    run bt --add data/added/bt_${ds}_r25.csv
    run hmix_smote --mix smote
    run hmix_mixup --mix mixup
    run unl_soft --add $G/unl_soft.csv
    run unl_gold --add $G/unl_gold.csv
  done
done
