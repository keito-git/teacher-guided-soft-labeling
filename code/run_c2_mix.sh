# Confirmation C2 (seeds 0-4, 10 epochs): label mix alpha * teacher soft + (1 - alpha) * one-hot target
# across data sizes r25 / r50 / low (100 per class). alpha is chosen beforehand on dev only: the mean seed-0
# dev macro-F1 over the 9 (dataset, size) cells for alpha in {0.25, 0.5, 0.75}, ties to 0.5.
# r25 / r50: real, uniform_soft, uniform_hard, uniform_mix<alpha>. low: uniform_mix<alpha> (others are in C1).
export HF_HOME=${P11_ROOT:-.}/hf HF_HUB_OFFLINE=1 PYTHONPATH=${P11_ROOT:-.}/pylib
cd ${P11_ROOT:-.}
set -e
AL=$(python - <<'PY'
import json, os
import numpy as np
best = None
for al in ("0.25", "0.5", "0.75"):
    name = "uniform_mix05" if al == "0.5" else f"uniform_mix{al}"
    v = []
    for ds in ("isear", "envent", "goemo_ekman"):
        for reg in ("r25", "r50", "low"):
            R = f"results/s1/{ds}" if reg == "low" else f"results/s10/{ds}/{reg}"
            v.append(json.load(open(f"{R}/{name}/result.json"))["dev_macro_f1"])
    m = float(np.mean(v))
    print(f"alpha {al} mean dev {m:.4f}", file=open("results/c2_alpha_choice.txt", "a"))
    if best is None or m > best[1] + 1e-9:
        best = (al, m)
print(best[0])
PY
)
echo "chosen alpha $AL"
mkname() { [ "$1" = "0.5" ] && echo uniform_mix05 || echo uniform_mix$1; }
MIX=$(mkname $AL)
for s in 0 1 2 3 4; do
  for ds in isear envent goemo_ekman; do
    for reg in r25 r50 low; do
      if [ $reg = low ]; then G=results/s1/$ds/gen; else G=results/s10/$ds/$reg/gen; fi
      O=results/c2/$ds/$reg
      run() { nice -n 19 python code/train_clf.py --data data/$ds --regime $reg --epochs 10 --seed $s --out $O/$1/s$s "${@:2}"; }
      if [ $reg != low ]; then
        run real
        run uniform_soft --add $G/uniform_soft.csv
        run uniform_hard --add $G/uniform_hard.csv
      fi
      run $MIX --add $G/$MIX.csv
    done
  done
done
