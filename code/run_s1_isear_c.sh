# Stage 1c (ISEAR low, 1 seed): (i) OOF self-distillation control on real rows, (ii) boundary+uniform soft mixed,
# (iii) group-level selection on soft-labeled generated texts (one run per group, dev NLL gain).
export HF_HOME=${P11_ROOT:-.}/hf HF_HUB_OFFLINE=1 PYTHONPATH=${P11_ROOT:-.}/pylib
cd ${P11_ROOT:-.}
set -e
ds=isear; D=data/$ds; R=results/s1/$ds
T="nice -n 19 python code/train_clf.py --regime low --epochs 10 --seed 0"
python code/s1_oof.py prepare --data $D --regime low --k 5
for i in 0 1 2 3 4; do $T --data ${D}_oof$i --predict_csv ${D}_oof$i/heldout.csv --out $R/oof/f$i; done
python code/s1_oof.py assemble --data $D --regime low --k 5 --runs $R/oof --out $R/oof/soft_real.npy
$T --data $D --soft_real $R/oof/soft_real.npy --out $R/selfdistill_oof
python - <<'PY'
import pandas as pd
R="results/s1/isear/gen"
pd.concat([pd.read_csv(f"{R}/boundary_soft.csv"), pd.read_csv(f"{R}/uniform_soft.csv")]).to_csv(f"{R}/mixed_soft.csv", index=False)
PY
$T --data $D --add $R/gen/mixed_soft.csv --out $R/mixed_soft
$T --data $D --soft_real $R/oof/soft_real.npy --add $R/gen/uniform_soft.csv --out $R/selfdistill_uniform_soft
python code/s2_groups.py split --gen $R/gen/mixed_soft.csv --outdir $R/groups
for f in $R/groups/*.csv; do n=$(basename $f .csv); $T --data $D --add $f --out $R/group_runs/$n; done
python code/s2_groups.py select --data $D --base results/s0/real_hard_e10/$ds/low --groups $R/groups --runs $R/group_runs --out $R/gen/selected_soft.csv
$T --data $D --add $R/gen/selected_soft.csv --out $R/selected_soft
