# Stage 1 exploration for one dataset (1 seed, low regime, 10 epochs): confused pairs from dev,
# boundary vs uniform generation (~2000 texts each), teacher-soft vs hard labels.
# Usage: bash code/run_s1_ds.sh <dataset> <uniform prompts per class>
export HF_HOME=${P11_ROOT:-.}/hf HF_HUB_OFFLINE=1 PYTHONPATH=${P11_ROOT:-.}/pylib
cd ${P11_ROOT:-.}
set -e
ds=$1; nu=$2; D=data/$ds; R=results/s1/$ds
mkdir -p $R/gen
python code/s1_pairs.py --data $D --run results/s0/real_hard_e10/$ds/low --k 5 --out $R/gen/pairs.json
nice -n 19 python code/s1_generate.py --data $D --regime low --mode boundary --pairs $R/gen/pairs.json --n_prompts 40 --out $R/gen/boundary.csv
nice -n 19 python code/s1_generate.py --data $D --regime low --mode uniform --n_prompts $nu --out $R/gen/uniform.csv
for g in boundary uniform; do
  for s in 0 1 2; do
    nice -n 19 python code/train_clf.py --data $D --regime low --epochs 10 --seed $s --predict_csv $R/gen/$g.csv --out $R/teacher_$g/s$s
  done
  python code/s1_label.py --gen $R/gen/$g.csv --teachers $R/teacher_$g/s0 $R/teacher_$g/s1 $R/teacher_$g/s2 --scheme soft --out $R/gen/${g}_soft.csv
  python code/s1_label.py --gen $R/gen/$g.csv --scheme hard --out $R/gen/${g}_hard.csv
  for lab in soft hard; do
    nice -n 19 python code/train_clf.py --data $D --regime low --epochs 10 --seed 0 --add $R/gen/${g}_${lab}.csv --out $R/${g}_${lab}
  done
done
