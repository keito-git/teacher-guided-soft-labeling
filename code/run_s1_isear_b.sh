# Stage 1 exploration, part b (resume after GPU loss on 31485): EDA and generation are done.
# Teacher = mean of 3 real-only learners (seeds 0-2) scored on the cleaned generated texts; then 4 training runs.
export HF_HOME=${P11_ROOT:-.}/hf HF_HUB_OFFLINE=1 PYTHONPATH=${P11_ROOT:-.}/pylib
cd ${P11_ROOT:-.}
set -e
ds=isear; D=data/$ds; R=results/s1/$ds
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
grep -h RESULT logs/s1_isear_b.log
