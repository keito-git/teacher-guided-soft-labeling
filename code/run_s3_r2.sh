# Stage 3 exploration (low regime, 10 epochs): second labeling round.
# Students trained on real + uniform_soft (seeds 0-2) relabel the same uniform texts; their mean
# probabilities give uniform_soft_r2, and a new student is trained on real + uniform_soft_r2.
# The three round-1 students also give a 3-seed dev view of uniform_soft. Choice on dev only.
export HF_HOME=${P11_ROOT:-.}/hf HF_HUB_OFFLINE=1 PYTHONPATH=${P11_ROOT:-.}/pylib
cd ${P11_ROOT:-.}
set -e
for ds in isear envent goemo_ekman; do
  D=data/$ds; R=results/s1/$ds; G=$R/gen
  for s in 0 1 2; do
    nice -n 19 python code/train_clf.py --data $D --regime low --epochs 10 --seed $s --add $G/uniform_soft.csv \
      --predict_csv $G/uniform.csv --out $R/r1_uniform_soft/s$s
  done
  python code/s1_label.py --gen $G/uniform.csv --teachers $R/r1_uniform_soft/s0 $R/r1_uniform_soft/s1 $R/r1_uniform_soft/s2 \
    --scheme soft --out $G/uniform_soft_r2.csv
  nice -n 19 python code/train_clf.py --data $D --regime low --epochs 10 --seed 0 --add $G/uniform_soft_r2.csv --out $R/uniform_soft_r2
done
