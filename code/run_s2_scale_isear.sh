# Stage 2 exploration (ISEAR low, 1 seed): does more uniform text with teacher-soft labels help?
# Two extra generation seeds (~2000 texts each) -> x2 (~4000) and x3 (~6000) added texts.
# Selection is on dev only (best-dev checkpoint); test is reported but never used for choice.
export HF_HOME=${P11_ROOT:-.}/hf HF_HUB_OFFLINE=1 PYTHONPATH=${P11_ROOT:-.}/pylib
cd ${P11_ROOT:-.}
set -e
D=data/isear; R=results/s1/isear; G=$R/gen
for s in 1 2; do
  nice -n 19 python code/s1_generate.py --data $D --regime low --mode uniform --n_prompts 57 --seed $s --out $G/uniform_g$s.csv
done
python - <<'PY'
import pandas as pd
G = "results/s1/isear/gen"
old = set(pd.read_csv(f"{G}/uniform.csv").text)
d = pd.concat([pd.read_csv(f"{G}/uniform_g{s}.csv").assign(batch=s) for s in (1, 2)])
d = d[~d.text.isin(old)].drop_duplicates("text")
d.to_csv(f"{G}/uniform_more.csv", index=False)
print("uniform_more", len(d), d.batch.value_counts().to_dict())
PY
for s in 0 1 2; do
  nice -n 19 python code/train_clf.py --data $D --regime low --epochs 10 --seed $s --predict_csv $G/uniform_more.csv --out $R/teacher_more/s$s
done
python code/s1_label.py --gen $G/uniform_more.csv --teachers $R/teacher_more/s0 $R/teacher_more/s1 $R/teacher_more/s2 --scheme soft --out $G/uniform_more_soft.csv
python code/s1_label.py --gen $G/uniform_more.csv --scheme hard --out $G/uniform_more_hard.csv
python - <<'PY'
import pandas as pd
G = "results/s1/isear/gen"
for lab in ("soft", "hard"):
    base = pd.read_csv(f"{G}/uniform_{lab}.csv")
    more = pd.read_csv(f"{G}/uniform_more_{lab}.csv")
    more["batch"] = more.text.map(pd.read_csv(f"{G}/uniform_more.csv").set_index("text").batch)  # hard output drops batch
    pd.concat([base, more[more.batch == 1]]).to_csv(f"{G}/uniform_x2_{lab}.csv", index=False)
    pd.concat([base, more]).to_csv(f"{G}/uniform_x3_{lab}.csv", index=False)
    print(lab, "x2", len(base) + (more.batch == 1).sum(), "x3", len(base) + len(more))
PY
for k in x2 x3; do
  for lab in soft hard; do
    nice -n 19 python code/train_clf.py --data $D --regime low --epochs 10 --seed 0 --add $G/uniform_${k}_${lab}.csv --out $R/uniform_${k}_${lab}
  done
done
