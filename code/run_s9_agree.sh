# Stage 9 exploration (low regime, 10 epochs, seed 0): keep only generated texts whose teacher argmax
# equals the generation target ("agree"), with soft or hard labels. Tests whether the soft/hard gap
# comes from rows where the teacher and the generation intent disagree. Choice on dev only.
export HF_HOME=${P11_ROOT:-.}/hf HF_HUB_OFFLINE=1 PYTHONPATH=${P11_ROOT:-.}/pylib
cd ${P11_ROOT:-.}
for ds in isear envent goemo_ekman; do
  D=data/$ds; R=results/s1/$ds; G=$R/gen
  python - $G <<'PY'
import sys
import pandas as pd
G = sys.argv[1]
t = pd.read_csv(f"{G}/uniform_soft.csv")
pc = [c for c in t if c.startswith("p_")]
keep = t[pc].to_numpy().argmax(1) == [pc.index("p_" + x) for x in t.target]
a = t[keep].copy()
a.to_csv(f"{G}/uniform_agree_soft.csv", index=False)
a.drop(columns=pc).assign(label=a.target).to_csv(f"{G}/uniform_agree_hard.csv", index=False)
print(G, "agree", int(keep.sum()), "/", len(t))
PY
  for k in agree_soft agree_hard; do
    nice -n 19 python code/train_clf.py --data $D --regime low --epochs 10 --seed 0 --add $G/uniform_$k.csv --out $R/uniform_$k
  done
done
