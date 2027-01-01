# Stage 13 (ACL, seed 0, 10 epochs): does the label mix hold for other generator families?
# Generators: OLMo-2-7B-Instruct and Granite-3.3-8B-Instruct (Qwen2.5-7B is the main run).
# Per cell (dataset x regime): uniform generation per generator with few-shot examples from that regime,
# 3 real-only teachers (seeds 0-2, same as before) score the texts of both generators at once,
# then uniform_soft / uniform_hard / uniform_mix0.75 with seed 0. Real-only runs are reused from results/c2.
export HF_HOME=${P11_ROOT:-.}/hf HF_HUB_OFFLINE=1 PYTHONPATH=${P11_ROOT:-.}/pylib
cd ${P11_ROOT:-.}
set -e
declare -A NU=([isear]=57 [envent]=31 [goemo_ekman]=57)
declare -A GM=([olmo2]=allenai/OLMo-2-1124-7B-Instruct [granite33]=ibm-granite/granite-3.3-8b-instruct)
GENS="olmo2 granite33"
for reg in r25 r50 low; do
  for ds in isear envent goemo_ekman; do
    D=data/$ds; C=results/s13/$ds/$reg; mkdir -p $C
    for g in $GENS; do
      mkdir -p $C/$g/gen
      nice -n 19 python code/s1_generate.py --data $D --regime $reg --mode uniform --n_prompts ${NU[$ds]} \
        --gen ${GM[$g]} --out $C/$g/gen/uniform.csv
    done
    python - $C $GENS <<'PY'
import sys
import pandas as pd
C, gens = sys.argv[1], sys.argv[2:]
pd.concat([pd.read_csv(f"{C}/{g}/gen/uniform.csv") for g in gens]).to_csv(f"{C}/predict.csv", index=False)
PY
    for s in 0 1 2; do
      nice -n 19 python code/train_clf.py --data $D --regime $reg --epochs 10 --seed $s --predict_csv $C/predict.csv --out $C/teacher/s$s
    done
    python - $C $GENS <<'PY'
import json
import sys
import numpy as np
import pandas as pd
C, gens = sys.argv[1], sys.argv[2:]
labels = json.load(open(f"{C}/teacher/s0/result.json"))["labels"]
P = np.mean([np.load(f"{C}/teacher/s{s}/p_extra.npy") for s in range(3)], 0)
o = 0
for g in gens:
    G = pd.read_csv(f"{C}/{g}/gen/uniform.csv")
    p = P[o:o + len(G)]; o += len(G)
    soft = G.copy()
    for i, l in enumerate(labels):
        soft[f"p_{l}"] = p[:, i]
    soft.to_csv(f"{C}/{g}/gen/uniform_soft.csv", index=False)
    G.assign(label=G.target)[["text", "label", "target", "other"]].to_csv(f"{C}/{g}/gen/uniform_hard.csv", index=False)
    mix = soft.copy()
    oh = np.eye(len(labels))[[labels.index(x) for x in G.target]]
    mix[[f"p_{l}" for l in labels]] = 0.75 * p + 0.25 * oh
    mix.to_csv(f"{C}/{g}/gen/uniform_mix0.75.csv", index=False)
    print(C, g, len(G), "teacher argmax = target:", round(float((np.array(labels)[p.argmax(1)] == G.target).mean()), 3))
assert o == len(P)
PY
    for g in $GENS; do
      for lab in soft hard mix0.75; do
        nice -n 19 python code/train_clf.py --data $D --regime $reg --epochs 10 --seed 0 \
          --add $C/$g/gen/uniform_$lab.csv --out $C/$g/uniform_$lab
      done
    done
  done
done
