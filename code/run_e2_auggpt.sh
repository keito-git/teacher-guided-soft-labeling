# E2 (2026-12-27, KBS): AugGPT-style paraphrase baseline with Qwen2.5-7B-Instruct (code/b_auggpt.py),
# n_aug = ceil(2000 / #real) as for EDA and back-translation, 25 and 100 real texts per class.
# 10 epochs (the added rows already give about 2,000 texts); seed 0 = development, seeds 1-10 = evaluation.
export HF_HOME=${P11_ROOT:-.}/hf PYTHONPATH=${P11_ROOT:-.}/pylib_torch:${P11_ROOT:-.}/pylib P11_MIN_FREE_GB=12
cd ${P11_ROOT:-.}
python - <<'PY'
from huggingface_hub import snapshot_download
print(snapshot_download("Qwen/Qwen2.5-7B-Instruct", allow_patterns=["*.json", "*.safetensors", "*.txt", "merges.txt", "vocab*"]))
PY
export HF_HUB_OFFLINE=1
set -e
for reg in r25 low; do for ds in isear envent goemo_ekman; do
  D=data/$ds
  n=$(python -c "import pandas as pd, math; print(math.ceil(2000 / len(pd.read_csv('$D/train_$reg.csv'))))")
  nice -n 19 python code/b_auggpt.py --data $D --regime $reg --n_aug $n --out data/added/ag_${ds}_$reg.csv
done; done
set +e
for s in 0 1 2 3 4 5 6 7 8 9 10; do for reg in r25 low; do for ds in isear envent goemo_ekman; do
  O=results/e2/$ds/$reg/auggpt/s$s
  test -e $O/result.json || nice -n 19 python code/train_clf.py --data data/$ds --regime $reg --epochs 10 --seed $s \
    --add data/added/ag_${ds}_$reg.csv --out $O < /dev/null
done; done; done
echo "$(date) e2 done"
