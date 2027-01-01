# W8 (2026-12-20): stop the 25-per-class baselines (W3, code/run_bl25.sh) after seed 4, so that they use seeds 0-4
# like the 100-per-class baselines, then run C7 (matched-update SMOTE / mixup) in the freed GPU slot.
cd ${P11_ROOT:-.}
until [ -e results/bl25/goemo_ekman/unl_gold/s4/result.json ]; do sleep 120; done
tree() { for c in $(ps -o pid= --ppid $1); do tree $c; done; echo $1; }
for p in $(tree 1062398); do kill $p 2>/dev/null; done
echo "$(date) W3 stopped after bl25 seed 4"
sed 's/^while kill -0 1224278.*$//' code/run_c7_hmix_steps.sh > code/run_c7_now.sh
bash code/run_resume.sh code/run_c7_now.sh
