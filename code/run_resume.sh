# Resume queue after a GPU loss (NVML "Unknown Error"). Waits until CUDA works again, then reruns the
# listed stage scripts; finished runs are skipped (train_clf checks result.json, generators check the
# output file). If a script fails, it waits for the GPU and retries (at most 20 tries).
# Usage: nohup bash code/run_resume.sh code/run_s5_baselines.sh code/run_s6_weight.sh > logs/resume.log 2>&1 &
export HF_HOME=${P11_ROOT:-.}/hf HF_HUB_OFFLINE=1 PYTHONPATH=${P11_ROOT:-.}/pylib
cd ${P11_ROOT:-.}
gpu_ok() { nvidia-smi > /dev/null 2>&1 && python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2> /dev/null; }
for s in "$@"; do
  for try in $(seq 20); do
    until gpu_ok; do echo "$(date) GPU not available; waiting"; sleep 600; done
    echo "$(date) run $s (try $try)"
    if bash $s; then break; fi
    sleep 60
  done
done
echo "$(date) resume queue done"
