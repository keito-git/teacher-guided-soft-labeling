# Seed-0 (tuning seed) runs of the regenerated pool, needed as the development reference for s22/s23 (2026-12-19).
# Same settings as code/run_c4_seeds.sh. Starts after worker B (PID 945766) exits, so P11 keeps at most two GPU jobs.
export HF_HOME=${P11_ROOT:-.}/hf HF_HUB_OFFLINE=1 PYTHONPATH=${P11_ROOT:-.}/pylib
cd ${P11_ROOT:-.}
while kill -0 945766 2>/dev/null; do sleep 300; done
bash code/run_c4_seeds.sh "0"
