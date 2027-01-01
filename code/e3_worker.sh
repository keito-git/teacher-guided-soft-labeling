# e3 worker (calibrated teacher, dev selection; copy of s25 worker v4) (30270, local torch 2.8; copy of v3) (2026-12-24, list with P2b code/e3_jobs.txt). Waits for the run of the old worker ($2) first. Two workers share code/e3_jobs.txt; a run is claimed by mkdir of a lock directory.
# PI 2026-12-23: run alongside other projects while at least 12 GB of GPU memory stays free (was 24 GB).
export HF_HOME=${P11_ROOT:-.}/hf HF_HUB_OFFLINE=1 PYTHONPATH=${P11_ROOT:-.}/pylib_torch:${P11_ROOT:-.}/pylib P11_MIN_FREE_GB=12
cd ${P11_ROOT:-.}
mkdir -p locks/e3
while kill -0 $2 2>/dev/null; do sleep 60; done
while read -r O ARGS; do
  test -e $O/result.json && continue
  mkdir locks/e3/$(echo $O | tr / _) 2>/dev/null || continue
  nice -n 19 python code/train_clf.py $ARGS --out $O < /dev/null
done < code/e3_jobs.txt
echo "$(date) worker $1 done"
