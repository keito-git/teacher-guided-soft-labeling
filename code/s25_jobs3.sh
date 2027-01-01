# s25 job list (2026-12-23, external review 3). One line per run: <out dir> <train_clf.py args>. Order = priority.
cd ${P11_ROOT:-.}
ep() { python -c "
import math, pandas as pd
r = len(pd.read_csv('data/$1/train_$2.csv')); p = len(pd.read_csv('results/s15/$1/$2/gen/multi3_mix0.75.csv'))
print(round(10 * math.ceil((r + p) / 32) / math.ceil(r / 32)))"; }
RD="--predict_csv data/envent_reader/reader.csv"
pr() { [ "$1" = envent ] && echo "$RD"; }
add() { echo "$1 --data data/$2 --regime $3 --epochs 10 --seed $4 --add $5 $(pr $2)"; }
REGS="r25 r50 low"; DSS="isear envent goemo_ekman"
# P1: finish C8
for s in $(seq 1 10); do for reg in $REGS; do for ds in $DSS; do
  add results/c8/$ds/$reg/tsteps_mix0.75/s$s $ds $reg $s results/s24/$ds/$reg/gen/tsteps_mix0.75.csv
  add results/c8/$ds/$reg/pool_ls0.9/s$s $ds $reg $s results/s22/$ds/$reg/gen/pool_ls0.9.csv
done; done; done
# P2: crowd-enVent with reader predictions (existing conditions rerun, plus the mixing-weight sweep)
for s in $(seq 1 10); do for reg in $REGS; do
  ds=envent; R=results/s25r/$ds/$reg
  echo "$R/real_steps/s$s --data data/$ds --regime $reg --epochs $(ep $ds $reg) --seed $s $RD"
  add $R/tsteps_mix0.75/s$s $ds $reg $s results/s24/$ds/$reg/gen/tsteps_mix0.75.csv
  add $R/pool_ls0.9/s$s $ds $reg $s results/s22/$ds/$reg/gen/pool_ls0.9.csv
  add $R/multi3_ls0.75/s$s $ds $reg $s results/s15/$ds/$reg/gen/multi3_ls0.75.csv
  add $R/multi3_mix0.75/s$s $ds $reg $s results/s15/$ds/$reg/gen/multi3_mix0.75.csv
  add $R/tsteps_soft/s$s $ds $reg $s results/s24/$ds/$reg/gen/tsteps_soft.csv
  for c in tsteps_hard tsteps_mix0.25 tsteps_mix0.5; do add $R/$c/s$s $ds $reg $s results/s25/$ds/$reg/gen/$c.csv; done
done; done
# P2b (2026-12-24, review 4): agreement-dependent mixing weight, seed 0 dev then seeds 1-3
for s in 0 1 2 3; do for reg in $REGS; do for ds in $DSS; do
  add results/s25/$ds/$reg/tsteps_agree/s$s $ds $reg $s results/s25/$ds/$reg/gen/tsteps_agree.csv
done; done; done
# P3: C9 (one generator, matched-update teacher)
for s in $(seq 0 10); do for reg in $REGS; do for ds in $DSS; do
  add results/c9/$ds/$reg/onegen_tsteps_mix0.75/s$s $ds $reg $s results/c9/$ds/$reg/gen/onegen_tsteps_mix0.75.csv
done; done; done
# P4: mixing-weight sweep on all cells (seed 0 dev check, then seeds 1-3; crowd-enVent seeds 1-10 are in P2)
# 2026-12-24: trimmed for time (about 8 runs per hour on the shared GPU); seeds 4-5 of P4 run last.
for s in 0 1 2 3; do for reg in $REGS; do for ds in $DSS; do
  [ $ds = envent ] && [ $s -gt 0 ] && continue
  for c in tsteps_hard tsteps_mix0.25 tsteps_mix0.5; do add results/s25/$ds/$reg/$c/s$s $ds $reg $s results/s25/$ds/$reg/gen/$c.csv; done
  [ $s -gt 0 ] && add results/s25/$ds/$reg/tsteps_soft/s$s $ds $reg $s results/s24/$ds/$reg/gen/tsteps_soft.csv
done; done; done
# P5-P7: decomposition, temperature, equal size (seeds 1-3)
for s in 1 2 3; do for reg in $REGS; do for ds in $DSS; do
  for c in tsteps_confunif tsteps_lsmatch tsteps_fixedrel tsteps_shuf t10sharp_mix0.75 tstflat_mix0.75 tsteps_size1_Q tsteps_size1_QOG; do
    add results/s25/$ds/$reg/$c/s$s $ds $reg $s results/s25/$ds/$reg/gen/$c.csv
  done
done; done; done
# P4 tail: seeds 4-5
for s in 4 5; do for reg in $REGS; do for ds in isear goemo_ekman; do
  for c in tsteps_hard tsteps_mix0.25 tsteps_mix0.5; do add results/s25/$ds/$reg/$c/s$s $ds $reg $s results/s25/$ds/$reg/gen/$c.csv; done
  add results/s25/$ds/$reg/tsteps_soft/s$s $ds $reg $s results/s24/$ds/$reg/gen/tsteps_soft.csv
done; done; done
