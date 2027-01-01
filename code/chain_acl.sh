#!/bin/bash
# Wait for the C2 queue (PID 10250) to end, then run the ACL stages 13 and 14.
cd ${P11_ROOT:-.}
while kill -0 10250 2>/dev/null; do sleep 300; done
bash code/run_resume.sh code/run_s13_gens.sh code/run_s14_deberta.sh
