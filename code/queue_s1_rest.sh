while kill -0 2521 2>/dev/null; do sleep 30; done
bash code/run_s1_ds.sh envent 31 > logs/s1_envent.log 2>&1
bash code/run_s1_ds.sh goemo_ekman 57 > logs/s1_goemo.log 2>&1
