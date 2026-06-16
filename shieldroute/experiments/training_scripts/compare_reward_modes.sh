#!/bin/bash
set -e
cd /home/shieldroute/macro
source /home/shieldroute/venv/bin/activate

for mode in local_only global_only global_local; do
  outdir=/tmp/macro_compare_${mode}
  mkdir -p "$outdir"
  echo "===== running mode=$mode ====="
  /usr/bin/time -p python3 main.py --scenario cpn_macro --mode train --env-name Abi \
    --train-config ./configs/cpn_train_fast.yaml --task-config ./configs/cpn_task.yaml \
    --num-env-steps 1000 --log-dir "$outdir" --model-save-path "$outdir" \
    --device cuda --reward-mode "$mode" --reward-local-weight 1.0 --reward-global-weight 1.0
  echo "done $mode"
  python3 - <<'PY'
import csv, os
f = '/tmp/macro_compare_%s/reward_history.csv'%('$mode')
# for verbose, you can print last lines
with open(f) as f2:
    rows = list(csv.reader(f2))
if len(rows)>1:
    print('mode', '$mode', 'last', rows[-1])
PY
  echo
  # on each iteration the $mode var is expanded by shell
  :

done
