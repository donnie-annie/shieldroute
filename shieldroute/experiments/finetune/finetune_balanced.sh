#!/usr/bin/env bash
# GAT2 Multi-Head & Reward Fine-tuning (v5.0)
# Optimization Target: High Success Rate under Balanced Pressure

cd "$(dirname "$0")"

export PYTHONPATH=$PYTHONPATH:.
export ABLATION_NO_GAT=0
export ABLATION_GAT_LAYERS=2

echo "Launching GAT-2 Multi-Head Fine-tuning (200k) on Balanced Pressure..."

# Base model: marathon_1m GAT-2
BASE_MODEL="./model/marathon_1m/gat2"

nohup python3 -u main.py \
    --scenario cpn_macro \
    --mode train \
    --env-name DialtelecomCz \
    --task-config ./configs/cpn_task_standard.yaml \
    --train-config ./configs/cpn_train_fast.yaml \
    --model-load-path $BASE_MODEL \
    --num-env-steps 200000 \
    --reward-log-interval 500 \
    --log-dir ./log/gat2_balanced_v5_fine \
    --model-save-path ./model/gat2_balanced_v5_fine \
    --no-cuda > finetune_v5_balanced.log 2>&1 &

PID=$!
echo "Fine-tuning v5.0 started. PID: $PID"
echo "Log file: finetune_v5_balanced.log"
echo $PID > finetune_v5_pid.txt
