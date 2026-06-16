#!/usr/bin/env bash
# GAT-2 v7.1: CTDE-Compliant Time-Aware Reward (Scheme 2 only)
# - Local candidate features: purely local (bw, delay, can_offload)
# - Time-pressure reward: training-only, CTDE compliant
# - Gradient failure penalty: training-only, CTDE compliant

cd "$(dirname "$0")"

export PYTHONPATH=$PYTHONPATH:.
export ABLATION_NO_GAT=0
export ABLATION_GAT_LAYERS=2

echo "🚀 Launching GAT-2 v7.1 (CTDE-Compliant Time-Aware Reward) Fine-tuning (200k)..."

# Can load v5.1 weights directly since interface is unchanged (3-dim candidate features)
BASE_MODEL="./model/gat2_balanced_v5_fine"

nohup python3 -u main.py \
    --scenario cpn_macro \
    --mode train \
    --env-name DialtelecomCz \
    --task-config ./configs/cpn_task_standard.yaml \
    --train-config ./configs/cpn_train_fast.yaml \
    --model-load-path $BASE_MODEL \
    --num-env-steps 200000 \
    --reward-log-interval 500 \
    --log-dir ./log/gat2_v71_timeaware \
    --model-save-path ./model/gat2_v71_timeaware \
    --no-cuda > finetune_v71.log 2>&1 &

PID=$!
echo "Fine-tuning v7.1 started. PID: $PID"
echo "Log file: finetune_v71.log"
echo $PID > finetune_v71_pid.txt
