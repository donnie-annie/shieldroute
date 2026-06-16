#!/usr/bin/env bash
# GAT-2 v7.0: Candidate Feature Enrichment + Time-Aware Reward
# Scheme 1: 5-dim candidate features (est_completion, path_bottleneck)
# Scheme 2: Time-pressure local reward + gradient failure penalty

cd "$(dirname "$0")"

export PYTHONPATH=$PYTHONPATH:.
export ABLATION_NO_GAT=0
export ABLATION_GAT_LAYERS=2

echo "🚀 Launching GAT-2 v7.0 (Scheme 1+2) Fine-tuning (200k)..."

# Start from marathon base (fresh actor head due to dim change 3→5)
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
    --log-dir ./log/gat2_v7_scheme12 \
    --model-save-path ./model/gat2_v7_scheme12 \
    --no-cuda > finetune_v7.log 2>&1 &

PID=$!
echo "Fine-tuning v7.0 started. PID: $PID"
echo "Log file: finetune_v7.log"
echo $PID > finetune_v7_pid.txt
