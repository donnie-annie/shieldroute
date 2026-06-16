#!/usr/bin/env bash
# GAT-2 v6.0 Depth-4 Architecture Fine-tuning
# Focus: Solving Deadline Violations via Increased Receptive Field (4-hop)

cd "$(dirname "$0")"

export PYTHONPATH=$PYTHONPATH:.
export ABLATION_NO_GAT=0
export ABLATION_GAT_LAYERS=4

echo "🚀 Launching GAT-2 v6.0 Depth-4 (Initial Residual) Fine-tuning (200k)..."

# Initializing from v5.1 weights to maintain stable base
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
    --log-dir ./log/gat2_balanced_v6_depth4 \
    --model-save-path ./model/gat2_balanced_v6_depth4 \
    --no-cuda > finetune_v6_depth4.log 2>&1 &

PID=$!
echo "Fine-tuning v6.0 started. PID: $PID"
echo "Log file: finetune_v6_depth4.log"
echo $PID > finetune_v6_pid.txt
