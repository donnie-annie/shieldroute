#!/usr/bin/env bash
# GAT-2 v8.0: Backbone-Aware Features (Scheme B)
# Node Features: 9-dim (added static degree, dynamic avail, neighbor density)
# GAT Layers: 2 (Back to 2 layers to verify if features solve the bottleneck)

cd "$(dirname "$0")"

export PYTHONPATH=$PYTHONPATH:.
export ABLATION_NO_GAT=0
export ABLATION_GAT_LAYERS=2

echo "🚀 Launching GAT-2 v8.0 (Backbone-Aware Scheme B) Fine-tuning (200k)..."

# Restart from marathon base (GAT input will be re-initialized due to dim mismatch)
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
    --log-dir ./log/gat2_v8_backbone \
    --model-save-path ./model/gat2_v8_backbone \
    --no-cuda > finetune_v8.log 2>&1 &

PID=$!
echo "Fine-tuning v8.0 started. PID: $PID"
echo "Log file: finetune_v8.log"
echo $PID > finetune_v8_pid.txt
