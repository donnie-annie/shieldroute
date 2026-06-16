#!/usr/bin/env bash
# High-Load Scenario Training Script
# Optimized for 150-node topologies

cd "$(dirname "$0")"

export PYTHONPATH=$PYTHONPATH:.
export ABLATION_NO_GAT=1

echo "Starting High-Load Training (150 nodes)..."
nohup python3 -u main.py \
    --scenario cpn_macro \
    --mode train \
    --env-name Abi \
    --task-config ./configs/cpn_task.yaml \
    --train-config ./configs/cpn_train_fast.yaml \
    --num-env-steps 50000 \
    --reward-log-interval 100 \
    --log-dir ./log/aligned_high_load_train \
    --model-save-path ./model/aligned_high_load_model \
    --no-cuda > training_aligned_high_load.log 2>&1 &

PID=$!
echo "Training started in background. PID: $PID"
echo "Monitoring log: tail -f training_aligned_high_load.log"
echo $PID > aligned_high_load_pid.txt
