#!/usr/bin/env bash
# Dual-layer GAT vs MLP Architecture Comparison
# Target: 150-node Waxman complexity with 4x Load Density

cd "$(dirname "$0")"

export PYTHONPATH=$PYTHONPATH:.
export ABLATION_NO_GAT=0
export ABLATION_GAT_LAYERS=2

echo "Launching Dual-layer GAT Reinforcement Training (200k)..."
nohup python3 -u main.py \
    --scenario cpn_macro \
    --mode train \
    --env-name Abi \
    --task-config ./configs/cpn_task.yaml \
    --train-config ./configs/cpn_train_fast.yaml \
    --num-env-steps 200000 \
    --reward-log-interval 200 \
    --log-dir ./log/gat_2layer_200k_train \
    --model-save-path ./model/gat_2layer_200k_model \
    --no-cuda > training_gat_200k.log 2>&1 &

PID=$!
echo "GAT-2 Training started in background. PID: $PID"
echo "Monitoring log: tail -f training_gat_200k.log"
echo $PID > gat_200k_pid.txt
