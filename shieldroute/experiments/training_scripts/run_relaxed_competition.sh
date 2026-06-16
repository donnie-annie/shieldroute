#!/usr/bin/env bash
# MLP vs GAT-2 Architecture Competition (Relaxed HT Baseline)
# Steps per architecture: 20,000

cd "$(dirname "$0")"
export PYTHONPATH=$PYTHONPATH:.

mkdir -p ./model/relaxed_ht/mlp
mkdir -p ./model/relaxed_ht/gat2
mkdir -p ./log/relaxed_ht

echo "=== Competition Start: Relaxed HT Baseline [25, 30] ==="

# 1. MLP Run
echo "Phase A: Training MLP (Ablation) for 20k steps..."
export ABLATION_NO_GAT=1
python3 -u main.py \
    --scenario cpn_macro \
    --mode train \
    --env-name Abi \
    --task-config ./configs/cpn_task.yaml \
    --train-config ./configs/cpn_train_fast.yaml \
    --num-env-steps 20000 \
    --log-dir ./log/relaxed_ht/mlp \
    --model-save-path ./model/relaxed_ht/mlp \
    --no-cuda > ./log/relaxed_ht/mlp_train.log 2>&1

echo "MLP Phase Finished."

# 2. GAT-2 Run
echo "Phase B: Training Dual-layer GAT for 20k steps..."
export ABLATION_NO_GAT=0
export ABLATION_GAT_LAYERS=2
python3 -u main.py \
    --scenario cpn_macro \
    --mode train \
    --env-name Abi \
    --task-config ./configs/cpn_task.yaml \
    --train-config ./configs/cpn_train_fast.yaml \
    --num-env-steps 20000 \
    --log-dir ./log/relaxed_ht/gat2 \
    --model-save-path ./model/relaxed_ht/gat2 \
    --no-cuda > ./log/relaxed_ht/gat2_train.log 2>&1

echo "GAT-2 Phase Finished."
echo "=== Competition Training Completed ==="
