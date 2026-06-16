#!/usr/bin/env bash
# ============================================================
# Ablation Study Training Pipeline
# 5 Variants × 200,000 Steps on Waxman-150
# ============================================================
# Variants:
#   1. GAT-2 (Full Baseline)
#   2. GAT-1 (Single-layer GAT)
#   3. MLP   (No Graph Attention)
#   4. GAT-2 + No Repulsive Reward
#   5. GAT-2 + Global-Only Reward
# ============================================================

cd "$(dirname "$0")"
export PYTHONPATH=$PYTHONPATH:.
STEPS=100000

echo "=============================================="
echo "  ABLATION STUDY: ${STEPS} steps × 5 variants"
echo "=============================================="

# --- 1. GAT-2 Full Baseline ---
echo "[$(date)] Training: GAT-2 (Full Baseline)..."
export ABLATION_NO_GAT=0
export ABLATION_GAT_LAYERS=2
export ABLATION_NO_REPULSIVE=0
export ABLATION_NO_TASK_AWARE=0
python3 -u main.py \
    --scenario cpn_macro \
    --mode train \
    --env-name Abi \
    --task-config ./configs/cpn_task.yaml \
    --train-config ./configs/cpn_train_fast.yaml \
    --num-env-steps $STEPS \
    --log-dir ./log/ablation/gat2_full \
    --model-save-path ./model/ablation/gat2_full \
    --no-cuda > ./log/ablation/gat2_full.log 2>&1
echo "[$(date)] GAT-2 Full Done."

# --- 2. GAT-1 (Single Layer) ---
echo "[$(date)] Training: GAT-1 (Single Layer)..."
export ABLATION_NO_GAT=0
export ABLATION_GAT_LAYERS=1
export ABLATION_NO_REPULSIVE=0
export ABLATION_NO_TASK_AWARE=0
python3 -u main.py \
    --scenario cpn_macro \
    --mode train \
    --env-name Abi \
    --task-config ./configs/cpn_task.yaml \
    --train-config ./configs/cpn_train_fast.yaml \
    --num-env-steps $STEPS \
    --log-dir ./log/ablation/gat1 \
    --model-save-path ./model/ablation/gat1 \
    --no-cuda > ./log/ablation/gat1.log 2>&1
echo "[$(date)] GAT-1 Done."

# --- 3. MLP (No Graph) ---
echo "[$(date)] Training: MLP (No Graph Attention)..."
export ABLATION_NO_GAT=1
export ABLATION_NO_REPULSIVE=0
export ABLATION_NO_TASK_AWARE=0
python3 -u main.py \
    --scenario cpn_macro \
    --mode train \
    --env-name Abi \
    --task-config ./configs/cpn_task.yaml \
    --train-config ./configs/cpn_train_fast.yaml \
    --num-env-steps $STEPS \
    --log-dir ./log/ablation/mlp \
    --model-save-path ./model/ablation/mlp \
    --no-cuda > ./log/ablation/mlp.log 2>&1
echo "[$(date)] MLP Done."

# --- 4. GAT-2 + No Repulsive Reward ---
echo "[$(date)] Training: GAT-2 (No Repulsive Penalty)..."
export ABLATION_NO_GAT=0
export ABLATION_GAT_LAYERS=2
export ABLATION_NO_REPULSIVE=1
export ABLATION_NO_TASK_AWARE=0
python3 -u main.py \
    --scenario cpn_macro \
    --mode train \
    --env-name Abi \
    --task-config ./configs/cpn_task.yaml \
    --train-config ./configs/cpn_train_fast.yaml \
    --num-env-steps $STEPS \
    --log-dir ./log/ablation/no_repulsive \
    --model-save-path ./model/ablation/no_repulsive \
    --no-cuda > ./log/ablation/no_repulsive.log 2>&1
echo "[$(date)] No Repulsive Done."

# --- 5. GAT-2 + Global Only Reward ---
echo "[$(date)] Training: GAT-2 (Global-Only Reward)..."
export ABLATION_NO_GAT=0
export ABLATION_GAT_LAYERS=2
export ABLATION_NO_REPULSIVE=0
export ABLATION_NO_TASK_AWARE=0
# Override reward_mode via a temp config
cp ./configs/cpn_train_fast.yaml ./configs/cpn_train_ablation_global.yaml
sed -i '' 's/reward_mode: global_local/reward_mode: global_only/' ./configs/cpn_train_ablation_global.yaml
python3 -u main.py \
    --scenario cpn_macro \
    --mode train \
    --env-name Abi \
    --task-config ./configs/cpn_task.yaml \
    --train-config ./configs/cpn_train_ablation_global.yaml \
    --num-env-steps $STEPS \
    --log-dir ./log/ablation/global_only \
    --model-save-path ./model/ablation/global_only \
    --no-cuda > ./log/ablation/global_only.log 2>&1
echo "[$(date)] Global Only Done."

echo "=============================================="
echo "  ALL 5 ABLATION TRAINING RUNS COMPLETE"
echo "=============================================="
