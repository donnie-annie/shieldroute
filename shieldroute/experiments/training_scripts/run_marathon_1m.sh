#!/usr/bin/env bash
# 1,000,000 Step Architectural Marathon: MLP vs GAT-2
# Environment: Waxman-150, Relaxed HT [25, 30], 4x Load

cd "$(dirname "$0")"
export PYTHONPATH=$PYTHONPATH:.

mkdir -p ./model/marathon_1m/mlp
mkdir -p ./model/marathon_1m/gat2
mkdir -p ./log/marathon_1m

echo "=== Marathon Start: 1,000,000 Steps Sequential Training ==="

# 1. MLP Marathon
echo "[$(date)] Phase 1: MLP Marathon (1M steps) initiated..."
export ABLATION_NO_GAT=1
python3 -u main.py \
    --scenario cpn_macro \
    --mode train \
    --env-name Abi \
    --task-config ./configs/cpn_task.yaml \
    --train-config ./configs/cpn_train_marathon.yaml \
    --num-env-steps 1000000 \
    --log-dir ./log/marathon_1m/mlp \
    --model-save-path ./model/marathon_1m/mlp \
    --no-cuda > ./log/marathon_1m/mlp_marathon.log 2>&1

echo "[$(date)] MLP Phase Completed."

# 2. GAT-2 Marathon
echo "[$(date)] Phase 2: GAT-2 Marathon (1M steps) initiated..."
export ABLATION_NO_GAT=0
export ABLATION_GAT_LAYERS=2
python3 -u main.py \
    --scenario cpn_macro \
    --mode train \
    --env-name Abi \
    --task-config ./configs/cpn_task.yaml \
    --train-config ./configs/cpn_train_marathon.yaml \
    --num-env-steps 1000000 \
    --log-dir ./log/marathon_1m/gat2 \
    --model-save-path ./model/marathon_1m/gat2 \
    --no-cuda > ./log/marathon_1m/gat2_marathon.log 2>&1

echo "[$(date)] GAT-2 Phase Completed."
echo "=== Marathon Finished. All Models Secured ==="
