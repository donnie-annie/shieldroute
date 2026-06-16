#!/usr/bin/env bash
# Golden Baseline 200k Training Marathon
# Target: 150-node Waxman complexity with 4x Load Density

cd "$(dirname "$0")"

export PYTHONPATH=$PYTHONPATH:.
export ABLATION_NO_GAT=1

echo "Launching 200k Reinforcement Training..."
nohup python3 -u main.py \
    --scenario cpn_macro \
    --mode train \
    --env-name Abi \
    --task-config ./configs/cpn_task.yaml \
    --train-config ./configs/cpn_train_fast.yaml \
    --num-env-steps 200000 \
    --reward-log-interval 200 \
    --log-dir ./log/golden_200k_train \
    --model-save-path ./model/golden_200k_model \
    --no-cuda > training_golden_200k.log 2>&1 &

PID=$!
echo "Training started in background. PID: $PID"
echo "Monitoring log: tail -f training_golden_200k.log"
echo $PID > golden_200k_pid.txt
