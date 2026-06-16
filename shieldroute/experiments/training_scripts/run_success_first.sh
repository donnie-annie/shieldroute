#!/usr/bin/env bash
set -euo pipefail

# One-command experiment entry:
# 1) Train RL with success-first config
# 2) Evaluate checkpoints and auto-select best checkpoint
# 3) Compare RL(best) vs random_node vs sp_node
# 4) Plot convergence and delay figures

cd "$(dirname "$0")"

PYTHON_BIN="${PYTHON_BIN:-}"
if [ -z "$PYTHON_BIN" ]; then
    PYTHON_BIN="$(command -v python3 || true)"
fi
if [ -z "$PYTHON_BIN" ]; then
    PYTHON_BIN="$(command -v python || true)"
fi
if [ -z "$PYTHON_BIN" ]; then
    echo "[error] Python interpreter not found. Set PYTHON_BIN explicitly." >&2
    exit 1
fi

ENV_NAME="${ENV_NAME:-Abi}"
TASK_CONFIG="${TASK_CONFIG:-./configs/cpn_task.yaml}"
TRAIN_CONFIG="${TRAIN_CONFIG:-./configs/cpn_train_success_first.yaml}"
TRAIN_STEPS="${TRAIN_STEPS:-50000}"
EVAL_STEPS="${EVAL_STEPS:-5000}"
CKPT_EVAL_STEPS="${CKPT_EVAL_STEPS:-3000}"
SEEDS="${SEEDS:-1 2 3 4 5}"
OUT_DIR="${OUT_DIR:-/tmp/compare_reward_success_first}"
EARLY_STOP_ENABLE="${EARLY_STOP_ENABLE:-1}"
EARLY_STOP_MIN_STEPS="${EARLY_STOP_MIN_STEPS:-10000}"
EARLY_STOP_PATIENCE="${EARLY_STOP_PATIENCE:-8}"
EARLY_STOP_MIN_DELTA="${EARLY_STOP_MIN_DELTA:-0.001}"
ENABLE_PLOTS="${ENABLE_PLOTS:-1}"

mkdir -p "$OUT_DIR"

echo "[1/4] Train RL (success-first)"
train_cmd=(
    "$PYTHON_BIN" main.py
        --scenario cpn_macro
        --mode train
        --env-name "$ENV_NAME"
        --task-config "$TASK_CONFIG"
        --train-config "$TRAIN_CONFIG"
        --num-env-steps "$TRAIN_STEPS"
        --reward-log-interval 100
        --log-dir "$OUT_DIR/rl_train"
        --model-save-path "$OUT_DIR/rl_model"
        --benchmark-mode none
    --no-cuda
)

if [ "$EARLY_STOP_ENABLE" != "0" ]; then
    train_cmd+=(
        --early-stop
        --early-stop-min-steps "$EARLY_STOP_MIN_STEPS"
        --early-stop-patience "$EARLY_STOP_PATIENCE"
        --early-stop-min-delta "$EARLY_STOP_MIN_DELTA"
    )
fi

"${train_cmd[@]}"

echo "[2/4] Evaluate checkpoints"
"$PYTHON_BIN" eval_checkpoints.py \
  --main-py ./main.py \
  --env-name "$ENV_NAME" \
  --task-config "$TASK_CONFIG" \
  --train-config "$TRAIN_CONFIG" \
  --num-env-steps "$CKPT_EVAL_STEPS" \
  --seeds $SEEDS \
  --checkpoints-glob "$OUT_DIR/rl_model/step_*" \
  --output-dir "$OUT_DIR/rl_ckpt_eval" \
  --no-cuda

BEST_CKPT="$($PYTHON_BIN - <<PY
import csv
path = '$OUT_DIR/rl_ckpt_eval/summary.csv'
with open(path, 'r', encoding='utf-8') as f:
    row = next(csv.DictReader(f))
print(row['checkpoint'])
PY
)"

BEST_MODEL_DIR="$OUT_DIR/rl_model/$BEST_CKPT"
echo "Best checkpoint: $BEST_CKPT"

echo "[3/4] Baseline comparison (RL(best) vs random/sp)"
"$PYTHON_BIN" - <<PY
import json, os, subprocess, statistics
base = "$OUT_DIR"
py = "$PYTHON_BIN"
main = "./main.py"
seeds = [int(x) for x in "$SEEDS".split()]
methods = [
    ("random_node", None),
    ("sp_node", None),
    ("rl_best", "$BEST_MODEL_DIR"),
]
os.makedirs(os.path.join(base, "baseline_eval"), exist_ok=True)
results = {}
for method, model in methods:
    arr = []
    for s in seeds:
        out = os.path.join(base, "baseline_eval", f"{method}_seed{s}.json")
        cmd = [
            py, main,
            '--scenario', 'cpn_macro',
            '--mode', 'test',
            '--env-name', "$ENV_NAME",
            '--task-config', "$TASK_CONFIG",
            '--train-config', "$TRAIN_CONFIG",
            '--num-env-steps', str($EVAL_STEPS),
            '--task-seed', str(s),
            '--benchmark-mode', 'none' if method == 'rl_best' else method,
            '--save-metrics-json', out,
            '--no-cuda',
        ]
        if model:
            cmd.extend(['--model-load-path', model])
        subprocess.run(cmd, check=True)
        with open(out, 'r', encoding='utf-8') as f:
            arr.append(json.load(f))
    results[method] = arr

summary = []
for method, arr in results.items():
    succ = [m['scheduling_success_rate'] for m in arr]
    comp = [m['completion_time'] for m in arr]
    summary.append({
        'method': method,
        'success_rate_mean': statistics.mean(succ),
        'success_rate_std': statistics.pstdev(succ) if len(succ) > 1 else 0.0,
        'completion_time_mean': statistics.mean(comp),
        'completion_time_std': statistics.pstdev(comp) if len(comp) > 1 else 0.0,
    })
summary.sort(key=lambda x: (-x['success_rate_mean'], x['completion_time_mean']))
out_summary = os.path.join(base, 'baseline_eval', 'summary.json')
with open(out_summary, 'w', encoding='utf-8') as f:
    json.dump(summary, f, indent=2)
print('Saved:', out_summary)
for row in summary:
    print(row)
PY

mkdir -p analysis/figures_success_first
cp "$OUT_DIR"/rl_ckpt_eval/summary.csv analysis/figures_success_first/rl_ckpt_eval_summary.csv
cp "$OUT_DIR"/baseline_eval/summary.json analysis/figures_success_first/baseline_eval_summary.json

if [ "$ENABLE_PLOTS" != "0" ]; then
    echo "[4/4] Plot figures"
    "$PYTHON_BIN" analysis/plot_success_first_results.py --base-dir "$OUT_DIR" --smooth-window 10
    if [ -d "$OUT_DIR/figures" ] && ls "$OUT_DIR"/figures/*.png >/dev/null 2>&1; then
        cp "$OUT_DIR"/figures/*.png analysis/figures_success_first/
    fi
else
    echo "[4/4] Plot figures skipped (ENABLE_PLOTS=0)"
fi

echo "Done. Artifacts: analysis/figures_success_first"
