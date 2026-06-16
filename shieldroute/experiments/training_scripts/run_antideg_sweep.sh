#!/usr/bin/env bash
set -euo pipefail

# Multi-round anti-degradation sweep:
# 1) Run several 50k-step success_first trainings with different (lr, clip, entropy)
# 2) Rank combos by RL(best) success_rate_mean desc, completion_time_mean asc
# 3) Launch a final control experiment using the best combo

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
BASE_TRAIN_CONFIG="${BASE_TRAIN_CONFIG:-./configs/cpn_train_success_first.yaml}"
TRAIN_STEPS="${TRAIN_STEPS:-50000}"
EARLY_STOP_ENABLE="${EARLY_STOP_ENABLE:-1}"
EARLY_STOP_MIN_STEPS="${EARLY_STOP_MIN_STEPS:-10000}"
EARLY_STOP_PATIENCE="${EARLY_STOP_PATIENCE:-8}"
EARLY_STOP_MIN_DELTA="${EARLY_STOP_MIN_DELTA:-0.001}"

SEEDS_SWEEP="${SEEDS_SWEEP:-1 2 3}"
SEEDS_CONTROL="${SEEDS_CONTROL:-1 2 3 4 5}"
SWEEP_EVAL_STEPS="${SWEEP_EVAL_STEPS:-3000}"
SWEEP_CKPT_EVAL_STEPS="${SWEEP_CKPT_EVAL_STEPS:-2000}"
CONTROL_EVAL_STEPS="${CONTROL_EVAL_STEPS:-5000}"
CONTROL_CKPT_EVAL_STEPS="${CONTROL_CKPT_EVAL_STEPS:-3000}"

STAMP="$(date +%Y%m%d_%H%M%S)"
SWEEP_ROOT="${SWEEP_ROOT:-/tmp/antideg_sweep_${STAMP}}"
mkdir -p "$SWEEP_ROOT/configs"

# name:lr:clip:entropy_coef
COMBOS="${COMBOS:-baseline:5e-5:0.2:0.02 stable_a:3e-5:0.15:0.012 stable_b:2e-5:0.12:0.008}"

echo "[sweep] root=$SWEEP_ROOT"
echo "[sweep] combos=$COMBOS"

for combo in $COMBOS; do
    IFS=':' read -r name lr clip entropy <<< "$combo"
    if [ -z "${name:-}" ] || [ -z "${lr:-}" ] || [ -z "${clip:-}" ] || [ -z "${entropy:-}" ]; then
        echo "[error] invalid combo format: $combo" >&2
        exit 1
    fi

    cfg_path="$SWEEP_ROOT/configs/${name}.yaml"
    out_dir="$SWEEP_ROOT/${name}"

    "$PYTHON_BIN" - <<PY
import yaml
base = "$BASE_TRAIN_CONFIG"
out = "$cfg_path"
with open(base, "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
cfg["lr"] = float("$lr")
cfg["clip_param"] = float("$clip")
cfg["entropy_coef"] = float("$entropy")
# Keep a mild entropy anneal and floor for stability.
cfg["entropy_coef_final"] = max(0.001, float("$entropy") * 0.25)
cfg["num_env_steps"] = int("$TRAIN_STEPS")
with open(out, "w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
PY

    echo "[sweep] running combo=$name lr=$lr clip=$clip entropy=$entropy"
    PYTHON_BIN="$PYTHON_BIN" \
    ENV_NAME="$ENV_NAME" \
    TASK_CONFIG="$TASK_CONFIG" \
    TRAIN_CONFIG="$cfg_path" \
    TRAIN_STEPS="$TRAIN_STEPS" \
    EVAL_STEPS="$SWEEP_EVAL_STEPS" \
    CKPT_EVAL_STEPS="$SWEEP_CKPT_EVAL_STEPS" \
    SEEDS="$SEEDS_SWEEP" \
    OUT_DIR="$out_dir" \
    EARLY_STOP_ENABLE="$EARLY_STOP_ENABLE" \
    EARLY_STOP_MIN_STEPS="$EARLY_STOP_MIN_STEPS" \
    EARLY_STOP_PATIENCE="$EARLY_STOP_PATIENCE" \
    EARLY_STOP_MIN_DELTA="$EARLY_STOP_MIN_DELTA" \
    ENABLE_PLOTS=0 \
    bash ./run_success_first.sh

done

"$PYTHON_BIN" - <<PY
import glob
import json
import os

root = "$SWEEP_ROOT"
rows = []
for summary_path in sorted(glob.glob(os.path.join(root, "*", "baseline_eval", "summary.json"))):
    combo = os.path.basename(os.path.dirname(os.path.dirname(summary_path)))
    with open(summary_path, "r", encoding="utf-8") as f:
        arr = json.load(f)
    rl = next((x for x in arr if x.get("method") == "rl_best"), None)
    if rl is None:
        continue
    rows.append({
        "combo": combo,
        "success_rate_mean": float(rl["success_rate_mean"]),
        "success_rate_std": float(rl["success_rate_std"]),
        "completion_time_mean": float(rl["completion_time_mean"]),
        "completion_time_std": float(rl["completion_time_std"]),
    })

if not rows:
    raise RuntimeError("No sweep summary rows found")

rows.sort(key=lambda x: (-x["success_rate_mean"], x["completion_time_mean"]))
summary_json = os.path.join(root, "sweep_summary.json")
with open(summary_json, "w", encoding="utf-8") as f:
    json.dump(rows, f, indent=2)

best = rows[0]
with open(os.path.join(root, "best_combo.txt"), "w", encoding="utf-8") as f:
    f.write(best["combo"] + "\n")

print("[sweep] ranking:")
for r in rows:
    print(r)
print("[sweep] best_combo:", best["combo"])
PY

BEST_NAME="$(head -n 1 "$SWEEP_ROOT/best_combo.txt")"
BEST_CFG="$SWEEP_ROOT/configs/${BEST_NAME}.yaml"
CONTROL_OUT="$SWEEP_ROOT/control_${BEST_NAME}"

echo "[control] launch best combo=$BEST_NAME"
PYTHON_BIN="$PYTHON_BIN" \
ENV_NAME="$ENV_NAME" \
TASK_CONFIG="$TASK_CONFIG" \
TRAIN_CONFIG="$BEST_CFG" \
TRAIN_STEPS="$TRAIN_STEPS" \
EVAL_STEPS="$CONTROL_EVAL_STEPS" \
CKPT_EVAL_STEPS="$CONTROL_CKPT_EVAL_STEPS" \
SEEDS="$SEEDS_CONTROL" \
OUT_DIR="$CONTROL_OUT" \
EARLY_STOP_ENABLE="$EARLY_STOP_ENABLE" \
EARLY_STOP_MIN_STEPS="$EARLY_STOP_MIN_STEPS" \
EARLY_STOP_PATIENCE="$EARLY_STOP_PATIENCE" \
EARLY_STOP_MIN_DELTA="$EARLY_STOP_MIN_DELTA" \
ENABLE_PLOTS=1 \
bash ./run_success_first.sh

echo "[done] sweep artifacts: $SWEEP_ROOT"
echo "[done] control artifacts: $CONTROL_OUT"
