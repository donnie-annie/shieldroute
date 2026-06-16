#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
OUT_JSON="${OUT_JSON:-shieldroute/analysis/effect_validation/cross_topology_algorithms_standard_1000x10.json}"
OUT_CSV="${OUT_CSV:-shieldroute/analysis/effect_validation/cross_topology_algorithms_standard_1000x10.csv}"
TRAIN_CONFIG="${TRAIN_CONFIG:-shieldroute/configs/cpn_train_fast.yaml}"

# Optional learned-policy specs can be appended to this script:
#   bash shieldroute/experiments/evaluation/run_cross_topology_full.sh \
#     --policy "name=qnn,path=shieldroute/model/<run>,use_gat=true,gat_layers=2"

"${PYTHON_BIN}" shieldroute/canonical_eval.py \
  --suite cross_topology_full \
  --train-config "${TRAIN_CONFIG}" \
  --output "${OUT_JSON}" \
  --summary-csv "${OUT_CSV}" \
  "$@"
