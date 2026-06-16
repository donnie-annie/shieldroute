#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
OUT_JSON="${OUT_JSON:-shieldroute/analysis/effect_validation/unseen_topology_generalization_1000x5.json}"
OUT_CSV="${OUT_CSV:-shieldroute/analysis/effect_validation/unseen_topology_generalization_1000x5.csv}"
TRAIN_CONFIG="${TRAIN_CONFIG:-shieldroute/configs/cpn_train_fast.yaml}"

# Append learned-policy specs when evaluating trained models:
#   bash shieldroute/experiments/evaluation/run_unseen_topology.sh \
#     --policy "name=qnn,path=shieldroute/model/<run>,use_gat=true,gat_layers=2"
"${PYTHON_BIN}" shieldroute/canonical_eval.py \
  --suite unseen_topology \
  --train-config "${TRAIN_CONFIG}" \
  --output "${OUT_JSON}" \
  --summary-csv "${OUT_CSV}" \
  "$@"
