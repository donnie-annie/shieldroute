#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

python3 -m unittest discover -s tests
python3 -m py_compile \
  shieldroute/canonical_eval.py \
  shieldroute/net_env/cpn_env.py \
  shieldroute/net_env/config_schema.py \
  shieldroute/net_env/cpn_baselines.py \
  shieldroute/tools/policy/risk_shield.py \
  tests/test_config_schema.py \
  tests/test_maintenance_classification.py \
  tests/test_paper_manifest.py \
  tests/test_risk_shield_fast_path.py \
  tests/test_trace_workload_scaling.py
python3 -m json.tool shieldroute/experiments/paper_topology_baseline_manifest.json >/dev/null

if [[ "${1:-}" == "--with-smoke-eval" ]]; then
  python3 shieldroute/canonical_eval.py \
    --suite smoke \
    --num-tasks 5 \
    --output /tmp/macro_canonical_smoke.json \
    --summary-csv /tmp/macro_canonical_smoke.csv
fi
