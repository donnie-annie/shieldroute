#!/usr/bin/env bash
set -euo pipefail

# Clean experiment entrypoint (train + checkpoint eval + baseline compare + plotting)
# You can override defaults, e.g.:
# OUT_DIR=/tmp/compare_reward_success_first TRAIN_STEPS=100000 ./run_success_first_entry.sh
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
"${SCRIPT_DIR}/run_success_first.sh"
