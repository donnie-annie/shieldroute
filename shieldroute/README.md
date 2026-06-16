# ShieldRoute Code Layout

This directory contains the maintained implementation used by the experiments.

## Entry Points

- `main.py`: training entry point.
- `canonical_eval.py`: smoke and baseline evaluation entry point.
- `project_paths.py`: shared path definitions.

## Core Modules

- `net_env/`: environment, constraints, baselines, reward logic, and resource accounting.
- `policy_network/`: learned routing policy, model layers, PPO code, and rollout storage.
- `tools/`: command-line utilities for traces, analysis, admission, and risk shielding.
- `experiments/`: runnable scripts for training, evaluation, ablation, robustness, and diagnostics.
- `configs/`: task, training, trace, and ablation configurations.
- `data/`: compact workload inputs.
- `analysis/`: curated result summaries.
- `model/`: selected checkpoints used by included evaluations.
