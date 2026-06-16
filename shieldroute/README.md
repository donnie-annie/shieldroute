# Macro Project Layout

`shieldroute/` is the maintained research code path for the analytic CPN/MEC routing
experiments. The repository root keeps shared topology input in `topology/` and
archives old simulator/testbed code in `legacy/`.

## Stable Entry Points

- `main.py` - training entry point for the `cpn_macro` scenario.
- `canonical_eval.py` - canonical baseline and policy evaluation suite.
- `project_paths.py` - shared path constants for future cleanup of hardcoded
  artifact paths.

## Core Code

- `net_env/` - CPN environment, resource accounting, features, rewards, baselines,
  config schema, and shared types.
- `policy_network/` - PPO policy, GAT/MLP model code, rollout storage, and algorithm
  implementation.
- `configs/` - task, training, trace, curriculum, and ablation configs.
- `experiments/topology_gen/` - topology factory helpers and topology generation
  experiments.

## Experiment Code

- `experiments/training_scripts/` - long-running training launchers.
- `experiments/evaluation/` - checkpoint and load-sweep evaluation scripts.
- `experiments/benchmark/` - baseline and cross-topology benchmark scripts.
- `experiments/ablation/` - ablation and topology-trap experiments.
- `experiments/robustness/` - failure and resilience audits.
- `experiments/audit/` - final paper/audit scripts.
- `experiments/diagnosis/` - targeted debugging and failure analysis.
- `experiments/topology_gen/` - topology generation experiments.
- `experiments/finetune/` - finetuning launch scripts.

## Top-Level Research Tools

These remain at the top level because several scripts import them directly or
because published commands reference them:

- `tools/policy/behavior_clone.py` - behavior cloning warm start.
- `tools/policy/learned_admission.py` - learned admission control experiments.
- `tools/policy/risk_shield.py` - risk shield data collection, training,
  calibration, and eval.
- `tools/analysis/pressure_sweep_eval.py`,
  `tools/analysis/plot_pressure_sweep.py` - pressure sweep tooling.
- `tools/trace/trace_workload.py`, `tools/trace/download_trace_sources.py`,
  `tools/trace/expand_trace_topology.py`,
  `tools/trace/trace_segment_diagnostics.py` - trace-driven workload pipeline.
- `tools/analysis/formal_stats.py`, `tools/analysis/paper_tables.py`,
  `tools/analysis/deep_research_analysis.py` - paper table, statistics, and
  evidence-generation utilities.
- `experiments/training_scripts/curriculum_train.py` - curriculum experiment
  launcher.

See `experiments/README.md` before running older versioned audit or ablation
scripts. The current paper package should be checked through:

```bash
python3 scripts/reproduce_paper_package.py
```

## Data And Artifacts

- `data/trace_driven/` - normalized trace workloads and manifests used by configs.
- `analysis/` - evaluation outputs, figures, and paper evidence tables.
- `docs/` - reports, paper package, plots, and submission planning material.
- `model/` - local model checkpoints.
- `log/` - local training logs, run outputs, and legacy checkpoint-style logs.
- `log/archive/` - migrated root logs, PID files, marathon text logs, and other
  historical captured outputs that used to live in `logs/`.
- `analysis/baseline_results_high_load/` - historical high-load baseline result JSON.

`model/`, `log/`, most generated `analysis/` outputs, and maintenance
outputs are treated as local artifacts by default. Commit curated paper evidence
explicitly when needed.

For post-cleanup version-control handling, see
`docs/maintenance/VERSION_CONTROL_GUIDE.md`.
