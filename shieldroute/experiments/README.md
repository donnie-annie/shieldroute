# Experiment Entry Points

Date: 2026-06-03

This directory contains runnable experiment scripts. Some scripts are current
paper/reproduction entry points; others are historical diagnostics retained for
traceability. Prefer the maintained entry points below unless a report or
manifest explicitly references a historical script.

## Maintained First-Choice Entrypoints

| Purpose | Entrypoint | Notes |
| --- | --- | --- |
| Canonical smoke and baseline eval | `shieldroute/canonical_eval.py` | Preferred daily evaluation entry point. |
| Paper-aligned topology/baseline scope | `paper_topology_baseline_manifest.json` | Defines the main topology matrix, 300-1000 node generated topology scope, and paper baselines. |
| Full cross-topology rerun | `evaluation/run_cross_topology_full.sh` | Use for topology x algorithm matrix reruns. |
| Unseen topology rerun | `evaluation/run_unseen_topology.sh` | Use for unseen-transfer and scalability checks. |
| Paper table rebuild | `../tools/analysis/assemble_experiment_results.py` | Builds full and unseen topology tables. |
| Compact paper tables | `../tools/analysis/build_cross_topology_tables.py` | Builds compact main/appendix comparison tables. |
| Pressure/runtime tables | `../tools/analysis/build_final_supplementary_tables.py` | Builds robustness and runtime tables. |
| SP hotspot diagnostic | `../tools/analysis/sp_hotspot_multitopo.py` | Rebuilds multi-topology SP weakness diagnostic. |
| Risk shield train/eval/calibration | `../tools/policy/risk_shield.py` | Main risk-shield CLI. |
| Trace-driven workload tooling | `../tools/trace/` | Download, normalize, expand, and inspect traces. |

For the paper package, prefer the single wrapper:

```bash
python3 scripts/reproduce_paper_package.py
```

For new paper-facing baseline runs, prefer the canonical suites:

```bash
python3 shieldroute/canonical_eval.py --suite paper_core
python3 shieldroute/canonical_eval.py --suite paper_scale
python3 shieldroute/canonical_eval.py --suite paper_hard_waxman
python3 shieldroute/canonical_eval.py --suite paper_hard_ba
python3 shieldroute/canonical_eval.py --suite paper_hard_ba_no_admission
```

`paper_core` is the main no-wait routing suite, `paper_scale` covers generated
topologies from roughly 300 to 1000 nodes, and `paper_hard_waxman` /
`paper_hard_ba` are the bounded trace-pressure suites for admission and
queueing analysis. `paper_hard_ba_no_admission` is the matched BA pressure
counterfactual with admission disabled. The paper-facing baseline set is KSP,
WP, LAG, GEMORL Offloading, and CaR-DRL.

For the learned BA pressure mechanism check, keep the learned policy and shield
on the same no-wait feature configuration used during training:

```bash
python3 shieldroute/canonical_eval.py \
  --suite paper_hard_ba \
  --train-config shieldroute/configs/cpn_train_bc_finetune_reward_v2_no_wait.yaml \
  --num-tasks 200 \
  --seeds 1 2 3 4 5 \
  --methods ksp \
  --policy "name=dagger30k_pure,path=shieldroute/model/effect_pilot_dagger_weighted_mistake_30k_no_wait/macro_policy.pth,use_gat=true,gat_layers=2" \
  --output shieldroute/analysis/effect_validation/paper_hard_ba_pressure_policy_no_wait_200x5.json \
  --summary-csv shieldroute/analysis/effect_validation/paper_hard_ba_pressure_policy_no_wait_200x5.csv

python3 shieldroute/tools/policy/risk_shield.py eval \
  --topos BA_CloudEdge_1000 \
  --task-config shieldroute/configs/cpn_task_trace_abilene_azure_ba1000_pressure.yaml \
  --train-config shieldroute/configs/cpn_train_bc_finetune_reward_v2_no_wait.yaml \
  --train-config-override compute_capacity_scale=0.4 \
  --train-config-override link_capacity_scale=0.4 \
  --num-tasks 200 \
  --seeds 1 2 3 4 5 \
  --policy "name=dagger30k_pure,path=shieldroute/model/effect_pilot_dagger_weighted_mistake_30k_no_wait/macro_policy.pth,use_gat=true,gat_layers=2" \
  --risk-model shieldroute/model/risk_shield_policy_nearmiss_mixed_policy_context/risk_shield.pt \
  --threshold 0.5 \
  --fallback-mode risk_viability \
  --output shieldroute/analysis/effect_validation/paper_hard_ba_pressure_risk_shield_thr050_200x5.json \
  --summary-csv shieldroute/analysis/effect_validation/paper_hard_ba_pressure_risk_shield_thr050_200x5.csv
```

The corresponding curated snapshot is
`shieldroute/analysis/effect_validation/paper_hard_ba_learned_shield_snapshot_2026-06-06.md`.

## Directory Roles

| Directory | Role | Maintenance status |
| --- | --- | --- |
| `evaluation/` | Evaluation reruns, load sweeps, checkpoint eval, cross-topology scripts | mixed: keep maintained scripts documented above |
| `training_scripts/` | Long-running training launchers | active but expensive |
| `benchmark/` | Older benchmark suites | historical or appendix-only unless cited |
| `ablation/` | Ablation and trap experiments | historical plus selective appendix evidence |
| `robustness/` | Link failure, collapse, cascading failure probes | historical diagnostic |
| `audit/` | Versioned final audit scripts from earlier project phases | historical; avoid as main evidence unless manifest-cited |
| `diagnosis/` | Focused debugging and failure analysis | historical diagnostic |
| `finetune/` | Older fine-tune launchers | historical/negative-result context |
| `topology_gen/` | Topology factory and synthetic topology generation | active utility |

## Historical Script Rule

Versioned names such as `audit_v5_final.py`, `audit_v8_final.py`,
`audit_v71_final.py`, and `final_audit_v10.py` are retained to preserve the
experiment trail. They should not be used as default paper evidence because the
current paper scope is represented by:

- `shieldroute/docs/paper_package/paper_results_manifest.json`
- `shieldroute/docs/paper_package/EXPERIMENT_DATA_MANIFEST.md`
- `shieldroute/docs/paper_package/CLAIM_EVIDENCE_MAP.md`
- `shieldroute/docs/paper_package/EXPERIMENT_GAP_ANALYSIS.md`

If a historical script becomes necessary again, promote it by documenting:

- exact command;
- config file;
- checkpoint;
- topology set;
- task count and seed count;
- output path;
- which paper claim it supports.

## Output Policy

New experiment outputs should write under `shieldroute/analysis/<study_name>/` or
`shieldroute/analysis/effect_validation/` only when they are intended for curated
paper evidence. Training logs and checkpoints should remain under `shieldroute/log/`
and `shieldroute/model/` and are local artifacts by default.
