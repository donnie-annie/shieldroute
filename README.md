# ShieldRoute

ShieldRoute is a research prototype for risk-aware routing in cloud-edge
networks. It includes the routing environment, baseline algorithms, learned
policy code, risk-shield utilities, paper topologies, normalized trace inputs,
and curated result summaries.

## Setup

```bash
pip install -r requirements-submission.txt
```

## Quick Check

```bash
python3 shieldroute/canonical_eval.py --suite smoke --num-tasks 20 --seeds 1
python3 scripts/check_submission_artifact.py
```

## Main Layout

| Path | Description |
| --- | --- |
| `shieldroute/net_env/` | Routing environment, constraints, rewards, and baselines. |
| `shieldroute/policy_network/` | Learned policy and PPO/GNN model code. |
| `shieldroute/tools/` | Trace, analysis, admission, and risk-shield utilities. |
| `shieldroute/experiments/` | Experiment launchers for training, evaluation, ablation, and robustness tests. |
| `shieldroute/configs/` | Experiment and workload configurations. |
| `shieldroute/data/trace_driven/` | Normalized trace-driven workload inputs. |
| `shieldroute/analysis/effect_validation/` | Curated result summaries used for paper tables and diagnostics. |
| `topology/` | Paper-facing network topologies. |

## Reproducibility

The repository contains compact inputs and curated outputs for auditing the
reported results. Large raw traces, local logs, and intermediate training
artifacts are not included.
