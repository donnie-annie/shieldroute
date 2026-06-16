# MEC/CPN Risk-Shield Routing Project

This repository is now maintained as a research codebase for constrained
cloud-edge routing experiments. The active code path is under `shieldroute/`; older
NN-simulator, data-generation, Ryu controller, Mininet testbed, scratch scripts,
and historical root-level outputs are kept under `legacy/`.

The current defensible paper scope is narrower than the early project notes:
the evidence supports a feasibility-conditioned learned routing policy plus a
calibrated policy-near-miss risk shield. It does not support a blanket claim
that the learned policy always beats shortest path or all handcrafted
heuristics.

## Maintained Layout

| Path | Purpose |
| --- | --- |
| `shieldroute/main.py` | Training entry point for the active CPN/MEC routing setup. |
| `shieldroute/canonical_eval.py` | Canonical smoke and baseline evaluation entry point. |
| `shieldroute/net_env/` | Environment, resource accounting, rewards, features, and baselines. |
| `shieldroute/policy_network/` | PPO/GAT policy implementation. |
| `shieldroute/configs/` | Task, training, trace, curriculum, pressure, and ablation configs. |
| `shieldroute/tools/` | Reusable trace, policy, and analysis command-line tools. |
| `shieldroute/experiments/` | Runnable experiment launchers grouped by role. |
| `shieldroute/docs/paper_package/` | Paper-facing tables, manifests, claim map, and manuscript drafts. |
| `shieldroute/docs/reports/` | Experiment reports, mechanism studies, and historical paper notes. |
| `topology/` | Shared topology input still used by the active pipeline. |
| `legacy/` | Archived simulator/testbed code and old root-level artifacts. |

For the detailed structure policy, see `shieldroute/PROJECT_STRUCTURE.md` and
`shieldroute/README.md`.

## Current Paper Claim

Safe main claim:

- A learned graph routing policy can be brittle under topology shift, load
  pressure, and rare legal-action states.
- A calibrated risk shield repairs many learned-policy tail failures while
  keeping interventions auditable.
- Shortest-path, fastest/widest-path, and safe heuristics remain very strong
  under standard workloads, so the paper should emphasize robustness repair,
  calibration, and failure-mode reduction rather than universal superiority.

Important boundary:

- Full `5 x 1000` QNN/shield unseen-transfer on 1000-node topologies is deferred
  because the current CPU implementation is too slow for routine reruns.
- Queue/admission experiments are system-boundary evidence. They should be
  reported separately from pure routing gains because waiting changes the
  offered-load process.
- Full service-function-chain orchestration remains future work unless a
  complete SFC-aware baseline suite is added.

The most useful writing entry point is
`shieldroute/docs/paper_package/CHATGPT_EXPERIMENT_BRIEF.md`.

## Paper Evidence Package

Primary paper files:

| File | Use |
| --- | --- |
| `shieldroute/docs/paper_package/README.md` | Paper package index and writing status. |
| `shieldroute/docs/paper_package/EXPERIMENT_DATA_MANIFEST.md` | Curated evidence file list. |
| `shieldroute/docs/paper_package/paper_results_manifest.json` | Machine-readable evidence and table-builder manifest. |
| `shieldroute/docs/paper_package/CLAIM_EVIDENCE_MAP.md` | Claim-to-evidence map. |
| `shieldroute/docs/paper_package/EXPERIMENT_GAP_ANALYSIS.md` | Completed blocks and deferred scalability boundary. |
| `shieldroute/docs/paper_package/tables/` | Markdown and LaTeX tables for paper use. |
| `shieldroute/docs/reports/SP_MULTIRESOURCE_DYNAMIC_STRESS.md` | Diagnostic showing when SP becomes structurally weak. |
| `shieldroute/docs/reports/HARD_TRACE_STRESS_MECHANISM_VALIDATION.md` | Trace/hard-stress and queue-boundary analysis. |

## Maintenance Commands

Default lightweight test gate:

```bash
scripts/run_tests.sh
```

Include a tiny canonical evaluation smoke:

```bash
scripts/run_tests.sh --with-smoke-eval
```

Lightweight repository checks:

```bash
python3 scripts/maintenance_smoke.py --skip-eval
```

Full maintenance smoke, including dependency check and canonical smoke eval:

```bash
python3 scripts/maintenance_smoke.py
```

Rebuild/check the paper table package from existing curated outputs:

```bash
python3 scripts/reproduce_paper_package.py
```

Check evidence paths without rewriting tables:

```bash
python3 scripts/reproduce_paper_package.py --check-only
```

Canonical evaluation smoke:

```bash
python3 shieldroute/canonical_eval.py --suite smoke
```

## Experiment Entry Points

Use `shieldroute/experiments/README.md` before running historical scripts. In short:

- Use `shieldroute/canonical_eval.py` for routine smoke and baseline checks.
- Use `shieldroute/experiments/evaluation/run_cross_topology_full.sh` for the full
  topology x algorithm matrix.
- Use `shieldroute/experiments/evaluation/run_unseen_topology.sh` for unseen-topology
  transfer checks.
- Use `shieldroute/tools/analysis/*` to rebuild paper tables and focused diagnostics.
- Treat versioned scripts such as `audit_v5.py`, `audit_v8.py`, and
  `final_audit_v10.py` as historical diagnostics unless a paper manifest points
  to them explicitly.

## Artifact Policy

Source, configs, topology definitions, paper docs, and final curated tables can
be committed. Model checkpoints, training logs, raw/generated data, and broad
analysis outputs are local artifacts by default.

Many curated result CSV/JSON files live under ignored `shieldroute/analysis/` paths.
If a result file is part of a release package, stage it intentionally with
`git add -f <path>` and cite the generating command, config, task count, and
seeds in the commit message or release note.

For version-control cleanup after the directory reorganization, see
`shieldroute/docs/maintenance/VERSION_CONTROL_GUIDE.md`.
