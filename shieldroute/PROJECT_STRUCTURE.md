# Macro Structure Policy

This file records the intended structure so future experiment additions do not
drift back into a flat, mixed directory.

## Source And Config

| Path | Purpose | Default maintenance status |
| --- | --- | --- |
| `main.py` | Training entry point | checked |
| `canonical_eval.py` | Canonical evaluation entry point | checked |
| `project_paths.py` | Shared path constants | checked |
| `net_env/` | Environment and simulation logic | checked |
| `policy_network/` | Model and PPO implementation | checked |
| `configs/` | YAML/JSON experiment configuration | checked |
| `experiments/topology_gen/` | Topology factories and topology generation experiments | syntax checked |

## Experiments And Tools

| Path | Purpose | Default maintenance status |
| --- | --- | --- |
| `experiments/` | Runnable experiment scripts grouped by role | syntax checked |
| `tools/trace/` | Trace download, normalization, expansion, diagnostics | syntax checked |
| `tools/policy/` | Behavior cloning, admission, risk-shield CLIs | syntax checked |
| `tools/analysis/` | Stats, paper tables, pressure sweeps, evidence CLIs | syntax checked |
| `docs/` | Reports and paper material | not executed |
| `docs/maintenance/` | Version-control and maintenance notes | not executed |

## Data And Artifacts

| Path | Purpose | Version-control guidance |
| --- | --- | --- |
| `data/trace_driven/` | Normalized trace workloads and manifests | commit curated, reproducible inputs only |
| `analysis/` | Generated eval outputs, plots, evidence tables | commit only curated paper evidence |
| `model/` | Checkpoints and learned heads | local artifact by default |
| `log/` | Training logs, run outputs, and historical captured outputs under `log/archive/` | local artifact by default |
| `analysis/baseline_results_high_load/` | Historical result JSON | generated analysis artifact |

## Placement Rules

- New reusable environment/model code goes under `net_env/` or `policy_network/`.
- New runnable experiment scripts go under `experiments/<role>/`, not directly under
  `shieldroute/`.
- New reusable command-line tools go under `tools/<domain>/`, not directly under
  `shieldroute/`.
- New one-off analysis products should write under `analysis/<study_name>/`.
- New checkpoints should write under `model/<run_name>/` and remain untracked unless
  explicitly promoted as a curated release artifact.
- New trace files should include a manifest next to the generated CSV.
- Paper-facing result tables should be reproducible through
  `scripts/reproduce_paper_package.py` and listed in
  `docs/paper_package/paper_results_manifest.json`.

## Layout Guard

`scripts/maintenance_smoke.py` includes a top-level allowlist for `shieldroute/`.
If a new top-level file or directory is intentional, update both this policy and
the allowlist in that script. Otherwise, place it under the appropriate existing
subdirectory.
