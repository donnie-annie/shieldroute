# ShieldRoute Submission Source Artifact

Generated: 2026-06-16T22:18:23.300700+00:00

This directory is a cleaned source artifact for paper submission. It keeps the
active ShieldRoute code path, final paper topologies, normalized trace inputs,
and a curated subset of result CSVs. It intentionally omits manuscript drafts,
paper-package figures, local conda environments, legacy simulators, raw trace
archives, broad intermediate analysis outputs, training logs, and historical
checkpoints.

## Included

- `shieldroute/net_env/`: CPN/cloud-edge environment and baseline implementations.
- `shieldroute/policy_network/`: policy/model code used by the learned router.
- `shieldroute/tools/`: trace, risk-shield, and analysis utilities.
- `shieldroute/configs/`: paper and smoke-test configurations.
- `topology/`: the six paper-facing topologies.
- `shieldroute/data/trace_driven/`: normalized trace CSVs and manifests only; raw
  GEANT/Abilene/Alibaba/Azure archives are not included.
- `shieldroute/analysis/effect_validation/`: curated CSV summaries needed to audit
  the reported results.

Checkpoints included: `True`.

## Quick Checks

```bash
pip install -r requirements-submission.txt
python3 shieldroute/canonical_eval.py --suite smoke --num-tasks 20 --seeds 1
python3 scripts/check_submission_artifact.py
```

## Notes For Reproducibility

The included CSV files provide the compact audit trail for the reported
results without requiring multi-hour training or rerunning the full 1000-node
CPU experiments. Experiment launchers and reproducibility commands are kept
under `shieldroute/experiments/` and `shieldroute/tools/`.

Raw public trace archives are excluded for size and licensing clarity. Use
`shieldroute/tools/trace/download_trace_sources.py` and the commands in the
paper appendix to rebuild normalized trace
inputs from the original sources.

## Manifest

- Copied files: 306
- Missing optional paths: 0
