# Config Index

Date: 2026-06-03

This directory contains task, training, trace, pressure, ablation, and pilot
configs. The maintained paper path should not rely on filename memory; use the
generated manifest and audit report instead.

## Main Guidance

- Main/default configs: `cpn_task_standard.yaml`, `cpn_train.yaml`.
- Robustness/diagnostic configs: stress, trace, and SP hotspot configs.
- Appendix/pilot configs: ablation, curriculum, transformer, reward, admission,
  and advanced simulator variants unless promoted by the paper manifest.
- Future-only configs: service-chain and full multi-resource/SFC configs unless
  a complete SFC baseline suite is added.

## Audit Command

From the repository root:

```bash
python3 scripts/audit_configs.py
```

This writes:

- `shieldroute/configs/configs_manifest.json`
- `shieldroute/docs/maintenance/CONFIG_AUDIT.md`
- `shieldroute/analysis/maintenance/config_audit.json`

Use `--fail-on-warnings` only after historical configs have been cleaned up.

