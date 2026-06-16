import argparse
from pathlib import Path


REQUIRED_PATHS = [
    'README.md',
    'ARTIFACT_README.md',
    'requirements-submission.txt',
    'shieldroute/canonical_eval.py',
    'shieldroute/main.py',
    'shieldroute/net_env/cpn_env.py',
    'shieldroute/net_env/cpn_baselines.py',
    'shieldroute/policy_network/macro_model.py',
    'shieldroute/tools/policy/risk_shield.py',
    'shieldroute/tools/trace/trace_workload.py',
    'shieldroute/configs/cpn_task_standard.yaml',
    'shieldroute/configs/cpn_train_bc_finetune_reward_v2_no_wait.yaml',
    'topology/Abi/Topology.txt',
    'topology/GEA/Topology.txt',
    'topology/DialtelecomCz/Topology.txt',
    'topology/Waxman_CloudEdge_300/Topology.txt',
    'topology/Labyrinth_CloudEdge_500/Topology.txt',
    'topology/BA_CloudEdge_1000/Topology.txt',
    'shieldroute/data/trace_driven/abilene_alibaba_trace.csv',
    'shieldroute/data/trace_driven/geant_alibaba_trace.csv',
    'shieldroute/analysis/effect_validation/paper_core_heuristics_1000x10.csv',
    'shieldroute/analysis/effect_validation/paper_core_130k_calibrated_risk_shield_1000x10.csv',
    'shieldroute/analysis/effect_validation/paper_p0_loto_130k_shield_300x3.csv',
    'shieldroute/analysis/effect_validation/core_ablation/formal/summary/core_ablation_success.csv',
    'shieldroute/analysis/effect_validation/trace_driven_abilene_alibaba_sp_lag_cardrl_1000x3.csv',
]

CHECKPOINT_PATHS = [
    'shieldroute/model/effect_pilot_dagger_weighted_mistake_130k_balanced_no_wait/macro_policy.pth',
    'shieldroute/model/effect_pilot_dagger_weighted_mistake_30k_no_wait/macro_policy.pth',
    'shieldroute/model/risk_shield_policy_nearmiss_mixed_policy_context/risk_shield.pt',
]

FORBIDDEN_PATHS = [
    '.conda',
    '.git',
    'legacy',
    'macro',
    'shieldroute/policy_network',
    'shieldroute/data/trace_driven/raw',
    'shieldroute/log',
]


def main():
    parser = argparse.ArgumentParser(description='Check the cleaned ShieldRoute submission artifact.')
    parser.add_argument('--root', default='.', help='artifact root directory')
    parser.add_argument('--allow-missing-checkpoints', action='store_true')
    args = parser.parse_args()

    root = Path(args.root).resolve()
    missing = [path for path in REQUIRED_PATHS if not (root / path).exists()]
    if not args.allow_missing_checkpoints:
        missing.extend(path for path in CHECKPOINT_PATHS if not (root / path).exists())

    forbidden = [path for path in FORBIDDEN_PATHS if (root / path).exists()]

    if missing:
        print('Missing required paths:')
        for path in missing:
            print(f'  - {path}')
    if forbidden:
        print('Forbidden development artifacts found:')
        for path in forbidden:
            print(f'  - {path}')

    if missing or forbidden:
        return 1

    print(f'Submission artifact check passed at {root}')
    print(f'Checked {len(REQUIRED_PATHS)} required paths and {len(CHECKPOINT_PATHS)} checkpoint paths.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
