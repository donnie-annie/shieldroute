import argparse
from pathlib import Path

import run_shared_admission_matrix as matrix


ROOT = matrix.ROOT
LOCAL_ROOT = matrix.common.EV / 'local_observation_matrix'
LOCAL_OVERRIDES = [
    'enable_admission_control=true',
    'enable_policy_actionable_admission=false',
    'enable_admission_wait=false',
    'admission_wait_max_cycles=0',
    'admission_max_retries=20',
    'enable_queue_aware_admission=false',
    'local_observation_radius=2',
]


def local_command_overrides(command, load):
    for override in [*LOCAL_OVERRIDES, *matrix.LOADS[load]]:
        command.extend(['--train-config-override', override])


def local_shield_job(profile_name, load, topology, force):
    profile = matrix.common.PROFILES[profile_name]
    output_dir = LOCAL_ROOT / profile_name / load / 'raw'
    output_json = output_dir / f'{topology}_shieldroute.json'
    command = [
        matrix.PYTHON, 'shieldroute/tools/policy/risk_shield.py', 'eval',
        '--topos', topology,
        '--task-config', matrix.common.TASK_CONFIG,
        '--train-config', matrix.common.TRAIN_CONFIG,
        '--policy', f'name=shieldroute,path={matrix.common.POLICY},use_gat=true,gat_layers=2',
        '--risk-model', matrix.common.RISK_MODEL,
        '--threshold', '0.95',
        '--fallback-mode', 'min_risk',
        '--skip-risk-audit-labels',
        '--num-tasks', str(profile['tasks']),
        '--seeds', *map(str, profile['seeds']),
        '--output', str(output_json),
        '--summary-csv', str(output_dir / f'{topology}_shieldroute.csv'),
    ]
    local_command_overrides(command, load)
    return matrix.run_job(
        command,
        output_json,
        output_dir / f'{topology}_shieldroute.log',
        force,
    )


def configure_local_matrix():
    matrix.OUT_ROOT = LOCAL_ROOT
    matrix.PAPER_TABLES = LOCAL_ROOT / 'paper_artifacts' / 'tables'
    matrix.PAPER_FIGURES = LOCAL_ROOT / 'paper_artifacts' / 'figures'
    matrix.EXPECTED_ACTIONABLE_ADMISSION = False
    matrix.EXPECTED_LOCAL_OBSERVATION_RADIUS = 2
    matrix.PROTOCOL_DESCRIPTION = (
        'All methods use the same radius-2 local observation and basic feasibility admission; '
        'global actionable admission is disabled'
    )
    matrix.command_overrides = local_command_overrides
    matrix.shield_job = local_shield_job


def main():
    parser = argparse.ArgumentParser(description='Run the radius-2 local-observation comparison matrix.')
    parser.add_argument('--phase', choices=['evaluate', 'summarize', 'all'], default='all')
    parser.add_argument('--profile', choices=sorted(matrix.common.PROFILES), default='dev')
    parser.add_argument('--loads', nargs='+', choices=sorted(matrix.LOADS), default=list(matrix.LOADS))
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()

    configure_local_matrix()
    if args.phase in ('evaluate', 'all'):
        matrix.evaluate(args.profile, args.loads, args.workers, args.force)
    if args.phase in ('summarize', 'all'):
        matrix.summarize(args.profile, args.loads)


if __name__ == '__main__':
    main()
