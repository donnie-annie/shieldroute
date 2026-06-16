import argparse
import csv
from pathlib import Path

import yaml

import run_shared_admission_matrix as matrix


ROOT = matrix.ROOT
OUT_ROOT = matrix.common.EV / 'normalized_load_matrix'
PAPER_TABLES = ROOT / 'macro' / 'docs' / 'paper_package' / 'tables'
PAPER_FIGURES = ROOT / 'macro' / 'docs' / 'paper_package' / 'figures'
TARGET_LOADS = {
    'rho_030': 0.30,
    'rho_050': 0.50,
    'rho_070': 0.70,
    'rho_090': 0.90,
}
LOCAL_ADMISSION_OVERRIDES = [
    'enable_admission_control=true',
    'enable_policy_actionable_admission=false',
    'enable_admission_wait=false',
    'admission_wait_max_cycles=0',
    'admission_max_retries=20',
    'enable_queue_aware_admission=false',
    'local_observation_radius=2',
]


def expected_compute_workload(task_config_path):
    with Path(task_config_path).open() as stream:
        config = yaml.safe_load(stream)
    task_types = config['task_types']
    probability_sum = sum(float(item['prob']) for item in task_types.values())
    if probability_sum <= 0:
        raise ValueError('Task probabilities must sum to a positive value')
    expectation = 0.0
    for item in task_types.values():
        low, high = map(float, item['compute_workload'])
        expectation += float(item['prob']) * (low + high) / 2.0
    return expectation / probability_sum


def topology_compute_capacity(topology):
    path = ROOT / 'topology' / topology / 'Compute.txt'
    with path.open(newline='') as stream:
        rows = csv.DictReader(stream)
        capacity = sum(
            float(row['total_compute'])
            for row in rows
            if int(row['is_compute']) == 1
        )
    if capacity <= 0:
        raise ValueError(f'Topology {topology} has no compute capacity')
    return capacity


def duration_scale(target_rho, total_compute, workload_expectation):
    # One task arrives per simulation-time unit. With fixed minimum-compute
    # allocation, expected compute occupancy is E[workload] * duration scale.
    return float(target_rho) * float(total_compute) / float(workload_expectation)


def calibration_rows():
    workload = expected_compute_workload(ROOT / matrix.common.TASK_CONFIG)
    rows = []
    for load, target_rho in TARGET_LOADS.items():
        for topology in matrix.common.TOPOS:
            capacity = topology_compute_capacity(topology)
            scale = duration_scale(target_rho, capacity, workload)
            rows.append({
                'load': load,
                'target_compute_load_ratio': target_rho,
                'topology': topology,
                'total_compute_capacity': capacity,
                'expected_compute_workload': workload,
                'arrival_rate': 1.0,
                'task_duration_scale': scale,
                'implied_compute_load_ratio': workload * scale / capacity,
            })
    return rows


def calibration_lookup():
    return {
        (row['load'], row['topology']): row
        for row in calibration_rows()
    }


def add_overrides(command, load, topology):
    row = calibration_lookup()[(load, topology)]
    overrides = [
        *LOCAL_ADMISSION_OVERRIDES,
        'compute_capacity_scale=1.0',
        'link_capacity_scale=1.0',
        f"task_duration_scale={row['task_duration_scale']:.12g}",
    ]
    for override in overrides:
        command.extend(['--train-config-override', override])


def baseline_job(profile_name, load, topology, force):
    profile = matrix.common.PROFILES[profile_name]
    output_dir = OUT_ROOT / profile_name / load / 'raw'
    output_json = output_dir / f'{topology}_baselines.json'
    command = [
        matrix.PYTHON, 'shieldroute/canonical_eval.py',
        '--topos', topology,
        '--task-configs', matrix.common.TASK_CONFIG,
        '--train-config', matrix.common.TRAIN_CONFIG,
        '--methods', *matrix.common.BASELINE_METHODS,
        '--num-tasks', str(profile['tasks']),
        '--seeds', *map(str, profile['seeds']),
        '--output', str(output_json),
        '--summary-csv', str(output_dir / f'{topology}_baselines.csv'),
    ]
    add_overrides(command, load, topology)
    return matrix.run_job(
        command,
        output_json,
        output_dir / f'{topology}_baselines.log',
        force,
    )


def shield_job(profile_name, load, topology, force):
    profile = matrix.common.PROFILES[profile_name]
    output_dir = OUT_ROOT / profile_name / load / 'raw'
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
    add_overrides(command, load, topology)
    return matrix.run_job(
        command,
        output_json,
        output_dir / f'{topology}_shieldroute.log',
        force,
    )


def write_calibration(profile_name):
    path = OUT_ROOT / profile_name / 'summary' / 'normalized_load_calibration.csv'
    matrix.common.write_csv(
        path,
        calibration_rows(),
        [
            'load', 'target_compute_load_ratio', 'topology',
            'total_compute_capacity', 'expected_compute_workload',
            'arrival_rate', 'task_duration_scale',
            'implied_compute_load_ratio',
        ],
    )


def write_normalized_tables(summary_dir, rows, profile_name, loads):
    lookup = {(row['load'], row['topology'], row['method']): row for row in rows}
    for metric, title, label in (
        ('arrival_success_rate_mean', 'Arrival-accounted success rate', 'arrival'),
        ('accepted_success_rate_mean', 'Accepted-task success rate', 'accepted'),
    ):
        md = [
            f'# Compute-Normalized {title}', '',
            '| Target load | Topology | SP | WP | LAG | GEMORL | CaR-DRL | ShieldRoute |',
            '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
        ]
        tex = [
            r'\begin{table*}[t]', r'\centering', r'\small',
            rf'\caption{{{title} under topology-normalized compute load.}}',
            rf'\label{{tab:normalized_load_{label}_sr}}',
            r'\begin{tabular}{llrrrrrr}', r'\toprule',
            r'Target $\rho_c$ & Topology & SP & WP & LAG & GEMORL & CaR-DRL & ShieldRoute \\',
            r'\midrule',
        ]
        for load in loads:
            target_rho = TARGET_LOADS[load]
            for topology in matrix.common.TOPOS:
                values = [
                    100.0 * float(lookup[(load, topology, method)][metric])
                    for method in matrix.common.METHODS
                ]
                best = max(values)
                tex_cells = [
                    rf'\textbf{{{value:.2f}}}' if abs(value - best) < 1e-9 else f'{value:.2f}'
                    for value in values
                ]
                md_cells = [
                    f'**{value:.2f}**' if abs(value - best) < 1e-9 else f'{value:.2f}'
                    for value in values
                ]
                tex.append(
                    f'{target_rho:.1f} & {matrix.common.TOPO_LABELS[topology]} & '
                    + ' & '.join(tex_cells) + r' \\'
                )
                md.append(
                    f'| {target_rho:.1f} | {matrix.common.TOPO_LABELS[topology]} | '
                    + ' | '.join(md_cells) + ' |'
                )
        note = (
            f'Profile: {profile_name}. The nominal compute offered-load ratio is '
            r'$\rho_c=\lambda E[W]s_d/C_c$ with $\lambda=1$; '
            'task duration is calibrated separately for each topology. All methods use '
            'radius-2 observation and the same basic feasibility admission; waiting and queues are disabled.'
        )
        tex.extend([
            r'\bottomrule', r'\end{tabular}', r'\vspace{2pt}',
            rf'\footnotesize{{{note}}}', r'\end{table*}',
        ])
        md.extend(['', f'Protocol: {note}'])
        tex_text = '\n'.join(tex) + '\n'
        md_text = '\n'.join(md) + '\n'
        tex_name = f'normalized_load_{label}_sr.tex'
        md_name = f'normalized_load_{label}_sr.md'
        (summary_dir / tex_name).write_text(tex_text)
        (summary_dir / md_name).write_text(md_text)
        if profile_name == 'formal':
            PAPER_TABLES.mkdir(parents=True, exist_ok=True)
            (PAPER_TABLES / tex_name).write_text(tex_text)
            (PAPER_TABLES / md_name).write_text(md_text)


def configure_matrix():
    matrix.OUT_ROOT = OUT_ROOT
    matrix.PAPER_TABLES = OUT_ROOT / 'paper_artifacts' / 'tables'
    matrix.PAPER_FIGURES = OUT_ROOT / 'paper_artifacts' / 'figures'
    matrix.LOADS = {load: [] for load in TARGET_LOADS}
    matrix.EXPECTED_ACTIONABLE_ADMISSION = False
    matrix.EXPECTED_LOCAL_OBSERVATION_RADIUS = 2
    matrix.PROTOCOL_DESCRIPTION = (
        'Topology-normalized compute offered load with radius-2 local observation '
        'and basic feasibility admission'
    )
    matrix.baseline_job = baseline_job
    matrix.shield_job = shield_job
    matrix.write_tables = write_normalized_tables


def main():
    parser = argparse.ArgumentParser(
        description='Run the topology-normalized compute-load comparison matrix.'
    )
    parser.add_argument('--phase', choices=['evaluate', 'summarize', 'all'], default='all')
    parser.add_argument('--profile', choices=sorted(matrix.common.PROFILES), default='dev')
    parser.add_argument('--loads', nargs='+', choices=sorted(TARGET_LOADS), default=list(TARGET_LOADS))
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()

    configure_matrix()
    write_calibration(args.profile)
    if args.phase in ('evaluate', 'all'):
        matrix.evaluate(args.profile, args.loads, args.workers, args.force)
    if args.phase in ('summarize', 'all'):
        matrix.summarize(args.profile, args.loads)


if __name__ == '__main__':
    main()
