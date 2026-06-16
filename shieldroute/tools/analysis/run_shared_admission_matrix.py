import argparse
import csv
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import run_no_admission_matrix as common


ROOT = common.ROOT
PYTHON = common.PYTHON
OUT_ROOT = common.EV / 'shared_admission_matrix'
PAPER_TABLES = ROOT / 'macro' / 'docs' / 'paper_package' / 'tables'
PAPER_FIGURES = ROOT / 'macro' / 'docs' / 'paper_package' / 'figures'

SHARED_ADMISSION_OVERRIDES = [
    'enable_admission_control=true',
    'enable_policy_actionable_admission=true',
    'enable_admission_wait=false',
    'admission_wait_max_cycles=0',
    'admission_max_retries=100',
    'enable_queue_aware_admission=false',
]
EXPECTED_ACTIONABLE_ADMISSION = True
EXPECTED_LOCAL_OBSERVATION_RADIUS = 0
PROTOCOL_DESCRIPTION = 'All methods share feasibility + actionable admission'

LOADS = {
    'standard': [],
    'heavy': ['compute_capacity_scale=0.7', 'link_capacity_scale=0.7'],
    'overload': [
        'compute_capacity_scale=0.2',
        'link_capacity_scale=0.2',
        'task_duration_scale=20.0',
        'admission_max_retries=10',
    ],
}


def command_overrides(command, load):
    for override in [*SHARED_ADMISSION_OVERRIDES, *LOADS[load]]:
        command.extend(['--train-config-override', override])


def run_job(command, expected, log_path, force):
    if expected.exists() and not force:
        return f'[resume] {expected.relative_to(ROOT)}'
    expected.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.setdefault('MPLCONFIGDIR', '/tmp/macro_matplotlib')
    with log_path.open('w') as log:
        result = subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )
    if result.returncode:
        tail = '\n'.join(log_path.read_text().splitlines()[-30:])
        raise RuntimeError(f'Command failed ({result.returncode}): {" ".join(command)}\n{tail}')
    return f'[done] {expected.relative_to(ROOT)}'


def baseline_job(profile_name, load, topology, force):
    profile = common.PROFILES[profile_name]
    output_dir = OUT_ROOT / profile_name / load / 'raw'
    output_json = output_dir / f'{topology}_baselines.json'
    command = [
        PYTHON, 'shieldroute/canonical_eval.py',
        '--topos', topology,
        '--task-configs', common.TASK_CONFIG,
        '--train-config', common.TRAIN_CONFIG,
        '--methods', *common.BASELINE_METHODS,
        '--num-tasks', str(profile['tasks']),
        '--seeds', *map(str, profile['seeds']),
        '--output', str(output_json),
        '--summary-csv', str(output_dir / f'{topology}_baselines.csv'),
    ]
    command_overrides(command, load)
    return run_job(command, output_json, output_dir / f'{topology}_baselines.log', force)


def shield_job(profile_name, load, topology, force):
    profile = common.PROFILES[profile_name]
    output_dir = OUT_ROOT / profile_name / load / 'raw'
    output_json = output_dir / f'{topology}_shieldroute.json'
    command = [
        PYTHON, 'shieldroute/tools/policy/risk_shield.py', 'eval',
        '--topos', topology,
        '--task-config', common.TASK_CONFIG,
        '--train-config', common.TRAIN_CONFIG,
        '--policy', f'name=shieldroute,path={common.POLICY},use_gat=true,gat_layers=2',
        '--risk-model', common.RISK_MODEL,
        '--threshold', '0.95',
        '--fallback-mode', 'risk_viability',
        '--num-tasks', str(profile['tasks']),
        '--seeds', *map(str, profile['seeds']),
        '--output', str(output_json),
        '--summary-csv', str(output_dir / f'{topology}_shieldroute.csv'),
    ]
    command_overrides(command, load)
    return run_job(command, output_json, output_dir / f'{topology}_shieldroute.log', force)


def evaluate(profile_name, loads, workers, force):
    jobs = []
    for load in loads:
        for topology in common.TOPOS:
            jobs.extend([
                (baseline_job, profile_name, load, topology, force),
                (shield_job, profile_name, load, topology, force),
            ])
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = [executor.submit(*job) for job in jobs]
        for future in as_completed(futures):
            print(future.result(), flush=True)


def validate_shared_admission(run, source):
    metrics = run['metrics']
    routing = metrics.get('resource_routing', {})
    queue = metrics.get('admission_queue', {})
    admission = metrics.get('admission', {})
    problems = []
    if bool(routing.get('policy_actionable_admission', False)) != EXPECTED_ACTIONABLE_ADMISSION:
        problems.append('unexpected actionable admission setting')
    if int(routing.get('local_observation_radius', 0) or 0) != EXPECTED_LOCAL_OBSERVATION_RADIUS:
        problems.append('unexpected local observation radius')
    if routing.get('admission_wait', False):
        problems.append('admission wait enabled')
    if int(routing.get('admission_wait_max_cycles', 0) or 0) != 0:
        problems.append('wait cycles nonzero')
    if routing.get('queue_aware_admission', False) or queue.get('enabled', False):
        problems.append('queue admission enabled')
    if float(admission.get('waits', 0) or 0) != 0 or float(admission.get('wait_time', 0) or 0) != 0:
        problems.append('wait event observed')
    if problems:
        raise RuntimeError(f'Shared-admission protocol violation in {source}: {problems}')


def load_runs(profile_name, loads):
    runs = []
    for load in loads:
        raw_dir = OUT_ROOT / profile_name / load / 'raw'
        for topology in common.TOPOS:
            sources = [
                (raw_dir / f'{topology}_baselines.json', None),
                (raw_dir / f'{topology}_shieldroute.json', 'shieldroute'),
            ]
            for source, override in sources:
                payload = json.loads(source.read_text())
                for run in payload['runs']:
                    validate_shared_admission(run, source.relative_to(ROOT))
                    method = override or run.get('raw_method', run['method'])
                    if method in common.METHODS:
                        runs.append({
                            'load': load,
                            'topology': topology,
                            'seed': int(run['seed']),
                            'method': method,
                            'metrics': run['metrics'],
                        })
    return runs


def derived_metrics(metrics):
    admitted = int(metrics.get('num_tasks', 0) or 0)
    successes = int(metrics.get('num_success', 0) or 0)
    rejects = int(metrics.get('admission', {}).get('rejects', 0) or 0)
    offered = admitted + rejects
    return {
        'accepted_sr': successes / max(1, admitted),
        'arrival_sr': successes / max(1, offered),
        'admission_rate': admitted / max(1, offered),
        'reject_rate': rejects / max(1, offered),
        'offered_arrivals': offered,
        'admitted_tasks': admitted,
        'rejects': rejects,
        'successes': successes,
    }


def add_metric_holm(rows):
    families = {}
    for index, row in enumerate(rows):
        key = (row['metric'], row['load'], row['topology'])
        families.setdefault(key, []).append(index)
    for indexes in families.values():
        ordered = sorted(indexes, key=lambda index: rows[index]['bootstrap_p_two_sided'])
        running = 0.0
        total = len(ordered)
        for rank, index in enumerate(ordered):
            adjusted = min(1.0, (total - rank) * rows[index]['bootstrap_p_two_sided'])
            running = max(running, adjusted)
            rows[index]['holm_p_adjusted'] = running


def write_tables(summary_dir, rows, profile_name, loads):
    lookup = {(row['load'], row['topology'], row['method']): row for row in rows}
    for metric, title, label in (
        ('arrival_success_rate_mean', 'Arrival-accounted success rate', 'arrival'),
        ('accepted_success_rate_mean', 'Accepted-task success rate', 'accepted'),
    ):
        md = [
            f'# Shared-Admission {title}', '',
            '| Load | Topology | SP | WP | LAG | GEMORL | CaR-DRL | ShieldRoute |',
            '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
        ]
        tex = [
            r'\begin{table*}[t]', r'\centering', r'\small',
            rf'\caption{{{title} under the shared admission gate.}}',
            rf'\label{{tab:shared_admission_{label}_sr}}',
            r'\begin{tabular}{llrrrrrr}', r'\toprule',
            r'Load & Topology & SP & WP & LAG & GEMORL & CaR-DRL & ShieldRoute \\',
            r'\midrule',
        ]
        for load in loads:
            for topology in common.TOPOS:
                values = [100.0 * float(lookup[(load, topology, method)][metric]) for method in common.METHODS]
                best = max(values)
                cells = [rf'\textbf{{{value:.2f}}}' if abs(value - best) < 1e-9 else f'{value:.2f}' for value in values]
                md_cells = [f'**{value:.2f}**' if abs(value - best) < 1e-9 else f'{value:.2f}' for value in values]
                tex.append(f'{load.title()} & {common.TOPO_LABELS[topology]} & ' + ' & '.join(cells) + r' \\')
                md.append(f'| {load.title()} | {common.TOPO_LABELS[topology]} | ' + ' | '.join(md_cells) + ' |')
        note = (
            f'Profile: {profile_name}. {PROTOCOL_DESCRIPTION}; '
            'waiting and queues are disabled. Heavy uses 0.7x compute/link capacity. '
            'Overload uses 0.2x compute/link capacity, 20x task duration, and 10 admission attempts. '
            'Arrival-accounted SR counts rejected arrivals as failures.'
        )
        tex.extend([r'\bottomrule', r'\end{tabular}', r'\vspace{2pt}', rf'\footnotesize{{{note}}}', r'\end{table*}'])
        md.extend(['', f'Protocol: {note}'])
        tex_text = '\n'.join(tex) + '\n'
        md_text = '\n'.join(md) + '\n'
        (summary_dir / f'shared_admission_{label}_sr.tex').write_text(tex_text)
        (summary_dir / f'shared_admission_{label}_sr.md').write_text(md_text)
        if profile_name == 'formal':
            PAPER_TABLES.mkdir(parents=True, exist_ok=True)
            (PAPER_TABLES / f'shared_admission_{label}_sr.tex').write_text(tex_text)
            (PAPER_TABLES / f'shared_admission_{label}_sr.md').write_text(md_text)


def plot_results(rows, loads):
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/macro_matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LogNorm

    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 8.2, 'axes.titlesize': 9.2,
        'xtick.labelsize': 7.2, 'ytick.labelsize': 7.2,
        'figure.dpi': 300, 'savefig.dpi': 600, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    })
    lookup = {(row['load'], row['topology'], row['method']): row for row in rows}
    fig, axes = plt.subplots(len(loads), 2, figsize=(8.25, 2.8 * len(loads)), constrained_layout=True)
    if len(loads) == 1:
        axes = np.array([axes])
    specs = []
    for load in loads:
        specs.extend([
            (load, 'accepted_success_rate_mean', f'Accepted-task SR: {load}'),
            (load, 'arrival_success_rate_mean', f'Arrival-accounted SR: {load}'),
        ])
    for panel, (ax, (load, metric, title)) in enumerate(zip(axes.flat, specs)):
        values = np.array([
            [100.0 * float(lookup[(load, topology, method)][metric]) for method in common.METHODS]
            for topology in common.TOPOS
        ])
        failure = np.maximum(100.0 - values, 0.01)
        image = ax.imshow(failure, cmap='YlOrRd', norm=LogNorm(vmin=0.01, vmax=max(99.0, float(failure.max()))), aspect='auto')
        ax.set_xticks(range(len(common.METHODS)))
        ax.set_xticklabels([common.METHOD_LABELS[item] for item in common.METHODS], rotation=30, ha='right')
        ax.set_yticks(range(len(common.TOPOS)))
        ax.set_yticklabels([common.TOPO_LABELS[item] for item in common.TOPOS])
        ax.tick_params(length=0)
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                ax.text(j, i, f'{values[i, j]:.1f}', ha='center', va='center', fontsize=6.1, color='white' if failure[i, j] > 10 else '#1F2933')
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(title, loc='left', fontweight='semibold')
        ax.text(-0.13, 1.08, chr(ord('A') + panel), transform=ax.transAxes, fontsize=10.5, fontweight='bold')
        cbar = fig.colorbar(image, ax=ax, fraction=0.045, pad=0.018)
        cbar.set_label('Failure rate (%)', fontsize=7.0)
        cbar.outline.set_visible(False)
    PAPER_FIGURES.mkdir(parents=True, exist_ok=True)
    for suffix in ('png', 'pdf'):
        fig.savefig(PAPER_FIGURES / f'fig_tj_shared_admission_sr.{suffix}', bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)


def summarize(profile_name, loads):
    profile = common.PROFILES[profile_name]
    runs = load_runs(profile_name, loads)
    indexed = {(run['load'], run['topology'], run['method'], run['seed']): run for run in runs}
    expected = len(loads) * len(common.TOPOS) * len(common.METHODS) * len(profile['seeds'])
    if len(indexed) != expected:
        raise RuntimeError(f'Incomplete matrix: found {len(indexed)}, expected {expected}')

    rows = []
    paired_rows = []
    audit = []
    for load in loads:
        for topology in common.TOPOS:
            for method in common.METHODS:
                selected = [indexed[(load, topology, method, seed)] for seed in profile['seeds']]
                derived = [derived_metrics(item['metrics']) for item in selected]
                row = {
                    'load': load, 'topology': topology, 'method': method,
                    'num_runs': len(selected), 'num_admitted_tasks_per_run': profile['tasks'],
                }
                for output_key, source_key in (
                    ('accepted_success_rate_mean', 'accepted_sr'),
                    ('arrival_success_rate_mean', 'arrival_sr'),
                    ('admission_rate_mean', 'admission_rate'),
                    ('reject_rate_mean', 'reject_rate'),
                    ('offered_arrivals_mean', 'offered_arrivals'),
                    ('completion_time_mean', None),
                    ('success_throughput_mean', None),
                    ('max_node_util_mean', None),
                    ('avg_node_util_mean', None),
                    ('max_link_util_mean', None),
                ):
                    values = [
                        float(item[source_key]) if source_key else float(selected[index]['metrics'][output_key.replace('_mean', '')])
                        for index, item in enumerate(derived)
                    ]
                    row[output_key] = sum(values) / len(values)
                rows.append(row)
                audit.append({
                    'load': load, 'topology': topology, 'method': method,
                    'runs': len(selected),
                    'admission_rejects': sum(item['rejects'] for item in derived),
                    'admission_waits': sum(float(item['metrics'].get('admission', {}).get('waits', 0) or 0) for item in selected),
                    'queue_enqueued': sum(float(item['metrics'].get('admission_queue', {}).get('enqueued', 0) or 0) for item in selected),
                })

            shield = {
                seed: derived_metrics(indexed[(load, topology, 'shieldroute', seed)]['metrics'])
                for seed in profile['seeds']
            }
            for metric, source_key in (('accepted_sr', 'accepted_sr'), ('arrival_sr', 'arrival_sr')):
                for baseline in common.BASELINE_METHODS:
                    deltas = [
                        shield[seed][source_key]
                        - derived_metrics(indexed[(load, topology, baseline, seed)]['metrics'])[source_key]
                        for seed in profile['seeds']
                    ]
                    mean, low, high, p_value = common.paired_bootstrap(
                        deltas,
                        profile['bootstrap_samples'],
                        3109 + sum(map(ord, metric + load + topology + baseline)),
                    )
                    paired_rows.append({
                        'metric': metric,
                        'load': load,
                        'topology': topology,
                        'baseline': baseline,
                        'paired_runs': len(deltas),
                        'shieldroute_minus_baseline_mean': mean,
                        'ci95_low': low,
                        'ci95_high': high,
                        'bootstrap_p_two_sided': p_value,
                        'ci_effect': 'positive' if low > 0 else ('negative' if high < 0 else 'inconclusive'),
                    })

    add_metric_holm(paired_rows)
    for row in paired_rows:
        if row['holm_p_adjusted'] >= 0.05:
            row['effect'] = 'inconclusive'
        else:
            row['effect'] = row['ci_effect']

    summary_dir = OUT_ROOT / profile_name / 'summary'
    common.write_csv(
        summary_dir / 'shared_admission_results.csv', rows,
        [
            'load', 'topology', 'method', 'num_runs', 'num_admitted_tasks_per_run',
            'accepted_success_rate_mean', 'arrival_success_rate_mean', 'admission_rate_mean',
            'reject_rate_mean', 'offered_arrivals_mean', 'completion_time_mean',
            'success_throughput_mean', 'max_node_util_mean', 'avg_node_util_mean',
            'max_link_util_mean',
        ],
    )
    common.write_csv(
        summary_dir / 'shared_admission_paired_stats.csv', paired_rows,
        [
            'metric', 'load', 'topology', 'baseline', 'paired_runs',
            'shieldroute_minus_baseline_mean', 'ci95_low', 'ci95_high',
            'bootstrap_p_two_sided', 'holm_p_adjusted', 'ci_effect', 'effect',
        ],
    )
    common.write_csv(
        summary_dir / 'shared_admission_protocol_audit.csv', audit,
        ['load', 'topology', 'method', 'runs', 'admission_rejects', 'admission_waits', 'queue_enqueued'],
    )
    write_tables(summary_dir, rows, profile_name, loads)
    if profile_name == 'formal':
        plot_results(rows, loads)
    print(f'[done] summaries written to {summary_dir.relative_to(ROOT)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description='Run the shared-admission algorithm matrix.')
    parser.add_argument('--phase', choices=['evaluate', 'summarize', 'all'], default='all')
    parser.add_argument('--profile', choices=sorted(common.PROFILES), default='dev')
    parser.add_argument('--loads', nargs='+', choices=sorted(LOADS), default=list(LOADS))
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    if args.phase in ('evaluate', 'all'):
        evaluate(args.profile, args.loads, args.workers, args.force)
    if args.phase in ('summarize', 'all'):
        summarize(args.profile, args.loads)


if __name__ == '__main__':
    main()
