import argparse
import csv
import json
import math
import os
import random
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
PYTHON = sys.executable
EV = ROOT / 'macro' / 'analysis' / 'effect_validation'
OUT_ROOT = EV / 'no_admission_matrix'
PAPER_TABLES = ROOT / 'macro' / 'docs' / 'paper_package' / 'tables'
PAPER_FIGURES = ROOT / 'macro' / 'docs' / 'paper_package' / 'figures'

TOPOS = [
    'Abi',
    'GEA',
    'DialtelecomCz',
    'Waxman_CloudEdge_300',
    'Labyrinth_CloudEdge_500',
    'BA_CloudEdge_1000',
]
TOPO_LABELS = {
    'Abi': 'Abilene',
    'GEA': 'GEANT',
    'DialtelecomCz': 'DialtelecomCz',
    'Waxman_CloudEdge_300': 'Waxman-CloudEdge',
    'Labyrinth_CloudEdge_500': 'Labyrinth-CloudEdge',
    'BA_CloudEdge_1000': 'BA-CloudEdge',
}

BASELINE_METHODS = ['sp_node', 'wp_node', 'lag', 'gemorl_offloading', 'car_drl']
METHODS = [*BASELINE_METHODS, 'shieldroute']
METHOD_LABELS = {
    'sp_node': 'SP',
    'wp_node': 'WP',
    'lag': 'LAG',
    'gemorl_offloading': 'GEMORL',
    'car_drl': 'CaR-DRL',
    'shieldroute': 'ShieldRoute',
}

TRAIN_CONFIG = 'shieldroute/configs/cpn_train_bc_finetune_reward_v2_no_wait.yaml'
TASK_CONFIG = 'shieldroute/configs/cpn_task_standard.yaml'
POLICY = 'shieldroute/model/effect_pilot_dagger_weighted_mistake_130k_balanced_no_wait'
RISK_MODEL = 'shieldroute/model/risk_shield_policy_nearmiss_mixed_policy_context/risk_shield.pt'

PROFILES = {
    'dev': {'tasks': 100, 'seeds': [1, 2], 'bootstrap_samples': 5000},
    'formal': {'tasks': 1000, 'seeds': [1, 2, 3, 4, 5], 'bootstrap_samples': 20000},
}
LOADS = {
    'standard': [],
    'heavy': ['compute_capacity_scale=0.7', 'link_capacity_scale=0.7'],
}
NO_ADMISSION_OVERRIDES = [
    'enable_admission_control=false',
    'enable_policy_actionable_admission=false',
    'enable_admission_wait=false',
    'admission_wait_max_cycles=0',
    'admission_max_retries=0',
    'enable_queue_aware_admission=false',
]


def command_overrides(command, load):
    for override in [*NO_ADMISSION_OVERRIDES, *LOADS[load]]:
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
    if result.returncode != 0:
        tail = '\n'.join(log_path.read_text().splitlines()[-30:])
        raise RuntimeError(f'Command failed ({result.returncode}): {" ".join(command)}\n{tail}')
    return f'[done] {expected.relative_to(ROOT)}'


def baseline_job(profile_name, load, topology, force):
    profile = PROFILES[profile_name]
    output_dir = OUT_ROOT / profile_name / load / 'raw'
    output_json = output_dir / f'{topology}_baselines.json'
    output_csv = output_dir / f'{topology}_baselines.csv'
    command = [
        PYTHON,
        'shieldroute/canonical_eval.py',
        '--topos',
        topology,
        '--task-configs',
        TASK_CONFIG,
        '--train-config',
        TRAIN_CONFIG,
        '--methods',
        *BASELINE_METHODS,
        '--num-tasks',
        str(profile['tasks']),
        '--seeds',
        *map(str, profile['seeds']),
        '--output',
        str(output_json),
        '--summary-csv',
        str(output_csv),
    ]
    command_overrides(command, load)
    return run_job(command, output_json, output_dir / f'{topology}_baselines.log', force)


def shield_job(profile_name, load, topology, force):
    profile = PROFILES[profile_name]
    output_dir = OUT_ROOT / profile_name / load / 'raw'
    output_json = output_dir / f'{topology}_shieldroute.json'
    output_csv = output_dir / f'{topology}_shieldroute.csv'
    command = [
        PYTHON,
        'shieldroute/tools/policy/risk_shield.py',
        'eval',
        '--topos',
        topology,
        '--task-config',
        TASK_CONFIG,
        '--train-config',
        TRAIN_CONFIG,
        '--policy',
        f'name=shieldroute,path={POLICY},use_gat=true,gat_layers=2',
        '--risk-model',
        RISK_MODEL,
        '--threshold',
        '0.95',
        '--fallback-mode',
        'risk_viability',
        '--num-tasks',
        str(profile['tasks']),
        '--seeds',
        *map(str, profile['seeds']),
        '--output',
        str(output_json),
        '--summary-csv',
        str(output_csv),
    ]
    command_overrides(command, load)
    return run_job(command, output_json, output_dir / f'{topology}_shieldroute.log', force)


def evaluate(profile_name, loads, workers, force):
    jobs = []
    for load in loads:
        for topology in TOPOS:
            jobs.append((baseline_job, profile_name, load, topology, force))
            jobs.append((shield_job, profile_name, load, topology, force))
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = [executor.submit(*job) for job in jobs]
        for future in as_completed(futures):
            print(future.result(), flush=True)


def admission_counters(metrics):
    admission = metrics.get('admission', {})
    queue = metrics.get('admission_queue', {})
    routing = metrics.get('resource_routing', {})
    return {
        'rejects': float(admission.get('rejects', 0.0) or 0.0),
        'waits': float(admission.get('waits', 0.0) or 0.0),
        'wait_time': float(admission.get('wait_time', 0.0) or 0.0),
        'queue_enqueued': float(queue.get('enqueued', 0.0) or 0.0),
        'queue_dropped': float(queue.get('dropped', 0.0) or 0.0),
        'actionable': bool(routing.get('policy_actionable_admission', False)),
        'wait_enabled': bool(routing.get('admission_wait', False)),
        'wait_cycles': int(routing.get('admission_wait_max_cycles', 0) or 0),
    }


def validate_no_admission(run, source):
    counters = admission_counters(run['metrics'])
    invalid = [
        key
        for key in ('rejects', 'waits', 'wait_time', 'queue_enqueued', 'queue_dropped')
        if abs(counters[key]) > 1e-12
    ]
    invalid.extend(key for key in ('actionable', 'wait_enabled') if counters[key])
    if counters['wait_cycles'] != 0:
        invalid.append('wait_cycles')
    if invalid:
        raise RuntimeError(
            f'Admission protocol violation in {source}: {invalid}; counters={counters}'
        )


def load_runs(profile_name, loads):
    runs = []
    for load in loads:
        raw_dir = OUT_ROOT / profile_name / load / 'raw'
        for topology in TOPOS:
            baseline_path = raw_dir / f'{topology}_baselines.json'
            shield_path = raw_dir / f'{topology}_shieldroute.json'
            for source, method_override in ((baseline_path, None), (shield_path, 'shieldroute')):
                with source.open() as handle:
                    payload = json.load(handle)
                for run in payload['runs']:
                    validate_no_admission(run, source.relative_to(ROOT))
                    method = method_override or run.get('raw_method', run['method'])
                    if method not in METHODS:
                        continue
                    runs.append({
                        'load': load,
                        'topology': topology,
                        'seed': int(run['seed']),
                        'method': method,
                        'metrics': run['metrics'],
                    })
    return runs


def percentile(values, quantile):
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def bootstrap_mean(values, samples, seed):
    rng = random.Random(seed)
    n = len(values)
    draws = [sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(samples)]
    return sum(values) / n, percentile(draws, 0.025), percentile(draws, 0.975)


def paired_bootstrap(values, samples, seed):
    mean, low, high = bootstrap_mean(values, samples, seed)
    rng = random.Random(seed + 7919)
    n = len(values)
    draws = [sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(samples)]
    positive = sum(value >= 0.0 for value in draws)
    negative = sum(value <= 0.0 for value in draws)
    p_value = max(1.0 / samples, min(1.0, 2.0 * min(positive, negative) / samples))
    return mean, low, high, p_value


def add_holm(rows):
    families = defaultdict(list)
    for index, row in enumerate(rows):
        families[(row['load'], row['topology'])].append(index)
    for indexes in families.values():
        ordered = sorted(indexes, key=lambda index: rows[index]['bootstrap_p_two_sided'])
        running = 0.0
        total = len(ordered)
        for rank, index in enumerate(ordered):
            adjusted = min(1.0, (total - rank) * rows[index]['bootstrap_p_two_sided'])
            running = max(running, adjusted)
            rows[index]['holm_p_adjusted'] = running


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_tables(summary_dir, summary_rows):
    lookup = {(row['load'], row['topology'], row['method']): row for row in summary_rows}
    lines = [
        r'\begin{table*}[t]',
        r'\centering',
        r'\small',
        r'\caption{Success-rate comparison under a strict no-admission protocol.}',
        r'\label{tab:no_admission_sr}',
        r'\begin{tabular}{llrrrrrr}',
        r'\toprule',
        r'Load & Topology & SP & WP & LAG & GEMORL & CaR-DRL & ShieldRoute \\',
        r'\midrule',
    ]
    markdown = [
        '# Strict No-Admission Success-Rate Comparison',
        '',
        '| Load | Topology | SP | WP | LAG | GEMORL | CaR-DRL | ShieldRoute |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for load in LOADS:
        for topology in TOPOS:
            values = [100.0 * float(lookup[(load, topology, method)]['success_rate_mean']) for method in METHODS]
            best = max(values)
            latex_cells = [
                rf'\textbf{{{value:.2f}}}' if abs(value - best) < 1e-9 else f'{value:.2f}'
                for value in values
            ]
            markdown_cells = [
                f'**{value:.2f}**' if abs(value - best) < 1e-9 else f'{value:.2f}'
                for value in values
            ]
            lines.append(
                f'{load.title()} & {TOPO_LABELS[topology]} & '
                + ' & '.join(latex_cells)
                + r' \\'
            )
            markdown.append(
                f'| {load.title()} | {TOPO_LABELS[topology]} | '
                + ' | '.join(markdown_cells)
                + ' |'
            )
    lines.extend([
        r'\bottomrule',
        r'\end{tabular}',
        r'\vspace{2pt}',
        r'\footnotesize{All admission, retry, waiting, and admission queues are disabled. Each cell uses 1000 tasks $\times$ 5 matched seeds. Bold indicates the best row value.}',
        r'\end{table*}',
    ])
    markdown.extend([
        '',
        'Protocol: all admission, retry, waiting, and admission queues are disabled. Formal cells use 1000 tasks x 5 matched seeds.',
    ])
    latex_text = '\n'.join(lines) + '\n'
    markdown_text = '\n'.join(markdown) + '\n'
    (summary_dir / 'no_admission_sr.tex').write_text(latex_text)
    (summary_dir / 'no_admission_sr.md').write_text(markdown_text)
    PAPER_TABLES.mkdir(parents=True, exist_ok=True)
    (PAPER_TABLES / 'no_admission_sr.tex').write_text(latex_text)
    (PAPER_TABLES / 'no_admission_sr.md').write_text(markdown_text)


def plot_results(summary_rows):
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/macro_matplotlib')
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LogNorm

    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 8.2,
        'axes.labelsize': 8.2,
        'axes.titlesize': 9.2,
        'xtick.labelsize': 7.3,
        'ytick.labelsize': 7.3,
        'figure.dpi': 300,
        'savefig.dpi': 600,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })
    lookup = {(row['load'], row['topology'], row['method']): row for row in summary_rows}
    fig, axes = plt.subplots(1, 2, figsize=(8.25, 3.25), constrained_layout=True)
    for panel, (ax, load) in enumerate(zip(axes, ('standard', 'heavy'))):
        success = np.array([
            [100.0 * float(lookup[(load, topology, method)]['success_rate_mean']) for method in METHODS]
            for topology in TOPOS
        ])
        failure = np.maximum(100.0 - success, 0.01)
        image = ax.imshow(
            failure,
            cmap='YlOrRd',
            norm=LogNorm(vmin=0.01, vmax=max(25.0, float(failure.max()))),
            aspect='auto',
        )
        ax.set_xticks(range(len(METHODS)))
        ax.set_xticklabels([METHOD_LABELS[method] for method in METHODS], rotation=30, ha='right')
        ax.set_yticks(range(len(TOPOS)))
        ax.set_yticklabels([TOPO_LABELS[topology] for topology in TOPOS])
        ax.tick_params(length=0)
        for i in range(success.shape[0]):
            for j in range(success.shape[1]):
                color = 'white' if failure[i, j] > 5.0 else '#1F2933'
                ax.text(j, i, f'{success[i, j]:.1f}', ha='center', va='center', fontsize=6.2, color=color)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(f'{load.title()} load', loc='left', fontweight='semibold')
        ax.text(-0.12, 1.08, chr(ord('A') + panel), transform=ax.transAxes, fontsize=10.5, fontweight='bold')
        cbar = fig.colorbar(image, ax=ax, fraction=0.045, pad=0.018)
        cbar.set_label('Failure rate (%)', fontsize=7.2)
        cbar.outline.set_visible(False)
    PAPER_FIGURES.mkdir(parents=True, exist_ok=True)
    for suffix in ('png', 'pdf'):
        fig.savefig(PAPER_FIGURES / f'fig_tj_no_admission_sr.{suffix}', bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)


def summarize(profile_name, loads):
    profile = PROFILES[profile_name]
    runs = load_runs(profile_name, loads)
    indexed = {(run['load'], run['topology'], run['method'], run['seed']): run for run in runs}
    expected = len(loads) * len(TOPOS) * len(METHODS) * len(profile['seeds'])
    if len(indexed) != expected:
        raise RuntimeError(f'Incomplete matrix: found {len(indexed)} unique runs, expected {expected}')

    summary_rows = []
    paired_rows = []
    audit_rows = []
    for load in loads:
        for topology in TOPOS:
            for method in METHODS:
                selected = [indexed[(load, topology, method, seed)] for seed in profile['seeds']]
                success = [float(item['metrics']['scheduling_success_rate']) for item in selected]
                mean, low, high = bootstrap_mean(
                    success,
                    profile['bootstrap_samples'],
                    1103 + sum(map(ord, load + topology + method)),
                )
                summary_rows.append({
                    'load': load,
                    'topology': topology,
                    'method': method,
                    'num_runs': len(success),
                    'num_tasks_per_run': profile['tasks'],
                    'success_rate_mean': mean,
                    'success_rate_ci95_low': low,
                    'success_rate_ci95_high': high,
                    'completion_time_mean': sum(float(item['metrics']['completion_time']) for item in selected) / len(selected),
                    'max_link_util_mean': sum(float(item['metrics']['max_link_util']) for item in selected) / len(selected),
                    'max_node_util_mean': sum(float(item['metrics']['max_node_util']) for item in selected) / len(selected),
                    'avg_node_util_mean': sum(float(item['metrics']['avg_node_util']) for item in selected) / len(selected),
                    'success_throughput_mean': sum(float(item['metrics']['success_throughput']) for item in selected) / len(selected),
                })
                audit_rows.append({
                    'load': load,
                    'topology': topology,
                    'method': method,
                    'runs': len(selected),
                    'admission_rejects': sum(admission_counters(item['metrics'])['rejects'] for item in selected),
                    'admission_waits': sum(admission_counters(item['metrics'])['waits'] for item in selected),
                    'admission_wait_time': sum(admission_counters(item['metrics'])['wait_time'] for item in selected),
                    'queue_enqueued': sum(admission_counters(item['metrics'])['queue_enqueued'] for item in selected),
                    'queue_dropped': sum(admission_counters(item['metrics'])['queue_dropped'] for item in selected),
                })

            shield = {
                seed: float(indexed[(load, topology, 'shieldroute', seed)]['metrics']['scheduling_success_rate'])
                for seed in profile['seeds']
            }
            for baseline in BASELINE_METHODS:
                deltas = [
                    shield[seed] - float(indexed[(load, topology, baseline, seed)]['metrics']['scheduling_success_rate'])
                    for seed in profile['seeds']
                ]
                mean, low, high, p_value = paired_bootstrap(
                    deltas,
                    profile['bootstrap_samples'],
                    2017 + sum(map(ord, load + topology + baseline)),
                )
                paired_rows.append({
                    'load': load,
                    'topology': topology,
                    'baseline': baseline,
                    'paired_runs': len(deltas),
                    'shieldroute_minus_baseline_mean': mean,
                    'ci95_low': low,
                    'ci95_high': high,
                    'bootstrap_p_two_sided': p_value,
                    'effect': 'positive' if low > 0 else ('negative' if high < 0 else 'inconclusive'),
                })
    add_holm(paired_rows)
    for row in paired_rows:
        if row['holm_p_adjusted'] >= 0.05:
            row['effect'] = 'inconclusive'

    summary_dir = OUT_ROOT / profile_name / 'summary'
    write_csv(
        summary_dir / 'no_admission_results.csv',
        summary_rows,
        [
            'load', 'topology', 'method', 'num_runs', 'num_tasks_per_run',
            'success_rate_mean', 'success_rate_ci95_low', 'success_rate_ci95_high',
            'completion_time_mean', 'max_link_util_mean', 'max_node_util_mean',
            'avg_node_util_mean', 'success_throughput_mean',
        ],
    )
    write_csv(
        summary_dir / 'no_admission_paired_stats.csv',
        paired_rows,
        [
            'load', 'topology', 'baseline', 'paired_runs',
            'shieldroute_minus_baseline_mean', 'ci95_low', 'ci95_high',
            'bootstrap_p_two_sided', 'holm_p_adjusted', 'effect',
        ],
    )
    write_csv(
        summary_dir / 'no_admission_protocol_audit.csv',
        audit_rows,
        [
            'load', 'topology', 'method', 'runs', 'admission_rejects',
            'admission_waits', 'admission_wait_time', 'queue_enqueued', 'queue_dropped',
        ],
    )
    write_tables(summary_dir, summary_rows)
    if profile_name == 'formal' and set(loads) == set(LOADS):
        plot_results(summary_rows)
    print(f'[done] summaries written to {summary_dir.relative_to(ROOT)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description='Run the strict no-admission algorithm matrix.')
    parser.add_argument('--phase', choices=['evaluate', 'summarize', 'all'], default='all')
    parser.add_argument('--profile', choices=sorted(PROFILES), default='dev')
    parser.add_argument('--loads', nargs='+', choices=sorted(LOADS), default=['standard', 'heavy'])
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()

    if args.phase in ('evaluate', 'all'):
        evaluate(args.profile, args.loads, args.workers, args.force)
    if args.phase in ('summarize', 'all'):
        summarize(args.profile, args.loads)


if __name__ == '__main__':
    main()
