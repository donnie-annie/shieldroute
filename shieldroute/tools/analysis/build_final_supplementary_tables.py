import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
MACRO = ROOT / 'macro'
EV = MACRO / 'analysis' / 'effect_validation'
OUT = MACRO / 'docs' / 'paper_package' / 'tables'

PRESSURE = EV / 'final_pressure_sweep_mixed_with_shield_300x3.csv'
RUNTIME = EV / 'runtime_complexity_benchmark_30x1.csv'
OUT_MD = OUT / 'final_pressure_and_runtime_results.md'
OUT_TEX = OUT / 'final_pressure_and_runtime_results.tex'

METHOD_LABELS = {
    'greedy_sp': 'SP',
    'greedy_wp': 'WP/Fastest',
    'greedy_safe': 'Safe',
    'dagger30k_pure': 'QNN/GNN',
    'dagger30k_pure_risk_shield': 'QNN/GNN+Shield',
}

PRESSURE_METHODS = ['greedy_sp', 'greedy_wp', 'greedy_safe', 'dagger30k_pure', 'dagger30k_pure_risk_shield']
TOPO_ORDER = ['Abi', 'DialtelecomCz', 'Waxman_MEC_300', 'BA_MEC_300', 'Labyrinth_MEC_200']
LEVEL_ORDER = ['1.0', '1.5', '2.0']


def read_csv(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def pct(value, digits=1):
    if value in ('', None):
        return '-'
    return f'{100.0 * float(value):.{digits}f}'


def num(value, digits=2):
    if value in ('', None):
        return '-'
    return f'{float(value):.{digits}f}'


def markdown_table(headers, rows):
    lines = [
        '| ' + ' | '.join(headers) + ' |',
        '| ' + ' | '.join('---' for _ in headers) + ' |',
    ]
    for row in rows:
        lines.append('| ' + ' | '.join(str(item) for item in row) + ' |')
    return '\n'.join(lines)


def latex_escape(text):
    return str(text).replace('_', r'\_').replace('%', r'\%').replace('&', r'\&')


def latex_table(caption, label, headers, rows):
    colspec = 'l' * len(headers)
    lines = [
        r'\begin{table*}[t]',
        r'\centering',
        r'\small',
        rf'\caption{{{latex_escape(caption)}}}',
        rf'\label{{{label}}}',
        rf'\begin{{tabular}}{{{colspec}}}',
        r'\toprule',
        ' & '.join(latex_escape(item) for item in headers) + r' \\',
        r'\midrule',
    ]
    for row in rows:
        lines.append(' & '.join(latex_escape(item) for item in row) + r' \\')
    lines.extend([r'\bottomrule', r'\end{tabular}', r'\end{table*}'])
    return '\n'.join(lines)


def build_pressure_rows():
    rows = read_csv(PRESSURE)
    by_key = {
        (row['topology'], str(float(row['pressure_level'])), row['method']): row
        for row in rows
    }
    out = []
    for topo in TOPO_ORDER:
        for level in LEVEL_ORDER:
            row = [topo, f'mixed x{level:g}' if isinstance(level, float) else f'mixed x{level}']
            for method in PRESSURE_METHODS:
                data = by_key.get((topo, level, method))
                row.append('-' if data is None else pct(data['success_rate_mean']))
            shield = by_key.get((topo, level, 'dagger30k_pure_risk_shield'))
            row.append('-' if shield is None else pct(shield['shield_override_ratio_mean'], digits=2))
            out.append(row)
    headers = ['Topology', 'Pressure', 'SP SR', 'WP SR', 'Safe SR', 'QNN SR', 'Shield SR', 'Override']
    return headers, out


def build_runtime_rows():
    rows = read_csv(RUNTIME)
    out = []
    for row in rows:
        out.append([
            row['topology'],
            METHOD_LABELS.get(row['method'], row['method']),
            row['num_tasks'],
            pct(row['success_rate']),
            num(row['wall_time_per_task_ms'], 2),
            num(row['wall_time_per_build_obs_ms'], 2),
            row['build_obs_calls'],
            pct(row['shield_override_ratio'], digits=2),
        ])
    headers = ['Topology', 'Method', 'Tasks', 'SR (%)', 'ms/task', 'ms/decision', 'Decisions', 'Override']
    return headers, out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pressure_headers, pressure_rows = build_pressure_rows()
    runtime_headers, runtime_rows = build_runtime_rows()

    md = [
        '# Final Pressure And Runtime Results',
        '',
        'Table 1 reports the final mixed-pressure sweep. The protocol is 3 seeds x 300 tasks per topology-pressure-method cell. Pressure x1.0, x1.5, and x2.0 jointly scale bandwidth, data, compute, and task duration while tightening deadlines.',
        '',
        markdown_table(pressure_headers, pressure_rows),
        '',
        'Table 2 reports wall-clock runtime. The protocol is one seed x 30 tasks and is intended as a deployment-cost measurement, not a success-rate claim.',
        '',
        markdown_table(runtime_headers, runtime_rows),
        '',
        'Metric definitions: SR = scheduling success rate; Override = risk-shield action override ratio; ms/decision = wall-clock time divided by observation-building calls.',
    ]
    OUT_MD.write_text('\n'.join(md) + '\n')

    tex = '\n\n'.join([
        latex_table(
            'Mixed-pressure success-rate sweep with QNN/GNN and risk shield.',
            'tab:pressure_sweep_final',
            pressure_headers,
            pressure_rows,
        ),
        latex_table(
            'Runtime and decision-cost benchmark.',
            'tab:runtime_complexity_final',
            runtime_headers,
            runtime_rows,
        ),
    ])
    OUT_TEX.write_text(tex + '\n')
    print(f'Wrote {OUT_MD}')
    print(f'Wrote {OUT_TEX}')


if __name__ == '__main__':
    main()
