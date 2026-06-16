import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
MACRO = ROOT / 'macro'
EV = MACRO / 'analysis' / 'effect_validation'
OUT = MACRO / 'docs' / 'paper_package' / 'tables'

PURE_10 = EV / 'dagger30k_pure_base_evidence_triggered_default_1000x10.csv'
SHIELD_10 = EV / 'risk_shield_policy_nearmiss_mixed_evidence_triggered_default_1000x10.csv'
PAIRED_10 = EV / 'risk_shield_policy_nearmiss_mixed_evidence_triggered_default_paired_stats_1000x10.csv'
MORPH = EV / 'deep_research_topology_morphology_correlation.csv'
BASELINES_3 = EV / 'baseline_comparison_key_no_wait_1000x3.csv'


TOPO_ORDER = ['Abi', 'GEA', 'DialtelecomCz', 'Waxman_MEC_300', 'Labyrinth_MEC_200', 'BA_MEC_300']
BASELINE_METHODS = [
    'random_node',
    'greedy_sp',
    'greedy_wp',
    'greedy_safe',
    'dagger30k_pure',
    'dagger90k_dial_pure',
    'dagger130k_balanced_pure',
]
METHOD_LABELS = {
    'random_node': 'Random',
    'greedy_sp': 'SP',
    'greedy_wp': 'WP',
    'greedy_safe': 'Safe greedy',
    'dagger30k_pure': 'FCGP-DAgger-30k',
    'dagger90k_dial_pure': 'FCGP-DAgger-90k',
    'dagger130k_balanced_pure': 'FCGP-DAgger-130k',
    'dagger30k_pure_risk_shield': 'FCGP-DAgger-30k + risk shield',
}


def read_csv(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def pct(value):
    return f'{100.0 * float(value):.2f}'


def pp(value):
    return f'{100.0 * float(value):+.2f}'


def num(value, digits=3):
    if value in (None, ''):
        return '-'
    return f'{float(value):.{digits}f}'


def fail_summary(raw):
    if not raw:
        return '-'
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    if not data:
        return '-'
    ordered = sorted(data.items(), key=lambda kv: (-int(kv[1]), kv[0]))
    return '; '.join(f'{k}:{v}' for k, v in ordered[:2])


def rows_by(rows, *keys):
    out = {}
    for row in rows:
        out[tuple(row[k] for k in keys)] = row
    return out


def markdown_table(headers, rows):
    lines = [
        '| ' + ' | '.join(headers) + ' |',
        '| ' + ' | '.join('---' for _ in headers) + ' |',
    ]
    for row in rows:
        lines.append('| ' + ' | '.join(str(x) for x in row) + ' |')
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
        ' & '.join(latex_escape(h) for h in headers) + r' \\',
        r'\midrule',
    ]
    for row in rows:
        lines.append(' & '.join(latex_escape(x) for x in row) + r' \\')
    lines.extend([r'\bottomrule', r'\end{tabular}', r'\end{table*}'])
    return '\n'.join(lines)


def build_main_table():
    pure = rows_by(read_csv(PURE_10), 'topology')
    shield = rows_by(read_csv(SHIELD_10), 'topology')
    paired = rows_by(read_csv(PAIRED_10), 'topology')
    morph = rows_by(read_csv(MORPH), 'topology')

    rows = []
    for topo in TOPO_ORDER:
        m = morph[(topo,)]
        p = pure[(topo,)]
        s = shield[(topo,)]
        d = paired[(topo,)]
        rows.append([
            topo,
            m['morphology_family'],
            m['node_num'],
            num(m['mean_degree'], 2),
            f"{pct(p['success_rate_mean'])} $\\pm$ {pct(p['success_rate_ci95'])}",
            f"{pct(s['success_rate_mean'])}",
            pp(d['delta_mean']),
            f"[{pp(d['delta_ci95_low'])},{pp(d['delta_ci95_high'])}]",
            num(p['completion_time_mean'], 2),
            num(s['completion_time_mean'], 2),
            num(p['max_link_util_mean'], 3),
            pct(s['shield_override_ratio_mean']),
            fail_summary(d['base_fail_reasons']),
        ])
    headers = [
        'Topology',
        'Morphology',
        'N',
        'Avg. deg.',
        'Base SR (%)',
        'Shield SR (%)',
        '$\\Delta$SR (pp)',
        '95% CI (pp)',
        'Base T',
        'Shield T',
        'Base MLU',
        'Shield override (%)',
        'Dominant base failures',
    ]
    return headers, rows


def build_algorithm_table():
    data = rows_by(read_csv(BASELINES_3), 'topology', 'method')
    rows = []
    for topo in ['Abi', 'GEA', 'DialtelecomCz']:
        for method in BASELINE_METHODS:
            row = data[(topo, method)]
            rows.append([
                topo,
                METHOD_LABELS[method],
                f"{row['num_runs']}/{row['num_tasks']}",
                f"{pct(row['success_rate_mean'])} $\\pm$ {pct(row['success_rate_ci95'])}",
                num(row['success_throughput_mean'], 3),
                num(row['completion_time_mean'], 2),
                num(row['max_link_util_mean'], 3),
                num(row['admission_rejects_per_task_mean'], 2),
                fail_summary(row['fail_reasons']),
            ])
    headers = [
        'Topology',
        'Method',
        'Runs/Tasks',
        'SR (%)',
        'Success TP',
        'T',
        'MLU',
        'Rejects/task',
        'Dominant failures',
    ]
    return headers, rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    main_headers, main_rows = build_main_table()
    alg_headers, alg_rows = build_algorithm_table()

    md = [
        '# Cross-Topology Algorithm Comparison Tables',
        '',
        'Table 1 is the recommended main-paper table: it covers every topology with the same 10-seed protocol and reports only metrics needed to support the main claim.',
        '',
        markdown_table(main_headers, main_rows),
        '',
        'Table 2 is the recommended appendix table: it compares the broader algorithm set on the three topologies where the full no-wait baseline sweep is available.',
        '',
        markdown_table(alg_headers, alg_rows),
        '',
        'Metric definitions: SR = scheduling success rate; CI = seed-level 95% confidence interval; T = average completion time among all tasks; MLU = maximum link utilization; Success TP = successful task throughput under the offered-load accounting used by `canonical_eval.py`.',
    ]
    (OUT / 'cross_topology_algorithm_comparison.md').write_text('\n'.join(md) + '\n')

    tex = '\n\n'.join([
        latex_table(
            'Cross-topology performance of the base FCGP-DAgger policy and risk-shielded policy.',
            'tab:cross_topology_main',
            main_headers,
            main_rows,
        ),
        latex_table(
            'No-wait algorithm comparison on topologies with complete baseline sweeps.',
            'tab:algorithm_baseline_appendix',
            alg_headers,
            alg_rows,
        ),
    ])
    (OUT / 'cross_topology_algorithm_comparison.tex').write_text(tex + '\n')
    print(f'Wrote {OUT / "cross_topology_algorithm_comparison.md"}')
    print(f'Wrote {OUT / "cross_topology_algorithm_comparison.tex"}')


if __name__ == '__main__':
    main()
