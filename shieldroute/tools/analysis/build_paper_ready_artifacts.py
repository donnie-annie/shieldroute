import csv
import json
import os
from collections import defaultdict
from pathlib import Path


os.environ.setdefault('MPLCONFIGDIR', '/tmp/macro_matplotlib')

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[3]
MACRO = ROOT / 'macro'
EV = MACRO / 'analysis' / 'effect_validation'
TABLE_OUT = MACRO / 'docs' / 'paper_package' / 'tables'
FIG_OUT = MACRO / 'docs' / 'paper_package' / 'figures'
MANIFEST_OUT = MACRO / 'docs' / 'paper_package' / 'paper_ready_artifacts_manifest.json'


TOPO_ORDER = [
    'Abi',
    'GEA',
    'DialtelecomCz',
    'Waxman_CloudEdge_300',
    'Labyrinth_CloudEdge_500',
    'BA_CloudEdge_1000',
]

TOPO_LABEL = {
    'Abi': 'Abilene',
    'GEA': 'GEANT',
    'DialtelecomCz': 'DialtelecomCz',
    'Waxman_CloudEdge_300': 'Waxman-CloudEdge',
    'Labyrinth_CloudEdge_500': 'Labyrinth-CloudEdge',
    'BA_CloudEdge_1000': 'BA-CloudEdge',
}

TOPO_CLASS = {
    'Abi': 'Small-scale backbone',
    'GEA': 'Medium-scale backbone',
    'DialtelecomCz': 'Large-diameter ISP',
    'Waxman_CloudEdge_300': 'Random geometric cloud-edge',
    'Labyrinth_CloudEdge_500': 'Constrained cloud-edge mesh',
    'BA_CloudEdge_1000': 'Scale-free cloud-edge',
}

TOPO_DIR = {
    'Abi': ROOT / 'topology' / 'Abi',
    'GEA': ROOT / 'topology' / 'GEA',
    'DialtelecomCz': ROOT / 'topology' / 'DialtelecomCz',
    'Waxman_CloudEdge_300': ROOT / 'topology' / 'Waxman_CloudEdge_300',
    'Labyrinth_CloudEdge_500': ROOT / 'topology' / 'Labyrinth_CloudEdge_500',
    'BA_CloudEdge_1000': ROOT / 'topology' / 'BA_CloudEdge_1000',
}

METHOD_LABEL = {
    'ksp': 'KSP',
    'wp_node': 'WP',
    'lag': 'LAG',
    'gemorl_offloading': 'GEMORL',
    'car_drl': 'CaR-DRL',
    'dagger130k_balanced_pure': 'w/o Shield',
    'dagger130k_balanced_pure_risk_shield': 'ShieldRoute',
    'qnn': 'w/o Shield',
    'qnn_shield': 'ShieldRoute',
    'qnn_hier_shield': 'ShieldRoute+HierAdm',
    'dagger130k_balanced_pure_hier_admit_risk_shield': 'ShieldRoute+HierAdm',
}

BASELINE_ORDER = [
    'ksp',
    'wp_node',
    'lag',
    'gemorl_offloading',
    'car_drl',
    'dagger130k_balanced_pure_risk_shield',
]

FALLBACK_FILES = {
    'Random legal': EV / 'paper_core_130k_shield_ablation_random_legal_1000x5.csv',
    'KSP fallback': EV / 'paper_core_130k_shield_ablation_ksp_1000x5.csv',
    'Min-risk': EV / 'paper_core_130k_shield_ablation_min_risk_1000x5.csv',
    'Viability-first': EV / 'paper_core_130k_shield_ablation_viability_first_1000x5.csv',
    'Risk-viability': EV / 'paper_core_130k_calibrated_risk_shield_1000x10.csv',
}


def read_csv(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def fnum(row, key, default=0.0):
    value = row.get(key, '')
    if value in ('', None):
        return default
    return float(value)


def pct(value, digits=2):
    return f'{100.0 * float(value):.{digits}f}'


def pp(value, digits=2, signed=True):
    sign = '+' if signed and float(value) >= 0 else ''
    return f'{sign}{100.0 * float(value):.{digits}f}'


def fixed(value, digits=2):
    return f'{float(value):.{digits}f}'


def latex_escape(text):
    return (
        str(text)
        .replace('\\', r'\textbackslash{}')
        .replace('_', r'\_')
        .replace('%', r'\%')
        .replace('&', r'\&')
    )


def latex_colspec(headers):
    text_headers = {
        'Topology',
        'Role',
        'Scenario',
        'System',
        'Fallback',
        'Effect',
    }
    cols = []
    for header in headers:
        if header in text_headers or 'CI' in header:
            cols.append('l')
        else:
            cols.append('r')
    return ''.join(cols)


def markdown_table(headers, rows):
    out = [
        '| ' + ' | '.join(headers) + ' |',
        '| ' + ' | '.join('---' for _ in headers) + ' |',
    ]
    for row in rows:
        out.append('| ' + ' | '.join(str(item) for item in row) + ' |')
    return '\n'.join(out)


def latex_table(caption, label, headers, rows, wide=True, notes=None):
    env = 'table*' if wide else 'table'
    colspec = latex_colspec(headers)
    lines = [
        rf'\begin{{{env}}}[t]',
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
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    if notes:
        lines.append(r'\vspace{2pt}')
        lines.append(r'\footnotesize{' + latex_escape(notes) + '}')
    lines.append(rf'\end{{{env}}}')
    return '\n'.join(lines)


def read_topology_shape(topo):
    topo_file = TOPO_DIR[topo] / 'Topology.txt'
    first = topo_file.read_text().splitlines()[0].split()
    nodes = int(first[0])
    undirected_edges = int(first[1])
    return nodes, undirected_edges, 2 * undirected_edges


def build_topology_table():
    rows = []
    for topo in TOPO_ORDER:
        nodes, edges, directed = read_topology_shape(topo)
        rows.append([TOPO_LABEL[topo], nodes, edges, directed, TOPO_CLASS[topo]])
    headers = ['Topology', 'Nodes', 'Undirected edges', 'Directed links', 'Role']
    notes = 'Directed links are twice the undirected edge count used by the simulator.'
    return headers, rows, notes


def build_standard_performance_table():
    rows = read_csv(
        EV / 'no_admission_matrix' / 'formal' / 'summary' / 'no_admission_results.csv'
    )
    method_map = {
        'ksp': 'ksp',
        'wp_node': 'wp_node',
        'lag': 'lag',
        'gemorl_offloading': 'gemorl_offloading',
        'car_drl': 'car_drl',
        'dagger130k_balanced_pure_risk_shield': 'shieldroute',
    }
    rows_by_key = {
        (row['topology'], row['method']): row
        for row in rows
        if row['load'] == 'standard'
    }

    headers = ['Topology'] + [METHOD_LABEL[m] for m in BASELINE_ORDER]
    table = []
    for topo in TOPO_ORDER:
        values = []
        for method in BASELINE_ORDER:
            row = rows_by_key[(topo, method_map[method])]
            values.append(fnum(row, 'success_rate_mean'))
        best = max(values)
        cells = []
        for value in values:
            text = pct(value)
            if abs(value - best) < 1e-12:
                text = f'**{text}**'
            cells.append(text)
        table.append([TOPO_LABEL[topo]] + cells)
    notes = (
        'Strict no-admission protocol: admission control, actionable retry, waiting, and queues '
        'are disabled; entries are means over 5 seeds x 1000 tasks per method.'
    )
    return headers, table, notes


def build_shield_repair_table():
    pure_rows = {
        row['topology']: row
        for row in read_csv(EV / 'paper_core_dagger90k_130k_policy_no_wait_1000x10.csv')
        if row['method'] == 'dagger130k_balanced_pure'
    }
    shield_rows = {
        row['topology']: row
        for row in read_csv(EV / 'paper_core_130k_calibrated_risk_shield_1000x10.csv')
    }
    paired_rows = {
        row['topology']: row
        for row in read_csv(EV / 'paper_core_130k_pure_vs_calibrated_shield_paired_success_1000x10.csv')
    }
    headers = [
        'Topology',
        'w/o Shield SR (%)',
        'ShieldRoute SR (%)',
        'Gain (pp)',
        '95% CI pp',
        'Override (%)',
        'Risk recall (%)',
        'Risk FPR (%)',
        'Effect',
    ]
    rows = []
    for topo in TOPO_ORDER:
        pure = pure_rows[topo]
        shield = shield_rows[topo]
        paired = paired_rows[topo]
        rows.append([
            TOPO_LABEL[topo],
            pct(fnum(pure, 'success_rate_mean')),
            pct(fnum(shield, 'success_rate_mean')),
            pp(fnum(paired, 'delta_mean')),
            f'[{pp(fnum(paired, "delta_ci95_low"))}, {pp(fnum(paired, "delta_ci95_high"))}]',
            pct(fnum(shield, 'shield_override_ratio_mean')),
            pct(fnum(shield, 'shield_selected_action_risk_recall_mean')),
            pct(fnum(shield, 'shield_selected_action_risk_fpr_mean')),
            paired['effect_label'].replace('_ci', ' CI').replace('_', ' '),
        ])
    notes = 'Gain and confidence intervals are paired bootstrap estimates against the same base graph policy with the risk shield removed.'
    return headers, rows, notes


def row_by_method(path):
    return {row['method']: row for row in read_csv(path)}


def best_row(rows, methods):
    candidates = [rows[m] for m in methods if m in rows]
    return max(candidates, key=lambda r: fnum(r, 'success_rate_mean'))


def build_stress_table():
    gea_no = row_by_method(EV / 'paper_pressure_gea_trace_130k_no_admission_500x5.csv')
    gea_adm = row_by_method(EV / 'paper_pressure_gea_trace_130k_admission_500x5.csv')
    gea_action = read_csv(EV / 'paper_pressure_gea_trace_130k_risk_shield_admission_thr095_500x5.csv')[0]
    gea_hier = read_csv(EV / 'paper_pressure_gea_trace_130k_hier_admission_risk_shield_thr095_500x5.csv')[0]
    lab = row_by_method(EV / 'paper_labyrinth_stress_c07_130k_baselines_300x3.csv')
    lab_shield = read_csv(EV / 'paper_labyrinth_stress_c07_130k_risk_shield_thr095_300x3.csv')[0]

    heuristic_methods = ['ksp', 'wp_node', 'lag', 'gemorl_offloading', 'car_drl']
    gea_no_best = best_row(gea_no, heuristic_methods)
    gea_adm_best = best_row(gea_adm, heuristic_methods)
    lab_best = best_row(lab, heuristic_methods)

    items = [
        ('GEANT pressure', 'Best baseline, no admission', gea_no_best, None),
        ('GEANT pressure', 'ShieldRoute w/o shield or admission', gea_no['dagger130k_balanced_pure'], None),
        ('GEANT pressure', 'Best baseline + admission', gea_adm_best, None),
        ('GEANT pressure', 'ShieldRoute w/o shield + admission', gea_adm['dagger130k_balanced_pure'], None),
        ('GEANT pressure', 'ShieldRoute + admission', gea_action, 'shield'),
        ('GEANT pressure', 'ShieldRoute + hierarchical admission', gea_hier, 'shield'),
        ('Labyrinth hard-load', 'Best baseline', lab_best, None),
        ('Labyrinth hard-load', 'ShieldRoute w/o shield', lab['dagger130k_balanced_pure'], None),
        ('Labyrinth hard-load', 'ShieldRoute', lab_shield, 'shield'),
    ]
    headers = ['Scenario', 'System', 'SR (%)', 'Completion T', 'Rejects/task', 'Override (%)']
    rows = []
    for scenario, label, row, shield_mode in items:
        override_key = 'shield_override_ratio_mean' if shield_mode else 'action_overridden_ratio_mean'
        rows.append([
            scenario,
            label,
            pct(fnum(row, 'success_rate_mean')),
            fixed(fnum(row, 'completion_time_mean'), 3),
            fixed(fnum(row, 'admission_rejects_per_task_mean'), 2),
            '-' if not shield_mode else pct(fnum(row, override_key)),
        ])
    notes = (
        'GEANT pressure uses trace-driven tasks with 0.4x compute and link capacity. '
        'Labyrinth hard-load uses the stress workload with 0.7x compute and link capacity.'
    )
    return headers, rows, notes


def build_fallback_ablation_table():
    headers = ['Fallback', 'DialtelecomCz SR (%)', 'Labyrinth SR (%)', 'BA-CloudEdge SR (%)', 'Mean override (%)']
    rows = []
    for label, path in FALLBACK_FILES.items():
        data = {row['topology']: row for row in read_csv(path)}
        topologies = ['DialtelecomCz', 'Labyrinth_CloudEdge_500', 'BA_CloudEdge_1000']
        overrides = [fnum(data[t], 'shield_override_ratio_mean') for t in topologies]
        rows.append([
            label,
            pct(fnum(data['DialtelecomCz'], 'success_rate_mean')),
            pct(fnum(data['Labyrinth_CloudEdge_500'], 'success_rate_mean')),
            pct(fnum(data['BA_CloudEdge_1000'], 'success_rate_mean')),
            pct(sum(overrides) / len(overrides)),
        ])
    notes = 'The random-legal fallback is a negative control; all other fallbacks are constrained by feasibility or risk.'
    return headers, rows, notes


def aggregate_runtime():
    rows = read_csv(EV / 'paper_final_runtime_complexity_50x3.csv')
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row['topology'], row['method'])].append(row)
    out = {}
    for key, values in grouped.items():
        out[key] = {
            'ms_task': sum(fnum(v, 'wall_time_per_task_ms') for v in values) / len(values),
            'ms_decision': sum(fnum(v, 'wall_time_per_build_obs_ms') for v in values) / len(values),
            'override': sum(fnum(v, 'shield_override_ratio') for v in values) / len(values),
            'sr': sum(fnum(v, 'success_rate') for v in values) / len(values),
        }
    return out


def build_runtime_table():
    runtime = aggregate_runtime()
    topologies = ['GEA', 'DialtelecomCz', 'Labyrinth_CloudEdge_500', 'BA_CloudEdge_1000']
    methods = [
        'ksp',
        'wp_node',
        'lag',
        'dagger130k_balanced_pure',
        'dagger130k_balanced_pure_risk_shield',
        'dagger130k_balanced_pure_hier_admit_risk_shield',
    ]
    headers = ['Topology'] + [METHOD_LABEL[m] for m in methods]
    rows = []
    for topo in topologies:
        rows.append([TOPO_LABEL[topo]] + [fixed(runtime[(topo, m)]['ms_task'], 2) for m in methods])
    notes = 'Entries are wall-clock milliseconds per task, averaged over 3 seeds x 50 tasks.'
    return headers, rows, notes


def build_step_cost_table():
    rows_in = read_csv(EV / 'paper_final_shield_step_cost_300rep.csv')
    headers = ['Topology', 'Candidates', 'Selected risk ms', 'Full candidate risk ms', 'Audit label ms']
    rows = []
    for row in rows_in:
        rows.append([
            TOPO_LABEL.get(row['topology'], row['topology']),
            row['candidate_count'],
            fixed(fnum(row, 'selected_score_ms_mean'), 4),
            fixed(fnum(row, 'full_score_ms_mean'), 4),
            fixed(fnum(row, 'audit_label_ms_mean'), 4),
        ])
    notes = 'Risk-model timing uses 300 repetitions after warmup; selected-action risk is the online gating path.'
    return headers, rows, notes


def latex_from_markdown_bold(value):
    text = str(value)
    if text.startswith('**') and text.endswith('**'):
        return r'\textbf{' + latex_escape(text[2:-2]) + '}'
    return latex_escape(text)


def latex_table_with_bold(caption, label, headers, rows, notes=None):
    colspec = latex_colspec(headers)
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
        lines.append(' & '.join(latex_from_markdown_bold(x) for x in row) + r' \\')
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    if notes:
        lines.append(r'\vspace{2pt}')
        lines.append(r'\footnotesize{' + latex_escape(notes) + '}')
    lines.append(r'\end{table*}')
    return '\n'.join(lines)


def write_tables(table_specs):
    TABLE_OUT.mkdir(parents=True, exist_ok=True)
    md_parts = [
        '# Paper-ready Results Tables',
        '',
        'Generated from the current completed experiment CSV files. Values are formatted for manuscript transfer; source files remain in `shieldroute/analysis/effect_validation`.',
        '',
    ]
    tex_parts = []
    for title, caption, label, headers, rows, notes, bold in table_specs:
        md_parts.extend([f'## {title}', '', markdown_table(headers, rows), ''])
        if notes:
            md_parts.extend([f'Note: {notes}', ''])
        if bold:
            tex_parts.append(latex_table_with_bold(caption, label, headers, rows, notes))
        else:
            tex_parts.append(latex_table(caption, label, headers, rows, notes=notes))
        tex_parts.append('')
    md_path = TABLE_OUT / 'paper_ready_results.md'
    tex_path = TABLE_OUT / 'paper_ready_results.tex'
    md_path.write_text('\n'.join(md_parts).rstrip() + '\n')
    tex_path.write_text('\n'.join(tex_parts).rstrip() + '\n')
    return md_path, tex_path


def plot_main_delta():
    plt.rcParams.update({
        'font.size': 9,
        'axes.labelsize': 9,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
        'legend.fontsize': 8,
    })
    rows = {row['topology']: row for row in read_csv(EV / 'paper_core_130k_pure_vs_calibrated_shield_paired_success_1000x10.csv')}
    labels = [TOPO_LABEL[t] for t in TOPO_ORDER]
    deltas = [100.0 * fnum(rows[t], 'delta_mean') for t in TOPO_ORDER]
    lows = [100.0 * fnum(rows[t], 'delta_ci95_low') for t in TOPO_ORDER]
    highs = [100.0 * fnum(rows[t], 'delta_ci95_high') for t in TOPO_ORDER]
    yerr = [[d - lo for d, lo in zip(deltas, lows)], [hi - d for d, hi in zip(deltas, highs)]]
    colors = ['#2b6cb0' if d > 0 else '#9b2c2c' if d < 0 else '#4a5568' for d in deltas]

    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    xs = list(range(len(labels)))
    ax.bar(xs, deltas, color=colors, width=0.62, alpha=0.88)
    ax.errorbar(xs, deltas, yerr=yerr, fmt='none', ecolor='#1a202c', elinewidth=1.0, capsize=3)
    ax.axhline(0, color='#2d3748', linewidth=0.8)
    ax.set_ylabel('ShieldRoute - w/o shield (pp)')
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=20, ha='right')
    ax.grid(axis='y', color='#e2e8f0', linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    return save_fig(fig, 'fig_paper_main_delta')


def plot_stress_cases():
    stress_headers, stress_rows, _ = build_stress_table()
    selected = [
        ('No adm.\nbest', 0),
        ('Admission\nbest', 2),
        ('Hier. adm.\n+ shield', 5),
        ('Best\nbaseline', 6),
        ('w/o\nshield', 7),
        ('ShieldRoute', 8),
    ]
    labels = [name for name, _ in selected]
    vals = [float(stress_rows[idx][2]) for _, idx in selected]
    colors = ['#718096', '#4a5568', '#2b6cb0', '#4a5568', '#9b2c2c', '#2b6cb0']

    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    xs = list(range(len(labels)))
    ax.bar(xs, vals, color=colors, width=0.62, alpha=0.90)
    ax.axvline(2.5, color='#cbd5e0', linewidth=0.9)
    ax.text(1.0, 106.2, 'GEANT pressure', ha='center', va='bottom', fontsize=8)
    ax.text(4.0, 106.2, 'Labyrinth hard-load', ha='center', va='bottom', fontsize=8)
    ax.set_ylim(0, 110)
    ax.set_ylabel('Success rate (%)')
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=0, ha='center')
    ax.grid(axis='y', color='#e2e8f0', linewidth=0.8)
    ax.set_axisbelow(True)
    for x, v in zip(xs, vals):
        ax.text(x, v + 1.4, f'{v:.1f}', ha='center', va='bottom', fontsize=8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    return save_fig(fig, 'fig_paper_stress_cases')


def plot_runtime():
    runtime = aggregate_runtime()
    topologies = ['GEA', 'DialtelecomCz', 'Labyrinth_CloudEdge_500', 'BA_CloudEdge_1000']
    methods = [
        'ksp',
        'wp_node',
        'lag',
        'dagger130k_balanced_pure',
        'dagger130k_balanced_pure_risk_shield',
        'dagger130k_balanced_pure_hier_admit_risk_shield',
    ]
    x = list(range(len(topologies)))
    width = 0.12
    colors = ['#4a5568', '#718096', '#a0aec0', '#9b2c2c', '#2b6cb0', '#2c7a7b']

    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    for i, method in enumerate(methods):
        offset = (i - (len(methods) - 1) / 2) * width
        vals = [runtime[(topo, method)]['ms_task'] for topo in topologies]
        ax.bar([xx + offset for xx in x], vals, width=width, label=METHOD_LABEL[method], color=colors[i])
    ax.set_yscale('log')
    ax.set_ylabel('Wall-clock cost (ms/task, log scale)')
    ax.set_xticks(x)
    ax.set_xticklabels([TOPO_LABEL[t] for t in topologies], rotation=15, ha='right')
    ax.grid(axis='y', color='#e2e8f0', linewidth=0.8, which='both')
    ax.set_axisbelow(True)
    ax.legend(ncols=3, fontsize=8, frameon=False, loc='upper left')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    return save_fig(fig, 'fig_paper_runtime_cost')


def save_fig(fig, stem):
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    paths = []
    for suffix in ['png', 'pdf']:
        path = FIG_OUT / f'{stem}.{suffix}'
        fig.savefig(path, dpi=300, bbox_inches='tight')
        paths.append(path)
    plt.close(fig)
    return paths


def write_narrative():
    main_headers, main_rows, _ = build_shield_repair_table()
    stress_headers, stress_rows, _ = build_stress_table()
    path = MACRO / 'docs' / 'paper_package' / 'RESULT_NARRATIVE.md'

    lab_delta = next(row for row in main_rows if row[0] == 'Labyrinth-CloudEdge')[3]
    dial_delta = next(row for row in main_rows if row[0] == 'DialtelecomCz')[3]
    gea_hier = next(row for row in stress_rows if row[1] == 'ShieldRoute + hierarchical admission')[2]
    lab_shield = next(row for row in stress_rows if row[1] == 'ShieldRoute')[2]
    runtime_headers, runtime_rows, _ = build_runtime_table()

    text = f"""# Result Narrative

The strict no-admission comparison separates route selection from task screening. On Abilene and GEANT, every method falls to roughly 35% and 52% standard-load success because no-legal-action failures dominate. On DialtelecomCz, ShieldRoute reaches 93.74%, statistically ties KSP, and significantly exceeds WP, LAG, GEMORL, and CaR-DRL after Holm correction. On Labyrinth, search/compute-aware baselines remain 0.70-0.90 percentage points stronger, which is retained as a method boundary. ShieldRoute should therefore be framed as topology-dependent risk repair rather than a universal replacement for search-based routing. Its internal shield-ablation gains remain topology-dependent: DialtelecomCz improves by {dial_delta} percentage points and Labyrinth-CloudEdge improves by {lab_delta} percentage points over the same base graph policy with the risk shield removed.

The stress experiments clarify when the proposed system matters. In the GEANT pressure setting, action-level shielding alone is insufficient because the dominant bottleneck is admission under overload; hierarchical admission plus shielding reaches {gea_hier}% success. In the constrained Labyrinth hard-load setting, the risk shield reaches {lab_shield}% success and exceeds the best heuristic baseline, showing that near-miss risk prediction is most useful when local learned actions create long-tail feasibility failures.

The runtime results support deployability. The online selected-action risk-score path costs roughly 0.05 ms per decision, while full candidate scoring stays below 0.10 ms in the measured topologies. End-to-end runtime is dominated by graph search, observation construction, and trajectory length rather than by the risk model itself.

Recommended manuscript framing:

1. Present the main claim as feasibility-conditioned, policy-near-miss repair of learned routing/offloading policies under topology-dependent risk.
2. Use the strict no-admission matrix to distinguish routing quality from admission-dominated infeasibility.
3. Use GEANT pressure to motivate hierarchical admission and Labyrinth hard-load to demonstrate shield value under constrained routing.
4. Use the fallback ablation to show that arbitrary overrides are not enough; constrained replacement is necessary.
5. Use the runtime table and step-cost table to argue that the risk model has negligible online overhead.
"""
    path.write_text(text)
    return path


def main():
    TABLE_OUT.mkdir(parents=True, exist_ok=True)
    FIG_OUT.mkdir(parents=True, exist_ok=True)

    table_specs = []
    table_specs.append((
        'Topology Scope',
        'Topology suite used in the final evaluation.',
        'tab:paper_topologies',
        *build_topology_table(),
        False,
    ))
    table_specs.append((
        'Standard-load Baseline Comparison',
        'Standard-load success-rate comparison between routing baselines and ShieldRoute.',
        'tab:standard_load_baselines',
        *build_standard_performance_table(),
        True,
    ))
    table_specs.append((
        'Risk-shield Ablation',
        'Paired ablation of the calibrated risk shield within ShieldRoute.',
        'tab:risk_shield_repair',
        *build_shield_repair_table(),
        False,
    ))
    table_specs.append((
        'Stress and Admission Evidence',
        'Stress-regime evidence for admission and risk-shield contributions.',
        'tab:stress_admission_evidence',
        *build_stress_table(),
        False,
    ))
    table_specs.append((
        'Fallback Ablation',
        'Fallback-policy ablation for the calibrated risk shield.',
        'tab:fallback_ablation',
        *build_fallback_ablation_table(),
        False,
    ))
    table_specs.append((
        'End-to-end Runtime',
        'End-to-end inference and search cost by topology.',
        'tab:runtime_cost',
        *build_runtime_table(),
        False,
    ))
    table_specs.append((
        'Risk-score Step Cost',
        'Single-step risk-model timing for selected-action and candidate-set scoring.',
        'tab:shield_step_cost',
        *build_step_cost_table(),
        False,
    ))

    md_path, tex_path = write_tables(table_specs)
    narrative_path = write_narrative()
    figure_paths = plot_main_delta() + plot_stress_cases() + plot_runtime()

    manifest = {
        'generated': '2026-06-12',
        'tables': [
            str(md_path.relative_to(ROOT)),
            str(tex_path.relative_to(ROOT)),
            'shieldroute/docs/paper_package/tables/core_ablation_success.tex',
            'shieldroute/docs/paper_package/tables/core_ablation_labyrinth_detail.tex',
            'shieldroute/docs/paper_package/tables/no_admission_sr.md',
            'shieldroute/docs/paper_package/tables/no_admission_sr.tex',
        ],
        'narrative': str(narrative_path.relative_to(ROOT)),
        'core_ablation_narrative': 'shieldroute/docs/paper_package/CORE_ABLATION_RESULTS.md',
        'no_admission_narrative': 'shieldroute/docs/paper_package/NO_ADMISSION_RESULTS.md',
        'figures': [
            *[str(p.relative_to(ROOT)) for p in figure_paths],
            'shieldroute/docs/paper_package/figures/fig_tj_core_ablation_effects.png',
            'shieldroute/docs/paper_package/figures/fig_tj_core_ablation_effects.pdf',
            'shieldroute/docs/paper_package/figures/fig_tj_core_ablation_mechanisms.png',
            'shieldroute/docs/paper_package/figures/fig_tj_core_ablation_mechanisms.pdf',
            'shieldroute/docs/paper_package/figures/fig_tj_no_admission_sr.png',
            'shieldroute/docs/paper_package/figures/fig_tj_no_admission_sr.pdf',
        ],
        'source_dir': str(EV.relative_to(ROOT)),
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Wrote {md_path}')
    print(f'Wrote {tex_path}')
    print(f'Wrote {narrative_path}')
    for path in figure_paths:
        print(f'Wrote {path}')
    print(f'Wrote {MANIFEST_OUT}')


if __name__ == '__main__':
    main()
