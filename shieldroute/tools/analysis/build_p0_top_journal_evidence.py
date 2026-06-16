import csv
import json
import os
import shutil
from pathlib import Path


os.environ.setdefault('MPLCONFIGDIR', '/tmp/macro_matplotlib')

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[3]
MACRO = ROOT / 'macro'
EV = MACRO / 'analysis' / 'effect_validation'
MAINT = MACRO / 'analysis' / 'maintenance'
TABLE_OUT = MACRO / 'docs' / 'paper_package' / 'tables'
FIG_OUT = MACRO / 'docs' / 'paper_package' / 'figures'
MANIFEST_OUT = MACRO / 'docs' / 'paper_package' / 'p0_top_journal_evidence_manifest.json'


TOPO_LABEL = {
    'Abi': 'Abilene',
    'GEA': 'GEANT',
    'DialtelecomCz': 'DialtelecomCz',
    'Waxman_CloudEdge_300': 'Waxman-CloudEdge',
    'Labyrinth_CloudEdge_500': 'Labyrinth-CloudEdge',
    'BA_CloudEdge_1000': 'BA-CloudEdge',
}

MECHANISM_LABEL = {
    **TOPO_LABEL,
    'Waxman_MEC_300': 'Waxman hard-pressure diagnostic',
    'BA_MEC_300': 'BA hard-pressure diagnostic',
    'Labyrinth_MEC_200': 'Labyrinth near-miss diagnostic',
}

TOPO_ORDER = [
    'Abi',
    'GEA',
    'DialtelecomCz',
    'Waxman_CloudEdge_300',
    'Labyrinth_CloudEdge_500',
    'BA_CloudEdge_1000',
]

RUNTIME_TOPO_ORDER = ['GEA', 'DialtelecomCz', 'Labyrinth_CloudEdge_500', 'BA_CloudEdge_1000']

POLICY = 'dagger130k_balanced_pure'
SHIELD = 'dagger130k_balanced_pure_risk_shield'
HEURISTICS = ['wp_node', 'lag', 'gemorl_offloading', 'car_drl']


def read_csv(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def fnum(row, key, default=0.0):
    if row is None:
        return default
    value = row.get(key, '')
    if value in ('', None):
        return default
    return float(value)


def pct(value, digits=2):
    return f'{100.0 * float(value):.{digits}f}'


def pp(value, digits=2):
    sign = '+' if float(value) >= 0 else ''
    return f'{sign}{100.0 * float(value):.{digits}f}'


def fixed(value, digits=3):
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
    return (
        str(text)
        .replace('\\', r'\textbackslash{}')
        .replace('_', r'\_')
        .replace('%', r'\%')
        .replace('&', r'\&')
    )


def latex_colspec(headers):
    text_headers = {'Topology', 'Scenario', 'Variant', 'Decision', 'Nearest', 'Level'}
    return ''.join('l' if header in text_headers else 'r' for header in headers)


def latex_table(caption, label, headers, rows, note=None):
    lines = [
        r'\begin{table*}[t]',
        r'\centering',
        r'\small',
        rf'\caption{{{latex_escape(caption)}}}',
        rf'\label{{{label}}}',
        rf'\begin{{tabular}}{{{latex_colspec(headers)}}}',
        r'\toprule',
        ' & '.join(latex_escape(h) for h in headers) + r' \\',
        r'\midrule',
    ]
    for row in rows:
        lines.append(' & '.join(latex_escape(x) for x in row) + r' \\')
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    if note:
        lines.append(r'\vspace{2pt}')
        lines.append(r'\footnotesize{' + latex_escape(note) + '}')
    lines.append(r'\end{table*}')
    return '\n'.join(lines)


def row_by_topology(rows, method=None):
    out = {}
    for row in rows:
        if method is not None and row.get('method') != method:
            continue
        out[row['topology']] = row
    return out


def build_loto_table():
    base = row_by_topology(read_csv(EV / 'paper_p0_loto_130k_base_300x3.csv'), POLICY)
    shield = row_by_topology(read_csv(EV / 'paper_p0_loto_130k_shield_300x3.csv'), SHIELD)
    loo = row_by_topology(read_csv(EV / 'paper_p0_loto_130k_thresholds_500x5.csv'))
    exact = row_by_topology(read_csv(EV / 'paper_p0_loto_130k_threshold_source_500x5.csv'))

    headers = [
        'Topology',
        'Exact thr',
        'LOO thr',
        'Decision',
        'Nearest',
        'w/o Shield SR (%)',
        'ShieldRoute LOO SR (%)',
        'Delta (pp)',
        'Override (%)',
    ]
    rows = []
    for topo in TOPO_ORDER:
        base_row = base[topo]
        shield_row = shield[topo]
        loo_row = loo[topo]
        delta = fnum(shield_row, 'success_rate_mean') - fnum(base_row, 'success_rate_mean')
        rows.append([
            TOPO_LABEL[topo],
            fixed(fnum(exact[topo], 'deployment_threshold'), 3),
            fixed(fnum(loo_row, 'deployment_threshold'), 3),
            loo_row.get('decision', '-').replace('_', ' '),
            f"{TOPO_LABEL.get(loo_row.get('nearest_topology'), loo_row.get('nearest_topology', '-'))}"
            f" ({fixed(fnum(loo_row, 'nearest_similarity'), 3)})",
            pct(fnum(base_row, 'success_rate_mean')),
            pct(fnum(shield_row, 'success_rate_mean')),
            pp(delta),
            pct(fnum(shield_row, 'shield_override_ratio_mean')),
        ])
    note = 'LOO thresholds hide the target topology calibration row and use topology-descriptor support gating.'
    return headers, rows, note


def best_heuristic(rows, topo):
    candidates = [
        row for row in rows
        if row.get('topology') == topo and row.get('method') in HEURISTICS
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda row: fnum(row, 'success_rate_mean'))


def dynamic_files():
    return [
        ('0/0', 'p000', EV / 'paper_p0_dynamic_baselines_p000_100x2.csv', EV / 'paper_p0_dynamic_shield_p000_100x2.csv'),
        ('1/0.5', 'p010', EV / 'paper_p0_dynamic_baselines_p010_100x2.csv', EV / 'paper_p0_dynamic_shield_p010_100x2.csv'),
        ('3/1', 'p030', EV / 'paper_p0_dynamic_baselines_p030_100x2.csv', EV / 'paper_p0_dynamic_shield_p030_100x2.csv'),
    ]


def build_dynamic_table():
    headers = [
        'Level',
        'Topology',
        'Best heuristic SR (%)',
        'w/o Shield SR (%)',
        'ShieldRoute SR (%)',
        'Shield Gain (pp)',
        'Override (%)',
    ]
    rows = []
    for level, _tag, baseline_path, shield_path in dynamic_files():
        baseline_rows = read_csv(baseline_path)
        shield_rows = row_by_topology(read_csv(shield_path), SHIELD)
        qnn = row_by_topology(baseline_rows, POLICY)
        for topo in RUNTIME_TOPO_ORDER:
            best = best_heuristic(baseline_rows, topo)
            shield = shield_rows[topo]
            qnn_row = qnn[topo]
            delta = fnum(shield, 'success_rate_mean') - fnum(qnn_row, 'success_rate_mean')
            rows.append([
                level,
                TOPO_LABEL[topo],
                pct(fnum(best, 'success_rate_mean')) if best else '-',
                pct(fnum(qnn_row, 'success_rate_mean')),
                pct(fnum(shield, 'success_rate_mean')),
                pp(delta),
                pct(fnum(shield, 'shield_override_ratio_mean')),
            ])
    note = 'Level is dynamic link/node failure probability in percent. Best heuristic is max over WP/LAG/GEMORL/CaR-DRL.'
    return headers, rows, note


def build_feature_ablation_table():
    files = [
        ('w/o risk shield', EV / 'paper_p0_feature_ablation_labyrinth_base_300x3.csv', POLICY),
        ('Context only', EV / 'paper_p0_feature_ablation_labyrinth_context_only_300x3.csv', SHIELD),
        ('+ policy bit', EV / 'paper_p0_feature_ablation_labyrinth_policy_context_tail_300x3.csv', SHIELD),
        ('+ stress-mixed data', EV / 'paper_p0_feature_ablation_labyrinth_stress_mixed_300x3.csv', SHIELD),
        ('+ near-miss mining', EV / 'paper_p0_feature_ablation_labyrinth_nearmiss_final_300x3.csv', SHIELD),
    ]
    parsed = []
    base_sr = None
    for label, path, method in files:
        row = next((item for item in read_csv(path) if item.get('method') == method), None)
        sr = fnum(row, 'success_rate_mean')
        if base_sr is None:
            base_sr = sr
        parsed.append((label, row, sr))
    headers = ['Variant', 'SR (%)', 'Gain vs w/o shield (pp)', 'Completion T', 'Override (%)']
    rows = []
    for label, row, sr in parsed:
        rows.append([
            label,
            pct(sr),
            pp(sr - base_sr),
            fixed(fnum(row, 'completion_time_mean'), 3),
            '-' if label == 'w/o risk shield' else pct(fnum(row, 'shield_override_ratio_mean')),
        ])
    note = 'All rows use Labyrinth-CloudEdge hard-load stress, 300 tasks x 3 seeds, capacity scale 0.7/0.7.'
    return headers, rows, note


def build_mechanism_tables():
    dist_rows = read_csv(MAINT / 'risk_shield_selected_action_risk_distribution.csv')
    dist_headers = ['Topology', 'Samples', 'True risk (%)', 'Pred >=0.95 (%)', 'Precision (%)', 'Recall (%)', 'FPR (%)', 'P95']
    dist_table = []
    for row in dist_rows:
        dist_table.append([
            MECHANISM_LABEL.get(row['topology'], row['topology']),
            row['samples'],
            pct(fnum(row, 'true_risk_rate')),
            pct(fnum(row, 'predicted_risk_rate_at_095')),
            pct(fnum(row, 'precision_at_095')),
            pct(fnum(row, 'recall_at_095')),
            pct(fnum(row, 'fpr_at_095')),
            fixed(fnum(row, 'score_p95'), 4),
        ])

    cf_rows = read_csv(MAINT / 'risk_shield_override_counterfactual.csv')
    cf_headers = ['Scenario', 'Base SR (%)', 'Shield SR (%)', 'Delta (pp)', 'CI95 (pp)', 'Override (%)', 'TP override (%)']
    cf_table = []
    for row in cf_rows:
        cf_table.append([
            row['setting'],
            pct(fnum(row, 'base_success_rate')),
            pct(fnum(row, 'shield_success_rate')),
            pp(fnum(row, 'delta_success_rate')),
            f"[{pp(fnum(row, 'delta_ci95_low'))}, {pp(fnum(row, 'delta_ci95_high'))}]",
            pct(fnum(row, 'shield_override_ratio')),
            pct(fnum(row, 'true_positive_override_ratio')),
        ])
    return (dist_headers, dist_table), (cf_headers, cf_table)


def write_outputs():
    TABLE_OUT.mkdir(parents=True, exist_ok=True)
    FIG_OUT.mkdir(parents=True, exist_ok=True)

    table_specs = [
        ('LOTO Threshold Transfer', 'Leave-one-topology-out threshold transfer for the current 130k policy.', 'tab:p0_loto_transfer', *build_loto_table()),
        ('Dynamic Perturbation Robustness', 'Dynamic link/node perturbation robustness.', 'tab:p0_dynamic_robustness', *build_dynamic_table()),
        ('Risk Model Feature Ablation', 'Risk-model feature and data ablation on Labyrinth hard-load.', 'tab:p0_feature_ablation', *build_feature_ablation_table()),
    ]
    dist, cf = build_mechanism_tables()
    table_specs.extend([
        ('Selected Risk Distribution', 'Selected-action risk-score distribution.', 'tab:p0_selected_risk_distribution', dist[0], dist[1], 'Mechanism evidence generated by risk_shield_mechanism_evidence.py; diagnostic topology labels are separated from the main 200-1000 node comparison matrix.'),
        ('Override Counterfactual', 'Same-seed shield override counterfactual evidence.', 'tab:p0_override_counterfactual', cf[0], cf[1], 'Counterfactual rows are mechanism diagnostics under hard pressure.'),
    ])

    md_lines = ['# P0 Top-Journal Evidence Package', '']
    tex_parts = []
    for title, caption, label, headers, rows, note in table_specs:
        md_lines.extend([f'## {title}', '', markdown_table(headers, rows), ''])
        if note:
            md_lines.extend([f'Note: {note}', ''])
        tex_parts.append(latex_table(caption, label, headers, rows, note))
        tex_parts.append('')

    md_path = TABLE_OUT / 'p0_top_journal_evidence.md'
    tex_path = TABLE_OUT / 'p0_top_journal_evidence.tex'
    md_path.write_text('\n'.join(md_lines).rstrip() + '\n')
    tex_path.write_text('\n'.join(tex_parts).rstrip() + '\n')

    figure_paths = []
    figure_paths.extend(plot_loto())
    figure_paths.extend(plot_dynamic())
    figure_paths.extend(plot_feature_ablation())
    figure_paths.extend(copy_mechanism_figures())

    manifest = {
        'generated': '2026-06-07',
        'tables': [str(md_path.relative_to(ROOT)), str(tex_path.relative_to(ROOT))],
        'figures': [str(path.relative_to(ROOT)) for path in figure_paths],
        'source_files': [
            'shieldroute/analysis/effect_validation/paper_p0_loto_130k_base_300x3.csv',
            'shieldroute/analysis/effect_validation/paper_p0_loto_130k_shield_300x3.csv',
            'shieldroute/analysis/effect_validation/paper_p0_loto_130k_thresholds_500x5.csv',
            'shieldroute/analysis/effect_validation/paper_p0_dynamic_baselines_p000_100x2.csv',
            'shieldroute/analysis/effect_validation/paper_p0_dynamic_baselines_p010_100x2.csv',
            'shieldroute/analysis/effect_validation/paper_p0_dynamic_baselines_p030_100x2.csv',
            'shieldroute/analysis/effect_validation/paper_p0_dynamic_shield_p000_100x2.csv',
            'shieldroute/analysis/effect_validation/paper_p0_dynamic_shield_p010_100x2.csv',
            'shieldroute/analysis/effect_validation/paper_p0_dynamic_shield_p030_100x2.csv',
            'shieldroute/analysis/effect_validation/paper_p0_feature_ablation_labyrinth_base_300x3.csv',
            'shieldroute/analysis/effect_validation/paper_p0_feature_ablation_labyrinth_context_only_300x3.csv',
            'shieldroute/analysis/effect_validation/paper_p0_feature_ablation_labyrinth_policy_context_tail_300x3.csv',
            'shieldroute/analysis/effect_validation/paper_p0_feature_ablation_labyrinth_stress_mixed_300x3.csv',
            'shieldroute/analysis/effect_validation/paper_p0_feature_ablation_labyrinth_nearmiss_final_300x3.csv',
            'shieldroute/analysis/maintenance/risk_shield_selected_action_risk_distribution.csv',
            'shieldroute/analysis/maintenance/risk_shield_override_counterfactual.csv',
        ],
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Wrote {md_path}')
    print(f'Wrote {tex_path}')
    for path in figure_paths:
        print(f'Wrote {path}')
    print(f'Wrote {MANIFEST_OUT}')
    return md_path, tex_path, figure_paths


def save_fig(fig, stem):
    paths = []
    for suffix in ['png', 'pdf']:
        path = FIG_OUT / f'{stem}.{suffix}'
        fig.savefig(path, dpi=300, bbox_inches='tight')
        paths.append(path)
    plt.close(fig)
    return paths


def plot_loto():
    _headers, rows, _note = build_loto_table()
    labels = [row[0] for row in rows]
    deltas = [float(row[7]) for row in rows]
    colors = ['#2b6cb0' if value >= 0 else '#9b2c2c' for value in deltas]
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    xs = range(len(labels))
    ax.bar(xs, deltas, color=colors, width=0.62, alpha=0.88)
    ax.axhline(0, color='#2d3748', linewidth=0.8)
    ax.set_ylabel('ShieldRoute LOO - w/o shield (pp)')
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels, rotation=20, ha='right')
    ax.grid(axis='y', color='#e2e8f0', linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    return save_fig(fig, 'fig_p0_loto_transfer')


def plot_dynamic():
    _headers, rows, _note = build_dynamic_table()
    levels = ['0/0', '1/0.5', '3/1']
    topologies = [TOPO_LABEL[topo] for topo in RUNTIME_TOPO_ORDER]
    fig, axes = plt.subplots(1, len(topologies), figsize=(9.0, 2.8), sharey=True)
    for ax, topo_label in zip(axes, topologies):
        sub = [row for row in rows if row[1] == topo_label]
        qnn = [float(row[3]) for row in sub]
        shield = [float(row[4]) for row in sub]
        best = [float(row[2]) for row in sub]
        ax.plot(levels, best, marker='o', color='#4a5568', label='Best heuristic')
        ax.plot(levels, qnn, marker='o', color='#9b2c2c', label='w/o shield')
        ax.plot(levels, shield, marker='o', color='#2b6cb0', label='ShieldRoute')
        ax.set_title(topo_label, fontsize=9)
        ax.set_ylim(80, 101.5)
        ax.grid(axis='y', color='#e2e8f0', linewidth=0.8)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    axes[0].set_ylabel('Success rate (%)')
    axes[0].legend(frameon=False, fontsize=7, loc='lower left')
    fig.supxlabel('Dynamic link/node failure probability (%)', fontsize=9)
    fig.tight_layout()
    return save_fig(fig, 'fig_p0_dynamic_robustness')


def plot_feature_ablation():
    _headers, rows, _note = build_feature_ablation_table()
    labels = [row[0] for row in rows]
    values = [float(row[1]) for row in rows]
    colors = ['#9b2c2c'] + ['#718096', '#4a5568', '#2c7a7b', '#2b6cb0']
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    xs = range(len(labels))
    ax.bar(xs, values, color=colors, width=0.62, alpha=0.9)
    ax.set_ylabel('Success rate (%)')
    ax.set_ylim(80, 101)
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels, rotation=15, ha='right')
    ax.grid(axis='y', color='#e2e8f0', linewidth=0.8)
    for x, value in zip(xs, values):
        ax.text(x, value + 0.5, f'{value:.1f}', ha='center', va='bottom', fontsize=8)
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    return save_fig(fig, 'fig_p0_feature_ablation')


def copy_mechanism_figures():
    specs = [
        (MACRO / 'docs' / 'maintenance' / 'figures' / 'fig_risk_shield_selected_action_distribution.png', 'fig_p0_selected_action_risk_distribution.png'),
        (MACRO / 'docs' / 'maintenance' / 'figures' / 'fig_risk_shield_override_counterfactual.png', 'fig_p0_override_counterfactual.png'),
        (MACRO / 'docs' / 'maintenance' / 'figures' / 'fig_risk_shield_nearmiss_cases.png', 'fig_p0_nearmiss_cases.png'),
        (MACRO / 'docs' / 'maintenance' / 'figures' / 'fig_risk_shield_nearmiss_cases.pdf', 'fig_p0_nearmiss_cases.pdf'),
    ]
    out = []
    for src, name in specs:
        if not src.exists():
            continue
        dst = FIG_OUT / name
        shutil.copyfile(src, dst)
        out.append(dst)
    return out


def main():
    write_outputs()


if __name__ == '__main__':
    main()
