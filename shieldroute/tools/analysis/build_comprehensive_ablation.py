import csv
import os
from pathlib import Path


os.environ.setdefault('MPLCONFIGDIR', '/tmp/macro_matplotlib')

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
MACRO = ROOT / 'macro'
EV = MACRO / 'analysis' / 'effect_validation'
TABLE_OUT = MACRO / 'docs' / 'paper_package' / 'tables'
FIG_OUT = MACRO / 'docs' / 'paper_package' / 'figures'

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

TOPO_SHORT = {
    'Abi': 'Abi',
    'GEA': 'GEANT',
    'DialtelecomCz': 'Dial',
    'Waxman_CloudEdge_300': 'Waxman',
    'Labyrinth_CloudEdge_500': 'Labyrinth',
    'BA_CloudEdge_1000': 'BA',
}

COLORS = {
    'blue': '#2166AC',
    'teal': '#1B9E77',
    'red': '#B2182B',
    'gray': '#64748B',
    'dark': '#1F2933',
}


def read_csv(path):
    with Path(path).open(newline='') as handle:
        return list(csv.DictReader(handle))


def fnum(row, key, default=0.0):
    value = row.get(key, '') if row else ''
    return default if value in ('', None) else float(value)


def pct(value, digits=2):
    return f'{100.0 * float(value):.{digits}f}'


def markdown_table(headers, rows):
    lines = [
        '| ' + ' | '.join(headers) + ' |',
        '| ' + ' | '.join('---' for _ in headers) + ' |',
    ]
    lines.extend('| ' + ' | '.join(map(str, row)) + ' |' for row in rows)
    return '\n'.join(lines)


def latex_escape(value):
    return str(value).replace('_', r'\_').replace('%', r'\%').replace('&', r'\&')


def latex_table(caption, label, headers, rows, note):
    colspec = 'l' + 'r' * (len(headers) - 1)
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
    lines.extend(' & '.join(latex_escape(item) for item in row) + r' \\' for row in rows)
    lines.extend([
        r'\bottomrule',
        r'\end{tabular}',
        r'\vspace{2pt}',
        r'\footnotesize{' + latex_escape(note) + '}',
        r'\end{table*}',
    ])
    return '\n'.join(lines)


def build_backbone_table():
    rows_30 = read_csv(EV / 'paper_core_dagger30k_policy_no_wait_1000x10.csv')
    rows_large = read_csv(EV / 'paper_core_dagger90k_130k_policy_no_wait_1000x10.csv')
    lookup = {(row['topology'], row['method']): row for row in rows_30 + rows_large}
    methods = [
        ('30k', 'dagger30k_pure'),
        ('90k', 'dagger90k_dial_pure'),
        ('130k', 'dagger130k_balanced_pure'),
    ]
    headers = ['Topology', '30k SR (%)', '90k SR (%)', '130k SR (%)', '130k-30k (pp)']
    table = []
    matrix = []
    for topo in TOPO_ORDER:
        values = [fnum(lookup[(topo, method)], 'success_rate_mean') for _label, method in methods]
        table.append([
            TOPO_LABEL[topo],
            pct(values[0]),
            pct(values[1]),
            pct(values[2]),
            f'{100.0 * (values[2] - values[0]):+.2f}',
        ])
        matrix.append(values)
    note = 'Matched standard-load evaluation: 10 seeds x 1000 tasks per topology and checkpoint.'
    return headers, table, note, np.asarray(matrix), [item[0] for item in methods]


def build_feature_ablation():
    specs = [
        ('w/o risk shield', 'paper_p0_feature_ablation_labyrinth_base_300x3.csv'),
        ('Context only', 'paper_p0_feature_ablation_labyrinth_context_only_300x3.csv'),
        ('+ policy bit', 'paper_p0_feature_ablation_labyrinth_policy_context_tail_300x3.csv'),
        ('+ stress-mixed data', 'paper_p0_feature_ablation_labyrinth_stress_mixed_300x3.csv'),
        ('+ near-miss mining', 'paper_p0_feature_ablation_labyrinth_nearmiss_final_300x3.csv'),
    ]
    labels = []
    success = []
    override = []
    for label, filename in specs:
        row = read_csv(EV / filename)[0]
        labels.append(label)
        success.append(100.0 * fnum(row, 'success_rate_mean'))
        override.append(100.0 * fnum(row, 'shield_override_ratio_mean'))
    return labels, np.asarray(success), np.asarray(override)


def build_threshold_table():
    rows = read_csv(EV / 'paper_core_130k_threshold_performance_sweep_500x3.csv')
    topologies = ['GEA', 'DialtelecomCz', 'Labyrinth_CloudEdge_500']
    thresholds = [0.45, 0.65, 0.80, 0.95]
    lookup = {(row['topology'], float(row['threshold'])): row for row in rows}
    headers = ['Topology', '0.45 SR/Ovr', '0.65 SR/Ovr', '0.80 SR/Ovr', '0.95 SR/Ovr']
    table = []
    for topo in topologies:
        cells = []
        for threshold in thresholds:
            row = lookup[(topo, threshold)]
            cells.append(
                f"{pct(fnum(row, 'success_rate_mean'))}/{pct(fnum(row, 'shield_override_ratio_mean'))}"
            )
        table.append([TOPO_LABEL[topo]] + cells)
    note = 'Each cell is success rate/override rate (%); 3 seeds x 500 tasks per topology and threshold.'
    return headers, table, note, rows, topologies, thresholds


def build_fallback_matrix():
    specs = [
        ('Random legal', 'paper_core_130k_shield_ablation_random_legal_1000x5.csv'),
        ('KSP', 'paper_core_130k_shield_ablation_ksp_1000x5.csv'),
        ('Min-risk', 'paper_core_130k_shield_ablation_min_risk_1000x5.csv'),
        ('Viability-first', 'paper_core_130k_shield_ablation_viability_first_1000x5.csv'),
        ('Risk-viability', 'paper_core_130k_calibrated_risk_shield_1000x10.csv'),
    ]
    topologies = ['DialtelecomCz', 'Labyrinth_CloudEdge_500', 'BA_CloudEdge_1000']
    matrix = []
    for _label, filename in specs:
        by_topo = {row['topology']: row for row in read_csv(EV / filename)}
        matrix.append([100.0 * fnum(by_topo[topo], 'success_rate_mean') for topo in topologies])
    return [item[0] for item in specs], topologies, np.asarray(matrix)


def setup_style():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 8.5,
        'axes.labelsize': 8.5,
        'axes.titlesize': 9.2,
        'xtick.labelsize': 7.5,
        'ytick.labelsize': 7.5,
        'legend.fontsize': 7.2,
        'figure.dpi': 300,
        'savefig.dpi': 450,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })


def panel_label(ax, label):
    ax.text(-0.13, 1.08, label, transform=ax.transAxes, fontsize=10.5, fontweight='bold')


def plot_dashboard(backbone, scale_labels, threshold_rows, threshold_topos, thresholds):
    setup_style()
    fig = plt.figure(figsize=(8.25, 6.2))
    grid = fig.add_gridspec(2, 2, hspace=0.58, wspace=0.55)
    ax_backbone = fig.add_subplot(grid[0, 0])
    ax_features = fig.add_subplot(grid[0, 1])
    ax_threshold = fig.add_subplot(grid[1, 0])
    ax_fallback = fig.add_subplot(grid[1, 1])

    gains = 100.0 * (backbone - backbone[:, [0]])
    vmax = max(1.0, float(np.max(np.abs(gains))))
    image = ax_backbone.imshow(gains, cmap='RdBu', vmin=-vmax, vmax=vmax, aspect='auto')
    ax_backbone.set_xticks(range(len(scale_labels)))
    ax_backbone.set_xticklabels(scale_labels)
    ax_backbone.set_yticks(range(len(TOPO_ORDER)))
    ax_backbone.set_yticklabels([TOPO_SHORT[topo] for topo in TOPO_ORDER])
    for i in range(gains.shape[0]):
        for j in range(gains.shape[1]):
            ax_backbone.text(j, i, f'{gains[i, j]:+.1f}', ha='center', va='center', fontsize=7)
    for spine in ax_backbone.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(image, ax=ax_backbone, fraction=0.045, pad=0.02)
    cbar.set_label('Delta SR (pp)')
    cbar.outline.set_visible(False)
    ax_backbone.set_title('QNN training-scale ablation', loc='left')
    panel_label(ax_backbone, 'A')

    feature_labels, feature_sr, _feature_override = build_feature_ablation()
    feature_short = ['No shield', 'Context', '+ policy bit', '+ stress mix', '+ near-miss']
    y = np.arange(len(feature_labels))[::-1]
    colors = [COLORS['red'], '#94A3B8', '#7891AB', COLORS['teal'], COLORS['blue']]
    ax_features.barh(y, feature_sr, color=colors, height=0.64)
    ax_features.axvline(feature_sr[0], color=COLORS['red'], ls='--', lw=0.9)
    for yi, value in zip(y, feature_sr):
        ax_features.text(value + 0.18, yi, f'{value:.1f}', va='center', fontsize=7)
    ax_features.set_yticks(y)
    ax_features.set_yticklabels(feature_short)
    ax_features.set_xlim(80, 101.5)
    ax_features.set_xlabel('Success rate (%)')
    ax_features.grid(axis='x', color='#DDE5EE', lw=0.65)
    ax_features.set_axisbelow(True)
    ax_features.spines[['top', 'right']].set_visible(False)
    ax_features.set_title('Risk-model component ablation', loc='left')
    panel_label(ax_features, 'B')

    threshold_lookup = {(row['topology'], float(row['threshold'])): row for row in threshold_rows}
    line_colors = [COLORS['gray'], COLORS['teal'], COLORS['blue']]
    annotation_offsets = {
        'GEA': {0.45: (4, 4), 0.65: (4, -12), 0.80: (4, 4), 0.95: (4, 4)},
        'DialtelecomCz': {0.45: (4, 9), 0.65: (4, -12), 0.80: (4, 4), 0.95: (4, -12)},
        'Labyrinth_CloudEdge_500': {0.45: (4, -12), 0.65: (4, 4), 0.80: (4, -12), 0.95: (4, 4)},
    }
    for topo, color in zip(threshold_topos, line_colors):
        xs = [100.0 * fnum(threshold_lookup[(topo, threshold)], 'shield_override_ratio_mean') for threshold in thresholds]
        ys = [100.0 * fnum(threshold_lookup[(topo, threshold)], 'success_rate_mean') for threshold in thresholds]
        ax_threshold.plot(xs, ys, marker='o', color=color, lw=1.4, label=TOPO_SHORT[topo])
        for x, yv, threshold in zip(xs, ys, thresholds):
            ax_threshold.annotate(
                f'{threshold:.2f}',
                (x, yv),
                xytext=annotation_offsets[topo][threshold],
                textcoords='offset points',
                fontsize=6,
            )
    ax_threshold.set_xlabel('Override rate (%)')
    ax_threshold.set_ylabel('Success rate (%)')
    ax_threshold.grid(color='#DDE5EE', lw=0.65)
    ax_threshold.set_axisbelow(True)
    ax_threshold.spines[['top', 'right']].set_visible(False)
    ax_threshold.legend(frameon=False, loc='upper right')
    ax_threshold.set_title('Calibration threshold trade-off', loc='left')
    panel_label(ax_threshold, 'C')

    fallback_labels, fallback_topos, fallback = build_fallback_matrix()
    fallback_loss = 100.0 - fallback
    image = ax_fallback.imshow(fallback_loss, cmap='YlOrRd', vmin=0, vmax=max(5.0, float(fallback_loss.max())), aspect='auto')
    ax_fallback.set_xticks(range(len(fallback_topos)))
    ax_fallback.set_xticklabels([TOPO_SHORT[topo] for topo in fallback_topos], rotation=20, ha='right')
    ax_fallback.set_yticks(range(len(fallback_labels)))
    ax_fallback.set_yticklabels(fallback_labels)
    for i in range(fallback.shape[0]):
        for j in range(fallback.shape[1]):
            color = 'white' if fallback_loss[i, j] > 2.5 else COLORS['dark']
            ax_fallback.text(j, i, f'{fallback[i, j]:.1f}', ha='center', va='center', fontsize=7, color=color)
    for spine in ax_fallback.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(image, ax=ax_fallback, fraction=0.045, pad=0.02)
    cbar.set_label('Failure rate (%)')
    cbar.outline.set_visible(False)
    ax_fallback.set_title('Fallback-policy ablation (SR %)', loc='left')
    panel_label(ax_fallback, 'D')

    FIG_OUT.mkdir(parents=True, exist_ok=True)
    paths = []
    for suffix in ('png', 'pdf'):
        path = FIG_OUT / f'fig_tj_comprehensive_ablation.{suffix}'
        fig.savefig(path, bbox_inches='tight', pad_inches=0.04)
        paths.append(path)
    plt.close(fig)
    return paths


def main():
    TABLE_OUT.mkdir(parents=True, exist_ok=True)
    backbone_headers, backbone_rows, backbone_note, backbone, scale_labels = build_backbone_table()
    threshold_headers, threshold_rows_table, threshold_note, threshold_rows, threshold_topos, thresholds = build_threshold_table()

    md = [
        '# Comprehensive Ablation Evidence',
        '',
        'Each block uses a matched protocol internally. Results from different blocks should not be compared as if they came from one shared trial.',
        '',
        '## QNN Training-Scale Ablation',
        '',
        markdown_table(backbone_headers, backbone_rows),
        '',
        f'Note: {backbone_note}',
        '',
        '## Calibration Threshold Sensitivity',
        '',
        markdown_table(threshold_headers, threshold_rows_table),
        '',
        f'Note: {threshold_note}',
        '',
        '## Coverage',
        '',
        '- QNN backbone: training scale/checkpoint.',
        '- Risk model: context, policy indicator, stress-mixed data, and near-miss mining.',
        '- Calibration: threshold-success-override trade-off and LOTO transfer.',
        '- Intervention: fallback policy.',
        '- System boundary: action shield versus hierarchical admission.',
        '',
    ]
    tex = [
        latex_table(
            'QNN backbone training-scale ablation under standard load.',
            'tab:backbone_scale_ablation',
            backbone_headers,
            backbone_rows,
            backbone_note,
        ),
        '',
        latex_table(
            'Calibration-threshold sensitivity of ShieldRoute.',
            'tab:threshold_sensitivity_ablation',
            threshold_headers,
            threshold_rows_table,
            threshold_note,
        ),
        '',
    ]
    md_path = TABLE_OUT / 'comprehensive_ablation.md'
    tex_path = TABLE_OUT / 'comprehensive_ablation.tex'
    md_path.write_text('\n'.join(md))
    tex_path.write_text('\n'.join(tex))
    figure_paths = plot_dashboard(backbone, scale_labels, threshold_rows, threshold_topos, thresholds)
    print(f'Wrote {md_path}')
    print(f'Wrote {tex_path}')
    for path in figure_paths:
        print(f'Wrote {path}')


if __name__ == '__main__':
    main()
