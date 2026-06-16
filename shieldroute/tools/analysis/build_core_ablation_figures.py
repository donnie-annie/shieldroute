import csv
import json
import os
from pathlib import Path


os.environ.setdefault('MPLCONFIGDIR', '/tmp/macro_matplotlib')

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[3]
SUMMARY = (
    ROOT
    / 'macro'
    / 'analysis'
    / 'effect_validation'
    / 'core_ablation'
    / 'formal'
    / 'summary'
)
FIG_OUT = ROOT / 'macro' / 'docs' / 'paper_package' / 'figures'
MANIFEST_OUT = ROOT / 'macro' / 'docs' / 'paper_package' / 'core_ablation_figures_manifest.json'

TOPOLOGIES = [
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
TOPO_SHORT = {
    'Abi': 'Abilene',
    'GEA': 'GEANT',
    'DialtelecomCz': 'Dial',
    'Waxman_CloudEdge_300': 'Waxman',
    'Labyrinth_CloudEdge_500': 'Labyrinth',
    'BA_CloudEdge_1000': 'BA',
}

COMPONENTS = [
    ('no_shield', 'Risk shield', 'Full - w/o shield'),
    ('no_nearmiss', 'Near-miss mining', 'Full - w/o near-miss'),
    ('no_feasibility', 'Feasibility context', 'Full - w/o feasibility'),
    ('no_calibration', 'Threshold selection', 'Evidence-aware - fixed 0.95'),
]
VARIANT_LABELS = {
    'full': 'ShieldRoute',
    'no_shield': 'w/o risk shield',
    'no_nearmiss': 'w/o near-miss',
    'no_feasibility': 'w/o feasibility context',
    'no_calibration': 'Fixed threshold (0.95)',
}
VARIANT_SHORT = {
    'full': 'Full',
    'no_nearmiss': 'No near-miss',
    'no_feasibility': 'No feasibility',
    'no_calibration': 'Fixed 0.95',
}

COLORS = {
    'standard': '#0072B2',
    'heavy': '#D55E00',
    'positive': '#0072B2',
    'negative': '#B2182B',
    'neutral': '#6B7280',
    'dark': '#1F2933',
    'grid': '#D9E2EC',
    'light': '#F4F7FA',
    'green': '#009E73',
    'purple': '#7B3294',
}


def read_csv(path):
    with Path(path).open(newline='') as handle:
        return list(csv.DictReader(handle))


def setup_style():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 8.2,
        'axes.labelsize': 8.2,
        'axes.titlesize': 9.2,
        'xtick.labelsize': 7.4,
        'ytick.labelsize': 7.4,
        'legend.fontsize': 7.2,
        'figure.dpi': 300,
        'savefig.dpi': 600,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.04,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'axes.linewidth': 0.65,
        'xtick.major.width': 0.55,
        'ytick.major.width': 0.55,
        'axes.unicode_minus': True,
    })


def panel_label(ax, label):
    ax.text(
        -0.13,
        1.08,
        label,
        transform=ax.transAxes,
        ha='left',
        va='top',
        fontsize=10.5,
        fontweight='bold',
        color=COLORS['dark'],
    )


def clean_axes(ax, grid_axis='x'):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color=COLORS['grid'], linewidth=0.6)
        ax.set_axisbelow(True)


def save_figure(fig, stem):
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    paths = []
    for suffix in ('png', 'pdf'):
        output = FIG_OUT / f'{stem}.{suffix}'
        fig.savefig(output)
        paths.append(output)
    plt.close(fig)
    return paths


def plot_effect_forest(stats_rows):
    lookup = {
        (row['removed_component'], row['load'], row['topology']): row
        for row in stats_rows
    }
    setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(8.25, 6.2), constrained_layout=True)
    x_limits = {
        'no_shield': (-1.5, 6.6),
        'no_nearmiss': (-0.45, 1.05),
        'no_feasibility': (-0.8, 21.2),
        'no_calibration': (-3.0, 0.85),
    }
    offsets = {'standard': -0.13, 'heavy': 0.13}
    markers = {'standard': 'o', 'heavy': 'D'}
    y_base = np.arange(len(TOPOLOGIES))

    for panel, (ax, (component, title, xlabel)) in enumerate(zip(axes.flat, COMPONENTS)):
        ax.axvspan(-0.06, 0.06, color=COLORS['light'], zorder=0)
        ax.axvline(0.0, color=COLORS['dark'], linewidth=0.8, zorder=1)
        for load in ('standard', 'heavy'):
            for index, topology in enumerate(TOPOLOGIES):
                row = lookup[(component, load, topology)]
                mean = 100.0 * float(row['full_minus_ablation_mean'])
                low = 100.0 * float(row['ci95_low'])
                high = 100.0 * float(row['ci95_high'])
                significant = float(row['holm_p_adjusted']) < 0.05
                y = y_base[index] + offsets[load]
                ax.hlines(y, low, high, color=COLORS[load], linewidth=1.15, zorder=2)
                ax.scatter(
                    mean,
                    y,
                    s=34,
                    marker=markers[load],
                    facecolor=COLORS[load] if significant else 'white',
                    edgecolor=COLORS[load],
                    linewidth=0.9,
                    zorder=3,
                )
                if topology in ('DialtelecomCz', 'Labyrinth_CloudEdge_500') and abs(mean) >= 0.35:
                    span = x_limits[component][1] - x_limits[component][0]
                    if mean >= 0:
                        x_text, ha = high + 0.018 * span, 'left'
                    else:
                        x_text, ha = low - 0.018 * span, 'right'
                    ax.text(x_text, y, f'{mean:+.2f}', ha=ha, va='center', fontsize=6.5)

        ax.set_yticks(y_base)
        ax.set_yticklabels([TOPO_LABELS[topology] for topology in TOPOLOGIES])
        ax.invert_yaxis()
        ax.set_xlim(*x_limits[component])
        ax.set_xlabel(f'{xlabel} success rate (pp)')
        ax.set_title(title, loc='left', pad=7, fontweight='semibold')
        clean_axes(ax)
        panel_label(ax, chr(ord('A') + panel))

    legend = [
        Line2D([0], [0], color=COLORS['standard'], marker='o', lw=1.2, label='Standard load'),
        Line2D([0], [0], color=COLORS['heavy'], marker='D', lw=1.2, label='Heavy load'),
        Line2D([0], [0], color=COLORS['neutral'], marker='o', markerfacecolor=COLORS['neutral'], lw=0, label='Holm p < 0.05'),
        Line2D([0], [0], color=COLORS['neutral'], marker='o', markerfacecolor='white', lw=0, label='Not significant'),
    ]
    fig.legend(
        handles=legend,
        loc='upper center',
        bbox_to_anchor=(0.5, 1.035),
        ncol=4,
        frameon=False,
        handletextpad=0.45,
        columnspacing=1.25,
    )
    return save_figure(fig, 'fig_tj_core_ablation_effects')


def plot_mechanisms(success_rows, detail_rows, stats_rows):
    setup_style()
    fig = plt.figure(figsize=(8.25, 6.45), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, width_ratios=[1.04, 1.0], height_ratios=[1.0, 1.0])
    ax_success = fig.add_subplot(grid[0, 0])
    ax_selectivity = fig.add_subplot(grid[0, 1])
    ax_ece = fig.add_subplot(grid[1, 0])
    ax_amplification = fig.add_subplot(grid[1, 1])

    detail_lookup = {(row['load'], row['variant']): row for row in detail_rows}
    variant_order = ['full', 'no_shield', 'no_nearmiss', 'no_feasibility', 'no_calibration']
    y = np.arange(len(variant_order))

    # (A) Load-sensitive success-rate profile on the representative topology.
    for index, variant in enumerate(variant_order):
        standard = 100.0 * float(detail_lookup[('standard', variant)]['success_rate'])
        heavy = 100.0 * float(detail_lookup[('heavy', variant)]['success_rate'])
        ax_success.hlines(index, min(standard, heavy), max(standard, heavy), color='#AAB7C4', lw=1.2)
        ax_success.scatter(standard, index, s=38, color=COLORS['standard'], marker='o', zorder=3)
        ax_success.scatter(heavy, index, s=38, color=COLORS['heavy'], marker='D', zorder=3)
        ax_success.text(standard, index - 0.19, f'{standard:.2f}', ha='center', va='bottom', fontsize=6.3, color=COLORS['standard'])
        ax_success.text(heavy, index + 0.19, f'{heavy:.2f}', ha='center', va='top', fontsize=6.3, color=COLORS['heavy'])
    ax_success.set_yticks(y)
    ax_success.set_yticklabels([VARIANT_LABELS[item] for item in variant_order])
    ax_success.invert_yaxis()
    ax_success.set_xlim(75, 101.3)
    ax_success.set_xlabel('Success rate (%)')
    ax_success.set_title('Labyrinth success profile', loc='left', pad=7, fontweight='semibold')
    clean_axes(ax_success)
    panel_label(ax_success, 'A')

    # (B) Intervention selectivity. Log scales expose both the low-FPR cluster and failure case.
    shield_variants = ['full', 'no_nearmiss', 'no_feasibility', 'no_calibration']
    all_ece = [float(detail_lookup[(load, variant)]['risk_ece']) for load in ('standard', 'heavy') for variant in shield_variants]
    norm = LogNorm(vmin=max(0.004, min(all_ece)), vmax=max(all_ece))
    cmap = LinearSegmentedColormap.from_list('ece', ['#2C7BB6', '#FFFFBF', '#D7191C'])
    label_offsets = {
        'full': (6, -13),
        'no_nearmiss': (6, 8),
        'no_feasibility': (6, 8),
        'no_calibration': (6, 8),
    }
    for load, marker in (('standard', 'o'), ('heavy', '^')):
        for variant in shield_variants:
            row = detail_lookup[(load, variant)]
            override = 100.0 * float(row['override_rate'])
            fpr = 100.0 * float(row['risk_fpr'])
            ece = float(row['risk_ece'])
            recall = 100.0 * float(row['risk_recall'])
            ax_selectivity.scatter(
                override,
                max(fpr, 0.01),
                s=34 + 0.55 * recall,
                marker=marker,
                c=[ece],
                cmap=cmap,
                norm=norm,
                edgecolor='white',
                linewidth=0.7,
                zorder=3,
            )
            if load == 'heavy':
                ax_selectivity.annotate(
                    VARIANT_SHORT[variant],
                    (override, max(fpr, 0.01)),
                    xytext=label_offsets[variant],
                    textcoords='offset points',
                    fontsize=6.2,
                )
    ax_selectivity.set_xscale('log')
    ax_selectivity.set_yscale('log')
    ax_selectivity.set_xlim(0.55, 17.0)
    ax_selectivity.set_ylim(0.025, 32.0)
    ax_selectivity.set_xlabel('Override rate (%)')
    ax_selectivity.set_ylabel('Selected-risk FPR (%)')
    ax_selectivity.set_title('Intervention selectivity', loc='left', pad=7, fontweight='semibold')
    clean_axes(ax_selectivity, grid_axis=None)
    ax_selectivity.grid(color=COLORS['grid'], linewidth=0.55, which='both')
    ax_selectivity.set_axisbelow(True)
    load_legend = [
        Line2D([0], [0], marker='o', color='none', markerfacecolor=COLORS['neutral'], label='Standard', markersize=5),
        Line2D([0], [0], marker='^', color='none', markerfacecolor=COLORS['neutral'], label='Heavy', markersize=5),
    ]
    ax_selectivity.legend(handles=load_legend, frameon=False, loc='upper left')
    cbar = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        ax=ax_selectivity,
        fraction=0.046,
        pad=0.025,
    )
    cbar.set_label('ECE', fontsize=7.2)
    cbar.ax.tick_params(labelsize=6.5)
    cbar.outline.set_visible(False)
    panel_label(ax_selectivity, 'B')

    # (C) Calibration error makes the near-miss and feasibility effects directly visible.
    calibration_variants = ['full', 'no_nearmiss', 'no_feasibility', 'no_calibration']
    y_cal = np.arange(len(calibration_variants))
    for index, variant in enumerate(calibration_variants):
        standard = float(detail_lookup[('standard', variant)]['risk_ece'])
        heavy = float(detail_lookup[('heavy', variant)]['risk_ece'])
        ax_ece.hlines(index, min(standard, heavy), max(standard, heavy), color='#AAB7C4', lw=1.2)
        ax_ece.scatter(standard, index, s=38, color=COLORS['standard'], marker='o', zorder=3)
        ax_ece.scatter(heavy, index, s=38, color=COLORS['heavy'], marker='D', zorder=3)
    ax_ece.set_xscale('log')
    ax_ece.set_xlim(0.0045, 0.42)
    ax_ece.set_yticks(y_cal)
    ax_ece.set_yticklabels([VARIANT_LABELS[item] for item in calibration_variants])
    ax_ece.invert_yaxis()
    ax_ece.set_xlabel('Expected calibration error (lower is better)')
    ax_ece.set_title('Selected-action calibration quality', loc='left', pad=7, fontweight='semibold')
    clean_axes(ax_ece)
    panel_label(ax_ece, 'C')

    # (D) Difference-in-effect isolates whether heavy load amplifies each component.
    stat_lookup = {
        (row['removed_component'], row['load'], row['topology']): 100.0 * float(row['full_minus_ablation_mean'])
        for row in stats_rows
    }
    matrix = np.zeros((len(TOPOLOGIES), len(COMPONENTS)))
    for i, topology in enumerate(TOPOLOGIES):
        for j, (component, _title, _xlabel) in enumerate(COMPONENTS):
            matrix[i, j] = (
                stat_lookup[(component, 'heavy', topology)]
                - stat_lookup[(component, 'standard', topology)]
            )
    limit = max(1.0, float(np.max(np.abs(matrix))))
    diverging = LinearSegmentedColormap.from_list('load_effect', ['#B2182B', '#F7F7F7', '#2166AC'])
    image = ax_amplification.imshow(
        matrix,
        cmap=diverging,
        norm=TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit),
        aspect='auto',
    )
    ax_amplification.set_xticks(np.arange(len(COMPONENTS)))
    ax_amplification.set_xticklabels(['Shield', 'Near-miss', 'Feasibility', 'Threshold'], rotation=25, ha='right')
    ax_amplification.set_yticks(np.arange(len(TOPOLOGIES)))
    ax_amplification.set_yticklabels([TOPO_SHORT[item] for item in TOPOLOGIES])
    ax_amplification.tick_params(length=0)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            color = 'white' if abs(value) > 0.58 * limit else COLORS['dark']
            ax_amplification.text(j, i, f'{value:+.2f}', ha='center', va='center', fontsize=6.4, color=color)
    for spine in ax_amplification.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(image, ax=ax_amplification, fraction=0.046, pad=0.025)
    cbar.set_label('Heavy - standard effect (pp)', fontsize=7.2)
    cbar.ax.tick_params(labelsize=6.5)
    cbar.outline.set_visible(False)
    ax_amplification.set_title('Load amplification of component value', loc='left', pad=7, fontweight='semibold')
    panel_label(ax_amplification, 'D')

    return save_figure(fig, 'fig_tj_core_ablation_mechanisms')


def main():
    success_rows = read_csv(SUMMARY / 'core_ablation_success.csv')
    stats_rows = read_csv(SUMMARY / 'core_ablation_paired_stats.csv')
    detail_rows = read_csv(SUMMARY / 'core_ablation_labyrinth_detail.csv')
    outputs = []
    outputs.extend(plot_effect_forest(stats_rows))
    outputs.extend(plot_mechanisms(success_rows, detail_rows, stats_rows))

    manifest = {
        'generated': '2026-06-12',
        'protocol': 'formal core ablation: 6 topologies x 2 loads x 5 variants; 1000 tasks x 5 seeds',
        'sources': [
            str((SUMMARY / 'core_ablation_success.csv').relative_to(ROOT)),
            str((SUMMARY / 'core_ablation_paired_stats.csv').relative_to(ROOT)),
            str((SUMMARY / 'core_ablation_labyrinth_detail.csv').relative_to(ROOT)),
        ],
        'figures': [str(path.relative_to(ROOT)) for path in outputs],
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2) + '\n')
    for output in outputs:
        print(f'Wrote {output.relative_to(ROOT)}')
    print(f'Wrote {MANIFEST_OUT.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
