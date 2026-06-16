import csv
import json
import math
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/macro_matplotlib')

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.patches import Rectangle

import build_paper_ready_artifacts as paper
import build_p0_top_journal_evidence as p0


ROOT = Path(__file__).resolve().parents[3]
MACRO = ROOT / 'macro'
EV = MACRO / 'analysis' / 'effect_validation'
MAINT = MACRO / 'analysis' / 'maintenance'
FIG_OUT = MACRO / 'docs' / 'paper_package' / 'figures'


TOPO_SHORT = {
    'Abilene': 'Abilene',
    'GEANT': 'GEANT',
    'DialtelecomCz': 'Dial',
    'Waxman-CloudEdge': 'Waxman',
    'Labyrinth-CloudEdge': 'Labyrinth',
    'BA-CloudEdge': 'BA',
}

METHOD_SHORT = {
    'KSP': 'KSP',
    'WP': 'WP',
    'LAG': 'LAG',
    'GEMORL': 'GEMORL',
    'CaR-DRL': 'CaR-DRL',
    'ShieldRoute': 'ShieldRoute',
}

COLORS = {
    'blue': '#2166AC',
    'blue_light': '#67A9CF',
    'teal': '#1B9E77',
    'orange': '#D95F02',
    'red': '#B2182B',
    'gray': '#5A6470',
    'light_gray': '#E8EDF3',
    'dark': '#1F2933',
    'purple': '#7B3294',
}


def setup_style():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 8.5,
        'axes.labelsize': 8.5,
        'axes.titlesize': 9.2,
        'xtick.labelsize': 7.5,
        'ytick.labelsize': 7.5,
        'legend.fontsize': 7.4,
        'figure.dpi': 300,
        'savefig.dpi': 450,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.035,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'axes.linewidth': 0.6,
        'xtick.major.width': 0.55,
        'ytick.major.width': 0.55,
    })


def read_csv(path):
    with Path(path).open(newline='') as handle:
        return list(csv.DictReader(handle))


def fnum(row, key, default=0.0):
    if row is None:
        return default
    value = row.get(key, '')
    if value in ('', None, 'nan'):
        return default
    return float(value)


def parse_percent(text):
    return float(str(text).replace('**', '').replace('%', ''))


def parse_pp(text):
    return float(str(text).replace('+', '').replace(' pp', ''))


def clean_axes(ax, grid_axis='y'):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color='#DDE5EE', linewidth=0.65)
        ax.set_axisbelow(True)


def panel_label(ax, label):
    ax.text(
        -0.12,
        1.08,
        label,
        transform=ax.transAxes,
        ha='left',
        va='top',
        fontsize=10.5,
        fontweight='bold',
        color=COLORS['dark'],
    )


def save_fig(fig, stem):
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    out = []
    for suffix in ('png', 'pdf'):
        path = FIG_OUT / f'{stem}.{suffix}'
        fig.savefig(path)
        out.append(path)
    plt.close(fig)
    return out


def standard_matrix():
    headers, rows, _notes = paper.build_standard_performance_table()
    methods = headers[1:]
    topologies = [row[0] for row in rows]
    values = np.array([[parse_percent(cell) for cell in row[1:]] for row in rows], dtype=float)
    return topologies, methods, values


def shield_repair_rows():
    _headers, rows, _notes = paper.build_shield_repair_table()
    out = []
    for row in rows:
        ci = row[4].strip('[]').split(',')
        out.append({
            'topology': row[0],
            'pure': float(row[1]),
            'shield': float(row[2]),
            'delta': parse_pp(row[3]),
            'ci_low': parse_pp(ci[0]),
            'ci_high': parse_pp(ci[1]),
            'override': float(row[5]),
            'effect': row[8],
        })
    return out


def plot_performance_dashboard():
    setup_style()
    fig = plt.figure(figsize=(8.25, 6.05))
    grid = fig.add_gridspec(
        2,
        2,
        width_ratios=[1.32, 1.0],
        height_ratios=[1.03, 1.0],
        hspace=0.50,
        wspace=0.52,
    )
    ax_heat = fig.add_subplot(grid[0, 0])
    ax_delta = fig.add_subplot(grid[0, 1])
    ax_stress = fig.add_subplot(grid[1, 0])
    ax_runtime = fig.add_subplot(grid[1, 1])

    # (A) Standard-load matrix as failure-rate heatmap.
    topologies, methods, success = standard_matrix()
    failures = np.maximum(100.0 - success, 0.01)
    cmap = LinearSegmentedColormap.from_list(
        'failure_intensity',
        ['#F7FBFF', '#DEEBF7', '#9ECAE1', '#3182BD', '#7F0000'],
    )
    image = ax_heat.imshow(
        failures,
        cmap=cmap,
        norm=LogNorm(vmin=0.01, vmax=max(8.0, float(np.max(failures)))),
        aspect='auto',
    )
    ax_heat.set_xticks(np.arange(len(methods)))
    ax_heat.set_xticklabels([METHOD_SHORT.get(m, m) for m in methods], rotation=35, ha='right')
    ax_heat.set_yticks(np.arange(len(topologies)))
    ax_heat.set_yticklabels([TOPO_SHORT.get(t, t) for t in topologies])
    ax_heat.tick_params(length=0)
    for i in range(success.shape[0]):
        for j in range(success.shape[1]):
            value = success[i, j]
            color = 'white' if failures[i, j] > 2.5 else COLORS['dark']
            ax_heat.text(j, i, f'{value:.1f}', ha='center', va='center', fontsize=6.1, color=color)
    for spine in ax_heat.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(image, ax=ax_heat, fraction=0.045, pad=0.015)
    cbar.ax.set_title('Fail %', fontsize=6.8, pad=4)
    cbar.outline.set_visible(False)
    ax_heat.set_title('Strict no-admission standard load (%)', loc='left', pad=7)
    panel_label(ax_heat, 'A')

    # (B) Paired shield repair with CI.
    repair = shield_repair_rows()[::-1]
    y = np.arange(len(repair))
    deltas = np.array([r['delta'] for r in repair])
    lows = np.array([r['ci_low'] for r in repair])
    highs = np.array([r['ci_high'] for r in repair])
    colors = [
        COLORS['blue'] if r['effect'].startswith('positive') else COLORS['gray']
        for r in repair
    ]
    ax_delta.axvspan(-0.35, 0.35, color='#F5F7FA', zorder=0)
    ax_delta.axvline(0, color=COLORS['dark'], lw=0.75)
    ax_delta.hlines(y, lows, highs, color=COLORS['dark'], lw=1.1, zorder=2)
    ax_delta.scatter(deltas, y, s=42, c=colors, edgecolor='white', linewidth=0.75, zorder=3)
    for yi, r in enumerate(repair):
        if r['delta'] >= 0:
            x_text = r['ci_high'] + 0.16
            ha = 'left'
        else:
            x_text = max(r['ci_low'] + 0.08, -1.25)
            ha = 'left'
        ax_delta.text(x_text, yi, f"{r['delta']:+.2f}", ha=ha, va='center', fontsize=6.8)
    ax_delta.set_yticks(y)
    ax_delta.set_yticklabels([TOPO_SHORT.get(r['topology'], r['topology']) for r in repair])
    ax_delta.set_xlabel('ShieldRoute - w/o shield (pp)')
    ax_delta.set_title('Risk-shield ablation with paired CI', loc='left', pad=7)
    ax_delta.set_xlim(min(lows) - 0.55, max(highs) + 1.35)
    clean_axes(ax_delta)
    panel_label(ax_delta, 'B')

    # (C) Stress/admission regimes.
    _headers, stress_rows, _notes = paper.build_stress_table()
    stress_specs = [
        ('No adm.\nbest', 0, COLORS['gray']),
        ('Adm.\nbest', 2, COLORS['blue_light']),
        ('Hier. adm.\n+ shield', 5, COLORS['blue']),
        ('Best\nheuristic', 6, COLORS['gray']),
        ('w/o\nshield', 7, COLORS['red']),
        ('ShieldRoute', 8, COLORS['teal']),
    ]
    labels = [item[0] for item in stress_specs]
    vals = [float(stress_rows[item[1]][2]) for item in stress_specs]
    bar_colors = [item[2] for item in stress_specs]
    xs = np.arange(len(vals))
    ax_stress.bar(xs, vals, color=bar_colors, width=0.62, edgecolor='white', linewidth=0.6)
    ax_stress.axvline(2.5, color='#B8C2CC', lw=0.9)
    ax_stress.text(1.0, 106.5, 'Admission-dominated', ha='center', va='bottom', fontsize=7.2, color=COLORS['gray'])
    ax_stress.text(4.0, 106.5, 'Action-risk dominated', ha='center', va='bottom', fontsize=7.2, color=COLORS['gray'])
    for x, value in zip(xs, vals):
        ax_stress.text(x, value + 1.4, f'{value:.1f}', ha='center', va='bottom', fontsize=6.7)
    ax_stress.set_xticks(xs)
    ax_stress.set_xticklabels(labels)
    ax_stress.set_ylim(0, 112)
    ax_stress.set_ylabel('Success rate (%)')
    ax_stress.set_title('Stress regimes', loc='left', pad=7)
    clean_axes(ax_stress)
    panel_label(ax_stress, 'C')

    # (D) Runtime with selected risk-score path.
    runtime = paper.aggregate_runtime()
    step_rows = read_csv(EV / 'paper_final_shield_step_cost_300rep.csv')
    step = {paper.TOPO_LABEL.get(r['topology'], r['topology']): fnum(r, 'selected_score_ms_mean') for r in step_rows}
    runtime_topos = ['GEANT', 'DialtelecomCz', 'Labyrinth-CloudEdge', 'BA-CloudEdge']
    x = np.arange(len(runtime_topos))
    qnn_shield = [
        runtime[(topo, 'dagger130k_balanced_pure_risk_shield')]['ms_task']
        for topo in ['GEA', 'DialtelecomCz', 'Labyrinth_CloudEdge_500', 'BA_CloudEdge_1000']
    ]
    ksp = [
        runtime[(topo, 'ksp')]['ms_task']
        for topo in ['GEA', 'DialtelecomCz', 'Labyrinth_CloudEdge_500', 'BA_CloudEdge_1000']
    ]
    risk_ms = [step[t] for t in runtime_topos]
    ax_runtime.plot(x, ksp, color=COLORS['gray'], marker='o', lw=1.5, label='KSP')
    ax_runtime.plot(x, qnn_shield, color=COLORS['blue'], marker='o', lw=1.5, label='ShieldRoute')
    ax_runtime.plot(x, risk_ms, color=COLORS['teal'], marker='D', lw=1.3, label='Selected risk score')
    ax_runtime.set_yscale('log')
    ax_runtime.set_xticks(x)
    ax_runtime.set_xticklabels([TOPO_SHORT.get(t, t) for t in runtime_topos], rotation=18, ha='right')
    ax_runtime.set_ylabel('Cost (ms, log scale)')
    ax_runtime.legend(frameon=False, loc='upper left')
    ax_runtime.set_title('Deployment cost', loc='left', pad=7)
    clean_axes(ax_runtime)
    panel_label(ax_runtime, 'D')

    return save_fig(fig, 'fig_tj_performance_dashboard')


def dynamic_delta_matrix():
    _headers, rows, _note = p0.build_dynamic_table()
    levels = []
    topologies = []
    values = {}
    for row in rows:
        level, topo = row[0], row[1]
        levels.append(level)
        topologies.append(topo)
        values[(level, topo)] = float(str(row[5]).replace('+', ''))
    levels = list(dict.fromkeys(levels))
    topologies = list(dict.fromkeys(topologies))
    matrix = np.array([[values[(level, topo)] for topo in topologies] for level in levels], dtype=float)
    return levels, topologies, matrix


def plot_calibration_robustness_dashboard():
    setup_style()
    fig = plt.figure(figsize=(8.25, 6.05))
    grid = fig.add_gridspec(
        2,
        2,
        width_ratios=[1.15, 1.0],
        height_ratios=[1.0, 1.0],
        hspace=0.58,
        wspace=0.50,
    )
    ax_loto = fig.add_subplot(grid[0, 0])
    ax_dynamic = fig.add_subplot(grid[0, 1])
    ax_ablation = fig.add_subplot(grid[1, 0])
    ax_risk = fig.add_subplot(grid[1, 1])

    # (A) LOTO transfer paired dots.
    _headers, rows, _note = p0.build_loto_table()
    labels = [TOPO_SHORT.get(row[0], row[0]) for row in rows]
    base = np.array([float(row[5]) for row in rows])
    shield = np.array([float(row[6]) for row in rows])
    deltas = np.array([parse_pp(row[7]) for row in rows])
    override = np.array([float(row[8]) for row in rows])
    y = np.arange(len(labels))
    for i in range(len(labels)):
        ax_loto.plot([base[i], shield[i]], [i, i], color='#A7B3C2', lw=1.5, zorder=1)
    ax_loto.scatter(base, y, s=34, color=COLORS['gray'], edgecolor='white', linewidth=0.6, label='w/o shield')
    ax_loto.scatter(
        shield,
        y,
        s=42 + override * 18,
        color=COLORS['blue'],
        edgecolor='white',
        linewidth=0.7,
        label='ShieldRoute (LOTO)',
        zorder=3,
    )
    for i, delta in enumerate(deltas):
        ax_loto.text(max(base[i], shield[i]) + 0.18, i, f'{delta:+.2f} pp', va='center', fontsize=6.8)
    ax_loto.set_yticks(y)
    ax_loto.set_yticklabels(labels)
    ax_loto.set_xlabel('Success rate (%)')
    ax_loto.set_xlim(86.5, 101.2)
    ax_loto.invert_yaxis()
    ax_loto.legend(frameon=False, loc='lower right')
    ax_loto.set_title('LOTO threshold transfer', loc='left', pad=7)
    clean_axes(ax_loto)
    panel_label(ax_loto, 'A')

    # (B) Dynamic robustness delta matrix.
    levels, topologies, matrix = dynamic_delta_matrix()
    vmax = max(abs(float(matrix.min())), abs(float(matrix.max())))
    image = ax_dynamic.imshow(matrix, cmap='RdBu', vmin=-vmax, vmax=vmax, aspect='auto')
    ax_dynamic.set_xticks(np.arange(len(topologies)))
    ax_dynamic.set_xticklabels([TOPO_SHORT.get(t, t) for t in topologies], rotation=35, ha='right')
    ax_dynamic.set_yticks(np.arange(len(levels)))
    ax_dynamic.set_yticklabels(levels)
    ax_dynamic.set_xlabel('Topology')
    ax_dynamic.set_ylabel('Failure prob. (%)')
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            color = 'white' if abs(val) > 5 else COLORS['dark']
            ax_dynamic.text(j, i, f'{val:+.1f}', ha='center', va='center', fontsize=7.0, color=color)
    for spine in ax_dynamic.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(image, ax=ax_dynamic, fraction=0.045, pad=0.02)
    cbar.set_label('ShieldRoute - w/o shield (pp)', labelpad=3)
    cbar.outline.set_visible(False)
    ax_dynamic.set_title('Dynamic perturbation delta', loc='left', pad=7)
    panel_label(ax_dynamic, 'B')

    # (C) Feature/data ablation.
    _headers, ab_rows, _note = p0.build_feature_ablation_table()
    variants = [row[0] for row in ab_rows]
    sr = np.array([float(row[1]) for row in ab_rows])
    delta = np.array([parse_pp(row[2]) for row in ab_rows])
    colors = [COLORS['red'], '#91A3B7', '#7891AB', COLORS['teal'], COLORS['blue']]
    y = np.arange(len(variants))[::-1]
    ax_ablation.barh(y, sr, color=colors, height=0.64, edgecolor='white', linewidth=0.7)
    ax_ablation.axvline(sr[0], color=COLORS['red'], lw=0.9, ls='--')
    for yi, value, dval in zip(y, sr, delta):
        label = f'{value:.1f}' if dval == 0 else f'{value:.1f} ({dval:+.1f})'
        ax_ablation.text(value + 0.25, yi, label, ha='left', va='center', fontsize=6.9)
    ax_ablation.set_yticks(y)
    ax_ablation.set_yticklabels(variants)
    ax_ablation.set_xlim(80, 101.6)
    ax_ablation.set_xlabel('Success rate (%)')
    ax_ablation.set_title('Risk-feature/data ablation', loc='left', pad=7)
    clean_axes(ax_ablation, grid_axis='x')
    panel_label(ax_ablation, 'C')

    # (D) Selected-risk evidence bubble chart.
    dist_rows = read_csv(MAINT / 'risk_shield_selected_action_risk_distribution.csv')
    display = []
    for row in dist_rows:
        label = p0.MECHANISM_LABEL.get(row['topology'], row['topology'])
        label = (
            label
            .replace('Abilene', 'Abi')
            .replace('DialtelecomCz', 'Dial')
            .replace('Labyrinth near-miss diagnostic', 'Lab-NM')
            .replace('BA hard-pressure diagnostic', 'BA hard')
            .replace('Waxman hard-pressure diagnostic', 'Waxman hard')
        )
        display.append({
            'label': label,
            'precision': 100.0 * fnum(row, 'precision_at_095'),
            'recall': 100.0 * fnum(row, 'recall_at_095'),
            'fpr': 100.0 * fnum(row, 'fpr_at_095'),
            'samples': fnum(row, 'samples'),
            'risk': 100.0 * fnum(row, 'true_risk_rate'),
        })
    fprs = [d['fpr'] for d in display]
    norm = Normalize(vmin=0, vmax=max(1.25, max(fprs)))
    scatter = ax_risk.scatter(
        [d['recall'] for d in display],
        [d['precision'] for d in display],
        s=[32 + math.sqrt(d['samples']) * 1.25 for d in display],
        c=fprs,
        cmap='viridis_r',
        norm=norm,
        edgecolor='white',
        linewidth=0.8,
    )
    offsets = {
        'Abi': (-60, -26),
        'GEANT': (10, 14),
        'Dial': (-42, -24),
        'BA hard': (8, 14),
        'Waxman hard': (8, -12),
        'Lab-NM': (10, 16),
    }
    for d in display:
        dx, dy = offsets.get(d['label'], (6, 6))
        ax_risk.annotate(
            d['label'],
            xy=(d['recall'], d['precision']),
            xytext=(dx, dy),
            textcoords='offset points',
            fontsize=6.1,
            clip_on=False,
            arrowprops={'arrowstyle': '-', 'lw': 0.45, 'color': '#94A3B8'} if abs(dx) > 15 or abs(dy) > 12 else None,
        )
    ax_risk.set_xlim(-3, 105)
    ax_risk.set_ylim(-3, 105)
    ax_risk.set_xlabel('Selected-risk recall (%)')
    ax_risk.set_ylabel('Selected-risk precision (%)')
    cbar = fig.colorbar(scatter, ax=ax_risk, fraction=0.045, pad=0.02)
    cbar.set_label('FPR (%)', labelpad=3)
    cbar.outline.set_visible(False)
    ax_risk.set_title('Selected-risk evidence', loc='left', pad=7)
    clean_axes(ax_risk)
    panel_label(ax_risk, 'D')

    return save_fig(fig, 'fig_tj_calibration_robustness')


def score_histogram_counts():
    rows = read_csv(EV / 'risk_shield_policy_nearmiss_mixed_raw_calibration_500x2_raw_scores.csv')
    bins = np.array([0.0, 0.001, 0.01, 0.05, 0.1, 0.2, 0.5, 0.8, 0.95, 1.000001])
    labels = ['<.001', '.001-.01', '.01-.05', '.05-.10', '.10-.20', '.20-.50', '.50-.80', '.80-.95', '>=.95']
    safe = np.zeros(len(labels))
    risky = np.zeros(len(labels))
    for row in rows:
        score = min(max(fnum(row, 'score'), 0.0), 1.0)
        idx = np.searchsorted(bins, score, side='right') - 1
        idx = min(max(idx, 0), len(labels) - 1)
        if fnum(row, 'label') >= 0.5:
            risky[idx] += 1
        else:
            safe[idx] += 1
    return labels, safe, risky


def load_nearmiss_cases(limit=3):
    rows = read_csv(MAINT / 'risk_shield_nearmiss_cases.csv')
    cases = []
    for row in rows:
        try:
            safe_count = int(float(row['legal_safe_count']))
        except ValueError:
            safe_count = 0
        if safe_count <= 0:
            continue
        candidates = json.loads(row['candidates'])
        legal_candidates = [item for item in candidates if item.get('legal')]
        legal_candidates.sort(key=lambda item: float(item.get('score', 0.0)), reverse=True)
        cases.append({
            'case_id': int(float(row['case_id'])),
            'topology': row['topology'],
            'selected_idx': int(float(row['selected_idx'])),
            'safe_alt_node': int(float(row['safe_alt_node'])),
            'selected_score': fnum(row, 'selected_score'),
            'safe_alt_score': fnum(row, 'safe_alt_score'),
            'legal_risky_count': int(float(row['legal_risky_count'])),
            'candidate_count': int(float(row['candidate_count'])),
            'max_link_util': fnum(row, 'max_link_util'),
            'max_node_util': fnum(row, 'max_node_util'),
            'candidates': legal_candidates,
        })
    return cases[:limit]


def plot_mechanism_dashboard():
    setup_style()
    fig = plt.figure(figsize=(8.25, 6.05))
    grid = fig.add_gridspec(
        2,
        2,
        width_ratios=[1.15, 1.0],
        height_ratios=[0.96, 1.04],
        hspace=0.52,
        wspace=0.45,
    )
    ax_hist = fig.add_subplot(grid[0, 0])
    ax_cf = fig.add_subplot(grid[0, 1])
    ax_case = fig.add_subplot(grid[1, 0])
    ax_context = fig.add_subplot(grid[1, 1])

    # (A) Selected-action score distribution.
    labels, safe, risky = score_histogram_counts()
    x = np.arange(len(labels))
    ax_hist.bar(x, safe, color=COLORS['blue_light'], label='True safe selected action')
    ax_hist.bar(x, risky, bottom=safe, color=COLORS['red'], label='True risky selected action')
    ax_hist.set_yscale('log')
    ax_hist.axvline(7.5, color=COLORS['dark'], lw=0.85, ls='--')
    ax_hist.text(7.58, max(safe + risky) * 0.45, r'$\delta=0.95$', fontsize=7.2)
    ax_hist.set_xticks(x)
    ax_hist.set_xticklabels(labels, rotation=35, ha='right')
    ax_hist.set_ylabel('Selected-action count (log)')
    ax_hist.set_xlabel('Predicted risk score')
    ax_hist.legend(frameon=False, loc='upper left')
    ax_hist.set_title('Selected-action risk scores', loc='left', pad=7)
    clean_axes(ax_hist)
    panel_label(ax_hist, 'A')

    # (B) Counterfactual improvement and override quality.
    cf_rows = read_csv(MAINT / 'risk_shield_override_counterfactual.csv')
    names = [row['setting'].replace(' hard pressure', '') for row in cf_rows]
    base = np.array([100.0 * fnum(row, 'base_success_rate') for row in cf_rows])
    shield = np.array([100.0 * fnum(row, 'shield_success_rate') for row in cf_rows])
    override = np.array([100.0 * fnum(row, 'shield_override_ratio') for row in cf_rows])
    tp = np.array([100.0 * fnum(row, 'true_positive_override_ratio') for row in cf_rows])
    y = np.arange(len(names))
    for i in range(len(names)):
        ax_cf.plot([base[i], shield[i]], [i, i], color='#9AA8B6', lw=2.2)
        ax_cf.scatter(base[i], i, s=48, color=COLORS['gray'], edgecolor='white', linewidth=0.7, label='Pure' if i == 0 else None)
        ax_cf.scatter(shield[i], i, s=56, color=COLORS['blue'], edgecolor='white', linewidth=0.7, label='Shield' if i == 0 else None)
        y_text = i + 0.16 if names[i] == 'BA' else i + 0.05
        ax_cf.text(
            shield[i] + 0.92,
            y_text,
            f'+{shield[i] - base[i]:.2f} pp\novr {override[i]:.1f}%, TP {tp[i]:.1f}%',
            va='center',
            fontsize=6.6,
            linespacing=1.15,
        )
    ax_cf.set_yticks(y)
    ax_cf.set_yticklabels(names)
    ax_cf.set_xlim(47, 73)
    ax_cf.set_ylim(-0.35, len(names) - 0.65 + 0.55)
    ax_cf.set_xlabel('Success rate (%)')
    ax_cf.legend(frameon=False, loc='center right')
    ax_cf.set_title('Override counterfactual', loc='left', pad=7)
    clean_axes(ax_cf)
    panel_label(ax_cf, 'B')

    # (C) Near-miss candidate risk landscape.
    cases = load_nearmiss_cases(limit=3)
    max_candidates = max(len(case['candidates']) for case in cases)
    matrix = np.full((len(cases), max_candidates), np.nan)
    selected_pos = []
    safe_pos = []
    for i, case in enumerate(cases):
        sel = None
        safe_col = None
        for j, item in enumerate(case['candidates']):
            matrix[i, j] = float(item.get('score', 0.0))
            if int(item.get('idx', -1)) == case['selected_idx']:
                sel = j
            if int(item.get('node', -2)) == case['safe_alt_node']:
                safe_col = j
        selected_pos.append(sel)
        safe_pos.append(safe_col)
    cmap = LinearSegmentedColormap.from_list('risk_surface', ['#1B9E77', '#F6E27F', '#B2182B'])
    cmap.set_bad('#F2F5F8')
    image = ax_case.imshow(matrix, cmap=cmap, vmin=0, vmax=1, aspect='auto')
    case_labels = [f'C{idx + 1}' for idx in range(len(cases))]
    ax_case.set_yticks(np.arange(len(cases)))
    ax_case.set_yticklabels(case_labels)
    ax_case.set_xticks(np.arange(max_candidates))
    ax_case.set_xticklabels([str(i + 1) for i in range(max_candidates)])
    ax_case.set_xlabel('Candidate rank (risk high to low)')
    ax_case.set_ylabel('Near-miss case')
    ax_case.tick_params(length=0)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if np.isnan(matrix[i, j]):
                continue
            color = 'white' if matrix[i, j] > 0.70 else COLORS['dark']
            ax_case.text(j, i, f'{matrix[i,j]:.2f}', ha='center', va='center', fontsize=6.0, color=color)
    for i, j in enumerate(selected_pos):
        if j is not None:
            ax_case.add_patch(Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, lw=1.8, ec='black'))
            ax_case.text(j, i - 0.34, r'$\pi$', ha='center', va='center', fontsize=8.0)
    for i, j in enumerate(safe_pos):
        if j is not None:
            ax_case.add_patch(Rectangle((j - 0.42, i - 0.42), 0.84, 0.84, fill=False, lw=1.6, ec=COLORS['teal']))
            ax_case.text(j, i + 0.34, r'$\checkmark$', ha='center', va='center', fontsize=8.0, color=COLORS['teal'])
    cbar = fig.colorbar(image, ax=ax_case, fraction=0.045, pad=0.02)
    cbar.set_label('Risk score', labelpad=3)
    cbar.outline.set_visible(False)
    for spine in ax_case.spines.values():
        spine.set_visible(False)
    ax_case.set_title('Near-miss risk landscape', loc='left', pad=7)
    panel_label(ax_case, 'C')

    # (D) Local context and risk gap.
    context_labels = ['Risky\nshare', 'Risk\ngap', 'Link\nutil.', 'Node\nutil.']
    context = []
    for case in cases:
        risk_gap = max(0.0, case['selected_score'] - case['safe_alt_score'])
        context.append([
            case['legal_risky_count'] / max(1, case['candidate_count']),
            min(1.0, risk_gap),
            min(1.0, case['max_link_util']),
            min(1.0, case['max_node_util']),
        ])
    context = np.asarray(context)
    ctx = ax_context.imshow(context, cmap='Blues', vmin=0, vmax=1, aspect='auto')
    ax_context.set_xticks(np.arange(len(context_labels)))
    ax_context.set_xticklabels(context_labels)
    ax_context.set_yticks(np.arange(len(cases)))
    ax_context.set_yticklabels(case_labels)
    ax_context.tick_params(length=0)
    for i in range(context.shape[0]):
        for j in range(context.shape[1]):
            val = context[i, j]
            color = 'white' if val > 0.58 else COLORS['dark']
            ax_context.text(j, i, f'{val:.2f}', ha='center', va='center', fontsize=7.0, color=color)
    cbar = fig.colorbar(ctx, ax=ax_context, fraction=0.045, pad=0.02)
    cbar.set_label('Normalized value', labelpad=3)
    cbar.outline.set_visible(False)
    for spine in ax_context.spines.values():
        spine.set_visible(False)
    ax_context.set_title('Local pressure context', loc='left', pad=7)
    panel_label(ax_context, 'D')

    return save_fig(fig, 'fig_tj_mechanism_dashboard')


def write_manifest(paths):
    path = MACRO / 'docs' / 'paper_package' / 'top_journal_figures_manifest.json'
    payload = {
        'generated': '2026-06-12',
        'style': 'multi-panel, colorblind-aware, journal-ready dashboards',
        'figures': [
            *[str(item.relative_to(ROOT)) for item in paths],
            'shieldroute/docs/paper_package/figures/fig_tj_core_ablation_effects.png',
            'shieldroute/docs/paper_package/figures/fig_tj_core_ablation_effects.pdf',
            'shieldroute/docs/paper_package/figures/fig_tj_core_ablation_mechanisms.png',
            'shieldroute/docs/paper_package/figures/fig_tj_core_ablation_mechanisms.pdf',
            'shieldroute/docs/paper_package/figures/fig_tj_no_admission_sr.png',
            'shieldroute/docs/paper_package/figures/fig_tj_no_admission_sr.pdf',
        ],
        'source_files': [
            'shieldroute/docs/paper_package/tables/paper_ready_results.md',
            'shieldroute/docs/paper_package/tables/p0_top_journal_evidence.md',
            'shieldroute/analysis/maintenance/risk_shield_selected_action_risk_distribution.csv',
            'shieldroute/analysis/maintenance/risk_shield_override_counterfactual.csv',
            'shieldroute/analysis/maintenance/risk_shield_nearmiss_cases.csv',
            'shieldroute/analysis/effect_validation/risk_shield_policy_nearmiss_mixed_raw_calibration_500x2_raw_scores.csv',
            'shieldroute/analysis/effect_validation/core_ablation/formal/summary/core_ablation_success.csv',
            'shieldroute/analysis/effect_validation/core_ablation/formal/summary/core_ablation_paired_stats.csv',
            'shieldroute/analysis/effect_validation/core_ablation/formal/summary/core_ablation_labyrinth_detail.csv',
            'shieldroute/analysis/effect_validation/no_admission_matrix/formal/summary/no_admission_results.csv',
            'shieldroute/analysis/effect_validation/no_admission_matrix/formal/summary/no_admission_paired_stats.csv',
            'shieldroute/analysis/effect_validation/no_admission_matrix/formal/summary/no_admission_protocol_audit.csv',
        ],
    }
    path.write_text(json.dumps(payload, indent=2) + '\n')
    return path


def main():
    paths = []
    paths.extend(plot_performance_dashboard())
    paths.extend(plot_calibration_robustness_dashboard())
    paths.extend(plot_mechanism_dashboard())
    manifest = write_manifest(paths)
    for path in paths:
        print(f'Wrote {path}')
    print(f'Wrote {manifest}')


if __name__ == '__main__':
    main()
