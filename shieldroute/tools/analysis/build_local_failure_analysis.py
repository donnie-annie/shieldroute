import csv
import json
import os
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
RESULT_ROOT = (
    ROOT / 'macro' / 'analysis' / 'effect_validation'
    / 'local_no_admission_normalized_matrix' / 'formal'
)
SUMMARY_DIR = RESULT_ROOT / 'summary'
PAPER_DIR = ROOT / 'macro' / 'docs' / 'paper_package'
FIGURE_DIR = PAPER_DIR / 'figures'
TABLE_DIR = PAPER_DIR / 'tables'

LOADS = ['rho_030', 'rho_050', 'rho_070', 'rho_090']
LOAD_LABELS = ['0.3', '0.5', '0.7', '0.9']
TOPOS = [
    'Abi', 'GEA', 'DialtelecomCz', 'Waxman_CloudEdge_300',
    'Labyrinth_CloudEdge_500', 'BA_CloudEdge_1000',
]
TOPO_LABELS = {
    'Abi': 'Abilene',
    'GEA': 'GEANT',
    'DialtelecomCz': 'DialtelecomCz',
    'Waxman_CloudEdge_300': 'Waxman',
    'Labyrinth_CloudEdge_500': 'Labyrinth',
    'BA_CloudEdge_1000': 'BA-1000',
}
FAILURES = ['no_legal_action', 'max_hops_exceeded', 'deadline_violation']
FAILURE_LABELS = {
    'no_legal_action': 'No legal action',
    'max_hops_exceeded': 'Hop-budget exceeded',
    'deadline_violation': 'Deadline violation',
}


def load_runs():
    runs = []
    for load in LOADS:
        raw_dir = RESULT_ROOT / load / 'raw'
        for topology in TOPOS:
            sources = [
                (raw_dir / f'{topology}_baselines.json', None),
                (raw_dir / f'{topology}_shieldroute.json', 'shieldroute'),
            ]
            for source, override in sources:
                payload = json.loads(source.read_text())
                for run in payload['runs']:
                    method = override or run.get('raw_method', run['method'])
                    metrics = run['metrics']
                    runs.append({
                        'load': load,
                        'topology': topology,
                        'method': method,
                        'seed': int(run['seed']),
                        'tasks': int(metrics['num_tasks']),
                        'successes': int(metrics['num_success']),
                        'failures': Counter(metrics.get('fail_reasons', {})),
                    })
    return runs


def aggregate(runs):
    grouped = defaultdict(list)
    for run in runs:
        grouped[(run['load'], run['topology'], run['method'])].append(run)

    rows = []
    for (load, topology, method), selected in sorted(grouped.items()):
        tasks = sum(item['tasks'] for item in selected)
        successes = sum(item['successes'] for item in selected)
        failures = Counter()
        for item in selected:
            failures.update(item['failures'])
        row = {
            'load': load,
            'target_compute_load_ratio': float(load.split('_')[1]) / 100.0,
            'topology': topology,
            'method': method,
            'runs': len(selected),
            'tasks': tasks,
            'success_rate': successes / tasks,
            'total_failure_rate': (tasks - successes) / tasks,
        }
        for failure in FAILURES:
            row[f'{failure}_count'] = int(failures[failure])
            row[f'{failure}_rate'] = failures[failure] / tasks
        rows.append(row)
    return rows


def write_csv(rows):
    path = SUMMARY_DIR / 'failure_mode_analysis.csv'
    fields = [
        'load', 'target_compute_load_ratio', 'topology', 'method', 'runs', 'tasks',
        'success_rate', 'total_failure_rate',
    ]
    for failure in FAILURES:
        fields.extend([f'{failure}_count', f'{failure}_rate'])
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def plot(rows):
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/macro_matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import Patch

    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 8.1,
        'axes.titlesize': 9.4,
        'axes.labelsize': 8.4,
        'xtick.labelsize': 7.5,
        'ytick.labelsize': 7.5,
        'legend.fontsize': 7.5,
        'figure.dpi': 300,
        'savefig.dpi': 600,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'axes.linewidth': 0.7,
    })

    lookup = {(row['load'], row['topology'], row['method']): row for row in rows}
    colors = {
        'no_legal_action': '#D95F59',
        'max_hops_exceeded': '#3D7EA6',
        'deadline_violation': '#E3A857',
    }
    fig = plt.figure(figsize=(8.25, 6.25), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, width_ratios=[1.18, 1.0], height_ratios=[1, 1])
    ax_comp = fig.add_subplot(grid[:, 0])
    heat_grid = grid[:, 1].subgridspec(3, 1, hspace=0.16)
    heat_axes = [fig.add_subplot(heat_grid[i, 0]) for i in range(3)]

    # Panel A: paired failure composition at the highest normalized load.
    y = []
    labels = []
    for index, topology in enumerate(TOPOS):
        y.extend([2 * index + 0.18, 2 * index + 0.82])
        labels.extend([f'{TOPO_LABELS[topology]}  SP', f'{TOPO_LABELS[topology]}  SR'])
    left = np.zeros(len(y))
    for failure in FAILURES:
        values = []
        for topology in TOPOS:
            for method in ('sp_node', 'shieldroute'):
                values.append(100.0 * lookup[('rho_090', topology, method)][f'{failure}_rate'])
        ax_comp.barh(
            y, values, left=left, height=0.50,
            color=colors[failure], edgecolor='white', linewidth=0.35,
            label=FAILURE_LABELS[failure],
        )
        left += np.array(values)
    ax_comp.set_yticks(y)
    ax_comp.set_yticklabels(labels)
    ax_comp.invert_yaxis()
    ax_comp.set_xlabel('Failure rate at $\\rho_c=0.9$ (%)')
    ax_comp.set_xlim(0, max(left) * 1.13)
    ax_comp.grid(axis='x', color='#D9DEE5', linewidth=0.55, alpha=0.8)
    ax_comp.set_axisbelow(True)
    for index, total in enumerate(left):
        ax_comp.text(total + 0.45, y[index], f'{total:.1f}', va='center', fontsize=6.8, color='#30343B')
    for index in range(1, len(TOPOS)):
        ax_comp.axhline(2 * index - 0.5, color='#C8CDD4', linewidth=0.55)
    ax_comp.legend(
        handles=[Patch(facecolor=colors[item], label=FAILURE_LABELS[item]) for item in FAILURES],
        loc='lower right', frameon=False, ncol=1,
    )
    ax_comp.set_title('A  Failure composition under severe load', loc='left', fontweight='semibold')
    ax_comp.spines[['top', 'right', 'left']].set_visible(False)
    ax_comp.tick_params(axis='y', length=0)

    # Panels B-D: failure-mode changes induced by ShieldRoute relative to SP.
    matrices = {}
    absolute_max = 0.0
    for failure in FAILURES:
        matrix = np.array([
            [
                100.0 * (
                    lookup[(load, topology, 'shieldroute')][f'{failure}_rate']
                    - lookup[(load, topology, 'sp_node')][f'{failure}_rate']
                )
                for load in LOADS
            ]
            for topology in TOPOS
        ])
        matrices[failure] = matrix
        absolute_max = max(absolute_max, float(np.abs(matrix).max()))
    norm = TwoSlopeNorm(vmin=-absolute_max, vcenter=0.0, vmax=absolute_max)

    image = None
    for panel, (ax, failure) in enumerate(zip(heat_axes, FAILURES), start=1):
        values = matrices[failure]
        image = ax.imshow(values, cmap='RdBu_r', norm=norm, aspect='auto')
        ax.set_xticks(range(len(LOADS)))
        ax.set_xticklabels(LOAD_LABELS if panel == 3 else [])
        ax.set_yticks(range(len(TOPOS)))
        ax.set_yticklabels([TOPO_LABELS[item] for item in TOPOS])
        ax.tick_params(length=0)
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                value = values[i, j]
                color = 'white' if abs(value) > absolute_max * 0.52 else '#20242A'
                ax.text(j, i, f'{value:+.1f}', ha='center', va='center', fontsize=6.7, color=color)
        ax.set_title(
            f'{chr(ord("A") + panel)}  $\\Delta$ {FAILURE_LABELS[failure].lower()}',
            loc='left', fontweight='semibold',
        )
        for spine in ax.spines.values():
            spine.set_visible(False)
    heat_axes[-1].set_xlabel('Target compute offered-load ratio $\\rho_c$')
    heat_axes[0].text(
        1.0, 1.10,
        'ShieldRoute $-$ SP, percentage points   |   blue: fewer   red: more',
        transform=heat_axes[0].transAxes, ha='right', va='bottom',
        fontsize=7.0, color='#343A40',
    )

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    outputs = []
    for suffix in ('png', 'pdf'):
        path = FIGURE_DIR / f'fig_tj_local_failure_mechanisms.{suffix}'
        fig.savefig(path, bbox_inches='tight', pad_inches=0.04, facecolor='white')
        outputs.append(path)
    plt.close(fig)
    return outputs


def plot_failure_composition(rows, load='rho_030'):
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/macro_matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch

    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 8.5,
        'axes.titlesize': 10.0, 'axes.labelsize': 8.8,
        'xtick.labelsize': 8.0, 'ytick.labelsize': 7.8,
        'legend.fontsize': 8.0, 'figure.dpi': 300,
        'savefig.dpi': 600, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    })
    lookup = {(row['load'], row['topology'], row['method']): row for row in rows}
    colors = {
        'no_legal_action': '#D95F59',
        'max_hops_exceeded': '#3D7EA6',
        'deadline_violation': '#E3A857',
    }
    fig, ax = plt.subplots(figsize=(7.25, 4.8), constrained_layout=True)
    positions = []
    labels = []
    for index, topology in enumerate(TOPOS):
        positions.extend([2 * index + 0.18, 2 * index + 0.82])
        labels.extend([
            f'{TOPO_LABELS[topology]}  SP',
            f'{TOPO_LABELS[topology]}  ShieldRoute',
        ])
    left = np.zeros(len(positions))
    for failure in FAILURES:
        values = []
        for topology in TOPOS:
            for method in ('sp_node', 'shieldroute'):
                values.append(100.0 * lookup[(load, topology, method)][f'{failure}_rate'])
        ax.barh(
            positions, values, left=left, height=0.50,
            color=colors[failure], edgecolor='white', linewidth=0.4,
        )
        left += np.array(values)
    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    target = float(load.split('_')[1]) / 100.0
    ax.set_xlabel(rf'Failure rate at $\rho_c={target:.1f}$ (%)')
    ax.set_xlim(0, max(left) * 1.14)
    ax.grid(axis='x', color='#D9DEE5', linewidth=0.55, alpha=0.85)
    ax.set_axisbelow(True)
    for index, total in enumerate(left):
        ax.text(total + 0.25, positions[index], f'{total:.1f}', va='center', fontsize=7.0, color='#30343B')
    for index in range(1, len(TOPOS)):
        ax.axhline(2 * index - 0.5, color='#C8CDD4', linewidth=0.55)
    ax.legend(
        handles=[Patch(facecolor=colors[item], label=FAILURE_LABELS[item]) for item in FAILURES],
        loc='lower right', frameon=False, ncol=1,
    )
    ax.set_title(rf'Failure-mode composition under normalized load ($\rho_c={target:.1f}$)',
                 loc='left', fontweight='semibold')
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(axis='y', length=0)

    outputs = []
    for suffix in ('png', 'pdf'):
        path = FIGURE_DIR / f'fig_tj_local_failure_composition_{load}.{suffix}'
        fig.savefig(path, bbox_inches='tight', pad_inches=0.04, facecolor='white')
        outputs.append(path)
    plt.close(fig)
    return outputs


def write_table(rows):
    lookup = {(row['load'], row['topology'], row['method']): row for row in rows}
    lines = [
        '# Failure-Mode Decomposition at $\\rho_c=0.9$', '',
        '| Topology | Method | No legal action | Hop budget | Deadline | Total failure |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ]
    for topology in TOPOS:
        for method, label in (('sp_node', 'SP'), ('shieldroute', 'ShieldRoute')):
            row = lookup[('rho_090', topology, method)]
            lines.append(
                f"| {TOPO_LABELS[topology]} | {label} | "
                f"{100 * row['no_legal_action_rate']:.2f} | "
                f"{100 * row['max_hops_exceeded_rate']:.2f} | "
                f"{100 * row['deadline_violation_rate']:.2f} | "
                f"{100 * row['total_failure_rate']:.2f} |"
            )
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    path = TABLE_DIR / 'local_failure_mode_decomposition.md'
    path.write_text('\n'.join(lines) + '\n')
    return path


def main():
    rows = aggregate(load_runs())
    csv_path = write_csv(rows)
    figure_paths = plot(rows)
    figure_paths.extend(plot_failure_composition(rows, 'rho_030'))
    table_path = write_table(rows)
    print(f'Wrote {csv_path.relative_to(ROOT)}')
    for path in figure_paths:
        print(f'Wrote {path.relative_to(ROOT)}')
    print(f'Wrote {table_path.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
