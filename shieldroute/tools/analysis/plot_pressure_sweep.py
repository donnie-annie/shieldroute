import argparse
import csv
import os
from collections import defaultdict

os.environ.setdefault('MPLCONFIGDIR', '/tmp/macro_matplotlib')

import matplotlib.pyplot as plt


DEFAULT_NO_WAIT = 'shieldroute/analysis/effect_validation/pressure_sweep_abi_duration_no_wait_300x2.csv'
DEFAULT_WAIT = 'shieldroute/analysis/effect_validation/pressure_sweep_abi_duration_wait_300x2.csv'
DEFAULT_OUTPUT = 'shieldroute/analysis/effect_validation/pressure_sweep_abi_duration_300x2.png'


METHOD_LABELS = {
    'random_node': 'Random',
    'greedy_sp': 'SP',
    'greedy_wp': 'WP',
    'greedy_safe': 'Safe',
    'dagger30k_pure': 'DAgger 30k',
    'dagger90k_dial_pure': 'DAgger 90k',
    'dagger130k_balanced_pure': 'DAgger 130k',
    'dagger90k_dial_wait': 'DAgger 90k',
    'dagger130k_balanced_wait': 'DAgger 130k',
}


METHOD_STYLES = {
    'random_node': {'linestyle': ':', 'marker': 'x'},
    'greedy_sp': {'linestyle': '--', 'marker': 'o'},
    'greedy_wp': {'linestyle': '--', 'marker': 's'},
    'greedy_safe': {'linestyle': '--', 'marker': '^'},
    'dagger30k_pure': {'linestyle': '-', 'marker': 'o'},
    'dagger90k_dial_pure': {'linestyle': '-', 'marker': 's'},
    'dagger130k_balanced_pure': {'linestyle': '-', 'marker': '^'},
    'dagger90k_dial_wait': {'linestyle': '-', 'marker': 's'},
    'dagger130k_balanced_wait': {'linestyle': '-', 'marker': '^'},
}


def read_rows(path, topology=None):
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    if topology:
        rows = [row for row in rows if row.get('topology') == topology]
    return rows


def to_float(row, key):
    value = row.get(key, '')
    return float(value) if value not in ('', None) else 0.0


def group_by_method(rows, metric):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['method']].append((
            to_float(row, 'pressure_level'),
            to_float(row, metric),
            to_float(row, 'admission_wait_time_fraction_mean'),
        ))
    for points in grouped.values():
        points.sort(key=lambda item: item[0])
    return grouped


def plot_group(ax, grouped, metric_scale, ylabel, title):
    for method, points in grouped.items():
        xs = [item[0] for item in points]
        ys = [item[1] * metric_scale for item in points]
        style = METHOD_STYLES.get(method, {'linestyle': '-', 'marker': 'o'})
        ax.plot(xs, ys, linewidth=2.0, markersize=5, label=METHOD_LABELS.get(method, method), **style)
    ax.set_title(title)
    ax.set_xlabel('Task duration multiplier')
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)


def main():
    parser = argparse.ArgumentParser(description='Plot CPN pressure sweep summaries.')
    parser.add_argument('--no-wait-csv', default=DEFAULT_NO_WAIT)
    parser.add_argument('--wait-csv', default=DEFAULT_WAIT)
    parser.add_argument('--topology', default='Abi')
    parser.add_argument('--output', default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    no_wait_rows = read_rows(args.no_wait_csv, args.topology)
    wait_rows = read_rows(args.wait_csv, args.topology)
    if not no_wait_rows:
        raise ValueError(f'No no_wait rows found for topology {args.topology}')
    if not wait_rows:
        raise ValueError(f'No wait rows found for topology {args.topology}')
    no_wait = group_by_method(no_wait_rows, 'success_rate_mean')
    wait = group_by_method(wait_rows, 'success_throughput_mean')

    plt.style.use('seaborn-v0_8-whitegrid')
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 8.2), sharex=True)
    plot_group(
        axes[0],
        no_wait,
        100.0,
        'Success rate (%)',
        f'{args.topology} No-Wait Routing Under Duration Pressure',
    )
    plot_group(
        axes[1],
        wait,
        1.0,
        'Success throughput',
        f'{args.topology} Admission-Wait System Under Duration Pressure',
    )
    axes[0].set_ylim(25, 101)
    axes[1].set_ylim(0.25, 1.01)
    axes[0].legend(ncol=4, fontsize=8, loc='lower left')
    axes[1].legend(ncol=3, fontsize=8, loc='lower left')

    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.output, dpi=220)
    print(f'Saved pressure sweep plot to {args.output}')


if __name__ == '__main__':
    main()
