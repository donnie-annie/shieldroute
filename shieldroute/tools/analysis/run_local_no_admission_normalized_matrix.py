import argparse
import os

import run_no_admission_matrix as matrix
import run_normalized_load_matrix as normalized


ROOT = matrix.ROOT
OUT_ROOT = matrix.EV / 'local_no_admission_normalized_matrix'
PAPER_TABLES = ROOT / 'macro' / 'docs' / 'paper_package' / 'tables'
PAPER_FIGURES = ROOT / 'macro' / 'docs' / 'paper_package' / 'figures'
TARGET_LOADS = normalized.TARGET_LOADS
BASE_VALIDATE_NO_ADMISSION = matrix.validate_no_admission
NO_ADMISSION_LOCAL_OVERRIDES = [
    'enable_admission_control=false',
    'enable_policy_actionable_admission=false',
    'enable_admission_wait=false',
    'admission_wait_max_cycles=0',
    'admission_max_retries=0',
    'enable_queue_aware_admission=false',
    'local_observation_radius=2',
]


def add_overrides(command, load, topology):
    calibration = normalized.calibration_lookup()[(load, topology)]
    overrides = [
        *NO_ADMISSION_LOCAL_OVERRIDES,
        'compute_capacity_scale=1.0',
        'link_capacity_scale=1.0',
        f"task_duration_scale={calibration['task_duration_scale']:.12g}",
    ]
    for override in overrides:
        command.extend(['--train-config-override', override])


def baseline_job(profile_name, load, topology, force):
    profile = matrix.PROFILES[profile_name]
    output_dir = OUT_ROOT / profile_name / load / 'raw'
    output_json = output_dir / f'{topology}_baselines.json'
    command = [
        matrix.PYTHON, 'shieldroute/canonical_eval.py',
        '--topos', topology,
        '--task-configs', matrix.TASK_CONFIG,
        '--train-config', matrix.TRAIN_CONFIG,
        '--methods', *matrix.BASELINE_METHODS,
        '--num-tasks', str(profile['tasks']),
        '--seeds', *map(str, profile['seeds']),
        '--output', str(output_json),
        '--summary-csv', str(output_dir / f'{topology}_baselines.csv'),
    ]
    add_overrides(command, load, topology)
    return matrix.run_job(command, output_json, output_dir / f'{topology}_baselines.log', force)


def shield_job(profile_name, load, topology, force):
    profile = matrix.PROFILES[profile_name]
    output_dir = OUT_ROOT / profile_name / load / 'raw'
    output_json = output_dir / f'{topology}_shieldroute.json'
    command = [
        matrix.PYTHON, 'shieldroute/tools/policy/risk_shield.py', 'eval',
        '--topos', topology,
        '--task-config', matrix.TASK_CONFIG,
        '--train-config', matrix.TRAIN_CONFIG,
        '--policy', f'name=shieldroute,path={matrix.POLICY},use_gat=true,gat_layers=2',
        '--risk-model', matrix.RISK_MODEL,
        '--threshold', '0.95',
        '--fallback-mode', 'min_risk',
        '--skip-risk-audit-labels',
        '--num-tasks', str(profile['tasks']),
        '--seeds', *map(str, profile['seeds']),
        '--output', str(output_json),
        '--summary-csv', str(output_dir / f'{topology}_shieldroute.csv'),
    ]
    add_overrides(command, load, topology)
    return matrix.run_job(command, output_json, output_dir / f'{topology}_shieldroute.log', force)


def validate_protocol(run, source):
    BASE_VALIDATE_NO_ADMISSION(run, source)
    routing = run['metrics'].get('resource_routing', {})
    radius = int(routing.get('local_observation_radius', 0) or 0)
    if radius != 2:
        raise RuntimeError(
            f'Local-observation protocol violation in {source}: radius={radius}, expected 2'
        )


def write_calibration(profile_name):
    path = OUT_ROOT / profile_name / 'summary' / 'normalized_load_calibration.csv'
    matrix.write_csv(
        path,
        normalized.calibration_rows(),
        [
            'load', 'target_compute_load_ratio', 'topology',
            'total_compute_capacity', 'expected_compute_workload',
            'arrival_rate', 'task_duration_scale', 'implied_compute_load_ratio',
        ],
    )


def write_tables(summary_dir, summary_rows):
    lookup = {(row['load'], row['topology'], row['method']): row for row in summary_rows}
    tex = [
        r'\begin{table*}[t]', r'\centering', r'\small',
        r'\caption{Success rate under aligned local observation, no admission, and topology-normalized compute load.}',
        r'\label{tab:local_no_admission_normalized_sr}',
        r'\begin{tabular}{llrrrrrr}', r'\toprule',
        r'Target $\rho_c$ & Topology & SP & WP & LAG & GEMORL & CaR-DRL & ShieldRoute \\',
        r'\midrule',
    ]
    md = [
        '# Local No-Admission Compute-Normalized Success Rate', '',
        '| Target load | Topology | SP | WP | LAG | GEMORL | CaR-DRL | ShieldRoute |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for load in TARGET_LOADS:
        target = TARGET_LOADS[load]
        for topology in matrix.TOPOS:
            values = [
                100.0 * float(lookup[(load, topology, method)]['success_rate_mean'])
                for method in matrix.METHODS
            ]
            best = max(values)
            tex_cells = [
                rf'\textbf{{{value:.2f}}}' if abs(value - best) < 1e-9 else f'{value:.2f}'
                for value in values
            ]
            md_cells = [
                f'**{value:.2f}**' if abs(value - best) < 1e-9 else f'{value:.2f}'
                for value in values
            ]
            tex.append(
                f'{target:.1f} & {matrix.TOPO_LABELS[topology]} & '
                + ' & '.join(tex_cells) + r' \\'
            )
            md.append(
                f'| {target:.1f} | {matrix.TOPO_LABELS[topology]} | '
                + ' | '.join(md_cells) + ' |'
            )
    note = (
        r'All methods use radius-2 local observation. Admission, retries, waiting, and queues are disabled. '
        r'The nominal compute load is $\rho_c=\lambda E[W]s_d/C_c$ with $\lambda=1$. '
        r'Each formal cell uses 1000 tasks $\times$ 5 paired seeds.'
    )
    tex.extend([
        r'\bottomrule', r'\end{tabular}', r'\vspace{2pt}',
        rf'\footnotesize{{{note}}}', r'\end{table*}',
    ])
    md.extend(['', f'Protocol: {note}'])
    tex_text = '\n'.join(tex) + '\n'
    md_text = '\n'.join(md) + '\n'
    (summary_dir / 'local_no_admission_normalized_sr.tex').write_text(tex_text)
    (summary_dir / 'local_no_admission_normalized_sr.md').write_text(md_text)
    PAPER_TABLES.mkdir(parents=True, exist_ok=True)
    (PAPER_TABLES / 'local_no_admission_normalized_sr.tex').write_text(tex_text)
    (PAPER_TABLES / 'local_no_admission_normalized_sr.md').write_text(md_text)


def plot_results(summary_rows):
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/macro_matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LogNorm

    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 8.0,
        'figure.dpi': 300, 'savefig.dpi': 600,
        'pdf.fonttype': 42, 'ps.fonttype': 42,
    })
    lookup = {(row['load'], row['topology'], row['method']): row for row in summary_rows}
    fig, axes = plt.subplots(2, 2, figsize=(8.25, 6.0), constrained_layout=True)
    for panel, (ax, load) in enumerate(zip(axes.flat, TARGET_LOADS)):
        success = np.array([
            [100.0 * float(lookup[(load, topology, method)]['success_rate_mean']) for method in matrix.METHODS]
            for topology in matrix.TOPOS
        ])
        failure = np.maximum(100.0 - success, 0.01)
        image = ax.imshow(
            failure, cmap='YlOrRd',
            norm=LogNorm(vmin=0.01, vmax=max(99.0, float(failure.max()))),
            aspect='auto',
        )
        ax.set_xticks(range(len(matrix.METHODS)))
        ax.set_xticklabels([matrix.METHOD_LABELS[item] for item in matrix.METHODS], rotation=30, ha='right')
        ax.set_yticks(range(len(matrix.TOPOS)))
        ax.set_yticklabels([matrix.TOPO_LABELS[item] for item in matrix.TOPOS])
        ax.tick_params(length=0)
        for i in range(success.shape[0]):
            for j in range(success.shape[1]):
                ax.text(j, i, f'{success[i, j]:.1f}', ha='center', va='center', fontsize=6.0,
                        color='white' if failure[i, j] > 10 else '#1F2933')
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(rf'$\rho_c={TARGET_LOADS[load]:.1f}$', loc='left', fontweight='semibold')
        ax.text(-0.13, 1.07, chr(ord('A') + panel), transform=ax.transAxes, fontsize=10.5, fontweight='bold')
        cbar = fig.colorbar(image, ax=ax, fraction=0.045, pad=0.018)
        cbar.set_label('Failure rate (%)', fontsize=7.0)
        cbar.outline.set_visible(False)
    PAPER_FIGURES.mkdir(parents=True, exist_ok=True)
    for suffix in ('png', 'pdf'):
        fig.savefig(PAPER_FIGURES / f'fig_tj_local_no_admission_normalized_sr.{suffix}',
                    bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)


def configure_matrix():
    matrix.OUT_ROOT = OUT_ROOT
    matrix.PAPER_TABLES = OUT_ROOT / 'paper_artifacts' / 'tables'
    matrix.PAPER_FIGURES = OUT_ROOT / 'paper_artifacts' / 'figures'
    matrix.LOADS = {load: [] for load in TARGET_LOADS}
    matrix.baseline_job = baseline_job
    matrix.shield_job = shield_job
    matrix.validate_no_admission = validate_protocol
    matrix.write_tables = write_tables
    matrix.plot_results = plot_results


def main():
    parser = argparse.ArgumentParser(
        description='Run the aligned local, no-admission, compute-normalized matrix.'
    )
    parser.add_argument('--phase', choices=['evaluate', 'summarize', 'all'], default='all')
    parser.add_argument('--profile', choices=sorted(matrix.PROFILES), default='dev')
    parser.add_argument('--loads', nargs='+', choices=sorted(TARGET_LOADS), default=list(TARGET_LOADS))
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()

    configure_matrix()
    write_calibration(args.profile)
    if args.phase in ('evaluate', 'all'):
        matrix.evaluate(args.profile, args.loads, args.workers, args.force)
    if args.phase in ('summarize', 'all'):
        matrix.summarize(args.profile, args.loads)


if __name__ == '__main__':
    main()
