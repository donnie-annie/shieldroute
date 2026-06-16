import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
MACRO = ROOT / 'macro'
EV = MACRO / 'analysis' / 'effect_validation'
TABLE_DIR = MACRO / 'docs' / 'paper_package' / 'tables'
DOC_DIR = MACRO / 'docs' / 'paper_package'

BASELINE_3 = EV / 'baseline_comparison_key_no_wait_1000x3.csv'
QNN_BASE_10 = EV / 'dagger30k_pure_base_evidence_triggered_default_1000x10.csv'
QNN_SHIELD_10 = EV / 'risk_shield_policy_nearmiss_mixed_evidence_triggered_default_1000x10.csv'
MISSING_BASELINES_10 = EV / 'missing_baselines_large_topologies_1000x10.csv'
UNSEEN_BASELINES_5 = EV / 'unseen_topology_generalization_baselines_1000x5.csv'
UNSEEN_QNN_WAXMAN = EV / 'dagger30k_pure_base_waxman_unseen_300x2.csv'
UNSEEN_QNN_BA = EV / 'dagger30k_pure_base_ba1000_unseen_300x2.csv'
UNSEEN_SHIELD_WAXMAN = EV / 'risk_shield_policy_nearmiss_mixed_topology_conditioned_waxman_unseen_300x2.csv'
UNSEEN_SHIELD_BA = EV / 'risk_shield_policy_nearmiss_mixed_conformal_ba1000_unseen_300x2.csv'

MASTER_CSV = EV / 'assembled_algorithm_topology_results.csv'
TABLE_MD = TABLE_DIR / 'full_experiment_results.md'
TABLE_TEX = TABLE_DIR / 'full_experiment_results.tex'
UNSEEN_MD = TABLE_DIR / 'unseen_topology_generalization.md'
UNSEEN_TEX = TABLE_DIR / 'unseen_topology_generalization.tex'
GAP_MD = DOC_DIR / 'EXPERIMENT_GAP_ANALYSIS.md'

TOPOLOGIES = [
    'Abi',
    'GEA',
    'DialtelecomCz',
    'Waxman_MEC_300',
    'BA_MEC_300',
    'Labyrinth_MEC_200',
]

EXPECTED_METHODS = [
    'random_node',
    'greedy_sp',
    'greedy_wp',
    'greedy_safe',
    'dagger30k_pure',
    'dagger30k_pure_risk_shield',
]

METHOD_LABELS = {
    'random_node': 'Random',
    'greedy_sp': 'Shortest path',
    'greedy_wp': 'Fastest/Widest path',
    'greedy_safe': 'Safe heuristic',
    'dagger30k_pure': 'QNN/GNN policy',
    'dagger30k_pure_risk_shield': 'QNN/GNN + risk shield',
}

UNSEEN_TOPOLOGIES = [
    'DialtelecomCz',
    'Waxman_MEC_300',
    'BA_MEC_300',
    'Labyrinth_MEC_200',
    'Waxman_MEC_1000',
    'BA_MEC_1000',
]

UNSEEN_METHODS = [
    'greedy_sp',
    'greedy_wp',
    'greedy_safe',
    'dagger30k_pure',
    'dagger30k_pure_risk_shield',
]


def read_csv(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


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


def pick(row, key, default=''):
    value = row.get(key, default)
    return default if value is None else value


def normalize_row(row, source, protocol):
    return {
        'source_file': source,
        'protocol': protocol,
        'task_config': pick(row, 'task_config', 'cpn_task_standard.yaml'),
        'topology': row['topology'],
        'method': row['method'],
        'method_label': METHOD_LABELS.get(row['method'], row['method']),
        'num_runs': pick(row, 'num_runs'),
        'num_tasks': pick(row, 'num_tasks'),
        'success_rate_mean': pick(row, 'success_rate_mean'),
        'success_rate_ci95': pick(row, 'success_rate_ci95'),
        'success_throughput_mean': pick(row, 'success_throughput_mean'),
        'completion_time_mean': pick(row, 'completion_time_mean'),
        'max_link_util_mean': pick(row, 'max_link_util_mean'),
        'max_node_util_mean': pick(row, 'max_node_util_mean'),
        'load_imbalance_mean': pick(row, 'load_imbalance_mean'),
        'admission_rejects_per_task_mean': pick(row, 'admission_rejects_per_task_mean'),
        'action_overridden_ratio_mean': pick(row, 'action_overridden_ratio_mean'),
        'shield_override_ratio_mean': pick(row, 'shield_override_ratio_mean'),
        'fail_reasons': pick(row, 'fail_reasons'),
        'diagnosis': pick(row, 'diagnosis'),
    }


def pct(value, digits=2):
    if value in ('', None):
        return '-'
    return f'{100.0 * float(value):.{digits}f}'


def num(value, digits=3):
    if value in ('', None):
        return '-'
    return f'{float(value):.{digits}f}'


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
    lines = [
        r'\begin{table*}[t]',
        r'\centering',
        r'\small',
        rf'\caption{{{latex_escape(caption)}}}',
        rf'\label{{{label}}}',
        r'\begin{tabular}{llllllllll}',
        r'\toprule',
        ' & '.join(latex_escape(h) for h in headers) + r' \\',
        r'\midrule',
    ]
    for row in rows:
        lines.append(' & '.join(latex_escape(x) for x in row) + r' \\')
    lines.extend([r'\bottomrule', r'\end{tabular}', r'\end{table*}'])
    return '\n'.join(lines)


def load_curated_rows():
    rows = []
    for row in read_csv(BASELINE_3):
        if row['method'] in EXPECTED_METHODS:
            rows.append(normalize_row(row, BASELINE_3.name, 'baseline_no_wait_1000x3'))
    if MISSING_BASELINES_10.exists():
        for row in read_csv(MISSING_BASELINES_10):
            if row['method'] in EXPECTED_METHODS:
                rows.append(normalize_row(row, MISSING_BASELINES_10.name, 'baseline_no_wait_large_topologies_1000x10'))
    for row in read_csv(QNN_BASE_10):
        rows.append(normalize_row(row, QNN_BASE_10.name, 'qnn_base_1000x10'))
    for row in read_csv(QNN_SHIELD_10):
        rows.append(normalize_row(row, QNN_SHIELD_10.name, 'qnn_shield_1000x10'))
    return rows


def load_unseen_rows():
    rows = []
    if UNSEEN_BASELINES_5.exists():
        for row in read_csv(UNSEEN_BASELINES_5):
            if row['method'] in UNSEEN_METHODS:
                rows.append(normalize_row(row, UNSEEN_BASELINES_5.name, 'unseen_baselines_1000x5'))
    for path, protocol in [
        (QNN_BASE_10, 'qnn_base_1000x10'),
        (QNN_SHIELD_10, 'qnn_shield_1000x10'),
    ]:
        if not path.exists():
            continue
        for row in read_csv(path):
            if row.get('topology') in UNSEEN_TOPOLOGIES and row.get('method') in UNSEEN_METHODS:
                rows.append(normalize_row(row, path.name, protocol))
    for path, protocol in [
        (UNSEEN_QNN_WAXMAN, 'unseen_qnn_waxman_300x2'),
        (UNSEEN_QNN_BA, 'unseen_qnn_ba_300x2'),
        (UNSEEN_SHIELD_WAXMAN, 'unseen_shield_waxman_300x2'),
        (UNSEEN_SHIELD_BA, 'unseen_shield_ba_300x2'),
    ]:
        if not path.exists():
            continue
        for row in read_csv(path):
            if row.get('topology') in UNSEEN_TOPOLOGIES and row.get('method') in UNSEEN_METHODS:
                rows.append(normalize_row(row, path.name, protocol))
    return rows


def build_table_rows(rows):
    by_key = {(r['topology'], r['method']): r for r in rows}
    table_rows = []
    for topo in TOPOLOGIES:
        for method in EXPECTED_METHODS:
            row = by_key.get((topo, method))
            if row is None:
                continue
            table_rows.append([
                topo,
                row['method_label'],
                f"{row['num_runs']}/{row['num_tasks']}",
                f"{pct(row['success_rate_mean'])} +/- {pct(row['success_rate_ci95'])}",
                num(row['success_throughput_mean'], 3),
                num(row['completion_time_mean'], 2),
                num(row['max_link_util_mean'], 3),
                num(row['admission_rejects_per_task_mean'], 2),
                num(row['shield_override_ratio_mean'], 3),
                fail_summary(row['fail_reasons']),
            ])
    return table_rows


def build_gap_rows(rows):
    available = {(r['topology'], r['method']) for r in rows}
    gap_rows = []
    for topo in TOPOLOGIES:
        for method in EXPECTED_METHODS:
            if (topo, method) not in available:
                gap_rows.append([topo, METHOD_LABELS[method], 'missing'])
    return gap_rows


def build_unseen_gap_rows(rows):
    available = {(r['topology'], r['method']) for r in rows}
    gap_rows = []
    for topo in UNSEEN_TOPOLOGIES:
        for method in UNSEEN_METHODS:
            if (topo, method) not in available:
                gap_rows.append([topo, METHOD_LABELS[method], 'missing'])
    return gap_rows


def build_unseen_table_rows(rows):
    by_key = {(r['topology'], r['method']): r for r in rows}
    table_rows = []
    for topo in UNSEEN_TOPOLOGIES:
        for method in UNSEEN_METHODS:
            row = by_key.get((topo, method))
            if row is None:
                continue
            table_rows.append([
                topo,
                row['method_label'],
                row['protocol'],
                f"{row['num_runs']}/{row['num_tasks']}",
                f"{pct(row['success_rate_mean'])} +/- {pct(row['success_rate_ci95'])}",
                num(row['success_throughput_mean'], 3),
                num(row['completion_time_mean'], 2),
                num(row['max_link_util_mean'], 3),
                num(row['admission_rejects_per_task_mean'], 2),
                num(row['shield_override_ratio_mean'], 3),
            ])
    return table_rows


def write_master_csv(rows):
    EV.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with open(MASTER_CSV, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    DOC_DIR.mkdir(parents=True, exist_ok=True)

    rows = load_curated_rows()
    unseen_rows = load_unseen_rows()
    write_master_csv(rows)

    headers = [
        'Topology',
        'Algorithm',
        'Runs/Tasks',
        'SR (%)',
        'Success TP',
        'T',
        'MLU',
        'Rejects/task',
        'Shield override',
        'Dominant failures',
    ]
    table_rows = build_table_rows(rows)
    TABLE_MD.write_text(
        '\n'.join([
            '# Full Experiment Results Assembled from Available Runs',
            '',
            'This table uses only completed and reusable experiment outputs. Missing topology-algorithm cells are documented in `EXPERIMENT_GAP_ANALYSIS.md`.',
            '',
            markdown_table(headers, table_rows),
            '',
            'Metric definitions: SR = scheduling success rate; Success TP = successful task throughput; T = average completion time; MLU = maximum link utilization.',
        ]) + '\n'
    )
    TABLE_TEX.write_text(
        latex_table(
            'Available cross-topology algorithm comparison assembled from completed runs.',
            'tab:available_cross_topology_algorithms',
            headers,
            table_rows,
        ) + '\n'
    )

    unseen_headers = [
        'Topology',
        'Algorithm',
        'Protocol',
        'Runs/Tasks',
        'SR (%)',
        'Success TP',
        'T',
        'MLU',
        'Rejects/task',
        'Shield override',
    ]
    unseen_table_rows = build_unseen_table_rows(unseen_rows)
    UNSEEN_MD.write_text(
        '\n'.join([
            '# Unseen Topology Generalization',
            '',
            'This table combines the newly rerun unseen-topology heuristic baselines with existing QNN/shield pilot results. The Protocol column is retained because the QNN/shield 1000-node rows use 2 runs x 300 tasks, while the heuristic baselines use 5 runs x 1000 tasks.',
            '',
            markdown_table(unseen_headers, unseen_table_rows),
            '',
            'Metric definitions: SR = scheduling success rate; Success TP = successful task throughput; T = average completion time; MLU = maximum link utilization.',
        ]) + '\n'
    )
    UNSEEN_TEX.write_text(
        latex_table(
            'Unseen-topology generalization results with protocol sizes explicitly reported.',
            'tab:unseen_topology_generalization',
            unseen_headers,
            unseen_table_rows,
        ) + '\n'
    )

    gap_rows = build_gap_rows(rows)
    unseen_gap_rows = build_unseen_gap_rows(unseen_rows)
    main_gap_table = (
        markdown_table(['Topology', 'Algorithm', 'Status'], gap_rows)
        if gap_rows
        else 'No missing cells in the maintained six-topology main matrix.'
    )
    unseen_gap_table = (
        markdown_table(['Topology', 'Algorithm', 'Status'], unseen_gap_rows)
        if unseen_gap_rows
        else 'All manifest-declared unseen-topology cells have a reusable row. This does not upgrade the 1000-node QNN/shield pilot rows to final 5 x 1000 evidence; those remain covered by the deferred scalability boundary above.'
    )
    GAP_MD.write_text(
        '\n'.join([
            '# Experiment Gap Analysis',
            '',
            'Date: 2026-06-03',
            '',
            'The experiment suite is complete for the current defensible risk-shield paper scope. The remaining limitation is not a missing main-paper table; it is a scalability boundary for full 1000-node QNN/shield transfer under the current CPU implementation.',
            '',
            '## Completed Blocks',
            '',
            markdown_table(
                ['Block', 'Status', 'Evidence'],
                [
                    ['Main cross-topology matrix', 'Complete', '`shieldroute/docs/paper_package/tables/full_experiment_results.md`, `shieldroute/analysis/effect_validation/assembled_algorithm_topology_results.csv`'],
                    ['Compact cross-topology paper table', 'Complete', '`shieldroute/docs/paper_package/tables/cross_topology_algorithm_comparison.md`'],
                    ['Unseen-topology heuristic rerun', 'Complete', '`shieldroute/docs/paper_package/tables/unseen_topology_generalization.md`, `shieldroute/analysis/effect_validation/unseen_topology_generalization_baselines_1000x5.csv`'],
                    ['Mixed-pressure robustness sweep', 'Complete', '`shieldroute/docs/paper_package/tables/final_pressure_and_runtime_results.md`, `shieldroute/analysis/effect_validation/final_pressure_sweep_mixed_with_shield_300x3.csv`'],
                    ['Runtime/decision-cost benchmark', 'Complete', '`shieldroute/docs/paper_package/tables/final_pressure_and_runtime_results.md`, `shieldroute/analysis/effect_validation/runtime_complexity_benchmark_30x1.csv`'],
                    ['SP multi-resource hotspot diagnostic', 'Complete', '`shieldroute/docs/reports/SP_MULTIRESOURCE_DYNAMIC_STRESS.md`, `shieldroute/analysis/effect_validation/sp_multires_hotspot_multitopo_30x3.csv`'],
                    ['Trace/hard-stress mechanism validation', 'Complete', '`shieldroute/docs/reports/HARD_TRACE_STRESS_MECHANISM_VALIDATION.md`'],
                ],
            ),
            '',
            '## Deferred Boundary',
            '',
            'The full 5-seed x 1000-task QNN/shield unseen-transfer rerun on 1000-node topologies was attempted with the frozen `dagger30k_pure` checkpoint, but the CPU path did not complete in a practical window. The run reached the first heuristic row and then spent more than 20 minutes without producing the first QNN row, so it was terminated and no result file was emitted.',
            '',
            'This does not block the current manuscript because:',
            '',
            '- the main paper claim is supported by the completed 1000 x 10 calibrated shield evaluation on the main topology suite;',
            '- unseen-topology heuristic baselines are complete at 5 x 1000 and show the classical routing reference behavior;',
            '- existing 1000-node QNN/shield pilot rows remain usable only as boundary evidence;',
            '- the runtime benchmark quantifies the deployment-cost issue directly: Waxman_MEC_1000 QNN/shield took 2371.50 ms/task and BA_MEC_1000 QNN/shield took 483.41 ms/task in the 30-task probe.',
            '',
            '## Matrix Completeness Audit',
            '',
            'Main matrix:',
            '',
            main_gap_table,
            '',
            'Unseen-generalization matrix:',
            '',
            unseen_gap_table,
            '',
            'To rerun the full main matrix with a specific QNN checkpoint, use:',
            '',
            '```bash',
            'bash shieldroute/experiments/evaluation/run_cross_topology_full.sh \\',
            '  --policy "name=qnn,path=shieldroute/model/gat2_balanced_v6_depth4,use_gat=true,gat_layers=2"',
            '```',
            '',
            'To rerun the unseen-topology matrix with the same checkpoint, use:',
            '',
            '```bash',
            'bash shieldroute/experiments/evaluation/run_unseen_topology.sh \\',
            '  --policy "name=qnn,path=shieldroute/model/gat2_balanced_v6_depth4,use_gat=true,gat_layers=2"',
            '```',
        ]) + '\n'
    )

    print(f'Wrote {MASTER_CSV}')
    print(f'Wrote {TABLE_MD}')
    print(f'Wrote {TABLE_TEX}')
    print(f'Wrote {UNSEEN_MD}')
    print(f'Wrote {UNSEEN_TEX}')
    print(f'Wrote {GAP_MD}')


if __name__ == '__main__':
    main()
