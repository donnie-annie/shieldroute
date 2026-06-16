import csv
import json
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
MACRO = ROOT / 'macro'
EV = MACRO / 'analysis' / 'effect_validation'
MAINTENANCE_OUT = MACRO / 'analysis' / 'maintenance'
DOC_OUT = MACRO / 'docs' / 'maintenance'

CSV_OUT = MAINTENANCE_OUT / 'hierarchical_admission_audit.csv'
JSON_OUT = MAINTENANCE_OUT / 'hierarchical_admission_audit.json'
MD_OUT = DOC_OUT / 'HIERARCHICAL_ADMISSION_AUDIT.md'

SLA_WEIGHTS = {
    'drop': 0.25,
    'wait': 0.25,
    'deadline': 1.0,
    'unsafe': 1.0,
}

SOURCE_SPECS = [
    {
        'file': 'trace_harder_ba300_c6_b3_d045_policy_500x5.csv',
        'category': 'no_wait_hard_stress',
        'protocol': 'ba_hard_no_wait_routing_500x5',
        'claim_role': 'routing-only lower bound under temporal scarcity',
    },
    {
        'file': 'trace_harder_ba300_c6_b3_d045_shield_minrisk_500x5.csv',
        'category': 'no_wait_hard_stress',
        'protocol': 'ba_hard_no_wait_risk_shield_500x5',
        'claim_role': 'risk shield without admission cannot solve temporal scarcity',
    },
    {
        'file': 'trace_harder_waxman300_c6_b3_d045_policy_500x5.csv',
        'category': 'no_wait_hard_stress',
        'protocol': 'waxman_hard_no_wait_routing_500x5',
        'claim_role': 'cross-family routing-only stress check',
    },
    {
        'file': 'trace_harder_waxman300_c6_b3_d045_shield_minrisk_500x5.csv',
        'category': 'no_wait_hard_stress',
        'protocol': 'waxman_hard_no_wait_risk_shield_500x5',
        'claim_role': 'cross-family risk shield stress check',
    },
    {
        'file': 'trace_harder_ba300_c6_b3_d045_queue_edf_wait1_500x2.csv',
        'category': 'rule_queue_wait_budget',
        'protocol': 'ba_hard_edf_queue_wait1_500x2',
        'claim_role': 'rule queue wait-budget ablation',
    },
    {
        'file': 'trace_harder_ba300_c6_b3_d045_queue_edf_wait2_500x5.csv',
        'category': 'rule_queue_wait_budget',
        'protocol': 'ba_hard_edf_queue_wait2_500x5',
        'claim_role': 'rule queue wait-budget ablation',
    },
    {
        'file': 'trace_harder_ba300_c6_b3_d045_queue_edf_wait3_500x2.csv',
        'category': 'rule_queue_wait_budget',
        'protocol': 'ba_hard_edf_queue_wait3_500x2',
        'claim_role': 'rule queue wait-budget ablation',
    },
    {
        'file': 'trace_harder_ba300_c6_b3_d045_queue_edf_wait4_500x2.csv',
        'category': 'rule_queue_wait_budget',
        'protocol': 'ba_hard_edf_queue_wait4_500x2',
        'claim_role': 'rule queue wait-budget ablation',
    },
    {
        'file': 'trace_harder_ba300_c6_b3_d045_queue_edf_wait5_500x5.csv',
        'category': 'rule_queue_wait_budget',
        'protocol': 'ba_hard_edf_queue_wait5_500x5',
        'claim_role': 'best current rule queue upper bound',
    },
    {
        'file': 'trace_harder_ba300_c6_b3_d045_queue_fifo_500x2.csv',
        'category': 'rule_queue_policy',
        'protocol': 'ba_hard_fifo_queue_500x2',
        'claim_role': 'queue discipline baseline',
    },
    {
        'file': 'trace_harder_ba300_c6_b3_d045_queue_slack_500x2.csv',
        'category': 'rule_queue_policy',
        'protocol': 'ba_hard_slack_queue_500x2',
        'claim_role': 'queue discipline baseline',
    },
    {
        'file': 'trace_harder_ba300_c6_b3_d045_queue_edf_500x2.csv',
        'category': 'rule_queue_policy',
        'protocol': 'ba_hard_edf_queue_default_500x2',
        'claim_role': 'queue discipline baseline',
    },
    {
        'file': 'trace_harder_ba300_c6_b3_d045_queue_edf_policy_500x2.csv',
        'category': 'hierarchical_queue_routing',
        'protocol': 'ba_hard_edf_queue_qnn_500x2',
        'claim_role': 'queue + learned routing baseline',
    },
    {
        'file': 'trace_harder_ba300_c6_b3_d045_queue_edf_shield_500x2.csv',
        'category': 'hierarchical_queue_routing',
        'protocol': 'ba_hard_edf_queue_qnn_shield_500x2',
        'claim_role': 'queue + learned routing + risk shield',
    },
    {
        'file': 'queue_aware_admission_cross_topo_200x2.csv',
        'category': 'rule_queue_cross_topology',
        'protocol': 'queue_aware_cross_topology_200x2',
        'claim_role': 'small cross-topology queue sanity check',
    },
    {
        'file': 'queue_aware_admission_size8_cross_topo_200x2.csv',
        'category': 'rule_queue_cross_topology',
        'protocol': 'queue_aware_size8_cross_topology_200x2',
        'claim_role': 'queue-size sensitivity sanity check',
    },
    {
        'file': 'hier_admission_baseline_wait_abi_300x2.csv',
        'category': 'hierarchical_admission_ablation',
        'protocol': 'abi_hier_admission_wait_baseline_300x2',
        'claim_role': 'hierarchical admission baseline ablation',
    },
    {
        'file': 'hier_admission_risk_shield_abi_eval_300x2.csv',
        'category': 'hierarchical_admission_ablation',
        'protocol': 'abi_hier_admission_risk_shield_300x2',
        'claim_role': 'hierarchical admission + risk shield ablation',
    },
    {
        'file': 'two_stage_admission_ksp_cross_topo_200x2.csv',
        'category': 'learned_admission_current',
        'protocol': 'two_stage_ksp_cross_topology_200x2',
        'claim_role': 'current learned admission diagnostic',
    },
    {
        'file': 'two_stage_admission_ksp_gate065_cross_topo_200x2.csv',
        'category': 'learned_admission_current',
        'protocol': 'two_stage_ksp_gate065_cross_topology_200x2',
        'claim_role': 'current learned admission diagnostic',
    },
    {
        'file': 'two_stage_admission_ksp_high_threshold_cross_topo_200x2.csv',
        'category': 'learned_admission_current',
        'protocol': 'two_stage_ksp_high_threshold_cross_topology_200x2',
        'claim_role': 'current learned admission diagnostic',
    },
    {
        'file': 'counterfactual_admission_arrival_balanced_calibrated_drop20_eval_100x1.csv',
        'category': 'learned_admission_current',
        'protocol': 'counterfactual_arrival_balanced_drop20_100x1',
        'claim_role': 'current counterfactual admission diagnostic',
    },
    {
        'file': 'counterfactual_admission_arrival_balanced_calibrated_drop50_eval_100x1.csv',
        'category': 'learned_admission_current',
        'protocol': 'counterfactual_arrival_balanced_drop50_100x1',
        'claim_role': 'current counterfactual admission diagnostic',
    },
    {
        'file': 'counterfactual_admission_arrival_balanced_calibrated_drop50_waitm05_eval_100x1.csv',
        'category': 'learned_admission_current',
        'protocol': 'counterfactual_arrival_balanced_drop50_waitm05_100x1',
        'claim_role': 'current counterfactual admission diagnostic',
    },
    {
        'file': 'counterfactual_admission_arrival_pressure_sla_drop50_wait05_eval_100x1.csv',
        'category': 'learned_admission_current',
        'protocol': 'counterfactual_arrival_pressure_sla_drop50_wait05_100x1',
        'claim_role': 'current counterfactual admission diagnostic',
    },
    {
        'file': 'counterfactual_admission_arrival_pressure_sla_drop50_wait20_eval_100x1.csv',
        'category': 'learned_admission_current',
        'protocol': 'counterfactual_arrival_pressure_sla_drop50_wait20_100x1',
        'claim_role': 'current counterfactual admission diagnostic',
    },
    {
        'file': 'counterfactual_admission_arrival_pressure_sla2_drop50_wait20_eval_100x1.csv',
        'category': 'learned_admission_current',
        'protocol': 'counterfactual_arrival_pressure_sla2_drop50_wait20_100x1',
        'claim_role': 'current counterfactual admission diagnostic',
    },
    {
        'file': 'counterfactual_admission_arrival_pressure_sla2_drop50_wait35_eval_100x1.csv',
        'category': 'learned_admission_current',
        'protocol': 'counterfactual_arrival_pressure_sla2_drop50_wait35_100x1',
        'claim_role': 'current counterfactual admission diagnostic',
    },
]

FIELDNAMES = [
    'source_file',
    'category',
    'protocol',
    'claim_role',
    'task_config',
    'topology',
    'method',
    'num_runs',
    'num_tasks',
    'success_rate',
    'success_throughput',
    'offered_success_rate',
    'score_base_metric',
    'score_base_value',
    'completion_time',
    'wait_fraction',
    'wait_time_per_task',
    'learned_drop_fraction',
    'deadline_drop_fraction',
    'route_deadline_fail_fraction',
    'admission_deadline_expired_fraction',
    'unsafe_accept_ratio',
    'accept_pred_ratio',
    'wait_pred_ratio',
    'drop_pred_ratio',
    'admission_rejects_per_task',
    'queue_drops_per_task',
    'queue_timeouts_per_task',
    'shield_override_ratio',
    'action_overridden_ratio',
    'sla_score',
    'fail_reasons',
    'diagnosis',
]


def read_csv(path):
    if not path.exists():
        return []
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, '') for key in fieldnames})


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write('\n')


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def to_float(row, key, default=0.0):
    try:
        value = row.get(key, '')
        if value in ('', None):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def raw_value(row, key, default=''):
    value = row.get(key, default)
    return default if value is None else value


def parse_fail_reasons(raw):
    if raw in ('', None):
        return {}
    if isinstance(raw, dict):
        return {str(key): int(value) for key, value in raw.items()}
    try:
        parsed = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return {}
    return {str(key): int(value) for key, value in parsed.items()}


def fail_reason_rate(row, reason_names):
    num_tasks = to_float(row, 'num_tasks', 0.0)
    if num_tasks <= 0.0:
        return 0.0
    counts = parse_fail_reasons(row.get('fail_reasons'))
    total = sum(int(counts.get(name, 0)) for name in reason_names)
    return float(total) / num_tasks


def choose_score_base(row):
    offered = raw_value(row, 'learned_admission_offered_success_rate_mean')
    if offered != '':
        return 'offered_success_rate', float(offered)
    throughput = raw_value(row, 'success_throughput_mean')
    if throughput != '':
        return 'success_throughput', float(throughput)
    return 'success_rate', to_float(row, 'success_rate_mean', 0.0)


def admission_sla_score(row):
    base_metric, base_value = choose_score_base(row)
    wait_fraction = to_float(row, 'admission_wait_time_fraction_mean', 0.0)
    drop_fraction = to_float(row, 'learned_admission_drop_fraction_mean', 0.0)
    deadline_drop_fraction = to_float(row, 'learned_admission_deadline_drop_fraction_mean', 0.0)
    unsafe_accept_ratio = to_float(row, 'learned_admission_unsafe_accept_ratio_mean', 0.0)
    score = (
        base_value
        - SLA_WEIGHTS['wait'] * wait_fraction
        - SLA_WEIGHTS['drop'] * drop_fraction
        - SLA_WEIGHTS['deadline'] * deadline_drop_fraction
        - SLA_WEIGHTS['unsafe'] * unsafe_accept_ratio
    )
    return base_metric, base_value, score


def normalize_row(row, spec):
    base_metric, base_value, score = admission_sla_score(row)
    return {
        'source_file': spec['file'],
        'category': spec['category'],
        'protocol': spec['protocol'],
        'claim_role': spec['claim_role'],
        'task_config': raw_value(row, 'task_config'),
        'topology': raw_value(row, 'topology'),
        'method': raw_value(row, 'method'),
        'num_runs': raw_value(row, 'num_runs'),
        'num_tasks': raw_value(row, 'num_tasks'),
        'success_rate': to_float(row, 'success_rate_mean', 0.0),
        'success_throughput': to_float(row, 'success_throughput_mean', 0.0),
        'offered_success_rate': to_float(row, 'learned_admission_offered_success_rate_mean', 0.0),
        'score_base_metric': base_metric,
        'score_base_value': base_value,
        'completion_time': to_float(row, 'completion_time_mean', 0.0),
        'wait_fraction': to_float(row, 'admission_wait_time_fraction_mean', 0.0),
        'wait_time_per_task': to_float(row, 'admission_wait_time_per_task_mean', 0.0),
        'learned_drop_fraction': to_float(row, 'learned_admission_drop_fraction_mean', 0.0),
        'deadline_drop_fraction': to_float(row, 'learned_admission_deadline_drop_fraction_mean', 0.0),
        'route_deadline_fail_fraction': fail_reason_rate(row, ['deadline_violation']),
        'admission_deadline_expired_fraction': fail_reason_rate(row, ['admission_deadline_expired']),
        'unsafe_accept_ratio': to_float(row, 'learned_admission_unsafe_accept_ratio_mean', 0.0),
        'accept_pred_ratio': to_float(row, 'learned_admission_accept_pred_ratio_mean', 0.0),
        'wait_pred_ratio': to_float(row, 'learned_admission_wait_pred_ratio_mean', 0.0),
        'drop_pred_ratio': to_float(row, 'learned_admission_drop_pred_ratio_mean', 0.0),
        'admission_rejects_per_task': to_float(row, 'admission_rejects_per_task_mean', 0.0),
        'queue_drops_per_task': to_float(row, 'admission_queue_drops_per_task_mean', 0.0),
        'queue_timeouts_per_task': to_float(row, 'admission_queue_timeouts_per_task_mean', 0.0),
        'shield_override_ratio': to_float(row, 'shield_override_ratio_mean', 0.0),
        'action_overridden_ratio': to_float(row, 'action_overridden_ratio_mean', 0.0),
        'sla_score': score,
        'fail_reasons': raw_value(row, 'fail_reasons'),
        'diagnosis': raw_value(row, 'diagnosis'),
    }


def load_rows():
    rows = []
    missing = []
    for spec in SOURCE_SPECS:
        path = EV / spec['file']
        source_rows = read_csv(path)
        if not source_rows:
            missing.append(spec['file'])
            continue
        for row in source_rows:
            rows.append(normalize_row(row, spec))
    rows.sort(key=lambda row: (row['category'], row['topology'], row['protocol'], row['method']))
    return rows, missing


def best_by_category(rows):
    grouped = {}
    for row in rows:
        category = row['category']
        if category not in grouped or float(row['sla_score']) > float(grouped[category]['sla_score']):
            grouped[category] = row
    return grouped


def category_stats(rows):
    stats = {}
    for row in rows:
        category = row['category']
        item = stats.setdefault(
            category,
            {
                'rows': 0,
                'topologies': set(),
                'methods': set(),
                'best_sla_score': None,
                'best_success_rate': None,
                'best_wait_fraction': None,
            },
        )
        item['rows'] += 1
        item['topologies'].add(row['topology'])
        item['methods'].add(row['method'])
        item['best_sla_score'] = max(
            float(row['sla_score']),
            item['best_sla_score'] if item['best_sla_score'] is not None else float('-inf'),
        )
        item['best_success_rate'] = max(
            float(row['success_rate']),
            item['best_success_rate'] if item['best_success_rate'] is not None else float('-inf'),
        )
        item['best_wait_fraction'] = min(
            float(row['wait_fraction']),
            item['best_wait_fraction'] if item['best_wait_fraction'] is not None else float('inf'),
        )
    return {
        category: {
            'rows': values['rows'],
            'topologies': sorted(values['topologies']),
            'methods': sorted(values['methods']),
            'best_sla_score': values['best_sla_score'],
            'best_success_rate': values['best_success_rate'],
            'best_wait_fraction': values['best_wait_fraction'],
        }
        for category, values in sorted(stats.items())
    }


def fmt_num(value, digits=3):
    if value in ('', None):
        return '-'
    return f'{float(value):.{digits}f}'


def fmt_pct(value, digits=1):
    if value in ('', None):
        return '-'
    return f'{100.0 * float(value):.{digits}f}%'


def markdown_table(headers, rows):
    if not rows:
        return '_No rows._\n'
    lines = [
        '| ' + ' | '.join(headers) + ' |',
        '| ' + ' | '.join(['---'] * len(headers)) + ' |',
    ]
    lines.extend('| ' + ' | '.join(str(cell) for cell in row) + ' |' for row in rows)
    return '\n'.join(lines) + '\n'


def row_identity(row):
    return f"{row['topology']} / {row['method']}"


def key_rows(rows):
    wanted = []
    for row in rows:
        is_ba_hard = row['topology'] == 'BA_MEC_300'
        if not is_ba_hard:
            continue
        if row['category'] in ('no_wait_hard_stress', 'rule_queue_wait_budget', 'hierarchical_queue_routing'):
            wanted.append(row)
    return sorted(wanted, key=lambda row: (row['category'], row['protocol'], -float(row['sla_score'])))


def learned_rows(rows):
    return [row for row in rows if row['category'] == 'learned_admission_current']


def build_markdown(rows, missing, summary):
    best = best_by_category(rows)
    best_rows = []
    for category, row in sorted(best.items()):
        best_rows.append(
            [
                category,
                row_identity(row),
                fmt_pct(row['success_rate']),
                fmt_num(row['score_base_value']),
                row['score_base_metric'],
                fmt_pct(row['wait_fraction']),
                fmt_pct(row['learned_drop_fraction']),
                fmt_pct(row['unsafe_accept_ratio']),
                fmt_num(row['sla_score']),
                row['source_file'],
            ]
        )

    hard_rows = []
    for row in key_rows(rows):
        hard_rows.append(
            [
                row['category'],
                row['protocol'],
                row['method'],
                fmt_pct(row['success_rate']),
                fmt_num(row['success_throughput']),
                fmt_pct(row['wait_fraction']),
                fmt_pct(row['route_deadline_fail_fraction']),
                fmt_pct(row['shield_override_ratio']),
                fmt_num(row['sla_score']),
            ]
        )

    learned_top = sorted(learned_rows(rows), key=lambda row: float(row['sla_score']), reverse=True)[:10]
    learned_table = []
    for row in learned_top:
        learned_table.append(
            [
                row['topology'],
                row['protocol'],
                row['method'],
                fmt_pct(row['success_rate']),
                fmt_pct(row['offered_success_rate']),
                fmt_pct(row['wait_fraction']),
                fmt_pct(row['learned_drop_fraction']),
                fmt_pct(row['admission_deadline_expired_fraction']),
                fmt_pct(row['unsafe_accept_ratio']),
                fmt_num(row['sla_score']),
            ]
        )

    missing_text = ', '.join(missing) if missing else 'None'

    return f"""# Hierarchical Admission Evidence Audit

Generated from existing experiment artifacts on {summary['generated_at_utc']} UTC. This audit does not run new experiments.

## Normalized SLA Score

The audit uses a lightweight ranking score to compare heterogeneous admission artifacts:

`score = base - 0.25 * wait_fraction - 0.25 * learned_drop_fraction - 1.0 * deadline_drop_fraction - 1.0 * unsafe_accept_ratio`

`base` is `learned_admission_offered_success_rate_mean` when available, otherwise `success_throughput_mean`, otherwise `success_rate_mean`. Queue drop/reject counters are reported as diagnostics only because older protocols count internal candidate churn differently.

Scores are triage signals, not final paper metrics. Compare rows inside the same task configuration and protocol family first.

## Best Row Per Evidence Category

{markdown_table(['Category', 'Best row', 'Success', 'Base', 'Base metric', 'Wait', 'Learned drop', 'Unsafe accept', 'SLA score', 'Source'], best_rows)}

## BA Hard-Stress Hierarchy Snapshot

{markdown_table(['Category', 'Protocol', 'Method', 'Success', 'Success throughput', 'Wait', 'Deadline fail', 'Shield override', 'SLA score'], hard_rows)}

## Current Learned Admission Diagnostics

{markdown_table(['Topology', 'Protocol', 'Method', 'Success', 'Offered success', 'Wait', 'Learned drop', 'Admission deadline expired', 'Unsafe accept', 'SLA score'], learned_table)}

## Claim Readiness

- Current evidence supports a systems claim: high-load temporal scarcity is not solved by routing alone, and queue/admission can change the dominant failure mode.
- The current EDF wait-budget queue is a strong rule baseline and should be treated as an upper-bound style systems baseline, not as the main novelty.
- Current learned admission is not claim-ready: the best rows still trade success for high waiting, dropping, or unsafe acceptance, and the cross-topology protocol is too small for a top-journal claim.
- The risk shield remains a routing-safety layer; in the hierarchical setting its clean role is to correct rare unsafe route choices after admission has handled temporal feasibility.

## P0 Experimental Gate For A Top-Journal Admission Claim

1. Evaluate all admission methods under the same offered-arrival trace, not only accepted-task accounting.
2. Compare against no-wait routing, FIFO queue, EDF queue, slack queue, EDF wait-budget sweep, oracle admission, learned admission, and learned admission + risk shield.
3. Require learned admission to match EDF wait5 success within about 1 percentage point while reducing wait cost, drop cost, or unsafe acceptance under the same trace.
4. Report offered success rate, accepted success rate, success throughput, wait fraction, drop fraction, deadline-expired fraction, unsafe-accept ratio, shield override ratio, and runtime per task.
5. Repeat on real, Waxman, and BA topologies, then add unseen-topology transfer before making a generalization claim.

## Executable Protocol

The follow-up executable matrix is generated by `shieldroute/tools/analysis/hierarchical_admission_protocol.py` and documented in `shieldroute/docs/maintenance/HIERARCHICAL_ADMISSION_P0_PROTOCOL.md`.

## Missing Sources

{missing_text}
"""


def build_summary(rows, missing):
    best = best_by_category(rows)
    readiness = {
        'systems_high_load_queue_claim': 'supported by existing BA hard-stress queue evidence',
        'learned_admission_innovation_claim': 'not ready; current rows are diagnostic and do not dominate rule queues',
        'next_gate': (
            'same offered-arrival traces across topologies with oracle/rule/learned admission baselines '
            'and explicit wait/drop/unsafe constraints'
        ),
    }
    return {
        'generated_at_utc': datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        'inputs_scanned': len(SOURCE_SPECS),
        'missing_sources': missing,
        'row_count': len(rows),
        'sla_weights': SLA_WEIGHTS,
        'category_stats': category_stats(rows),
        'best_by_category': {
            category: {key: row.get(key, '') for key in FIELDNAMES}
            for category, row in sorted(best.items())
        },
        'readiness': readiness,
        'outputs': {
            'csv': str(CSV_OUT.relative_to(ROOT)),
            'json': str(JSON_OUT.relative_to(ROOT)),
            'markdown': str(MD_OUT.relative_to(ROOT)),
        },
    }


def main():
    rows, missing = load_rows()
    summary = build_summary(rows, missing)
    write_csv(CSV_OUT, rows, FIELDNAMES)
    write_json(JSON_OUT, summary)
    write_text(MD_OUT, build_markdown(rows, missing, summary))
    print(f'wrote {CSV_OUT}')
    print(f'wrote {JSON_OUT}')
    print(f'wrote {MD_OUT}')
    print(f'rows={len(rows)} missing={len(missing)}')


if __name__ == '__main__':
    main()
