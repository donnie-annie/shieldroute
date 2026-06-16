import csv
import json
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
MACRO = ROOT / 'macro'
EV = MACRO / 'analysis' / 'effect_validation'
MAINTENANCE_OUT = MACRO / 'analysis' / 'maintenance'
DOC_OUT = MACRO / 'docs' / 'maintenance'

CSV_OUT = MAINTENANCE_OUT / 'hierarchical_admission_hard_load_confirmation.csv'
JSON_OUT = MAINTENANCE_OUT / 'hierarchical_admission_hard_load_confirmation.json'
MD_OUT = DOC_OUT / 'HIERARCHICAL_ADMISSION_HARD_LOAD_CONFIRMATION.md'

RUN_SPECS = [
    {
        'scenario': 'BA hard no-wait',
        'topology': 'BA_MEC_300',
        'admission_mode': 'no_wait',
        'file': 'hierarchical_admission_p0_hard_ba_no_wait_200x2.csv',
        'workload': 'Abilene+Alibaba pressure trace, c6_b3_d045, time_scale=0.0005',
    },
    {
        'scenario': 'BA hard EDF wait5',
        'topology': 'BA_MEC_300',
        'admission_mode': 'edf_wait5',
        'file': 'hierarchical_admission_p0_hard_ba_queue_edf_wait5_200x2.csv',
        'workload': 'Abilene+Alibaba pressure trace, c6_b3_d045, time_scale=0.0005',
    },
    {
        'scenario': 'Waxman hard no-wait',
        'topology': 'Waxman_MEC_300',
        'admission_mode': 'no_wait',
        'file': 'hierarchical_admission_p0_hard_waxman_no_wait_200x2.csv',
        'workload': 'GEANT+Alibaba pressure trace, c6_b3_d045, time_scale=0.0005',
    },
    {
        'scenario': 'Waxman hard EDF wait5',
        'topology': 'Waxman_MEC_300',
        'admission_mode': 'edf_wait5',
        'file': 'hierarchical_admission_p0_hard_waxman_queue_edf_wait5_200x2.csv',
        'workload': 'GEANT+Alibaba pressure trace, c6_b3_d045, time_scale=0.0005',
    },
]

FIELDNAMES = [
    'scenario',
    'admission_mode',
    'workload',
    'task_config',
    'topology',
    'method',
    'num_runs',
    'num_tasks',
    'success_rate',
    'success_rate_ci95',
    'success_throughput',
    'task_throughput',
    'completion_time',
    'max_link_util',
    'wait_fraction',
    'wait_time_per_task',
    'queue_avg_len',
    'queue_max_len',
    'queue_drops',
    'queue_timeouts',
    'queue_wait_time_per_task',
    'next_release_delay',
    'fail_reasons',
    'diagnosis',
]


def as_float(row, key, default=0.0):
    value = row.get(key)
    if value in (None, ''):
        return default
    return float(value)


def as_int(row, key, default=0):
    value = row.get(key)
    if value in (None, ''):
        return default
    return int(float(value))


def pct(value):
    return value * 100.0


def fmt_pct(value):
    return f'{pct(value):.2f}%'


def fmt_pp(value):
    sign = '+' if value >= 0 else ''
    return f'{sign}{value * 100.0:.2f} pp'


def load_rows():
    rows = []
    missing = []
    for spec in RUN_SPECS:
        path = EV / spec['file']
        if not path.exists():
            missing.append(str(path.relative_to(ROOT)))
            continue
        with path.open(newline='') as handle:
            for row in csv.DictReader(handle):
                rows.append({
                    'scenario': spec['scenario'],
                    'admission_mode': spec['admission_mode'],
                    'workload': spec['workload'],
                    'task_config': row['task_config'],
                    'topology': row['topology'],
                    'method': row['method'],
                    'num_runs': as_int(row, 'num_runs'),
                    'num_tasks': as_int(row, 'num_tasks'),
                    'success_rate': as_float(row, 'success_rate_mean'),
                    'success_rate_ci95': as_float(row, 'success_rate_ci95'),
                    'success_throughput': as_float(row, 'success_throughput_mean'),
                    'task_throughput': as_float(row, 'task_throughput_mean'),
                    'completion_time': as_float(row, 'completion_time_mean'),
                    'max_link_util': as_float(row, 'max_link_util_mean'),
                    'wait_fraction': as_float(row, 'admission_wait_time_fraction_mean'),
                    'wait_time_per_task': as_float(row, 'admission_wait_time_per_task_mean'),
                    'queue_avg_len': as_float(row, 'admission_queue_avg_len_mean'),
                    'queue_max_len': as_float(row, 'admission_queue_max_len_mean'),
                    'queue_drops': as_float(row, 'admission_queue_drops_per_task_mean'),
                    'queue_timeouts': as_float(row, 'admission_queue_timeouts_per_task_mean'),
                    'queue_wait_time_per_task': as_float(row, 'admission_queue_wait_time_per_task_mean'),
                    'next_release_delay': as_float(row, 'queue_next_release_delay_mean'),
                    'fail_reasons': row.get('fail_reasons', ''),
                    'diagnosis': row.get('diagnosis', ''),
                })
    return rows, missing


def compare_modes(rows):
    indexed = {
        (row['topology'], row['method'], row['admission_mode']): row
        for row in rows
    }
    comparisons = []
    keys = sorted({(row['topology'], row['method']) for row in rows})
    for topology, method in keys:
        no_wait = indexed.get((topology, method, 'no_wait'))
        queue = indexed.get((topology, method, 'edf_wait5'))
        if not no_wait or not queue:
            continue
        comparisons.append({
            'topology': topology,
            'method': method,
            'no_wait_success_rate': no_wait['success_rate'],
            'edf_wait5_success_rate': queue['success_rate'],
            'success_rate_gain': queue['success_rate'] - no_wait['success_rate'],
            'no_wait_success_throughput': no_wait['success_throughput'],
            'edf_wait5_success_throughput': queue['success_throughput'],
            'success_throughput_delta': (
                queue['success_throughput'] - no_wait['success_throughput']
            ),
            'edf_wait5_wait_fraction': queue['wait_fraction'],
            'edf_wait5_queue_drops': queue['queue_drops'],
            'edf_wait5_queue_timeouts': queue['queue_timeouts'],
            'no_wait_fail_reasons': no_wait['fail_reasons'],
            'edf_wait5_fail_reasons': queue['fail_reasons'],
        })
    return comparisons


def write_csv(rows):
    MAINTENANCE_OUT.mkdir(parents=True, exist_ok=True)
    with CSV_OUT.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_json(rows, comparisons, missing):
    payload = {
        'generated_at': datetime.now(timezone.utc).isoformat(),
        'source_files': [spec['file'] for spec in RUN_SPECS],
        'missing_files': missing,
        'rows': rows,
        'comparisons': comparisons,
    }
    MAINTENANCE_OUT.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding='utf-8')


def write_markdown(rows, comparisons, missing):
    DOC_OUT.mkdir(parents=True, exist_ok=True)
    lines = [
        '# Hierarchical Admission Hard-Load Confirmation',
        '',
        f'Generated: {datetime.now(timezone.utc).isoformat()}',
        '',
        '## Scope',
        '',
        (
            'This report summarizes the 200x2 hard-load confirmation runs for BA_MEC_300 '
            'and Waxman_MEC_300. All runs use pressure traces with '
            '`trace_workload.time_scale=0.0005`, `compute_capacity_scale=0.15`, and '
            '`link_capacity_scale=0.3`.'
        ),
        '',
        'The goal is not to replace the final paper-grade 500x5 matrix. The goal is to confirm '
        'whether high-load temporal scarcity separates routing-only baselines from queue-aware '
        'admission before spending larger compute.',
        '',
        '## No-Wait vs EDF Wait5',
        '',
        '| Topology | Method | No-wait SR | EDF wait5 SR | Gain | EDF wait fraction | EDF queue drops | EDF timeouts |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for item in comparisons:
        lines.append(
            '| {topology} | {method} | {no_wait} | {queue} | {gain} | {wait} | {drops:.3f} | {timeouts:.3f} |'.format(
                topology=item['topology'],
                method=item['method'],
                no_wait=fmt_pct(item['no_wait_success_rate']),
                queue=fmt_pct(item['edf_wait5_success_rate']),
                gain=fmt_pp(item['success_rate_gain']),
                wait=fmt_pct(item['edf_wait5_wait_fraction']),
                drops=item['edf_wait5_queue_drops'],
                timeouts=item['edf_wait5_queue_timeouts'],
            )
        )

    lines.extend([
        '',
        '## Raw Method Metrics',
        '',
        '| Scenario | Method | SR | CI95 | Success throughput | MLU | Wait fraction | Queue avg/max | Fail reasons |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---|',
    ])
    for row in sorted(rows, key=lambda item: (item['topology'], item['admission_mode'], item['method'])):
        queue_shape = f"{row['queue_avg_len']:.2f}/{row['queue_max_len']:.0f}"
        fail_reasons = row['fail_reasons'] if row['fail_reasons'] else '{}'
        lines.append(
            '| {scenario} | {method} | {sr} | {ci} | {st:.4f} | {mlu:.4f} | {wait} | {queue} | `{fail}` |'.format(
                scenario=row['scenario'],
                method=row['method'],
                sr=fmt_pct(row['success_rate']),
                ci=fmt_pp(row['success_rate_ci95']),
                st=row['success_throughput'],
                mlu=row['max_link_util'],
                wait=fmt_pct(row['wait_fraction']),
                queue=queue_shape,
                fail=fail_reasons.replace('|', '\\|'),
            )
        )

    lines.extend([
        '',
        '## Interpretation',
        '',
        '- Hard pressure is now strong enough to separate mechanisms. The earlier default expanded traces were near-saturated and should be treated as sanity checks rather than claim-bearing evidence.',
        '- Routing-only no-wait baselines fail under temporal scarcity: BA stays around 89-90% SR, while Waxman drops to roughly 65-68% SR.',
        '- EDF wait5 admission closes most of the gap. SP/safe reach 100% on BA and 99.5% on Waxman in this confirmation matrix.',
        '- The learned QNN policy is not yet the strongest claim under queue-aware hard load. It improves over no-wait, but it trails SP/safe+EDF in the current checkpoint, especially on Waxman.',
        '- The paper should present wait fraction, queue drops/timeouts, and failure reasons alongside success rate. Otherwise EDF admission can look like a free gain when it is actually trading controlled waiting for fewer deadline/path failures.',
        '',
        '## Next Paper-Grade Runs',
        '',
        '- Scale this confirmed hard-load matrix from 200x2 to 500x5.',
        '- Add wait-budget ablation, at least wait0/wait1/wait2/wait5, to show the temporal-control curve.',
        '- Separate learned routing, risk shield, and learned admission. Current evidence supports queue-aware admission more strongly than the existing learned-admission checkpoints.',
    ])

    if missing:
        lines.extend([
            '',
            '## Missing Inputs',
            '',
        ])
        lines.extend(f'- `{item}`' for item in missing)

    MD_OUT.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    rows, missing = load_rows()
    comparisons = compare_modes(rows)
    write_csv(rows)
    write_json(rows, comparisons, missing)
    write_markdown(rows, comparisons, missing)
    print(f'Wrote {CSV_OUT}')
    print(f'Wrote {JSON_OUT}')
    print(f'Wrote {MD_OUT}')
    if missing:
        print('Missing inputs:')
        for item in missing:
            print(f'- {item}')


if __name__ == '__main__':
    main()
