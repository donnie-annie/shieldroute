import argparse
import csv
import json
import os
import random
from collections import Counter, defaultdict


def load_json(path):
    with open(path, 'r') as f:
        return json.load(f)


def run_metric(run, key, default=0.0):
    metrics = run.get('metrics', {})
    if key == 'success_rate':
        return float(metrics.get('scheduling_success_rate', metrics.get('success_rate', default)))
    return float(metrics.get(key, default))


def index_runs(payload, method):
    indexed = {}
    for run in payload.get('runs', []):
        if run.get('method') != method:
            continue
        indexed[(run.get('topology'), int(run.get('seed')))] = run
    return indexed


def merge_fail_reasons(runs):
    counter = Counter()
    for run in runs:
        counter.update(run.get('metrics', {}).get('fail_reasons', {}) or {})
    return dict(sorted(counter.items()))


def percentile(values, q):
    if not values:
        return 0.0
    values = sorted(values)
    if len(values) == 1:
        return values[0]
    pos = (len(values) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    frac = pos - lo
    return values[lo] * (1.0 - frac) + values[hi] * frac


def bootstrap_mean_ci(values, samples, seed):
    if not values:
        return 0.0, 0.0, 0.0, 1.0, 0.0
    rng = random.Random(seed)
    boot = []
    n = len(values)
    for _ in range(samples):
        draw = [values[rng.randrange(n)] for _ in range(n)]
        boot.append(sum(draw) / float(n))
    mean = sum(values) / float(n)
    lo = percentile(boot, 0.025)
    hi = percentile(boot, 0.975)
    p_positive = sum(1 for item in boot if item > 0.0) / float(samples)
    p_two_sided = min(1.0, 2.0 * min(p_positive, 1.0 - p_positive))
    return mean, lo, hi, p_two_sided, p_positive


def classify_effect(ci_low, ci_high):
    if ci_low > 0.0:
        return 'positive_ci'
    if ci_high < 0.0:
        return 'negative_ci'
    return 'inconclusive'


def stable_name_seed(value):
    return sum((idx + 1) * ord(ch) for idx, ch in enumerate(str(value)))


def paired_stats(args):
    base_payload = load_json(args.base_json)
    shield_payload = load_json(args.shield_json)
    base_runs = index_runs(base_payload, args.base_method)
    shield_runs = index_runs(shield_payload, args.shield_method)

    by_topology = defaultdict(list)
    for key in sorted(set(base_runs) & set(shield_runs)):
        topology, seed = key
        base = base_runs[key]
        shield = shield_runs[key]
        base_value = run_metric(base, args.metric)
        shield_value = run_metric(shield, args.metric)
        by_topology[topology].append({
            'seed': seed,
            'base': base_value,
            'shield': shield_value,
            'delta': shield_value - base_value,
            'base_run': base,
            'shield_run': shield,
        })

    output = os.path.abspath(args.output)
    output_dir = os.path.dirname(output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    fields = [
        'topology',
        'metric',
        'paired_runs',
        'base_mean',
        'shield_mean',
        'delta_mean',
        'delta_ci95_low',
        'delta_ci95_high',
        'bootstrap_p_two_sided',
        'bootstrap_p_positive',
        'positive_seed_pairs',
        'negative_seed_pairs',
        'zero_seed_pairs',
        'effect_label',
        'base_fail_reasons',
        'shield_fail_reasons',
    ]
    rows = []
    for topology in sorted(by_topology):
        pairs = sorted(by_topology[topology], key=lambda item: item['seed'])
        deltas = [item['delta'] for item in pairs]
        base_values = [item['base'] for item in pairs]
        shield_values = [item['shield'] for item in pairs]
        mean, lo, hi, p_two, p_pos = bootstrap_mean_ci(
            deltas,
            max(1, int(args.bootstrap_samples)),
            int(args.seed) + stable_name_seed(topology),
        )
        rows.append({
            'topology': topology,
            'metric': args.metric,
            'paired_runs': len(pairs),
            'base_mean': sum(base_values) / float(len(base_values)),
            'shield_mean': sum(shield_values) / float(len(shield_values)),
            'delta_mean': mean,
            'delta_ci95_low': lo,
            'delta_ci95_high': hi,
            'bootstrap_p_two_sided': p_two,
            'bootstrap_p_positive': p_pos,
            'positive_seed_pairs': sum(1 for item in deltas if item > 0.0),
            'negative_seed_pairs': sum(1 for item in deltas if item < 0.0),
            'zero_seed_pairs': sum(1 for item in deltas if item == 0.0),
            'effect_label': classify_effect(lo, hi),
            'base_fail_reasons': json.dumps(
                merge_fail_reasons([item['base_run'] for item in pairs]),
                sort_keys=True,
            ),
            'shield_fail_reasons': json.dumps(
                merge_fail_reasons([item['shield_run'] for item in pairs]),
                sort_keys=True,
            ),
        })

    with open(output, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f'Saved paired formal stats to {output}')
    for row in rows:
        print(
            f"{row['topology']}: delta={row['delta_mean'] * 100.0:+.2f} pp "
            f"CI=[{row['delta_ci95_low'] * 100.0:+.2f}, {row['delta_ci95_high'] * 100.0:+.2f}] pp "
            f"label={row['effect_label']}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base-json', required=True)
    parser.add_argument('--shield-json', required=True)
    parser.add_argument('--base-method', default='dagger30k_pure')
    parser.add_argument('--shield-method', default='dagger30k_pure_risk_shield')
    parser.add_argument('--metric', default='success_rate')
    parser.add_argument('--bootstrap-samples', type=int, default=20000)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument(
        '--output',
        default='shieldroute/analysis/effect_validation/formal_paired_stats.csv',
    )
    args = parser.parse_args()
    paired_stats(args)


if __name__ == '__main__':
    main()
