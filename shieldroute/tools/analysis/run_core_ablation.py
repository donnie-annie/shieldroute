import argparse
import csv
import json
import os
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
PYTHON = sys.executable
EV = ROOT / 'macro' / 'analysis' / 'effect_validation'
OUT_ROOT = EV / 'core_ablation'
PAPER_TABLES = ROOT / 'macro' / 'docs' / 'paper_package' / 'tables'

TOPOS = [
    'Abi',
    'GEA',
    'DialtelecomCz',
    'Waxman_CloudEdge_300',
    'Labyrinth_CloudEdge_500',
    'BA_CloudEdge_1000',
]
FULL_CONFIG = 'shieldroute/configs/cpn_train_bc_finetune_reward_v2_no_wait.yaml'
BASIC_CONFIG = 'shieldroute/configs/cpn_train_bc_finetune_reward_v2_no_wait_basic_context.yaml'
TASK_CONFIG = 'shieldroute/configs/cpn_task_standard.yaml'
FULL_POLICY = 'shieldroute/model/effect_pilot_dagger_weighted_mistake_130k_balanced_no_wait'
FULL_RISK = 'shieldroute/model/risk_shield_policy_nearmiss_mixed_policy_context/risk_shield.pt'
NO_NEARMISS_RISK = 'shieldroute/model/risk_shield_policy_context_tail_weighted/risk_shield.pt'
BASIC_MODEL_ROOT = 'shieldroute/model/core_ablation_no_feasibility_context'
BASIC_POLICY = f'{BASIC_MODEL_ROOT}/130k'
BASIC_RISK = f'{BASIC_MODEL_ROOT}/risk_shield/risk_shield.pt'

PROFILES = {
    'dev': {
        'eval_tasks': 100,
        'eval_seeds': [1, 2],
        'calibration_tasks': 100,
        'calibration_seeds': [21, 22],
        'bootstrap_samples': 5000,
    },
    'formal': {
        'eval_tasks': 1000,
        'eval_seeds': [1, 2, 3, 4, 5],
        'calibration_tasks': 500,
        'calibration_seeds': [21, 22, 23, 24, 25],
        'bootstrap_samples': 20000,
    },
}

LOADS = {
    'standard': [],
    'heavy': ['compute_capacity_scale=0.7', 'link_capacity_scale=0.7'],
}

VARIANT_LABELS = {
    'full': 'ShieldRoute',
    'no_shield': 'w/o Risk Shield',
    'no_nearmiss': 'w/o Near-Miss Mining',
    'no_feasibility': 'w/o Feasibility Context',
    'no_calibration': 'Fixed Threshold (0.95)',
}


def path(value):
    return ROOT / value


def run(command, expected=None, force=False):
    if expected is not None and Path(expected).exists() and not force:
        print(f'[resume] keep {Path(expected).relative_to(ROOT)}', flush=True)
        return
    print('[run] ' + ' '.join(map(str, command)), flush=True)
    env = dict(os.environ)
    env.setdefault('MPLCONFIGDIR', '/tmp/macro_matplotlib')
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def add_overrides(command, load_name):
    for override in LOADS[load_name]:
        command.extend(['--train-config-override', override])


def prepare_basic_policy(force=False):
    stages = [
        {
            'name': '30k',
            'tasks': 30000,
            'weights': ['4', '2', '1.5', '1'],
            'student_prob': '0.7',
            'load': None,
        },
        {
            'name': '90k',
            'tasks': 60000,
            'weights': ['4', '2', '3', '1'],
            'student_prob': '0.75',
            'load': f'{BASIC_MODEL_ROOT}/30k',
        },
        {
            'name': '130k',
            'tasks': 40000,
            'weights': ['5', '2', '2.5', '1'],
            'student_prob': '0.75',
            'load': f'{BASIC_MODEL_ROOT}/90k',
        },
    ]
    train_topos = ['Abi', 'GEA', 'DialtelecomCz', 'Waxman_MEC_150']
    for stage in stages:
        output_dir = path(f"{BASIC_MODEL_ROOT}/{stage['name']}")
        metrics = OUT_ROOT / 'training' / f"basic_policy_{stage['name']}.json"
        command = [
            PYTHON,
            'shieldroute/tools/policy/behavior_clone.py',
            '--topos',
            *train_topos,
            '--task-config',
            TASK_CONFIG,
            '--train-config',
            BASIC_CONFIG,
            '--teacher',
            'safe_node',
            '--num-tasks',
            str(stage['tasks']),
            '--batch-size',
            '64',
            '--lr',
            '1e-4',
            '--task-seed',
            '1',
            '--rollin-policy',
            'mixed',
            '--student-rollin-prob',
            stage['student_prob'],
            '--topo-weights',
            *stage['weights'],
            '--teacher-loss-mask-mode',
            'all',
            '--mistake-loss-weight',
            '3',
            '--model-save-path',
            str(output_dir),
            '--save-metrics-json',
            str(metrics),
        ]
        if stage['load']:
            command.extend(['--model-load-path', stage['load']])
        run(command, output_dir / 'macro_policy.pth', force)


def prepare_basic_shield(force=False):
    data_dir = OUT_ROOT / 'training'
    tail_dataset = data_dir / 'basic_tail_weighted_dataset.pt'
    near_dataset = data_dir / 'basic_nearmiss_dataset.pt'
    merged_dataset = data_dir / 'basic_nearmiss_mixed_dataset.pt'
    model_output = path(BASIC_RISK)
    policy_spec = f'name=basic_context,path={BASIC_POLICY},use_gat=true,gat_layers=2'

    tail_command = [
        PYTHON,
        'shieldroute/tools/policy/risk_shield.py',
        'collect',
        '--topos',
        *TOPOS,
        '--task-config',
        TASK_CONFIG,
        '--train-config',
        BASIC_CONFIG,
        '--policy',
        policy_spec,
        '--num-tasks',
        '1000',
        '--seeds',
        '51',
        '52',
        '--include-context',
        '--include-policy-context',
        '--selected-positive-weight',
        '40',
        '--output',
        str(tail_dataset),
    ]
    run(tail_command, tail_dataset, force)

    near_command = [
        PYTHON,
        'shieldroute/tools/policy/risk_shield.py',
        'collect',
        '--topos',
        'BA_CloudEdge_1000',
        '--task-config',
        TASK_CONFIG,
        '--train-config',
        BASIC_CONFIG,
        '--policy',
        policy_spec,
        '--policy-stochastic',
        '--num-tasks',
        '1000',
        '--seeds',
        '75',
        '76',
        '--include-context',
        '--include-policy-context',
        '--selected-positive-weight',
        '20',
        '--output',
        str(near_dataset),
    ]
    run(near_command, near_dataset, force)

    merge_command = [
        PYTHON,
        'shieldroute/tools/policy/risk_shield.py',
        'merge',
        '--datasets',
        str(tail_dataset),
        str(near_dataset),
        '--dataset-weights',
        '1.0,0.3',
        '--output',
        str(merged_dataset),
    ]
    run(merge_command, merged_dataset, force)

    train_command = [
        PYTHON,
        'shieldroute/tools/policy/risk_shield.py',
        'train',
        '--dataset',
        str(merged_dataset),
        '--output',
        str(model_output),
        '--hidden-dim',
        '96',
        '--epochs',
        '8',
        '--batch-size',
        '512',
        '--lr',
        '1e-3',
        '--weight-decay',
        '1e-4',
        '--seed',
        '7',
    ]
    run(train_command, model_output, force)


def calibrate_variant(profile_name, load_name, variant, force=False):
    profile = PROFILES[profile_name]
    output_dir = OUT_ROOT / profile_name / load_name / 'calibration'
    audit_json = output_dir / f'{variant}_audit.json'
    audit_csv = output_dir / f'{variant}_audit.csv'
    raw_scores = output_dir / f'{variant}_raw_scores.csv'
    thresholds_json = output_dir / f'{variant}_conformal_thresholds.json'
    thresholds_csv = output_dir / f'{variant}_conformal_thresholds.csv'

    if variant == 'full':
        policy_path, train_config, risk_model = FULL_POLICY, FULL_CONFIG, FULL_RISK
    elif variant == 'no_nearmiss':
        policy_path, train_config, risk_model = FULL_POLICY, FULL_CONFIG, NO_NEARMISS_RISK
    elif variant == 'no_feasibility':
        policy_path, train_config, risk_model = BASIC_POLICY, BASIC_CONFIG, BASIC_RISK
    else:
        raise ValueError(f'Unsupported calibrated variant: {variant}')

    policy_spec = f'name={variant},path={policy_path},use_gat=true,gat_layers=2'
    audit_command = [
        PYTHON,
        'shieldroute/tools/policy/risk_shield.py',
        'audit',
        '--topos',
        *TOPOS,
        '--task-config',
        TASK_CONFIG,
        '--train-config',
        train_config,
        '--policy',
        policy_spec,
        '--risk-model',
        risk_model,
        '--num-tasks',
        str(profile['calibration_tasks']),
        '--seeds',
        *map(str, profile['calibration_seeds']),
        '--threshold-grid',
        '0.05,0.10,0.20,0.35,0.50,0.65,0.80,0.90,0.95,0.99',
        '--include-saved-threshold',
        '--target-recall',
        '0.95',
        '--max-fpr',
        '0.05',
        '--raw-score-output',
        str(raw_scores),
        '--output',
        str(audit_json),
        '--summary-csv',
        str(audit_csv),
    ]
    add_overrides(audit_command, load_name)
    run(audit_command, raw_scores, force)

    conformal_command = [
        PYTHON,
        'shieldroute/tools/policy/risk_shield.py',
        'conformal-thresholds',
        '--raw-score-csv',
        str(raw_scores),
        '--target-recall',
        '0.95',
        '--max-fpr',
        '0.05',
        '--min-positive-count',
        '20',
        '--weak-evidence-threshold',
        '0.95',
        '--output-json',
        str(thresholds_json),
        '--output-csv',
        str(thresholds_csv),
    ]
    run(conformal_command, thresholds_json, force)
    return thresholds_json


def eval_no_shield(profile_name, load_name, force=False):
    profile = PROFILES[profile_name]
    output_dir = OUT_ROOT / profile_name / load_name
    output_json = output_dir / 'no_shield.json'
    output_csv = output_dir / 'no_shield.csv'
    command = [
        PYTHON,
        'shieldroute/canonical_eval.py',
        '--topos',
        *TOPOS,
        '--task-configs',
        TASK_CONFIG,
        '--train-config',
        FULL_CONFIG,
        '--skip-methods',
        '--policy',
        f'name=no_shield,path={FULL_POLICY},use_gat=true,gat_layers=2',
        '--num-tasks',
        str(profile['eval_tasks']),
        '--seeds',
        *map(str, profile['eval_seeds']),
        '--output',
        str(output_json),
        '--summary-csv',
        str(output_csv),
    ]
    add_overrides(command, load_name)
    run(command, output_json, force)


def eval_shield_variant(profile_name, load_name, variant, threshold_json=None, force=False):
    profile = PROFILES[profile_name]
    output_dir = OUT_ROOT / profile_name / load_name
    output_json = output_dir / f'{variant}.json'
    output_csv = output_dir / f'{variant}.csv'
    if variant in ('full', 'no_calibration', 'no_nearmiss'):
        policy_path, train_config = FULL_POLICY, FULL_CONFIG
    elif variant == 'no_feasibility':
        policy_path, train_config = BASIC_POLICY, BASIC_CONFIG
    else:
        raise ValueError(f'Unsupported shield variant: {variant}')
    risk_model = {
        'full': FULL_RISK,
        'no_calibration': FULL_RISK,
        'no_nearmiss': NO_NEARMISS_RISK,
        'no_feasibility': BASIC_RISK,
    }[variant]
    command = [
        PYTHON,
        'shieldroute/tools/policy/risk_shield.py',
        'eval',
        '--topos',
        *TOPOS,
        '--task-config',
        TASK_CONFIG,
        '--train-config',
        train_config,
        '--policy',
        f'name={variant},path={policy_path},use_gat=true,gat_layers=2',
        '--risk-model',
        risk_model,
        '--num-tasks',
        str(profile['eval_tasks']),
        '--seeds',
        *map(str, profile['eval_seeds']),
        '--fallback-mode',
        'risk_viability',
        '--output',
        str(output_json),
        '--summary-csv',
        str(output_csv),
    ]
    if variant == 'no_calibration':
        command.extend(['--threshold', '0.95'])
    elif threshold_json is not None:
        command.extend(['--threshold-json', str(threshold_json)])
    add_overrides(command, load_name)
    run(command, output_json, force)


def load_runs(output_dir, variant):
    with (output_dir / f'{variant}.json').open() as handle:
        payload = json.load(handle)
    return payload['runs']


def metric(run, key):
    metrics = run['metrics']
    if key == 'success_rate':
        return float(metrics['scheduling_success_rate'])
    if key.startswith('shield_'):
        return float(metrics.get('learned_risk_shield', {}).get(key[7:], 0.0))
    return float(metrics.get(key, 0.0))


def percentile(values, q):
    values = sorted(values)
    if len(values) == 1:
        return values[0]
    position = (len(values) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    fraction = position - lower
    return values[lower] * (1.0 - fraction) + values[upper] * fraction


def paired_bootstrap(values, samples, seed):
    rng = random.Random(seed)
    n = len(values)
    draws = [sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(samples)]
    positive = sum(value >= 0.0 for value in draws)
    negative = sum(value <= 0.0 for value in draws)
    p_value = min(1.0, 2.0 * min(positive, negative) / samples)
    p_value = max(p_value, 1.0 / samples)
    return (
        sum(values) / n,
        percentile(draws, 0.025),
        percentile(draws, 0.975),
        p_value,
    )


def add_holm_adjustment(rows):
    families = defaultdict(list)
    for index, row in enumerate(rows):
        families[(row['load'], row['removed_component'])].append(index)

    for indexes in families.values():
        ordered = sorted(indexes, key=lambda index: rows[index]['bootstrap_p_two_sided'])
        running_max = 0.0
        family_size = len(ordered)
        for rank, index in enumerate(ordered):
            adjusted = min(
                1.0,
                (family_size - rank) * rows[index]['bootstrap_p_two_sided'],
            )
            running_max = max(running_max, adjusted)
            rows[index]['holm_p_adjusted'] = running_max


def write_csv(output, rows, fields):
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(profile_name, selected_loads):
    profile = PROFILES[profile_name]
    all_rows = []
    detail_rows = []
    stats_rows = []
    variants = list(VARIANT_LABELS)
    for load_name in selected_loads:
        output_dir = OUT_ROOT / profile_name / load_name
        indexed = {}
        for variant in variants:
            for run_item in load_runs(output_dir, variant):
                indexed[(variant, run_item['topology'], int(run_item['seed']))] = run_item

        for topo in TOPOS:
            row = {'load': load_name, 'topology': topo}
            for variant in variants:
                values = [
                    metric(indexed[(variant, topo, seed)], 'success_rate')
                    for seed in profile['eval_seeds']
                ]
                row[variant] = sum(values) / len(values)
            all_rows.append(row)

            for variant in variants[1:]:
                deltas = [
                    metric(indexed[('full', topo, seed)], 'success_rate')
                    - metric(indexed[(variant, topo, seed)], 'success_rate')
                    for seed in profile['eval_seeds']
                ]
                mean, low, high, p_value = paired_bootstrap(
                    deltas,
                    profile['bootstrap_samples'],
                    1701 + sum(map(ord, load_name + topo + variant)),
                )
                stats_rows.append({
                    'load': load_name,
                    'topology': topo,
                    'removed_component': variant,
                    'paired_runs': len(deltas),
                    'full_minus_ablation_mean': mean,
                    'ci95_low': low,
                    'ci95_high': high,
                    'bootstrap_p_two_sided': p_value,
                    'effect': 'positive' if low > 0 else ('negative' if high < 0 else 'inconclusive'),
                })

        detail_topology = 'Labyrinth_CloudEdge_500'
        for variant in variants:
            runs = [indexed[(variant, detail_topology, seed)] for seed in profile['eval_seeds']]
            detail_rows.append({
                'load': load_name,
                'topology': detail_topology,
                'variant': variant,
                'success_rate': sum(metric(item, 'success_rate') for item in runs) / len(runs),
                'completion_time': sum(metric(item, 'completion_time') for item in runs) / len(runs),
                'override_rate': sum(metric(item, 'shield_override_ratio_per_query') for item in runs) / len(runs),
                'risk_recall': sum(metric(item, 'shield_selected_action_risk_recall') for item in runs) / len(runs),
                'risk_fpr': sum(metric(item, 'shield_selected_action_risk_fpr') for item in runs) / len(runs),
                'risk_ece': sum(metric(item, 'shield_selected_action_risk_ece') for item in runs) / len(runs),
            })

    add_holm_adjustment(stats_rows)
    summary_dir = OUT_ROOT / profile_name / 'summary'
    write_csv(
        summary_dir / 'core_ablation_success.csv',
        all_rows,
        ['load', 'topology', *variants],
    )
    write_csv(
        summary_dir / 'core_ablation_paired_stats.csv',
        stats_rows,
        [
            'load', 'topology', 'removed_component', 'paired_runs',
            'full_minus_ablation_mean', 'ci95_low', 'ci95_high',
            'bootstrap_p_two_sided', 'holm_p_adjusted', 'effect',
        ],
    )
    write_csv(
        summary_dir / 'core_ablation_labyrinth_detail.csv',
        detail_rows,
        [
            'load', 'topology', 'variant', 'success_rate', 'completion_time',
            'override_rate', 'risk_recall', 'risk_fpr', 'risk_ece',
        ],
    )
    write_latex_tables(summary_dir, all_rows, detail_rows, profile_name)
    print(f'[done] summaries written to {summary_dir.relative_to(ROOT)}', flush=True)


def write_latex_tables(summary_dir, success_rows, detail_rows, profile_name):
    main_lines = [
        r'\begin{table*}[t]',
        r'\centering',
        r'\small',
        r'\caption{Core component ablation of ShieldRoute. Values are task success rates (\%).}',
        r'\label{tab:core_component_ablation}',
        r'\begin{tabular}{llrrrrr}',
        r'\toprule',
        r'Load & Topology & Full & w/o shield & w/o near-miss & w/o feasibility & fixed $\tau{=}0.95$ \\',
        r'\midrule',
    ]
    for row in success_rows:
        values = [100.0 * row[key] for key in VARIANT_LABELS]
        best = max(values)
        cells = [
            rf'\textbf{{{value:.2f}}}' if abs(value - best) < 1e-9 else f'{value:.2f}'
            for value in values
        ]
        main_lines.append(
            f"{row['load'].title()} & {row['topology'].replace('_', '-')} & "
            + ' & '.join(cells)
            + r' \\'
        )
    main_lines.extend([
        r'\bottomrule',
        r'\end{tabular}',
        rf'\footnotesize{{Protocol: {profile_name}; matched seeds and task streams within each load. Bold indicates the best row value.}}',
        r'\end{table*}',
    ])
    main_text = '\n'.join(main_lines) + '\n'
    (summary_dir / 'core_ablation_success.tex').write_text(main_text)

    detail_lines = [
        r'\begin{table}[t]',
        r'\centering',
        r'\small',
        r'\caption{Mechanism-level ablation on Labyrinth-CloudEdge under heavy load.}',
        r'\label{tab:core_ablation_labyrinth_detail}',
        r'\begin{tabular}{lrrrrr}',
        r'\toprule',
        r'Variant & SR (\%) & Override (\%) & Recall (\%) & FPR (\%) & ECE \\',
        r'\midrule',
    ]
    for row in detail_rows:
        if row['load'] != 'heavy':
            continue
        if row['variant'] == 'no_shield':
            detail_lines.append(
                f"{VARIANT_LABELS[row['variant']]} & {100.0 * row['success_rate']:.2f} & "
                + r'-- & -- & -- & -- \\'
            )
            continue
        detail_lines.append(
            f"{VARIANT_LABELS[row['variant']]} & {100.0 * row['success_rate']:.2f} & "
            f"{100.0 * row['override_rate']:.2f} & {100.0 * row['risk_recall']:.2f} & "
            f"{100.0 * row['risk_fpr']:.2f} & {row['risk_ece']:.4f}" + r' \\'
        )
    detail_lines.extend([r'\bottomrule', r'\end{tabular}', r'\end{table}'])
    detail_text = '\n'.join(detail_lines) + '\n'
    (summary_dir / 'core_ablation_labyrinth_detail.tex').write_text(detail_text)

    PAPER_TABLES.mkdir(parents=True, exist_ok=True)
    (PAPER_TABLES / 'core_ablation_success.tex').write_text(main_text)
    (PAPER_TABLES / 'core_ablation_labyrinth_detail.tex').write_text(detail_text)


def main():
    parser = argparse.ArgumentParser(description='Run the matched ShieldRoute core ablation.')
    parser.add_argument(
        '--phase',
        choices=['prepare-policy', 'prepare-shield', 'calibrate', 'evaluate', 'summarize', 'all'],
        default='all',
    )
    parser.add_argument('--profile', choices=sorted(PROFILES), default='dev')
    parser.add_argument('--loads', nargs='+', choices=sorted(LOADS), default=['standard', 'heavy'])
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()

    if args.phase in ('prepare-policy', 'all'):
        prepare_basic_policy(args.force)
    if args.phase in ('prepare-shield', 'all'):
        prepare_basic_shield(args.force)
    if args.phase in ('calibrate', 'all'):
        for load_name in args.loads:
            for variant in ('full', 'no_nearmiss', 'no_feasibility'):
                calibrate_variant(args.profile, load_name, variant, args.force)
    if args.phase in ('evaluate', 'all'):
        for load_name in args.loads:
            eval_no_shield(args.profile, load_name, args.force)
            for variant in ('full', 'no_nearmiss', 'no_feasibility'):
                threshold_json = (
                    OUT_ROOT / args.profile / load_name / 'calibration'
                    / f'{variant}_conformal_thresholds.json'
                )
                eval_shield_variant(
                    args.profile,
                    load_name,
                    variant,
                    threshold_json,
                    args.force,
                )
            eval_shield_variant(args.profile, load_name, 'no_calibration', None, args.force)
    if args.phase in ('summarize', 'all'):
        summarize(args.profile, args.loads)


if __name__ == '__main__':
    main()
