import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
import torch


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
MACRO_ROOT = os.path.abspath(os.path.join(THIS_DIR, '../..'))
sys.path.insert(0, MACRO_ROOT)

from canonical_eval import (  # noqa: E402
    EvalArgs,
    load_policy,
    load_yaml,
    parse_config_overrides,
    parse_policy_spec,
    resolve_path,
    run_eval,
    scalar_metrics,
)
from net_env.cpn_env import CPNEnv  # noqa: E402
from tools.analysis.pressure_sweep_eval import (  # noqa: E402
    make_train_config,
    pressure_label,
    scale_task_config,
)
from tools.policy.risk_shield import (  # noqa: E402
    load_risk_model,
    load_threshold_by_topology,
    parse_threshold_by_topology,
    run_eval_with_shield,
)


def mean_ci(values):
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return float(np.mean(arr)), float(1.96 * std / math.sqrt(arr.size)) if arr.size > 1 else 0.0


def summarize_runs(runs):
    grouped = defaultdict(list)
    task_counts = defaultdict(int)
    fail_reasons = defaultdict(lambda: defaultdict(int))
    for run in runs:
        key = (
            run['pressure_dimension'],
            run['pressure_level'],
            run['topology'],
            run['method'],
        )
        grouped[key].append(run)
        task_counts[key] += int(run['metrics'].get('num_tasks', 0))
        for reason, count in run['metrics'].get('fail_reasons', {}).items():
            fail_reasons[key][reason] += int(count)

    rows = []
    for key, group in sorted(grouped.items()):
        dimension, level, topology, method = key
        scalar_rows = [scalar_metrics(item['metrics']) for item in group]
        shield_entries = [item['metrics'].get('learned_risk_shield', {}) for item in group]
        row = {
            'pressure_dimension': dimension,
            'pressure_level': level,
            'pressure_label': pressure_label(dimension, level),
            'topology': topology,
            'method': method,
            'num_runs': len(group),
            'num_tasks': task_counts[key],
            'fail_reasons': dict(sorted(fail_reasons[key].items())),
        }
        for metric in [
            'success_rate',
            'success_throughput',
            'completion_time',
            'tx_delay',
            'compute_delay',
            'max_link_util',
            'max_node_util',
            'load_imbalance',
            'admission_rejects_per_task',
        ]:
            mean, ci95 = mean_ci([item.get(metric, 0.0) for item in scalar_rows])
            row[f'{metric}_mean'] = mean
            row[f'{metric}_ci95'] = ci95
        row['shield_override_ratio_mean'], row['shield_override_ratio_ci95'] = mean_ci([
            item.get('override_ratio_per_query', 0.0) for item in shield_entries
        ])
        row['shield_selected_recall_mean'], row['shield_selected_recall_ci95'] = mean_ci([
            item.get('selected_action_risk_recall', 0.0) for item in shield_entries
        ])
        row['shield_selected_fpr_mean'], row['shield_selected_fpr_ci95'] = mean_ci([
            item.get('selected_action_risk_fpr', 0.0) for item in shield_entries
        ])
        rows.append(row)
    return rows


def write_summary_csv(path, rows):
    if path is None:
        return
    output = resolve_path(path)
    output_dir = os.path.dirname(output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    fields = [
        'pressure_dimension',
        'pressure_level',
        'pressure_label',
        'topology',
        'method',
        'num_runs',
        'num_tasks',
        'success_rate_mean',
        'success_rate_ci95',
        'success_throughput_mean',
        'success_throughput_ci95',
        'completion_time_mean',
        'completion_time_ci95',
        'tx_delay_mean',
        'compute_delay_mean',
        'max_link_util_mean',
        'max_node_util_mean',
        'load_imbalance_mean',
        'admission_rejects_per_task_mean',
        'shield_override_ratio_mean',
        'shield_override_ratio_ci95',
        'shield_selected_recall_mean',
        'shield_selected_fpr_mean',
        'fail_reasons',
    ]
    with open(output, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                **{field: row.get(field) for field in fields if field != 'fail_reasons'},
                'fail_reasons': json.dumps(row.get('fail_reasons', {}), sort_keys=True),
            })
    print(f'Saved pressure summary CSV to {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description='Pressure sweep with heuristics, QNN policy, and risk shield.')
    parser.add_argument('--topos', nargs='+', required=True)
    parser.add_argument('--task-config', default='shieldroute/configs/cpn_task_standard.yaml')
    parser.add_argument('--train-config', default='shieldroute/configs/cpn_train_bc_finetune_reward_v2_no_wait.yaml')
    parser.add_argument('--pressure-dimension', default='mixed', choices=['duration', 'bandwidth', 'compute', 'data', 'deadline', 'mixed'])
    parser.add_argument('--levels', nargs='+', type=float, default=[1.0, 1.5, 2.0])
    parser.add_argument('--methods', nargs='+', default=['sp_node', 'wp_node', 'safe_node'])
    parser.add_argument('--policy', required=True)
    parser.add_argument('--risk-model', required=True)
    parser.add_argument('--threshold', type=float, default=None)
    parser.add_argument('--threshold-by-topology', default=None)
    parser.add_argument('--threshold-json', default=None)
    parser.add_argument('--fallback-mode', choices=['min_risk', 'risk_viability', 'viability_first'], default='min_risk')
    parser.add_argument('--fallback-risk-margin', type=float, default=0.02)
    parser.add_argument(
        '--skip-risk-audit-labels',
        action='store_true',
        help='Skip selected/candidate risk-label diagnostics and use the faster deployment-style shield path.',
    )
    parser.add_argument('--train-config-override', action='append', default=[])
    parser.add_argument('--num-tasks', type=int, default=300)
    parser.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3])
    parser.add_argument('--compute-config', default=None)
    parser.add_argument('--output', default='shieldroute/analysis/effect_validation/final_pressure_sweep_with_shield.json')
    parser.add_argument('--summary-csv', default='shieldroute/analysis/effect_validation/final_pressure_sweep_with_shield.csv')
    args = parser.parse_args()

    os.environ.setdefault('MPLCONFIGDIR', '/tmp/macro_matplotlib')
    device = torch.device('cpu')
    base_task_cfg = load_yaml(args.task_config)
    base_train_cfg = load_yaml(args.train_config)
    train_overrides = parse_config_overrides(args.train_config_override)
    policy_spec = parse_policy_spec(args.policy)
    risk_model, saved_threshold = load_risk_model(args.risk_model)
    default_threshold = float(args.threshold if args.threshold is not None else saved_threshold)
    threshold_by_topology = parse_threshold_by_topology(args.threshold_by_topology)
    threshold_by_topology.update(load_threshold_by_topology(args.threshold_json))

    runs = []
    for level in args.levels:
        task_cfg = scale_task_config(base_task_cfg, args.pressure_dimension, level)
        train_cfg = make_train_config(base_train_cfg, args.pressure_dimension, level, train_overrides)
        for topo in args.topos:
            for seed in args.seeds:
                for method in args.methods:
                    eval_args = EvalArgs(topo, seed, method, train_cfg, args.compute_config)
                    env = CPNEnv(eval_args, task_cfg, train_cfg, eval_args.compute_config)
                    env_meta = env.setup(topo)
                    normalized_method = env_meta['benchmark_mode']
                    metrics = run_eval(env, None, args.num_tasks, device)
                    runs.append({
                        'pressure_dimension': args.pressure_dimension,
                        'pressure_level': float(level),
                        'topology': topo,
                        'seed': int(seed),
                        'method': normalized_method,
                        'raw_method': method,
                        'metrics': metrics,
                    })
                    print(
                        f"{pressure_label(args.pressure_dimension, level)} {topo} {normalized_method} "
                        f"seed={seed}: SR={metrics['scheduling_success_rate'] * 100:.2f}% "
                        f"MLU={metrics['max_link_util']:.4f}",
                        flush=True,
                    )

                eval_args = EvalArgs(topo, seed, 'none', train_cfg, args.compute_config, policy_spec['use_gat'], policy_spec['gat_layers'])
                env = CPNEnv(eval_args, task_cfg, train_cfg, eval_args.compute_config)
                env_meta = env.setup(topo)
                policy, load_info = load_policy(policy_spec, env_meta, device)
                metrics = run_eval(env, policy, args.num_tasks, device)
                runs.append({
                    'pressure_dimension': args.pressure_dimension,
                    'pressure_level': float(level),
                    'topology': topo,
                    'seed': int(seed),
                    'method': policy_spec['name'],
                    'raw_method': 'policy',
                    'policy': load_info,
                    'metrics': metrics,
                })
                print(
                    f"{pressure_label(args.pressure_dimension, level)} {topo} {policy_spec['name']} "
                    f"seed={seed}: SR={metrics['scheduling_success_rate'] * 100:.2f}% "
                    f"MLU={metrics['max_link_util']:.4f}",
                    flush=True,
                )

                threshold = float(threshold_by_topology.get(topo, default_threshold))
                eval_args = EvalArgs(topo, seed, 'none', train_cfg, args.compute_config, policy_spec['use_gat'], policy_spec['gat_layers'])
                env = CPNEnv(eval_args, task_cfg, train_cfg, eval_args.compute_config)
                env_meta = env.setup(topo)
                env._risk_fallback_mode = str(args.fallback_mode)
                env._risk_fallback_margin = float(args.fallback_risk_margin)
                policy, load_info = load_policy(policy_spec, env_meta, device)
                metrics = run_eval_with_shield(
                    env,
                    policy,
                    risk_model,
                    threshold,
                    args.num_tasks,
                    device,
                    audit_risk_labels=not bool(args.skip_risk_audit_labels),
                )
                method = f"{policy_spec['name']}_risk_shield"
                shield = metrics['learned_risk_shield']
                runs.append({
                    'pressure_dimension': args.pressure_dimension,
                    'pressure_level': float(level),
                    'topology': topo,
                    'seed': int(seed),
                    'method': method,
                    'raw_method': 'risk_shield',
                    'policy': load_info,
                    'threshold': threshold,
                    'metrics': metrics,
                })
                print(
                    f"{pressure_label(args.pressure_dimension, level)} {topo} {method} "
                    f"seed={seed}: SR={metrics['scheduling_success_rate'] * 100:.2f}% "
                    f"override={shield['override_ratio_per_query'] * 100:.2f}%",
                    flush=True,
                )

    summary = summarize_runs(runs)
    output = resolve_path(args.output)
    output_dir = os.path.dirname(output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output, 'w') as f:
        json.dump({'config': vars(args), 'runs': runs, 'summary': summary}, f, indent=2)
    print(f'Saved pressure sweep JSON to {output}', flush=True)
    write_summary_csv(args.summary_csv, summary)


if __name__ == '__main__':
    main()
