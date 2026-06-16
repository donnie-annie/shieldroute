import argparse
import copy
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
REPO_ROOT = os.path.abspath(os.path.join(MACRO_ROOT, '..'))
sys.path.insert(0, MACRO_ROOT)

from canonical_eval import (  # noqa: E402
    EvalArgs,
    diagnose_summary_row,
    load_policy,
    load_yaml,
    parse_config_overrides,
    parse_policy_spec,
    resolve_path,
    run_eval,
    scalar_metrics,
)
from net_env.cpn_env import CPNEnv  # noqa: E402


RANGE_KEYS = {
    'bandwidth': ['bandwidth_demand'],
    'compute': ['compute_workload', 'min_compute'],
    'data': ['data_size'],
    'deadline': ['deadline'],
}


def scale_range(value, multiplier):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f'Expected a [lo, hi] range, got {value!r}')
    return [float(value[0]) * multiplier, float(value[1]) * multiplier]


def scale_task_config(task_cfg, dimension, level):
    updated = copy.deepcopy(task_cfg)
    if dimension == 'duration':
        return updated

    if dimension == 'mixed':
        multipliers = {
            'bandwidth_demand': level,
            'data_size': level,
            'compute_workload': level,
            'min_compute': level,
            'deadline': 1.0 / max(level, 1e-6),
        }
    else:
        multipliers = {key: level for key in RANGE_KEYS[dimension]}

    for type_cfg in updated.get('task_types', {}).values():
        for key, multiplier in multipliers.items():
            if key in type_cfg:
                type_cfg[key] = scale_range(type_cfg[key], multiplier)
    return updated


def make_train_config(base_train_cfg, dimension, level, train_overrides):
    updated = copy.deepcopy(base_train_cfg)
    if dimension in ('duration', 'mixed'):
        updated['task_duration_scale'] = float(base_train_cfg.get('task_duration_scale', 1.0)) * float(level)
    updated.update(train_overrides)
    return updated


def pressure_label(dimension, level):
    return f'{dimension}_x{float(level):.3g}'


def summarize_pressure_runs(runs):
    grouped = defaultdict(list)
    fail_reasons = defaultdict(lambda: defaultdict(int))
    task_counts = defaultdict(int)

    for run in runs:
        key = (
            run['pressure_dimension'],
            run['pressure_level'],
            run['task_duration_scale'],
            run['task_config'],
            run['topology'],
            run['method'],
        )
        grouped[key].append(scalar_metrics(run['metrics']))
        task_counts[key] += int(run['metrics'].get('num_tasks', 0))
        for reason, count in run['metrics'].get('fail_reasons', {}).items():
            fail_reasons[key][reason] += int(count)

    summary = []
    for key, metric_list in sorted(grouped.items()):
        dimension, level, task_duration_scale, task_config, topology, method = key
        metric_names = sorted(metric_list[0].keys())
        row = {
            'pressure_dimension': dimension,
            'pressure_level': level,
            'pressure_label': pressure_label(dimension, level),
            'task_duration_scale': task_duration_scale,
            'task_config': task_config,
            'topology': topology,
            'method': method,
            'num_runs': len(metric_list),
            'num_tasks': task_counts[key],
            'fail_reasons': dict(sorted(fail_reasons[key].items())),
        }
        row['fail_reason_rates'] = {
            reason: float(count / max(1, task_counts[key]))
            for reason, count in sorted(fail_reasons[key].items())
        }
        for name in metric_names:
            arr = np.array([m[name] for m in metric_list], dtype=np.float64)
            std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            row[name] = {
                'mean': float(np.mean(arr)),
                'std': std,
                'ci95': float(1.96 * std / math.sqrt(len(arr))) if len(arr) > 1 else 0.0,
            }
        row['diagnosis'] = diagnose_summary_row(row)
        summary.append(row)
    return summary


def write_summary_csv(path, summary):
    if path is None:
        return
    output_path = resolve_path(path)
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    fields = [
        'pressure_dimension',
        'pressure_level',
        'pressure_label',
        'task_duration_scale',
        'task_config',
        'topology',
        'method',
        'num_runs',
        'num_tasks',
        'success_rate_mean',
        'success_rate_ci95',
        'completion_time_mean',
        'max_link_util_mean',
        'max_node_util_mean',
        'task_throughput_mean',
        'success_throughput_mean',
        'admission_wait_time_per_task_mean',
        'admission_wait_time_fraction_mean',
        'admission_rejects_per_task_mean',
        'action_overridden_ratio_mean',
        'admission_queue_avg_len_mean',
        'admission_queue_max_len_mean',
        'admission_queue_drops_per_task_mean',
        'admission_queue_timeouts_per_task_mean',
        'admission_queue_wait_time_per_task_mean',
        'queue_active_tasks_mean',
        'queue_next_release_delay_mean',
        'fail_reasons',
        'diagnosis',
    ]

    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in summary:
            writer.writerow({
                'pressure_dimension': row['pressure_dimension'],
                'pressure_level': row['pressure_level'],
                'pressure_label': row['pressure_label'],
                'task_duration_scale': row['task_duration_scale'],
                'task_config': row['task_config'],
                'topology': row['topology'],
                'method': row['method'],
                'num_runs': row['num_runs'],
                'num_tasks': row['num_tasks'],
                'success_rate_mean': row.get('success_rate', {}).get('mean'),
                'success_rate_ci95': row.get('success_rate', {}).get('ci95'),
                'completion_time_mean': row.get('completion_time', {}).get('mean'),
                'max_link_util_mean': row.get('max_link_util', {}).get('mean'),
                'max_node_util_mean': row.get('max_node_util', {}).get('mean'),
                'task_throughput_mean': row.get('task_throughput', {}).get('mean'),
                'success_throughput_mean': row.get('success_throughput', {}).get('mean'),
                'admission_wait_time_per_task_mean': row.get('admission_wait_time_per_task', {}).get('mean'),
                'admission_wait_time_fraction_mean': row.get('admission_wait_time_fraction', {}).get('mean'),
                'admission_rejects_per_task_mean': row.get('admission_rejects_per_task', {}).get('mean'),
                'action_overridden_ratio_mean': row.get('action_overridden_ratio', {}).get('mean'),
                'admission_queue_avg_len_mean': row.get('admission_queue_avg_len', {}).get('mean'),
                'admission_queue_max_len_mean': row.get('admission_queue_max_len', {}).get('mean'),
                'admission_queue_drops_per_task_mean': row.get('admission_queue_drops_per_task', {}).get('mean'),
                'admission_queue_timeouts_per_task_mean': row.get('admission_queue_timeouts_per_task', {}).get('mean'),
                'admission_queue_wait_time_per_task_mean': row.get('admission_queue_wait_time_per_task', {}).get('mean'),
                'queue_active_tasks_mean': row.get('queue_active_tasks', {}).get('mean'),
                'queue_next_release_delay_mean': row.get('queue_next_release_delay', {}).get('mean'),
                'fail_reasons': json.dumps(row.get('fail_reasons', {}), sort_keys=True),
                'diagnosis': '; '.join(row.get('diagnosis', [])),
            })
    print(f'Saved pressure sweep summary CSV to {output_path}', flush=True)


def main():
    parser = argparse.ArgumentParser(description='Pressure-curve evaluation for CPN macro policies.')
    parser.add_argument('--topos', nargs='+', default=['Abi'])
    parser.add_argument('--task-config', default='shieldroute/configs/cpn_task_standard.yaml')
    parser.add_argument('--train-config', default='shieldroute/configs/cpn_train_bc_finetune_reward_v2_no_wait.yaml')
    parser.add_argument(
        '--pressure-dimension',
        default='duration',
        choices=['duration', 'bandwidth', 'compute', 'data', 'deadline', 'mixed'],
    )
    parser.add_argument('--levels', nargs='+', type=float, default=[0.5, 1.0, 1.5, 2.0])
    parser.add_argument('--methods', nargs='+', default=['sp_node', 'wp_node', 'safe_node'])
    parser.add_argument('--policy', action='append', default=[],
                        help='Optional policy spec: name=gat,path=shieldroute/model/x,use_gat=true,gat_layers=2')
    parser.add_argument('--train-config-override', action='append', default=[])
    parser.add_argument('--num-tasks', type=int, default=500)
    parser.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3])
    parser.add_argument('--compute-config', default=None)
    parser.add_argument('--output', default='shieldroute/analysis/effect_validation/pressure_sweep_results.json')
    parser.add_argument('--summary-csv', default=None)
    args = parser.parse_args()

    os.environ.setdefault('MPLCONFIGDIR', '/tmp/macro_matplotlib')
    device = torch.device('cpu')
    base_task_cfg = load_yaml(args.task_config)
    base_train_cfg = load_yaml(args.train_config)
    train_overrides = parse_config_overrides(args.train_config_override)
    policies = [parse_policy_spec(spec) for spec in args.policy]

    runs = []
    task_config_name = os.path.basename(args.task_config)
    for level in args.levels:
        task_cfg = scale_task_config(base_task_cfg, args.pressure_dimension, level)
        train_cfg = make_train_config(base_train_cfg, args.pressure_dimension, level, train_overrides)
        task_duration_scale = float(train_cfg.get('task_duration_scale', 1.0))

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
                        'task_duration_scale': task_duration_scale,
                        'task_config': task_config_name,
                        'topology': topo,
                        'seed': seed,
                        'method': normalized_method,
                        'raw_method': method,
                        'metrics': metrics,
                    })
                    print(
                        f"{pressure_label(args.pressure_dimension, level)} {topo} "
                        f"{normalized_method} seed={seed}: "
                        f"SR={metrics['scheduling_success_rate'] * 100:.2f}% "
                        f"TP={metrics.get('success_throughput', 0.0):.4f} "
                        f"wait={metrics.get('admission', {}).get('wait_time_fraction', 0.0) * 100:.2f}%",
                        flush=True,
                    )

                for policy_spec in policies:
                    eval_args = EvalArgs(
                        topo,
                        seed,
                        'none',
                        train_cfg,
                        args.compute_config,
                        use_gat=policy_spec['use_gat'],
                        gat_layers=policy_spec['gat_layers'],
                    )
                    env = CPNEnv(eval_args, task_cfg, train_cfg, eval_args.compute_config)
                    env_meta = env.setup(topo)
                    policy, load_info = load_policy(policy_spec, env_meta, device)
                    metrics = run_eval(env, policy, args.num_tasks, device)
                    runs.append({
                        'pressure_dimension': args.pressure_dimension,
                        'pressure_level': float(level),
                        'task_duration_scale': task_duration_scale,
                        'task_config': task_config_name,
                        'topology': topo,
                        'seed': seed,
                        'method': policy_spec['name'],
                        'raw_method': 'policy',
                        'policy': {
                            'path': policy_spec['path'],
                            'use_gat': policy_spec['use_gat'],
                            'gat_layers': policy_spec['gat_layers'],
                            **load_info,
                        },
                        'metrics': metrics,
                    })
                    print(
                        f"{pressure_label(args.pressure_dimension, level)} {topo} "
                        f"{policy_spec['name']} seed={seed}: "
                        f"SR={metrics['scheduling_success_rate'] * 100:.2f}% "
                        f"TP={metrics.get('success_throughput', 0.0):.4f} "
                        f"wait={metrics.get('admission', {}).get('wait_time_fraction', 0.0) * 100:.2f}%",
                        flush=True,
                    )

    summary = summarize_pressure_runs(runs)
    result = {
        'config': {
            'topos': args.topos,
            'task_config': args.task_config,
            'train_config': args.train_config,
            'pressure_dimension': args.pressure_dimension,
            'levels': args.levels,
            'methods': args.methods,
            'train_config_overrides': train_overrides,
            'num_tasks': args.num_tasks,
            'seeds': args.seeds,
        },
        'runs': runs,
        'summary': summary,
    }

    output_path = resolve_path(args.output)
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(result, f, indent=2)
    print(f'Saved pressure sweep evaluation to {output_path}', flush=True)
    write_summary_csv(args.summary_csv, summary)


if __name__ == '__main__':
    main()
