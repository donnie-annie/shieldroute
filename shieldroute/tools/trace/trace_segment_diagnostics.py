import argparse
import csv
import os
import sys

import torch


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
MACRO_ROOT = os.path.abspath(os.path.join(THIS_DIR, '../..'))
sys.path.insert(0, MACRO_ROOT)

from canonical_eval import (  # noqa: E402
    EvalArgs,
    apply_config_overrides,
    load_policy,
    load_yaml,
    move_obs_to_device,
    parse_policy_spec,
    resolve_path,
)
from net_env.cpn_env import CPNEnv  # noqa: E402


def _failure_delta(current, previous):
    keys = set(current.keys()) | set(previous.keys())
    return {key: int(current.get(key, 0) - previous.get(key, 0)) for key in sorted(keys)}


def _format_failures(failures):
    return ';'.join(f'{key}:{value}' for key, value in failures.items() if value)


def run_method(topo, seed, method, task_cfg, train_cfg, compute_config, num_tasks, segment_size):
    eval_args = EvalArgs(topo, seed, method, train_cfg, compute_config)
    env = CPNEnv(eval_args, task_cfg, train_cfg, eval_args.compute_config)
    env.setup(topo)
    env.reset()

    rows = []
    prev_tasks = 0
    prev_success = 0
    prev_failures = {}
    for task_idx in range(1, num_tasks + 1):
        obs = env.reset_task()
        done = False
        while not done:
            next_obs, _reward, done, _info = env.step(None)
            if not done:
                obs = next_obs

        if task_idx % segment_size != 0 and task_idx != num_tasks:
            continue

        metrics = env.get_metrics()
        current_tasks = int(metrics['num_tasks'])
        current_success = int(metrics['num_success'])
        current_failures = metrics.get('fail_reasons', {})
        segment_tasks = current_tasks - prev_tasks
        segment_success = current_success - prev_success
        segment_failures = _failure_delta(current_failures, prev_failures)
        queue_summary = metrics.get('env_runtime_profile', {})
        active_summary = env._active_resource_queue_summary()
        rows.append({
            'topology': topo,
            'seed': int(seed),
            'method': env.benchmark_mode,
            'segment_end_task': int(task_idx),
            'segment_tasks': int(segment_tasks),
            'segment_success': int(segment_success),
            'segment_success_rate': float(segment_success / max(1, segment_tasks)),
            'cumulative_success_rate': float(metrics['scheduling_success_rate']),
            'segment_fail_reasons': _format_failures(segment_failures),
            'active_tasks': int(active_summary.get('active_tasks', 0)),
            'pending_compute_fraction': float(active_summary.get('pending_compute_fraction', 0.0)),
            'used_compute_fraction': float(active_summary.get('used_compute_fraction', 0.0)),
            'max_link_util': float(active_summary.get('max_link_util', 0.0)),
            'max_node_util': float(active_summary.get('max_node_util', 0.0)),
            'admission_rejects': int(queue_summary.get('admission_rejects', 0)),
        })
        prev_tasks = current_tasks
        prev_success = current_success
        prev_failures = dict(current_failures)
    return rows


def run_policy(topo, seed, policy_spec, task_cfg, train_cfg, compute_config, num_tasks, segment_size):
    device = torch.device('cpu')
    eval_args = EvalArgs(
        topo,
        seed,
        'none',
        train_cfg,
        compute_config,
        use_gat=policy_spec['use_gat'],
        gat_layers=policy_spec['gat_layers'],
    )
    env = CPNEnv(eval_args, task_cfg, train_cfg, eval_args.compute_config)
    env_meta = env.setup(topo)
    policy, _load_info = load_policy(policy_spec, env_meta, device)
    env.reset()

    rows = []
    prev_tasks = 0
    prev_success = 0
    prev_failures = {}
    for task_idx in range(1, num_tasks + 1):
        obs = move_obs_to_device(env.reset_task(), device)
        done = False
        while not done:
            with torch.no_grad():
                _value, action, _log_prob = policy.act(obs, deterministic=True)
            next_obs, _reward, done, _info = env.step(int(action.item()))
            if not done:
                obs = move_obs_to_device(next_obs, device)

        if task_idx % segment_size != 0 and task_idx != num_tasks:
            continue

        metrics = env.get_metrics()
        current_tasks = int(metrics['num_tasks'])
        current_success = int(metrics['num_success'])
        current_failures = metrics.get('fail_reasons', {})
        segment_tasks = current_tasks - prev_tasks
        segment_success = current_success - prev_success
        segment_failures = _failure_delta(current_failures, prev_failures)
        active_summary = env._active_resource_queue_summary()
        rows.append({
            'topology': topo,
            'seed': int(seed),
            'method': policy_spec['name'],
            'segment_end_task': int(task_idx),
            'segment_tasks': int(segment_tasks),
            'segment_success': int(segment_success),
            'segment_success_rate': float(segment_success / max(1, segment_tasks)),
            'cumulative_success_rate': float(metrics['scheduling_success_rate']),
            'segment_fail_reasons': _format_failures(segment_failures),
            'active_tasks': int(active_summary.get('active_tasks', 0)),
            'pending_compute_fraction': float(active_summary.get('pending_compute_fraction', 0.0)),
            'used_compute_fraction': float(active_summary.get('used_compute_fraction', 0.0)),
            'max_link_util': float(active_summary.get('max_link_util', 0.0)),
            'max_node_util': float(active_summary.get('max_node_util', 0.0)),
            'admission_rejects': int(metrics.get('admission', {}).get('rejects', 0)),
        })
        prev_tasks = current_tasks
        prev_success = current_success
        prev_failures = dict(current_failures)
    return rows


def write_rows(path, rows):
    output = resolve_path(path)
    output_dir = os.path.dirname(output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    fields = [
        'topology', 'seed', 'method', 'segment_end_task', 'segment_tasks',
        'segment_success', 'segment_success_rate', 'cumulative_success_rate',
        'segment_fail_reasons', 'active_tasks', 'pending_compute_fraction',
        'used_compute_fraction', 'max_link_util', 'max_node_util', 'admission_rejects',
    ]
    with open(output, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f'Saved segment diagnostics to {output}')


def main():
    parser = argparse.ArgumentParser(description='Segment-level diagnostics for trace-driven CPN stress tests.')
    parser.add_argument('--topo', required=True)
    parser.add_argument('--task-config', required=True)
    parser.add_argument('--task-config-override', action='append', default=[])
    parser.add_argument('--train-config', default='shieldroute/configs/cpn_train_bc_finetune_reward_v2_no_wait.yaml')
    parser.add_argument('--train-config-override', action='append', default=[])
    parser.add_argument('--compute-config', default=None)
    parser.add_argument('--methods', nargs='+', default=[])
    parser.add_argument('--policy', default=None)
    parser.add_argument('--num-tasks', type=int, default=500)
    parser.add_argument('--segment-size', type=int, default=100)
    parser.add_argument('--seeds', nargs='+', type=int, default=[1, 2])
    parser.add_argument('--output', required=True)
    args = parser.parse_args()

    task_cfg = apply_config_overrides(load_yaml(args.task_config), args.task_config_override)
    train_cfg = apply_config_overrides(load_yaml(args.train_config), args.train_config_override)
    rows = []
    for seed in args.seeds:
        for method in args.methods:
            rows.extend(
                run_method(
                    args.topo,
                    seed,
                    method,
                    task_cfg,
                    train_cfg,
                    args.compute_config,
                    args.num_tasks,
                    args.segment_size,
                )
            )
        if args.policy:
            rows.extend(
                run_policy(
                    args.topo,
                    seed,
                    parse_policy_spec(args.policy),
                    task_cfg,
                    train_cfg,
                    args.compute_config,
                    args.num_tasks,
                    args.segment_size,
                )
            )

    write_rows(args.output, rows)


if __name__ == '__main__':
    main()
