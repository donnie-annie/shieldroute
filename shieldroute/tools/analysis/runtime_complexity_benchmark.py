import argparse
import csv
import json
import os
import sys
import time

import torch


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
MACRO_ROOT = os.path.abspath(os.path.join(THIS_DIR, '../..'))
sys.path.insert(0, MACRO_ROOT)

from canonical_eval import (  # noqa: E402
    EvalArgs,
    apply_config_overrides,
    load_policy,
    load_yaml,
    parse_policy_spec,
    resolve_path,
    run_eval,
)
from net_env.cpn_env import CPNEnv  # noqa: E402
from tools.policy.risk_shield import (  # noqa: E402
    load_risk_model,
    load_threshold_by_topology,
    parse_threshold_by_topology,
    run_eval_with_shield,
)


def profile_from_metrics(metrics):
    profile = metrics.get('env_runtime_profile', {})
    build_obs_calls = int(profile.get('build_obs_calls', 0))
    num_tasks = int(metrics.get('num_tasks', 0))
    return {
        'num_tasks': num_tasks,
        'success_rate': float(metrics.get('scheduling_success_rate', 0.0)),
        'completion_time': float(metrics.get('completion_time', 0.0)),
        'max_link_util': float(metrics.get('max_link_util', 0.0)),
        'build_obs_calls': build_obs_calls,
        'build_obs_time': float(profile.get('build_obs_time', 0.0)),
        'bfs_cache_hits': int(profile.get('bfs_cache_hits', 0)),
        'bfs_cache_misses': int(profile.get('bfs_cache_misses', 0)),
        'bfs_compute_time': float(profile.get('bfs_compute_time', 0.0)),
        'completion_estimate_calls': int(profile.get('completion_estimate_calls', 0)),
        'completion_estimate_time': float(profile.get('completion_estimate_time', 0.0)),
        'candidate_feature_time': float(profile.get('candidate_feature_time', 0.0)),
        'node_feature_time': float(profile.get('node_feature_time', 0.0)),
        'edge_feature_time': float(profile.get('edge_feature_time', 0.0)),
    }


def run_case(args, topo, seed, method, task_cfg, train_cfg, policy_spec, risk_model, threshold_by_topology, default_threshold, device):
    baseline_methods = {
        'sp_node',
        'wp_node',
        'safe_node',
        'random_node',
        'ksp',
        'lag',
        'gemorl_offloading',
        'car_drl',
    }
    if method in baseline_methods:
        eval_args = EvalArgs(topo, seed, method, train_cfg, args.compute_config)
        env = CPNEnv(eval_args, task_cfg, train_cfg, eval_args.compute_config)
        env_meta = env.setup(topo)
        label = env_meta['benchmark_mode']
        started = time.perf_counter()
        metrics = run_eval(env, None, args.num_tasks, device)
        wall_time = time.perf_counter() - started
    elif method == 'qnn':
        eval_args = EvalArgs(topo, seed, 'none', train_cfg, args.compute_config, policy_spec['use_gat'], policy_spec['gat_layers'])
        env = CPNEnv(eval_args, task_cfg, train_cfg, eval_args.compute_config)
        env_meta = env.setup(topo)
        policy, _load_info = load_policy(policy_spec, env_meta, device)
        label = policy_spec['name']
        started = time.perf_counter()
        metrics = run_eval(env, policy, args.num_tasks, device)
        wall_time = time.perf_counter() - started
    elif method == 'qnn_shield':
        threshold = float(threshold_by_topology.get(topo, default_threshold))
        eval_args = EvalArgs(topo, seed, 'none', train_cfg, args.compute_config, policy_spec['use_gat'], policy_spec['gat_layers'])
        env = CPNEnv(eval_args, task_cfg, train_cfg, eval_args.compute_config)
        env_meta = env.setup(topo)
        env._risk_fallback_mode = str(args.fallback_mode)
        env._risk_fallback_margin = float(args.fallback_risk_margin)
        policy, _load_info = load_policy(policy_spec, env_meta, device)
        label = f"{policy_spec['name']}_risk_shield"
        started = time.perf_counter()
        metrics = run_eval_with_shield(
            env,
            policy,
            risk_model,
            threshold,
            args.num_tasks,
            device,
            audit_risk_labels=bool(args.audit_risk_labels),
        )
        wall_time = time.perf_counter() - started
    elif method == 'qnn_hier_shield':
        threshold = float(threshold_by_topology.get(topo, default_threshold))
        eval_args = EvalArgs(topo, seed, 'none', train_cfg, args.compute_config, policy_spec['use_gat'], policy_spec['gat_layers'])
        env = CPNEnv(eval_args, task_cfg, train_cfg, eval_args.compute_config)
        env_meta = env.setup(topo)
        env._risk_hierarchical_admission = True
        env._risk_admission_threshold = float(args.admission_threshold if args.admission_threshold is not None else threshold)
        env._risk_admission_max_retries = int(args.admission_max_retries)
        env._risk_admission_wait_cycles = int(args.admission_wait_cycles)
        env._risk_fallback_mode = str(args.fallback_mode)
        env._risk_fallback_margin = float(args.fallback_risk_margin)
        policy, _load_info = load_policy(policy_spec, env_meta, device)
        label = f"{policy_spec['name']}_hier_admit_risk_shield"
        started = time.perf_counter()
        metrics = run_eval_with_shield(
            env,
            policy,
            risk_model,
            threshold,
            args.num_tasks,
            device,
            audit_risk_labels=bool(args.audit_risk_labels),
        )
        wall_time = time.perf_counter() - started
    else:
        raise ValueError(f'Unsupported method: {method}')

    row = {
        'topology': topo,
        'seed': int(seed),
        'method': label,
        'wall_time_sec': wall_time,
        'wall_time_per_task_ms': 1000.0 * wall_time / max(1, int(metrics.get('num_tasks', 0))),
    }
    row.update(profile_from_metrics(metrics))
    row['wall_time_per_build_obs_ms'] = 1000.0 * wall_time / max(1, int(row['build_obs_calls']))
    shield = metrics.get('learned_risk_shield', {})
    row['shield_override_ratio'] = float(shield.get('override_ratio_per_query', 0.0))
    row['shield_queries'] = int(shield.get('queries', 0))
    row['risk_label_audit'] = bool(shield.get('audit_risk_labels', False))
    return row


def main():
    parser = argparse.ArgumentParser(description='Runtime benchmark for CPN routing algorithms.')
    parser.add_argument('--topos', nargs='+', required=True)
    parser.add_argument('--methods', nargs='+', default=['ksp', 'wp_node', 'lag', 'qnn', 'qnn_shield'])
    parser.add_argument('--task-config', default='shieldroute/configs/cpn_task_standard.yaml')
    parser.add_argument('--train-config', default='shieldroute/configs/cpn_train_bc_finetune_reward_v2_no_wait.yaml')
    parser.add_argument('--train-config-override', action='append', default=[])
    parser.add_argument('--policy', required=True)
    parser.add_argument('--risk-model', required=True)
    parser.add_argument('--threshold', type=float, default=None)
    parser.add_argument('--threshold-by-topology', default=None)
    parser.add_argument('--threshold-json', default=None)
    parser.add_argument(
        '--fallback-mode',
        choices=['min_risk', 'risk_viability', 'viability_first', 'random_legal', 'ksp'],
        default='min_risk',
    )
    parser.add_argument('--fallback-risk-margin', type=float, default=0.02)
    parser.add_argument('--admission-threshold', type=float, default=None)
    parser.add_argument('--admission-max-retries', type=int, default=100)
    parser.add_argument('--admission-wait-cycles', type=int, default=5)
    parser.add_argument(
        '--audit-risk-labels',
        action='store_true',
        help='Compute selected/candidate risk labels for recall/FPR/ECE diagnostics during the runtime probe.',
    )
    parser.add_argument('--seeds', nargs='+', type=int, default=[1])
    parser.add_argument('--num-tasks', type=int, default=50)
    parser.add_argument('--compute-config', default=None)
    parser.add_argument('--output-json', default='shieldroute/analysis/effect_validation/runtime_complexity_benchmark.json')
    parser.add_argument('--output-csv', default='shieldroute/analysis/effect_validation/runtime_complexity_benchmark.csv')
    args = parser.parse_args()

    device = torch.device('cpu')
    task_cfg = load_yaml(args.task_config)
    train_cfg = apply_config_overrides(load_yaml(args.train_config), args.train_config_override)
    policy_spec = parse_policy_spec(args.policy)
    risk_model, saved_threshold = load_risk_model(args.risk_model)
    default_threshold = float(args.threshold if args.threshold is not None else saved_threshold)
    threshold_by_topology = parse_threshold_by_topology(args.threshold_by_topology)
    threshold_by_topology.update(load_threshold_by_topology(args.threshold_json))

    rows = []
    for topo in args.topos:
        for seed in args.seeds:
            for method in args.methods:
                row = run_case(
                    args,
                    topo,
                    seed,
                    method,
                    task_cfg,
                    train_cfg,
                    policy_spec,
                    risk_model,
                    threshold_by_topology,
                    default_threshold,
                    device,
                )
                rows.append(row)
                print(
                    f"{row['topology']} {row['method']} seed={seed}: "
                    f"{row['wall_time_per_task_ms']:.2f} ms/task "
                    f"SR={row['success_rate'] * 100:.2f}%",
                    flush=True,
                )

    output_json = resolve_path(args.output_json)
    output_dir = os.path.dirname(output_json)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output_json, 'w') as f:
        json.dump({'config': vars(args), 'rows': rows}, f, indent=2)
    print(f'Saved runtime benchmark JSON to {output_json}')

    output_csv = resolve_path(args.output_csv)
    output_dir = os.path.dirname(output_csv)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    fields = [
        'topology',
        'seed',
        'method',
        'num_tasks',
        'success_rate',
        'wall_time_sec',
        'wall_time_per_task_ms',
        'wall_time_per_build_obs_ms',
        'build_obs_calls',
        'build_obs_time',
        'bfs_cache_hits',
        'bfs_cache_misses',
        'bfs_compute_time',
        'completion_estimate_calls',
        'completion_estimate_time',
        'candidate_feature_time',
        'node_feature_time',
        'edge_feature_time',
        'completion_time',
        'max_link_util',
        'shield_override_ratio',
        'shield_queries',
        'risk_label_audit',
    ]
    with open(output_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})
    print(f'Saved runtime benchmark CSV to {output_csv}')


if __name__ == '__main__':
    main()
