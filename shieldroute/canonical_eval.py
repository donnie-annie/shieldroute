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
import yaml


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, '..'))
sys.path.insert(0, THIS_DIR)

from net_env.cpn_env import CPNEnv
from policy_network.macro_model import MacroPolicy


SUITE_PRESETS = {
    'smoke': {
        'topos': ['Abi'],
        'task_configs': ['shieldroute/configs/cpn_task_standard.yaml'],
        'methods': ['sp_node', 'wp_node', 'safe_node'],
        'seeds': [1],
        'num_tasks': 50,
    },
    'standard': {
        'topos': ['Abi', 'GEA', 'DialtelecomCz', 'Waxman_CloudEdge_300', 'Labyrinth_CloudEdge_500', 'BA_CloudEdge_1000'],
        'task_configs': ['shieldroute/configs/cpn_task_standard.yaml'],
        'methods': ['sp_node', 'wp_node', 'lag', 'gemorl_offloading', 'car_drl'],
        'seeds': [1, 2, 3, 4, 5],
        'num_tasks': 2000,
    },
    'stress': {
        'topos': ['Waxman_MEC_300', 'BA_MEC_300', 'Labyrinth_MEC_200'],
        'task_configs': ['shieldroute/configs/cpn_task_standard.yaml', 'shieldroute/configs/cpn_task_stress.yaml'],
        'methods': ['sp_node', 'wp_node', 'safe_node'],
        'seeds': [1, 2, 3],
        'num_tasks': 2000,
    },
    'cross_topology_full': {
        'topos': [
            'Abi',
            'GEA',
            'DialtelecomCz',
            'Waxman_CloudEdge_300',
            'Labyrinth_CloudEdge_500',
            'BA_CloudEdge_1000',
        ],
        'task_configs': ['shieldroute/configs/cpn_task_standard.yaml'],
        'methods': ['sp_node', 'wp_node', 'lag', 'gemorl_offloading', 'car_drl'],
        'seeds': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        'num_tasks': 1000,
    },
    'unseen_topology': {
        'topos': [
            'Waxman_CloudEdge_300',
            'Labyrinth_CloudEdge_500',
            'BA_CloudEdge_1000',
        ],
        'task_configs': ['shieldroute/configs/cpn_task_standard.yaml'],
        'methods': ['sp_node', 'wp_node', 'lag', 'gemorl_offloading', 'car_drl'],
        'seeds': [1, 2, 3, 4, 5],
        'num_tasks': 1000,
    },
    'paper_core': {
        'topos': ['Abi', 'GEA', 'DialtelecomCz', 'Waxman_CloudEdge_300', 'Labyrinth_CloudEdge_500', 'BA_CloudEdge_1000'],
        'task_configs': ['shieldroute/configs/cpn_task_standard.yaml'],
        'methods': ['sp_node', 'wp_node', 'lag', 'gemorl_offloading', 'car_drl'],
        'seeds': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        'num_tasks': 1000,
    },
    'paper_scale': {
        'topos': ['Waxman_CloudEdge_300', 'Labyrinth_CloudEdge_500', 'BA_CloudEdge_1000'],
        'task_configs': ['shieldroute/configs/cpn_task_standard.yaml'],
        'methods': ['sp_node', 'wp_node', 'lag', 'gemorl_offloading', 'car_drl'],
        'seeds': [1, 2, 3, 4, 5],
        'num_tasks': 1000,
    },
    'paper_hard_waxman': {
        'topos': ['Waxman_CloudEdge_300'],
        'task_configs': ['shieldroute/configs/cpn_task_trace_geant_alibaba_waxman300_expanded.yaml'],
        'methods': ['sp_node', 'wp_node', 'lag', 'gemorl_offloading', 'car_drl'],
        'seeds': [1, 2, 3, 4, 5],
        'num_tasks': 500,
    },
    'paper_hard_ba': {
        'topos': ['BA_CloudEdge_1000'],
        'task_configs': ['shieldroute/configs/cpn_task_trace_abilene_azure_ba1000_pressure.yaml'],
        'methods': ['sp_node', 'wp_node', 'lag', 'gemorl_offloading', 'car_drl'],
        'seeds': [1, 2, 3, 4, 5],
        'num_tasks': 500,
        'train_config_overrides': [
            'compute_capacity_scale=0.4',
            'link_capacity_scale=0.4',
        ],
    },
    'paper_hard_ba_no_admission': {
        'topos': ['BA_CloudEdge_1000'],
        'task_configs': ['shieldroute/configs/cpn_task_trace_abilene_azure_ba1000_pressure.yaml'],
        'methods': ['sp_node', 'wp_node', 'lag', 'gemorl_offloading', 'car_drl'],
        'seeds': [1, 2, 3, 4, 5],
        'num_tasks': 500,
        'train_config_overrides': [
            'compute_capacity_scale=0.4',
            'link_capacity_scale=0.4',
            'enable_admission_control=false',
            'enable_policy_actionable_admission=false',
        ],
    },
}


def resolve_path(path):
    if path is None:
        return None
    if os.path.isabs(path):
        return path
    candidates = [
        os.path.abspath(path),
        os.path.join(REPO_ROOT, path),
        os.path.join(THIS_DIR, path),
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return os.path.abspath(path)


def load_yaml(path):
    with open(resolve_path(path), 'r') as f:
        return yaml.safe_load(f)


def parse_config_overrides(overrides):
    parsed = {}
    for override in overrides:
        if '=' not in override:
            raise ValueError(f'Config override must be key=value: {override}')
        key, value = override.split('=', 1)
        key = key.strip()
        if not key:
            raise ValueError(f'Config override has an empty key: {override}')
        parsed[key] = yaml.safe_load(value)
    return parsed


def apply_config_overrides(config, overrides):
    updated = copy.deepcopy(config)
    for key, value in parse_config_overrides(overrides).items():
        parts = key.split('.')
        cursor = updated
        for part in parts[:-1]:
            if part not in cursor or not isinstance(cursor[part], dict):
                cursor[part] = {}
            cursor = cursor[part]
        cursor[parts[-1]] = value
    return updated


def parse_policy_spec(spec):
    parts = {}
    for piece in spec.split(','):
        if '=' not in piece:
            raise ValueError(f'Policy spec entries must be key=value: {spec}')
        key, value = piece.split('=', 1)
        parts[key.strip()] = value.strip()

    if 'name' not in parts or 'path' not in parts:
        raise ValueError('Policy spec requires name=... and path=...')

    return {
        'name': parts['name'],
        'path': resolve_path(parts['path']),
        'use_gat': str(parts.get('use_gat', 'true')).lower() in ('1', 'true', 'yes', 'on'),
        'gat_layers': int(parts.get('gat_layers', '2')),
        'use_transformer': (
            str(parts['use_transformer']).lower() in ('1', 'true', 'yes', 'on')
            if 'use_transformer' in parts
            else None
        ),
        'transformer_layers': int(parts['transformer_layers']) if 'transformer_layers' in parts else None,
        'transformer_use_distance_bias': (
            str(parts['transformer_use_distance_bias']).lower() in ('1', 'true', 'yes', 'on')
            if 'transformer_use_distance_bias' in parts
            else None
        ),
        'transformer_distance_bias_weight': (
            float(parts['transformer_distance_bias_weight'])
            if 'transformer_distance_bias_weight' in parts
            else None
        ),
        'transformer_attn_radius': int(parts['transformer_attn_radius']) if 'transformer_attn_radius' in parts else None,
    }


class EvalArgs:
    def __init__(self, topo, seed, benchmark_mode, train_cfg, compute_config=None, use_gat=None, gat_layers=None):
        self.env_name = topo
        self.task_seed = int(seed)
        self.benchmark_seed = int(seed) + 1000003
        self.benchmark_mode = benchmark_mode
        self.cuda = False
        self.compute_config = compute_config
        self.auto_generate_compute = True
        self.max_hops = int(train_cfg.get('max_hops', 16))
        self.mode = 'test'
        self.use_gat = use_gat
        self.gat_layers = gat_layers


def move_obs_to_device(obs, device):
    moved = {}
    for key, value in obs.items():
        moved[key] = value.to(device) if torch.is_tensor(value) else value
    return moved


def load_policy(policy_spec, env_meta, device):
    meta = copy.deepcopy(env_meta)
    meta['use_gat'] = bool(policy_spec['use_gat'])
    meta['gat_layers'] = int(policy_spec['gat_layers'])
    if policy_spec.get('use_transformer') is not None:
        meta['use_transformer'] = bool(policy_spec['use_transformer'])
    if policy_spec.get('transformer_layers') is not None:
        meta['transformer_layers'] = int(policy_spec['transformer_layers'])
    if policy_spec.get('transformer_use_distance_bias') is not None:
        meta['transformer_use_distance_bias'] = bool(policy_spec['transformer_use_distance_bias'])
    if policy_spec.get('transformer_distance_bias_weight') is not None:
        meta['transformer_distance_bias_weight'] = float(policy_spec['transformer_distance_bias_weight'])
    if policy_spec.get('transformer_attn_radius') is not None:
        meta['transformer_attn_radius'] = int(policy_spec['transformer_attn_radius'])

    model_path = policy_spec['path']
    if os.path.isdir(model_path):
        model_path = os.path.join(model_path, 'macro_policy.pth')
    if not os.path.exists(model_path):
        raise FileNotFoundError(f'Policy checkpoint not found: {model_path}')

    policy = MacroPolicy(meta).to(device)
    checkpoint = torch.load(model_path, map_location=device)
    target_state = policy.state_dict()
    loaded = 0
    skipped = []
    for key, value in checkpoint.items():
        if key in target_state and target_state[key].shape == value.shape:
            target_state[key] = value
            loaded += 1
        else:
            skipped.append(key)
    policy.load_state_dict(target_state)
    policy.eval()
    return policy, {'loaded_keys': loaded, 'skipped_keys': len(skipped)}


def run_eval(env, policy, num_tasks, device):
    env.reset()
    for _ in range(num_tasks):
        obs = move_obs_to_device(env.reset_task(), device)
        done = False
        while not done:
            if policy is None:
                action_idx = None
            else:
                with torch.no_grad():
                    _, action, _ = policy.act(obs, deterministic=True)
                action_idx = int(action.item())
            next_obs, _reward, done, _info = env.step(action_idx)
            if not done:
                obs = move_obs_to_device(next_obs, device)
    return env.get_metrics()


def scalar_metrics(metrics):
    values = {
        'success_rate': float(metrics['scheduling_success_rate']),
        'completion_time': float(metrics['completion_time']),
        'tx_delay': float(metrics['tx_delay']),
        'compute_delay': float(metrics['compute_delay']),
        'sim_time': float(metrics.get('sim_time', metrics.get('num_tasks', 0))),
        'task_throughput': float(metrics.get('task_throughput', 0.0)),
        'success_throughput': float(metrics.get('success_throughput', 0.0)),
        'load_imbalance': float(metrics['load_imbalance']),
        'max_link_util': float(metrics['max_link_util']),
        'max_node_util': float(metrics['max_node_util']),
        'action_overridden_ratio': float(metrics['action_overridden_ratio']),
    }
    admission = metrics.get('admission', {})
    values['admission_rejects_per_task'] = float(admission.get('rejects_per_task', 0.0))
    values['admission_waits_per_task'] = float(admission.get('waits_per_task', 0.0))
    values['admission_wait_time_per_task'] = float(admission.get('wait_time_per_task', 0.0))
    values['admission_wait_time_fraction'] = float(admission.get('wait_time_fraction', 0.0))
    admission_queue = metrics.get('admission_queue', {})
    values['admission_queue_avg_len'] = float(admission_queue.get('avg_len', 0.0))
    values['admission_queue_max_len'] = float(admission_queue.get('max_len', 0.0))
    values['admission_queue_drops_per_task'] = float(admission_queue.get('drops_per_task', 0.0))
    values['admission_queue_timeouts_per_task'] = float(admission_queue.get('timeouts_per_task', 0.0))
    values['admission_queue_wait_time_per_task'] = float(admission_queue.get('wait_time_per_task', 0.0))
    queue_state = metrics.get('queue_state', {})
    values['queue_active_tasks'] = float(queue_state.get('active_tasks', 0.0))
    values['queue_next_release_delay'] = float(queue_state.get('next_release_delay', 0.0))
    values['avg_service_chain_length'] = float(metrics.get('avg_service_chain_length', 0.0))
    values['avg_success_service_chain_length'] = float(metrics.get('avg_success_service_chain_length', 0.0))
    for task_type, entry in metrics.get('by_type', {}).items():
        count = max(1, int(entry.get('count', 0)))
        values[f'{task_type.lower()}_success_rate'] = float(entry.get('success', 0) / count)
    return values


def summarize_runs(runs):
    grouped = defaultdict(list)
    fail_reasons = defaultdict(lambda: defaultdict(int))
    task_counts = defaultdict(int)

    for run in runs:
        key = (run['task_config'], run['topology'], run['method'])
        grouped[key].append(scalar_metrics(run['metrics']))
        task_counts[key] += int(run['metrics'].get('num_tasks', 0))
        for reason, count in run['metrics'].get('fail_reasons', {}).items():
            fail_reasons[key][reason] += int(count)

    summary = []
    for key, metric_list in sorted(grouped.items()):
        task_config, topology, method = key
        metric_names = sorted(metric_list[0].keys())
        row = {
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


def diagnose_summary_row(row):
    notes = []
    fail_rates = row.get('fail_reason_rates', {})
    success = row.get('success_rate', {}).get('mean', 0.0)
    override = row.get('action_overridden_ratio', {}).get('mean', 0.0)

    if success < 0.75:
        notes.append('low_success_rate: prioritize reward/fallback/curriculum diagnostics')
    if fail_rates.get('max_hops_exceeded', 0.0) > 0.15:
        notes.append('max_hops_exceeded_high: improve hop-budget guidance or curriculum on larger/sparser topologies')
    if fail_rates.get('no_legal_action', 0.0) > 0.15:
        notes.append('no_legal_action_high: inspect loop avoidance, legal mask, and fallback coverage')
    if fail_rates.get('deadline_violation', 0.0) > 0.15:
        notes.append('deadline_violation_high: tighten deadline-aware reward and candidate completion features')
    if fail_rates.get('reserve_failed', 0.0) > 0.10:
        notes.append('reserve_failed_high: improve congestion/load balancing reward and MLU penalty')
    if override > 0.35:
        notes.append('fallback_override_high: anneal hard fallback or convert it to teacher regularization')

    for task_type in ('cmt', 'cit', 'ht'):
        key = f'{task_type}_success_rate'
        if row.get(key, {}).get('mean', 1.0) < 0.65:
            notes.append(f'{task_type}_weak: inspect type-specific reward weights and task sampling')

    return notes


def write_summary_csv(path, summary):
    if path is None:
        return
    output_path = resolve_path(path)
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    fields = [
        'task_config', 'topology', 'method', 'num_runs', 'num_tasks',
        'success_rate_mean', 'success_rate_ci95',
        'completion_time_mean', 'max_link_util_mean',
        'task_throughput_mean', 'success_throughput_mean',
        'admission_wait_time_per_task_mean', 'admission_wait_time_fraction_mean',
        'admission_rejects_per_task_mean', 'action_overridden_ratio_mean',
        'admission_queue_avg_len_mean', 'admission_queue_max_len_mean',
        'admission_queue_drops_per_task_mean', 'admission_queue_timeouts_per_task_mean',
        'admission_queue_wait_time_per_task_mean',
        'queue_active_tasks_mean', 'queue_next_release_delay_mean',
        'avg_service_chain_length_mean', 'avg_success_service_chain_length_mean',
        'fail_reasons', 'diagnosis',
    ]
    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in summary:
            writer.writerow({
                'task_config': row['task_config'],
                'topology': row['topology'],
                'method': row['method'],
                'num_runs': row['num_runs'],
                'num_tasks': row['num_tasks'],
                'success_rate_mean': row.get('success_rate', {}).get('mean'),
                'success_rate_ci95': row.get('success_rate', {}).get('ci95'),
                'completion_time_mean': row.get('completion_time', {}).get('mean'),
                'max_link_util_mean': row.get('max_link_util', {}).get('mean'),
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
                'avg_service_chain_length_mean': row.get('avg_service_chain_length', {}).get('mean'),
                'avg_success_service_chain_length_mean': row.get('avg_success_service_chain_length', {}).get('mean'),
                'fail_reasons': json.dumps(row.get('fail_reasons', {}), sort_keys=True),
                'diagnosis': '; '.join(row.get('diagnosis', [])),
            })
    print(f'Saved canonical summary CSV to {output_path}', flush=True)


def cli_has_option(option_name):
    prefix = f'{option_name}='
    return any(arg == option_name or arg.startswith(prefix) for arg in sys.argv[1:])


def main():
    parser = argparse.ArgumentParser(description='Canonical CPN macro evaluation')
    parser.add_argument('--suite', default='custom', choices=['custom', *sorted(SUITE_PRESETS.keys())])
    parser.add_argument('--topos', nargs='+', default=['Abi', 'GEA', 'DialtelecomCz'])
    parser.add_argument('--task-configs', nargs='+', default=['shieldroute/configs/cpn_task_standard.yaml'])
    parser.add_argument('--train-config', default='shieldroute/configs/cpn_train_fast.yaml')
    parser.add_argument('--methods', nargs='+', default=['sp_node', 'wp_node', 'safe_node'])
    parser.add_argument('--skip-methods', action='store_true',
                        help='Skip heuristic/baseline methods and run only policies passed with --policy.')
    parser.add_argument('--policy', action='append', default=[],
                        help='Optional policy spec: name=gat,path=shieldroute/model/x,use_gat=true,gat_layers=2')
    parser.add_argument('--train-config-override', action='append', default=[],
                        help='Override flat train config values, for example enable_admission_wait=true')
    parser.add_argument('--task-config-override', action='append', default=[],
                        help='Override task config values, including dotted keys such as trace_workload.path=...')
    parser.add_argument('--num-tasks', type=int, default=2000)
    parser.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument('--compute-config', default=None)
    parser.add_argument('--output', default='shieldroute/analysis/canonical_eval_results.json')
    parser.add_argument('--summary-csv', default=None)
    args = parser.parse_args()

    if args.suite != 'custom':
        preset = SUITE_PRESETS[args.suite]
        if not cli_has_option('--topos'):
            args.topos = list(preset['topos'])
        if not cli_has_option('--task-configs'):
            args.task_configs = list(preset['task_configs'])
        if not cli_has_option('--methods'):
            args.methods = list(preset['methods'])
        if not cli_has_option('--seeds'):
            args.seeds = list(preset['seeds'])
        if not cli_has_option('--num-tasks'):
            args.num_tasks = int(preset['num_tasks'])
        if not cli_has_option('--train-config-override'):
            args.train_config_override = list(preset.get('train_config_overrides', []))
        if not cli_has_option('--task-config-override'):
            args.task_config_override = list(preset.get('task_config_overrides', []))

    os.environ.setdefault('MPLCONFIGDIR', '/tmp/macro_matplotlib')
    device = torch.device('cpu')
    train_cfg = apply_config_overrides(load_yaml(args.train_config), args.train_config_override)
    policies = [parse_policy_spec(spec) for spec in args.policy]

    runs = []
    for task_config_path in args.task_configs:
        task_cfg = apply_config_overrides(load_yaml(task_config_path), args.task_config_override)
        task_config_name = os.path.basename(task_config_path)

        for topo in args.topos:
            for seed in args.seeds:
                if not args.skip_methods:
                    for method in args.methods:
                        eval_args = EvalArgs(topo, seed, method, train_cfg, args.compute_config)
                        env = CPNEnv(eval_args, task_cfg, train_cfg, eval_args.compute_config)
                        env_meta = env.setup(topo)
                        normalized_method = env_meta['benchmark_mode']
                        metrics = run_eval(env, None, args.num_tasks, device)
                        runs.append({
                            'task_config': task_config_name,
                            'topology': topo,
                            'seed': seed,
                            'method': normalized_method,
                            'raw_method': method,
                            'metrics': metrics,
                        })
                        print(
                            f"{task_config_name} {topo} {normalized_method} seed={seed}: "
                            f"SR={metrics['scheduling_success_rate'] * 100:.2f}% "
                            f"MLU={metrics['max_link_util']:.4f}",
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
                        'task_config': task_config_name,
                        'topology': topo,
                        'seed': seed,
                        'method': policy_spec['name'],
                        'raw_method': 'policy',
                        'policy': {
                            'path': policy_spec['path'],
                            'use_gat': policy_spec['use_gat'],
                            'gat_layers': policy_spec['gat_layers'],
                            'use_transformer': policy_spec.get('use_transformer'),
                            'transformer_layers': policy_spec.get('transformer_layers'),
                            'transformer_use_distance_bias': policy_spec.get('transformer_use_distance_bias'),
                            'transformer_distance_bias_weight': policy_spec.get('transformer_distance_bias_weight'),
                            'transformer_attn_radius': policy_spec.get('transformer_attn_radius'),
                            **load_info,
                        },
                        'metrics': metrics,
                    })
                    print(
                        f"{task_config_name} {topo} {policy_spec['name']} seed={seed}: "
                        f"SR={metrics['scheduling_success_rate'] * 100:.2f}% "
                        f"MLU={metrics['max_link_util']:.4f}",
                        flush=True,
                    )

    result = {
        'config': {
            'topos': args.topos,
            'task_configs': args.task_configs,
            'train_config': args.train_config,
            'methods': args.methods,
            'train_config_overrides': parse_config_overrides(args.train_config_override),
            'task_config_overrides': parse_config_overrides(args.task_config_override),
            'num_tasks': args.num_tasks,
            'seeds': args.seeds,
            'suite': args.suite,
            'skip_methods': bool(args.skip_methods),
        },
        'runs': runs,
        'summary': summarize_runs(runs),
    }

    output_path = resolve_path(args.output)
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(result, f, indent=2)
    print(f'Saved canonical evaluation to {output_path}', flush=True)
    write_summary_csv(args.summary_csv, result['summary'])


if __name__ == '__main__':
    main()
