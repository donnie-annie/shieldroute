import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import torch
import yaml


THIS_DIR = Path(__file__).resolve().parent
MACRO_ROOT = THIS_DIR.parents[1]
REPO_ROOT = MACRO_ROOT.parent
sys.path.insert(0, str(MACRO_ROOT))

from canonical_eval import EvalArgs, load_yaml, parse_config_overrides, run_eval, scalar_metrics  # noqa: E402
from net_env.cpn_env import CPNEnv  # noqa: E402


BASE_TASK_TYPES = {
    'CIT': {
        'prob': 1.0,
        'localreward_weights': [1.8, 0.2],
        'globalreward_weights': [2.5, 0.5],
        'compute_workload': [1600.0, 1600.0],
        'data_size': [5.0, 5.0],
        'bandwidth_demand': [10.0, 10.0],
        'deadline': [18.0, 18.0],
        'min_compute': [20.0, 20.0],
        'memory_demand': [20.0, 20.0],
        'gpu_demand': [0.5, 0.5],
        'service_chain_length': [2, 2],
        'chain_compute_multiplier': [1.0, 1.0],
        'chain_data_multiplier': [1.0, 1.0],
        'success_deadline_ratio_threshold': 0.90,
        'success_deadline_ratio_penalty': 0.50,
        'tx_deadline_ratio_threshold': 0.20,
        'tx_deadline_ratio_penalty': 0.30,
        'delay_scales': {'tx': 1.0, 'compute': 1.0},
    },
    'CMT': {
        'prob': 0.0,
        'localreward_weights': [0.2, 1.8],
        'globalreward_weights': [0.5, 2.5],
        'compute_workload': [1600.0, 1600.0],
        'data_size': [5.0, 5.0],
        'bandwidth_demand': [10.0, 10.0],
        'deadline': [18.0, 18.0],
        'min_compute': [20.0, 20.0],
        'memory_demand': [20.0, 20.0],
        'gpu_demand': [0.5, 0.5],
        'service_chain_length': [2, 2],
        'chain_compute_multiplier': [1.0, 1.0],
        'chain_data_multiplier': [1.0, 1.0],
        'delay_scales': {'tx': 1.0, 'compute': 1.0},
    },
    'HT': {
        'prob': 0.0,
        'localreward_weights': [1.0, 1.0],
        'globalreward_weights': [1.5, 1.5],
        'compute_workload': [1600.0, 1600.0],
        'data_size': [5.0, 5.0],
        'bandwidth_demand': [10.0, 10.0],
        'deadline': [18.0, 18.0],
        'min_compute': [20.0, 20.0],
        'memory_demand': [20.0, 20.0],
        'gpu_demand': [0.5, 0.5],
        'service_chain_length': [2, 2],
        'chain_compute_multiplier': [1.0, 1.0],
        'chain_data_multiplier': [1.0, 1.0],
        'delay_scales': {'tx': 1.0, 'compute': 1.0},
    },
}


def read_topology(topo):
    path = REPO_ROOT / 'topology' / topo / 'Topology.txt'
    with open(path) as f:
        n, edge_count = map(int, f.readline().split()[:2])
        adj = [[] for _ in range(n)]
        for _ in range(edge_count):
            u, v, _delay, _cap, _loss = f.readline().split()
            u = int(u) - 1
            v = int(v) - 1
            adj[u].append(v)
            adj[v].append(u)
    return adj


def bfs_dist(adj, src):
    dist = [math.inf] * len(adj)
    dist[src] = 0
    q = deque([src])
    while q:
        node = q.popleft()
        for nb in adj[node]:
            if dist[nb] != math.inf:
                continue
            dist[nb] = dist[node] + 1
            q.append(nb)
    return dist


def choose_nodes(adj, source_count):
    degrees = [len(nbs) for nbs in adj]
    cloud = max(range(len(adj)), key=lambda idx: (degrees[idx], -idx))
    dist = bfs_dist(adj, cloud)
    sources = [
        idx
        for idx in range(len(adj))
        if idx != cloud and math.isfinite(dist[idx]) and dist[idx] >= 1
    ]
    sources.sort(key=lambda idx: (-dist[idx], degrees[idx], idx))
    if len(sources) < source_count:
        raise ValueError(f'Only {len(sources)} source nodes available, need {source_count}')
    return cloud, sources[:source_count], dist


def write_compute(path, node_count, cloud, sources, cloud_compute, edge_compute):
    path.parent.mkdir(parents=True, exist_ok=True)
    source_set = set(sources)
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['node_id', 'is_compute', 'role', 'total_compute'])
        for node in range(node_count):
            if node == cloud:
                writer.writerow([node, 1, 'cloud', cloud_compute])
            elif node in source_set:
                writer.writerow([node, 1, 'edge', edge_compute])
            else:
                writer.writerow([node, 0, 'transit', 0])


def write_trace(path, sources, cloud, num_tasks, args):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        'trace_id',
        'arrival_time',
        'src',
        'dst',
        'task_type',
        'data_size',
        'bandwidth_demand',
        'compute_workload',
        'deadline',
        'min_compute',
        'memory_demand',
        'gpu_demand',
        'service_chain_length',
        'traffic_src_raw',
        'traffic_dst_raw',
        'traffic_source',
        'workload_source',
    ]
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for idx in range(num_tasks):
            src = sources[idx % len(sources)]
            writer.writerow({
                'trace_id': idx,
                'arrival_time': idx,
                'src': src,
                'dst': cloud,
                'task_type': 'CIT',
                'data_size': args.data_size,
                'bandwidth_demand': args.bandwidth,
                'compute_workload': args.compute_workload,
                'deadline': args.deadline,
                'min_compute': args.min_compute,
                'memory_demand': args.memory,
                'gpu_demand': args.gpu,
                'service_chain_length': args.chain_length,
                'traffic_src_raw': f'node{src}',
                'traffic_dst_raw': f'node{cloud}',
                'traffic_source': 'synthetic',
                'workload_source': 'sp_hotspot_multitopo',
            })


def write_task_config(path, trace_path, args):
    path.parent.mkdir(parents=True, exist_ok=True)
    task_types = yaml.safe_load(yaml.safe_dump(BASE_TASK_TYPES))
    for cfg in task_types.values():
        cfg['compute_workload'] = [float(args.compute_workload), float(args.compute_workload)]
        cfg['data_size'] = [float(args.data_size), float(args.data_size)]
        cfg['bandwidth_demand'] = [float(args.bandwidth), float(args.bandwidth)]
        cfg['deadline'] = [float(args.deadline), float(args.deadline)]
        cfg['min_compute'] = [float(args.min_compute), float(args.min_compute)]
        cfg['memory_demand'] = [float(args.memory), float(args.memory)]
        cfg['gpu_demand'] = [float(args.gpu), float(args.gpu)]
        cfg['service_chain_length'] = [int(args.chain_length), int(args.chain_length)]
    config = {
        'trace_workload': {
            'enabled': True,
            'path': str(trace_path.relative_to(REPO_ROOT)),
            'repeat': True,
            'use_arrival_time': True,
            'start_offset_by_seed': False,
            'time_scale': 1.0,
        },
        'task_types': task_types,
    }
    with open(path, 'w') as f:
        yaml.safe_dump(config, f, sort_keys=False)


def mean_ci(values):
    arr = np.array(values, dtype=np.float64)
    mean = float(np.mean(arr)) if len(arr) else 0.0
    if len(arr) <= 1:
        return mean, 0.0
    std = float(np.std(arr, ddof=1))
    return mean, float(1.96 * std / math.sqrt(len(arr)))


def summarize(runs):
    grouped = defaultdict(list)
    fail_reasons = defaultdict(lambda: defaultdict(int))
    task_counts = defaultdict(int)
    for run in runs:
        key = (run['topology'], run['method'])
        grouped[key].append(scalar_metrics(run['metrics']))
        task_counts[key] += int(run['metrics'].get('num_tasks', 0))
        for reason, count in run['metrics'].get('fail_reasons', {}).items():
            fail_reasons[key][reason] += int(count)

    summary = []
    fields = [
        'success_rate',
        'success_throughput',
        'completion_time',
        'max_link_util',
        'max_node_util',
        'queue_active_tasks',
        'queue_next_release_delay',
        'avg_service_chain_length',
        'cit_success_rate',
        'admission_rejects_per_task',
    ]
    for key in sorted(grouped):
        topology, method = key
        metrics = grouped[key]
        row = {'topology': topology, 'method': method, 'num_runs': len(metrics)}
        row['num_tasks'] = int(task_counts[key])
        row['fail_reasons'] = dict(sorted(fail_reasons[key].items()))
        for field in fields:
            values = [m.get(field, 0.0) for m in metrics]
            row[f'{field}_mean'], row[f'{field}_ci95'] = mean_ci(values)
        summary.append(row)
    return summary


def write_summary_csv(path, summary, scenario_meta):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fields = [
        'topology',
        'cloud_node',
        'source_nodes',
        'method',
        'num_runs',
        'num_tasks',
        'success_rate_mean',
        'success_rate_ci95',
        'success_throughput_mean',
        'completion_time_mean',
        'max_link_util_mean',
        'max_node_util_mean',
        'queue_active_tasks_mean',
        'avg_service_chain_length_mean',
        'cit_success_rate_mean',
        'admission_rejects_per_task_mean',
        'fail_reasons',
    ]
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in summary:
            meta = scenario_meta[row['topology']]
            writer.writerow({
                'topology': row['topology'],
                'cloud_node': meta['cloud_node'],
                'source_nodes': json.dumps(meta['source_nodes']),
                'method': row['method'],
                'num_runs': row['num_runs'],
                'num_tasks': row['num_tasks'],
                'success_rate_mean': row['success_rate_mean'],
                'success_rate_ci95': row['success_rate_ci95'],
                'success_throughput_mean': row['success_throughput_mean'],
                'completion_time_mean': row['completion_time_mean'],
                'max_link_util_mean': row['max_link_util_mean'],
                'max_node_util_mean': row['max_node_util_mean'],
                'queue_active_tasks_mean': row['queue_active_tasks_mean'],
                'avg_service_chain_length_mean': row['avg_service_chain_length_mean'],
                'cit_success_rate_mean': row['cit_success_rate_mean'],
                'admission_rejects_per_task_mean': row['admission_rejects_per_task_mean'],
                'fail_reasons': json.dumps(row['fail_reasons'], sort_keys=True),
            })


def main():
    parser = argparse.ArgumentParser(description='Generate and evaluate SP hotspot diagnostics across topologies.')
    parser.add_argument('--topos', nargs='+', default=['Abi', 'GEA', 'DialtelecomCz'])
    parser.add_argument('--methods', nargs='+', default=['sp_node', 'safe_node', 'balanced', 'horizon'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3])
    parser.add_argument('--num-tasks', type=int, default=30)
    parser.add_argument('--source-count', type=int, default=10)
    parser.add_argument('--train-config', default='shieldroute/configs/cpn_train_advanced_sim.yaml')
    parser.add_argument('--scenario-dir', default='shieldroute/analysis/effect_validation/sp_hotspot_scenarios')
    parser.add_argument('--output-json', default='shieldroute/analysis/effect_validation/sp_multires_hotspot_multitopo_30x3.json')
    parser.add_argument('--summary-csv', default='shieldroute/analysis/effect_validation/sp_multires_hotspot_multitopo_30x3.csv')
    parser.add_argument('--train-config-override', action='append', default=[])
    parser.add_argument('--cloud-compute', type=float, default=2000.0)
    parser.add_argument('--edge-compute', type=float, default=80.0)
    parser.add_argument('--compute-workload', type=float, default=1600.0)
    parser.add_argument('--data-size', type=float, default=5.0)
    parser.add_argument('--bandwidth', type=float, default=10.0)
    parser.add_argument('--deadline', type=float, default=18.0)
    parser.add_argument('--min-compute', type=float, default=20.0)
    parser.add_argument('--memory', type=float, default=20.0)
    parser.add_argument('--gpu', type=float, default=0.5)
    parser.add_argument('--chain-length', type=int, default=2)
    args = parser.parse_args()

    device = torch.device('cpu')
    base_train_cfg = load_yaml(args.train_config)
    train_cfg = dict(base_train_cfg)
    train_cfg.update({
        'enable_admission_control': False,
        'enable_policy_actionable_admission': False,
        'enable_admission_wait': False,
        'admission_wait_max_cycles': 0,
        'enable_service_chain': True,
        'enable_multi_resource': True,
        'enable_dynamic_perturbations': True,
        'dynamic_link_failure_prob': 0.02,
        'dynamic_node_failure_prob': 0.01,
        'adaptive_compute_max_factor': 20.0,
        'task_duration_scale': 8.0,
        'ksp_num_paths': 2,
    })
    train_cfg.update(parse_config_overrides(args.train_config_override))

    scenario_root = REPO_ROOT / args.scenario_dir
    runs = []
    scenario_meta = {}
    for topo in args.topos:
        adj = read_topology(topo)
        cloud, sources, dist = choose_nodes(adj, min(args.source_count, len(adj) - 1))
        topo_dir = scenario_root / topo
        compute_path = topo_dir / 'Compute_sp_hotspot.csv'
        trace_path = topo_dir / 'trace_sp_hotspot.csv'
        task_config_path = topo_dir / 'cpn_task_sp_hotspot.yaml'
        write_compute(compute_path, len(adj), cloud, sources, args.cloud_compute, args.edge_compute)
        write_trace(trace_path, sources, cloud, args.num_tasks, args)
        write_task_config(task_config_path, trace_path, args)
        scenario_meta[topo] = {
            'cloud_node': int(cloud),
            'source_nodes': [int(src) for src in sources],
            'source_dist_to_cloud': {str(src): int(dist[src]) for src in sources},
            'compute_path': str(compute_path.relative_to(REPO_ROOT)),
            'trace_path': str(trace_path.relative_to(REPO_ROOT)),
            'task_config_path': str(task_config_path.relative_to(REPO_ROOT)),
        }

        task_cfg = load_yaml(str(task_config_path))
        for seed in args.seeds:
            for method in args.methods:
                eval_args = EvalArgs(topo, seed, method, train_cfg, str(compute_path))
                env = CPNEnv(eval_args, task_cfg, train_cfg, eval_args.compute_config)
                env_meta = env.setup(topo)
                normalized_method = env_meta['benchmark_mode']
                metrics = run_eval(env, None, args.num_tasks, device)
                runs.append({
                    'topology': topo,
                    'seed': int(seed),
                    'method': normalized_method,
                    'raw_method': method,
                    'scenario': scenario_meta[topo],
                    'metrics': metrics,
                })
                print(
                    f'{topo} {normalized_method} seed={seed}: '
                    f"SR={metrics['scheduling_success_rate'] * 100:.2f}% "
                    f"T={metrics.get('completion_time', 0.0):.2f} "
                    f"fail={metrics.get('fail_reasons', {})}",
                    flush=True,
                )

    summary = summarize(runs)
    output = {
        'config': vars(args),
        'train_config_overrides': {
            key: train_cfg[key]
            for key in sorted(train_cfg)
            if key in {
                'enable_admission_control',
                'enable_policy_actionable_admission',
                'enable_admission_wait',
                'admission_wait_max_cycles',
                'enable_service_chain',
                'enable_multi_resource',
                'enable_dynamic_perturbations',
                'dynamic_link_failure_prob',
                'dynamic_node_failure_prob',
                'adaptive_compute_max_factor',
                'task_duration_scale',
                'ksp_num_paths',
            }
        },
        'scenario_meta': scenario_meta,
        'runs': runs,
        'summary': summary,
    }
    output_json = REPO_ROOT / args.output_json
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, 'w') as f:
        json.dump(output, f, indent=2)
    write_summary_csv(REPO_ROOT / args.summary_csv, summary, scenario_meta)
    print(f'Saved {output_json}', flush=True)
    print(f'Saved {REPO_ROOT / args.summary_csv}', flush=True)


if __name__ == '__main__':
    main()
