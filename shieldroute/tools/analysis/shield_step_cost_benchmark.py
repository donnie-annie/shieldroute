import argparse
import csv
import json
import os
import statistics
import sys
import time

import torch


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
MACRO_ROOT = os.path.abspath(os.path.join(THIS_DIR, '../..'))
sys.path.insert(0, MACRO_ROOT)

from canonical_eval import EvalArgs, load_policy, load_yaml, move_obs_to_device, parse_policy_spec, resolve_path  # noqa: E402
from net_env.cpn_env import CPNEnv  # noqa: E402
from tools.policy.risk_shield import (  # noqa: E402
    candidate_risk_label,
    load_risk_model,
    risk_score_for_candidate,
    risk_scores,
)


def mean_p95(values):
    if not values:
        return 0.0, 0.0
    if len(values) < 20:
        return float(statistics.mean(values)), float(max(values))
    return float(statistics.mean(values)), float(statistics.quantiles(values, n=20)[18])


def benchmark_topology(args, topo, device, task_cfg, train_cfg, policy_spec, risk_model):
    eval_args = EvalArgs(topo, args.seed, 'none', train_cfg, args.compute_config, policy_spec['use_gat'], policy_spec['gat_layers'])
    env = CPNEnv(eval_args, task_cfg, train_cfg, eval_args.compute_config)
    env_meta = env.setup(topo)
    policy, _load_info = load_policy(policy_spec, env_meta, device)
    obs = move_obs_to_device(env.reset_task(), device)
    with torch.no_grad():
        _value, action, _logp = policy.act(obs, deterministic=True)
    selected_idx = max(0, min(int(action.item()), int(obs['candidate_nodes'].numel()) - 1))

    for _ in range(args.warmup):
        _ = risk_score_for_candidate(risk_model, obs, selected_idx, env=env, selected=True)
        _ = risk_scores(risk_model, obs, env=env, selected_idx=selected_idx)

    selected_times = []
    full_times = []
    audit_label_times = []
    for _ in range(args.repetitions):
        started = time.perf_counter()
        _ = risk_score_for_candidate(risk_model, obs, selected_idx, env=env, selected=True)
        selected_times.append(1000.0 * (time.perf_counter() - started))

        started = time.perf_counter()
        _scores = risk_scores(risk_model, obs, env=env, selected_idx=selected_idx)
        full_times.append(1000.0 * (time.perf_counter() - started))

        legal = obs['legal_action_mask'] > 0
        task = env.current_task
        current_node = env.current_node
        candidates = [int(item.item()) for item in obs['candidate_nodes']]
        started = time.perf_counter()
        _labels = [
            candidate_risk_label(env, task, current_node, cand, float(legal[idx].item()))
            for idx, cand in enumerate(candidates)
        ]
        audit_label_times.append(1000.0 * (time.perf_counter() - started))

    selected_mean, selected_p95 = mean_p95(selected_times)
    full_mean, full_p95 = mean_p95(full_times)
    label_mean, label_p95 = mean_p95(audit_label_times)
    return {
        'topology': topo,
        'seed': int(args.seed),
        'candidate_count': int(obs['candidate_nodes'].numel()),
        'selected_idx': int(selected_idx),
        'selected_score_ms_mean': selected_mean,
        'selected_score_ms_p95': selected_p95,
        'full_score_ms_mean': full_mean,
        'full_score_ms_p95': full_p95,
        'audit_label_ms_mean': label_mean,
        'audit_label_ms_p95': label_p95,
        'repetitions': int(args.repetitions),
        'warmup': int(args.warmup),
    }


def write_csv(path, rows):
    output = resolve_path(path)
    output_dir = os.path.dirname(output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    fields = [
        'topology',
        'seed',
        'candidate_count',
        'selected_idx',
        'selected_score_ms_mean',
        'selected_score_ms_p95',
        'full_score_ms_mean',
        'full_score_ms_p95',
        'audit_label_ms_mean',
        'audit_label_ms_p95',
        'repetitions',
        'warmup',
    ]
    with open(output, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})
    print(f'Saved shield step-cost CSV to {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description='Isolated per-observation risk-shield step-cost benchmark.')
    parser.add_argument('--topos', nargs='+', required=True)
    parser.add_argument('--task-config', default='shieldroute/configs/cpn_task_standard.yaml')
    parser.add_argument('--train-config', default='shieldroute/configs/cpn_train_bc_finetune_reward_v2_no_wait.yaml')
    parser.add_argument('--policy', required=True)
    parser.add_argument('--risk-model', required=True)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--repetitions', type=int, default=200)
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--compute-config', default=None)
    parser.add_argument('--output-json', default='shieldroute/analysis/effect_validation/shield_step_cost_benchmark.json')
    parser.add_argument('--output-csv', default='shieldroute/analysis/effect_validation/shield_step_cost_benchmark.csv')
    args = parser.parse_args()

    device = torch.device('cpu')
    task_cfg = load_yaml(args.task_config)
    train_cfg = load_yaml(args.train_config)
    policy_spec = parse_policy_spec(args.policy)
    risk_model, _threshold = load_risk_model(args.risk_model)

    rows = []
    for topo in args.topos:
        row = benchmark_topology(args, topo, device, task_cfg, train_cfg, policy_spec, risk_model)
        rows.append(row)
        print(
            f"{topo}: candidates={row['candidate_count']} "
            f"selected={row['selected_score_ms_mean']:.3f} ms "
            f"full={row['full_score_ms_mean']:.3f} ms "
            f"audit_label={row['audit_label_ms_mean']:.3f} ms",
            flush=True,
        )

    output_json = resolve_path(args.output_json)
    output_dir = os.path.dirname(output_json)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output_json, 'w') as f:
        json.dump({'config': vars(args), 'rows': rows}, f, indent=2)
    print(f'Saved shield step-cost JSON to {output_json}', flush=True)
    write_csv(args.output_csv, rows)


if __name__ == '__main__':
    main()
