import argparse
import copy
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from itertools import product

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
MACRO_ROOT = os.path.abspath(os.path.join(THIS_DIR, '../..'))
REPO_ROOT = os.path.abspath(os.path.join(MACRO_ROOT, '..'))
sys.path.insert(0, MACRO_ROOT)

from canonical_eval import (  # noqa: E402
    EvalArgs,
    apply_config_overrides,
    diagnose_summary_row,
    load_policy,
    load_yaml,
    move_obs_to_device,
    parse_policy_spec,
    resolve_path,
    scalar_metrics,
)
from net_env.cpn_env import CPNEnv  # noqa: E402


ACCEPT = 0
WAIT = 1
DROP = 2
ACTION_NAMES = ['accept', 'wait', 'drop']
DEFAULT_PRESSURE_EDGES = [0.25, 0.5, 0.75]
DEFAULT_SLA_WEIGHTS = {
    'drop': 0.25,
    'wait': 0.25,
    'deadline': 1.0,
    'unsafe': 1.0,
}


class AdmissionHeadMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim=96):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, x):
        return self.net(x)


class TwoStageAdmissionMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim=96):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.gate_head = nn.Linear(hidden_dim, 1)
        self.wait_head = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        h = self.backbone(x)
        return self.gate_head(h).squeeze(-1), self.wait_head(h).squeeze(-1)


class CounterfactualAdmissionMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim=96):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, x):
        return self.net(x)


def _norm(value, lo, hi):
    return float((float(value) - float(lo)) / (float(hi) - float(lo) + 1e-6))


def parse_pressure_edges(value):
    if value in ('', None):
        return list(DEFAULT_PRESSURE_EDGES)
    if isinstance(value, (list, tuple)):
        raw_edges = value
    else:
        raw_edges = str(value).split(',')
    edges = sorted(float(edge) for edge in raw_edges if str(edge).strip() != '')
    return [edge for edge in edges if 0.0 < edge < 1.0]


def admission_pressure_value(env):
    summary = env._active_resource_queue_summary()
    active_scale = max(1.0, float(env.node_num))
    event_scale = max(1.0, float(env.node_num * 2))
    return float(
        max(
            max(0.0, float(summary.get('used_compute_fraction', 0.0))),
            max(0.0, float(summary.get('pending_compute_fraction', 0.0))),
            max(0.0, float(summary.get('max_link_util', 0.0))),
            max(0.0, float(summary.get('max_node_util', 0.0))),
            min(1.0, float(summary.get('active_tasks', 0.0)) / active_scale),
            min(1.0, float(summary.get('active_events', 0.0)) / event_scale),
        )
    )


def pressure_bucket_name(pressure, edges):
    lo = 0.0
    for idx, hi in enumerate(edges):
        if pressure < hi:
            return f'p{idx}_{lo:.2f}_{hi:.2f}'
        lo = hi
    return f'p{len(edges)}_{lo:.2f}_1.00'


def parse_optional_float_grid(value):
    if value is None:
        return [None]
    if isinstance(value, (list, tuple)):
        raw_values = value
    else:
        raw_values = str(value).split(',')
    parsed = []
    for raw in raw_values:
        token = str(raw).strip().lower()
        if token in ('', 'none', 'null', 'na'):
            parsed.append(None)
        else:
            parsed.append(float(token))
    return parsed or [None]


def format_optional_float(value):
    if value is None:
        return 'none'
    return f'{float(value):.3g}'.replace('-', 'm').replace('.', 'p')


def _sla_weights_from_args(args):
    return {
        'drop': float(getattr(args, 'sla_drop_weight', DEFAULT_SLA_WEIGHTS['drop'])),
        'wait': float(getattr(args, 'sla_wait_weight', DEFAULT_SLA_WEIGHTS['wait'])),
        'deadline': float(getattr(args, 'sla_deadline_weight', DEFAULT_SLA_WEIGHTS['deadline'])),
        'unsafe': float(getattr(args, 'sla_unsafe_weight', DEFAULT_SLA_WEIGHTS['unsafe'])),
    }


def counterfactual_calibration_label(calibration):
    calibration = calibration or {}
    return (
        f"ab{format_optional_float(calibration.get('accept_bias', 0.0))}_"
        f"wb{format_optional_float(calibration.get('wait_bias', 0.0))}_"
        f"db{format_optional_float(calibration.get('drop_bias', 0.0))}_"
        f"dmax{format_optional_float(calibration.get('max_drop_fraction'))}_"
        f"wmax{format_optional_float(calibration.get('max_wait_action_ratio'))}_"
        f"dlmax{format_optional_float(calibration.get('max_deadline_drop_fraction'))}"
    )


def iter_counterfactual_calibration_grid(args):
    for accept_bias, wait_bias, drop_bias, max_drop, max_wait, max_deadline in product(
        parse_optional_float_grid(args.accept_bias_grid),
        parse_optional_float_grid(args.wait_bias_grid),
        parse_optional_float_grid(args.drop_bias_grid),
        parse_optional_float_grid(args.max_drop_fraction_grid),
        parse_optional_float_grid(args.max_wait_action_ratio_grid),
        parse_optional_float_grid(args.max_deadline_drop_fraction_grid),
    ):
        calibration = {
            'accept_bias': float(accept_bias or 0.0),
            'wait_bias': float(wait_bias or 0.0),
            'drop_bias': float(drop_bias or 0.0),
            'max_drop_fraction': max_drop,
            'max_wait_action_ratio': max_wait,
            'max_deadline_drop_fraction': max_deadline,
        }
        yield counterfactual_calibration_label(calibration), calibration


def admission_sla_score(metrics, learned, weights=None):
    weights = weights or DEFAULT_SLA_WEIGHTS
    wait_fraction = float(metrics.get('admission', {}).get('wait_time_fraction', 0.0))
    return float(
        float(learned.get('offered_success_rate', 0.0))
        - float(weights.get('drop', 0.0)) * float(learned.get('drop_fraction', 0.0))
        - float(weights.get('wait', 0.0)) * wait_fraction
        - float(weights.get('deadline', 0.0)) * float(learned.get('deadline_drop_fraction', 0.0))
        - float(weights.get('unsafe', 0.0)) * float(learned.get('unsafe_accept_ratio', 0.0))
    )


def admission_feature(env, task, waited_time=0.0, queue_len=0.0, wait_cycles=0.0):
    type_onehot = {
        'CMT': [1.0, 0.0, 0.0],
        'CIT': [0.0, 1.0, 0.0],
        'HT': [0.0, 0.0, 1.0],
    }[task.task_type]
    summary = env._active_resource_queue_summary()
    max_compute = float(np.max(env.node_total_compute) + 1e-6)
    max_bw = float(np.max(env.link_capacity) + 1e-6)
    deadline_scale = max(float(getattr(env, '_task_feat_deadline_max', task.deadline)), 1e-6)
    active_task_scale = max(1.0, float(env.node_num))
    active_event_scale = max(1.0, float(env.node_num * 2))
    queue_size_scale = max(1.0, float(getattr(env, 'queue_admission_max_size', 1)))

    return torch.tensor(
        [
            _norm(task.data_size, env._task_feat_data_min, env._task_feat_data_max),
            _norm(task.compute_workload, env._task_feat_workload_min, env._task_feat_workload_max),
            _norm(task.deadline, env._task_feat_deadline_min, env._task_feat_deadline_max),
            _norm(task.min_compute, env._task_feat_min_compute_min, env._task_feat_min_compute_max),
            min(1.0, float(task.bandwidth_demand) / max_bw),
            min(1.0, float(task.min_compute) / max_compute),
            min(1.0, float(task.memory_demand) / max(float(np.max(env.node_total_memory) + 1e-6), 1e-6))
            if env.enable_multi_resource else 0.0,
            min(1.0, float(task.gpu_demand) / max(float(np.max(env.node_total_gpu) + 1e-6), 1e-6))
            if env.enable_multi_resource else 0.0,
            min(1.0, float(task.service_chain_length) / 8.0),
            *type_onehot,
            min(1.0, float(waited_time) / max(float(task.deadline) + float(waited_time), 1e-6)),
            min(1.0, float(wait_cycles) / max(1.0, float(env.admission_wait_max_cycles))),
            min(1.0, float(queue_len) / queue_size_scale),
            min(1.0, summary['active_tasks'] / active_task_scale),
            min(1.0, summary['active_events'] / active_event_scale),
            min(1.0, summary['next_release_delay'] / deadline_scale),
            min(1.0, summary['avg_release_delay'] / deadline_scale),
            min(1.0, summary['max_release_delay'] / deadline_scale),
            min(1.0, max(0.0, summary['pending_compute_fraction'])),
            min(1.0, max(0.0, summary['used_compute_fraction'])),
            min(1.0, max(0.0, summary['max_link_util'])),
            min(1.0, max(0.0, summary['max_node_util'])),
            min(1.0, float(env.current_time) / max(float(env.metrics.get('num_tasks', 0) + 1), 1.0)),
        ],
        dtype=torch.float32,
    )


def check_admissible_now(env, task):
    saved_task = env.current_task
    saved_node = env.current_node
    saved_hops = env.current_max_hops_per_task
    saved_path = list(getattr(task, 'path', []))
    saved_visited = list(getattr(task, 'visited_mask', []))
    try:
        return bool(env._task_is_admissible_now(task))
    finally:
        env.current_task = saved_task
        env.current_node = saved_node
        env.current_max_hops_per_task = saved_hops
        task.path = saved_path
        task.visited_mask = saved_visited


def can_wait_until_admissible(env, task, max_wait_cycles):
    if not env.active_task_heap or max_wait_cycles <= 0:
        return False
    try:
        sim_env = copy.deepcopy(env)
        sim_task = copy.deepcopy(task)
        waited = 0.0
        for _ in range(max_wait_cycles):
            if not sim_env.active_task_heap:
                return False
            next_release_time = max(float(sim_env.current_time), float(sim_env.active_task_heap[0].finish_time))
            if next_release_time <= sim_env.current_time:
                next_release_time = sim_env.current_time + 1e-6
            wait_delta = next_release_time - sim_env.current_time
            waited += wait_delta
            sim_env.current_time = next_release_time
            sim_env._release_finished_tasks(sim_env.current_time)
            sim_env._invalidate_bfs_cache()
            if sim_env.enable_queue_deadline_aging:
                sim_task.deadline = max(0.0, float(task.deadline) - waited)
                if sim_task.deadline <= 1e-6:
                    return False
            if check_admissible_now(sim_env, sim_task):
                return True
        return False
    except Exception:
        next_delay = max(0.0, float(env.active_task_heap[0].finish_time) - float(env.current_time))
        return bool(next_delay > 0.0 and next_delay < float(task.deadline))


def oracle_label(env, task):
    if check_admissible_now(env, task):
        return ACCEPT
    if can_wait_until_admissible(env, task, int(env.admission_wait_max_cycles)):
        return WAIT
    return DROP


def rollout_task_from_obs(env, obs, policy, device):
    obs = move_obs_to_device(obs, device)
    done = False
    final_info = {}
    total_reward = 0.0
    while not done:
        if policy is None:
            action_idx = None
        else:
            with torch.no_grad():
                _value, action, _logp = policy.act(obs, deterministic=True)
            action_idx = int(action.item())
        next_obs, reward, done, info = env.step(action_idx)
        total_reward += float(reward)
        final_info = info or {}
        if not done:
            obs = move_obs_to_device(next_obs, device)
    return final_info, total_reward


def rollout_from_obs(env, obs, policy, device):
    rollout_task_from_obs(env, obs, policy, device)


def rollout_one_task(env, policy, device):
    rollout_from_obs(env, env.reset_task(), policy, device)


def collect_dataset(args):
    device = torch.device('cpu')
    task_cfg = load_yaml(args.task_config)
    train_cfg = apply_config_overrides(load_yaml(args.train_config), args.train_config_override)
    policy_spec = parse_policy_spec(args.policy) if args.policy else None

    xs = []
    ys = []
    label_counts = Counter()
    metadata = []
    for topo in args.topos:
        for seed in args.seeds:
            eval_args = EvalArgs(
                topo,
                seed,
                args.rollin_method if policy_spec is None else 'none',
                train_cfg,
                args.compute_config,
                use_gat=policy_spec['use_gat'] if policy_spec else None,
                gat_layers=policy_spec['gat_layers'] if policy_spec else None,
            )
            env = CPNEnv(eval_args, task_cfg, train_cfg, eval_args.compute_config)
            env_meta = env.setup(topo)
            policy = None
            if policy_spec is not None:
                policy, _load_info = load_policy(policy_spec, env_meta, device)

            env.reset()
            for _ in range(args.num_tasks):
                env._release_finished_tasks(env.current_time)
                env._refresh_dynamic_perturbations()
                env._invalidate_bfs_cache()
                queue_len_hint = 0.0
                for _sample in range(args.samples_per_state):
                    candidate = env._generate_task()
                    label = oracle_label(env, candidate)
                    xs.append(admission_feature(env, candidate, queue_len=queue_len_hint))
                    ys.append(label)
                    label_counts[label] += 1
                    if label != ACCEPT:
                        queue_len_hint = min(
                            float(getattr(env, 'queue_admission_max_size', args.samples_per_state)),
                            queue_len_hint + 1.0,
                        )
                accepted_obs = env.reset_task()
                accepted = env.current_task
                xs.append(
                    admission_feature(
                        env,
                        accepted,
                        waited_time=float(getattr(accepted, 'admission_wait_time', 0.0)),
                        wait_cycles=float(getattr(accepted, 'admission_wait_cycles', 0)),
                    )
                )
                ys.append(ACCEPT)
                label_counts[ACCEPT] += 1
                rollout_from_obs(env, accepted_obs, policy, device)

            metrics = env.get_metrics()
            metadata.append({'topology': topo, 'seed': seed, 'metrics': metrics})
            readable_counts = {ACTION_NAMES[k]: int(v) for k, v in sorted(label_counts.items())}
            print(f"collected {topo} seed={seed}: samples={len(xs)} labels={readable_counts}", flush=True)

    if not xs:
        raise RuntimeError('No admission samples collected.')
    x = torch.stack(xs).float()
    y = torch.tensor(ys, dtype=torch.long)
    output = resolve_path(args.output)
    output_dir = os.path.dirname(output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    torch.save(
        {
            'x': x,
            'y': y,
            'feature_dim': int(x.size(1)),
            'label_counts': {ACTION_NAMES[k]: int(v) for k, v in sorted(label_counts.items())},
            'metadata': metadata,
        },
        output,
    )
    print(
        f"Saved learned-admission dataset to {output} samples={x.size(0)} "
        f"feature_dim={x.size(1)} labels={{"
        + ', '.join(f'{ACTION_NAMES[k]}:{int(v)}' for k, v in sorted(label_counts.items()))
        + "}",
        flush=True,
    )


def _wait_penalty(waited_time, original_deadline, wait_penalty):
    wait_ratio = float(waited_time) / max(float(original_deadline) + float(waited_time), 1e-6)
    return float(wait_penalty) * wait_ratio


def _score_drop(waited_time, original_deadline, args):
    return -float(args.drop_penalty) - _wait_penalty(waited_time, original_deadline, args.wait_penalty)


def _score_accept_rollout(env, task, policy, device, waited_time, wait_cycles, original_deadline, args):
    if not check_admissible_now(env, task):
        return (
            -float(args.failure_penalty)
            - _wait_penalty(waited_time, original_deadline, args.wait_penalty)
            - float(args.invalid_action_margin)
        )

    task.admission_wait_time = float(waited_time)
    task.admission_wait_cycles = int(wait_cycles)
    env._initialize_task_state(task)
    obs = env._build_obs(env.current_task, env.current_node)
    info, _reward = rollout_task_from_obs(env, obs, policy, device)
    wait_cost = _wait_penalty(waited_time, original_deadline, args.wait_penalty)

    if bool(info.get('success', False)) or bool(getattr(task, 'success', False)):
        completion = float(getattr(task, 'completion_time', info.get('completion_time', 0.0)))
        completion_ratio = completion / max(float(original_deadline), 1e-6)
        return float(args.success_reward) - wait_cost - float(args.completion_penalty) * min(2.0, completion_ratio)
    return -float(args.failure_penalty) - wait_cost - float(args.invalid_action_margin)


def _score_accept_counterfactual(env, task, policy, device, args):
    sim_env = copy.deepcopy(env)
    sim_task = copy.deepcopy(task)
    return _score_accept_rollout(
        sim_env,
        sim_task,
        policy,
        device,
        waited_time=0.0,
        wait_cycles=0,
        original_deadline=float(task.deadline),
        args=args,
    )


def _score_wait_counterfactual(env, task, policy, device, args):
    max_wait_cycles = max(0, int(args.max_wait_cycles))
    if not env.active_task_heap or max_wait_cycles <= 0:
        return _score_drop(0.0, float(task.deadline), args) - float(args.invalid_action_margin)

    sim_env = copy.deepcopy(env)
    sim_task = copy.deepcopy(task)
    original_deadline = float(sim_task.deadline)
    waited_time = 0.0
    for wait_cycles in range(1, max_wait_cycles + 1):
        if not sim_env.active_task_heap:
            return _score_drop(waited_time, original_deadline, args)
        next_release_time = max(float(sim_env.current_time), float(sim_env.active_task_heap[0].finish_time))
        if next_release_time <= sim_env.current_time:
            next_release_time = sim_env.current_time + 1e-6
        wait_delta = next_release_time - sim_env.current_time
        waited_time += wait_delta
        sim_env.current_time = next_release_time
        sim_env._release_finished_tasks(sim_env.current_time)
        sim_env._refresh_dynamic_perturbations()
        sim_env._invalidate_bfs_cache()
        if sim_env.enable_queue_deadline_aging:
            sim_task.deadline = max(0.0, original_deadline - waited_time)
            if sim_task.deadline <= 1e-6:
                return _score_drop(waited_time, original_deadline, args)
        if check_admissible_now(sim_env, sim_task):
            return _score_accept_rollout(
                sim_env,
                sim_task,
                policy,
                device,
                waited_time=waited_time,
                wait_cycles=wait_cycles,
                original_deadline=original_deadline,
                args=args,
            )
    return _score_drop(waited_time, original_deadline, args)


def counterfactual_action_values(env, task, policy, device, args):
    return torch.tensor(
        [
            _score_accept_counterfactual(env, task, policy, device, args),
            _score_wait_counterfactual(env, task, policy, device, args),
            _score_drop(0.0, float(task.deadline), args),
        ],
        dtype=torch.float32,
    )


def collect_counterfactual_dataset(args):
    device = torch.device('cpu')
    task_cfg = load_yaml(args.task_config)
    train_cfg = apply_config_overrides(load_yaml(args.train_config), args.train_config_override)
    policy_spec = parse_policy_spec(args.policy) if args.policy else None

    xs = []
    qs = []
    best_counts = Counter()
    metadata = []
    for topo in args.topos:
        for seed in args.seeds:
            eval_args = EvalArgs(
                topo,
                seed,
                args.rollin_method if policy_spec is None else 'none',
                train_cfg,
                args.compute_config,
                use_gat=policy_spec['use_gat'] if policy_spec else None,
                gat_layers=policy_spec['gat_layers'] if policy_spec else None,
            )
            env = CPNEnv(eval_args, task_cfg, train_cfg, eval_args.compute_config)
            env_meta = env.setup(topo)
            policy = None
            if policy_spec is not None:
                policy, _load_info = load_policy(policy_spec, env_meta, device)

            env.reset()
            for _ in range(args.num_tasks):
                env._release_finished_tasks(env.current_time)
                env._refresh_dynamic_perturbations()
                env._invalidate_bfs_cache()
                queue_len_hint = 0.0
                for _sample in range(args.samples_per_state):
                    candidate = env._generate_task()
                    values = counterfactual_action_values(env, candidate, policy, device, args)
                    xs.append(admission_feature(env, candidate, queue_len=queue_len_hint))
                    qs.append(values)
                    best_action = int(torch.argmax(values).item())
                    best_counts[best_action] += 1
                    if best_action != ACCEPT:
                        queue_len_hint = min(
                            float(getattr(env, 'queue_admission_max_size', args.samples_per_state)),
                            queue_len_hint + 1.0,
                        )
                rollout_one_task(env, policy, device)

            metrics = env.get_metrics()
            metadata.append({'topology': topo, 'seed': seed, 'metrics': metrics})
            readable_counts = {ACTION_NAMES[k]: int(v) for k, v in sorted(best_counts.items())}
            print(f"collected_cf {topo} seed={seed}: samples={len(xs)} best_actions={readable_counts}", flush=True)

    if not xs:
        raise RuntimeError('No counterfactual admission samples collected.')
    x = torch.stack(xs).float()
    q = torch.stack(qs).float()
    output = resolve_path(args.output)
    output_dir = os.path.dirname(output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    torch.save(
        {
            'x': x,
            'q': q,
            'y': torch.argmax(q, dim=-1).long(),
            'feature_dim': int(x.size(1)),
            'best_action_counts': {ACTION_NAMES[k]: int(v) for k, v in sorted(best_counts.items())},
            'metadata': metadata,
            'objective': {
                'success_reward': float(args.success_reward),
                'drop_penalty': float(args.drop_penalty),
                'failure_penalty': float(args.failure_penalty),
                'wait_penalty': float(args.wait_penalty),
                'completion_penalty': float(args.completion_penalty),
                'invalid_action_margin': float(args.invalid_action_margin),
                'max_wait_cycles': int(args.max_wait_cycles),
            },
        },
        output,
    )
    print(
        f"Saved counterfactual admission dataset to {output} samples={x.size(0)} "
        f"feature_dim={x.size(1)} best_actions={{"
        + ', '.join(f'{ACTION_NAMES[k]}:{int(v)}' for k, v in sorted(best_counts.items()))
        + "}",
        flush=True,
    )


def collect_balanced_counterfactual_dataset(args):
    device = torch.device('cpu')
    task_cfg = load_yaml(args.task_config)
    train_cfg = apply_config_overrides(load_yaml(args.train_config), args.train_config_override)
    policy_spec = parse_policy_spec(args.policy) if args.policy else None

    xs = []
    qs = []
    kept_counts = Counter()
    seen_counts = Counter()
    metadata = []
    target_per_action = max(1, int(args.target_per_action))
    max_seen = max(1, int(args.max_seen_per_action))

    for topo in args.topos:
        for seed in args.seeds:
            eval_args = EvalArgs(
                topo,
                seed,
                args.rollin_method if policy_spec is None else 'none',
                train_cfg,
                args.compute_config,
                use_gat=policy_spec['use_gat'] if policy_spec else None,
                gat_layers=policy_spec['gat_layers'] if policy_spec else None,
            )
            env = CPNEnv(eval_args, task_cfg, train_cfg, eval_args.compute_config)
            env_meta = env.setup(topo)
            policy = None
            if policy_spec is not None:
                policy, _load_info = load_policy(policy_spec, env_meta, device)

            env.reset()
            for _ in range(args.num_tasks):
                if all(kept_counts[action] >= target_per_action for action in range(3)):
                    break
                env._release_finished_tasks(env.current_time)
                env._refresh_dynamic_perturbations()
                env._invalidate_bfs_cache()
                queue_len_hint = 0.0
                for _sample in range(args.samples_per_state):
                    candidate = env._generate_task()
                    values = counterfactual_action_values(env, candidate, policy, device, args)
                    best_action = int(torch.argmax(values).item())
                    seen_counts[best_action] += 1
                    should_keep = (
                        kept_counts[best_action] < target_per_action
                        and seen_counts[best_action] <= max_seen
                    )
                    if should_keep:
                        xs.append(admission_feature(env, candidate, queue_len=queue_len_hint))
                        qs.append(values)
                        kept_counts[best_action] += 1
                    if best_action != ACCEPT:
                        queue_len_hint = min(
                            float(getattr(env, 'queue_admission_max_size', args.samples_per_state)),
                            queue_len_hint + 1.0,
                        )
                rollout_one_task(env, policy, device)

            metrics = env.get_metrics()
            metadata.append({'topology': topo, 'seed': seed, 'metrics': metrics})
            kept_readable = {ACTION_NAMES[k]: int(v) for k, v in sorted(kept_counts.items())}
            seen_readable = {ACTION_NAMES[k]: int(v) for k, v in sorted(seen_counts.items())}
            print(
                f"collected_cf_balanced {topo} seed={seed}: kept={kept_readable} seen={seen_readable}",
                flush=True,
            )

    if not xs:
        raise RuntimeError('No balanced counterfactual admission samples collected.')
    x = torch.stack(xs).float()
    q = torch.stack(qs).float()
    output = resolve_path(args.output)
    output_dir = os.path.dirname(output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    torch.save(
        {
            'x': x,
            'q': q,
            'y': torch.argmax(q, dim=-1).long(),
            'feature_dim': int(x.size(1)),
            'best_action_counts': {ACTION_NAMES[k]: int(v) for k, v in sorted(kept_counts.items())},
            'seen_action_counts': {ACTION_NAMES[k]: int(v) for k, v in sorted(seen_counts.items())},
            'metadata': metadata,
            'objective': {
                'success_reward': float(args.success_reward),
                'drop_penalty': float(args.drop_penalty),
                'failure_penalty': float(args.failure_penalty),
                'wait_penalty': float(args.wait_penalty),
                'completion_penalty': float(args.completion_penalty),
                'invalid_action_margin': float(args.invalid_action_margin),
                'max_wait_cycles': int(args.max_wait_cycles),
                'balanced': True,
                'target_per_action': int(args.target_per_action),
            },
        },
        output,
    )
    print(
        f"Saved balanced counterfactual admission dataset to {output} samples={x.size(0)} "
        f"feature_dim={x.size(1)} kept={{"
        + ', '.join(f'{ACTION_NAMES[k]}:{int(v)}' for k, v in sorted(kept_counts.items()))
        + "} seen={"
        + ', '.join(f'{ACTION_NAMES[k]}:{int(v)}' for k, v in sorted(seen_counts.items()))
        + "}",
        flush=True,
    )


def collect_pressure_counterfactual_dataset(args):
    device = torch.device('cpu')
    task_cfg = load_yaml(args.task_config)
    train_cfg = apply_config_overrides(load_yaml(args.train_config), args.train_config_override)
    policy_spec = parse_policy_spec(args.policy) if args.policy else None

    xs = []
    qs = []
    kept_counts = Counter()
    seen_counts = Counter()
    metadata = []
    pressure_edges = parse_pressure_edges(args.pressure_edges)
    bucket_names = [pressure_bucket_name(edge - 1e-9, pressure_edges) for edge in pressure_edges]
    bucket_names.append(pressure_bucket_name(1.0, pressure_edges))
    target_per_action_bucket = max(1, int(args.target_per_action_bucket))
    max_total_samples = max(1, int(args.max_total_samples))

    def all_targets_met():
        for bucket in bucket_names:
            for action in range(3):
                if kept_counts[(bucket, action)] < target_per_action_bucket:
                    return False
        return True

    for topo in args.topos:
        for seed in args.seeds:
            eval_args = EvalArgs(
                topo,
                seed,
                args.rollin_method if policy_spec is None else 'none',
                train_cfg,
                args.compute_config,
                use_gat=policy_spec['use_gat'] if policy_spec else None,
                gat_layers=policy_spec['gat_layers'] if policy_spec else None,
            )
            env = CPNEnv(eval_args, task_cfg, train_cfg, eval_args.compute_config)
            env_meta = env.setup(topo)
            policy = None
            if policy_spec is not None:
                policy, _load_info = load_policy(policy_spec, env_meta, device)

            env.reset()
            for _ in range(args.num_tasks):
                if all_targets_met() or len(xs) >= max_total_samples:
                    break
                env._release_finished_tasks(env.current_time)
                env._refresh_dynamic_perturbations()
                env._invalidate_bfs_cache()
                pressure = admission_pressure_value(env)
                bucket = pressure_bucket_name(pressure, pressure_edges)
                queue_len_hint = 0.0
                for _sample in range(args.samples_per_state):
                    if len(xs) >= max_total_samples:
                        break
                    candidate = env._generate_task()
                    values = counterfactual_action_values(env, candidate, policy, device, args)
                    best_action = int(torch.argmax(values).item())
                    key = (bucket, best_action)
                    seen_counts[key] += 1
                    if kept_counts[key] < target_per_action_bucket:
                        xs.append(admission_feature(env, candidate, queue_len=queue_len_hint))
                        qs.append(values)
                        kept_counts[key] += 1
                    if best_action != ACCEPT:
                        queue_len_hint = min(
                            float(getattr(env, 'queue_admission_max_size', args.samples_per_state)),
                            queue_len_hint + 1.0,
                        )
                rollout_one_task(env, policy, device)

            metrics = env.get_metrics()
            metadata.append({'topology': topo, 'seed': seed, 'metrics': metrics})
            kept_readable = {
                f'{bucket}:{ACTION_NAMES[action]}': int(kept_counts[(bucket, action)])
                for bucket in bucket_names
                for action in range(3)
                if kept_counts[(bucket, action)] > 0
            }
            seen_readable = {
                f'{bucket}:{ACTION_NAMES[action]}': int(seen_counts[(bucket, action)])
                for bucket in bucket_names
                for action in range(3)
                if seen_counts[(bucket, action)] > 0
            }
            print(
                f"collected_cf_pressure {topo} seed={seed}: samples={len(xs)} "
                f"kept={kept_readable} seen={seen_readable}",
                flush=True,
            )

    if not xs:
        raise RuntimeError('No pressure-stratified counterfactual admission samples collected.')
    x = torch.stack(xs).float()
    q = torch.stack(qs).float()
    kept_by_action = Counter()
    seen_by_action = Counter()
    for (_bucket, action), count in kept_counts.items():
        kept_by_action[action] += int(count)
    for (_bucket, action), count in seen_counts.items():
        seen_by_action[action] += int(count)

    output = resolve_path(args.output)
    output_dir = os.path.dirname(output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    torch.save(
        {
            'x': x,
            'q': q,
            'y': torch.argmax(q, dim=-1).long(),
            'feature_dim': int(x.size(1)),
            'best_action_counts': {ACTION_NAMES[k]: int(v) for k, v in sorted(kept_by_action.items())},
            'seen_action_counts': {ACTION_NAMES[k]: int(v) for k, v in sorted(seen_by_action.items())},
            'pressure_bucket_counts': {
                f'{bucket}:{ACTION_NAMES[action]}': int(kept_counts[(bucket, action)])
                for bucket in bucket_names
                for action in range(3)
            },
            'pressure_bucket_seen_counts': {
                f'{bucket}:{ACTION_NAMES[action]}': int(seen_counts[(bucket, action)])
                for bucket in bucket_names
                for action in range(3)
            },
            'pressure_edges': pressure_edges,
            'metadata': metadata,
            'objective': {
                'success_reward': float(args.success_reward),
                'drop_penalty': float(args.drop_penalty),
                'failure_penalty': float(args.failure_penalty),
                'wait_penalty': float(args.wait_penalty),
                'completion_penalty': float(args.completion_penalty),
                'invalid_action_margin': float(args.invalid_action_margin),
                'max_wait_cycles': int(args.max_wait_cycles),
                'pressure_stratified': True,
                'target_per_action_bucket': int(args.target_per_action_bucket),
                'pressure_edges': pressure_edges,
            },
        },
        output,
    )
    print(
        f"Saved pressure-stratified counterfactual admission dataset to {output} samples={x.size(0)} "
        f"feature_dim={x.size(1)} kept={{"
        + ', '.join(f'{ACTION_NAMES[k]}:{int(v)}' for k, v in sorted(kept_by_action.items()))
        + "} seen={"
        + ', '.join(f'{ACTION_NAMES[k]}:{int(v)}' for k, v in sorted(seen_by_action.items()))
        + "}",
        flush=True,
    )


def train_model(args):
    dataset = torch.load(resolve_path(args.dataset), map_location='cpu')
    x = dataset['x'].float()
    y = dataset['y'].long()
    model = AdmissionHeadMLP(int(dataset['feature_dim']), hidden_dim=args.hidden_dim)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    counts = torch.bincount(y, minlength=3).float()
    class_weight = (counts.sum() / torch.clamp(counts, min=1.0)).clamp(max=args.max_class_weight)
    class_weight = class_weight / class_weight.mean()

    rng = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(x.size(0), generator=rng)
    split = max(1, int(0.8 * x.size(0)))
    train_idx = indices[:split]
    val_idx = indices[split:]

    for epoch in range(args.epochs):
        perm = train_idx[torch.randperm(train_idx.numel(), generator=rng)]
        losses = []
        for start in range(0, perm.numel(), args.batch_size):
            batch_idx = perm[start:start + args.batch_size]
            logits = model(x[batch_idx])
            loss = F.cross_entropy(logits, y[batch_idx], weight=class_weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        with torch.no_grad():
            eval_idx = val_idx if val_idx.numel() else train_idx
            logits = model(x[eval_idx])
            pred = torch.argmax(logits, dim=-1)
            target = y[eval_idx]
            acc = float((pred == target).float().mean().item())
            per_class = []
            for cls in range(3):
                mask = target == cls
                if torch.any(mask):
                    per_class.append(f'{ACTION_NAMES[cls]}_recall={float((pred[mask] == cls).float().mean().item()):.4f}')
        print(f"epoch={epoch + 1}/{args.epochs} loss={np.mean(losses):.4f} val_acc={acc:.4f} {' '.join(per_class)}", flush=True)

    output = resolve_path(args.output)
    output_dir = os.path.dirname(output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    torch.save(
        {
            'state_dict': model.state_dict(),
            'feature_dim': int(dataset['feature_dim']),
            'hidden_dim': int(args.hidden_dim),
            'dataset': args.dataset,
            'label_counts': dataset.get('label_counts', {}),
        },
        output,
    )
    print(f'Saved learned-admission model to {output}')


def load_admission_model(path):
    payload = torch.load(resolve_path(path), map_location='cpu')
    model = AdmissionHeadMLP(int(payload['feature_dim']), hidden_dim=int(payload.get('hidden_dim', 96)))
    model.load_state_dict(payload['state_dict'])
    model.eval()
    return model


def train_two_stage_model(args):
    dataset = torch.load(resolve_path(args.dataset), map_location='cpu')
    x = dataset['x'].float()
    y = dataset['y'].long()
    gate_y = (y == ACCEPT).float()
    wait_mask = y != ACCEPT
    wait_y = (y == WAIT).float()

    model = TwoStageAdmissionMLP(int(dataset['feature_dim']), hidden_dim=args.hidden_dim)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    gate_pos = torch.clamp(gate_y.sum(), min=1.0)
    gate_neg = torch.clamp(torch.tensor(float(gate_y.numel())) - gate_pos, min=1.0)
    gate_pos_weight = torch.clamp(gate_neg / gate_pos, max=args.max_pos_weight)
    wait_pos = torch.clamp(wait_y[wait_mask].sum(), min=1.0) if torch.any(wait_mask) else torch.tensor(1.0)
    wait_neg = torch.clamp(wait_mask.float().sum() - wait_pos, min=1.0)
    wait_pos_weight = torch.clamp(wait_neg / wait_pos, max=args.max_pos_weight)

    rng = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(x.size(0), generator=rng)
    split = max(1, int(0.8 * x.size(0)))
    train_idx = indices[:split]
    val_idx = indices[split:]

    for epoch in range(args.epochs):
        perm = train_idx[torch.randperm(train_idx.numel(), generator=rng)]
        losses = []
        for start in range(0, perm.numel(), args.batch_size):
            batch_idx = perm[start:start + args.batch_size]
            gate_logit, wait_logit = model(x[batch_idx])
            gate_loss = F.binary_cross_entropy_with_logits(
                gate_logit,
                gate_y[batch_idx],
                pos_weight=gate_pos_weight,
            )
            batch_wait_mask = wait_mask[batch_idx]
            if torch.any(batch_wait_mask):
                wait_loss = F.binary_cross_entropy_with_logits(
                    wait_logit[batch_wait_mask],
                    wait_y[batch_idx][batch_wait_mask],
                    pos_weight=wait_pos_weight,
                )
            else:
                wait_loss = torch.zeros((), dtype=torch.float32)
            loss = gate_loss + args.wait_loss_coef * wait_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))

        with torch.no_grad():
            eval_idx = val_idx if val_idx.numel() else train_idx
            gate_logit, wait_logit = model(x[eval_idx])
            gate_pred = torch.sigmoid(gate_logit) >= args.gate_threshold
            gate_target = gate_y[eval_idx] > 0.5
            gate_acc = float((gate_pred == gate_target).float().mean().item())
            gate_recall = float(((gate_pred & gate_target).float().sum().item()) / max(1.0, float(gate_target.float().sum().item())))
            nonaccept = wait_mask[eval_idx]
            if torch.any(nonaccept):
                wait_pred = torch.sigmoid(wait_logit[nonaccept]) >= args.wait_threshold
                wait_target = wait_y[eval_idx][nonaccept] > 0.5
                wait_acc = float((wait_pred == wait_target).float().mean().item())
                wait_recall = float(((wait_pred & wait_target).float().sum().item()) / max(1.0, float(wait_target.float().sum().item())))
            else:
                wait_acc = 0.0
                wait_recall = 0.0
        print(
            f"epoch={epoch + 1}/{args.epochs} loss={np.mean(losses):.4f} "
            f"gate_acc={gate_acc:.4f} gate_recall={gate_recall:.4f} "
            f"wait_acc={wait_acc:.4f} wait_recall={wait_recall:.4f}",
            flush=True,
        )

    output = resolve_path(args.output)
    output_dir = os.path.dirname(output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    torch.save(
        {
            'state_dict': model.state_dict(),
            'feature_dim': int(dataset['feature_dim']),
            'hidden_dim': int(args.hidden_dim),
            'dataset': args.dataset,
            'label_counts': dataset.get('label_counts', {}),
            'gate_threshold': float(args.gate_threshold),
            'wait_threshold': float(args.wait_threshold),
        },
        output,
    )
    print(f'Saved two-stage admission model to {output}')


def load_two_stage_admission_model(path):
    payload = torch.load(resolve_path(path), map_location='cpu')
    model = TwoStageAdmissionMLP(int(payload['feature_dim']), hidden_dim=int(payload.get('hidden_dim', 96)))
    model.load_state_dict(payload['state_dict'])
    model.eval()
    thresholds = {
        'gate': float(payload.get('gate_threshold', 0.5)),
        'wait': float(payload.get('wait_threshold', 0.5)),
    }
    return model, thresholds


def train_counterfactual_model(args):
    dataset = torch.load(resolve_path(args.dataset), map_location='cpu')
    x = dataset['x'].float()
    q = dataset['q'].float()
    y = torch.argmax(q, dim=-1).long()
    model = CounterfactualAdmissionMLP(int(dataset['feature_dim']), hidden_dim=args.hidden_dim)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    rng = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(x.size(0), generator=rng)
    split = max(1, int(0.8 * x.size(0)))
    train_idx = indices[:split]
    val_idx = indices[split:]

    for epoch in range(args.epochs):
        perm = train_idx[torch.randperm(train_idx.numel(), generator=rng)]
        losses = []
        for start in range(0, perm.numel(), args.batch_size):
            batch_idx = perm[start:start + args.batch_size]
            pred_q = model(x[batch_idx])
            value_loss = F.smooth_l1_loss(pred_q, q[batch_idx])
            policy_loss = F.cross_entropy(pred_q / max(float(args.ce_temperature), 1e-6), y[batch_idx])
            loss = value_loss + float(args.ce_coef) * policy_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))

        with torch.no_grad():
            eval_idx = val_idx if val_idx.numel() else train_idx
            pred_q = model(x[eval_idx])
            pred = torch.argmax(pred_q, dim=-1)
            target = y[eval_idx]
            acc = float((pred == target).float().mean().item())
            mse = float(F.mse_loss(pred_q, q[eval_idx]).item())
            per_class = []
            for cls in range(3):
                mask = target == cls
                if torch.any(mask):
                    recall = float((pred[mask] == cls).float().mean().item())
                    per_class.append(f'{ACTION_NAMES[cls]}_recall={recall:.4f}')
        print(
            f"epoch={epoch + 1}/{args.epochs} loss={np.mean(losses):.4f} "
            f"val_acc={acc:.4f} val_mse={mse:.4f} {' '.join(per_class)}",
            flush=True,
        )

    output = resolve_path(args.output)
    output_dir = os.path.dirname(output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    torch.save(
        {
            'state_dict': model.state_dict(),
            'feature_dim': int(dataset['feature_dim']),
            'hidden_dim': int(args.hidden_dim),
            'dataset': args.dataset,
            'best_action_counts': dataset.get('best_action_counts', {}),
            'objective': dataset.get('objective', {}),
        },
        output,
    )
    print(f'Saved counterfactual admission model to {output}')


def load_counterfactual_admission_model(path):
    payload = torch.load(resolve_path(path), map_location='cpu')
    model = CounterfactualAdmissionMLP(int(payload['feature_dim']), hidden_dim=int(payload.get('hidden_dim', 96)))
    model.load_state_dict(payload['state_dict'])
    model.eval()
    return model, payload.get('objective', {})


def predict_admission(model, env, task, waited_time=0.0, queue_len=0.0, wait_cycles=0.0):
    feat = admission_feature(env, task, waited_time=waited_time, queue_len=queue_len, wait_cycles=wait_cycles).unsqueeze(0)
    with torch.no_grad():
        logits = model(feat)
        probs = torch.softmax(logits, dim=-1).squeeze(0)
    action = int(torch.argmax(probs).item())
    return action, probs


def predict_two_stage_admission(model, env, task, waited_time=0.0, queue_len=0.0, wait_cycles=0.0):
    feat = admission_feature(env, task, waited_time=waited_time, queue_len=queue_len, wait_cycles=wait_cycles).unsqueeze(0)
    with torch.no_grad():
        gate_logit, wait_logit = model(feat)
        gate_prob = torch.sigmoid(gate_logit).view(-1)[0]
        wait_prob = torch.sigmoid(wait_logit).view(-1)[0]
    return float(gate_prob.item()), float(wait_prob.item())


def predict_counterfactual_admission(model, env, task, waited_time=0.0, queue_len=0.0, wait_cycles=0.0):
    feat = admission_feature(env, task, waited_time=waited_time, queue_len=queue_len, wait_cycles=wait_cycles).unsqueeze(0)
    with torch.no_grad():
        values = model(feat).squeeze(0)
    action = int(torch.argmax(values).item())
    return action, values


def _counterfactual_calibration_from_args(args):
    return {
        'accept_bias': float(getattr(args, 'accept_bias', 0.0)),
        'wait_bias': float(getattr(args, 'wait_bias', 0.0)),
        'drop_bias': float(getattr(args, 'drop_bias', 0.0)),
        'max_drop_fraction': getattr(args, 'max_drop_fraction', None),
        'max_wait_action_ratio': getattr(args, 'max_wait_action_ratio', None),
        'max_deadline_drop_fraction': getattr(args, 'max_deadline_drop_fraction', None),
    }


def _counterfactual_drop_counts(counters):
    drops = int(counters.get('dropped', 0)) + int(counters.get('deadline_aged_drops', 0))
    accepted = int(counters.get('accepted', 0))
    return drops, accepted + drops


def calibrate_counterfactual_values(values, counters=None, calibration=None):
    adjusted = values.clone()
    if not calibration:
        return adjusted
    adjusted[ACCEPT] += float(calibration.get('accept_bias', 0.0))
    adjusted[WAIT] += float(calibration.get('wait_bias', 0.0))
    adjusted[DROP] += float(calibration.get('drop_bias', 0.0))
    max_drop_fraction = calibration.get('max_drop_fraction', None)
    if max_drop_fraction is not None and counters is not None:
        drops, completed = _counterfactual_drop_counts(counters)
        if completed > 0 and float(drops) / float(completed) >= float(max_drop_fraction):
            adjusted[DROP] = torch.tensor(-1e9, dtype=adjusted.dtype)
            counters['drop_budget_blocks'] += 1
    max_wait_action_ratio = calibration.get('max_wait_action_ratio', None)
    if max_wait_action_ratio is not None and counters is not None:
        queries = max(1, int(counters.get('queries', 0)))
        if float(counters.get('wait_actions', 0)) / float(queries) >= float(max_wait_action_ratio):
            adjusted[WAIT] = torch.tensor(-1e9, dtype=adjusted.dtype)
            counters['wait_budget_blocks'] += 1
    max_deadline_drop_fraction = calibration.get('max_deadline_drop_fraction', None)
    if max_deadline_drop_fraction is not None and counters is not None:
        _drops, completed = _counterfactual_drop_counts(counters)
        if completed > 0 and float(counters.get('deadline_aged_drops', 0)) / float(completed) >= float(max_deadline_drop_fraction):
            adjusted[WAIT] = torch.tensor(-1e9, dtype=adjusted.dtype)
            counters['deadline_budget_blocks'] += 1
    return adjusted


def reset_task_with_learned_admission(env, model, max_retries, max_wait_cycles):
    env._release_finished_tasks(env.current_time)
    env._refresh_dynamic_perturbations()
    env._invalidate_bfs_cache()
    env.current_task_overridden = False

    counters = getattr(env, '_learned_admission_counters', None)
    if counters is None:
        counters = Counter()
        env._learned_admission_counters = counters

    max_retries = max(1, int(max_retries))
    max_wait_cycles = max(0, int(max_wait_cycles))
    queue_len_hint = 0.0
    selected = None
    selected_wait = 0.0
    selected_cycles = 0

    for _ in range(max_retries):
        candidate = env._generate_task()
        waited_time = 0.0
        wait_cycles = 0
        while True:
            action, _probs = predict_admission(
                model,
                env,
                candidate,
                waited_time=waited_time,
                queue_len=queue_len_hint,
                wait_cycles=wait_cycles,
            )
            counters[f'pred_{ACTION_NAMES[action]}'] += 1
            counters['queries'] += 1
            admissible = check_admissible_now(env, candidate)

            if action == ACCEPT and admissible:
                selected = candidate
                selected_wait = waited_time
                selected_cycles = wait_cycles
                counters['accepted'] += 1
                break

            if action == ACCEPT and not admissible:
                counters['unsafe_accepts'] += 1

            can_wait = bool(env.active_task_heap and wait_cycles < max_wait_cycles)
            should_wait = action == WAIT
            if should_wait and can_wait:
                next_release_time = max(float(env.current_time), float(env.active_task_heap[0].finish_time))
                if next_release_time <= env.current_time:
                    next_release_time = env.current_time + 1e-6
                wait_delta = next_release_time - env.current_time
                env.runtime_profile['admission_waits'] += 1
                env.runtime_profile['admission_wait_time'] += wait_delta
                env.current_time = next_release_time
                env._release_finished_tasks(env.current_time)
                env._refresh_dynamic_perturbations()
                env._invalidate_bfs_cache()
                waited_time += wait_delta
                wait_cycles += 1
                counters['wait_actions'] += 1
                if env.enable_queue_deadline_aging:
                    candidate.deadline = max(0.0, float(candidate.deadline) - wait_delta)
                    if candidate.deadline <= 1e-6:
                        counters['deadline_aged_drops'] += 1
                        env.runtime_profile['admission_rejects'] += 1
                        env.runtime_profile['admission_queue_dropped'] += 1
                        break
                continue

            env.runtime_profile['admission_rejects'] += 1
            env.runtime_profile['admission_queue_dropped'] += 1
            counters['dropped'] += 1
            queue_len_hint = min(float(env.queue_admission_max_size), queue_len_hint + 1.0)
            break

        if selected is not None:
            break

    if selected is None:
        counters['fallback_original_admission'] += 1
        previous_queue_mode = env.enable_queue_aware_admission
        env.enable_queue_aware_admission = False
        try:
            return env.reset_task()
        finally:
            env.enable_queue_aware_admission = previous_queue_mode

    selected.admission_wait_time = float(selected_wait)
    selected.admission_wait_cycles = int(selected_cycles)
    env._initialize_task_state(selected)
    return env._build_obs(env.current_task, env.current_node)


def reset_task_with_two_stage_admission(env, model, thresholds, max_retries, max_wait_cycles):
    env._release_finished_tasks(env.current_time)
    env._refresh_dynamic_perturbations()
    env._invalidate_bfs_cache()
    env.current_task_overridden = False

    counters = getattr(env, '_learned_admission_counters', None)
    if counters is None:
        counters = Counter()
        env._learned_admission_counters = counters

    gate_threshold = float(thresholds.get('gate', 0.5))
    wait_threshold = float(thresholds.get('wait', 0.5))
    max_retries = max(1, int(max_retries))
    max_wait_cycles = max(0, int(max_wait_cycles))
    queue_len_hint = 0.0
    selected = None
    selected_wait = 0.0
    selected_cycles = 0

    for _ in range(max_retries):
        candidate = env._generate_task()
        waited_time = 0.0
        wait_cycles = 0
        while True:
            gate_prob, wait_prob = predict_two_stage_admission(
                model,
                env,
                candidate,
                waited_time=waited_time,
                queue_len=queue_len_hint,
                wait_cycles=wait_cycles,
            )
            counters['queries'] += 1
            if gate_prob >= gate_threshold:
                counters['pred_accept'] += 1
            elif wait_prob >= wait_threshold:
                counters['pred_wait'] += 1
            else:
                counters['pred_drop'] += 1

            admissible = check_admissible_now(env, candidate)
            if gate_prob >= gate_threshold and admissible:
                selected = candidate
                selected_wait = waited_time
                selected_cycles = wait_cycles
                counters['accepted'] += 1
                break

            if gate_prob >= gate_threshold and not admissible:
                counters['unsafe_accepts'] += 1

            can_wait = bool(env.active_task_heap and wait_cycles < max_wait_cycles)
            if wait_prob >= wait_threshold and can_wait:
                next_release_time = max(float(env.current_time), float(env.active_task_heap[0].finish_time))
                if next_release_time <= env.current_time:
                    next_release_time = env.current_time + 1e-6
                wait_delta = next_release_time - env.current_time
                env.runtime_profile['admission_waits'] += 1
                env.runtime_profile['admission_wait_time'] += wait_delta
                env.current_time = next_release_time
                env._release_finished_tasks(env.current_time)
                env._refresh_dynamic_perturbations()
                env._invalidate_bfs_cache()
                waited_time += wait_delta
                wait_cycles += 1
                counters['wait_actions'] += 1
                if env.enable_queue_deadline_aging:
                    candidate.deadline = max(0.0, float(candidate.deadline) - wait_delta)
                    if candidate.deadline <= 1e-6:
                        counters['deadline_aged_drops'] += 1
                        env.runtime_profile['admission_rejects'] += 1
                        env.runtime_profile['admission_queue_dropped'] += 1
                        break
                continue

            env.runtime_profile['admission_rejects'] += 1
            env.runtime_profile['admission_queue_dropped'] += 1
            counters['dropped'] += 1
            queue_len_hint = min(float(env.queue_admission_max_size), queue_len_hint + 1.0)
            break

        if selected is not None:
            break

    if selected is None:
        counters['fallback_original_admission'] += 1
        previous_queue_mode = env.enable_queue_aware_admission
        env.enable_queue_aware_admission = False
        try:
            return env.reset_task()
        finally:
            env.enable_queue_aware_admission = previous_queue_mode

    selected.admission_wait_time = float(selected_wait)
    selected.admission_wait_cycles = int(selected_cycles)
    env._initialize_task_state(selected)
    return env._build_obs(env.current_task, env.current_node)


def _advance_one_admission_wait(env, candidate, waited_time, wait_cycles, counters):
    next_release_time = max(float(env.current_time), float(env.active_task_heap[0].finish_time))
    if next_release_time <= env.current_time:
        next_release_time = env.current_time + 1e-6
    wait_delta = next_release_time - env.current_time
    env.runtime_profile['admission_waits'] += 1
    env.runtime_profile['admission_wait_time'] += wait_delta
    env.current_time = next_release_time
    env._release_finished_tasks(env.current_time)
    env._refresh_dynamic_perturbations()
    env._invalidate_bfs_cache()
    waited_time += wait_delta
    wait_cycles += 1
    counters['wait_actions'] += 1
    if env.enable_queue_deadline_aging:
        candidate.deadline = max(0.0, float(candidate.deadline) - wait_delta)
        if candidate.deadline <= 1e-6:
            counters['deadline_aged_drops'] += 1
            env.runtime_profile['admission_rejects'] += 1
            env.runtime_profile['admission_queue_dropped'] += 1
            return waited_time, wait_cycles, True
    return waited_time, wait_cycles, False


def reset_task_with_counterfactual_admission(env, model, max_retries, max_wait_cycles, calibration=None):
    env._release_finished_tasks(env.current_time)
    env._refresh_dynamic_perturbations()
    env._invalidate_bfs_cache()
    env.current_task_overridden = False

    counters = getattr(env, '_learned_admission_counters', None)
    if counters is None:
        counters = Counter()
        env._learned_admission_counters = counters

    max_retries = max(1, int(max_retries))
    max_wait_cycles = max(0, int(max_wait_cycles))
    queue_len_hint = 0.0
    selected = None
    selected_wait = 0.0
    selected_cycles = 0

    for _ in range(max_retries):
        candidate = env._generate_task()
        waited_time = 0.0
        wait_cycles = 0
        while True:
            raw_action, values = predict_counterfactual_admission(
                model,
                env,
                candidate,
                waited_time=waited_time,
                queue_len=queue_len_hint,
                wait_cycles=wait_cycles,
            )
            values = calibrate_counterfactual_values(values, counters, calibration)
            raw_action = int(torch.argmax(values).item())
            counters[f'pred_{ACTION_NAMES[raw_action]}'] += 1
            counters['queries'] += 1
            admissible = check_admissible_now(env, candidate)
            if raw_action == ACCEPT and not admissible:
                counters['unsafe_accepts'] += 1

            did_wait = False
            did_drop = False
            drop_counted = False
            for action in torch.argsort(values, descending=True).tolist():
                action = int(action)
                if float(values[action].item()) <= -1e8:
                    continue
                if action == ACCEPT and admissible:
                    selected = candidate
                    selected_wait = waited_time
                    selected_cycles = wait_cycles
                    counters['accepted'] += 1
                    break
                if action == WAIT and env.active_task_heap and wait_cycles < max_wait_cycles:
                    waited_time, wait_cycles, expired = _advance_one_admission_wait(
                        env,
                        candidate,
                        waited_time,
                        wait_cycles,
                        counters,
                    )
                    did_wait = True
                    did_drop = bool(expired)
                    drop_counted = bool(expired)
                    break
                if action == DROP:
                    did_drop = True
                    break
            if selected is not None:
                break
            if did_wait and not did_drop:
                continue

            if not drop_counted:
                env.runtime_profile['admission_rejects'] += 1
                env.runtime_profile['admission_queue_dropped'] += 1
                counters['dropped'] += 1
            queue_len_hint = min(float(env.queue_admission_max_size), queue_len_hint + 1.0)
            break

        if selected is not None:
            break

    if selected is None:
        counters['fallback_original_admission'] += 1
        previous_queue_mode = env.enable_queue_aware_admission
        env.enable_queue_aware_admission = False
        try:
            return env.reset_task()
        finally:
            env.enable_queue_aware_admission = previous_queue_mode

    selected.admission_wait_time = float(selected_wait)
    selected.admission_wait_cycles = int(selected_cycles)
    env._initialize_task_state(selected)
    return env._build_obs(env.current_task, env.current_node)


def attach_learned_admission_metrics(metrics, counters, sla_weights=None):
    queries = max(1, int(counters.get('queries', 0)))
    total_metric_tasks = max(1, int(metrics.get('num_tasks', 0)))
    successful_tasks = int(metrics.get('num_success', 0))
    rejected_candidates = (
        int(counters.get('dropped', 0))
        + int(counters.get('deadline_aged_drops', 0))
    )
    if int(counters.get('arrival_accounting', 0)) > 0:
        offered_candidates = total_metric_tasks
        admitted_tasks = max(1, int(counters.get('accepted', 0)))
        rejected_candidates = max(0, offered_candidates - int(counters.get('accepted', 0)))
    else:
        admitted_tasks = total_metric_tasks
        offered_candidates = max(1, admitted_tasks + rejected_candidates)
    learned = {
        **{key: int(value) for key, value in counters.items()},
        'accept_pred_ratio': float(counters.get('pred_accept', 0) / queries),
        'wait_pred_ratio': float(counters.get('pred_wait', 0) / queries),
        'drop_pred_ratio': float(counters.get('pred_drop', 0) / queries),
        'unsafe_accept_ratio': float(counters.get('unsafe_accepts', 0) / queries),
        'wait_action_ratio': float(counters.get('wait_actions', 0) / queries),
        'deadline_drop_fraction': float(counters.get('deadline_aged_drops', 0) / offered_candidates),
        'drop_budget_block_ratio': float(counters.get('drop_budget_blocks', 0) / queries),
        'wait_budget_block_ratio': float(counters.get('wait_budget_blocks', 0) / queries),
        'deadline_budget_block_ratio': float(counters.get('deadline_budget_blocks', 0) / queries),
        'offered_candidates': int(offered_candidates),
        'admitted_tasks': int(admitted_tasks),
        'rejected_candidates': int(rejected_candidates),
        'candidates_per_admitted_task': float(offered_candidates / admitted_tasks),
        'drop_fraction': float(rejected_candidates / offered_candidates),
        'offered_success_rate': float(successful_tasks / offered_candidates),
    }
    learned['sla_score'] = admission_sla_score(metrics, learned, sla_weights)
    learned['sla_weights'] = dict(sla_weights or DEFAULT_SLA_WEIGHTS)
    metrics['learned_admission'] = learned
    return metrics


def run_eval_with_admission_head(env, policy, model, num_tasks, device, sla_weights=None):
    env.reset()
    env._learned_admission_counters = Counter()
    for _ in range(num_tasks):
        obs = move_obs_to_device(
            reset_task_with_learned_admission(
                env,
                model,
                env.admission_max_retries,
                env.admission_wait_max_cycles,
            ),
            device,
        )
        done = False
        while not done:
            if policy is None:
                action_idx = None
            else:
                with torch.no_grad():
                    _value, action, _logp = policy.act(obs, deterministic=True)
                action_idx = int(action.item())
            next_obs, _reward, done, _info = env.step(action_idx)
            if not done:
                obs = move_obs_to_device(next_obs, device)

    metrics = env.get_metrics()
    counters = dict(env._learned_admission_counters)
    return attach_learned_admission_metrics(metrics, counters, sla_weights=sla_weights)


def run_eval_with_two_stage_admission(env, policy, model, thresholds, num_tasks, device, sla_weights=None):
    env.reset()
    env._learned_admission_counters = Counter()
    for _ in range(num_tasks):
        obs = move_obs_to_device(
            reset_task_with_two_stage_admission(
                env,
                model,
                thresholds,
                env.admission_max_retries,
                env.admission_wait_max_cycles,
            ),
            device,
        )
        done = False
        while not done:
            if policy is None:
                action_idx = None
            else:
                with torch.no_grad():
                    _value, action, _logp = policy.act(obs, deterministic=True)
                action_idx = int(action.item())
            next_obs, _reward, done, _info = env.step(action_idx)
            if not done:
                obs = move_obs_to_device(next_obs, device)

    metrics = env.get_metrics()
    counters = dict(env._learned_admission_counters)
    return attach_learned_admission_metrics(metrics, counters, sla_weights=sla_weights)


def run_eval_with_counterfactual_admission(env, policy, model, num_tasks, device, calibration=None, sla_weights=None):
    env.reset()
    env._learned_admission_counters = Counter()
    for _ in range(num_tasks):
        obs = move_obs_to_device(
            reset_task_with_counterfactual_admission(
                env,
                model,
                env.admission_max_retries,
                env.admission_wait_max_cycles,
                calibration=calibration,
            ),
            device,
        )
        done = False
        while not done:
            if policy is None:
                action_idx = None
            else:
                with torch.no_grad():
                    _value, action, _logp = policy.act(obs, deterministic=True)
                action_idx = int(action.item())
            next_obs, _reward, done, _info = env.step(action_idx)
            if not done:
                obs = move_obs_to_device(next_obs, device)

    metrics = env.get_metrics()
    counters = dict(env._learned_admission_counters)
    return attach_learned_admission_metrics(metrics, counters, sla_weights=sla_weights)


def _finalize_admission_drop(env, task, counters, reason='admission_drop', counted_runtime=False):
    if not counted_runtime:
        env.runtime_profile['admission_rejects'] += 1
        env.runtime_profile['admission_queue_dropped'] += 1
        counters['dropped'] += 1
    task.success = False
    task.fail_reason = reason
    env.current_task = task
    env.current_task_overridden = False
    env._finalize_task(task)
    env.current_time += 1.0


def run_eval_with_counterfactual_arrival_accounting(
    env,
    policy,
    model,
    num_tasks,
    device,
    calibration=None,
    sla_weights=None,
):
    env.reset()
    env._learned_admission_counters = Counter()
    env._learned_admission_counters['arrival_accounting'] = 1
    counters = env._learned_admission_counters
    max_wait_cycles = max(0, int(env.admission_wait_max_cycles))

    for _ in range(num_tasks):
        env._release_finished_tasks(env.current_time)
        env._refresh_dynamic_perturbations()
        env._invalidate_bfs_cache()
        env.current_task_overridden = False
        candidate = env._generate_task()
        waited_time = 0.0
        wait_cycles = 0

        while True:
            raw_action, values = predict_counterfactual_admission(
                model,
                env,
                candidate,
                waited_time=waited_time,
                queue_len=0.0,
                wait_cycles=wait_cycles,
            )
            values = calibrate_counterfactual_values(values, counters, calibration)
            raw_action = int(torch.argmax(values).item())
            counters[f'pred_{ACTION_NAMES[raw_action]}'] += 1
            counters['queries'] += 1
            admissible = check_admissible_now(env, candidate)
            if raw_action == ACCEPT and not admissible:
                counters['unsafe_accepts'] += 1

            handled = False
            for action in torch.argsort(values, descending=True).tolist():
                action = int(action)
                if float(values[action].item()) <= -1e8:
                    continue
                if action == ACCEPT and admissible:
                    candidate.admission_wait_time = float(waited_time)
                    candidate.admission_wait_cycles = int(wait_cycles)
                    counters['accepted'] += 1
                    env._initialize_task_state(candidate)
                    obs = env._build_obs(env.current_task, env.current_node)
                    rollout_task_from_obs(env, obs, policy, device)
                    handled = True
                    break
                if action == WAIT and env.active_task_heap and wait_cycles < max_wait_cycles:
                    waited_time, wait_cycles, expired = _advance_one_admission_wait(
                        env,
                        candidate,
                        waited_time,
                        wait_cycles,
                        counters,
                    )
                    if expired:
                        _finalize_admission_drop(
                            env,
                            candidate,
                            counters,
                            reason='admission_deadline_expired',
                            counted_runtime=True,
                        )
                        handled = True
                    break
                if action == DROP:
                    _finalize_admission_drop(env, candidate, counters)
                    handled = True
                    break

            if handled:
                break
            _finalize_admission_drop(env, candidate, counters)
            break

    metrics = env.get_metrics()
    return attach_learned_admission_metrics(metrics, dict(counters), sla_weights=sla_weights)


def summarize_eval(runs):
    grouped = defaultdict(list)
    fail_reasons = defaultdict(lambda: defaultdict(int))
    task_counts = defaultdict(int)
    for run in runs:
        key = (run['task_config'], run['topology'], run['method'])
        grouped[key].append(run)
        task_counts[key] += int(run['metrics'].get('num_tasks', 0))
        for reason, count in run['metrics'].get('fail_reasons', {}).items():
            fail_reasons[key][reason] += int(count)

    rows = []
    for key, group in sorted(grouped.items()):
        task_config, topology, method = key
        metric_list = [scalar_metrics(item['metrics']) for item in group]
        learned_entries = [item['metrics'].get('learned_admission', {}) for item in group]
        row = {
            'task_config': task_config,
            'topology': topology,
            'method': method,
            'num_runs': len(group),
            'num_tasks': task_counts[key],
            'fail_reasons': dict(sorted(fail_reasons[key].items())),
        }
        row['fail_reason_rates'] = {
            reason: float(count / max(1, task_counts[key]))
            for reason, count in sorted(fail_reasons[key].items())
        }
        for name in sorted(metric_list[0].keys()):
            arr = np.array([m[name] for m in metric_list], dtype=np.float64)
            std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            row[name] = {
                'mean': float(np.mean(arr)),
                'std': std,
                'ci95': float(1.96 * std / np.sqrt(len(arr))) if len(arr) > 1 else 0.0,
            }
        for name in [
            'accept_pred_ratio',
            'wait_pred_ratio',
            'drop_pred_ratio',
            'unsafe_accept_ratio',
            'wait_action_ratio',
            'deadline_drop_fraction',
            'drop_budget_block_ratio',
            'wait_budget_block_ratio',
            'deadline_budget_block_ratio',
            'candidates_per_admitted_task',
            'drop_fraction',
            'offered_success_rate',
            'sla_score',
        ]:
            arr = np.array([float(entry.get(name, 0.0)) for entry in learned_entries], dtype=np.float64)
            row[f'learned_admission_{name}'] = {'mean': float(np.mean(arr))}
        row['diagnosis'] = diagnose_summary_row(row)
        rows.append(row)
    return rows


def write_eval_csv(path, rows):
    if path is None:
        return
    output_path = resolve_path(path)
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    fields = [
        'task_config', 'topology', 'method', 'num_runs', 'num_tasks',
        'success_rate_mean', 'success_rate_ci95', 'success_throughput_mean',
        'completion_time_mean', 'admission_wait_time_fraction_mean',
        'admission_rejects_per_task_mean', 'admission_queue_drops_per_task_mean',
        'learned_admission_accept_pred_ratio_mean',
        'learned_admission_wait_pred_ratio_mean',
        'learned_admission_drop_pred_ratio_mean',
        'learned_admission_unsafe_accept_ratio_mean',
        'learned_admission_wait_action_ratio_mean',
        'learned_admission_deadline_drop_fraction_mean',
        'learned_admission_drop_budget_block_ratio_mean',
        'learned_admission_wait_budget_block_ratio_mean',
        'learned_admission_deadline_budget_block_ratio_mean',
        'learned_admission_candidates_per_admitted_task_mean',
        'learned_admission_drop_fraction_mean',
        'learned_admission_offered_success_rate_mean',
        'learned_admission_sla_score_mean',
        'fail_reasons', 'diagnosis',
    ]
    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                'task_config': row['task_config'],
                'topology': row['topology'],
                'method': row['method'],
                'num_runs': row['num_runs'],
                'num_tasks': row['num_tasks'],
                'success_rate_mean': row.get('success_rate', {}).get('mean'),
                'success_rate_ci95': row.get('success_rate', {}).get('ci95'),
                'success_throughput_mean': row.get('success_throughput', {}).get('mean'),
                'completion_time_mean': row.get('completion_time', {}).get('mean'),
                'admission_wait_time_fraction_mean': row.get('admission_wait_time_fraction', {}).get('mean'),
                'admission_rejects_per_task_mean': row.get('admission_rejects_per_task', {}).get('mean'),
                'admission_queue_drops_per_task_mean': row.get('admission_queue_drops_per_task', {}).get('mean'),
                'learned_admission_accept_pred_ratio_mean': row.get('learned_admission_accept_pred_ratio', {}).get('mean'),
                'learned_admission_wait_pred_ratio_mean': row.get('learned_admission_wait_pred_ratio', {}).get('mean'),
                'learned_admission_drop_pred_ratio_mean': row.get('learned_admission_drop_pred_ratio', {}).get('mean'),
                'learned_admission_unsafe_accept_ratio_mean': row.get('learned_admission_unsafe_accept_ratio', {}).get('mean'),
                'learned_admission_wait_action_ratio_mean': row.get(
                    'learned_admission_wait_action_ratio', {}
                ).get('mean'),
                'learned_admission_deadline_drop_fraction_mean': row.get(
                    'learned_admission_deadline_drop_fraction', {}
                ).get('mean'),
                'learned_admission_drop_budget_block_ratio_mean': row.get(
                    'learned_admission_drop_budget_block_ratio', {}
                ).get('mean'),
                'learned_admission_wait_budget_block_ratio_mean': row.get(
                    'learned_admission_wait_budget_block_ratio', {}
                ).get('mean'),
                'learned_admission_deadline_budget_block_ratio_mean': row.get(
                    'learned_admission_deadline_budget_block_ratio', {}
                ).get('mean'),
                'learned_admission_candidates_per_admitted_task_mean': row.get(
                    'learned_admission_candidates_per_admitted_task', {}
                ).get('mean'),
                'learned_admission_drop_fraction_mean': row.get('learned_admission_drop_fraction', {}).get('mean'),
                'learned_admission_offered_success_rate_mean': row.get(
                    'learned_admission_offered_success_rate', {}
                ).get('mean'),
                'learned_admission_sla_score_mean': row.get('learned_admission_sla_score', {}).get('mean'),
                'fail_reasons': json.dumps(row.get('fail_reasons', {}), sort_keys=True),
                'diagnosis': '; '.join(row.get('diagnosis', [])),
            })
    print(f'Saved learned-admission eval CSV to {output_path}', flush=True)


def eval_model(args):
    device = torch.device('cpu')
    task_cfg = load_yaml(args.task_config)
    train_cfg = apply_config_overrides(load_yaml(args.train_config), args.train_config_override)
    policy_spec = parse_policy_spec(args.policy) if args.policy else None
    model = load_admission_model(args.model)

    runs = []
    for topo in args.topos:
        for seed in args.seeds:
            eval_args = EvalArgs(
                topo,
                seed,
                args.rollout_method if policy_spec is None else 'none',
                train_cfg,
                args.compute_config,
                use_gat=policy_spec['use_gat'] if policy_spec else None,
                gat_layers=policy_spec['gat_layers'] if policy_spec else None,
            )
            env = CPNEnv(eval_args, task_cfg, train_cfg, eval_args.compute_config)
            env_meta = env.setup(topo)
            policy = None
            if policy_spec is not None:
                policy, _load_info = load_policy(policy_spec, env_meta, device)
            metrics = run_eval_with_admission_head(env, policy, model, args.num_tasks, device)
            method = f"{env_meta['benchmark_mode']}_learned_admission" if policy_spec is None else f"{policy_spec['name']}_learned_admission"
            runs.append({
                'task_config': os.path.basename(args.task_config),
                'topology': topo,
                'seed': seed,
                'method': method,
                'metrics': metrics,
            })
            learned = metrics.get('learned_admission', {})
            print(
                f"{topo} {method} seed={seed}: SR={metrics['scheduling_success_rate'] * 100:.2f}% "
                f"TP={metrics.get('success_throughput', 0.0):.4f} "
                f"wait={metrics.get('admission', {}).get('wait_time_fraction', 0.0) * 100:.2f}% "
                f"pred_wait={learned.get('wait_pred_ratio', 0.0) * 100:.2f}%",
                flush=True,
            )

    result = {'runs': runs, 'summary': summarize_eval(runs)}
    output = resolve_path(args.output)
    output_dir = os.path.dirname(output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output, 'w') as f:
        json.dump(result, f, indent=2)
    print(f'Saved learned-admission eval JSON to {output}')
    write_eval_csv(args.summary_csv, result['summary'])


def eval_two_stage_model(args):
    device = torch.device('cpu')
    task_cfg = load_yaml(args.task_config)
    train_cfg = apply_config_overrides(load_yaml(args.train_config), args.train_config_override)
    policy_spec = parse_policy_spec(args.policy) if args.policy else None
    model, saved_thresholds = load_two_stage_admission_model(args.model)
    thresholds = {
        'gate': float(args.gate_threshold if args.gate_threshold is not None else saved_thresholds['gate']),
        'wait': float(args.wait_threshold if args.wait_threshold is not None else saved_thresholds['wait']),
    }

    runs = []
    for topo in args.topos:
        for seed in args.seeds:
            eval_args = EvalArgs(
                topo,
                seed,
                args.rollout_method if policy_spec is None else 'none',
                train_cfg,
                args.compute_config,
                use_gat=policy_spec['use_gat'] if policy_spec else None,
                gat_layers=policy_spec['gat_layers'] if policy_spec else None,
            )
            env = CPNEnv(eval_args, task_cfg, train_cfg, eval_args.compute_config)
            env_meta = env.setup(topo)
            policy = None
            if policy_spec is not None:
                policy, _load_info = load_policy(policy_spec, env_meta, device)
            metrics = run_eval_with_two_stage_admission(env, policy, model, thresholds, args.num_tasks, device)
            method_prefix = env_meta['benchmark_mode'] if policy_spec is None else policy_spec['name']
            method = f'{method_prefix}_two_stage_admission'
            runs.append({
                'task_config': os.path.basename(args.task_config),
                'topology': topo,
                'seed': seed,
                'method': method,
                'metrics': metrics,
            })
            learned = metrics.get('learned_admission', {})
            print(
                f"{topo} {method} seed={seed}: SR={metrics['scheduling_success_rate'] * 100:.2f}% "
                f"TP={metrics.get('success_throughput', 0.0):.4f} "
                f"wait={metrics.get('admission', {}).get('wait_time_fraction', 0.0) * 100:.2f}% "
                f"pred_accept={learned.get('accept_pred_ratio', 0.0) * 100:.2f}% "
                f"pred_wait={learned.get('wait_pred_ratio', 0.0) * 100:.2f}%",
                flush=True,
            )

    result = {'runs': runs, 'summary': summarize_eval(runs), 'thresholds': thresholds}
    output = resolve_path(args.output)
    output_dir = os.path.dirname(output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output, 'w') as f:
        json.dump(result, f, indent=2)
    print(f'Saved two-stage learned-admission eval JSON to {output}')
    write_eval_csv(args.summary_csv, result['summary'])


def eval_counterfactual_model(args):
    device = torch.device('cpu')
    task_cfg = load_yaml(args.task_config)
    train_cfg = apply_config_overrides(load_yaml(args.train_config), args.train_config_override)
    policy_spec = parse_policy_spec(args.policy) if args.policy else None
    model, objective = load_counterfactual_admission_model(args.model)
    calibration = _counterfactual_calibration_from_args(args)
    sla_weights = _sla_weights_from_args(args)

    runs = []
    for topo in args.topos:
        for seed in args.seeds:
            eval_args = EvalArgs(
                topo,
                seed,
                args.rollout_method if policy_spec is None else 'none',
                train_cfg,
                args.compute_config,
                use_gat=policy_spec['use_gat'] if policy_spec else None,
                gat_layers=policy_spec['gat_layers'] if policy_spec else None,
            )
            env = CPNEnv(eval_args, task_cfg, train_cfg, eval_args.compute_config)
            env_meta = env.setup(topo)
            policy = None
            if policy_spec is not None:
                policy, _load_info = load_policy(policy_spec, env_meta, device)
            if args.arrival_accounting:
                metrics = run_eval_with_counterfactual_arrival_accounting(
                    env,
                    policy,
                    model,
                    args.num_tasks,
                    device,
                    calibration=calibration,
                    sla_weights=sla_weights,
                )
            else:
                metrics = run_eval_with_counterfactual_admission(
                    env,
                    policy,
                    model,
                    args.num_tasks,
                    device,
                    calibration=calibration,
                    sla_weights=sla_weights,
                )
            method_prefix = env_meta['benchmark_mode'] if policy_spec is None else policy_spec['name']
            suffix = 'counterfactual_arrival_admission' if args.arrival_accounting else 'counterfactual_admission'
            method = f'{method_prefix}_{suffix}'
            runs.append({
                'task_config': os.path.basename(args.task_config),
                'topology': topo,
                'seed': seed,
                'method': method,
                'metrics': metrics,
            })
            learned = metrics.get('learned_admission', {})
            print(
                f"{topo} {method} seed={seed}: SR={metrics['scheduling_success_rate'] * 100:.2f}% "
                f"TP={metrics.get('success_throughput', 0.0):.4f} "
                f"wait={metrics.get('admission', {}).get('wait_time_fraction', 0.0) * 100:.2f}% "
                f"drop_frac={learned.get('drop_fraction', 0.0) * 100:.2f}% "
                f"offered_sr={learned.get('offered_success_rate', 0.0) * 100:.2f}% "
                f"sla_score={learned.get('sla_score', 0.0):.4f}",
                flush=True,
            )

    result = {
        'runs': runs,
        'summary': summarize_eval(runs),
        'objective': objective,
        'calibration': calibration,
        'sla_weights': sla_weights,
    }
    output = resolve_path(args.output)
    output_dir = os.path.dirname(output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output, 'w') as f:
        json.dump(result, f, indent=2)
    print(f'Saved counterfactual learned-admission eval JSON to {output}')
    write_eval_csv(args.summary_csv, result['summary'])


def sweep_counterfactual_calibration(args):
    device = torch.device('cpu')
    task_cfg = load_yaml(args.task_config)
    train_cfg = apply_config_overrides(load_yaml(args.train_config), args.train_config_override)
    policy_spec = parse_policy_spec(args.policy) if args.policy else None
    model, objective = load_counterfactual_admission_model(args.model)
    sla_weights = _sla_weights_from_args(args)

    calibrations = list(iter_counterfactual_calibration_grid(args))
    if not calibrations:
        raise RuntimeError('No counterfactual calibration settings to sweep.')
    print(f'Sweeping {len(calibrations)} counterfactual admission calibration settings...', flush=True)

    runs = []
    for label, calibration in calibrations:
        for topo in args.topos:
            for seed in args.seeds:
                eval_args = EvalArgs(
                    topo,
                    seed,
                    args.rollout_method if policy_spec is None else 'none',
                    train_cfg,
                    args.compute_config,
                    use_gat=policy_spec['use_gat'] if policy_spec else None,
                    gat_layers=policy_spec['gat_layers'] if policy_spec else None,
                )
                env = CPNEnv(eval_args, task_cfg, train_cfg, eval_args.compute_config)
                env_meta = env.setup(topo)
                policy = None
                if policy_spec is not None:
                    policy, _load_info = load_policy(policy_spec, env_meta, device)
                if args.arrival_accounting:
                    metrics = run_eval_with_counterfactual_arrival_accounting(
                        env,
                        policy,
                        model,
                        args.num_tasks,
                        device,
                        calibration=calibration,
                        sla_weights=sla_weights,
                    )
                    suffix = 'counterfactual_arrival_admission_sweep'
                else:
                    metrics = run_eval_with_counterfactual_admission(
                        env,
                        policy,
                        model,
                        args.num_tasks,
                        device,
                        calibration=calibration,
                        sla_weights=sla_weights,
                    )
                    suffix = 'counterfactual_admission_sweep'
                method_prefix = env_meta['benchmark_mode'] if policy_spec is None else policy_spec['name']
                method = f'{method_prefix}_{suffix}_{label}'
                runs.append({
                    'task_config': os.path.basename(args.task_config),
                    'topology': topo,
                    'seed': seed,
                    'method': method,
                    'calibration_label': label,
                    'calibration': calibration,
                    'metrics': metrics,
                })
                learned = metrics.get('learned_admission', {})
                print(
                    f"{topo} {label} seed={seed}: SR={metrics['scheduling_success_rate'] * 100:.2f}% "
                    f"TP={metrics.get('success_throughput', 0.0):.4f} "
                    f"wait={metrics.get('admission', {}).get('wait_time_fraction', 0.0) * 100:.2f}% "
                    f"drop_frac={learned.get('drop_fraction', 0.0) * 100:.2f}% "
                    f"offered_sr={learned.get('offered_success_rate', 0.0) * 100:.2f}% "
                    f"sla_score={learned.get('sla_score', 0.0):.4f}",
                    flush=True,
                )

    summary = summarize_eval(runs)
    ranked = sorted(
        summary,
        key=lambda row: row.get('learned_admission_sla_score', {}).get('mean', float('-inf')),
        reverse=True,
    )
    result = {
        'runs': runs,
        'summary': summary,
        'ranked_summary': ranked,
        'objective': objective,
        'sla_weights': sla_weights,
        'calibration_grid_size': len(calibrations),
    }
    output = resolve_path(args.output)
    output_dir = os.path.dirname(output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output, 'w') as f:
        json.dump(result, f, indent=2)
    print(f'Saved counterfactual calibration sweep JSON to {output}')
    write_eval_csv(args.summary_csv, ranked)
    for idx, row in enumerate(ranked[: max(0, int(args.top_k))], start=1):
        print(
            f"rank{idx}: {row['topology']} {row['method']} "
            f"sla_score={row.get('learned_admission_sla_score', {}).get('mean', 0.0):.4f} "
            f"offered_sr={row.get('learned_admission_offered_success_rate', {}).get('mean', 0.0) * 100:.2f}% "
            f"drop={row.get('learned_admission_drop_fraction', {}).get('mean', 0.0) * 100:.2f}%",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description='Collect, train, and evaluate a learned admission head.')
    sub = parser.add_subparsers(dest='cmd', required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--topos', nargs='+', default=['Abi'])
    common.add_argument('--task-config', default='shieldroute/configs/cpn_task_service_chain_multi_resource.yaml')
    common.add_argument('--train-config', default='shieldroute/configs/cpn_train_queue_aware_admission.yaml')
    common.add_argument('--train-config-override', action='append', default=[])
    common.add_argument('--compute-config', default=None)
    common.add_argument('--num-tasks', type=int, default=200)
    common.add_argument('--seeds', nargs='+', type=int, default=[1, 2])

    p_collect = sub.add_parser('collect', parents=[common])
    p_collect.add_argument('--samples-per-state', type=int, default=4)
    p_collect.add_argument('--rollin-method', default='ksp')
    p_collect.add_argument('--policy', default=None)
    p_collect.add_argument('--output', default='shieldroute/analysis/effect_validation/learned_admission_dataset.pt')
    p_collect.set_defaults(func=collect_dataset)

    p_collect_cf = sub.add_parser('collect_cf', parents=[common])
    p_collect_cf.add_argument('--samples-per-state', type=int, default=2)
    p_collect_cf.add_argument('--rollin-method', default='ksp')
    p_collect_cf.add_argument('--policy', default=None)
    p_collect_cf.add_argument('--output', default='shieldroute/analysis/effect_validation/counterfactual_admission_dataset.pt')
    p_collect_cf.add_argument('--success-reward', type=float, default=1.0)
    p_collect_cf.add_argument('--drop-penalty', type=float, default=1.0)
    p_collect_cf.add_argument('--failure-penalty', type=float, default=1.0)
    p_collect_cf.add_argument('--wait-penalty', type=float, default=0.25)
    p_collect_cf.add_argument('--completion-penalty', type=float, default=0.0)
    p_collect_cf.add_argument('--invalid-action-margin', type=float, default=0.05)
    p_collect_cf.add_argument('--max-wait-cycles', type=int, default=3)
    p_collect_cf.set_defaults(func=collect_counterfactual_dataset)

    p_collect_cf_bal = sub.add_parser('collect_cf_balanced', parents=[common])
    p_collect_cf_bal.add_argument('--samples-per-state', type=int, default=4)
    p_collect_cf_bal.add_argument('--target-per-action', type=int, default=50)
    p_collect_cf_bal.add_argument('--max-seen-per-action', type=int, default=1000000)
    p_collect_cf_bal.add_argument('--rollin-method', default='ksp')
    p_collect_cf_bal.add_argument('--policy', default=None)
    p_collect_cf_bal.add_argument('--output', default='shieldroute/analysis/effect_validation/counterfactual_admission_balanced_dataset.pt')
    p_collect_cf_bal.add_argument('--success-reward', type=float, default=1.0)
    p_collect_cf_bal.add_argument('--drop-penalty', type=float, default=1.0)
    p_collect_cf_bal.add_argument('--failure-penalty', type=float, default=1.0)
    p_collect_cf_bal.add_argument('--wait-penalty', type=float, default=0.25)
    p_collect_cf_bal.add_argument('--completion-penalty', type=float, default=0.0)
    p_collect_cf_bal.add_argument('--invalid-action-margin', type=float, default=0.05)
    p_collect_cf_bal.add_argument('--max-wait-cycles', type=int, default=5)
    p_collect_cf_bal.set_defaults(func=collect_balanced_counterfactual_dataset)

    p_collect_cf_pressure = sub.add_parser('collect_cf_pressure', parents=[common])
    p_collect_cf_pressure.add_argument('--samples-per-state', type=int, default=4)
    p_collect_cf_pressure.add_argument('--target-per-action-bucket', type=int, default=20)
    p_collect_cf_pressure.add_argument('--max-total-samples', type=int, default=2000)
    p_collect_cf_pressure.add_argument('--pressure-edges', default='0.25,0.5,0.75')
    p_collect_cf_pressure.add_argument('--rollin-method', default='ksp')
    p_collect_cf_pressure.add_argument('--policy', default=None)
    p_collect_cf_pressure.add_argument(
        '--output',
        default='shieldroute/analysis/effect_validation/counterfactual_admission_pressure_dataset.pt',
    )
    p_collect_cf_pressure.add_argument('--success-reward', type=float, default=1.0)
    p_collect_cf_pressure.add_argument('--drop-penalty', type=float, default=1.0)
    p_collect_cf_pressure.add_argument('--failure-penalty', type=float, default=1.0)
    p_collect_cf_pressure.add_argument('--wait-penalty', type=float, default=0.25)
    p_collect_cf_pressure.add_argument('--completion-penalty', type=float, default=0.0)
    p_collect_cf_pressure.add_argument('--invalid-action-margin', type=float, default=0.05)
    p_collect_cf_pressure.add_argument('--max-wait-cycles', type=int, default=5)
    p_collect_cf_pressure.set_defaults(func=collect_pressure_counterfactual_dataset)

    p_train = sub.add_parser('train')
    p_train.add_argument('--dataset', default='shieldroute/analysis/effect_validation/learned_admission_dataset.pt')
    p_train.add_argument('--output', default='shieldroute/model/learned_admission/admission_head.pt')
    p_train.add_argument('--hidden-dim', type=int, default=96)
    p_train.add_argument('--epochs', type=int, default=8)
    p_train.add_argument('--batch-size', type=int, default=512)
    p_train.add_argument('--lr', type=float, default=1e-3)
    p_train.add_argument('--weight-decay', type=float, default=1e-4)
    p_train.add_argument('--max-class-weight', type=float, default=8.0)
    p_train.add_argument('--seed', type=int, default=11)
    p_train.set_defaults(func=train_model)

    p_train2 = sub.add_parser('train2')
    p_train2.add_argument('--dataset', default='shieldroute/analysis/effect_validation/learned_admission_dataset.pt')
    p_train2.add_argument('--output', default='shieldroute/model/learned_admission/two_stage_admission.pt')
    p_train2.add_argument('--hidden-dim', type=int, default=96)
    p_train2.add_argument('--epochs', type=int, default=8)
    p_train2.add_argument('--batch-size', type=int, default=512)
    p_train2.add_argument('--lr', type=float, default=1e-3)
    p_train2.add_argument('--weight-decay', type=float, default=1e-4)
    p_train2.add_argument('--max-pos-weight', type=float, default=12.0)
    p_train2.add_argument('--wait-loss-coef', type=float, default=1.5)
    p_train2.add_argument('--gate-threshold', type=float, default=0.5)
    p_train2.add_argument('--wait-threshold', type=float, default=0.5)
    p_train2.add_argument('--seed', type=int, default=13)
    p_train2.set_defaults(func=train_two_stage_model)

    p_train_cf = sub.add_parser('train_cf')
    p_train_cf.add_argument('--dataset', default='shieldroute/analysis/effect_validation/counterfactual_admission_dataset.pt')
    p_train_cf.add_argument('--output', default='shieldroute/model/learned_admission/counterfactual_admission.pt')
    p_train_cf.add_argument('--hidden-dim', type=int, default=96)
    p_train_cf.add_argument('--epochs', type=int, default=8)
    p_train_cf.add_argument('--batch-size', type=int, default=512)
    p_train_cf.add_argument('--lr', type=float, default=1e-3)
    p_train_cf.add_argument('--weight-decay', type=float, default=1e-4)
    p_train_cf.add_argument('--ce-coef', type=float, default=0.25)
    p_train_cf.add_argument('--ce-temperature', type=float, default=1.0)
    p_train_cf.add_argument('--seed', type=int, default=17)
    p_train_cf.set_defaults(func=train_counterfactual_model)

    p_eval = sub.add_parser('eval', parents=[common])
    p_eval.add_argument('--model', default='shieldroute/model/learned_admission/admission_head.pt')
    p_eval.add_argument('--rollout-method', default='ksp')
    p_eval.add_argument('--policy', default=None)
    p_eval.add_argument('--output', default='shieldroute/analysis/effect_validation/learned_admission_eval.json')
    p_eval.add_argument('--summary-csv', default='shieldroute/analysis/effect_validation/learned_admission_eval.csv')
    p_eval.set_defaults(func=eval_model)

    p_eval2 = sub.add_parser('eval2', parents=[common])
    p_eval2.add_argument('--model', default='shieldroute/model/learned_admission/two_stage_admission.pt')
    p_eval2.add_argument('--rollout-method', default='ksp')
    p_eval2.add_argument('--policy', default=None)
    p_eval2.add_argument('--gate-threshold', type=float, default=None)
    p_eval2.add_argument('--wait-threshold', type=float, default=None)
    p_eval2.add_argument('--output', default='shieldroute/analysis/effect_validation/two_stage_admission_eval.json')
    p_eval2.add_argument('--summary-csv', default='shieldroute/analysis/effect_validation/two_stage_admission_eval.csv')
    p_eval2.set_defaults(func=eval_two_stage_model)

    p_eval_cf = sub.add_parser('eval_cf', parents=[common])
    p_eval_cf.add_argument('--model', default='shieldroute/model/learned_admission/counterfactual_admission.pt')
    p_eval_cf.add_argument('--rollout-method', default='ksp')
    p_eval_cf.add_argument('--policy', default=None)
    p_eval_cf.add_argument('--arrival-accounting', action='store_true')
    p_eval_cf.add_argument('--accept-bias', type=float, default=0.0)
    p_eval_cf.add_argument('--wait-bias', type=float, default=0.0)
    p_eval_cf.add_argument('--drop-bias', type=float, default=0.0)
    p_eval_cf.add_argument('--max-drop-fraction', type=float, default=None)
    p_eval_cf.add_argument('--max-wait-action-ratio', type=float, default=None)
    p_eval_cf.add_argument('--max-deadline-drop-fraction', type=float, default=None)
    p_eval_cf.add_argument('--sla-drop-weight', type=float, default=DEFAULT_SLA_WEIGHTS['drop'])
    p_eval_cf.add_argument('--sla-wait-weight', type=float, default=DEFAULT_SLA_WEIGHTS['wait'])
    p_eval_cf.add_argument('--sla-deadline-weight', type=float, default=DEFAULT_SLA_WEIGHTS['deadline'])
    p_eval_cf.add_argument('--sla-unsafe-weight', type=float, default=DEFAULT_SLA_WEIGHTS['unsafe'])
    p_eval_cf.add_argument('--output', default='shieldroute/analysis/effect_validation/counterfactual_admission_eval.json')
    p_eval_cf.add_argument('--summary-csv', default='shieldroute/analysis/effect_validation/counterfactual_admission_eval.csv')
    p_eval_cf.set_defaults(func=eval_counterfactual_model)

    p_sweep_cf = sub.add_parser('sweep_cf_calibration', parents=[common])
    p_sweep_cf.add_argument('--model', default='shieldroute/model/learned_admission/counterfactual_admission.pt')
    p_sweep_cf.add_argument('--rollout-method', default='ksp')
    p_sweep_cf.add_argument('--policy', default=None)
    p_sweep_cf.add_argument('--arrival-accounting', action='store_true')
    p_sweep_cf.add_argument('--accept-bias-grid', default='0.0')
    p_sweep_cf.add_argument('--wait-bias-grid', default='0.0')
    p_sweep_cf.add_argument('--drop-bias-grid', default='0.0')
    p_sweep_cf.add_argument('--max-drop-fraction-grid', default='none,0.5')
    p_sweep_cf.add_argument('--max-wait-action-ratio-grid', default='none,0.2,0.35')
    p_sweep_cf.add_argument('--max-deadline-drop-fraction-grid', default='none')
    p_sweep_cf.add_argument('--sla-drop-weight', type=float, default=DEFAULT_SLA_WEIGHTS['drop'])
    p_sweep_cf.add_argument('--sla-wait-weight', type=float, default=DEFAULT_SLA_WEIGHTS['wait'])
    p_sweep_cf.add_argument('--sla-deadline-weight', type=float, default=DEFAULT_SLA_WEIGHTS['deadline'])
    p_sweep_cf.add_argument('--sla-unsafe-weight', type=float, default=DEFAULT_SLA_WEIGHTS['unsafe'])
    p_sweep_cf.add_argument('--top-k', type=int, default=8)
    p_sweep_cf.add_argument(
        '--output',
        default='shieldroute/analysis/effect_validation/counterfactual_admission_calibration_sweep.json',
    )
    p_sweep_cf.add_argument(
        '--summary-csv',
        default='shieldroute/analysis/effect_validation/counterfactual_admission_calibration_sweep.csv',
    )
    p_sweep_cf.set_defaults(func=sweep_counterfactual_calibration)

    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
