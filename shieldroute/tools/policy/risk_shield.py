import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict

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
    load_policy,
    load_yaml,
    move_obs_to_device,
    parse_policy_spec,
    resolve_path,
    scalar_metrics,
)
from net_env.cpn_env import CPNEnv  # noqa: E402


DEFAULT_AUDIT_THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
CONTEXT_FEATURE_DIM = 10
POLICY_CONTEXT_FEATURE_DIM = 1


class RiskShieldMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim=96):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def candidate_risk_label(env, task, current_node, cand, legal_value):
    if legal_value <= 0:
        return 1.0
    hops_used = len(task.path) - 1
    hop_budget = int(getattr(env, 'current_max_hops_per_task', env.max_hops))
    remaining_hops_after_step = hop_budget - hops_used - 1
    key = env._candidate_safety_key(task, current_node, cand, remaining_hops_after_step)
    deadline_ok = key[0] > 0
    feasible_in_budget = key[1] > 0
    return 0.0 if (deadline_ok and feasible_in_budget) else 1.0


def candidate_context_feature(env, obs, idx):
    device = obs['candidate_nodes'].device
    if env is None:
        return torch.zeros(CONTEXT_FEATURE_DIM, dtype=torch.float32, device=device)

    cand_node = int(obs['candidate_nodes'][int(idx)].item())
    current_node = int(obs['current_node'].item())
    node_num = max(1, int(getattr(env, 'node_num', obs['node_feats'].size(0))))
    static = _risk_context_for_observation(env, obs, node_num)
    degrees = static['degrees']
    max_degree = static['max_degree']

    task = getattr(env, 'current_task', None)
    hops_used = max(0, len(getattr(task, 'path', [])) - 1) if task is not None else 0
    hop_budget = max(1, int(getattr(env, 'current_max_hops_per_task', getattr(env, 'max_hops', 1))))
    return torch.tensor(
        [
            float(static['node_num_norm']),
            float(static['mean_degree_norm']),
            min(1.0, float(degrees[current_node].item()) / max_degree) if current_node < degrees.numel() else 0.0,
            min(1.0, float(degrees[cand_node].item()) / max_degree) if cand_node < degrees.numel() else 0.0,
            min(1.0, float(obs['candidate_nodes'].numel()) / 20.0),
            float(static['compute_density']),
            float(static['high_bw_fraction']),
            min(1.0, float(max(0, hop_budget - hops_used)) / float(hop_budget)),
            min(1.0, float(hops_used) / float(hop_budget)),
            min(1.0, float(hop_budget) / float(node_num)),
        ],
        dtype=torch.float32,
        device=device,
    )


def _risk_context_static(env, node_num):
    cache = getattr(env, '_risk_context_static_cache', None)
    if cache is not None and int(cache.get('node_num', -1)) == int(node_num):
        return cache

    degrees = np.asarray(getattr(env, 'node_degrees', np.zeros(node_num, dtype=np.float32)), dtype=np.float32)
    if degrees.size != int(node_num):
        degrees = np.resize(degrees, int(node_num)).astype(np.float32)
    max_degree = max(1.0, float(np.max(degrees))) if degrees.size else 1.0

    link_capacity = getattr(env, 'link_capacity', np.zeros((node_num, node_num), dtype=np.float32))
    positive_caps = link_capacity[link_capacity > 0]
    high_bw_fraction = float(np.mean(positive_caps >= 1000.0)) if positive_caps.size else 0.0

    compute_nodes = np.asarray(getattr(env, 'is_compute_node', np.zeros(node_num, dtype=np.float32)))
    cache = {
        'node_num': int(node_num),
        'degrees': torch.tensor(degrees, dtype=torch.float32),
        'max_degree': float(max_degree),
        'node_num_norm': min(1.0, float(np.log1p(node_num) / np.log1p(1000.0))),
        'mean_degree_norm': min(1.0, float(np.mean(degrees) / 20.0)) if degrees.size else 0.0,
        'compute_density': float(np.mean(compute_nodes > 0)) if compute_nodes.size else 0.0,
        'high_bw_fraction': high_bw_fraction,
    }
    setattr(env, '_risk_context_static_cache', cache)
    return cache


def _risk_context_for_observation(env, obs, node_num):
    if int(getattr(env, 'local_observation_radius', 0)) <= 0:
        return _risk_context_static(env, node_num)
    current = int(obs['current_node'].item())
    visible = sorted(env._local_visible_nodes(current))
    visible_set = set(visible)
    degrees = np.asarray([
        sum(1 for nb in env.adj_list[node] if nb in visible_set)
        for node in range(node_num)
    ], dtype=np.float32)
    max_degree = max(1.0, float(np.max(degrees))) if degrees.size else 1.0
    capacities = [
        float(env.link_capacity[u, v])
        for u in visible for v in env.adj_list[u]
        if v in visible_set and env.link_capacity[u, v] > 0
    ]
    compute = np.asarray(env.is_compute_node)[visible] if visible else np.zeros(0)
    visible_count = max(1, len(visible))
    return {
        'node_num': node_num,
        'degrees': torch.tensor(degrees, dtype=torch.float32),
        'max_degree': max_degree,
        'node_num_norm': min(1.0, float(np.log1p(visible_count) / np.log1p(1000.0))),
        'mean_degree_norm': min(1.0, float(np.mean(degrees[visible]) / 20.0)) if visible else 0.0,
        'compute_density': float(np.mean(compute > 0)) if compute.size else 0.0,
        'high_bw_fraction': float(np.mean(np.asarray(capacities) >= 1000.0)) if capacities else 0.0,
    }


def candidate_context_features(env, obs):
    num_candidates = int(obs['candidate_nodes'].numel())
    device = obs['candidate_nodes'].device
    if env is None:
        return torch.zeros((num_candidates, CONTEXT_FEATURE_DIM), dtype=torch.float32, device=device)

    current_node = int(obs['current_node'].item())
    node_num = max(1, int(getattr(env, 'node_num', obs['node_feats'].size(0))))
    static = _risk_context_for_observation(env, obs, node_num)
    degrees = static['degrees'].to(device)
    max_degree = static['max_degree']
    cand_nodes = obs['candidate_nodes'].long().to(device)

    task = getattr(env, 'current_task', None)
    hops_used = max(0, len(getattr(task, 'path', [])) - 1) if task is not None else 0
    hop_budget = max(1, int(getattr(env, 'current_max_hops_per_task', getattr(env, 'max_hops', 1))))
    current_degree_norm = (
        min(1.0, float(degrees[current_node].item()) / max_degree)
        if current_node < degrees.numel()
        else 0.0
    )
    candidate_degree_norm = torch.clamp(degrees[cand_nodes] / float(max_degree), max=1.0)

    out = torch.empty((num_candidates, CONTEXT_FEATURE_DIM), dtype=torch.float32, device=device)
    out[:, 0] = float(static['node_num_norm'])
    out[:, 1] = float(static['mean_degree_norm'])
    out[:, 2] = float(current_degree_norm)
    out[:, 3] = candidate_degree_norm
    out[:, 4] = min(1.0, float(num_candidates) / 20.0)
    out[:, 5] = float(static['compute_density'])
    out[:, 6] = float(static['high_bw_fraction'])
    out[:, 7] = min(1.0, float(max(0, hop_budget - hops_used)) / float(hop_budget))
    out[:, 8] = min(1.0, float(hops_used) / float(hop_budget))
    out[:, 9] = min(1.0, float(hop_budget) / float(node_num))
    return out


def candidate_policy_context_feature(selected=False):
    return torch.tensor([1.0 if selected else 0.0], dtype=torch.float32)


def candidate_feature(obs, idx, env=None, include_context=False, include_policy_context=False, selected=False):
    cand_node = int(obs['candidate_nodes'][idx].item())
    current_node = int(obs['current_node'].item())
    pieces = [
        obs['candidate_edge_feat'][idx].float(),
        obs['task_feat'].float(),
        obs['node_feats'][current_node].float(),
        obs['node_feats'][cand_node].float(),
        obs['legal_action_mask'][idx].view(1).float(),
    ]
    if include_context:
        pieces.append(candidate_context_feature(env, obs, idx))
    if include_policy_context:
        pieces.append(candidate_policy_context_feature(selected))
    return torch.cat(pieces, dim=0)


def candidate_features(obs, env=None, include_context=False, include_policy_context=False, selected_idx=None):
    candidate_nodes = obs['candidate_nodes'].long()
    num_candidates = int(candidate_nodes.numel())
    current_node = int(obs['current_node'].item())

    pieces = [
        obs['candidate_edge_feat'].float(),
        obs['task_feat'].float().view(1, -1).expand(num_candidates, -1),
        obs['node_feats'][current_node].float().view(1, -1).expand(num_candidates, -1),
        obs['node_feats'][candidate_nodes].float(),
        obs['legal_action_mask'].float().view(-1, 1),
    ]
    if include_context:
        pieces.append(candidate_context_features(env, obs))
    if include_policy_context:
        selected = torch.zeros((num_candidates, 1), dtype=torch.float32, device=candidate_nodes.device)
        if selected_idx is not None and 0 <= int(selected_idx) < num_candidates:
            selected[int(selected_idx), 0] = 1.0
        pieces.append(selected)
    return torch.cat(pieces, dim=1)


def model_uses_context(model):
    return bool(getattr(model, 'risk_feature_options', {}).get('include_context', False))


def load_task_config_with_overrides(args):
    return apply_config_overrides(
        load_yaml(args.task_config),
        getattr(args, 'task_config_override', []),
    )


def model_uses_policy_context(model):
    return bool(getattr(model, 'risk_feature_options', {}).get('include_policy_context', False))


def parse_float_grid(value):
    if value is None:
        return list(DEFAULT_AUDIT_THRESHOLDS)
    if isinstance(value, (list, tuple)):
        raw_values = value
    else:
        raw_values = str(value).split(',')
    values = [float(item) for item in raw_values if str(item).strip() != '']
    return sorted(set(values)) if values else list(DEFAULT_AUDIT_THRESHOLDS)


def parse_threshold_by_topology(value):
    if value in ('', None):
        return {}
    parsed = {}
    for item in str(value).split(','):
        token = item.strip()
        if not token:
            continue
        if '=' not in token:
            raise ValueError(f'Threshold map entries must be topology=value, got: {token}')
        topology, threshold = token.split('=', 1)
        parsed[topology.strip()] = float(threshold)
    return parsed


def load_threshold_by_topology(path):
    if path in ('', None):
        return {}
    with open(resolve_path(path), 'r') as f:
        payload = json.load(f)
    if 'threshold_by_topology' in payload:
        payload = payload['threshold_by_topology']
    elif 'deployment_threshold_by_topology' in payload:
        payload = payload['deployment_threshold_by_topology']
    elif 'evidence_strong_threshold_by_topology' in payload:
        payload = payload['evidence_strong_threshold_by_topology']
    return {str(key): float(value) for key, value in payload.items()}


def install_source_sampler(env, strategy='uniform', top_k=0):
    strategy = str(strategy or 'uniform').strip().lower()
    if strategy in ('uniform', 'none', ''):
        return {'strategy': 'uniform', 'top_k': 0, 'weighted_nodes': int(getattr(env, 'node_num', 0))}

    node_num = int(getattr(env, 'node_num', 0))
    if node_num <= 0:
        return {'strategy': strategy, 'top_k': int(top_k), 'weighted_nodes': 0}

    degrees = np.asarray(getattr(env, 'node_degrees', np.ones(node_num)), dtype=np.float64)
    if degrees.size != node_num:
        degrees = np.resize(degrees, node_num)
    max_degree = max(1.0, float(np.max(degrees)))
    degree_score = (max_degree - degrees + 1.0) / (max_degree + 1.0)

    compute_nodes = np.flatnonzero(
        (np.asarray(getattr(env, 'is_compute_node', np.zeros(node_num))) > 0)
        & (np.asarray(getattr(env, 'node_total_compute', np.zeros(node_num))) > 0)
    )
    if compute_nodes.size and getattr(env, 'shortest_hop_dist', None) is not None:
        dist = np.min(np.asarray(env.shortest_hop_dist)[:, compute_nodes], axis=1).astype(np.float64)
        finite = np.isfinite(dist)
        fallback = float(np.max(dist[finite])) if np.any(finite) else 0.0
        dist = np.where(finite, dist, fallback)
    else:
        dist = np.zeros(node_num, dtype=np.float64)
    max_dist = max(1.0, float(np.max(dist)))
    dist_score = (dist + 1.0) / (max_dist + 1.0)

    if strategy == 'low_degree':
        scores = degree_score
    elif strategy == 'far_compute':
        scores = dist_score
    elif strategy in ('structural_tail', 'low_degree_far_compute', 'tail'):
        scores = degree_score * dist_score
    else:
        raise ValueError(
            '--source-sampling must be one of: uniform, low_degree, far_compute, structural_tail'
        )

    scores = np.maximum(scores, 0.0)
    if int(top_k) > 0 and int(top_k) < node_num:
        keep = np.argsort(-scores)[:int(top_k)]
        masked = np.zeros_like(scores)
        masked[keep] = scores[keep]
        scores = masked
    if float(np.sum(scores)) <= 0.0:
        scores = np.ones(node_num, dtype=np.float64)

    nodes = [int(i) for i in np.flatnonzero(scores > 0)]
    weights = [float(scores[i]) for i in nodes]

    def _sample_structural_tail_source():
        return int(env.task_rng.choices(nodes, weights=weights, k=1)[0])

    env._sample_source_node = _sample_structural_tail_source
    weighted_degrees = degrees[nodes] if nodes else np.asarray([], dtype=np.float64)
    weighted_dist = dist[nodes] if nodes else np.asarray([], dtype=np.float64)
    return {
        'strategy': strategy,
        'top_k': int(top_k),
        'weighted_nodes': int(len(nodes)),
        'mean_weighted_degree': float(np.mean(weighted_degrees)) if weighted_degrees.size else 0.0,
        'mean_weighted_dist_to_compute': float(np.mean(weighted_dist)) if weighted_dist.size else 0.0,
        'max_weighted_dist_to_compute': float(np.max(weighted_dist)) if weighted_dist.size else 0.0,
    }


def collect_dataset(args):
    device = torch.device('cpu')
    task_cfg = load_task_config_with_overrides(args)
    train_cfg = apply_config_overrides(load_yaml(args.train_config), args.train_config_override)
    policy_spec = parse_policy_spec(args.policy) if args.policy else None
    selected_sample_weight = float(getattr(args, 'selected_sample_weight', 1.0))
    selected_positive_weight = float(getattr(args, 'selected_positive_weight', 1.0))
    counterfactual_risk_samples_per_step = max(0, int(getattr(args, 'counterfactual_risk_samples_per_step', 0)))
    counterfactual_positive_weight = float(getattr(args, 'counterfactual_positive_weight', 1.0))
    counterfactual_legal_only = not bool(getattr(args, 'counterfactual_allow_illegal', False))
    policy_deterministic = not bool(getattr(args, 'policy_stochastic', False))

    xs = []
    ys = []
    ws = []
    selected_flags = []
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
            source_sampling_meta = install_source_sampler(
                env,
                getattr(args, 'source_sampling', 'uniform'),
                getattr(args, 'source_top_k', 0),
            )
            policy = None
            if policy_spec is not None:
                policy, _load_info = load_policy(policy_spec, env_meta, device)

            env.reset()
            selected_samples = 0
            selected_risk_samples = 0
            counterfactual_samples = 0
            counterfactual_risk_samples = 0
            source_counts = defaultdict(int)
            for _ in range(args.num_tasks):
                obs = move_obs_to_device(env.reset_task(), device)
                source_counts[int(env.current_task.src)] += 1
                done = False
                while not done:
                    task = env.current_task
                    current_node = env.current_node
                    candidates = [int(x.item()) for x in obs['candidate_nodes']]
                    legal = obs['legal_action_mask'].tolist()
                    if policy is None:
                        action_idx = None
                    else:
                        with torch.no_grad():
                            _value, action, _logp = policy.act(obs, deterministic=policy_deterministic)
                        action_idx = int(action.item())
                    labels = [
                        candidate_risk_label(env, task, current_node, cand, float(legal[idx]))
                        for idx, cand in enumerate(candidates)
                    ]
                    for idx, cand in enumerate(candidates):
                        label = labels[idx]
                        selected = action_idx is not None and idx == action_idx
                        weight = selected_sample_weight if selected else 1.0
                        if selected and label >= 0.5:
                            weight *= selected_positive_weight
                            selected_risk_samples += 1
                        if selected:
                            selected_samples += 1
                        xs.append(
                            candidate_feature(
                                obs,
                                idx,
                                env=env,
                                include_context=args.include_context,
                                include_policy_context=args.include_policy_context,
                                selected=selected,
                            )
                        )
                        ys.append(label)
                        ws.append(float(weight))
                        selected_flags.append(bool(selected))
                    if counterfactual_risk_samples_per_step > 0 and action_idx is not None:
                        counterfactual_indices = [
                            idx for idx, label in enumerate(labels)
                            if (
                                idx != action_idx
                                and label >= 0.5
                                and ((not counterfactual_legal_only) or float(legal[idx]) > 0.0)
                            )
                        ]
                        # Prefer legal risky actions closest to the policy proposal in the candidate list;
                        # this approximates near-miss selected-action failures without querying logits.
                        counterfactual_indices.sort(key=lambda idx: abs(int(idx) - int(action_idx)))
                        for idx in counterfactual_indices[:counterfactual_risk_samples_per_step]:
                            xs.append(
                                candidate_feature(
                                    obs,
                                    idx,
                                    env=env,
                                    include_context=args.include_context,
                                    include_policy_context=args.include_policy_context,
                                    selected=True,
                                )
                            )
                            ys.append(labels[idx])
                            weight = selected_sample_weight * selected_positive_weight * counterfactual_positive_weight
                            ws.append(float(weight))
                            selected_flags.append(True)
                            counterfactual_samples += 1
                            counterfactual_risk_samples += 1
                    next_obs, _reward, done, _info = env.step(action_idx)
                    if not done:
                        obs = move_obs_to_device(next_obs, device)
            metadata.append({
                'topology': topo,
                'seed': seed,
                'metrics': env.get_metrics(),
                'selected_samples': int(selected_samples),
                'selected_risk_samples': int(selected_risk_samples),
                'counterfactual_samples': int(counterfactual_samples),
                'counterfactual_risk_samples': int(counterfactual_risk_samples),
                'source_sampling': source_sampling_meta,
                'source_counts_top': [
                    {'source': int(src), 'count': int(count)}
                    for src, count in sorted(source_counts.items(), key=lambda item: -item[1])[:10]
                ],
            })
            print(
                f"collected {topo} seed={seed}: samples={len(xs)} "
                f"risk_rate={float(np.mean(ys)) if ys else 0.0:.4f} "
                f"selected_risk_samples={selected_risk_samples} "
                f"counterfactual_risk_samples={counterfactual_risk_samples}",
                flush=True,
            )

    if not xs:
        raise RuntimeError('No risk-shield samples collected.')
    x = torch.stack(xs).float()
    y = torch.tensor(ys, dtype=torch.float32)
    sample_weight = torch.tensor(ws, dtype=torch.float32)
    selected_mask = torch.tensor(selected_flags, dtype=torch.bool)
    output = resolve_path(args.output)
    output_dir = os.path.dirname(output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    torch.save(
        {
            'x': x,
            'y': y,
            'feature_dim': int(x.size(1)),
            'feature_options': {
                'include_context': bool(args.include_context),
                'context_feature_dim': CONTEXT_FEATURE_DIM if args.include_context else 0,
                'include_policy_context': bool(args.include_policy_context),
                'policy_context_feature_dim': (
                    POLICY_CONTEXT_FEATURE_DIM if args.include_policy_context else 0
                ),
            },
            'sample_weight': sample_weight,
            'selected_mask': selected_mask,
            'weight_options': {
                'selected_sample_weight': selected_sample_weight,
                'selected_positive_weight': selected_positive_weight,
                'counterfactual_risk_samples_per_step': counterfactual_risk_samples_per_step,
                'counterfactual_positive_weight': counterfactual_positive_weight,
                'counterfactual_legal_only': bool(counterfactual_legal_only),
                'policy_deterministic': bool(policy_deterministic),
            },
            'risk_rate': float(y.mean().item()),
            'selected_risk_samples': int(((selected_mask) & (y >= 0.5)).sum().item()),
            'counterfactual_samples': int(sum(item['counterfactual_samples'] for item in metadata)),
            'counterfactual_risk_samples': int(sum(item['counterfactual_risk_samples'] for item in metadata)),
            'metadata': metadata,
        },
        output,
    )
    print(
        f"Saved risk dataset to {output} samples={x.size(0)} feature_dim={x.size(1)} "
        f"risk_rate={y.mean().item():.4f} "
        f"selected_risk_samples={int(((selected_mask) & (y >= 0.5)).sum().item())} "
        f"counterfactual_risk_samples={int(sum(item['counterfactual_risk_samples'] for item in metadata))}"
    )


def train_model(args):
    dataset = torch.load(resolve_path(args.dataset), map_location='cpu')
    x = dataset['x'].float()
    y = dataset['y'].float()
    if getattr(args, 'ignore_sample_weights', False) or 'sample_weight' not in dataset:
        sample_weight = torch.ones_like(y)
    else:
        sample_weight = dataset['sample_weight'].float().clamp(min=0.0)
    model = RiskShieldMLP(int(dataset['feature_dim']), hidden_dim=args.hidden_dim)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    pos_weight = ((y.numel() - y.sum()) / torch.clamp(y.sum(), min=1.0)).clamp(min=1.0, max=20.0)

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
            per_sample_loss = F.binary_cross_entropy_with_logits(
                logits,
                y[batch_idx],
                pos_weight=pos_weight,
                reduction='none',
            )
            batch_weight = sample_weight[batch_idx]
            loss = (per_sample_loss * batch_weight).sum() / torch.clamp(batch_weight.sum(), min=1.0)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        with torch.no_grad():
            val_logits = model(x[val_idx]) if val_idx.numel() else model(x[train_idx])
            val_y = y[val_idx] if val_idx.numel() else y[train_idx]
            pred = (torch.sigmoid(val_logits) >= args.threshold).float()
            acc = float((pred == val_y).float().mean().item())
            risk_recall = float(((pred == 1) & (val_y == 1)).float().sum().item() / max(1.0, float((val_y == 1).float().sum().item())))
        print(
            f"epoch={epoch + 1}/{args.epochs} loss={np.mean(losses):.4f} "
            f"val_acc={acc:.4f} val_risk_recall={risk_recall:.4f}",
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
            'feature_options': dataset.get('feature_options', {'include_context': False}),
            'hidden_dim': int(args.hidden_dim),
            'threshold': float(args.threshold),
            'dataset': args.dataset,
            'training_options': {
                'used_sample_weights': not bool(getattr(args, 'ignore_sample_weights', False))
                and 'sample_weight' in dataset,
                'sample_weight_mean': float(sample_weight.mean().item()),
                'sample_weight_max': float(sample_weight.max().item()),
            },
        },
        output,
    )
    print(f'Saved risk shield model to {output}')


def merge_datasets(args):
    datasets = []
    dataset_weights = [float(item) for item in str(args.dataset_weights).split(',') if item.strip()]
    if dataset_weights and len(dataset_weights) != len(args.datasets):
        raise ValueError('--dataset-weights must be empty or have one weight per dataset')
    if not dataset_weights:
        dataset_weights = [1.0] * len(args.datasets)

    for path, dataset_weight in zip(args.datasets, dataset_weights):
        dataset = torch.load(resolve_path(path), map_location='cpu')
        x = dataset['x'].float()
        y = dataset['y'].float()
        sample_weight = dataset.get('sample_weight', torch.ones_like(y)).float() * float(dataset_weight)
        selected_mask = dataset.get('selected_mask', torch.zeros_like(y, dtype=torch.bool)).bool()
        datasets.append({
            'path': path,
            'dataset': dataset,
            'x': x,
            'y': y,
            'sample_weight': sample_weight,
            'selected_mask': selected_mask,
            'dataset_weight': float(dataset_weight),
        })

    if not datasets:
        raise RuntimeError('No datasets provided for merge.')
    feature_dims = {int(item['x'].size(1)) for item in datasets}
    if len(feature_dims) != 1:
        raise ValueError(f'Cannot merge datasets with different feature dims: {sorted(feature_dims)}')
    feature_options = datasets[0]['dataset'].get('feature_options', {'include_context': False})
    for item in datasets[1:]:
        if item['dataset'].get('feature_options', {'include_context': False}) != feature_options:
            raise ValueError('Cannot merge datasets with different feature_options')

    x = torch.cat([item['x'] for item in datasets], dim=0)
    y = torch.cat([item['y'] for item in datasets], dim=0)
    sample_weight = torch.cat([item['sample_weight'] for item in datasets], dim=0)
    selected_mask = torch.cat([item['selected_mask'] for item in datasets], dim=0)
    metadata = []
    for item in datasets:
        metadata.append({
            'path': item['path'],
            'dataset_weight': item['dataset_weight'],
            'samples': int(item['x'].size(0)),
            'risk_rate': float(item['y'].mean().item()),
            'selected_risk_samples': int(((item['selected_mask']) & (item['y'] >= 0.5)).sum().item()),
            'counterfactual_risk_samples': int(item['dataset'].get('counterfactual_risk_samples', 0)),
            'metadata': item['dataset'].get('metadata', []),
        })

    output = resolve_path(args.output)
    output_dir = os.path.dirname(output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    torch.save(
        {
            'x': x,
            'y': y,
            'feature_dim': int(x.size(1)),
            'feature_options': feature_options,
            'sample_weight': sample_weight,
            'selected_mask': selected_mask,
            'weight_options': {
                'merge_dataset_weights': dataset_weights,
            },
            'risk_rate': float(y.mean().item()),
            'selected_risk_samples': int(((selected_mask) & (y >= 0.5)).sum().item()),
            'metadata': metadata,
        },
        output,
    )
    print(
        f"Saved merged risk dataset to {output} samples={x.size(0)} "
        f"feature_dim={x.size(1)} risk_rate={y.mean().item():.4f} "
        f"selected_risk_samples={int(((selected_mask) & (y >= 0.5)).sum().item())}"
    )


def load_risk_model(path):
    payload = torch.load(resolve_path(path), map_location='cpu')
    model = RiskShieldMLP(int(payload['feature_dim']), hidden_dim=int(payload.get('hidden_dim', 96)))
    model.load_state_dict(payload['state_dict'])
    model.eval()
    model.risk_feature_options = payload.get('feature_options', {'include_context': False})
    threshold = float(payload.get('threshold', 0.5))
    return model, threshold


def risk_scores(model, obs, env=None, selected_idx=None):
    include_context = model_uses_context(model)
    include_policy_context = model_uses_policy_context(model)
    features = candidate_features(
        obs,
        env=env,
        include_context=include_context,
        include_policy_context=include_policy_context,
        selected_idx=selected_idx,
    ).float()
    with torch.no_grad():
        return torch.sigmoid(model(features))


def risk_score_for_candidate(model, obs, idx, env=None, selected=True):
    include_context = model_uses_context(model)
    include_policy_context = model_uses_policy_context(model)
    feature = candidate_feature(
        obs,
        int(idx),
        env=env,
        include_context=include_context,
        include_policy_context=include_policy_context,
        selected=bool(selected),
    ).float().unsqueeze(0)
    with torch.no_grad():
        return torch.sigmoid(model(feature))[0]


def shield_candidate_safety_key(env, task, current_node, cand):
    if env is None or task is None:
        return (0, 0, -1e12, -1e9, -1e12, -1e9, 0, 0.0, -1e9)
    hops_used = len(task.path) - 1
    hop_budget = int(getattr(env, 'current_max_hops_per_task', env.max_hops))
    remaining_hops_after_step = hop_budget - hops_used - 1
    return env._candidate_safety_key(task, current_node, cand, remaining_hops_after_step)


def choose_shield_fallback_action(
    env,
    obs,
    scores,
    legal,
    threshold,
    action_idx,
    fallback_mode='min_risk',
    risk_margin=0.02,
):
    legal_indices = [idx for idx in range(scores.numel()) if bool(legal[idx])]
    if not legal_indices:
        return action_idx

    mode = str(fallback_mode or 'min_risk').lower()
    if mode == 'min_risk':
        masked_scores = torch.where(legal, scores, torch.full_like(scores, 2.0))
        return int(torch.argmin(masked_scores).item())

    if mode == 'random_legal':
        rng = getattr(env, 'policy_rng', None)
        if rng is not None:
            return int(rng.choice(legal_indices))
        return int(np.random.choice(legal_indices))

    task = getattr(env, 'current_task', None)
    current_node = getattr(env, 'current_node', None)
    candidates = [int(x.item()) for x in obs['candidate_nodes']]

    if mode == 'ksp':
        old_mode = getattr(env, 'benchmark_mode', 'none')
        env.benchmark_mode = 'ksp'
        try:
            next_node = env._benchmark_next_node(task, candidates, legal.tolist())
        finally:
            env.benchmark_mode = old_mode
        if next_node in candidates:
            idx = int(candidates.index(next_node))
            if idx in legal_indices:
                return idx
        rng = getattr(env, 'policy_rng', None)
        return int(rng.choice(legal_indices)) if rng is not None else int(np.random.choice(legal_indices))

    if mode == 'risk_viability':
        min_score = min(float(scores[idx].item()) for idx in legal_indices)
        max_score = min(float(threshold), min_score + max(0.0, float(risk_margin)))
        eligible = [idx for idx in legal_indices if float(scores[idx].item()) <= max_score]
        if not eligible:
            eligible = legal_indices
    elif mode == 'viability_first':
        eligible = [idx for idx in legal_indices if float(scores[idx].item()) < float(threshold)]
        if not eligible:
            eligible = legal_indices
    else:
        raise ValueError(f'Unsupported shield fallback mode: {fallback_mode}')

    def rank(idx):
        safety_key = shield_candidate_safety_key(env, task, current_node, candidates[idx])
        score = float(scores[idx].item())
        if mode == 'risk_viability':
            return safety_key + (-score,)
        return safety_key + (-score,)

    return int(max(eligible, key=rank))


def binary_risk_metrics(labels, scores, threshold, num_bins=10):
    if not labels:
        return {
            'samples': 0,
            'risk_rate': 0.0,
            'predicted_risk_rate': 0.0,
            'accuracy': 0.0,
            'precision': 0.0,
            'recall': 0.0,
            'false_positive_rate': 0.0,
            'false_negative_rate': 0.0,
            'brier': 0.0,
            'ece': 0.0,
        }
    y = np.asarray(labels, dtype=np.float64)
    p = np.asarray(scores, dtype=np.float64)
    pred = p >= float(threshold)
    positive = y >= 0.5
    tp = float(np.sum(pred & positive))
    fp = float(np.sum(pred & (~positive)))
    tn = float(np.sum((~pred) & (~positive)))
    fn = float(np.sum((~pred) & positive))
    ece = 0.0
    bin_edges = np.linspace(0.0, 1.0, int(num_bins) + 1)
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        if hi >= 1.0:
            in_bin = (p >= lo) & (p <= hi)
        else:
            in_bin = (p >= lo) & (p < hi)
        if not np.any(in_bin):
            continue
        conf = float(np.mean(p[in_bin]))
        acc = float(np.mean(y[in_bin]))
        ece += float(np.mean(in_bin)) * abs(conf - acc)
    return {
        'samples': int(y.size),
        'risk_rate': float(np.mean(positive)),
        'predicted_risk_rate': float(np.mean(pred)),
        'accuracy': float((tp + tn) / max(1.0, tp + fp + tn + fn)),
        'precision': float(tp / max(1.0, tp + fp)),
        'recall': float(tp / max(1.0, tp + fn)),
        'false_positive_rate': float(fp / max(1.0, fp + tn)),
        'false_negative_rate': float(fn / max(1.0, fn + tp)),
        'brier': float(np.mean((p - y) ** 2)),
        'ece': float(ece),
    }


def run_eval_with_shield(env, policy, risk_model, threshold, num_tasks, device, audit_risk_labels=True):
    env.reset()
    shield_overrides = 0
    shield_queries = 0
    true_positive_overrides = 0
    false_positive_overrides = 0
    selected_labels = []
    selected_scores = []
    candidate_labels = []
    candidate_scores = []
    audit_risk_labels = bool(audit_risk_labels)
    hierarchical_admission = bool(getattr(env, '_risk_hierarchical_admission', False))
    fallback_mode = str(getattr(env, '_risk_fallback_mode', 'min_risk'))
    fallback_risk_margin = float(getattr(env, '_risk_fallback_margin', 0.02))
    for _ in range(num_tasks):
        if hierarchical_admission:
            obs = reset_task_with_risk_admission(
                env,
                risk_model,
                float(getattr(env, '_risk_admission_threshold', threshold)),
                int(getattr(env, '_risk_admission_max_retries', env.admission_max_retries)),
                int(getattr(env, '_risk_admission_wait_cycles', env.admission_wait_max_cycles)),
                device,
            )
        else:
            obs = move_obs_to_device(env.reset_task(), device)
        done = False
        while not done:
            if policy is None:
                action_idx = None
            else:
                with torch.no_grad():
                    _value, action, _logp = policy.act(obs, deterministic=True)
                action_idx = int(action.item())

            if action_idx is not None and risk_model is not None:
                legal = obs['legal_action_mask'] > 0
                shield_queries += 1
                num_candidates = int(obs['candidate_nodes'].numel())
                invalid_action = (
                    action_idx < 0
                    or action_idx >= num_candidates
                    or (not bool(legal[action_idx]))
                )
                scores = None
                if invalid_action:
                    selected_score = 1.0
                else:
                    selected_score = float(
                        risk_score_for_candidate(
                            risk_model,
                            obs,
                            action_idx,
                            env=env,
                            selected=True,
                        ).item()
                    )

                selected_label = None
                if audit_risk_labels:
                    scores = risk_scores(risk_model, obs, env=env, selected_idx=action_idx)
                    task = env.current_task
                    current_node = env.current_node
                    candidates = [int(x.item()) for x in obs['candidate_nodes']]
                    labels = [
                        candidate_risk_label(env, task, current_node, cand, float(legal[idx].item()))
                        for idx, cand in enumerate(candidates)
                    ]
                    candidate_scores.extend(float(score) for score in scores.tolist())
                    candidate_labels.extend(float(label) for label in labels)
                    selected_score = 1.0 if invalid_action else float(scores[action_idx].item())
                    selected_label = 1.0 if invalid_action else float(labels[action_idx])
                    selected_scores.append(selected_score)
                    selected_labels.append(selected_label)

                if invalid_action or selected_score >= threshold:
                    if scores is None:
                        scores = risk_scores(risk_model, obs, env=env, selected_idx=action_idx)
                    new_action_idx = choose_shield_fallback_action(
                        env,
                        obs,
                        scores,
                        legal,
                        threshold,
                        action_idx,
                        fallback_mode=fallback_mode,
                        risk_margin=fallback_risk_margin,
                    )
                    if new_action_idx != action_idx:
                        shield_overrides += 1
                        if selected_label is not None:
                            if selected_label >= 0.5:
                                true_positive_overrides += 1
                            else:
                                false_positive_overrides += 1
                    action_idx = new_action_idx

            next_obs, _reward, done, _info = env.step(action_idx)
            if not done:
                obs = move_obs_to_device(next_obs, device)
    metrics = env.get_metrics()
    selected_metrics = binary_risk_metrics(selected_labels, selected_scores, threshold)
    candidate_metrics = binary_risk_metrics(candidate_labels, candidate_scores, threshold)
    metrics['learned_risk_shield'] = {
        'queries': int(shield_queries),
        'overrides': int(shield_overrides),
        'true_positive_overrides': int(true_positive_overrides),
        'false_positive_overrides': int(false_positive_overrides),
        'override_ratio_per_query': float(shield_overrides / max(1, shield_queries)),
        'false_positive_override_ratio': float(false_positive_overrides / max(1, shield_overrides)),
        'true_positive_override_ratio': float(true_positive_overrides / max(1, shield_overrides)),
        'threshold': float(threshold),
        'audit_risk_labels': bool(audit_risk_labels),
        'hierarchical_admission': bool(hierarchical_admission),
        'admission_threshold': float(getattr(env, '_risk_admission_threshold', threshold)),
        'selected_action_risk_precision': selected_metrics['precision'],
        'selected_action_risk_recall': selected_metrics['recall'],
        'selected_action_risk_fpr': selected_metrics['false_positive_rate'],
        'selected_action_risk_fnr': selected_metrics['false_negative_rate'],
        'selected_action_risk_brier': selected_metrics['brier'],
        'selected_action_risk_ece': selected_metrics['ece'],
        'selected_action_risk_rate': selected_metrics['risk_rate'],
        'candidate_risk_precision': candidate_metrics['precision'],
        'candidate_risk_recall': candidate_metrics['recall'],
        'candidate_risk_fpr': candidate_metrics['false_positive_rate'],
        'candidate_risk_fnr': candidate_metrics['false_negative_rate'],
        'candidate_risk_brier': candidate_metrics['brier'],
        'candidate_risk_ece': candidate_metrics['ece'],
        'candidate_risk_rate': candidate_metrics['risk_rate'],
        'fallback_mode': fallback_mode,
        'fallback_risk_margin': float(fallback_risk_margin),
    }
    return metrics


def min_legal_risk_score(model, obs, env=None):
    scores = risk_scores(model, obs, env=env)
    legal = obs['legal_action_mask'] > 0
    if not bool(torch.any(legal)):
        return 1.0
    masked_scores = torch.where(legal, scores, torch.full_like(scores, 2.0))
    return float(torch.min(masked_scores).item())


def reset_task_with_risk_admission(env, risk_model, threshold, max_retries, max_wait_cycles, device):
    env._release_finished_tasks(env.current_time)
    env._invalidate_bfs_cache()
    env.current_task_overridden = False

    task = None
    wait_cycles = 0
    task_wait_time = 0.0
    max_retries = max(1, int(max_retries))
    max_wait_cycles = max(0, int(max_wait_cycles))

    while task is None:
        for _ in range(max_retries):
            candidate = env._generate_task()
            if env.enable_admission_control and not env._check_task_feasibility(candidate):
                env.runtime_profile['admission_rejects'] += 1
                continue

            env._initialize_task_state(candidate)
            obs = move_obs_to_device(env._build_obs(env.current_task, env.current_node), device)
            risk = min_legal_risk_score(risk_model, obs, env=env)
            if risk > threshold:
                env.runtime_profile['admission_rejects'] += 1
                continue
            task = candidate
            break

        if task is not None:
            break
        if not env.active_task_heap or wait_cycles >= max_wait_cycles:
            task = env._generate_task()
            env._initialize_task_state(task)
            break

        next_release_time = max(float(env.current_time), float(env.active_task_heap[0].finish_time))
        if next_release_time <= env.current_time:
            next_release_time = env.current_time + 1e-6
        wait_delta = next_release_time - env.current_time
        env.runtime_profile['admission_waits'] += 1
        env.runtime_profile['admission_wait_time'] += wait_delta
        task_wait_time += wait_delta
        env.current_time = next_release_time
        env._release_finished_tasks(env.current_time)
        env._invalidate_bfs_cache()
        wait_cycles += 1

    task.admission_wait_time = float(task_wait_time)
    task.admission_wait_cycles = int(wait_cycles)
    env._initialize_task_state(task)
    return move_obs_to_device(env._build_obs(env.current_task, env.current_node), device)


def summarize_eval(runs):
    grouped = defaultdict(list)
    for run in runs:
        grouped[(run['topology'], run['method'])].append(run)
    rows = []
    shield_metric_names = [
        'override_ratio_per_query',
        'false_positive_override_ratio',
        'true_positive_override_ratio',
        'selected_action_risk_precision',
        'selected_action_risk_recall',
        'selected_action_risk_fpr',
        'selected_action_risk_fnr',
        'selected_action_risk_brier',
        'selected_action_risk_ece',
        'selected_action_risk_rate',
        'candidate_risk_precision',
        'candidate_risk_recall',
        'candidate_risk_fpr',
        'candidate_risk_fnr',
        'candidate_risk_brier',
        'candidate_risk_ece',
        'candidate_risk_rate',
    ]
    for (topology, method), group in sorted(grouped.items()):
        metric_list = [scalar_metrics(item['metrics']) for item in group]
        shield_entries = [item['metrics'].get('learned_risk_shield', {}) for item in group]
        row = {
            'topology': topology,
            'method': method,
            'num_runs': len(group),
            'num_tasks': int(sum(item['metrics'].get('num_tasks', 0) for item in group)),
            'success_rate_mean': float(np.mean([m['success_rate'] for m in metric_list])),
            'success_throughput_mean': float(np.mean([m['success_throughput'] for m in metric_list])),
            'completion_time_mean': float(np.mean([m['completion_time'] for m in metric_list])),
            'admission_wait_time_fraction_mean': float(np.mean([m['admission_wait_time_fraction'] for m in metric_list])),
            'admission_rejects_per_task_mean': float(np.mean([m['admission_rejects_per_task'] for m in metric_list])),
            'action_overridden_ratio_mean': float(np.mean([m['action_overridden_ratio'] for m in metric_list])),
        }
        for name in shield_metric_names:
            row[f'shield_{name}_mean'] = float(np.mean([entry.get(name, 0.0) for entry in shield_entries]))
        row['shield_override_ratio_mean'] = row['shield_override_ratio_per_query_mean']
        rows.append(row)
    return rows


def write_eval_csv(path, rows):
    if path is None:
        return
    output = resolve_path(path)
    output_dir = os.path.dirname(output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    fields = [
        'topology', 'method', 'num_runs', 'num_tasks',
        'success_rate_mean', 'success_throughput_mean', 'completion_time_mean',
        'admission_wait_time_fraction_mean', 'admission_rejects_per_task_mean',
        'action_overridden_ratio_mean', 'shield_override_ratio_mean',
        'shield_false_positive_override_ratio_mean',
        'shield_true_positive_override_ratio_mean',
        'shield_selected_action_risk_precision_mean',
        'shield_selected_action_risk_recall_mean',
        'shield_selected_action_risk_fpr_mean',
        'shield_selected_action_risk_fnr_mean',
        'shield_selected_action_risk_brier_mean',
        'shield_selected_action_risk_ece_mean',
        'shield_selected_action_risk_rate_mean',
        'shield_candidate_risk_precision_mean',
        'shield_candidate_risk_recall_mean',
        'shield_candidate_risk_fpr_mean',
        'shield_candidate_risk_fnr_mean',
        'shield_candidate_risk_brier_mean',
        'shield_candidate_risk_ece_mean',
        'shield_candidate_risk_rate_mean',
    ]
    with open(output, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})
    print(f'Saved risk-shield eval CSV to {output}')


def _audit_row(topology, threshold, runs, num_tasks, selected_labels, selected_scores, candidate_labels, candidate_scores):
    selected = binary_risk_metrics(selected_labels, selected_scores, threshold)
    candidate = binary_risk_metrics(candidate_labels, candidate_scores, threshold)
    return {
        'topology': topology,
        'threshold': float(threshold),
        'num_runs': int(len(runs)),
        'num_tasks': int(num_tasks),
        'base_success_rate_mean': float(np.mean([run['success_rate'] for run in runs])) if runs else 0.0,
        'base_success_throughput_mean': float(np.mean([run['success_throughput'] for run in runs])) if runs else 0.0,
        'base_completion_time_mean': float(np.mean([run['completion_time'] for run in runs])) if runs else 0.0,
        'selected_samples': int(selected['samples']),
        'selected_risk_rate': float(selected['risk_rate']),
        'selected_predicted_risk_rate': float(selected['predicted_risk_rate']),
        'selected_precision': float(selected['precision']),
        'selected_recall': float(selected['recall']),
        'selected_fpr': float(selected['false_positive_rate']),
        'selected_fnr': float(selected['false_negative_rate']),
        'selected_brier': float(selected['brier']),
        'selected_ece': float(selected['ece']),
        'candidate_samples': int(candidate['samples']),
        'candidate_risk_rate': float(candidate['risk_rate']),
        'candidate_predicted_risk_rate': float(candidate['predicted_risk_rate']),
        'candidate_precision': float(candidate['precision']),
        'candidate_recall': float(candidate['recall']),
        'candidate_fpr': float(candidate['false_positive_rate']),
        'candidate_fnr': float(candidate['false_negative_rate']),
        'candidate_brier': float(candidate['brier']),
        'candidate_ece': float(candidate['ece']),
        'recommended': False,
        'meets_targets': False,
        'selection_reason': '',
    }


def mark_recommended_thresholds(rows, target_recall, max_fpr):
    by_topology = defaultdict(list)
    for row in rows:
        by_topology[row['topology']].append(row)
    for topology, topo_rows in by_topology.items():
        feasible = [
            row for row in topo_rows
            if row['selected_recall'] >= float(target_recall) and row['selected_fpr'] <= float(max_fpr)
        ]
        if feasible:
            chosen = min(feasible, key=lambda row: (row['selected_predicted_risk_rate'], -row['threshold']))
            chosen['meets_targets'] = True
            chosen['selection_reason'] = 'meets_target_recall_and_fpr'
        else:
            chosen = max(
                topo_rows,
                key=lambda row: (
                    row['selected_recall'] - row['selected_fpr'],
                    -row['selected_predicted_risk_rate'],
                    row['threshold'],
                ),
            )
            chosen['selection_reason'] = 'best_effort_no_feasible_threshold'
        chosen['recommended'] = True


def write_audit_csv(path, rows):
    if path is None:
        return
    output = resolve_path(path)
    output_dir = os.path.dirname(output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    fields = [
        'topology', 'threshold', 'recommended', 'meets_targets', 'selection_reason', 'num_runs', 'num_tasks',
        'base_success_rate_mean', 'base_success_throughput_mean', 'base_completion_time_mean',
        'selected_samples', 'selected_risk_rate', 'selected_predicted_risk_rate',
        'selected_precision', 'selected_recall', 'selected_fpr', 'selected_fnr',
        'selected_brier', 'selected_ece',
        'candidate_samples', 'candidate_risk_rate', 'candidate_predicted_risk_rate',
        'candidate_precision', 'candidate_recall', 'candidate_fpr', 'candidate_fnr',
        'candidate_brier', 'candidate_ece',
    ]
    with open(output, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})
    print(f'Saved risk-shield audit CSV to {output}')


def write_raw_score_csv(path, rows):
    if path in ('', None):
        return
    output = resolve_path(path)
    output_dir = os.path.dirname(output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    fields = [
        'topology', 'seed', 'task_id', 'step_idx',
        'score', 'label', 'invalid_action',
        'candidate_count', 'legal_count',
    ]
    with open(output, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})
    print(f'Saved raw selected-action risk scores to {output} rows={len(rows)}')


def read_audit_rows(paths):
    rows = []
    for path in paths:
        with open(resolve_path(path), newline='') as f:
            for row in csv.DictReader(f):
                parsed = dict(row)
                for key in [
                    'threshold',
                    'base_success_rate_mean',
                    'selected_samples',
                    'selected_recall',
                    'selected_fpr',
                    'selected_fnr',
                    'selected_predicted_risk_rate',
                    'selected_risk_rate',
                    'selected_ece',
                    'candidate_recall',
                    'candidate_fpr',
                    'candidate_ece',
                ]:
                    if key in parsed:
                        parsed[key] = float(parsed[key])
                rows.append(parsed)
    return rows


def read_raw_score_rows(paths):
    rows = []
    for path in paths:
        source_path = resolve_path(path)
        with open(source_path, newline='') as f:
            for row in csv.DictReader(f):
                parsed = dict(row)
                parsed['_source_path'] = source_path
                for key in ['score', 'label']:
                    parsed[key] = float(parsed.get(key, 0.0) or 0.0)
                for key in ['seed', 'task_id', 'step_idx', 'candidate_count', 'legal_count']:
                    parsed[key] = int(float(parsed.get(key, 0) or 0))
                rows.append(parsed)
    return rows


def read_threshold_summary_rows(paths):
    rows = []
    for path in paths:
        with open(resolve_path(path), newline='') as f:
            for row in csv.DictReader(f):
                parsed = dict(row)
                for key in [
                    'threshold',
                    'deployment_threshold',
                    'conformal_threshold',
                    'evidence_threshold',
                    'selected_samples',
                    'selected_positive_count',
                    'selected_negative_count',
                    'selected_recall_lcb95',
                    'selected_fpr_ucb95',
                    'selected_recall',
                    'observed_recall',
                    'selected_fpr',
                    'observed_fpr',
                    'target_recall',
                    'max_fpr',
                ]:
                    if key in parsed and parsed[key] not in ('', None):
                        parsed[key] = float(parsed[key])
                rows.append(parsed)
    return rows


def calibrate_thresholds(args):
    rows = read_audit_rows(args.audit_csv)
    if not rows:
        raise RuntimeError('No audit rows loaded for threshold calibration.')

    for row in rows:
        row['recommended'] = False
        row['meets_targets'] = False
        row['selection_reason'] = ''
    mark_recommended_thresholds(rows, args.target_recall, args.max_fpr)

    recommended = [row for row in rows if row.get('recommended')]
    threshold_by_topology = {
        row['topology']: float(row['threshold'])
        for row in sorted(recommended, key=lambda item: item['topology'])
    }
    threshold_string = ','.join(
        f'{topo}={threshold:g}' for topo, threshold in threshold_by_topology.items()
    )
    payload = {
        'threshold_by_topology': threshold_by_topology,
        'threshold_string': threshold_string,
        'target_recall': float(args.target_recall),
        'max_fpr': float(args.max_fpr),
        'recommended_rows': recommended,
    }

    output = resolve_path(args.output)
    output_dir = os.path.dirname(output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output, 'w') as f:
        json.dump(payload, f, indent=2)

    print(f'Saved calibrated thresholds to {output}')
    print(f'threshold_by_topology={threshold_string}')
    for row in recommended:
        print(
            f"{row['topology']}: threshold={float(row['threshold']):.3f} "
            f"recall={float(row['selected_recall']) * 100:.2f}% "
            f"fpr={float(row['selected_fpr']) * 100:.2f}% "
            f"reason={row.get('selection_reason', '')}",
            flush=True,
        )


def _choose_threshold_for_profile(rows, target_recall, max_fpr, max_predicted_risk_rate=None):
    target_recall = float(target_recall)
    max_fpr = float(max_fpr)
    max_predicted_risk_rate = (
        None if max_predicted_risk_rate is None else float(max_predicted_risk_rate)
    )
    candidates = [
        row for row in rows
        if row['selected_recall'] >= target_recall and row['selected_fpr'] <= max_fpr
    ]
    if max_predicted_risk_rate is not None:
        candidates = [
            row for row in candidates
            if row['selected_predicted_risk_rate'] <= max_predicted_risk_rate
        ]
    if candidates:
        chosen = min(candidates, key=lambda row: (row['selected_predicted_risk_rate'], -row['threshold']))
        return chosen, 'meets_profile'
    chosen = max(
        rows,
        key=lambda row: (
            row['selected_recall'] - row['selected_fpr'],
            -row['selected_predicted_risk_rate'],
            row['threshold'],
        ),
    )
    return chosen, 'best_effort'


def _wilson_interval(successes, trials, z=1.96):
    trials = float(trials)
    if trials <= 0:
        return 0.0, 1.0
    successes = min(max(float(successes), 0.0), trials)
    phat = successes / trials
    denom = 1.0 + (z * z / trials)
    center = (phat + (z * z) / (2.0 * trials)) / denom
    spread = z * math.sqrt((phat * (1.0 - phat) / trials) + (z * z) / (4.0 * trials * trials)) / denom
    return max(0.0, center - spread), min(1.0, center + spread)


def _selected_count_estimates(row):
    selected_samples = float(row.get('selected_samples', 0.0) or 0.0)
    positives = selected_samples * float(row.get('selected_risk_rate', 0.0) or 0.0)
    negatives = max(0.0, selected_samples - positives)
    tp = positives * float(row.get('selected_recall', 0.0) or 0.0)
    fp = negatives * float(row.get('selected_fpr', 0.0) or 0.0)
    return {
        'selected_samples': selected_samples,
        'selected_positive_count': positives,
        'selected_negative_count': negatives,
        'selected_tp_count': tp,
        'selected_fp_count': fp,
    }


def _evidence_label(row, target_recall, max_fpr, min_positive_count):
    counts = _selected_count_estimates(row)
    recall_lcb, _recall_ucb = _wilson_interval(
        counts['selected_tp_count'],
        counts['selected_positive_count'],
    )
    _fpr_lcb, fpr_ucb = _wilson_interval(
        counts['selected_fp_count'],
        counts['selected_negative_count'],
    )
    point_meets = (
        float(row.get('selected_recall', 0.0) or 0.0) >= float(target_recall)
        and float(row.get('selected_fpr', 0.0) or 0.0) <= float(max_fpr)
    )
    if counts['selected_positive_count'] <= 0.0:
        label = 'no_selected_risk_evidence'
    elif counts['selected_positive_count'] < float(min_positive_count):
        label = 'weak_positive_evidence'
    elif recall_lcb >= float(target_recall) and fpr_ucb <= float(max_fpr):
        label = 'confidence_targets_met'
    elif point_meets:
        label = 'point_targets_met_confidence_weak'
    else:
        label = 'point_targets_not_met'
    return label, recall_lcb, fpr_ucb, counts


def calibrate_evidence_thresholds(args):
    rows = read_audit_rows(args.audit_csv)
    if not rows:
        raise RuntimeError('No audit rows loaded for evidence-aware threshold calibration.')

    for row in rows:
        row['recommended'] = False
        row['meets_targets'] = False
        row['selection_reason'] = ''
    mark_recommended_thresholds(rows, args.target_recall, args.max_fpr)
    recommended = [row for row in rows if row.get('recommended')]

    summary_rows = []
    threshold_by_topology = {}
    evidence_strong_threshold_by_topology = {}
    for row in sorted(recommended, key=lambda item: item['topology']):
        topology = row['topology']
        threshold = float(row['threshold'])
        label, recall_lcb, fpr_ucb, counts = _evidence_label(
            row,
            args.target_recall,
            args.max_fpr,
            args.min_positive_count,
        )
        threshold_by_topology[topology] = threshold
        if label == 'confidence_targets_met':
            evidence_strong_threshold_by_topology[topology] = threshold
        else:
            evidence_strong_threshold_by_topology[topology] = float(args.weak_evidence_threshold)
        summary_rows.append({
            'topology': topology,
            'threshold': threshold,
            'evidence_threshold': evidence_strong_threshold_by_topology[topology],
            'evidence_label': label,
            'selection_reason': row.get('selection_reason', ''),
            'selected_samples': int(counts['selected_samples']),
            'selected_positive_count': counts['selected_positive_count'],
            'selected_recall': float(row.get('selected_recall', 0.0) or 0.0),
            'selected_recall_lcb95': recall_lcb,
            'selected_fpr': float(row.get('selected_fpr', 0.0) or 0.0),
            'selected_fpr_ucb95': fpr_ucb,
            'selected_predicted_risk_rate': float(row.get('selected_predicted_risk_rate', 0.0) or 0.0),
            'selected_risk_rate': float(row.get('selected_risk_rate', 0.0) or 0.0),
        })

    output_json = resolve_path(args.output_json)
    output_dir = os.path.dirname(output_json)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    payload = {
        'threshold_by_topology': threshold_by_topology,
        'evidence_strong_threshold_by_topology': evidence_strong_threshold_by_topology,
        'target_recall': float(args.target_recall),
        'max_fpr': float(args.max_fpr),
        'min_positive_count': int(args.min_positive_count),
        'weak_evidence_threshold': float(args.weak_evidence_threshold),
        'recommended_rows': summary_rows,
    }
    with open(output_json, 'w') as f:
        json.dump(payload, f, indent=2)

    output_csv = resolve_path(args.output_csv)
    output_dir = os.path.dirname(output_csv)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    fields = [
        'topology', 'threshold', 'evidence_threshold', 'evidence_label', 'selection_reason',
        'selected_samples', 'selected_positive_count',
        'selected_recall', 'selected_recall_lcb95',
        'selected_fpr', 'selected_fpr_ucb95',
        'selected_predicted_risk_rate', 'selected_risk_rate',
    ]
    with open(output_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f'Saved evidence-aware thresholds to {output_json}')
    print(f'Saved evidence-aware threshold summary to {output_csv}')
    for row in summary_rows:
        print(
            f"{row['topology']}: threshold={row['threshold']:.3f} "
            f"label={row['evidence_label']} "
            f"pos={row['selected_positive_count']:.1f} "
            f"recall_lcb={row['selected_recall_lcb95'] * 100:.2f}% "
            f"fpr_ucb={row['selected_fpr_ucb95'] * 100:.2f}%",
            flush=True,
        )


def conformal_thresholds(args):
    rows = read_raw_score_rows(args.raw_score_csv)
    if not rows:
        raise RuntimeError('No raw score rows loaded for conformal threshold calibration.')

    by_topology = defaultdict(list)
    for row in rows:
        by_topology[row['topology']].append(row)

    alpha = max(0.0, min(1.0, 1.0 - float(args.target_recall)))
    summary_rows = []
    conformal_threshold_by_topology = {}
    deployment_threshold_by_topology = {}
    for topology in sorted(by_topology):
        topo_rows = by_topology[topology]
        positive_scores = sorted(float(row['score']) for row in topo_rows if float(row['label']) >= 0.5)
        negative_scores = [float(row['score']) for row in topo_rows if float(row['label']) < 0.5]
        n_pos = len(positive_scores)
        n_neg = len(negative_scores)
        if n_pos > 0:
            rank = int(math.floor((n_pos + 1) * alpha))
            rank = max(1, min(n_pos, rank))
            threshold = float(positive_scores[rank - 1])
            observed_recall = sum(1 for score in positive_scores if score >= threshold) / float(n_pos)
            observed_fpr = sum(1 for score in negative_scores if score >= threshold) / float(max(1, n_neg))
            if n_pos < int(args.min_positive_count):
                label = 'weak_positive_evidence'
                deployment_threshold = float(args.weak_evidence_threshold)
            elif observed_fpr <= float(args.max_fpr):
                label = 'conformal_recall_fpr_met'
                deployment_threshold = threshold
            else:
                label = 'conformal_recall_fpr_conflict'
                deployment_threshold = threshold
        else:
            threshold = float(args.weak_evidence_threshold)
            deployment_threshold = float(args.weak_evidence_threshold)
            observed_recall = 0.0
            observed_fpr = 0.0
            label = 'no_selected_risk_evidence'

        conformal_threshold_by_topology[topology] = threshold
        deployment_threshold_by_topology[topology] = deployment_threshold
        summary_rows.append({
            'topology': topology,
            'conformal_threshold': threshold,
            'deployment_threshold': deployment_threshold,
            'evidence_label': label,
            'target_recall': float(args.target_recall),
            'alpha': alpha,
            'max_fpr': float(args.max_fpr),
            'selected_samples': len(topo_rows),
            'selected_positive_count': n_pos,
            'selected_negative_count': n_neg,
            'observed_recall': observed_recall,
            'observed_fpr': observed_fpr,
            'weak_evidence_threshold': float(args.weak_evidence_threshold),
        })

    output_json = resolve_path(args.output_json)
    output_dir = os.path.dirname(output_json)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    payload = {
        'threshold_by_topology': deployment_threshold_by_topology,
        'conformal_threshold_by_topology': conformal_threshold_by_topology,
        'deployment_threshold_by_topology': deployment_threshold_by_topology,
        'target_recall': float(args.target_recall),
        'max_fpr': float(args.max_fpr),
        'min_positive_count': int(args.min_positive_count),
        'weak_evidence_threshold': float(args.weak_evidence_threshold),
        'rows': summary_rows,
    }
    with open(output_json, 'w') as f:
        json.dump(payload, f, indent=2)

    output_csv = resolve_path(args.output_csv)
    output_dir = os.path.dirname(output_csv)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    fields = [
        'topology', 'conformal_threshold', 'deployment_threshold', 'evidence_label',
        'target_recall', 'alpha', 'max_fpr',
        'selected_samples', 'selected_positive_count', 'selected_negative_count',
        'observed_recall', 'observed_fpr', 'weak_evidence_threshold',
    ]
    with open(output_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f'Saved conformal thresholds to {output_json}')
    print(f'Saved conformal threshold summary to {output_csv}')
    for row in summary_rows:
        print(
            f"{row['topology']}: conformal={row['conformal_threshold']:.3f} "
            f"deploy={row['deployment_threshold']:.3f} "
            f"pos={row['selected_positive_count']} "
            f"recall={row['observed_recall'] * 100:.2f}% "
            f"fpr={row['observed_fpr'] * 100:.2f}% "
            f"label={row['evidence_label']}",
            flush=True,
        )


def threshold_metrics_from_scores(positive_scores, negative_scores, threshold, z=1.96):
    n_pos = len(positive_scores)
    n_neg = len(negative_scores)
    tp = sum(1 for score in positive_scores if score >= threshold)
    fp = sum(1 for score in negative_scores if score >= threshold)
    recall = float(tp) / float(n_pos) if n_pos > 0 else 0.0
    fpr = float(fp) / float(n_neg) if n_neg > 0 else 0.0
    recall_lcb, _recall_ucb = _wilson_interval(tp, n_pos, z=z)
    _fpr_lcb, fpr_ucb = _wilson_interval(fp, n_neg, z=z)
    predicted_override = float(tp + fp) / float(max(1, n_pos + n_neg))
    return {
        'tp': tp,
        'fp': fp,
        'observed_recall': recall,
        'observed_fpr': fpr,
        'recall_lcb': recall_lcb,
        'fpr_ucb': fpr_ucb,
        'predicted_override': predicted_override,
    }


def confidence_thresholds(args):
    rows = read_raw_score_rows(args.raw_score_csv)
    if not rows:
        raise RuntimeError('No raw score rows loaded for confidence threshold calibration.')

    by_topology = defaultdict(list)
    for row in rows:
        by_topology[row['topology']].append(row)

    summary_rows = []
    confidence_threshold_by_topology = {}
    deployment_threshold_by_topology = {}
    z = float(args.confidence_z)
    target_recall = float(args.target_recall)
    max_fpr = float(args.max_fpr)
    for topology in sorted(by_topology):
        topo_rows = by_topology[topology]
        positive_scores = [float(row['score']) for row in topo_rows if float(row['label']) >= 0.5]
        negative_scores = [float(row['score']) for row in topo_rows if float(row['label']) < 0.5]
        n_pos = len(positive_scores)
        n_neg = len(negative_scores)
        if n_pos <= 0:
            threshold = float(args.weak_evidence_threshold)
            deployment_threshold = threshold
            metrics = threshold_metrics_from_scores(positive_scores, negative_scores, threshold, z=z)
            label = 'no_selected_risk_evidence'
        elif n_pos < int(args.min_positive_count):
            threshold = float(args.weak_evidence_threshold)
            deployment_threshold = threshold
            metrics = threshold_metrics_from_scores(positive_scores, negative_scores, threshold, z=z)
            label = 'weak_positive_evidence'
        else:
            candidates = sorted(
                {
                    float(row['score']) for row in topo_rows
                }
                | {float(args.weak_evidence_threshold), 0.0, 1.0},
                reverse=True,
            )
            chosen = None
            chosen_metrics = None
            best = None
            best_metrics = None
            for candidate in candidates:
                metrics = threshold_metrics_from_scores(
                    positive_scores,
                    negative_scores,
                    candidate,
                    z=z,
                )
                meets = (
                    metrics['recall_lcb'] >= target_recall
                    and metrics['fpr_ucb'] <= max_fpr
                )
                if meets and chosen is None:
                    chosen = candidate
                    chosen_metrics = metrics
                if best is None:
                    best = candidate
                    best_metrics = metrics
                else:
                    current_key = (
                        min(metrics['recall_lcb'] - target_recall, 0.0)
                        - max(metrics['fpr_ucb'] - max_fpr, 0.0),
                        metrics['recall_lcb'],
                        -metrics['fpr_ucb'],
                        -metrics['predicted_override'],
                        candidate,
                    )
                    best_key = (
                        min(best_metrics['recall_lcb'] - target_recall, 0.0)
                        - max(best_metrics['fpr_ucb'] - max_fpr, 0.0),
                        best_metrics['recall_lcb'],
                        -best_metrics['fpr_ucb'],
                        -best_metrics['predicted_override'],
                        best,
                    )
                    if current_key > best_key:
                        best = candidate
                        best_metrics = metrics
            if chosen is not None:
                threshold = chosen
                metrics = chosen_metrics
                label = 'confidence_targets_met'
            else:
                threshold = best
                metrics = best_metrics
                label = 'confidence_targets_not_met'
            deployment_threshold = threshold

        confidence_threshold_by_topology[topology] = threshold
        deployment_threshold_by_topology[topology] = deployment_threshold
        summary_rows.append({
            'topology': topology,
            'confidence_threshold': threshold,
            'deployment_threshold': deployment_threshold,
            'evidence_label': label,
            'target_recall': target_recall,
            'max_fpr': max_fpr,
            'confidence_z': z,
            'selected_samples': len(topo_rows),
            'selected_positive_count': n_pos,
            'selected_negative_count': n_neg,
            'observed_recall': metrics['observed_recall'],
            'recall_lcb95': metrics['recall_lcb'],
            'observed_fpr': metrics['observed_fpr'],
            'fpr_ucb95': metrics['fpr_ucb'],
            'predicted_override': metrics['predicted_override'],
            'weak_evidence_threshold': float(args.weak_evidence_threshold),
        })

    output_json = resolve_path(args.output_json)
    output_dir = os.path.dirname(output_json)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    payload = {
        'threshold_by_topology': deployment_threshold_by_topology,
        'confidence_threshold_by_topology': confidence_threshold_by_topology,
        'deployment_threshold_by_topology': deployment_threshold_by_topology,
        'target_recall': target_recall,
        'max_fpr': max_fpr,
        'min_positive_count': int(args.min_positive_count),
        'weak_evidence_threshold': float(args.weak_evidence_threshold),
        'confidence_z': z,
        'rows': summary_rows,
    }
    with open(output_json, 'w') as f:
        json.dump(payload, f, indent=2)

    output_csv = resolve_path(args.output_csv)
    output_dir = os.path.dirname(output_csv)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    fields = [
        'topology', 'confidence_threshold', 'deployment_threshold', 'evidence_label',
        'target_recall', 'max_fpr', 'confidence_z',
        'selected_samples', 'selected_positive_count', 'selected_negative_count',
        'observed_recall', 'recall_lcb95', 'observed_fpr', 'fpr_ucb95',
        'predicted_override', 'weak_evidence_threshold',
    ]
    with open(output_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f'Saved confidence-aware thresholds to {output_json}')
    print(f'Saved confidence-aware threshold summary to {output_csv}')
    for row in summary_rows:
        print(
            f"{row['topology']}: deploy={row['deployment_threshold']:.3f} "
            f"pos={row['selected_positive_count']} "
            f"recall_lcb={row['recall_lcb95'] * 100:.2f}% "
            f"fpr_ucb={row['fpr_ucb95'] * 100:.2f}% "
            f"override={row['predicted_override'] * 100:.2f}% "
            f"label={row['evidence_label']}",
            flush=True,
        )


def topology_descriptor(env):
    node_num = max(1, int(getattr(env, 'node_num', 1)))
    degrees = np.asarray(getattr(env, 'node_degrees', np.zeros(node_num)), dtype=np.float64)
    if degrees.size != node_num:
        degrees = np.resize(degrees, node_num)
    link_capacity = np.asarray(
        getattr(env, 'link_capacity', np.zeros((node_num, node_num))),
        dtype=np.float64,
    )
    positive_caps = link_capacity[link_capacity > 0.0]
    edge_count = float(positive_caps.size) / 2.0
    density = edge_count / max(1.0, float(node_num * (node_num - 1)) / 2.0)
    compute_nodes = np.flatnonzero(
        (np.asarray(getattr(env, 'is_compute_node', np.zeros(node_num))) > 0)
        & (np.asarray(getattr(env, 'node_total_compute', np.zeros(node_num))) > 0)
    )
    compute_density = float(compute_nodes.size) / float(node_num)
    if compute_nodes.size and getattr(env, 'shortest_hop_dist', None) is not None:
        dist = np.min(np.asarray(env.shortest_hop_dist)[:, compute_nodes], axis=1).astype(np.float64)
        finite = np.isfinite(dist)
        mean_dist_to_compute = float(np.mean(dist[finite])) if np.any(finite) else 0.0
        max_dist_to_compute = float(np.max(dist[finite])) if np.any(finite) else 0.0
    else:
        mean_dist_to_compute = 0.0
        max_dist_to_compute = 0.0
    hop_budget = max(1.0, float(getattr(env, 'max_hops', 1)))
    raw = {
        'node_num': float(node_num),
        'edge_count': edge_count,
        'mean_degree': float(np.mean(degrees)) if degrees.size else 0.0,
        'std_degree': float(np.std(degrees)) if degrees.size else 0.0,
        'max_degree': float(np.max(degrees)) if degrees.size else 0.0,
        'edge_density': float(density),
        'compute_density': float(compute_density),
        'high_bw_fraction': float(np.mean(positive_caps >= 1000.0)) if positive_caps.size else 0.0,
        'mean_dist_to_compute': mean_dist_to_compute,
        'max_dist_to_compute': max_dist_to_compute,
        'hop_budget': hop_budget,
    }
    vector = np.asarray(
        [
            min(1.5, math.log1p(raw['node_num']) / math.log1p(1000.0)),
            min(1.5, raw['mean_degree'] / 20.0),
            min(1.5, raw['std_degree'] / 20.0),
            min(1.5, raw['max_degree'] / 100.0),
            min(1.5, raw['edge_density'] * 20.0),
            min(1.5, raw['compute_density'] * 5.0),
            min(1.5, raw['high_bw_fraction']),
            min(1.5, raw['mean_dist_to_compute'] / hop_budget),
            min(1.5, raw['max_dist_to_compute'] / hop_budget),
            min(1.5, hop_budget / float(node_num)),
        ],
        dtype=np.float64,
    )
    return raw, vector


def topology_descriptor_for_name(topology, task_cfg, train_cfg, compute_config, seed):
    eval_args = EvalArgs(topology, seed, 'none', train_cfg, compute_config)
    env = CPNEnv(eval_args, task_cfg, train_cfg, eval_args.compute_config)
    env.setup(topology)
    return topology_descriptor(env)


def threshold_value_from_row(row):
    for key in ['deployment_threshold', 'threshold', 'evidence_threshold', 'conformal_threshold']:
        if row.get(key, '') not in ('', None):
            return float(row[key])
    raise ValueError(f'Cannot find threshold value in row for topology={row.get("topology")}')


def threshold_row_has_strong_evidence(row, min_positive_count):
    label = str(row.get('evidence_label', '') or '').strip()
    weak_labels = {
        'weak_positive_evidence',
        'no_selected_risk_evidence',
        'conformal_recall_fpr_conflict',
        'point_targets_not_met',
    }
    if label in weak_labels:
        return False
    positive_count = float(row.get('selected_positive_count', 0.0) or 0.0)
    return positive_count >= float(min_positive_count)


def raw_score_evidence_by_topology(paths):
    evidence = {}
    if not paths:
        return evidence
    by_topology = defaultdict(lambda: {
        'selected_samples': 0,
        'selected_positive_count': 0,
        'audit_task_keys': set(),
    })
    for row in read_raw_score_rows(paths):
        topology = row.get('topology', '')
        if not topology:
            continue
        payload = by_topology[topology]
        payload['selected_samples'] += 1
        if float(row.get('label', 0.0) or 0.0) >= 0.5:
            payload['selected_positive_count'] += 1
        payload['audit_task_keys'].add((
            row.get('_source_path', ''),
            int(row.get('seed', 0) or 0),
            int(row.get('task_id', 0) or 0),
        ))
    for topology, payload in by_topology.items():
        audit_tasks = len(payload['audit_task_keys'])
        positives = int(payload['selected_positive_count'])
        selected_samples = int(payload['selected_samples'])
        evidence[topology] = {
            'raw_selected_samples': selected_samples,
            'raw_selected_positive_count': positives,
            'raw_audit_tasks': audit_tasks,
            'raw_positive_per_task': (
                float(positives) / float(audit_tasks) if audit_tasks > 0 else 0.0
            ),
            'raw_positive_per_selected_sample': (
                float(positives) / float(selected_samples) if selected_samples > 0 else 0.0
            ),
        }
    return evidence


def threshold_row_counts(row):
    selected_samples = float(row.get('selected_samples', 0.0) or 0.0)
    positive_count = row.get('selected_positive_count', '')
    if positive_count in ('', None):
        positive_count = selected_samples * float(row.get('selected_risk_rate', 0.0) or 0.0)
    positive_count = float(positive_count or 0.0)
    negative_count = row.get('selected_negative_count', '')
    if negative_count in ('', None):
        negative_count = max(0.0, selected_samples - positive_count)
    negative_count = float(negative_count or 0.0)
    observed_recall = float(
        row.get('observed_recall', row.get('selected_recall', 0.0)) or 0.0
    )
    observed_fpr = float(
        row.get('observed_fpr', row.get('selected_fpr', 0.0)) or 0.0
    )
    recall_lcb, _recall_ucb = _wilson_interval(
        positive_count * observed_recall,
        positive_count,
    )
    _fpr_lcb, fpr_ucb = _wilson_interval(
        negative_count * observed_fpr,
        negative_count,
    )
    return {
        'selected_samples': selected_samples,
        'selected_positive_count': positive_count,
        'selected_negative_count': negative_count,
        'observed_recall': observed_recall,
        'observed_fpr': observed_fpr,
        'recall_lcb95': recall_lcb,
        'fpr_ucb95': fpr_ucb,
    }


def evidence_triggered_calibration_plan(args):
    rows = read_threshold_summary_rows(args.threshold_csv)
    if not rows:
        raise RuntimeError('No threshold summary rows loaded.')

    raw_evidence = raw_score_evidence_by_topology(getattr(args, 'raw_score_csv', None))
    summary_rows = []
    for row in sorted(rows, key=lambda item: item.get('topology', '')):
        topology = row.get('topology', '')
        if not topology:
            continue
        counts = threshold_row_counts(row)
        positive_count = counts['selected_positive_count']
        negative_count = counts['selected_negative_count']
        observed_recall = counts['observed_recall']
        observed_fpr = counts['observed_fpr']
        recall_lcb = counts['recall_lcb95']
        fpr_ucb = counts['fpr_ucb95']
        target_positive_count = int(args.target_positive_count)
        additional_positive_needed = max(0, target_positive_count - int(math.floor(positive_count)))
        raw_stats = raw_evidence.get(topology, {})
        positive_per_task = float(raw_stats.get('raw_positive_per_task', 0.0) or 0.0)
        if positive_per_task > 0.0 and additional_positive_needed > 0:
            estimated_additional_tasks = int(math.ceil(additional_positive_needed / positive_per_task))
            estimated_additional_seeds = int(math.ceil(
                estimated_additional_tasks / max(1, int(args.tasks_per_seed))
            ))
        elif additional_positive_needed > 0:
            estimated_additional_tasks = ''
            estimated_additional_seeds = ''
        else:
            estimated_additional_tasks = 0
            estimated_additional_seeds = 0

        evidence_label = str(row.get('evidence_label', '') or '')
        threshold = threshold_value_from_row(row)
        if positive_count <= 0:
            action = 'keep_conservative_fallback_and_probe'
            priority = 'medium'
            rationale = 'no selected-risk positives observed'
        elif observed_recall < float(args.target_recall) or observed_fpr > float(args.max_fpr):
            action = 'recalibrate_threshold_or_collect_more'
            priority = 'high'
            rationale = 'point recall/FPR target not met'
        elif positive_count < float(args.min_positive_count):
            action = 'targeted_stochastic_calibration_required'
            priority = 'high'
            rationale = 'positive count below minimum evidence floor'
        elif positive_count < float(args.target_positive_count):
            action = 'targeted_stochastic_calibration_recommended'
            priority = 'medium'
            rationale = 'positive count below stable evidence target'
        elif recall_lcb < float(args.target_recall) or fpr_ucb > float(args.max_fpr):
            action = 'additional_validation_recommended'
            priority = 'medium'
            rationale = 'confidence bounds do not meet targets'
        elif evidence_label in ('weak_positive_evidence', 'no_selected_risk_evidence'):
            action = 'audit_evidence_label'
            priority = 'low'
            rationale = 'threshold row label is weak despite sufficient counts'
        else:
            action = 'no_extra_calibration_needed'
            priority = 'low'
            rationale = 'evidence targets met'

        summary_rows.append({
            'topology': topology,
            'recommended_action': action,
            'priority': priority,
            'rationale': rationale,
            'threshold': threshold,
            'evidence_label': evidence_label,
            'selected_samples': int(counts['selected_samples']),
            'selected_positive_count': positive_count,
            'selected_negative_count': negative_count,
            'observed_recall': observed_recall,
            'recall_lcb95': recall_lcb,
            'observed_fpr': observed_fpr,
            'fpr_ucb95': fpr_ucb,
            'target_positive_count': target_positive_count,
            'additional_positive_needed': additional_positive_needed,
            'raw_audit_tasks': int(raw_stats.get('raw_audit_tasks', 0) or 0),
            'raw_positive_per_task': positive_per_task,
            'estimated_additional_tasks': estimated_additional_tasks,
            'estimated_additional_seeds': estimated_additional_seeds,
            'raw_selected_samples': int(raw_stats.get('raw_selected_samples', 0) or 0),
            'raw_selected_positive_count': int(raw_stats.get('raw_selected_positive_count', 0) or 0),
        })

    output_json = resolve_path(args.output_json)
    output_dir = os.path.dirname(output_json)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    payload = {
        'target_recall': float(args.target_recall),
        'max_fpr': float(args.max_fpr),
        'min_positive_count': int(args.min_positive_count),
        'target_positive_count': int(args.target_positive_count),
        'tasks_per_seed': int(args.tasks_per_seed),
        'rows': summary_rows,
    }
    with open(output_json, 'w') as f:
        json.dump(payload, f, indent=2)

    output_csv = resolve_path(args.output_csv)
    output_dir = os.path.dirname(output_csv)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    fields = [
        'topology', 'recommended_action', 'priority', 'rationale',
        'threshold', 'evidence_label',
        'selected_samples', 'selected_positive_count', 'selected_negative_count',
        'observed_recall', 'recall_lcb95', 'observed_fpr', 'fpr_ucb95',
        'target_positive_count', 'additional_positive_needed',
        'raw_audit_tasks', 'raw_positive_per_task',
        'estimated_additional_tasks', 'estimated_additional_seeds',
        'raw_selected_samples', 'raw_selected_positive_count',
    ]
    with open(output_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f'Saved evidence-triggered calibration plan to {output_json}')
    print(f'Saved evidence-triggered calibration plan CSV to {output_csv}')
    for row in summary_rows:
        print(
            f"{row['topology']}: action={row['recommended_action']} "
            f"priority={row['priority']} "
            f"pos={row['selected_positive_count']:.1f} "
            f"add_pos={row['additional_positive_needed']} "
            f"est_tasks={row['estimated_additional_tasks']}",
            flush=True,
        )


def topology_conditioned_thresholds(args):
    rows = read_threshold_summary_rows(args.threshold_csv)
    if not rows:
        raise RuntimeError('No threshold summary rows loaded.')

    task_cfg = load_task_config_with_overrides(args)
    train_cfg = apply_config_overrides(load_yaml(args.train_config), args.train_config_override)
    target_topologies = args.target_topos
    if not target_topologies:
        target_topologies = sorted({row['topology'] for row in rows if row.get('topology')})

    descriptor_cache = {}

    def get_descriptor(topo):
        if topo not in descriptor_cache:
            descriptor_cache[topo] = topology_descriptor_for_name(
                topo,
                task_cfg,
                train_cfg,
                args.compute_config,
                args.seed,
            )
        return descriptor_cache[topo]

    exact_by_topology = {}
    source_records = []
    for row in rows:
        topology = row.get('topology')
        if not topology:
            continue
        raw, vector = get_descriptor(topology)
        threshold = threshold_value_from_row(row)
        record = {
            'topology': topology,
            'threshold': threshold,
            'evidence_label': row.get('evidence_label', ''),
            'selected_positive_count': float(row.get('selected_positive_count', 0.0) or 0.0),
            'strong_evidence': threshold_row_has_strong_evidence(row, args.min_positive_count),
            'raw': raw,
            'vector': vector,
        }
        exact_by_topology[topology] = record
        if record['strong_evidence']:
            source_records.append(record)
    if not source_records:
        raise RuntimeError('No strong-evidence source rows available for topology-conditioned prior.')

    summary_rows = []
    deployment_threshold_by_topology = {}
    prior_threshold_by_topology = {}
    for topology in target_topologies:
        raw, vector = get_descriptor(topology)
        neighbor_records = [
            record for record in source_records
            if not (bool(args.leave_one_out) and record['topology'] == topology)
        ]
        scored_neighbors = []
        for record in neighbor_records:
            distance = float(np.linalg.norm(vector - record['vector']))
            denom = 2.0 * max(1e-6, float(args.kernel_bandwidth) ** 2)
            similarity = float(math.exp(-(distance ** 2) / denom))
            scored_neighbors.append({
                'topology': record['topology'],
                'threshold': record['threshold'],
                'distance': distance,
                'similarity': similarity,
                'evidence_label': record['evidence_label'],
            })
        scored_neighbors.sort(key=lambda item: (-item['similarity'], item['distance']))
        weights = np.asarray([item['similarity'] for item in scored_neighbors], dtype=np.float64)
        thresholds = np.asarray([item['threshold'] for item in scored_neighbors], dtype=np.float64)
        if weights.size and float(np.sum(weights)) > 0.0:
            prior_threshold = float(np.sum(weights * thresholds) / np.sum(weights))
            effective_neighbors = float((np.sum(weights) ** 2) / max(1e-12, np.sum(weights ** 2)))
            nearest_similarity = float(weights[0])
            nearest_distance = float(scored_neighbors[0]['distance'])
            nearest_topology = scored_neighbors[0]['topology']
        else:
            prior_threshold = float(args.weak_evidence_threshold)
            effective_neighbors = 0.0
            nearest_similarity = 0.0
            nearest_distance = float('inf')
            nearest_topology = ''

        exact = exact_by_topology.get(topology)
        support_met = (
            nearest_similarity >= float(args.min_similarity)
            and effective_neighbors >= float(args.min_effective_neighbors)
        )
        if exact is not None and not bool(args.leave_one_out):
            deployment_threshold = exact['threshold']
            decision = 'exact_calibrated_threshold'
            evidence_label = exact['evidence_label']
        elif bool(args.allow_prior_deployment) and support_met:
            deployment_threshold = prior_threshold
            decision = 'topology_prior_supported'
            evidence_label = 'topology_prior'
        else:
            deployment_threshold = float(args.weak_evidence_threshold)
            decision = 'weak_evidence_fallback'
            evidence_label = 'no_exact_calibration'

        prior_threshold_by_topology[topology] = prior_threshold
        deployment_threshold_by_topology[topology] = deployment_threshold
        summary_rows.append({
            'topology': topology,
            'deployment_threshold': deployment_threshold,
            'topology_prior_threshold': prior_threshold,
            'decision': decision,
            'evidence_label': evidence_label,
            'support_met': int(bool(support_met)),
            'nearest_topology': nearest_topology,
            'nearest_similarity': nearest_similarity,
            'nearest_distance': nearest_distance,
            'effective_neighbors': effective_neighbors,
            'neighbor_thresholds': ';'.join(
                f"{item['topology']}:{item['similarity']:.3f}:{item['threshold']:.3f}"
                for item in scored_neighbors[: int(args.report_neighbors)]
            ),
            'node_num': raw['node_num'],
            'mean_degree': raw['mean_degree'],
            'std_degree': raw['std_degree'],
            'max_degree': raw['max_degree'],
            'edge_density': raw['edge_density'],
            'compute_density': raw['compute_density'],
            'high_bw_fraction': raw['high_bw_fraction'],
            'mean_dist_to_compute': raw['mean_dist_to_compute'],
            'max_dist_to_compute': raw['max_dist_to_compute'],
        })

    output_json = resolve_path(args.output_json)
    output_dir = os.path.dirname(output_json)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    payload = {
        'threshold_by_topology': deployment_threshold_by_topology,
        'deployment_threshold_by_topology': deployment_threshold_by_topology,
        'topology_prior_threshold_by_topology': prior_threshold_by_topology,
        'weak_evidence_threshold': float(args.weak_evidence_threshold),
        'kernel_bandwidth': float(args.kernel_bandwidth),
        'min_similarity': float(args.min_similarity),
        'min_effective_neighbors': float(args.min_effective_neighbors),
        'allow_prior_deployment': bool(args.allow_prior_deployment),
        'leave_one_out': bool(args.leave_one_out),
        'source_topologies': [record['topology'] for record in source_records],
        'rows': summary_rows,
    }
    with open(output_json, 'w') as f:
        json.dump(payload, f, indent=2)

    output_csv = resolve_path(args.output_csv)
    output_dir = os.path.dirname(output_csv)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    fields = [
        'topology', 'deployment_threshold', 'topology_prior_threshold',
        'decision', 'evidence_label', 'support_met',
        'nearest_topology', 'nearest_similarity', 'nearest_distance',
        'effective_neighbors', 'neighbor_thresholds',
        'node_num', 'mean_degree', 'std_degree', 'max_degree',
        'edge_density', 'compute_density', 'high_bw_fraction',
        'mean_dist_to_compute', 'max_dist_to_compute',
    ]
    with open(output_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f'Saved topology-conditioned thresholds to {output_json}')
    print(f'Saved topology-conditioned threshold summary to {output_csv}')
    for row in summary_rows:
        print(
            f"{row['topology']}: deploy={row['deployment_threshold']:.3f} "
            f"prior={row['topology_prior_threshold']:.3f} "
            f"decision={row['decision']} "
            f"nearest={row['nearest_topology']} sim={row['nearest_similarity']:.3f}",
            flush=True,
        )


def summarize_thresholds(args):
    rows = read_audit_rows(args.audit_csv)
    if not rows:
        raise RuntimeError('No audit rows loaded for threshold summary.')

    profiles = []
    for item in args.profiles.split(','):
        token = item.strip()
        if not token:
            continue
        parts = token.split(':')
        if len(parts) not in (3, 4):
            raise ValueError(
                '--profiles entries must be name:target_recall:max_fpr[:max_predicted_risk_rate]'
            )
        max_pred = None if len(parts) == 3 else float(parts[3])
        profiles.append((parts[0], float(parts[1]), float(parts[2]), max_pred))
    if not profiles:
        raise RuntimeError('No threshold profiles provided.')

    by_topology = defaultdict(list)
    for row in rows:
        by_topology[row['topology']].append(row)

    summary_rows = []
    for topology in sorted(by_topology):
        topo_rows = sorted(by_topology[topology], key=lambda row: float(row['threshold']))
        for name, target_recall, max_fpr, max_pred in profiles:
            chosen, reason = _choose_threshold_for_profile(topo_rows, target_recall, max_fpr, max_pred)
            summary_rows.append({
                'profile': name,
                'topology': topology,
                'threshold': float(chosen['threshold']),
                'selection_reason': reason,
                'target_recall': target_recall,
                'max_fpr': max_fpr,
                'max_predicted_risk_rate': '' if max_pred is None else max_pred,
                'selected_samples': int(chosen.get('selected_samples', 0)),
                'selected_risk_rate': float(chosen.get('selected_risk_rate', 0.0)),
                'selected_predicted_risk_rate': float(chosen.get('selected_predicted_risk_rate', 0.0)),
                'selected_recall': float(chosen.get('selected_recall', 0.0)),
                'selected_fpr': float(chosen.get('selected_fpr', 0.0)),
                'selected_ece': float(chosen.get('selected_ece', 0.0)),
                'candidate_recall': float(chosen.get('candidate_recall', 0.0)),
                'candidate_fpr': float(chosen.get('candidate_fpr', 0.0)),
                'candidate_ece': float(chosen.get('candidate_ece', 0.0)),
            })

    output = resolve_path(args.output)
    output_dir = os.path.dirname(output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    fields = [
        'profile', 'topology', 'threshold', 'selection_reason',
        'target_recall', 'max_fpr', 'max_predicted_risk_rate',
        'selected_samples', 'selected_risk_rate', 'selected_predicted_risk_rate',
        'selected_recall', 'selected_fpr', 'selected_ece',
        'candidate_recall', 'candidate_fpr', 'candidate_ece',
    ]
    with open(output, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f'Saved threshold summary CSV to {output}')
    for row in summary_rows:
        print(
            f"{row['profile']} {row['topology']}: "
            f"thr={row['threshold']:.3f} recall={row['selected_recall'] * 100:.2f}% "
            f"fpr={row['selected_fpr'] * 100:.2f}% "
            f"pred_risk={row['selected_predicted_risk_rate'] * 100:.2f}% "
            f"reason={row['selection_reason']}",
            flush=True,
        )


def audit_model(args):
    device = torch.device('cpu')
    task_cfg = load_task_config_with_overrides(args)
    train_cfg = apply_config_overrides(load_yaml(args.train_config), args.train_config_override)
    policy_spec = parse_policy_spec(args.policy)
    risk_model, saved_threshold = load_risk_model(args.risk_model)
    policy_deterministic = not bool(getattr(args, 'policy_stochastic', False))
    thresholds = parse_float_grid(args.threshold_grid)
    if args.include_saved_threshold:
        thresholds = sorted(set(thresholds + [float(saved_threshold)]))

    by_topology = {}
    for topo in args.topos:
        by_topology[topo] = {
            'runs': [],
            'num_tasks': 0,
            'selected_labels': [],
            'selected_scores': [],
            'candidate_labels': [],
            'candidate_scores': [],
            'selected_risk_cases': [],
            'raw_selected_scores': [],
        }
        for seed in args.seeds:
            eval_args = EvalArgs(topo, seed, 'none', train_cfg, args.compute_config, policy_spec['use_gat'], policy_spec['gat_layers'])
            env = CPNEnv(eval_args, task_cfg, train_cfg, eval_args.compute_config)
            env_meta = env.setup(topo)
            policy, _load_info = load_policy(policy_spec, env_meta, device)
            env.reset()

            for _ in range(args.num_tasks):
                obs = move_obs_to_device(env.reset_task(), device)
                done = False
                step_idx = 0
                while not done:
                    with torch.no_grad():
                        _value, action, _logp = policy.act(obs, deterministic=policy_deterministic)
                    action_idx = int(action.item())
                    scores = risk_scores(risk_model, obs, env=env, selected_idx=action_idx)
                    legal = obs['legal_action_mask'] > 0
                    task = env.current_task
                    current_node = env.current_node
                    candidates = [int(x.item()) for x in obs['candidate_nodes']]
                    labels = [
                        candidate_risk_label(env, task, current_node, cand, float(legal[idx].item()))
                        for idx, cand in enumerate(candidates)
                    ]
                    invalid_action = action_idx < 0 or action_idx >= scores.numel() or (not bool(legal[action_idx]))
                    selected_score = 1.0 if invalid_action else float(scores[action_idx].item())
                    selected_label = 1.0 if invalid_action else float(labels[action_idx])

                    by_topology[topo]['selected_scores'].append(selected_score)
                    by_topology[topo]['selected_labels'].append(selected_label)
                    by_topology[topo]['raw_selected_scores'].append({
                        'topology': topo,
                        'seed': int(seed),
                        'task_id': int(task.task_id),
                        'step_idx': int(step_idx),
                        'score': float(selected_score),
                        'label': float(selected_label),
                        'invalid_action': bool(invalid_action),
                        'candidate_count': int(len(candidates)),
                        'legal_count': int(sum(1 for item in legal if bool(item.item()))),
                    })
                    by_topology[topo]['candidate_scores'].extend(float(score) for score in scores.tolist())
                    by_topology[topo]['candidate_labels'].extend(float(label) for label in labels)
                    if getattr(args, 'case_output', None) and selected_label >= 0.5:
                        selected_node = -1 if invalid_action else int(candidates[action_idx])
                        selected_degree = (
                            float(env.node_degrees[selected_node])
                            if selected_node >= 0 and getattr(env, 'node_degrees', None) is not None
                            else 0.0
                        )
                        current_degree = (
                            float(env.node_degrees[current_node])
                            if getattr(env, 'node_degrees', None) is not None
                            else 0.0
                        )
                        case_threshold = (
                            float(args.case_threshold)
                            if getattr(args, 'case_threshold', None) is not None
                            else float(saved_threshold)
                        )
                        by_topology[topo]['selected_risk_cases'].append({
                            'topology': topo,
                            'seed': int(seed),
                            'task_id': int(task.task_id),
                            'step_idx': int(step_idx),
                            'current_time': float(env.current_time),
                            'current_node': int(current_node),
                            'selected_node': int(selected_node),
                            'action_idx': int(action_idx),
                            'score': float(selected_score),
                            'false_negative_at_case_threshold': bool(selected_score < case_threshold),
                            'case_threshold': float(case_threshold),
                            'task': {
                                'src': int(task.src),
                                'task_type': str(task.task_type),
                                'data_size': float(task.data_size),
                                'bandwidth_demand': float(task.bandwidth_demand),
                                'compute_workload': float(task.compute_workload),
                                'deadline': float(task.deadline),
                                'min_compute': float(task.min_compute),
                                'path': [int(node) for node in task.path],
                                'hops_used': int(max(0, len(task.path) - 1)),
                                'hop_budget': int(getattr(env, 'current_max_hops_per_task', env.max_hops)),
                            },
                            'state': {
                                'candidate_count': int(len(candidates)),
                                'legal_count': int(sum(1 for item in legal if bool(item.item()))),
                                'legal_safe_count': int(
                                    sum(
                                        1 for idx, label in enumerate(labels)
                                        if bool(legal[idx].item()) and float(label) < 0.5
                                    )
                                ),
                                'current_degree': float(current_degree),
                                'selected_degree': float(selected_degree),
                                'max_link_util': float(np.max(env._current_link_utilization())),
                                'max_node_util': float(np.max(env.node_utilization)),
                            },
                            'candidates': [
                                {
                                    'idx': int(idx),
                                    'node': int(node),
                                    'legal': bool(legal[idx].item()),
                                    'label': float(labels[idx]),
                                    'score': float(scores[idx].item()),
                                }
                                for idx, node in enumerate(candidates)
                            ],
                        })

                    next_obs, _reward, done, _info = env.step(action_idx)
                    if not done:
                        obs = move_obs_to_device(next_obs, device)
                    step_idx += 1

            metrics = scalar_metrics(env.get_metrics())
            by_topology[topo]['runs'].append(metrics)
            by_topology[topo]['num_tasks'] += int(env.get_metrics().get('num_tasks', 0))
            print(
                f"{topo} audit seed={seed}: SR={metrics['success_rate'] * 100:.2f}% "
                f"selected_samples={len(by_topology[topo]['selected_labels'])}",
                flush=True,
            )

    rows = []
    for topo, payload in by_topology.items():
        for threshold in thresholds:
            rows.append(
                _audit_row(
                    topo,
                    threshold,
                    payload['runs'],
                    payload['num_tasks'],
                    payload['selected_labels'],
                    payload['selected_scores'],
                    payload['candidate_labels'],
                    payload['candidate_scores'],
                )
            )
    mark_recommended_thresholds(rows, args.target_recall, args.max_fpr)

    output = resolve_path(args.output)
    output_dir = os.path.dirname(output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    result = {
        'rows': rows,
        'thresholds': thresholds,
        'target_recall': float(args.target_recall),
        'max_fpr': float(args.max_fpr),
    }
    with open(output, 'w') as f:
        json.dump(result, f, indent=2)
    print(f'Saved risk-shield audit JSON to {output}')
    write_audit_csv(args.summary_csv, rows)
    if getattr(args, 'raw_score_output', None):
        raw_rows = []
        for payload in by_topology.values():
            raw_rows.extend(payload.get('raw_selected_scores', []))
        write_raw_score_csv(args.raw_score_output, raw_rows)

    if getattr(args, 'case_output', None):
        case_output = resolve_path(args.case_output)
        case_output_dir = os.path.dirname(case_output)
        if case_output_dir:
            os.makedirs(case_output_dir, exist_ok=True)
        cases = []
        for payload in by_topology.values():
            cases.extend(payload.get('selected_risk_cases', []))
        with open(case_output, 'w') as f:
            json.dump({'cases': cases, 'num_cases': int(len(cases))}, f, indent=2)
        print(f'Saved selected-risk audit cases to {case_output} cases={len(cases)}')
    for row in rows:
        if row['recommended']:
            print(
                f"recommended {row['topology']}: threshold={row['threshold']:.3f} "
                f"selected_recall={row['selected_recall'] * 100:.2f}% "
                f"selected_fpr={row['selected_fpr'] * 100:.2f}% "
                f"predicted_risk={row['selected_predicted_risk_rate'] * 100:.2f}%",
                flush=True,
            )


def eval_model(args):
    device = torch.device('cpu')
    task_cfg = load_task_config_with_overrides(args)
    train_cfg = apply_config_overrides(load_yaml(args.train_config), args.train_config_override)
    policy_spec = parse_policy_spec(args.policy)
    risk_model, saved_threshold = load_risk_model(args.risk_model)
    default_threshold = args.threshold if args.threshold is not None else saved_threshold
    threshold_by_topology = parse_threshold_by_topology(args.threshold_by_topology)
    threshold_by_topology.update(load_threshold_by_topology(getattr(args, 'threshold_json', None)))

    runs = []
    for topo in args.topos:
        for seed in args.seeds:
            threshold = float(threshold_by_topology.get(topo, default_threshold))
            eval_args = EvalArgs(topo, seed, 'none', train_cfg, args.compute_config, policy_spec['use_gat'], policy_spec['gat_layers'])
            env = CPNEnv(eval_args, task_cfg, train_cfg, eval_args.compute_config)
            env_meta = env.setup(topo)
            env._risk_hierarchical_admission = bool(args.hierarchical_admission)
            env._risk_admission_threshold = float(args.admission_threshold if args.admission_threshold is not None else threshold)
            env._risk_admission_max_retries = int(args.admission_max_retries)
            env._risk_admission_wait_cycles = int(args.admission_wait_cycles)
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
            suffix = 'hier_admit_risk_shield' if args.hierarchical_admission else 'risk_shield'
            method = f"{policy_spec['name']}_{suffix}"
            runs.append({
                'topology': topo,
                'seed': seed,
                'method': method,
                'policy': load_info,
                'metrics': metrics,
            })
            shield = metrics['learned_risk_shield']
            print(
                f"{topo} {method} seed={seed}: SR={metrics['scheduling_success_rate'] * 100:.2f}% "
                f"shield_override={shield['override_ratio_per_query'] * 100:.2f}% "
                f"risk_recall={shield['selected_action_risk_recall'] * 100:.2f}% "
                f"risk_fpr={shield['selected_action_risk_fpr'] * 100:.2f}% "
                f"ece={shield['candidate_risk_ece']:.4f}",
                flush=True,
            )

    result = {
        'runs': runs,
        'summary': summarize_eval(runs),
        'threshold': float(default_threshold),
        'threshold_by_topology': threshold_by_topology,
    }
    output = resolve_path(args.output)
    output_dir = os.path.dirname(output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output, 'w') as f:
        json.dump(result, f, indent=2)
    print(f'Saved risk-shield eval JSON to {output}')
    write_eval_csv(args.summary_csv, result['summary'])


def main():
    parser = argparse.ArgumentParser(description='Collect, train, and evaluate a learned CPN risk shield.')
    sub = parser.add_subparsers(dest='cmd', required=True)

    common_collect = argparse.ArgumentParser(add_help=False)
    common_collect.add_argument('--topos', nargs='+', default=['Abi'])
    common_collect.add_argument('--task-config', default='shieldroute/configs/cpn_task_standard.yaml')
    common_collect.add_argument('--task-config-override', action='append', default=[])
    common_collect.add_argument('--train-config', default='shieldroute/configs/cpn_train_bc_finetune_reward_v2_no_wait.yaml')
    common_collect.add_argument('--train-config-override', action='append', default=[])
    common_collect.add_argument('--compute-config', default=None)
    common_collect.add_argument('--num-tasks', type=int, default=500)
    common_collect.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3])

    p_collect = sub.add_parser('collect', parents=[common_collect])
    p_collect.add_argument('--policy', default=None)
    p_collect.add_argument('--policy-stochastic', action='store_true')
    p_collect.add_argument('--rollin-method', default='safe_node')
    p_collect.add_argument('--include-context', action='store_true')
    p_collect.add_argument('--include-policy-context', action='store_true')
    p_collect.add_argument('--selected-sample-weight', type=float, default=1.0)
    p_collect.add_argument('--selected-positive-weight', type=float, default=1.0)
    p_collect.add_argument('--counterfactual-risk-samples-per-step', type=int, default=0)
    p_collect.add_argument('--counterfactual-positive-weight', type=float, default=1.0)
    p_collect.add_argument('--counterfactual-allow-illegal', action='store_true')
    p_collect.add_argument('--source-sampling', default='uniform')
    p_collect.add_argument('--source-top-k', type=int, default=0)
    p_collect.add_argument('--output', default='shieldroute/analysis/effect_validation/risk_shield_dataset.pt')
    p_collect.set_defaults(func=collect_dataset)

    p_train = sub.add_parser('train')
    p_train.add_argument('--dataset', default='shieldroute/analysis/effect_validation/risk_shield_dataset.pt')
    p_train.add_argument('--output', default='shieldroute/model/risk_shield/risk_shield.pt')
    p_train.add_argument('--hidden-dim', type=int, default=96)
    p_train.add_argument('--epochs', type=int, default=8)
    p_train.add_argument('--batch-size', type=int, default=512)
    p_train.add_argument('--lr', type=float, default=1e-3)
    p_train.add_argument('--weight-decay', type=float, default=1e-4)
    p_train.add_argument('--threshold', type=float, default=0.5)
    p_train.add_argument('--seed', type=int, default=7)
    p_train.add_argument('--ignore-sample-weights', action='store_true')
    p_train.set_defaults(func=train_model)

    p_merge = sub.add_parser('merge')
    p_merge.add_argument('--datasets', nargs='+', required=True)
    p_merge.add_argument('--dataset-weights', default='')
    p_merge.add_argument('--output', required=True)
    p_merge.set_defaults(func=merge_datasets)

    p_calibrate = sub.add_parser('calibrate-thresholds')
    p_calibrate.add_argument('--audit-csv', nargs='+', required=True)
    p_calibrate.add_argument('--target-recall', type=float, default=0.95)
    p_calibrate.add_argument('--max-fpr', type=float, default=0.05)
    p_calibrate.add_argument(
        '--output',
        default='shieldroute/analysis/effect_validation/risk_shield_thresholds_calibrated.json',
    )
    p_calibrate.set_defaults(func=calibrate_thresholds)

    p_threshold_summary = sub.add_parser('summarize-thresholds')
    p_threshold_summary.add_argument('--audit-csv', nargs='+', required=True)
    p_threshold_summary.add_argument(
        '--profiles',
        default='safe95:0.95:0.05,strict95:0.95:0.01,low_cost90:0.90:0.05:0.02',
    )
    p_threshold_summary.add_argument(
        '--output',
        default='shieldroute/analysis/effect_validation/risk_shield_threshold_summary.csv',
    )
    p_threshold_summary.set_defaults(func=summarize_thresholds)

    p_evidence_thresholds = sub.add_parser('calibrate-evidence-thresholds')
    p_evidence_thresholds.add_argument('--audit-csv', nargs='+', required=True)
    p_evidence_thresholds.add_argument('--target-recall', type=float, default=0.95)
    p_evidence_thresholds.add_argument('--max-fpr', type=float, default=0.05)
    p_evidence_thresholds.add_argument('--min-positive-count', type=int, default=20)
    p_evidence_thresholds.add_argument('--weak-evidence-threshold', type=float, default=0.95)
    p_evidence_thresholds.add_argument(
        '--output-json',
        default='shieldroute/analysis/effect_validation/risk_shield_evidence_thresholds.json',
    )
    p_evidence_thresholds.add_argument(
        '--output-csv',
        default='shieldroute/analysis/effect_validation/risk_shield_evidence_thresholds.csv',
    )
    p_evidence_thresholds.set_defaults(func=calibrate_evidence_thresholds)

    p_conformal = sub.add_parser('conformal-thresholds')
    p_conformal.add_argument('--raw-score-csv', nargs='+', required=True)
    p_conformal.add_argument('--target-recall', type=float, default=0.95)
    p_conformal.add_argument('--max-fpr', type=float, default=0.05)
    p_conformal.add_argument('--min-positive-count', type=int, default=20)
    p_conformal.add_argument('--weak-evidence-threshold', type=float, default=0.95)
    p_conformal.add_argument(
        '--output-json',
        default='shieldroute/analysis/effect_validation/risk_shield_conformal_thresholds.json',
    )
    p_conformal.add_argument(
        '--output-csv',
        default='shieldroute/analysis/effect_validation/risk_shield_conformal_thresholds.csv',
    )
    p_conformal.set_defaults(func=conformal_thresholds)

    p_confidence = sub.add_parser('confidence-thresholds')
    p_confidence.add_argument('--raw-score-csv', nargs='+', required=True)
    p_confidence.add_argument('--target-recall', type=float, default=0.95)
    p_confidence.add_argument('--max-fpr', type=float, default=0.05)
    p_confidence.add_argument('--min-positive-count', type=int, default=20)
    p_confidence.add_argument('--weak-evidence-threshold', type=float, default=0.95)
    p_confidence.add_argument('--confidence-z', type=float, default=1.96)
    p_confidence.add_argument(
        '--output-json',
        default='shieldroute/analysis/effect_validation/risk_shield_confidence_thresholds.json',
    )
    p_confidence.add_argument(
        '--output-csv',
        default='shieldroute/analysis/effect_validation/risk_shield_confidence_thresholds.csv',
    )
    p_confidence.set_defaults(func=confidence_thresholds)

    p_calibration_plan = sub.add_parser('evidence-triggered-plan')
    p_calibration_plan.add_argument('--threshold-csv', nargs='+', required=True)
    p_calibration_plan.add_argument('--raw-score-csv', nargs='+', default=[])
    p_calibration_plan.add_argument('--target-recall', type=float, default=0.95)
    p_calibration_plan.add_argument('--max-fpr', type=float, default=0.05)
    p_calibration_plan.add_argument('--min-positive-count', type=int, default=20)
    p_calibration_plan.add_argument('--target-positive-count', type=int, default=50)
    p_calibration_plan.add_argument('--tasks-per-seed', type=int, default=500)
    p_calibration_plan.add_argument(
        '--output-json',
        default='shieldroute/analysis/effect_validation/risk_shield_evidence_triggered_plan.json',
    )
    p_calibration_plan.add_argument(
        '--output-csv',
        default='shieldroute/analysis/effect_validation/risk_shield_evidence_triggered_plan.csv',
    )
    p_calibration_plan.set_defaults(func=evidence_triggered_calibration_plan)

    p_topology_thresholds = sub.add_parser('topology-conditioned-thresholds')
    p_topology_thresholds.add_argument('--threshold-csv', nargs='+', required=True)
    p_topology_thresholds.add_argument('--target-topos', nargs='+', default=None)
    p_topology_thresholds.add_argument('--task-config', default='shieldroute/configs/cpn_task_standard.yaml')
    p_topology_thresholds.add_argument('--task-config-override', action='append', default=[])
    p_topology_thresholds.add_argument(
        '--train-config',
        default='shieldroute/configs/cpn_train_bc_finetune_reward_v2_no_wait.yaml',
    )
    p_topology_thresholds.add_argument('--train-config-override', action='append', default=[])
    p_topology_thresholds.add_argument('--compute-config', default=None)
    p_topology_thresholds.add_argument('--seed', type=int, default=1)
    p_topology_thresholds.add_argument('--min-positive-count', type=int, default=20)
    p_topology_thresholds.add_argument('--weak-evidence-threshold', type=float, default=0.95)
    p_topology_thresholds.add_argument('--kernel-bandwidth', type=float, default=0.35)
    p_topology_thresholds.add_argument('--min-similarity', type=float, default=0.20)
    p_topology_thresholds.add_argument('--min-effective-neighbors', type=float, default=1.0)
    p_topology_thresholds.add_argument('--report-neighbors', type=int, default=3)
    p_topology_thresholds.add_argument('--allow-prior-deployment', action='store_true')
    p_topology_thresholds.add_argument('--leave-one-out', action='store_true')
    p_topology_thresholds.add_argument(
        '--output-json',
        default='shieldroute/analysis/effect_validation/risk_shield_topology_conditioned_thresholds.json',
    )
    p_topology_thresholds.add_argument(
        '--output-csv',
        default='shieldroute/analysis/effect_validation/risk_shield_topology_conditioned_thresholds.csv',
    )
    p_topology_thresholds.set_defaults(func=topology_conditioned_thresholds)

    p_eval = sub.add_parser('eval', parents=[common_collect])
    p_eval.add_argument('--policy', required=True)
    p_eval.add_argument('--risk-model', default='shieldroute/model/risk_shield/risk_shield.pt')
    p_eval.add_argument('--threshold', type=float, default=None)
    p_eval.add_argument('--threshold-by-topology', default=None)
    p_eval.add_argument('--threshold-json', default=None)
    p_eval.add_argument('--hierarchical-admission', action='store_true')
    p_eval.add_argument('--admission-threshold', type=float, default=None)
    p_eval.add_argument('--admission-max-retries', type=int, default=100)
    p_eval.add_argument('--admission-wait-cycles', type=int, default=5)
    p_eval.add_argument(
        '--fallback-mode',
        choices=['min_risk', 'risk_viability', 'viability_first', 'random_legal', 'ksp'],
        default='min_risk',
    )
    p_eval.add_argument('--fallback-risk-margin', type=float, default=0.02)
    p_eval.add_argument(
        '--skip-risk-audit-labels',
        action='store_true',
        help='Skip selected/candidate risk-label diagnostics and use the faster deployment-style shield path.',
    )
    p_eval.add_argument('--output', default='shieldroute/analysis/effect_validation/risk_shield_eval.json')
    p_eval.add_argument('--summary-csv', default='shieldroute/analysis/effect_validation/risk_shield_eval.csv')
    p_eval.set_defaults(func=eval_model)

    p_audit = sub.add_parser('audit', parents=[common_collect])
    p_audit.add_argument('--policy', required=True)
    p_audit.add_argument('--policy-stochastic', action='store_true')
    p_audit.add_argument('--risk-model', default='shieldroute/model/risk_shield/risk_shield.pt')
    p_audit.add_argument('--threshold-grid', default='0.1,0.2,0.3,0.4,0.5,0.6,0.7')
    p_audit.add_argument('--include-saved-threshold', action='store_true')
    p_audit.add_argument('--target-recall', type=float, default=0.95)
    p_audit.add_argument('--max-fpr', type=float, default=0.05)
    p_audit.add_argument('--case-output', default=None)
    p_audit.add_argument('--case-threshold', type=float, default=None)
    p_audit.add_argument('--raw-score-output', default=None)
    p_audit.add_argument('--output', default='shieldroute/analysis/effect_validation/risk_shield_audit.json')
    p_audit.add_argument('--summary-csv', default='shieldroute/analysis/effect_validation/risk_shield_audit.csv')
    p_audit.set_defaults(func=audit_model)

    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
