import argparse
import json
import os
import random
import sys

import torch
import torch.nn.functional as F
import yaml


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
MACRO_ROOT = os.path.abspath(os.path.join(THIS_DIR, '../..'))
REPO_ROOT = os.path.abspath(os.path.join(MACRO_ROOT, '..'))
sys.path.insert(0, MACRO_ROOT)

from net_env.cpn_env import CPNEnv
from policy_network.macro_model import MacroPolicy


def resolve_path(path):
    if path is None:
        return None
    if os.path.isabs(path):
        return path
    for candidate in (os.path.abspath(path), os.path.join(REPO_ROOT, path), os.path.join(MACRO_ROOT, path)):
        if os.path.exists(candidate):
            return candidate
    return os.path.abspath(path)


def load_yaml(path):
    with open(resolve_path(path), 'r') as f:
        return yaml.safe_load(f)


class Args:
    def __init__(self, cli, train_cfg):
        self.env_name = cli.env_name
        self.task_seed = cli.task_seed
        self.benchmark_seed = cli.task_seed + 1000003
        self.benchmark_mode = 'none'
        self.cuda = False
        self.compute_config = resolve_path(cli.compute_config)
        self.auto_generate_compute = True
        self.max_hops = int(train_cfg.get('max_hops', 16))
        self.mode = 'train'
        self.use_gat = bool(train_cfg.get('use_gat', True))
        self.gat_layers = int(train_cfg.get('gat_layers', 2))


def move_obs_to_device(obs, device):
    moved = {}
    for key, value in obs.items():
        moved[key] = value.to(device) if torch.is_tensor(value) else value
    return moved


def main():
    parser = argparse.ArgumentParser(description='Warm-start MacroPolicy with a greedy teacher')
    parser.add_argument('--env-name', default='DialtelecomCz')
    parser.add_argument('--topos', nargs='+', default=None,
                        help='optional topology list for cross-topology behavior cloning')
    parser.add_argument('--task-config', default='shieldroute/configs/cpn_task_standard.yaml')
    parser.add_argument('--train-config', default='shieldroute/configs/cpn_train_improved.yaml')
    parser.add_argument(
        '--teacher',
        default='safe_node',
        choices=['sp_node', 'wp_node', 'safe_node', 'greedy_sp', 'greedy_wp', 'greedy_safe'],
    )
    parser.add_argument('--num-tasks', type=int, default=5000)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--task-seed', type=int, default=1)
    parser.add_argument('--compute-config', default=None)
    parser.add_argument('--model-load-path', default=None)
    parser.add_argument('--model-save-path', default='shieldroute/model/bc_warmstart')
    parser.add_argument('--save-metrics-json', default=None)
    parser.add_argument(
        '--rollin-policy',
        default='teacher',
        choices=['teacher', 'student', 'mixed'],
        help='which policy to execute while collecting supervised states',
    )
    parser.add_argument(
        '--student-rollin-prob',
        type=float,
        default=0.5,
        help='probability of executing the student action when --rollin-policy=mixed',
    )
    parser.add_argument(
        '--topo-weights',
        nargs='+',
        type=float,
        default=None,
        help='optional sampling weights matching --topos order, e.g. 4 2 1 1',
    )
    parser.add_argument(
        '--teacher-loss-mask-mode',
        default='all',
        choices=['all', 'legal'],
        help='all preserves historical BC CE over every candidate; legal masks illegal candidates in the CE target',
    )
    parser.add_argument(
        '--mistake-loss-weight',
        type=float,
        default=1.0,
        help='multiply teacher loss on states where the current deterministic policy disagrees with the teacher',
    )
    args_cli = parser.parse_args()

    device = torch.device('cpu')
    rollin_rng = random.Random(int(args_cli.task_seed) + 424242)
    task_cfg = load_yaml(args_cli.task_config)
    train_cfg = load_yaml(args_cli.train_config)
    train_cfg = dict(train_cfg)
    train_cfg['enable_policy_risk_fallback'] = False

    topo_names = args_cli.topos if args_cli.topos else [args_cli.env_name]
    topo_weights = None
    if args_cli.topo_weights is not None:
        if len(args_cli.topo_weights) != len(topo_names):
            raise ValueError('--topo-weights length must match the number of topologies')
        if any(w < 0 for w in args_cli.topo_weights) or sum(args_cli.topo_weights) <= 0:
            raise ValueError('--topo-weights must be non-negative and have positive sum')
        topo_weights = [float(w) for w in args_cli.topo_weights]
    envs = []
    for topo_idx, topo_name in enumerate(topo_names):
        env_args = Args(args_cli, train_cfg)
        env_args.env_name = topo_name
        env_args.task_seed = int(args_cli.task_seed) + topo_idx * 10007
        env_args.benchmark_seed = int(args_cli.task_seed) + topo_idx * 10007 + 1000003
        env = CPNEnv(env_args, task_cfg, train_cfg, env_args.compute_config)
        env_meta = env.setup(topo_name)
        env.reset()
        envs.append((topo_name, env, env_meta))

    env_meta = envs[0][2]

    policy = MacroPolicy(env_meta).to(device)
    if args_cli.model_load_path:
        ckpt = resolve_path(args_cli.model_load_path)
        if os.path.isdir(ckpt):
            ckpt = os.path.join(ckpt, 'macro_policy.pth')
        state = torch.load(ckpt, map_location=device)
        current = policy.state_dict()
        for key, value in state.items():
            if key in current and current[key].shape == value.shape:
                current[key] = value
        policy.load_state_dict(current)

    optimizer = torch.optim.Adam(policy.parameters(), lr=args_cli.lr)
    teacher_mode = CPNEnv.normalize_benchmark_mode(args_cli.teacher)
    losses = []
    correct = 0
    total = 0
    batch_losses = []

    for task_idx in range(args_cli.num_tasks):
        if topo_weights is None:
            _topo_name, env, _env_meta = envs[task_idx % len(envs)]
        else:
            _topo_name, env, _env_meta = rollin_rng.choices(envs, weights=topo_weights, k=1)[0]
        obs = env.reset_task()
        done = False
        while not done:
            candidates = env._build_candidate_nodes(env.current_node)
            legal_mask = env._build_legal_action_mask(env.current_task, env.current_node, candidates)

            old_mode = env.benchmark_mode
            env.benchmark_mode = teacher_mode
            teacher_node = env._benchmark_next_node(env.current_task, candidates, legal_mask)
            env.benchmark_mode = old_mode
            if teacher_node is None or teacher_node not in candidates:
                break

            target_idx = int(candidates.index(teacher_node))
            obs_device = move_obs_to_device(obs, device)
            _value, logits = policy._forward_common(obs_device)
            legal_tensor = obs_device['legal_action_mask'].to(logits.device)
            masked_logits = torch.where(
                legal_tensor > 0,
                logits,
                torch.full_like(logits, -1e9),
            )
            if legal_tensor[target_idx].item() <= 0:
                break
            target = torch.tensor([target_idx], dtype=torch.long, device=device)
            pred = int(torch.argmax(masked_logits).item())
            if args_cli.teacher_loss_mask_mode == 'legal':
                loss_logits = masked_logits
            else:
                loss_logits = logits
            loss = F.cross_entropy(loss_logits.view(1, -1), target)
            if pred != target_idx and args_cli.mistake_loss_weight > 1.0:
                loss = loss * float(args_cli.mistake_loss_weight)
            batch_losses.append(loss)

            correct += int(pred == target_idx)
            total += 1

            if len(batch_losses) >= args_cli.batch_size:
                optimizer.zero_grad()
                batch_loss = torch.stack(batch_losses).mean()
                batch_loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                optimizer.step()
                losses.append(float(batch_loss.item()))
                batch_losses.clear()

            execute_idx = target_idx
            if args_cli.rollin_policy == 'student':
                execute_idx = pred
            elif args_cli.rollin_policy == 'mixed':
                prob = max(0.0, min(1.0, float(args_cli.student_rollin_prob)))
                if rollin_rng.random() < prob:
                    execute_idx = pred

            next_obs, _reward, done, _info = env.step(execute_idx)
            if not done:
                obs = next_obs

        if (task_idx + 1) % 500 == 0:
            acc = correct / max(1, total)
            recent_loss = losses[-1] if losses else 0.0
            print(f'[bc] task={task_idx + 1}, loss={recent_loss:.4f}, teacher_acc={acc:.4f}', flush=True)

    if batch_losses:
        optimizer.zero_grad()
        batch_loss = torch.stack(batch_losses).mean()
        batch_loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        losses.append(float(batch_loss.item()))

    os.makedirs(args_cli.model_save_path, exist_ok=True)
    torch.save(policy.state_dict(), os.path.join(args_cli.model_save_path, 'macro_policy.pth'))
    per_topology_metrics = {topo_name: env.get_metrics() for topo_name, env, _meta in envs}
    total_tasks = sum(m['num_tasks'] for m in per_topology_metrics.values())
    total_success = sum(m['num_success'] for m in per_topology_metrics.values())
    fail_reasons = {}
    for m in per_topology_metrics.values():
        for reason, count in m.get('fail_reasons', {}).items():
            fail_reasons[reason] = fail_reasons.get(reason, 0) + int(count)
    metrics = {
        'scheduling_success_rate': float(total_success / max(1, total_tasks)),
        'num_tasks': int(total_tasks),
        'num_success': int(total_success),
        'fail_reasons': fail_reasons,
        'per_topology': per_topology_metrics,
    }
    metrics['teacher'] = {
        'mode': teacher_mode,
        'action_accuracy': correct / max(1, total),
        'supervised_steps': int(total),
        'num_tasks': int(args_cli.num_tasks),
        'topologies': topo_names,
        'topo_weights': topo_weights,
        'rollin_policy': args_cli.rollin_policy,
        'student_rollin_prob': float(args_cli.student_rollin_prob),
        'teacher_loss_mask_mode': args_cli.teacher_loss_mask_mode,
        'mistake_loss_weight': float(args_cli.mistake_loss_weight),
    }
    if args_cli.save_metrics_json is not None:
        metrics_path = resolve_path(args_cli.save_metrics_json)
        metrics_dir = os.path.dirname(metrics_path)
        if metrics_dir:
            os.makedirs(metrics_dir, exist_ok=True)
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
    print(
        f"Saved BC warm-start to {args_cli.model_save_path}; "
        f"teacher_acc={metrics['teacher']['action_accuracy']:.4f}; "
        f"teacher_SR={metrics['scheduling_success_rate'] * 100:.2f}%",
        flush=True,
    )


if __name__ == '__main__':
    main()
