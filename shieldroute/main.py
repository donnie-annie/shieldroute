import copy
import glob
import os
import tempfile
import time
import json
from collections import deque
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from policy_network.arguments import get_args
try:
    from torch_geometric.data import Data
except ImportError:  # optional dependency for legacy scenario
    Data = None

# Lazy-imported modules for legacy scenario (populated in main() when needed)
_legacy_modules_loaded = False
algo = None
utils = None
Policy = None
GNNBase = None
RolloutStorage = None
NetEnv = None
import yaml


def _resolve_path(path):
    if path is None:
        return None
    if os.path.isabs(path):
        return path
    if os.path.exists(path):
        return path
    base_dir = os.path.dirname(os.path.abspath(__file__))
    joined = os.path.join(base_dir, path)
    if os.path.exists(joined):
        return joined
    return path


def _load_yaml_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def _env_flag(name):
    value = os.environ.get(name)
    if value is None:
        return None
    return value.strip().lower() in ('1', 'true', 'yes', 'on')


def _load_macro_checkpoint_compat(actor_critic, ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    model_state = actor_critic.state_dict()

    loaded = 0
    skipped = []
    for k, v in ckpt.items():
        if k not in model_state:
            skipped.append(k)
            continue

        if model_state[k].shape == v.shape:
            model_state[k] = v
            loaded += 1
            continue

        # Backward compatibility for task feature dimension changes.
        if k == 'task_encoder.0.weight' and model_state[k].dim() == 2 and v.dim() == 2:
            new_w = model_state[k].clone()
            rows = min(new_w.size(0), v.size(0))
            cols = min(new_w.size(1), v.size(1))
            new_w[:rows, :cols] = v[:rows, :cols]
            model_state[k] = new_w
            loaded += 1
            continue

        skipped.append(k)

    actor_critic.load_state_dict(model_state)
    if skipped:
        print(f'[ckpt_compat] loaded={loaded}, skipped={len(skipped)} keys due to mismatch')


def _apply_train_cfg_overrides(args, train_cfg):
    args.lr = float(train_cfg.get('lr', args.lr))
    args.gamma = float(train_cfg.get('gamma', args.gamma))
    args.gae_lambda = float(train_cfg.get('gae_lambda', args.gae_lambda))
    args.clip_param = float(train_cfg.get('clip_param', args.clip_param))
    args.ppo_epoch = int(train_cfg.get('ppo_epoch', args.ppo_epoch))
    args.num_mini_batch = int(train_cfg.get('num_mini_batch', args.num_mini_batch))
    args.value_loss_coef = float(train_cfg.get('value_loss_coef', args.value_loss_coef))
    args.entropy_coef = float(train_cfg.get('entropy_coef', args.entropy_coef))
    args.max_grad_norm = float(train_cfg.get('max_grad_norm', args.max_grad_norm))
    args.max_hops = int(train_cfg.get('max_hops', args.max_hops))
    args.reward_mode = str(train_cfg.get('reward_mode', args.reward_mode))
    args.reward_local_weight = float(train_cfg.get('reward_local_weight', args.reward_local_weight))
    args.reward_global_weight = float(train_cfg.get('reward_global_weight', args.reward_global_weight))
    args.reward_log_interval = int(train_cfg.get('reward_log_interval', args.reward_log_interval))
    args.use_gae = bool(train_cfg.get('use_gae', args.use_gae))
    args.ckpt_steps = int(train_cfg.get('ckpt_steps', args.ckpt_steps))
    args.early_stop = bool(train_cfg.get('early_stop_enable', args.early_stop))
    args.early_stop_min_steps = int(train_cfg.get('early_stop_min_steps', args.early_stop_min_steps))
    args.early_stop_patience = int(train_cfg.get('early_stop_patience', args.early_stop_patience))
    args.early_stop_min_delta = float(train_cfg.get('early_stop_min_delta', args.early_stop_min_delta))

    # Architecture is now explicit in args/env_meta. Keep compatibility with the
    # historical ABLATION_* environment variables only when config/CLI are silent.
    env_no_gat = _env_flag('ABLATION_NO_GAT')
    if getattr(args, 'use_gat', None) is None:
        if 'use_gat' in train_cfg:
            args.use_gat = bool(train_cfg['use_gat'])
            args.architecture_source = 'train_config'
        elif env_no_gat is not None:
            args.use_gat = not bool(env_no_gat)
            args.architecture_source = 'env_ABLATION_NO_GAT'
        else:
            args.use_gat = True
            args.architecture_source = 'default'
    else:
        args.architecture_source = 'cli'

    env_gat_layers = os.environ.get('ABLATION_GAT_LAYERS')
    if getattr(args, 'gat_layers', None) is None:
        if 'gat_layers' in train_cfg:
            args.gat_layers = int(train_cfg['gat_layers'])
            args.gat_layers_source = 'train_config'
        elif env_gat_layers is not None:
            args.gat_layers = int(env_gat_layers)
            args.gat_layers_source = 'env_ABLATION_GAT_LAYERS'
        else:
            args.gat_layers = 2
            args.gat_layers_source = 'default'
    else:
        args.gat_layers_source = 'cli'


def run_cpn_macro(args):
    from net_env.cpn_env import CPNEnv
    from policy_network.macro_model import MacroPolicy
    from policy_network.macro_storage import SharedTrajectoryBuffer
    from policy_network.algo.macro_ppo import MacroPPO

    task_cfg = _load_yaml_config(_resolve_path(args.task_config))
    train_cfg = _load_yaml_config(_resolve_path(args.train_config))
    args.compute_config = _resolve_path(args.compute_config)

    # Validate config keys to catch typos early
    try:
        from net_env.config_schema import validate_train_config, validate_task_config
        for w in validate_train_config(train_cfg):
            print(w)
        for w in validate_task_config(task_cfg):
            print(w)
    except ImportError:
        pass

    _apply_train_cfg_overrides(args, train_cfg)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device('cuda:0' if args.cuda else 'cpu')

    env = CPNEnv(args, task_cfg, train_cfg, args.compute_config)
    env_meta = env.setup(args.env_name)
    print(
        '[architecture] '
        f"use_gat={env_meta.get('use_gat')}, "
        f"gat_layers={env_meta.get('gat_layers')}, "
        f"use_transformer={env_meta.get('use_transformer')}, "
        f"transformer_layers={env_meta.get('transformer_layers')}, "
        f"source={env_meta.get('architecture_source')}, "
        f"candidate_feature_mode={env_meta.get('candidate_feature_mode')}"
    )

    actor_critic = MacroPolicy(env_meta).to(device)

    if args.model_load_path is not None:
        ckpt_path = os.path.join(args.model_load_path, 'macro_policy.pth')
        if os.path.exists(ckpt_path):
            _load_macro_checkpoint_compat(actor_critic, ckpt_path, device)

    agent = MacroPPO(
        actor_critic=actor_critic,
        clip_param=args.clip_param,
        ppo_epoch=args.ppo_epoch,
        num_mini_batch=args.num_mini_batch,
        value_loss_coef=args.value_loss_coef,
        entropy_coef=args.entropy_coef,
        lr=args.lr,
        eps=args.eps,
        max_grad_norm=args.max_grad_norm,
        teacher_loss_coef=float(train_cfg.get('teacher_loss_coef', 0.0)),
        max_graph_nodes_per_minibatch=int(train_cfg.get('ppo_max_graph_nodes_per_minibatch', 12000)),
    )

    buffer = SharedTrajectoryBuffer(
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        use_gae=args.use_gae,
    )

    update_after_n_tasks = int(train_cfg.get('update_after_n_tasks', 64))
    use_linear_lr_decay = bool(train_cfg.get('use_linear_lr_decay', False))
    min_lr_ratio = float(train_cfg.get('min_lr_ratio', 0.1))
    min_lr_ratio = max(0.0, min(1.0, min_lr_ratio))
    reward_clip = float(train_cfg.get('reward_clip', 0.0))

    entropy_coef_start = float(args.entropy_coef)
    entropy_coef_final = float(train_cfg.get('entropy_coef_final', entropy_coef_start))
    entropy_anneal_steps = int(train_cfg.get('entropy_anneal_steps', args.num_env_steps))
    teacher_regularization_mode = train_cfg.get('teacher_regularization_mode', 'none')
    teacher_mode = None
    if teacher_regularization_mode not in (None, 'none', ''):
        teacher_mode = CPNEnv.normalize_benchmark_mode(str(teacher_regularization_mode))

    def _teacher_action_for_current_state(obs):
        if teacher_mode is None:
            return -1
        candidates = [int(x) for x in obs['candidate_nodes'].detach().cpu().tolist()]
        legal_mask = [float(x) for x in obs['legal_action_mask'].detach().cpu().tolist()]
        old_mode = env.benchmark_mode
        env.benchmark_mode = teacher_mode
        try:
            teacher_node = env._benchmark_next_node(env.current_task, candidates, legal_mask)
        finally:
            env.benchmark_mode = old_mode
        if teacher_node is None or teacher_node not in candidates:
            return -1
        return int(candidates.index(teacher_node))

    def _update_training_schedules(step_idx: int):
        if use_linear_lr_decay:
            progress = min(1.0, float(step_idx) / float(max(1, args.num_env_steps)))
            cur_lr = float(args.lr) * (1.0 - progress * (1.0 - min_lr_ratio))
            for pg in agent.optimizer.param_groups:
                pg['lr'] = cur_lr

        if entropy_anneal_steps > 0:
            ent_progress = min(1.0, float(step_idx) / float(max(1, entropy_anneal_steps)))
            agent.entropy_coef = entropy_coef_start + (entropy_coef_final - entropy_coef_start) * ent_progress

    deterministic = args.mode != 'train'
    episode_returns = []
    runtime_profile = {
        'policy_act_time': 0.0,
        'env_step_time': 0.0,
        'ppo_update_time': 0.0,
        'num_env_steps': int(args.num_env_steps),
        'num_updates': 0,
    }
    reward_history = []  # (step, avg_return_last_interval)
    loss_history = []  # (step, value_loss, action_loss, entropy, teacher_loss)
    reward_log_interval = int(getattr(args, 'reward_log_interval', 100))
    save_ckpt_subdirs = bool(train_cfg.get('save_ckpt_subdirs', False))
    early_stop_enabled = bool(args.mode == 'train' and args.benchmark_mode == 'none' and getattr(args, 'early_stop', False))
    early_stop_min_steps = max(1, int(getattr(args, 'early_stop_min_steps', 10000)))
    early_stop_patience = max(1, int(getattr(args, 'early_stop_patience', 8)))
    early_stop_min_delta = float(getattr(args, 'early_stop_min_delta', 1e-3))
    early_stop_best_metric = float('-inf')
    early_stop_bad_intervals = 0
    early_stop_triggered = False
    early_stop_step = None
    final_train_step = 0

    def _save_policy_checkpoint(step: int = None):
        if args.model_save_path is None or args.mode != 'train':
            return
        os.makedirs(args.model_save_path, exist_ok=True)
        torch.save(actor_critic.state_dict(), os.path.join(args.model_save_path, 'macro_policy.pth'))
        if save_ckpt_subdirs and step is not None:
            step_dir = os.path.join(args.model_save_path, f'step_{int(step)}')
            os.makedirs(step_dir, exist_ok=True)
            torch.save(actor_critic.state_dict(), os.path.join(step_dir, 'macro_policy.pth'))

    def _record_ppo_losses(step: int, losses):
        v_loss, a_loss, ent, t_loss = losses
        runtime_profile['last_value_loss'] = float(v_loss)
        runtime_profile['last_action_loss'] = float(a_loss)
        runtime_profile['last_entropy'] = float(ent)
        runtime_profile['last_teacher_loss'] = float(t_loss)
        loss_history.append((
            int(step),
            float(v_loss),
            float(a_loss),
            float(ent),
            float(t_loss),
        ))

    def _merge_ppo_profile(profile):
        for key, value in profile.items():
            if isinstance(value, (int, float)):
                runtime_profile[key] = runtime_profile.get(key, 0) + value

    def _move_obs_to_device(obs):
        moved = {}
        for k, v in obs.items():
            if torch.is_tensor(v):
                moved[k] = v.to(device)
            else:
                moved[k] = v
        return moved

    for j in range(args.num_env_steps):
        final_train_step = j + 1
        if args.mode == 'train' and args.benchmark_mode == 'none':
            _update_training_schedules(j + 1)
            if hasattr(env, 'set_training_step'):
                env.set_training_step(j + 1)

        obs = _move_obs_to_device(env.reset_task())
        done = False
        final_info = None
        episode_return = 0.0

        while not done:
            teacher_action = -1
            if args.benchmark_mode == 'none':
                act_start = time.time()
                with torch.no_grad():
                    value, action, action_log_prob = actor_critic.act(obs, deterministic=deterministic)
                runtime_profile['policy_act_time'] += time.time() - act_start
                action_idx = int(action.item())
                if args.mode == 'train':
                    teacher_action = _teacher_action_for_current_state(obs)
            else:
                value = None
                action = None
                action_log_prob = None
                action_idx = None

            env_start = time.time()
            next_obs, reward, done, info = env.step(action_idx)
            runtime_profile['env_step_time'] += time.time() - env_start
            next_obs_on_device = _move_obs_to_device(next_obs) if next_obs is not None else None
            final_info = info
            episode_return += float(reward)

            if args.mode == 'train' and args.benchmark_mode == 'none':
                executed_action = int(info.get('executed_action_idx', int(action.item())))
                if executed_action < 0:
                    executed_action = int(action.item())
                train_reward = float(reward)
                if reward_clip > 0.0:
                    train_reward = max(-reward_clip, min(reward_clip, train_reward))
                buffer.insert_transition(
                    obs=obs,
                    action=executed_action,
                    reward=train_reward,
                    done=bool(done),
                    value=float(value.item()),
                    log_prob=float(action_log_prob.item()),
                    task_id=int(info['task_id']),
                    teacher_action=teacher_action,
                    next_obs=next_obs_on_device,
                )

            if not done:
                obs = next_obs_on_device

        if args.mode == 'train':
            episode_returns.append(episode_return)
            if args.benchmark_mode == 'none':
                buffer.finish_episode(final_info)
                if len(buffer.episode_infos) >= update_after_n_tasks:
                    update_start = time.time()
                    losses = agent.update(buffer)
                    runtime_profile['ppo_update_time'] += time.time() - update_start
                    runtime_profile['num_updates'] += 1
                    _record_ppo_losses(j + 1, losses)
                    _merge_ppo_profile(getattr(agent, 'last_update_profile', {}))
                    buffer.clear()

            if (j + 1) % reward_log_interval == 0:
                recent = episode_returns[-reward_log_interval:]
                avg_recent = float(np.mean(recent)) if recent else 0.0
                reward_history.append((j + 1, avg_recent))
                # Log reward and PPO losses together for training diagnostics
                loss_info = ''
                if runtime_profile.get('last_value_loss') is not None:
                    loss_info = (
                        f", v_loss={runtime_profile['last_value_loss']:.4f}"
                        f", a_loss={runtime_profile['last_action_loss']:.4f}"
                        f", ent={runtime_profile['last_entropy']:.4f}"
                        f", teacher_loss={runtime_profile['last_teacher_loss']:.4f}"
                    )
                print(f"[reward_log] step={j+1}, avg_reward_last_{reward_log_interval}={avg_recent:.4f}"
                      f", lr={agent.optimizer.param_groups[0]['lr']:.2e}"
                      f", ent_coef={agent.entropy_coef:.4f}"
                      f"{loss_info}")

                if early_stop_enabled and (j + 1) >= early_stop_min_steps:
                    if avg_recent > early_stop_best_metric + early_stop_min_delta:
                        early_stop_best_metric = avg_recent
                        early_stop_bad_intervals = 0
                    else:
                        early_stop_bad_intervals += 1

                    if early_stop_bad_intervals >= early_stop_patience:
                        early_stop_triggered = True
                        early_stop_step = j + 1
                        print(
                            f"[early_stop] triggered at step={early_stop_step}, "
                            f"best_avg_reward={early_stop_best_metric:.4f}, "
                            f"patience={early_stop_patience}"
                        )
                        _save_policy_checkpoint(step=early_stop_step)
                        break

        if (j + 1) % max(1, args.ckpt_steps) == 0:
            _save_policy_checkpoint(step=j + 1)

    if args.mode == 'train' and len(buffer) > 0:
        update_start = time.time()
        losses = agent.update(buffer)
        runtime_profile['ppo_update_time'] += time.time() - update_start
        runtime_profile['num_updates'] += 1
        _record_ppo_losses(final_train_step, losses)
        _merge_ppo_profile(getattr(agent, 'last_update_profile', {}))
        buffer.clear()

    if final_train_step > 0:
        _save_policy_checkpoint(step=final_train_step)

    metrics = env.get_metrics()
    runtime_profile['executed_env_steps'] = int(final_train_step)
    if args.mode == 'train' and args.benchmark_mode == 'none':
        metrics['optimizer'] = {
            'final_lr': float(agent.optimizer.param_groups[0]['lr']),
            'final_entropy_coef': float(agent.entropy_coef),
            'use_linear_lr_decay': bool(use_linear_lr_decay),
            'min_lr_ratio': float(min_lr_ratio),
            'entropy_coef_start': float(entropy_coef_start),
            'entropy_coef_final': float(entropy_coef_final),
            'entropy_anneal_steps': int(entropy_anneal_steps),
            'reward_clip': float(reward_clip),
            'teacher_regularization_mode': str(teacher_regularization_mode),
            'teacher_loss_coef': float(getattr(agent, 'teacher_loss_coef', 0.0)),
            'ppo_max_graph_nodes_per_minibatch': int(getattr(agent, 'max_graph_nodes_per_minibatch', 0)),
        }
        metrics['early_stopping'] = {
            'enabled': bool(early_stop_enabled),
            'triggered': bool(early_stop_triggered),
            'stop_step': int(early_stop_step) if early_stop_step is not None else None,
            'best_avg_reward': (
                float(early_stop_best_metric)
                if early_stop_best_metric != float('-inf')
                else None
            ),
            'patience': int(early_stop_patience),
            'min_delta': float(early_stop_min_delta),
            'min_steps': int(early_stop_min_steps),
            'configured_env_steps': int(args.num_env_steps),
            'executed_env_steps': int(final_train_step),
        }
    if episode_returns:
        metrics['avg_episode_reward'] = float(np.mean(episode_returns))
        metrics['max_episode_reward'] = float(np.max(episode_returns))
        metrics['min_episode_reward'] = float(np.min(episode_returns))
        metrics['episode_rewards'] = [float(x) for x in episode_returns]
    else:
        metrics['avg_episode_reward'] = 0.0
        metrics['max_episode_reward'] = 0.0
        metrics['min_episode_reward'] = 0.0
        metrics['episode_rewards'] = []
    if loss_history:
        metrics['ppo_loss_history'] = [
            {
                'step': step,
                'value_loss': v_loss,
                'action_loss': a_loss,
                'entropy': ent,
                'teacher_loss': t_loss,
            }
            for step, v_loss, a_loss, ent, t_loss in loss_history
        ]
    prof_total = runtime_profile['policy_act_time'] + runtime_profile['env_step_time'] + runtime_profile['ppo_update_time']
    if prof_total > 0:
        runtime_profile['policy_act_ratio'] = runtime_profile['policy_act_time'] / prof_total
        runtime_profile['env_step_ratio'] = runtime_profile['env_step_time'] / prof_total
        runtime_profile['ppo_update_ratio'] = runtime_profile['ppo_update_time'] / prof_total
    else:
        runtime_profile['policy_act_ratio'] = 0.0
        runtime_profile['env_step_ratio'] = 0.0
        runtime_profile['ppo_update_ratio'] = 0.0
    ppo_total = runtime_profile.get('ppo_update_time', 0.0)
    if ppo_total > 0:
        for key in (
            'ppo_return_time',
            'ppo_batch_build_time',
            'ppo_eval_forward_time',
            'ppo_loss_time',
            'ppo_backward_time',
            'ppo_optimizer_time',
        ):
            runtime_profile[f'{key}_ratio'] = runtime_profile.get(key, 0.0) / ppo_total
    metrics['runtime_profile'] = runtime_profile
    metrics_for_print = copy.deepcopy(metrics)
    rewards_for_print = metrics_for_print.get('episode_rewards', [])
    if isinstance(rewards_for_print, list) and len(rewards_for_print) > 20:
        metrics_for_print['episode_rewards'] = {
            'count': len(rewards_for_print),
            'tail': rewards_for_print[-20:],
        }
    print('CPN Macro Metrics:', metrics_for_print)

    if args.save_metrics_json is not None:
        metrics_dir = os.path.dirname(args.save_metrics_json)
        if metrics_dir:
            os.makedirs(metrics_dir, exist_ok=True)
        with open(args.save_metrics_json, 'w') as f:
            json.dump(metrics, f, indent=2)

    # write reward history to CSV and plot if possible
    reward_csv = os.path.join(args.log_dir, 'reward_history.csv')
    os.makedirs(args.log_dir, exist_ok=True)
    with open(reward_csv, 'w') as f:
        f.write('step,avg_reward\n')
        for step, avg_r in reward_history:
            f.write(f"{step},{avg_r:.6f}\n")

    loss_csv = os.path.join(args.log_dir, 'ppo_loss_history.csv')
    with open(loss_csv, 'w') as f:
        f.write('step,value_loss,action_loss,entropy,teacher_loss\n')
        for step, v_loss, a_loss, ent, t_loss in loss_history:
            f.write(f"{step},{v_loss:.6f},{a_loss:.6f},{ent:.6f},{t_loss:.6f}\n")

    try:
        os.environ.setdefault('MPLCONFIGDIR', os.path.join(tempfile.gettempdir(), 'macro_matplotlib'))
        import matplotlib.pyplot as plt
        steps = [x[0] for x in reward_history]
        rewards = [x[1] for x in reward_history]
        if steps and rewards:
            plt.figure(figsize=(8, 5))
            plt.plot(steps, rewards, marker='o')
            plt.title('Reward Trend')
            plt.xlabel('Step')
            plt.ylabel('Avg reward per interval')
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(os.path.join(args.log_dir, 'reward_trend.png'))
            plt.close()
            print(f"Saved reward curve to {os.path.join(args.log_dir, 'reward_trend.png')}")
    except Exception as e:
        print('Matplotlib not available or failed plotting:', str(e))


def main():
    # init
    args = get_args()

    if args.scenario == 'cpn_macro':
        run_cpn_macro(args)
        return

    if Data is None:
        raise RuntimeError('torch_geometric is required for legacy scenario but is not installed.')

    global algo, utils, Policy, GNNBase, RolloutStorage, NetEnv
    if algo is None:
        from policy_network import algo as algo_mod, utils as utils_mod
        from policy_network.model import Policy as PolicyCls, GNNBase as GNNBaseCls
        from policy_network.storage import RolloutStorage as RolloutStorageCls
        from net_env.simenv import NetEnv as NetEnvCls

        algo = algo_mod
        utils = utils_mod
        Policy = PolicyCls
        GNNBase = GNNBaseCls
        RolloutStorage = RolloutStorageCls
        NetEnv = NetEnvCls

    # for reproducible
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    if args.cuda and torch.cuda.is_available() and args.cuda_deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    log_dir = os.path.expanduser(args.log_dir)
    eval_log_dir = log_dir + "/eval"
    utils.cleanup_log_dir(log_dir)
    utils.cleanup_log_dir(eval_log_dir)

    model_save_path = args.model_save_path
    model_load_path = args.model_load_path
    ckpt_step = args.ckpt_steps # model save every ckpt_step


    torch.set_num_threads(1)
    device = torch.device("cuda:0" if args.cuda else "cpu")

    # set up environment
    envs = NetEnv(args)
    num_agent, num_node, observation_spaces, action_spaces, num_type, node_state_dim, agent_to_node, edge_indexs, adj_masks = envs.setup(args.env_name) # for GNN version, we don't need action space and observation_spaces for the model's training
    request, obses = envs.reset()

    # open log file
    log_dist_files = []
    log_demand_files = []
    log_delay_files = []
    log_throughput_files = []
    log_loss_files = []
    for i in range(num_type):
        log_dist_file = open("%s/dist_type%d.log" % (log_dir, i), "w", 1)
        log_dist_files.append(log_dist_file)
        log_demand_file = open("%s/demand_type%d.log" % (log_dir, i), "w", 1)
        log_demand_files.append(log_demand_file)
        log_delay_file = open("%s/delay_type%d.log" % (log_dir, i), "w", 1)
        log_delay_files.append(log_delay_file)
        log_throughput_file = open("%s/throughput_type%d.log" % (log_dir, i), "w", 1)
        log_throughput_files.append(log_throughput_file)
        log_loss_file = open("%s/loss_type%d.log" % (log_dir, i), "w", 1)
        log_loss_files.append(log_loss_file)
    log_globalrwd_file = open("%s/globalrwd.log" % (log_dir), "w", 1)
    log_circle_file = open("%s/circle.log" % (log_dir), "w", 1)

    # building model
    actor_critics = []
    agents = []
    rollouts = []
    # for parameter sharing
    actor_critic = Policy(node_state_dim, num_node, num_type, base_kwargs={})
    if model_load_path != None:
            actor_critic.load_state_dict(torch.load("%s/agent%d.pth" % (model_load_path, 0), map_location='cpu')) #gpu data to cpu
            #actor_critic.load_state_dict(torch.load("%s/agent%d.pth" % (model_load_path, 0))) # gpu->gpu cpu->cpu

    actor_critic.to(device)

    # Create a single shared optimizer for the shared model to avoid
    # multiple optimizers updating the same parameters with inconsistent momentum.
    if args.algo == 'ppo':
        shared_agent = algo.PPO(actor_critic, args.clip_param, args.ppo_epoch, args.num_mini_batch,
                        args.value_loss_coef, args.entropy_coef, lr=args.lr,
                        eps=args.eps,
                        max_grad_norm=args.max_grad_norm)
    elif args.algo == 'a2c':
        shared_agent = algo.A2C_ACKTR(actor_critic, args.value_loss_coef,
                                args.entropy_coef, lr=args.lr,
                                eps=args.eps, alpha=args.alpha,
                                max_grad_norm=args.max_grad_norm)
    else:
        raise NotImplementedError

    for i in range(num_agent):
        actor_critics.append(actor_critic)
        agents.append(shared_agent)

        rollout = RolloutStorage(args.num_pretrain_steps, action_spaces[i], node_state_dim, 1, num_node)
        rollouts.append(rollout)
        rollouts[i].obs[0].copy_(obses[i])
        rollouts[i].set_graph(torch.tensor(edge_indexs[agent_to_node[i]], dtype=torch.long).t().contiguous(), torch.tensor(adj_masks[agent_to_node[i]]), agent_to_node[i])
        rollouts[i].to(device)


    # Pre training
    #time_costs = []
    #temp_log_file = open("temp1.log", "w", 1)
    rtype = request.rtype
    for i in range(args.num_pretrain_epochs):
        for j in range(args.num_pretrain_steps):
            # interact with the environment
            with torch.no_grad():
                values = [None] * num_agent
                actions = [None] * num_agent
                action_log_probs = [None] * num_agent
                condition_states = [None] * num_agent

                # generate routing action route by route
                curr_path = [0] * num_node
                agents_flag = [0] * num_agent
                curr_agent, path = envs.first_agent()

                while curr_agent != None and agents_flag[curr_agent] != 1:
                    for k in path:
                        curr_path[k] = 1
                    agents_flag[curr_agent] = 1

                    # curr_path indicate current passed nodes, may be not a simple path
                    # for example agent1->node0->agent1->node0->agent2
                    condition_state = torch.tensor(curr_path, dtype=torch.float32).unsqueeze(-1).to(device)
                    edge_index = rollouts[curr_agent].edge_index
                    x = rollouts[curr_agent].obs[rollouts[curr_agent].step].unsqueeze(0).to(device)
                    inputs = Data(x=x, edge_index=edge_index)
                    adj_mask = rollouts[curr_agent].adj_mask


                    #start = time.time()
                    value, action, action_log_prob = actor_critics[curr_agent].act(
                            inputs, condition_state.unsqueeze(0), agent_to_node[curr_agent], torch.tensor([rtype]).to(device), adj_mask)
                    #end = time.time()
                    #time_costs.append(end - start)

                    values[curr_agent] = value
                    actions[curr_agent] = action
                    action_log_probs[curr_agent] = action_log_prob
                    condition_states[curr_agent] = condition_state
                    curr_agent, path = envs.next_agent(curr_agent, action)
                # nodes not on the path's policy gradients will be zeroed when training
                condition_state = torch.tensor([0] * num_node, dtype=torch.float32).unsqueeze(-1).to(device)
                for k in range(num_agent):
                    if agents_flag[k] != 1:
                        edge_index = rollouts[k].edge_index
                        x = rollouts[k].obs[rollouts[k].step].unsqueeze(0).to(device)
                        inputs = Data(x=x, edge_index=edge_index)
                        adj_mask = rollouts[k].adj_mask
                        value, action, action_log_prob = actor_critics[k].act(
                                inputs, condition_state.unsqueeze(0), agent_to_node[k], torch.tensor([rtype]).to(device), adj_mask)

                        values[k] = value
                        actions[k] = action
                        action_log_probs[k] = action_log_prob
                        condition_states[k] = condition_state

            gfactors = [0.] * num_agent
            obses, rewards, path, delta_dist, delta_demand, circle_flag, rtype, globalrwd, _, _, _ = envs.step(actions, gfactors, simenv=False)

            #print(delta_dist, file=log_dist_files[rtype])
            #print(delta_demand, file=log_demand_files[rtype])
            #print(globalrwd, file=log_globalrwd_file)
            #print(circle_flag, file=log_circle_file)

            for k in range(num_agent):
                masks = torch.tensor([1.])
                rollouts[k].insert(obses[k], condition_states[k], actions[k].squeeze(0), action_log_probs[k].squeeze(0), values[k].squeeze(0), rewards[k], masks, torch.tensor([rtype]))

        for k in range(num_agent):
            # update learning rate (Note: DRL-OR-S only supports PPO algorithm)
            if args.use_linear_lr_decay:
                # decrease learning rate linearly — use epoch index i (not inner step j)
                utils.update_linear_schedule(agents[k].optimizer, i, args.num_pretrain_epochs, args.lr)
            if args.algo == 'ppo' and args.use_linear_clip_decay:
                agents[k].clip_param = args.clip_param  * (1 - i / float(args.num_pretrain_epochs))

            # update model param
            with torch.no_grad():
                condition_state = torch.tensor([0] * num_node, dtype=torch.float32).unsqueeze(-1).to(device)
                edge_index = rollouts[k].edge_index
                x = rollouts[k].obs[-1].unsqueeze(0)
                inputs = Data(x=x, edge_index=edge_index)
                next_value = actor_critics[k].get_value(inputs,
                                            condition_state.unsqueeze(0), agent_to_node[k], rollouts[k].type_indexs[-1]).detach()

                rollouts[k].compute_returns(next_value, args.use_gae, args.gamma, args.gae_lambda)
            value_loss, action_loss, dist_entropy = agents[k].update(rollouts[k])

            rollouts[k].after_update()
    #print("avg time cost:", sum(time_costs) / len(time_costs))


    # training episode
    if args.mode == 'train':
        deterministic = False
    else:
        deterministic = True

    request, obses = envs.reset()
    # update rollouts(num-steps)
    rollouts = []
    for i in range(num_agent):
        rollout = RolloutStorage(args.num_pretrain_steps, action_spaces[i], node_state_dim, 1, num_node)
        rollouts.append(rollout)
        rollouts[i].obs[0].copy_(obses[i])
        rollouts[i].set_graph(torch.tensor(edge_indexs[agent_to_node[i]], dtype=torch.long).t().contiguous(), torch.tensor(adj_masks[agent_to_node[i]]), agent_to_node[i])
        rollouts[i].to(device)

    # update adam optimizer
    for k in range(num_agent):
        agents[k].reset_optimizer()

    # training
    time_sum = 0
    rtype = request.rtype
    for j in range(args.num_env_steps):


        # changing demand for training; applied in DRL-OR-S to improve the generalization of the trained model
        '''
        if args.mode == 'train' and j % 12800 == 0:
            envs.change_env('demand_change')
        '''

        # interact with the environment
        with torch.no_grad():
            values = [None] * num_agent
            actions = [None] * num_agent
            action_log_probs = [None] * num_agent
            condition_states = [None] * num_agent

            # generate routing action route by route
            curr_path = [0] * num_node
            agents_flag = [0] * num_agent
            curr_agent, path = envs.first_agent()

            while curr_agent != None and agents_flag[curr_agent] != 1:
                for k in path:
                    curr_path[k] = 1
                agents_flag[curr_agent] = 1

                condition_state = torch.tensor(curr_path, dtype=torch.float32).unsqueeze(-1).to(device)
                edge_index = rollouts[curr_agent].edge_index
                x = rollouts[curr_agent].obs[rollouts[curr_agent].step].unsqueeze(0).to(device)
                inputs = Data(x=x, edge_index=edge_index)
                adj_mask = rollouts[curr_agent].adj_mask

                start = time.time()
                value, action, action_log_prob = actor_critics[curr_agent].act(
                        inputs, condition_state.unsqueeze(0), agent_to_node[curr_agent], torch.tensor([rtype]).to(device), adj_mask, deterministic=deterministic)
                end = time.time()
                time_sum += end - start

                values[curr_agent] = value
                actions[curr_agent] = action
                action_log_probs[curr_agent] = action_log_prob
                condition_states[curr_agent] = condition_state
                curr_agent, path = envs.next_agent(curr_agent, action)

            # nodes not on the path's policy gradients will be zeroed when training
            condition_state = torch.tensor([0] * num_node, dtype=torch.float32).unsqueeze(-1).to(device)
            for k in range(num_agent):
                if agents_flag[k] != 1:
                    edge_index = rollouts[k].edge_index
                    x = rollouts[k].obs[rollouts[k].step].unsqueeze(0).to(device)
                    inputs = Data(x=x, edge_index=edge_index)
                    adj_mask = rollouts[k].adj_mask

                    start = time.time()
                    value, action, action_log_prob = actor_critics[k].act(
                            inputs, condition_state.unsqueeze(0), agent_to_node[k], torch.tensor([rtype]).to(device), adj_mask, deterministic=deterministic)
                    end = time.time()
                    time_sum += end - start

                    values[k] = value
                    actions[k] = action
                    action_log_probs[k] = action_log_prob
                    condition_states[k] = condition_state

        gfactors = [1.] * num_agent

        obses, rewards, path, delta_dist, delta_demand, circle_flag, rtype, globalrwd, delay, throughput_rate, loss_rate = envs.step(actions, gfactors)
        #print(delta_dist, file=log_dist_files[rtype])
        #print(delta_demand, file=log_demand_files[rtype])
        #print(delay, file=log_delay_files[rtype])
        #print(throughput_rate, file=log_throughput_files[rtype])
        #print(loss_rate, file=log_loss_files[rtype])
        #print(globalrwd, file=log_globalrwd_file)
        #print(circle_flag, file=log_circle_file)

        if args.mode == 'test':
            agent_to_node, edge_indexs, adj_masks = envs.get_topo_info()
            for k in range(num_agent):
                rollouts[k].set_graph(torch.tensor(edge_indexs[agent_to_node[k]], dtype=torch.long).t().contiguous().to(device), torch.tensor(adj_masks[agent_to_node[k]]).to(device), agent_to_node[k])


        for k in range(num_agent):
            if agents_flag[k] == 1:
                masks = torch.tensor([1.])
            else:
                masks = torch.tensor([0.])
            rollouts[k].insert(obses[k], condition_states[k], actions[k].squeeze(0), action_log_probs[k].squeeze(0), values[k].squeeze(0), rewards[k], masks, torch.tensor([rtype]))

            # update model param
            if rollouts[k].step == 0:
                # update learning rate
                if args.use_linear_lr_decay:
                    # decrease learning rate linearly
                    utils.update_linear_schedule(agents[k].optimizer, j, args.num_env_steps, args.lr)
                if args.algo == 'ppo' and args.use_linear_clip_decay:
                    agents[k].clip_param = args.clip_param  * (1 - j / float(args.num_env_steps))

                # update actor and critic

                with torch.no_grad():
                    condition_state = torch.tensor([0] * num_node, dtype=torch.float32).unsqueeze(-1).to(device)
                    edge_index = rollouts[k].edge_index
                    x = rollouts[k].obs[-1].unsqueeze(0)
                    inputs = Data(x=x, edge_index=edge_index)
                    next_value = actor_critics[k].get_value(inputs,
                                                condition_state.unsqueeze(0), agent_to_node[k], rollouts[k].type_indexs[-1]).detach()

                    rollouts[k].compute_returns(next_value, args.use_gae, args.gamma, args.gae_lambda)
                if args.mode == "train":
                    value_loss, action_loss, dist_entropy = agents[k].update(rollouts[k])

                rollouts[k].after_update()


        if j % ckpt_step == 0:
            if model_save_path != None:
                save_dir = os.path.expanduser(model_save_path)
                utils.cleanup_log_dir(save_dir)
                for i in range(num_agent):
                    torch.save(actor_critics[i].state_dict(), "%s/agent%d.pth" % (model_save_path, i))

    print("average time(s) per agent:", time_sum / args.num_env_steps / num_agent)

    if model_save_path != None:
        save_dir = os.path.expanduser(model_save_path)
        utils.cleanup_log_dir(save_dir)
        for i in range(num_agent):
            torch.save(actor_critics[i].state_dict(), "%s/agent%d.pth" % (model_save_path, i))

    # Close all log files
    for f in log_dist_files:
        f.close()
    for f in log_demand_files:
        f.close()
    for f in log_delay_files:
        f.close()
    for f in log_throughput_files:
        f.close()
    for f in log_loss_files:
        f.close()
    log_globalrwd_file.close()
    log_circle_file.close()



if __name__ == "__main__":
    total_start = time.time()
    main()
    total_end =time.time()
    print("Whole training time:", total_end - total_start)
