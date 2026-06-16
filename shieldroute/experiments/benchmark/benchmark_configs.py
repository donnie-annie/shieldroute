import time
import torch
import yaml
import os
import numpy as np
from macro.main import _load_yaml_config
from macro.net_env.cpn_env import CPNEnv
from macro.policy_network.macro_model import MacroPolicy
from macro.policy_network.algo.macro_ppo import MacroPPO
from macro.policy_network.macro_storage import SharedTrajectoryBuffer

def benchmark_config_modern(config_path, num_updates=2, topology=None):
    print(f"\n--- Benchmarking {config_path} on {topology if topology else 'default'} ---")
    train_cfg = _load_yaml_config(config_path)
    
    # Minimal mock args to satisfy CPNEnv and and logic
    class Args:
        def __init__(self, cfg):
            self.lr = float(cfg.get('lr', 5e-5))
            self.gamma = float(cfg.get('gamma', 0.99))
            self.gae_lambda = float(cfg.get('gae_lambda', 0.95))
            self.clip_param = float(cfg.get('clip_param', 0.2))
            self.ppo_epoch = int(cfg.get('ppo_epoch', 4))
            self.num_mini_batch = int(cfg.get('num_mini_batch', 4))
            self.value_loss_coef = float(cfg.get('value_loss_coef', 0.5))
            self.entropy_coef = float(cfg.get('entropy_coef', 0.01))
            self.max_grad_norm = float(cfg.get('max_grad_norm', 0.5))
            self.task_seed = 42
            self.benchmark_seed = 42
            self.mode = 'train'
            self.benchmark_mode = 'none'
            self.auto_generate_compute = False
            self.task_duration_scale = float(cfg.get('task_duration_scale', 1.0))
            self.use_gae = True
            self.env_name = topology if topology else cfg.get('topology', 'Waxman_MEC_150')
            self.eps = 1e-5
            self.alpha = 0.99
            self.use_linear_lr_decay = False
            self.compute_config = None

    args = Args(train_cfg)
    device = torch.device('cpu')
    
    # Load task config
    with open('shieldroute/configs/cpn_task.yaml', 'r') as f:
        task_cfg = yaml.safe_load(f)

    # 1. Setup Env
    env = CPNEnv(args, task_cfg, train_cfg, None)
    env_meta = env.setup(args.env_name)
    
    # 2. Setup Model
    actor_critic = MacroPolicy(env_meta).to(device)
    
    # 3. Setup Agent
    agent = MacroPPO(
        actor_critic=actor_critic,
        clip_param=args.clip_param,
        ppo_epoch=args.ppo_epoch,
        num_mini_batch=args.num_mini_batch,
        value_loss_coef=args.value_loss_coef,
        entropy_coef=args.entropy_coef,
        lr=args.lr,
        eps=args.eps,
        max_grad_norm=args.max_grad_norm
    )
    
    # 4. Setup Buffer
    buffer = SharedTrajectoryBuffer(
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        use_gae=args.use_gae
    )

    update_after_n_tasks = int(train_cfg.get('update_after_n_tasks', 64))
    
    def _move_obs_to_device(obs):
        moved = {}
        for k, v in obs.items():
            if torch.is_tensor(v):
                moved[k] = v.to(device)
            else:
                moved[k] = v
        return moved

    start_time = time.time()
    updates_completed = 0
    tasks_completed = 0
    
    while updates_completed < num_updates:
        # One task (episode)
        obs = _move_obs_to_device(env.reset_task())
        done = False
        final_info = None
        
        while not done:
            with torch.no_grad():
                value, action, action_log_prob = actor_critic.act(obs, deterministic=False)
            
            action_idx = int(action.item())
            next_obs, reward, done, info = env.step(action_idx)
            final_info = info
            
            executed_action = int(info.get('executed_action_idx', action_idx))
            if executed_action < 0:
                executed_action = action_idx
                
            buffer.insert_transition(
                obs=obs,
                action=executed_action,
                reward=float(reward),
                done=bool(done),
                value=float(value.item()),
                log_prob=float(action_log_prob.item()),
                task_id=int(info['task_id']),
            )
            
            if not done:
                obs = _move_obs_to_device(next_obs)
                
        buffer.finish_episode(final_info)
        tasks_completed += 1
        
        # Check update trigger
        if len(buffer.episode_infos) >= update_after_n_tasks:
            agent.update(buffer)
            updates_completed += 1
            buffer.clear()

    total_time = time.time() - start_time
    print(f"  Result: {tasks_completed} tasks in {total_time:.2f}s ({tasks_completed/total_time:.2f} tasks/sec)")
    
    return total_time, tasks_completed

if __name__ == '__main__':
    # Define task count for comparison
    target_tasks = 2000
    
    print("Benchmarking Standard Config (cpn_train.yaml) on different topologies...")
    
    t1_time, t1_tasks = benchmark_config_modern('shieldroute/configs/cpn_train.yaml', num_updates=31, topology='Waxman_MEC_150')
    t2_time, t2_tasks = benchmark_config_modern('shieldroute/configs/cpn_train.yaml', num_updates=31, topology='Abi')
    
    rate1 = t1_time / t1_tasks
    rate2 = t2_time / t2_tasks
    
    print("\n" + "="*50)
    print(f"Topology Performance Comparison (2000 Tasks):")
    print(f"Waxman_MEC_150 (Large): Rate={rate1:.4f} s/task, Throughput={1/rate1:.2f} tasks/s")
    print(f"Abi (Small 11-nodes):  Rate={rate2:.4f} s/task, Throughput={1/rate2:.2f} tasks/s")
    print("-" * 50)
    print(f"Small Topology Speedup: {rate1/rate2:.2f}x")
    print("="*50)
