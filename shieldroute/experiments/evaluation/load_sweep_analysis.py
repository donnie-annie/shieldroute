import json
import os
import re

# IMPORTANT: Must set ABLATION_NO_GAT=1 to use MLP architecture used in training
os.environ['ABLATION_NO_GAT'] = '1'

import time
import numpy as np
import torch
import yaml
import copy
from types import SimpleNamespace

# Import core modules from project
from net_env.cpn_env import CPNEnv
from policy_network.macro_model import MacroPolicy

def run_evaluation(env, actor_critic, num_tasks=2000, method='rl'):
    obs = env.reset_task()
    success_count = 0
    
    for _ in range(num_tasks):
        done = False
        obs = env.reset_task()
        while not done:
            if method == 'rl':
                with torch.no_grad():
                    _, action, _ = actor_critic.act(obs, deterministic=True)
                action_idx = int(action.item())
            else:
                # Benchmark methods are handled internally by CPNEnv when benchmark_mode is set
                action_idx = -1 # ignored in benchmark mode
            
            next_obs, reward, done, info = env.step(action_idx)
            if not done:
                obs = next_obs
        
        if info.get('success', False):
            success_count += 1
            
    metrics = env.get_metrics()
    return metrics

def main():
    base_dir = "/Users/bin/shieldroute/macro-v0.1/macro"
    model_path = os.path.join(base_dir, "model/aligned_high_load_model/macro_policy.pth")
    task_cfg_path = os.path.join(base_dir, "configs/cpn_task.yaml")
    train_cfg_path = os.path.join(base_dir, "configs/cpn_train_fast.yaml")
    compute_cfg_path = "/Users/bin/shieldroute/macro-v0.1/topology/Waxman_MEC_150/Compute.txt"
    
    with open(task_cfg_path, 'r') as f:
        task_cfg = yaml.safe_load(f)
    with open(train_cfg_path, 'r') as f:
        train_cfg = yaml.safe_load(f)

    device = torch.device('cpu')
    
    # 1. Load RL Model
    args = SimpleNamespace(
        task_seed=42, 
        benchmark_seed=42, 
        benchmark_mode='none',
        env_name='Waxman_MEC_150',
        max_hops=16,
        cuda=False
    )
    
    # Define Load Steps (represented by task_duration_scale)
    load_scales = [1, 2, 4, 8, 12, 16, 20] 
    methods = ['rl', 'sp_node', 'random_node']
    
    results = {m: [] for m in methods}
    
    for scale in load_scales:
        print(f"\n>>> Stress Testing at Load Scale: {scale}x")
        
        for method in methods:
            # Re-init env for each run to clear metrics and heap
            current_train_cfg = copy.deepcopy(train_cfg)
            current_train_cfg['task_duration_scale'] = float(scale)
            
            # For benchmark methods, set environment mode
            current_args = copy.deepcopy(args)
            if method != 'rl':
                current_args.benchmark_mode = method
            
            env = CPNEnv(current_args, task_cfg, current_train_cfg, compute_cfg_path)
            env.setup(current_args.env_name)
            
            # Load policy if rl
            actor_critic = None
            if method == 'rl':
                env_meta = env.get_env_meta()
                actor_critic = MacroPolicy(env_meta).to(device)
                if os.path.exists(model_path):
                    actor_critic.load_state_dict(torch.load(model_path, map_location=device))
            
            print(f"  Evaluating {method}...")
            metrics = run_evaluation(env, actor_critic, num_tasks=1500, method=method)
            
            res = {
                'scale': scale,
                'success_rate': metrics['scheduling_success_rate'],
                'avg_delay': metrics['completion_time'],
                'max_node_util': metrics['max_node_util'],
                'max_link_util': metrics.get('max_link_util', 0.0)
            }
            results[method].append(res)
            print(f"    Success: {res['success_rate']*100:.2f}% | Node: {res['max_node_util']*100:.1f}% | Link: {res['max_link_util']*100:.1f}%")

    # Save results
    save_path = os.path.join(base_dir, "analysis/load_sweep_results.json")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nAll tests completed. Results saved to {save_path}")

if __name__ == "__main__":
    main()
