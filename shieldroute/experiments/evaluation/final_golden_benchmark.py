import json
import os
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
                action_idx = -1 
            
            next_obs, reward, done, info = env.step(action_idx)
            if not done:
                obs = next_obs
        
        if info.get('success', False):
            success_count += 1
            
    metrics = env.get_metrics()
    return metrics

def main():
    # Set Architecture
    os.environ['ABLATION_NO_GAT'] = '1'
    
    base_dir = "/Users/bin/shieldroute/macro-v0.1/macro"
    model_200k_path = os.path.join(base_dir, "model/golden_200k_model/macro_policy.pth")
    model_50k_path = os.path.join(base_dir, "model/aligned_high_load_model/macro_policy.pth")
    
    task_cfg_path = os.path.join(base_dir, "configs/cpn_task.yaml")
    train_cfg_path = os.path.join(base_dir, "configs/cpn_train_fast.yaml")
    compute_cfg_path = "/Users/bin/shieldroute/macro-v0.1/topology/Waxman_MEC_150/Compute.txt"
    
    with open(task_cfg_path, 'r') as f:
        task_cfg = yaml.safe_load(f)
    with open(train_cfg_path, 'r') as f:
        train_cfg = yaml.safe_load(f)

    device = torch.device('cpu')
    args = SimpleNamespace(
        task_seed=42, 
        benchmark_seed=42, 
        benchmark_mode='none',
        env_name='Waxman_MEC_150',
        max_hops=16,
        cuda=False
    )
    
    methods = ['rl_200k', 'rl_50k', 'sp_node', 'random_node']
    final_report = {}

    print(f"=== Comparative Benchmark (200k vs 50k vs Baselines) ===")
    print(f"Environment: Waxman 150 | Edge: 50U | Link: 128M | Load: 4x")
    
    for method in methods:
        current_args = copy.deepcopy(args)
        current_model_path = None
        
        if method.startswith('rl'):
            eval_method = 'rl'
            current_model_path = model_200k_path if '200k' in method else model_50k_path
        else:
            eval_method = method
            current_args.benchmark_mode = method
        
        env = CPNEnv(current_args, task_cfg, train_cfg, compute_cfg_path)
        env.setup(current_args.env_name)
        
        actor_critic = None
        if eval_method == 'rl':
            env_meta = env.get_env_meta()
            actor_critic = MacroPolicy(env_meta).to(device)
            if current_model_path and os.path.exists(current_model_path):
                actor_critic.load_state_dict(torch.load(current_model_path, map_location=device))
            else:
                print(f"Warning: Model not found at {current_model_path}")
        
        print(f"Evaluating {method}...")
        metrics = run_evaluation(env, actor_critic, num_tasks=2000, method=eval_method)
        final_report[method] = metrics
        print(f"  Success: {metrics['scheduling_success_rate']*100:.2f}% | Node: {metrics['max_node_util']*100:.1f}% | Link: {metrics['max_link_util']*100:.1f}%")

    with open(os.path.join(base_dir, "analysis/final_comparative_report.json"), 'w') as f:
        json.dump(final_report, f, indent=2)
    print("\nComprehensive Benchmark Finished. Results saved to analysis/final_comparative_report.json")

if __name__ == "__main__":
    main()
