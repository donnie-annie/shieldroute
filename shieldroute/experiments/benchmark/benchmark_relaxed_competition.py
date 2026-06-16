import os
import torch
import yaml
import json
import copy
from types import SimpleNamespace
from net_env.cpn_env import CPNEnv
from policy_network.macro_model import MacroPolicy

def run_evaluation(env, actor_critic, num_tasks=2000, method='rl'):
    obs = env.reset_task()
    done = False
    
    for _ in range(num_tasks):
        done = False
        obs = env.reset_task()
        while not done:
            if method == 'rl':
                with torch.no_grad():
                    _, action, _ = actor_critic.act(obs, deterministic=True)
                action_idx = int(action.item())
            elif method == 'sp_node':
                action_idx = None # Controlled by env benchmark_mode
            
            obs, reward, done, info = env.step(action_idx)
            
    return env.get_metrics()

def main():
    os.environ['ABLATION_NO_GAT'] = '1'
    base_dir = "/Users/bin/shieldroute/macro-v0.1/macro"
    
    # Models from the competition
    model_mlp = os.path.join(base_dir, "model/relaxed_ht/mlp/macro_policy.pth")
    model_gat = os.path.join(base_dir, "model/relaxed_ht/gat2/macro_policy.pth")
    
    task_cfg_path = os.path.join(base_dir, "configs/cpn_task.yaml")
    train_cfg_path = os.path.join(base_dir, "configs/cpn_train_fast.yaml")
    compute_cfg_path = "/Users/bin/shieldroute/macro-v0.1/topology/Waxman_MEC_150/Compute.txt"
    
    with open(task_cfg_path, 'r') as f:
        task_cfg = yaml.safe_load(f)
    with open(train_cfg_path, 'r') as f:
        train_cfg = yaml.safe_load(f)

    device = torch.device('cpu')
    args_base = SimpleNamespace(
        task_seed=123, # Use a different seed for evaluation
        benchmark_seed=123, 
        benchmark_mode='none',
        env_name='Waxman_MEC_150',
        max_hops=16,
        cuda=False
    )
    
    results = {}
    
    # 1. Evaluate MLP (Relaxed)
    print("Evaluating MLP (Relaxed HT)...")
    os.environ['ABLATION_NO_GAT'] = '1'
    env = CPNEnv(args_base, task_cfg, train_cfg, compute_cfg_path)
    env.setup(args_base.env_name)
    model = MacroPolicy(env.get_env_meta()).to(device)
    model.load_state_dict(torch.load(model_mlp, map_location=device))
    results['mlp_relaxed'] = run_evaluation(env, model, method='rl')
    
    # 2. Evaluate GAT-2 (Relaxed)
    print("Evaluating GAT-2 (Relaxed HT)...")
    os.environ['ABLATION_NO_GAT'] = '0'
    os.environ['ABLATION_GAT_LAYERS'] = '2'
    env = CPNEnv(args_base, task_cfg, train_cfg, compute_cfg_path)
    env.setup(args_base.env_name)
    model = MacroPolicy(env.get_env_meta()).to(device)
    model.load_state_dict(torch.load(model_gat, map_location=device))
    results['gat2_relaxed'] = run_evaluation(env, model, method='rl')
    
    # 3. Evaluate SP (Baseline for comparison)
    print("Evaluating SP (Baseline)...")
    args_sp = copy.deepcopy(args_base)
    args_sp.benchmark_mode = 'sp_node'
    env = CPNEnv(args_sp, task_cfg, train_cfg, compute_cfg_path)
    env.setup(args_sp.env_name)
    results['sp_baseline'] = run_evaluation(env, None, method='sp_node')
    
    output_path = os.path.join(base_dir, "analysis/relaxed_competition_results.json")
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {output_path}")

if __name__ == "__main__":
    main()
