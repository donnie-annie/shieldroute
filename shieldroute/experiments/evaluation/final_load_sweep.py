import os
import torch
import yaml
import json
import copy
from types import SimpleNamespace
from net_env.cpn_env import CPNEnv
from policy_network.macro_model import MacroPolicy

def run_evaluation(env, actor_critic, num_tasks=1500, method='rl'):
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
            else:
                action_idx = None # benchmark_mode handles it
            
            obs, reward, done, info = env.step(action_idx)
            
    return env.get_metrics()

def main():
    base_dir = "/Users/bin/shieldroute/macro-v0.1/macro"
    
    # Models (1M marathon winners)
    model_mlp_path = os.path.join(base_dir, "model/marathon_1m/mlp/macro_policy.pth")
    model_gat_path = os.path.join(base_dir, "model/marathon_1m/gat2/macro_policy.pth")
    
    task_cfg_path = os.path.join(base_dir, "configs/cpn_task.yaml")
    train_cfg_path = os.path.join(base_dir, "configs/cpn_train_marathon.yaml")
    compute_cfg_path = "/Users/bin/shieldroute/macro-v0.1/topology/Waxman_MEC_150/Compute.txt"
    
    with open(task_cfg_path, 'r') as f:
        task_cfg = yaml.safe_load(f)
    with open(train_cfg_path, 'r') as f:
        train_cfg = yaml.safe_load(f)

    device = torch.device('cpu')
    args_base = SimpleNamespace(
        task_seed=888, # Fresh seed for stress test
        benchmark_seed=888, 
        benchmark_mode='none',
        env_name='Waxman_MEC_150',
        max_hops=16,
        cuda=False
    )
    
    # Define Load Steps
    load_scales = [4.0, 4.5, 5.0, 5.5, 6.0]
    methods = ['gat2_1m', 'mlp_1m', 'sp_baseline']
    
    results = {m: [] for m in methods}
    
    for scale in load_scales:
        print(f"\n>>> SCANNING LOAD LEVEL: {scale}x")
        
        # Adjust task scale
        current_train_cfg = copy.deepcopy(train_cfg)
        current_train_cfg['task_duration_scale'] = float(scale)
        
        for method in methods:
            print(f"  Evaluating {method}...")
            
            # Setup env
            curr_args = copy.deepcopy(args_base)
            if method == 'sp_baseline':
                curr_args.benchmark_mode = 'sp_node'
            
            # Set architecture flag via env var
            if 'mlp' in method:
                os.environ['ABLATION_NO_GAT'] = '1'
            else:
                os.environ['ABLATION_NO_GAT'] = '0'
                os.environ['ABLATION_GAT_LAYERS'] = '2'

            env = CPNEnv(curr_args, task_cfg, current_train_cfg, compute_cfg_path)
            env.setup(curr_args.env_name)
            
            actor_critic = None
            if '1m' in method:
                model_path = model_gat_path if 'gat' in method else model_mlp_path
                env_meta = env.get_env_meta()
                actor_critic = MacroPolicy(env_meta).to(device)
                actor_critic.load_state_dict(torch.load(model_path, map_location=device))
            
            metrics = run_evaluation(env, actor_critic, num_tasks=1500, method='rl' if '1m' in method else 'benchmark')
            
            results[method].append({
                'scale': scale,
                'success_rate': metrics['scheduling_success_rate'],
                'max_node_util': metrics['max_node_util'],
                'load_imbalance': metrics['load_imbalance'],
                'fail_reasons': metrics['fail_reasons']
            })
            print(f"    Sacc: {metrics['scheduling_success_rate']*100:.2f}% | Node: {metrics['max_node_util']*100:.1f}%")

    output_path = os.path.join(base_dir, "analysis/final_load_sweep_results.json")
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nLoad Sweep Audit saved to {output_path}")

if __name__ == "__main__":
    main()
