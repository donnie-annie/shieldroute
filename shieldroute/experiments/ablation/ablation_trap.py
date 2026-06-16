import os
import torch
import numpy as np
import yaml
import json
from macro.net_env.cpn_env import CPNEnv
from macro.policy_network.macro_model import MacroPolicy

def run_evaluation(env, model, num_tasks=1000):
    total_metrics = {
        'num_tasks': 0,
        'num_success': 0,
        'imbalance': []
    }
    
    # We always start from node 0 (which is index 0). Let's set task source manually.
    for _ in range(num_tasks):
        obs = env.reset_task()
        if obs is None: continue
        
        # Override source to always be Node 0
        env.current_task.src = 0
        env.current_node = 0
        env.current_task.path = [0]
        env.current_task.visited_mask = [0.0] * env.node_num
        env.current_task.visited_mask[0] = 1.0
        # Re-build initial obs for node 0
        obs = env._build_obs(env.current_task, 0)
        
        done = False
        while not done:
            with torch.no_grad():
                _, action, _ = model.act(obs, deterministic=True)
            obs, reward, done, info = env.step(action.item())
            
        total_metrics['num_tasks'] += 1
        if info.get('success', False):
            total_metrics['num_success'] += 1
        else:
            if total_metrics['num_tasks'] <= 5:
                # Print why it failed
                pass
        total_metrics['imbalance'].append(info.get('load_imbalance', 0))
        
        if total_metrics['num_tasks'] == 1:
            print(f"      First Task Path: {env.current_task.path}, Success: {info.get('success')}, Fail Reason: {info.get('fail_reason')}")
        
    return {
        'sr': total_metrics['num_success'] / total_metrics['num_tasks'] if total_metrics['num_tasks'] > 0 else 0,
        'avg_imbalance': float(np.mean(total_metrics['imbalance']))
    }

def main():
    with open('shieldroute/configs/cpn_train_fast.yaml', 'r') as f:
        train_cfg = yaml.safe_load(f)
    with open('shieldroute/configs/cpn_task.yaml', 'r') as f:
        task_cfg = yaml.safe_load(f)

    # Increase load pressure reasonably
    train_cfg['task_duration_scale'] = 10.0 

    class DummyArgs:
        def __init__(self):
            self.task_seed = 42
            self.task_duration_scale = 10.0
            self.benchmark_mode = 'none'
            self.auto_generate_compute = True

    args = DummyArgs()

    # Get env_meta from Waxman 150 because models were trained with that input config format
    train_cfg['topology'] = 'Waxman_MEC_150'
    env_init = CPNEnv(args, task_cfg, train_cfg)
    env_meta = env_init.setup('Waxman_MEC_150')
    env_meta['task_feat_dim'] = 7 # Force dimension
    
    # Load GAT-2 1M
    model_gat = MacroPolicy(env_meta)
    os.environ['ABLATION_NO_GAT'] = '0'
    model_gat.load_state_dict(torch.load('shieldroute/model/marathon_1m/gat2/macro_policy.pth', map_location='cpu'))
    model_gat.eval()

    # Load MLP 1M
    os.environ['ABLATION_NO_GAT'] = '1'
    model_mlp = MacroPolicy(env_meta)
    model_mlp.load_state_dict(torch.load('shieldroute/model/marathon_1m/mlp/macro_policy.pth', map_location='cpu'))
    model_mlp.eval()

    results = {}

    train_cfg['topology'] = 'Bottleneck_Trap_20'
    env = CPNEnv(args, task_cfg, train_cfg)
    env.setup('Bottleneck_Trap_20')
        
    results['Bottleneck_Trap_20'] = {}
    
    print("\n--- Running Bottleneck Trap Audit ---")
    
    for arch_name, model in [('GAT-2', model_gat), ('MLP', model_mlp)]:
        print(f"  Architecture: {arch_name}")
        res = run_evaluation(env, model, num_tasks=1000)
        print(f"    SR={res['sr']:.4f}, Imbal={res['avg_imbalance']:.4f}")
        results['Bottleneck_Trap_20'][arch_name] = res

    with open('shieldroute/analysis/trap_audit.json', 'w') as f:
        json.dump(results, f, indent=4)
        
    print("\nResults saved to shieldroute/analysis/trap_audit.json")

if __name__ == '__main__':
    main()
