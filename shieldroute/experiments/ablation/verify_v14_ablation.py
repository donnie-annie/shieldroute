import os
import torch
import numpy as np
import yaml
import sys

# Add current directory to path
sys.path.append(os.getcwd())
sys.path.append(os.path.join(os.getcwd(), 'macro'))

from net_env.cpn_env import CPNEnv
from policy_network.macro_model import MacroPolicy

def run_eval(env, policy, num_tasks=1000):
    env.reset()
    policy.eval()
    
    count = 0
    while count < num_tasks:
        obs = env.reset_task()
        done = False
        while not done:
            with torch.no_grad():
                _, action, _ = policy.act(obs, deterministic=True)
            obs, reward, done, info = env.step(action.item())
        count += 1
    return env.get_metrics()

def setup_env(args, task_cfg, train_cfg, tp_enabled=True, dh_enabled=True):
    config = train_cfg.copy()
    config['enable_throat_protection'] = tp_enabled
    config['enable_dynamic_max_hops'] = dh_enabled
    env = CPNEnv(args, task_cfg, config)
    meta = env.setup('DialtelecomCz')
    return env, meta

def main():
    print("🌍 v18.0 Global Load-Aware Reward Shaping (GLARS) Audit")
    print("Comparison: Vanilla vs Local-Resilience vs Global-Resilience")
    print("-" * 115)
    
    scenarios = [
        {"name": "Standard Load", "config": "shieldroute/configs/cpn_task_standard.yaml", "tasks": 800},
        {"name": "Stress Load (5x BW)", "config": "shieldroute/configs/cpn_task_stress.yaml", "tasks": 800}
    ]
    
    exp_groups = [
        {
            "name": "A: Vanilla (50k)",
            "model": "shieldroute/model/ablation_v14/base/macro_policy.pth",
            "train_cfg": "shieldroute/configs/cpn_train_ablation_base.yaml",
            "tp": False, "dh": False
        },
        {
            "name": "B: Local (200k, W1.2)",
            "model": "shieldroute/model/ablation_v14/full/macro_policy.pth",
            "train_cfg": "shieldroute/configs/cpn_train_ablation_full.yaml",
            "tp": True, "dh": True
        },
        {
            "name": "D: Global (200k, W1.5)",
            "model": "shieldroute/model/ablation_v14/global_load/macro_policy.pth",
            "train_cfg": "shieldroute/configs/cpn_train_ablation_full.yaml",
            "tp": True, "dh": True
        }
    ]

    def get_args_obj(task_path):
        class Args:
            def __init__(self):
                self.env_name = 'DialtelecomCz'
                self.task_seed = 42
                self.benchmark_seed = 1000003
                self.cuda = False
                self.task_config = task_path
                self.train_config = 'shieldroute/configs/cpn_train_ablation_full.yaml'
                self.compute_config = None
                self.reward_mode = 'global_local'
                self.reward_local_weight = 1.0
                self.reward_global_weight = 3.0
                self.backend = 'analytic'
        return Args()

    final_table = []

    for scenario in scenarios:
        print(f"\n🚀 Running Scenario: {scenario['name']}")
        with open(scenario['config'], 'r') as f:
            task_cfg = yaml.safe_load(f)
            
        for g in exp_groups:
            print(f"Evaluating {g['name']}...")
            with open(g['train_cfg'], 'r') as f:
                train_cfg = yaml.safe_load(f)
            
            args = get_args_obj(scenario['config'])
            env, meta = setup_env(args, task_cfg, train_cfg, tp_enabled=g['tp'], dh_enabled=g['dh'])
            policy = MacroPolicy(meta)
            policy.load_state_dict(torch.load(g['model'], map_location='cpu'))
            
            metrics = run_eval(env, policy, scenario['tasks'])
            final_table.append({
                "scenario": scenario['name'],
                "group": g['name'],
                "sr": metrics['scheduling_success_rate'],
                "mlu": metrics['max_link_util'],
                "imbalance": metrics.get('load_imbalance', 0),
                "comp": metrics['completion_time']
            })

    print("\n" + "="*125)
    print(f"{'Scenario':<20} | {'Group':<22} | {'SR':<10} | {'MLU (Min!)':<12} | {'Imbalance':<12} | {'Comp'}")
    print("-" * 125)
    
    for row in final_table:
        print(f"{row['scenario']:<20} | {row['group']:<22} | {row['sr']*100:>7.2f}% | {row['mlu']:>11.4f} | {row['imbalance']:>11.4f} | {row['comp']:>7.4f}s")
    
    # Calculate MLU compression for Standard Load
    # Vanilla (row 0) vs Global (row 2)
    mlu_reduction = (final_table[0]['mlu'] - final_table[2]['mlu']) / final_table[0]['mlu'] * 100
    print("-" * 125)
    print(f"✨ Standard Load MLU Compression (Global vs Vanilla): {mlu_reduction:+.2f}%")
    print("="*125)

if __name__ == "__main__":
    main()
