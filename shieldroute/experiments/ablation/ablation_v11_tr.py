import os
import torch
import numpy as np
import yaml
import sys
from collections import deque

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

def main():
    print("💎 v11.1 Topological Resilience Ablation Study")
    print("Target Topology: DialtelecomCz (Sparse Real-world Network)")
    print("-" * 65)
    
    task_config_path = 'shieldroute/configs/cpn_task_standard.yaml'
    train_config_path = 'shieldroute/configs/cpn_train_fast.yaml'
    model_path = 'shieldroute/model/gat2_v71_timeaware/macro_policy.pth'
    
    with open(task_config_path, 'r') as f:
        task_cfg = yaml.safe_load(f)
    with open(train_config_path, 'r') as f:
        train_cfg = yaml.safe_load(f)

    class Args:
        def __init__(self):
            self.env_name = 'DialtelecomCz'
            self.task_seed = 42
            self.benchmark_seed = 1000003
            self.cuda = False
            self.task_config = task_config_path
            self.train_config = train_config_path
            self.compute_config = None
    args = Args()

    modes = [
        {"name": "G1 (Base-AC)", "dh": False, "tp": False},
        {"name": "G2 (DH Only)", "dh": True,  "tp": False},
        {"name": "G3 (TP Only)", "dh": False, "tp": True},
        {"name": "G4 (Full-v11)", "dh": True,  "tp": True},
    ]

    results = []

    for mode in modes:
        print(f"Running {mode['name']}...")
        config = train_cfg.copy()
        config['enable_admission_control'] = True
        config['enable_dynamic_max_hops'] = mode['dh']
        config['enable_throat_protection'] = mode['tp']
        
        env = CPNEnv(args, task_cfg, config)
        env_meta = env.setup('DialtelecomCz')
        
        policy = MacroPolicy(env_meta)
        sd = torch.load(model_path, map_location='cpu')
        new_sd = {}
        for k, v in sd.items():
            if 'encoder.layer1.' in k:
                new_sd[k.replace('encoder.layer1.', 'encoder.layers.0.')] = v
            elif 'encoder.layer2.' in k:
                new_sd[k.replace('encoder.layer2.', 'encoder.layers.1.')] = v
            else:
                new_sd[k] = v
        policy.load_state_dict(new_sd)
        
        metrics = run_eval(env, policy, num_tasks=1000)
        mode['metrics'] = metrics
        results.append(mode)
        
        sr = metrics['scheduling_success_rate'] * 100
        print(f"  Result: {sr:.2f}%")

    print("\n" + "="*80)
    print(f"{'Group':<15} | {'DH':<5} | {'TP':<5} | {'Success Rate':<15} | {'Avg Delay':<10}")
    print("-" * 80)
    for r in results:
        m = r['metrics']
        sr = m['scheduling_success_rate'] * 100
        ad = m['completion_time']
        dh_str = "ON" if r['dh'] else "OFF"
        tp_str = "ON" if r['tp'] else "OFF"
        print(f"{r['name']:<15} | {dh_str:<5} | {tp_str:<5} | {sr:>13.2f}% | {ad:>9.4f}s")
    print("="*80)

if __name__ == "__main__":
    main()
