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

def setup_env(args, task_cfg, train_cfg, squeeze=1.0, tp_enabled=True):
    config = train_cfg.copy()
    config['enable_throat_protection'] = tp_enabled
    env = CPNEnv(args, task_cfg, config)
    meta = env.setup('DialtelecomCz')
    if squeeze < 1.0:
        env.link_capacity *= squeeze
        env.link_avail_bw *= squeeze
        env.node_total_compute *= squeeze
        env.node_avail_compute *= squeeze
    return env, meta

def load_policy_with_mapping(path, env_meta):
    policy = MacroPolicy(env_meta)
    sd = torch.load(path, map_location='cpu')
    new_sd = {}
    for k, v in sd.items():
        if 'encoder.layer1.' in k:
            new_sd[k.replace('encoder.layer1.', 'encoder.layers.0.')] = v
        elif 'encoder.layer2.' in k:
            new_sd[k.replace('encoder.layer2.', 'encoder.layers.1.')] = v
        else:
            new_sd[k] = v
    policy.load_state_dict(new_sd)
    return policy

def main():
    print("💎 v13.1 Soft Throat Protection Ablation Study")
    print("Topology: DialtelecomCz | Resource Squeeze: 0.5x in Stress Mode")
    print("-" * 75)
    
    task_config_path = 'shieldroute/configs/cpn_task_standard.yaml'
    task_stress_path = 'shieldroute/configs/cpn_task_stress.yaml'
    train_config_path = 'shieldroute/configs/cpn_train_fast.yaml'
    model_path = 'shieldroute/model/gat2_v71_timeaware/macro_policy.pth'
    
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

    scenarios = [
        {"name": "Standard-ON",  "stress": False, "tp": True},
        {"name": "Standard-OFF", "stress": False, "tp": False},
        {"name": "Stress-ON",    "stress": True,  "tp": True},
        {"name": "Stress-OFF",   "stress": True,  "tp": False},
    ]

    results = []
    for sc in scenarios:
        print(f"Running scenario: {sc['name']}...")
        current_task_path = task_stress_path if sc['stress'] else task_config_path
        with open(current_task_path, 'r') as f:
            task_cfg = yaml.safe_load(f)
        
        args.task_config = current_task_path
        squeeze = 0.5 if sc['stress'] else 1.0
        
        env, meta = setup_env(args, task_cfg, train_cfg, squeeze=squeeze, tp_enabled=sc['tp'])
        policy = load_policy_with_mapping(model_path, meta)
        
        metrics = run_eval(env, policy, num_tasks=1000)
        sc['metrics'] = metrics
        results.append(sc)
        print(f"  Success Rate: {metrics['scheduling_success_rate']*100:.2f}%")

    print("\n" + "="*85)
    print(f"{'Scenario':<15} | {'Load':<10} | {'TP':<5} | {'SR':<8} | {'HT SR':<8} | {'Fail: Reserve'}")
    print("-" * 85)
    for r in results:
        m = r['metrics']
        sr = m['scheduling_success_rate'] * 100
        ht_metrics = m.get('by_type', {}).get('HT', {})
        ht_sr = (ht_metrics.get('success', 0) / max(1, ht_metrics.get('count', 1))) * 100
        res_fail = m.get('fail_reasons', {}).get('reserve_failed', 0)
        load_str = "Stress" if r['stress'] else "Std"
        tp_str = "ON" if r['tp'] else "OFF"
        print(f"{r['name']:<15} | {load_str:<10} | {tp_str:<5} | {sr:>7.2f}% | {ht_sr:>7.2f}% | {res_fail:>10}")
    print("="*85)

if __name__ == "__main__":
    main()
