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

def run_eval(env, policy, num_tasks=500):
    env.reset()
    if policy: policy.eval()
    
    count = 0
    while count < num_tasks:
        obs = env.reset_task()
        done = False
        while not done:
            if policy is not None:
                with torch.no_grad():
                    _, action, _ = policy.act(obs, deterministic=True)
                action_item = action.item()
            else:
                # Benchmark algorithms are self-contained in env.step(None)
                action_item = None
            
            obs, reward, done, info = env.step(action_item)
        count += 1
    return env.get_metrics()

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--stress', action='store_true', help='Run in high-load stress mode')
    args_cli = parser.parse_args()

    mode_name = "STRESS (High Load)" if args_cli.stress else "STANDARD (Balanced)"
    task_config_path = 'shieldroute/configs/cpn_task_stress.yaml' if args_cli.stress else 'shieldroute/configs/cpn_task_standard.yaml'
    
    print(f"🚀 Comprehensive Multi-Algorithm Benchmark Audit [{mode_name}]")
    print(f"Topology: DialtelecomCz | Task Config: {task_config_path}")
    print("-" * 60)
    
    train_config_path = 'shieldroute/configs/cpn_train_fast.yaml'
    model_gat_path = 'shieldroute/model/gat2_v71_timeaware/macro_policy.pth'
    model_mlp_path = 'shieldroute/model/ablation_no_gat/macro_policy.pth'
    
    with open(task_config_path, 'r') as f:
        task_cfg = yaml.safe_load(f)
    with open(train_config_path, 'r') as f:
        train_cfg = yaml.safe_load(f)

    # Force AC and Resilience on for all
    train_cfg['enable_admission_control'] = True
    train_cfg['enable_dynamic_max_hops'] = True
    train_cfg['enable_throat_protection'] = True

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

    results = {}

    def setup_squeezed_env(args, task_cfg, train_cfg, squeeze=1.0):
        env = CPNEnv(args, task_cfg, train_cfg)
        meta = env.setup('DialtelecomCz')
        if squeeze < 1.0:
            print(f"   [!] Squeezing resources to {squeeze*100}% of baseline...")
            env.link_capacity *= squeeze
            env.link_avail_bw *= squeeze
            env.node_total_compute *= squeeze
            env.node_avail_compute *= squeeze
        return env, meta

    def load_policy(path, use_gat=True, env_meta=None):
        meta = env_meta.copy()
        meta['use_gat'] = use_gat
        p = MacroPolicy(meta)
        sd = torch.load(path, map_location='cpu')
        # Compatibility check for keys
        new_sd = {}
        for k, v in sd.items():
            if 'encoder.layer' in k: # Handle old naming
                if 'layer1.' in k: new_sd[k.replace('encoder.layer1.', 'encoder.layers.0.')] = v
                elif 'layer2.' in k: new_sd[k.replace('encoder.layer2.', 'encoder.layers.1.')] = v
            else:
                new_sd[k] = v
        
        # Filter keys that are missing in new model (e.g. if switching from GAT to MLP)
        final_sd = p.state_dict()
        for k, v in new_sd.items():
            if k in final_sd and final_sd[k].shape == v.shape:
                final_sd[k] = v
        p.load_state_dict(final_sd)
        return p

    squeeze_factor = 0.5 if args_cli.stress else 1.0

    # 1. GAT-2 (v11.0)
    print("Evaluating GAT-2 v11.0...")
    env, meta = setup_squeezed_env(args, task_cfg, train_cfg, squeeze=squeeze_factor)
    policy = load_policy(model_gat_path, use_gat=True, env_meta=meta)
    results['GAT-2 (Ours)'] = run_eval(env, policy)

    # 2. Conventional MADRL (MLP)
    print("Evaluating Conv-MADRL (MLP)...")
    env, meta = setup_squeezed_env(args, task_cfg, train_cfg, squeeze=squeeze_factor)
    policy = load_policy(model_mlp_path, use_gat=False, env_meta=meta)
    results['MADRL (MLP)'] = run_eval(env, policy)

    # 3. Greedy-SP
    print("Evaluating Greedy-SP...")
    train_cfg_greedy = train_cfg.copy()
    train_cfg_greedy['benchmark_mode'] = 'greedy_sp'
    env, _ = setup_squeezed_env(args, task_cfg, train_cfg_greedy, squeeze=squeeze_factor)
    results['Greedy-SP'] = run_eval(env, None)

    # 4. Greedy-WP
    print("Evaluating Greedy-WP...")
    train_cfg_greedy_wp = train_cfg.copy()
    train_cfg_greedy_wp['benchmark_mode'] = 'greedy_wp'
    env, _ = setup_squeezed_env(args, task_cfg, train_cfg_greedy_wp, squeeze=squeeze_factor)
    results['Greedy-WP (Widest)'] = run_eval(env, None)

    print("\n" + "="*95)
    print(f"{'Algorithm':<20} | {'SR':<8} | {'Avg Comp':<12} | {'Imbalance':<10} | {'Fail Reasons'}")
    print("-" * 95)
    for name, m in results.items():
        sr = m['scheduling_success_rate'] * 100
        ct = m['completion_time']
        lb = m['load_imbalance']
        fr = ", ".join([f"{k}:{v}" for k,v in m['fail_reasons'].items()])
        print(f"{name:<20} | {sr:>7.2f}% | {ct:>11.4f}s | {lb:>10.4f} | {fr}")
    print("="*95)

if __name__ == "__main__":
    main()
