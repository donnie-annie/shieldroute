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

def main():
    print("🧪 v10.0 vs v11.0 Head-to-Head Comparison")
    print("Topology: DialtelecomCz | Deadline: [12.0, 20.0] (TIGHT)")
    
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

    # --- Run A: Baseline v10.0 (AC Only) ---
    print("\n--- Running Evaluation A: v10.0 Baseline (AC Only, No Resilience) ---")
    train_cfg['enable_admission_control'] = True
    train_cfg['enable_dynamic_max_hops'] = False
    train_cfg['enable_throat_protection'] = False
    
    env_v10 = CPNEnv(args, task_cfg, train_cfg)
    meta_v10 = env_v10.setup('DialtelecomCz')
    policy_v10 = MacroPolicy(meta_v10)
    
    # Load and adapt
    state_dict = torch.load(model_path, map_location='cpu')
    new_sd = {}
    for k,v in state_dict.items():
        if 'encoder.layer1.' in k: new_sd[k.replace('encoder.layer1.', 'encoder.layers.0.')] = v
        elif 'encoder.layer2.' in k: new_sd[k.replace('encoder.layer2.', 'encoder.layers.1.')] = v
        else: new_sd[k] = v
    policy_v10.load_state_dict(new_sd)
    
    res_v10 = run_eval(env_v10, policy_v10, 1000)
    rate_v10 = res_v10['scheduling_success_rate'] * 100
    print(f"Result v10.0: {rate_v10:.2f}%")

    # --- Run B: v11.0 (AC + Resilience) ---
    print("\n--- Running Evaluation B: v11.0 Topological Resilience (AC + Dynamic Hops + Throat) ---")
    train_cfg['enable_dynamic_max_hops'] = True
    train_cfg['enable_throat_protection'] = True
    
    env_v11 = CPNEnv(args, task_cfg, train_cfg)
    meta_v11 = env_v11.setup('DialtelecomCz')
    policy_v11 = MacroPolicy(meta_v11)
    policy_v11.load_state_dict(new_sd)
    
    res_v11 = run_eval(env_v11, policy_v11, 1000)
    rate_v11 = res_v11['scheduling_success_rate'] * 100
    print(f"Result v11.0: {rate_v11:.2f}%")

    print("\n" + "="*50)
    print(f"FINAL COMPARISON (HT Deadline [12, 20])")
    print(f"v10.0 Baseline: {rate_v10:.2f}%")
    print(f"v11.0 Resilience: {rate_v11:.2f}%")
    print(f"Absolute Gain: {rate_v11 - rate_v10:+.2f}%")
    print("="*50)

if __name__ == "__main__":
    main()
