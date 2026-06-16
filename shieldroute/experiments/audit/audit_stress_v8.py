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

def run_eval(env, policy, num_tasks=500):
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
    print("🚀 Starting GAT-2 v8.0 Strategy B Physical Stress Test")
    
    # Setup
    task_config_path = 'shieldroute/configs/cpn_task_standard.yaml'
    train_config_path = 'shieldroute/configs/cpn_train_fast.yaml'
    model_path = 'shieldroute/model/gat2_v8_backbone/macro_policy.pth'
    
    os.environ['ABLATION_NO_GAT'] = '0'
    os.environ['ABLATION_GAT_LAYERS'] = '2'
    
    with open(task_config_path, 'r') as f:
        task_cfg = yaml.safe_load(f)
    with open(train_config_path, 'r') as f:
        train_cfg = yaml.safe_load(f)

    topo = 'Waxman_MEC_300'
    
    class Args:
        def __init__(self, t):
            self.env_name = t
            self.task_seed = 42
            self.benchmark_seed = 1000003
            self.cuda = False
            self.task_config = task_config_path
            self.train_config = train_config_path
            self.compute_config = None

    modes = [1.0, 2.0]
    results = {}

    for mul in modes:
        print(f"\n--- Testing Capacity MUL: {mul}x ---")
        os.environ['STRESS_TEST_CAPACITY_MUL'] = str(mul)
        
        args = Args(topo)
        env = CPNEnv(args, task_cfg, train_cfg)
        env_meta = env.setup(topo)
        
        policy = MacroPolicy(env_meta)
        if os.path.exists(model_path):
            policy.load_state_dict(torch.load(model_path, map_location='cpu'))
        else:
            print("❌ Model NF")
            return
            
        metrics = run_eval(env, policy, num_tasks=500)
        results[mul] = metrics
        print(f"Success Rate: {metrics['scheduling_success_rate']*100:.2f}% | Fail: {metrics['fail_reasons']}")

    # Final Diagnostic Report
    rate1 = results[1.0]['scheduling_success_rate']*100
    rate2 = results[2.0]['scheduling_success_rate']*100
    delta = rate2 - rate1
    
    print("\n" + "="*40)
    print("PHYSICAL BOTTLENECK DIAGNOSIS REPORT")
    print("="*40)
    print(f"Topology: {topo}")
    print(f"Baseline (1.0x BW): {rate1:.2f}%")
    print(f"Stress (2.0x BW):   {rate2:.2f}%")
    print(f"Improvement:       {delta:+.2f}%")
    
    if delta > 10.0:
        print("\nDIAGNOSIS: [PHYSICAL BOTTLENECK]")
        print("Reason: Doubling bandwidth significantly boosted performance. The algorithm is fine, but the wire is full.")
    elif delta > 5.0:
        print("\nDIAGNOSIS: [MIXED BOTTLENECK]")
        print("Reason: Notable gain, but still some algorithmic headroom or secondary constraints (compute/latency).")
    else:
        print("\nDIAGNOSIS: [ALGORITHMIC BOTTLENECK]")
        print("Reason: Capacity didn't help. The model is likely making fundamentally wrong decisions under load.")
    print("="*40)

if __name__ == "__main__":
    main()
