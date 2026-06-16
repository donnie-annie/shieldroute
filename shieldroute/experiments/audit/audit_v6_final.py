import os
import torch
import numpy as np
import json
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
    print("🚀 Starting GAT-2 v6.0 Final Audit (Depth-4 GAT + Initial Residual)")
    
    # 1. Setup
    task_config_path = 'shieldroute/configs/cpn_task_standard.yaml'
    train_config_path = 'shieldroute/configs/cpn_train_fast.yaml'
    model_path = 'shieldroute/model/gat2_balanced_v6_depth4/macro_policy.pth'
    
    # Ensure layers are set for policy initialization
    os.environ['ABLATION_NO_GAT'] = '0'
    os.environ['ABLATION_GAT_LAYERS'] = '4'
    
    with open(task_config_path, 'r') as f:
        task_cfg = yaml.safe_load(f)
    with open(train_config_path, 'r') as f:
        train_cfg = yaml.safe_load(f)

    # All standard audit topologies
    topos = ['Abi', 'GEA', 'DialtelecomCz', 'Waxman_MEC_150', 'Labyrinth_MEC_200', 'Waxman_MEC_300']
    
    class Args:
        def __init__(self, topo):
            self.env_name = topo
            self.task_seed = 42
            self.benchmark_seed = 1000003
            self.cuda = False
            self.task_config = task_config_path
            self.train_config = train_config_path
            self.compute_config = None

    results = []

    # 2. Iterative Audit
    for topo in topos:
        print(f"\n--- Auditing (Depth-4): {topo} ---")
        args = Args(topo)
        env = CPNEnv(args, task_cfg, train_cfg)
        env_meta = env.setup(topo)
        
        policy = MacroPolicy(env_meta)
        if os.path.exists(model_path):
            policy.load_state_dict(torch.load(model_path, map_location='cpu'))
            print(f"✅ Loaded v6.0 model from {model_path}")
        else:
            print(f"❌ Model NOT FOUND at {model_path}!")
            return
        
        metrics = run_eval(env, policy, num_tasks=500)
        results.append((topo, metrics))
        print(f"Success Rate: {metrics['scheduling_success_rate']*100:.2f}% | Avg Completion: {metrics['completion_time']:.2f}s")

    # 3. Generate Final Markdown Report
    report = "# GAT-2 v6.0 Final Audit Report (Depth-4 Upgrade)\n"
    report += "**Model**: `v6.0 4-Layer GAT + Initial Residual + Multi-Head`\n"
    report += "**Baseline Comparison**: v5.1 Balanced Audit (69.5% for Large Net)\n\n"
    
    report += "## Performance Overview\n"
    report += "| Topology | Success Rate | Gain vs v5.1 | Avg Latency | Fail: Deadline | Fail: Max Hops |\n"
    report += "| :--- | :--- | :--- | :--- | :--- | :--- |\n"
    
    v51_success = {
        'Abi': 31.8, 'GEA': 43.0, 'DialtelecomCz': 66.6, 
        'Waxman_MEC_150': 69.8, 'Labyrinth_MEC_200': 70.8, 'Waxman_MEC_300': 70.6
    }
    
    success_sum_large = 0
    count_large = 0
    
    for topo, m in results:
        rate = m['scheduling_success_rate']*100
        gain = rate - v51_success.get(topo, 0)
        report += f"| {topo} | {rate:.1f}% | {gain:+.1f}% | {m['completion_time']:.2f}s | {m['fail_reasons'].get('deadline_violation',0)} | {m['fail_reasons'].get('max_hops_exceeded',0)} |\n"
        
        if any(x in topo for x in ['Cz', '150', '200', '300']):
            success_sum_large += m['scheduling_success_rate']
            count_large += 1
            
    avg_success_large = (success_sum_large / count_large * 100) if count_large > 0 else 0
    report += f"\n**Average Success Rate (Large Network): {avg_success_large:.1f}%**\n"
    report += f"**Relative Gain vs v5.1: {avg_success_large - 69.5:+.1f}%**\n"

    report += "\n## Task-Type Breakdown\n"
    report += "| Topology | CMT Success | CIT Success | HT Success |\n"
    report += "| :--- | :--- | :--- | :--- |\n"
    for topo, m in results:
        def get_rate(m, t):
            data = m['by_type'].get(t, {})
            count = data.get('count', 0)
            if count == 0: return 0.0
            return data.get('success', 0) / count * 100
            
        report += f"| {topo} | {get_rate(m, 'CMT'):.1f}% | {get_rate(m, 'CIT'):.1f}% | {get_rate(m, 'HT'):.1f}% |\n"

    with open('FINAL_V6_AUDIT_REPORT.md', 'w') as f:
        f.write(report)
    print(f"\n✅ Audit Complete. Report: FINAL_V6_AUDIT_REPORT.md")

if __name__ == "__main__":
    main()
