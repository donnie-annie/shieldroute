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
    print("🚀 Starting GAT-2 v5.1 Final Audit (Multi-Head + LayerNorm + Path-Reward)")
    
    # 1. Setup
    task_config_path = 'shieldroute/configs/cpn_task_standard.yaml'
    train_config_path = 'shieldroute/configs/cpn_train_fast.yaml'
    model_path = 'shieldroute/model/gat2_balanced_v5_fine/macro_policy.pth'
    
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
        print(f"\n--- Auditing: {topo} ---")
        args = Args(topo)
        env = CPNEnv(args, task_cfg, train_cfg)
        env_meta = env.setup(topo)
        
        # Load GAT-2 v5.1 Model
        os.environ['ABLATION_NO_GAT'] = '0'
        os.environ['ABLATION_GAT_LAYERS'] = '2'
        
        policy = MacroPolicy(env_meta)
        if os.path.exists(model_path):
            policy.load_state_dict(torch.load(model_path, map_location='cpu'))
            print(f"✅ Loaded v5.1 model from {model_path}")
        else:
            print(f"❌ Model NOT FOUND at {model_path}. Using random weights!")
        
        metrics = run_eval(env, policy, num_tasks=500) # 500 for a balance of speed and precision
        results.append((topo, metrics))
        print(f"Success Rate: {metrics['scheduling_success_rate']*100:.2f}% | Avg Completion: {metrics['completion_time']:.2f}s")

    # 3. Generate Final Markdown Report
    report = "# GAT-2 v5.1 Final Audit Report (Balanced Pressure)\n"
    report += "**Model**: `v5.1 Multi-Head Attention + LayerNorm + Path-Bottleneck Reward`\n"
    report += "**Baseline Comparison**: v4.0 Balanced Audit (69.2% for Large Net)\n\n"
    
    report += "## Performance Overview\n"
    report += "| Topology | Nodes | Success Rate | Avg Latency | TX Delay | Comp Delay | Fail: Deadline | Fail: Max Hops |\n"
    report += "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n"
    
    success_sum_large = 0
    count_large = 0
    
    for topo, m in results:
        nodes = topo.split('_')[-1] if '_' in topo else 'N/A'
        report += f"| {topo} | {nodes} | {m['scheduling_success_rate']*100:.1f}% | {m['completion_time']:.2f}s | {m['tx_delay']:.2f}s | {m['compute_delay']:.2f}s | {m['fail_reasons'].get('deadline_violation',0)} | {m['fail_reasons'].get('max_hops_exceeded',0)} |\n"
        
        # Track "Large Network" (100+ nodes) average
        if any(x in topo for x in ['Cz', '150', '200', '300']):
            success_sum_large += m['scheduling_success_rate']
            count_large += 1
            
    avg_success_large = (success_sum_large / count_large * 100) if count_large > 0 else 0
    report += f"\n**Average Success Rate (Large Network): {avg_success_large:.1f}%**\n"
    report += f"**Gain vs v4.0 Baseline: +{avg_success_large - 69.2:.1f}%**\n"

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

    with open('FINAL_V5_AUDIT_REPORT.md', 'w') as f:
        f.write(report)
    print(f"\n✅ Audit Complete. Report: FINAL_V5_AUDIT_REPORT.md")

if __name__ == "__main__":
    main()
