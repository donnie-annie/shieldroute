import os
import torch
import numpy as np
import json
import yaml
from net_env.cpn_env import CPNEnv
from policy_network.macro_model import MacroPolicy

def run_eval(env, policy, num_tasks=2000):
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
    # 1. Setup
    with open('shieldroute/configs/cpn_task_standard.yaml', 'r') as f:
        task_cfg = yaml.safe_load(f)
    with open('shieldroute/configs/cpn_train_fast.yaml', 'r') as f:
        train_cfg = yaml.safe_load(f)

    topos = ['Abi', 'GEA', 'DialtelecomCz', 'Waxman_MEC_150', 'Labyrinth_MEC_200', 'Waxman_MEC_300']
    
    class Args:
        def __init__(self, topo):
            self.env_name = topo
            self.task_seed = 42
            self.benchmark_seed = 1000003
            self.cuda = False
            self.task_config = 'shieldroute/configs/cpn_task_standard.yaml'
            self.train_config = 'shieldroute/configs/cpn_train_fast.yaml'
            self.compute_config = None

    results = []

    # 2. Iterative Audit
    for topo in topos:
        print(f"\n>>> Relaxed Audit: {topo} <<<")
        args = Args(topo)
        env = CPNEnv(args, task_cfg, train_cfg)
        env_meta = env.setup(topo)
        
        # Load GAT-2 Model
        os.environ['ABLATION_NO_GAT'] = '0'
        os.environ['ABLATION_GAT_LAYERS'] = '2'
        policy = MacroPolicy(env_meta)
        model_path = 'shieldroute/model/marathon_1m/gat2/macro_policy.pth'
        policy.load_state_dict(torch.load(model_path, map_location='cpu'))
        
        metrics = run_eval(env, policy, num_tasks=1000) # 1000 for speed
        results.append((topo, metrics))
        print(f"Result: {metrics['scheduling_success_rate']*100:.2f}%")

    # 3. Generate Markdown Report
    report = "# Standard-Pressure Performance Audit Report\n"
    report += "**Model Baseline**: `shieldroute/model/marathon_1m/gat2` (GAT-2)\n"
    report += "**Task Configuration**: `shieldroute/configs/cpn_task_standard.yaml` (Relaxed Load)\n\n"
    
    report += "| Topology | Success Rate | Avg Completion | Fail: Deadline | Fail: No Legal | Fail: Hops |\n"
    report += "| :--- | :--- | :--- | :--- | :--- | :--- |\n"
    for topo, m in results:
        report += f"| {topo} | {m['scheduling_success_rate']*100.1:.1f}% | {m['completion_time']:.2f}s | {m['fail_reasons'].get('deadline_violation',0)} | {m['fail_reasons'].get('no_legal_action',0)} | {m['fail_reasons'].get('max_hops_exceeded',0)} |\n"
    
    report += "\n## Per-Type Success Breakdown\n"
    report += "| Topology | CMT Success | CIT Success | HT Success |\n"
    report += "| :--- | :--- | :--- | :--- |\n"
    for topo, m in results:
        cmt = m['by_type']['CMT']['success'] / m['by_type']['CMT']['count'] * 100 if m['by_type']['CMT']['count'] > 0 else 0
        cit = m['by_type']['CIT']['success'] / m['by_type']['CIT']['count'] * 100 if m['by_type']['CIT']['count'] > 0 else 0
        ht = m['by_type']['HT']['success'] / m['by_type']['HT']['count'] * 100 if m['by_type']['HT']['count'] > 0 else 0
        report += f"| {topo} | {cmt:.1f}% | {cit:.1f}% | {ht:.1f}% |\n"

    with open('RELAXED_CROSS_TOPO_REPORT.md', 'w') as f:
        f.write(report)
    print("\n✅ Relaxed Audit Complete. Report updated: RELAXED_CROSS_TOPO_REPORT.md")

if __name__ == "__main__":
    main()
