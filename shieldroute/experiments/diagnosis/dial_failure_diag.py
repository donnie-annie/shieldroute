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

def deep_analyze_failures(topo='DialtelecomCz', num_tasks=1000):
    print(f"🔍 Deep Failure Analysis: {topo} (with Admission Control)")
    
    task_config_path = 'shieldroute/configs/cpn_task_standard.yaml'
    train_config_path = 'shieldroute/configs/cpn_train_fast.yaml'
    model_path = 'shieldroute/model/gat2_v71_timeaware/macro_policy.pth'
    
    with open(task_config_path, 'r') as f:
        task_cfg = yaml.safe_load(f)
    with open(train_config_path, 'r') as f:
        train_cfg = yaml.safe_load(f)
    
    # Ensure AC is ENABLED
    train_cfg['enable_admission_control'] = True
    
    class Args:
        def __init__(self):
            self.env_name = topo
            self.task_seed = 42
            self.benchmark_seed = 1000003
            self.cuda = False
            self.task_config = task_config_path
            self.train_config = train_config_path
            self.compute_config = None

    args = Args()
    env = CPNEnv(args, task_cfg, train_cfg)
    env_meta = env.setup(topo)
    
    policy = MacroPolicy(env_meta)
    state_dict = torch.load(model_path, map_location='cpu')
    new_state_dict = {}
    for k, v in state_dict.items():
        if 'encoder.layer1.' in k: new_state_dict[k.replace('encoder.layer1.', 'encoder.layers.0.')] = v
        elif 'encoder.layer2.' in k: new_state_dict[k.replace('encoder.layer2.', 'encoder.layers.1.')] = v
        else: new_state_dict[k] = v
    policy.load_state_dict(new_state_dict)
    policy.eval()

    failures = []
    
    for i in range(num_tasks):
        obs = env.reset_task()
        task = env.current_task
        done = False
        path_taken = [task.src]
        while not done:
            with torch.no_grad():
                _, action, _ = policy.act(obs, deterministic=True)
            obs, reward, done, info = env.step(action.item())
            if not done:
                path_taken.append(env.current_node)
        
        if not info['success']:
            failures.append({
                'task_id': task.task_id,
                'type': task.task_type,
                'reason': info['fail_reason'],
                'path': path_taken,
                'deadline': task.deadline,
                'data_size': task.data_size,
                'src': task.src
            })

    # Stats
    total = num_tasks
    failed_count = len(failures)
    print(f"Success Rate: {(total-failed_count)/total*100:.2f}%")
    
    reason_counts = {}
    for f in failures:
        r = f['reason']
        reason_counts[r] = reason_counts.get(r, 0) + 1
    
    print("\n[Failure Reasons]")
    for r, c in reason_counts.items():
        print(f"  - {r}: {c} ({c/failed_count*100:.1f}%)")

    # Topological Insight: Path Diversity / Connectivity
    print("\n[Topological Insights]")
    degrees = [len(env.adj_list[i]) for i in range(env.node_num)]
    avg_deg = np.mean(degrees)
    min_deg = np.min(degrees)
    print(f"  - Average Degree: {avg_deg:.2f}")
    print(f"  - Min Degree: {min_deg} (Leaf nodes count: {degrees.count(1)})")
    
    if failures:
        print("\n[Sample Failed Paths]")
        for f in failures[:3]:
            # Check if there WAS a theoretical path still available at time of failure
            # (In admission control, we know ONE path existed at start).
            print(f"  - Task {f['task_id']} ({f['type']}): {f['reason']}")
            print(f"    Path: {' -> '.join(map(str, f['path']))}")
            print(f"    Hops: {len(f['path'])-1} / {env.current_max_hops_per_task}")

if __name__ == "__main__":
    deep_analyze_failures()
