"""
Test ablation variants on extreme zero-shot generalization:
BA_MEC_1000 topology at 500x load.
This is where GAT-2's spatial intelligence and load balancing
should massively outperform MLP and other variants.
"""
import os
import torch
import numpy as np
import json
import yaml

from net_env.cpn_env import CPNEnv
from policy_network.macro_model import MacroPolicy

VARIANTS = {
    'gat2_1m': {
        'label': 'GAT-2 (1M, Full)',
        'model_path': 'shieldroute/model/marathon_1m/gat2/macro_policy.pth',
        'env': {'ABLATION_NO_GAT': '0', 'ABLATION_GAT_LAYERS': '2'},
    },
    'mlp_1m': {
        'label': 'MLP (1M)',
        'model_path': 'shieldroute/model/marathon_1m/mlp/macro_policy.pth',
        'env': {'ABLATION_NO_GAT': '1'},
    },
    'no_repulsive_100k': {
        'label': 'w/o Repulsive (100k)',
        'model_path': 'shieldroute/model/ablation/no_repulsive/macro_policy.pth',
        'env': {'ABLATION_NO_GAT': '0', 'ABLATION_GAT_LAYERS': '2'},
    },
}

TOPOLOGY = 'BA_MEC_1000'
LOAD_SCALE = 500.0
NUM_TASKS = 1000

def run_eval(env, policy, num_tasks):
    env.reset()
    policy.eval()
    for i in range(num_tasks):
        obs = env.reset_task()
        done = False
        while not done:
            with torch.no_grad():
                _, action, _ = policy.act(obs, deterministic=True)
            obs, reward, done, info = env.step(action.item())
        if (i+1) % 250 == 0:
            print(f"    Progress: {i+1}/{num_tasks} tasks...")
    return env.get_metrics()


def main():
    with open('shieldroute/configs/cpn_task.yaml', 'r') as f:
        task_cfg = yaml.safe_load(f)
    with open('shieldroute/configs/cpn_train_fast.yaml', 'r') as f:
        base_env_cfg = yaml.safe_load(f)

    class DummyArgs:
        def __init__(self):
            self.task_seed = 42
            self.benchmark_seed = 1000003
            self.env_name = TOPOLOGY
            self.compute_config = None
            self.cuda = False
            self.task_config = 'shieldroute/configs/cpn_task.yaml'
            self.train_config = 'shieldroute/configs/cpn_train_fast.yaml'

    args = DummyArgs()
    
    print(f"\n==========================================")
    print(f"  EXTREME GENERALIZATION ABLATION")
    print(f"  Topology: {TOPOLOGY}")
    print(f"  Load Scale: {LOAD_SCALE}x")
    print(f"==========================================\n")

    for key, cfg in VARIANTS.items():
        model_path = cfg['model_path']
        if not os.path.exists(model_path):
            print(f"  ⚠️ SKIP {cfg['label']}: model not found")
            continue

        for env_key, env_val in cfg['env'].items():
            os.environ[env_key] = env_val

        env_cfg = dict(base_env_cfg)
        env_cfg['task_duration_scale'] = LOAD_SCALE

        env = CPNEnv(args, task_cfg, env_cfg)
        env_meta = env.setup(TOPOLOGY)

        policy = MacroPolicy(env_meta)
        policy.load_state_dict(torch.load(model_path, map_location='cpu'))

        print(f"🧪 Evaluating {cfg['label']}...")
        metrics = run_eval(env, policy, NUM_TASKS)
        sr = metrics['scheduling_success_rate']
        
        # Calculate hub/edge util
        hub_utils = []
        edge_utils = []
        for i in range(env.node_num):
            util = env.node_utilization[i] * 100
            if 'hub' in str(env.node_role[i]).lower() or str(env.node_role[i]) == 'cloud':
                hub_utils.append(util)
            else:
                edge_utils.append(util)
                
        avg_hub_util = np.mean(hub_utils) if hub_utils else 0.0
        avg_edge_util = np.mean(edge_utils) if edge_utils else 0.0

        print(f"  ✅ {cfg['label']}: Success={sr*100:5.2f}% | MaxUtil={metrics['max_node_util']*100:5.1f}% | HubUtil={avg_hub_util:5.1f}% | Imbalance={metrics['load_imbalance']:.4f}\n")


if __name__ == '__main__':
    main()
