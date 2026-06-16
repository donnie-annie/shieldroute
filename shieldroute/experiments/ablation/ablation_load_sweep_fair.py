"""
Ablation Load Sweep (Fair): Uses the fully-converged 1M-step models for 
GAT-2 and MLP, plus the 100k ablation variants for reward shaping comparisons.

Tests on Waxman_MEC_150 with 1000 tasks per variant per load level.
Load scales: [4x, 10x, 30x, 50x]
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
        'label': 'GAT-2 (1M)',
        'model_path': 'shieldroute/model/marathon_1m/gat2/macro_policy.pth',
        'env': {'ABLATION_NO_GAT': '0', 'ABLATION_GAT_LAYERS': '2'},
    },
    'mlp_1m': {
        'label': 'MLP (1M)',
        'model_path': 'shieldroute/model/marathon_1m/mlp/macro_policy.pth',
        'env': {'ABLATION_NO_GAT': '1'},
    },
    'gat1_100k': {
        'label': 'GAT-1 (100k)',
        'model_path': 'shieldroute/model/ablation/gat1/macro_policy.pth',
        'env': {'ABLATION_NO_GAT': '0', 'ABLATION_GAT_LAYERS': '1'},
    },
    'no_repulsive_100k': {
        'label': 'w/o Repulsive (100k)',
        'model_path': 'shieldroute/model/ablation/no_repulsive/macro_policy.pth',
        'env': {'ABLATION_NO_GAT': '0', 'ABLATION_GAT_LAYERS': '2'},
    },
    'global_only_100k': {
        'label': 'w/o Local Rwd (100k)',
        'model_path': 'shieldroute/model/ablation/global_only/macro_policy.pth',
        'env': {'ABLATION_NO_GAT': '0', 'ABLATION_GAT_LAYERS': '2'},
    },
}

LOAD_SCALES = [4, 10, 30, 50]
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
            self.env_name = 'BA_MEC_300'
            self.compute_config = None
            self.cuda = False
            self.task_config = 'shieldroute/configs/cpn_task.yaml'
            self.train_config = 'shieldroute/configs/cpn_train_fast.yaml'

    args = DummyArgs()
    results = {}

    for load_scale in LOAD_SCALES:
        results[str(load_scale)] = {}
        print(f"\n{'='*70}")
        print(f"  LOAD SCALE = {load_scale}x")
        print(f"{'='*70}")

        for key, cfg in VARIANTS.items():
            model_path = cfg['model_path']
            if not os.path.exists(model_path):
                print(f"  ⚠️ SKIP {cfg['label']}: model not found")
                continue

            for env_key, env_val in cfg['env'].items():
                os.environ[env_key] = env_val

            env_cfg = dict(base_env_cfg)
            env_cfg['task_duration_scale'] = float(load_scale)

            env = CPNEnv(args, task_cfg, env_cfg)
            env_meta = env.setup('BA_MEC_300')

            policy = MacroPolicy(env_meta)
            policy.load_state_dict(torch.load(model_path, map_location='cpu'))

            metrics = run_eval(env, policy, NUM_TASKS)
            sr = metrics['scheduling_success_rate']
            results[str(load_scale)][key] = {
                'label': cfg['label'],
                'success_rate': sr,
                'max_node_util': metrics['max_node_util'],
                'load_imbalance': metrics['load_imbalance'],
            }
            print(f"  {cfg['label']:<25} Success={sr*100:6.2f}%  MaxUtil={metrics['max_node_util']*100:5.1f}%  Imbalance={metrics['load_imbalance']:.4f}")

    out_path = 'shieldroute/analysis/ablation_load_sweep_fair.json'
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=4)

    # Summary
    print(f"\n\n{'='*90}")
    print(f"  FAIR ABLATION LOAD SWEEP (Success Rate %)")
    print(f"{'='*90}")
    header = f"{'Load':<8}"
    for key in VARIANTS:
        if key in list(results.values())[0]:
            header += f" {VARIANTS[key]['label']:<22}"
    print(header)
    print("-" * 90)
    for load_scale in LOAD_SCALES:
        row = f"{load_scale}x{'':<5}"
        for key in VARIANTS:
            if key in results.get(str(load_scale), {}):
                sr = results[str(load_scale)][key]['success_rate'] * 100
                row += f" {sr:<21.2f}%"
            else:
                row += f" {'N/A':<22}"
        print(row)
    print(f"{'='*90}")
    print(f"\n📊 Results: {out_path}")


if __name__ == '__main__':
    main()
