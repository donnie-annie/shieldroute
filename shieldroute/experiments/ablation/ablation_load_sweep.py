"""
Ablation Load Sweep: Find the 'discrimination point' where GAT-2's load
balancing translates into a measurable success rate advantage.

Tests all 5 ablation variants across load scales: [10x, 30x, 50x, 80x, 120x]
on Waxman_MEC_150 with 1000 tasks per variant per load level.
"""
import os
import torch
import numpy as np
import json
import yaml

from net_env.cpn_env import CPNEnv
from policy_network.macro_model import MacroPolicy

VARIANTS = {
    'gat2_full': {
        'label': 'GAT-2 (Full)',
        'model_path': 'shieldroute/model/ablation/gat2_full/macro_policy.pth',
        'env': {'ABLATION_NO_GAT': '0', 'ABLATION_GAT_LAYERS': '2'},
    },
    'gat1': {
        'label': 'GAT-1',
        'model_path': 'shieldroute/model/ablation/gat1/macro_policy.pth',
        'env': {'ABLATION_NO_GAT': '0', 'ABLATION_GAT_LAYERS': '1'},
    },
    'mlp': {
        'label': 'MLP',
        'model_path': 'shieldroute/model/ablation/mlp/macro_policy.pth',
        'env': {'ABLATION_NO_GAT': '1'},
    },
    'no_repulsive': {
        'label': 'w/o Repulsive',
        'model_path': 'shieldroute/model/ablation/no_repulsive/macro_policy.pth',
        'env': {'ABLATION_NO_GAT': '0', 'ABLATION_GAT_LAYERS': '2'},
    },
    'global_only': {
        'label': 'w/o Local Reward',
        'model_path': 'shieldroute/model/ablation/global_only/macro_policy.pth',
        'env': {'ABLATION_NO_GAT': '0', 'ABLATION_GAT_LAYERS': '2'},
    },
}

LOAD_SCALES = [10, 30, 50, 80, 120]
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
            self.env_name = 'Waxman_MEC_150'
            self.compute_config = None
            self.cuda = False
            self.task_config = 'shieldroute/configs/cpn_task.yaml'
            self.train_config = 'shieldroute/configs/cpn_train_fast.yaml'

    args = DummyArgs()
    results = {}

    for load_scale in LOAD_SCALES:
        results[str(load_scale)] = {}
        print(f"\n{'='*60}")
        print(f"  LOAD SCALE = {load_scale}x")
        print(f"{'='*60}")

        for key, cfg in VARIANTS.items():
            model_path = cfg['model_path']
            if not os.path.exists(model_path):
                print(f"  ⚠️ SKIP {cfg['label']}: model not found")
                continue

            # Set environment variables
            for env_key, env_val in cfg['env'].items():
                os.environ[env_key] = env_val

            env_cfg = dict(base_env_cfg)
            env_cfg['task_duration_scale'] = float(load_scale)

            env = CPNEnv(args, task_cfg, env_cfg)
            env_meta = env.setup('Waxman_MEC_150')

            policy = MacroPolicy(env_meta)
            policy.load_state_dict(torch.load(model_path, map_location='cpu'))

            metrics = run_eval(env, policy, NUM_TASKS)
            sr = metrics['scheduling_success_rate']
            results[str(load_scale)][key] = {
                'label': cfg['label'],
                'success_rate': sr,
                'max_node_util': metrics['max_node_util'],
                'load_imbalance': metrics['load_imbalance'],
                'completion_time': metrics['completion_time'],
            }
            print(f"  {cfg['label']:<25} Success={sr*100:6.2f}%  MaxUtil={metrics['max_node_util']*100:5.1f}%  Imbalance={metrics['load_imbalance']:.4f}")

    # Save
    out_path = 'shieldroute/analysis/ablation_load_sweep.json'
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=4)

    # Summary table
    print(f"\n\n{'='*80}")
    print(f"  ABLATION LOAD SWEEP SUMMARY (Success Rate %)")
    print(f"{'='*80}")
    header = f"{'Load':<8}"
    for key in VARIANTS:
        header += f" {VARIANTS[key]['label']:<18}"
    print(header)
    print("-" * 80)
    for load_scale in LOAD_SCALES:
        row = f"{load_scale}x{'':<5}"
        for key in VARIANTS:
            if key in results.get(str(load_scale), {}):
                sr = results[str(load_scale)][key]['success_rate'] * 100
                row += f" {sr:<17.2f}%"
            else:
                row += f" {'N/A':<18}"
        print(row)
    print(f"{'='*80}")
    print(f"\n📊 Full results: {out_path}")


if __name__ == '__main__':
    main()
