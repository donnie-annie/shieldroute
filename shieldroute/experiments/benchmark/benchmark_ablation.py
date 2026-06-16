"""
Ablation Study Benchmark: Unified evaluation of all 5 ablation variants.
Tests each model on Waxman_MEC_150 with 2000 tasks under standard conditions.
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
        'label': 'GAT-1 (Single Layer)',
        'model_path': 'shieldroute/model/ablation/gat1/macro_policy.pth',
        'env': {'ABLATION_NO_GAT': '0', 'ABLATION_GAT_LAYERS': '1'},
    },
    'mlp': {
        'label': 'MLP (No Graph)',
        'model_path': 'shieldroute/model/ablation/mlp/macro_policy.pth',
        'env': {'ABLATION_NO_GAT': '1'},
    },
    'no_repulsive': {
        'label': 'GAT-2 (No Repulsive)',
        'model_path': 'shieldroute/model/ablation/no_repulsive/macro_policy.pth',
        'env': {'ABLATION_NO_GAT': '0', 'ABLATION_GAT_LAYERS': '2'},
    },
    'global_only': {
        'label': 'GAT-2 (Global-Only Reward)',
        'model_path': 'shieldroute/model/ablation/global_only/macro_policy.pth',
        'env': {'ABLATION_NO_GAT': '0', 'ABLATION_GAT_LAYERS': '2'},
    },
}

NUM_TASKS = 2000

def run_eval(env, policy):
    env.reset()
    policy.eval()
    for i in range(NUM_TASKS):
        obs = env.reset_task()
        done = False
        while not done:
            with torch.no_grad():
                _, action, _ = policy.act(obs, deterministic=True)
            obs, reward, done, info = env.step(action.item())
        if (i + 1) % 500 == 0:
            print(f"    Progress: {i+1}/{NUM_TASKS}")
    return env.get_metrics()


def main():
    with open('shieldroute/configs/cpn_task.yaml', 'r') as f:
        task_cfg = yaml.safe_load(f)
    with open('shieldroute/configs/cpn_train_fast.yaml', 'r') as f:
        env_cfg = yaml.safe_load(f)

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

    for key, cfg in VARIANTS.items():
        model_path = cfg['model_path']
        if not os.path.exists(model_path):
            print(f"⚠️ SKIP {cfg['label']}: model not found at {model_path}")
            continue

        print(f"\n🧪 Benchmarking: {cfg['label']}...")

        # Set environment variables
        for env_key, env_val in cfg['env'].items():
            os.environ[env_key] = env_val

        env = CPNEnv(args, task_cfg, env_cfg)
        env_meta = env.setup('Waxman_MEC_150')

        policy = MacroPolicy(env_meta)
        policy.load_state_dict(torch.load(model_path, map_location='cpu'))

        metrics = run_eval(env, policy)
        results[key] = {
            'label': cfg['label'],
            'success_rate': metrics['scheduling_success_rate'],
            'avg_completion_time': metrics['completion_time'],
            'avg_tx_delay': metrics['tx_delay'],
            'avg_compute_delay': metrics['compute_delay'],
            'load_imbalance': metrics['load_imbalance'],
            'max_node_util': metrics['max_node_util'],
            'avg_node_util': metrics['avg_node_util'],
            'fail_reasons': metrics.get('fail_reasons', {}),
        }
        print(f"  ✅ {cfg['label']}: Success={metrics['scheduling_success_rate']*100:.2f}%, "
              f"Completion={metrics['completion_time']:.2f}, "
              f"Imbalance={metrics['load_imbalance']:.4f}")

    # Save results
    out_path = 'shieldroute/analysis/ablation_results.json'
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"\n📊 Results saved to {out_path}")

    # Print summary table
    print("\n" + "=" * 80)
    print(f"{'Variant':<30} {'Success%':>10} {'Completion':>12} {'Imbalance':>12} {'MaxUtil%':>10}")
    print("=" * 80)
    for key, r in results.items():
        print(f"{r['label']:<30} {r['success_rate']*100:>9.2f}% {r['avg_completion_time']:>12.2f} "
              f"{r['load_imbalance']:>12.4f} {r['max_node_util']*100:>9.2f}%")
    print("=" * 80)


if __name__ == '__main__':
    main()
