import time
import torch
import os
import yaml
from types import SimpleNamespace
from net_env.cpn_env import CPNEnv
from policy_network.macro_model import MacroPolicy

def test_latency():
    # Force GAT-2
    os.environ['ABLATION_NO_GAT'] = '0'
    os.environ['ABLATION_GAT_LAYERS'] = '2'
    
    base_dir = "/Users/bin/shieldroute/macro-v0.1/macro"
    task_cfg_path = os.path.join(base_dir, "configs/cpn_task.yaml")
    train_cfg_path = os.path.join(base_dir, "configs/cpn_train_fast.yaml")
    compute_cfg_path = "/Users/bin/shieldroute/macro-v0.1/topology/Waxman_MEC_150/Compute.txt"
    
    with open(task_cfg_path, 'r') as f:
        task_cfg = yaml.safe_load(f)
    with open(train_cfg_path, 'r') as f:
        train_cfg = yaml.safe_load(f)

    args = SimpleNamespace(
        task_seed=42, 
        benchmark_seed=42, 
        benchmark_mode='none',
        env_name='Waxman_MEC_150',
        max_hops=16,
        cuda=False
    )
    
    env = CPNEnv(args, task_cfg, train_cfg, compute_cfg_path)
    env.setup(args.env_name)
    env_meta = env.get_env_meta()
    
    # Test GAT-2
    print("Testing Dual-layer GAT Latency...")
    model_gat = MacroPolicy(env_meta)
    obs = env.reset_task()
    
    start = time.time()
    for _ in range(100):
        val, logits = model_gat._forward_common(obs)
    end = time.time()
    print(f"GAT-2 Forward latency: {(end-start)/100:.4f}s per step")
    
    # Test MLP
    print("\nTesting MLP Latency...")
    os.environ['ABLATION_NO_GAT'] = '1'
    model_mlp = MacroPolicy(env_meta)
    start = time.time()
    for _ in range(100):
        val, logits = model_mlp._forward_common(obs)
    end = time.time()
    print(f"MLP Forward latency: {(end-start)/100:.4f}s per step")

if __name__ == "__main__":
    test_latency()
