"""
Thermal Throttling / Headroom Advantage Test
Demonstrates why GAT-2's lower Max Utilization under normal load 
is critical for real-world resilience.
"""
import os, torch, yaml, json
import numpy as np
from types import SimpleNamespace
from net_env.cpn_env import CPNEnv
from policy_network.macro_model import MacroPolicy

def main():
    base_dir = "/Users/bin/shieldroute/macro-v0.1/macro"
    model_mlp_path = os.path.join(base_dir, "model/marathon_1m/mlp/macro_policy.pth")
    model_gat_path = os.path.join(base_dir, "model/marathon_1m/gat2/macro_policy.pth")
    
    with open(os.path.join(base_dir, "configs/cpn_task.yaml"), 'r') as f:
        task_cfg = yaml.safe_load(f)
    with open(os.path.join(base_dir, "configs/cpn_train_fast.yaml"), 'r') as f:
        env_cfg = yaml.safe_load(f)

    args = SimpleNamespace(task_seed=42, benchmark_seed=1000003, env_name='Waxman_MEC_150', compute_config=None, cuda=False)
    env_cfg['task_duration_scale'] = 8.0 # Golden load band

    print("\n==========================================")
    print("  HEADROOM ADVANTAGE / THERMAL THROTTLING")
    print("  Phase 1: Normal Routing (1000 tasks)")
    print("  Phase 2: Thermal Throttling (30% capacity drop on busiest nodes)")
    print("==========================================\n")

    for name, path, is_mlp in [('GAT-2 (1M)', model_gat_path, False), ('MLP (1M)', model_mlp_path, True)]:
        print(f"\n--- Testing {name} ---")
        os.environ['ABLATION_NO_GAT'] = '1' if is_mlp else '0'
        os.environ['ABLATION_GAT_LAYERS'] = '2'
        
        env = CPNEnv(args, task_cfg, env_cfg)
        env_meta = env.setup('Waxman_MEC_150')
        
        policy = MacroPolicy(env_meta)
        policy.load_state_dict(torch.load(path, map_location='cpu'))
        policy.eval()
        env.reset()
        
        # Phase 1: Warmup
        for i in range(1000):
            obs = env.reset_task()
            done = False
            while not done:
                with torch.no_grad():
                    _, action, _ = policy.act(obs, deterministic=True)
                obs, rw, done, info = env.step(action.item())
                
        metrics = env.get_metrics()
        print(f"  [Warmup] Success = {metrics['scheduling_success_rate']*100:.2f}% | MaxUtil = {metrics['max_node_util']*100:.1f}%")
        
        # IDENTIFY BUSIEST NODES
        utils = np.array(env.node_utilization)
        # Select top 10% busiest nodes
        threshold = np.percentile(utils, 90)
        busy_nodes = [i for i, u in enumerate(utils) if u >= threshold and env.is_compute_node[i]]
        
        # APPLY THROTTLING (Reduce total capacity by 40%)
        for i in busy_nodes:
            env.node_total_compute[i] *= 0.6
            env.node_avail_compute[i] = max(0.0, env.node_avail_compute[i] - (env.node_total_compute[i] / 0.6 * 0.4))
            
        print(f"  ⚡ Phase 2: Throttled capacity on {len(busy_nodes)} busiest nodes.")
        
        # Reset counters for phase 2
        env.metrics['num_tasks'] = 0
        env.metrics['num_success'] = 0
        
        # Phase 2: Post-throttle
        for i in range(1000):
            obs = env.reset_task()
            done = False
            while not done:
                with torch.no_grad():
                    _, action, _ = policy.act(obs, deterministic=True)
                obs, rw, done, info = env.step(action.item())
                
        metrics = env.get_metrics()
        print(f"  [Throttled] Success = {metrics['scheduling_success_rate']*100:.2f}% | MaxUtil = {metrics['max_node_util']*100:.1f}%")

if __name__ == '__main__':
    main()
