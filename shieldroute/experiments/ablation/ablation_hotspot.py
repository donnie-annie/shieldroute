"""
Hotspot / Spatial Spike Ablation Test
Demonstrates the GAT-2 structural advantage by creating extreme traffic asymmetry.
"""
import os, torch, yaml, json, random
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
    env_cfg['task_duration_scale'] = 5.0 # Moderate global load

    print("\n==========================================")
    print("  HOTSPOT / SPATIAL BURST ABLATION")
    print("  Topology: Waxman_MEC_150")
    print("  Traffic: 80% of tasks routed to 5 specific nodes")
    print("==========================================\n")

    for name, path, is_mlp in [('GAT-2 (1M)', model_gat_path, False), ('MLP (1M)', model_mlp_path, True)]:
        os.environ['ABLATION_NO_GAT'] = '1' if is_mlp else '0'
        os.environ['ABLATION_GAT_LAYERS'] = '2'
        
        env = CPNEnv(args, task_cfg, env_cfg)
        env_meta = env.setup('Waxman_MEC_150')
        
        policy = MacroPolicy(env_meta)
        policy.load_state_dict(torch.load(path, map_location='cpu'))
        policy.eval()
        env.reset()
        
        # Select 5 arbitrary nodes to be the "hotspot" sources
        random.seed(42)
        hotspot_nodes = random.sample(range(env.node_num), 5)
        original_sample = env._sample_source_node
        
        def spiky_sample():
            if random.random() < 0.8:
                return random.choice(hotspot_nodes)
            return original_sample()
            
        env._sample_source_node = spiky_sample
        
        for i in range(2000):
            obs = env.reset_task()
            done = False
            while not done:
                with torch.no_grad():
                    _, action, _ = policy.act(obs, deterministic=True)
                obs, rw, done, info = env.step(action.item())
                
        metrics = env.get_metrics()
        print(f"✅ {name}: Success = {metrics['scheduling_success_rate']*100:.2f}%, Imbalance = {metrics['load_imbalance']:.4f}")

if __name__ == '__main__':
    main()
