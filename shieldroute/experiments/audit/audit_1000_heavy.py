import os
import torch
import numpy as np
import json
from net_env.cpn_env import CPNEnv, CPNTask
from policy_network.macro_model import MacroPolicy
import yaml
import networkx as nx

def analyze_utilization(env, topo_name):
    """Deep dive into utilization distribution."""
    utils = env.node_utilization
    
    # Hub threshold: Top 10% by degree
    G = nx.read_edgelist(f"topology/{topo_name}/Topology.txt", nodetype=int, data=(('delay', float), ('bw', float), ('loss', float)), comments='1000') 
    degrees = dict(G.degree())
    sorted_nodes = sorted(degrees.keys(), key=lambda x: degrees[x], reverse=True)
    hub_count = max(1, int(len(sorted_nodes) * 0.1))
    hub_node_ids = set(sorted_nodes[:hub_count])
    
    hub_nodes = [n for n in hub_node_ids if env.node_role[n] != 'transit']
    edge_nodes = [n for n in degrees.keys() if n not in hub_node_ids and env.node_role[n] != 'transit']
    
    hub_util = np.mean([utils[n] for n in hub_nodes]) if hub_nodes else 0
    edge_util = np.mean([utils[n] for n in edge_nodes]) if edge_nodes else 0
    
    return {
        "hub_avg_util": float(hub_util),
        "edge_avg_util": float(edge_util),
        "num_hubs": len(hub_nodes),
        "num_edges": len(edge_nodes)
    }

def run_eval(env, policy, num_tasks=5000):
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
        if count % 1000 == 0:
            print(f"  Progress: {count}/{num_tasks} tasks...")
    
    metrics = env.get_metrics()
    return metrics

def run_sp_baseline(env, num_tasks=5000):
    env.reset()
    count = 0
    while count < num_tasks:
        env.reset_task()
        done = False
        while not done:
            obs, reward, done, info = env.step(-1) 
        count += 1
        if count % 1000 == 0:
            print(f"  Progress (SP): {count}/{num_tasks} tasks...")
    return env.get_metrics()

def main():
    with open('shieldroute/configs/cpn_task.yaml', 'r') as f:
        task_cfg = yaml.safe_load(f)
    with open('shieldroute/configs/cpn_train_fast.yaml', 'r') as f:
        env_cfg = yaml.safe_load(f)

    # GOLDEN HIGH LOAD SETTINGS
    env_cfg['task_duration_scale'] = 500.0 
    num_tasks = 5000
    
    class DummyArgs:
        def __init__(self):
            self.task_seed = 42
            self.benchmark_seed = 1000003
            self.env_name = 'Waxman_MEC_1000'
            self.compute_config = None
            self.cuda = False
            self.task_config = 'shieldroute/configs/cpn_task.yaml'
            self.train_config = 'shieldroute/configs/cpn_train_fast.yaml'

    args = DummyArgs()
    topos = ['Waxman_MEC_1000', 'BA_MEC_1000']
    
    results_path = 'shieldroute/analysis/scaling_1000_heavy_results.json'
    if os.path.exists(results_path):
        with open(results_path, 'r') as f:
            results = json.load(f)
    else:
        results = {}

    for topo in topos:
        if topo not in results:
            results[topo] = {}
        
        print(f"\n⚡ AUDIT GOLDEN: {topo} (N=1000, Scale=500.0x) ⚡")
        args.env_name = topo
        env = CPNEnv(args, task_cfg, env_cfg)
        env_meta = env.setup(topo)

        # --- GAT-2 (1M) ---
        if 'gat2_1m' not in results[topo]:
            print("Evaluating GAT-2 (1M)...")
            os.environ['ABLATION_NO_GAT'] = '0'
            os.environ['ABLATION_GAT_LAYERS'] = '2'
            gat_policy = MacroPolicy(env_meta)
            gat_policy.load_state_dict(torch.load('shieldroute/model/marathon_1m/gat2/macro_policy.pth', map_location='cpu'))
            res_gat = run_eval(env, gat_policy, num_tasks=num_tasks)
            res_gat['hub_analysis'] = analyze_utilization(env, topo)
            results[topo]['gat2_1m'] = res_gat
            with open(results_path, 'w') as f: json.dump(results, f, indent=4)
            print(f"GAT-2 Success: {res_gat['scheduling_success_rate']*100:.2f}%, Hub Util: {res_gat['hub_analysis']['hub_avg_util']*100:.2f}%")

        # --- MLP (1M) ---
        if 'mlp_1m' not in results[topo]:
            print("Evaluating MLP (1M)...")
            os.environ['ABLATION_NO_GAT'] = '1'
            mlp_policy = MacroPolicy(env_meta)
            mlp_policy.load_state_dict(torch.load('shieldroute/model/marathon_1m/mlp/macro_policy.pth', map_location='cpu'))
            res_mlp = run_eval(env, mlp_policy, num_tasks=num_tasks)
            results[topo]['mlp_1m'] = res_mlp
            with open(results_path, 'w') as f: json.dump(results, f, indent=4)
            print(f"MLP Success: {res_mlp['scheduling_success_rate']*100:.2f}%")

        # --- SP Baseline ---
        if 'sp_baseline' not in results[topo]:
            print("Evaluating SP...")
            res_sp = run_sp_baseline(env, num_tasks=num_tasks)
            results[topo]['sp_baseline'] = res_sp
            with open(results_path, 'w') as f: json.dump(results, f, indent=4)
            print(f"SP Success: {res_sp['scheduling_success_rate']*100:.2f}%")

    print("\n✅ Golden Scaling Audit Complete. Results saved to shieldroute/analysis/scaling_1000_heavy_results.json")

if __name__ == "__main__":
    main()
