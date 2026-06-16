import os
import torch
import yaml
import json
import copy
import random
import numpy as np
from types import SimpleNamespace
from net_env.cpn_env import CPNEnv
from policy_network.macro_model import MacroPolicy

def is_connected(adj_list, node_num):
    if node_num == 0: return True
    visited = [False] * node_num
    queue = [0]
    visited[0] = True
    count = 1
    while queue:
        u = queue.pop(0)
        for v in adj_list[u]:
            if not visited[v]:
                visited[v] = True
                count += 1
                queue.append(v)
    return count == node_num

def run_evaluation(env, actor_critic, num_tasks=2000, method='rl'):
    obs = env.reset_task()
    for _ in range(num_tasks):
        done = False
        obs = env.reset_task()
        while not done:
            if method == 'rl':
                with torch.no_grad():
                    _, action, _ = actor_critic.act(obs, deterministic=True)
                action_idx = int(action.item())
            else:
                action_idx = None
            obs, reward, done, info = env.step(action_idx)
    return env.get_metrics()

def main():
    base_dir = "/Users/bin/shieldroute/macro-v0.1/macro"
    model_mlp_path = os.path.join(base_dir, "model/marathon_1m/mlp/macro_policy.pth")
    model_gat_path = os.path.join(base_dir, "model/marathon_1m/gat2/macro_policy.pth")
    
    task_cfg_path = os.path.join(base_dir, "configs/cpn_task.yaml")
    train_cfg_path = os.path.join(base_dir, "configs/cpn_train_marathon.yaml")
    compute_cfg_path = "/Users/bin/shieldroute/macro-v0.1/topology/Waxman_MEC_150/Compute.txt"
    
    with open(task_cfg_path, 'r') as f:
        task_cfg = yaml.safe_load(f)
    with open(train_cfg_path, 'r') as f:
        train_cfg = yaml.safe_load(f)

    device = torch.device('cpu')
    args_base = SimpleNamespace(
        task_seed=999,
        benchmark_seed=999,
        benchmark_mode='none',
        env_name='Waxman_MEC_150',
        max_hops=16,
        cuda=False
    )
    
    # Standard 4.0x Load
    train_cfg['task_duration_scale'] = 4.0
    
    # 1. Initialize Baseline Env to get all edges
    env_clean = CPNEnv(args_base, task_cfg, train_cfg, compute_cfg_path)
    env_clean.setup(args_base.env_name)
    
    all_edges = []
    for u in range(env_clean.node_num):
        for v in env_clean.adj_list[u]:
            if u < v:
                all_edges.append((u, v))
                
    # 2. Randomly fail 10% of links while preserving connectivity
    random.seed(42)
    random.shuffle(all_edges)
    target_fail_count = int(len(all_edges) * 0.1)
    failed_edges = []
    
    temp_adj = copy.deepcopy(env_clean.adj_list)
    for edge in all_edges:
        if len(failed_edges) >= target_fail_count:
            break
        u, v = edge
        # Try removing
        temp_adj[u].remove(v)
        temp_adj[v].remove(u)
        if is_connected(temp_adj, env_clean.node_num):
            failed_edges.append(edge)
        else:
            # Revert
            temp_adj[u].append(v)
            temp_adj[v].append(u)
    
    print(f"Total Edges: {len(all_edges)}")
    print(f"Failed Edges (10%): {len(failed_edges)}")
    print(f"Verified Full Connectivity: {is_connected(temp_adj, env_clean.node_num)}")

    methods = ['gat2_1m', 'mlp_1m', 'sp_baseline']
    results = {}
    
    for method in methods:
        print(f"\n>>> AUDITING ROBUSTNESS: {method}")
        curr_args = copy.deepcopy(args_base)
        if method == 'sp_baseline':
            curr_args.benchmark_mode = 'sp_node'
        
        if 'mlp' in method:
            os.environ['ABLATION_NO_GAT'] = '1'
        else:
            os.environ['ABLATION_NO_GAT'] = '0'
            os.environ['ABLATION_GAT_LAYERS'] = '2'

        env = CPNEnv(curr_args, task_cfg, train_cfg, compute_cfg_path)
        env.setup(curr_args.env_name)
        
        # INJECT FAILURE
        for u, v in failed_edges:
            if v in env.adj_list[u]: env.adj_list[u].remove(v)
            if u in env.adj_list[v]: env.adj_list[v].remove(u)
            env.link_capacity[u, v] = 0.0
            env.link_capacity[v, u] = 0.0
            env.link_delay[u, v] = 1e6 # Effectively disconnected
            env.link_delay[v, u] = 1e6
            
        # RE-GENERATE EDGE INDEX for GAT perception
        edge_pairs = []
        for i in range(env.node_num):
            for j in env.adj_list[i]:
                edge_pairs.append([i, j])
        env.edge_num = len(edge_pairs)
        env.edge_index = torch.tensor(edge_pairs, dtype=torch.long).t().contiguous()
        
        # Load Actor Critic
        actor_critic = None
        if '1m' in method:
            model_path = model_gat_path if 'gat' in method else model_mlp_path
            env_meta = env.get_env_meta()
            actor_critic = MacroPolicy(env_meta).to(device)
            actor_critic.load_state_dict(torch.load(model_path, map_location=device))
        
        metrics = run_evaluation(env, actor_critic, num_tasks=2000, method='rl' if '1m' in method else 'benchmark')
        results[method] = metrics
        print(f"    Success Rate: {metrics['scheduling_success_rate']*100:.2f}% | Node Util: {metrics['max_node_util']*100:.1f}%")

    with open(os.path.join(base_dir, "analysis/robustness_link_failure_results.json"), 'w') as f:
        json.dump(results, f, indent=2)
    print("\nRobustness Audit Completed.")

if __name__ == "__main__":
    main()
