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
        task_seed=1212, # Final showdown seed
        benchmark_seed=1212,
        benchmark_mode='none',
        env_name='Waxman_MEC_150',
        max_hops=16,
        cuda=False
    )
    
    # 4.0x Load
    train_cfg['task_duration_scale'] = 4.0
    
    # 1. Setup Link Failure (10%)
    env_clean = CPNEnv(args_base, task_cfg, train_cfg, compute_cfg_path)
    env_clean.setup(args_base.env_name)
    
    all_edges = []
    for u in range(env_clean.node_num):
        for v in env_clean.adj_list[u]:
            if u < v: all_edges.append((u, v))
                
    random.seed(42)
    random.shuffle(all_edges)
    target_link_fail = int(len(all_edges) * 0.1)
    failed_links = []
    temp_adj = copy.deepcopy(env_clean.adj_list)
    for edge in all_edges:
        if len(failed_links) >= target_link_fail: break
        u, v = edge
        temp_adj[u].remove(v)
        temp_adj[v].remove(u)
        if is_connected(temp_adj, env_clean.node_num): failed_links.append(edge)
        else:
            temp_adj[u].append(v)
            temp_adj[v].append(u)

    # 2. Setup Node Failure (10% of compute nodes)
    compute_node_ids = [i for i in range(env_clean.node_num) if env_clean.is_compute_node[i] > 0]
    random.seed(42)
    random.shuffle(compute_node_ids)
    target_node_fail = int(len(compute_node_ids) * 0.1)
    failed_nodes = compute_node_ids[:target_node_fail]

    print(f"Total Edges: {len(all_edges)} | Failed Links: {len(failed_links)}")
    print(f"Total Comp Nodes: {len(compute_node_ids)} | Failed Nodes: {len(failed_nodes)} ({failed_nodes})")

    methods = ['gat2_1m', 'mlp_1m', 'sp_baseline']
    results = {}
    
    for method in methods:
        print(f"\n>>> CASCADING FAILURE AUDIT: {method}")
        curr_args = copy.deepcopy(args_base)
        if method == 'sp_baseline': curr_args.benchmark_mode = 'sp_node'
        
        if 'mlp' in method: os.environ['ABLATION_NO_GAT'] = '1'
        else:
            os.environ['ABLATION_NO_GAT'] = '0'
            os.environ['ABLATION_GAT_LAYERS'] = '2'

        env = CPNEnv(curr_args, task_cfg, train_cfg, compute_cfg_path)
        env.setup(curr_args.env_name)
        
        # INJECT LINK FAILURE
        for u, v in failed_links:
            if v in env.adj_list[u]: env.adj_list[u].remove(v)
            if u in env.adj_list[v]: env.adj_list[v].remove(u)
            env.link_capacity[u, v] = 0.0
            env.link_capacity[v, u] = 0.0
            env.link_delay[u, v] = 1e6
            env.link_delay[v, u] = 1e6
            
        # INJECT NODE FAILURE (Service Failure, keep transit)
        for nid in failed_nodes:
            env.node_total_compute[nid] = 0.0
            env.is_compute_node[nid] = 0.0
            env.node_avail_compute[nid] = 0.0
            
        # RE-GENERATE EDGE INDEX
        edge_pairs = [[i, j] for i in range(env.node_num) for j in env.adj_list[i]]
        env.edge_num = len(edge_pairs)
        env.edge_index = torch.tensor(edge_pairs, dtype=torch.long).t().contiguous()
        
        actor_critic = None
        if '1m' in method:
            model_path = model_gat_path if 'gat' in method else model_mlp_path
            actor_critic = MacroPolicy(env.get_env_meta()).to(device)
            actor_critic.load_state_dict(torch.load(model_path, map_location=device))
        
        metrics = run_evaluation(env, actor_critic, num_tasks=2000, method='rl' if '1m' in method else 'benchmark')
        results[method] = metrics
        print(f"    Succ: {metrics['scheduling_success_rate']*100:.2f}% | Max Node Util: {metrics['max_node_util']*100:.1f}%")

    with open(os.path.join(base_dir, "analysis/cascading_failure_results.json"), 'w') as f:
        json.dump(results, f, indent=2)
    print("\nCascading Failure Audit Completed.")

if __name__ == "__main__":
    main()
