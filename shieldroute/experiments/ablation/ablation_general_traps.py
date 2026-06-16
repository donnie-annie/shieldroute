import os
import torch
import numpy as np
import yaml
import json
import networkx as nx
import copy
import random
from macro.net_env.cpn_env import CPNEnv
from macro.policy_network.macro_model import MacroPolicy

def get_env_with_topology(args, task_cfg, train_cfg, topo_name):
    # Recreate the environment.
    env = CPNEnv(args, task_cfg, train_cfg)
    env_meta = env.setup(topo_name)
    return env, env_meta

def evaluate_scenario(env, model, num_tasks, scenario_idx, hotspot_src=0, hotspot_edge=1, degradation_step=100):
    env.reset()
    total_metrics = {
        'num_tasks': 0,
        'num_success': 0,
        'imbalance': []
    }
    
    time_cursor = 0.0
    for i in range(num_tasks):
        time_cursor += 3.0  # 3ms apart representing high load burst
        env._release_finished_tasks(time_cursor)
        env.current_time = float(time_cursor)
        
        # Base task generation
        task = env._generate_task()
        task.task_id = i
        task.arrival_time = env.current_time
        
        task.path = [task.src]
        task.visited_mask = [0.0] * env.node_num
        task.visited_mask[task.src] = 1.0
        
        # Scenario 1: Flash Crowds overrides.
        if scenario_idx == 1:
            task.src = hotspot_src
            # Natural burst to congest edge: Data fits bandwidth, compute fits available but jams after 5 tasks
            task.data_size = 300.0   
            task.bandwidth_demand = 30.0  # Link is 100~500 so this fits easily without dropping
            task.min_compute = 1.0        # Edge holds 5.0 compute
            task.deadline = 200.0
            task.path = [hotspot_src]
            task.visited_mask = [0.0] * env.node_num
            task.visited_mask[hotspot_src] = 1.0
        
        # Scenario 2: Dynamic Degradation trigger (at step X)
        if scenario_idx == 2 and i == degradation_step:
            # We pick the source node of the FIRST task as the target if no fixed hotspot.
            # Here we actually just degrade a central node randomly mapped to `hotspot_edge`.
            for neighbor in env.adj_list[hotspot_edge]:
                # We don't drop bandwidth to 0, which fails instantly, but we delay it severely
                env.link_delay[hotspot_edge, neighbor] = 200.0 
                env.link_avail_bw[hotspot_edge, neighbor] = 5.0
            print("    >>> DYNAMIC EVENT: Core Node Degraded! <<<")

        env.current_task = task
        env.current_node = task.src
        
        obs = env._build_obs(task, task.src)
        
        done = False
        while not done:
            with torch.no_grad():
                _, action, _ = model.act(obs, deterministic=True)
            candidate = obs['candidate_nodes'].tolist()[action.item()]
            obs, reward, done, info = env.step(action.item())
            
        total_metrics['num_tasks'] += 1
        if info.get('success', False):
            total_metrics['num_success'] += 1
        total_metrics['imbalance'].append(env.metrics['load_imbalance'])
        
    return {
        'sr': total_metrics['num_success'] / total_metrics['num_tasks'] if total_metrics['num_tasks'] > 0 else 0,
        'avg_imbalance': float(np.mean(total_metrics['imbalance']))
    }

def run_flash_crowds(env_probe, args, task_cfg, train_cfg, model_gat, model_mlp):
    print("\n--- Scenario 1: Flash Crowds (潮汐热点) ---")
    # Find Edge node connected to Transit
    hotspot_src, hotspot_edge = None, None
    for n in range(env_probe.node_num):
        if env_probe.node_role[n] == 'edge':
            for neighbor in env_probe.adj_list[n]:
                if env_probe.node_role[neighbor] == 'transit':
                    hotspot_src, hotspot_edge = neighbor, n
                    break
        if hotspot_src is not None: break

    results = {}
    for arch_name, model in [('GAT-2', model_gat), ('MLP', model_mlp)]:
        env, _ = get_env_with_topology(args, task_cfg, train_cfg, 'Waxman_MEC_150')
        res = evaluate_scenario(env, model, 300, scenario_idx=1, hotspot_src=hotspot_src, hotspot_edge=hotspot_edge)
        print(f"  {arch_name}: SR={res['sr']:.4f}, Imbal={res['avg_imbalance']:.4f}")
        results[arch_name] = res
    return results

def run_link_degradation(env_probe, args, task_cfg, train_cfg, model_gat, model_mlp):
    print("\n--- Scenario 2: Catastrophic Link Degradation (核心光衰) ---")
    # Find a high degree Transit node 
    degrees = [(idx, len(env_probe.adj_list[idx])) for idx in range(env_probe.node_num) if env_probe.node_role[idx]=='transit']
    degrees.sort(key=lambda x: x[1], reverse=True)
    core_hub = degrees[0][0]

    results = {}
    for arch_name, model in [('GAT-2', model_gat), ('MLP', model_mlp)]:
        env, _ = get_env_with_topology(args, task_cfg, train_cfg, 'Waxman_MEC_150')
        res = evaluate_scenario(env, model, 300, scenario_idx=2, hotspot_edge=core_hub, degradation_step=100)
        print(f"  {arch_name}: SR={res['sr']:.4f}, Imbal={res['avg_imbalance']:.4f}")
        results[arch_name] = res
    return results

def run_sparsification(args, task_cfg, train_cfg, model_gat, model_mlp):
    print("\n--- Scenario 3: Sparsification (退化稀疏断头路) ---")
    
    env_probe, _ = get_env_with_topology(args, task_cfg, train_cfg, 'Waxman_MEC_150')
    
    # Generate MST and add 15% random edges
    G = nx.Graph()
    for u in range(env_probe.node_num):
        G.add_node(u)
        for v in env_probe.adj_list[u]:
            if u < v: G.add_edge(u, v, weight=env_probe.link_delay[u,v])
            
    mst = nx.minimum_spanning_tree(G)
    num_edges_to_add = int(0.15 * len(G.edges()))
    all_edges = list(G.edges())
    random.seed(42)
    random.shuffle(all_edges)
    
    added = 0
    for u, v in all_edges:
        if not mst.has_edge(u, v):
            mst.add_edge(u, v, weight=env_probe.link_delay[u,v])
            added += 1
            if added >= num_edges_to_add:
                break

    # Save to a new topology
    os.makedirs('topology/Waxman_Sparsified_150', exist_ok=True)
    with open('topology/Waxman_Sparsified_150/Topology.txt', 'w') as f:
        f.write(f'{env_probe.node_num} {mst.number_of_edges()}\n')
        for u, v in mst.edges():
            delay = env_probe.link_delay[u,v]
            bw = env_probe.link_capacity[u,v]
            f.write(f'{u+1} {v+1} {delay:.2f} {bw:.2f} 0.0\n')
            
    import shutil
    shutil.copy('topology/Waxman_MEC_150/Compute.txt', 'topology/Waxman_Sparsified_150/Compute.txt')

    # Register topology manually before env setup
    from macro.net_env.cpn_env import TOPO_ALIASES
    if 'Waxman_Sparsified_150' not in TOPO_ALIASES:
        TOPO_ALIASES['Waxman_Sparsified_150'] = 'Waxman_Sparsified_150'

    results = {}
    for arch_name, model in [('GAT-2', model_gat), ('MLP', model_mlp)]:
        env, _ = get_env_with_topology(args, task_cfg, train_cfg, 'Waxman_Sparsified_150')
        res = evaluate_scenario(env, model, 300, scenario_idx=3)
        print(f"  {arch_name}: SR={res['sr']:.4f}, Imbal={res['avg_imbalance']:.4f}")
        results[arch_name] = res
    return results

def main():
    print("Initializing components...")
    with open('shieldroute/configs/cpn_train_fast.yaml', 'r') as f:
        train_cfg = yaml.safe_load(f)
    with open('shieldroute/configs/cpn_task.yaml', 'r') as f:
        task_cfg = yaml.safe_load(f)

    train_cfg['task_duration_scale'] = 1.0 

    class DummyArgs:
        def __init__(self):
            self.task_seed = 42
            self.task_duration_scale = 1.0
            self.benchmark_mode = 'none'
            self.auto_generate_compute = False

    args = DummyArgs()
    train_cfg['topology'] = 'Waxman_MEC_150'
    env_probe, env_meta = get_env_with_topology(args, task_cfg, train_cfg, 'Waxman_MEC_150')
    
    env_meta['task_feat_dim'] = 7
    
    model_gat = MacroPolicy(env_meta)
    os.environ['ABLATION_NO_GAT'] = '0'
    model_gat.load_state_dict(torch.load('shieldroute/model/marathon_1m/gat2/macro_policy.pth', map_location='cpu'))
    model_gat.eval()

    os.environ['ABLATION_NO_GAT'] = '1'
    model_mlp = MacroPolicy(env_meta)
    model_mlp.load_state_dict(torch.load('shieldroute/model/marathon_1m/mlp/macro_policy.pth', map_location='cpu'))
    model_mlp.eval()

    full_results = {}
    
    # 1. Flash Crowds
    full_results['Flash_Crowds'] = run_flash_crowds(env_probe, args, task_cfg, train_cfg, model_gat, model_mlp)
    
    # 2. Dynamic Degradation
    full_results['Link_Degradation'] = run_link_degradation(env_probe, args, task_cfg, train_cfg, model_gat, model_mlp)
    
    # 3. Sparsification
    full_results['Sparsification'] = run_sparsification(args, task_cfg, train_cfg, model_gat, model_mlp)

    with open('shieldroute/analysis/general_trap_audit.json', 'w') as f:
        json.dump(full_results, f, indent=4)
        
    print("\nResults saved to shieldroute/analysis/general_trap_audit.json")

if __name__ == '__main__':
    main()
