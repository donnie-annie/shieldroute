import os
import torch
import numpy as np
import yaml
import json
from macro.net_env.cpn_env import CPNEnv
from macro.policy_network.macro_model import MacroPolicy

def find_hotspot_scenario(env):
    """Finds a Transit node S connected to an Edge compute node E to act as a Flash Crowd source."""
    for n in range(env.node_num):
        if env.node_role[n] == 'edge':
            # Edge node E
            for neighbor in env.adj_list[n]:
                if env.node_role[neighbor] == 'transit':
                    # Transit neighbor S
                    return neighbor, n
    raise ValueError("No suitable hotspot scenario found in topology.")

def run_evaluation(env_base, args, task_cfg, train_cfg, model, arch, hotspot_src, hotspot_edge, num_tasks=500):
    # Re-initialize fresh env for this evaluation
    env = CPNEnv(args, task_cfg, train_cfg)
    env.setup('Waxman_MEC_150')
    env.reset()
    
    # We will bombard hotspot_src with heavy compute tasks
    total_metrics = {
        'num_tasks': 0,
        'num_success': 0,
        'imbalance': []
    }
    
    # Override task generation strictly:
    # All tasks arrive consecutively at time intervals of 5ms (heavy flood).
    # All tasks require 15 compute units each. Since Edge has 50, ~4 tasks will fill it.
    
    time_cursor = 0.0
    for i in range(num_tasks):
        # Time progression
        time_cursor += 3.0  # 3ms apart
        env._release_finished_tasks(time_cursor)
        env.current_time = float(time_cursor)
        
        task = env._generate_task()
        task.task_id = i
        task.src = hotspot_src
        task.arrival_time = env.current_time

        # Heavy data size but manageable compute to naturally congest the node
        task.data_size = 5000.0   
        task.bandwidth_demand = 500.0
        task.min_compute = 1.0 # Fits in Edge Node (total 5)
        task.deadline = 200.0  # Tight deadline to force drops if delayed
        
        task.path = [hotspot_src]
        task.visited_mask = [0.0] * env.node_num
        task.visited_mask[hotspot_src] = 1.0
        
        env.current_task = task
        env.current_node = hotspot_src
        
        obs = env._build_obs(task, hotspot_src)
        
        done = False
        step_idx = 0
        path_chosen = []
        while not done:
            with torch.no_grad():
                _, action, _ = model.act(obs, deterministic=True)
            candidate = obs['candidate_nodes'].tolist()[action.item()]
            path_chosen.append(candidate)
            obs, reward, done, info = env.step(action.item())
            step_idx += 1
            
            if done:
                if i < 10:
                    print(f"[{arch}] Task {i} path: {[hotspot_src] + path_chosen}, Success: {info.get('success')}, Reason: {info.get('fail_reason')}")
                elif i >= 50 and i < 60:
                    print(f"[{arch}] Task {i} path: {[hotspot_src] + path_chosen}, Success: {info.get('success')}, Reason: {info.get('fail_reason')}")

        total_metrics['num_tasks'] += 1
        if info.get('success', False):
            total_metrics['num_success'] += 1
        total_metrics['imbalance'].append(env.metrics['load_imbalance'])
        
    return {
        'sr': total_metrics['num_success'] / total_metrics['num_tasks'] if total_metrics['num_tasks'] > 0 else 0,
        'avg_imbalance': float(np.mean(total_metrics['imbalance']))
    }

def main():
    print("Initializing environments and models...")
    with open('shieldroute/configs/cpn_train_fast.yaml', 'r') as f:
        train_cfg = yaml.safe_load(f)
    with open('shieldroute/configs/cpn_task.yaml', 'r') as f:
        task_cfg = yaml.safe_load(f)

    # Turn down default scaling as we manually orchestrate the burst
    train_cfg['task_duration_scale'] = 1.0 

    class DummyArgs:
        def __init__(self):
            self.task_seed = 42
            self.task_duration_scale = 1.0
            self.benchmark_mode = 'none'
            self.auto_generate_compute = False

    args = DummyArgs()
    train_cfg['topology'] = 'Waxman_MEC_150'
    env_probe = CPNEnv(args, task_cfg, train_cfg)
    env_meta = env_probe.setup('Waxman_MEC_150')
    env_meta['task_feat_dim'] = 7
    
    # 1. Discover Trap Coordinates
    hotspot_src, hotspot_edge = find_hotspot_scenario(env_probe)
    print(f"Dynamic Trap identified: Transit Source Node {hotspot_src} -> Edge Compute {hotspot_edge}")

    # 2. Load Models
    model_gat = MacroPolicy(env_meta)
    os.environ['ABLATION_NO_GAT'] = '0'
    model_gat.load_state_dict(torch.load('shieldroute/model/marathon_1m/gat2/macro_policy.pth', map_location='cpu'))
    model_gat.eval()

    os.environ['ABLATION_NO_GAT'] = '1'
    model_mlp = MacroPolicy(env_meta)
    model_mlp.load_state_dict(torch.load('shieldroute/model/marathon_1m/mlp/macro_policy.pth', map_location='cpu'))
    model_mlp.eval()

    # 3. Simulate Burst Load
    results = {'Dynamic_Trap_Waxman_150': {}}
    print("\n--- Running Dynamic Hotspot Audit ---")
    
    for arch_name, model in [('GAT-2', model_gat), ('MLP', model_mlp)]:
        print(f"\nEvaluating Architecture: {arch_name} ...")
        res = run_evaluation(env_probe, args, task_cfg, train_cfg, model, arch_name, hotspot_src, hotspot_edge, num_tasks=500)
        print(f"    SR={res['sr']:.4f}, Imbal={res['avg_imbalance']:.4f}")
        results['Dynamic_Trap_Waxman_150'][arch_name] = res

    with open('shieldroute/analysis/dynamic_trap_audit.json', 'w') as f:
        json.dump(results, f, indent=4)
        
    print("\nResults saved to shieldroute/analysis/dynamic_trap_audit.json")

if __name__ == '__main__':
    main()
