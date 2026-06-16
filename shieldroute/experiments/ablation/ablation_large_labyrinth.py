import os
import torch
import numpy as np
import yaml
import json
from macro.net_env.cpn_env import CPNEnv
from macro.policy_network.macro_model import MacroPolicy

def get_env_with_topology(args, task_cfg, train_cfg, topo_name):
    # Recreate the environment.
    env = CPNEnv(args, task_cfg, train_cfg)
    env_meta = env.setup(topo_name)
    return env, env_meta

def run_large_labyrinth(args, task_cfg, train_cfg, model_gat, model_mlp, num_tasks=1000):
    print("\n--- Massive Labyrinth Showdown (分层星际迷宫 200节点) ---")
    
    # We must register the topology in env
    from macro.net_env.cpn_env import TOPO_ALIASES
    TOPO_ALIASES['Labyrinth_MEC_200'] = 'Labyrinth_MEC_200'

    results = {}
    
    for arch_name, model in [('GAT-2', model_gat), ('MLP', model_mlp)]:
        env, _ = get_env_with_topology(args, task_cfg, train_cfg, 'Labyrinth_MEC_200')
        env.reset()
        
        total_metrics = {
            'num_tasks': 0,
            'num_success': 0,
            'imbalance': []
        }
        
        time_cursor = 0.0
        for i in range(num_tasks):
            # Dense task generation
            time_cursor += 1.0  # 1ms apart
            env._release_finished_tasks(time_cursor)
            env.current_time = float(time_cursor)
            
            task = env._generate_task()
            task.task_id = i
            task.arrival_time = env.current_time
            
            # Anchor tasks in the core backbone (Nodes 0~49)
            # We cluster tasks randomly in the 50 Source Transit Nodes.
            task.src = env.task_rng.randint(0, 49)
            
            task.data_size = 50.0   
            task.bandwidth_demand = 5.0
            task.compute_workload = 150.0  # Takes a long time (~25ms) to clear
            task.min_compute = 6.0  # Max capacity is 10.0. So ONLY 1 task can run at a time!
            task.deadline = 100.0   # Strict deadline
            
            task.path = [task.src]
            task.visited_mask = [0.0] * env.node_num
            task.visited_mask[task.src] = 1.0
            
            env.current_task = task
            env.current_node = task.src
            
            obs = env._build_obs(task, task.src)
            
            done = False
            step_count = 0
            while not done and step_count < 25: # Prevent infinite loops
                with torch.no_grad():
                    _, action, _ = model.act(obs, deterministic=True)
                obs, reward, done, info = env.step(action.item())
                step_count += 1
                
            if i == 0:
                print(f"  [{arch_name}] Task 0 Path: {' -> '.join(map(str, env.current_task.path))} | Success: {info.get('success', False)} | Steps: {step_count}")

                
            total_metrics['num_tasks'] += 1
            if info.get('success', False):
                total_metrics['num_success'] += 1
            total_metrics['imbalance'].append(env.metrics['load_imbalance'])
            
            if i % 200 == 0 and i > 0:
                sr = total_metrics['num_success'] / total_metrics['num_tasks']
                print(f"  [{arch_name}] Tasks {i}: SR={sr:.4f}")
                
        final_sr = total_metrics['num_success'] / total_metrics['num_tasks']
        final_imbal = float(np.mean(total_metrics['imbalance']))
        print(f"[{arch_name} FINAL] SR={final_sr:.4f}, Imbal={final_imbal:.4f}\n")
        results[arch_name] = {'sr': final_sr, 'avg_imbalance': final_imbal}
        
    return results

def main():
    print("Initializing components for Labyrinth Showdown...")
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
    
    from macro.net_env.cpn_env import TOPO_ALIASES
    TOPO_ALIASES['Labyrinth_MEC_200'] = 'Labyrinth_MEC_200'
    train_cfg['topology'] = 'Labyrinth_MEC_200'
    env_probe, env_meta = get_env_with_topology(args, task_cfg, train_cfg, 'Labyrinth_MEC_200')
    env_meta['task_feat_dim'] = 7
    
    print("Loading models (1M Steps)...")
    model_gat = MacroPolicy(env_meta)
    os.environ['ABLATION_NO_GAT'] = '0'
    model_gat.load_state_dict(torch.load('shieldroute/model/marathon_1m/gat2/macro_policy.pth', map_location='cpu'))
    model_gat.eval()

    os.environ['ABLATION_NO_GAT'] = '1'
    model_mlp = MacroPolicy(env_meta)
    model_mlp.load_state_dict(torch.load('shieldroute/model/marathon_1m/mlp/macro_policy.pth', map_location='cpu'))
    model_mlp.eval()

    full_results = {}
    full_results['Labyrinth_200'] = run_large_labyrinth(args, task_cfg, train_cfg, model_gat, model_mlp, num_tasks=1000)

    with open('shieldroute/analysis/labyrinth_200_audit.json', 'w') as f:
        json.dump(full_results, f, indent=4)
        
    print("Results saved to shieldroute/analysis/labyrinth_200_audit.json")

if __name__ == '__main__':
    main()
