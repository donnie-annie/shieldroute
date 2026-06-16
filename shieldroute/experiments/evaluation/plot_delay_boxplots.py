import os
import torch
import numpy as np
import yaml
import json
import matplotlib.pyplot as plt

from macro.net_env.cpn_env import CPNEnv
from macro.policy_network.macro_model import MacroPolicy

def get_env_with_topology(args, task_cfg, train_cfg, topo_name):
    env = CPNEnv(args, task_cfg, train_cfg)
    env_meta = env.setup(topo_name)
    return env, env_meta

def collect_task_delays(args, task_cfg, train_cfg, model, arch_name, num_tasks=1000):
    print(f"\n--- Collecting delays for {arch_name} ---")
    
    env, _ = get_env_with_topology(args, task_cfg, train_cfg, 'Waxman_MEC_150')
    env.reset()
    
    # Structure: {task_type: [delay1, delay2, ...]}
    tx_delays = {'CMT': [], 'CIT': [], 'HT': []}
    comp_delays = {'CMT': [], 'CIT': [], 'HT': []}
    total_delays = {'CMT': [], 'CIT': [], 'HT': []}
    
    time_cursor = 0.0
    for i in range(num_tasks):
        time_cursor += 1.0  
        env._release_finished_tasks(time_cursor)
        env.current_time = float(time_cursor)
        
        task = env._generate_task()
        task.task_id = i
        task.arrival_time = env.current_time
        task.path = [task.src]
        task.visited_mask = [0.0] * env.node_num
        task.visited_mask[task.src] = 1.0
        
        env.current_task = task
        env.current_node = task.src
        
        obs = env._build_obs(task, task.src)
        
        done = False
        step_count = 0
        while not done and step_count < 20: 
            with torch.no_grad():
                _, action, _ = model.act(obs, deterministic=True)
            obs, reward, done, info = env.step(action.item())
            step_count += 1
            
        if info.get('success', False):
            t_type = task.task_type
            tx_delays[t_type].append(info['tx_delay'])
            comp_delays[t_type].append(info['comp_delay'])
            total_delays[t_type].append(info['completion_time'])
            
        if (i+1) % 500 == 0:
            print(f"  [{arch_name}] Tasks {i+1} processed.")
            
    return tx_delays, comp_delays, total_delays

def main():
    print("Initializing components for boxplots...")
    with open('shieldroute/configs/cpn_train_fast.yaml', 'r') as f:
        train_cfg = yaml.safe_load(f)
    with open('shieldroute/configs/cpn_task.yaml', 'r') as f:
        task_cfg = yaml.safe_load(f)

    train_cfg['task_duration_scale'] = 10.0 

    class DummyArgs:
        def __init__(self):
            self.task_seed = 42
            self.task_duration_scale = 10.0
            self.benchmark_mode = 'none'
            self.auto_generate_compute = False

    args = DummyArgs()
    
    train_cfg['topology'] = 'Waxman_MEC_150'
    env_probe, env_meta = get_env_with_topology(args, task_cfg, train_cfg, 'Waxman_MEC_150')
    env_meta['task_feat_dim'] = 7
    
    print("Loading Waxman pretrained models (1M Steps)...")
    
    os.environ['ABLATION_NO_GAT'] = '0'
    model_gat = MacroPolicy(env_meta)
    model_gat.load_state_dict(torch.load('shieldroute/model/marathon_1m/gat2/macro_policy.pth', map_location='cpu'))
    model_gat.eval()

    os.environ['ABLATION_NO_GAT'] = '1'
    model_mlp = MacroPolicy(env_meta)
    model_mlp.load_state_dict(torch.load('shieldroute/model/marathon_1m/mlp/macro_policy.pth', map_location='cpu'))
    model_mlp.eval()

    # Collect tasks
    gat_tx, gat_comp, gat_total = collect_task_delays(args, task_cfg, train_cfg, model_gat, 'GAT-2', num_tasks=1000)
    mlp_tx, mlp_comp, mlp_total = collect_task_delays(args, task_cfg, train_cfg, model_mlp, 'MLP', num_tasks=1000)

    task_types = ['CMT', 'CIT', 'HT']
    metrics_names = ['Transmit Delay (ms)', 'Compute Delay (ms)', 'Total Completion Time (ms)']
    all_metrics_gat = [gat_tx, gat_comp, gat_total]
    all_metrics_mlp = [mlp_tx, mlp_comp, mlp_total]

    # Plotting
    plt.figure(figsize=(18, 7), facecolor='#1e1e1e')
    
    for i, m_name in enumerate(metrics_names):
        ax = plt.subplot(1, 3, i + 1)
        ax.set_facecolor('#1e1e1e')
        
        # Prepare data for boxplot
        data_to_plot = []
        labels = []
        positions = []
        
        # GAT-2 vs MLP side by side for each type
        for idx, t_type in enumerate(task_types):
            data_to_plot.append(all_metrics_gat[i][t_type])
            data_to_plot.append(all_metrics_mlp[i][t_type])
            labels.append(f"{t_type}\nGAT")
            labels.append(f"{t_type}\nMLP")
            positions.extend([idx * 3, idx * 3 + 1])

        bp = ax.boxplot(data_to_plot, positions=positions, patch_artist=True, widths=0.6)
        
        # Style colors
        colors = ['#00ffcc', '#ff9900'] * len(task_types)
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.8)
            
        for median in bp['medians']:
            median.set(color='white', linewidth=2)
            
        ax.set_title(m_name, color='white', fontsize=14, pad=15)
        ax.set_xticks([idx * 3 + 0.5 for idx in range(len(task_types))])
        ax.set_xticklabels(task_types, color='white', fontsize=12)
        ax.tick_params(colors='white')
        ax.grid(True, linestyle=':', color='#444444', alpha=0.5)
        
        for spine in ax.spines.values():
            spine.set_color('#555555')

    # Legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='#00ffcc', lw=4, label='GAT-2'),
        Line2D([0], [0], color='#ff9900', lw=4, label='MLP')
    ]
    plt.legend(handles=legend_elements, loc='upper right', facecolor='#2d2d2d', edgecolor='#444444', labelcolor='white')

    plt.suptitle('Multi-Metric Latency Comparison: GAT-2 vs. MLP by Task Type', color='white', fontsize=18, y=1.02)
    plt.tight_layout()
    
    os.makedirs('shieldroute/analysis', exist_ok=True)
    out_path = 'shieldroute/analysis/delay_boxplots_by_type.png'
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"\n✅ Boxplots generated and saved to {out_path}")

if __name__ == '__main__':
    main()
