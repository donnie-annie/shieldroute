import os
import torch
import numpy as np
import json
from net_env.cpn_env import CPNEnv, CPNTask
from policy_network.macro_model import MacroPolicy
import yaml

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
        if count % 500 == 0:
            print(f"  Progress: {count}/{num_tasks} tasks...")
    return env.get_metrics()

def run_sp_baseline(env, num_tasks=5000):
    env.reset()
    count = 0
    while count < num_tasks:
        env.reset_task()
        done = False
        while not done:
            obs, reward, done, info = env.step(-1) 
        count += 1
        if count % 500 == 0:
            print(f"  Progress (SP): {count}/{num_tasks} tasks...")
    return env.get_metrics()

def main():
    # 1. Load Configs
    with open('shieldroute/configs/cpn_task.yaml', 'r') as f:
        task_cfg = yaml.safe_load(f)
    with open('shieldroute/configs/cpn_train_fast.yaml', 'r') as f:
        env_cfg = yaml.safe_load(f)

    # Extreme Scaling Settings
    env_cfg['task_duration_scale'] = 30.0 
    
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
    results = {}

    for topo in topos:
        print(f"\n>>> AUDIT: {topo} (N=1000, Scale=30.0x) <<<")
        results[topo] = {}
        
        args.env_name = topo
        env = CPNEnv(args, task_cfg, env_cfg)
        env_meta = env.setup(topo)

        # --- GAT-2 (1M) Zero-Shot ---
        print("Evaluating GAT-2 (1M) Extreme Generalization...")
        os.environ['ABLATION_NO_GAT'] = '0'
        os.environ['ABLATION_GAT_LAYERS'] = '2'
        gat_policy = MacroPolicy(env_meta)
        gat_policy.load_state_dict(torch.load('shieldroute/model/marathon_1m/gat2/macro_policy.pth', map_location='cpu'))
        res_gat = run_eval(env, gat_policy)
        results[topo]['gat2_1m'] = res_gat
        print(f"GAT-2 Success Rate: {res_gat['scheduling_success_rate']*100:.2f}%")

        # --- MLP (1M) Zero-Shot ---
        print("Evaluating MLP (1M) Extreme Generalization...")
        os.environ['ABLATION_NO_GAT'] = '1'
        mlp_policy = MacroPolicy(env_meta)
        mlp_policy.load_state_dict(torch.load('shieldroute/model/marathon_1m/mlp/macro_policy.pth', map_location='cpu'))
        res_mlp = run_eval(env, mlp_policy)
        results[topo]['mlp_1m'] = res_mlp
        print(f"MLP Success Rate: {res_mlp['scheduling_success_rate']*100:.2f}%")

        # --- Shortest Path Baseline ---
        print("Evaluating Shortest Path Baseline...")
        res_sp = run_sp_baseline(env)
        results[topo]['sp_baseline'] = res_sp
        print(f"SP Success Rate: {res_sp['scheduling_success_rate']*100:.2f}%")

    with open('shieldroute/analysis/scaling_1000_results.json', 'w') as f:
        json.dump(results, f, indent=4)
    print("\n✅ Extreme Scaling Audit Complete. Results saved to shieldroute/analysis/scaling_1000_results.json")

if __name__ == "__main__":
    main()
