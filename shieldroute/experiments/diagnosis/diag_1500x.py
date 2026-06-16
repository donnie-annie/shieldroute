import os
import torch
import numpy as np
import json
from net_env.cpn_env import CPNEnv, CPNTask
from policy_network.macro_model import MacroPolicy
import yaml

def run_eval(env, policy, num_tasks=500):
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
        if count % 100 == 0:
            print(f"  Progress (1500x): {count}/{num_tasks} tasks...")
    
    metrics = env.get_metrics()
    return metrics

def main():
    with open('shieldroute/configs/cpn_task.yaml', 'r') as f:
        task_cfg = yaml.safe_load(f)
    with open('shieldroute/configs/cpn_train_fast.yaml', 'r') as f:
        env_cfg = yaml.safe_load(f)

    # 1500X EXTREME SETTINGS
    env_cfg['task_duration_scale'] = 1500.0 
    num_tasks = 500
    topos = ['Waxman_MEC_1000', 'BA_MEC_1000']
    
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
    results = {}

    for topo in topos:
        print(f"\n☢️ DIAGNOSING SATURATION: {topo} (N=1000, Scale=1500.0x) ☢️")
        args.env_name = topo
        env = CPNEnv(args, task_cfg, env_cfg)
        env_meta = env.setup(topo)

        # GAT-2 (1M)
        os.environ['ABLATION_NO_GAT'] = '0'
        os.environ['ABLATION_GAT_LAYERS'] = '2'
        gat_policy = MacroPolicy(env_meta)
        gat_policy.load_state_dict(torch.load('shieldroute/model/marathon_1m/gat2/macro_policy.pth', map_location='cpu'))
        res_gat = run_eval(env, gat_policy, num_tasks=num_tasks)
        results[topo] = res_gat
        print(f"{topo} Success @ 1500x: {res_gat['scheduling_success_rate']*100:.2f}%")

    with open('shieldroute/analysis/diag_1500x_results.json', 'w') as f:
        json.dump(results, f, indent=4)

if __name__ == "__main__":
    main()
