import os
import subprocess
import json
import time

def run_cmd(cmd, env=None):
    print(f"Running: {cmd}")
    subprocess.run(cmd, shell=True, env=env, check=True)

def evaluate_model(model_name, benchmark_mode='none'):
    print(f"Evaluating {model_name}...")
    b_flag = f"--benchmark-mode {benchmark_mode}" if benchmark_mode != 'none' else f"--benchmark-mode none --model-load-path ./log/{model_name}/step_25000"
    
    cmd_rl = f"/Users/bin/miniforge3/envs/rl_env/bin/python main.py --scenario cpn_macro --mode test --env-name Waxman_MEC_150 --task-config ./configs/cpn_task.yaml --train-config ./configs/cpn_train_fast.yaml --num-env-steps 5000 --task-seed 42 {b_flag} --save-metrics-json ./log/{model_name}/rl_metrics.json --no-cuda"
    run_cmd(cmd_rl)

def build_master_report():
    print("Building Waxman Master Report...")
    B = './log'
    reports = []
    
    for label, folder in [('Full OPT (GAT)', 'wax_opt_model'), ('No-GAT (MLP)', 'wax_abl_gat_model'), ('Random Baseline', 'wax_rnd_model'), ('SP Baseline', 'wax_sp_model')]:
        try:
            d = json.load(open(f'{B}/{folder}/rl_metrics.json'))
            reports.append((label, d))
        except: pass

    out = '\n=== WAXMAN-MEC TOPOLOGY (150 Nodes) RESULTS ===\n'
    out += f'{"Variant":<25} {"Success%":>10} {"Compl(s)":>10} {"TX":>8} {"Compute":>10} {"Imbalance":>10}\n'
    for name, d in reports:
        out += f'{name:<25} {d["scheduling_success_rate"]*100:>9.1f}% {d["completion_time"]:>10.3f} {d["tx_delay"]:>8.3f} {d["compute_delay"]:>10.3f} {d["load_imbalance"]:>10.4f}\n'
    
    out += '\n=== PER-TYPE SUCCESS BREAKDOWN ===\n'
    for name, d in reports:
        cmt = d['by_type']['CMT']['success'] / max(d['by_type']['CMT']['count'], 1) * 100
        cit = d['by_type']['CIT']['success'] / max(d['by_type']['CIT']['count'], 1) * 100
        ht = d['by_type']['HT']['success'] / max(d['by_type']['HT']['count'], 1) * 100
        out += f'{name:<25} CMT: {cmt:>6.1f}% | CIT: {cit:>6.1f}% | HT: {ht:>6.1f}%\n'

    with open(f'{B}/Master_Waxman_MEC_Report.txt', 'w') as f:
        f.write(out)
    print(out)

if __name__ == '__main__':
    env_base = os.environ.copy()
    
    print("=== STARTING BASELINES ===")
    os.makedirs("./log/wax_rnd_model", exist_ok=True)
    try: evaluate_model('wax_rnd_model', benchmark_mode='random_node')
    except: pass
    os.makedirs("./log/wax_sp_model", exist_ok=True)
    try: evaluate_model('wax_sp_model', benchmark_mode='sp_node')
    except: pass

    print("=== WAXMAN OPT (GAT) ===")
    run_cmd("/Users/bin/miniforge3/envs/rl_env/bin/python main.py --scenario cpn_macro --mode train --env-name Waxman_MEC_150 --task-config ./configs/cpn_task.yaml --train-config ./configs/cpn_train_fast.yaml --num-env-steps 25000 --reward-log-interval 500 --log-dir ./log/wax_opt_train --model-save-path ./log/wax_opt_model --benchmark-mode none --no-cuda", env=env_base)
    evaluate_model('wax_opt_model')
    
    print("=== WAXMAN MLP (NO GAT) ===")
    env_abl_gat = env_base.copy()
    env_abl_gat['ABLATION_NO_GAT'] = '1'
    run_cmd("/Users/bin/miniforge3/envs/rl_env/bin/python main.py --scenario cpn_macro --mode train --env-name Waxman_MEC_150 --task-config ./configs/cpn_task.yaml --train-config ./configs/cpn_train_fast.yaml --num-env-steps 25000 --reward-log-interval 500 --log-dir ./log/wax_abl_gat_train --model-save-path ./log/wax_abl_gat_model --benchmark-mode none --no-cuda", env=env_abl_gat)
    evaluate_model('wax_abl_gat_model')

    build_master_report()
