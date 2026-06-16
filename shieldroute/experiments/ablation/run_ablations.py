import os
import subprocess
import json
import time

def run_cmd(cmd, env=None):
    print(f"Running: {cmd}")
    subprocess.run(cmd, shell=True, env=env, check=True)

def evaluate_model(model_name):
    print(f"Evaluating {model_name}...")
    cmd_rl = f"/Users/bin/miniforge3/envs/rl_env/bin/python main.py --scenario cpn_macro --mode test --env-name Abi --task-config ./configs/cpn_task.yaml --train-config ./configs/cpn_train_fast.yaml --num-env-steps 5000 --task-seed 42 --benchmark-mode none --model-load-path ./log/{model_name}/step_20000 --save-metrics-json ./log/{model_name}/rl_metrics.json --no-cuda"
    run_cmd(cmd_rl)

def build_master_report():
    print("Building Master Report...")
    B = './log'
    reports = []
    
    # 1. Full OPT (Plan 2)
    try:
        opt = json.load(open(f'{B}/ctde_plan2_model/rl_metrics.json'))
        reports.append(('Full OPT (Baseline)', opt))
    except: pass
    
    # 2. No Repulsive (Plan 1)
    try:
        no_rep = json.load(open(f'{B}/ctde_plan1_model/rl_metrics.json'))
        reports.append(('No-Repulsive Ablation', no_rep))
    except: pass
    
    # 3. No Task Aware
    try:
        no_task = json.load(open(f'{B}/ctde_abl_step_model/rl_metrics.json'))
        reports.append(('No-Task-Aware Ablation', no_task))
    except: pass
    
    # 4. No GAT
    try:
        no_gat = json.load(open(f'{B}/ctde_abl_gat_model/rl_metrics.json'))
        reports.append(('No-GAT Ablation', no_gat))
    except: pass
    
    # 5. Random
    try:
        rnd = json.load(open(f'{B}/ctde_plan2_model/random_metrics.json'))
        reports.append(('Random (Cheating)', rnd))
    except: pass

    out = '\n=== MASTER ABLATION STUDY RESULTS ===\n'
    out += f'{"Variant":<25} {"Success%":>10} {"Compl(s)":>10} {"TX":>8} {"Compute":>10} {"Imbalance":>10}\n'
    for name, d in reports:
        out += f'{name:<25} {d["scheduling_success_rate"]*100:>9.1f}% {d["completion_time"]:>10.3f} {d["tx_delay"]:>8.3f} {d["compute_delay"]:>10.3f} {d["load_imbalance"]:>10.4f}\n'
    
    out += '\n=== PER-TYPE SUCCESS BREAKDOWN ===\n'
    for name, d in reports:
        cmt = d['by_type']['CMT']['success'] / max(d['by_type']['CMT']['count'], 1) * 100
        cit = d['by_type']['CIT']['success'] / max(d['by_type']['CIT']['count'], 1) * 100
        ht = d['by_type']['HT']['success'] / max(d['by_type']['HT']['count'], 1) * 100
        out += f'{name:<25} CMT: {cmt:>6.1f}% | CIT: {cit:>6.1f}% | HT: {ht:>6.1f}%\n'

    with open(f'{B}/Master_Ablation_Report.txt', 'w') as f:
        f.write(out)
    print("Master report written successfully.")

if __name__ == '__main__':
    # Setup environment base
    env_base = os.environ.copy()
    
    print("=== STARTING ABLATION 2: NO TASK AWARE ===")
    env_abl_step = env_base.copy()
    env_abl_step['ABLATION_NO_TASK_AWARE'] = '1'
    run_cmd("/Users/bin/miniforge3/envs/rl_env/bin/python main.py --scenario cpn_macro --mode train --env-name Abi --task-config ./configs/cpn_task.yaml --train-config ./configs/cpn_train_fast.yaml --num-env-steps 20000 --reward-log-interval 500 --log-dir ./log/ctde_abl_step_train --model-save-path ./log/ctde_abl_step_model --benchmark-mode none --no-cuda", env=env_abl_step)
    evaluate_model('ctde_abl_step_model')
    
    print("=== STARTING ABLATION 3: NO GAT ===")
    env_abl_gat = env_base.copy()
    env_abl_gat['ABLATION_NO_GAT'] = '1'
    run_cmd("/Users/bin/miniforge3/envs/rl_env/bin/python main.py --scenario cpn_macro --mode train --env-name Abi --task-config ./configs/cpn_task.yaml --train-config ./configs/cpn_train_fast.yaml --num-env-steps 20000 --reward-log-interval 500 --log-dir ./log/ctde_abl_gat_train --model-save-path ./log/ctde_abl_gat_model --benchmark-mode none --no-cuda", env=env_abl_gat)
    evaluate_model('ctde_abl_gat_model')
    
    build_master_report()
    print("ALL ABLATIONS FINISHED")
