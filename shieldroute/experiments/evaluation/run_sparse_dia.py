import os
import subprocess
import json
import time

def run_cmd(cmd, env=None):
    print(f"Running: {cmd}")
    subprocess.run(cmd, shell=True, env=env, check=True)

def evaluate_model(model_name, benchmark_mode='none'):
    print(f"Evaluating {model_name}...")
    b_flag = f"--benchmark-mode {benchmark_mode}" if benchmark_mode != 'none' else f"--benchmark-mode none --model-load-path ./log/{model_name}/step_20000"
    
    cmd_rl = f"/Users/bin/miniforge3/envs/rl_env/bin/python main.py --scenario cpn_macro --mode test --env-name DialtelecomCz --task-config ./configs/cpn_task.yaml --train-config ./configs/cpn_train_fast.yaml --num-env-steps 5000 --task-seed 42 {b_flag} --save-metrics-json ./log/{model_name}/rl_metrics.json --no-cuda"
    run_cmd(cmd_rl)

def build_master_report():
    print("Building Dia Sparse Master Report...")
    B = './log'
    reports = []
    
    try:
        opt = json.load(open(f'{B}/dia_sparse_opt_model/rl_metrics.json'))
        reports.append(('Full OPT (Sparse, GAT)', opt))
    except: pass
    
    try:
        no_gat = json.load(open(f'{B}/dia_sparse_abl_gat_model/rl_metrics.json'))
        reports.append(('No-GAT (Sparse, MLP)', no_gat))
    except: pass
    
    try:
        rnd = json.load(open(f'{B}/dia_sparse_rnd_model/rl_metrics.json'))
        reports.append(('Random (Cheating)', rnd))
    except: pass
    
    try:
        sp = json.load(open(f'{B}/dia_sparse_sp_model/rl_metrics.json'))
        reports.append(('SP (Heuristic Baseline)', sp))
    except: pass

    out = '\n=== SPARSE-COMPUTE TOPOLOGY (DialtelecomCz) RESULTS ===\n'
    out += f'{"Variant":<25} {"Success%":>10} {"Compl(s)":>10} {"TX":>8} {"Compute":>10} {"Imbalance":>10}\n'
    for name, d in reports:
        out += f'{name:<25} {d["scheduling_success_rate"]*100:>9.1f}% {d["completion_time"]:>10.3f} {d["tx_delay"]:>8.3f} {d["compute_delay"]:>10.3f} {d["load_imbalance"]:>10.4f}\n'
    
    out += '\n=== PER-TYPE SUCCESS BREAKDOWN ===\n'
    for name, d in reports:
        cmt = d['by_type']['CMT']['success'] / max(d['by_type']['CMT']['count'], 1) * 100
        cit = d['by_type']['CIT']['success'] / max(d['by_type']['CIT']['count'], 1) * 100
        ht = d['by_type']['HT']['success'] / max(d['by_type']['HT']['count'], 1) * 100
        out += f'{name:<25} CMT: {cmt:>6.1f}% | CIT: {cit:>6.1f}% | HT: {ht:>6.1f}%\n'

    with open(f'{B}/Master_Sparse_Dia_Report.txt', 'w') as f:
        f.write(out)
    print("Dia Sparse Master report written successfully.")

if __name__ == '__main__':
    env_base = os.environ.copy()
    
    print("=== STARTING DIA BASELINE (RANDOM) ===")
    os.makedirs("./log/dia_sparse_rnd_model", exist_ok=True)
    evaluate_model('dia_sparse_rnd_model', benchmark_mode='random_node')

    print("=== STARTING DIA BASELINE (SP) ===")
    os.makedirs("./log/dia_sparse_sp_model", exist_ok=True)
    evaluate_model('dia_sparse_sp_model', benchmark_mode='sp_node')

    print("=== STARTING DIA SPARSE: FULL OPT (GAT) ===")
    run_cmd("/Users/bin/miniforge3/envs/rl_env/bin/python main.py --scenario cpn_macro --mode train --env-name DialtelecomCz --task-config ./configs/cpn_task.yaml --train-config ./configs/cpn_train_fast.yaml --num-env-steps 20000 --reward-log-interval 500 --log-dir ./log/dia_sparse_opt_train --model-save-path ./log/dia_sparse_opt_model --benchmark-mode none --no-cuda", env=env_base)
    evaluate_model('dia_sparse_opt_model')
    
    print("=== STARTING DIA SPARSE: NO GAT (MLP) ===")
    env_abl_gat = env_base.copy()
    env_abl_gat['ABLATION_NO_GAT'] = '1'
    run_cmd("/Users/bin/miniforge3/envs/rl_env/bin/python main.py --scenario cpn_macro --mode train --env-name DialtelecomCz --task-config ./configs/cpn_task.yaml --train-config ./configs/cpn_train_fast.yaml --num-env-steps 20000 --reward-log-interval 500 --log-dir ./log/dia_sparse_abl_gat_train --model-save-path ./log/dia_sparse_abl_gat_model --benchmark-mode none --no-cuda", env=env_abl_gat)
    evaluate_model('dia_sparse_abl_gat_model')

    build_master_report()
    print("ALL DIA SPARSE ABLATIONS FINISHED")
