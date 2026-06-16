import os, time, sys, subprocess, json

def build_report():
    B='./log'
    try:
        rl=json.load(open(f'{B}/ctde_plan2_model/rl_metrics.json'))
        sp=json.load(open(f'{B}/ctde_plan2_model/sp_metrics.json'))
        rnd=json.load(open(f'{B}/ctde_plan2_model/random_metrics.json'))
    except Exception as e:
        return f"Error loading metrics: {e}"

    methods=['RL PLAN2(20K)','SP','Random']
    out = '\n=== COMPUTE REPULSIVE FORCE CTDE COMPARISON ===\n'
    out += f'{"Method":<20} {"Success%":>10} {"Compl(s)":>10} {"TX":>8} {"Compute":>10} {"Imbalance":>10}\n'
    for lb,d in zip(methods,[rl,sp,rnd]):
        out += f'{lb:<20} {d["scheduling_success_rate"]*100:>9.1f}% {d["completion_time"]:>10.3f} {d["tx_delay"]:>8.3f} {d["compute_delay"]:>10.3f} {d["load_imbalance"]:>10.4f}\n'
    
    out += '\nPer-type success:\n'
    for lb,d in zip(methods,[rl,sp,rnd]):
        cmt=d['by_type']['CMT']['success']/max(d['by_type']['CMT']['count'], 1)*100
        cit=d['by_type']['CIT']['success']/max(d['by_type']['CIT']['count'], 1)*100
        ht=d['by_type']['HT']['success']/max(d['by_type']['HT']['count'], 1)*100
        out += f'{lb:<20} cmt={cmt:>7.1f}% cit={cit:>7.1f}% ht={ht:>7.1f}%\n'
    return out

if __name__ == '__main__':
    pid = int(sys.argv[1])
    print(f"Waiting for PID {pid} to terminate...")
    while True:
        try:
            os.kill(pid, 0)
        except OSError:
            break
        time.sleep(10)

    print("Training finished! Triggering evaluation pipeline...")
    
    cmd_rl = "/Users/bin/miniforge3/envs/rl_env/bin/python main.py --scenario cpn_macro --mode test --env-name Abi --task-config ./configs/cpn_task.yaml --train-config ./configs/cpn_train_fast.yaml --num-env-steps 5000 --task-seed 42 --benchmark-mode none --model-load-path ./log/ctde_plan2_model/step_20000 --save-metrics-json ./log/ctde_plan2_model/rl_metrics.json --no-cuda"
    cmd_rnd = "/Users/bin/miniforge3/envs/rl_env/bin/python main.py --scenario cpn_macro --mode test --env-name Abi --task-config ./configs/cpn_task.yaml --train-config ./configs/cpn_train_fast.yaml --num-env-steps 5000 --task-seed 42 --benchmark-mode random_node --save-metrics-json ./log/ctde_plan2_model/random_metrics.json --no-cuda"
    cmd_sp = "/Users/bin/miniforge3/envs/rl_env/bin/python main.py --scenario cpn_macro --mode test --env-name Abi --task-config ./configs/cpn_task.yaml --train-config ./configs/cpn_train_fast.yaml --num-env-steps 5000 --task-seed 42 --benchmark-mode sp_node --save-metrics-json ./log/ctde_plan2_model/sp_metrics.json --no-cuda"
    
    subprocess.run(cmd_rl, shell=True)
    subprocess.run(cmd_rnd, shell=True)
    subprocess.run(cmd_sp, shell=True)
    
    print("Evaluations completed. Generating report...")
    report = build_report()
    os.makedirs('./log/ctde_plan2_model', exist_ok=True)
    open('./log/ctde_plan2_model/final_report.txt', 'w').write(report)
    print("Report written to ./log/ctde_plan2_model/final_report.txt")
