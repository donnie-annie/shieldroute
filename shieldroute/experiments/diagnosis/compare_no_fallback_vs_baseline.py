#!/usr/bin/env python3
import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
from typing import Dict, List


def run_cmd(cmd: List[str]) -> None:
    print('[cmd]', ' '.join(cmd))
    subprocess.run(cmd, check=True)


def eval_once(
    python_exe: str,
    main_py: str,
    env_name: str,
    task_config: str,
    train_config: str,
    num_env_steps: int,
    seed: int,
    out_json: str,
    benchmark_mode: str = 'none',
    model_load_path: str = None,
    compute_config: str = None,
    no_cuda: bool = True,
) -> Dict:
    cmd = [
        python_exe,
        main_py,
        '--scenario', 'cpn_macro',
        '--mode', 'test',
        '--env-name', env_name,
        '--task-config', task_config,
        '--train-config', train_config,
        '--num-env-steps', str(num_env_steps),
        '--task-seed', str(seed),
        '--benchmark-mode', benchmark_mode,
        '--save-metrics-json', out_json,
    ]
    if model_load_path:
        cmd.extend(['--model-load-path', model_load_path])
    if compute_config:
        cmd.extend(['--compute-config', compute_config])
    if no_cuda:
        cmd.append('--no-cuda')

    run_cmd(cmd)
    with open(out_json, 'r') as f:
        return json.load(f)


def train_once(
    python_exe: str,
    main_py: str,
    env_name: str,
    task_config: str,
    train_config: str,
    num_env_steps: int,
    model_save_path: str,
    log_dir: str,
    compute_config: str = None,
    no_cuda: bool = True,
    seed: int = 1,
    task_seed: int = 1,
) -> None:
    os.makedirs(model_save_path, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    cmd = [
        python_exe,
        main_py,
        '--scenario', 'cpn_macro',
        '--mode', 'train',
        '--env-name', env_name,
        '--task-config', task_config,
        '--train-config', train_config,
        '--num-env-steps', str(num_env_steps),
        '--model-save-path', model_save_path,
        '--log-dir', log_dir,
        '--seed', str(seed),
        '--task-seed', str(task_seed),
        '--benchmark-mode', 'none',
    ]
    if compute_config:
        cmd.extend(['--compute-config', compute_config])
    if no_cuda:
        cmd.append('--no-cuda')

    run_cmd(cmd)


def mean_std(vals: List[float]):
    if not vals:
        return 0.0, 0.0
    if len(vals) == 1:
        return float(vals[0]), 0.0
    return float(statistics.mean(vals)), float(statistics.pstdev(vals))


def summarize(name: str, metrics: List[Dict]) -> Dict:
    success_vals = [float(m.get('scheduling_success_rate', 0.0)) for m in metrics]
    completion_vals = [float(m.get('completion_time', 0.0)) for m in metrics]
    tx_vals = [float(m.get('tx_delay', 0.0)) for m in metrics]
    comp_vals = [float(m.get('compute_delay', 0.0)) for m in metrics]

    succ_mean, succ_std = mean_std(success_vals)
    completion_mean, completion_std = mean_std(completion_vals)
    tx_mean, tx_std = mean_std(tx_vals)
    comp_mean, comp_std = mean_std(comp_vals)

    return {
        'method': name,
        'num_runs': len(metrics),
        'success_rate_mean': succ_mean,
        'success_rate_std': succ_std,
        'completion_time_mean': completion_mean,
        'completion_time_std': completion_std,
        'tx_delay_mean': tx_mean,
        'tx_delay_std': tx_std,
        'compute_delay_mean': comp_mean,
        'compute_delay_std': comp_std,
    }


def main():
    parser = argparse.ArgumentParser(description='Train/evaluate no-fallback RL and compare against baselines.')
    parser.add_argument('--python-exe', default=sys.executable)
    parser.add_argument('--main-py', default='./main.py')
    parser.add_argument('--env-name', default='Abi')
    parser.add_argument('--task-config', default='./configs/cpn_task.yaml')
    parser.add_argument('--baseline-train-config', default='./configs/cpn_train_fast_baseline.yaml')
    parser.add_argument('--optimized-train-config', default='./configs/cpn_train_fast.yaml')
    parser.add_argument('--compute-config', default=None)
    parser.add_argument('--train-steps', type=int, default=50000)
    parser.add_argument('--eval-steps', type=int, default=5000)
    parser.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument('--output-dir', default='./log/compare_no_fallback')
    parser.add_argument('--skip-train', action='store_true', default=False)
    parser.add_argument('--no-cuda', action='store_true', default=True)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    model_dir = os.path.join(args.output_dir, 'models')
    raw_dir = os.path.join(args.output_dir, 'raw')
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(raw_dir, exist_ok=True)

    baseline_model = os.path.join(model_dir, 'baseline_rl')
    optimized_model = os.path.join(model_dir, 'optimized_rl')

    if not args.skip_train:
        train_once(
            python_exe=args.python_exe,
            main_py=args.main_py,
            env_name=args.env_name,
            task_config=args.task_config,
            train_config=args.baseline_train_config,
            num_env_steps=args.train_steps,
            model_save_path=baseline_model,
            log_dir=os.path.join(args.output_dir, 'train_baseline_log'),
            compute_config=args.compute_config,
            no_cuda=args.no_cuda,
            seed=1,
            task_seed=1,
        )
        train_once(
            python_exe=args.python_exe,
            main_py=args.main_py,
            env_name=args.env_name,
            task_config=args.task_config,
            train_config=args.optimized_train_config,
            num_env_steps=args.train_steps,
            model_save_path=optimized_model,
            log_dir=os.path.join(args.output_dir, 'train_optimized_log'),
            compute_config=args.compute_config,
            no_cuda=args.no_cuda,
            seed=1,
            task_seed=1,
        )

    methods = {
        'baseline_rl': {
            'benchmark_mode': 'none',
            'model_load_path': baseline_model,
            'train_config': args.baseline_train_config,
        },
        'optimized_rl_no_fallback': {
            'benchmark_mode': 'none',
            'model_load_path': optimized_model,
            'train_config': args.optimized_train_config,
        },
        'sp_node_heuristic': {
            'benchmark_mode': 'sp_node',
            'model_load_path': None,
            'train_config': args.optimized_train_config,
        },
        'random_node_heuristic': {
            'benchmark_mode': 'random_node',
            'model_load_path': None,
            'train_config': args.optimized_train_config,
        },
    }

    method_metrics: Dict[str, List[Dict]] = {k: [] for k in methods.keys()}

    for method_name, conf in methods.items():
        for seed in args.seeds:
            out_json = os.path.join(raw_dir, f'{method_name}_seed{seed}.json')
            metrics = eval_once(
                python_exe=args.python_exe,
                main_py=args.main_py,
                env_name=args.env_name,
                task_config=args.task_config,
                train_config=conf['train_config'],
                num_env_steps=args.eval_steps,
                seed=seed,
                out_json=out_json,
                benchmark_mode=conf['benchmark_mode'],
                model_load_path=conf['model_load_path'],
                compute_config=args.compute_config,
                no_cuda=args.no_cuda,
            )
            method_metrics[method_name].append(metrics)

    summary_rows = [summarize(name, vals) for name, vals in method_metrics.items()]
    summary_rows.sort(key=lambda x: (-x['success_rate_mean'], x['completion_time_mean']))

    summary_json = os.path.join(args.output_dir, 'summary.json')
    with open(summary_json, 'w') as f:
        json.dump(summary_rows, f, indent=2)

    summary_csv = os.path.join(args.output_dir, 'summary.csv')
    if summary_rows:
        with open(summary_csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

    print('Wrote:', summary_json)
    print('Wrote:', summary_csv)


if __name__ == '__main__':
    main()
