#!/usr/bin/env python3
import argparse
import csv
import glob
import json
import os
import statistics
import subprocess
import sys
from typing import Dict, List, Tuple


def _resolve_checkpoint_dirs(checkpoint_dirs: List[str], checkpoints_glob: str) -> List[str]:
    resolved: List[str] = []
    for d in checkpoint_dirs:
        d_abs = os.path.abspath(d)
        if os.path.isdir(d_abs) and os.path.exists(os.path.join(d_abs, 'macro_policy.pth')):
            resolved.append(d_abs)
    if checkpoints_glob:
        for path in sorted(glob.glob(checkpoints_glob)):
            path_abs = os.path.abspath(path)
            if os.path.isdir(path_abs) and os.path.exists(os.path.join(path_abs, 'macro_policy.pth')):
                resolved.append(path_abs)
    unique = []
    seen = set()
    for item in resolved:
        if item not in seen:
            unique.append(item)
            seen.add(item)
    return unique


def _run_one_eval(args, checkpoint_dir: str, seed: int, out_json_path: str) -> None:
    cmd = [
        args.python_exe,
        args.main_py,
        '--scenario', 'cpn_macro',
        '--mode', 'test',
        '--env-name', args.env_name,
        '--num-env-steps', str(args.num_env_steps),
        '--task-config', args.task_config,
        '--train-config', args.train_config,
        '--model-load-path', checkpoint_dir,
        '--task-seed', str(seed),
        '--save-metrics-json', out_json_path,
    ]
    if args.compute_config:
        cmd.extend(['--compute-config', args.compute_config])
    if args.no_cuda:
        cmd.append('--no-cuda')

    subprocess.run(cmd, check=True)


def _mean_std(values: List[float]) -> Tuple[float, float]:
    if not values:
        return 0.0, 0.0
    if len(values) == 1:
        return float(values[0]), 0.0
    return float(statistics.mean(values)), float(statistics.pstdev(values))


def _safe_get(d: Dict, *keys, default=0.0):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _build_summary(ckpt_results: Dict[str, List[Dict]]) -> List[Dict]:
    summary_rows: List[Dict] = []
    for ckpt_name, metrics_list in ckpt_results.items():
        succ_vals = [float(m.get('scheduling_success_rate', 0.0)) for m in metrics_list]
        comp_vals = [float(m.get('completion_time', 0.0)) for m in metrics_list]
        tx_vals = [float(m.get('tx_delay', 0.0)) for m in metrics_list]
        c_vals = [float(m.get('compute_delay', 0.0)) for m in metrics_list]

        succ_mean, succ_std = _mean_std(succ_vals)
        comp_mean, comp_std = _mean_std(comp_vals)
        tx_mean, tx_std = _mean_std(tx_vals)
        c_mean, c_std = _mean_std(c_vals)

        cmt_success_rates = []
        ht_success_rates = []
        cit_success_rates = []
        for m in metrics_list:
            cmt_count = max(1, int(_safe_get(m, 'by_type', 'CMT', 'count', default=0)))
            cmt_succ = int(_safe_get(m, 'by_type', 'CMT', 'success', default=0))
            cmt_success_rates.append(cmt_succ / cmt_count)

            ht_count = max(1, int(_safe_get(m, 'by_type', 'HT', 'count', default=0)))
            ht_succ = int(_safe_get(m, 'by_type', 'HT', 'success', default=0))
            ht_success_rates.append(ht_succ / ht_count)

            cit_count = max(1, int(_safe_get(m, 'by_type', 'CIT', 'count', default=0)))
            cit_succ = int(_safe_get(m, 'by_type', 'CIT', 'success', default=0))
            cit_success_rates.append(cit_succ / cit_count)

        cit_mean, _ = _mean_std(cit_success_rates)
        cmt_mean, _ = _mean_std(cmt_success_rates)
        ht_mean, _ = _mean_std(ht_success_rates)

        fail_deadline = 0
        fail_hops = 0
        fail_illegal = 0
        for m in metrics_list:
            fr = m.get('fail_reasons', {})
            fail_deadline += int(fr.get('deadline_violation', 0))
            fail_hops += int(fr.get('max_hops_exceeded', 0))
            fail_illegal += int(fr.get('no_legal_action', 0)) + int(fr.get('illegal_action', 0)) + int(fr.get('illegal_self', 0))

        row = {
            'checkpoint': ckpt_name,
            'num_seeds': len(metrics_list),
            'success_rate_mean': succ_mean,
            'success_rate_std': succ_std,
            'completion_time_mean': comp_mean,
            'completion_time_std': comp_std,
            'tx_delay_mean': tx_mean,
            'tx_delay_std': tx_std,
            'compute_delay_mean': c_mean,
            'compute_delay_std': c_std,
            'cit_success_rate_mean': cit_mean,
            'cmt_success_rate_mean': cmt_mean,
            'ht_success_rate_mean': ht_mean,
            'fail_deadline_total': fail_deadline,
            'fail_max_hops_total': fail_hops,
            'fail_illegal_total': fail_illegal,
        }
        summary_rows.append(row)

    summary_rows.sort(key=lambda x: (-x['success_rate_mean'], x['completion_time_mean']))
    return summary_rows


def main():
    parser = argparse.ArgumentParser(description='Batch evaluate CPN macro checkpoints across seeds and summarize metrics.')
    parser.add_argument('--python-exe', default=sys.executable, help='Python executable used to call main.py')
    parser.add_argument('--main-py', default='./main.py', help='Path to main.py')
    parser.add_argument('--env-name', default='Abi', help='Topology/env name')
    parser.add_argument('--task-config', default='./configs/cpn_task.yaml', help='Task config YAML path')
    parser.add_argument('--train-config', default='./configs/cpn_train.yaml', help='Train config YAML path')
    parser.add_argument('--compute-config', default=None, help='Optional compute config file path')
    parser.add_argument('--num-env-steps', type=int, default=3000, help='Test tasks per evaluation run')
    parser.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3, 4, 5], help='Task seeds for repeated evaluation')
    parser.add_argument('--checkpoint-dirs', nargs='*', default=[], help='Explicit checkpoint dirs containing macro_policy.pth')
    parser.add_argument('--checkpoints-glob', default='', help='Glob pattern for checkpoint dirs (opt-in)')
    parser.add_argument('--output-dir', default='./log/eval_ckpt_sweep', help='Output directory for raw metrics and summaries')
    parser.add_argument('--no-cuda', action='store_true', default=True, help='Pass --no-cuda to evaluation command')
    args = parser.parse_args()

    ckpt_dirs = _resolve_checkpoint_dirs(args.checkpoint_dirs, args.checkpoints_glob)
    if not ckpt_dirs:
        raise RuntimeError('No checkpoint directories with macro_policy.pth found. Use --checkpoint-dirs or --checkpoints-glob.')

    os.makedirs(args.output_dir, exist_ok=True)
    raw_dir = os.path.join(args.output_dir, 'raw')
    os.makedirs(raw_dir, exist_ok=True)

    ckpt_results: Dict[str, List[Dict]] = {}
    failures = []
    for ckpt_dir in ckpt_dirs:
        ckpt_name = os.path.basename(os.path.normpath(ckpt_dir))
        ckpt_results[ckpt_name] = []
        for seed in args.seeds:
            out_json = os.path.join(raw_dir, f'{ckpt_name}_seed{seed}.json')
            print(f'[eval] checkpoint={ckpt_name} seed={seed}')
            try:
                _run_one_eval(args, ckpt_dir, seed, out_json)
                with open(out_json, 'r') as f:
                    metrics = json.load(f)
                ckpt_results[ckpt_name].append(metrics)
            except subprocess.CalledProcessError as e:
                fail_item = {
                    'checkpoint': ckpt_name,
                    'seed': seed,
                    'return_code': int(e.returncode),
                }
                failures.append(fail_item)
                print(f"[skip] checkpoint={ckpt_name} seed={seed} failed with code {e.returncode}")

    ckpt_results = {k: v for k, v in ckpt_results.items() if len(v) > 0}
    if not ckpt_results:
        raise RuntimeError('All checkpoint evaluations failed. Please check model compatibility with current env/task dimensions.')

    summary_rows = _build_summary(ckpt_results)

    summary_json = os.path.join(args.output_dir, 'summary.json')
    with open(summary_json, 'w') as f:
        json.dump(summary_rows, f, indent=2)

    if failures:
        failed_json = os.path.join(args.output_dir, 'failed_runs.json')
        with open(failed_json, 'w') as f:
            json.dump(failures, f, indent=2)
        print(f'Wrote failed runs: {failed_json}')

    summary_csv = os.path.join(args.output_dir, 'summary.csv')
    if summary_rows:
        with open(summary_csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

    print(f'Wrote summary: {summary_json}')
    print(f'Wrote summary: {summary_csv}')


if __name__ == '__main__':
    main()
