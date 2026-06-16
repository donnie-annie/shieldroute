import argparse
import json
import os
import subprocess
import sys


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
MACRO_ROOT = os.path.abspath(os.path.join(THIS_DIR, '../..'))
REPO_ROOT = os.path.abspath(os.path.join(MACRO_ROOT, '..'))


DEFAULT_CURRICULUM = {
    'stages': [
        {
            'name': 'small_foundation',
            'topos': ['Abi', 'GEA'],
            'task_config': 'shieldroute/configs/cpn_task_standard.yaml',
            'train_config': 'shieldroute/configs/cpn_train_improved.yaml',
            'num_env_steps': 50000,
            'seeds': [1],
        },
        {
            'name': 'mid_generalization',
            'topos': ['DialtelecomCz', 'Waxman_MEC_150'],
            'task_config': 'shieldroute/configs/cpn_task_standard.yaml',
            'train_config': 'shieldroute/configs/cpn_train_improved.yaml',
            'num_env_steps': 80000,
            'seeds': [2],
        },
        {
            'name': 'large_sparse',
            'topos': ['Waxman_MEC_300', 'Labyrinth_MEC_200'],
            'task_config': 'shieldroute/configs/cpn_task_standard.yaml',
            'train_config': 'shieldroute/configs/cpn_train_bc_finetune.yaml',
            'num_env_steps': 100000,
            'seeds': [3],
        },
        {
            'name': 'stress_polish',
            'topos': ['Waxman_MEC_300', 'Labyrinth_MEC_200'],
            'task_config': 'shieldroute/configs/cpn_task_stress.yaml',
            'train_config': 'shieldroute/configs/cpn_train_bc_finetune.yaml',
            'num_env_steps': 50000,
            'seeds': [4],
        },
    ]
}


def resolve_path(path):
    if path is None:
        return None
    if os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(REPO_ROOT, path))


def load_curriculum(path):
    if path is None:
        return DEFAULT_CURRICULUM
    with open(resolve_path(path), 'r') as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description='Sequential curriculum runner for CPN macro training')
    parser.add_argument('--curriculum', default=None, help='JSON curriculum file; defaults to built-in effect-first curriculum')
    parser.add_argument('--output-root', default='shieldroute/model/curriculum_effect')
    parser.add_argument('--metrics-root', default='shieldroute/analysis/curriculum_effect')
    parser.add_argument('--start-model', default=None, help='optional initial model directory or macro_policy.pth')
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda', 'auto'])
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    curriculum = load_curriculum(args.curriculum)
    output_root = resolve_path(args.output_root)
    metrics_root = resolve_path(args.metrics_root)
    os.makedirs(output_root, exist_ok=True)
    os.makedirs(metrics_root, exist_ok=True)

    current_model = resolve_path(args.start_model) if args.start_model else None
    commands = []
    run_idx = 0

    for stage_idx, stage in enumerate(curriculum.get('stages', []), start=1):
        stage_name = stage['name']
        for seed in stage.get('seeds', [1]):
            for topo in stage['topos']:
                run_idx += 1
                run_name = f'{stage_idx:02d}_{stage_name}_{topo}_seed{seed}'
                save_path = os.path.join(output_root, run_name)
                metrics_path = os.path.join(metrics_root, f'{run_name}.json')
                log_dir = os.path.join(metrics_root, f'{run_name}_log')

                cmd = [
                    sys.executable,
                    os.path.join(THIS_DIR, 'main.py'),
                    '--scenario', 'cpn_macro',
                    '--mode', 'train',
                    '--env-name', topo,
                    '--task-config', resolve_path(stage['task_config']),
                    '--train-config', resolve_path(stage['train_config']),
                    '--num-env-steps', str(int(stage['num_env_steps'])),
                    '--task-seed', str(int(seed)),
                    '--model-save-path', save_path,
                    '--save-metrics-json', metrics_path,
                    '--log-dir', log_dir,
                    '--device', args.device,
                ]
                if current_model:
                    cmd.extend(['--model-load-path', current_model])
                commands.append(cmd)

                print('[curriculum]', ' '.join(cmd))
                if not args.dry_run:
                    subprocess.run(cmd, cwd=REPO_ROOT, check=True)
                current_model = save_path

    manifest = {
        'output_root': output_root,
        'metrics_root': metrics_root,
        'final_model': current_model,
        'num_runs': run_idx,
        'commands': commands,
    }
    manifest_path = os.path.join(metrics_root, 'curriculum_manifest.json')
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)
    print(f'[curriculum] wrote manifest: {manifest_path}')


if __name__ == '__main__':
    main()
