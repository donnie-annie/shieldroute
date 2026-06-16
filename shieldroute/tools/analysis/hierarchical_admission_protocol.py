import argparse
import csv
import json
import shlex
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
MACRO = ROOT / 'macro'
EXPERIMENT_DIR = MACRO / 'experiments'
MAINTENANCE_DIR = MACRO / 'analysis' / 'maintenance'
DOC_DIR = MACRO / 'docs' / 'maintenance'

DEFAULT_OUTPUT_PREFIX = 'hierarchical_admission_p0'
DEFAULT_POLICY = 'shieldroute/model/effect_pilot_dagger_weighted_mistake_30k_no_wait/macro_policy.pth'
DEFAULT_RISK_MODEL = 'shieldroute/model/risk_shield_policy_nearmiss_mixed_policy_context/risk_shield.pt'
DEFAULT_THRESHOLD_JSON = (
    'shieldroute/analysis/effect_validation/'
    'risk_shield_policy_nearmiss_mixed_evidence_triggered_conformal_thresholds.json'
)
DEFAULT_TWO_STAGE_ADMISSION = 'shieldroute/model/learned_admission_advanced_120x2/two_stage_admission.pt'
DEFAULT_COUNTERFACTUAL_ADMISSION = (
    'shieldroute/model/learned_admission_advanced_120x2/counterfactual_admission_pressure_smoke.pt'
)

DEFAULT_TOPOS = [
    'Abi',
    'GEA',
    'DialtelecomCz',
    'Waxman_MEC_300',
    'BA_MEC_300',
    'Labyrinth_MEC_200',
]
DEFAULT_TASK_CONFIGS = [
    'shieldroute/configs/cpn_task_trace_abilene_alibaba_ba300_expanded.yaml',
    'shieldroute/configs/cpn_task_trace_geant_alibaba_waxman300_expanded.yaml',
]
DEFAULT_BASELINE_METHODS = ['sp_node', 'wp_node', 'safe_node', 'ksp', 'balanced', 'horizon']
DEFAULT_ORACLE_TOPOS = ['Abi', 'GEA']
PAPER_METRICS = [
    'offered_success_rate',
    'accepted_success_rate',
    'success_throughput',
    'completion_time',
    'wait_fraction',
    'drop_fraction',
    'deadline_expired_fraction',
    'route_deadline_fail_fraction',
    'unsafe_accept_ratio',
    'shield_override_ratio',
    'runtime_per_task',
]
TABLE_FIELDS = [
    'scenario',
    'topology',
    'task_config',
    'algorithm',
    'admission_layer',
    'routing_layer',
    'shield_layer',
    'num_runs',
    'num_tasks',
    'offered_success_rate_mean',
    'accepted_success_rate_mean',
    'success_throughput_mean',
    'completion_time_mean',
    'wait_fraction_mean',
    'drop_fraction_mean',
    'deadline_expired_fraction_mean',
    'route_deadline_fail_fraction_mean',
    'unsafe_accept_ratio_mean',
    'shield_override_ratio_mean',
    'runtime_ms_per_task_mean',
    'primary_failure_reasons',
    'claim_status',
]


def rel(path):
    path = Path(path)
    if not path.is_absolute():
        return str(path)
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def resolve(path):
    path = Path(path)
    if path.is_absolute():
        return path
    return ROOT / path


def exists(path):
    return resolve(path).exists()


def quote_command(parts):
    return ' '.join(shlex.quote(str(part)) for part in parts if part not in (None, ''))


def add_overrides(parts, overrides):
    for item in overrides:
        parts.extend(['--train-config-override', item])
    return parts


def add_common_eval(parts, topos, task_configs, train_config, methods, num_tasks, seeds, output, summary_csv):
    parts.extend([
        'python3',
        'shieldroute/canonical_eval.py',
        '--suite',
        'custom',
        '--topos',
        *topos,
        '--task-configs',
        *task_configs,
        '--train-config',
        train_config,
        '--methods',
        *methods,
        '--num-tasks',
        str(num_tasks),
        '--seeds',
        *[str(seed) for seed in seeds],
        '--output',
        output,
        '--summary-csv',
        summary_csv,
    ])
    return parts


def output_paths(prefix, experiment_id, ext_json=True):
    base = f'shieldroute/analysis/effect_validation/{prefix}_{experiment_id}'
    if ext_json:
        return f'{base}.json', f'{base}.csv'
    return None, f'{base}.csv'


def command_available(inputs):
    return all(exists(path) for path in inputs if path)


def experiment(
    experiments,
    experiment_id,
    stage,
    claim_role,
    command_parts,
    inputs,
    outputs,
    topologies,
    task_configs,
    methods,
    notes,
):
    experiments.append({
        'experiment_id': experiment_id,
        'stage': stage,
        'claim_role': claim_role,
        'available': command_available(inputs),
        'inputs': [rel(resolve(path)) for path in inputs if path],
        'outputs': [rel(resolve(path)) for path in outputs if path],
        'topologies': list(topologies),
        'task_configs': list(task_configs),
        'methods': list(methods),
        'paper_metrics': list(PAPER_METRICS),
        'command': quote_command(command_parts),
        'notes': notes,
        'missing_inputs': [],
        'generated_input_dependencies': [],
    })


def normalize_availability(experiments):
    generated = {
        output
        for exp in experiments
        for output in exp.get('outputs', [])
    }
    for exp in experiments:
        missing = []
        generated_inputs = []
        for input_path in exp.get('inputs', []):
            if exists(input_path):
                continue
            if input_path in generated:
                generated_inputs.append(input_path)
                continue
            missing.append(input_path)
        exp['missing_inputs'] = missing
        exp['generated_input_dependencies'] = generated_inputs
        exp['available'] = not missing


def canonical_experiment(
    experiments,
    prefix,
    experiment_id,
    stage,
    claim_role,
    topos,
    task_configs,
    train_config,
    methods,
    num_tasks,
    seeds,
    overrides=None,
    policy_spec=None,
    notes='',
):
    output_json, output_csv = output_paths(prefix, experiment_id)
    parts = add_common_eval(
        [],
        topos,
        task_configs,
        train_config,
        methods,
        num_tasks,
        seeds,
        output_json,
        output_csv,
    )
    add_overrides(parts, overrides or [])
    if policy_spec:
        parts.extend(['--policy', policy_spec])
    inputs = [train_config, *task_configs]
    if policy_spec:
        policy_path = policy_spec.split('path=', 1)[1].split(',', 1)[0]
        inputs.append(policy_path)
    experiment(
        experiments,
        experiment_id,
        stage,
        claim_role,
        parts,
        inputs,
        [output_json, output_csv],
        topos,
        task_configs,
        methods + (['policy'] if policy_spec else []),
        notes,
    )


def risk_shield_experiment(
    experiments,
    prefix,
    experiment_id,
    stage,
    claim_role,
    topos,
    task_config,
    train_config,
    policy_spec,
    risk_model,
    threshold_json,
    num_tasks,
    seeds,
    hierarchical_admission=False,
    admission_wait_cycles=5,
    notes='',
):
    output_json, output_csv = output_paths(prefix, experiment_id)
    parts = [
        'python3',
        'shieldroute/tools/policy/risk_shield.py',
        'eval',
        '--topos',
        *topos,
        '--task-config',
        task_config,
        '--train-config',
        train_config,
        '--policy',
        policy_spec,
        '--risk-model',
        risk_model,
        '--threshold-json',
        threshold_json,
        '--fallback-mode',
        'min_risk',
        '--skip-risk-audit-labels',
        '--num-tasks',
        str(num_tasks),
        '--seeds',
        *[str(seed) for seed in seeds],
        '--output',
        output_json,
        '--summary-csv',
        output_csv,
    ]
    if hierarchical_admission:
        parts.extend([
            '--hierarchical-admission',
            '--admission-wait-cycles',
            str(admission_wait_cycles),
        ])
    policy_path = policy_spec.split('path=', 1)[1].split(',', 1)[0]
    experiment(
        experiments,
        experiment_id,
        stage,
        claim_role,
        parts,
        [task_config, train_config, policy_path, risk_model, threshold_json],
        [output_json, output_csv],
        topos,
        [task_config],
        ['dagger30k_pure_risk_shield'],
        notes,
    )


def learned_admission_eval_experiment(
    experiments,
    prefix,
    experiment_id,
    stage,
    claim_role,
    subcommand,
    model,
    topos,
    task_config,
    train_config,
    num_tasks,
    seeds,
    extra_args=None,
    notes='',
):
    output_json, output_csv = output_paths(prefix, experiment_id)
    parts = [
        'python3',
        'shieldroute/tools/policy/learned_admission.py',
        subcommand,
        '--topos',
        *topos,
        '--task-config',
        task_config,
        '--train-config',
        train_config,
        '--model',
        model,
        '--rollout-method',
        'ksp',
        '--num-tasks',
        str(num_tasks),
        '--seeds',
        *[str(seed) for seed in seeds],
        '--output',
        output_json,
        '--summary-csv',
        output_csv,
    ]
    parts.extend(extra_args or [])
    experiment(
        experiments,
        experiment_id,
        stage,
        claim_role,
        parts,
        [task_config, train_config, model],
        [output_json, output_csv],
        topos,
        [task_config],
        [subcommand],
        notes,
    )


def learned_admission_training_experiment(
    experiments,
    prefix,
    experiment_id,
    stage,
    claim_role,
    topos,
    task_config,
    train_config,
    num_tasks,
    seeds,
    dataset_output,
    model_output,
):
    collect_parts = [
        'python3',
        'shieldroute/tools/policy/learned_admission.py',
        'collect_cf_pressure',
        '--topos',
        *topos,
        '--task-config',
        task_config,
        '--train-config',
        train_config,
        '--samples-per-state',
        '4',
        '--target-per-action-bucket',
        '50',
        '--max-total-samples',
        '6000',
        '--num-tasks',
        str(num_tasks),
        '--seeds',
        *[str(seed) for seed in seeds],
        '--output',
        dataset_output,
    ]
    experiment(
        experiments,
        f'{experiment_id}_collect',
        stage,
        claim_role,
        collect_parts,
        [task_config, train_config],
        [dataset_output],
        topos,
        [task_config],
        ['collect_cf_pressure'],
        'Collect pressure-stratified accept/wait/drop values before training the admission head.',
    )
    train_parts = [
        'python3',
        'shieldroute/tools/policy/learned_admission.py',
        'train_cf',
        '--dataset',
        dataset_output,
        '--output',
        model_output,
        '--epochs',
        '12',
        '--ce-coef',
        '0.25',
    ]
    experiment(
        experiments,
        f'{experiment_id}_train',
        stage,
        claim_role,
        train_parts,
        [dataset_output],
        [model_output],
        topos,
        [task_config],
        ['train_cf'],
        'Train the counterfactual admission value head from the pressure-stratified dataset.',
    )


def build_experiments(args):
    prefix = args.output_prefix
    policy_spec = f'name=dagger30k_pure,path={args.policy},use_gat=true,gat_layers=2'
    seeds = args.seeds
    topos = args.topos
    task_configs = args.task_configs
    experiments = []

    no_wait_overrides = [
        'enable_admission_wait=false',
        'admission_wait_max_cycles=0',
        'enable_queue_aware_admission=false',
    ]
    canonical_experiment(
        experiments,
        prefix,
        'a_no_wait_baselines_and_qnn',
        'A-routing-only',
        'Routing-only lower bound under identical offered traces.',
        topos,
        task_configs,
        args.no_wait_train_config,
        args.baseline_methods,
        args.num_tasks,
        seeds,
        overrides=no_wait_overrides,
        policy_spec=policy_spec,
        notes='Use this to isolate routing policy behavior from temporal admission control.',
    )

    queue_common_overrides = [
        'enable_admission_wait=true',
        'enable_queue_aware_admission=true',
        'enable_queue_deadline_aging=true',
        f'queue_admission_max_size={args.queue_size}',
    ]
    for policy in args.queue_policies:
        overrides = [*queue_common_overrides, f'queue_admission_policy={policy}', f'admission_wait_max_cycles={args.wait_cycles}']
        canonical_experiment(
            experiments,
            prefix,
            f'b_queue_{policy}_baselines_and_qnn',
            'B-rule-queue-baselines',
            f'Rule-based {policy.upper()} queue baseline with learned routing under the same trace.',
            topos,
            task_configs,
            args.queue_train_config,
            args.baseline_methods,
            args.num_tasks,
            seeds,
            overrides=overrides,
            policy_spec=policy_spec,
            notes='Treat as a strong systems baseline, not the main learning novelty.',
        )

    for wait_cycles in args.wait_budget_grid:
        overrides = [
            *queue_common_overrides,
            'queue_admission_policy=edf',
            f'admission_wait_max_cycles={wait_cycles}',
        ]
        canonical_experiment(
            experiments,
            prefix,
            f'c_edf_wait{wait_cycles}_budget',
            'C-wait-budget-ablation',
            f'EDF queue wait-budget ablation at max wait cycles = {wait_cycles}.',
            topos,
            task_configs,
            args.queue_train_config,
            ['sp_node', 'safe_node', 'ksp'],
            args.num_tasks,
            seeds,
            overrides=overrides,
            policy_spec=None,
            notes='This traces the success/wait/deadline-fail frontier before learned admission is claimed.',
        )

    canonical_experiment(
        experiments,
        prefix,
        'd_small_topology_milp_oracle_gap',
        'D-oracle-gap',
        'Small-topology MILP oracle gap for path-level feasibility upper bound.',
        args.oracle_topos,
        ['shieldroute/configs/cpn_task_service_chain_multi_resource.yaml'],
        args.queue_train_config,
        ['milp_oracle', 'ksp', 'balanced', 'horizon'],
        min(args.num_tasks, args.oracle_num_tasks),
        seeds[: min(len(seeds), 3)],
        overrides=[
            'enable_admission_wait=true',
            f'admission_wait_max_cycles={args.wait_cycles}',
            'enable_queue_aware_admission=true',
            'enable_queue_deadline_aging=true',
            'queue_admission_policy=edf',
            f'queue_admission_max_size={args.queue_size}',
        ],
        policy_spec=None,
        notes='Keep MILP to small topologies because the environment intentionally falls back above its node budget.',
    )

    for task_config in task_configs:
        label = Path(task_config).stem.replace('cpn_task_', '')
        risk_shield_experiment(
            experiments,
            prefix,
            f'e_no_wait_risk_shield_{label}',
            'E-routing-shield',
            'Risk shield as routing safety layer without admission waiting.',
            topos,
            task_config,
            args.no_wait_train_config,
            policy_spec,
            args.risk_model,
            args.threshold_json,
            args.num_tasks,
            seeds,
            hierarchical_admission=False,
            notes='This should be compared against A, not against queue baselines, because no waiting is enabled.',
        )
        risk_shield_experiment(
            experiments,
            prefix,
            f'f_risk_based_admission_shield_{label}',
            'F-risk-based-admission',
            'Risk model used as an admission gate before shielded routing.',
            topos,
            task_config,
            args.queue_train_config,
            policy_spec,
            args.risk_model,
            args.threshold_json,
            args.num_tasks,
            seeds,
            hierarchical_admission=True,
            admission_wait_cycles=args.wait_cycles,
            notes='This is a separate hierarchical mechanism from EDF queue; report it as risk-gated admission.',
        )

    learned_admission_training_experiment(
        experiments,
        prefix,
        'g_pressure_counterfactual_admission',
        'G-learned-admission-training',
        'Pressure-stratified counterfactual admission data collection and training.',
        topos,
        'shieldroute/configs/cpn_task_service_chain_multi_resource.yaml',
        args.queue_train_config,
        min(args.num_tasks, args.training_num_tasks),
        seeds[: min(len(seeds), 5)],
        f'shieldroute/analysis/effect_validation/{prefix}_counterfactual_pressure_dataset.pt',
        f'shieldroute/model/learned_admission/{prefix}_counterfactual_admission.pt',
    )

    learned_eval_topos = topos
    learned_eval_task_config = 'shieldroute/configs/cpn_task_service_chain_multi_resource.yaml'
    learned_admission_eval_experiment(
        experiments,
        prefix,
        'h_two_stage_learned_admission_eval',
        'H-learned-admission-eval',
        'Current two-stage learned admission checkpoint under offered-load accounting diagnostics.',
        'eval2',
        args.two_stage_admission_model,
        learned_eval_topos,
        learned_eval_task_config,
        args.queue_train_config,
        min(args.num_tasks, args.learned_eval_num_tasks),
        seeds,
        extra_args=['--gate-threshold', '0.65', '--wait-threshold', '0.95'],
        notes='Diagnostic baseline; current evidence suggests over-dropping, so do not claim positive novelty without beating rule queues.',
    )
    learned_admission_eval_experiment(
        experiments,
        prefix,
        'i_counterfactual_learned_admission_eval',
        'I-learned-admission-eval',
        'Counterfactual learned admission with arrival accounting and explicit drop/wait budgets.',
        'eval_cf',
        args.counterfactual_admission_model,
        learned_eval_topos,
        learned_eval_task_config,
        args.queue_train_config,
        min(args.num_tasks, args.learned_eval_num_tasks),
        seeds,
        extra_args=[
            '--arrival-accounting',
            '--max-drop-fraction',
            '0.5',
            '--max-wait-action-ratio',
            '0.2',
            '--sla-drop-weight',
            '0.25',
            '--sla-wait-weight',
            '0.25',
            '--sla-deadline-weight',
            '1.0',
            '--sla-unsafe-weight',
            '1.0',
        ],
        notes='Primary learned-admission candidate only if it dominates EDF queue on offered success/SLA score.',
    )

    return experiments


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, '') for key in fields})


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write('\n')


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def matrix_rows(experiments):
    fields = [
        'experiment_id',
        'stage',
        'claim_role',
        'available',
        'topologies',
        'task_configs',
        'methods',
        'outputs',
        'notes',
    ]
    rows = []
    for exp in experiments:
        rows.append({
            'experiment_id': exp['experiment_id'],
            'stage': exp['stage'],
            'claim_role': exp['claim_role'],
            'available': int(bool(exp['available'])),
            'topologies': ';'.join(exp['topologies']),
            'task_configs': ';'.join(exp['task_configs']),
            'methods': ';'.join(exp['methods']),
            'outputs': ';'.join(exp['outputs']),
            'notes': exp['notes'],
        })
    return fields, rows


def command_script(experiments):
    lines = [
        '#!/usr/bin/env bash',
        'set -euo pipefail',
        '',
        '# Generated by shieldroute/tools/analysis/hierarchical_admission_protocol.py',
        '# Run commands selectively. The full P0 matrix is intentionally large.',
        '',
    ]
    for exp in experiments:
        lines.append(f"# [{exp['stage']}] {exp['experiment_id']}")
        if exp.get('missing_inputs'):
            lines.append('# WARNING: one or more required inputs are missing.')
        if exp.get('generated_input_dependencies'):
            lines.append('# Requires earlier manifest outputs: ' + ', '.join(exp['generated_input_dependencies']))
        lines.append(exp['command'])
        lines.append('')
    return '\n'.join(lines)


def markdown_table(headers, rows):
    if not rows:
        return '_No rows._\n'
    lines = [
        '| ' + ' | '.join(headers) + ' |',
        '| ' + ' | '.join(['---'] * len(headers)) + ' |',
    ]
    lines.extend('| ' + ' | '.join(str(cell) for cell in row) + ' |' for row in rows)
    return '\n'.join(lines) + '\n'


def build_markdown(args, experiments, outputs):
    rows = []
    for exp in experiments:
        rows.append([
            exp['stage'],
            exp['experiment_id'],
            'yes' if exp['available'] else 'no',
            ', '.join(exp['topologies'][:3]) + ('...' if len(exp['topologies']) > 3 else ''),
            ', '.join(exp['methods'][:4]) + ('...' if len(exp['methods']) > 4 else ''),
            exp['claim_role'],
        ])

    missing = [
        [exp['experiment_id'], '<br>'.join(exp.get('missing_inputs', []))]
        for exp in experiments
        if exp.get('missing_inputs')
    ]
    generated_deps = [
        [exp['experiment_id'], '<br>'.join(exp.get('generated_input_dependencies', []))]
        for exp in experiments
        if exp.get('generated_input_dependencies')
    ]

    return f"""# Hierarchical Admission P0 Protocol

Generated on {datetime.now(timezone.utc).replace(microsecond=0).isoformat()} UTC. This file defines the executable experiment matrix; it does not mean the full matrix has already been run.

## Purpose

The P0 admission protocol tests whether a hierarchical controller can beat strong rule-based queueing under identical offered-arrival traces. It separates four mechanisms:

- routing-only baselines: no waiting, no queue;
- rule queue baselines: FIFO, EDF, slack, and EDF wait-budget sweep;
- learned admission: two-stage and counterfactual accept/wait/drop heads with offered-load accounting;
- risk shield: routing-time safety layer and a separate risk-gated admission variant.

## Acceptance Gate

Learned admission is claim-ready only if it satisfies all of the following under the same topology, task config, seed set, and offered trace:

1. Matches the best EDF wait-budget success rate within about 1 percentage point.
2. Improves at least one cost metric: wait fraction, drop fraction, deadline-expired fraction, unsafe-accept ratio, or runtime.
3. Does not hide load by reporting accepted-task success only; offered success must be reported.
4. Remains stable across real, Waxman, BA, and at least one unseen-size/generalization topology.

## Required Paper Metrics

{', '.join(PAPER_METRICS)}

## Experiment Matrix

{markdown_table(['Stage', 'Experiment', 'Inputs OK', 'Topologies', 'Methods', 'Claim role'], rows)}

## Missing Inputs

{markdown_table(['Experiment', 'Missing inputs'], missing) if missing else 'None\n'}

## Generated Input Dependencies

{markdown_table(['Experiment', 'Generated input dependencies'], generated_deps) if generated_deps else 'None\n'}

## Generated Artifacts

- Manifest JSON: `{outputs['manifest']}`
- Matrix CSV: `{outputs['matrix']}`
- Command script: `{outputs['commands']}`
- Paper table template: `{outputs['table_template']}`

## Interpretation Rules

- Compare no-wait rows only against no-wait rows.
- Compare queue rows only at matched wait budget and queue size unless the table explicitly reports the wait/drop trade-off.
- Treat `milp_oracle` as an oracle-gap scaffold; it is intentionally limited to small topologies.
- Treat learned admission rows as diagnostic until offered success and SLA score dominate the EDF queue baseline.
- Treat risk-gated admission separately from EDF queueing; both are hierarchical, but they answer different mechanism questions.
"""


def write_outputs(args, experiments):
    normalize_availability(experiments)
    prefix = args.output_prefix
    manifest_path = EXPERIMENT_DIR / f'{prefix}_manifest.json'
    matrix_path = EXPERIMENT_DIR / f'{prefix}_matrix.csv'
    commands_path = EXPERIMENT_DIR / f'{prefix}_commands.sh'
    table_template_path = EXPERIMENT_DIR / f'{prefix}_paper_table_template.csv'
    doc_name = 'HIERARCHICAL_ADMISSION_P0_PROTOCOL.md'
    if prefix != DEFAULT_OUTPUT_PREFIX:
        doc_name = f'{prefix.upper()}_PROTOCOL.md'
    doc_path = DOC_DIR / doc_name
    summary_path = MAINTENANCE_DIR / f'{prefix}_protocol_summary.json'

    fields, rows = matrix_rows(experiments)
    table_rows = [{field: '' for field in TABLE_FIELDS}]
    outputs = {
        'manifest': rel(manifest_path),
        'matrix': rel(matrix_path),
        'commands': rel(commands_path),
        'table_template': rel(table_template_path),
        'doc': rel(doc_path),
        'summary': rel(summary_path),
    }
    payload = {
        'generated_at_utc': datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        'preset': args.preset,
        'topologies': args.topos,
        'task_configs': args.task_configs,
        'seeds': args.seeds,
        'num_tasks': args.num_tasks,
        'paper_metrics': PAPER_METRICS,
        'acceptance_gate': [
            'same offered-arrival trace',
            'offered success reported',
            'compare against FIFO/EDF/slack/wait-budget baselines',
            'learned admission must improve at least one cost metric without losing success',
        ],
        'experiments': experiments,
        'outputs': outputs,
    }
    write_json(manifest_path, payload)
    write_csv(matrix_path, rows, fields)
    write_text(commands_path, command_script(experiments))
    write_csv(table_template_path, table_rows, TABLE_FIELDS)
    write_text(doc_path, build_markdown(args, experiments, outputs))
    write_json(summary_path, {
        'generated_at_utc': payload['generated_at_utc'],
        'preset': args.preset,
        'experiment_count': len(experiments),
        'available_count': sum(1 for exp in experiments if exp['available']),
        'missing_count': sum(1 for exp in experiments if not exp['available']),
        'outputs': outputs,
    })
    return outputs


def parse_args():
    parser = argparse.ArgumentParser(description='Generate the P0 hierarchical-admission experiment protocol.')
    parser.add_argument('--preset', choices=['formal', 'smoke'], default='formal')
    parser.add_argument('--output-prefix', default=DEFAULT_OUTPUT_PREFIX)
    parser.add_argument('--topos', nargs='+', default=None)
    parser.add_argument('--task-configs', nargs='+', default=None)
    parser.add_argument('--baseline-methods', nargs='+', default=list(DEFAULT_BASELINE_METHODS))
    parser.add_argument('--queue-policies', nargs='+', default=['fifo', 'edf', 'slack'])
    parser.add_argument('--wait-budget-grid', nargs='+', type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument('--seeds', nargs='+', type=int, default=None)
    parser.add_argument('--num-tasks', type=int, default=None)
    parser.add_argument('--training-num-tasks', type=int, default=500)
    parser.add_argument('--learned-eval-num-tasks', type=int, default=500)
    parser.add_argument('--oracle-num-tasks', type=int, default=300)
    parser.add_argument('--queue-size', type=int, default=32)
    parser.add_argument('--wait-cycles', type=int, default=5)
    parser.add_argument('--oracle-topos', nargs='+', default=list(DEFAULT_ORACLE_TOPOS))
    parser.add_argument('--no-wait-train-config', default='shieldroute/configs/cpn_train_bc_finetune_reward_v2_no_wait.yaml')
    parser.add_argument('--queue-train-config', default='shieldroute/configs/cpn_train_queue_aware_admission.yaml')
    parser.add_argument('--policy', default=DEFAULT_POLICY)
    parser.add_argument('--risk-model', default=DEFAULT_RISK_MODEL)
    parser.add_argument('--threshold-json', default=DEFAULT_THRESHOLD_JSON)
    parser.add_argument('--two-stage-admission-model', default=DEFAULT_TWO_STAGE_ADMISSION)
    parser.add_argument('--counterfactual-admission-model', default=DEFAULT_COUNTERFACTUAL_ADMISSION)
    args = parser.parse_args()

    if args.preset == 'smoke':
        args.topos = args.topos or ['Abi']
        args.task_configs = args.task_configs or ['shieldroute/configs/cpn_task_service_chain_multi_resource.yaml']
        args.seeds = args.seeds or [1]
        args.num_tasks = args.num_tasks or 20
        args.training_num_tasks = min(args.training_num_tasks, 20)
        args.learned_eval_num_tasks = min(args.learned_eval_num_tasks, 20)
        args.oracle_num_tasks = min(args.oracle_num_tasks, 20)
    else:
        args.topos = args.topos or list(DEFAULT_TOPOS)
        args.task_configs = args.task_configs or list(DEFAULT_TASK_CONFIGS)
        args.seeds = args.seeds or [1, 2, 3, 4, 5]
        args.num_tasks = args.num_tasks or 1000

    return args


def main():
    args = parse_args()
    experiments = build_experiments(args)
    outputs = write_outputs(args, experiments)
    print(f'generated {len(experiments)} hierarchical-admission protocol entries')
    for key, path in outputs.items():
        print(f'{key}: {path}')


if __name__ == '__main__':
    main()
