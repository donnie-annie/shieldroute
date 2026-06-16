import argparse
import csv
import json
import math
import os
import sys


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
MACRO_ROOT = os.path.abspath(os.path.join(THIS_DIR, '../..'))
POLICY_TOOLS_DIR = os.path.join(MACRO_ROOT, 'tools', 'policy')
DEFAULT_INPUT_DIR = os.path.join(MACRO_ROOT, 'analysis', 'effect_validation')
DEFAULT_TRAIN_CONFIG = os.path.join(MACRO_ROOT, 'configs', 'cpn_train_bc_finetune_reward_v2_no_wait.yaml')
DEFAULT_TASK_CONFIG = os.path.join(MACRO_ROOT, 'configs', 'cpn_task_standard.yaml')

sys.path.insert(0, MACRO_ROOT)
sys.path.insert(0, POLICY_TOOLS_DIR)

from canonical_eval import load_yaml  # noqa: E402
from risk_shield import topology_descriptor_for_name  # noqa: E402


TOPOLOGY_ORDER = {
    'Abi': 0,
    'GEA': 1,
    'DialtelecomCz': 2,
    'Waxman_MEC_300': 3,
    'Labyrinth_MEC_200': 4,
    'BA_MEC_300': 5,
}

TOPOLOGY_FAMILY = {
    'Abi': 'real ISP/resource-bottleneck',
    'GEA': 'real backbone/regional',
    'DialtelecomCz': 'sparse ISP/long-path',
    'Waxman_MEC_300': 'synthetic Waxman/random geometric',
    'Labyrinth_MEC_200': 'synthetic labyrinth/long corridor',
    'BA_MEC_300': 'synthetic scale-free hub',
}

DEFAULT_OUTPUTS = {
    'feature_inventory': 'deep_research_feature_inventory.csv',
    'fcgp_evidence': 'deep_research_fcgp_evidence.csv',
    'failure_topology': 'deep_research_failure_mode_topology_matrix.csv',
    'morphology': 'deep_research_topology_morphology_correlation.csv',
    'descriptor_correlations': 'deep_research_morphology_descriptor_correlations.csv',
    'markdown': 'deep_research_tables.md',
    'json_summary': 'deep_research_summary.json',
}


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fieldnames=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        seen = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    fieldnames.append(key)
                    seen.add(key)
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, '') for key in fieldnames})


def to_float(row, key, default=0.0):
    try:
        value = row.get(key, '')
        if value in ('', None):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def pct_value(value):
    return 100.0 * float(value)


def fmt_pct(value):
    return f'{pct_value(value):.2f}%'


def fmt_pp(value):
    return f'{pct_value(value):+.2f} pp'


def parse_reason_counts(value):
    if isinstance(value, dict):
        return {str(key): int(count) for key, count in value.items()}
    if value in ('', None):
        return {}
    try:
        parsed = json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return {}
    return {str(key): int(count) for key, count in parsed.items()}


def format_reason_counts(counts, limit=3):
    if not counts:
        return '-'
    ranked = sorted(counts.items(), key=lambda item: (-int(item[1]), item[0]))
    return '; '.join(f'{reason}:{count}' for reason, count in ranked[:limit])


def reason_changes(base_counts, shield_counts, sign=None, limit=4):
    changes = []
    for reason in sorted(set(base_counts) | set(shield_counts)):
        delta = int(shield_counts.get(reason, 0)) - int(base_counts.get(reason, 0))
        if delta == 0:
            continue
        if sign == 'reduction' and delta >= 0:
            continue
        if sign == 'increase' and delta <= 0:
            continue
        changes.append((abs(delta), reason, delta))
    if not changes:
        return '-'
    changes.sort(reverse=True)
    return '; '.join(f'{reason}:{delta:+d}' for _magnitude, reason, delta in changes[:limit])


def dominant_reason(counts):
    if not counts:
        return '-'
    return max(counts.items(), key=lambda item: (int(item[1]), item[0]))[0]


def dominant_count(counts, reason):
    if reason == '-':
        return 0
    return int(counts.get(reason, 0))


def find_row(rows, topology, method):
    for row in rows:
        if row.get('topology') == topology and row.get('method') == method:
            return row
    return None


def best_row(rows, topology, methods, metric):
    candidates = [find_row(rows, topology, method) for method in methods]
    candidates = [row for row in candidates if row is not None]
    if not candidates:
        return None
    return max(candidates, key=lambda row: to_float(row, metric))


def ordered_topologies(rows):
    present = {row.get('topology', '') for row in rows if row.get('topology', '')}
    return sorted(present, key=lambda topo: (TOPOLOGY_ORDER.get(topo, 99), topo))


def markdown_table(headers, rows):
    if not rows:
        return '_No data available._\n'
    lines = [
        '| ' + ' | '.join(headers) + ' |',
        '| ' + ' | '.join(['---'] * len(headers)) + ' |',
    ]
    lines.extend('| ' + ' | '.join(str(cell) for cell in row) + ' |' for row in rows)
    return '\n'.join(lines) + '\n'


def feature_inventory_rows():
    return [
        {
            'research_line': '1-feasibility-conditioned-representation',
            'feature_group': 'legal mask',
            'implementation_signal': 'legal_action_mask',
            'definition': 'm_t(a)=1 only when the candidate is immediately executable under link/offload constraints.',
            'failure_mode_target': 'illegal action, no_legal_action cascade',
            'source_path': 'shieldroute/net_env/cpn_env.py::_build_legal_action_mask',
            'paper_claim_status': 'core policy input',
        },
        {
            'research_line': '1-feasibility-conditioned-representation',
            'feature_group': 'immediate link state',
            'implementation_signal': 'residual_bandwidth_ratio, normalized_link_delay, can_offload',
            'definition': 'Basic candidate edge feature [available bandwidth/capacity, delay/max_delay, local offload flag].',
            'failure_mode_target': 'deadline_violation, bandwidth infeasibility',
            'source_path': 'shieldroute/net_env/cpn_env.py::_build_candidate_edge_features',
            'paper_claim_status': 'core policy input',
        },
        {
            'research_line': '1-feasibility-conditioned-representation',
            'feature_group': 'future reachability',
            'implementation_signal': 'dist_norm_to_feasible_compute',
            'definition': 'Normalized hop distance from candidate node to any feasible compute node under bandwidth and visited-state constraints.',
            'failure_mode_target': 'max_hops_exceeded, no_legal_action',
            'source_path': 'shieldroute/net_env/cpn_env.py::_build_candidate_edge_features',
            'paper_claim_status': 'extended candidate input',
        },
        {
            'research_line': '1-feasibility-conditioned-representation',
            'feature_group': 'deadline slack',
            'implementation_signal': 'deadline_slack, completion_ratio',
            'definition': 'One-step completion estimate normalized by task deadline; negative slack flags deadline-risky candidates.',
            'failure_mode_target': 'deadline_violation',
            'source_path': 'shieldroute/net_env/cpn_env.py::_estimate_completion_from_candidate',
            'paper_claim_status': 'extended candidate input',
        },
        {
            'research_line': '1-feasibility-conditioned-representation',
            'feature_group': 'path bottleneck',
            'implementation_signal': 'bottleneck_bandwidth_norm',
            'definition': 'Available bandwidth on the candidate transition normalized by maximum link capacity.',
            'failure_mode_target': 'bandwidth bottleneck, no_legal_action',
            'source_path': 'shieldroute/net_env/cpn_env.py::_build_candidate_edge_features',
            'paper_claim_status': 'extended candidate input',
        },
        {
            'research_line': '1-feasibility-conditioned-representation',
            'feature_group': 'compute headroom',
            'implementation_signal': 'candidate_compute_headroom',
            'definition': 'Available compute at the candidate node normalized by maximum compute capacity.',
            'failure_mode_target': 'reserve_failed, no_legal_action',
            'source_path': 'shieldroute/net_env/cpn_env.py::_build_candidate_edge_features',
            'paper_claim_status': 'extended candidate input',
        },
        {
            'research_line': '1-feasibility-conditioned-representation',
            'feature_group': 'hop-budget feasibility',
            'implementation_signal': 'feasible_hops',
            'definition': 'Indicator that the candidate can still reach feasible compute within the remaining hop budget.',
            'failure_mode_target': 'max_hops_exceeded',
            'source_path': 'shieldroute/net_env/cpn_env.py::_build_candidate_edge_features',
            'paper_claim_status': 'extended candidate input',
        },
        {
            'research_line': '1-feasibility-conditioned-representation',
            'feature_group': 'expert safety ordering',
            'implementation_signal': 'candidate_safety_key',
            'definition': 'Lexicographic safety tuple over deadline feasibility, hop feasibility, completion time, reachability, link headroom, compute, and delay.',
            'failure_mode_target': 'all terminal failure modes',
            'source_path': 'shieldroute/net_env/cpn_env.py::_candidate_safety_key',
            'paper_claim_status': 'expert label and shield label source',
        },
        {
            'research_line': '3-topology-morphology-generalization',
            'feature_group': 'local topology context',
            'implementation_signal': 'candidate_context_feature',
            'definition': 'Candidate-level context with node count, mean/local degree, compute density, high-bandwidth fraction, and remaining hop budget.',
            'failure_mode_target': 'cross-topology selected-action risk shift',
            'source_path': 'shieldroute/tools/policy/risk_shield.py::candidate_context_feature',
            'paper_claim_status': 'risk model and transfer diagnostic',
        },
        {
            'research_line': '3-topology-morphology-generalization',
            'feature_group': 'global topology descriptor',
            'implementation_signal': 'topology_descriptor',
            'definition': 'Global descriptor with graph size, edge density, degree dispersion, compute density, bandwidth mix, and distance to compute.',
            'failure_mode_target': 'threshold transfer and topology support detection',
            'source_path': 'shieldroute/tools/policy/risk_shield.py::topology_descriptor',
            'paper_claim_status': 'support-aware threshold head input',
        },
    ]


def fcgp_interpretation(delta_vs_heuristic, d30_vs_8k, dagger_vs_bc, dominant_failure):
    if delta_vs_heuristic > 0.002:
        baseline = 'learned policy exceeds the strongest heuristic at this load point'
    elif delta_vs_heuristic < -0.002:
        baseline = 'strong heuristic still wins; use this topology to motivate failure-aware control'
    else:
        baseline = 'learned policy is statistically close to the strongest heuristic'

    dagger_signal = []
    if d30_vs_8k > 0.001:
        dagger_signal.append('longer DAgger improves deployment-distribution states')
    elif d30_vs_8k < -0.001:
        dagger_signal.append('longer DAgger is not monotone here')
    if dagger_vs_bc > 0.001:
        dagger_signal.append('DAgger improves over BC')
    elif dagger_vs_bc < -0.001:
        dagger_signal.append('BC remains competitive')
    if dominant_failure != '-':
        dagger_signal.append(f'dominant residual failure is {dominant_failure}')
    return baseline + '; ' + '; '.join(dagger_signal)


def build_fcgp_evidence(input_dir):
    baseline_rows = read_csv(os.path.join(input_dir, 'baseline_comparison_key_no_wait_1000x3.csv'))
    bc_rows = read_csv(os.path.join(input_dir, 'dagger_vs_bc_key_no_wait_1000x3.csv'))
    dagger_rows = read_csv(os.path.join(input_dir, 'dagger_8k_vs_30k_key_no_wait_1000x3.csv'))

    learned_methods = ['dagger30k_pure', 'dagger90k_dial_pure', 'dagger130k_balanced_pure']
    heuristic_methods = ['greedy_sp', 'greedy_wp', 'greedy_safe']
    topologies = ordered_topologies(baseline_rows + bc_rows + dagger_rows)
    rows = []
    for topo in topologies:
        best_learned = best_row(baseline_rows, topo, learned_methods, 'success_rate_mean')
        best_heuristic = best_row(baseline_rows, topo, heuristic_methods, 'success_rate_mean')
        random_row = find_row(baseline_rows, topo, 'random_node')
        bc = find_row(bc_rows, topo, 'bc_safe_wait_system')
        dagger_bc = find_row(bc_rows, topo, 'dagger_weighted_mistake_system')
        d8 = find_row(dagger_rows, topo, 'dagger_8k_system')
        d30 = find_row(dagger_rows, topo, 'dagger_30k_system')
        if not any([best_learned, best_heuristic, bc, dagger_bc, d8, d30]):
            continue
        learned_sr = to_float(best_learned or {}, 'success_rate_mean')
        heuristic_sr = to_float(best_heuristic or {}, 'success_rate_mean')
        d30_vs_8k = to_float(d30 or {}, 'success_rate_mean') - to_float(d8 or {}, 'success_rate_mean')
        dagger_vs_bc = to_float(dagger_bc or {}, 'success_rate_mean') - to_float(bc or {}, 'success_rate_mean')
        base_counts = parse_reason_counts((best_learned or d30 or dagger_bc or {}).get('fail_reasons', '{}'))
        dominant = dominant_reason(base_counts)
        rows.append({
            'research_line': '1-feasibility-conditioned-representation',
            'topology': topo,
            'best_learned_method': (best_learned or {}).get('method', '-'),
            'best_learned_sr': f'{learned_sr:.6f}' if best_learned else '',
            'best_heuristic_method': (best_heuristic or {}).get('method', '-'),
            'best_heuristic_sr': f'{heuristic_sr:.6f}' if best_heuristic else '',
            'learned_minus_heuristic_pp': f'{pct_value(learned_sr - heuristic_sr):+.2f}' if best_learned and best_heuristic else '',
            'random_sr': f"{to_float(random_row or {}, 'success_rate_mean'):.6f}" if random_row else '',
            'bc_sr': f"{to_float(bc or {}, 'success_rate_mean'):.6f}" if bc else '',
            'dagger_bc_sr': f"{to_float(dagger_bc or {}, 'success_rate_mean'):.6f}" if dagger_bc else '',
            'dagger_vs_bc_pp': f'{pct_value(dagger_vs_bc):+.2f}' if bc and dagger_bc else '',
            'dagger_8k_sr': f"{to_float(d8 or {}, 'success_rate_mean'):.6f}" if d8 else '',
            'dagger_30k_sr': f"{to_float(d30 or {}, 'success_rate_mean'):.6f}" if d30 else '',
            'dagger30k_minus_8k_pp': f'{pct_value(d30_vs_8k):+.2f}' if d8 and d30 else '',
            'bc_override': f"{to_float(bc or {}, 'action_overridden_ratio_mean'):.6f}" if bc else '',
            'dagger_8k_override': f"{to_float(d8 or {}, 'action_overridden_ratio_mean'):.6f}" if d8 else '',
            'dagger_30k_override': f"{to_float(d30 or {}, 'action_overridden_ratio_mean'):.6f}" if d30 else '',
            'dominant_residual_failure': dominant,
            'interpretation': fcgp_interpretation(learned_sr - heuristic_sr, d30_vs_8k, dagger_vs_bc, dominant),
        })
    return rows


def failure_interpretation(topo, base_counts, shield_counts, delta_sr):
    reduced = reason_changes(base_counts, shield_counts, sign='reduction')
    increased = reason_changes(base_counts, shield_counts, sign='increase')
    dominant = dominant_reason(base_counts)
    if 'max_hops_exceeded' in base_counts and shield_counts.get('max_hops_exceeded', 0) < base_counts.get('max_hops_exceeded', 0):
        mechanism = 'shield mainly repairs long-path/hop-budget failures'
    elif 'deadline_violation' in base_counts and shield_counts.get('deadline_violation', 0) < base_counts.get('deadline_violation', 0):
        mechanism = 'shield mainly removes deadline-risky next hops'
    elif 'no_legal_action' in shield_counts and shield_counts.get('no_legal_action', 0) > base_counts.get('no_legal_action', 0):
        mechanism = 'shield trades selected-risk reduction for downstream no-legal-action cost'
    else:
        mechanism = 'shield effect is mixed and should be interpreted by paired seeds'
    implication = 'positive deployment candidate' if delta_sr > 0 else 'needs cost gate or abstention rule'
    return f'{topo}: {mechanism}; reduced={reduced}; increased={increased}; dominant_base={dominant}; {implication}'


def build_failure_topology_matrix(input_dir):
    stats_rows = read_csv(
        os.path.join(input_dir, 'risk_shield_policy_nearmiss_mixed_evidence_triggered_default_paired_stats_1000x10.csv')
    )
    rows = []
    for row in sorted(stats_rows, key=lambda item: (TOPOLOGY_ORDER.get(item.get('topology'), 99), item.get('topology', ''))):
        base_counts = parse_reason_counts(row.get('base_fail_reasons', '{}'))
        shield_counts = parse_reason_counts(row.get('shield_fail_reasons', '{}'))
        base_total = sum(base_counts.values())
        shield_total = sum(shield_counts.values())
        dominant_base = dominant_reason(base_counts)
        dominant_shield = dominant_reason(shield_counts)
        delta_sr = to_float(row, 'delta_mean')
        rows.append({
            'research_line': '2-failure-mode-aware-learning',
            'topology': row.get('topology', ''),
            'base_sr': f"{to_float(row, 'base_mean'):.6f}",
            'shield_sr': f"{to_float(row, 'shield_mean'):.6f}",
            'delta_sr_pp': f'{pct_value(delta_sr):+.2f}',
            'ci95_pp': f"[{pct_value(to_float(row, 'delta_ci95_low')):+.2f},{pct_value(to_float(row, 'delta_ci95_high')):+.2f}]",
            'effect_label': row.get('effect_label', ''),
            'base_failures': str(base_total),
            'shield_failures': str(shield_total),
            'failure_delta': f'{shield_total - base_total:+d}',
            'dominant_base_failure': dominant_base,
            'dominant_base_failure_count': str(dominant_count(base_counts, dominant_base)),
            'dominant_shield_failure': dominant_shield,
            'dominant_shield_failure_count': str(dominant_count(shield_counts, dominant_shield)),
            'reduced_modes': reason_changes(base_counts, shield_counts, sign='reduction'),
            'increased_modes': reason_changes(base_counts, shield_counts, sign='increase'),
            'interpretation': failure_interpretation(row.get('topology', ''), base_counts, shield_counts, delta_sr),
        })
    return rows


def morphology_hypothesis(row):
    topo = row['topology']
    dominant = row['dominant_base_failure']
    mean_dist = float(row.get('mean_dist_to_compute', 0.0))
    max_dist = float(row.get('max_dist_to_compute', 0.0))
    density = float(row.get('edge_density', 0.0))
    std_degree = float(row.get('std_degree', 0.0))
    if dominant == 'max_hops_exceeded' or max_dist >= 5.0:
        return 'long compute distance and sparse reachability make remaining-hop awareness central'
    if dominant == 'deadline_violation' and topo == 'Labyrinth_MEC_200':
        return 'corridor-like paths create deadline tails even when legal actions remain'
    if dominant == 'deadline_violation' and std_degree > 3.0:
        return 'degree heterogeneity makes most cases easy but creates rare deadline-risk tails around bottleneck transitions'
    if dominant == 'no_legal_action' or density < 0.03:
        return 'resource exhaustion creates downstream dead ends; interventions must consider no-legal-action cost'
    if mean_dist <= 2.0:
        return 'compute is usually nearby, so residual risk is driven by local resource contention'
    return 'morphology signal is weak; treat as calibration/support feature rather than causal proof'


def shield_implication(row):
    delta = float(row['delta_sr_pp'])
    increased = row.get('increased_modes', '')
    if delta > 0.2 and 'max_hops_exceeded' in row.get('reduced_modes', ''):
        return 'high-value shield target; prioritize hop-budget risk labels'
    if delta > 0.1 and 'deadline_violation' in row.get('reduced_modes', ''):
        return 'high-value shield target; prioritize deadline-risk labels'
    if 'no_legal_action' in increased:
        return 'deploy behind cost gate or viability-aware fallback'
    if delta > 0.0:
        return 'safe small positive; keep conservative threshold'
    return 'do not force deployment without topology-specific validation'


def build_morphology_rows(input_dir, train_config, task_config, seed):
    failure_rows = build_failure_topology_matrix(input_dir)
    failure_by_topology = {row['topology']: row for row in failure_rows}
    train_cfg = load_yaml(train_config)
    task_cfg = load_yaml(task_config)
    rows = []
    for topo in sorted(failure_by_topology, key=lambda name: (TOPOLOGY_ORDER.get(name, 99), name)):
        try:
            descriptor, vector = topology_descriptor_for_name(topo, task_cfg, train_cfg, None, seed)
            descriptor_status = 'ok'
        except Exception as exc:  # pragma: no cover - defensive report path
            descriptor = {}
            vector = []
            descriptor_status = f'error:{type(exc).__name__}'
        failure = failure_by_topology[topo]
        row = {
            'research_line': '3-topology-morphology-generalization',
            'topology': topo,
            'morphology_family': TOPOLOGY_FAMILY.get(topo, 'unknown'),
            'descriptor_status': descriptor_status,
            'node_num': f"{descriptor.get('node_num', 0.0):.0f}",
            'edge_count': f"{descriptor.get('edge_count', 0.0):.0f}",
            'mean_degree': f"{descriptor.get('mean_degree', 0.0):.4f}",
            'std_degree': f"{descriptor.get('std_degree', 0.0):.4f}",
            'max_degree': f"{descriptor.get('max_degree', 0.0):.4f}",
            'edge_density': f"{descriptor.get('edge_density', 0.0):.6f}",
            'compute_density': f"{descriptor.get('compute_density', 0.0):.6f}",
            'high_bw_fraction': f"{descriptor.get('high_bw_fraction', 0.0):.6f}",
            'mean_dist_to_compute': f"{descriptor.get('mean_dist_to_compute', 0.0):.4f}",
            'max_dist_to_compute': f"{descriptor.get('max_dist_to_compute', 0.0):.4f}",
            'hop_budget': f"{descriptor.get('hop_budget', 0.0):.0f}",
            'descriptor_vector': json.dumps([round(float(item), 6) for item in vector]),
            'dominant_base_failure': failure['dominant_base_failure'],
            'base_failures': failure['base_failures'],
            'failure_delta': failure['failure_delta'],
            'delta_sr_pp': failure['delta_sr_pp'],
            'reduced_modes': failure['reduced_modes'],
            'increased_modes': failure['increased_modes'],
        }
        row['morphology_risk_hypothesis'] = morphology_hypothesis(row)
        row['shield_policy_implication'] = shield_implication(row)
        rows.append(row)
    return rows


def pearson(xs, ys):
    if len(xs) < 2 or len(xs) != len(ys):
        return 0.0
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    den_x = math.sqrt(sum((x - mean_x) ** 2 for x in xs))
    den_y = math.sqrt(sum((y - mean_y) ** 2 for y in ys))
    if den_x == 0.0 or den_y == 0.0:
        return 0.0
    return num / (den_x * den_y)


def build_descriptor_correlations(morphology_rows):
    descriptor_keys = [
        'node_num',
        'edge_count',
        'mean_degree',
        'std_degree',
        'max_degree',
        'edge_density',
        'compute_density',
        'high_bw_fraction',
        'mean_dist_to_compute',
        'max_dist_to_compute',
    ]
    target_extractors = {
        'delta_sr_pp': lambda row: float(row['delta_sr_pp']),
        'base_failures': lambda row: float(row['base_failures']),
        'failure_delta': lambda row: float(row['failure_delta']),
    }
    rows = []
    for target, extractor in target_extractors.items():
        ys = [extractor(row) for row in morphology_rows]
        for key in descriptor_keys:
            xs = [float(row[key]) for row in morphology_rows]
            corr = pearson(xs, ys)
            rows.append({
                'research_line': '3-topology-morphology-generalization',
                'target': target,
                'descriptor': key,
                'pearson_r_exploratory_n6': f'{corr:.4f}',
                'abs_r': f'{abs(corr):.4f}',
                'interpretation_scope': 'exploratory only; six topology families, use as hypothesis generator',
            })
    return sorted(rows, key=lambda row: -float(row['abs_r']))


def build_markdown(feature_rows, fcgp_rows, failure_rows, morphology_rows, corr_rows):
    feature_table = markdown_table(
        ['Feature Group', 'Signal', 'Failure Target', 'Source'],
        [
            [
                row['feature_group'],
                row['implementation_signal'],
                row['failure_mode_target'],
                row['source_path'],
            ]
            for row in feature_rows
        ],
    )
    fcgp_table = markdown_table(
        ['Topology', 'Best Learned', 'Best Heuristic', 'Learned-Heuristic', 'DAgger30k-8k', 'DAgger-BC', 'Residual Failure'],
        [
            [
                row['topology'],
                f"{row['best_learned_method']} ({fmt_pct(float(row['best_learned_sr'])) if row['best_learned_sr'] else '-'})",
                f"{row['best_heuristic_method']} ({fmt_pct(float(row['best_heuristic_sr'])) if row['best_heuristic_sr'] else '-'})",
                f"{row['learned_minus_heuristic_pp']} pp" if row['learned_minus_heuristic_pp'] else '-',
                f"{row['dagger30k_minus_8k_pp']} pp" if row['dagger30k_minus_8k_pp'] else '-',
                f"{row['dagger_vs_bc_pp']} pp" if row['dagger_vs_bc_pp'] else '-',
                row['dominant_residual_failure'],
            ]
            for row in fcgp_rows
        ],
    )
    failure_table = markdown_table(
        ['Topology', 'Base SR', 'Shield SR', 'Delta', 'Failures', 'Reduced Modes', 'Increased Modes'],
        [
            [
                row['topology'],
                fmt_pct(float(row['base_sr'])),
                fmt_pct(float(row['shield_sr'])),
                f"{row['delta_sr_pp']} pp",
                f"{row['base_failures']} -> {row['shield_failures']} ({row['failure_delta']})",
                row['reduced_modes'],
                row['increased_modes'],
            ]
            for row in failure_rows
        ],
    )
    morphology_table = markdown_table(
        ['Topology', 'Family', 'Nodes', 'Mean Degree', 'Density', 'Dist To Compute', 'Dominant Failure', 'Hypothesis'],
        [
            [
                row['topology'],
                row['morphology_family'],
                row['node_num'],
                row['mean_degree'],
                row['edge_density'],
                f"{row['mean_dist_to_compute']}/{row['max_dist_to_compute']}",
                row['dominant_base_failure'],
                row['morphology_risk_hypothesis'],
            ]
            for row in morphology_rows
        ],
    )
    corr_table = markdown_table(
        ['Target', 'Descriptor', 'r', 'Scope'],
        [
            [
                row['target'],
                row['descriptor'],
                row['pearson_r_exploratory_n6'],
                row['interpretation_scope'],
            ]
            for row in corr_rows[:12]
        ],
    )
    return '\n'.join([
        '# Deep Research Tables: Lines 1-3',
        '',
        'Generated from existing evaluation CSV files and topology descriptors.',
        '',
        '## 1. Feasibility-Conditioned Representation',
        '',
        feature_table,
        '',
        '## 1. FCGP/DAgger Evidence Summary',
        '',
        fcgp_table,
        '',
        '## 2. Failure-Mode-Aware Analysis',
        '',
        failure_table,
        '',
        '## 3. Topology Morphology Generalization',
        '',
        morphology_table,
        '',
        '## 3. Exploratory Descriptor Correlations',
        '',
        corr_table,
        '',
        'Interpretation: descriptor correlations use only six topology families and are hypothesis-generating, not causal proof.',
        '',
    ])


def run(args):
    input_dir = args.input_dir
    feature_rows = feature_inventory_rows()
    fcgp_rows = build_fcgp_evidence(input_dir)
    failure_rows = build_failure_topology_matrix(input_dir)
    morphology_rows = build_morphology_rows(input_dir, args.train_config, args.task_config, args.seed)
    corr_rows = build_descriptor_correlations(morphology_rows)

    outputs = {key: os.path.join(input_dir, filename) for key, filename in DEFAULT_OUTPUTS.items()}
    write_csv(outputs['feature_inventory'], feature_rows)
    write_csv(outputs['fcgp_evidence'], fcgp_rows)
    write_csv(outputs['failure_topology'], failure_rows)
    write_csv(outputs['morphology'], morphology_rows)
    write_csv(outputs['descriptor_correlations'], corr_rows)

    with open(outputs['markdown'], 'w') as f:
        f.write(build_markdown(feature_rows, fcgp_rows, failure_rows, morphology_rows, corr_rows))

    summary = {
        'input_dir': input_dir,
        'train_config': args.train_config,
        'task_config': args.task_config,
        'seed': args.seed,
        'outputs': outputs,
        'row_counts': {
            'feature_inventory': len(feature_rows),
            'fcgp_evidence': len(fcgp_rows),
            'failure_topology': len(failure_rows),
            'morphology': len(morphology_rows),
            'descriptor_correlations': len(corr_rows),
        },
        'research_lines': {
            '1': 'feasibility-conditioned graph policy representation',
            '2': 'failure-mode-aware learning and analysis',
            '3': 'topology morphology generalization',
        },
    }
    with open(outputs['json_summary'], 'w') as f:
        json.dump(summary, f, indent=2)
    return outputs


def main():
    parser = argparse.ArgumentParser(description='Generate deep-research evidence tables for paper innovation lines.')
    parser.add_argument('--input-dir', default=DEFAULT_INPUT_DIR)
    parser.add_argument('--train-config', default=DEFAULT_TRAIN_CONFIG)
    parser.add_argument('--task-config', default=DEFAULT_TASK_CONFIG)
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()
    outputs = run(args)
    print('Saved deep research outputs:')
    for key, path in outputs.items():
        print(f'  {key}: {path}')


if __name__ == '__main__':
    main()
