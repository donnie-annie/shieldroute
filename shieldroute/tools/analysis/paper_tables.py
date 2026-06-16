import argparse
import csv
import json
import os
from collections import defaultdict


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
MACRO_ROOT = os.path.abspath(os.path.join(THIS_DIR, '../..'))
DEFAULT_INPUT_DIR = os.path.join(MACRO_ROOT, 'analysis', 'effect_validation')
DEFAULT_OUTPUT = os.path.join(DEFAULT_INPUT_DIR, 'paper_tables.md')


KEY_COLUMNS = [
    'success_rate_mean',
    'success_throughput_mean',
    'admission_wait_time_fraction_mean',
    'action_overridden_ratio_mean',
    'completion_time_mean',
]


def read_csv(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def to_float(row, key, default=0.0):
    try:
        value = row.get(key, '')
        if value in ('', None):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def pct(value):
    return f'{100.0 * value:.2f}%'


def fixed(value, digits=4):
    return f'{value:.{digits}f}'


def pct_or_dash(row, key):
    if row is None or row.get(key, '') in ('', None):
        return '-'
    return pct(to_float(row, key))


def fixed_or_dash(row, key, digits=4):
    if row is None or row.get(key, '') in ('', None):
        return '-'
    return fixed(to_float(row, key), digits)


def learned_admission_sla_score(row):
    if row.get('learned_admission_sla_score_mean') not in ('', None):
        return to_float(row, 'learned_admission_sla_score_mean')
    return (
        to_float(row, 'learned_admission_offered_success_rate_mean')
        - 0.25 * to_float(row, 'learned_admission_drop_fraction_mean')
        - 0.25 * to_float(row, 'admission_wait_time_fraction_mean')
        - to_float(row, 'learned_admission_deadline_drop_fraction_mean')
        - to_float(row, 'learned_admission_unsafe_accept_ratio_mean')
    )


def load_existing(input_dir):
    files = {
        'dagger_vs_bc_no_wait': 'dagger_vs_bc_key_no_wait_1000x3.csv',
        'dagger_vs_bc_wait': 'dagger_vs_bc_key_wait_1000x3.csv',
        'dagger_8k_vs_30k_no_wait': 'dagger_8k_vs_30k_key_no_wait_1000x3.csv',
        'dagger_8k_vs_30k_wait': 'dagger_8k_vs_30k_key_wait_1000x3.csv',
        'standard_no_wait': 'dagger_vs_bc_standard_no_wait_200x5.csv',
        'standard_wait': 'dagger_vs_bc_standard_wait_200x5.csv',
        'stress_no_wait': 'dagger_8k_vs_30k_stress_no_wait_200x3.csv',
        'ppo_30k_wait': 'wait_ppo_30k_abi_key_wait_1000x3.csv',
        'ppo_30k_no_wait': 'wait_ppo_30k_abi_key_no_wait_1000x3.csv',
        'pure_no_fallback_abi': 'pure_no_fallback_abi_1000x5.csv',
        'pure_no_fallback_gea_dial': 'pure_no_fallback_gea_dial_1000x5.csv',
        'pure_no_fallback_smoke': 'pure_no_fallback_smoke_100x1.csv',
        'dagger_30k_vs_90k_pure': 'dagger_30k_vs_90k_pure_no_wait_1000x3.csv',
        'dagger_30k_vs_90k_system_no_wait': 'dagger_30k_vs_90k_system_no_wait_1000x3.csv',
        'dagger_30k_vs_90k_system_wait': 'dagger_30k_vs_90k_system_wait_1000x3.csv',
        'dagger_30k_90k_130k_pure': 'dagger_30k_90k_130k_pure_no_wait_1000x3.csv',
        'dagger_30k_90k_130k_system_no_wait': 'dagger_30k_90k_130k_system_no_wait_1000x3.csv',
        'dagger_30k_90k_130k_system_wait': 'dagger_30k_90k_130k_system_wait_1000x3.csv',
        'baseline_key_no_wait': 'baseline_comparison_key_no_wait_1000x3.csv',
        'baseline_key_wait': 'baseline_comparison_key_wait_1000x3.csv',
        'pressure_abi_duration_no_wait': 'pressure_sweep_abi_duration_no_wait_300x2.csv',
        'pressure_abi_duration_wait': 'pressure_sweep_abi_duration_wait_300x2.csv',
        'pressure_gea_dial_duration_no_wait': 'pressure_sweep_gea_dial_duration_no_wait_300x2.csv',
        'pressure_gea_dial_duration_wait': 'pressure_sweep_gea_dial_duration_wait_300x2.csv',
        'pressure_key_bandwidth_no_wait': 'pressure_sweep_key_bandwidth_no_wait_200x2.csv',
        'pressure_abi_bandwidth_no_wait_formal': 'pressure_sweep_abi_bandwidth_no_wait_1000x3.csv',
        'oracle_abi_no_wait': 'oracle_baseline_abi_no_wait_100x2.csv',
        'risk_shield_abi_baseline': 'risk_shield_abi_baseline_300x2.csv',
        'risk_shield_abi_eval': 'risk_shield_abi_eval_300x2.csv',
        'risk_shield_cross_topo_baseline': 'risk_shield_cross_topo_baseline_500x2.csv',
        'risk_shield_cross_topo_eval': 'risk_shield_cross_topo_eval_500x2.csv',
        'risk_shield_audit_smoke': 'risk_shield_audit_smoke_100x1.csv',
        'risk_shield_threshold_audit_smoke': 'risk_shield_threshold_audit_smoke_100x1.csv',
        'risk_shield_multitopo_context_threshold_audit_key': (
            'risk_shield_multitopo_context_threshold_audit_key_100x1.csv'
        ),
        'risk_shield_multitopo_context_threshold_audit_large': (
            'risk_shield_multitopo_context_threshold_audit_large_100x1.csv'
        ),
        'risk_shield_multitopo_context_threshold_audit_key_formal': (
            'risk_shield_multitopo_context_threshold_audit_key_500x2.csv'
        ),
        'risk_shield_multitopo_context_threshold_audit_large_formal': (
            'risk_shield_multitopo_context_threshold_audit_large_500x2.csv'
        ),
        'risk_shield_multitopo_context_key_eval': 'risk_shield_multitopo_context_key_eval_500x2.csv',
        'risk_shield_multitopo_context_large_eval': 'risk_shield_multitopo_context_large_eval_500x2.csv',
        'risk_shield_multitopo_context_large_baseline': (
            'risk_shield_multitopo_context_large_baseline_500x2.csv'
        ),
        'risk_shield_multitopo_context_tail_weighted_threshold_audit_key': (
            'risk_shield_multitopo_context_tail_weighted_threshold_audit_key_500x2.csv'
        ),
        'risk_shield_multitopo_context_tail_weighted_threshold_audit_large': (
            'risk_shield_multitopo_context_tail_weighted_threshold_audit_large_500x2.csv'
        ),
        'risk_shield_multitopo_context_tail_weighted_key_eval': (
            'risk_shield_multitopo_context_tail_weighted_key_eval_500x2.csv'
        ),
        'risk_shield_multitopo_context_tail_weighted_large_eval': (
            'risk_shield_multitopo_context_tail_weighted_large_eval_500x2.csv'
        ),
        'risk_shield_policy_context_tail_weighted_threshold_audit_key': (
            'risk_shield_policy_context_tail_weighted_threshold_audit_key_500x2.csv'
        ),
        'risk_shield_policy_context_tail_weighted_threshold_audit_large': (
            'risk_shield_policy_context_tail_weighted_threshold_audit_large_500x2.csv'
        ),
        'risk_shield_policy_context_tail_weighted_key_eval': (
            'risk_shield_policy_context_tail_weighted_key_eval_500x2.csv'
        ),
        'risk_shield_policy_context_tail_weighted_large_eval': (
            'risk_shield_policy_context_tail_weighted_large_eval_500x2.csv'
        ),
        'risk_shield_active_tail_policy_context_threshold_audit_all': (
            'risk_shield_active_tail_policy_context_threshold_audit_all_ext_500x2.csv'
        ),
        'risk_shield_active_tail_policy_context_key_eval': (
            'risk_shield_active_tail_policy_context_key_eval_500x2.csv'
        ),
        'risk_shield_active_tail_policy_context_large_eval': (
            'risk_shield_active_tail_policy_context_large_eval_500x2.csv'
        ),
        'risk_shield_stress_mixed_policy_context_threshold_audit_key': (
            'risk_shield_stress_mixed_policy_context_threshold_audit_key_500x2.csv'
        ),
        'risk_shield_stress_mixed_policy_context_threshold_audit_large': (
            'risk_shield_stress_mixed_policy_context_threshold_audit_large_500x2.csv'
        ),
        'risk_shield_stress_mixed_policy_context_key_eval': (
            'risk_shield_stress_mixed_policy_context_key_eval_500x2.csv'
        ),
        'risk_shield_stress_mixed_policy_context_large_eval': (
            'risk_shield_stress_mixed_policy_context_large_eval_500x2.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_policy_context_threshold_audit_key': (
            'risk_shield_policy_nearmiss_mixed_policy_context_threshold_audit_key_500x2.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_policy_context_threshold_audit_large': (
            'risk_shield_policy_nearmiss_mixed_policy_context_threshold_audit_large_refined_500x2.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_policy_context_key_eval': (
            'risk_shield_policy_nearmiss_mixed_policy_context_key_eval_500x2.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_policy_context_large_eval': (
            'risk_shield_policy_nearmiss_mixed_policy_context_large_eval_ba014_500x2.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_ba_audit_formal': (
            'risk_shield_policy_nearmiss_mixed_ba_threshold_refine_1000x3.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_ba_eval_formal': (
            'risk_shield_policy_nearmiss_mixed_ba_eval_thr014_1000x3.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_ba1000_audit_smoke': (
            'risk_shield_policy_nearmiss_mixed_ba1000_audit_300x2.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_ba1000_eval_smoke': (
            'risk_shield_policy_nearmiss_mixed_ba1000_eval_thr014_300x2.csv'
        ),
        'dagger30k_pure_base_ba1000_unseen': (
            'dagger30k_pure_base_ba1000_unseen_300x2.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_conformal_ba1000_unseen': (
            'risk_shield_policy_nearmiss_mixed_conformal_ba1000_unseen_300x2.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_topology_conditioned_ba1000_unseen': (
            'risk_shield_policy_nearmiss_mixed_topology_conditioned_ba1000_unseen_300x2.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_topology_conditioned_waxman_unseen': (
            'risk_shield_policy_nearmiss_mixed_topology_conditioned_waxman_unseen_300x2.csv'
        ),
        'dagger30k_pure_base_waxman_unseen': (
            'dagger30k_pure_base_waxman_unseen_300x2.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_calibrated_test': (
            'risk_shield_policy_nearmiss_mixed_calibrated_test_500x3.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_threshold_tradeoff': (
            'risk_shield_policy_nearmiss_mixed_threshold_tradeoff_500x2.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_evidence_thresholds': (
            'risk_shield_policy_nearmiss_mixed_evidence_thresholds_500x2.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_raw_calibration': (
            'risk_shield_policy_nearmiss_mixed_raw_calibration_500x2.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_conformal_thresholds': (
            'risk_shield_policy_nearmiss_mixed_conformal_thresholds_500x2.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_targeted_conformal_thresholds': (
            'risk_shield_policy_nearmiss_mixed_targeted_conformal_thresholds_500x2.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_topology_conditioned_thresholds': (
            'risk_shield_policy_nearmiss_mixed_topology_conditioned_thresholds.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_topology_conditioned_loo_prior_thresholds': (
            'risk_shield_policy_nearmiss_mixed_topology_conditioned_loo_prior_thresholds.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_topology_conditioned_loo_prior_eval': (
            'risk_shield_policy_nearmiss_mixed_topology_conditioned_loo_prior_eval_300x2.csv'
        ),
        'dagger30k_pure_base_loo_prior_eval': (
            'dagger30k_pure_base_loo_prior_eval_300x2.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_conformal_test_formal': (
            'risk_shield_policy_nearmiss_mixed_conformal_test_1000x5.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_conformal_paired_stats': (
            'risk_shield_policy_nearmiss_mixed_conformal_paired_stats_1000x5.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_targeted_conformal_test_formal': (
            'risk_shield_policy_nearmiss_mixed_targeted_conformal_test_1000x5.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_targeted_conformal_paired_stats': (
            'risk_shield_policy_nearmiss_mixed_targeted_conformal_paired_stats_1000x5.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_targeted_conformal_test_extra': (
            'risk_shield_policy_nearmiss_mixed_targeted_conformal_test_extra_1000x5.csv'
        ),
        'dagger30k_pure_base_targeted_conformal_extra': (
            'dagger30k_pure_base_targeted_conformal_extra_1000x5.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_targeted_conformal_extra_paired_stats': (
            'risk_shield_policy_nearmiss_mixed_targeted_conformal_extra_paired_stats_1000x5.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_evidence_triggered_plan': (
            'risk_shield_policy_nearmiss_mixed_evidence_triggered_plan_v2.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_evidence_triggered_conformal_thresholds': (
            'risk_shield_policy_nearmiss_mixed_evidence_triggered_conformal_thresholds.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_evidence_triggered_ba_eval': (
            'risk_shield_policy_nearmiss_mixed_evidence_triggered_ba_eval_1000x10.csv'
        ),
        'dagger30k_pure_base_ba_eval': (
            'dagger30k_pure_base_ba_eval_1000x10.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_evidence_triggered_ba_paired_stats': (
            'risk_shield_policy_nearmiss_mixed_evidence_triggered_ba_paired_stats_1000x10.csv'
        ),
        'dagger30k_pure_base_evidence_triggered_default': (
            'dagger30k_pure_base_evidence_triggered_default_1000x10.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_evidence_triggered_default': (
            'risk_shield_policy_nearmiss_mixed_evidence_triggered_default_1000x10.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_evidence_triggered_default_paired_stats': (
            'risk_shield_policy_nearmiss_mixed_evidence_triggered_default_paired_stats_1000x10.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_confidence_thresholds': (
            'risk_shield_policy_nearmiss_mixed_confidence_thresholds.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_confidence_test': (
            'risk_shield_policy_nearmiss_mixed_confidence_test_1000x5.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_confidence_paired_stats': (
            'risk_shield_policy_nearmiss_mixed_confidence_paired_stats_1000x5.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_cost_gate_decision': (
            'risk_shield_policy_nearmiss_mixed_cost_gate_decision_from_45_49.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_cost_gated_default_extra': (
            'risk_shield_policy_nearmiss_mixed_cost_gated_default_extra_1000x5.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_cost_gated_default_extra_paired_stats': (
            'risk_shield_policy_nearmiss_mixed_cost_gated_default_extra_paired_stats_1000x5.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_calibrated_test_formal': (
            'risk_shield_policy_nearmiss_mixed_calibrated_test_1000x5.csv'
        ),
        'dagger30k_pure_base_calibrated_test_formal': (
            'dagger30k_pure_base_calibrated_test_1000x5.csv'
        ),
        'risk_shield_policy_nearmiss_mixed_formal_paired_stats': (
            'risk_shield_policy_nearmiss_mixed_formal_paired_stats_1000x5.csv'
        ),
        'hier_admission_baseline_wait': 'hier_admission_baseline_wait_abi_300x2.csv',
        'hier_admission_risk_shield': 'hier_admission_risk_shield_abi_eval_300x2.csv',
        'advanced_sim_smoke': 'advanced_sim_smoke.csv',
        'advanced_sim_cross_topo': 'advanced_sim_cross_topo_200x2.csv',
        'sfc_metrics_cross_topo': 'sfc_metrics_cross_topo_200x2.csv',
        'queue_aware_admission_smoke': 'queue_aware_admission_smoke_80x1.csv',
        'queue_aware_admission_cross_topo': 'queue_aware_admission_cross_topo_200x2.csv',
        'queue_aware_admission_size8_cross_topo': 'queue_aware_admission_size8_cross_topo_200x2.csv',
        'learned_admission_ksp': 'learned_admission_ksp_safe_fallback_cross_topo_200x2.csv',
        'learned_admission_safe': 'learned_admission_safe_cross_topo_200x2.csv',
        'two_stage_admission_ksp_default': 'two_stage_admission_ksp_cross_topo_200x2.csv',
        'two_stage_admission_ksp_high_threshold': 'two_stage_admission_ksp_high_threshold_cross_topo_200x2.csv',
        'two_stage_admission_ksp_gate065': 'two_stage_admission_ksp_gate065_cross_topo_200x2.csv',
        'counterfactual_admission_smoke_v1': 'counterfactual_admission_smoke_eval_100x1.csv',
        'counterfactual_admission_smoke_v2': 'counterfactual_admission_smoke_v2_eval_100x1.csv',
        'counterfactual_admission_arrival_smoke_v1': 'counterfactual_admission_arrival_smoke_v1_eval_100x1.csv',
        'counterfactual_admission_arrival_smoke_v2': 'counterfactual_admission_arrival_smoke_v2_eval_100x1.csv',
        'counterfactual_admission_arrival_balanced_smoke': 'counterfactual_admission_arrival_balanced_smoke_eval_100x1.csv',
        'counterfactual_admission_arrival_balanced_drop50': 'counterfactual_admission_arrival_balanced_calibrated_drop50_eval_100x1.csv',
        'counterfactual_admission_arrival_balanced_drop20': 'counterfactual_admission_arrival_balanced_calibrated_drop20_eval_100x1.csv',
        'counterfactual_admission_arrival_balanced_drop50_waitm05': 'counterfactual_admission_arrival_balanced_calibrated_drop50_waitm05_eval_100x1.csv',
        'counterfactual_admission_arrival_pressure_smoke': 'counterfactual_admission_arrival_pressure_smoke_eval_100x1.csv',
        'counterfactual_admission_arrival_pressure_drop50': 'counterfactual_admission_arrival_pressure_drop50_eval_100x1.csv',
        'counterfactual_admission_arrival_pressure_sla_wait20': 'counterfactual_admission_arrival_pressure_sla2_drop50_wait20_eval_100x1.csv',
        'counterfactual_admission_arrival_pressure_sla_wait35': 'counterfactual_admission_arrival_pressure_sla2_drop50_wait35_eval_100x1.csv',
        'counterfactual_admission_pressure_sla_sweep_smoke': 'counterfactual_admission_pressure_sla_sweep_smoke_30x1.csv',
        'graph_transformer': 'bc_graph_transformer_eval_100x2.csv',
        'bc_safe_wait': 'bc_safe_wait_eval_100x2.csv',
        'trace_driven_smoke': 'trace_driven_smoke.csv',
        'trace_driven_geant_real': 'trace_driven_geant_real_1000x3.csv',
        'trace_driven_abilene_real': 'trace_driven_abilene_real_1000x3.csv',
        'trace_expanded_waxman300_pressure': 'trace_expanded_waxman300_geant_alibaba_pressure_scaledcap_500x2.csv',
        'trace_expanded_ba300_pressure': 'trace_expanded_ba300_abilene_alibaba_pressure_scaledcap_500x2.csv',
        'trace_expanded_waxman1000_alibaba_smoke': 'trace_expanded_waxman1000_geant_alibaba_pressure_scaledcap_100x1.csv',
        'trace_expanded_ba1000_alibaba_smoke': 'trace_expanded_ba1000_abilene_alibaba_pressure_scaledcap_100x1.csv',
        'deep_research_feature_inventory': 'deep_research_feature_inventory.csv',
        'deep_research_fcgp_evidence': 'deep_research_fcgp_evidence.csv',
        'deep_research_failure_topology': 'deep_research_failure_mode_topology_matrix.csv',
        'deep_research_morphology': 'deep_research_topology_morphology_correlation.csv',
        'deep_research_descriptor_correlations': 'deep_research_morphology_descriptor_correlations.csv',
    }
    loaded = {}
    missing = []
    for name, filename in files.items():
        path = os.path.join(input_dir, filename)
        if os.path.exists(path):
            loaded[name] = read_csv(path)
        else:
            loaded[name] = []
            missing.append(filename)
    return loaded, missing


def rows_by_topology(rows):
    by_topo = defaultdict(list)
    for row in rows:
        by_topo[row.get('topology', '')].append(row)
    return by_topo


def find_row(rows, topology, method):
    for row in rows:
        if row.get('topology') == topology and row.get('method') == method:
            return row
    return None


def best_row(rows, topology, methods, metric='success_throughput_mean'):
    candidates = [find_row(rows, topology, method) for method in methods]
    candidates = [row for row in candidates if row is not None]
    if not candidates:
        return None
    return max(candidates, key=lambda row: to_float(row, metric))


def markdown_table(headers, rows):
    if not rows:
        return '_No data available._\n'
    lines = [
        '| ' + ' | '.join(headers) + ' |',
        '| ' + ' | '.join(['---'] * len(headers)) + ' |',
    ]
    for row in rows:
        lines.append('| ' + ' | '.join(row) + ' |')
    return '\n'.join(lines) + '\n'


def make_mechanism_scope_table():
    return markdown_table(
        ['Mechanism', 'Decision', 'Evidence', 'Next Use'],
        [
            [
                'FCGP-DAgger + feasibility expert',
                'Keep as core',
                'Best-supported pure-policy mechanism; lowers override and stays competitive under no_wait.',
                'Main algorithm and ablations.',
            ],
            [
                'Dual-mode evaluation',
                'Keep as protocol',
                'Separates routing-policy gains from admission pressure control.',
                'Mandatory for every claim.',
            ],
            [
                'Admission wait',
                'Keep as system layer',
                'Improves pressure but changes arrival dynamics.',
                'Report as deployment mechanism, not pure policy gain.',
            ],
            [
                'Risk shield',
                'Keep and audit',
                'Context + tail weighting improves Dial/Labyrinth/BA online while exposing BA tail-risk audit gaps.',
                'Use tail-weighted shield as main safety variant; keep policy-conditioned shield as diagnostic.',
            ],
            [
                'Pressure curves + strong baselines',
                'Keep as evidence',
                'Reveals critical-load regions and prevents fixed-point overclaiming.',
                'Formal evaluation suite.',
            ],
            [
                'Advanced simulator',
                'Keep as environment',
                'Adds service chain, multi-resource, perturbation, and queue pressure.',
                'Top-journal realism scaffold.',
            ],
            [
                'PPO / reward-only / Graph Transformer',
                'Pause',
                'Negative or neutral under current workload.',
                'Mention as negative results, no more mainline tuning.',
            ],
            [
                'Learned admission heads / manual queue policy',
                'Pause as controller',
                'Drop-heavy screening or throughput loss under offered-load accounting.',
                'Retain only as diagnostic data for future SLA-aware admission.',
            ],
        ],
    )


def make_deep_feature_inventory_table(data):
    rows = []
    for row in data['deep_research_feature_inventory']:
        rows.append([
            row.get('feature_group', ''),
            row.get('implementation_signal', ''),
            row.get('failure_mode_target', ''),
            row.get('paper_claim_status', ''),
            row.get('source_path', ''),
        ])
    return markdown_table(
        ['Feature Group', 'Implementation Signal', 'Failure Target', 'Claim Status', 'Source'],
        rows,
    )


def make_deep_fcgp_evidence_table(data):
    rows = []
    for row in data['deep_research_fcgp_evidence']:
        rows.append([
            row.get('topology', ''),
            f"{row.get('best_learned_method', '')} ({pct(to_float(row, 'best_learned_sr'))})",
            f"{row.get('best_heuristic_method', '')} ({pct(to_float(row, 'best_heuristic_sr'))})",
            f"{row.get('learned_minus_heuristic_pp', '')} pp",
            f"{row.get('dagger30k_minus_8k_pp', '')} pp" if row.get('dagger30k_minus_8k_pp', '') else '-',
            f"{row.get('dagger_vs_bc_pp', '')} pp" if row.get('dagger_vs_bc_pp', '') else '-',
            pct_or_dash(row, 'bc_override'),
            pct_or_dash(row, 'dagger_30k_override'),
            row.get('dominant_residual_failure', ''),
        ])
    return markdown_table(
        [
            'Topology',
            'Best Learned',
            'Best Heuristic',
            'Learned - Heuristic',
            '30k - 8k DAgger',
            'DAgger - BC',
            'BC Override',
            '30k Override',
            'Residual Failure',
        ],
        rows,
    )


def make_deep_failure_topology_table(data):
    rows = []
    for row in data['deep_research_failure_topology']:
        rows.append([
            row.get('topology', ''),
            pct(to_float(row, 'base_sr')),
            pct(to_float(row, 'shield_sr')),
            f"{row.get('delta_sr_pp', '')} pp",
            row.get('ci95_pp', ''),
            f"{row.get('base_failures', '')} -> {row.get('shield_failures', '')} ({row.get('failure_delta', '')})",
            row.get('dominant_base_failure', ''),
            row.get('reduced_modes', ''),
            row.get('increased_modes', ''),
        ])
    return markdown_table(
        [
            'Topology',
            'Base SR',
            'Shield SR',
            'Delta',
            'CI95',
            'Failures',
            'Dominant Base Failure',
            'Reduced Modes',
            'Increased Modes',
        ],
        rows,
    )


def make_deep_morphology_table(data):
    rows = []
    for row in data['deep_research_morphology']:
        rows.append([
            row.get('topology', ''),
            row.get('morphology_family', ''),
            row.get('node_num', ''),
            row.get('mean_degree', ''),
            row.get('edge_density', ''),
            f"{row.get('mean_dist_to_compute', '')}/{row.get('max_dist_to_compute', '')}",
            row.get('dominant_base_failure', ''),
            f"{row.get('delta_sr_pp', '')} pp",
            row.get('morphology_risk_hypothesis', ''),
            row.get('shield_policy_implication', ''),
        ])
    return markdown_table(
        [
            'Topology',
            'Family',
            'Nodes',
            'Mean Degree',
            'Density',
            'Mean/Max Dist To Compute',
            'Dominant Failure',
            'Shield Delta',
            'Morphology Hypothesis',
            'Policy Implication',
        ],
        rows,
    )


def make_deep_descriptor_correlation_table(data, limit=12):
    rows = []
    for row in data['deep_research_descriptor_correlations'][:limit]:
        rows.append([
            row.get('target', ''),
            row.get('descriptor', ''),
            row.get('pearson_r_exploratory_n6', ''),
            row.get('interpretation_scope', ''),
        ])
    return markdown_table(
        ['Target', 'Descriptor', 'Pearson r', 'Scope'],
        rows,
    )


def make_trace_driven_smoke_table(data):
    rows = []
    for row in data['trace_driven_smoke']:
        rows.append([
            row.get('topology', ''),
            row.get('method', ''),
            row_run_label(row),
            pct_or_dash(row, 'success_rate_mean'),
            fixed_or_dash(row, 'success_throughput_mean', 4),
            fixed_or_dash(row, 'completion_time_mean', 4),
            fixed_or_dash(row, 'max_link_util_mean', 4),
            row_fail_reasons(row),
        ])
    return markdown_table(
        ['Topology', 'Method', 'Runs/Tasks', 'SR', 'Success TP', 'Completion', 'Max Link Util', 'Fail Reasons'],
        rows,
    )


def make_trace_driven_real_table(data):
    rows = []
    for dataset_key in ['trace_driven_geant_real', 'trace_driven_abilene_real']:
        for row in data[dataset_key]:
            task_config = row.get('task_config', '')
            if 'alibaba' in task_config:
                workload = 'Alibaba batch'
            else:
                continue
            rows.append([
                row.get('topology', ''),
                workload,
                row.get('method', ''),
                row_run_label(row),
                pct_or_dash(row, 'success_rate_mean'),
                pct_or_dash(row, 'success_rate_ci95'),
                fixed_or_dash(row, 'success_throughput_mean', 4),
                fixed_or_dash(row, 'max_link_util_mean', 4),
                row_fail_reasons(row),
            ])
    return markdown_table(
        ['Topology', 'Workload', 'Method', 'Runs/Tasks', 'SR', '95% CI', 'Success TP', 'Max Link Util', 'Fail Reasons'],
        rows,
    )


def make_trace_expanded_large_table(data):
    labels = {
        'trace_expanded_waxman300_pressure': 'GEANT+Alibaba pressure',
        'trace_expanded_ba300_pressure': 'Abilene+Alibaba pressure',
        'trace_expanded_waxman1000_alibaba_smoke': 'GEANT+Alibaba pressure smoke',
        'trace_expanded_ba1000_alibaba_smoke': 'Abilene+Alibaba pressure smoke',
    }
    rows = []
    for dataset_key, label in labels.items():
        for row in data[dataset_key]:
            rows.append([
                row.get('topology', ''),
                label,
                row.get('method', ''),
                row_run_label(row),
                pct_or_dash(row, 'success_rate_mean'),
                pct_or_dash(row, 'success_rate_ci95'),
                fixed_or_dash(row, 'success_throughput_mean', 4),
                fixed_or_dash(row, 'max_link_util_mean', 4),
                row_fail_reasons(row),
            ])
    return markdown_table(
        ['Target Topology', 'Expanded Trace', 'Method', 'Runs/Tasks', 'SR', '95% CI', 'Success TP', 'Max Link Util', 'Fail Reasons'],
        rows,
    )


def ensure_parent(path):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def make_no_wait_table(data):
    rows = []
    topologies = ['Abi', 'DialtelecomCz', 'GEA']
    no_wait = data['dagger_8k_vs_30k_no_wait']
    bc_rows = data['dagger_vs_bc_no_wait']
    for topo in topologies:
        bc = find_row(bc_rows, topo, 'bc_safe_wait_system')
        d8 = find_row(no_wait, topo, 'dagger_8k_system')
        d30 = find_row(no_wait, topo, 'dagger_30k_system')
        greedy = find_row(no_wait, topo, 'greedy_safe')
        if not any([bc, d8, d30, greedy]):
            continue
        rows.append([
            topo,
            pct(to_float(bc or {}, 'success_rate_mean')),
            pct(to_float(d8 or {}, 'success_rate_mean')),
            pct(to_float(d30 or {}, 'success_rate_mean')),
            pct(to_float(greedy or {}, 'success_rate_mean')),
            pct(to_float(bc or {}, 'action_overridden_ratio_mean')),
            pct(to_float(d8 or {}, 'action_overridden_ratio_mean')),
            pct(to_float(d30 or {}, 'action_overridden_ratio_mean')),
        ])
    return markdown_table(
        [
            'Topology',
            'BC SR',
            'DAgger 8k SR',
            'DAgger 30k SR',
            'Greedy SR',
            'BC Override',
            '8k Override',
            '30k Override',
        ],
        rows,
    )


def make_wait_table(data):
    rows = []
    topologies = ['Abi', 'DialtelecomCz', 'GEA']
    wait_rows = data['dagger_8k_vs_30k_wait']
    bc_rows = data['dagger_vs_bc_wait']
    for topo in topologies:
        bc = find_row(bc_rows, topo, 'bc_safe_wait_wait')
        d8 = find_row(wait_rows, topo, 'dagger_8k_wait')
        d30 = find_row(wait_rows, topo, 'dagger_30k_wait')
        if not any([bc, d8, d30]):
            continue
        best = best_row(wait_rows + bc_rows, topo, ['bc_safe_wait_wait', 'dagger_8k_wait', 'dagger_30k_wait'])
        rows.append([
            topo,
            fixed(to_float(bc or {}, 'success_throughput_mean')),
            fixed(to_float(d8 or {}, 'success_throughput_mean')),
            fixed(to_float(d30 or {}, 'success_throughput_mean')),
            best.get('method', '') if best else '',
            pct(to_float(bc or {}, 'admission_wait_time_fraction_mean')),
            pct(to_float(d8 or {}, 'admission_wait_time_fraction_mean')),
            pct(to_float(d30 or {}, 'admission_wait_time_fraction_mean')),
        ])
    return markdown_table(
        [
            'Topology',
            'BC Success TP',
            'DAgger 8k Success TP',
            'DAgger 30k Success TP',
            'Best TP Method',
            'BC Wait Frac',
            '8k Wait Frac',
            '30k Wait Frac',
        ],
        rows,
    )


def format_metric(row, metric, as_percent=False):
    value = to_float(row or {}, metric)
    return pct(value) if as_percent else fixed(value)


def method_with_metric(row, metric, as_percent=False):
    if row is None:
        return ''
    return f"{row.get('method', '')} ({format_metric(row, metric, as_percent)})"


def make_baseline_summary_table(data):
    rows = []
    specs = [
        (
            'no_wait',
            'baseline_key_no_wait',
            'success_rate_mean',
            True,
            ['dagger30k_pure', 'dagger90k_dial_pure', 'dagger130k_balanced_pure'],
        ),
        (
            'wait',
            'baseline_key_wait',
            'success_throughput_mean',
            False,
            ['dagger90k_dial_wait', 'dagger130k_balanced_wait'],
        ),
    ]
    heuristic_methods = ['greedy_sp', 'greedy_wp', 'greedy_safe']
    for setting, dataset_name, metric, as_percent, learned_methods in specs:
        dataset = data[dataset_name]
        if not dataset:
            continue
        for topo in ['Abi', 'GEA', 'DialtelecomCz']:
            random_row = find_row(dataset, topo, 'random_node')
            learned = best_row(dataset, topo, learned_methods, metric)
            heuristic = best_row(dataset, topo, heuristic_methods, metric)
            if not any([random_row, learned, heuristic]):
                continue
            delta = to_float(learned or {}, metric) - to_float(heuristic or {}, metric)
            gap = f'{delta * 100.0:+.2f} pp' if as_percent else f'{delta:+.4f}'
            rows.append([
                setting,
                topo,
                'SR' if as_percent else 'Success TP',
                format_metric(random_row, metric, as_percent),
                method_with_metric(heuristic, metric, as_percent),
                method_with_metric(learned, metric, as_percent),
                gap,
            ])
    return markdown_table(
        ['Setting', 'Topology', 'Metric', 'Random', 'Best Heuristic', 'Best Learned', 'Learned - Heuristic'],
        rows,
    )


def make_baseline_comparison_table(data):
    rows = []
    specs = [
        (
            'no_wait',
            'baseline_key_no_wait',
            [
                'random_node',
                'greedy_sp',
                'greedy_wp',
                'greedy_safe',
                'dagger30k_pure',
                'dagger90k_dial_pure',
                'dagger130k_balanced_pure',
            ],
        ),
        (
            'wait',
            'baseline_key_wait',
            [
                'random_node',
                'greedy_sp',
                'greedy_wp',
                'greedy_safe',
                'dagger90k_dial_wait',
                'dagger130k_balanced_wait',
            ],
        ),
    ]
    for setting, dataset_name, methods in specs:
        dataset = data[dataset_name]
        if not dataset:
            continue
        for topo in ['Abi', 'GEA', 'DialtelecomCz']:
            for method in methods:
                row = find_row(dataset, topo, method)
                if row is None:
                    continue
                rows.append([
                    setting,
                    topo,
                    method,
                    pct(to_float(row, 'success_rate_mean')),
                    pct(to_float(row, 'success_rate_ci95')),
                    fixed(to_float(row, 'success_throughput_mean')),
                    pct(to_float(row, 'admission_wait_time_fraction_mean')),
                    pct(to_float(row, 'action_overridden_ratio_mean')),
                    fixed(to_float(row, 'completion_time_mean')),
                ])
    return markdown_table(
        ['Setting', 'Topology', 'Method', 'SR', 'CI95', 'Success TP', 'Wait Frac', 'Override', 'Completion'],
        rows,
    )


def make_pressure_curve_table(data):
    rows = []
    specs = [
        (
            'no_wait',
            'pressure_abi_duration_no_wait',
            'success_rate_mean',
            True,
            ['dagger30k_pure', 'dagger90k_dial_pure', 'dagger130k_balanced_pure'],
        ),
        (
            'no_wait',
            'pressure_gea_dial_duration_no_wait',
            'success_rate_mean',
            True,
            ['dagger30k_pure', 'dagger90k_dial_pure', 'dagger130k_balanced_pure'],
        ),
        (
            'wait',
            'pressure_abi_duration_wait',
            'success_throughput_mean',
            False,
            ['dagger90k_dial_wait', 'dagger130k_balanced_wait'],
        ),
        (
            'wait',
            'pressure_gea_dial_duration_wait',
            'success_throughput_mean',
            False,
            ['dagger90k_dial_wait', 'dagger130k_balanced_wait'],
        ),
    ]
    heuristic_methods = ['greedy_sp', 'greedy_wp', 'greedy_safe']
    for setting, dataset_name, metric, as_percent, learned_methods in specs:
        dataset = data[dataset_name]
        if not dataset:
            continue
        for topo in ordered_topologies(dataset):
            topo_rows = [row for row in dataset if row.get('topology') == topo]
            levels = sorted({to_float(row, 'pressure_level') for row in topo_rows})
            for level in levels:
                level_rows = [row for row in topo_rows if abs(to_float(row, 'pressure_level') - level) < 1e-9]
                if not level_rows:
                    continue
                random_row = find_row(level_rows, topo, 'random_node')
                learned = best_row(level_rows, topo, learned_methods, metric)
                heuristic = best_row(level_rows, topo, heuristic_methods, metric)
                if not any([random_row, learned, heuristic]):
                    continue
                delta = to_float(learned or {}, metric) - to_float(heuristic or {}, metric)
                gap = f'{delta * 100.0:+.2f} pp' if as_percent else f'{delta:+.4f}'
                rows.append([
                    setting,
                    topo,
                    fixed(level, 2),
                    fixed(to_float(level_rows[0], 'task_duration_scale'), 2),
                    'SR' if as_percent else 'Success TP',
                    format_metric(random_row, metric, as_percent),
                    method_with_metric(heuristic, metric, as_percent),
                    method_with_metric(learned, metric, as_percent),
                    gap,
                    pct(to_float(learned or {}, 'admission_wait_time_fraction_mean')),
                    row_fail_reasons(learned),
                ])
    return markdown_table(
        [
            'Setting',
            'Topology',
            'Duration Mult',
            'Task Duration',
            'Metric',
            'Random',
            'Best Heuristic',
            'Best Learned',
            'Learned - Heuristic',
            'Learned Wait Frac',
            'Learned Fail Reasons',
        ],
        rows,
    )


def make_bandwidth_pressure_table(data):
    rows = []
    dataset = data['pressure_key_bandwidth_no_wait']
    if not dataset:
        return markdown_table([], [])

    learned_methods = ['dagger30k_pure', 'dagger90k_dial_pure', 'dagger130k_balanced_pure']
    heuristic_methods = ['greedy_sp', 'greedy_wp', 'greedy_safe']
    metric = 'success_rate_mean'
    for topo in ordered_topologies(dataset):
        topo_rows = [row for row in dataset if row.get('topology') == topo]
        levels = sorted({to_float(row, 'pressure_level') for row in topo_rows})
        for level in levels:
            level_rows = [row for row in topo_rows if abs(to_float(row, 'pressure_level') - level) < 1e-9]
            random_row = find_row(level_rows, topo, 'random_node')
            learned = best_row(level_rows, topo, learned_methods, metric)
            heuristic = best_row(level_rows, topo, heuristic_methods, metric)
            if not any([random_row, learned, heuristic]):
                continue
            delta = to_float(learned or {}, metric) - to_float(heuristic or {}, metric)
            rows.append([
                topo,
                fixed(level, 2),
                pct(to_float(random_row or {}, metric)),
                method_with_metric(heuristic, metric, True),
                method_with_metric(learned, metric, True),
                f'{delta * 100.0:+.2f} pp',
                row_fail_reasons(learned),
            ])
    return markdown_table(
        [
            'Topology',
            'Bandwidth Mult',
            'Random SR',
            'Best Heuristic',
            'Best Learned',
            'Learned - Heuristic',
            'Learned Fail Reasons',
        ],
        rows,
    )


def make_formal_bandwidth_pressure_table(data):
    rows = []
    dataset = data['pressure_abi_bandwidth_no_wait_formal']
    if not dataset:
        return markdown_table([], [])

    learned_methods = ['dagger30k_pure', 'dagger90k_dial_pure', 'dagger130k_balanced_pure']
    heuristic_methods = ['greedy_sp', 'greedy_wp', 'greedy_safe']
    metric = 'success_rate_mean'
    for topo in ordered_topologies(dataset):
        topo_rows = [row for row in dataset if row.get('topology') == topo]
        levels = sorted({to_float(row, 'pressure_level') for row in topo_rows})
        for level in levels:
            level_rows = [row for row in topo_rows if abs(to_float(row, 'pressure_level') - level) < 1e-9]
            random_row = find_row(level_rows, topo, 'random_node')
            learned = best_row(level_rows, topo, learned_methods, metric)
            heuristic = best_row(level_rows, topo, heuristic_methods, metric)
            if not any([random_row, learned, heuristic]):
                continue
            delta = to_float(learned or {}, metric) - to_float(heuristic or {}, metric)
            rows.append([
                topo,
                fixed(level, 2),
                row_run_label(learned or heuristic or random_row),
                pct(to_float(random_row or {}, metric)),
                method_with_metric(heuristic, metric, True),
                method_with_metric(learned, metric, True),
                f'{delta * 100.0:+.2f} pp',
                pct(to_float(learned or {}, 'success_rate_ci95')),
                row_fail_reasons(learned),
            ])
    return markdown_table(
        [
            'Topology',
            'Bandwidth Mult',
            'Runs/Tasks',
            'Random SR',
            'Best Heuristic',
            'Best Learned',
            'Learned - Heuristic',
            'Learned CI95',
            'Learned Fail Reasons',
        ],
        rows,
    )


def make_oracle_baseline_table(data):
    rows = []
    dataset = data['oracle_abi_no_wait']
    for row in dataset:
        rows.append([
            row.get('topology', ''),
            row.get('method', ''),
            row.get('num_runs', ''),
            row.get('num_tasks', ''),
            pct(to_float(row, 'success_rate_mean')),
            pct(to_float(row, 'success_rate_ci95')),
            fixed(to_float(row, 'success_throughput_mean')),
            fixed(to_float(row, 'completion_time_mean')),
            fixed(to_float(row, 'admission_rejects_per_task_mean'), 2),
            row_fail_reasons(row),
        ])
    return markdown_table(
        [
            'Topology',
            'Method',
            'Runs',
            'Tasks',
            'SR',
            'CI95',
            'Success TP',
            'Completion',
            'Rejects/Task',
            'Fail Reasons',
        ],
        rows,
    )


def row_run_label(row):
    if row is None:
        return ''
    return f"{row.get('num_runs', '')}/{row.get('num_tasks', '')}"


def make_risk_shield_table(data):
    rows = []
    specs = [
        ('no_wait baseline', data['risk_shield_abi_baseline']),
        ('no_wait learned shield', data['risk_shield_abi_eval']),
        ('wait baseline', data['hier_admission_baseline_wait']),
        ('hierarchical admission + shield', data['hier_admission_risk_shield']),
    ]
    for setting, dataset in specs:
        for row in dataset:
            rows.append([
                setting,
                row.get('topology', ''),
                row.get('method', ''),
                pct(to_float(row, 'success_rate_mean')),
                fixed(to_float(row, 'success_throughput_mean')),
                fixed(to_float(row, 'completion_time_mean')),
                pct(to_float(row, 'admission_wait_time_fraction_mean')),
                fixed(to_float(row, 'admission_rejects_per_task_mean'), 2),
                pct(to_float(row, 'action_overridden_ratio_mean')),
                pct(to_float(row, 'shield_override_ratio_mean')),
                pct_or_dash(row, 'shield_selected_action_risk_recall_mean'),
                pct_or_dash(row, 'shield_selected_action_risk_fpr_mean'),
                pct_or_dash(row, 'shield_false_positive_override_ratio_mean'),
                fixed_or_dash(row, 'shield_candidate_risk_ece_mean', 4),
            ])
    return markdown_table(
        [
            'Setting',
            'Topology',
            'Method',
            'SR',
            'Success TP',
            'Completion',
            'Wait Frac',
            'Rejects/Task',
            'Policy Override',
            'Shield Override',
            'Selected Risk Recall',
            'Selected Risk FPR',
            'FP Override',
            'Candidate ECE',
        ],
        rows,
    )


def make_cross_topology_risk_shield_table(data):
    rows = []
    baseline = data['risk_shield_cross_topo_baseline']
    shield_rows = data['risk_shield_cross_topo_eval']
    topologies = ordered_topologies(baseline + shield_rows)
    for topo in topologies:
        base = find_row(baseline, topo, 'dagger30k_pure')
        shield = find_row(shield_rows, topo, 'dagger30k_pure_risk_shield')
        greedy = find_row(baseline, topo, 'greedy_safe')
        if not any([base, shield, greedy]):
            continue
        delta_vs_base = to_float(shield or {}, 'success_rate_mean') - to_float(base or {}, 'success_rate_mean')
        delta_vs_greedy = to_float(shield or {}, 'success_rate_mean') - to_float(greedy or {}, 'success_rate_mean')
        rows.append([
            topo,
            row_run_label(shield or base or greedy),
            method_with_metric(base, 'success_rate_mean', True),
            method_with_metric(shield, 'success_rate_mean', True),
            method_with_metric(greedy, 'success_rate_mean', True),
            f'{delta_vs_base * 100.0:+.2f} pp',
            f'{delta_vs_greedy * 100.0:+.2f} pp',
            pct(to_float(shield or {}, 'shield_override_ratio_mean')),
            pct_or_dash(shield, 'shield_selected_action_risk_recall_mean'),
            pct_or_dash(shield, 'shield_selected_action_risk_fpr_mean'),
            fixed_or_dash(shield, 'shield_candidate_risk_ece_mean', 4),
        ])
    return markdown_table(
        [
            'Topology',
            'Runs/Tasks',
            'Base Learned',
            'Risk Shield',
            'Greedy Safe',
            'Shield - Base',
            'Shield - Greedy',
            'Shield Override',
            'Selected Risk Recall',
            'Selected Risk FPR',
            'Candidate ECE',
        ],
        rows,
    )


def make_risk_shield_audit_table(data):
    rows = []
    for row in data['risk_shield_audit_smoke']:
        rows.append([
            row.get('topology', ''),
            row.get('method', ''),
            row_run_label(row),
            pct(to_float(row, 'success_rate_mean')),
            pct(to_float(row, 'shield_override_ratio_mean')),
            pct_or_dash(row, 'shield_selected_action_risk_rate_mean'),
            pct_or_dash(row, 'shield_selected_action_risk_precision_mean'),
            pct_or_dash(row, 'shield_selected_action_risk_recall_mean'),
            pct_or_dash(row, 'shield_selected_action_risk_fpr_mean'),
            pct_or_dash(row, 'shield_selected_action_risk_fnr_mean'),
            fixed_or_dash(row, 'shield_selected_action_risk_brier_mean', 4),
            fixed_or_dash(row, 'shield_candidate_risk_ece_mean', 4),
        ])
    return markdown_table(
        [
            'Topology',
            'Method',
            'Runs/Tasks',
            'SR',
            'Shield Override',
            'Selected Risk Rate',
            'Selected Precision',
            'Selected Recall',
            'Selected FPR',
            'Selected FNR',
            'Selected Brier',
            'Candidate ECE',
        ],
        rows,
    )


def make_risk_shield_threshold_audit_table(data):
    rows = []
    dataset = [row for row in data['risk_shield_threshold_audit_smoke'] if str(row.get('recommended', '')).lower() == 'true']
    if not dataset:
        dataset = data['risk_shield_threshold_audit_smoke']
    for row in dataset:
        rows.append([
            row.get('topology', ''),
            row.get('threshold', ''),
            row.get('meets_targets', ''),
            row.get('selection_reason', ''),
            row_run_label(row),
            pct(to_float(row, 'base_success_rate_mean')),
            pct(to_float(row, 'selected_risk_rate')),
            pct(to_float(row, 'selected_predicted_risk_rate')),
            pct(to_float(row, 'selected_precision')),
            pct(to_float(row, 'selected_recall')),
            pct(to_float(row, 'selected_fpr')),
            pct(to_float(row, 'selected_fnr')),
            fixed(to_float(row, 'candidate_ece'), 4),
        ])
    return markdown_table(
        [
            'Topology',
            'Threshold',
            'Meets Target',
            'Selection',
            'Runs/Tasks',
            'Base SR',
            'Selected Risk Rate',
            'Predicted Risk Rate',
            'Selected Precision',
            'Selected Recall',
            'Selected FPR',
            'Selected FNR',
            'Candidate ECE',
        ],
        rows,
    )


def make_risk_shield_context_threshold_table(data):
    rows = []
    key_dataset = data['risk_shield_multitopo_context_threshold_audit_key_formal']
    large_dataset = data['risk_shield_multitopo_context_threshold_audit_large_formal']
    if not key_dataset:
        key_dataset = data['risk_shield_multitopo_context_threshold_audit_key']
    if not large_dataset:
        large_dataset = data['risk_shield_multitopo_context_threshold_audit_large']
    specs = [
        ('key_topologies', key_dataset),
        ('large_topologies', large_dataset),
    ]
    for setting, dataset in specs:
        recommended = [row for row in dataset if str(row.get('recommended', '')).lower() == 'true']
        for row in recommended:
            rows.append([
                setting,
                row.get('topology', ''),
                row.get('threshold', ''),
                row.get('meets_targets', ''),
                row.get('selection_reason', ''),
                row_run_label(row),
                pct(to_float(row, 'base_success_rate_mean')),
                pct(to_float(row, 'selected_risk_rate')),
                pct(to_float(row, 'selected_predicted_risk_rate')),
                pct(to_float(row, 'selected_precision')),
                pct(to_float(row, 'selected_recall')),
                pct(to_float(row, 'selected_fpr')),
                pct(to_float(row, 'selected_fnr')),
                fixed(to_float(row, 'candidate_ece'), 4),
            ])
    return markdown_table(
        [
            'Setting',
            'Topology',
            'Threshold',
            'Meets Target',
            'Selection',
            'Runs/Tasks',
            'Base SR',
            'Selected Risk Rate',
            'Predicted Risk Rate',
            'Selected Precision',
            'Selected Recall',
            'Selected FPR',
            'Selected FNR',
            'Candidate ECE',
        ],
        rows,
    )


def delta_pp(row, baseline, metric):
    if row is None or baseline is None:
        return '-'
    return f"{(to_float(row, metric) - to_float(baseline, metric)) * 100.0:+.2f} pp"


def make_risk_shield_context_online_table(data):
    rows = []
    specs = [
        (
            'key_topologies',
            data['risk_shield_multitopo_context_key_eval'],
            data['risk_shield_cross_topo_baseline'],
            data['risk_shield_cross_topo_eval'],
        ),
        (
            'large_topologies',
            data['risk_shield_multitopo_context_large_eval'],
            data['risk_shield_multitopo_context_large_baseline'],
            [],
        ),
    ]
    for setting, context_rows, baseline_rows, old_shield_rows in specs:
        for topo in ordered_topologies(context_rows + baseline_rows + old_shield_rows):
            context = find_row(context_rows, topo, 'dagger30k_pure_risk_shield')
            base = find_row(baseline_rows, topo, 'dagger30k_pure')
            old_shield = find_row(old_shield_rows, topo, 'dagger30k_pure_risk_shield')
            greedy = find_row(baseline_rows, topo, 'greedy_safe')
            if not any([context, base, old_shield, greedy]):
                continue
            rows.append([
                setting,
                topo,
                row_run_label(context or base or old_shield or greedy),
                method_with_metric(base, 'success_rate_mean', True),
                method_with_metric(old_shield, 'success_rate_mean', True) if old_shield else '-',
                method_with_metric(context, 'success_rate_mean', True),
                method_with_metric(greedy, 'success_rate_mean', True),
                delta_pp(context, base, 'success_rate_mean'),
                delta_pp(context, old_shield, 'success_rate_mean'),
                delta_pp(context, greedy, 'success_rate_mean'),
                pct_or_dash(context, 'shield_override_ratio_mean'),
                pct_or_dash(context, 'shield_selected_action_risk_rate_mean'),
                pct_or_dash(context, 'shield_selected_action_risk_recall_mean'),
                pct_or_dash(context, 'shield_selected_action_risk_fpr_mean'),
                fixed_or_dash(context, 'shield_candidate_risk_ece_mean', 4),
            ])
    return markdown_table(
        [
            'Setting',
            'Topology',
            'Runs/Tasks',
            'Base Learned',
            'Single-Topo Shield',
            'Context Shield',
            'Greedy Safe',
            'Context - Base',
            'Context - Single-Topo',
            'Context - Greedy',
            'Shield Override',
            'Selected Risk Rate',
            'Selected Risk Recall',
            'Selected Risk FPR',
            'Candidate ECE',
        ],
        rows,
    )


def recommended_threshold_rows(rows):
    recommended = [row for row in rows if str(row.get('recommended', '')).lower() == 'true']
    return recommended if recommended else rows


def recommended_threshold_row(rows, topology):
    for row in recommended_threshold_rows(rows):
        if row.get('topology') == topology:
            return row
    return None


def make_tail_weighted_context_audit_table(data):
    rows = []
    context_key = (
        data['risk_shield_multitopo_context_threshold_audit_key_formal']
        or data['risk_shield_multitopo_context_threshold_audit_key']
    )
    context_large = (
        data['risk_shield_multitopo_context_threshold_audit_large_formal']
        or data['risk_shield_multitopo_context_threshold_audit_large']
    )
    specs = [
        ('key_topologies', context_key, data['risk_shield_multitopo_context_tail_weighted_threshold_audit_key']),
        ('large_topologies', context_large, data['risk_shield_multitopo_context_tail_weighted_threshold_audit_large']),
    ]
    for setting, context_rows, tail_rows in specs:
        topologies = ordered_topologies(context_rows + tail_rows)
        for topo in topologies:
            context = recommended_threshold_row(context_rows, topo)
            tail = recommended_threshold_row(tail_rows, topo)
            if not any([context, tail]):
                continue
            recall_delta = '-'
            if context and tail:
                recall_delta = f"{(to_float(tail, 'selected_recall') - to_float(context, 'selected_recall')) * 100.0:+.2f} pp"
            rows.append([
                setting,
                topo,
                context.get('threshold', '') if context else '-',
                pct(to_float(context or {}, 'selected_recall')),
                pct(to_float(context or {}, 'selected_fpr')),
                tail.get('threshold', '') if tail else '-',
                tail.get('meets_targets', '') if tail else '-',
                pct(to_float(tail or {}, 'selected_recall')),
                pct(to_float(tail or {}, 'selected_fpr')),
                recall_delta,
                pct(to_float(tail or {}, 'selected_predicted_risk_rate')),
                fixed(to_float(tail or {}, 'candidate_ece'), 4),
            ])
    return markdown_table(
        [
            'Setting',
            'Topology',
            'Context Thr',
            'Context Recall',
            'Context FPR',
            'Tail Thr',
            'Tail Meets Target',
            'Tail Recall',
            'Tail FPR',
            'Tail - Context Recall',
            'Tail Predicted Risk',
            'Tail Candidate ECE',
        ],
        rows,
    )


def make_tail_weighted_context_online_table(data):
    rows = []
    specs = [
        (
            'key_topologies',
            data['risk_shield_multitopo_context_key_eval'],
            data['risk_shield_multitopo_context_tail_weighted_key_eval'],
            data['risk_shield_cross_topo_baseline'],
        ),
        (
            'large_topologies',
            data['risk_shield_multitopo_context_large_eval'],
            data['risk_shield_multitopo_context_tail_weighted_large_eval'],
            data['risk_shield_multitopo_context_large_baseline'],
        ),
    ]
    for setting, context_rows, tail_rows, baseline_rows in specs:
        for topo in ordered_topologies(context_rows + tail_rows + baseline_rows):
            context = find_row(context_rows, topo, 'dagger30k_pure_risk_shield')
            tail = find_row(tail_rows, topo, 'dagger30k_pure_risk_shield')
            base = find_row(baseline_rows, topo, 'dagger30k_pure')
            greedy = find_row(baseline_rows, topo, 'greedy_safe')
            if not any([context, tail, base, greedy]):
                continue
            rows.append([
                setting,
                topo,
                row_run_label(tail or context or base or greedy),
                method_with_metric(base, 'success_rate_mean', True),
                method_with_metric(context, 'success_rate_mean', True),
                method_with_metric(tail, 'success_rate_mean', True),
                method_with_metric(greedy, 'success_rate_mean', True),
                delta_pp(tail, base, 'success_rate_mean'),
                delta_pp(tail, context, 'success_rate_mean'),
                delta_pp(tail, greedy, 'success_rate_mean'),
                pct_or_dash(tail, 'shield_override_ratio_mean'),
                pct_or_dash(tail, 'shield_selected_action_risk_rate_mean'),
                pct_or_dash(tail, 'shield_selected_action_risk_recall_mean'),
                pct_or_dash(tail, 'shield_selected_action_risk_fpr_mean'),
                fixed_or_dash(tail, 'shield_candidate_risk_ece_mean', 4),
            ])
    return markdown_table(
        [
            'Setting',
            'Topology',
            'Runs/Tasks',
            'Base Learned',
            'Context Shield',
            'Tail-Weighted Shield',
            'Greedy Safe',
            'Tail - Base',
            'Tail - Context',
            'Tail - Greedy',
            'Tail Override',
            'Tail Selected Risk Rate',
            'Tail Selected Recall',
            'Tail Selected FPR',
            'Tail Candidate ECE',
        ],
        rows,
    )


def make_policy_context_tail_table(data):
    rows = []
    specs = [
        (
            'key_topologies',
            data['risk_shield_multitopo_context_tail_weighted_threshold_audit_key'],
            data['risk_shield_policy_context_tail_weighted_threshold_audit_key'],
            data['risk_shield_multitopo_context_tail_weighted_key_eval'],
            data['risk_shield_policy_context_tail_weighted_key_eval'],
        ),
        (
            'large_topologies',
            data['risk_shield_multitopo_context_tail_weighted_threshold_audit_large'],
            data['risk_shield_policy_context_tail_weighted_threshold_audit_large'],
            data['risk_shield_multitopo_context_tail_weighted_large_eval'],
            data['risk_shield_policy_context_tail_weighted_large_eval'],
        ),
    ]
    for setting, tail_audit_rows, policy_audit_rows, tail_eval_rows, policy_eval_rows in specs:
        topologies = ordered_topologies(tail_audit_rows + policy_audit_rows + tail_eval_rows + policy_eval_rows)
        for topo in topologies:
            tail_audit = recommended_threshold_row(tail_audit_rows, topo)
            policy_audit = recommended_threshold_row(policy_audit_rows, topo)
            tail_eval = find_row(tail_eval_rows, topo, 'dagger30k_pure_risk_shield')
            policy_eval = find_row(policy_eval_rows, topo, 'dagger30k_pure_risk_shield')
            if not any([tail_audit, policy_audit, tail_eval, policy_eval]):
                continue
            rows.append([
                setting,
                topo,
                tail_audit.get('threshold', '') if tail_audit else '-',
                pct(to_float(tail_audit or {}, 'selected_recall')),
                pct(to_float(tail_audit or {}, 'selected_fpr')),
                policy_audit.get('threshold', '') if policy_audit else '-',
                pct(to_float(policy_audit or {}, 'selected_recall')),
                pct(to_float(policy_audit or {}, 'selected_fpr')),
                delta_pp(policy_audit, tail_audit, 'selected_recall'),
                method_with_metric(tail_eval, 'success_rate_mean', True),
                method_with_metric(policy_eval, 'success_rate_mean', True),
                delta_pp(policy_eval, tail_eval, 'success_rate_mean'),
                pct_or_dash(tail_eval, 'shield_override_ratio_mean'),
                pct_or_dash(policy_eval, 'shield_override_ratio_mean'),
                delta_pp(policy_eval, tail_eval, 'shield_override_ratio_mean'),
            ])
    return markdown_table(
        [
            'Setting',
            'Topology',
            'Tail Thr',
            'Tail Audit Recall',
            'Tail Audit FPR',
            'Policy Thr',
            'Policy Audit Recall',
            'Policy Audit FPR',
            'Policy - Tail Recall',
            'Tail Online SR',
            'Policy Online SR',
            'Policy - Tail SR',
            'Tail Override',
            'Policy Override',
            'Policy - Tail Override',
        ],
        rows,
    )


def make_active_tail_mining_table(data):
    rows = []
    specs = [
        (
            'key_topologies',
            data['risk_shield_policy_context_tail_weighted_threshold_audit_key'],
            data['risk_shield_active_tail_policy_context_threshold_audit_all'],
            data['risk_shield_policy_context_tail_weighted_key_eval'],
            data['risk_shield_active_tail_policy_context_key_eval'],
        ),
        (
            'large_topologies',
            data['risk_shield_policy_context_tail_weighted_threshold_audit_large'],
            data['risk_shield_active_tail_policy_context_threshold_audit_all'],
            data['risk_shield_policy_context_tail_weighted_large_eval'],
            data['risk_shield_active_tail_policy_context_large_eval'],
        ),
    ]
    for setting, policy_audit_rows, active_audit_rows, policy_eval_rows, active_eval_rows in specs:
        topologies = ordered_topologies(policy_audit_rows + policy_eval_rows + active_eval_rows)
        for topo in topologies:
            policy_audit = recommended_threshold_row(policy_audit_rows, topo)
            active_audit = recommended_threshold_row(active_audit_rows, topo)
            policy_eval = find_row(policy_eval_rows, topo, 'dagger30k_pure_risk_shield')
            active_eval = find_row(active_eval_rows, topo, 'dagger30k_pure_risk_shield')
            if not any([policy_audit, active_audit, policy_eval, active_eval]):
                continue
            rows.append([
                setting,
                topo,
                policy_audit.get('threshold', '') if policy_audit else '-',
                pct(to_float(policy_audit or {}, 'selected_recall')),
                pct(to_float(policy_audit or {}, 'selected_fpr')),
                active_audit.get('threshold', '') if active_audit else '-',
                pct(to_float(active_audit or {}, 'selected_recall')),
                pct(to_float(active_audit or {}, 'selected_fpr')),
                delta_pp(active_audit, policy_audit, 'selected_recall'),
                method_with_metric(policy_eval, 'success_rate_mean', True),
                method_with_metric(active_eval, 'success_rate_mean', True),
                delta_pp(active_eval, policy_eval, 'success_rate_mean'),
                pct_or_dash(policy_eval, 'shield_override_ratio_mean'),
                pct_or_dash(active_eval, 'shield_override_ratio_mean'),
                delta_pp(active_eval, policy_eval, 'shield_override_ratio_mean'),
            ])
    return markdown_table(
        [
            'Setting',
            'Topology',
            'Policy Thr',
            'Policy Audit Recall',
            'Policy Audit FPR',
            'Active Thr',
            'Active Audit Recall',
            'Active Audit FPR',
            'Active - Policy Recall',
            'Policy Online SR',
            'Active Online SR',
            'Active - Policy SR',
            'Policy Override',
            'Active Override',
            'Active - Policy Override',
        ],
        rows,
    )


def make_stress_mixed_tail_table(data):
    rows = []
    specs = [
        (
            'key_topologies',
            data['risk_shield_policy_context_tail_weighted_threshold_audit_key'],
            data['risk_shield_stress_mixed_policy_context_threshold_audit_key'],
            data['risk_shield_policy_context_tail_weighted_key_eval'],
            data['risk_shield_stress_mixed_policy_context_key_eval'],
        ),
        (
            'large_topologies',
            data['risk_shield_policy_context_tail_weighted_threshold_audit_large'],
            data['risk_shield_stress_mixed_policy_context_threshold_audit_large'],
            data['risk_shield_policy_context_tail_weighted_large_eval'],
            data['risk_shield_stress_mixed_policy_context_large_eval'],
        ),
    ]
    for setting, policy_audit_rows, stress_audit_rows, policy_eval_rows, stress_eval_rows in specs:
        topologies = ordered_topologies(policy_audit_rows + policy_eval_rows + stress_eval_rows)
        for topo in topologies:
            policy_audit = recommended_threshold_row(policy_audit_rows, topo)
            stress_audit = recommended_threshold_row(stress_audit_rows, topo)
            policy_eval = find_row(policy_eval_rows, topo, 'dagger30k_pure_risk_shield')
            stress_eval = find_row(stress_eval_rows, topo, 'dagger30k_pure_risk_shield')
            if not any([policy_audit, stress_audit, policy_eval, stress_eval]):
                continue
            rows.append([
                setting,
                topo,
                policy_audit.get('threshold', '') if policy_audit else '-',
                pct(to_float(policy_audit or {}, 'selected_recall')),
                pct(to_float(policy_audit or {}, 'selected_fpr')),
                stress_audit.get('threshold', '') if stress_audit else '-',
                pct(to_float(stress_audit or {}, 'selected_recall')),
                pct(to_float(stress_audit or {}, 'selected_fpr')),
                delta_pp(stress_audit, policy_audit, 'selected_recall'),
                method_with_metric(policy_eval, 'success_rate_mean', True),
                method_with_metric(stress_eval, 'success_rate_mean', True),
                delta_pp(stress_eval, policy_eval, 'success_rate_mean'),
                pct_or_dash(policy_eval, 'shield_override_ratio_mean'),
                pct_or_dash(stress_eval, 'shield_override_ratio_mean'),
                delta_pp(stress_eval, policy_eval, 'shield_override_ratio_mean'),
            ])
    return markdown_table(
        [
            'Setting',
            'Topology',
            'Policy Thr',
            'Policy Audit Recall',
            'Policy Audit FPR',
            'Stress Thr',
            'Stress Audit Recall',
            'Stress Audit FPR',
            'Stress - Policy Recall',
            'Policy Online SR',
            'Stress Online SR',
            'Stress - Policy SR',
            'Policy Override',
            'Stress Override',
            'Stress - Policy Override',
        ],
        rows,
    )


def make_policy_nearmiss_tail_table(data):
    rows = []
    specs = [
        (
            'key_topologies',
            data['risk_shield_policy_context_tail_weighted_threshold_audit_key'],
            data['risk_shield_policy_nearmiss_mixed_policy_context_threshold_audit_key'],
            data['risk_shield_policy_context_tail_weighted_key_eval'],
            data['risk_shield_policy_nearmiss_mixed_policy_context_key_eval'],
        ),
        (
            'large_topologies',
            data['risk_shield_policy_context_tail_weighted_threshold_audit_large'],
            data['risk_shield_policy_nearmiss_mixed_policy_context_threshold_audit_large'],
            data['risk_shield_policy_context_tail_weighted_large_eval'],
            data['risk_shield_policy_nearmiss_mixed_policy_context_large_eval'],
        ),
    ]
    for setting, policy_audit_rows, nearmiss_audit_rows, policy_eval_rows, nearmiss_eval_rows in specs:
        topologies = ordered_topologies(policy_audit_rows + policy_eval_rows + nearmiss_eval_rows)
        for topo in topologies:
            policy_audit = recommended_threshold_row(policy_audit_rows, topo)
            nearmiss_audit = recommended_threshold_row(nearmiss_audit_rows, topo)
            policy_eval = find_row(policy_eval_rows, topo, 'dagger30k_pure_risk_shield')
            nearmiss_eval = find_row(nearmiss_eval_rows, topo, 'dagger30k_pure_risk_shield')
            if not any([policy_audit, nearmiss_audit, policy_eval, nearmiss_eval]):
                continue
            rows.append([
                setting,
                topo,
                policy_audit.get('threshold', '') if policy_audit else '-',
                pct(to_float(policy_audit or {}, 'selected_recall')),
                pct(to_float(policy_audit or {}, 'selected_fpr')),
                nearmiss_audit.get('threshold', '') if nearmiss_audit else '-',
                pct(to_float(nearmiss_audit or {}, 'selected_recall')),
                pct(to_float(nearmiss_audit or {}, 'selected_fpr')),
                delta_pp(nearmiss_audit, policy_audit, 'selected_recall'),
                method_with_metric(policy_eval, 'success_rate_mean', True),
                method_with_metric(nearmiss_eval, 'success_rate_mean', True),
                delta_pp(nearmiss_eval, policy_eval, 'success_rate_mean'),
                pct_or_dash(policy_eval, 'shield_override_ratio_mean'),
                pct_or_dash(nearmiss_eval, 'shield_override_ratio_mean'),
                delta_pp(nearmiss_eval, policy_eval, 'shield_override_ratio_mean'),
            ])
    return markdown_table(
        [
            'Setting',
            'Topology',
            'Policy Thr',
            'Policy Audit Recall',
            'Policy Audit FPR',
            'NearMiss Thr',
            'NearMiss Audit Recall',
            'NearMiss Audit FPR',
            'NearMiss - Policy Recall',
            'Policy Online SR',
            'NearMiss Online SR',
            'NearMiss - Policy SR',
            'Policy Override',
            'NearMiss Override',
            'NearMiss - Policy Override',
        ],
        rows,
    )


def make_policy_nearmiss_generalization_table(data):
    rows = []
    specs = [
        (
            'BA_MEC_300 formal',
            data['risk_shield_policy_nearmiss_mixed_ba_audit_formal'],
            data['risk_shield_policy_nearmiss_mixed_ba_eval_formal'],
        ),
        (
            'BA_MEC_1000 unseen-size smoke',
            data['risk_shield_policy_nearmiss_mixed_ba1000_audit_smoke'],
            data['risk_shield_policy_nearmiss_mixed_ba1000_eval_smoke'],
        ),
    ]
    for setting, audit_rows, eval_rows in specs:
        for topo in ordered_topologies(audit_rows + eval_rows):
            audit = recommended_threshold_row(audit_rows, topo)
            eval_row = find_row(eval_rows, topo, 'dagger30k_pure_risk_shield')
            if not any([audit, eval_row]):
                continue
            rows.append([
                setting,
                topo,
                audit.get('threshold', '') if audit else '-',
                pct(to_float(audit or {}, 'selected_recall')),
                pct(to_float(audit or {}, 'selected_fpr')),
                pct(to_float(audit or {}, 'selected_predicted_risk_rate')),
                method_with_metric(eval_row, 'success_rate_mean', True),
                pct_or_dash(eval_row, 'shield_override_ratio_mean'),
                pct_or_dash(eval_row, 'shield_selected_action_risk_recall_mean'),
                pct_or_dash(eval_row, 'shield_selected_action_risk_fpr_mean'),
            ])
    return markdown_table(
        [
            'Setting',
            'Topology',
            'Audit Thr',
            'Audit Recall',
            'Audit FPR',
            'Audit Pred Risk',
            'Online SR',
            'Online Override',
            'Online Selected Recall',
            'Online Selected FPR',
        ],
        rows,
    )


def make_policy_nearmiss_calibrated_test_table(data):
    rows = []
    for row in data['risk_shield_policy_nearmiss_mixed_calibrated_test']:
        rows.append([
            row.get('topology', ''),
            row_run_label(row),
            method_with_metric(row, 'success_rate_mean', True),
            pct_or_dash(row, 'shield_override_ratio_mean'),
            pct_or_dash(row, 'shield_selected_action_risk_recall_mean'),
            pct_or_dash(row, 'shield_selected_action_risk_fpr_mean'),
            fixed_or_dash(row, 'shield_selected_action_risk_ece_mean'),
            pct_or_dash(row, 'shield_candidate_risk_recall_mean'),
            pct_or_dash(row, 'shield_candidate_risk_fpr_mean'),
        ])
    return markdown_table(
        [
            'Topology',
            'Runs/Tasks',
            'Online SR',
            'Override',
            'Selected Recall',
            'Selected FPR',
            'Selected ECE',
            'Candidate Recall',
            'Candidate FPR',
        ],
        rows,
    )


def make_policy_nearmiss_formal_comparison_table(data):
    rows = []
    base_rows = data['dagger30k_pure_base_calibrated_test_formal']
    shield_rows = data['risk_shield_policy_nearmiss_mixed_calibrated_test_formal']
    for topo in ordered_topologies(base_rows + shield_rows):
        base = find_row(base_rows, topo, 'dagger30k_pure')
        shield = find_row(shield_rows, topo, 'dagger30k_pure_risk_shield')
        if not any([base, shield]):
            continue
        delta_sr = to_float(shield or {}, 'success_rate_mean') - to_float(base or {}, 'success_rate_mean')
        rows.append([
            topo,
            row_run_label(shield or base),
            method_with_metric(base, 'success_rate_mean', True),
            method_with_metric(shield, 'success_rate_mean', True),
            f'{delta_sr * 100.0:+.2f} pp',
            pct_or_dash(shield, 'shield_override_ratio_mean'),
            pct_or_dash(shield, 'shield_selected_action_risk_recall_mean'),
            pct_or_dash(shield, 'shield_selected_action_risk_fpr_mean'),
            fixed_or_dash(shield, 'shield_selected_action_risk_ece_mean'),
            row_fail_reasons(base) if base else '-',
        ])
    return markdown_table(
        [
            'Topology',
            'Runs/Tasks',
            'Base SR',
            'Shield SR',
            'Shield - Base SR',
            'Shield Override',
            'Selected Recall',
            'Selected FPR',
            'Selected ECE',
            'Base Fail Reasons',
        ],
        rows,
    )


def make_policy_nearmiss_threshold_tradeoff_table(data):
    rows = []
    profile_order = {'safe95': 0, 'strict95': 1, 'low_cost90': 2}
    tradeoff_rows = sorted(
        data['risk_shield_policy_nearmiss_mixed_threshold_tradeoff'],
        key=lambda row: (row.get('topology', ''), profile_order.get(row.get('profile', ''), 99)),
    )
    for row in tradeoff_rows:
        rows.append([
            row.get('topology', ''),
            row.get('profile', ''),
            fixed_or_dash(row, 'threshold', 3),
            row.get('selection_reason', ''),
            pct_or_dash(row, 'selected_recall'),
            pct_or_dash(row, 'selected_fpr'),
            pct_or_dash(row, 'selected_predicted_risk_rate'),
            pct_or_dash(row, 'selected_risk_rate'),
            fixed_or_dash(row, 'selected_ece'),
            pct_or_dash(row, 'candidate_fpr'),
        ])
    return markdown_table(
        [
            'Topology',
            'Profile',
            'Threshold',
            'Reason',
            'Selected Recall',
            'Selected FPR',
            'Predicted Override',
            'Selected Risk Rate',
            'Selected ECE',
            'Candidate FPR',
        ],
        rows,
    )


def make_policy_nearmiss_formal_paired_stats_table(data):
    rows = []
    for row in data['risk_shield_policy_nearmiss_mixed_formal_paired_stats']:
        delta = to_float(row, 'delta_mean') * 100.0
        ci_low = to_float(row, 'delta_ci95_low') * 100.0
        ci_high = to_float(row, 'delta_ci95_high') * 100.0
        rows.append([
            row.get('topology', ''),
            row.get('paired_runs', ''),
            pct_or_dash(row, 'base_mean'),
            pct_or_dash(row, 'shield_mean'),
            f'{delta:+.2f} pp',
            f'[{ci_low:+.2f}, {ci_high:+.2f}] pp',
            fixed_or_dash(row, 'bootstrap_p_two_sided', 4),
            row.get('positive_seed_pairs', ''),
            row.get('negative_seed_pairs', ''),
            row.get('zero_seed_pairs', ''),
            row.get('effect_label', ''),
        ])
    return markdown_table(
        [
            'Topology',
            'Paired Seeds',
            'Base SR',
            'Shield SR',
            'Delta SR',
            'Bootstrap CI95',
            'Bootstrap p',
            '+ Seeds',
            '- Seeds',
            '0 Seeds',
            'Label',
        ],
        rows,
    )


def make_policy_nearmiss_conformal_comparison_table(data):
    rows = []
    base_rows = data['dagger30k_pure_base_calibrated_test_formal']
    calibrated_rows = data['risk_shield_policy_nearmiss_mixed_calibrated_test_formal']
    conformal_rows = data['risk_shield_policy_nearmiss_mixed_conformal_test_formal']
    conformal_stats = data['risk_shield_policy_nearmiss_mixed_conformal_paired_stats']
    targeted_rows = data['risk_shield_policy_nearmiss_mixed_targeted_conformal_test_formal']
    targeted_stats = data['risk_shield_policy_nearmiss_mixed_targeted_conformal_paired_stats']
    for topo in ordered_topologies(base_rows + calibrated_rows + conformal_rows + targeted_rows):
        base = find_row(base_rows, topo, 'dagger30k_pure')
        calibrated = find_row(calibrated_rows, topo, 'dagger30k_pure_risk_shield')
        conformal = find_row(conformal_rows, topo, 'dagger30k_pure_risk_shield')
        targeted = find_row(targeted_rows, topo, 'dagger30k_pure_risk_shield')
        stats = find_row(conformal_stats, topo, '')
        if stats is None:
            for row in conformal_stats:
                if row.get('topology') == topo:
                    stats = row
                    break
        targeted_stat = find_row(targeted_stats, topo, '')
        if targeted_stat is None:
            for row in targeted_stats:
                if row.get('topology') == topo:
                    targeted_stat = row
                    break
        if not any([base, calibrated, conformal, targeted]):
            continue
        rows.append([
            topo,
            row_run_label(targeted or conformal or calibrated or base),
            method_with_metric(base, 'success_rate_mean', True),
            method_with_metric(calibrated, 'success_rate_mean', True),
            pct_or_dash(calibrated, 'shield_override_ratio_mean'),
            method_with_metric(conformal, 'success_rate_mean', True),
            pct_or_dash(conformal, 'shield_override_ratio_mean'),
            method_with_metric(targeted, 'success_rate_mean', True),
            pct_or_dash(targeted, 'shield_override_ratio_mean'),
            delta_pp(targeted, base, 'success_rate_mean'),
            (
                f"[{to_float(targeted_stat or {}, 'delta_ci95_low') * 100.0:+.2f}, "
                f"{to_float(targeted_stat or {}, 'delta_ci95_high') * 100.0:+.2f}] pp"
                if targeted_stat else '-'
            ),
            targeted_stat.get('effect_label', '') if targeted_stat else '',
        ])
    return markdown_table(
        [
            'Topology',
            'Runs/Tasks',
            'Base SR',
            'Calibrated SR',
            'Calibrated Override',
            'Conformal SR',
            'Conformal Override',
            'Targeted Conformal SR',
            'Targeted Override',
            'Targeted - Base SR',
            'Targeted CI95',
            'Targeted Label',
        ],
        rows,
    )


def stats_row_for_topology(rows, topology):
    row = find_row(rows, topology, '')
    if row is not None:
        return row
    for item in rows:
        if item.get('topology') == topology:
            return item
    return None


def make_targeted_conformal_extra_check_table(data):
    rows = []
    base_rows = data['dagger30k_pure_base_targeted_conformal_extra']
    shield_rows = data['risk_shield_policy_nearmiss_mixed_targeted_conformal_test_extra']
    stats_rows = data['risk_shield_policy_nearmiss_mixed_targeted_conformal_extra_paired_stats']
    for topo in ordered_topologies(base_rows + shield_rows):
        base = find_row(base_rows, topo, 'dagger30k_pure')
        shield = find_row(shield_rows, topo, 'dagger30k_pure_risk_shield')
        stat = stats_row_for_topology(stats_rows, topo)
        if not any([base, shield]):
            continue
        rows.append([
            topo,
            row_run_label(shield or base),
            method_with_metric(base, 'success_rate_mean', True),
            method_with_metric(shield, 'success_rate_mean', True),
            delta_pp(shield, base, 'success_rate_mean'),
            (
                f"[{to_float(stat or {}, 'delta_ci95_low') * 100.0:+.2f}, "
                f"{to_float(stat or {}, 'delta_ci95_high') * 100.0:+.2f}] pp"
                if stat else '-'
            ),
            stat.get('effect_label', '') if stat else '',
            pct_or_dash(shield, 'shield_override_ratio_mean'),
            pct_or_dash(shield, 'shield_selected_action_risk_recall_mean'),
            pct_or_dash(shield, 'shield_selected_action_risk_fpr_mean'),
        ])
    return markdown_table(
        [
            'Topology',
            'Runs/Tasks',
            'Base SR',
            'Targeted SR',
            'Targeted - Base',
            'Bootstrap CI95',
            'Label',
            'Override',
            'Selected Recall',
            'Selected FPR',
        ],
        rows,
    )


def make_evidence_triggered_plan_table(data):
    rows = []
    order = {
        'Abi': 0,
        'GEA': 1,
        'DialtelecomCz': 2,
        'Waxman_MEC_300': 3,
        'Labyrinth_MEC_200': 4,
        'BA_MEC_300': 5,
    }
    for row in sorted(
        data['risk_shield_policy_nearmiss_mixed_evidence_triggered_plan'],
        key=lambda item: (order.get(item.get('topology'), 99), item.get('topology', '')),
    ):
        rows.append([
            row.get('topology', '-'),
            row.get('recommended_action', '-'),
            row.get('priority', '-'),
            fixed_or_dash(row, 'threshold', 3),
            fixed_or_dash(row, 'selected_positive_count', 1),
            fixed_or_dash(row, 'recall_lcb95', 3),
            fixed_or_dash(row, 'fpr_ucb95', 3),
            row.get('additional_positive_needed', '-'),
            row.get('estimated_additional_tasks', '-'),
            row.get('rationale', '-'),
        ])
    return markdown_table(
        [
            'Topology',
            'Action',
            'Priority',
            'Thr',
            'Positives',
            'Recall LCB95',
            'FPR UCB95',
            'Add Pos',
            'Est Tasks',
            'Rationale',
        ],
        rows,
    )


def make_evidence_triggered_ba_validation_table(data):
    base = find_row(data['dagger30k_pure_base_ba_eval'], 'BA_MEC_300', 'dagger30k_pure')
    shield = find_row(
        data['risk_shield_policy_nearmiss_mixed_evidence_triggered_ba_eval'],
        'BA_MEC_300',
        'dagger30k_pure_risk_shield',
    )
    stat = stats_row_for_topology(
        data['risk_shield_policy_nearmiss_mixed_evidence_triggered_ba_paired_stats'],
        'BA_MEC_300',
    )
    threshold = None
    for row in data['risk_shield_policy_nearmiss_mixed_evidence_triggered_conformal_thresholds']:
        if row.get('topology') == 'BA_MEC_300':
            threshold = row
            break
    rows = [[
        'BA_MEC_300',
        fixed_or_dash(threshold, 'deployment_threshold', 3),
        fixed_or_dash(threshold, 'selected_positive_count', 0),
        pct_or_dash(threshold, 'observed_recall'),
        pct_or_dash(threshold, 'observed_fpr'),
        row_run_label(shield or base),
        method_with_metric(base, 'success_rate_mean', True),
        method_with_metric(shield, 'success_rate_mean', True),
        delta_pp(shield, base, 'success_rate_mean'),
        (
            f"[{to_float(stat or {}, 'delta_ci95_low') * 100.0:+.2f}, "
            f"{to_float(stat or {}, 'delta_ci95_high') * 100.0:+.2f}] pp"
            if stat else '-'
        ),
        stat.get('effect_label', '') if stat else '',
        pct_or_dash(shield, 'shield_override_ratio_mean'),
        pct_or_dash(shield, 'shield_selected_action_risk_recall_mean'),
        pct_or_dash(shield, 'shield_selected_action_risk_fpr_mean'),
    ]]
    return markdown_table(
        [
            'Topology',
            'Deploy Thr',
            'Calibration Positives',
            'Cal Recall',
            'Cal FPR',
            'Runs/Tasks',
            'Base SR',
            'Shield SR',
            'Shield - Base',
            'Bootstrap CI95',
            'Label',
            'Override',
            'Online Recall',
            'Online FPR',
        ],
        rows,
    )


def make_evidence_triggered_default_main_table(data):
    rows = []
    base_rows = data['dagger30k_pure_base_evidence_triggered_default']
    shield_rows = data['risk_shield_policy_nearmiss_mixed_evidence_triggered_default']
    stats_rows = data['risk_shield_policy_nearmiss_mixed_evidence_triggered_default_paired_stats']
    threshold_by_topology = {
        row.get('topology'): row
        for row in data['risk_shield_policy_nearmiss_mixed_evidence_triggered_conformal_thresholds']
    }
    order = {
        'Abi': 0,
        'GEA': 1,
        'DialtelecomCz': 2,
        'Waxman_MEC_300': 3,
        'Labyrinth_MEC_200': 4,
        'BA_MEC_300': 5,
    }
    topologies = sorted(
        {row.get('topology') for row in base_rows + shield_rows + stats_rows if row.get('topology')},
        key=lambda topo: (order.get(topo, 99), topo),
    )
    for topo in topologies:
        base = find_row(base_rows, topo, 'dagger30k_pure')
        shield = find_row(shield_rows, topo, 'dagger30k_pure_risk_shield')
        stat = stats_row_for_topology(stats_rows, topo)
        threshold = threshold_by_topology.get(topo)
        if not any([base, shield, stat]):
            continue
        rows.append([
            topo,
            row_run_label(shield or base),
            fixed_or_dash(threshold, 'deployment_threshold', 3),
            method_with_metric(base, 'success_rate_mean', True),
            method_with_metric(shield, 'success_rate_mean', True),
            (
                f"{to_float(stat or {}, 'delta_mean') * 100.0:+.2f} pp"
                if stat else delta_pp(shield, base, 'success_rate_mean')
            ),
            (
                f"[{to_float(stat or {}, 'delta_ci95_low') * 100.0:+.2f}, "
                f"{to_float(stat or {}, 'delta_ci95_high') * 100.0:+.2f}] pp"
                if stat else '-'
            ),
            stat.get('effect_label', '') if stat else '',
            f"{stat.get('positive_seed_pairs', '')}/{stat.get('negative_seed_pairs', '')}/{stat.get('zero_seed_pairs', '')}"
            if stat else '-',
            pct_or_dash(shield, 'shield_override_ratio_mean'),
            pct_or_dash(shield, 'shield_selected_action_risk_recall_mean'),
            pct_or_dash(shield, 'shield_selected_action_risk_fpr_mean'),
            stat.get('base_fail_reasons', row_fail_reasons(base)) if stat else row_fail_reasons(base),
            stat.get('shield_fail_reasons', row_fail_reasons(shield)) if stat else row_fail_reasons(shield),
        ])
    return markdown_table(
        [
            'Topology',
            'Runs/Tasks',
            'Deploy Thr',
            'Base SR',
            'Default Shield SR',
            'Delta SR',
            'Bootstrap CI95',
            'Label',
            '+/-/0 Seeds',
            'Override',
            'Online Recall',
            'Online FPR',
            'Base Fail Reasons',
            'Shield Fail Reasons',
        ],
        rows,
    )


def make_evidence_triggered_failure_mode_table(data):
    rows = []
    stats_rows = data['risk_shield_policy_nearmiss_mixed_evidence_triggered_default_paired_stats']
    order = {
        'Abi': 0,
        'GEA': 1,
        'DialtelecomCz': 2,
        'Waxman_MEC_300': 3,
        'Labyrinth_MEC_200': 4,
        'BA_MEC_300': 5,
    }
    for row in sorted(stats_rows, key=lambda item: (order.get(item.get('topology'), 99), item.get('topology', ''))):
        base_counts = parse_reason_counts(row.get('base_fail_reasons', '{}'))
        shield_counts = parse_reason_counts(row.get('shield_fail_reasons', '{}'))
        base_total = sum(base_counts.values())
        shield_total = sum(shield_counts.values())
        delta_total = shield_total - base_total
        rows.append([
            row.get('topology', ''),
            str(base_total),
            str(shield_total),
            f'{delta_total:+d}',
            f"{to_float(row, 'delta_mean') * 100.0:+.2f} pp",
            format_reason_changes(base_counts, shield_counts, only_reductions=True),
            format_reason_changes(base_counts, shield_counts, only_increases=True),
        ])
    return markdown_table(
        [
            'Topology',
            'Base Failures',
            'Shield Failures',
            'Failure Delta',
            'SR Delta',
            'Reduced Failure Modes',
            'Increased Failure Modes',
        ],
        rows,
    )


def make_confidence_threshold_tradeoff_table(data):
    rows = []
    threshold_by_topology = {
        row.get('topology'): row
        for row in data['risk_shield_policy_nearmiss_mixed_confidence_thresholds']
    }
    base_rows = data['dagger30k_pure_base_targeted_conformal_extra']
    shield_rows = data['risk_shield_policy_nearmiss_mixed_confidence_test']
    stats_rows = data['risk_shield_policy_nearmiss_mixed_confidence_paired_stats']
    topologies = ordered_topologies(base_rows + shield_rows + list(threshold_by_topology.values()))
    for topo in topologies:
        threshold = threshold_by_topology.get(topo)
        base = find_row(base_rows, topo, 'dagger30k_pure')
        shield = find_row(shield_rows, topo, 'dagger30k_pure_risk_shield')
        stat = stats_row_for_topology(stats_rows, topo)
        if not any([threshold, base, shield]):
            continue
        rows.append([
            topo,
            fixed_or_dash(threshold, 'deployment_threshold', 3),
            threshold.get('evidence_label', '-') if threshold else '-',
            fixed_or_dash(threshold, 'selected_positive_count', 0),
            pct_or_dash(threshold, 'recall_lcb95'),
            pct_or_dash(threshold, 'fpr_ucb95'),
            pct_or_dash(threshold, 'predicted_override'),
            row_run_label(shield or base),
            method_with_metric(base, 'success_rate_mean', True),
            method_with_metric(shield, 'success_rate_mean', True),
            delta_pp(shield, base, 'success_rate_mean'),
            (
                f"[{to_float(stat or {}, 'delta_ci95_low') * 100.0:+.2f}, "
                f"{to_float(stat or {}, 'delta_ci95_high') * 100.0:+.2f}] pp"
                if stat else '-'
            ),
            stat.get('effect_label', '') if stat else '',
            pct_or_dash(shield, 'shield_override_ratio_mean'),
            pct_or_dash(shield, 'shield_selected_action_risk_recall_mean'),
            pct_or_dash(shield, 'shield_selected_action_risk_fpr_mean'),
        ])
    return markdown_table(
        [
            'Topology',
            'Deploy Thr',
            'Confidence Evidence',
            'Cal Positives',
            'Recall LCB95',
            'FPR UCB95',
            'Pred Override',
            'Runs/Tasks',
            'Base SR',
            'Confidence SR',
            'Confidence - Base',
            'Bootstrap CI95',
            'Label',
            'Online Override',
            'Online Recall',
            'Online FPR',
        ],
        rows,
    )


def make_cost_gated_default_table(data):
    rows = []
    decision_by_topology = {
        row.get('topology'): row
        for row in data['risk_shield_policy_nearmiss_mixed_cost_gate_decision']
    }
    base_rows = data['dagger30k_pure_base_targeted_conformal_extra']
    shield_rows = data['risk_shield_policy_nearmiss_mixed_cost_gated_default_extra']
    stats_rows = data['risk_shield_policy_nearmiss_mixed_cost_gated_default_extra_paired_stats']
    order = {
        'Abi': 0,
        'GEA': 1,
        'DialtelecomCz': 2,
        'Waxman_MEC_300': 3,
        'Labyrinth_MEC_200': 4,
        'BA_MEC_300': 5,
    }
    topologies = sorted(
        {row.get('topology') for row in base_rows + shield_rows + stats_rows if row.get('topology')},
        key=lambda topo: (order.get(topo, 99), topo),
    )
    for topo in topologies:
        decision = decision_by_topology.get(topo)
        base = find_row(base_rows, topo, 'dagger30k_pure')
        shield = find_row(shield_rows, topo, 'dagger30k_pure_risk_shield')
        stat = stats_row_for_topology(stats_rows, topo)
        rows.append([
            topo,
            decision.get('decision', '-') if decision else '-',
            fixed_or_dash(decision, 'validation_delta_mean', 4),
            str(int(to_float(decision, 'no_legal_action_delta'))) if decision else '-',
            row_run_label(shield or base),
            method_with_metric(base, 'success_rate_mean', True),
            method_with_metric(shield, 'success_rate_mean', True),
            (
                f"{to_float(stat or {}, 'delta_mean') * 100.0:+.2f} pp"
                if stat else delta_pp(shield, base, 'success_rate_mean')
            ),
            (
                f"[{to_float(stat or {}, 'delta_ci95_low') * 100.0:+.2f}, "
                f"{to_float(stat or {}, 'delta_ci95_high') * 100.0:+.2f}] pp"
                if stat else '-'
            ),
            stat.get('effect_label', '') if stat else '',
            pct_or_dash(shield, 'shield_override_ratio_mean'),
            stat.get('base_fail_reasons', row_fail_reasons(base)) if stat else row_fail_reasons(base),
            stat.get('shield_fail_reasons', row_fail_reasons(shield)) if stat else row_fail_reasons(shield),
        ])
    return markdown_table(
        [
            'Topology',
            'Gate Decision',
            'Validation Delta',
            'Validation NoLegal Delta',
            'Held-Out Runs/Tasks',
            'Base SR',
            'Cost-Gated SR',
            'Held-Out Delta',
            'Held-Out CI95',
            'Label',
            'Override',
            'Base Fail Reasons',
            'Gated Fail Reasons',
        ],
        rows,
    )


def make_unseen_topology_conformal_table(data):
    rows = []
    base = find_row(data['dagger30k_pure_base_ba1000_unseen'], 'BA_MEC_1000', 'dagger30k_pure')
    low_thr = find_row(
        data['risk_shield_policy_nearmiss_mixed_ba1000_eval_smoke'],
        'BA_MEC_1000',
        'dagger30k_pure_risk_shield',
    )
    conformal = find_row(
        data['risk_shield_policy_nearmiss_mixed_conformal_ba1000_unseen'],
        'BA_MEC_1000',
        'dagger30k_pure_risk_shield',
    )
    topology_head = find_row(
        data['risk_shield_policy_nearmiss_mixed_topology_conditioned_ba1000_unseen'],
        'BA_MEC_1000',
        'dagger30k_pure_risk_shield',
    )
    specs = [
        ('base policy', 'no shield', base),
        ('forced BA300 low threshold', '0.14 transferred', low_thr),
        ('conformal weak-evidence fallback', '0.95 fallback', conformal),
        ('topology-conditioned safe head', 'support-gated 0.95', topology_head),
    ]
    for variant, threshold_policy, row in specs:
        rows.append([
            'BA_MEC_1000',
            variant,
            threshold_policy,
            row_run_label(row) if row else '-',
            pct_or_dash(row, 'success_rate_mean'),
            pct_or_dash(row, 'shield_override_ratio_mean') if row else '-',
            pct_or_dash(row, 'shield_selected_action_risk_fpr_mean') if row else '-',
            fixed_or_dash(row, 'shield_selected_action_risk_ece_mean') if row else '-',
            row_fail_reasons(row) if row else '-',
        ])
    return markdown_table(
        [
            'Topology',
            'Variant',
            'Threshold Policy',
            'Runs/Tasks',
            'SR',
            'Override',
            'Selected FPR',
            'Selected ECE',
            'Fail Reasons',
        ],
        rows,
    )


def make_topology_conditioned_threshold_table(data):
    source_rows = data['risk_shield_policy_nearmiss_mixed_topology_conditioned_thresholds']
    order = {
        'Abi': 0,
        'GEA': 1,
        'DialtelecomCz': 2,
        'Waxman_MEC_150': 3,
        'Waxman_MEC_300': 4,
        'Waxman_MEC_1000': 5,
        'Labyrinth_MEC_200': 6,
        'BA_MEC_300': 7,
        'BA_MEC_1000': 8,
    }
    rows = []
    for row in sorted(source_rows, key=lambda item: (order.get(item.get('topology'), 99), item.get('topology', ''))):
        nearest = row.get('nearest_topology', '-')
        nearest_similarity = fixed_or_dash(row, 'nearest_similarity', 3)
        rows.append([
            row.get('topology', '-'),
            fixed_or_dash(row, 'deployment_threshold', 3),
            fixed_or_dash(row, 'topology_prior_threshold', 3),
            row.get('decision', '-'),
            row.get('evidence_label', '-'),
            f'{nearest} ({nearest_similarity})',
            fixed_or_dash(row, 'effective_neighbors', 2),
            str(int(to_float(row, 'node_num'))) if row.get('node_num', '') not in ('', None) else '-',
            fixed_or_dash(row, 'mean_degree', 2),
            pct_or_dash(row, 'compute_density'),
        ])
    return markdown_table(
        [
            'Topology',
            'Deploy Thr',
            'Topology Prior',
            'Decision',
            'Evidence',
            'Nearest Strong Topology',
            'Eff Neighbors',
            'Nodes',
            'Mean Degree',
            'Compute Density',
        ],
        rows,
    )


def make_topology_conditioned_unseen_scale_table(data):
    threshold_rows = data['risk_shield_policy_nearmiss_mixed_topology_conditioned_thresholds']
    threshold_by_topology = {row.get('topology'): row for row in threshold_rows}
    base_rows = (
        data['dagger30k_pure_base_ba1000_unseen']
        + data['dagger30k_pure_base_waxman_unseen']
    )
    shield_rows = (
        data['risk_shield_policy_nearmiss_mixed_topology_conditioned_ba1000_unseen']
        + data['risk_shield_policy_nearmiss_mixed_topology_conditioned_waxman_unseen']
    )
    rows = []
    for topology in ['Waxman_MEC_150', 'Waxman_MEC_1000', 'BA_MEC_1000']:
        threshold = threshold_by_topology.get(topology)
        base = find_row(base_rows, topology, 'dagger30k_pure')
        shield = find_row(shield_rows, topology, 'dagger30k_pure_risk_shield')
        rows.append([
            topology,
            fixed_or_dash(threshold, 'topology_prior_threshold', 3),
            fixed_or_dash(threshold, 'deployment_threshold', 3),
            threshold.get('decision', '-') if threshold else '-',
            f"{threshold.get('nearest_topology', '-')} ({fixed_or_dash(threshold, 'nearest_similarity', 3)})"
            if threshold else '-',
            row_run_label(base) if base else row_run_label(shield) if shield else '-',
            pct_or_dash(base, 'success_rate_mean'),
            pct_or_dash(shield, 'success_rate_mean'),
            delta_pp(shield, base, 'success_rate_mean'),
            pct_or_dash(shield, 'shield_override_ratio_mean'),
            pct_or_dash(shield, 'shield_selected_action_risk_fpr_mean'),
        ])
    return markdown_table(
        [
            'Topology',
            'Topology Prior',
            'Deploy Thr',
            'Decision',
            'Nearest Strong Topology',
            'Runs/Tasks',
            'Base SR',
            'Safe-Head SR',
            'Safe-Head - Base',
            'Override',
            'Selected FPR',
        ],
        rows,
    )


def make_topology_conditioned_loo_table(data):
    loo_rows = data['risk_shield_policy_nearmiss_mixed_topology_conditioned_loo_prior_thresholds']
    exact_rows = data['risk_shield_policy_nearmiss_mixed_targeted_conformal_thresholds']
    eval_rows = data['risk_shield_policy_nearmiss_mixed_topology_conditioned_loo_prior_eval']
    base_rows = data['dagger30k_pure_base_loo_prior_eval']
    order = {
        'Abi': 0,
        'GEA': 1,
        'DialtelecomCz': 2,
        'Waxman_MEC_300': 3,
        'Labyrinth_MEC_200': 4,
        'BA_MEC_300': 5,
    }
    exact_by_topology = {row.get('topology'): row for row in exact_rows}
    rows = []
    for row in sorted(loo_rows, key=lambda item: (order.get(item.get('topology'), 99), item.get('topology', ''))):
        topology = row.get('topology', '-')
        exact = exact_by_topology.get(topology)
        eval_row = find_row(eval_rows, topology, 'dagger30k_pure_risk_shield')
        base_row = find_row(base_rows, topology, 'dagger30k_pure')
        exact_threshold = '-'
        if exact:
            exact_threshold = fixed_or_dash(exact, 'deployment_threshold', 3)
        rows.append([
            topology,
            exact_threshold,
            fixed_or_dash(row, 'deployment_threshold', 3),
            row.get('decision', '-'),
            f"{row.get('nearest_topology', '-')} ({fixed_or_dash(row, 'nearest_similarity', 3)})",
            fixed_or_dash(row, 'effective_neighbors', 2),
            pct_or_dash(base_row, 'success_rate_mean'),
            pct_or_dash(eval_row, 'success_rate_mean'),
            delta_pp(eval_row, base_row, 'success_rate_mean'),
            pct_or_dash(eval_row, 'shield_override_ratio_mean'),
            pct_or_dash(eval_row, 'shield_selected_action_risk_recall_mean'),
            pct_or_dash(eval_row, 'shield_selected_action_risk_fpr_mean'),
        ])
    return markdown_table(
        [
            'Held-Out Topology',
            'Exact Thr',
            'LOO Prior Thr',
            'Decision',
            'Nearest Strong Topology',
            'Eff Neighbors',
            'Base SR',
            'LOO SR',
            'LOO - Base',
            'LOO Override',
            'LOO Recall',
            'LOO FPR',
        ],
        rows,
    )


def make_risk_shield_ablation_decision_table(data):
    rows = []
    specs = [
        (
            'base policy',
            '1000x5 formal',
            data['dagger30k_pure_base_calibrated_test_formal'],
            'dagger30k_pure',
            None,
            'No learned shield; reference policy.',
        ),
        (
            'context shield',
            '500x2 diagnostic',
            data['risk_shield_multitopo_context_key_eval'] + data['risk_shield_multitopo_context_large_eval'],
            'dagger30k_pure_risk_shield',
            data['risk_shield_multitopo_context_threshold_audit_large_formal'],
            'Topology context fixes Dial calibration but BA tail recall remains weak.',
        ),
        (
            'tail-weighted',
            '500x2 diagnostic',
            data['risk_shield_multitopo_context_tail_weighted_key_eval']
            + data['risk_shield_multitopo_context_tail_weighted_large_eval'],
            'dagger30k_pure_risk_shield',
            data['risk_shield_multitopo_context_tail_weighted_threshold_audit_large'],
            'Upweights selected risky samples; helps Labyrinth/BA but still sparse.',
        ),
        (
            'policy-conditioned',
            '500x2 diagnostic',
            data['risk_shield_policy_context_tail_weighted_key_eval']
            + data['risk_shield_policy_context_tail_weighted_large_eval'],
            'dagger30k_pure_risk_shield',
            data['risk_shield_policy_context_tail_weighted_threshold_audit_large'],
            'Exposes policy proposal; improves BA separability with more override.',
        ),
        (
            'active counterfactual',
            '500x2 diagnostic',
            data['risk_shield_active_tail_policy_context_key_eval']
            + data['risk_shield_active_tail_policy_context_large_eval'],
            'dagger30k_pure_risk_shield',
            data['risk_shield_active_tail_policy_context_threshold_audit_all'],
            'Naive risky-candidate mining over-conserves on Abi; negative result.',
        ),
        (
            'stress-mixed',
            '500x2 diagnostic',
            data['risk_shield_stress_mixed_policy_context_key_eval']
            + data['risk_shield_stress_mixed_policy_context_large_eval'],
            'dagger30k_pure_risk_shield',
            data['risk_shield_stress_mixed_policy_context_threshold_audit_large'],
            'Pressure data improves Labyrinth but does not fully solve BA.',
        ),
        (
            'policy-near-miss v3',
            '500x2 diagnostic',
            data['risk_shield_policy_nearmiss_mixed_policy_context_key_eval']
            + data['risk_shield_policy_nearmiss_mixed_policy_context_large_eval'],
            'dagger30k_pure_risk_shield',
            data['risk_shield_policy_nearmiss_mixed_policy_context_threshold_audit_large'],
            'Best tail-mining variant; stochastic policy-boundary samples expose BA risks.',
        ),
        (
            'calibrated v3',
            '1000x5 formal',
            data['risk_shield_policy_nearmiss_mixed_calibrated_test_formal'],
            'dagger30k_pure_risk_shield',
            data['risk_shield_policy_nearmiss_mixed_policy_context_threshold_audit_large'],
            'Main safety result; strong Dial gain, BA tail repair with low threshold.',
        ),
        (
            'conformal v3',
            '1000x5 formal',
            data['risk_shield_policy_nearmiss_mixed_conformal_test_formal'],
            'dagger30k_pure_risk_shield',
            data['risk_shield_policy_nearmiss_mixed_conformal_thresholds'],
            'Conservative evidence-aware variant; keeps Dial gain, avoids weak-evidence low thresholds.',
        ),
        (
            'targeted conformal v3',
            '1000x5 formal',
            data['risk_shield_policy_nearmiss_mixed_targeted_conformal_test_formal'],
            'dagger30k_pure_risk_shield',
            data['risk_shield_policy_nearmiss_mixed_targeted_conformal_thresholds'],
            'Adds stochastic near-miss calibration for BA/Labyrinth; restores tail coverage with lower override.',
        ),
    ]
    for variant, protocol, eval_rows, method, audit_rows, decision in specs:
        abi = find_row(eval_rows, 'Abi', method)
        dial = find_row(eval_rows, 'DialtelecomCz', method)
        ba = find_row(eval_rows, 'BA_MEC_300', method)
        ba_audit = recommended_threshold_row(audit_rows or [], 'BA_MEC_300') if audit_rows else None
        if ba_audit is None and audit_rows:
            ba_audit = find_row(audit_rows, 'BA_MEC_300', '')
            if ba_audit is None:
                for row in audit_rows:
                    if row.get('topology') == 'BA_MEC_300':
                        ba_audit = row
                        break
        ba_threshold = '-'
        if ba_audit:
            ba_threshold_raw = ba_audit.get('threshold', ba_audit.get('deployment_threshold', '-'))
            try:
                ba_threshold = f'{float(ba_threshold_raw):.3f}'
            except (TypeError, ValueError):
                ba_threshold = ba_threshold_raw or '-'
        rows.append([
            variant,
            protocol,
            pct_or_dash(abi, 'success_rate_mean'),
            pct_or_dash(dial, 'success_rate_mean'),
            pct_or_dash(ba, 'success_rate_mean'),
            pct_or_dash(ba, 'shield_override_ratio_mean') if ba else '-',
            ba_threshold,
            (
                pct_or_dash(ba_audit, 'selected_recall')
                if ba_audit and ba_audit.get('selected_recall', '') not in ('', None)
                else pct_or_dash(ba_audit, 'observed_recall')
                if ba_audit else '-'
            ),
            decision,
        ])
    return markdown_table(
        [
            'Variant',
            'Protocol',
            'Abi SR',
            'Dial SR',
            'BA SR',
            'BA Override',
            'BA Audit/Deploy Thr',
            'BA Audit Recall',
            'Decision',
        ],
        rows,
    )


def make_policy_nearmiss_evidence_threshold_table(data):
    rows = []
    for row in data['risk_shield_policy_nearmiss_mixed_evidence_thresholds']:
        rows.append([
            row.get('topology', ''),
            fixed_or_dash(row, 'threshold', 3),
            fixed_or_dash(row, 'evidence_threshold', 3),
            row.get('evidence_label', ''),
            fixed_or_dash(row, 'selected_positive_count', 1),
            pct_or_dash(row, 'selected_recall'),
            pct_or_dash(row, 'selected_recall_lcb95'),
            pct_or_dash(row, 'selected_fpr'),
            pct_or_dash(row, 'selected_fpr_ucb95'),
            pct_or_dash(row, 'selected_predicted_risk_rate'),
        ])
    return markdown_table(
        [
            'Topology',
            'Point Thr',
            'Evidence Thr',
            'Evidence Label',
            'Selected Positives',
            'Recall',
            'Recall LCB95',
            'FPR',
            'FPR UCB95',
            'Predicted Override',
        ],
        rows,
    )


def make_sfc_chain_metrics_table(data):
    rows = []
    for row in data['sfc_metrics_cross_topo']:
        rows.append([
            row.get('topology', ''),
            row.get('method', ''),
            row_run_label(row),
            pct(to_float(row, 'success_rate_mean')),
            fixed(to_float(row, 'success_throughput_mean')),
            pct(to_float(row, 'admission_wait_time_fraction_mean')),
            fixed(to_float(row, 'avg_service_chain_length_mean'), 2),
            fixed(to_float(row, 'avg_success_service_chain_length_mean'), 2),
            fixed(to_float(row, 'admission_rejects_per_task_mean'), 2),
            row_fail_reasons(row),
        ])
    return markdown_table(
        [
            'Topology',
            'Method',
            'Runs/Tasks',
            'SR',
            'Success TP',
            'Wait Frac',
            'Avg Chain',
            'Success Avg Chain',
            'Rejects/Task',
            'Fail Reasons',
        ],
        rows,
    )


def make_advanced_sim_table(data):
    rows = []
    specs = [
        ('smoke', data['advanced_sim_smoke']),
        ('cross_topology', data['advanced_sim_cross_topo']),
    ]
    for setting, dataset in specs:
        for row in dataset:
            rows.append([
                setting,
                row.get('task_config', ''),
                row.get('topology', ''),
                row.get('method', ''),
                row_run_label(row),
                pct(to_float(row, 'success_rate_mean')),
                fixed(to_float(row, 'success_throughput_mean')),
                pct(to_float(row, 'admission_wait_time_fraction_mean')),
                fixed(to_float(row, 'admission_rejects_per_task_mean'), 2),
                row_fail_reasons(row),
            ])
    return markdown_table(
        [
            'Setting',
            'Task Config',
            'Topology',
            'Method',
            'Runs/Tasks',
            'SR',
            'Success TP',
            'Wait Frac',
            'Rejects/Task',
            'Fail Reasons',
        ],
        rows,
    )


def make_advanced_sim_smoke_table(data):
    rows = []
    dataset = data['advanced_sim_smoke']
    for row in dataset:
        rows.append([
            row.get('task_config', ''),
            row.get('topology', ''),
            row.get('method', ''),
            row.get('num_runs', ''),
            row.get('num_tasks', ''),
            pct(to_float(row, 'success_rate_mean')),
            fixed(to_float(row, 'success_throughput_mean')),
            pct(to_float(row, 'admission_wait_time_fraction_mean')),
            fixed(to_float(row, 'admission_rejects_per_task_mean'), 2),
            row_fail_reasons(row),
        ])
    return markdown_table(
        [
            'Task Config',
            'Topology',
            'Method',
            'Runs',
            'Tasks',
            'SR',
            'Success TP',
            'Wait Frac',
            'Rejects/Task',
            'Fail Reasons',
        ],
        rows,
    )


def make_queue_aware_admission_table(data):
    rows = []
    dataset = data['queue_aware_admission_smoke']
    for row in dataset:
        rows.append([
            row.get('task_config', ''),
            row.get('topology', ''),
            row.get('method', ''),
            row_run_label(row),
            pct(to_float(row, 'success_rate_mean')),
            fixed(to_float(row, 'success_throughput_mean')),
            pct(to_float(row, 'admission_wait_time_fraction_mean')),
            fixed(to_float(row, 'admission_rejects_per_task_mean'), 2),
            fixed(to_float(row, 'admission_queue_avg_len_mean'), 2),
            fixed(to_float(row, 'admission_queue_max_len_mean'), 2),
            fixed(to_float(row, 'admission_queue_drops_per_task_mean'), 2),
            fixed(to_float(row, 'admission_queue_wait_time_per_task_mean'), 2),
        ])
    return markdown_table(
        [
            'Task Config',
            'Topology',
            'Method',
            'Runs/Tasks',
            'SR',
            'Success TP',
            'Wait Frac',
            'Rejects/Task',
            'Queue Avg Len',
            'Queue Max Len',
            'Queue Drops/Task',
            'Queue Wait/Task',
        ],
        rows,
    )


def make_queue_aware_admission_comparison_table(data):
    rows = []
    specs = [
        ('original_wait', data['advanced_sim_cross_topo']),
        ('queue_size32_slack', data['queue_aware_admission_cross_topo']),
        ('queue_size8_slack', data['queue_aware_admission_size8_cross_topo']),
    ]
    for setting, dataset in specs:
        for row in dataset:
            rows.append([
                setting,
                row.get('topology', ''),
                row.get('method', ''),
                row_run_label(row),
                pct(to_float(row, 'success_rate_mean')),
                fixed(to_float(row, 'success_throughput_mean')),
                pct(to_float(row, 'admission_wait_time_fraction_mean')),
                fixed(to_float(row, 'admission_rejects_per_task_mean'), 2),
                fixed(to_float(row, 'admission_queue_avg_len_mean'), 2),
                fixed(to_float(row, 'admission_queue_drops_per_task_mean'), 2),
            ])
    return markdown_table(
        [
            'Setting',
            'Topology',
            'Method',
            'Runs/Tasks',
            'SR',
            'Success TP',
            'Wait Frac',
            'Rejects/Task',
            'Queue Avg Len',
            'Queue Drops/Task',
        ],
        rows,
    )


def make_queue_aware_delta_table(data):
    rows = []
    baseline = data['advanced_sim_cross_topo']
    variants = [
        ('queue_size32_slack', data['queue_aware_admission_cross_topo']),
        ('queue_size8_slack', data['queue_aware_admission_size8_cross_topo']),
    ]
    for setting, dataset in variants:
        for row in dataset:
            base = find_row(baseline, row.get('topology', ''), row.get('method', ''))
            if base is None:
                continue
            rows.append([
                setting,
                row.get('topology', ''),
                row.get('method', ''),
                f"{(to_float(row, 'success_rate_mean') - to_float(base, 'success_rate_mean')) * 100.0:+.2f} pp",
                f"{to_float(row, 'success_throughput_mean') - to_float(base, 'success_throughput_mean'):+.4f}",
                f"{(to_float(row, 'admission_wait_time_fraction_mean') - to_float(base, 'admission_wait_time_fraction_mean')) * 100.0:+.2f} pp",
                f"{to_float(row, 'admission_rejects_per_task_mean') - to_float(base, 'admission_rejects_per_task_mean'):+.2f}",
                fixed(to_float(row, 'admission_queue_avg_len_mean'), 2),
                fixed(to_float(row, 'admission_queue_drops_per_task_mean'), 2),
            ])
    return markdown_table(
        [
            'Variant',
            'Topology',
            'Method',
            'Delta SR',
            'Delta Success TP',
            'Delta Wait Frac',
            'Delta Rejects/Task',
            'Queue Avg Len',
            'Queue Drops/Task',
        ],
        rows,
    )


def make_learned_admission_table(data):
    rows = []
    specs = [
        ('original_wait', data['advanced_sim_cross_topo']),
        ('queue_size8_slack', data['queue_aware_admission_size8_cross_topo']),
        ('learned_admission_ksp', data['learned_admission_ksp']),
        ('learned_admission_safe', data['learned_admission_safe']),
    ]
    for setting, dataset in specs:
        for row in dataset:
            rows.append([
                setting,
                row.get('topology', ''),
                row.get('method', ''),
                row_run_label(row),
                pct(to_float(row, 'success_rate_mean')),
                fixed(to_float(row, 'success_throughput_mean')),
                pct(to_float(row, 'admission_wait_time_fraction_mean')),
                fixed(to_float(row, 'admission_rejects_per_task_mean'), 2),
                fixed(to_float(row, 'admission_queue_drops_per_task_mean'), 2),
                pct(to_float(row, 'learned_admission_accept_pred_ratio_mean')),
                pct(to_float(row, 'learned_admission_wait_pred_ratio_mean')),
                pct(to_float(row, 'learned_admission_drop_pred_ratio_mean')),
                pct(to_float(row, 'learned_admission_unsafe_accept_ratio_mean')),
            ])
    return markdown_table(
        [
            'Setting',
            'Topology',
            'Method',
            'Runs/Tasks',
            'SR',
            'Success TP',
            'Wait Frac',
            'Rejects/Task',
            'Queue Drops/Task',
            'Pred Accept',
            'Pred Wait',
            'Pred Drop',
            'Unsafe Accept',
        ],
        rows,
    )


def make_learned_admission_delta_table(data):
    rows = []
    baseline = data['advanced_sim_cross_topo']
    for setting, dataset in [
        ('learned_admission_ksp', data['learned_admission_ksp']),
        ('learned_admission_safe', data['learned_admission_safe']),
    ]:
        for row in dataset:
            method = row.get('method', '').replace('_learned_admission', '')
            base = find_row(baseline, row.get('topology', ''), method)
            if base is None:
                continue
            rows.append([
                setting,
                row.get('topology', ''),
                method,
                f"{(to_float(row, 'success_rate_mean') - to_float(base, 'success_rate_mean')) * 100.0:+.2f} pp",
                f"{to_float(row, 'success_throughput_mean') - to_float(base, 'success_throughput_mean'):+.4f}",
                f"{(to_float(row, 'admission_wait_time_fraction_mean') - to_float(base, 'admission_wait_time_fraction_mean')) * 100.0:+.2f} pp",
                f"{to_float(row, 'admission_rejects_per_task_mean') - to_float(base, 'admission_rejects_per_task_mean'):+.2f}",
                pct(to_float(row, 'learned_admission_drop_pred_ratio_mean')),
                pct(to_float(row, 'learned_admission_unsafe_accept_ratio_mean')),
            ])
    return markdown_table(
        [
            'Variant',
            'Topology',
            'Base Method',
            'Delta SR',
            'Delta Success TP',
            'Delta Wait Frac',
            'Delta Rejects/Task',
            'Pred Drop',
            'Unsafe Accept',
        ],
        rows,
    )


def make_two_stage_admission_table(data):
    rows = []
    specs = [
        ('gate0.50_wait0.45', data['two_stage_admission_ksp_default']),
        ('gate0.80_wait0.90', data['two_stage_admission_ksp_high_threshold']),
        ('gate0.65_wait0.95', data['two_stage_admission_ksp_gate065']),
    ]
    for setting, dataset in specs:
        for row in dataset:
            rows.append([
                setting,
                row.get('topology', ''),
                row.get('method', ''),
                row_run_label(row),
                pct(to_float(row, 'success_rate_mean')),
                fixed(to_float(row, 'success_throughput_mean')),
                pct(to_float(row, 'admission_wait_time_fraction_mean')),
                fixed(to_float(row, 'admission_rejects_per_task_mean'), 2),
                fixed(to_float(row, 'admission_queue_drops_per_task_mean'), 2),
                pct(to_float(row, 'learned_admission_accept_pred_ratio_mean')),
                pct(to_float(row, 'learned_admission_wait_pred_ratio_mean')),
                pct(to_float(row, 'learned_admission_drop_pred_ratio_mean')),
                pct(to_float(row, 'learned_admission_unsafe_accept_ratio_mean')),
                fixed(to_float(row, 'learned_admission_candidates_per_admitted_task_mean'), 2),
                pct(to_float(row, 'learned_admission_drop_fraction_mean')),
                pct(to_float(row, 'learned_admission_offered_success_rate_mean')),
            ])
    return markdown_table(
        [
            'Thresholds',
            'Topology',
            'Method',
            'Runs/Tasks',
            'SR',
            'Success TP',
            'Wait Frac',
            'Rejects/Task',
            'Queue Drops/Task',
            'Pred Accept',
            'Pred Wait',
            'Pred Drop',
            'Unsafe Accept',
            'Candidates/Admitted',
            'Drop Frac',
            'Offered SR',
        ],
        rows,
    )


def make_two_stage_admission_delta_table(data):
    rows = []
    baseline = data['advanced_sim_cross_topo']
    specs = [
        ('gate0.50_wait0.45', data['two_stage_admission_ksp_default']),
        ('gate0.80_wait0.90', data['two_stage_admission_ksp_high_threshold']),
        ('gate0.65_wait0.95', data['two_stage_admission_ksp_gate065']),
    ]
    for setting, dataset in specs:
        for row in dataset:
            method = row.get('method', '').replace('_two_stage_admission', '')
            base = find_row(baseline, row.get('topology', ''), method)
            if base is None:
                continue
            rows.append([
                setting,
                row.get('topology', ''),
                method,
                f"{(to_float(row, 'success_rate_mean') - to_float(base, 'success_rate_mean')) * 100.0:+.2f} pp",
                f"{to_float(row, 'success_throughput_mean') - to_float(base, 'success_throughput_mean'):+.4f}",
                f"{(to_float(row, 'admission_wait_time_fraction_mean') - to_float(base, 'admission_wait_time_fraction_mean')) * 100.0:+.2f} pp",
                f"{to_float(row, 'admission_rejects_per_task_mean') - to_float(base, 'admission_rejects_per_task_mean'):+.2f}",
                fixed(to_float(row, 'admission_queue_drops_per_task_mean'), 2),
                pct(to_float(row, 'learned_admission_accept_pred_ratio_mean')),
                pct(to_float(row, 'learned_admission_wait_pred_ratio_mean')),
                pct(to_float(row, 'learned_admission_unsafe_accept_ratio_mean')),
                pct(to_float(row, 'learned_admission_offered_success_rate_mean')),
            ])
    return markdown_table(
        [
            'Thresholds',
            'Topology',
            'Base Method',
            'Delta SR',
            'Delta Success TP',
            'Delta Wait Frac',
            'Delta Rejects/Task',
            'Queue Drops/Task',
            'Pred Accept',
            'Pred Wait',
            'Unsafe Accept',
            'Offered SR',
        ],
        rows,
    )


def make_counterfactual_admission_table(data):
    rows = []
    specs = [
        ('resample_accept_heavy_v1', data['counterfactual_admission_smoke_v1']),
        ('resample_drop_heavy_v2', data['counterfactual_admission_smoke_v2']),
        ('arrival_accept_heavy_v1', data['counterfactual_admission_arrival_smoke_v1']),
        ('arrival_drop_heavy_v2', data['counterfactual_admission_arrival_smoke_v2']),
        ('arrival_balanced_v3', data['counterfactual_admission_arrival_balanced_smoke']),
        ('arrival_balanced_drop50', data['counterfactual_admission_arrival_balanced_drop50']),
        ('arrival_balanced_drop20', data['counterfactual_admission_arrival_balanced_drop20']),
        ('arrival_balanced_drop50_waitm05', data['counterfactual_admission_arrival_balanced_drop50_waitm05']),
        ('arrival_pressure_v4', data['counterfactual_admission_arrival_pressure_smoke']),
        ('arrival_pressure_drop50', data['counterfactual_admission_arrival_pressure_drop50']),
        ('arrival_pressure_sla_wait20', data['counterfactual_admission_arrival_pressure_sla_wait20']),
        ('arrival_pressure_sla_wait35', data['counterfactual_admission_arrival_pressure_sla_wait35']),
    ]
    for setting, dataset in specs:
        for row in dataset:
            rows.append([
                setting,
                row.get('topology', ''),
                row.get('method', ''),
                row_run_label(row),
                pct(to_float(row, 'success_rate_mean')),
                fixed(to_float(row, 'success_throughput_mean')),
                pct(to_float(row, 'admission_wait_time_fraction_mean')),
                fixed(to_float(row, 'admission_rejects_per_task_mean'), 2),
                fixed(to_float(row, 'admission_queue_drops_per_task_mean'), 2),
                pct(to_float(row, 'learned_admission_accept_pred_ratio_mean')),
                pct(to_float(row, 'learned_admission_wait_pred_ratio_mean')),
                pct(to_float(row, 'learned_admission_drop_pred_ratio_mean')),
                pct(to_float(row, 'learned_admission_unsafe_accept_ratio_mean')),
                pct(to_float(row, 'learned_admission_wait_action_ratio_mean')),
                pct(to_float(row, 'learned_admission_deadline_drop_fraction_mean')),
                pct(to_float(row, 'learned_admission_drop_budget_block_ratio_mean')),
                fixed(to_float(row, 'learned_admission_candidates_per_admitted_task_mean'), 2),
                pct(to_float(row, 'learned_admission_drop_fraction_mean')),
                pct(to_float(row, 'learned_admission_offered_success_rate_mean')),
                fixed(learned_admission_sla_score(row), 4),
                row_fail_reasons(row),
            ])
    return markdown_table(
        [
            'Setting',
            'Topology',
            'Method',
            'Runs/Tasks',
            'SR',
            'Success TP',
            'Wait Frac',
            'Rejects/Task',
            'Queue Drops/Task',
            'Pred Accept',
            'Pred Wait',
            'Pred Drop',
            'Unsafe Accept',
            'Wait Action',
            'Deadline Drop',
            'Budget Block',
            'Candidates/Admitted',
            'Drop Frac',
            'Offered SR',
            'SLA Score',
            'Fail Reasons',
        ],
        rows,
    )


def make_counterfactual_sla_sweep_table(data):
    dataset = sorted(
        data['counterfactual_admission_pressure_sla_sweep_smoke'],
        key=learned_admission_sla_score,
        reverse=True,
    )
    rows = []
    for row in dataset:
        rows.append([
            row.get('topology', ''),
            row.get('method', ''),
            row_run_label(row),
            fixed(learned_admission_sla_score(row), 4),
            pct(to_float(row, 'learned_admission_offered_success_rate_mean')),
            pct(to_float(row, 'success_rate_mean')),
            fixed(to_float(row, 'success_throughput_mean')),
            pct(to_float(row, 'admission_wait_time_fraction_mean')),
            pct(to_float(row, 'learned_admission_wait_action_ratio_mean')),
            pct(to_float(row, 'learned_admission_deadline_drop_fraction_mean')),
            pct(to_float(row, 'learned_admission_drop_fraction_mean')),
            pct(to_float(row, 'learned_admission_drop_budget_block_ratio_mean')),
            pct(to_float(row, 'learned_admission_wait_budget_block_ratio_mean')),
            row_fail_reasons(row),
        ])
    return markdown_table(
        [
            'Topology',
            'Method',
            'Runs/Tasks',
            'SLA Score',
            'Offered SR',
            'SR',
            'Success TP',
            'Wait Frac',
            'Wait Action',
            'Deadline Drop',
            'Drop Frac',
            'Drop Budget Block',
            'Wait Budget Block',
            'Fail Reasons',
        ],
        rows,
    )


def row_fail_reasons(row):
    if row is None:
        return ''
    return row.get('fail_reasons', '{}')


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


def format_reason_changes(base_counts, shield_counts, only_reductions=False, only_increases=False):
    changes = []
    for reason in sorted(set(base_counts) | set(shield_counts)):
        delta = int(shield_counts.get(reason, 0)) - int(base_counts.get(reason, 0))
        if only_reductions and delta >= 0:
            continue
        if only_increases and delta <= 0:
            continue
        if delta == 0:
            continue
        changes.append((abs(delta), reason, delta))
    if not changes:
        return '-'
    changes.sort(reverse=True)
    return '; '.join(f'{reason}: {delta:+d}' for _magnitude, reason, delta in changes[:3])


def ordered_topologies(rows):
    preferred = ['Abi', 'GEA', 'DialtelecomCz']
    present = {row.get('topology', '') for row in rows}
    ordered = [topo for topo in preferred if topo in present]
    ordered.extend(sorted(topo for topo in present if topo and topo not in preferred))
    return ordered


def make_ppo_table(data):
    rows = []
    for label, dataset, baseline_method, ppo_method in [
        ('wait', data['ppo_30k_wait'], 'dagger_30k_wait', 'wait_ppo_30k_abi'),
        ('no_wait', data['ppo_30k_no_wait'], 'dagger_30k_system', 'wait_ppo_30k_abi_system'),
    ]:
        base = find_row(dataset, 'Abi', baseline_method)
        ppo = find_row(dataset, 'Abi', ppo_method)
        if not base or not ppo:
            continue
        rows.append([
            label,
            pct(to_float(base, 'success_rate_mean')),
            pct(to_float(ppo, 'success_rate_mean')),
            fixed(to_float(base, 'success_throughput_mean')),
            fixed(to_float(ppo, 'success_throughput_mean')),
            pct(to_float(base, 'action_overridden_ratio_mean')),
            pct(to_float(ppo, 'action_overridden_ratio_mean')),
        ])
    return markdown_table(
        [
            'Setting',
            'DAgger 30k SR',
            'PPO SR',
            'DAgger 30k Success TP',
            'PPO Success TP',
            'DAgger Override',
            'PPO Override',
        ],
        rows,
    )


def make_cross_topology_table(data):
    rows = []
    dataset = data['standard_no_wait']
    for topo, topo_rows in sorted(rows_by_topology(dataset).items()):
        bc = find_row(topo_rows, topo, 'bc_safe_wait_system')
        dagger = find_row(topo_rows, topo, 'dagger_weighted_mistake_system')
        greedy = find_row(topo_rows, topo, 'greedy_safe')
        if not any([bc, dagger, greedy]):
            continue
        rows.append([
            topo,
            pct(to_float(bc or {}, 'success_rate_mean')),
            pct(to_float(dagger or {}, 'success_rate_mean')),
            pct(to_float(greedy or {}, 'success_rate_mean')),
            pct(to_float(bc or {}, 'action_overridden_ratio_mean')),
            pct(to_float(dagger or {}, 'action_overridden_ratio_mean')),
        ])
    return markdown_table(
        ['Topology', 'BC SR', 'DAgger SR', 'Greedy SR', 'BC Override', 'DAgger Override'],
        rows,
    )


def make_stress_table(data):
    rows = []
    dataset = data['stress_no_wait']
    for row in dataset:
        method = row.get('method', '')
        if method not in ('dagger_8k_system', 'dagger_30k_system', 'greedy_safe'):
            continue
        rows.append([
            row.get('task_config', ''),
            row.get('topology', ''),
            method,
            pct(to_float(row, 'success_rate_mean')),
            pct(to_float(row, 'action_overridden_ratio_mean')),
            fixed(to_float(row, 'completion_time_mean')),
        ])
    return markdown_table(
        ['Task Config', 'Topology', 'Method', 'SR', 'Override', 'Completion'],
        rows,
    )


def make_transformer_table(data):
    rows = []
    transformer = data['graph_transformer']
    bc = data['bc_safe_wait']
    for topo in ['Abi', 'DialtelecomCz', 'GEA', 'Labyrinth_MEC_200', 'Waxman_MEC_150', 'Waxman_MEC_300']:
        trow = find_row(transformer, topo, 'graph_transformer_bc')
        brow = find_row(bc, topo, 'bc_safe_wait')
        if not any([trow, brow]):
            continue
        rows.append([
            topo,
            pct(to_float(trow or {}, 'success_rate_mean')),
            pct(to_float(brow or {}, 'success_rate_mean')),
            pct(to_float(trow or {}, 'action_overridden_ratio_mean')),
            pct(to_float(brow or {}, 'action_overridden_ratio_mean')),
        ])
    return markdown_table(
        ['Topology', 'Graph Transformer SR', 'BC Safe Wait SR', 'Transformer Override', 'BC Override'],
        rows,
    )


def make_pure_smoke_table(data):
    rows = []
    dataset = data['pure_no_fallback_smoke']
    for row in dataset:
        rows.append([
            row.get('topology', ''),
            row.get('method', ''),
            pct(to_float(row, 'success_rate_mean')),
            pct(to_float(row, 'action_overridden_ratio_mean')),
            row.get('fail_reasons', '{}'),
        ])
    return markdown_table(
        ['Topology', 'Method', 'SR', 'Override', 'Fail Reasons'],
        rows,
    )


def make_pure_formal_table(data):
    rows = []
    dataset = data['pure_no_fallback_abi'] + data['pure_no_fallback_gea_dial']
    methods = [
        'bc_safe_wait_pure',
        'graph_transformer_pure',
        'dagger8k_pure',
        'dagger30k_pure',
        'greedy_safe',
    ]
    for topo in ['Abi', 'GEA', 'DialtelecomCz']:
        for method in methods:
            row = find_row(dataset, topo, method)
            if row is None:
                continue
            rows.append([
                topo,
                method,
                pct(to_float(row, 'success_rate_mean')),
                pct(to_float(row, 'success_rate_ci95')),
                fixed(to_float(row, 'success_throughput_mean')),
                pct(to_float(row, 'action_overridden_ratio_mean')),
                row.get('fail_reasons', '{}'),
            ])
    return markdown_table(
        ['Topology', 'Method', 'SR', 'CI95', 'Success TP', 'Override', 'Fail Reasons'],
        rows,
    )


def make_long_dagger_table(data):
    rows = []
    dataset = data['dagger_30k_vs_90k_pure']
    for topo in ['Abi', 'GEA', 'DialtelecomCz']:
        for method in ['dagger30k_pure', 'dagger90k_dial_pure', 'greedy_safe']:
            row = find_row(dataset, topo, method)
            if row is None:
                continue
            rows.append([
                topo,
                method,
                pct(to_float(row, 'success_rate_mean')),
                pct(to_float(row, 'success_rate_ci95')),
                fixed(to_float(row, 'completion_time_mean')),
                row.get('fail_reasons', '{}'),
            ])
    return markdown_table(
        ['Topology', 'Method', 'SR', 'CI95', 'Completion', 'Fail Reasons'],
        rows,
    )


def make_long_dagger_system_table(data):
    rows = []
    for setting, dataset_name in [
        ('system_no_wait', 'dagger_30k_vs_90k_system_no_wait'),
        ('system_wait', 'dagger_30k_vs_90k_system_wait'),
    ]:
        dataset = data[dataset_name]
        for topo in ['Abi', 'GEA', 'DialtelecomCz']:
            for method in ['dagger30k_system', 'dagger90k_dial_system', 'dagger30k_wait', 'dagger90k_dial_wait', 'greedy_safe']:
                row = find_row(dataset, topo, method)
                if row is None:
                    continue
                rows.append([
                    setting,
                    topo,
                    method,
                    pct(to_float(row, 'success_rate_mean')),
                    fixed(to_float(row, 'success_throughput_mean')),
                    pct(to_float(row, 'admission_wait_time_fraction_mean')),
                    pct(to_float(row, 'action_overridden_ratio_mean')),
                    row.get('fail_reasons', '{}'),
                ])
    return markdown_table(
        ['Setting', 'Topology', 'Method', 'SR', 'Success TP', 'Wait Frac', 'Override', 'Fail Reasons'],
        rows,
    )


def make_balanced_continuation_table(data):
    rows = []
    for setting, dataset_name, methods in [
        (
            'pure_no_wait',
            'dagger_30k_90k_130k_pure',
            ['dagger30k_pure', 'dagger90k_dial_pure', 'dagger130k_balanced_pure', 'greedy_safe'],
        ),
        (
            'system_no_wait',
            'dagger_30k_90k_130k_system_no_wait',
            ['dagger30k_system', 'dagger90k_dial_system', 'dagger130k_balanced_system', 'greedy_safe'],
        ),
        (
            'system_wait',
            'dagger_30k_90k_130k_system_wait',
            ['dagger30k_wait', 'dagger90k_dial_wait', 'dagger130k_balanced_wait', 'greedy_safe'],
        ),
    ]:
        dataset = data[dataset_name]
        for topo in ['Abi', 'GEA', 'DialtelecomCz']:
            for method in methods:
                row = find_row(dataset, topo, method)
                if row is None:
                    continue
                rows.append([
                    setting,
                    topo,
                    method,
                    pct(to_float(row, 'success_rate_mean')),
                    fixed(to_float(row, 'success_throughput_mean')),
                    pct(to_float(row, 'admission_wait_time_fraction_mean')),
                    pct(to_float(row, 'action_overridden_ratio_mean')),
                ])
    return markdown_table(
        ['Setting', 'Topology', 'Method', 'SR', 'Success TP', 'Wait Frac', 'Override'],
        rows,
    )


def compute_recommendations(data):
    recommendations = []

    no_wait = data['dagger_8k_vs_30k_no_wait']
    wait_rows = data['dagger_8k_vs_30k_wait']
    for topo in ['Abi', 'DialtelecomCz', 'GEA']:
        d8_no = find_row(no_wait, topo, 'dagger_8k_system')
        d30_no = find_row(no_wait, topo, 'dagger_30k_system')
        d8_wait = find_row(wait_rows, topo, 'dagger_8k_wait')
        d30_wait = find_row(wait_rows, topo, 'dagger_30k_wait')
        if d8_no and d30_no:
            if to_float(d30_no, 'action_overridden_ratio_mean') < to_float(d8_no, 'action_overridden_ratio_mean'):
                recommendations.append(
                    f'- {topo}: in the legacy 8k/30k comparison, 30k DAgger had lower no_wait override '
                    f"({pct(to_float(d30_no, 'action_overridden_ratio_mean'))} override)."
                )
        if d8_wait and d30_wait:
            if to_float(d8_wait, 'success_throughput_mean') >= to_float(d30_wait, 'success_throughput_mean'):
                recommendations.append(
                    f'- {topo}: in the legacy 8k/30k comparison, 8k DAgger had higher admission-wait throughput '
                    f"({fixed(to_float(d8_wait, 'success_throughput_mean'))} success TP)."
                )
            else:
                recommendations.append(
                    f'- {topo}: in the legacy 8k/30k comparison, 30k DAgger had higher admission-wait throughput '
                    f"({fixed(to_float(d30_wait, 'success_throughput_mean'))} success TP)."
                )
    pure_rows = data['pure_no_fallback_abi'] + data['pure_no_fallback_gea_dial']
    for topo in ['Abi', 'DialtelecomCz', 'GEA']:
        learned = [
            row for row in pure_rows
            if row.get('topology') == topo and row.get('method') != 'greedy_safe'
        ]
        if not learned:
            continue
        best_learned = max(learned, key=lambda row: to_float(row, 'success_rate_mean'))
        recommendations.append(
            f"- {topo}: best pure learned policy is {best_learned.get('method')} "
            f"({pct(to_float(best_learned, 'success_rate_mean'))} SR, no fallback)."
        )
    long_rows = data['dagger_30k_vs_90k_pure']
    if long_rows:
        for topo in ['Abi', 'DialtelecomCz', 'GEA']:
            d30 = find_row(long_rows, topo, 'dagger30k_pure')
            d90 = find_row(long_rows, topo, 'dagger90k_dial_pure')
            if not d30 or not d90:
                continue
            delta = to_float(d90, 'success_rate_mean') - to_float(d30, 'success_rate_mean')
            direction = 'improves' if delta >= 0 else 'slightly reduces'
            recommendations.append(
                f"- {topo}: 90k Dial-weighted DAgger {direction} pure SR vs 30k by "
                f"{delta * 100.0:+.2f} pp; validate with system wait/fallback before replacing deployment model."
            )
    no_wait_rows = data['dagger_30k_vs_90k_system_no_wait']
    for topo in ['Abi', 'DialtelecomCz', 'GEA']:
        d30 = find_row(no_wait_rows, topo, 'dagger30k_system')
        d90 = find_row(no_wait_rows, topo, 'dagger90k_dial_system')
        if d30 and d90:
            delta_sr = to_float(d90, 'success_rate_mean') - to_float(d30, 'success_rate_mean')
            delta_override = to_float(d90, 'action_overridden_ratio_mean') - to_float(d30, 'action_overridden_ratio_mean')
            recommendations.append(
                f"- {topo}: in system/no_wait, 90k vs 30k changes SR by {delta_sr * 100.0:+.2f} pp "
                f"and override by {delta_override * 100.0:+.2f} pp."
            )
    wait_rows = data['dagger_30k_vs_90k_system_wait']
    for topo in ['Abi', 'DialtelecomCz', 'GEA']:
        d30 = find_row(wait_rows, topo, 'dagger30k_wait')
        d90 = find_row(wait_rows, topo, 'dagger90k_dial_wait')
        if d30 and d90:
            delta_tp = to_float(d90, 'success_throughput_mean') - to_float(d30, 'success_throughput_mean')
            recommendations.append(
                f"- {topo}: in system/wait, 90k vs 30k changes success throughput by {delta_tp:+.4f}; "
                "prefer the higher-throughput checkpoint for wait-enabled deployment."
            )
    balanced_wait_rows = data['dagger_30k_90k_130k_system_wait']
    if balanced_wait_rows:
        for topo in ['Abi', 'DialtelecomCz', 'GEA']:
            candidates = [
                row for row in balanced_wait_rows
                if row.get('topology') == topo and row.get('method') != 'greedy_safe'
            ]
            if candidates:
                best = max(candidates, key=lambda row: to_float(row, 'success_throughput_mean'))
                recommendations.append(
                    f"- {topo}: among 30k/90k/130k in latest system/wait check, "
                    f"{best.get('method')} has best learned-policy success throughput "
                    f"({fixed(to_float(best, 'success_throughput_mean'))})."
                )
    baseline_no_wait = data['baseline_key_no_wait']
    if baseline_no_wait:
        for topo in ['Abi', 'DialtelecomCz', 'GEA']:
            learned = best_row(
                baseline_no_wait,
                topo,
                ['dagger30k_pure', 'dagger90k_dial_pure', 'dagger130k_balanced_pure'],
                'success_rate_mean',
            )
            heuristic = best_row(
                baseline_no_wait,
                topo,
                ['greedy_sp', 'greedy_wp', 'greedy_safe'],
                'success_rate_mean',
            )
            if learned and heuristic:
                delta = to_float(learned, 'success_rate_mean') - to_float(heuristic, 'success_rate_mean')
                recommendations.append(
                    f"- {topo}: in the strong-baseline no_wait check, best learned policy is "
                    f"{learned.get('method')} ({pct(to_float(learned, 'success_rate_mean'))} SR) vs "
                    f"{heuristic.get('method')} ({pct(to_float(heuristic, 'success_rate_mean'))} SR), "
                    f"gap {delta * 100.0:+.2f} pp."
                )
    baseline_wait = data['baseline_key_wait']
    if baseline_wait:
        for topo in ['Abi', 'DialtelecomCz', 'GEA']:
            learned = best_row(
                baseline_wait,
                topo,
                ['dagger90k_dial_wait', 'dagger130k_balanced_wait'],
                'success_throughput_mean',
            )
            heuristic = best_row(
                baseline_wait,
                topo,
                ['greedy_sp', 'greedy_wp', 'greedy_safe'],
                'success_throughput_mean',
            )
            if learned and heuristic:
                delta = to_float(learned, 'success_throughput_mean') - to_float(heuristic, 'success_throughput_mean')
                recommendations.append(
                    f"- {topo}: in the strong-baseline wait check, best learned policy is "
                    f"{learned.get('method')} ({fixed(to_float(learned, 'success_throughput_mean'))} success TP) vs "
                    f"{heuristic.get('method')} ({fixed(to_float(heuristic, 'success_throughput_mean'))} success TP), "
                    f"gap {delta:+.4f}."
                )
    pressure_no_wait = data['pressure_abi_duration_no_wait']
    if pressure_no_wait:
        for level in sorted({to_float(row, 'pressure_level') for row in pressure_no_wait}):
            level_rows = [row for row in pressure_no_wait if abs(to_float(row, 'pressure_level') - level) < 1e-9]
            learned = best_row(
                level_rows,
                'Abi',
                ['dagger30k_pure', 'dagger90k_dial_pure', 'dagger130k_balanced_pure'],
                'success_rate_mean',
            )
            heuristic = best_row(level_rows, 'Abi', ['greedy_sp', 'greedy_wp', 'greedy_safe'], 'success_rate_mean')
            if learned and heuristic:
                delta = to_float(learned, 'success_rate_mean') - to_float(heuristic, 'success_rate_mean')
                recommendations.append(
                    f"- Abi duration x{level:.2f} no_wait: best learned {learned.get('method')} "
                    f"({pct(to_float(learned, 'success_rate_mean'))} SR) vs best heuristic "
                    f"{heuristic.get('method')} ({pct(to_float(heuristic, 'success_rate_mean'))} SR), "
                    f"gap {delta * 100.0:+.2f} pp."
                )
    pressure_wait = data['pressure_abi_duration_wait']
    if pressure_wait:
        for level in sorted({to_float(row, 'pressure_level') for row in pressure_wait}):
            level_rows = [row for row in pressure_wait if abs(to_float(row, 'pressure_level') - level) < 1e-9]
            learned = best_row(
                level_rows,
                'Abi',
                ['dagger90k_dial_wait', 'dagger130k_balanced_wait'],
                'success_throughput_mean',
            )
            heuristic = best_row(level_rows, 'Abi', ['greedy_sp', 'greedy_wp', 'greedy_safe'], 'success_throughput_mean')
            if learned and heuristic:
                delta = to_float(learned, 'success_throughput_mean') - to_float(heuristic, 'success_throughput_mean')
                recommendations.append(
                    f"- Abi duration x{level:.2f} wait: best learned {learned.get('method')} "
                    f"({fixed(to_float(learned, 'success_throughput_mean'))} success TP) vs best heuristic "
                    f"{heuristic.get('method')} ({fixed(to_float(heuristic, 'success_throughput_mean'))} success TP), "
                    f"gap {delta:+.4f}."
                )
    bandwidth_pressure = data['pressure_key_bandwidth_no_wait']
    if bandwidth_pressure:
        topo = 'Abi'
        for level in sorted({to_float(row, 'pressure_level') for row in bandwidth_pressure if row.get('topology') == topo}):
            level_rows = [
                row for row in bandwidth_pressure
                if row.get('topology') == topo and abs(to_float(row, 'pressure_level') - level) < 1e-9
            ]
            learned = best_row(
                level_rows,
                topo,
                ['dagger30k_pure', 'dagger90k_dial_pure', 'dagger130k_balanced_pure'],
                'success_rate_mean',
            )
            heuristic = best_row(level_rows, topo, ['greedy_sp', 'greedy_wp', 'greedy_safe'], 'success_rate_mean')
            if learned and heuristic:
                delta = to_float(learned, 'success_rate_mean') - to_float(heuristic, 'success_rate_mean')
                recommendations.append(
                    f"- Abi bandwidth x{level:.2f} no_wait: best learned {learned.get('method')} "
                    f"({pct(to_float(learned, 'success_rate_mean'))} SR) vs best heuristic "
                    f"{heuristic.get('method')} ({pct(to_float(heuristic, 'success_rate_mean'))} SR), "
                    f"gap {delta * 100.0:+.2f} pp."
                )
    formal_bandwidth = data['pressure_abi_bandwidth_no_wait_formal']
    if formal_bandwidth:
        topo = 'Abi'
        for level in sorted({to_float(row, 'pressure_level') for row in formal_bandwidth if row.get('topology') == topo}):
            level_rows = [
                row for row in formal_bandwidth
                if row.get('topology') == topo and abs(to_float(row, 'pressure_level') - level) < 1e-9
            ]
            learned = best_row(
                level_rows,
                topo,
                ['dagger30k_pure', 'dagger90k_dial_pure', 'dagger130k_balanced_pure'],
                'success_rate_mean',
            )
            heuristic = best_row(level_rows, topo, ['greedy_sp', 'greedy_wp', 'greedy_safe'], 'success_rate_mean')
            if learned and heuristic:
                delta = to_float(learned, 'success_rate_mean') - to_float(heuristic, 'success_rate_mean')
                recommendations.append(
                    f"- Formal Abi bandwidth x{level:.2f} no_wait (1000x3): best learned {learned.get('method')} "
                    f"({pct(to_float(learned, 'success_rate_mean'))} SR) vs best heuristic "
                    f"{heuristic.get('method')} ({pct(to_float(heuristic, 'success_rate_mean'))} SR), "
                    f"gap {delta * 100.0:+.2f} pp."
                )
    oracle_rows = data['oracle_abi_no_wait']
    if oracle_rows:
        best_oracle_pilot = best_row(
            oracle_rows,
            'Abi',
            ['dagger30k_pure', 'greedy_ksp', 'greedy_safe', 'milp_oracle'],
            'success_rate_mean',
        )
        if best_oracle_pilot:
            recommendations.append(
                f"- Abi oracle/KSP pilot: best small-sample method is {best_oracle_pilot.get('method')} "
                f"({pct(to_float(best_oracle_pilot, 'success_rate_mean'))} SR); treat this as a scaffold until "
                "larger seeds/tasks reduce confidence intervals."
            )
    risk_rows = data['risk_shield_abi_eval']
    risk_baseline = data['risk_shield_abi_baseline']
    if risk_rows and risk_baseline:
        shield = find_row(risk_rows, 'Abi', 'dagger30k_pure_risk_shield')
        base = find_row(risk_baseline, 'Abi', 'dagger30k_pure')
        if shield and base:
            delta = to_float(shield, 'success_rate_mean') - to_float(base, 'success_rate_mean')
            recommendations.append(
                f"- Abi learned risk shield no_wait: SR changes by {delta * 100.0:+.2f} pp vs dagger30k_pure "
                f"while shield override is {pct(to_float(shield, 'shield_override_ratio_mean'))}; current evidence is neutral."
            )
    cross_shield = data['risk_shield_cross_topo_eval']
    cross_baseline = data['risk_shield_cross_topo_baseline']
    if cross_shield and cross_baseline:
        for topo in ordered_topologies(cross_baseline + cross_shield):
            shield = find_row(cross_shield, topo, 'dagger30k_pure_risk_shield')
            base = find_row(cross_baseline, topo, 'dagger30k_pure')
            if shield and base:
                delta = to_float(shield, 'success_rate_mean') - to_float(base, 'success_rate_mean')
                recommendations.append(
                    f"- Cross-topology risk shield {topo}: shield changes SR by {delta * 100.0:+.2f} pp vs "
                    f"base dagger30k_pure and uses {pct(to_float(shield, 'shield_override_ratio_mean'))} shield override."
                )
    if data['risk_shield_audit_smoke']:
        for row in data['risk_shield_audit_smoke']:
            recommendations.append(
                f"- Risk shield audit {row.get('topology')}: selected-action risk recall is "
                f"{pct_or_dash(row, 'shield_selected_action_risk_recall_mean')}, FPR is "
                f"{pct_or_dash(row, 'shield_selected_action_risk_fpr_mean')}, and candidate ECE is "
                f"{fixed_or_dash(row, 'shield_candidate_risk_ece_mean', 4)}; use these as audit metrics, not final performance claims."
            )
    if data['risk_shield_threshold_audit_smoke']:
        recommended = [
            row for row in data['risk_shield_threshold_audit_smoke']
            if str(row.get('recommended', '')).lower() == 'true'
        ]
        for row in recommended:
            target_msg = 'meets target' if str(row.get('meets_targets', '')).lower() == 'true' else 'misses target'
            recommendations.append(
                f"- Risk shield threshold audit {row.get('topology')}: recommended threshold {row.get('threshold')} "
                f"{target_msg}, recall {pct(to_float(row, 'selected_recall'))}, "
                f"FPR {pct(to_float(row, 'selected_fpr'))}, predicted risk "
                f"{pct(to_float(row, 'selected_predicted_risk_rate'))}."
            )
    context_audits = (
        (data['risk_shield_multitopo_context_threshold_audit_key_formal']
         or data['risk_shield_multitopo_context_threshold_audit_key'])
        + (data['risk_shield_multitopo_context_threshold_audit_large_formal']
           or data['risk_shield_multitopo_context_threshold_audit_large'])
    )
    if context_audits:
        for row in [item for item in context_audits if str(item.get('recommended', '')).lower() == 'true']:
            recommendations.append(
                f"- Multi-topology context shield {row.get('topology')}: threshold {row.get('threshold')} "
                f"{'meets target' if str(row.get('meets_targets', '')).lower() == 'true' else 'misses target'}, "
                f"recall {pct(to_float(row, 'selected_recall'))}, FPR {pct(to_float(row, 'selected_fpr'))}, "
                f"predicted risk {pct(to_float(row, 'selected_predicted_risk_rate'))}."
            )
    context_online_specs = [
        ('key', data['risk_shield_multitopo_context_key_eval'], data['risk_shield_cross_topo_baseline']),
        (
            'large',
            data['risk_shield_multitopo_context_large_eval'],
            data['risk_shield_multitopo_context_large_baseline'],
        ),
    ]
    for setting, shield_rows, baseline_rows in context_online_specs:
        for topo in ordered_topologies(shield_rows + baseline_rows):
            shield = find_row(shield_rows, topo, 'dagger30k_pure_risk_shield')
            base = find_row(baseline_rows, topo, 'dagger30k_pure')
            if shield and base:
                delta = to_float(shield, 'success_rate_mean') - to_float(base, 'success_rate_mean')
                recommendations.append(
                    f"- Multi-topology context shield online {setting}/{topo}: SR changes by "
                    f"{delta * 100.0:+.2f} pp vs dagger30k_pure, shield override "
                    f"{pct(to_float(shield, 'shield_override_ratio_mean'))}, candidate ECE "
                    f"{fixed_or_dash(shield, 'shield_candidate_risk_ece_mean', 4)}."
                )
    tail_online_specs = [
        (
            'key',
            data['risk_shield_multitopo_context_tail_weighted_key_eval'],
            data['risk_shield_multitopo_context_key_eval'],
            data['risk_shield_cross_topo_baseline'],
        ),
        (
            'large',
            data['risk_shield_multitopo_context_tail_weighted_large_eval'],
            data['risk_shield_multitopo_context_large_eval'],
            data['risk_shield_multitopo_context_large_baseline'],
        ),
    ]
    for setting, tail_rows, context_rows, baseline_rows in tail_online_specs:
        for topo in ordered_topologies(tail_rows + baseline_rows):
            tail = find_row(tail_rows, topo, 'dagger30k_pure_risk_shield')
            context = find_row(context_rows, topo, 'dagger30k_pure_risk_shield')
            base = find_row(baseline_rows, topo, 'dagger30k_pure')
            if tail and base:
                delta_base = to_float(tail, 'success_rate_mean') - to_float(base, 'success_rate_mean')
                delta_context = to_float(tail, 'success_rate_mean') - to_float(context or {}, 'success_rate_mean')
                recommendations.append(
                    f"- Tail-weighted context shield online {setting}/{topo}: SR changes by "
                    f"{delta_base * 100.0:+.2f} pp vs base and {delta_context * 100.0:+.2f} pp vs "
                    f"context shield, override {pct(to_float(tail, 'shield_override_ratio_mean'))}, "
                    f"selected recall {pct_or_dash(tail, 'shield_selected_action_risk_recall_mean')}."
                )
    policy_tail_specs = [
        (
            'key',
            data['risk_shield_policy_context_tail_weighted_key_eval'],
            data['risk_shield_multitopo_context_tail_weighted_key_eval'],
        ),
        (
            'large',
            data['risk_shield_policy_context_tail_weighted_large_eval'],
            data['risk_shield_multitopo_context_tail_weighted_large_eval'],
        ),
    ]
    for setting, policy_rows, tail_rows in policy_tail_specs:
        for topo in ordered_topologies(policy_rows + tail_rows):
            policy = find_row(policy_rows, topo, 'dagger30k_pure_risk_shield')
            tail = find_row(tail_rows, topo, 'dagger30k_pure_risk_shield')
            if policy and tail:
                delta_sr = to_float(policy, 'success_rate_mean') - to_float(tail, 'success_rate_mean')
                delta_override = (
                    to_float(policy, 'shield_override_ratio_mean')
                    - to_float(tail, 'shield_override_ratio_mean')
                )
                recommendations.append(
                    f"- Policy-conditioned tail shield {setting}/{topo}: SR changes by "
                    f"{delta_sr * 100.0:+.2f} pp vs tail-weighted shield, override changes by "
                    f"{delta_override * 100.0:+.2f} pp."
                )
    active_tail_specs = [
        (
            'key',
            data['risk_shield_active_tail_policy_context_key_eval'],
            data['risk_shield_policy_context_tail_weighted_key_eval'],
        ),
        (
            'large',
            data['risk_shield_active_tail_policy_context_large_eval'],
            data['risk_shield_policy_context_tail_weighted_large_eval'],
        ),
    ]
    for setting, active_rows, policy_rows in active_tail_specs:
        for topo in ordered_topologies(active_rows + policy_rows):
            active = find_row(active_rows, topo, 'dagger30k_pure_risk_shield')
            policy = find_row(policy_rows, topo, 'dagger30k_pure_risk_shield')
            if active and policy:
                delta_sr = to_float(active, 'success_rate_mean') - to_float(policy, 'success_rate_mean')
                delta_override = (
                    to_float(active, 'shield_override_ratio_mean')
                    - to_float(policy, 'shield_override_ratio_mean')
                )
                recommendations.append(
                    f"- Active tail mining shield {setting}/{topo}: SR changes by "
                    f"{delta_sr * 100.0:+.2f} pp vs policy-conditioned tail shield, override changes by "
                    f"{delta_override * 100.0:+.2f} pp; treat as diagnostic unless it improves both."
                )
    stress_tail_specs = [
        (
            'key',
            data['risk_shield_stress_mixed_policy_context_key_eval'],
            data['risk_shield_policy_context_tail_weighted_key_eval'],
        ),
        (
            'large',
            data['risk_shield_stress_mixed_policy_context_large_eval'],
            data['risk_shield_policy_context_tail_weighted_large_eval'],
        ),
    ]
    for setting, stress_rows, policy_rows in stress_tail_specs:
        for topo in ordered_topologies(stress_rows + policy_rows):
            stress = find_row(stress_rows, topo, 'dagger30k_pure_risk_shield')
            policy = find_row(policy_rows, topo, 'dagger30k_pure_risk_shield')
            if stress and policy:
                delta_sr = to_float(stress, 'success_rate_mean') - to_float(policy, 'success_rate_mean')
                delta_override = (
                    to_float(stress, 'shield_override_ratio_mean')
                    - to_float(policy, 'shield_override_ratio_mean')
                )
                recommendations.append(
                    f"- Stress-mixed tail shield {setting}/{topo}: SR changes by "
                    f"{delta_sr * 100.0:+.2f} pp vs policy-conditioned tail shield, override changes by "
                    f"{delta_override * 100.0:+.2f} pp."
                )
    nearmiss_tail_specs = [
        (
            'key',
            data['risk_shield_policy_nearmiss_mixed_policy_context_key_eval'],
            data['risk_shield_policy_context_tail_weighted_key_eval'],
        ),
        (
            'large',
            data['risk_shield_policy_nearmiss_mixed_policy_context_large_eval'],
            data['risk_shield_policy_context_tail_weighted_large_eval'],
        ),
    ]
    for setting, nearmiss_rows, policy_rows in nearmiss_tail_specs:
        for topo in ordered_topologies(nearmiss_rows + policy_rows):
            nearmiss = find_row(nearmiss_rows, topo, 'dagger30k_pure_risk_shield')
            policy = find_row(policy_rows, topo, 'dagger30k_pure_risk_shield')
            if nearmiss and policy:
                delta_sr = to_float(nearmiss, 'success_rate_mean') - to_float(policy, 'success_rate_mean')
                delta_override = (
                    to_float(nearmiss, 'shield_override_ratio_mean')
                    - to_float(policy, 'shield_override_ratio_mean')
                )
                recommendations.append(
                    f"- Policy-near-miss tail shield {setting}/{topo}: SR changes by "
                    f"{delta_sr * 100.0:+.2f} pp vs policy-conditioned tail shield, override changes by "
                    f"{delta_override * 100.0:+.2f} pp."
                )
    hier_rows = data['hier_admission_risk_shield']
    hier_baseline = data['hier_admission_baseline_wait']
    if hier_rows and hier_baseline:
        hier = find_row(hier_rows, 'Abi', 'dagger30k_pure_hier_admit_risk_shield')
        base = find_row(hier_baseline, 'Abi', 'dagger30k_wait')
        if hier and base:
            delta_tp = to_float(hier, 'success_throughput_mean') - to_float(base, 'success_throughput_mean')
            recommendations.append(
                f"- Abi hierarchical admission + shield: success throughput changes by {delta_tp:+.4f} vs "
                "dagger30k_wait; mechanism is implemented but not yet a measured gain."
            )
    if data['advanced_sim_smoke']:
        recommendations.append(
            "- Advanced simulator: service-chain, multi-resource, and dynamic-perturbation smoke tests pass; "
            "next evidence should use formal multi-topology runs."
        )
    advanced_cross = data['advanced_sim_cross_topo']
    if advanced_cross:
        for topo in ordered_topologies(advanced_cross):
            candidates = [row for row in advanced_cross if row.get('topology') == topo]
            if candidates:
                best = max(candidates, key=lambda row: to_float(row, 'success_throughput_mean'))
                recommendations.append(
                    f"- Advanced simulator {topo}: best heuristic is {best.get('method')} "
                    f"({pct(to_float(best, 'success_rate_mean'))} SR, "
                    f"{fixed(to_float(best, 'success_throughput_mean'))} success TP, "
                    f"{pct(to_float(best, 'admission_wait_time_fraction_mean'))} wait fraction)."
                )
    queue_smoke = data['queue_aware_admission_smoke']
    if queue_smoke:
        for topo in ordered_topologies(queue_smoke):
            candidates = [row for row in queue_smoke if row.get('topology') == topo]
            if candidates:
                best = max(candidates, key=lambda row: to_float(row, 'success_throughput_mean'))
                recommendations.append(
                    f"- Queue-aware admission {topo}: {best.get('method')} smoke reaches "
                    f"{pct(to_float(best, 'success_rate_mean'))} SR with "
                    f"{pct(to_float(best, 'admission_wait_time_fraction_mean'))} wait fraction, "
                    f"avg queue length {fixed(to_float(best, 'admission_queue_avg_len_mean'), 2)}."
                )
    queue_variants = [
        ('queue_size32', data['queue_aware_admission_cross_topo']),
        ('queue_size8', data['queue_aware_admission_size8_cross_topo']),
    ]
    baseline = data['advanced_sim_cross_topo']
    for label, dataset in queue_variants:
        if not dataset or not baseline:
            continue
        for topo in ordered_topologies(dataset):
            topo_rows = [row for row in dataset if row.get('topology') == topo]
            if not topo_rows:
                continue
            best = max(topo_rows, key=lambda row: to_float(row, 'success_throughput_mean'))
            base = find_row(baseline, topo, best.get('method', ''))
            if base is None:
                continue
            recommendations.append(
                f"- Queue-aware admission {label} {topo}: best method {best.get('method')} changes success TP by "
                f"{to_float(best, 'success_throughput_mean') - to_float(base, 'success_throughput_mean'):+.4f} "
                f"and wait fraction by "
                f"{(to_float(best, 'admission_wait_time_fraction_mean') - to_float(base, 'admission_wait_time_fraction_mean')) * 100.0:+.2f} pp "
                f"vs original admission_wait."
            )
    for label, dataset in [
        ('learned_admission_ksp', data['learned_admission_ksp']),
        ('learned_admission_safe', data['learned_admission_safe']),
    ]:
        if not dataset or not baseline:
            continue
        for row in dataset:
            method = row.get('method', '').replace('_learned_admission', '')
            base = find_row(baseline, row.get('topology', ''), method)
            if base is None:
                continue
            recommendations.append(
                f"- {label} {row.get('topology')}: success TP changes by "
                f"{to_float(row, 'success_throughput_mean') - to_float(base, 'success_throughput_mean'):+.4f}; "
                f"drop prediction ratio is {pct(to_float(row, 'learned_admission_drop_pred_ratio_mean'))}."
            )
    high_drop_two_stage = False
    for label, dataset in [
        ('two_stage_admission_gate0.50_wait0.45', data['two_stage_admission_ksp_default']),
        ('two_stage_admission_gate0.80_wait0.90', data['two_stage_admission_ksp_high_threshold']),
        ('two_stage_admission_gate0.65_wait0.95', data['two_stage_admission_ksp_gate065']),
    ]:
        if not dataset or not baseline:
            continue
        for row in dataset:
            method = row.get('method', '').replace('_two_stage_admission', '')
            base = find_row(baseline, row.get('topology', ''), method)
            if base is None:
                continue
            recommendations.append(
                f"- {label} {row.get('topology')}: success TP changes by "
                f"{to_float(row, 'success_throughput_mean') - to_float(base, 'success_throughput_mean'):+.4f}, "
                f"wait fraction by "
                f"{(to_float(row, 'admission_wait_time_fraction_mean') - to_float(base, 'admission_wait_time_fraction_mean')) * 100.0:+.2f} pp, "
                f"queue drops are {fixed(to_float(row, 'admission_queue_drops_per_task_mean'), 2)} per admitted task, "
                f"and offered-load SR is {pct(to_float(row, 'learned_admission_offered_success_rate_mean'))}."
            )
            if to_float(row, 'admission_queue_drops_per_task_mean') > 0.1:
                high_drop_two_stage = True
    if high_drop_two_stage:
        recommendations.append(
            "- Two-stage admission: high queue drops mean positive throughput deltas should be interpreted as "
            "admission screening/load shaping, not as pure routing-policy gains, because rejected generated candidates "
            "are not counted as successful arrivals."
        )
    cf_arrival = data['counterfactual_admission_arrival_smoke_v1'] + data['counterfactual_admission_arrival_smoke_v2']
    if cf_arrival:
        for setting, dataset in [
            ('counterfactual arrival accept-heavy', data['counterfactual_admission_arrival_smoke_v1']),
            ('counterfactual arrival drop-heavy', data['counterfactual_admission_arrival_smoke_v2']),
            ('counterfactual arrival balanced', data['counterfactual_admission_arrival_balanced_smoke']),
            ('counterfactual arrival balanced drop50', data['counterfactual_admission_arrival_balanced_drop50']),
            ('counterfactual arrival balanced drop20', data['counterfactual_admission_arrival_balanced_drop20']),
            ('counterfactual arrival balanced drop50 wait-0.5', data['counterfactual_admission_arrival_balanced_drop50_waitm05']),
            ('counterfactual arrival pressure', data['counterfactual_admission_arrival_pressure_smoke']),
            ('counterfactual arrival pressure drop50', data['counterfactual_admission_arrival_pressure_drop50']),
            ('counterfactual arrival pressure SLA wait20', data['counterfactual_admission_arrival_pressure_sla_wait20']),
            ('counterfactual arrival pressure SLA wait35', data['counterfactual_admission_arrival_pressure_sla_wait35']),
        ]:
            for row in dataset:
                recommendations.append(
                    f"- {setting} {row.get('topology')}: arrival-accounted SR is "
                    f"{pct(to_float(row, 'success_rate_mean'))}, drop fraction is "
                    f"{pct(to_float(row, 'learned_admission_drop_fraction_mean'))}, SLA score is "
                    f"{fixed(learned_admission_sla_score(row), 4)}; current counterfactual admission "
                    "is diagnostic only and needs balanced counterfactual data before deployment claims."
                )
    if data['counterfactual_admission_pressure_sla_sweep_smoke']:
        best = max(
            data['counterfactual_admission_pressure_sla_sweep_smoke'],
            key=learned_admission_sla_score,
        )
        recommendations.append(
            f"- Counterfactual SLA sweep smoke: best current calibration row is {best.get('topology')} "
            f"{best.get('method')} with SLA score "
            f"{fixed(learned_admission_sla_score(best), 4)} and offered SR "
            f"{pct(to_float(best, 'learned_admission_offered_success_rate_mean'))}."
        )
    return '\n'.join(recommendations)


def write_report(input_dir, output):
    data, missing = load_existing(input_dir)
    sections = [
        '# Paper-Ready Result Tables',
        '',
        'This file is generated from canonical CSV summaries in `shieldroute/analysis/effect_validation`.',
        'It separates pure policy evidence (`no_wait`) from system admission-control evidence (`wait`).',
        '',
        '## Focused Mechanism Scope',
        '',
        'After the current optimization round, the study scope is narrowed to mechanisms with clear algorithmic or evaluation value.',
        '',
        make_mechanism_scope_table(),
        '',
        '## Deep Research Line 1: Feasibility-Conditioned Representation',
        '',
        'These rows make the FCGP contribution auditable by mapping each candidate-level feasibility signal to its target failure mode and implementation source.',
        '',
        make_deep_feature_inventory_table(data),
        '',
        '## Deep Research Line 1: FCGP/DAgger Evidence',
        '',
        'This table separates the representation/training signal from the shield: it compares the best learned no-wait policy with strong heuristics and summarizes BC-to-DAgger and 8k-to-30k movement.',
        '',
        make_deep_fcgp_evidence_table(data),
        '',
        '## Deep Research Line 2: Failure-Mode-Aware Analysis',
        '',
        'The main shield result is decomposed by terminal failure type, turning aggregate success-rate deltas into mechanism-level evidence.',
        '',
        make_deep_failure_topology_table(data),
        '',
        '## Deep Research Line 3: Topology Morphology Generalization',
        '',
        'Topology descriptors are merged with paired failure deltas to expose which morphology families trigger hop-budget, deadline, or no-legal-action tails. The descriptor correlations are exploratory only because the current table has six topology families.',
        '',
        make_deep_morphology_table(data),
        '',
        make_deep_descriptor_correlation_table(data),
        '',
        '## Real Trace-Driven Workload Validation',
        '',
        'This table composes real GEANT/Abilene SNDlib traffic demand traces with real Alibaba batch workload traces. Each run replays a seed-dependent trace window to avoid reporting duplicated deterministic prefixes.',
        '',
        make_trace_driven_real_table(data),
        '',
        '## Large-Topology Trace Expansion',
        '',
        'This table expands the real GEANT/Abilene OD distributions onto larger synthetic MEC topologies through anchor-cluster endpoint mapping. The 300-node pressure rows use compressed arrivals and capacity scaling to avoid a saturated 100% baseline; the 1000-node rows are currently scalability smoke checks.',
        '',
        make_trace_expanded_large_table(data),
        '',
        '## Trace-Driven Workload Smoke',
        '',
        'This remains a small code-path smoke test for the bundled synthetic fixture; use the real trace-driven table above for external-validity claims.',
        '',
        make_trace_driven_smoke_table(data),
        '',
    ]
    if missing:
        sections.extend([
            '## Missing Inputs',
            '',
            '\n'.join(f'- {name}' for name in missing),
            '',
        ])

    sections.extend([
        '## Main No-Wait Policy Result',
        '',
        make_no_wait_table(data),
        '',
        '## Admission-Wait System Result',
        '',
        make_wait_table(data),
        '',
        '## Strong Baseline Comparison',
        '',
        'Random, shortest-path, widest-path, and safe-greedy baselines are evaluated on the same key topology suite.',
        '',
        make_baseline_summary_table(data),
        '',
        'Full baseline rows:',
        '',
        make_baseline_comparison_table(data),
        '',
        '## Key-Topology Duration-Pressure Curve Pilot',
        '',
        'Task duration scale is swept to expose resource-occupancy pressure. This separates easy saturated points from the critical-load region.',
        '',
        make_pressure_curve_table(data),
        '',
        '## Key-Topology Bandwidth-Pressure Pilot',
        '',
        'Bandwidth demand is swept in no_wait mode to stress link feasibility directly.',
        '',
        make_bandwidth_pressure_table(data),
        '',
        '## Formal Abi Bandwidth-Pressure Check',
        '',
        'This larger 1000x3 check supersedes the small bandwidth pilot for Abi and is the safer source for claims about learned-vs-heuristic gaps.',
        '',
        make_formal_bandwidth_pressure_table(data),
        '',
        '## KSP And MILP-Oracle Pilot',
        '',
        'K-shortest-path and MILP-oracle baselines provide stronger non-learned references. The current row count is a small pilot and should be treated as an oracle-gap scaffold rather than a final statistical claim.',
        '',
        make_oracle_baseline_table(data),
        '',
        '## Learned Risk Shield And Hierarchical Admission Pilot',
        '',
        'The learned shield predicts candidate-level risk and can be used either as a no_wait fallback filter or as a hierarchical admission gate before routing.',
        '',
        make_risk_shield_table(data),
        '',
        '## Cross-Topology Risk Shield Check',
        '',
        'The Abi-trained risk shield is evaluated without retraining on Abi, GEA, and DialtelecomCz to test whether learned safety transfers across topology families.',
        '',
        make_cross_topology_risk_shield_table(data),
        '',
        '## Risk Shield Audit Smoke',
        '',
        'This small audit run reports whether the shield is catching risky selected actions or misclassifying safe ones. It is diagnostic only; formal claims should use larger seeds.',
        '',
        make_risk_shield_audit_table(data),
        '',
        '## Risk Shield Threshold Audit',
        '',
        'The same policy rollout is scored offline across thresholds, so recall/FPR trade-offs are compared without changing visited states.',
        '',
        make_risk_shield_threshold_audit_table(data),
        '',
        '## Multi-Topology Context Risk Shield Audit',
        '',
        'A context-aware shield is trained on Abi, GEA, DialtelecomCz, and Labyrinth_MEC_200. Context features include topology scale, local degree, compute density, bandwidth mix, and remaining hop budget.',
        '',
        make_risk_shield_context_threshold_table(data),
        '',
        '## Multi-Topology Context Risk Shield Online Check',
        '',
        'The same context shield is then deployed online with topology-specific audited thresholds. Key topologies compare against both the base policy and the earlier single-topology shield; large topologies compare against a same-seed no-shield baseline when available. Recall is only meaningful when selected-risk samples are present.',
        '',
        make_risk_shield_context_online_table(data),
        '',
        '## Tail-Weighted Context Risk Shield Check',
        '',
        'The tail-weighted variant uses the same context features but upweights policy-selected risky samples during risk-model training. This targets rare selected-action failures without changing the base routing policy.',
        '',
        make_tail_weighted_context_audit_table(data),
        '',
        make_tail_weighted_context_online_table(data),
        '',
        '## Policy-Conditioned Tail Shield Diagnostic',
        '',
        'This variant appends a one-bit policy-selected indicator to the risk features. It tests whether selected-action distribution shift, rather than candidate risk alone, explains the remaining tail failures.',
        '',
        make_policy_context_tail_table(data),
        '',
        '## Active Tail Mining Diagnostic',
        '',
        'The active variant injects counterfactual selected-risk samples from legal risky alternatives. The first version is diagnostic: it helps identify where naive oversampling becomes over-conservative.',
        '',
        make_active_tail_mining_table(data),
        '',
        '## Stress-Mixed Tail Mining Diagnostic',
        '',
        'The stress-mixed variant merges standard tail-weighted data with lower-weight stress-task large-topology data. It tests whether pressure perturbation gives cleaner tail coverage than direct counterfactual oversampling.',
        '',
        make_stress_mixed_tail_table(data),
        '',
        '## Policy-Near-Miss Tail Mining Check',
        '',
        'The near-miss variant mixes low-weight stochastic-policy rollouts with the standard policy-conditioned tail data. It targets actions near the deterministic policy boundary, where BA_MEC_300 selected-risk cases were otherwise too rare.',
        '',
        make_policy_nearmiss_tail_table(data),
        '',
        '## Risk-Shield Ablation Decision Table',
        '',
        'This compact table summarizes the shield variants as a decision trail. Diagnostic rows use the smaller 500x2 protocol, while calibrated/conformal rows use the formal 1000x5 held-out protocol.',
        '',
        make_risk_shield_ablation_decision_table(data),
        '',
        '## Policy-Near-Miss Generalization Boundary',
        '',
        'This check separates the stronger BA_MEC_300 evidence from a first unseen-size BA_MEC_1000 smoke test. It is intended to catch over-transfer of the low BA threshold.',
        '',
        make_policy_nearmiss_generalization_table(data),
        '',
        '## Unseen-Size Conformal Fallback Check',
        '',
        'BA_MEC_1000 tests whether a low BA_MEC_300 threshold over-transfers to a larger unseen size. The conformal weak-evidence fallback keeps the threshold conservative when no selected-risk evidence is available for the target topology.',
        '',
        make_unseen_topology_conformal_table(data),
        '',
        '## Topology-Conditioned Threshold Head Check',
        '',
        'This support-aware threshold head builds a topology prior from strong-evidence calibrated topologies. In the safe configuration reported here, deployment still uses exact calibrated rows when available and falls back to the conservative threshold without exact target evidence; prior-only deployment is an explicit opt-in diagnostic.',
        '',
        make_topology_conditioned_threshold_table(data),
        '',
        '## Topology-Conditioned Unseen-Scale Check',
        '',
        'This table evaluates the safe topology-conditioned threshold JSON on unseen or weak-evidence scale variants. The goal is not to force improvement, but to verify that the support gate avoids harmful low-threshold transfer.',
        '',
        make_topology_conditioned_unseen_scale_table(data),
        '',
        '## Topology-Conditioned Leave-One-Out Diagnostic',
        '',
        'This diagnostic hides each calibrated topology in turn and lets the topology prior choose the threshold. It shows that the prior is useful as a support signal, but it is not yet a replacement for exact calibration: BA becomes too conservative, while Dial can become too aggressive.',
        '',
        make_topology_conditioned_loo_table(data),
        '',
        '## Policy-Near-Miss Formal Held-Out Comparison',
        '',
        'The calibrated topology-specific thresholds are frozen and evaluated on a larger 1000-task x 5-seed split against the same base routing policy. This table is the main policy-near-miss shield comparison because it isolates the safety layer from admission waiting.',
        '',
        make_policy_nearmiss_formal_comparison_table(data),
        '',
        '## Policy-Near-Miss Paired Significance Check',
        '',
        'This check uses matched topology/seed pairs from the formal 1000-task x 5-seed split. The bootstrap confidence interval is computed over paired seed-level success-rate deltas, so it tests whether the shield improves a topology consistently across seeds rather than only improving the pooled mean.',
        '',
        make_policy_nearmiss_formal_paired_stats_table(data),
        '',
        '## Policy-Near-Miss Conformal Formal Comparison',
        '',
        'The conformal variant uses raw selected-action calibration scores and weak-evidence fallback thresholds. It is intentionally more conservative than the point-threshold calibrated v3 variant.',
        '',
        make_policy_nearmiss_conformal_comparison_table(data),
        '',
        '## Targeted Conformal Extended Held-Out Check',
        '',
        'This is an additional held-out split on seeds 50-54. It tests whether targeted conformal v3 remains stable beyond the original formal 1000x5 result.',
        '',
        make_targeted_conformal_extra_check_table(data),
        '',
        '## Evidence-Triggered Calibration Plan',
        '',
        'This table converts rare-risk evidence into a calibration budget. Topologies with insufficient positive evidence trigger targeted stochastic calibration or conservative probing instead of manual threshold tuning.',
        '',
        make_evidence_triggered_plan_table(data),
        '',
        '## Evidence-Triggered BA Calibration Validation',
        '',
        'After the evidence-triggered planner requested more BA positives, an extra targeted stochastic calibration pass increases BA_MEC_300 calibration positives and slightly raises the deployment threshold. This table evaluates the updated BA threshold on 10 held-out seeds.',
        '',
        make_evidence_triggered_ba_validation_table(data),
        '',
        '## Final Default Evidence-Triggered Main Result',
        '',
        'This is the current main no-wait result table: targeted conformal thresholds are used on all calibrated topologies, the evidence-triggered BA threshold is used for BA_MEC_300, and all rows are evaluated on the same 1000-task x 10-seed held-out protocol with paired bootstrap confidence intervals.',
        '',
        make_evidence_triggered_default_main_table(data),
        '',
        '## Final Default Failure-Mode Reduction',
        '',
        'This table explains the main-result deltas by comparing failure reasons on the same paired 1000-task x 10-seed protocol. Negative failure deltas are improvements; positive deltas expose where the shield changes policy behavior in a costly way.',
        '',
        make_evidence_triggered_failure_mode_table(data),
        '',
        '## Confidence-Aware Threshold Trade-Off',
        '',
        'This stricter variant chooses thresholds with Wilson confidence bounds on recall and FPR. It is useful as a safety-mode ablation: Dial/Labyrinth keep strong gains under the bound, while BA/GEA expose the cost of asking for statistical confidence from rare selected-risk evidence.',
        '',
        make_confidence_threshold_tradeoff_table(data),
        '',
        '## Cost-Gated Deployment Check',
        '',
        'This optional deployment gate is learned from the first held-out split: disable the shield for a topology only when the validation delta is negative and no_legal_action failures increase. It is then evaluated on the independent seeds 50-54 split.',
        '',
        make_cost_gated_default_table(data),
        '',
        '## Policy-Near-Miss Threshold Trade-Off',
        '',
        'This table is generated from calibration audit data only. It reports how recall/FPR constraints translate into predicted online override pressure, which is the key deployment cost of a learned risk shield.',
        '',
        make_policy_nearmiss_threshold_tradeoff_table(data),
        '',
        '## Policy-Near-Miss Evidence-Aware Calibration Check',
        '',
        'This check applies Wilson confidence bounds to the selected-action risk counts behind each recommended threshold. It separates strong calibration evidence from point-estimate thresholds that are useful operationally but statistically weak because selected-risk events are rare.',
        '',
        make_policy_nearmiss_evidence_threshold_table(data),
        '',
        '## Policy-Near-Miss Calibrated Test Split',
        '',
        'Thresholds are selected from calibration audit CSVs and frozen before this held-out seed split. This exposes both stable SR and residual rare-risk recall variance.',
        '',
        make_policy_nearmiss_calibrated_test_table(data),
        '',
        '## Advanced Simulation Smoke Check',
        '',
        'Service-chain, multi-resource, and dynamic-perturbation support is smoke-tested and then checked on multiple topologies before larger learned-policy runs.',
        '',
        make_advanced_sim_table(data),
        '',
        '## SFC Chain-Length Metric Check',
        '',
        'The simplified service-chain pressure model now reports chain-length observability, so SFC experiments can separate routing success from chain-pressure coverage.',
        '',
        make_sfc_chain_metrics_table(data),
        '',
        '## Queue-Aware Admission Smoke Check',
        '',
        'Lightweight admission queueing adds deadline aging, queue state features, and queue pressure metrics without changing the default no_queue behavior.',
        '',
        make_queue_aware_admission_table(data),
        '',
        '## Queue-Aware Admission Cross-Topology Comparison',
        '',
        'Original admission_wait is compared against queue-aware admission with two queue sizes on the same advanced simulator seeds. Current queue-aware variants expose queue pressure but are not yet throughput-positive.',
        '',
        make_queue_aware_admission_comparison_table(data),
        '',
        'Queue-aware deltas versus original admission_wait:',
        '',
        make_queue_aware_delta_table(data),
        '',
        '## Learned Admission Head Pilot',
        '',
        'A lightweight admission head is trained to predict accept/wait/drop. The current pilot is a diagnostic negative result: it keeps success high through safe fallback, but over-predicts drop and loses throughput.',
        '',
        make_learned_admission_table(data),
        '',
        'Learned admission deltas versus original admission_wait:',
        '',
        make_learned_admission_delta_table(data),
        '',
        '## Two-Stage Learned Admission Pilot',
        '',
        'The admission head is split into a feasibility gate and a wait-value head. The gate0.65/wait0.95 variant improves admitted-task throughput, but offered-load success exposes that this is learned admission screening rather than deployable routing improvement.',
        '',
        make_two_stage_admission_table(data),
        '',
        'Two-stage admission deltas versus original admission_wait:',
        '',
        make_two_stage_admission_delta_table(data),
        '',
        '## Counterfactual Admission Smoke Check',
        '',
        'Counterfactual admission trains a value head for accept/wait/drop and adds arrival-accounted evaluation. Current smoke results are negative: accept-heavy data under-screens infeasible arrivals, while drop-heavy data over-screens and collapses arrival-level success.',
        '',
        make_counterfactual_admission_table(data),
        '',
        '## Counterfactual Admission SLA Calibration Sweep',
        '',
        'SLA score ranks calibration points by offered success while penalizing dropped arrivals, admission wait, deadline-expired drops, and unsafe accepts. This turns the admission controller from a manually inspected pilot into a constrained policy-selection problem.',
        '',
        make_counterfactual_sla_sweep_table(data),
        '',
        '## Cross-Topology Standard Result',
        '',
        make_cross_topology_table(data),
        '',
        '## Large-Topology Stress Result',
        '',
        make_stress_table(data),
        '',
        '## Graph Transformer Pilot',
        '',
        make_transformer_table(data),
        '',
        '## Pure No-Fallback Formal Check',
        '',
        make_pure_formal_table(data),
        '',
        '## Long DAgger Continuation Check',
        '',
        make_long_dagger_table(data),
        '',
        '## Long DAgger System Check',
        '',
        make_long_dagger_system_table(data),
        '',
        '## Balanced Continuation Check',
        '',
        make_balanced_continuation_table(data),
        '',
        '## Pure No-Fallback Smoke Check',
        '',
        make_pure_smoke_table(data),
        '',
        '## PPO Fine-Tuning Negative Result',
        '',
        make_ppo_table(data),
        '',
        '## Deployment Recommendations',
        '',
        compute_recommendations(data),
        '',
        '## Interpretation Guardrails',
        '',
        '- Treat no_wait results as routing-policy evidence.',
        '- Treat wait results as system admission-control evidence.',
        '- Always report override ratio when fallback is enabled.',
        '- Use success_throughput, not only success_rate, when admission wait is enabled.',
        '- Pressure curves are stronger evidence than one fixed-load point; report learned-vs-heuristic gaps by load level.',
        '- Current PPO and Graph Transformer pilots are negative or neutral evidence under this workload.',
        '',
    ])

    ensure_parent(output)
    with open(output, 'w') as f:
        f.write('\n'.join(sections))
    return output


def main():
    parser = argparse.ArgumentParser(description='Generate paper-ready tables from existing CPN evaluations.')
    parser.add_argument('--input-dir', default=DEFAULT_INPUT_DIR)
    parser.add_argument('--output', default=DEFAULT_OUTPUT)
    parser.add_argument('--json-summary', default=None)
    args = parser.parse_args()

    output = write_report(args.input_dir, args.output)
    print(f'Saved paper tables to {output}')

    if args.json_summary:
        data, missing = load_existing(args.input_dir)
        summary = {
            'input_dir': args.input_dir,
            'missing': missing,
            'available': {name: len(rows) for name, rows in data.items()},
        }
        ensure_parent(args.json_summary)
        with open(args.json_summary, 'w') as f:
            json.dump(summary, f, indent=2)
        print(f'Saved JSON summary to {args.json_summary}')


if __name__ == '__main__':
    main()
