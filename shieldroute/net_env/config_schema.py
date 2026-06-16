"""Configuration schema validation for CPN training and task configs.

Validates YAML config keys against known schemas to catch typos that would
silently fall through to default values.
"""
from typing import Any, Dict, List, Set


# ---- Known keys for train config ----
KNOWN_TRAIN_KEYS: Set[str] = {
    'lr', 'gamma', 'gae_lambda', 'clip_param', 'ppo_epoch',
    'num_mini_batch', 'value_loss_coef', 'entropy_coef',
    'max_grad_norm', 'buffer_size', 'update_after_n_tasks',
    'ppo_max_graph_nodes_per_minibatch',
    'max_hops', 'use_gat', 'gat_layers', 'candidate_feature_mode',
    'local_observation_radius',
    'teacher_loss_mask_mode',
    'link_delay_scale', 'bandwidth_delay_scale', 'computation_delay_scale',
    'link_capacity_scale', 'compute_capacity_scale',
    'task_duration_scale', 'use_gae', 'task_feature_use_core',
    'task_feature_use_visited_mask', 'task_feature_use_queue_state',
    'num_env_steps', 'ckpt_steps',
    'save_ckpt_subdirs', 'use_linear_lr_decay', 'min_lr_ratio',
    'entropy_coef_final', 'entropy_anneal_steps', 'reward_clip',
    'reward_mode', 'reward_local_weight', 'reward_global_weight',
    'reward_log_interval',
    # Terminal shaping
    'terminal_success_bonus', 'terminal_failure_base',
    'terminal_deadline_penalty_weight', 'terminal_hop_penalty_weight',
    'terminal_failure_penalty_default',
    'terminal_failure_penalty_no_legal_action',
    'terminal_failure_penalty_deadline_violation',
    'terminal_failure_penalty_max_hops_exceeded',
    'terminal_failure_penalty_reserve_failed',
    'terminal_failure_penalty_illegal_action',
    'terminal_failure_penalty_illegal_self',
    'terminal_completion_ratio_weight', 'terminal_mlu_penalty_weight',
    'terminal_admission_wait_penalty_weight', 'terminal_admission_wait_penalty_cap',
    'terminal_type_scale_cit', 'terminal_type_scale_cmt', 'terminal_type_scale_ht',
    # Local reward shaping
    'local_step_penalty', 'local_progress_weight',
    'local_compute_headroom_weight',
    'enable_task_weighted_local_reward', 'enable_local_progress_reward',
    'enable_local_compute_headroom_reward',
    'enable_cmt_soft_preference', 'cmt_soft_pref_weight',
    'cmt_soft_pref_deadline_ratio_threshold', 'cmt_soft_pref_hop_margin',
    'tx_reward_weight', 'comp_reward_weight',
    # Resilience controls
    'enable_emergency_neighbor_offload', 'enable_maxhop_local_rescue',
    'enable_maxhop_neighbor_rescue', 'enable_mask_prev_fallback',
    'enable_mask_best_effort', 'enable_policy_risk_fallback',
    'enable_policy_deadline_budget', 'deadline_budget_margin',
    'risk_fallback_hop_margin', 'enable_train_risk_mask',
    'train_risk_hop_margin', 'train_deadline_margin',
    'policy_risk_fallback_start_prob', 'policy_risk_fallback_final_prob',
    'policy_risk_fallback_anneal_steps',
    'enable_bandwidth_aware_routing', 'enable_visited_aware_routing',
    'enable_adaptive_compute_allocation',
    'adaptive_compute_deadline_margin', 'adaptive_compute_max_factor',
    'enable_admission_control', 'enable_policy_actionable_admission',
    'admission_max_retries', 'enable_admission_wait',
    'admission_wait_max_cycles',
    'enable_queue_aware_admission', 'enable_queue_deadline_aging',
    'queue_admission_max_size', 'queue_deadline_drop_ratio',
    'queue_admission_policy',
    'ksp_num_paths', 'ksp_candidate_target_limit',
    'milp_oracle_max_nodes', 'milp_oracle_time_limit',
    'enable_service_chain', 'enable_multi_resource',
    'memory_per_compute', 'gpu_per_compute', 'cloud_gpu_factor', 'edge_gpu_factor',
    'enable_dynamic_perturbations', 'dynamic_link_failure_prob', 'dynamic_node_failure_prob',
    'enable_dynamic_max_hops', 'enable_throat_protection',
    'throat_reserve_ratio', 'throat_degree_threshold',
    'local_throat_penalty_weight',
    # Early stopping
    'early_stop_enable', 'early_stop_min_steps',
    'early_stop_patience', 'early_stop_min_delta',
    # Teacher regularization
    'teacher_regularization_mode', 'teacher_loss_coef',
    # Transformer
    'use_transformer', 'transformer_layers', 'transformer_heads',
    'transformer_ff_dim', 'transformer_dropout', 'transformer_max_nodes',
    'transformer_use_distance_bias', 'transformer_distance_bias_weight',
    'transformer_attn_radius',
    # Benchmark
    'benchmark_mode',
}

# ---- Known keys for task type config ----
KNOWN_TASK_TYPE_KEYS: Set[str] = {
    'prob', 'localreward_weights', 'reward_weights',
    'globalreward_weights', 'delay_weights',
    'compute_workload', 'data_size', 'bandwidth_demand',
    'deadline', 'min_compute',
    'memory_demand', 'gpu_demand',
    'service_chain_length', 'chain_compute_multiplier', 'chain_data_multiplier',
    'success_deadline_ratio_threshold', 'success_deadline_ratio_penalty',
    'tx_deadline_ratio_threshold', 'tx_deadline_ratio_penalty',
    'delay_scales',
}


def validate_train_config(cfg: Dict[str, Any], strict: bool = False) -> List[str]:
    """Validate training config keys. Returns list of warning messages."""
    warnings = []
    for key in cfg:
        if key not in KNOWN_TRAIN_KEYS:
            msg = f"[config_warning] Unknown train config key: '{key}' -- possible typo?"
            warnings.append(msg)
    if strict and warnings:
        raise ValueError('\n'.join(warnings))
    return warnings


def validate_task_config(cfg: Dict[str, Any], strict: bool = False) -> List[str]:
    """Validate task config keys. Returns list of warning messages."""
    warnings = []
    task_types = cfg.get('task_types', {})
    for task_type, type_cfg in task_types.items():
        if not isinstance(type_cfg, dict):
            continue
        for key in type_cfg:
            if key not in KNOWN_TASK_TYPE_KEYS:
                msg = f"[config_warning] Unknown task config key '{key}' in type '{task_type}' -- possible typo?"
                warnings.append(msg)
    if strict and warnings:
        raise ValueError('\n'.join(warnings))
    return warnings
