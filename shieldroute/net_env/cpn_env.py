import csv
import heapq
import os
import random
import time
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

# Re-export types for backward compatibility: `from net_env.cpn_env import CPNTask`
from .cpn_types import (
    ROLE_TO_ONEHOT,
    TOPO_ALIASES,
    CPNTask,
    ReservationRecord,
    AdmissionQueueEntry,
    normalize_benchmark_mode as _normalize_benchmark_mode,
)
from .cpn_baselines import CPNBaselinesMixin
from .cpn_features import CPNFeaturesMixin
from .cpn_resources import CPNResourcesMixin
from .cpn_rewards import CPNRewardsMixin


class CPNEnv(CPNResourcesMixin, CPNFeaturesMixin, CPNRewardsMixin, CPNBaselinesMixin):
    @staticmethod
    def normalize_benchmark_mode(mode: str):
        return _normalize_benchmark_mode(mode)

    def __init__(self, args, task_cfg: Dict, train_cfg: Dict, compute_cfg: Optional[str] = None):
        self.args = args
        self.task_cfg = task_cfg
        self.train_cfg = train_cfg
        self.compute_cfg = compute_cfg
        self.task_rng = random.Random(args.task_seed)
        bench_seed = args.benchmark_seed if getattr(args, 'benchmark_seed', None) is not None else (args.task_seed + 1000003)
        self.policy_rng = random.Random(bench_seed)
        raw_benchmark_mode = getattr(args, 'benchmark_mode', train_cfg.get('benchmark_mode', 'none'))
        self.benchmark_mode = self.normalize_benchmark_mode(raw_benchmark_mode)
        self.raw_benchmark_mode = raw_benchmark_mode

        arg_use_gat = getattr(args, 'use_gat', None)
        env_no_gat = os.environ.get('ABLATION_NO_GAT')
        if arg_use_gat is not None:
            self.use_gat = bool(arg_use_gat)
            self.architecture_source = getattr(args, 'architecture_source', 'args')
        elif 'use_gat' in train_cfg:
            self.use_gat = bool(train_cfg['use_gat'])
            self.architecture_source = 'train_config'
        elif env_no_gat is not None:
            self.use_gat = env_no_gat.strip().lower() not in ('1', 'true', 'yes', 'on')
            self.architecture_source = 'env_ABLATION_NO_GAT'
        else:
            self.use_gat = True
            self.architecture_source = 'default'

        arg_gat_layers = getattr(args, 'gat_layers', None)
        env_gat_layers = os.environ.get('ABLATION_GAT_LAYERS')
        if arg_gat_layers is not None:
            self.gat_layers = int(arg_gat_layers)
            self.gat_layers_source = getattr(args, 'gat_layers_source', 'args')
        elif 'gat_layers' in train_cfg:
            self.gat_layers = int(train_cfg['gat_layers'])
            self.gat_layers_source = 'train_config'
        elif env_gat_layers is not None:
            self.gat_layers = int(env_gat_layers)
            self.gat_layers_source = 'env_ABLATION_GAT_LAYERS'
        else:
            self.gat_layers = 2
            self.gat_layers_source = 'default'
        self.candidate_feature_mode = str(train_cfg.get('candidate_feature_mode', 'basic')).lower()
        if self.candidate_feature_mode not in ('basic', 'extended'):
            raise ValueError(f'Unsupported candidate_feature_mode: {self.candidate_feature_mode}')
        self.candidate_edge_feat_dim = 3 if self.candidate_feature_mode == 'basic' else 9
        self.local_observation_radius = int(train_cfg.get('local_observation_radius', 0))
        self.teacher_loss_mask_mode = str(train_cfg.get('teacher_loss_mask_mode', 'all')).lower()
        if self.teacher_loss_mask_mode not in ('all', 'legal'):
            raise ValueError(f'Unsupported teacher_loss_mask_mode: {self.teacher_loss_mask_mode}')
        self.use_transformer = bool(train_cfg.get('use_transformer', False))
        self.transformer_layers = int(train_cfg.get('transformer_layers', 1))
        self.transformer_heads = int(train_cfg.get('transformer_heads', 4))
        self.transformer_ff_dim = int(train_cfg.get('transformer_ff_dim', 256))
        self.transformer_dropout = float(train_cfg.get('transformer_dropout', 0.0))
        self.transformer_max_nodes = int(train_cfg.get('transformer_max_nodes', 512))
        self.transformer_use_distance_bias = bool(train_cfg.get('transformer_use_distance_bias', False))
        self.transformer_distance_bias_weight = float(train_cfg.get('transformer_distance_bias_weight', 1.0))
        self.transformer_attn_radius = int(train_cfg.get('transformer_attn_radius', 0))

        self.link_delay_scale = float(train_cfg.get('link_delay_scale', 0.1))
        self.bandwidth_delay_scale = float(train_cfg.get('bandwidth_delay_scale', 1.0))
        self.computation_delay_scale = float(train_cfg.get('computation_delay_scale', 1.0))
        self.task_duration_scale = float(train_cfg.get('task_duration_scale', 1.0))  # multiplier for task completion time
        self.task_feature_use_core = bool(train_cfg.get('task_feature_use_core', True))
        self.task_feature_use_visited_mask = bool(train_cfg.get('task_feature_use_visited_mask', False))
        self.task_feature_use_queue_state = bool(train_cfg.get('task_feature_use_queue_state', False))

        # Rescue / fallback mechanisms
        self.enable_emergency_neighbor_offload = bool(train_cfg.get('enable_emergency_neighbor_offload', True))
        self.enable_maxhop_local_rescue = bool(train_cfg.get('enable_maxhop_local_rescue', True))
        self.enable_maxhop_neighbor_rescue = bool(train_cfg.get('enable_maxhop_neighbor_rescue', True))
        self.enable_mask_prev_fallback = bool(train_cfg.get('enable_mask_prev_fallback', False))
        self.enable_mask_best_effort = bool(train_cfg.get('enable_mask_best_effort', True))
        self.enable_policy_risk_fallback = bool(train_cfg.get('enable_policy_risk_fallback', True))
        self.policy_risk_fallback_start_prob = float(train_cfg.get('policy_risk_fallback_start_prob', 1.0))
        self.policy_risk_fallback_final_prob = float(train_cfg.get('policy_risk_fallback_final_prob', self.policy_risk_fallback_start_prob))
        self.policy_risk_fallback_anneal_steps = int(train_cfg.get('policy_risk_fallback_anneal_steps', 0))
        self.current_policy_risk_fallback_prob = self.policy_risk_fallback_start_prob
        self.enable_policy_deadline_budget = bool(train_cfg.get('enable_policy_deadline_budget', True))
        self.deadline_budget_margin = float(train_cfg.get('deadline_budget_margin', 0.0))
        self.risk_fallback_hop_margin = int(train_cfg.get('risk_fallback_hop_margin', 1))
        self.enable_train_risk_mask = bool(train_cfg.get('enable_train_risk_mask', True))
        self.train_risk_hop_margin = int(train_cfg.get('train_risk_hop_margin', 0))
        self.train_deadline_margin = float(train_cfg.get('train_deadline_margin', 0.0))
        self.enable_bandwidth_aware_routing = bool(train_cfg.get('enable_bandwidth_aware_routing', True))
        self.enable_visited_aware_routing = bool(train_cfg.get('enable_visited_aware_routing', True))
        self.ksp_candidate_target_limit = int(train_cfg.get('ksp_candidate_target_limit', 32))
        self.enable_adaptive_compute_allocation = bool(train_cfg.get('enable_adaptive_compute_allocation', False))
        self.adaptive_compute_deadline_margin = float(train_cfg.get('adaptive_compute_deadline_margin', 0.03))
        self.adaptive_compute_max_factor = float(train_cfg.get('adaptive_compute_max_factor', 4.0))
        self.enable_admission_control = bool(train_cfg.get('enable_admission_control', False))
        self.enable_policy_actionable_admission = bool(train_cfg.get('enable_policy_actionable_admission', False))
        self.admission_max_retries = int(train_cfg.get('admission_max_retries', 20))
        self.enable_admission_wait = bool(train_cfg.get('enable_admission_wait', False))
        self.admission_wait_max_cycles = int(train_cfg.get('admission_wait_max_cycles', 3))
        self.enable_queue_aware_admission = bool(train_cfg.get('enable_queue_aware_admission', False))
        self.enable_queue_deadline_aging = bool(train_cfg.get('enable_queue_deadline_aging', False))
        self.queue_admission_max_size = int(train_cfg.get('queue_admission_max_size', self.admission_max_retries))
        self.queue_deadline_drop_ratio = float(train_cfg.get('queue_deadline_drop_ratio', 1.0))
        self.queue_admission_policy = str(train_cfg.get('queue_admission_policy', 'fifo')).lower()
        if self.queue_admission_policy not in ('fifo', 'edf', 'slack'):
            raise ValueError(f'Unsupported queue_admission_policy: {self.queue_admission_policy}')
        self.ksp_num_paths = int(train_cfg.get('ksp_num_paths', 5))
        self.balanced_path_deadline_weight = float(train_cfg.get('balanced_path_deadline_weight', 1.5))
        self.balanced_path_node_util_weight = float(train_cfg.get('balanced_path_node_util_weight', 1.0))
        self.balanced_path_max_link_util_weight = float(train_cfg.get('balanced_path_max_link_util_weight', 0.8))
        self.balanced_path_avg_link_util_weight = float(train_cfg.get('balanced_path_avg_link_util_weight', 0.3))
        self.balanced_path_hop_weight = float(train_cfg.get('balanced_path_hop_weight', 0.2))
        self.horizon_path_deadline_weight = float(train_cfg.get('horizon_path_deadline_weight', 1.2))
        self.horizon_path_node_util_weight = float(train_cfg.get('horizon_path_node_util_weight', 0.8))
        self.horizon_path_max_link_util_weight = float(train_cfg.get('horizon_path_max_link_util_weight', 0.5))
        self.horizon_path_hop_weight = float(train_cfg.get('horizon_path_hop_weight', 0.15))
        self.horizon_path_footprint_weight = float(train_cfg.get('horizon_path_footprint_weight', 1.0))
        self.horizon_path_backlog_weight = float(train_cfg.get('horizon_path_backlog_weight', 0.8))
        self.milp_oracle_max_nodes = int(train_cfg.get('milp_oracle_max_nodes', 80))
        self.milp_oracle_time_limit = float(train_cfg.get('milp_oracle_time_limit', 0.2))
        self.enable_service_chain = bool(train_cfg.get('enable_service_chain', False))
        self.enable_multi_resource = bool(train_cfg.get('enable_multi_resource', False))
        self.memory_per_compute = float(train_cfg.get('memory_per_compute', 4.0))
        self.gpu_per_compute = float(train_cfg.get('gpu_per_compute', 0.05))
        self.cloud_gpu_factor = float(train_cfg.get('cloud_gpu_factor', 4.0))
        self.edge_gpu_factor = float(train_cfg.get('edge_gpu_factor', 1.0))
        self.link_capacity_scale = float(train_cfg.get(
            'link_capacity_scale',
            os.environ.get('STRESS_TEST_CAPACITY_MUL', 1.0),
        ))
        self.compute_capacity_scale = float(train_cfg.get('compute_capacity_scale', 1.0))
        self.enable_dynamic_perturbations = bool(train_cfg.get('enable_dynamic_perturbations', False))
        self.dynamic_link_failure_prob = float(train_cfg.get('dynamic_link_failure_prob', 0.0))
        self.dynamic_node_failure_prob = float(train_cfg.get('dynamic_node_failure_prob', 0.0))
        self.topo_name = None
        self.node_num = 0
        self.edge_num = 0
        self.max_hops = int(getattr(args, 'max_hops', train_cfg.get('max_hops', 16)))

        # v11.0 Topological Resilience
        self.enable_dynamic_max_hops = bool(train_cfg.get('enable_dynamic_max_hops', True))
        self.enable_throat_protection = bool(train_cfg.get('enable_throat_protection', True))
        self.throat_reserve_ratio = float(train_cfg.get('throat_reserve_ratio', 0.3))
        self.throat_degree_threshold = int(train_cfg.get('throat_degree_threshold', 2))
        self.local_throat_penalty_weight = float(train_cfg.get('local_throat_penalty_weight', 1.2))

        self.node_degrees = None
        self.is_throat_link = None
        self.shortest_hop_dist = None
        self.shortest_hop_dist_tensor = None
        self.current_max_hops_per_task = self.max_hops

        self.adj_list: List[List[int]] = []
        self.edge_index = None

        self.link_capacity = None
        self.link_used_bw = None
        self.link_avail_bw = None
        self.link_delay = None
        self.link_disabled = None

        self.tx_reward_weight = float(train_cfg.get('tx_reward_weight', 0.5))
        self.comp_reward_weight = float(train_cfg.get('comp_reward_weight', 0.5))

        # Reward shaping
        self.local_step_penalty = float(train_cfg.get('local_step_penalty', 0.05))
        self.local_progress_weight = float(train_cfg.get('local_progress_weight', 0.15))
        self.local_compute_headroom_weight = float(train_cfg.get('local_compute_headroom_weight', 0.15))
        self.enable_cmt_soft_preference = bool(train_cfg.get('enable_cmt_soft_preference', True))
        self.cmt_soft_pref_weight = float(train_cfg.get('cmt_soft_pref_weight', 0.2))
        self.cmt_soft_pref_deadline_ratio_threshold = float(
            train_cfg.get('cmt_soft_pref_deadline_ratio_threshold', 0.92)
        )
        self.cmt_soft_pref_hop_margin = int(train_cfg.get('cmt_soft_pref_hop_margin', 1))
        self.terminal_success_bonus = float(train_cfg.get('terminal_success_bonus', 1.0))
        self.terminal_failure_base = float(train_cfg.get('terminal_failure_base', 2.0))
        self.terminal_deadline_penalty_weight = float(train_cfg.get('terminal_deadline_penalty_weight', 1.0))
        self.terminal_hop_penalty_weight = float(train_cfg.get('terminal_hop_penalty_weight', 0.5))
        self.terminal_failure_penalty_default = float(train_cfg.get('terminal_failure_penalty_default', 10.0))
        self.terminal_failure_penalties = {
            'no_legal_action': float(train_cfg.get('terminal_failure_penalty_no_legal_action', self.terminal_failure_penalty_default)),
            'deadline_violation': float(train_cfg.get('terminal_failure_penalty_deadline_violation', self.terminal_failure_penalty_default)),
            'max_hops_exceeded': float(train_cfg.get('terminal_failure_penalty_max_hops_exceeded', self.terminal_failure_penalty_default)),
            'reserve_failed': float(train_cfg.get('terminal_failure_penalty_reserve_failed', self.terminal_failure_penalty_default)),
            'illegal_action': float(train_cfg.get('terminal_failure_penalty_illegal_action', self.terminal_failure_penalty_default)),
            'illegal_self': float(train_cfg.get('terminal_failure_penalty_illegal_self', self.terminal_failure_penalty_default)),
        }
        self.terminal_completion_ratio_weight = float(train_cfg.get('terminal_completion_ratio_weight', 0.0))
        self.terminal_mlu_penalty_weight = float(train_cfg.get('terminal_mlu_penalty_weight', 0.0))
        self.terminal_admission_wait_penalty_weight = float(train_cfg.get('terminal_admission_wait_penalty_weight', 0.0))
        self.terminal_admission_wait_penalty_cap = float(train_cfg.get('terminal_admission_wait_penalty_cap', 0.0))
        self.enable_task_weighted_local_reward = bool(train_cfg.get('enable_task_weighted_local_reward', False))
        self.enable_local_progress_reward = bool(train_cfg.get('enable_local_progress_reward', False))
        self.enable_local_compute_headroom_reward = bool(train_cfg.get('enable_local_compute_headroom_reward', False))
        self.terminal_type_scale = {
            'CIT': float(train_cfg.get('terminal_type_scale_cit', 1.0)),
            'CMT': float(train_cfg.get('terminal_type_scale_cmt', 1.15)),
            'HT': float(train_cfg.get('terminal_type_scale_ht', 1.0)),
        }

        self.node_role: List[str] = []
        self.is_compute_node = None
        self.node_total_compute = None
        self.node_used_compute = None
        self.node_pending_compute = None
        self.node_avail_compute = None
        self.node_total_memory = None
        self.node_used_memory = None
        self.node_pending_memory = None
        self.node_avail_memory = None
        self.node_total_gpu = None
        self.node_used_gpu = None
        self.node_pending_gpu = None
        self.node_avail_gpu = None
        self.node_disabled = None
        self.node_utilization = None

        self.current_time = 0.0
        self.task_counter = 0
        self.current_task: Optional[CPNTask] = None
        self.current_node: Optional[int] = None
        self.active_task_heap: List[ReservationRecord] = []
        self.trace_workload_cfg = self.task_cfg.get('trace_workload', {})
        self.enable_trace_workload = bool(self.trace_workload_cfg.get('enabled', False))
        self.trace_workload_path = str(self.trace_workload_cfg.get('path', ''))
        self.trace_workload_repeat = bool(self.trace_workload_cfg.get('repeat', True))
        self.trace_workload_use_arrival_time = bool(self.trace_workload_cfg.get('use_arrival_time', True))
        self.trace_workload_start_offset_by_seed = bool(self.trace_workload_cfg.get('start_offset_by_seed', False))
        self.trace_workload_time_scale = float(self.trace_workload_cfg.get('time_scale', 1.0))
        self.trace_workload_field_scales = {
            str(key): float(value)
            for key, value in self.trace_workload_cfg.get('field_scales', {}).items()
        }
        self.trace_workload_field_offsets = {
            str(key): float(value)
            for key, value in self.trace_workload_cfg.get('field_offsets', {}).items()
        }
        self.trace_workload_rows: List[Dict] = []
        self.trace_workload_index = 0
        self.trace_workload_start_offset = 0

        self.metrics = {
            'num_tasks': 0,
            'num_success': 0,
            'num_action_overridden': 0,
            'fail_reasons': {},
            'sum_tx_delay': 0.0,
            'sum_comp_delay': 0.0,
            'sum_completion_time': 0.0,
            'sum_service_chain_length': 0.0,
            'sum_success_service_chain_length': 0.0,
            'by_service_chain_length': {},
            'load_imbalance': 0.0,
            'by_type': {
                'CMT': {
                    'count': 0,
                    'success': 0,
                    'action_overridden': 0,
                    'sum_tx_delay': 0.0,
                    'sum_compute_delay': 0.0,
                    'sum_completion_time': 0.0,
                },
                'CIT': {
                    'count': 0,
                    'success': 0,
                    'action_overridden': 0,
                    'sum_tx_delay': 0.0,
                    'sum_compute_delay': 0.0,
                    'sum_completion_time': 0.0,
                },
                'HT': {
                    'count': 0,
                    'success': 0,
                    'action_overridden': 0,
                    'sum_tx_delay': 0.0,
                    'sum_compute_delay': 0.0,
                    'sum_completion_time': 0.0,
                },
            },
        }
        self.current_task_overridden = False
        self._reset_runtime_profile()

    def set_training_step(self, step: int):
        if self.policy_risk_fallback_anneal_steps <= 0:
            self.current_policy_risk_fallback_prob = self.policy_risk_fallback_start_prob
            return
        progress = min(1.0, max(0.0, float(step) / float(self.policy_risk_fallback_anneal_steps)))
        self.current_policy_risk_fallback_prob = (
            self.policy_risk_fallback_start_prob
            + (self.policy_risk_fallback_final_prob - self.policy_risk_fallback_start_prob) * progress
        )

    def _reset_runtime_profile(self):
        self.runtime_profile = {
            'bfs_cache_hits': 0,
            'bfs_cache_misses': 0,
            'bfs_compute_time': 0.0,
            'node_feature_time': 0.0,
            'edge_feature_time': 0.0,
            'candidate_feature_time': 0.0,
            'completion_estimate_time': 0.0,
            'completion_estimate_calls': 0,
            'build_obs_time': 0.0,
            'build_obs_calls': 0,
            'admission_rejects': 0,
            'admission_waits': 0,
            'admission_wait_time': 0.0,
            'admission_queue_enqueued': 0,
            'admission_queue_accepted': 0,
            'admission_queue_forced': 0,
            'admission_queue_dropped': 0,
            'admission_queue_timeouts': 0,
            'admission_queue_retry_accepts': 0,
            'admission_queue_observations': 0,
            'admission_queue_len_sum': 0.0,
            'admission_queue_max_len': 0,
            'admission_queue_wait_time': 0.0,
            'dynamic_link_failures': 0,
            'dynamic_node_failures': 0,
        }

    def _refresh_dynamic_perturbations(self):
        if self.link_disabled is None:
            self.link_disabled = np.zeros((self.node_num, self.node_num), dtype=bool)
        if self.node_disabled is None:
            self.node_disabled = np.zeros(self.node_num, dtype=bool)
        self.link_disabled[:, :] = False
        self.node_disabled[:] = False
        if not self.enable_dynamic_perturbations:
            return

        link_failures = 0
        node_failures = 0
        for u in range(self.node_num):
            for v in self.adj_list[u]:
                if u < v and self.policy_rng.random() < self.dynamic_link_failure_prob:
                    self.link_disabled[u, v] = True
                    self.link_disabled[v, u] = True
                    link_failures += 1

        for node in range(self.node_num):
            if self.is_compute_node[node] <= 0:
                continue
            if self.policy_rng.random() < self.dynamic_node_failure_prob:
                self.node_disabled[node] = True
                node_failures += 1

        self.runtime_profile['dynamic_link_failures'] += link_failures
        self.runtime_profile['dynamic_node_failures'] += node_failures
        if link_failures or node_failures:
            self._invalidate_bfs_cache()

    def _resolve_config_path(self, path: str):
        if not path:
            return path
        if os.path.isabs(path):
            return path
        candidates = [
            os.path.abspath(path),
            os.path.abspath(os.path.join(os.path.dirname(__file__), '..', path)),
            os.path.abspath(os.path.join(os.path.dirname(__file__), '../..', path)),
        ]
        for candidate in candidates:
            if os.path.exists(candidate):
                return candidate
        return os.path.abspath(path)

    def _load_trace_workload(self):
        self.trace_workload_rows = []
        self.trace_workload_index = 0
        self.trace_workload_start_offset = 0
        if not self.enable_trace_workload:
            return

        path = self._resolve_config_path(self.trace_workload_path)
        if not path or not os.path.exists(path):
            raise FileNotFoundError(f'Trace workload CSV not found: {path}')

        with open(path, newline='') as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise ValueError(f'Trace workload CSV is empty: {path}')

        self.trace_workload_path = path
        self.trace_workload_rows = rows
        if self.trace_workload_start_offset_by_seed:
            seed = int(getattr(self.args, 'task_seed', 0))
            self.trace_workload_start_offset = ((seed * 9973) + 17) % len(rows)

    def _reset_trace_workload_cursor(self):
        if not self.enable_trace_workload or not self.trace_workload_rows:
            return
        self.trace_workload_index = int(self.trace_workload_start_offset) % len(self.trace_workload_rows)
    def _get_type_delay_scales(self, task_type: str):
        task_cfg = self.task_cfg.get('task_types', {}).get(task_type, {})
        scales = task_cfg.get('delay_scales', {})
        tx_scale = float(scales.get('tx', 1.0))
        comp_scale = float(scales.get('compute', 1.0))
        return tx_scale, comp_scale

    def _get_type_delay_weights(self, task_type: str):
        task_cfg = self.task_cfg.get('task_types', {}).get(task_type, {})
        weights = task_cfg.get('globalreward_weights', task_cfg.get('delay_weights', {}))
        if isinstance(weights, (list, tuple)) and len(weights) >= 2:
            tx_weight = float(weights[0])
            comp_weight = float(weights[1])
        else:
            tx_weight = float(weights.get('tx', self.tx_reward_weight))
            comp_weight = float(weights.get('compute', self.comp_reward_weight))
        return tx_weight, comp_weight

    def _get_type_success_penalty_cfg(self, task_type: str):
        task_cfg = self.task_cfg.get('task_types', {}).get(task_type, {})
        return {
            'deadline_ratio_threshold': task_cfg.get('success_deadline_ratio_threshold', None),
            'deadline_ratio_penalty': float(task_cfg.get('success_deadline_ratio_penalty', 0.0)),
            'tx_ratio_threshold': task_cfg.get('tx_deadline_ratio_threshold', None),
            'tx_ratio_penalty': float(task_cfg.get('tx_deadline_ratio_penalty', 0.0)),
        }

    def seed(self, seed: int):
        self.task_rng.seed(seed)
        self.policy_rng.seed(seed + 1000003)

    def setup(self, topo_name: str):
        canonical = TOPO_ALIASES.get(topo_name, topo_name)
        if not os.path.isdir(os.path.join(self._topology_dir(), canonical)):
            raise ValueError(f'Unsupported cpn topology: {topo_name}')
        self.topo_name = canonical

        self._load_topology(canonical)
        self._load_compute_nodes()
        self._load_trace_workload()
        self._precompute_task_feature_ranges()
        self.reset()
        return self.get_env_meta()

    def get_env_meta(self):
        task_feat_dim = 7
        if self.task_feature_use_queue_state:
            task_feat_dim += 6
        if self.task_feature_use_visited_mask:
            task_feat_dim += self.node_num
        return {
            'node_num': self.node_num,
            'edge_num': self.edge_num,
            'node_feat_dim': 6,
            'edge_feat_dim': 2,
            'candidate_edge_feat_dim': self.candidate_edge_feat_dim,
            'candidate_feature_mode': self.candidate_feature_mode,
            'teacher_loss_mask_mode': self.teacher_loss_mask_mode,
            'task_feat_dim': task_feat_dim,
            'task_types': ['CMT', 'CIT', 'HT'],
            'max_hops': self.max_hops,
            'benchmark_mode': self.benchmark_mode,
            'raw_benchmark_mode': self.raw_benchmark_mode,
            'use_gat': self.use_gat,
            'gat_layers': self.gat_layers,
            'architecture_source': self.architecture_source,
            'gat_layers_source': self.gat_layers_source,
            'use_transformer': self.use_transformer,
            'transformer_layers': self.transformer_layers,
            'transformer_heads': self.transformer_heads,
            'transformer_ff_dim': self.transformer_ff_dim,
            'transformer_dropout': self.transformer_dropout,
            'transformer_max_nodes': self.transformer_max_nodes,
            'transformer_use_distance_bias': self.transformer_use_distance_bias,
            'transformer_distance_bias_weight': self.transformer_distance_bias_weight,
            'transformer_attn_radius': self.transformer_attn_radius,
            'trace_workload_enabled': self.enable_trace_workload,
            'trace_workload_rows': len(self.trace_workload_rows),
        }

    def reset(self):
        self.current_time = 0.0
        self.task_counter = 0
        self.current_task = None
        self.current_node = None
        self.active_task_heap = []

        self.link_used_bw = np.zeros((self.node_num, self.node_num), dtype=np.float32)
        self.link_avail_bw = np.copy(self.link_capacity)
        self.link_disabled = np.zeros((self.node_num, self.node_num), dtype=bool)

        self.node_used_compute = np.zeros(self.node_num, dtype=np.float32)
        self.node_pending_compute = np.zeros(self.node_num, dtype=np.float32)
        self.node_avail_compute = np.copy(self.node_total_compute)
        self.node_used_memory = np.zeros(self.node_num, dtype=np.float32)
        self.node_pending_memory = np.zeros(self.node_num, dtype=np.float32)
        self.node_avail_memory = np.copy(self.node_total_memory)
        self.node_used_gpu = np.zeros(self.node_num, dtype=np.float32)
        self.node_pending_gpu = np.zeros(self.node_num, dtype=np.float32)
        self.node_avail_gpu = np.copy(self.node_total_gpu)
        self.node_disabled = np.zeros(self.node_num, dtype=bool)
        self.node_utilization = np.zeros(self.node_num, dtype=np.float32)

        # Invalidate per-step BFS cache
        self._step_bfs_cache_key = None
        self._step_bfs_dist_cache = None
        self._step_bfs_path_cache = None

        # Invalidate feature caches
        self._cached_static_node_feats = None
        self._cached_static_edge_feats = None
        self._cached_edge_u = None
        self._cached_edge_v = None
        self._cached_max_compute = None
        self._cached_max_cap = None
        self._cached_max_delay = None
        self._reset_trace_workload_cursor()

        self.metrics['num_tasks'] = 0
        self.metrics['num_success'] = 0
        self.metrics['num_action_overridden'] = 0
        self.metrics['fail_reasons'] = {}
        self.metrics['sum_tx_delay'] = 0.0
        self.metrics['sum_comp_delay'] = 0.0
        self.metrics['sum_completion_time'] = 0.0
        self.metrics['sum_service_chain_length'] = 0.0
        self.metrics['sum_success_service_chain_length'] = 0.0
        self.metrics['by_service_chain_length'] = {}
        self.metrics['load_imbalance'] = 0.0
        for key in ['CMT', 'CIT', 'HT']:
            self.metrics['by_type'][key]['count'] = 0
            self.metrics['by_type'][key]['success'] = 0
            self.metrics['by_type'][key]['action_overridden'] = 0
            self.metrics['by_type'][key]['sum_tx_delay'] = 0.0
            self.metrics['by_type'][key]['sum_compute_delay'] = 0.0
            self.metrics['by_type'][key]['sum_completion_time'] = 0.0
        self._reset_runtime_profile()

    def _precompute_shortest_hop_distances(self):
        unreachable = float(self.node_num + self.max_hops + 1)
        dist = np.full((self.node_num, self.node_num), unreachable, dtype=np.float32)
        for src in range(self.node_num):
            dist[src, src] = 0.0
            queue = deque([src])
            while queue:
                node = queue.popleft()
                next_dist = dist[src, node] + 1.0
                for nb in self.adj_list[node]:
                    if next_dist < dist[src, nb]:
                        dist[src, nb] = next_dist
                        queue.append(nb)
        self.shortest_hop_dist = dist
        self.shortest_hop_dist_tensor = torch.tensor(dist, dtype=torch.float32)
    def reset_task(self):
        self._release_finished_tasks(self.current_time)
        self._refresh_dynamic_perturbations()
        self._invalidate_bfs_cache()  # resources may have changed after release
        self.current_task_overridden = False

        if self.enable_queue_aware_admission:
            return self._reset_task_queue_aware()

        # Admission Control Loop: Resample until a feasible task is found
        max_retries = max(1, int(self.admission_max_retries))
        task = None
        wait_cycles = 0
        task_wait_time = 0.0
        while task is None:
            for _ in range(max_retries):
                candidate = self._generate_task()
                if not self.enable_admission_control:
                    task = candidate
                    break
                if not self._check_task_feasibility(candidate):
                    self.runtime_profile['admission_rejects'] += 1
                    continue

                self._initialize_task_state(candidate)
                if self.enable_policy_actionable_admission and not self._check_task_actionable(candidate):
                    self.runtime_profile['admission_rejects'] += 1
                    continue
                task = candidate
                break

            if task is not None:
                break
            if (
                not self.enable_admission_control
                or not self.enable_admission_wait
                or wait_cycles >= self.admission_wait_max_cycles
                or not self.active_task_heap
            ):
                break

            next_release_time = max(float(self.current_time), float(self.active_task_heap[0].finish_time))
            if next_release_time <= self.current_time:
                next_release_time = self.current_time + 1e-6
            wait_delta = next_release_time - self.current_time
            self.runtime_profile['admission_waits'] += 1
            self.runtime_profile['admission_wait_time'] += wait_delta
            task_wait_time += wait_delta
            self.current_time = next_release_time
            self._release_finished_tasks(self.current_time)
            self._invalidate_bfs_cache()
            wait_cycles += 1

        if task is None:
            task = self._generate_task()
        task.admission_wait_time = float(task_wait_time)
        task.admission_wait_cycles = int(wait_cycles)
        self._initialize_task_state(task)

        obs = self._build_obs(self.current_task, self.current_node)
        return obs

    def _record_admission_queue_len(self, queue_len: int):
        self.runtime_profile['admission_queue_observations'] += 1
        self.runtime_profile['admission_queue_len_sum'] += float(queue_len)
        self.runtime_profile['admission_queue_max_len'] = max(
            int(self.runtime_profile.get('admission_queue_max_len', 0)),
            int(queue_len),
        )

    def _order_admission_queue(self, queue: List[AdmissionQueueEntry]):
        if self.queue_admission_policy == 'edf':
            return sorted(range(len(queue)), key=lambda idx: queue[idx].task.deadline)
        if self.queue_admission_policy == 'slack':
            return sorted(range(len(queue)), key=lambda idx: queue[idx].task.deadline - queue[idx].waited_time)
        return list(range(len(queue)))

    def _task_is_admissible_now(self, task: CPNTask):
        if not self.enable_admission_control:
            return True
        if not self._check_task_feasibility(task):
            return False
        self._initialize_task_state(task)
        if self.enable_policy_actionable_admission and not self._check_task_actionable(task):
            return False
        return True

    def _enqueue_admission_candidate(self, queue: List[AdmissionQueueEntry], task: CPNTask):
        if len(queue) >= max(1, int(self.queue_admission_max_size)):
            self.runtime_profile['admission_queue_dropped'] += 1
            return
        queue.append(
            AdmissionQueueEntry(
                task=task,
                enqueue_time=float(self.current_time),
                original_deadline=float(task.deadline),
            )
        )
        self.runtime_profile['admission_queue_enqueued'] += 1
        self._record_admission_queue_len(len(queue))

    def _age_admission_queue(self, queue: List[AdmissionQueueEntry], wait_delta: float):
        if not queue:
            return
        kept = []
        for entry in queue:
            entry.waited_time += float(wait_delta)
            entry.wait_cycles += 1
            if self.enable_queue_deadline_aging:
                entry.task.deadline = max(0.0, entry.original_deadline - entry.waited_time)
            drop_ratio = float(self.queue_deadline_drop_ratio)
            should_drop = False
            if drop_ratio > 0.0 and entry.waited_time >= entry.original_deadline * drop_ratio:
                should_drop = True
            if self.enable_queue_deadline_aging and entry.task.deadline <= 1e-6:
                should_drop = True
            if should_drop:
                self.runtime_profile['admission_queue_dropped'] += 1
                self.runtime_profile['admission_queue_timeouts'] += 1
            else:
                kept.append(entry)
        queue[:] = kept
        self.runtime_profile['admission_queue_wait_time'] += float(wait_delta) * float(len(queue))
        self._record_admission_queue_len(len(queue))

    def _pop_admissible_queued_task(self, queue: List[AdmissionQueueEntry]):
        for idx in self._order_admission_queue(queue):
            entry = queue[idx]
            if self._task_is_admissible_now(entry.task):
                queue.pop(idx)
                self.runtime_profile['admission_queue_accepted'] += 1
                self.runtime_profile['admission_queue_retry_accepts'] += 1
                self._record_admission_queue_len(len(queue))
                return entry
        return None

    def _reset_task_queue_aware(self):
        max_retries = max(1, int(self.admission_max_retries))
        task = None
        wait_cycles = 0
        task_wait_time = 0.0
        queue: List[AdmissionQueueEntry] = []
        self._record_admission_queue_len(0)

        while task is None:
            entry = self._pop_admissible_queued_task(queue)
            if entry is not None:
                task = entry.task
                task_wait_time = entry.waited_time
                wait_cycles = entry.wait_cycles
                break

            for _ in range(max_retries):
                candidate = self._generate_task()
                if self._task_is_admissible_now(candidate):
                    task = candidate
                    break
                self.runtime_profile['admission_rejects'] += 1
                self._enqueue_admission_candidate(queue, candidate)

            if task is not None:
                break

            if (
                not self.enable_admission_control
                or not self.enable_admission_wait
                or wait_cycles >= self.admission_wait_max_cycles
                or not self.active_task_heap
            ):
                break

            next_release_time = max(float(self.current_time), float(self.active_task_heap[0].finish_time))
            if next_release_time <= self.current_time:
                next_release_time = self.current_time + 1e-6
            wait_delta = next_release_time - self.current_time
            self.runtime_profile['admission_waits'] += 1
            self.runtime_profile['admission_wait_time'] += wait_delta
            task_wait_time += wait_delta
            self.current_time = next_release_time
            self._release_finished_tasks(self.current_time)
            self._refresh_dynamic_perturbations()
            self._invalidate_bfs_cache()
            wait_cycles += 1
            self._age_admission_queue(queue, wait_delta)

        if task is None and queue:
            idx = self._order_admission_queue(queue)[0]
            entry = queue.pop(idx)
            task = entry.task
            task_wait_time = entry.waited_time
            wait_cycles = entry.wait_cycles
            self.runtime_profile['admission_queue_forced'] += 1
            self._record_admission_queue_len(len(queue))

        if task is None:
            task = self._generate_task()

        task.admission_wait_time = float(task_wait_time)
        task.admission_wait_cycles = int(wait_cycles)
        self._initialize_task_state(task)

        obs = self._build_obs(self.current_task, self.current_node)
        return obs

    def _initialize_task_state(self, task: CPNTask):
        self.current_task = task
        self.current_node = task.src
        task.path = [self.current_node]
        task.visited_mask = [0.0] * self.node_num
        task.visited_mask[self.current_node] = 1.0

        if self.enable_dynamic_max_hops:
            min_node, min_path = self._bfs_path_to_feasible_compute_node(
                self.current_node,
                task.min_compute,
                task.bandwidth_demand,
            )
            if min_path:
                min_hops = len(min_path) - 1
                self.current_max_hops_per_task = max(self.max_hops, min_hops + 8)
            else:
                self.current_max_hops_per_task = self.max_hops
        else:
            self.current_max_hops_per_task = self.max_hops

    def _check_task_actionable(self, task: CPNTask):
        candidates = self._build_candidate_nodes(task.src)
        legal_mask = self._build_legal_action_mask(task, task.src, candidates)
        if len(candidates) == 0 or legal_mask.sum().item() <= 0:
            return False

        remaining_hops_after_step = int(getattr(self, 'current_max_hops_per_task', self.max_hops)) - 1
        for cand, mask_value in zip(candidates, legal_mask.tolist()):
            if mask_value <= 0:
                continue
            key = self._candidate_safety_key(task, task.src, cand, remaining_hops_after_step)
            deadline_ok = key[0] > 0
            feasible_in_budget = key[1] > 0
            if deadline_ok and feasible_in_budget:
                return True
        return False
    def step(self, action_idx: int = None):
        if self.current_task is None:
            raise RuntimeError('call reset_task() before step().')

        task = self.current_task
        candidates = self._build_candidate_nodes(self.current_node)
        legal_mask = self._build_legal_action_mask(task, self.current_node, candidates)

        done = False
        info = {
            'task_id': task.task_id,
            'task_type': task.task_type,
            'success': False,
            'fail_reason': '',
            'tx_delay': 0.0,
            'comp_delay': 0.0,
            'completion_time': 0.0,
            'load_imbalance': float(self._compute_load_imbalance()),
            'requested_action_idx': -1,
            'executed_action_idx': -1,
            'action_overridden': False,
        }

        if self.benchmark_mode != 'none':
            next_node = self._benchmark_next_node(task, candidates, legal_mask)
        else:
            next_node = None

        if len(candidates) == 0 or legal_mask.sum().item() <= 0:
            done = True
            task.success = False
            task.fail_reason = 'no_legal_action'
            global_r = self._compute_global_reward(task, done=True)
            reward = self._merge_rewards(0.0, global_r, done=True)
            info['fail_reason'] = task.fail_reason
            self._finalize_task(task)
            self.current_time += 1.0
            return None, reward, done, info

        if self.benchmark_mode == 'none':
            info['requested_action_idx'] = int(action_idx) if action_idx is not None else -1
            if action_idx is None or action_idx < 0 or action_idx >= len(candidates) or legal_mask[action_idx] <= 0:
                done = True
                task.success = False
                task.fail_reason = 'illegal_action'
                global_r = self._compute_global_reward(task, done=True)
                reward = self._merge_rewards(0.0, global_r, done=True)
                info['fail_reason'] = task.fail_reason
                self._finalize_task(task)
                self.current_time += 1.0
                return None, reward, done, info
            next_node = candidates[action_idx]
        else:
            if next_node is None:
                done = True
                task.success = False
                task.fail_reason = 'illegal_action'
                global_r = self._compute_global_reward(task, done=True)
                reward = self._merge_rewards(0.0, global_r, done=True)
                info['fail_reason'] = task.fail_reason
                self._finalize_task(task)
                self.current_time += 1.0
                return None, reward, done, info

        if next_node in candidates:
            info['executed_action_idx'] = int(candidates.index(next_node))

        fallback_enabled_now = (
            self.benchmark_mode == 'none'
            and self.enable_policy_risk_fallback
            and self.current_policy_risk_fallback_prob > 0.0
            and self.policy_rng.random() < self.current_policy_risk_fallback_prob
        )
        if fallback_enabled_now:
            safer_node = self._select_safer_candidate(task, self.current_node, candidates, legal_mask, next_node)
            if safer_node != next_node and safer_node in candidates:
                next_node = safer_node
                info['executed_action_idx'] = int(candidates.index(next_node))
                info['action_overridden'] = True
                self.current_task_overridden = True

        local_r = self._compute_local_reward(task, self.current_node, next_node)

        if next_node == self.current_node:
            if not self._can_local_offload(task, self.current_node):
                done = True
                task.success = False
                task.fail_reason = 'illegal_self'
                global_r = self._compute_global_reward(task, done=True)
                reward = self._merge_rewards(local_r, global_r, done)
                info['fail_reason'] = task.fail_reason
                self._finalize_task(task)
                self.current_time += 1.0
                return None, reward, done, info

            tx_delay = self._compute_tx_delay(task, task.path)
            allocated_compute = self._select_compute_allocation(task, self.current_node, tx_delay)
            comp_delay = self._compute_comp_delay(task, allocated_compute)
            completion_time = tx_delay + comp_delay

            task.tx_delay = tx_delay
            task.comp_delay = comp_delay
            task.completion_time = completion_time

            if completion_time > task.deadline:
                done = True
                task.success = False
                task.fail_reason = 'deadline_violation'
                global_r = self._compute_global_reward(task, done=True)
                reward = self._merge_rewards(local_r, global_r, done)
                info['fail_reason'] = task.fail_reason
                self._finalize_task(task)
                self.current_time += 1.0
                return None, reward, done, info

            reserve_ok = self._reserve_resources(task, task.path, self.current_node, allocated_compute)
            if not reserve_ok:
                done = True
                task.success = False
                task.fail_reason = 'reserve_failed'
                global_r = self._compute_global_reward(task, done=True)
                reward = self._merge_rewards(local_r, global_r, done)
                info['fail_reason'] = task.fail_reason
                self._finalize_task(task)
                self.current_time += 1.0
                return None, reward, done, info

            task.success = True
            task.selected_compute_node = self.current_node
            task.allocated_compute = allocated_compute
            task.finish_time = self.current_time + completion_time * self.task_duration_scale

            done = True
            global_r = self._compute_global_reward(task, done=True)
            reward = self._merge_rewards(local_r, global_r, done)

            info['success'] = True
            info['tx_delay'] = float(task.tx_delay)
            info['comp_delay'] = float(task.comp_delay)
            info['completion_time'] = float(task.completion_time)
            info['load_imbalance'] = float(self._compute_load_imbalance())

            self._finalize_task(task)
            self.current_time += 1.0
            return None, reward, done, info

        task.path.append(next_node)
        task.visited_mask[next_node] = 1.0
        self.current_node = next_node

        if len(task.path) - 1 > self.current_max_hops_per_task:
            done = True
            task.success = False
            task.fail_reason = 'max_hops_exceeded'
            global_r = self._compute_global_reward(task, done=True)
            reward = self._merge_rewards(local_r, global_r, done)
            info['fail_reason'] = task.fail_reason
            self._finalize_task(task)
            self.current_time += 1.0
            return None, reward, done, info

        partial_tx = self._compute_tx_delay(task, task.path)
        if partial_tx > task.deadline:
            done = True
            task.success = False
            task.fail_reason = 'deadline_violation'
            global_r = self._compute_global_reward(task, done=True)
            reward = self._merge_rewards(local_r, global_r, done)
            info['fail_reason'] = task.fail_reason
            self._finalize_task(task)
            self.current_time += 1.0
            return None, reward, done, info

        done = False
        reward = self._merge_rewards(local_r, 0.0, done)
        obs = self._build_obs(task, self.current_node)
        return obs, reward, done, info

    def get_metrics(self):
        success_rate = 0.0
        if self.metrics['num_tasks'] > 0:
            success_rate = self.metrics['num_success'] / self.metrics['num_tasks']

        avg_tx = self.metrics['sum_tx_delay'] / max(1, self.metrics['num_success'])
        avg_comp = self.metrics['sum_comp_delay'] / max(1, self.metrics['num_success'])
        avg_completion = self.metrics['sum_completion_time'] / max(1, self.metrics['num_success'])

        # link bandwidth utilization stats
        link_util = self._current_link_utilization()
        max_link_util = float(np.max(link_util))
        avg_link_util = float(np.mean(link_util))

        # compute node utilization stats
        node_util = self.node_utilization if self.node_utilization is not None else np.zeros(self.node_num)
        max_node_util = float(np.max(node_util))
        avg_node_util = float(np.mean(node_util))
        queue_summary = self._active_resource_queue_summary()
        queue_observations = max(1, int(self.runtime_profile.get('admission_queue_observations', 0)))

        by_type_metrics = {}
        for task_type in ['CMT', 'CIT', 'HT']:
            type_entry = self.metrics['by_type'][task_type]
            success_count = max(1, int(type_entry['success']))
            type_count = max(1, int(type_entry['count']))
            by_type_metrics[task_type] = {
                'count': int(type_entry['count']),
                'success': int(type_entry['success']),
                'action_overridden_count': int(type_entry['action_overridden']),
                'action_overridden_ratio': float(type_entry['action_overridden'] / type_count),
                'avg_tx_delay': float(type_entry['sum_tx_delay'] / success_count),
                'avg_compute_delay': float(type_entry['sum_compute_delay'] / success_count),
                'avg_completion_time': float(type_entry['sum_completion_time'] / success_count),
            }
        by_chain_length_metrics = {}
        for chain_length, entry in sorted(self.metrics.get('by_service_chain_length', {}).items()):
            count = max(1, int(entry.get('count', 0)))
            success = int(entry.get('success', 0))
            by_chain_length_metrics[str(chain_length)] = {
                'count': int(entry.get('count', 0)),
                'success': success,
                'success_rate': float(success / count),
            }

        return {
            'tx_delay': float(avg_tx),
            'compute_delay': float(avg_comp),
            'completion_time': float(avg_completion),
            'scheduling_success_rate': float(success_rate),
            'sim_time': float(self.current_time),
            'task_throughput': float(self.metrics['num_tasks'] / max(1e-6, self.current_time)),
            'success_throughput': float(self.metrics['num_success'] / max(1e-6, self.current_time)),
            'action_overridden_count': int(self.metrics['num_action_overridden']),
            'action_overridden_ratio': float(self.metrics['num_action_overridden'] / max(1, self.metrics['num_tasks'])),
            'load_imbalance': float(self._compute_load_imbalance()),
            'num_tasks': int(self.metrics['num_tasks']),
            'num_success': int(self.metrics['num_success']),
            'fail_reasons': {k: int(v) for k, v in self.metrics['fail_reasons'].items()},
            'avg_service_chain_length': float(
                self.metrics.get('sum_service_chain_length', 0.0) / max(1, self.metrics['num_tasks'])
            ),
            'avg_success_service_chain_length': float(
                self.metrics.get('sum_success_service_chain_length', 0.0) / max(1, self.metrics['num_success'])
            ),
            'by_service_chain_length': by_chain_length_metrics,
            'max_link_util': max_link_util,
            'avg_link_util': avg_link_util,
            'max_node_util': max_node_util,
            'avg_node_util': avg_node_util,
            'by_type': by_type_metrics,
            'env_runtime_profile': dict(self.runtime_profile),
            'admission': {
                'rejects': int(self.runtime_profile.get('admission_rejects', 0)),
                'waits': int(self.runtime_profile.get('admission_waits', 0)),
                'wait_time': float(self.runtime_profile.get('admission_wait_time', 0.0)),
                'rejects_per_task': float(self.runtime_profile.get('admission_rejects', 0) / max(1, self.metrics['num_tasks'])),
                'waits_per_task': float(self.runtime_profile.get('admission_waits', 0) / max(1, self.metrics['num_tasks'])),
                'wait_time_per_task': float(self.runtime_profile.get('admission_wait_time', 0.0) / max(1, self.metrics['num_tasks'])),
                'wait_time_fraction': float(self.runtime_profile.get('admission_wait_time', 0.0) / max(1e-6, self.current_time)),
            },
            'admission_queue': {
                'enabled': bool(self.enable_queue_aware_admission),
                'deadline_aging': bool(self.enable_queue_deadline_aging),
                'policy': self.queue_admission_policy,
                'max_size': int(self.queue_admission_max_size),
                'enqueued': int(self.runtime_profile.get('admission_queue_enqueued', 0)),
                'accepted': int(self.runtime_profile.get('admission_queue_accepted', 0)),
                'forced': int(self.runtime_profile.get('admission_queue_forced', 0)),
                'dropped': int(self.runtime_profile.get('admission_queue_dropped', 0)),
                'timeouts': int(self.runtime_profile.get('admission_queue_timeouts', 0)),
                'retry_accepts': int(self.runtime_profile.get('admission_queue_retry_accepts', 0)),
                'avg_len': float(self.runtime_profile.get('admission_queue_len_sum', 0.0) / queue_observations),
                'max_len': int(self.runtime_profile.get('admission_queue_max_len', 0)),
                'wait_time': float(self.runtime_profile.get('admission_queue_wait_time', 0.0)),
                'wait_time_per_task': float(self.runtime_profile.get('admission_queue_wait_time', 0.0) / max(1, self.metrics['num_tasks'])),
                'drops_per_task': float(self.runtime_profile.get('admission_queue_dropped', 0) / max(1, self.metrics['num_tasks'])),
                'timeouts_per_task': float(self.runtime_profile.get('admission_queue_timeouts', 0) / max(1, self.metrics['num_tasks'])),
            },
            'queue_state': queue_summary,
            'policy_risk_fallback': {
                'enabled': bool(self.enable_policy_risk_fallback),
                'current_prob': float(self.current_policy_risk_fallback_prob),
                'start_prob': float(self.policy_risk_fallback_start_prob),
                'final_prob': float(self.policy_risk_fallback_final_prob),
                'anneal_steps': int(self.policy_risk_fallback_anneal_steps),
            },
            'resource_routing': {
                'bandwidth_aware': bool(self.enable_bandwidth_aware_routing),
                'visited_aware': bool(self.enable_visited_aware_routing),
                'adaptive_compute_allocation': bool(self.enable_adaptive_compute_allocation),
                'adaptive_compute_deadline_margin': float(self.adaptive_compute_deadline_margin),
                'adaptive_compute_max_factor': float(self.adaptive_compute_max_factor),
                'local_observation_radius': int(self.local_observation_radius),
                'policy_actionable_admission': bool(self.enable_policy_actionable_admission),
                'admission_max_retries': int(self.admission_max_retries),
                'admission_wait': bool(self.enable_admission_wait),
                'admission_wait_max_cycles': int(self.admission_wait_max_cycles),
                'queue_aware_admission': bool(self.enable_queue_aware_admission),
                'queue_deadline_aging': bool(self.enable_queue_deadline_aging),
                'queue_admission_policy': self.queue_admission_policy,
                'task_feature_use_queue_state': bool(self.task_feature_use_queue_state),
                'service_chain': bool(self.enable_service_chain),
                'multi_resource': bool(self.enable_multi_resource),
                'dynamic_perturbations': bool(self.enable_dynamic_perturbations),
                'dynamic_link_failures': int(self.runtime_profile.get('dynamic_link_failures', 0)),
                'dynamic_node_failures': int(self.runtime_profile.get('dynamic_node_failures', 0)),
            },
            'trace_workload': {
                'enabled': bool(self.enable_trace_workload),
                'path': self.trace_workload_path if self.enable_trace_workload else '',
                'rows': int(len(self.trace_workload_rows)),
                'repeat': bool(self.trace_workload_repeat),
                'use_arrival_time': bool(self.trace_workload_use_arrival_time),
                'time_scale': float(self.trace_workload_time_scale),
                'field_scales': dict(self.trace_workload_field_scales),
                'field_offsets': dict(self.trace_workload_field_offsets),
            },
            'reward_shaping': {
                'task_weighted_local_reward': bool(self.enable_task_weighted_local_reward),
                'local_progress_reward': bool(self.enable_local_progress_reward),
                'local_compute_headroom_reward': bool(self.enable_local_compute_headroom_reward),
                'terminal_admission_wait_penalty_weight': float(self.terminal_admission_wait_penalty_weight),
                'terminal_admission_wait_penalty_cap': float(self.terminal_admission_wait_penalty_cap),
            },
        }

    def _finalize_task(self, task: CPNTask):
        self.metrics['num_tasks'] += 1
        self.metrics['by_type'][task.task_type]['count'] += 1
        chain_length = int(max(1, getattr(task, 'service_chain_length', 1)))
        self.metrics['sum_service_chain_length'] += float(chain_length)
        chain_entry = self.metrics['by_service_chain_length'].setdefault(
            chain_length,
            {'count': 0, 'success': 0},
        )
        chain_entry['count'] += 1
        if self.current_task_overridden:
            self.metrics['num_action_overridden'] += 1
            self.metrics['by_type'][task.task_type]['action_overridden'] += 1
        if task.success:
            self.metrics['num_success'] += 1
            self.metrics['sum_success_service_chain_length'] += float(chain_length)
            chain_entry['success'] += 1
            self.metrics['by_type'][task.task_type]['success'] += 1
            self.metrics['by_type'][task.task_type]['sum_tx_delay'] += task.tx_delay
            self.metrics['by_type'][task.task_type]['sum_compute_delay'] += task.comp_delay
            self.metrics['by_type'][task.task_type]['sum_completion_time'] += task.completion_time
            self.metrics['sum_tx_delay'] += task.tx_delay
            self.metrics['sum_comp_delay'] += task.comp_delay
            self.metrics['sum_completion_time'] += task.completion_time
        else:
            reason = task.fail_reason if task.fail_reason else 'unknown'
            self.metrics['fail_reasons'][reason] = self.metrics['fail_reasons'].get(reason, 0) + 1
        self.metrics['load_imbalance'] = float(self._compute_load_imbalance())

    def _topology_dir(self):
        return os.path.abspath(os.path.join(os.path.dirname(__file__), '../../topology'))

    def _load_topology(self, topo_name: str):
        topo_dir = os.path.join(self._topology_dir(), topo_name)
        topo_file = os.path.join(topo_dir, 'Topology.txt')
        with open(topo_file, 'r') as f:
            first = f.readline().strip().split()
            self.node_num = int(first[0])
            undirected_edges = int(first[1])

            self.adj_list = [[] for _ in range(self.node_num)]
            self.link_capacity = np.zeros((self.node_num, self.node_num), dtype=np.float32)
            self.link_delay = np.zeros((self.node_num, self.node_num), dtype=np.float32)
            self.node_degrees = np.zeros(self.node_num, dtype=np.int32)

            max_raw_delay = 1.0
            for _ in range(undirected_edges):
                u, v, d, c, _loss = list(map(float, f.readline().split()))
                u = int(u) - 1
                v = int(v) - 1
                self.adj_list[u].append(v)
                self.adj_list[v].append(u)
                self.node_degrees[u] += 1
                self.node_degrees[v] += 1

                self.link_capacity[u, v] = float(c) * self.link_capacity_scale
                self.link_capacity[v, u] = float(c) * self.link_capacity_scale

                delay_value = max(1e-6, float(d) / 1000.0)
                self.link_delay[u, v] = delay_value
                self.link_delay[v, u] = delay_value
                max_raw_delay = max(max_raw_delay, delay_value)

            _ = f.readline()

        # Identify Throat Links: Nodes with low connectivity (degree <= threshold)
        self.is_throat_link = np.zeros((self.node_num, self.node_num), dtype=bool)
        for u in range(self.node_num):
            for v in self.adj_list[u]:
                if self.node_degrees[u] <= self.throat_degree_threshold or self.node_degrees[v] <= self.throat_degree_threshold:
                    self.is_throat_link[u, v] = True
                    self.is_throat_link[v, u] = True

        for i in range(self.node_num):
            self.adj_list[i] = sorted(list(set(self.adj_list[i])))

        edge_pairs = []
        for i in range(self.node_num):
            for j in self.adj_list[i]:
                edge_pairs.append([i, j])
        self.edge_num = len(edge_pairs)
        self.edge_index = torch.tensor(edge_pairs, dtype=torch.long).t().contiguous()

        self.link_avail_bw = np.copy(self.link_capacity)
        self._static_ksp_graph_cache = None
        self._static_ksp_path_cache = {}
        self._precompute_shortest_hop_distances()

    def _default_compute_path(self):
        topo_dir = os.path.join(self._topology_dir(), self.topo_name)
        return os.path.join(topo_dir, 'Compute.txt')

    def _load_compute_nodes(self):
        compute_path = self.compute_cfg if self.compute_cfg else self._default_compute_path()
        if not os.path.isabs(compute_path):
            if os.path.exists(compute_path):
                compute_path = os.path.abspath(compute_path)
            else:
                repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
                candidate = os.path.join(repo_root, compute_path)
                if os.path.exists(candidate):
                    compute_path = candidate
                else:
                    compute_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', compute_path))
        if not os.path.exists(compute_path):
            if not self.args.auto_generate_compute:
                raise FileNotFoundError(f'Compute config not found: {compute_path}')
            self._auto_generate_compute_nodes(compute_path)

        roles = ['transit'] * self.node_num
        is_compute = np.zeros(self.node_num, dtype=np.float32)
        total_compute = np.zeros(self.node_num, dtype=np.float32)

        with open(compute_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                nid = int(row['node_id'])
                ic = int(row['is_compute'])
                role = row['role']
                tcompute = float(row['total_compute'])
                roles[nid] = role
                is_compute[nid] = float(ic)
                total_compute[nid] = tcompute * self.compute_capacity_scale

        self.node_role = roles
        self.is_compute_node = is_compute
        self.node_total_compute = total_compute
        self.node_used_compute = np.zeros(self.node_num, dtype=np.float32)
        self.node_pending_compute = np.zeros(self.node_num, dtype=np.float32)
        self.node_avail_compute = np.copy(self.node_total_compute)
        self.node_total_memory = np.zeros(self.node_num, dtype=np.float32)
        self.node_total_gpu = np.zeros(self.node_num, dtype=np.float32)
        for idx in range(self.node_num):
            if is_compute[idx] <= 0:
                continue
            self.node_total_memory[idx] = float(total_compute[idx] * self.memory_per_compute)
            role_factor = self.cloud_gpu_factor if roles[idx] == 'cloud' else self.edge_gpu_factor
            self.node_total_gpu[idx] = float(total_compute[idx] * self.gpu_per_compute * role_factor)
        self.node_used_memory = np.zeros(self.node_num, dtype=np.float32)
        self.node_pending_memory = np.zeros(self.node_num, dtype=np.float32)
        self.node_avail_memory = np.copy(self.node_total_memory)
        self.node_used_gpu = np.zeros(self.node_num, dtype=np.float32)
        self.node_pending_gpu = np.zeros(self.node_num, dtype=np.float32)
        self.node_avail_gpu = np.copy(self.node_total_gpu)
        self.node_disabled = np.zeros(self.node_num, dtype=bool)
        self.node_utilization = np.zeros(self.node_num, dtype=np.float32)

    def _auto_generate_compute_nodes(self, target_path: str):
        degrees = [(idx, len(self.adj_list[idx])) for idx in range(self.node_num)]
        degrees_sorted_desc = sorted(degrees, key=lambda x: x[1], reverse=True)

        compute_count = max(1, int(round(self.node_num * 0.5)))
        cloud_count = max(1, int(round(compute_count * 0.2)))
        edge_count = compute_count - cloud_count

        compute_nodes = [x[0] for x in degrees_sorted_desc[:compute_count]]
        cloud_nodes = set(compute_nodes[:cloud_count])
        edge_nodes = set(compute_nodes[cloud_count:cloud_count + edge_count])

        os.makedirs(os.path.dirname(target_path), exist_ok=True)
        with open(target_path, 'w') as f:
            f.write('node_id,is_compute,role,total_compute\n')
            for n in range(self.node_num):
                if n in cloud_nodes:
                    f.write(f'{n},1,cloud,25\n')
                elif n in edge_nodes:
                    f.write(f'{n},1,edge,5\n')
                else:
                    f.write(f'{n},0,transit,0\n')

    def _sample_task_type(self):
        types = list(self.task_cfg['task_types'].keys())
        probs = [float(self.task_cfg['task_types'][t]['prob']) for t in types]
        s = sum(probs)
        probs = [p / s for p in probs]
        r = self.task_rng.random()
        cum = 0.0
        for t, p in zip(types, probs):
            cum += p
            if r <= cum:
                return t
        return types[-1]

    def _sample_from_range(self, value_range: List[float]):
        lo = float(value_range[0])
        hi = float(value_range[1])
        return self.task_rng.uniform(lo, hi)

    def _sample_source_node(self):
        return self.task_rng.randint(0, self.node_num - 1)

    def _trace_float(self, row: Dict, key: str, default: float = 0.0):
        try:
            value = row.get(key, '')
            if value in ('', None):
                return default
            return float(value)
        except (TypeError, ValueError):
            return default

    def _trace_scaled_float(self, row: Dict, key: str, default: float = 0.0):
        value = self._trace_float(row, key, default)
        scale = float(self.trace_workload_field_scales.get(key, 1.0))
        offset = float(self.trace_workload_field_offsets.get(key, 0.0))
        return value * scale + offset

    def _trace_int(self, row: Dict, key: str, default: int = 0):
        try:
            value = row.get(key, '')
            if value in ('', None):
                return default
            return int(float(value))
        except (TypeError, ValueError):
            return default

    def _trace_task_type(self, raw_task_type: str):
        task_type = str(raw_task_type or '').strip().upper()
        if task_type in self.task_cfg.get('task_types', {}):
            return task_type
        return self._sample_task_type()

    def _next_trace_workload_row(self):
        if not self.trace_workload_rows:
            return None
        if self.trace_workload_index >= len(self.trace_workload_rows):
            if not self.trace_workload_repeat:
                self.trace_workload_index = len(self.trace_workload_rows) - 1
                return self.trace_workload_rows[-1]
            self.trace_workload_index = 0
        row = self.trace_workload_rows[self.trace_workload_index]
        self.trace_workload_index += 1
        return row

    def _generate_trace_task(self):
        row = self._next_trace_workload_row()
        if row is None:
            return None

        trace_arrival = self._trace_float(row, 'arrival_time', self.current_time) * self.trace_workload_time_scale
        if self.trace_workload_use_arrival_time and trace_arrival > self.current_time:
            self.current_time = float(trace_arrival)
            self._release_finished_tasks(self.current_time)
            self._invalidate_bfs_cache()

        task_type = self._trace_task_type(row.get('task_type', ''))
        cfg = self.task_cfg['task_types'][task_type]

        sampled_src = self._trace_int(row, 'src', self._sample_source_node()) % max(1, self.node_num)
        sampled_data_size = max(1e-6, self._trace_scaled_float(row, 'data_size', self._sample_from_range(cfg['data_size'])))
        sampled_bandwidth_demand = max(
            1e-6,
            self._trace_scaled_float(
                row,
                'bandwidth_demand',
                sampled_data_size / max(self._trace_float(row, 'deadline', 1.0), 1e-6),
            ),
        )
        sampled_compute_workload = max(
            1e-6,
            self._trace_scaled_float(row, 'compute_workload', self._sample_from_range(cfg['compute_workload'])),
        )
        sampled_deadline = max(1e-6, self._trace_scaled_float(row, 'deadline', self._sample_from_range(cfg['deadline'])))
        sampled_min_compute = max(1e-6, self._trace_scaled_float(row, 'min_compute', self._sample_from_range(cfg['min_compute'])))
        sampled_memory_demand = max(0.0, self._trace_scaled_float(row, 'memory_demand', 0.0))
        sampled_gpu_demand = max(0.0, self._trace_scaled_float(row, 'gpu_demand', 0.0))
        service_chain_length = max(1, self._trace_int(row, 'service_chain_length', 1))

        globalreward_weight_tx, globalreward_weight_comp = self._get_type_delay_weights(task_type)
        localreward_weights = cfg.get('localreward_weights', cfg.get('reward_weights', [0.5, 0.5]))
        if isinstance(localreward_weights, (list, tuple)) and len(localreward_weights) >= 2:
            localreward_weight_compute = float(localreward_weights[0])
            localreward_weight_bandwidth = float(localreward_weights[1])
        else:
            localreward_weight_compute = float(localreward_weights.get('compute', 0.5))
            localreward_weight_bandwidth = float(localreward_weights.get('bandwidth', 0.5))

        task = CPNTask(
            task_id=self.task_counter,
            src=sampled_src,
            arrival_time=float(self.current_time),
            data_size=sampled_data_size,
            bandwidth_demand=sampled_bandwidth_demand,
            compute_workload=sampled_compute_workload,
            deadline=sampled_deadline,
            min_compute=sampled_min_compute,
            task_type=task_type,
            weight_compute=float(cfg.get('localreward_weights', cfg.get('reward_weights', [0.5, 0.5]))[0]),
            weight_bandwidth=float(cfg.get('localreward_weights', cfg.get('reward_weights', [0.5, 0.5]))[1]),
            localreward_weight_compute=localreward_weight_compute,
            localreward_weight_bandwidth=localreward_weight_bandwidth,
            globalreward_weight_tx=globalreward_weight_tx,
            globalreward_weight_comp=globalreward_weight_comp,
            memory_demand=sampled_memory_demand,
            gpu_demand=sampled_gpu_demand,
            service_chain_length=service_chain_length,
        )
        self.task_counter += 1
        return task

    def _generate_task(self):
        if self.enable_trace_workload and self.trace_workload_rows:
            task = self._generate_trace_task()
            if task is not None:
                return task

        task_type = self._sample_task_type()
        cfg = self.task_cfg['task_types'][task_type]

        sampled_data_size = self._sample_from_range(cfg['data_size'])
        sampled_deadline = self._sample_from_range(cfg['deadline'])
        if 'bandwidth_demand' in cfg:
            sampled_bandwidth_demand = self._sample_from_range(cfg['bandwidth_demand'])
        else:
            sampled_bandwidth_demand = sampled_data_size / max(sampled_deadline, 1e-6)
        sampled_src = self._sample_source_node()
        sampled_compute_workload = self._sample_from_range(cfg['compute_workload'])
        sampled_min_compute = self._sample_from_range(cfg['min_compute'])
        sampled_memory_demand = 0.0
        sampled_gpu_demand = 0.0
        service_chain_length = 1
        if self.enable_multi_resource:
            sampled_memory_demand = self._sample_from_range(cfg.get('memory_demand', [0.0, 0.0]))
            sampled_gpu_demand = self._sample_from_range(cfg.get('gpu_demand', [0.0, 0.0]))
        if self.enable_service_chain:
            chain_range = cfg.get('service_chain_length', [1, 1])
            service_chain_length = max(1, int(round(self._sample_from_range(chain_range))))
            compute_multiplier = self._sample_from_range(cfg.get('chain_compute_multiplier', [1.0, 1.0]))
            data_multiplier = self._sample_from_range(cfg.get('chain_data_multiplier', [1.0, 1.0]))
            sampled_compute_workload *= float(service_chain_length) * float(compute_multiplier)
            sampled_data_size *= float(service_chain_length) * float(data_multiplier)

        globalreward_weight_tx, globalreward_weight_comp = self._get_type_delay_weights(task_type)
        localreward_weights = cfg.get('localreward_weights', cfg.get('reward_weights', [0.5, 0.5]))
        if isinstance(localreward_weights, (list, tuple)) and len(localreward_weights) >= 2:
            localreward_weight_compute = float(localreward_weights[0])
            localreward_weight_bandwidth = float(localreward_weights[1])
        else:
            localreward_weight_compute = float(localreward_weights.get('compute', 0.5))
            localreward_weight_bandwidth = float(localreward_weights.get('bandwidth', 0.5))

        task = CPNTask(
            task_id=self.task_counter,
            src=sampled_src,
            arrival_time=float(self.current_time),
            data_size=sampled_data_size,
            bandwidth_demand=sampled_bandwidth_demand,
            compute_workload=sampled_compute_workload,
            deadline=sampled_deadline,
            min_compute=sampled_min_compute,
            task_type=task_type,
            weight_compute=float(cfg.get('localreward_weights', cfg.get('reward_weights', [0.5, 0.5]))[0]),
            weight_bandwidth=float(cfg.get('localreward_weights', cfg.get('reward_weights', [0.5, 0.5]))[1]),
            localreward_weight_compute=localreward_weight_compute,
            localreward_weight_bandwidth=localreward_weight_bandwidth,
            globalreward_weight_tx=globalreward_weight_tx,
            globalreward_weight_comp=globalreward_weight_comp,
            memory_demand=sampled_memory_demand,
            gpu_demand=sampled_gpu_demand,
            service_chain_length=service_chain_length,
        )
        self.task_counter += 1
        return task
