"""Feature and observation building mixin for CPNEnv."""
from __future__ import annotations

import time
from typing import List, TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from .cpn_types import CPNTask

from .cpn_types import ROLE_TO_ONEHOT


class CPNFeaturesMixin:
    """Mixin providing feature/observation building methods for CPNEnv."""

    def _ensure_static_feature_caches(self):
        """Pre-compute static parts of node and edge features (called once after topology load)."""
        if self._cached_static_node_feats is not None:
            return

        self._cached_max_compute = float(np.max(self.node_total_compute) + 1e-6)
        self._cached_max_cap = float(np.max(self.link_capacity) + 1e-6)
        self._cached_max_delay = float(np.max(self.link_delay) + 1e-6)

        node_feats = np.zeros((self.node_num, 6), dtype=np.float32)
        for i in range(self.node_num):
            role_vec = ROLE_TO_ONEHOT.get(self.node_role[i], ROLE_TO_ONEHOT['transit'])
            node_feats[i, 0] = float(self.node_total_compute[i] / self._cached_max_compute)
            # col 1 (utilization) is dynamic, filled per step
            node_feats[i, 2] = float(self.is_compute_node[i])
            node_feats[i, 3] = role_vec[0]
            node_feats[i, 4] = role_vec[1]
            node_feats[i, 5] = role_vec[2]
        self._cached_static_node_feats = node_feats

        edge_pairs = self.edge_index.t().tolist()
        edge_feats = np.zeros((len(edge_pairs), 2), dtype=np.float32)
        edge_u = np.zeros(len(edge_pairs), dtype=np.int64)
        edge_v = np.zeros(len(edge_pairs), dtype=np.int64)
        for idx, (u, v) in enumerate(edge_pairs):
            # col 0 (avail_bw) is dynamic, filled per step
            edge_feats[idx, 1] = float(self.link_delay[u, v] / self._cached_max_delay)
            edge_u[idx] = int(u)
            edge_v[idx] = int(v)
        self._cached_static_edge_feats = edge_feats
        self._cached_edge_pairs = edge_pairs
        self._cached_edge_u = edge_u
        self._cached_edge_v = edge_v

    def _precompute_task_feature_ranges(self):
        """Cache min/max values for task feature normalization (these don't change during training)."""
        types = self.task_cfg['task_types']
        self._task_feat_data_min = min(float(types[k]['data_size'][0]) for k in types)
        self._task_feat_data_max = max(float(types[k]['data_size'][1]) for k in types)
        self._task_feat_workload_min = min(float(types[k]['compute_workload'][0]) for k in types)
        self._task_feat_workload_max = max(float(types[k]['compute_workload'][1]) for k in types)
        self._task_feat_deadline_min = min(float(types[k]['deadline'][0]) for k in types)
        self._task_feat_deadline_max = max(float(types[k]['deadline'][1]) for k in types)
        self._task_feat_min_compute_min = min(float(types[k]['min_compute'][0]) for k in types)
        self._task_feat_min_compute_max = max(float(types[k]['min_compute'][1]) for k in types)

    def _build_node_features(self, task: 'CPNTask'):
        start = time.time()
        self._ensure_static_feature_caches()
        feats = self._cached_static_node_feats.copy()
        # Update only the dynamic column: utilization (col 1)
        feats[:, 1] = self.node_utilization
        out = torch.from_numpy(feats)
        self.runtime_profile['node_feature_time'] += time.time() - start
        return out

    def _local_visible_nodes(self, center: int):
        radius = int(getattr(self, 'local_observation_radius', 0))
        if radius <= 0:
            return set(range(self.node_num))
        visible = {int(center)}
        frontier = {int(center)}
        for _ in range(radius):
            frontier = {
                int(nb)
                for node in frontier
                for nb in self.adj_list[node]
                if int(nb) not in visible
            }
            visible.update(frontier)
            if not frontier:
                break
        return visible

    def _local_shortest_path(self, task: 'CPNTask', source: int, visible):
        import heapq

        targets = {
            node for node in visible
            if self._can_local_offload(task, node)
        }
        if not targets:
            return None
        dist = {int(source): 0.0}
        parent = {int(source): None}
        heap = [(0.0, int(source))]
        target = None
        while heap:
            cost, node = heapq.heappop(heap)
            if cost > dist.get(node, float('inf')) + 1e-12:
                continue
            if node in targets:
                target = node
                break
            for nb in self.adj_list[node]:
                if nb not in visible or task.visited_mask[nb] > 0:
                    continue
                if not self._link_is_available(node, nb) or self.link_avail_bw[node, nb] + 1e-6 < task.bandwidth_demand:
                    continue
                new_cost = cost + float(self.link_delay[node, nb])
                if new_cost < dist.get(nb, float('inf')):
                    dist[nb] = new_cost
                    parent[nb] = node
                    heapq.heappush(heap, (new_cost, nb))
        if target is None:
            return None
        path = []
        node = target
        while node is not None:
            path.append(node)
            node = parent[node]
        return list(reversed(path))

    def _build_edge_features(self, task: 'CPNTask'):
        start = time.time()
        self._ensure_static_feature_caches()
        feats = self._cached_static_edge_feats.copy()
        # Update only the dynamic column: avail_bw ratio (col 0)
        feats[:, 0] = self.link_avail_bw[self._cached_edge_u, self._cached_edge_v] / self._cached_max_cap
        if self.link_disabled is not None and np.any(self.link_disabled):
            disabled = self.link_disabled[self._cached_edge_u, self._cached_edge_v]
            feats[disabled, 0] = 0.0
        out = torch.from_numpy(feats)
        self.runtime_profile['edge_feature_time'] += time.time() - start
        return out

    def _build_task_feature(self, task: 'CPNTask'):
        type_onehot = {
            'CMT': [1.0, 0.0, 0.0],
            'CIT': [0.0, 1.0, 0.0],
            'HT': [0.0, 0.0, 1.0],
        }[task.task_type]

        def _norm(v, lo, hi):
            return float((v - lo) / (hi - lo + 1e-6))

        feat = [
            _norm(task.data_size, self._task_feat_data_min, self._task_feat_data_max),
            _norm(task.compute_workload, self._task_feat_workload_min, self._task_feat_workload_max),
            _norm(task.deadline, self._task_feat_deadline_min, self._task_feat_deadline_max),
            _norm(task.min_compute, self._task_feat_min_compute_min, self._task_feat_min_compute_max),
            type_onehot[0],
            type_onehot[1],
            type_onehot[2],
        ]
        if not self.task_feature_use_core:
            feat = [0.0 for _ in feat]

        if self.task_feature_use_queue_state:
            feat.extend(self._build_queue_state_feature())

        if self.task_feature_use_visited_mask:
            feat.extend([float(v) for v in task.visited_mask])
        return torch.tensor(feat, dtype=torch.float32)

    def _active_resource_queue_summary(self):
        delays = [max(0.0, float(record.finish_time) - float(self.current_time)) for record in self.active_task_heap]
        active_task_ids = {int(record.task_id) for record in self.active_task_heap}
        total_compute = float(np.sum(self.node_total_compute) + 1e-6)
        pending_compute = float(np.sum(self.node_pending_compute))
        used_compute = float(np.sum(self.node_used_compute))
        return {
            'active_events': int(len(self.active_task_heap)),
            'active_tasks': int(len(active_task_ids)),
            'next_release_delay': float(min(delays)) if delays else 0.0,
            'avg_release_delay': float(np.mean(delays)) if delays else 0.0,
            'max_release_delay': float(max(delays)) if delays else 0.0,
            'pending_compute_fraction': float(pending_compute / total_compute),
            'used_compute_fraction': float(used_compute / total_compute),
            'max_link_util': float(np.max(self._current_link_utilization())) if self.link_capacity is not None else 0.0,
            'max_node_util': float(np.max(self.node_utilization)) if self.node_utilization is not None else 0.0,
        }

    def _build_queue_state_feature(self):
        summary = self._active_resource_queue_summary()
        deadline_scale = max(float(getattr(self, '_task_feat_deadline_max', 1.0)), 1e-6)
        active_scale = max(1.0, float(self.node_num))
        event_scale = max(1.0, float(self.node_num * 2))
        return [
            min(1.0, summary['active_tasks'] / active_scale),
            min(1.0, summary['active_events'] / event_scale),
            min(1.0, summary['next_release_delay'] / deadline_scale),
            min(1.0, summary['avg_release_delay'] / deadline_scale),
            min(1.0, max(0.0, summary['max_link_util'])),
            min(1.0, max(0.0, summary['max_node_util'])),
        ]

    def _build_candidate_nodes(self, current_node: int):
        candidates = list(self.adj_list[current_node])
        if current_node not in candidates:
            candidates.append(current_node)
        return candidates

    def _can_local_offload(self, task: 'CPNTask', node_id: int):
        if self.is_compute_node[node_id] <= 0:
            return False
        if not self._node_is_available(node_id):
            return False
        if self.node_avail_compute[node_id] < task.min_compute:
            return False
        if self._effective_memory_available(node_id) + 1e-6 < task.memory_demand:
            return False
        if self._effective_gpu_available(node_id) + 1e-6 < task.gpu_demand:
            return False
        return True

    def _build_legal_action_mask(self, task: 'CPNTask', current_node: int, candidates: List[int]):
        mask = np.ones(len(candidates), dtype=np.float32)

        for idx, node in enumerate(candidates):
            if node != current_node and task.visited_mask[node] > 0:
                mask[idx] = 0.0

        if self.enable_bandwidth_aware_routing:
            for idx, node in enumerate(candidates):
                if node != current_node and not self._link_is_available(current_node, node):
                    mask[idx] = 0.0
                if node != current_node and self.link_avail_bw[current_node, node] + 1e-6 < task.bandwidth_demand:
                    mask[idx] = 0.0

        for idx, node in enumerate(candidates):
            if node == current_node and not self._can_local_offload(task, current_node):
                mask[idx] = 0.0

        if mask.sum() <= 0.0 and self.enable_mask_prev_fallback and len(task.path) >= 2:
            prev_node = task.path[-2]
            if prev_node in candidates:
                prev_idx = candidates.index(prev_node)
                bw_ok = (
                    not self.enable_bandwidth_aware_routing
                    or (
                        self._link_is_available(current_node, prev_node)
                        and self.link_avail_bw[current_node, prev_node] + 1e-6 >= task.bandwidth_demand
                    )
                )
                if bw_ok:
                    mask[prev_idx] = 1.0

        # v11.0 Throat Protection moved to soft reward in v13.0
        # No more hard masking for CMT tasks here

        return torch.tensor(mask, dtype=torch.float32)

    def _build_candidate_edge_features(self, task: 'CPNTask', current_node: int, candidates: List[int]):
        start = time.time()
        self._ensure_static_feature_caches()
        feats = []
        max_cap = self._cached_max_cap
        max_delay = self._cached_max_delay
        max_compute = self._cached_max_compute
        hops_used = len(task.path) - 1
        hop_budget = int(getattr(self, 'current_max_hops_per_task', self.max_hops))
        remaining_hops_after_step = hop_budget - hops_used - 1

        local_radius = int(getattr(self, 'local_observation_radius', 0))
        visible = self._local_visible_nodes(current_node) if local_radius > 0 else None
        if local_radius <= 0:
            bfs_dist, _bfs_parent = self._cached_bfs_dist_for_step(task.min_compute, task.bandwidth_demand)

        for idx, cand in enumerate(candidates):
            if cand == current_node:
                can_offload = 1.0 if self._can_local_offload(task, current_node) else 0.0
                base_feat = [1.0, 0.0, can_offload]
            else:
                raw_avail_bw = 0.0 if not self._link_is_available(current_node, cand) else self.link_avail_bw[current_node, cand]
                avail_bw = float(raw_avail_bw / max_cap)
                delay = float(self.link_delay[current_node, cand] / max_delay)
                can_offload = 1.0 if self._can_local_offload(task, cand) else 0.0
                base_feat = [avail_bw, delay, can_offload]

            if self.candidate_feature_mode == 'basic':
                feats.append(base_feat)
                continue

            local_path = self._local_shortest_path(task, cand, visible) if visible is not None else None
            if visible is not None:
                dist = float(len(local_path) - 1) if local_path is not None else float('inf')
            elif self.enable_visited_aware_routing:
                _target, tail_path = self._bfs_path_to_feasible_compute_node_avoiding_visited(cand, task)
                dist = float(len(tail_path) - 1) if tail_path is not None else float('inf')
            else:
                # Use cached BFS distance (O(1) lookup instead of O(N) BFS)
                dist = float(bfs_dist[cand])
            finite_dist = dist if dist != float('inf') else float(self.node_num + self.max_hops)
            dist_norm = min(1.0, float(finite_dist) / float(max(1, self.node_num)))

            if visible is not None:
                if local_path is None:
                    completion_est = float('inf')
                else:
                    prefix = [current_node] if cand == current_node else [current_node, cand]
                    path = prefix + local_path[1:]
                    target = int(path[-1])
                    tx_delay = self._compute_tx_delay(task, path)
                    allocated = self._select_compute_allocation(task, target, tx_delay)
                    completion_est = tx_delay + self._compute_comp_delay(task, allocated)
            else:
                completion_est = self._estimate_completion_from_candidate(task, current_node, cand)
            if completion_est == float('inf'):
                completion_ratio = 2.0
                deadline_slack = -1.0
            else:
                deadline = max(float(task.deadline), 1e-6)
                completion_ratio = min(2.0, float(completion_est) / deadline)
                deadline_slack = max(-1.0, min(1.0, (deadline - float(completion_est)) / deadline))

            if cand == current_node:
                bottleneck_norm = 1.0
            else:
                raw_avail_bw = 0.0 if not self._link_is_available(current_node, cand) else self.link_avail_bw[current_node, cand]
                bottleneck_norm = float(raw_avail_bw / max_cap)

            compute_headroom = float(self.node_avail_compute[cand] / max_compute)
            feasible_hops = 1.0 if dist <= remaining_hops_after_step else 0.0
            feats.append(base_feat + [
                dist_norm,
                0.5 * (deadline_slack + 1.0),
                0.5 * completion_ratio,
                bottleneck_norm,
                compute_headroom,
                feasible_hops,
            ])

        out = torch.tensor(feats, dtype=torch.float32)
        self.runtime_profile['candidate_feature_time'] += time.time() - start
        return out


    def _build_obs(self, task: 'CPNTask', current_node: int):
        start = time.time()
        self.runtime_profile['build_obs_calls'] += 1
        candidates = self._build_candidate_nodes(current_node)
        legal = self._build_legal_action_mask(task, current_node, candidates)
        cand_edge_feat = self._build_candidate_edge_features(task, current_node, candidates)

        node_feats = self._build_node_features(task)
        edge_index = self.edge_index
        edge_attr = self._build_edge_features(task)
        if int(getattr(self, 'local_observation_radius', 0)) > 0:
            visible = self._local_visible_nodes(current_node)
            hidden = [node for node in range(self.node_num) if node not in visible]
            if hidden:
                node_feats[hidden] = 0.0
            keep = torch.tensor(
                [int(u) in visible and int(v) in visible for u, v in edge_index.t().tolist()],
                dtype=torch.bool,
            )
            edge_index = edge_index[:, keep]
            edge_attr = edge_attr[keep]

        obs = {
            'node_feats': node_feats,
            'edge_index': edge_index,
            'edge_attr': edge_attr,
            'task_feat': self._build_task_feature(task),
            'current_node': torch.tensor([current_node], dtype=torch.long),
            'visited_mask': torch.tensor(task.visited_mask, dtype=torch.float32),
            'legal_action_mask': legal,
            'candidate_nodes': torch.tensor(candidates, dtype=torch.long),
            'candidate_edge_feat': cand_edge_feat,
            'shortest_hop_dist': None if int(getattr(self, 'local_observation_radius', 0)) > 0 else self.shortest_hop_dist_tensor,
            'task_id': torch.tensor([task.task_id], dtype=torch.long),
        }
        self.runtime_profile['build_obs_time'] += time.time() - start
        return obs
