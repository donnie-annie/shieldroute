"""Resource management and routing utility mixin for CPNEnv."""
from __future__ import annotations

import heapq
import time
from collections import deque
from typing import List, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .cpn_types import CPNTask


class CPNResourcesMixin:
    """Mixin providing resource management, BFS, delay, and safety methods for CPNEnv."""

    # ---- BFS ----

    def _compute_bfs_dist_to_feasible(self, min_compute: float, min_bandwidth: float = 0.0):
        """Single multi-source reverse BFS from ALL feasible compute nodes.

        Returns dist[node] = min hop distance from node to nearest feasible
        compute node, and parent[node] for path reconstruction.
        This replaces O(D*N) per-candidate BFS with a single O(N) BFS.
        """
        dist = np.full(self.node_num, float('inf'), dtype=np.float64)
        parent = np.full(self.node_num, -1, dtype=np.int64)
        queue = deque()

        # Seed: all feasible compute nodes have distance 0
        for i in range(self.node_num):
            if self.is_compute_node[i] > 0 and self._node_is_available(i) and self.node_avail_compute[i] >= min_compute:
                dist[i] = 0.0
                queue.append(i)

        # Reverse BFS: expand outward from compute nodes
        bw_threshold = float(min_bandwidth) if self.enable_bandwidth_aware_routing else 0.0
        while queue:
            node = queue.popleft()
            next_dist = dist[node] + 1.0
            for nb in self.adj_list[node]:
                if not self._link_is_available(nb, node):
                    continue
                if bw_threshold > 0.0 and self.link_avail_bw[nb, node] + 1e-6 < bw_threshold:
                    continue
                if next_dist < dist[nb]:
                    dist[nb] = next_dist
                    parent[nb] = node
                    queue.append(nb)

        return dist, parent

    def _cached_bfs_dist_for_step(self, min_compute: float, min_bandwidth: float = 0.0):
        """Return cached multi-source BFS results for this task's min_compute.

        Cache is invalidated whenever min_compute changes (i.e., new task).
        """
        bw_key = float(min_bandwidth) if self.enable_bandwidth_aware_routing else 0.0
        cache_key = (float(min_compute), bw_key)
        if self._step_bfs_cache_key == cache_key and self._step_bfs_dist_cache is not None:
            self.runtime_profile['bfs_cache_hits'] += 1
            return self._step_bfs_dist_cache, self._step_bfs_path_cache
        self.runtime_profile['bfs_cache_misses'] += 1
        start = time.time()
        dist, parent = self._compute_bfs_dist_to_feasible(min_compute, bw_key)
        self.runtime_profile['bfs_compute_time'] += time.time() - start
        self._step_bfs_cache_key = cache_key
        self._step_bfs_dist_cache = dist
        self._step_bfs_path_cache = parent
        return dist, parent

    def _reconstruct_path_from_reverse_bfs(self, start_node: int, parent: np.ndarray):
        """Reconstruct path from start_node to nearest feasible compute node
        using the parent array from reverse BFS."""
        path = [start_node]
        cur = start_node
        while parent[cur] >= 0:
            cur = int(parent[cur])
            path.append(cur)
        return path

    def _invalidate_bfs_cache(self):
        """Call after resource state changes that could affect BFS results."""
        self._step_bfs_cache_key = None
        self._step_bfs_dist_cache = None
        self._step_bfs_path_cache = None

    def _bfs_distance_to_feasible_compute_node(self, start_node: int, min_compute: float, min_bandwidth: float = 0.0):
        """Returns hop distance from start_node to nearest feasible compute node.
        Uses cached multi-source BFS when available for O(1) lookup."""
        dist, _parent = self._cached_bfs_dist_for_step(min_compute, min_bandwidth)
        return float(dist[start_node])

    def _bfs_path_to_feasible_compute_node(self, start_node: int, min_compute: float, min_bandwidth: float = 0.0):
        dist, parent = self._cached_bfs_dist_for_step(min_compute, min_bandwidth)
        if not np.isfinite(dist[start_node]):
            return None, None
        path = self._reconstruct_path_from_reverse_bfs(start_node, parent)
        if not path:
            return None, None
        target = int(path[-1])
        if self.is_compute_node[target] <= 0 or self.node_avail_compute[target] < min_compute:
            return None, None
        return target, path

    def _bfs_path_to_feasible_compute_node_avoiding_visited(self, start_node: int, task: 'CPNTask'):
        if not self.enable_visited_aware_routing:
            return self._bfs_path_to_feasible_compute_node(
                start_node,
                task.min_compute,
                task.bandwidth_demand,
            )

        blocked = np.array(task.visited_mask, dtype=bool)
        blocked[start_node] = False
        parent = {int(start_node): None}
        queue = deque([int(start_node)])

        while queue:
            node = queue.popleft()
            if self.is_compute_node[node] > 0 and self._node_is_available(node) and self._can_local_offload(task, node):
                path = []
                cur = node
                while cur is not None:
                    path.append(cur)
                    cur = parent[cur]
                path.reverse()
                return node, path

            for nb in self.adj_list[node]:
                if nb in parent or blocked[nb]:
                    continue
                if (
                    self.enable_bandwidth_aware_routing
                    and (not self._link_is_available(node, nb) or self.link_avail_bw[node, nb] + 1e-6 < task.bandwidth_demand)
                ):
                    continue
                parent[nb] = node
                queue.append(nb)

        return None, None

    # ---- Delay computation ----

    def _compute_tx_delay(self, task: 'CPNTask', path: List[int]):
        if len(path) <= 1:
            return 0.0

        delays = 0.0
        bottleneck = 1e12
        for i in range(len(path) - 1):
            u = path[i]
            v = path[i + 1]
            delays += float(self.link_delay[u, v])
            bottleneck = min(bottleneck, float(max(self.link_avail_bw[u, v], 1e-6)))

        propagation_delay = self.link_delay_scale * delays
        # Demand-capped throughput
        requested_bw = float(max(task.bandwidth_demand, 1e-6))
        effective_bw = max(min(bottleneck, requested_bw), 1e-6)
        serialization_delay = self.bandwidth_delay_scale * (float(task.data_size) / effective_bw)
        tx_scale, _ = self._get_type_delay_scales(task.task_type)
        return tx_scale * (propagation_delay + serialization_delay)

    def _compute_comp_delay(self, task: 'CPNTask', allocated_compute: float):
        raw_comp_delay = float(task.compute_workload) / float(max(allocated_compute, 1e-6))
        _, comp_scale = self._get_type_delay_scales(task.task_type)
        return comp_scale * (self.computation_delay_scale * raw_comp_delay)

    # ---- Resource reservation ----

    def _reserve_resources(self, task: 'CPNTask', path: List[int], target_node: int, allocated_compute: float):
        from .cpn_types import ReservationRecord
        requested_bw = float(task.bandwidth_demand)
        requested_memory = float(task.memory_demand) if self.enable_multi_resource else 0.0
        requested_gpu = float(task.gpu_demand) if self.enable_multi_resource else 0.0

        link_records = []
        for i in range(len(path) - 1):
            u = path[i]
            v = path[i + 1]
            if not self._link_is_available(u, v) or self.link_avail_bw[u, v] < requested_bw:
                return False
            link_records.append((u, v, requested_bw))

        effective_compute_avail = self._effective_compute_available(target_node)
        if effective_compute_avail < allocated_compute:
            return False
        if self._effective_memory_available(target_node) + 1e-6 < requested_memory:
            return False
        if self._effective_gpu_available(target_node) + 1e-6 < requested_gpu:
            return False

        for u, v, bw in link_records:
            self.link_used_bw[u, v] += bw
            self.link_avail_bw[u, v] -= bw

        self.node_pending_compute[target_node] += allocated_compute
        self.node_avail_compute[target_node] = max(0.0, self.node_avail_compute[target_node] - allocated_compute)
        if self.enable_multi_resource:
            self.node_pending_memory[target_node] += requested_memory
            self.node_avail_memory[target_node] = max(0.0, self.node_avail_memory[target_node] - requested_memory)
            self.node_pending_gpu[target_node] += requested_gpu
            self.node_avail_gpu[target_node] = max(0.0, self.node_avail_gpu[target_node] - requested_gpu)
        if self.node_total_compute[target_node] > 0:
            total_busy = self.node_used_compute[target_node] + self.node_pending_compute[target_node]
            self.node_utilization[target_node] = total_busy / self.node_total_compute[target_node]

        self._invalidate_bfs_cache()  # resource state changed

        tx_end_time = self.current_time + task.tx_delay * self.task_duration_scale
        comp_end_time = tx_end_time + task.comp_delay * self.task_duration_scale

        link_release_record = ReservationRecord(
            finish_time=tx_end_time,
            priority=0,
            task_id=task.task_id,
            event_type='link_release',
            reserved_links=link_records,
            reserved_node=target_node,
            reserved_compute=allocated_compute,
            reserved_memory=requested_memory,
            reserved_gpu=requested_gpu,
        )
        compute_release_record = ReservationRecord(
            finish_time=comp_end_time,
            priority=1,
            task_id=task.task_id,
            event_type='compute_release',
            reserved_links=[],
            reserved_node=target_node,
            reserved_compute=allocated_compute,
            reserved_memory=requested_memory,
            reserved_gpu=requested_gpu,
        )
        heapq.heappush(self.active_task_heap, link_release_record)
        heapq.heappush(self.active_task_heap, compute_release_record)
        return True

    def _release_finished_tasks(self, now_time: float):
        while self.active_task_heap and self.active_task_heap[0].finish_time <= now_time:
            record = heapq.heappop(self.active_task_heap)

            if record.event_type == 'link_release':
                for u, v, bw in record.reserved_links:
                    self.link_used_bw[u, v] = max(0.0, self.link_used_bw[u, v] - bw)
                    self.link_avail_bw[u, v] = min(self.link_capacity[u, v], self.link_avail_bw[u, v] + bw)

                node = record.reserved_node
                if node >= 0 and record.reserved_compute > 0:
                    self.node_pending_compute[node] = max(0.0, self.node_pending_compute[node] - record.reserved_compute)
                    self.node_used_compute[node] += record.reserved_compute
                    if self.enable_multi_resource:
                        self.node_pending_memory[node] = max(0.0, self.node_pending_memory[node] - record.reserved_memory)
                        self.node_used_memory[node] += record.reserved_memory
                        self.node_pending_gpu[node] = max(0.0, self.node_pending_gpu[node] - record.reserved_gpu)
                        self.node_used_gpu[node] += record.reserved_gpu
                    if self.node_total_compute[node] > 0:
                        total_busy = self.node_used_compute[node] + self.node_pending_compute[node]
                        self.node_utilization[node] = total_busy / self.node_total_compute[node]

            elif record.event_type == 'compute_release':
                node = record.reserved_node
                if node >= 0:
                    self.node_used_compute[node] = max(0.0, self.node_used_compute[node] - record.reserved_compute)
                    self.node_avail_compute[node] = min(self.node_total_compute[node], self.node_avail_compute[node] + record.reserved_compute)
                    if self.enable_multi_resource:
                        self.node_used_memory[node] = max(0.0, self.node_used_memory[node] - record.reserved_memory)
                        self.node_avail_memory[node] = min(self.node_total_memory[node], self.node_avail_memory[node] + record.reserved_memory)
                        self.node_used_gpu[node] = max(0.0, self.node_used_gpu[node] - record.reserved_gpu)
                        self.node_avail_gpu[node] = min(self.node_total_gpu[node], self.node_avail_gpu[node] + record.reserved_gpu)
                    if self.node_total_compute[node] > 0:
                        total_busy = self.node_used_compute[node] + self.node_pending_compute[node]
                        self.node_utilization[node] = total_busy / self.node_total_compute[node]

    # ---- Resource helpers ----

    def _node_is_available(self, node_id: int):
        return not self.node_disabled[node_id]

    def _link_is_available(self, u: int, v: int):
        if self.link_disabled is not None and self.link_disabled[u, v]:
            return False
        return self.link_capacity[u, v] > 0

    def _effective_compute_available(self, node_id: int):
        if not self._node_is_available(node_id):
            return 0.0
        return float(
            self.node_total_compute[node_id]
            - self.node_used_compute[node_id]
            - self.node_pending_compute[node_id]
        )

    def _effective_memory_available(self, node_id: int):
        if not self.enable_multi_resource:
            return float('inf')
        if not self._node_is_available(node_id):
            return 0.0
        return float(
            self.node_total_memory[node_id]
            - self.node_used_memory[node_id]
            - self.node_pending_memory[node_id]
        )

    def _effective_gpu_available(self, node_id: int):
        if not self.enable_multi_resource:
            return float('inf')
        if not self._node_is_available(node_id):
            return 0.0
        return float(
            self.node_total_gpu[node_id]
            - self.node_used_gpu[node_id]
            - self.node_pending_gpu[node_id]
        )

    def _path_has_reservable_bandwidth(self, path: List[int], bandwidth_demand: float):
        if not self.enable_bandwidth_aware_routing:
            return True
        for i in range(len(path) - 1):
            u = path[i]
            v = path[i + 1]
            if not self._link_is_available(u, v):
                return False
            if self.link_avail_bw[u, v] + 1e-6 < bandwidth_demand:
                return False
        return True

    def _select_compute_allocation(self, task: 'CPNTask', target_node: int, tx_delay: float):
        min_compute = float(task.min_compute)
        if not self.enable_adaptive_compute_allocation:
            return min_compute

        effective_available = self._effective_compute_available(target_node)
        if effective_available <= min_compute:
            return min_compute

        target_deadline = float(task.deadline) * max(0.0, 1.0 - self.adaptive_compute_deadline_margin)
        remaining_compute_time = target_deadline - float(tx_delay)
        if remaining_compute_time <= 1e-6:
            return min_compute

        _tx_scale, comp_scale = self._get_type_delay_scales(task.task_type)
        needed_compute = (
            comp_scale
            * self.computation_delay_scale
            * float(task.compute_workload)
            / remaining_compute_time
        )
        max_factor = self.adaptive_compute_max_factor
        if max_factor > 0.0:
            needed_compute = min(float(needed_compute), min_compute * max_factor)

        allocated = max(min_compute, float(needed_compute))
        return min(effective_available, allocated)

    def _check_task_feasibility(self, task: 'CPNTask'):
        """Calculates if the task is physically possible under zero-congestion shortest-path conditions."""
        target, path = self._bfs_path_to_feasible_compute_node(
            task.src,
            task.min_compute,
            task.bandwidth_demand,
        )
        if path is None:
            return False
        if not self._path_has_reservable_bandwidth(path, task.bandwidth_demand):
            return False
        tx_delay = self._compute_tx_delay(task, path)
        allocated_compute = self._select_compute_allocation(task, target, tx_delay)
        comp_delay = self._compute_comp_delay(task, allocated_compute)
        ideal_total = tx_delay + comp_delay
        return ideal_total <= task.deadline

    # ---- Safety evaluation ----

    def _estimate_completion_from_candidate(self, task: 'CPNTask', current_node: int, cand: int):
        start = time.time()
        self.runtime_profile['completion_estimate_calls'] += 1
        try:
            if cand == current_node:
                if not self._can_local_offload(task, current_node):
                    return float('inf')
                full_path = list(task.path)
                if not self._path_has_reservable_bandwidth(full_path, task.bandwidth_demand):
                    return float('inf')
                tx_delay = self._compute_tx_delay(task, full_path)
                alloc_compute = self._select_compute_allocation(task, current_node, tx_delay)
                return tx_delay + self._compute_comp_delay(task, alloc_compute)

            prefix_path = list(task.path)
            prefix_path.append(cand)
            if not self._path_has_reservable_bandwidth(prefix_path, task.bandwidth_demand):
                return float('inf')

            if self.is_compute_node[cand] > 0 and self.node_avail_compute[cand] >= task.min_compute:
                tx_delay = self._compute_tx_delay(task, prefix_path)
                alloc_compute = self._select_compute_allocation(task, cand, tx_delay)
                return tx_delay + self._compute_comp_delay(task, alloc_compute)

            target, tail_path = self._bfs_path_to_feasible_compute_node_avoiding_visited(cand, task)
            if tail_path is None:
                return float('inf')

            full_path = prefix_path + tail_path[1:]
            if not self._path_has_reservable_bandwidth(full_path, task.bandwidth_demand):
                return float('inf')
            tx_delay = self._compute_tx_delay(task, full_path)
            alloc_compute = self._select_compute_allocation(task, target, tx_delay)
            return tx_delay + self._compute_comp_delay(task, alloc_compute)
        finally:
            self.runtime_profile['completion_estimate_time'] += time.time() - start

    def _candidate_safety_key(self, task: 'CPNTask', current_node: int, cand: int, remaining_hops_after_step: int):
        _target, tail_path = self._bfs_path_to_feasible_compute_node_avoiding_visited(cand, task)
        dist = float(len(tail_path) - 1) if tail_path is not None else float('inf')
        raw_dist = self._bfs_distance_to_feasible_compute_node(
            cand,
            task.min_compute,
            task.bandwidth_demand,
        )
        feasible_in_budget = 1 if dist <= remaining_hops_after_step + self.risk_fallback_hop_margin else 0
        completion_est = self._estimate_completion_from_candidate(task, current_node, cand)
        deadline_ok = 1 if completion_est <= task.deadline * (1.0 + self.deadline_budget_margin) else 0
        is_compute = 1 if self.is_compute_node[cand] > 0 else 0
        avail_compute = float(self.node_avail_compute[cand])
        if cand == current_node:
            link_headroom = 1e12
            link_delay = 0.0
        else:
            link_headroom = float(self.link_avail_bw[current_node, cand] - task.bandwidth_demand)
            link_delay = float(self.link_delay[current_node, cand])

        sort_dist = dist if dist != float('inf') else 1e9
        sort_raw_dist = raw_dist if raw_dist != float('inf') else 1e9
        sort_completion = completion_est if completion_est != float('inf') else 1e12
        return (
            deadline_ok,
            feasible_in_budget,
            -sort_completion,
            -sort_raw_dist,
            link_headroom,
            -sort_dist,
            is_compute,
            avail_compute,
            -link_delay,
        )

    def _select_safer_candidate(self, task: 'CPNTask', current_node: int, candidates: List[int], legal_mask, selected_node: int):
        legal_candidates = [c for c, m in zip(candidates, legal_mask) if m > 0]
        if not legal_candidates:
            return selected_node

        hops_used = len(task.path) - 1
        hop_budget = int(getattr(self, 'current_max_hops_per_task', self.max_hops))
        remaining_hops_after_step = hop_budget - hops_used - 1

        _selected_target, selected_tail_path = self._bfs_path_to_feasible_compute_node_avoiding_visited(selected_node, task)
        selected_dist = float(len(selected_tail_path) - 1) if selected_tail_path is not None else float('inf')
        selected_completion_est = self._estimate_completion_from_candidate(task, current_node, selected_node)
        selected_deadline_ok = selected_completion_est <= task.deadline * (1.0 + self.deadline_budget_margin)
        selected_risky = (
            selected_dist == float('inf')
            or selected_dist > remaining_hops_after_step + self.risk_fallback_hop_margin
            or (self.enable_policy_deadline_budget and not selected_deadline_ok)
        )
        if not selected_risky:
            return selected_node

        best = selected_node
        best_key = None
        for cand in legal_candidates:
            key = self._candidate_safety_key(task, current_node, cand, remaining_hops_after_step)
            if best_key is None or key > best_key:
                best_key = key
                best = cand

        return best

    def _try_emergency_neighbor_offload(self, task: 'CPNTask', current_node: int, candidates: List[int]):
        best_node = -1
        best_score = -1e18
        for node in candidates:
            if node == current_node:
                continue
            if self.is_compute_node[node] <= 0:
                continue
            if self.node_avail_compute[node] < task.min_compute:
                continue

            score = float(self.node_avail_compute[node])
            if score > best_score:
                best_score = score
                best_node = node

        if best_node < 0:
            return False

        emergency_path = list(task.path)
        emergency_path.append(best_node)
        tx_delay = self._compute_tx_delay(task, emergency_path)
        allocated_compute = self._select_compute_allocation(task, best_node, tx_delay)
        comp_delay = self._compute_comp_delay(task, allocated_compute)
        completion_time = tx_delay + comp_delay

        if completion_time > task.deadline:
            return False

        reserve_ok = self._reserve_resources(task, emergency_path, best_node, allocated_compute)
        if not reserve_ok:
            return False

        task.path = emergency_path
        task.tx_delay = tx_delay
        task.comp_delay = comp_delay
        task.completion_time = completion_time
        task.success = True
        task.fail_reason = ''
        task.selected_compute_node = best_node
        task.allocated_compute = allocated_compute
        task.finish_time = self.current_time + completion_time * self.task_duration_scale
        return True
