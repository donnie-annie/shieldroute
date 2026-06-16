"""Baseline routing strategy mixin for CPNEnv."""
from __future__ import annotations

import heapq
from collections import deque
from typing import List, TYPE_CHECKING, Tuple

import numpy as np

if TYPE_CHECKING:
    from .cpn_types import CPNTask

_GLOBAL_STATIC_KSP_GRAPH_CACHE = {}
_GLOBAL_STATIC_KSP_PATH_CACHE = {}
_GLOBAL_STATIC_DELAY_DIST_CACHE = {}


class CPNBaselinesMixin:
    """Mixin providing baseline/benchmark routing strategies for CPNEnv."""

    def _benchmark_next_node(self, task: 'CPNTask', candidates: List[int], legal_mask: List[float]):
        if not candidates:
            return None

        legal_candidates = [c for c, m in zip(candidates, legal_mask) if m > 0]
        if not legal_candidates:
            return None

        if self.benchmark_mode == 'random_node':
            return self.policy_rng.choice(legal_candidates)

        if self.benchmark_mode == 'greedy_sp':
            next_hop = self._sp_next_node(task, legal_candidates)
            return next_hop if next_hop is not None else self.policy_rng.choice(legal_candidates)

        if self.benchmark_mode == 'greedy_safe':
            hops_used = len(task.path) - 1
            hop_budget = int(getattr(self, 'current_max_hops_per_task', self.max_hops))
            remaining_hops_after_step = hop_budget - hops_used - 1
            best = None
            best_key = None
            for cand in legal_candidates:
                key = self._candidate_safety_key(task, self.current_node, cand, remaining_hops_after_step)
                if best_key is None or key > best_key:
                    best_key = key
                    best = cand
            return best if best is not None else self.policy_rng.choice(legal_candidates)

        if self.benchmark_mode in ('greedy_wp', 'wp_node'):
            next_hop = self._widest_path_next_node(task, legal_candidates)
            return next_hop if next_hop is not None else self.policy_rng.choice(legal_candidates)

        if self.benchmark_mode in ('greedy_ksp', 'ksp'):
            next_hop = self._ksp_oracle_next_node(task, legal_candidates)
            return next_hop if next_hop is not None else self.policy_rng.choice(legal_candidates)

        if self.benchmark_mode == 'lag':
            next_hop = self._lag_next_node(task, legal_candidates)
            return next_hop if next_hop is not None else self.policy_rng.choice(legal_candidates)

        if self.benchmark_mode == 'gemorl_offloading':
            next_hop = self._gemorl_offloading_next_node(task, legal_candidates)
            return next_hop if next_hop is not None else self.policy_rng.choice(legal_candidates)

        if self.benchmark_mode == 'car_drl':
            next_hop = self._horizon_oracle_next_node(task, legal_candidates)
            return next_hop if next_hop is not None else self.policy_rng.choice(legal_candidates)

        if self.benchmark_mode == 'greedy_balanced':
            next_hop = self._balanced_oracle_next_node(task, legal_candidates)
            return next_hop if next_hop is not None else self.policy_rng.choice(legal_candidates)

        if self.benchmark_mode == 'greedy_horizon':
            next_hop = self._horizon_oracle_next_node(task, legal_candidates)
            return next_hop if next_hop is not None else self.policy_rng.choice(legal_candidates)

        if self.benchmark_mode == 'milp_oracle':
            next_hop = self._milp_oracle_next_node(task, legal_candidates)
            if next_hop is None:
                next_hop = self._ksp_oracle_next_node(task, legal_candidates)
            return next_hop if next_hop is not None else self.policy_rng.choice(legal_candidates)

        # Fallback to random if mode not matched
        return self.policy_rng.choice(legal_candidates)

    def _candidate_target_nodes(self, task: 'CPNTask'):
        return [
            node for node in range(self.node_num)
            if self.is_compute_node[node] > 0
            and self._node_is_available(node)
            and self.node_avail_compute[node] >= task.min_compute
            and self._effective_memory_available(node) + 1e-6 >= task.memory_demand
            and self._effective_gpu_available(node) + 1e-6 >= task.gpu_demand
        ]

    def _next_hop_from_path(self, path: List[int], legal_candidates: List[int]):
        legal_set = set(legal_candidates)
        if len(path) == 1:
            return self.current_node if self.current_node in legal_set else None
        next_hop = int(path[1])
        return next_hop if next_hop in legal_set else None

    def _sp_next_node(self, task: 'CPNTask', legal_candidates: List[int]):
        """Choose the feasible destination reached by the minimum-delay path."""
        best = None
        visible = self._local_visible_nodes(self.current_node) if int(getattr(self, 'local_observation_radius', 0)) > 0 else None
        targets = [node for node in self._candidate_target_nodes(task) if visible is None or node in visible]
        for target in targets:
            path = self._best_path_by_dijkstra(task, int(target), allowed_nodes=visible)
            if path is None or self._score_complete_path(task, path) is None:
                continue
            tx_delay = float(self._compute_tx_delay(task, path))
            score = (tx_delay, len(path) - 1, int(target), path)
            if best is None or score < best:
                best = score
        return None if best is None else self._next_hop_from_path(best[-1], legal_candidates)

    def _widest_path_to_target(self, task: 'CPNTask', target: int, allowed_nodes=None):
        """Return a max-min residual-bandwidth path, breaking ties by delay."""
        target = int(target)
        blocked = set()
        if self.enable_visited_aware_routing:
            blocked = {idx for idx, seen in enumerate(task.visited_mask) if seen > 0 and idx != self.current_node}
        if target in blocked:
            return None

        best = {self.current_node: (float('inf'), 0.0)}
        parent = {self.current_node: None}
        heap = [(-float('inf'), 0.0, self.current_node)]
        while heap:
            neg_bottleneck, delay, node = heapq.heappop(heap)
            bottleneck = -neg_bottleneck
            if (bottleneck, delay) != best.get(node):
                continue
            if node == target:
                break
            for nb in self.adj_list[node]:
                if (allowed_nodes is not None and nb not in allowed_nodes) or nb in blocked or not self._link_is_available(node, nb):
                    continue
                residual = float(self.link_avail_bw[node, nb])
                if residual + 1e-6 < task.bandwidth_demand:
                    continue
                candidate = (
                    min(bottleneck, residual),
                    delay + float(self.link_delay[node, nb]),
                )
                previous = best.get(nb)
                if previous is None or candidate[0] > previous[0] + 1e-12 or (
                    abs(candidate[0] - previous[0]) <= 1e-12 and candidate[1] < previous[1]
                ):
                    best[nb] = candidate
                    parent[nb] = node
                    heapq.heappush(heap, (-candidate[0], candidate[1], nb))
        if target not in parent:
            return None
        path = []
        current = target
        while current is not None:
            path.append(current)
            current = parent[current]
        return list(reversed(path))

    def _widest_path_next_node(self, task: 'CPNTask', legal_candidates: List[int]):
        best = None
        visible = self._local_visible_nodes(self.current_node) if int(getattr(self, 'local_observation_radius', 0)) > 0 else None
        targets = [node for node in self._candidate_target_nodes(task) if visible is None or node in visible]
        for target in targets:
            path = self._widest_path_to_target(task, int(target), allowed_nodes=visible)
            if path is None or self._score_complete_path(task, path) is None:
                continue
            bottleneck = min(
                (float(self.link_avail_bw[path[i], path[i + 1]]) for i in range(len(path) - 1)),
                default=float('inf'),
            )
            tx_delay = float(self._compute_tx_delay(task, path))
            score = (-bottleneck, tx_delay, len(path) - 1, int(target), path)
            if best is None or score < best:
                best = score
        return None if best is None else self._next_hop_from_path(best[-1], legal_candidates)

    def _path_is_actionable(self, task: 'CPNTask', path: List[int]):
        if not path or path[0] != self.current_node:
            return False
        if len(path) >= 2 and path[1] not in self.adj_list[self.current_node]:
            return False
        blocked = set()
        if self.enable_visited_aware_routing:
            blocked = {idx for idx, seen in enumerate(task.visited_mask) if seen > 0 and idx != self.current_node}
        if any(node in blocked for node in path[1:]):
            return False
        if len(path) - 1 > int(getattr(self, 'current_max_hops_per_task', self.max_hops)) - (len(task.path) - 1):
            return False
        return self._path_has_reservable_bandwidth(path, task.bandwidth_demand)

    def _score_complete_path(self, task: 'CPNTask', path: List[int]):
        if not self._path_is_actionable(task, path):
            return None
        target = int(path[-1])
        if self.is_compute_node[target] <= 0 or self.node_avail_compute[target] < task.min_compute:
            return None
        if self._effective_memory_available(target) + 1e-6 < task.memory_demand:
            return None
        if self._effective_gpu_available(target) + 1e-6 < task.gpu_demand:
            return None
        tx_delay = self._compute_tx_delay(task, path)
        allocated_compute = self._select_compute_allocation(task, target, tx_delay)
        if self._effective_compute_available(target) + 1e-6 < allocated_compute:
            return None
        comp_delay = self._compute_comp_delay(task, allocated_compute)
        completion = tx_delay + comp_delay
        if completion > task.deadline * (1.0 + self.deadline_budget_margin):
            return None
        bottleneck = 1e12
        for i in range(len(path) - 1):
            bottleneck = min(bottleneck, float(self.link_avail_bw[path[i], path[i + 1]]))
        return (
            float(completion),
            int(len(path) - 1),
            -float(bottleneck),
            -float(self.node_avail_compute[target]),
            path,
        )

    def _score_complete_path_balanced(self, task: 'CPNTask', path: List[int]):
        base_score = self._score_complete_path(task, path)
        if base_score is None:
            return None

        completion, hops, _neg_bottleneck, _neg_avail_compute, path = base_score
        target = int(path[-1])
        tx_delay = self._compute_tx_delay(task, path)
        allocated_compute = self._select_compute_allocation(task, target, tx_delay)
        total_compute = float(max(self.node_total_compute[target], 1e-6))
        current_busy = float(self.node_used_compute[target] + self.node_pending_compute[target])
        node_after_util = min(1.0, max(0.0, (current_busy + allocated_compute) / total_compute))

        after_link_utils = []
        for i in range(len(path) - 1):
            u = int(path[i])
            v = int(path[i + 1])
            capacity = float(max(self.link_capacity[u, v], 1e-6))
            after_avail = max(0.0, float(self.link_avail_bw[u, v]) - float(task.bandwidth_demand))
            after_link_utils.append(min(1.0, max(0.0, 1.0 - after_avail / capacity)))

        max_after_link_util = max(after_link_utils) if after_link_utils else 0.0
        avg_after_link_util = float(np.mean(after_link_utils)) if after_link_utils else 0.0
        deadline_ratio = float(completion) / max(float(task.deadline), 1e-6)
        hop_budget = max(1, int(getattr(self, 'current_max_hops_per_task', self.max_hops)))
        hop_ratio = float(hops) / float(hop_budget)
        weighted_score = (
            self.balanced_path_deadline_weight * deadline_ratio
            + self.balanced_path_node_util_weight * node_after_util
            + self.balanced_path_max_link_util_weight * max_after_link_util
            + self.balanced_path_avg_link_util_weight * avg_after_link_util
            + self.balanced_path_hop_weight * hop_ratio
        )
        return (
            float(weighted_score),
            float(deadline_ratio),
            float(node_after_util),
            float(max_after_link_util),
            float(avg_after_link_util),
            float(hop_ratio),
            float(completion),
            int(hops),
            path,
        )

    def _path_backlog_pressure(self, path: List[int], target: int, horizon: float):
        horizon = max(float(horizon), 1e-6)
        target_pressure = 0.0
        path_pressure = 0.0
        path_links = {(int(path[i]), int(path[i + 1])) for i in range(len(path) - 1)}
        for record in self.active_task_heap:
            remaining = max(0.0, float(record.finish_time) - float(self.current_time))
            if remaining <= 0.0:
                continue
            if record.event_type == 'compute_release' and int(record.reserved_node) == int(target):
                total_compute = float(max(self.node_total_compute[target], 1e-6))
                target_pressure += (remaining / horizon) * (float(record.reserved_compute) / total_compute)
            elif record.event_type == 'link_release':
                for u, v, bw in record.reserved_links:
                    link = (int(u), int(v))
                    if link not in path_links:
                        continue
                    capacity = float(max(self.link_capacity[u, v], 1e-6))
                    path_pressure += (remaining / horizon) * (float(bw) / capacity)
        return float(target_pressure), float(path_pressure / max(1, len(path_links)))

    def _score_complete_path_horizon(self, task: 'CPNTask', path: List[int]):
        base_score = self._score_complete_path(task, path)
        if base_score is None:
            return None

        completion, hops, _neg_bottleneck, _neg_avail_compute, path = base_score
        target = int(path[-1])
        tx_delay = self._compute_tx_delay(task, path)
        allocated_compute = self._select_compute_allocation(task, target, tx_delay)
        comp_delay = self._compute_comp_delay(task, allocated_compute)

        total_compute = float(max(self.node_total_compute[target], 1e-6))
        current_busy = float(self.node_used_compute[target] + self.node_pending_compute[target])
        node_after_util = min(1.0, max(0.0, (current_busy + allocated_compute) / total_compute))

        resource_horizon = max(float(task.deadline) * float(self.task_duration_scale), 1e-6)
        compute_footprint = (
            (allocated_compute / total_compute)
            * (float(tx_delay + comp_delay) * float(self.task_duration_scale) / resource_horizon)
        )
        after_link_utils = []
        link_footprint = 0.0
        for i in range(len(path) - 1):
            u = int(path[i])
            v = int(path[i + 1])
            capacity = float(max(self.link_capacity[u, v], 1e-6))
            after_avail = max(0.0, float(self.link_avail_bw[u, v]) - float(task.bandwidth_demand))
            after_link_utils.append(min(1.0, max(0.0, 1.0 - after_avail / capacity)))
            link_footprint += (
                (float(task.bandwidth_demand) / capacity)
                * (float(tx_delay) * float(self.task_duration_scale) / resource_horizon)
            )
        link_footprint /= max(1, len(path) - 1)

        max_after_link_util = max(after_link_utils) if after_link_utils else 0.0
        deadline_ratio = float(completion) / max(float(task.deadline), 1e-6)
        hop_budget = max(1, int(getattr(self, 'current_max_hops_per_task', self.max_hops)))
        hop_ratio = float(hops) / float(hop_budget)
        target_backlog, path_backlog = self._path_backlog_pressure(path, target, resource_horizon)
        footprint = float(compute_footprint + link_footprint)
        backlog = float(target_backlog + path_backlog)
        weighted_score = (
            self.horizon_path_deadline_weight * deadline_ratio
            + self.horizon_path_node_util_weight * node_after_util
            + self.horizon_path_max_link_util_weight * max_after_link_util
            + self.horizon_path_hop_weight * hop_ratio
            + self.horizon_path_footprint_weight * footprint
            + self.horizon_path_backlog_weight * backlog
        )
        return (
            float(weighted_score),
            float(deadline_ratio),
            float(footprint),
            float(backlog),
            float(node_after_util),
            float(max_after_link_util),
            float(hop_ratio),
            float(completion),
            int(hops),
            path,
        )

    def _score_complete_path_lag(self, task: 'CPNTask', path: List[int]):
        base_score = self._score_complete_path(task, path)
        if base_score is None:
            return None

        completion, hops, _neg_bottleneck, _neg_avail_compute, path = base_score
        target = int(path[-1])
        tx_delay = self._compute_tx_delay(task, path)
        allocated_compute = self._select_compute_allocation(task, target, tx_delay)
        total_compute = float(max(self.node_total_compute[target], 1e-6))
        residual_after = max(0.0, float(self._effective_compute_available(target)) - float(allocated_compute))
        residual_ratio = residual_after / total_compute
        return (
            -float(residual_ratio),
            float(completion),
            int(hops),
            path,
        )

    def _score_complete_path_gemorl_offloading(self, task: 'CPNTask', path: List[int]):
        base_score = self._score_complete_path(task, path)
        if base_score is None:
            return None

        completion, hops, neg_bottleneck, _neg_avail_compute, path = base_score
        target = int(path[-1])
        tx_delay = self._compute_tx_delay(task, path)
        allocated_compute = self._select_compute_allocation(task, target, tx_delay)
        total_compute = float(max(self.node_total_compute[target], 1e-6))
        current_busy = float(self.node_used_compute[target] + self.node_pending_compute[target])
        node_after_util = min(1.0, max(0.0, (current_busy + allocated_compute) / total_compute))
        bottleneck = max(1e-6, -float(neg_bottleneck))
        bandwidth_pressure = min(1.0, float(task.bandwidth_demand) / bottleneck)
        deadline_ratio = float(completion) / max(float(task.deadline), 1e-6)
        hop_budget = max(1, int(getattr(self, 'current_max_hops_per_task', self.max_hops)))
        hop_ratio = float(hops) / float(hop_budget)
        multi_objective_score = (
            1.2 * deadline_ratio
            + 1.0 * node_after_util
            + 0.8 * bandwidth_pressure
            + 0.2 * hop_ratio
        )
        return (
            float(multi_objective_score),
            float(deadline_ratio),
            float(node_after_util),
            float(bandwidth_pressure),
            int(hops),
            path,
        )

    def _best_path_by_dijkstra(self, task: 'CPNTask', target: int, allowed_nodes=None):
        blocked = set()
        if self.enable_visited_aware_routing:
            blocked = {idx for idx, seen in enumerate(task.visited_mask) if seen > 0 and idx != self.current_node}
        if target in blocked:
            return None
        parent = {self.current_node: None}
        dist = {self.current_node: 0.0}
        heap = [(0.0, self.current_node)]
        while heap:
            cost, node = heapq.heappop(heap)
            if cost > dist.get(node, float('inf')) + 1e-12:
                continue
            if node == target:
                break
            for nb in self.adj_list[node]:
                if allowed_nodes is not None and nb not in allowed_nodes:
                    continue
                if nb in blocked:
                    continue
                if self.enable_bandwidth_aware_routing and (
                    not self._link_is_available(node, nb)
                    or self.link_avail_bw[node, nb] + 1e-6 < task.bandwidth_demand
                ):
                    continue
                edge_cost = float(self.link_delay[node, nb]) + 1e-6
                new_cost = cost + edge_cost
                if new_cost < dist.get(nb, float('inf')):
                    dist[nb] = new_cost
                    parent[nb] = node
                    heapq.heappush(heap, (new_cost, nb))
        if target not in parent:
            return None
        path = []
        cur = target
        while cur is not None:
            path.append(cur)
            cur = parent[cur]
        path.reverse()
        return path

    def _static_best_path_by_dijkstra(self, source: int, target: int):
        source = int(source)
        target = int(target)
        parent = {source: None}
        dist = {source: 0.0}
        heap = [(0.0, source)]
        while heap:
            cost, node = heapq.heappop(heap)
            if cost > dist.get(node, float('inf')) + 1e-12:
                continue
            if node == target:
                break
            for nb in self.adj_list[node]:
                edge_cost = float(self.link_delay[node, nb]) + 1e-6
                new_cost = cost + edge_cost
                if new_cost < dist.get(nb, float('inf')):
                    dist[nb] = new_cost
                    parent[nb] = node
                    heapq.heappush(heap, (new_cost, nb))
        if target not in parent:
            return None
        path = []
        cur = target
        while cur is not None:
            path.append(cur)
            cur = parent[cur]
        path.reverse()
        return path

    def _static_ksp_topology_key(self):
        return (
            str(getattr(self, 'topo_name', 'unknown')),
            int(getattr(self, 'node_num', 0)),
            int(getattr(self, 'edge_num', 0)),
        )

    def _static_ksp_graph(self):
        cache_key = self._static_ksp_topology_key()
        graph = _GLOBAL_STATIC_KSP_GRAPH_CACHE.get(cache_key)
        if graph is not None:
            return graph

        try:
            import networkx as nx
        except Exception:
            return None

        graph = nx.DiGraph()
        graph.add_nodes_from(range(self.node_num))
        for u in range(self.node_num):
            for v in self.adj_list[u]:
                graph.add_edge(u, v, weight=float(self.link_delay[u, v]) + 1e-6)
        _GLOBAL_STATIC_KSP_GRAPH_CACHE[cache_key] = graph
        return graph

    def _static_delay_distances(self, source: int):
        source = int(source)
        cache_key = (*self._static_ksp_topology_key(), source)
        if cache_key in _GLOBAL_STATIC_DELAY_DIST_CACHE:
            return _GLOBAL_STATIC_DELAY_DIST_CACHE[cache_key]

        dist = {source: 0.0}
        heap = [(0.0, source)]
        while heap:
            cost, node = heapq.heappop(heap)
            if cost > dist.get(node, float('inf')) + 1e-12:
                continue
            for nb in self.adj_list[node]:
                edge_cost = float(self.link_delay[node, nb]) + 1e-6
                new_cost = cost + edge_cost
                if new_cost < dist.get(nb, float('inf')):
                    dist[nb] = new_cost
                    heapq.heappush(heap, (new_cost, nb))

        _GLOBAL_STATIC_DELAY_DIST_CACHE[cache_key] = dist
        return dist

    def _rank_ksp_candidate_targets(self, targets: List[int]):
        target_limit = int(getattr(self, 'ksp_candidate_target_limit', 0))
        if target_limit <= 0 or len(targets) <= target_limit:
            return targets

        dist = self._static_delay_distances(self.current_node)
        return sorted(
            targets,
            key=lambda node: (
                float(dist.get(int(node), float('inf'))),
                -float(self._effective_compute_available(int(node))),
                int(node),
            ),
        )[:target_limit]

    def _static_ksp_paths(self, source: int, target: int) -> List[Tuple[int, ...]]:
        source = int(source)
        target = int(target)
        k_paths = max(1, int(self.ksp_num_paths))
        if source == target:
            return [(source,)]

        cache_key = (*self._static_ksp_topology_key(), source, target, k_paths)
        if cache_key in _GLOBAL_STATIC_KSP_PATH_CACHE:
            return _GLOBAL_STATIC_KSP_PATH_CACHE[cache_key]

        paths: List[Tuple[int, ...]] = []
        graph = self._static_ksp_graph()
        if graph is not None:
            try:
                import networkx as nx

                for idx, path in enumerate(nx.shortest_simple_paths(graph, source, target, weight='weight')):
                    if idx >= k_paths:
                        break
                    paths.append(tuple(int(node) for node in path))
            except Exception:
                paths = []

        if not paths:
            path = self._static_best_path_by_dijkstra(source, target)
            if path is not None:
                paths = [tuple(int(node) for node in path)]

        _GLOBAL_STATIC_KSP_PATH_CACHE[cache_key] = paths
        return paths

    def _iter_ksp_candidate_paths(self, task: 'CPNTask'):
        targets = self._rank_ksp_candidate_targets(list(self._candidate_target_nodes(task)))
        for target in targets:
            for path in self._static_ksp_paths(self.current_node, target):
                yield list(path)

    def _score_based_ksp_next_node(self, task: 'CPNTask', legal_candidates: List[int], scorer):
        best_score = None
        legal_set = set(legal_candidates)
        radius = int(getattr(self, 'local_observation_radius', 0))
        if radius > 0:
            visible = self._local_visible_nodes(self.current_node)
            paths = (
                self._best_path_by_dijkstra(task, int(target), allowed_nodes=visible)
                for target in self._candidate_target_nodes(task)
                if target in visible
            )
        else:
            paths = self._iter_ksp_candidate_paths(task)
        for path in paths:
            if path is None:
                continue
            score = scorer(task, path)
            if score is None:
                continue
            if best_score is None or score < best_score:
                best_score = score

        if best_score is None:
            return None
        path = best_score[-1]
        if len(path) == 1:
            return self.current_node if self.current_node in legal_set else None
        next_hop = int(path[1])
        return next_hop if next_hop in legal_set else None

    def _lag_next_node(self, task: 'CPNTask', legal_candidates: List[int]):
        """Select the destination by residual compute, then use its shortest path."""
        best = None
        visible = self._local_visible_nodes(self.current_node) if int(getattr(self, 'local_observation_radius', 0)) > 0 else None
        targets = [node for node in self._candidate_target_nodes(task) if visible is None or node in visible]
        for target in targets:
            path = self._best_path_by_dijkstra(task, int(target), allowed_nodes=visible)
            if path is None or self._score_complete_path(task, path) is None:
                continue
            total = float(max(self.node_total_compute[target], 1e-6))
            residual_ratio = float(self._effective_compute_available(target)) / total
            tx_delay = float(self._compute_tx_delay(task, path))
            score = (-residual_ratio, tx_delay, len(path) - 1, int(target), path)
            if best is None or score < best:
                best = score
        return None if best is None else self._next_hop_from_path(best[-1], legal_candidates)

    def _gemorl_offloading_next_node(self, task: 'CPNTask', legal_candidates: List[int]):
        return self._score_based_ksp_next_node(
            task,
            legal_candidates,
            self._score_complete_path_gemorl_offloading,
        )

    def _ksp_oracle_next_node(self, task: 'CPNTask', legal_candidates: List[int]):
        return self._score_based_ksp_next_node(task, legal_candidates, self._score_complete_path)

    def _balanced_oracle_next_node(self, task: 'CPNTask', legal_candidates: List[int]):
        return self._score_based_ksp_next_node(task, legal_candidates, self._score_complete_path_balanced)

    def _horizon_oracle_next_node(self, task: 'CPNTask', legal_candidates: List[int]):
        return self._score_based_ksp_next_node(task, legal_candidates, self._score_complete_path_horizon)

    def _milp_path_to_target(self, task: 'CPNTask', target: int):
        if self.node_num > self.milp_oracle_max_nodes:
            return None
        if target == self.current_node:
            return [self.current_node]
        try:
            from scipy.optimize import Bounds, LinearConstraint, milp
            from scipy.sparse import lil_matrix
        except Exception:
            return None

        blocked = set()
        if self.enable_visited_aware_routing:
            blocked = {idx for idx, seen in enumerate(task.visited_mask) if seen > 0 and idx != self.current_node}
        if target in blocked:
            return None

        edges = []
        costs = []
        for u in range(self.node_num):
            if u in blocked:
                continue
            for v in self.adj_list[u]:
                if v in blocked:
                    continue
                if self.enable_bandwidth_aware_routing and (
                    not self._link_is_available(u, v)
                    or self.link_avail_bw[u, v] + 1e-6 < task.bandwidth_demand
                ):
                    continue
                edges.append((u, v))
                costs.append(float(self.link_delay[u, v]) + 1e-6)

        if not edges:
            return None

        edge_count = len(edges)
        balance = np.zeros(self.node_num, dtype=np.float64)
        balance[self.current_node] = 1.0
        balance[target] = -1.0

        matrix = lil_matrix((self.node_num, edge_count), dtype=np.float64)
        for idx, (u, v) in enumerate(edges):
            matrix[u, idx] = 1.0
            matrix[v, idx] = -1.0

        result = milp(
            c=np.array(costs, dtype=np.float64),
            integrality=np.ones(edge_count, dtype=np.int32),
            bounds=Bounds(np.zeros(edge_count), np.ones(edge_count)),
            constraints=LinearConstraint(matrix.tocsr(), balance, balance),
            options={'time_limit': max(0.01, float(self.milp_oracle_time_limit)), 'disp': False},
        )
        if not result.success or result.x is None:
            return None

        selected = [edges[idx] for idx, value in enumerate(result.x) if value > 0.5]
        outgoing = {}
        for u, v in selected:
            outgoing.setdefault(u, []).append(v)

        path = [self.current_node]
        seen = {self.current_node}
        cur = self.current_node
        while cur != target:
            next_nodes = outgoing.get(cur, [])
            if not next_nodes:
                return None
            nxt = min(next_nodes, key=lambda node: float(self.link_delay[cur, node]))
            if nxt in seen:
                return None
            path.append(nxt)
            seen.add(nxt)
            cur = nxt
            if len(path) > self.node_num + 1:
                return None
        return path

    def _milp_oracle_next_node(self, task: 'CPNTask', legal_candidates: List[int]):
        best_score = None
        for target in self._candidate_target_nodes(task):
            path = self._milp_path_to_target(task, target)
            if path is None:
                continue
            score = self._score_complete_path(task, path)
            if score is None:
                continue
            if best_score is None or score < best_score:
                best_score = score
        if best_score is None:
            return None
        path = best_score[-1]
        if len(path) == 1:
            return self.current_node if self.current_node in legal_candidates else None
        next_hop = int(path[1])
        return next_hop if next_hop in legal_candidates else None
