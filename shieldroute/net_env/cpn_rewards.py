"""Reward computation mixin for CPNEnv."""
from __future__ import annotations

import numpy as np

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .cpn_types import CPNTask


class CPNRewardsMixin:
    """Mixin providing reward computation methods for CPNEnv."""

    def _compute_load_imbalance(self):
        compute_nodes = [i for i in range(self.node_num) if self.is_compute_node[i] > 0 and self.node_total_compute[i] > 0]
        if len(compute_nodes) <= 1:
            return 0.0
        utils = [float(self.node_utilization[i]) for i in compute_nodes]
        return float(np.std(utils))

    def _compute_local_reward(self, task: 'CPNTask', current_node: int, next_node: int):
        if current_node == next_node:
            return 0.0

        max_bw = float(np.max(self.link_capacity) + 1e-6)
        bw_utilization = 1.0 - float(self.link_avail_bw[current_node, next_node] / max_bw)

        max_compute = float(np.max(self.node_total_compute) + 1e-6)
        compute_utilization = 1.0 - float(self.node_avail_compute[next_node] / max_compute)

        if self.enable_task_weighted_local_reward:
            step_penalty = -float(self.local_step_penalty)
            congestion_penalty = -0.15 * float(task.localreward_weight_bandwidth) * bw_utilization
            compute_penalty = -0.20 * float(task.localreward_weight_compute) * compute_utilization
        else:
            if task.task_type == 'CIT':
                step_penalty = -0.05
                compute_penalty = -0.4 * compute_utilization
            elif task.task_type == 'HT':
                step_penalty = -0.08
                compute_penalty = -0.3 * compute_utilization
            else:  # CMT
                step_penalty = -0.1
                compute_penalty = 0.0
            congestion_penalty = -0.3 * bw_utilization

        progress_bonus = 0.0
        if self.enable_local_progress_reward and self.local_progress_weight > 0.0:
            before_dist = self._bfs_distance_to_feasible_compute_node(
                current_node,
                task.min_compute,
                task.bandwidth_demand,
            )
            after_dist = self._bfs_distance_to_feasible_compute_node(
                next_node,
                task.min_compute,
                task.bandwidth_demand,
            )
            if np.isfinite(before_dist) and np.isfinite(after_dist):
                hop_budget = float(max(1, getattr(self, 'current_max_hops_per_task', self.max_hops)))
                progress = max(-1.0, min(1.0, (float(before_dist) - float(after_dist)) / hop_budget))
                progress_bonus = self.local_progress_weight * progress

        compute_headroom_bonus = 0.0
        if (
            self.enable_local_compute_headroom_reward
            and self.local_compute_headroom_weight > 0.0
            and self.is_compute_node[next_node] > 0
        ):
            compute_headroom = float(self.node_avail_compute[next_node] / max_compute)
            compute_headroom_bonus = (
                self.local_compute_headroom_weight
                * float(task.localreward_weight_compute)
                * compute_headroom
            )

        # v18.0 Global Load-Aware Reward Shaping (GLARS)
        load_aware_penalty = 0.0
        if self.enable_throat_protection:
            load_aware_penalty = -self.local_throat_penalty_weight * (bw_utilization ** 2)

        return (
            step_penalty
            + congestion_penalty
            + compute_penalty
            + load_aware_penalty
            + progress_bonus
            + compute_headroom_bonus
        )

    def _compute_admission_wait_penalty(self, task: 'CPNTask'):
        if self.terminal_admission_wait_penalty_weight <= 0.0:
            return 0.0
        wait_time = max(0.0, float(getattr(task, 'admission_wait_time', 0.0)))
        if wait_time <= 0.0:
            return 0.0
        wait_ratio = wait_time / max(float(task.deadline), 1e-6)
        penalty = self.terminal_admission_wait_penalty_weight * wait_ratio
        if self.terminal_admission_wait_penalty_cap > 0.0:
            penalty = min(penalty, self.terminal_admission_wait_penalty_cap)
        return float(penalty)

    def _compute_global_reward(self, task: 'CPNTask', done: bool):
        if not done:
            return 0.0

        admission_wait_penalty = self._compute_admission_wait_penalty(task)

        if not task.success:
            reason = task.fail_reason if task.fail_reason else 'unknown'
            penalty = self.terminal_failure_penalties.get(reason, self.terminal_failure_penalty_default)
            if reason == 'deadline_violation' and task.deadline > 0 and task.completion_time > 0:
                over_ratio = max(0.0, (float(task.completion_time) - float(task.deadline)) / float(task.deadline))
                penalty += self.terminal_deadline_penalty_weight * over_ratio
            elif reason == 'max_hops_exceeded':
                hops = max(0, len(task.path) - 1)
                hop_budget = int(getattr(self, 'current_max_hops_per_task', self.max_hops))
                penalty += self.terminal_hop_penalty_weight * max(0, hops - hop_budget)
            penalty += admission_wait_penalty
            return -float(penalty)

        weighted_delay = task.globalreward_weight_tx * task.tx_delay + task.globalreward_weight_comp * task.comp_delay
        completion_score = 10.0 / (1.0 + weighted_delay)
        imbalance = self._compute_load_imbalance()
        balance_score = 5.0 * (1.0 - min(1.0, imbalance))
        global_r = completion_score + balance_score

        penalty_cfg = self._get_type_success_penalty_cfg(task.task_type)
        deadline_ratio_threshold = penalty_cfg['deadline_ratio_threshold']
        deadline_ratio_penalty = penalty_cfg['deadline_ratio_penalty']
        tx_ratio_threshold = penalty_cfg['tx_ratio_threshold']
        tx_ratio_penalty = penalty_cfg['tx_ratio_penalty']

        deadline_denom = max(float(task.deadline), 1e-6)
        completion_ratio = float(task.completion_time) / deadline_denom
        tx_ratio = float(task.tx_delay) / deadline_denom

        if deadline_ratio_threshold is not None and deadline_ratio_penalty > 0.0:
            thr = float(deadline_ratio_threshold)
            if completion_ratio > thr:
                norm_excess = (completion_ratio - thr) / max(1e-6, 1.0 - thr)
                global_r -= deadline_ratio_penalty * max(0.0, norm_excess)

        if tx_ratio_threshold is not None and tx_ratio_penalty > 0.0:
            thr = float(tx_ratio_threshold)
            if tx_ratio > thr:
                norm_excess = (tx_ratio - thr) / max(1e-6, 1.0 - thr)
                global_r -= tx_ratio_penalty * max(0.0, norm_excess)

        if self.terminal_completion_ratio_weight > 0.0:
            global_r -= self.terminal_completion_ratio_weight * completion_ratio

        if self.terminal_mlu_penalty_weight > 0.0:
            link_util = self._current_link_utilization()
            global_r -= self.terminal_mlu_penalty_weight * float(np.max(link_util))

        global_r -= admission_wait_penalty

        return global_r

    def _current_link_utilization(self):
        positive_cap_mask = self.link_capacity > 0
        link_util = np.zeros_like(self.link_capacity, dtype=np.float32)
        with np.errstate(divide='ignore', invalid='ignore'):
            link_util[positive_cap_mask] = 1.0 - (
                self.link_avail_bw[positive_cap_mask] / self.link_capacity[positive_cap_mask]
            )
        return np.nan_to_num(link_util, nan=0.0, posinf=1.0, neginf=0.0)

    def _merge_rewards(self, local_r: float, global_r: float, done: bool):
        mode = getattr(self.args, 'reward_mode', 'global_local')
        if mode == 'global_only':
            return global_r
        if mode == 'local_only':
            return local_r

        # global_local (default)
        local_w = getattr(self.args, 'reward_local_weight', 1.0)
        global_w = getattr(self.args, 'reward_global_weight', 1.0)
        if done and global_r < 0.0:
            return global_w * global_r
        if done:
            return local_w * local_r + global_w * global_r
        return local_w * local_r
