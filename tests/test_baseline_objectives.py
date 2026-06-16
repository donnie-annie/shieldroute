from types import SimpleNamespace
import unittest

import numpy as np

from macro.net_env.cpn_baselines import CPNBaselinesMixin


class ObjectiveFixture(CPNBaselinesMixin):
    def __init__(self):
        self.current_node = 0
        self.max_hops = 8
        self.current_max_hops_per_task = 8
        self.enable_visited_aware_routing = True
        self.enable_bandwidth_aware_routing = True
        self.adj_list = [[1, 2], [3, 4], [3, 4], [], []]
        self.link_delay = np.zeros((5, 5), dtype=float)
        self.link_avail_bw = np.zeros((5, 5), dtype=float)
        self.link_capacity = np.ones((5, 5), dtype=float)
        for u, v, delay, bandwidth in (
            (0, 1, 1.0, 4.0),
            (1, 3, 1.0, 4.0),
            (1, 4, 10.0, 4.0),
            (0, 2, 4.0, 20.0),
            (2, 3, 4.0, 20.0),
            (2, 4, 4.0, 20.0),
        ):
            self.link_delay[u, v] = delay
            self.link_avail_bw[u, v] = bandwidth
            self.link_capacity[u, v] = bandwidth
        self.node_total_compute = np.array([1.0, 1.0, 1.0, 100.0, 100.0])
        self.node_avail_compute = np.array([0.0, 0.0, 0.0, 20.0, 90.0])

    def _candidate_target_nodes(self, task):
        return [3, 4]

    def _link_is_available(self, u, v):
        return self.link_avail_bw[u, v] > 0

    def _effective_compute_available(self, node):
        return self.node_avail_compute[node]

    def _compute_tx_delay(self, task, path):
        return sum(self.link_delay[path[i], path[i + 1]] for i in range(len(path) - 1))

    def _score_complete_path(self, task, path):
        if len(path) - 1 > self.current_max_hops_per_task:
            return None
        if any(self.link_avail_bw[path[i], path[i + 1]] < task.bandwidth_demand for i in range(len(path) - 1)):
            return None
        delay = self._compute_tx_delay(task, path)
        if delay > task.deadline:
            return None
        return delay, len(path) - 1, 0.0, 0.0, path

    def _score_based_ksp_next_node(self, *args, **kwargs):
        raise AssertionError('SP, WP, and LAG must not use the KSP candidate enumerator')


def make_task():
    return SimpleNamespace(
        bandwidth_demand=2.0,
        deadline=20.0,
        visited_mask=[1.0, 0.0, 0.0, 0.0, 0.0],
        path=[0],
    )


class BaselineObjectiveTests(unittest.TestCase):
    def test_sp_selects_minimum_delay_path_without_ksp(self):
        fixture = ObjectiveFixture()
        self.assertEqual(fixture._sp_next_node(make_task(), [1, 2]), 1)

    def test_wp_selects_maximum_bottleneck_path_without_ksp(self):
        fixture = ObjectiveFixture()
        self.assertEqual(fixture._widest_path_next_node(make_task(), [1, 2]), 2)

    def test_lag_selects_highest_residual_compute_destination_without_ksp(self):
        fixture = ObjectiveFixture()
        self.assertEqual(fixture._lag_next_node(make_task(), [1, 2]), 2)


if __name__ == '__main__':
    unittest.main()
