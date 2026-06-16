import unittest

from macro.net_env.cpn_env import CPNEnv


class TraceWorkloadScalingTest(unittest.TestCase):
    def test_trace_scaled_float_applies_scale_and_offset(self):
        env = CPNEnv.__new__(CPNEnv)
        env.trace_workload_field_scales = {
            'compute_workload': 8000.0,
            'deadline': 6.0,
        }
        env.trace_workload_field_offsets = {
            'deadline': 1.5,
        }

        self.assertEqual(
            env._trace_scaled_float({'compute_workload': '0.25'}, 'compute_workload', 10.0),
            2000.0,
        )
        self.assertEqual(
            env._trace_scaled_float({'deadline': '2.0'}, 'deadline', 10.0),
            13.5,
        )

    def test_trace_scaled_float_falls_back_to_default(self):
        env = CPNEnv.__new__(CPNEnv)
        env.trace_workload_field_scales = {'bandwidth_demand': 160.0}
        env.trace_workload_field_offsets = {}

        self.assertEqual(
            env._trace_scaled_float({}, 'bandwidth_demand', 2.0),
            320.0,
        )


if __name__ == '__main__':
    unittest.main()
