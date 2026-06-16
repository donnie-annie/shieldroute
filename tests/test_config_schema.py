import unittest
from pathlib import Path

import yaml

from macro.net_env.config_schema import validate_task_config, validate_train_config


REPO_ROOT = Path(__file__).resolve().parents[1]


class ConfigSchemaTest(unittest.TestCase):
    def test_default_train_config_has_no_schema_warnings(self):
        cfg = yaml.safe_load((REPO_ROOT / 'shieldroute/configs/cpn_train.yaml').read_text())
        self.assertEqual(validate_train_config(cfg), [])

    def test_standard_task_config_has_no_schema_warnings(self):
        cfg = yaml.safe_load((REPO_ROOT / 'shieldroute/configs/cpn_task_standard.yaml').read_text())
        self.assertEqual(validate_task_config(cfg), [])

    def test_ba_pressure_task_config_has_no_schema_warnings(self):
        cfg = yaml.safe_load((REPO_ROOT / 'shieldroute/configs/cpn_task_trace_abilene_azure_ba1000_pressure.yaml').read_text())
        self.assertEqual(validate_task_config(cfg), [])

    def test_fast_train_config_accepts_pressure_scaling_and_ksp_pruning(self):
        cfg = yaml.safe_load((REPO_ROOT / 'shieldroute/configs/cpn_train_fast.yaml').read_text())
        cfg['compute_capacity_scale'] = 0.4
        cfg['link_capacity_scale'] = 0.4
        self.assertEqual(validate_train_config(cfg), [])

    def test_unknown_train_key_is_reported(self):
        warnings = validate_train_config({'lr': 1e-4, 'definitely_unknown_key': True})
        self.assertEqual(len(warnings), 1)
        self.assertIn('definitely_unknown_key', warnings[0])


if __name__ == '__main__':
    unittest.main()
