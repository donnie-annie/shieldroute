import unittest
import json
from pathlib import Path

from macro.canonical_eval import SUITE_PRESETS
from scripts.reproduce_paper_package import check_artifact_schemas, check_paths, load_manifest


REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_SCOPE_PATH = REPO_ROOT / 'shieldroute/experiments/paper_topology_baseline_manifest.json'


class PaperManifestTest(unittest.TestCase):
    def test_required_manifest_paths_exist(self):
        manifest = load_manifest()
        _records, missing = check_paths(manifest)
        self.assertEqual(missing, [])

    def test_csv_schema_checks_pass(self):
        manifest = load_manifest()
        checks, errors = check_artifact_schemas(manifest)
        self.assertGreaterEqual(len(checks), 10)
        self.assertEqual(errors, [])

    def test_paper_scope_manifest_matches_canonical_eval_suites(self):
        scope = json.loads(PAPER_SCOPE_PATH.read_text())
        for suite_name, manifest_suite in scope['canonical_eval_suites'].items():
            with self.subTest(suite=suite_name):
                preset = SUITE_PRESETS[suite_name]
                self.assertEqual(manifest_suite['topologies'], preset['topos'])
                self.assertEqual(manifest_suite['methods'], preset['methods'])
                self.assertEqual(manifest_suite['task_configs'], preset['task_configs'])
                self.assertEqual(manifest_suite['num_tasks'], preset['num_tasks'])
                self.assertEqual(manifest_suite['seeds'], preset['seeds'])
                self.assertEqual(
                    manifest_suite.get('train_config_overrides', []),
                    preset.get('train_config_overrides', []),
                )

    def test_learned_pressure_study_artifacts_exist(self):
        scope = json.loads(PAPER_SCOPE_PATH.read_text())
        study = scope['learned_pressure_studies']['paper_hard_ba_learned_shield']
        self.assertEqual(study['topologies'], ['BA_CloudEdge_1000'])
        self.assertEqual(study['risk_shield']['threshold'], 0.5)
        self.assertEqual(study['risk_shield']['fallback_mode'], 'risk_viability')
        for rel_path in study['primary_outputs']:
            with self.subTest(path=rel_path):
                self.assertTrue((REPO_ROOT / rel_path).exists())


if __name__ == '__main__':
    unittest.main()
