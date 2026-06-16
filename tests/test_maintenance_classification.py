import unittest

from scripts.audit_worktree import category_for


class MaintenanceClassificationTest(unittest.TestCase):
    def test_source_paths_are_classified(self):
        self.assertEqual(category_for('shieldroute/net_env/cpn_env.py'), 'source-code')
        self.assertEqual(category_for('scripts/reproduce_paper_package.py'), 'source-and-maintenance-tools')

    def test_artifact_paths_are_classified(self):
        self.assertEqual(category_for('shieldroute/model/run/macro_policy.pth'), 'local-model-artifacts')
        self.assertEqual(category_for('shieldroute/log/run/output.log'), 'local-log-artifacts')

    def test_legacy_deletions_are_classified(self):
        self.assertEqual(category_for('NN-simulator/main.py'), 'layout-cleanup-deletions')
        self.assertEqual(category_for('legacy/NN-simulator/main.py'), 'legacy-archive')


if __name__ == '__main__':
    unittest.main()
