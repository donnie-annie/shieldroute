import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'macro' / 'tools' / 'analysis' / 'run_normalized_load_matrix.py'
sys.path.insert(0, str(SCRIPT.parent))


def load_module():
    spec = importlib.util.spec_from_file_location('run_normalized_load_matrix', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_expected_compute_workload_matches_standard_distribution():
    module = load_module()
    workload = module.expected_compute_workload(ROOT / module.matrix.common.TASK_CONFIG)
    assert abs(workload - 216.35) < 1e-9


def test_duration_calibration_recovers_target_load():
    module = load_module()
    workload = 216.35
    for capacity in (306.0, 612.0, 40600.0):
        for target in (0.3, 0.5, 0.7, 0.9):
            scale = module.duration_scale(target, capacity, workload)
            assert abs(workload * scale / capacity - target) < 1e-12


def test_calibration_covers_full_matrix():
    module = load_module()
    rows = module.calibration_rows()
    assert len(rows) == len(module.TARGET_LOADS) * len(module.matrix.common.TOPOS)
    assert all(abs(row['target_compute_load_ratio'] - row['implied_compute_load_ratio']) < 1e-12 for row in rows)
