import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'macro' / 'tools' / 'analysis' / 'run_local_no_admission_normalized_matrix.py'
sys.path.insert(0, str(SCRIPT.parent))


def load_module():
    spec = importlib.util.spec_from_file_location('run_local_no_admission_normalized_matrix', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_protocol_overrides_are_strict_and_local():
    module = load_module()
    overrides = set(module.NO_ADMISSION_LOCAL_OVERRIDES)
    assert 'enable_admission_control=false' in overrides
    assert 'admission_max_retries=0' in overrides
    assert 'enable_admission_wait=false' in overrides
    assert 'enable_queue_aware_admission=false' in overrides
    assert 'local_observation_radius=2' in overrides


def test_uses_same_normalized_load_grid():
    module = load_module()
    assert module.TARGET_LOADS == module.normalized.TARGET_LOADS
    assert len(module.normalized.calibration_rows()) == 24
