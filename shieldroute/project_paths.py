from pathlib import Path


MACRO_ROOT = Path(__file__).resolve().parent
REPO_ROOT = MACRO_ROOT.parent

TOPOLOGY_DIR = REPO_ROOT / 'topology'
CONFIG_DIR = MACRO_ROOT / 'configs'
EXPERIMENTS_DIR = MACRO_ROOT / 'experiments'
TOOLS_DIR = MACRO_ROOT / 'tools'
DOCS_DIR = MACRO_ROOT / 'docs'

ANALYSIS_DIR = MACRO_ROOT / 'analysis'
EFFECT_VALIDATION_DIR = ANALYSIS_DIR / 'effect_validation'
MAINTENANCE_ANALYSIS_DIR = ANALYSIS_DIR / 'maintenance'

DATA_DIR = MACRO_ROOT / 'data'
TRACE_DATA_DIR = DATA_DIR / 'trace_driven'
MODEL_DIR = MACRO_ROOT / 'model'
LOG_DIR = MACRO_ROOT / 'log'
LOG_ARCHIVE_DIR = LOG_DIR / 'archive'


def repo_path(*parts):
    return REPO_ROOT.joinpath(*parts)


def macro_path(*parts):
    return MACRO_ROOT.joinpath(*parts)
