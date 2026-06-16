import importlib.metadata
import re
import sys
from pathlib import Path


REQ_RE = re.compile(r'^\s*([A-Za-z0-9_.-]+)\s*==\s*([^\s#]+)')


def _parse_pinned_requirements(req_file):
    requirements = []
    for raw_line in Path(req_file).read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith('#'):
            continue
        match = REQ_RE.match(line)
        if match is None:
            requirements.append((line, None))
        else:
            requirements.append(match.groups())
    return requirements


def check_requirements(req_file='requirements.txt'):
    print(f'--- Checking Dependencies from {req_file} ---')

    missing = []
    version_mismatch = []
    installed = []
    unpinned = []

    for package, expected_version in _parse_pinned_requirements(req_file):
        try:
            actual_version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            missing.append(package)
            continue

        if expected_version is None:
            unpinned.append(f'{package} (Found: {actual_version})')
        elif actual_version == expected_version:
            installed.append(f'{package}=={expected_version}')
        else:
            version_mismatch.append(
                f'{package}=={expected_version} (Found: {actual_version})'
            )

    if installed:
        print('\nInstalled correctly:')
        for pkg in installed:
            print(f'  - {pkg}')

    if unpinned:
        print('\nInstalled but not pinned by this checker:')
        for pkg in unpinned:
            print(f'  - {pkg}')

    if missing:
        print('\nMissing packages:')
        for pkg in missing:
            print(f'  - {pkg}')

    if version_mismatch:
        print('\nVersion mismatches:')
        for pkg in version_mismatch:
            print(f'  - {pkg}')

    if not missing and not version_mismatch:
        print('\nAll pinned dependencies are available.')
        return 0

    print('\nSuggested fix:')
    print(f'  {sys.executable} -m pip install -r {req_file}')
    return 1


if __name__ == '__main__':
    raise SystemExit(check_requirements())
