import argparse
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = REPO_ROOT / 'macro' / 'docs' / 'paper_package' / 'paper_results_manifest.json'
REPORT = REPO_ROOT / 'macro' / 'analysis' / 'maintenance' / 'paper_package_check.json'


def repo_path(path_text):
    path = Path(path_text)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest():
    with MANIFEST.open() as f:
        return json.load(f)


def manifest_paths(manifest):
    paths = {}
    for artifact in manifest.get('artifacts', []):
        paths.setdefault(artifact['path'], {
            'path': artifact['path'],
            'required': bool(artifact.get('required', False)),
            'roles': [],
        })
        paths[artifact['path']]['required'] |= bool(artifact.get('required', False))
        paths[artifact['path']]['roles'].append(artifact.get('role', artifact.get('id', 'artifact')))

    for builder in manifest.get('table_builders', []):
        for key in ('inputs', 'outputs'):
            required = key == 'inputs'
            for path in builder.get(key, []):
                paths.setdefault(path, {'path': path, 'required': False, 'roles': []})
                paths[path]['required'] |= required
                paths[path]['roles'].append(f'{builder["id"]}:{key[:-1]}')
    return sorted(paths.values(), key=lambda item: item['path'])


def check_paths(manifest):
    records = []
    missing_required = []
    for item in manifest_paths(manifest):
        path = repo_path(item['path'])
        exists = path.exists()
        record = {
            'path': item['path'],
            'exists': exists,
            'required': item['required'],
            'roles': item['roles'],
        }
        if exists and path.is_file():
            record['bytes'] = path.stat().st_size
            record['sha256'] = sha256_file(path)
        elif item['required']:
            missing_required.append(item['path'])
        records.append(record)
    return records, missing_required


def validate_csv_schema(path, schema):
    errors = []
    with path.open(newline='') as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        rows = list(reader)

    required_columns = set(schema.get('required_columns', []))
    missing_columns = sorted(required_columns.difference(fieldnames))
    if missing_columns:
        errors.append(f'missing columns: {", ".join(missing_columns)}')

    min_rows = schema.get('min_rows')
    if min_rows is not None and len(rows) < int(min_rows):
        errors.append(f'row count {len(rows)} < min_rows {min_rows}')

    expected_values = schema.get('expected_values', {})
    for column, expected in expected_values.items():
        if column not in fieldnames:
            continue
        observed = {row[column] for row in rows}
        missing_values = sorted(set(expected).difference(observed))
        if missing_values:
            errors.append(f'{column} missing expected values: {", ".join(missing_values)}')

    return {
        'path': str(path.relative_to(REPO_ROOT)),
        'rows': len(rows),
        'columns': fieldnames,
        'errors': errors,
    }


def check_artifact_schemas(manifest):
    checks = []
    errors = []
    for artifact in manifest.get('artifacts', []):
        schema = artifact.get('schema')
        if not schema:
            continue
        path = repo_path(artifact['path'])
        if not path.exists():
            continue
        if path.suffix.lower() != '.csv':
            continue
        result = validate_csv_schema(path, schema)
        result['artifact_id'] = artifact.get('id')
        checks.append(result)
        for error in result['errors']:
            errors.append(f'{artifact["path"]}: {error}')
    return checks, errors


def normalize_command(command):
    if not command:
        raise ValueError('empty table-builder command')
    normalized = list(command)
    if normalized[0] in {'python', 'python3'}:
        normalized[0] = sys.executable
    return normalized


def run_builders(manifest):
    results = []
    for builder in manifest.get('table_builders', []):
        command = normalize_command(builder['command'])
        print(f'\n== build {builder["id"]} ==')
        print(' '.join(command))
        completed = subprocess.run(command, cwd=REPO_ROOT)
        results.append({
            'id': builder['id'],
            'command': command,
            'returncode': completed.returncode,
        })
        if completed.returncode != 0:
            return results, completed.returncode
    return results, 0


def write_report(report):
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(f'\nWrote {REPORT.relative_to(REPO_ROOT)}')


def main():
    parser = argparse.ArgumentParser(
        description='Check and rebuild the curated paper package from existing experiment outputs.',
    )
    parser.add_argument(
        '--check-only',
        action='store_true',
        help='only check manifest paths; do not rebuild paper tables',
    )
    parser.add_argument(
        '--no-report',
        action='store_true',
        help='do not write shieldroute/analysis/maintenance/paper_package_check.json',
    )
    args = parser.parse_args()

    manifest = load_manifest()
    report = {
        'checked_at': datetime.now(timezone.utc).isoformat(),
        'manifest': str(MANIFEST.relative_to(REPO_ROOT)),
        'mode': 'check-only' if args.check_only else 'build-and-check',
        'builders': [],
        'paths': [],
        'missing_required': [],
        'schema_checks': [],
        'schema_errors': [],
    }

    print(f'Using {MANIFEST.relative_to(REPO_ROOT)}')
    before_paths, missing_required = check_paths(manifest)
    if missing_required:
        print('\nMissing required inputs before build:')
        for path in missing_required:
            print(f'  - {path}')
        report['paths'] = before_paths
        report['missing_required'] = missing_required
        schema_checks, schema_errors = check_artifact_schemas(manifest)
        report['schema_checks'] = schema_checks
        report['schema_errors'] = schema_errors
        if not args.no_report:
            write_report(report)
        return 1

    if not args.check_only:
        builder_results, code = run_builders(manifest)
        report['builders'] = builder_results
        if code != 0:
            after_paths, missing_after = check_paths(manifest)
            report['paths'] = after_paths
            report['missing_required'] = missing_after
            schema_checks, schema_errors = check_artifact_schemas(manifest)
            report['schema_checks'] = schema_checks
            report['schema_errors'] = schema_errors
            if not args.no_report:
                write_report(report)
            return code

    after_paths, missing_after = check_paths(manifest)
    schema_checks, schema_errors = check_artifact_schemas(manifest)
    report['paths'] = after_paths
    report['missing_required'] = missing_after
    report['schema_checks'] = schema_checks
    report['schema_errors'] = schema_errors
    if missing_after:
        print('\nMissing required paths:')
        for path in missing_after:
            print(f'  - {path}')
        if not args.no_report:
            write_report(report)
        return 1
    if schema_errors:
        print('\nSchema errors:')
        for error in schema_errors:
            print(f'  - {error}')
        if not args.no_report:
            write_report(report)
        return 1

    existing = sum(1 for item in after_paths if item['exists'])
    print(f'\nPaper package check passed: {existing}/{len(after_paths)} manifest paths exist; {len(schema_checks)} CSV schema checks passed.')
    if not args.no_report:
        write_report(report)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
