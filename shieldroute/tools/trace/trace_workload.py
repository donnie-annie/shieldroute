import argparse
import csv
import hashlib
import gzip
import io
import json
import math
import os
import re
import sys
import tarfile
from typing import Dict, Iterable, List, Optional


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
MACRO_ROOT = os.path.abspath(os.path.join(THIS_DIR, '../..'))
DEFAULT_OUTPUT = os.path.join(MACRO_ROOT, 'data', 'trace_driven', 'geant_abilene_alibaba_azure_trace.csv')

TRAFFIC_SOURCE_PROFILES = {
    'generic': {
        'description': 'Generic OD CSV or square traffic matrix CSV.',
        'default_node_count': 23,
    },
    'geant': {
        'description': 'GEANT traffic matrix or OD CSV, e.g. Surrey/SNDlib/TOTEM-derived GEANT traces.',
        'default_node_count': 23,
    },
    'abilene': {
        'description': 'Abilene traffic matrix or OD CSV, e.g. Surrey/TOTEM-derived Abilene traces.',
        'default_node_count': 11,
    },
}

WORKLOAD_SOURCE_PROFILES = {
    'generic': {
        'description': 'Generic cloud workload CSV with recognizable column aliases.',
    },
    'alibaba_batch_task_v2018': {
        'description': 'Alibaba cluster-trace-v2018 batch_task.csv or batch_task.tar.gz-extracted CSV.',
    },
    'alibaba_batch_instance_v2018': {
        'description': 'Alibaba cluster-trace-v2018 batch_instance.csv or batch_instance.tar.gz-extracted CSV.',
    },
    'azure_functions_2021': {
        'description': 'Azure Functions Invocation Trace 2021 CSV with app,func,end_timestamp,duration.',
    },
    'azure_functions_2019_tar': {
        'description': 'Azure Functions Trace 2019 tar.xz with invocations_per_function and function_durations files.',
    },
}

TRAFFIC_SRC_ALIASES = ['src', 'source', 'source_node', 'src_node', 'ingress', 'from', 'origin']
TRAFFIC_DST_ALIASES = ['dst', 'dest', 'destination', 'dst_node', 'egress', 'to']
TRAFFIC_TIME_ALIASES = ['timestamp', 'time', 'ts', 'slot', 'interval', 'start_time']
TRAFFIC_BW_ALIASES = [
    'bandwidth_demand',
    'bandwidth',
    'bandwidth_mbps',
    'bw',
    'demand',
    'traffic',
    'traffic_mbps',
    'rate',
    'rate_mbps',
]
TRAFFIC_DATA_ALIASES = ['data_size', 'data_mb', 'bytes', 'flow_bytes', 'size', 'volume', 'volume_mb']

WORKLOAD_TIME_ALIASES = ['arrival_time', 'timestamp', 'time', 'submit_time', 'start_time', 'end_timestamp']
WORKLOAD_DURATION_ALIASES = ['duration', 'runtime', 'run_time', 'execution_time', 'duration_ms', 'end_time']
WORKLOAD_CPU_ALIASES = [
    'compute_workload',
    'cpu',
    'cpu_request',
    'cpu_requested',
    'cpu_avg',
    'avg_cpu_usage',
    'cpu_usage',
    'resource_cpu',
]
WORKLOAD_MIN_COMPUTE_ALIASES = ['min_compute', 'cpu_request', 'cpu_requested', 'cpu_limit', 'resource_cpu']
WORKLOAD_MEMORY_ALIASES = ['memory_demand', 'memory', 'mem', 'mem_request', 'memory_request', 'avg_memory_usage']
WORKLOAD_GPU_ALIASES = ['gpu_demand', 'gpu', 'gpu_request']
WORKLOAD_TYPE_ALIASES = ['task_type', 'type', 'category', 'job_type']


def open_text_auto(path):
    if str(path).endswith('.gz'):
        return gzip.open(path, 'rt', newline='')
    return open(path, newline='')


def read_csv_rows(path):
    with open_text_auto(path) as f:
        return list(csv.DictReader(f))


def read_raw_csv_rows(path):
    with open_text_auto(path) as f:
        return list(csv.reader(f))


def read_archive_csv_members(path, name_contains=None, limit_members=None, max_rows=0):
    rows = []
    row_count = 0
    with tarfile.open(path, 'r:*') as tar:
        members = [
            member for member in tar.getmembers()
            if member.isfile()
            and (name_contains is None or name_contains in os.path.basename(member.name))
        ]
        if limit_members is not None:
            members = members[:int(limit_members)]
        for member in members:
            extracted = tar.extractfile(member)
            if extracted is None:
                continue
            with io.TextIOWrapper(extracted, encoding='utf-8', errors='replace', newline='') as text:
                reader = csv.reader(text)
                for row in reader:
                    rows.append(row)
                    row_count += 1
                    if max_rows and row_count >= int(max_rows):
                        return rows
    return rows


def first_present(row, aliases, default=''):
    for key in aliases:
        if key in row and row[key] not in ('', None):
            return row[key]
    return default


def to_float(value, default=0.0):
    try:
        if value in ('', None):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def stable_int(value):
    text = str(value).strip()
    if text == '':
        return 0
    try:
        return int(float(text))
    except ValueError:
        digest = hashlib.md5(text.encode('utf-8')).hexdigest()
        return int(digest[:8], 16)


def map_node(value, node_count, base='auto'):
    node = stable_int(value)
    if base == '1':
        node -= 1
    elif base == 'auto' and node >= 1:
        # Most public topology/demand files use 1-based node IDs. If a trace
        # already uses 0-based IDs, modulo mapping below still keeps it valid.
        node -= 1
    return int(node % max(1, int(node_count)))


def percentile(values, q, default=0.0):
    clean = sorted(float(v) for v in values if math.isfinite(float(v)))
    if not clean:
        return default
    pos = (len(clean) - 1) * float(q)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return clean[lo]
    weight = pos - lo
    return clean[lo] * (1.0 - weight) + clean[hi] * weight


def normalize_task_type(raw_type, data_size, bandwidth, compute_workload):
    raw = str(raw_type or '').strip().upper()
    if raw in ('CMT', 'CIT', 'HT'):
        return raw
    network_score = float(data_size) * max(float(bandwidth), 1e-6)
    compute_score = float(compute_workload)
    ratio = network_score / max(compute_score, 1e-6)
    if ratio > 4.0:
        return 'CMT'
    if ratio < 0.4:
        return 'CIT'
    return 'HT'


def load_traffic_matrix_csv(path):
    records = []
    with open_text_auto(path) as f:
        sample = f.read(4096)
        f.seek(0)
        has_header = csv.Sniffer().has_header(sample) if sample.strip() else False
        reader = csv.reader(f)
        header = next(reader, None) if has_header else None
        for row_idx, row in enumerate(reader):
            if not row:
                continue
            cells = row[1:] if header and len(row) > 1 and not is_number(row[0]) else row
            src_label = row[0] if header and len(row) > len(cells) else row_idx
            for col_idx, value in enumerate(cells):
                traffic = to_float(value, 0.0)
                if traffic <= 0.0:
                    continue
                dst_label = header[col_idx + 1] if header and len(header) > col_idx + 1 else col_idx
                records.append({
                    'timestamp': float(row_idx),
                    'src': src_label,
                    'dst': dst_label,
                    'bandwidth': traffic,
                    'data_size': max(1.0, traffic),
                    'traffic_source': 'matrix_csv',
                })
    return records


def parse_sndlib_demand_text(text, timestamp):
    records = []
    in_demands = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith('#'):
            continue
        upper = line.upper()
        if upper.startswith('DEMANDS'):
            in_demands = True
            continue
        if in_demands and line == ')':
            break
        if not in_demands:
            continue
        cleaned = line.replace('(', ' ').replace(')', ' ').replace(';', ' ')
        parts = cleaned.split()
        if len(parts) < 4:
            continue
        numeric_values = [float(item) for item in parts if is_number(item)]
        if len(numeric_values) < 1:
            continue
        src = parts[1]
        dst = parts[2]
        demand = numeric_values[1] if len(numeric_values) >= 2 else numeric_values[0]
        if demand <= 0.0:
            continue
        records.append({
            'timestamp': float(timestamp),
            'src': src,
            'dst': dst,
            'bandwidth': float(demand),
            'data_size': max(1.0, float(demand)),
            'traffic_source': 'sndlib_native',
        })
    return records


def load_sndlib_native_tgz(path, max_matrices=0):
    records = []
    with tarfile.open(path, 'r:*') as tar:
        members = [member for member in tar.getmembers() if member.isfile()]
        members = sorted(members, key=lambda member: member.name)
        nonempty_matrices = 0
        for idx, member in enumerate(members):
            extracted = tar.extractfile(member)
            if extracted is None:
                continue
            text = extracted.read().decode('utf-8', errors='replace')
            matrix_records = parse_sndlib_demand_text(text, idx)
            if not matrix_records:
                continue
            records.extend(matrix_records)
            nonempty_matrices += 1
            if max_matrices and max_matrices > 0 and nonempty_matrices >= int(max_matrices):
                break
    return records


def is_number(value):
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def load_traffic_csv(path, fmt='od_csv', max_matrices=0):
    if fmt == 'matrix_csv':
        return load_traffic_matrix_csv(path)
    if fmt == 'sndlib_native_tgz':
        return load_sndlib_native_tgz(path, max_matrices=max_matrices)
    rows = read_csv_rows(path)
    records = []
    for idx, row in enumerate(rows):
        bandwidth = to_float(first_present(row, TRAFFIC_BW_ALIASES), 0.0)
        data_size = to_float(first_present(row, TRAFFIC_DATA_ALIASES), 0.0)
        if data_size <= 0.0:
            data_size = max(1.0, bandwidth)
        if bandwidth <= 0.0:
            bandwidth = max(1.0, data_size)
        records.append({
            'timestamp': to_float(first_present(row, TRAFFIC_TIME_ALIASES), float(idx)),
            'src': first_present(row, TRAFFIC_SRC_ALIASES, idx),
            'dst': first_present(row, TRAFFIC_DST_ALIASES, idx + 1),
            'bandwidth': bandwidth,
            'data_size': data_size,
            'traffic_source': fmt,
        })
    return records


def load_workload_csv(path, source_profile='generic', max_records=0):
    if source_profile == 'alibaba_batch_task_v2018':
        return load_alibaba_batch_task_v2018(path, max_records=max_records)
    if source_profile == 'alibaba_batch_instance_v2018':
        return load_alibaba_batch_instance_v2018(path, max_records=max_records)
    if source_profile == 'azure_functions_2021':
        return load_azure_functions_2021(path, max_records=max_records)
    if source_profile == 'azure_functions_2019_tar':
        return load_azure_functions_2019_tar(path, max_records=max_records)

    rows = read_csv_rows(path)
    records = []
    for idx, row in enumerate(rows):
        if max_records and len(records) >= int(max_records):
            break
        start = to_float(first_present(row, WORKLOAD_TIME_ALIASES), float(idx))
        duration_raw = first_present(row, WORKLOAD_DURATION_ALIASES)
        duration = to_float(duration_raw, 0.0)
        if 'end_time' in row and first_present(row, ['start_time']) not in ('', None):
            end_time = to_float(row.get('end_time'), 0.0)
            start_time = to_float(row.get('start_time'), start)
            if end_time > start_time:
                duration = end_time - start_time
        if duration <= 0.0:
            duration = 1.0
        if 'duration_ms' in row and row.get('duration_ms') not in ('', None):
            duration = max(duration / 1000.0, 1e-6)
        cpu = to_float(first_present(row, WORKLOAD_CPU_ALIASES), 1.0)
        min_compute = to_float(first_present(row, WORKLOAD_MIN_COMPUTE_ALIASES), max(1.0, cpu))
        records.append({
            'arrival_time': start,
            'duration': duration,
            'cpu': max(cpu, 1e-6),
            'min_compute': max(min_compute, 1e-6),
            'memory': max(0.0, to_float(first_present(row, WORKLOAD_MEMORY_ALIASES), 0.0)),
            'gpu': max(0.0, to_float(first_present(row, WORKLOAD_GPU_ALIASES), 0.0)),
            'raw_type': first_present(row, WORKLOAD_TYPE_ALIASES, ''),
            'workload_source': 'cloud_csv',
        })
    return records


def has_named_header(first_row, required_names):
    names = {str(item).strip() for item in first_row}
    return any(name in names for name in required_names)


def dict_rows_with_optional_header(path, fallback_header, required_names, max_records=0):
    if tarfile.is_tarfile(path):
        max_rows = int(max_records) + 1 if max_records else 0
        raw_rows = read_archive_csv_members(path, limit_members=1, max_rows=max_rows)
    else:
        raw_rows = read_raw_csv_rows(path)
    if not raw_rows:
        return []
    first = raw_rows[0]
    if has_named_header(first, required_names):
        header = [str(item).strip() for item in first]
        data_rows = raw_rows[1:]
    else:
        header = list(fallback_header)
        data_rows = raw_rows
    rows = []
    for raw in data_rows:
        if max_records and len(rows) >= int(max_records):
            break
        if not raw or all(str(cell).strip() == '' for cell in raw):
            continue
        row = {}
        for idx, name in enumerate(header):
            row[name] = raw[idx] if idx < len(raw) else ''
        rows.append(row)
    return rows


def load_alibaba_batch_task_v2018(path, max_records=0):
    header = [
        'task_name',
        'instance_num',
        'job_name',
        'task_type',
        'status',
        'start_time',
        'end_time',
        'plan_cpu',
        'plan_mem',
    ]
    rows = dict_rows_with_optional_header(path, header, {'task_name', 'plan_cpu', 'plan_mem'}, max_records=max_records)
    records = []
    for idx, row in enumerate(rows):
        if max_records and len(records) >= int(max_records):
            break
        start = to_float(row.get('start_time'), float(idx))
        end = to_float(row.get('end_time'), start + 1.0)
        duration = max(1.0, end - start)
        plan_cpu = max(1e-6, to_float(row.get('plan_cpu'), 1.0))
        plan_mem = max(0.0, to_float(row.get('plan_mem'), 0.0))
        records.append({
            'arrival_time': start,
            'duration': duration,
            'cpu': plan_cpu,
            'min_compute': plan_cpu,
            'memory': plan_mem,
            'gpu': 0.0,
            'raw_type': row.get('task_type', ''),
            'workload_source': 'alibaba_batch_task_v2018',
        })
    return records


def load_alibaba_batch_instance_v2018(path, max_records=0):
    header = [
        'instance_name',
        'task_name',
        'job_name',
        'task_type',
        'status',
        'start_time',
        'end_time',
        'machine_id',
        'seq_no',
        'total_seq_no',
        'cpu_avg',
        'cpu_max',
        'mem_avg',
        'mem_max',
    ]
    rows = dict_rows_with_optional_header(path, header, {'instance_name', 'cpu_avg', 'cpu_max'}, max_records=max_records)
    records = []
    for idx, row in enumerate(rows):
        if max_records and len(records) >= int(max_records):
            break
        start = to_float(row.get('start_time'), float(idx))
        end = to_float(row.get('end_time'), start + 1.0)
        duration = max(1.0, end - start)
        cpu_avg = max(1e-6, to_float(row.get('cpu_avg'), to_float(row.get('cpu_max'), 1.0)))
        cpu_max = max(cpu_avg, to_float(row.get('cpu_max'), cpu_avg))
        mem_avg = max(0.0, to_float(row.get('mem_avg'), to_float(row.get('mem_max'), 0.0)))
        records.append({
            'arrival_time': start,
            'duration': duration,
            'cpu': cpu_avg,
            'min_compute': cpu_max,
            'memory': mem_avg,
            'gpu': 0.0,
            'raw_type': row.get('task_type', ''),
            'workload_source': 'alibaba_batch_instance_v2018',
        })
    return records


def load_azure_functions_2021(path, max_records=0):
    rows = read_csv_rows(path)
    records = []
    for idx, row in enumerate(rows):
        if max_records and len(records) >= int(max_records):
            break
        duration = max(1e-6, to_float(row.get('duration'), 1.0))
        end_timestamp = to_float(row.get('end_timestamp'), float(idx) + duration)
        start = max(0.0, end_timestamp - duration)
        records.append({
            'arrival_time': start,
            'duration': duration,
            'cpu': 1.0,
            'min_compute': 1.0,
            'memory': 0.0,
            'gpu': 0.0,
            'raw_type': '',
            'workload_source': 'azure_functions_2021',
        })
    return records


def csv_dicts_from_archive(path, name_contains, limit_members=None, max_rows=0):
    dict_rows = []
    row_count = 0
    with tarfile.open(path, 'r:*') as tar:
        members = [
            member for member in tar.getmembers()
            if member.isfile() and name_contains in os.path.basename(member.name)
        ]
        members = sorted(members, key=lambda member: member.name)
        if limit_members is not None:
            members = members[:int(limit_members)]
        for member in members:
            extracted = tar.extractfile(member)
            if extracted is None:
                continue
            with io.TextIOWrapper(extracted, encoding='utf-8', errors='replace', newline='') as text:
                reader = csv.DictReader(text)
                for row in reader:
                    row['_archive_member'] = member.name
                    dict_rows.append(row)
                    row_count += 1
                    if max_rows and row_count >= int(max_rows):
                        return dict_rows
    return dict_rows


def load_azure_functions_2019_tar(path, max_records=0):
    duration_row_limit = max(int(max_records) * 2, 1000) if max_records else 0
    duration_rows = csv_dicts_from_archive(
        path,
        'function_durations_percentiles',
        max_rows=duration_row_limit,
    )
    duration_by_key = {}
    for row in duration_rows:
        key = (
            row.get('HashOwner', ''),
            row.get('HashApp', ''),
            row.get('HashFunction', ''),
        )
        avg_ms = to_float(row.get('Average'), to_float(row.get('avg'), 1000.0))
        count = to_float(row.get('Count'), 1.0)
        duration_by_key[key] = (max(1e-6, avg_ms / 1000.0), max(1.0, count))

    invocation_row_limit = max(int(max_records), 1000) if max_records else 0
    invocation_rows = csv_dicts_from_archive(
        path,
        'invocations_per_function',
        max_rows=invocation_row_limit,
    )
    records = []
    minute_columns = [str(i) for i in range(1441)]
    for row_idx, row in enumerate(invocation_rows):
        key = (
            row.get('HashOwner', ''),
            row.get('HashApp', ''),
            row.get('HashFunction', ''),
        )
        duration, count_hint = duration_by_key.get(key, (1.0, 1.0))
        for minute in minute_columns:
            invocations = to_float(row.get(minute), 0.0)
            if invocations <= 0.0:
                continue
            records.append({
                'arrival_time': float(row_idx * 1440 + int(minute)),
                'duration': duration,
                'cpu': max(1.0, math.log1p(invocations)),
                'min_compute': max(1.0, math.log1p(count_hint)),
                'memory': 0.0,
                'gpu': 0.0,
                'raw_type': row.get('Trigger', ''),
                'workload_source': 'azure_functions_2019_tar',
            })
            if max_records and len(records) >= int(max_records):
                return records
    return records


def built_in_sample_traffic():
    return [
        {'timestamp': 0, 'src': 'A', 'dst': 'B', 'bandwidth': 34.0, 'data_size': 260.0, 'traffic_source': 'sample_geant_abilene'},
        {'timestamp': 1, 'src': 'C', 'dst': 'D', 'bandwidth': 52.0, 'data_size': 420.0, 'traffic_source': 'sample_geant_abilene'},
        {'timestamp': 2, 'src': 'E', 'dst': 'F', 'bandwidth': 8.0, 'data_size': 40.0, 'traffic_source': 'sample_geant_abilene'},
        {'timestamp': 3, 'src': 'B', 'dst': 'G', 'bandwidth': 18.0, 'data_size': 180.0, 'traffic_source': 'sample_geant_abilene'},
        {'timestamp': 4, 'src': 'H', 'dst': 'A', 'bandwidth': 3.5, 'data_size': 12.0, 'traffic_source': 'sample_geant_abilene'},
        {'timestamp': 5, 'src': 'D', 'dst': 'E', 'bandwidth': 26.0, 'data_size': 220.0, 'traffic_source': 'sample_geant_abilene'},
        {'timestamp': 6, 'src': 'G', 'dst': 'C', 'bandwidth': 44.0, 'data_size': 360.0, 'traffic_source': 'sample_geant_abilene'},
        {'timestamp': 7, 'src': 'F', 'dst': 'H', 'bandwidth': 12.0, 'data_size': 120.0, 'traffic_source': 'sample_geant_abilene'},
    ]


def built_in_sample_workload():
    return [
        {'arrival_time': 0, 'duration': 8.0, 'cpu': 3.0, 'min_compute': 2.0, 'memory': 8.0, 'gpu': 0.0, 'raw_type': 'CMT', 'workload_source': 'sample_alibaba_azure'},
        {'arrival_time': 1, 'duration': 13.0, 'cpu': 160.0, 'min_compute': 90.0, 'memory': 64.0, 'gpu': 0.0, 'raw_type': 'CIT', 'workload_source': 'sample_alibaba_azure'},
        {'arrival_time': 2, 'duration': 22.0, 'cpu': 210.0, 'min_compute': 35.0, 'memory': 48.0, 'gpu': 0.0, 'raw_type': 'HT', 'workload_source': 'sample_alibaba_azure'},
        {'arrival_time': 3, 'duration': 16.0, 'cpu': 6.0, 'min_compute': 4.0, 'memory': 12.0, 'gpu': 0.0, 'raw_type': 'CMT', 'workload_source': 'sample_alibaba_azure'},
        {'arrival_time': 4, 'duration': 15.0, 'cpu': 420.0, 'min_compute': 120.0, 'memory': 96.0, 'gpu': 0.0, 'raw_type': 'CIT', 'workload_source': 'sample_alibaba_azure'},
        {'arrival_time': 5, 'duration': 28.0, 'cpu': 180.0, 'min_compute': 25.0, 'memory': 40.0, 'gpu': 0.0, 'raw_type': 'HT', 'workload_source': 'sample_alibaba_azure'},
    ]


def scale_to_range(value, src_min, src_max, dst_min, dst_max):
    if src_max <= src_min:
        return float(dst_min)
    alpha = (float(value) - float(src_min)) / (float(src_max) - float(src_min))
    alpha = min(1.0, max(0.0, alpha))
    return float(dst_min) + alpha * (float(dst_max) - float(dst_min))


def combine_records(
    traffic_records: List[Dict],
    workload_records: List[Dict],
    node_count: int,
    num_tasks: int,
    node_base='auto',
    bandwidth_scale=1.0,
    data_scale=1.0,
    compute_scale=1.0,
    min_compute_scale=1.0,
    deadline_sla_factor=1.5,
    arrival_time_scale=1.0,
):
    if not traffic_records:
        traffic_records = built_in_sample_traffic()
    if not workload_records:
        workload_records = built_in_sample_workload()
    if num_tasks <= 0:
        num_tasks = max(len(traffic_records), len(workload_records))

    durations = [max(1e-6, float(record.get('duration', 1.0))) for record in workload_records]
    duration_p95 = percentile(durations, 0.95, default=10.0)
    bandwidths = [max(1e-6, float(record.get('bandwidth', 1.0))) for record in traffic_records]
    bw_p95 = percentile(bandwidths, 0.95, default=50.0)

    rows = []
    last_arrival_time = -1.0
    for idx in range(int(num_tasks)):
        traffic = traffic_records[idx % len(traffic_records)]
        workload = workload_records[idx % len(workload_records)]
        src = map_node(traffic.get('src', idx), node_count, node_base)
        dst = map_node(traffic.get('dst', idx + 1), node_count, node_base)
        bandwidth = max(1e-6, float(traffic.get('bandwidth', 1.0)) * float(bandwidth_scale))
        data_size = max(1e-6, float(traffic.get('data_size', bandwidth)) * float(data_scale))
        duration = max(1e-6, float(workload.get('duration', 1.0)))
        compute_workload = max(1e-6, float(workload.get('cpu', 1.0)) * duration * float(compute_scale))
        min_compute = max(1e-6, float(workload.get('min_compute', workload.get('cpu', 1.0))) * float(min_compute_scale))
        network_pressure = bandwidth / max(bw_p95, 1e-6)
        duration_pressure = duration / max(duration_p95, 1e-6)
        deadline = max(1.0, duration * float(deadline_sla_factor) * (1.0 + 0.25 * network_pressure))
        task_type = normalize_task_type(workload.get('raw_type', ''), data_size, bandwidth, compute_workload)
        arrival_candidates = [
            float(traffic.get('timestamp', idx)),
            float(workload.get('arrival_time', idx)),
        ]
        arrival_time = max(arrival_candidates) * float(arrival_time_scale)
        if arrival_time <= last_arrival_time:
            arrival_time = last_arrival_time + 1.0
        last_arrival_time = arrival_time
        rows.append({
            'trace_id': idx,
            'arrival_time': f'{arrival_time:.6f}',
            'src': src,
            'dst': dst,
            'task_type': task_type,
            'data_size': f'{data_size:.6f}',
            'bandwidth_demand': f'{bandwidth:.6f}',
            'compute_workload': f'{compute_workload:.6f}',
            'deadline': f'{deadline:.6f}',
            'min_compute': f'{min_compute:.6f}',
            'memory_demand': f"{float(workload.get('memory', 0.0)):.6f}",
            'gpu_demand': f"{float(workload.get('gpu', 0.0)):.6f}",
            'service_chain_length': 1,
            'traffic_src_raw': traffic.get('src', ''),
            'traffic_dst_raw': traffic.get('dst', ''),
            'traffic_source': traffic.get('traffic_source', ''),
            'workload_source': workload.get('workload_source', ''),
        })
    return rows


def write_normalized_trace(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = [
        'trace_id',
        'arrival_time',
        'src',
        'dst',
        'task_type',
        'data_size',
        'bandwidth_demand',
        'compute_workload',
        'deadline',
        'min_compute',
        'memory_demand',
        'gpu_demand',
        'service_chain_length',
        'traffic_src_raw',
        'traffic_dst_raw',
        'traffic_source',
        'workload_source',
    ]
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_manifest(path, args, traffic_records, workload_records, output_rows):
    if not path:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    manifest = {
        'traffic_source': args.traffic_source,
        'traffic_csv': args.traffic_csv,
        'traffic_format': args.traffic_format,
        'workload_source': args.workload_source,
        'workload_csv': args.workload_csv,
        'max_workload_records': args.max_workload_records,
        'node_count': args.node_count,
        'num_tasks': args.num_tasks,
        'traffic_rows': len(traffic_records),
        'workload_rows': len(workload_records),
        'output_rows': len(output_rows),
        'mapping': {
            'traffic_to_bandwidth_demand': 'traffic bandwidth/rate/demand column * bandwidth_scale',
            'traffic_to_data_size': 'traffic data/volume/bytes column * data_scale; fallback to bandwidth',
            'workload_to_compute_workload': 'cpu signal * duration * compute_scale',
            'workload_to_min_compute': 'min_compute/cpu request signal * min_compute_scale',
            'deadline': 'duration * deadline_sla_factor * (1 + 0.25 * normalized_network_pressure)',
            'arrival_time': 'max traffic timestamp, workload arrival timestamp; then monotonicized',
        },
    }
    with open(path, 'w') as f:
        json.dump(manifest, f, indent=2)


def print_source_profiles():
    print('Traffic source profiles:')
    for name, profile in TRAFFIC_SOURCE_PROFILES.items():
        print(f"  {name}: {profile['description']} default_node_count={profile['default_node_count']}")
    print('Workload source profiles:')
    for name, profile in WORKLOAD_SOURCE_PROFILES.items():
        print(f"  {name}: {profile['description']}")


def main():
    parser = argparse.ArgumentParser(description='Build normalized CPN trace-driven tasks from traffic and cloud traces.')
    parser.add_argument('--list-source-profiles', action='store_true')
    parser.add_argument('--traffic-source', default='generic', choices=sorted(TRAFFIC_SOURCE_PROFILES))
    parser.add_argument('--traffic-csv', default=None, help='GEANT/Abilene/SNDlib-style OD traffic CSV.')
    parser.add_argument('--traffic-format', default='od_csv', choices=['od_csv', 'matrix_csv', 'sndlib_native_tgz'])
    parser.add_argument('--max-traffic-matrices', type=int, default=0,
                        help='Optional limit for SNDlib native traffic-matrix archive members.')
    parser.add_argument('--workload-source', default='generic', choices=sorted(WORKLOAD_SOURCE_PROFILES))
    parser.add_argument('--workload-csv', default=None, help='Alibaba/Azure/Google-style cloud workload CSV.')
    parser.add_argument('--max-workload-records', type=int, default=0,
                        help='Optional row/record limit when reading large cloud workload archives.')
    parser.add_argument('--node-count', type=int, default=0)
    parser.add_argument('--num-tasks', type=int, default=200)
    parser.add_argument('--traffic-node-base', default='auto', choices=['auto', '0', '1'])
    parser.add_argument('--bandwidth-scale', type=float, default=1.0)
    parser.add_argument('--data-scale', type=float, default=1.0)
    parser.add_argument('--compute-scale', type=float, default=1.0)
    parser.add_argument('--min-compute-scale', type=float, default=1.0)
    parser.add_argument('--deadline-sla-factor', type=float, default=1.5)
    parser.add_argument('--arrival-time-scale', type=float, default=1.0)
    parser.add_argument('--output', default=DEFAULT_OUTPUT)
    parser.add_argument('--output-manifest', default=None)
    args = parser.parse_args()

    if args.list_source_profiles:
        print_source_profiles()
        return

    if args.node_count <= 0:
        args.node_count = int(TRAFFIC_SOURCE_PROFILES[args.traffic_source]['default_node_count'])

    traffic_records = (
        load_traffic_csv(args.traffic_csv, args.traffic_format, max_matrices=args.max_traffic_matrices)
        if args.traffic_csv
        else built_in_sample_traffic()
    )
    workload_records = (
        load_workload_csv(args.workload_csv, args.workload_source, max_records=args.max_workload_records)
        if args.workload_csv
        else built_in_sample_workload()
    )
    rows = combine_records(
        traffic_records,
        workload_records,
        node_count=args.node_count,
        num_tasks=args.num_tasks,
        node_base=args.traffic_node_base,
        bandwidth_scale=args.bandwidth_scale,
        data_scale=args.data_scale,
        compute_scale=args.compute_scale,
        min_compute_scale=args.min_compute_scale,
        deadline_sla_factor=args.deadline_sla_factor,
        arrival_time_scale=args.arrival_time_scale,
    )
    write_normalized_trace(args.output, rows)
    write_manifest(args.output_manifest, args, traffic_records, workload_records, rows)
    print(f'Saved normalized trace workload to {args.output}')
    print(f'rows={len(rows)} traffic_rows={len(traffic_records)} workload_rows={len(workload_records)}')
    if args.output_manifest:
        print(f'Saved manifest to {args.output_manifest}')


if __name__ == '__main__':
    main()
