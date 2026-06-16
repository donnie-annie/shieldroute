import argparse
import csv
import hashlib
import json
import math
import os
from collections import deque


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
MACRO_ROOT = os.path.abspath(os.path.join(THIS_DIR, '../..'))
REPO_ROOT = os.path.abspath(os.path.join(MACRO_ROOT, '..'))
BASE_FIELDS = [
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
EXTRA_FIELDS = [
    'source_trace_id',
    'source_src',
    'source_dst',
    'target_topology',
    'source_anchor',
    'destination_anchor',
    'source_cluster_size',
    'destination_cluster_size',
    'expansion_strategy',
]


def resolve_path(path):
    if path is None:
        return None
    if os.path.isabs(path):
        return path
    candidates = [
        os.path.abspath(path),
        os.path.join(REPO_ROOT, path),
        os.path.join(THIS_DIR, path),
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return os.path.abspath(path)


def stable_int(*parts):
    text = '|'.join(str(part) for part in parts)
    digest = hashlib.md5(text.encode('utf-8')).hexdigest()
    return int(digest[:12], 16)


def to_float(value, default=0.0):
    try:
        if value in ('', None):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def to_int(value, default=0):
    try:
        if value in ('', None):
            return default
        return int(float(value))
    except (TypeError, ValueError):
        return default


def load_topology(topology_name):
    topo_dir = os.path.join(REPO_ROOT, 'topology', topology_name)
    topo_file = os.path.join(topo_dir, 'Topology.txt')
    compute_file = os.path.join(topo_dir, 'Compute.txt')
    with open(topo_file, 'r') as f:
        first = f.readline().strip().split()
        node_count = int(first[0])
        edge_count = int(first[1])
        adj = [[] for _ in range(node_count)]
        for _ in range(edge_count):
            raw = f.readline().strip().split()
            if len(raw) < 2:
                continue
            u = int(float(raw[0])) - 1
            v = int(float(raw[1])) - 1
            if 0 <= u < node_count and 0 <= v < node_count:
                adj[u].append(v)
                adj[v].append(u)
    for idx in range(node_count):
        adj[idx] = sorted(set(adj[idx]))

    roles = ['transit'] * node_count
    is_compute = [0] * node_count
    total_compute = [0.0] * node_count
    if os.path.exists(compute_file):
        with open(compute_file, newline='') as f:
            for row in csv.DictReader(f):
                node_id = int(row['node_id'])
                if 0 <= node_id < node_count:
                    roles[node_id] = row.get('role', 'transit')
                    is_compute[node_id] = int(float(row.get('is_compute', 0)))
                    total_compute[node_id] = to_float(row.get('total_compute'), 0.0)

    return {
        'name': topology_name,
        'node_count': node_count,
        'adj': adj,
        'degrees': [len(neighbors) for neighbors in adj],
        'roles': roles,
        'is_compute': is_compute,
        'total_compute': total_compute,
    }


def bfs_distances(adj, source):
    dist = [-1] * len(adj)
    q = deque([source])
    dist[source] = 0
    while q:
        u = q.popleft()
        for v in adj[u]:
            if dist[v] >= 0:
                continue
            dist[v] = dist[u] + 1
            q.append(v)
    return dist


def select_anchors(topology, anchor_count, min_distance=2):
    degrees = topology['degrees']
    roles = topology['roles']
    is_compute = topology['is_compute']
    total_compute = topology['total_compute']
    adj = topology['adj']
    base_scores = {}
    max_compute = max(max(total_compute), 1.0)
    max_degree = max(max(degrees), 1)
    for node in range(topology['node_count']):
        role_bonus = 2.0 if roles[node] == 'cloud' else (1.0 if is_compute[node] else 0.0)
        compute_score = float(total_compute[node]) / max_compute
        degree_score = float(degrees[node]) / max_degree
        base_scores[node] = role_bonus + compute_score + degree_score

    first = max(range(topology['node_count']), key=lambda node: (base_scores[node], degrees[node], -node))
    selected = [first]
    min_dists = bfs_distances(adj, first)
    min_dists = [dist if dist >= 0 else topology['node_count'] for dist in min_dists]

    while len(selected) < anchor_count:
        candidates = [node for node in range(topology['node_count']) if node not in selected]
        preferred = [node for node in candidates if min_dists[node] >= int(min_distance)]
        pool = preferred if preferred else candidates
        node = max(pool, key=lambda item: (min_dists[item], base_scores[item], degrees[item], -item))
        selected.append(node)
        new_dists = bfs_distances(adj, node)
        for idx, dist in enumerate(new_dists):
            if dist < 0:
                continue
            min_dists[idx] = min(min_dists[idx], dist)
    return selected[:anchor_count]


def assign_clusters(topology, anchors):
    adj = topology['adj']
    cluster_of_node = [-1] * topology['node_count']
    dist = [-1] * topology['node_count']
    q = deque()
    for anchor_idx, node in enumerate(anchors):
        cluster_of_node[node] = anchor_idx
        dist[node] = 0
        q.append(node)
    while q:
        u = q.popleft()
        for v in adj[u]:
            if cluster_of_node[v] >= 0:
                continue
            cluster_of_node[v] = cluster_of_node[u]
            dist[v] = dist[u] + 1
            q.append(v)

    clusters = [[] for _ in anchors]
    for node, cluster_idx in enumerate(cluster_of_node):
        if cluster_idx < 0:
            nearest = stable_int(node, 'fallback') % len(anchors)
            clusters[nearest].append(node)
        else:
            clusters[cluster_idx].append(node)
    return clusters, cluster_of_node


def assign_balanced_clusters(topology, anchors, balance_factor):
    node_count = topology['node_count']
    capacity = max(1, int(math.ceil((node_count / max(1, len(anchors))) * float(balance_factor))))
    anchor_dists = [bfs_distances(topology['adj'], anchor) for anchor in anchors]
    clusters = [[] for _ in anchors]
    cluster_of_node = [-1] * node_count
    anchor_set = set(anchors)

    for anchor_idx, anchor in enumerate(anchors):
        clusters[anchor_idx].append(anchor)
        cluster_of_node[anchor] = anchor_idx

    node_order = []
    for node in range(node_count):
        if node in anchor_set:
            continue
        distances = [dist[node] if dist[node] >= 0 else node_count for dist in anchor_dists]
        node_order.append((min(distances), node))
    node_order.sort(key=lambda item: (-item[0], item[1]))

    for _, node in node_order:
        distances = [dist[node] if dist[node] >= 0 else node_count for dist in anchor_dists]
        ranked = sorted(range(len(anchors)), key=lambda idx: (distances[idx], len(clusters[idx]), idx))
        chosen = None
        for cluster_idx in ranked:
            if len(clusters[cluster_idx]) < capacity:
                chosen = cluster_idx
                break
        if chosen is None:
            chosen = ranked[0]
        clusters[chosen].append(node)
        cluster_of_node[node] = chosen

    return clusters, cluster_of_node


def endpoint_candidates(topology, cluster_nodes, include_compute=False):
    degrees = topology['degrees']
    roles = topology['roles']
    is_compute = topology['is_compute']
    candidates = []
    for node in cluster_nodes:
        if not include_compute and is_compute[node] and roles[node] == 'cloud':
            continue
        candidates.append(node)
    if not candidates:
        candidates = list(cluster_nodes)
    candidates.sort(key=lambda node: (degrees[node], is_compute[node], node))
    return candidates


def choose_endpoint(topology, clusters, source_node, trace_id, seed, salt, include_compute=False):
    cluster_idx = int(source_node) % len(clusters)
    candidates = endpoint_candidates(topology, clusters[cluster_idx], include_compute=include_compute)
    if not candidates:
        return int(source_node) % topology['node_count'], cluster_idx
    idx = stable_int(trace_id, source_node, seed, salt) % len(candidates)
    return candidates[idx], cluster_idx


def read_rows(path):
    with open(resolve_path(path), newline='') as f:
        return list(csv.DictReader(f))


def write_rows(path, rows):
    path = resolve_path(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fields = list(BASE_FIELDS)
    for field in EXTRA_FIELDS:
        if field not in fields:
            fields.append(field)
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, '') for field in fields})


def infer_source_node_count(rows):
    max_node = 0
    for row in rows:
        max_node = max(max_node, to_int(row.get('src'), 0), to_int(row.get('dst'), 0))
    return max_node + 1


def expand_rows(
    rows,
    topology,
    source_node_count,
    num_tasks,
    seed,
    min_anchor_distance=2,
    balance_factor=0.0,
    bandwidth_scale=1.0,
    data_scale=1.0,
    compute_scale=1.0,
    min_compute_scale=1.0,
    deadline_scale=1.0,
    arrival_jitter=0.0,
    include_compute_endpoints=False,
):
    anchors = select_anchors(topology, source_node_count, min_distance=min_anchor_distance)
    if balance_factor and balance_factor > 0.0:
        clusters, _ = assign_balanced_clusters(topology, anchors, balance_factor)
    else:
        clusters, _ = assign_clusters(topology, anchors)
    output_count = int(num_tasks) if num_tasks > 0 else len(rows)
    expanded = []

    for out_idx in range(output_count):
        source = rows[out_idx % len(rows)]
        source_trace_id = source.get('trace_id', out_idx)
        source_src = to_int(source.get('src'), 0) % source_node_count
        source_dst = to_int(source.get('dst'), source_src + 1) % source_node_count
        target_src, source_cluster_idx = choose_endpoint(
            topology,
            clusters,
            source_src,
            source_trace_id,
            seed,
            f'src-{out_idx}',
            include_compute=include_compute_endpoints,
        )
        target_dst, dest_cluster_idx = choose_endpoint(
            topology,
            clusters,
            source_dst,
            source_trace_id,
            seed,
            f'dst-{out_idx}',
            include_compute=include_compute_endpoints,
        )
        if target_dst == target_src and topology['node_count'] > 1:
            target_dst = (target_dst + 1) % topology['node_count']

        row = dict(source)
        row['trace_id'] = out_idx
        row['arrival_time'] = f"{to_float(source.get('arrival_time'), out_idx) + float(arrival_jitter) * out_idx:.6f}"
        row['src'] = int(target_src)
        row['dst'] = int(target_dst)
        row['data_size'] = f"{max(1e-6, to_float(source.get('data_size'), 1.0) * float(data_scale)):.6f}"
        row['bandwidth_demand'] = f"{max(1e-6, to_float(source.get('bandwidth_demand'), 1.0) * float(bandwidth_scale)):.6f}"
        row['compute_workload'] = f"{max(1e-6, to_float(source.get('compute_workload'), 1.0) * float(compute_scale)):.6f}"
        row['deadline'] = f"{max(1e-6, to_float(source.get('deadline'), 1.0) * float(deadline_scale)):.6f}"
        row['min_compute'] = f"{max(1e-6, to_float(source.get('min_compute'), 1.0) * float(min_compute_scale)):.6f}"
        row['source_trace_id'] = source_trace_id
        row['source_src'] = source_src
        row['source_dst'] = source_dst
        row['target_topology'] = topology['name']
        row['source_anchor'] = anchors[source_cluster_idx]
        row['destination_anchor'] = anchors[dest_cluster_idx]
        row['source_cluster_size'] = len(clusters[source_cluster_idx])
        row['destination_cluster_size'] = len(clusters[dest_cluster_idx])
        row['expansion_strategy'] = 'anchor_cluster_degree_endpoint'
        expanded.append(row)

    manifest = {
        'target_topology': topology['name'],
        'target_node_count': topology['node_count'],
        'source_node_count': source_node_count,
        'input_rows': len(rows),
        'output_rows': len(expanded),
        'seed': seed,
        'min_anchor_distance': min_anchor_distance,
        'balance_factor': balance_factor,
        'bandwidth_scale': bandwidth_scale,
        'data_scale': data_scale,
        'compute_scale': compute_scale,
        'min_compute_scale': min_compute_scale,
        'deadline_scale': deadline_scale,
        'anchor_count': len(anchors),
        'anchors': anchors,
        'cluster_size_min': min(len(cluster) for cluster in clusters),
        'cluster_size_max': max(len(cluster) for cluster in clusters),
        'cluster_size_mean': sum(len(cluster) for cluster in clusters) / max(1, len(clusters)),
        'strategy': 'Select high-degree/high-compute spread anchors; assign target nodes to nearest or capacity-balanced anchor clusters; sample edge-biased endpoints within each anchor cluster.',
    }
    return expanded, manifest


def main():
    parser = argparse.ArgumentParser(description='Expand a normalized real-trace workload onto a larger target topology.')
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--output-manifest', default=None)
    parser.add_argument('--target-topology', required=True)
    parser.add_argument('--source-node-count', type=int, default=0)
    parser.add_argument('--num-tasks', type=int, default=0)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--min-anchor-distance', type=int, default=2)
    parser.add_argument('--balance-factor', type=float, default=0.0,
                        help='Optional soft capacity multiplier for balanced anchor clusters; 0 keeps nearest-anchor assignment.')
    parser.add_argument('--bandwidth-scale', type=float, default=1.0)
    parser.add_argument('--data-scale', type=float, default=1.0)
    parser.add_argument('--compute-scale', type=float, default=1.0)
    parser.add_argument('--min-compute-scale', type=float, default=1.0)
    parser.add_argument('--deadline-scale', type=float, default=1.0)
    parser.add_argument('--arrival-jitter', type=float, default=0.0)
    parser.add_argument('--include-compute-endpoints', action='store_true')
    args = parser.parse_args()

    rows = read_rows(args.input)
    if not rows:
        raise ValueError(f'Input trace is empty: {args.input}')
    source_node_count = int(args.source_node_count) if args.source_node_count > 0 else infer_source_node_count(rows)
    topology = load_topology(args.target_topology)
    expanded, manifest = expand_rows(
        rows,
        topology,
        source_node_count,
        args.num_tasks,
        args.seed,
        min_anchor_distance=args.min_anchor_distance,
        balance_factor=args.balance_factor,
        bandwidth_scale=args.bandwidth_scale,
        data_scale=args.data_scale,
        compute_scale=args.compute_scale,
        min_compute_scale=args.min_compute_scale,
        deadline_scale=args.deadline_scale,
        arrival_jitter=args.arrival_jitter,
        include_compute_endpoints=args.include_compute_endpoints,
    )
    write_rows(args.output, expanded)
    if args.output_manifest:
        manifest['input'] = args.input
        manifest['output'] = args.output
        os.makedirs(os.path.dirname(resolve_path(args.output_manifest)), exist_ok=True)
        with open(resolve_path(args.output_manifest), 'w') as f:
            json.dump(manifest, f, indent=2)
    print(f"Saved expanded trace to {args.output}")
    print(
        f"rows={len(expanded)} target={args.target_topology} "
        f"nodes={topology['node_count']} anchors={source_node_count}"
    )
    if args.output_manifest:
        print(f"Saved manifest to {args.output_manifest}")


if __name__ == '__main__':
    main()
