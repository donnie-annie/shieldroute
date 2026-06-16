"""Generate paper-aligned synthetic topology fixtures.

The project stores topology headers as undirected edge counts. The manuscript
table reports directed links, so a header edge count of 570 appears as 1140
directed links in the paper.

Real backbone/ISP fixtures such as Abi, GEA, and DialtelecomCz are intentionally
left unchanged.
"""
from __future__ import annotations

import math
import random
from collections import Counter
from pathlib import Path

import networkx as nx


ROOT = Path(__file__).resolve().parents[3]
TOPOLOGY_DIR = ROOT / 'topology'


def write_topology(name, node_count, edges, attrs=None, positions=None):
    out_dir = TOPOLOGY_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    unique_edges = sorted({tuple(sorted((int(u), int(v)))) for u, v in edges if int(u) != int(v)})
    degrees = Counter()
    for u, v in unique_edges:
        degrees[u] += 1
        degrees[v] += 1

    attrs = attrs or {}
    with (out_dir / 'Topology.txt').open('w') as f:
        f.write(f'{node_count} {len(unique_edges)}\n')
        for u, v in unique_edges:
            if (u, v) in attrs:
                delay, capacity, loss = attrs[(u, v)]
            elif positions is not None:
                x1, y1 = positions[u]
                x2, y2 = positions[v]
                dist = math.hypot(x1 - x2, y1 - y2)
                delay = 1.0 + 9.0 * min(1.0, dist)
                capacity = 1280.0 if max(degrees[u], degrees[v]) >= 8 else 128.0
                loss = 0.0
            else:
                delay = 2.0
                capacity = 1280.0 if max(degrees[u], degrees[v]) >= 8 else 128.0
                loss = 0.0
            f.write(f'{u + 1} {v + 1} {delay:.1f} {capacity:.1f} {loss:.1f}\n')


def write_compute_degree_based(name, node_count, edges, cloud_fraction=0.05, edge_fraction=0.15):
    degrees = Counter()
    for u, v in edges:
        degrees[int(u)] += 1
        degrees[int(v)] += 1
    ranked = [node for node, _deg in sorted(degrees.items(), key=lambda x: (-x[1], x[0]))]
    for node in range(node_count):
        if node not in degrees:
            ranked.append(node)

    cloud_count = max(1, int(round(node_count * cloud_fraction)))
    edge_count = max(1, int(round(node_count * edge_fraction)))
    cloud_nodes = set(ranked[:cloud_count])
    edge_nodes = set(ranked[cloud_count:cloud_count + edge_count])

    out_dir = TOPOLOGY_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / 'Compute.txt').open('w') as f:
        f.write('node_id,is_compute,role,total_compute\n')
        for node in range(node_count):
            if node in cloud_nodes:
                f.write(f'{node},1,cloud,512.0\n')
            elif node in edge_nodes:
                f.write(f'{node},1,edge,100.0\n')
            else:
                f.write(f'{node},0,transit,0.0\n')


def generate_waxman_cloudedge_300():
    node_count = 300
    target_edges = 570
    rng = random.Random(3001140)
    positions = {node: (rng.random(), rng.random()) for node in range(node_count)}
    pairs = []
    max_dist = 0.0
    for u in range(node_count):
        x1, y1 = positions[u]
        for v in range(u + 1, node_count):
            x2, y2 = positions[v]
            dist = math.hypot(x1 - x2, y1 - y2)
            max_dist = max(max_dist, dist)
            pairs.append((dist, u, v))

    parent = list(range(node_count))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra == rb:
            return False
        parent[rb] = ra
        return True

    edges = []
    for dist, u, v in sorted(pairs):
        if union(u, v):
            edges.append((u, v))
        if len(edges) == node_count - 1:
            break

    edge_set = set(edges)
    beta = 0.18
    scored = []
    for dist, u, v in pairs:
        edge = (u, v)
        if edge in edge_set:
            continue
        probability = math.exp(-dist / max(beta * max_dist, 1e-9))
        scored.append((rng.random() / max(probability, 1e-9), u, v))
    for _score, u, v in sorted(scored):
        if len(edge_set) >= target_edges:
            break
        edge_set.add((u, v))
    edges = sorted(edge_set)
    write_topology('Waxman_CloudEdge_300', node_count, edges, positions=positions)
    write_compute_degree_based('Waxman_CloudEdge_300', node_count, edges)


def generate_labyrinth_cloudedge_500():
    rows, cols = 20, 25
    node_count = rows * cols
    target_edges = 544

    def node(row, col):
        return row * cols + col

    edges = []
    for row in range(rows):
        col_range = range(cols - 1) if row % 2 == 0 else range(cols - 1, 0, -1)
        for col in col_range:
            a = node(row, col)
            b = node(row, col + 1) if row % 2 == 0 else node(row, col - 1)
            edges.append(tuple(sorted((a, b))))
        if row + 1 < rows:
            connector_col = cols - 1 if row % 2 == 0 else 0
            edges.append(tuple(sorted((node(row, connector_col), node(row + 1, connector_col)))))

    edge_set = set(edges)
    candidates = []
    for row in range(rows - 1):
        for col in range(cols):
            edge = tuple(sorted((node(row, col), node(row + 1, col))))
            if edge not in edge_set:
                score = ((row * 17 + col * 31) % 97, row, col)
                candidates.append((score, edge))
    for _score, edge in sorted(candidates):
        if len(edge_set) >= target_edges:
            break
        edge_set.add(edge)

    edges = sorted(edge_set)
    write_topology('Labyrinth_CloudEdge_500', node_count, edges)
    write_compute_degree_based('Labyrinth_CloudEdge_500', node_count, edges)


def generate_ba_cloudedge_1000():
    node_count = 1000
    target_edges = 1185
    rng = random.Random(10002369)
    graph = nx.barabasi_albert_graph(node_count, 1, seed=10002369)
    edge_set = {tuple(sorted(edge)) for edge in graph.edges()}

    while len(edge_set) < target_edges:
        degrees = [graph.degree(node) + 1 for node in range(node_count)]
        u = rng.choices(range(node_count), weights=degrees, k=1)[0]
        v = rng.choices(range(node_count), weights=degrees, k=1)[0]
        if u == v:
            continue
        edge = tuple(sorted((u, v)))
        if edge in edge_set:
            continue
        edge_set.add(edge)
        graph.add_edge(u, v)

    edges = sorted(edge_set)
    write_topology('BA_CloudEdge_1000', node_count, edges)
    write_compute_degree_based('BA_CloudEdge_1000', node_count, edges)


def main():
    generate_waxman_cloudedge_300()
    generate_labyrinth_cloudedge_500()
    generate_ba_cloudedge_1000()
    for name in [
        'Waxman_CloudEdge_300',
        'Labyrinth_CloudEdge_500',
        'BA_CloudEdge_1000',
    ]:
        first = (TOPOLOGY_DIR / name / 'Topology.txt').read_text().splitlines()[0]
        print(f'Generated {name}: {first}')


if __name__ == '__main__':
    main()
