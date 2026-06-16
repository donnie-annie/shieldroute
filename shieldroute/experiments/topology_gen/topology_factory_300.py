import networkx as nx
import os
import random

def generate_and_save(topo_name, G, node_num):
    base_dir = f"topology/{topo_name}"
    os.makedirs(base_dir, exist_ok=True)
    
    topo_path = os.path.join(base_dir, "Topology.txt")
    edges = list(G.edges())
    with open(topo_path, 'w') as f:
        f.write(f"{node_num} {len(edges)}\n")
        for u, v in edges:
            delay = random.uniform(1.0, 8.0)
            capacity = 128.0
            if G.degree(u) > 10 or G.degree(v) > 10:
                capacity = 1280.0
            f.write(f"{u+1} {v+1} {delay:.1f} {capacity:.1f} 0.0\n")
            
    compute_path = os.path.join(base_dir, "Compute.txt")
    degrees = sorted(G.degree, key=lambda x: x[1], reverse=True)
    cloud_count = 15
    edge_count = 45
    cloud_nodes = [d[0] for d in degrees[:cloud_count]]
    edge_nodes = [d[0] for d in degrees[cloud_count:cloud_count+edge_count]]
    
    with open(compute_path, 'w') as f:
        f.write("node_id,is_compute,role,total_compute\n")
        for i in range(node_num):
            if i in cloud_nodes:
                f.write(f"{i},1,cloud,512.0\n")
            elif i in edge_nodes:
                f.write(f"{i},1,edge,50.0\n")
            else:
                f.write(f"{i},0,transit,0.0\n")
    print(f"✅ Generated {topo_name}: {node_num} nodes, {len(edges)} edges.")

def main():
    # 1. Waxman 300 - Aggressive parameters for connectivity
    print("Generating Waxman-300...")
    for _ in range(20):
        W = nx.waxman_graph(300, alpha=0.3, beta=0.1)
        if nx.is_connected(W):
            break
    generate_and_save("Waxman_MEC_300", W, 300)
    
    # 2. Barabasi-Albert 300
    print("Generating BA-300...")
    BA = nx.barabasi_albert_graph(300, 3)
    generate_and_save("BA_MEC_300", BA, 300)

if __name__ == "__main__":
    main()
