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
            delay = random.uniform(1.0, 10.0)
            capacity = 128.0
            # Scale-free or large Waxman: high degree nodes get high capacity links
            if G.degree(u) > 15 or G.degree(v) > 15:
                capacity = 1280.0
            f.write(f"{u+1} {v+1} {delay:.1f} {capacity:.1f} 0.0\n")
            
    compute_path = os.path.join(base_dir, "Compute.txt")
    degrees = sorted(G.degree, key=lambda x: x[1], reverse=True)
    # 5% Cloud (50), 15% Edge (150)
    cloud_count = 50
    edge_count = 150
    cloud_nodes = [d[0] for d in degrees[:cloud_count]]
    edge_nodes = [d[0] for d in degrees[cloud_count:cloud_count+edge_count]]
    
    with open(compute_path, 'w') as f:
        f.write("node_id,is_compute,role,total_compute\n")
        for i in range(node_num):
            if i in cloud_nodes:
                f.write(f"{i},1,cloud,512.0\n")
            elif i in edge_nodes:
                f.write(f"{i},1,edge,100.0\n") # slightly higher edge cap for massive scale?
            else:
                f.write(f"{i},0,transit,0.0\n")
    print(f"✅ Generated {topo_name}: {node_num} nodes, {len(edges)} edges.")

def main():
    # 1. Waxman 1000
    print("Generating Waxman-1000 (Complex Geographical)...")
    for i in range(20):
        # Slightly more dense for 1000 nodes to ensure reliable connectivity
        W = nx.waxman_graph(1000, alpha=0.3, beta=0.08)
        if nx.is_connected(W):
            break
    generate_and_save("Waxman_MEC_1000", W, 1000)
    
    # 2. Barabasi-Albert 1000
    print("Generating BA-1000 (Scale-Free Hub-Centric)...")
    BA = nx.barabasi_albert_graph(1000, 3)
    generate_and_save("BA_MEC_1000", BA, 1000)

if __name__ == "__main__":
    main()
