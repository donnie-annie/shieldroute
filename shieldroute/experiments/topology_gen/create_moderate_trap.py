import os
import networkx as nx

def generate_moderate_trap_75():
    topo_dir = 'topology/Moderate_Trap_75'
    os.makedirs(topo_dir, exist_ok=True)
    
    # 75 Nodes total.
    # 0-14: Source (Transit)
    # 15-29: Trap Transit (Transit)
    # 30-44: Trap Bait (Edge, tiny compute)
    # 45-59: Safe Transit (Transit)
    # 60-74: Safe Core (Cloud, huge compute)
    
    num_branches = 15
    edges_list = []
    compute_nodes = []
    
    # Core Backbone (Safe Clouds 60-74)
    # Connect them thickly like Waxman dense core so GAT-2 recognizes the "Cloud Backbone" motif.
    core_G = nx.barabasi_albert_graph(15, m=3, seed=88)
    for u, v in core_G.edges():
        edges_list.append((60+u+1, 60+v+1, 2.0, 1000.0, 0.0))
        edges_list.append((60+v+1, 60+u+1, 2.0, 1000.0, 0.0))
        
    for i in range(15):
        # Safe Clouds
        compute_nodes.append((60+i+1, 1, 'cloud', 500.0))
        # Safe Transits
        compute_nodes.append((45+i+1, 0, 'transit', 0.0))
        # Trap Baits
        compute_nodes.append((30+i+1, 1, 'edge', 5.0))
        # Trap Transits
        compute_nodes.append((15+i+1, 0, 'transit', 0.0))
        # Sources
        compute_nodes.append((0+i+1, 0, 'transit', 0.0))
        
    for i in range(15):
        # 1. Source to Trap Transit (The 1ms Siren)
        edges_list.append((i+1, 15+i+1, 1.0, 1000.0, 0.0))
        edges_list.append((15+i+1, i+1, 1.0, 1000.0, 0.0))
        
        # 2. Trap Transit to Trap Bait (The terrible continuation)
        edges_list.append((15+i+1, 30+i+1, 15.0, 50.0, 0.0))
        edges_list.append((30+i+1, 15+i+1, 15.0, 50.0, 0.0))
        
        # 3. Source to Safe Transit (The 5ms Safe Route)
        # Give it slightly higher bandwidth to be tempting to long-term reward
        edges_list.append((i+1, 45+i+1, 5.0, 1000.0, 0.0))
        edges_list.append((45+i+1, i+1, 5.0, 1000.0, 0.0))
        
        # 4. Safe Transit to Safe Core Cloud
        # We map Safe Transit i to Safe Cloud i, plus a random neighbor to give it density.
        edges_list.append((45+i+1, 60+i+1, 2.0, 1000.0, 0.0))
        edges_list.append((60+i+1, 45+i+1, 2.0, 1000.0, 0.0))
        
        random_cloud = (i + 5) % 15
        edges_list.append((45+i+1, 60+random_cloud+1, 3.0, 1000.0, 0.0))
        edges_list.append((60+random_cloud+1, 45+i+1, 3.0, 1000.0, 0.0))
        
        # Add lateral links between Safe Transits to ensure high graph connectivity 
        # (This prevents GAT-2 from seeing it as a disconnected pure tree and freaking out)
        next_t = (i + 1) % 15
        edges_list.append((45+i+1, 45+next_t+1, 2.0, 1000.0, 0.0))
        edges_list.append((45+next_t+1, 45+i+1, 2.0, 1000.0, 0.0))
        
    num_nodes = 75
    num_edges = len(edges_list)
    
    with open(os.path.join(topo_dir, 'Topology.txt'), 'w') as f:
        f.write(f"{num_nodes} {num_edges}\n")
        for u, v, d, b, l in edges_list:
            f.write(f"{u} {v} {d:.2f} {b:.2f} {l:.2f}\n")
            
    with open(os.path.join(topo_dir, 'Compute.txt'), 'w') as f:
        f.write("node_id,is_compute,role,total_compute\n")
        # Python uses 0-indexed Node IDs for Compute.txt !
        # Sort them by node ID for sanity
        compute_nodes.sort(key=lambda x: x[0])
        for u, is_c, role, cap in compute_nodes:
            f.write(f"{u-1},{is_c},{role},{cap}\n")
            
    print(f"Generated Moderate_Trap_75 with {num_nodes} nodes and {num_edges} edges.")

if __name__ == '__main__':
    generate_moderate_trap_75()
