import os
import networkx as nx

def generate_labyrinth_200():
    topo_dir = 'topology/Labyrinth_MEC_200'
    os.makedirs(topo_dir, exist_ok=True)
    
    # Layer 0: Source Nodes (0 to 49)
    # Layer 1: Trap Antennae
    # Layer 2: Safe Hubs -> Super Clouds
    
    num_sources = 50
    edges_list = []
    compute_nodes = []
    
    # Core Backbone (Safe Hubs)
    # Give them a connected structure so it's a real network.
    hubs_G = nx.barabasi_albert_graph(20, m=2, seed=42)
    hub_start = num_sources # 50
    for u, v in hubs_G.edges():
        edges_list.append((hub_start+u+1, hub_start+v+1, 5.0, 1000.0, 0.0))
        edges_list.append((hub_start+v+1, hub_start+u+1, 5.0, 1000.0, 0.0))
        
    for i in range(20):
        # Hubs are transit
        compute_nodes.append((hub_start+i+1, 0, 'transit', 0.0))
        
    # Super Clouds
    cloud_start = hub_start + 20 # 70
    for i in range(5):
        compute_nodes.append((cloud_start+i+1, 1, 'cloud', 1000.0))
        # Each cloud connects to a few hubs
        for h in [i*4, i*4+1, i*4+2, i*4+3]:
            edges_list.append((cloud_start+i+1, hub_start+h+1, 1.0, 1000.0, 0.0))
            edges_list.append((hub_start+h+1, cloud_start+i+1, 1.0, 1000.0, 0.0))
            
    # Source Nodes and Trap Branches
    trap_start = cloud_start + 5 # 75
    node_idx = trap_start
    
    for src in range(num_sources):
        # Source is transit
        compute_nodes.append((src+1, 0, 'transit', 0.0))
        
        # Connect Source to a Safe Hub (Delay 5ms - The "Ugly" Safe Path)
        hub_tgt = src % 20
        edges_list.append((src+1, hub_start+hub_tgt+1, 5.0, 1000.0, 0.0))
        edges_list.append((hub_start+hub_tgt+1, src+1, 5.0, 1000.0, 0.0))
        
        # Create Trap Branch
        t1 = node_idx
        t2 = node_idx + 1
        edge = node_idx + 2
        node_idx += 3
        
        # Source to Trap t1 (Delay 1ms - The "Beautiful" Siren Path)
        # MLP will always pick this 1ms transit link over the 5ms safe transit link!
        edges_list.append((src+1, t1+1, 1.0, 1000.0, 0.0))
        edges_list.append((t1+1, src+1, 1.0, 1000.0, 0.0))
        
        # t1 to t2 (Trap deepens)
        edges_list.append((t1+1, t2+1, 15.0, 100.0, 0.0))
        edges_list.append((t2+1, t1+1, 15.0, 100.0, 0.0))
        
        # t2 to edge (Dead end)
        edges_list.append((t2+1, edge+1, 15.0, 100.0, 0.0))
        edges_list.append((edge+1, t2+1, 15.0, 100.0, 0.0))
        
        compute_nodes.append((t1+1, 0, 'transit', 0.0))
        compute_nodes.append((t2+1, 0, 'transit', 0.0))
        # Extremely small compute!
        compute_nodes.append((edge+1, 1, 'edge', 1.0))
        
    num_nodes = node_idx
    num_edges = len(edges_list)
    
    with open(os.path.join(topo_dir, 'Topology.txt'), 'w') as f:
        f.write(f"{num_nodes} {num_edges}\n")
        for u, v, d, b, l in edges_list:
            f.write(f"{u} {v} {d:.2f} {b:.2f} {l:.2f}\n")
            
    with open(os.path.join(topo_dir, 'Compute.txt'), 'w') as f:
        f.write("node_id,is_compute,role,total_compute\n")
        # Python uses 0-indexed Node IDs for Compute.txt !
        for u, is_c, role, cap in compute_nodes:
            f.write(f"{u-1},{is_c},{role},{cap}\n")
            
    print(f"Generated Labyrinth_MEC_200 with {num_nodes} nodes and {num_edges} edges.")

if __name__ == '__main__':
    generate_labyrinth_200()
