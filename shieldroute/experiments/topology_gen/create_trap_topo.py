import os

def create_trap_topology():
    topo_dir = 'topology/Bottleneck_Trap_20'
    os.makedirs(topo_dir, exist_ok=True)
    
    # Nodes: 20 total. Wait, cpn_env load_topology uses 1-based indices!
    # Let's use 1-based indexing in the Graph.txt
    # Node 1: Source
    # Node 2: Honey Pot Trap
    # Node 3: Safe Route Entrance
    # Node 4: Compute node behind trap
    # Nodes 5..20: Compute nodes behind safe route
    
    edges = [
        (1, 2, 1.0, 1000.0, 0.0),    # 1->2 (Trap entry): delay 1ms
        (2, 4, 30.0, 50.0, 0.0),     # 2->4 (Trap exit): delay 30ms, BW 50
        (1, 3, 2.0, 1000.0, 0.0),    # 1->3 (Safe entry): delay 2ms
    ]
    for i in range(5, 21):     
        edges.append((3, i, 2.0, 500.0, 0.0)) # 3->others (Safe haven): excellent, delay 2ms, BW 500Gbps

    edge_num = len(edges)
    
    with open(f'{topo_dir}/Graph.txt', 'w') as f:
        f.write(f"20 {edge_num}\n")
        for u, v, d, c, l in edges:
            f.write(f"{u} {v} {d} {c} {l}\n")
            
    with open(f'{topo_dir}/Compute.txt', 'w') as f:
        f.write("node_id,is_compute,role,total_compute\n")
        f.write("0,0,transit,0.0\n")
        f.write("1,0,transit,0.0\n")
        f.write("2,0,transit,0.0\n")
        f.write("3,1,edge,10.0\n")  # Trap compute node
        for i in range(4, 20):
            f.write(f"{i},1,edge,1000.0\n") # Safe compute nodes

if __name__ == '__main__':
    create_trap_topology()
    print("Created Bottleneck_Trap_20 topology.")
