import networkx as nx
import os
import math

def generate_waxman_mec(num_nodes=150, alpha=0.4, beta=0.1):
    os.makedirs('../topology/Waxman_MEC_150', exist_ok=True)
    
    # Generate graph and assure connectivity
    G = nx.waxman_graph(num_nodes, beta=beta, alpha=alpha, seed=42)
    comps = list(nx.connected_components(G))
    largest_c = max(comps, key=len)
    G = G.subgraph(largest_c).copy()
    G = nx.convert_node_labels_to_integers(G)
    
    num_nodes = G.number_of_nodes()
    
    # Assign topology
    with open('../topology/Waxman_MEC_150/Topology.txt', 'w') as f:
        f.write('src,dst,bandwidth\n')
        for u, v in G.edges():
            # Standard backhaul link
            f.write(f'{u},{v},1000\n')
            f.write(f'{v},{u},1000\n') # ensure bidirectionality

    # Compute Centrality mapping
    deg_centrality = nx.degree_centrality(G)
    sorted_nodes = sorted(deg_centrality.items(), key=lambda x: x[1], reverse=True)
    
    # Allocate Roles
    with open('../topology/Waxman_MEC_150/Compute.txt', 'w') as f:
        f.write('node_id,is_compute,role,total_compute\n')
        for rank, (node_id, centrality) in enumerate(sorted_nodes):
            if rank < 5:
                # Top 5: Core Cloud
                f.write(f'{node_id},1,cloud,500\n')
            elif rank < 20:
                # Next 15: Edge MEC
                f.write(f'{node_id},1,edge,50\n')
            else:
                # Rest: Access / Transit
                f.write(f'{node_id},0,transit,0\n')

    print(f'Waxman_MEC_150 Generated. Total Nodes: {num_nodes}.')

if __name__ == "__main__":
    generate_waxman_mec()
