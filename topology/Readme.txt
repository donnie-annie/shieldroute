The topology file directory includes:
1. Directory for topology structure information, e.g., Abi.txt
2. Topology traffic matrix in one line, an n by n matrix where the element in the i-th row and j-th column represents the traffic from node i to node j.

Topology File Structure
The first line contains n and m, representing the number of nodes and links respectively. Links are bidirectional.
The next m lines each represent parameters for a link:
u, v (numbered from 1) w (link weight) c (link bandwidth) loss (link packet loss rate in percentage)
Following this are n binary variables representing whether a node is controlled by a DRL agent.

Paper-aligned topology set
--------------------------
The environment stores bidirectional links as undirected topology-file edges.
Therefore, the runtime `edge_num` reported by `CPNEnv` is `2 * m`.

Use the following topology directories for new paper-facing experiments:

Paper name              Directory                    Nodes  File edges  Runtime directed links
Abilene                 Abi                          11     14          28
GEANT                   GEA                          23     37          74
DialtelecomCz           DialtelecomCz                106    119         238
Waxman-CloudEdge        Waxman_CloudEdge_300         300    570         1140
Labyrinth-CloudEdge     Labyrinth_CloudEdge_500      500    544         1088
BA-CloudEdge            BA_CloudEdge_1000            1000   1185        2370

Legacy generated topology directories such as Waxman_MEC_300,
Labyrinth_MEC_200, BA_MEC_300, Waxman_MEC_1000, and BA_MEC_1000 are retained
for older result traceability. They should not be used for new main paper
tables unless a historical comparison explicitly requires them. The original
GEA and DialtelecomCz fixtures remain active for paper-facing runs.
