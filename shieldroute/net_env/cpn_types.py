"""Core data types and constants for CPN environment."""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


ROLE_TO_ONEHOT = {
    'cloud': [1.0, 0.0, 0.0],
    'edge': [0.0, 1.0, 0.0],
    'transit': [0.0, 0.0, 1.0],
}

TOPO_ALIASES = {
    'Abilene': 'Abi',
    'GEANT': 'GEA',
    'Abi': 'Abi',
    'GEA': 'GEA',
    'DialtelecomCz': 'DialtelecomCz',
    'Waxman_MEC_150': 'Waxman_MEC_150',
    'Waxman_MEC_300': 'Waxman_MEC_300',
    'Waxman-CloudEdge': 'Waxman_CloudEdge_300',
    'Waxman_CloudEdge_300': 'Waxman_CloudEdge_300',
    'BA_MEC_300': 'BA_MEC_300',
    'Waxman_MEC_1000': 'Waxman_MEC_1000',
    'BA_MEC_1000': 'BA_MEC_1000',
    'BA-CloudEdge': 'BA_CloudEdge_1000',
    'BA_CloudEdge_1000': 'BA_CloudEdge_1000',
    'Bottleneck_Trap_20': 'Bottleneck_Trap_20',
    'Labyrinth_MEC_200': 'Labyrinth_MEC_200',
    'Labyrinth-CloudEdge': 'Labyrinth_CloudEdge_500',
    'Labyrinth_CloudEdge_500': 'Labyrinth_CloudEdge_500',
    'Moderate_Trap_75': 'Moderate_Trap_75',
    'Waxman_Sparsified_150': 'Waxman_Sparsified_150',
}

BENCHMARK_MODE_ALIASES = {
    None: 'none',
    '': 'none',
    'none': 'none',
    'random': 'random_node',
    'random_node': 'random_node',
    'sp': 'greedy_sp',
    'sp_node': 'greedy_sp',
    'greedy_sp': 'greedy_sp',
    'shortest_path': 'greedy_sp',
    'wp': 'wp_node',
    'wp_node': 'wp_node',
    'greedy_wp': 'wp_node',
    'widest_path': 'wp_node',
    'safe': 'greedy_safe',
    'safe_node': 'greedy_safe',
    'greedy_safe': 'greedy_safe',
    'deadline_safe': 'greedy_safe',
    'ksp': 'ksp',
    'ksp_safe': 'ksp',
    'greedy_ksp': 'ksp',
    'lag': 'lag',
    'load_aware_greedy': 'lag',
    'greedy_lag': 'lag',
    'gemorl': 'gemorl_offloading',
    'gemorl_offloading': 'gemorl_offloading',
    'gemorl_proxy': 'gemorl_offloading',
    'car_drl': 'car_drl',
    'car-drl': 'car_drl',
    'carcs': 'car_drl',
    'carcs_drl': 'car_drl',
    'carcs_proxy': 'car_drl',
    'balanced': 'greedy_balanced',
    'balanced_safe': 'greedy_balanced',
    'resource_balanced': 'greedy_balanced',
    'greedy_balanced': 'greedy_balanced',
    'horizon': 'greedy_horizon',
    'horizon_safe': 'greedy_horizon',
    'resource_horizon': 'greedy_horizon',
    'greedy_horizon': 'greedy_horizon',
    'milp': 'milp_oracle',
    'oracle': 'milp_oracle',
    'milp_oracle': 'milp_oracle',
}


def normalize_benchmark_mode(mode: str) -> str:
    """Normalize benchmark mode string to canonical form."""
    normalized = BENCHMARK_MODE_ALIASES.get(mode)
    if normalized is None:
        raise ValueError(f'Unsupported benchmark_mode: {mode}')
    return normalized


@dataclass
class CPNTask:
    task_id: int
    src: int
    arrival_time: float
    data_size: float
    bandwidth_demand: float
    compute_workload: float
    deadline: float
    min_compute: float
    task_type: str
    weight_compute: float
    weight_bandwidth: float
    localreward_weight_compute: float
    localreward_weight_bandwidth: float
    globalreward_weight_tx: float
    globalreward_weight_comp: float
    path: List[int] = field(default_factory=list)
    visited_mask: List[float] = field(default_factory=list)
    selected_compute_node: Optional[int] = None
    allocated_compute: float = 0.0
    finish_time: float = 0.0
    tx_delay: float = 0.0
    comp_delay: float = 0.0
    completion_time: float = 0.0
    success: bool = False
    fail_reason: str = ''
    admission_wait_time: float = 0.0
    admission_wait_cycles: int = 0
    memory_demand: float = 0.0
    gpu_demand: float = 0.0
    service_chain_length: int = 1


@dataclass(order=True)
class ReservationRecord:
    finish_time: float
    priority: int
    task_id: int = field(compare=False)
    event_type: str = field(compare=False, default='link_release')
    reserved_links: List[Tuple[int, int, float]] = field(compare=False, default_factory=list)
    reserved_node: int = field(compare=False, default=-1)
    reserved_compute: float = field(compare=False, default=0.0)
    reserved_memory: float = field(compare=False, default=0.0)
    reserved_gpu: float = field(compare=False, default=0.0)


@dataclass
class AdmissionQueueEntry:
    task: CPNTask
    enqueue_time: float
    original_deadline: float
    waited_time: float = 0.0
    wait_cycles: int = 0
