import os
import subprocess
import json
import sys

TOPOLOGIES = [
    'Abi',
    'GEA',
    'DialtelecomCz',
    'Waxman_MEC_150',
    'Labyrinth_MEC_200',
    'Waxman_MEC_300'
]

MODEL_PATH = 'log/dia_opt_model'
NUM_TASKS = 2000
OUTPUT_DIR = 'shieldroute/analysis/cross_topo_sweep'
SUMMARY_FILE = 'RELAXED_CROSS_TOPO_REPORT.md'

def run_eval():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    results = {}

    print(f"Starting cross-topology audit using model: {MODEL_PATH}")
    
    for topo in TOPOLOGIES:
        out_json = os.path.join(OUTPUT_DIR, f"{topo}_metrics.json")
        print(f"--> Evaluating {topo}...")
        
        cmd = [
            sys.executable,
            'shieldroute/main.py',
            '--scenario', 'cpn_macro',
            '--mode', 'test',
            '--env-name', topo,
            '--num-env-steps', str(NUM_TASKS),
            '--model-load-path', MODEL_PATH,
            '--no-cuda',
            '--save-metrics-json', out_json
        ]
        
        try:
            subprocess.run(cmd, check=True, capture_output=True)
            with open(out_json, 'r') as f:
                results[topo] = json.load(f)
        except Exception as e:
            print(f"Failed to evaluate {topo}: {e}")

    generate_report(results)

def generate_report(results):
    lines = [
        "# Cross-Topology Performance Audit Report",
        f"**Model Baseline**: `{MODEL_PATH}`",
        f"**Evaluation tasks**: {NUM_TASKS} per topology",
        "",
        "| Topology | Success Rate | Avg Completion | Avg Tx | Avg Comp | Fail: No Legal | Fail: Max Hops |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |"
    ]

    for topo in TOPOLOGIES:
        if topo not in results:
            lines.append(f"| {topo} | FAILED | - | - | - | - | - |")
            continue
            
        m = results[topo]
        sr = m.get('scheduling_success_rate', 0.0) * 100
        comp = m.get('completion_time', 0.0)
        tx = m.get('tx_delay', 0.0)
        c = m.get('compute_delay', 0.0)
        fr = m.get('fail_reasons', {})
        no_legal = fr.get('no_legal_action', 0)
        max_hops = fr.get('max_hops_exceeded', 0)

        lines.append(f"| {topo} | {sr:.1f}% | {comp:.2f}s | {tx:.2f}s | {c:.2f}s | {no_legal} | {max_hops} |")

    lines.append("\n## Per-Type Success Breakdown")
    lines.append("| Topology | CMT Success | CIT Success | HT Success |")
    lines.append("| :--- | :--- | :--- | :--- |")
    
    for topo in TOPOLOGIES:
        if topo not in results:
            continue
        m = results[topo]
        bt = m.get('by_type', {})
        
        def get_sr(t):
            d = bt.get(t, {})
            return (d.get('success', 0) / max(1, d.get('count', 0))) * 100
            
        cmt = get_sr('CMT')
        cit = get_sr('CIT')
        ht = get_sr('HT')
        
        lines.append(f"| {topo} | {cmt:.1f}% | {cit:.1f}% | {ht:.1f}% |")

    with open(SUMMARY_FILE, 'w') as f:
        f.write("\n".join(lines))
    
    print(f"\nReport generated: {SUMMARY_FILE}")

if __name__ == '__main__':
    run_eval()
