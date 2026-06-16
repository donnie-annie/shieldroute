import json
import os
import subprocess
import statistics
import time

def run_evaluation():
    base_dir = "/Users/bin/shieldroute/macro-v0.1"
    macro_dir = os.path.join(base_dir, "macro")
    output_dir = os.path.join(macro_dir, "analysis", "baseline_results_high_load")
    os.makedirs(output_dir, exist_ok=True)
    
    seeds = [1, 2, 3, 4, 5]
    env_steps = 5000
    
    methods = [
        ("random_node", None),
        ("sp_node", None),
        ("rl_extreme", os.path.join(macro_dir, "model/aligned_high_load_model/macro_policy.pth")),
    ]
    
    results_summary = {}
    
    for method_name, model_path in methods:
        print(f"\nEvaluating Method: {method_name}...")
        method_results = []
        
        for seed in seeds:
            output_json = os.path.join(output_dir, f"{method_name}_seed{seed}.json")
            
            cmd = [
                "python3", "main.py",
                "--scenario", "cpn_macro",
                "--mode", "test",
                "--env-name", "Abi",
                "--task-config", "./configs/cpn_task.yaml",
                "--train-config", "./configs/cpn_train_fast.yaml",
                "--num-env-steps", str(env_steps),
                "--task-seed", str(seed),
                "--save-metrics-json", output_json,
                "--no-cuda"
            ]
            
            if method_name != "rl_extreme":
                cmd.extend(["--benchmark-mode", method_name])
            else:
                # RL mode
                cmd.extend(["--model-load-path", os.path.dirname(model_path)])
                cmd.extend(["--benchmark-mode", "none"])
            
            # Set env var for NO GAT to match training
            env = os.environ.copy()
            env["ABLATION_NO_GAT"] = "1"
            
            start_time = time.time()
            subprocess.run(cmd, cwd=macro_dir, check=True, env=env)
            elapsed = time.time() - start_time
            print(f"  Seed {seed} finished in {elapsed:.2f}s")
            
            with open(output_json, 'r') as f:
                method_results.append(json.load(f))
        
        # Aggregate statistics
        success_rates = [r['scheduling_success_rate'] for r in method_results]
        completion_times = [r['completion_time'] for r in method_results]
        
        results_summary[method_name] = {
            "success_rate_mean": statistics.mean(success_rates),
            "success_rate_std": statistics.pstdev(success_rates) if len(success_rates) > 1 else 0.0,
            "completion_time_mean": statistics.mean(completion_times),
            "completion_time_std": statistics.pstdev(completion_times) if len(completion_times) > 1 else 0.0
        }
    
    # Final Table Output
    summary_path = os.path.join(output_dir, "final_comparison.json")
    with open(summary_path, 'w') as f:
        json.dump(results_summary, f, indent=4)
    
    print("\n" + "="*50)
    print("FINAL COMPARISON RESULTS (High Load 150-Node)")
    print("="*50)
    print(f"{'Method':<15} | {'Success Rate (%)':<20} | {'Completion Time (s)':<20}")
    print("-" * 60)
    for method, stats in results_summary.items():
        sr = f"{stats['success_rate_mean']*100:.2f} ± {stats['success_rate_std']*100:.2f}"
        ct = f"{stats['completion_time_mean']:.3f} ± {stats['completion_time_std']:.3f}"
        print(f"{method:<15} | {sr:<20} | {ct:<20}")
    print("="*50)

if __name__ == "__main__":
    run_evaluation()
