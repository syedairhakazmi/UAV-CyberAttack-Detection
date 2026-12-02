# main.py
"""
Single entry point for the VTOL TCN classification pipeline.

Execution:
    py main.py

Order of operations:
    1. Print Amdahl + Gustafson theoretical analysis (pre-training)
    2. Load dataset + train model
    3. Print observed vs theoretical speedup comparison (post-training)
    4. Save analysis report to outputs/
"""

import torch
from parallel_analysis import print_parallel_analysis, SpeedupTracker

# Path to PX4-VTOL-SITL folder (contains Normal/, GPS Spoofing/, Ping DoS/)
DATA_ROOT = r"UAVAttackData\Simulated - OTU Survey\PX4-VTOL-SITL"

# Training configuration
CONFIG = {
    "epochs":       50,
    "batch_size":   64,
    "seq_len":      200,
    "stride":       25,
    "lr":           3e-4,
    "num_workers":  4,      # set to 0 if on Windows and getting DataLoader errors
    "output_dir":   "outputs",
}


def main():
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1

    # ── STEP 1: Pre-training theoretical analysis ────────────────────────
    print("\n[main] Running pre-training parallelization analysis...")
    print_parallel_analysis(
        n_gpus=n_gpus,
        observed_speedup=None,          # not yet available
        save_path=None                  # don't save yet
    )

    # ── STEP 2: Train ────────────────────────────────────────────────────
    print(f"\n[main] Starting training with config: {CONFIG}")
    from train import train             # deferred import keeps main.py clean
    
    model, tracker = train(
        data_root=DATA_ROOT,
        **CONFIG
    )

    # ── STEP 3: Post-training observed vs theoretical comparison ─────────
    # Baseline: first epoch time (before model/cache warm-up stabilizes)
    # Compare against average of remaining epochs (warmed-up throughput)
    if len(tracker.epoch_times) >= 2:
        baseline_time   = tracker.epoch_times[0]     # cold start
        warmup_avg_time = sum(tracker.epoch_times[1:]) / len(tracker.epoch_times[1:])
        observed_speedup = baseline_time / warmup_avg_time
    else:
        observed_speedup = 1.0

    print("\n[main] Post-training parallelization analysis:")
    print_parallel_analysis(
        n_gpus=n_gpus,
        observed_speedup=observed_speedup,
        save_path="outputs/parallel_analysis_report.txt"
    )

    print("\n[main] Pipeline complete.")
    print(f"  Best model saved → outputs/best_vtol_tcn.pt")
    print(f"  Analysis report  → outputs/parallel_analysis_report.txt")


if __name__ == "__main__":
    main()