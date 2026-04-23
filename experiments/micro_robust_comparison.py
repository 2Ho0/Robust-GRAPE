"""
Micro-Robust vs Standard GRAPE Comparison Experiment
====================================================
Runs both Standard GRAPE and Micro-Robust GRAPE.
Evaluates their robustness across realistic MQC hardware micro-jitter (± 0.04 ns).

Outputs:
    results/micro_robust_comparison.csv     -- per-tau robustness table
    results/micro_robust_training_log.csv   -- merged epoch-level training log
"""

import argparse
import csv
import sys
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from grape import train_grape, train_robust_grape

# Realistic hardware micro-jitter domains (e.g., ± 0.04 ns)
# This corresponds to phase shifts of up to ~35 degrees (if f = 4.88 GHz).
TEST_DELAYS = [1.96, 1.97, 1.98, 1.99, 2.00, 2.01, 2.02, 2.03, 2.04]


def run_comparison(
    nominal_delay: float = 2.0,
    n_epochs: int = 300,
    seed: int = 100,
    log_dir: str = "results",
):
    out_dir = Path(log_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("\n" + "=" * 70)
    print(" EXPERIMENT: Ideal vs Standard vs Micro-Robust GRAPE")
    print(f" Nominal tau={nominal_delay}ns | Micro-Jitter | Epochs={n_epochs}")
    print("=" * 70)

    # ── Phase 0: Ideal Reference (tau=0.0) ──────────────────────────────
    print("\n[0/3] Training Ideal Reference (tau=0.0)...")
    ideal_optimizer, _ = train_grape(
        delay_ns=0.0, n_epochs=n_epochs, seed=seed, log_dir=log_dir,
    )
    # Target only itself for validation
    ideal_run_dirs = sorted(out_dir.glob("grape_std_delay_0.0ns_*"), key=lambda p: p.stat().st_mtime)
    if ideal_run_dirs:
        import shutil
        shutil.copy(ideal_run_dirs[-1] / "pulse_waveform.csv", out_dir / "ideal_pulse_waveform.csv")

    # ── Phase 1: Standard GRAPE ──────────────────────────────────────────
    print("\n[1/3] Training Standard GRAPE (tau=nominal)...")
    std_optimizer, _ = train_grape(
        delay_ns=nominal_delay, n_epochs=n_epochs, seed=seed, log_dir=log_dir,
    )
    # read back training log written by _run_training_loop
    std_run_dirs = sorted(out_dir.glob(f"grape_std_delay_{nominal_delay:.1f}ns_*"), key=lambda p: p.stat().st_mtime)
    std_train_log = std_run_dirs[-1] / "training_log.csv" if std_run_dirs else None
    if std_run_dirs:
        import shutil
        shutil.copy(std_run_dirs[-1] / "pulse_waveform.csv", out_dir / "std_pulse_waveform.csv")

    std_profile = []
    print("\n  Evaluating Standard robustness...")
    for tau in TEST_DELAYS:
        r = std_optimizer.evaluate(n_states=100, eval_delay_ns=tau)
        std_profile.append({"tau": tau, **r})
        print(f"    tau={tau:.2f}ns -> avg={r['avg_fidelity']:.4f}")

    # ── Phase 2: Micro-Robust GRAPE ──────────────────────────────────────
    print("\n[2/3] Training Micro-Robust GRAPE...")
    rob_optimizer, _ = train_robust_grape(
        delay_ns=nominal_delay, n_epochs=n_epochs, seed=seed, tau_std=0.02, log_dir=log_dir,
    )
    rob_run_dirs = sorted(out_dir.glob(f"grape_robust_delay_{nominal_delay:.1f}ns_*"), key=lambda p: p.stat().st_mtime)
    rob_train_log = rob_run_dirs[-1] / "training_log.csv" if rob_run_dirs else None
    if rob_run_dirs:
        import shutil
        shutil.copy(rob_run_dirs[-1] / "pulse_waveform.csv", out_dir / "robust_pulse_waveform.csv")

    rob_profile = []
    print("\n  Evaluating Micro-Robust robustness...")
    for tau in TEST_DELAYS:
        r = rob_optimizer.evaluate(n_states=100, eval_delay_ns=tau)
        rob_profile.append({"tau": tau, **r})
        print(f"    tau={tau:.2f}ns -> avg={r['avg_fidelity']:.4f}")

    # ── Save robustness comparison CSV ───────────────────────────────────
    rob_csv_path = out_dir / f"micro_robust_comparison_{timestamp}.csv"
    with open(rob_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "eval_delay_ns", "nominal_delay_ns", "jitter_ns",
            "std_avg_fidelity", "rob_avg_fidelity", "improvement", "relative_improvement_pct",
        ])
        for s, rb in zip(std_profile, rob_profile):
            imp = rb["avg_fidelity"] - s["avg_fidelity"]
            rel_pct = (imp / max(s["avg_fidelity"], 1e-9)) * 100.0
            writer.writerow([
                f"{s['tau']:.4f}", f"{nominal_delay:.4f}", f"{s['tau'] - nominal_delay:+.4f}",
                f"{s['avg_fidelity']:.6f}", f"{rb['avg_fidelity']:.6f}",
                f"{imp:+.6f}", f"{rel_pct:+.2f}",
            ])
    print(f"\n  Robustness CSV saved -> {rob_csv_path}")

    # ── Merge training logs ───────────────────────────────────────────────
    merged_log_path = out_dir / f"micro_robust_training_log_{timestamp}.csv"
    with open(merged_log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "epoch", "fidelity", "val_fidelity", "grad_norm", "learning_rate"])
        for method, log_path in [("Standard_GRAPE", std_train_log), ("Micro_Robust_GRAPE", rob_train_log)]:
            if log_path and log_path.exists():
                with open(log_path, encoding="utf-8") as lf:
                    reader = csv.DictReader(lf)
                    for row in reader:
                        writer.writerow([
                            method, row["epoch"], row["fidelity"], row["val_fidelity"],
                            row["grad_norm"], row["learning_rate"],
                        ])
    print(f"  Training log CSV saved -> {merged_log_path}")

    # ── Print terminal summary ────────────────────────────────────────────
    print("\n" + "=" * 70)
    print(" RESULTS SUMMARY")
    print(f" {'tau(ns)':<10} {'Std GRAPE':>15} {'Micro-Robust':>15} {'Improvement':>14}")
    print("-" * 70)
    for s, rb in zip(std_profile, rob_profile):
        imp = rb["avg_fidelity"] - s["avg_fidelity"]
        marker = " <-- nominal" if abs(s["tau"] - nominal_delay) < 0.005 else ""
        print(f" {s['tau']:<10.2f} {s['avg_fidelity']:>15.4f} {rb['avg_fidelity']:>15.4f} "
              f" {imp:>+13.4f}{marker}")
    print("=" * 70)

    return std_profile, rob_profile, rob_csv_path, merged_log_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_epochs", type=int, default=500)
    args = parser.parse_args()

    run_comparison(n_epochs=args.n_epochs)
