"""
Experiment 4: Noise Robustness Analysis
=========================================
Evaluates the trained pulse policy (best_params.npy from a reference run)
across a 2D grid of [delay_ns, damping_gamma] values.

This demonstrates the agent's robustness to physical noise — showing how
fidelity degrades gracefully as delay and damping increase.

Usage:
    python experiments/robustness_sweep.py --params_path results/<run>/best_params.npy
    python experiments/robustness_sweep.py --params_path results/<run>/best_params.npy
                                           --output results/robustness.csv
"""

from __future__ import annotations
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import default_config
from qrl import QRLTrainer
import jax.numpy as jnp
import pennylane as qml

# Sweep grids
DELAY_VALUES   = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0]   # ns
DAMPING_VALUES = [0.0, 0.005, 0.01, 0.02, 0.05, 0.1]     # γ


def run_robustness_sweep(params_path: str, output_path: str = "results/robustness.csv"):
    params = jnp.load(params_path)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    rows = []
    print(f"\nRobustness sweep: {len(DELAY_VALUES)}×{len(DAMPING_VALUES)} = "
          f"{len(DELAY_VALUES)*len(DAMPING_VALUES)} configs\n")

    for delay in DELAY_VALUES:
        for gamma in DAMPING_VALUES:
            cfg = default_config(delay_ns=delay)
            cfg = cfg._replace(damping_gamma=gamma)

            target = jnp.array(qml.CNOT(wires=[0, 1]).matrix())
            trainer = QRLTrainer(config=cfg, target=target, seed=42)
            trainer.params = params   # inject the trained params, skip training

            result = trainer.evaluate(n_states=100)

            row = {
                "delay_ns":        delay,
                "damping_gamma":   gamma,
                "avg_fidelity":    round(result["avg_fidelity"],    6),
                "anchor_fidelity": round(result["anchor_fidelity"], 6),
                "min_fidelity":    round(result["min_fidelity"],    6),
                "max_fidelity":    round(result["max_fidelity"],    6),
            }
            rows.append(row)
            print(f"  τ={delay:4.1f}ns  γ={gamma:.3f}  |  "
                  f"avg={row['avg_fidelity']:.4f}  max={row['max_fidelity']:.4f}")

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n  Robustness sweep saved to: {output_path}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Noise Robustness Sweep")
    parser.add_argument("--params_path", type=str, required=True,
                        help="Path to best_params.npy from a training run")
    parser.add_argument("--output", type=str, default="results/robustness.csv")
    args = parser.parse_args()
    run_robustness_sweep(params_path=args.params_path, output_path=args.output)
