"""
Experiment 2: Quantum Speed Limit (QSL) Analysis
==================================================
Sweeps pulse_duration across a range that spans below and above the
theoretical QSL (T_min = π / 4J ≈ 39.27 ns) and records the best
achievable fidelity at each value.

Expected result: fidelity plateaus ~0.5-0.6 for T < T_min, then
experiences a phase-transition-like jump above T_min.

Usage:
    python experiments/qsl_sweep.py [--n_epochs 100] [--output results/qsl_sweep.csv]
"""

from __future__ import annotations
import argparse
import csv
import sys
import time
from pathlib import Path

# Add parent dir to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import default_config
from qrl import QRLTrainer
import jax.numpy as jnp
import pennylane as qml

# Sweep values: below, at, and above QSL boundary
QSL_THEORY = 3.14159 / (4 * 0.02)   # ≈ 39.27 ns

PULSE_DURATIONS = [20.0, 25.0, 30.0, 35.0, 38.0, 40.0, 42.0, 45.0, 48.0, 55.0, 65.0]


def run_qsl_sweep(n_epochs: int = 100, output_path: str = "results/qsl_sweep.csv"):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    rows = []
    print(f"\nQSL Theoretical boundary: {QSL_THEORY:.2f} ns")
    print(f"Sweeping {len(PULSE_DURATIONS)} pulse durations...\n")

    for T in PULSE_DURATIONS:
        # Build config with sweep param
        cfg = default_config(delay_ns=2.0)
        # Override pulse_duration and n_segments (keep ~3ns per segment)
        n_seg = max(8, int(T / 3.0))
        cfg = cfg._replace(
            pulse_duration=T,
            n_segments=n_seg,
            segment_duration=T / n_seg,
            n_epochs=n_epochs,
        )

        target = jnp.array(qml.CNOT(wires=[0, 1]).matrix())
        trainer = QRLTrainer(config=cfg, target=target, seed=42)

        t0 = time.time()
        best = 0.0
        for epoch in range(1, n_epochs + 1):
            m = trainer.train_step()
            if m["fidelity"] > best:
                best = m["fidelity"]
                import jax.numpy as _jnp
                _jnp.save("/tmp/_best_qsl.npy", trainer.params)
        elapsed = time.time() - t0

        # Final eval
        import jax.numpy as _jnp
        from pathlib import Path as _P
        if _P("/tmp/_best_qsl.npy").exists():
            trainer.params = _jnp.load("/tmp/_best_qsl.npy")
        result = trainer.evaluate(n_states=100)

        row = {
            "pulse_duration_ns": T,
            "n_segments": n_seg,
            "above_qsl": int(T >= QSL_THEORY),
            "qsl_ratio": round(T / QSL_THEORY, 3),
            "best_train_fidelity": round(best, 6),
            "final_avg_fidelity":  round(result["avg_fidelity"], 6),
            "final_max_fidelity":  round(result["max_fidelity"], 6),
            "final_min_fidelity":  round(result["min_fidelity"], 6),
            "elapsed_s": round(elapsed, 1),
        }
        rows.append(row)
        print(f"  T={T:5.1f}ns ({'+' if T>=QSL_THEORY else '-'}QSL) | "
              f"best={best:.4f} | avg={result['avg_fidelity']:.4f} | {elapsed:.0f}s")

    # Write CSV
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n  QSL sweep saved to: {output_path}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="QSL Sweep Experiment")
    parser.add_argument("--n_epochs", type=int, default=100)
    parser.add_argument("--output", type=str, default="results/qsl_sweep.csv")
    args = parser.parse_args()
    run_qsl_sweep(n_epochs=args.n_epochs, output_path=args.output)
