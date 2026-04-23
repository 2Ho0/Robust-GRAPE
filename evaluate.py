"""
MQC QRL Pulse Optimization – Evaluation
========================================
Post-training evaluation: extract pulse programs, compute fidelities,
and compare DLA-guided vs unconstrained agents.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import pennylane.numpy as pnp
import pennylane as qml

from config import default_config
from qrl import QRLTrainer
from agent import PQCAgent, extract_state_features
from hamiltonian import noisy_fidelity
from environment import sample_random_states


def evaluate_trained_agent(
    delay_ns: float = 2.0,
    params_path: str = None,
    dla_guided: bool = True,
    n_eval_states: int = 1000,
    seed: int = 42,
):
    """Evaluate a trained QRL agent.

    Parameters
    ----------
    delay_ns : float
        Communication delay.
    params_path : str
        Path to saved PQC parameters (.npy).
    dla_guided : bool
        Whether DLA guidance was used during training.
    n_eval_states : int
        Number of random states for evaluation.
    seed : int
    """
    config = default_config(delay_ns=delay_ns)
    config = config._replace(dla_guided=dla_guided)

    trainer = QRLTrainer(config=config, seed=seed)

    # Load trained parameters
    if params_path and Path(params_path).exists():
        trainer.params = jnp.load(params_path, allow_pickle=True)
        print(f"  Loaded parameters from {params_path}")
    else:
        print("  WARNING: No trained parameters loaded. Using random PQC.")

    # Extract pulse program
    print("\n  Pulse program from trained PQC (per segment):")
    program = trainer.get_pulse_program()
    for i, act in enumerate(program["actions"]):
        print(f"  Seg {i}: Ω={act['amplitude']:.4f} GHz | φ={act['phase_rad']:.4f} rad | Δφ={act['phase_offset_rad']:.4f} rad")
    # Full evaluation
    print(f"\n  Evaluating over {n_eval_states} random states...")
    result = trainer.evaluate(n_states=n_eval_states)

    print(f"  Average fidelity: {result['avg_fidelity']:.6f}")
    print(f"  Min fidelity:     {result['min_fidelity']:.6f}")
    print(f"  Max fidelity:     {result['max_fidelity']:.6f}")

    return program, result


def compare_evaluation(delay_ns: float = 2.0, results_dir: str = "results"):
    """Compare DLA-guided vs unconstrained evaluation results."""
    print("\n" + "=" * 60)
    print(f" Evaluation Comparison (delay={delay_ns} ns)")
    print("=" * 60)

    dla_path = Path(results_dir) / f"delay_{delay_ns:.1f}ns_dla" / "best_params.npy"
    rand_path = Path(results_dir) / f"delay_{delay_ns:.1f}ns_random" / "best_params.npy"

    print("\n[DLA-Guided Agent]")
    _, dla_result = evaluate_trained_agent(
        delay_ns=delay_ns,
        params_path=str(dla_path) if dla_path.exists() else None,
        dla_guided=True,
    )

    print("\n[Unconstrained Agent]")
    _, rand_result = evaluate_trained_agent(
        delay_ns=delay_ns,
        params_path=str(rand_path) if rand_path.exists() else None,
        dla_guided=False,
    )

    print("\n" + "-" * 60)
    print(f"  DLA-guided avg fidelity:    {dla_result['avg_fidelity']:.6f}")
    print(f"  Unconstrained avg fidelity: {rand_result['avg_fidelity']:.6f}")
    diff = dla_result['avg_fidelity'] - rand_result['avg_fidelity']
    print(f"  Difference:                 {diff:+.6f}")
    print("=" * 60)

    return dla_result, rand_result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trained QRL agent")
    parser.add_argument("--delay", type=float, default=2.0)
    parser.add_argument("--params", type=str, default=None)
    parser.add_argument("--no_dla", action="store_true")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.compare:
        compare_evaluation(delay_ns=args.delay)
    else:
        evaluate_trained_agent(
            delay_ns=args.delay,
            params_path=args.params,
            dla_guided=not args.no_dla,
            seed=args.seed,
        )
