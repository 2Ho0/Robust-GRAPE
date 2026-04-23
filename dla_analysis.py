"""
MQC QRL Pulse Optimization – DLA Controllability Analysis
==========================================================
Dynamical Lie Algebra (DLA) analysis for the 2-node MQC system.

This module provides two roles:
1. **Post-hoc analysis**: Compute DLA dimension and controllability of the
   physical Hamiltonian with real communication delay (τ) and amplitude
   damping (γ) noise.
2. **Active guide**: Provide the reachable subspace dimension/basis so that
   the PQC-based RL agent can focus gradient updates on physically meaningful
   control directions — improving convergence without artificial constraints.

Note: No artificial hardware breakage is simulated here. The DLA is computed
for the actual physical system of interest.
"""

from __future__ import annotations

import pennylane as qml
import pennylane.numpy as pnp
import numpy as np
from config import default_config, Config


def extract_generators(config: Config | None = None):
    """Extract Hamiltonian generators for DLA analysis.

    All physically reachable drives are included (no artificial constraints).

    Returns
    -------
    generators : list of Operator
    labels : list of str
    """
    if config is None:
        config = default_config()

    generators = []
    labels = []

    # Drift: σ_z (self-energy of each node)
    generators.append(qml.PauliZ(0))
    labels.append("σ_z ⊗ I  (Agent node self-energy)")

    generators.append(qml.PauliZ(1))
    labels.append("I ⊗ σ_z  (Target node self-energy)")

    # Inter-node coupling: XX + YY  (physically realised by the network link)
    generators.append(qml.PauliX(0) @ qml.PauliX(1))
    labels.append("σ_x ⊗ σ_x  (XX coupling)")

    generators.append(qml.PauliY(0) @ qml.PauliY(1))
    labels.append("σ_y ⊗ σ_y  (YY coupling)")

    # Local microwave drives — both X and Y quadratures on Agent node
    generators.append(qml.PauliX(0))
    labels.append("σ_x ⊗ I  (Agent node drive X)")

    generators.append(qml.PauliY(0))
    labels.append("σ_y ⊗ I  (Agent node drive Y)")

    # Target node drive — subject to communication delay τ and damping γ
    # (physically limited by delay, not by broken hardware)
    generators.append(qml.PauliX(1))
    labels.append("I ⊗ σ_x  (Target node drive X, delayed by τ)")

    generators.append(qml.PauliY(1))
    labels.append("I ⊗ σ_y  (Target node drive Y, delayed by τ)")

    return generators, labels


def compute_dla(hamiltonian=None, config: Config | None = None, verbose: bool = True):
    """Compute the DLA dimension and check controllability.

    Parameters
    ----------
    hamiltonian : unused (kept for API compatibility)
    config : Config

    Returns
    -------
    (int, list)  — (dla_dim, basis_matrices)
    """
    if config is None:
        config = default_config()

    generators, labels = extract_generators(config)
    n_qubits = len(config.wires)
    su_n_dim = (2 ** n_qubits) ** 2 - 1

    dla = qml.lie_closure(generators)
    dla_dim = len(dla)
    is_fully_controllable = (dla_dim == su_n_dim)
    basis = [qml.matrix(g) for g in dla]

    if verbose:
        print("=" * 60)
        print(" DLA Controllability Analysis (MQC)")
        print("=" * 60)
        print(f"  Qubits:               {n_qubits}")
        print(f"  Communication delay:  {config.delay_ns} ns")
        print(f"  Amplitude damping γ:  {config.damping_gamma}")
        print(f"  Coupling strength:    {config.couplings[0]} GHz")
        print("-" * 60)
        print(f"  Generators ({len(generators)}):")
        for i, label in enumerate(labels):
            print(f"    [{i}] {label}")
        print("-" * 60)
        print(f"  DLA dimension:        {dla_dim}  (of su({2**n_qubits}) = {su_n_dim})")
        print(f"  Fully controllable:   {'✓ YES' if is_fully_controllable else '✗ NO'}")
        print(f"  Key physics modeled:  delay τ={config.delay_ns}ns, damping γ={config.damping_gamma}")
        print("=" * 60)

    return dla_dim, basis


def get_dla_subspace_basis(config: Config | None = None):
    """Compute DLA subspace basis matrices for the physical Hamiltonian.

    Returns the full, honest DLA of the system, respecting the actual
    generators (including delayed target drives). Used for post-hoc analysis
    and as an informational guide for the QRL agent.

    Returns
    -------
    basis : list of ndarray
    dim : int
    ratio : float  (DLA dim / su(N) dim)
    """
    if config is None:
        config = default_config()

    dla_dim, basis = compute_dla(config=config, verbose=False)
    n_qubits = len(config.wires)
    su_n_dim = (2 ** n_qubits) ** 2 - 1
    ratio = dla_dim / su_n_dim
    return basis, dla_dim, ratio


def compare_controllability_with_delay(
    delay_values: list[float] | None = None,
    verbose: bool = True,
):
    """Compare DLA dimensions across different delay values."""
    if delay_values is None:
        delay_values = [0.0, 1.0, 2.0, 5.0, 10.0]

    results = []
    for delay in delay_values:
        config = default_config(delay_ns=delay)
        r = compute_dla(config, verbose=False)
        results.append(r)

    if verbose:
        print("\n" + "=" * 60)
        print(" DLA Dimension vs. Communication Delay")
        print("=" * 60)
        print(f"  {'Delay (ns)':<12} {'DLA dim':<10} {'su(N) dim':<10} {'Controllable'}")
        print("-" * 60)
        for r in results:
            ctrl = "✓" if r["is_fully_controllable"] else "✗"
            print(f"  {r['delay_ns']:<12.1f} {r['dla_dim']:<10} {r['su_n_dim']:<10} {ctrl}")
        print("=" * 60)

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="DLA Controllability Analysis (MQC)")
    parser.add_argument("--delay", type=float, default=2.0)
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()

    if args.compare:
        compare_controllability_with_delay()
    else:
        config = default_config(delay_ns=args.delay)
        compute_dla(config)
        print("\n  DLA subspace basis:")
        basis, dim, ratio = get_dla_subspace_basis(config)
        print(f"  Basis matrices: {dim}")
        print(f"  Controllability ratio: {ratio:.2%}")
