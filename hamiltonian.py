"""
MQC QRL Pulse Optimization – Hamiltonian & Noise Model
========================================================
Two-QPU-node modular quantum system Hamiltonian with communication
delay model and amplitude damping noise channel.

Physical picture
----------------
- **Node 1** (wire 0): Agent qubit group (PQC control)
- **Node 2** (wire 1): Target qubit group
- **Inter-node**: Short superconducting cable within same cryostat
- **Noise**: Phase delay (Δφ = 2π·ω·τ) + amplitude damping (T₁)
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pennylane as qml

from config import Config


# ═══════════════════════════════════════════════════════════════════════
# Hamiltonian construction
# ═══════════════════════════════════════════════════════════════════════

def build_drift_hamiltonian(config: Config):
    """Build the constant drift Hamiltonian (qubit–qubit interaction)."""
    H_drift = qml.pulse.transmon_interaction(
        config.qubit_freqs,
        config.connections,
        config.couplings,
        config.wires,
    )
    return H_drift


def build_drive_hamiltonian(config: Config):
    """Build individual drive Hamiltonians for both QPU nodes."""
    dur = config.pulse_duration

    # Node 1 — Agent node drive
    amp_A = qml.pulse.pwc(dur)
    phase_A = qml.pulse.pwc(dur)
    H_drive_A = qml.pulse.transmon_drive(amp_A, phase_A, config.qubit_freqs[0], config.wires[0])

    # Node 2 — Target node drive
    amp_B = qml.pulse.pwc(dur)
    phase_B = qml.pulse.pwc(dur)
    H_drive_B = qml.pulse.transmon_drive(amp_B, phase_B, config.qubit_freqs[1], config.wires[1])

    return H_drive_A, H_drive_B


def build_mqc_hamiltonian(config: Config):
    """Assemble the full 2-node MQC Hamiltonian.

    Returns
    -------
    H : qml.pulse.ParametrizedHamiltonian
    H_drive_A, H_drive_B : individual node drives
    H_drift : drift Hamiltonian
    """
    H_drift = build_drift_hamiltonian(config)
    H_drive_A, H_drive_B = build_drive_hamiltonian(config)
    H = H_drift + H_drive_A + H_drive_B
    return H, H_drive_A, H_drive_B, H_drift


# ═══════════════════════════════════════════════════════════════════════
# Delay model
# ═══════════════════════════════════════════════════════════════════════

def compute_delay_phase_error(qubit_freq: float, delay_ns: float) -> float:
    """Compute phase error: Δφ = 2π · ω · τ  (mod 2π)."""
    return float((2.0 * jnp.pi * qubit_freq * delay_ns) % (2.0 * jnp.pi))


def apply_phase_offset_to_params(params_B, phase_offset):
    """Apply phase offset (delay compensation) to Node B's pulse phase."""
    compensated_phase = params_B[1] + phase_offset
    return params_B.at[1].set(compensated_phase)


def inject_delay_noise(params_B, config: Config):
    """Inject delay-induced phase noise into Node B's pulse parameters."""
    phase_error = compute_delay_phase_error(config.qubit_freqs[1], config.delay_ns)
    noisy_phase = params_B[1] + phase_error
    return params_B.at[1].set(noisy_phase)


# ═══════════════════════════════════════════════════════════════════════
# Amplitude Damping Noise Channel
# ═══════════════════════════════════════════════════════════════════════

def amplitude_damping_kraus(gamma: float):
    """Construct Kraus operators for amplitude damping channel.

    Models T₁ energy relaxation during pulse transmission.

    K₀ = [[1, 0], [0, √(1-γ)]]
    K₁ = [[0, √γ], [0, 0]]

    Parameters
    ----------
    gamma : float
        Damping rate in [0, 1].

    Returns
    -------
    K0, K1 : jnp.ndarray
        Kraus operators, each shape (2, 2).
    """
    K0 = jnp.array([[1.0, 0.0],
                     [0.0, jnp.sqrt(1.0 - gamma)]])
    K1 = jnp.array([[0.0, jnp.sqrt(gamma)],
                     [0.0, 0.0]])
    return K0, K1


def apply_amplitude_damping(rho: jnp.ndarray, gamma: float, wire: int = 1) -> jnp.ndarray:
    """Apply amplitude damping channel to a density matrix.

    For a 2-qubit system, applies damping on the specified wire.

    Parameters
    ----------
    rho : jnp.ndarray
        Density matrix, shape (4, 4) for 2-qubit system.
    gamma : float
        Damping rate.
    wire : int
        Which qubit to apply damping to (0 or 1).

    Returns
    -------
    jnp.ndarray
        Noisy density matrix after amplitude damping.
    """
    K0, K1 = amplitude_damping_kraus(gamma)
    I = jnp.eye(2)

    if wire == 0:
        K0_full = jnp.kron(K0, I)
        K1_full = jnp.kron(K1, I)
    else:
        K0_full = jnp.kron(I, K0)
        K1_full = jnp.kron(I, K1)

    return K0_full @ rho @ K0_full.conj().T + K1_full @ rho @ K1_full.conj().T


def apply_amplitude_damping_state(state: jnp.ndarray, gamma: float, wire: int = 1) -> jnp.ndarray:
    """Apply amplitude damping to a pure state (via density matrix).

    Parameters
    ----------
    state : jnp.ndarray
        State vector, shape (4,) for 2-qubit system.
    gamma : float
        Damping rate.
    wire : int
        Which qubit to apply damping to.

    Returns
    -------
    jnp.ndarray
        Noisy density matrix, shape (4, 4).
    """
    rho = jnp.outer(state, jnp.conj(state))
    return apply_amplitude_damping(rho, gamma, wire)


def noisy_fidelity(state_pulse: jnp.ndarray,
                   state_target: jnp.ndarray,
                   gamma: float) -> float:
    """Compute fidelity between pulse result and target, with amplitude damping.

    F = ⟨ψ_target| ε_γ(|ψ_pulse⟩⟨ψ_pulse|) |ψ_target⟩

    Parameters
    ----------
    state_pulse : jnp.ndarray
        Evolved state from pulse, shape (4,).
    state_target : jnp.ndarray
        Target state, shape (4,).
    gamma : float
        Amplitude damping rate.

    Returns
    -------
    float
        Fidelity value in [0, 1].
    """
    if gamma == 0.0 or gamma < 1e-12:
        # No noise → pure state fidelity
        overlap = jnp.sum(jnp.conj(state_target) * state_pulse)
        return jnp.abs(overlap) ** 2

    # Apply amplitude damping → density matrix
    rho_noisy = apply_amplitude_damping_state(state_pulse, gamma, wire=1)
    # Fidelity: ⟨target|ρ_noisy|target⟩
    fid = jnp.real(state_target.conj() @ rho_noisy @ state_target)
    return fid


# ═══════════════════════════════════════════════════════════════════════
# Evolution utilities
# ═══════════════════════════════════════════════════════════════════════

def get_pulse_unitary(H, params, duration: float):
    """Compute the unitary matrix for a full pulse evolution."""
    return qml.matrix(qml.evolve(H)(params, duration, atol=1e-5))
