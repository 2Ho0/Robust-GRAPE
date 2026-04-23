"""
MQC QRL Pulse Optimization – Configuration
============================================
Central configuration for the modular quantum computing (MQC)
quantum reinforcement learning (QRL) pulse optimization project.

All hyperparameters are stored in a JAX-friendly ``namedtuple``.
"""

from collections import namedtuple
import jax.numpy as jnp

# ---------------------------------------------------------------------------
# Hyperparameter container
# ---------------------------------------------------------------------------
_hyperparams = [
    # ── Pulse ──────────────────────────────────────────────────────────
    "pulse_duration",       # Total PWC pulse duration (ns)
    "n_segments",           # Number of PWC segments
    "segment_duration",     # Duration of each segment (ns) — derived

    # ── Quantum hardware (2 nodes in same cryostat) ────────────────────
    "qubit_freqs",          # QPU node qubit frequencies (GHz)
    "connections",          # Qubit connectivity
    "couplings",            # Coupling strengths (GHz)
    "wires",                # Qubit wire indices

    # ── Modular network ────────────────────────────────────────────────
    "delay_ns",             # Short-range communication delay (ns)
    "delta_phi_max",        # Max phase offset for delay compensation (rad)
    "damping_gamma",        # Amplitude damping rate (T₁ noise)

    # ── Action space bounds ────────────────────────────────────────────
    "ampl_min",             # Minimum pulse amplitude (GHz)
    "ampl_max",             # Maximum pulse amplitude (GHz)
    "phase_min",            # Minimum pulse phase (rad)
    "phase_max",            # Maximum pulse phase (rad)

    # ── PQC Agent ──────────────────────────────────────────────────────
    "n_pqc_layers",         # PQC variational ansatz depth
    "n_agent_qubits",       # Number of agent qubits

    # ── QRL Training ───────────────────────────────────────────────────
    "n_epochs",             # Training iterations
    "n_episodes",           # Episodes per gradient estimate
    "learning_rate",        # Parameter-shift gradient learning rate
    "dla_guided",           # Enable DLA-constrained action space

    # ── Evaluation ─────────────────────────────────────────────────────
    "n_eval_states",        # Random states for fidelity evaluation
    "eval_interval",        # Steps between evaluations
]

Config = namedtuple("Config", _hyperparams, defaults=[None] * len(_hyperparams))


def default_config(delay_ns: float = 2.0) -> Config:
    """Return the default configuration, optionally overriding delay."""
    pulse_duration = 45.0  # ns — proven optimal duration
    n_segments = 20        # ~2.25ns per segment — proven sweet spot
    segment_duration = pulse_duration / n_segments

    qubit_freqs = [4.81, 4.88]  # GHz — two transmon QPU nodes
    coupling = 0.02             # GHz — inter-node coupling

    # Maximum phase offset from delay:  Δφ_max = ω_avg * τ  (mod 2π)
    omega_avg = sum(qubit_freqs) / len(qubit_freqs)
    delta_phi_max = float((2.0 * jnp.pi * omega_avg * delay_ns) % (2.0 * jnp.pi))
    delta_phi_max = max(delta_phi_max, 0.1)

    return Config(
        # Pulse
        pulse_duration=pulse_duration,
        n_segments=n_segments,
        segment_duration=segment_duration,
        # Quantum hardware
        qubit_freqs=qubit_freqs,
        connections=[[0, 1]],
        couplings=[coupling],
        wires=[0, 1],
        # Modular network
        delay_ns=delay_ns,
        delta_phi_max=delta_phi_max,
        damping_gamma=0.01,   # Amplitude damping rate
        # Action space bounds
        ampl_min=0.0,
        ampl_max=0.2,         # GHz — transmon anharmonicity limit
        phase_min=-jnp.pi,
        phase_max=jnp.pi,
        # PQC Agent
        n_pqc_layers=10,      # Proven depth: expressive without barren plateau
        n_agent_qubits=7,     # 6 state features + 1 time feature
        # QRL Training
        n_epochs=300,         # Run for 300 epochs for full cooling down
        n_episodes=60,        # 10 anchor + 50 Haar-random
        learning_rate=0.01,   # Proven rate
        dla_guided=True,
        # Evaluation
        n_eval_states=200,
        eval_interval=10,
    )
