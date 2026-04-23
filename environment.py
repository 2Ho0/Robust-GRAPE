"""
MQC QRL Pulse Optimization – Simulation Environment
=====================================================
Gymnasium-style environment wrapping the 2-node MQC system
for quantum reinforcement learning.

Key changes from v1 (SAC):
- Coherent quantum state feedback (no classical measurement)
- Amplitude damping noise channel after pulse
- Support for DLA-guided and unconstrained modes

.. deprecated::
    The per-segment ``step()`` API in this module is **legacy**.
    The main training pipeline (``qrl.py``) now uses the vmap-based
    ``PQCAgent.get_action()`` which returns full segment arrays directly.
    This environment is retained for reference and potential future
    Gymnasium-compatible RL baselines.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pennylane as qml

from config import Config, default_config
from hamiltonian import (
    build_mqc_hamiltonian,
    compute_delay_phase_error,
    noisy_fidelity,
)
from agent import extract_state_features


# ═══════════════════════════════════════════════════════════════════════
# Helper functions
# ═══════════════════════════════════════════════════════════════════════

def sample_random_states(subkey, n_states: int, dim: int):
    """Sample random states from the Haar measure."""
    k1, k2 = jax.random.split(subkey)
    real = jax.random.normal(k1, (n_states, dim))
    imag = jax.random.normal(k2, (n_states, dim))
    states = real + 1j * imag
    norms = jnp.linalg.norm(states, axis=-1, keepdims=True)
    return states / norms


def apply_gate(matrix, states):
    """Apply unitary ``matrix`` to a batch of ``states``."""
    return jnp.einsum("ab,cb->ca", matrix, states)


# ═══════════════════════════════════════════════════════════════════════
# MQC Pulse Environment
# ═══════════════════════════════════════════════════════════════════════

class MQCPulseEnv:
    """Environment for modular quantum pulse optimization.

    Each episode: agent builds a PWC pulse segment by segment.
    Agent observes coherent state features (no measurement collapse).

    Parameters
    ----------
    config : Config
    target : jnp.ndarray
        Target unitary gate matrix (e.g. CNOT).
    seed : int
    """

    def __init__(self, config: Config | None = None,
                 target: jnp.ndarray | None = None,
                 seed: int = 42):
        self.config = config or default_config()
        self.state_dim = 2 ** len(self.config.wires)
        self.feature_dim = self.config.n_agent_qubits
        self.action_dim = 3

        if target is not None:
            self.target = target
        else:
            self.target = jnp.array(qml.CNOT(wires=[0, 1]).matrix())

        # Build Hamiltonian
        self.H, self.H_drive_A, self.H_drive_B, self.H_drift = build_mqc_hamiltonian(self.config)

        # Phase error from delay
        self.delay_phase_error = compute_delay_phase_error(
            self.config.qubit_freqs[1], self.config.delay_ns
        )

        self.key = jax.random.PRNGKey(seed)

        # Episode state
        self._quantum_state = None
        self._segment_idx = 0
        self._pulse_params_A = None
        self._pulse_params_B = None

    def reset(self, seed: int | None = None):
        """Reset to |00⟩ state. Returns coherent state features."""
        if seed is not None:
            self.key = jax.random.PRNGKey(seed)

        self._quantum_state = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=complex)
        self._segment_idx = 0
        self._pulse_params_A = jnp.zeros((2, self.config.n_segments))
        self._pulse_params_B = jnp.zeros((2, self.config.n_segments))

        features = extract_state_features(self._quantum_state, self.feature_dim)
        return features, {}

    def step(self, action: dict):
        """Execute one pulse segment.

        Parameters
        ----------
        action : dict
            Keys: amplitude, phase, phase_offset (physical values).

        Returns
        -------
        features, reward, terminated, truncated, info
        """
        cfg = self.config
        s = self._segment_idx

        amplitude = action["amplitude"]
        phase = action["phase"]
        phase_offset = action["phase_offset"]

        # Node A params
        self._pulse_params_A = self._pulse_params_A.at[0, s].set(amplitude)
        self._pulse_params_A = self._pulse_params_A.at[1, s].set(phase)

        # Node B params (delay noise + agent compensation)
        noisy_phase = phase + self.delay_phase_error + phase_offset
        self._pulse_params_B = self._pulse_params_B.at[0, s].set(amplitude)
        self._pulse_params_B = self._pulse_params_B.at[1, s].set(noisy_phase)

        self._segment_idx += 1
        terminated = self._segment_idx >= cfg.n_segments
        truncated = False

        # Compute reward only at episode end
        reward = 0.0
        if terminated:
            self.key, subkey = jax.random.split(self.key)
            reward = self._compute_reward(subkey)

        features = extract_state_features(self._quantum_state, self.feature_dim)
        info = {
            "segment": self._segment_idx,
            "amplitude": float(amplitude),
            "phase": float(phase),
            "phase_offset": float(phase_offset),
        }

        return features, float(reward), terminated, truncated, info

    def _compute_reward(self, subkey) -> float:
        """Compute average gate fidelity with amplitude damping noise."""
        cfg = self.config
        n_eval = cfg.n_eval_states

        states = sample_random_states(subkey, n_eval, self.state_dim)

        # Get pulse unitary
        full_params = [
            self._pulse_params_A[0], self._pulse_params_A[1],
            self._pulse_params_B[0], self._pulse_params_B[1],
        ]
        pulse_matrix = qml.matrix(
            qml.evolve(self.H)(full_params, cfg.pulse_duration, atol=1e-5)
        )

        # Compute fidelity with noise for each state
        fidelities = []
        for i in range(n_eval):
            pulse_state = pulse_matrix @ states[i]
            target_state = self.target @ states[i]
            fid = noisy_fidelity(pulse_state, target_state, cfg.damping_gamma)
            fidelities.append(float(fid))

        return sum(fidelities) / len(fidelities)

    @property
    def pulse_params(self):
        return {
            "node_A": self._pulse_params_A,
            "node_B": self._pulse_params_B,
        }
