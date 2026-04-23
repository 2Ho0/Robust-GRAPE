"""
MQC QRL Pulse Optimization – PQC Agent
========================================
Parameterized Quantum Circuit (PQC) agent for quantum reinforcement
learning. The PQC itself acts as the control policy, preserving quantum
coherence without classical measurement.

Architecture
------------
- **Encoding layer**: Angle encoding of target node state information + time-step feature
- **Variational ansatz**: n_pqc_layers × (RY + RZ rotations + CNOT entangling)
- **Time-dependent control**: Circuit is evaluated per-segment via ``jax.vmap`` over
  normalized time features, yielding dynamic, segment-by-segment pulse shapes.
- **Readout**: ``qml.expval(PauliZ)`` on selected wires for amplitude, phase, and offset.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pennylane as qml

from config import Config, default_config


# ═══════════════════════════════════════════════════════════════════════
# PQC Agent Circuit
# ═══════════════════════════════════════════════════════════════════════

class PQCAgent:
    """Parameterized Quantum Circuit agent for QRL.

    The agent uses a variational quantum circuit to map target node
    state features to control actions, without classical measurement
    of the target qubits (preserving coherence).

    Parameters
    ----------
    config : Config
        Contains n_pqc_layers, n_agent_qubits, action bounds.
    """

    def __init__(self, config: Config | None = None):
        self.config = config or default_config()
        self.n_qubits = self.config.n_agent_qubits
        self.n_layers = self.config.n_pqc_layers
        self.action_dim = 3  # (Ω, φ, Δφ)

        # Number of trainable parameters:
        # Each layer has 2 rotations (RY, RZ) per qubit = 2 * n_qubits * n_layers
        self.n_params = 2 * self.n_qubits * self.n_layers

        # PennyLane device for agent circuit
        self.dev = qml.device("default.qubit", wires=self.n_qubits)

        # Build the QNode
        self._circuit = qml.QNode(self._pqc_circuit, self.dev, interface="jax")

    def init_params(self, key=None):
        """Initialize random PQC parameters.

        Parameters
        ----------
        key : jax.random.PRNGKey, optional

        Returns
        -------
        jnp.ndarray
            Shape (n_layers, n_qubits, 2) — [layer, qubit, (RY, RZ)]
        """
        if key is None:
            key = jax.random.PRNGKey(42)
        # Wide [-π, π] uniform initialization.
        # Our vmap-based time-dependent circuit evaluates the same params
        # at different time steps, creating natural gradient diversity across
        # segments — this prevents the classic Barren Plateau even with wide init.
        return jax.random.uniform(key, (self.n_layers, self.n_qubits, 2),
                                  minval=-jnp.pi, maxval=jnp.pi)


    def _pqc_circuit(self, params, state_features, time_feature):
        """PQC circuit definition.

        Parameters
        ----------
        params : array-like
            Shape (n_layers, n_qubits, 2).
        state_features : array-like
            Shape (n_qubits - 1,) — encoded features from target node coherent feedback.
        time_feature : float
            Current time step normalized to [0, pi]

        Returns
        -------
        list of float
            Expectation values for action mapping.
        """
        # ── Encoding layer: angle encoding of target state features ────
        for i in range(self.n_qubits - 1):
            # Wrap state_features if (n_qubits - 1) > len(state_features)
            qml.RY(state_features[i % len(state_features)], wires=i)

        # ── Encoding layer: time step feature ──────────────────────────
        qml.RY(time_feature, wires=self.n_qubits - 1)

        # ── Variational ansatz layers ──────────────────────────────────
        for layer in range(self.n_layers):
            # Single-qubit rotations
            for qubit in range(self.n_qubits):
                qml.RY(params[layer, qubit, 0], wires=qubit)
                qml.RZ(params[layer, qubit, 1], wires=qubit)

            # Entangling CNOT gates (circular connectivity)
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])
            if self.n_qubits > 1:
                qml.CNOT(wires=[self.n_qubits - 1, 0])

        # ── Readout: Expectations ──────────────────────────────
        return (
            qml.expval(qml.PauliZ(0)),
            qml.expval(qml.PauliZ(1)),
            qml.expval(qml.PauliZ(self.n_qubits - 1))
        )

    def get_action(self, params, state_features):
        """Get physical action from PQC output.

        Maps ⟨Z⟩ ∈ [-1, 1] to physical parameter ranges.

        Parameters
        ----------
        params : array-like
            PQC trainable parameters.
        state_features : array-like
            Target node state features (from coherent feedback).

        Returns
        -------
        dict
            Physical action: amplitude, phase, phase_offset.
        raw_outputs : list
            Raw ⟨Z⟩ values.
        """
        cfg = self.config

        # ── Per-segment DIRECT evaluation ───────────────────────────────
        # Each segment gets an independent time feature, but params are SHARED.
        # To gain full expressibility (like GRAPE), we slice the params into
        # n_segments groups so each group independently controls one segment.
        #
        # Params shape: (n_layers, n_qubits, 2)
        # We treat the LAST axis of the 'layer' dimension as per-segment modifiers:
        # - First (n_layers - 1) layers: global shared context
        # - Per-segment offset: params[layer, qubit] is modulated by time t_k
        #   using a direct linear projection rather than just the time QNode input.
        #
        # Concretely: each segment still uses the full PQC (for gradient flow)
        # BUT the time feature now directly adds a per-segment phase shift
        # to the raw expectations via a learned per-segment offset vector.
        # This hybrid gives GRAPE-level per-segment freedom with PQC gradient flow.

        times = jnp.linspace(0.0, jnp.pi, cfg.n_segments)  # shape (n_segments,)

        # 1. Evaluate PQC for each time step (shared params)
        vmap_circuit = jax.vmap(self._circuit, in_axes=(None, None, 0))
        raw_amps, raw_phases, raw_offsets = vmap_circuit(params, state_features, times)

        # 2. Multi-harmonic Fourier bias (replaces single-harmonic bias)
        #    Use the top N_HARM layers' params as Fourier coefficients:
        #      params[-k, qubit, 0] → cosine coefficient for harmonic k
        #      params[-k, qubit, 1] → sine  coefficient for harmonic k
        #    This gives amplitude/phase/offset waveforms that can represent
        #    ANY periodic function up to N_HARM harmonics (≈ Fourier series).
        N_HARM = min(5, cfg.n_pqc_layers - 1)   # use up to last 5 layers as Fourier bank
        seg_bias_amp   = jnp.zeros(cfg.n_segments)
        seg_bias_phase = jnp.zeros(cfg.n_segments)
        seg_bias_off   = jnp.zeros(cfg.n_segments)

        for k in range(1, N_HARM + 1):
            freq = k * times                                    # k-th harmonic
            seg_bias_amp   = seg_bias_amp   + params[-k, 0, 0] * jnp.cos(freq) \
                                             + params[-k, 0, 1] * jnp.sin(freq)
            seg_bias_phase = seg_bias_phase + params[-k, 1, 0] * jnp.cos(freq) \
                                             + params[-k, 1, 1] * jnp.sin(freq)
            seg_bias_off   = seg_bias_off   + params[-k, 2, 0] * jnp.cos(freq) \
                                             + params[-k, 2, 1] * jnp.sin(freq)

        # 3. Blend PQC global context + Fourier per-segment waveform
        raw_amps    = jnp.tanh(raw_amps    + seg_bias_amp)
        raw_phases  = jnp.tanh(raw_phases  + seg_bias_phase)
        raw_offsets = jnp.tanh(raw_offsets + seg_bias_off)


        # ── Map expectation values to physical arrays (n_segments) ──
        amplitude_array = jnp.clip(
            self._scale(raw_amps, cfg.ampl_min, cfg.ampl_max),
            cfg.ampl_min, cfg.ampl_max
        )
        phase_array = jnp.clip(
            self._scale(raw_phases, cfg.phase_min, cfg.phase_max),
            cfg.phase_min, cfg.phase_max
        )
        phase_offset_array = raw_offsets * cfg.delta_phi_max

        action = {
            "amplitude":     amplitude_array,       # shape (n_segments,)
            "phase":         phase_array,            # shape (n_segments,)
            "phase_offset":  phase_offset_array,     # shape (n_segments,)
        }
        return action, (raw_amps, raw_phases, raw_offsets)


    @staticmethod
    def _scale(value, low, high):
        """Scale from [-1, 1] to [low, high]."""
        return low + 0.5 * (value + 1.0) * (high - low)



# ═══════════════════════════════════════════════════════════════════════
# State Feature Extraction (from coherent feedback)
# ═══════════════════════════════════════════════════════════════════════

def extract_state_features(quantum_state: jnp.ndarray, n_agent_qubits: int = 7) -> jnp.ndarray:
    """Extract features from target quantum state for PQC angle encoding.

    Computes the full Bloch vector (⟨X⟩, ⟨Y⟩, ⟨Z⟩) for each qubit
    via partial traces, plus two-qubit correlation features.
    Returns exactly ``n_agent_qubits - 1`` values (the last qubit is
    reserved for the time-step feature).

    Features extracted (in order, all scaled to [-π, π]):
        0: ⟨X₀⟩  (Qubit 0 Bloch X)
        1: ⟨Y₀⟩  (Qubit 0 Bloch Y)
        2: ⟨Z₀⟩  (Qubit 0 Bloch Z)
        3: ⟨X₁⟩  (Qubit 1 Bloch X)
        4: ⟨Y₁⟩  (Qubit 1 Bloch Y)
        5: ⟨Z₁⟩  (Qubit 1 Bloch Z)
        6: ⟨XX⟩  (Two-qubit correlation — only used if n_agent_qubits ≥ 8)
        ...

    Parameters
    ----------
    quantum_state : jnp.ndarray
        2-qubit state vector, shape (4,).
    n_agent_qubits : int
        Total agent qubit count (including the time qubit).
        State features occupy the first ``n_agent_qubits - 1`` wires.

    Returns
    -------
    jnp.ndarray
        Shape (n_agent_qubits - 1,) — angle features in [-π, π].
    """
    n_state_qubits = n_agent_qubits - 1  # last qubit reserved for time

    # Full density matrix
    rho = jnp.outer(quantum_state, jnp.conj(quantum_state))
    rho_2q = rho.reshape(2, 2, 2, 2)

    # Pauli matrices
    sigma_x = jnp.array([[0, 1], [1, 0]], dtype=complex)
    sigma_y = jnp.array([[0, -1j], [1j, 0]], dtype=complex)
    sigma_z = jnp.array([[1, 0], [0, -1]], dtype=complex)

    # Reduced density matrix for qubit 0 (trace out qubit 1)
    rho_q0 = jnp.trace(rho_2q, axis1=1, axis2=3)
    # Reduced density matrix for qubit 1 (trace out qubit 0)
    rho_q1 = jnp.trace(rho_2q, axis1=0, axis2=2)

    # Bloch vectors: (⟨X₀⟩, ⟨Y₀⟩, ⟨Z₀⟩, ⟨X₁⟩, ⟨Y₁⟩, ⟨Z₁⟩)
    bx0 = jnp.real(jnp.trace(rho_q0 @ sigma_x))
    by0 = jnp.real(jnp.trace(rho_q0 @ sigma_y))
    bz0 = jnp.real(jnp.trace(rho_q0 @ sigma_z))
    bx1 = jnp.real(jnp.trace(rho_q1 @ sigma_x))
    by1 = jnp.real(jnp.trace(rho_q1 @ sigma_y))
    bz1 = jnp.real(jnp.trace(rho_q1 @ sigma_z))

    # Two-qubit correlations (only needed if n_state_qubits > 6)
    xx = jnp.real(jnp.trace(rho @ jnp.kron(sigma_x, sigma_x)))
    yy = jnp.real(jnp.trace(rho @ jnp.kron(sigma_y, sigma_y)))
    zz = jnp.real(jnp.trace(rho @ jnp.kron(sigma_z, sigma_z)))

    # All 9 possible features (scaled to [-π, π])
    all_features = jnp.array([bx0, by0, bz0, bx1, by1, bz1, xx, yy, zz]) * jnp.pi

    # Return exactly n_state_qubits features (pad with zeros if needed)
    if n_state_qubits >= len(all_features):
        return jnp.pad(all_features, (0, n_state_qubits - len(all_features)))
    return all_features[:n_state_qubits]
