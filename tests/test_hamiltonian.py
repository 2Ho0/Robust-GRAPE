"""
Unit tests for the DQC Hamiltonian and delay model.
"""

import jax
import jax.numpy as jnp
import pennylane as qml
import pytest

jax.config.update("jax_enable_x64", True)

from config import default_config
from hamiltonian import (
    build_mqc_hamiltonian,
    compute_delay_phase_error,
    apply_phase_offset_to_params,
    inject_delay_noise,
    build_drift_hamiltonian,
)


class TestHamiltonianConstruction:
    """Test that the Hamiltonian is correctly constructed."""

    def test_drift_hamiltonian_exists(self):
        config = default_config()
        H_drift = build_drift_hamiltonian(config)
        assert H_drift is not None

    def test_full_hamiltonian_construction(self):
        config = default_config()
        H, H_drive_A, H_drive_B, H_drift = build_mqc_hamiltonian(config)
        assert H is not None
        assert H_drive_A is not None
        assert H_drive_B is not None

    def test_two_qubit_state_dim(self):
        config = default_config()
        state_dim = 2 ** len(config.wires)
        assert state_dim == 4, "2-qubit system should have state_dim = 4"


class TestDelayModel:
    """Test delay-related computations."""

    def test_zero_delay_no_phase_error(self):
        """Delay = 0 should produce zero phase error."""
        error = compute_delay_phase_error(4.81, 0.0)
        assert abs(error) < 1e-10

    def test_phase_error_positive_delay(self):
        """Positive delay should produce a positive phase error."""
        error = compute_delay_phase_error(4.81, 2.0)
        assert error > 0
        assert error < 2 * jnp.pi  # Should be mod 2π

    def test_phase_offset_application(self):
        """Phase offset should modify Node B's phase channel."""
        params = jnp.array([[0.1, 0.2], [0.5, 0.6]])  # (2, 2): ampl, phase
        offset = 0.3
        result = apply_phase_offset_to_params(params, offset)

        # Amplitude unchanged
        assert jnp.allclose(result[0], params[0])
        # Phase offset applied
        assert jnp.allclose(result[1], params[1] + offset)

    def test_delay_noise_injection(self):
        """Delay noise should add phase error to Node B."""
        config = default_config(delay_ns=2.0)
        params = jnp.array([[0.1, 0.2], [0.0, 0.0]])

        result = inject_delay_noise(params, config)
        expected_error = compute_delay_phase_error(config.qubit_freqs[1], config.delay_ns)

        # Amplitude unchanged
        assert jnp.allclose(result[0], params[0])
        # Phase should have error added
        assert jnp.allclose(result[1], params[1] + expected_error)

    def test_phase_error_scales_with_delay(self):
        """Phase error should change with different delays."""
        error_1 = compute_delay_phase_error(4.81, 1.0)
        error_2 = compute_delay_phase_error(4.81, 2.0)
        # They should be different (not necessarily linear due to mod 2π)
        assert error_1 != error_2


class TestConfig:
    """Test configuration."""

    def test_default_config_creation(self):
        config = default_config()
        assert config.pulse_duration == 22.4
        assert config.n_segments == 8
        assert len(config.qubit_freqs) == 2

    def test_delay_override(self):
        config = default_config(delay_ns=5.0)
        assert config.delay_ns == 5.0

    def test_segment_duration_derived(self):
        config = default_config()
        expected = config.pulse_duration / config.n_segments
        assert abs(config.segment_duration - expected) < 1e-10


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
