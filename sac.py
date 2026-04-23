"""
DQC RL Pulse Optimization – SAC Algorithm
===========================================
Soft Actor-Critic (Haarnoja et al., 2018) implementation in JAX/Optax.

Key features:
- Off-policy: replay buffer reuses expensive PennyLane simulations
- Entropy-maximized exploration in DLA space
- Automatic temperature (α) tuning
- Twin Q-networks to prevent overestimation
- Polyak-averaged target networks
"""

from __future__ import annotations
from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax

from agent import (
    GaussianActor,
    TwinQCritic,
    sample_action,
    create_actor,
    create_critic,
)
from config import Config


# ═══════════════════════════════════════════════════════════════════════
# Replay Buffer
# ═══════════════════════════════════════════════════════════════════════

class ReplayBuffer:
    """Simple numpy-backed replay buffer for SAC.

    Stores transitions ``(obs, action, reward, next_obs, done)`` in
    pre-allocated arrays and supports uniform random sampling.
    """

    def __init__(self, capacity: int, obs_dim: int, action_dim: int):
        self.capacity = capacity
        self.idx = 0
        self.size = 0

        self.obs = jnp.zeros((capacity, obs_dim))
        self.actions = jnp.zeros((capacity, action_dim))
        self.rewards = jnp.zeros(capacity)
        self.next_obs = jnp.zeros((capacity, obs_dim))
        self.dones = jnp.zeros(capacity)

    def add(self, obs, action, reward, next_obs, done):
        """Add a single transition."""
        idx = self.idx % self.capacity
        self.obs = self.obs.at[idx].set(obs)
        self.actions = self.actions.at[idx].set(action)
        self.rewards = self.rewards.at[idx].set(reward)
        self.next_obs = self.next_obs.at[idx].set(next_obs)
        self.dones = self.dones.at[idx].set(float(done))
        self.idx += 1
        self.size = min(self.size + 1, self.capacity)

    def sample(self, key, batch_size: int):
        """Sample a random mini-batch."""
        indices = jax.random.randint(key, (batch_size,), 0, self.size)
        return Batch(
            obs=self.obs[indices],
            actions=self.actions[indices],
            rewards=self.rewards[indices],
            next_obs=self.next_obs[indices],
            dones=self.dones[indices],
        )


class Batch(NamedTuple):
    obs: jnp.ndarray
    actions: jnp.ndarray
    rewards: jnp.ndarray
    next_obs: jnp.ndarray
    dones: jnp.ndarray


# ═══════════════════════════════════════════════════════════════════════
# SAC Trainer
# ═══════════════════════════════════════════════════════════════════════

class SACTrainer:
    """Soft Actor-Critic trainer.

    Parameters
    ----------
    config : Config
        Must contain SAC hyperparameters (learning rates, gamma, tau, etc.).
    obs_dim : int
        Observation space dimensionality.
    action_dim : int
        Action space dimensionality (default 3).
    seed : int
        Random seed.
    """

    def __init__(self, config: Config, obs_dim: int, action_dim: int = 3, seed: int = 0):
        self.config = config
        self.obs_dim = obs_dim
        self.action_dim = action_dim

        key = jax.random.PRNGKey(seed)
        key_a, key_c, key_ct, self.key = jax.random.split(key, 4)

        hidden = (config.hidden_size, config.hidden_size)

        # ── Actor ──────────────────────────────────────────────────────
        self.actor_model, self.actor_params = create_actor(
            key_a, obs_dim, action_dim, hidden
        )
        self.actor_optimizer = optax.adam(config.learning_rate_actor)
        self.actor_opt_state = self.actor_optimizer.init(self.actor_params)

        # ── Critic (twin Q) ────────────────────────────────────────────
        self.critic_model, self.critic_params = create_critic(
            key_c, obs_dim, action_dim, hidden
        )
        self.critic_optimizer = optax.adam(config.learning_rate_critic)
        self.critic_opt_state = self.critic_optimizer.init(self.critic_params)

        # ── Target Critic ──────────────────────────────────────────────
        _, self.target_critic_params = create_critic(
            key_ct, obs_dim, action_dim, hidden
        )
        # Copy initial params
        self.target_critic_params = jax.tree_util.tree_map(
            lambda x: x.copy(), self.critic_params
        )

        # ── Temperature (α) — auto-tuned ──────────────────────────────
        self.log_alpha = jnp.log(config.alpha_init)
        self.target_entropy = -float(action_dim)  # -dim(A) = -3
        self.alpha_optimizer = optax.adam(config.learning_rate_alpha)
        self.alpha_opt_state = self.alpha_optimizer.init(self.log_alpha)

        # ── Replay Buffer ─────────────────────────────────────────────
        self.buffer = ReplayBuffer(config.replay_buffer_size, obs_dim, action_dim)

    # ── Public API ─────────────────────────────────────────────────────

    @property
    def alpha(self):
        return jnp.exp(self.log_alpha)

    def select_action(self, obs, deterministic=False):
        """Select action given observation.

        Parameters
        ----------
        obs : jnp.ndarray
            Shape ``(obs_dim,)``.
        deterministic : bool
            If True, use mean action (no sampling).
        """
        if deterministic:
            from agent import deterministic_action
            return deterministic_action(self.actor_params, self.actor_model, obs)

        self.key, subkey = jax.random.split(self.key)
        action, _ = sample_action(self.actor_params, self.actor_model, obs, subkey)
        return action

    def store_transition(self, obs, action, reward, next_obs, done):
        """Store a transition in the replay buffer."""
        self.buffer.add(obs, action, reward, next_obs, done)

    def update(self):
        """Perform one SAC update step (critic, actor, α, target).

        Returns
        -------
        dict
            Training metrics (losses, alpha value).
        """
        if self.buffer.size < self.config.batch_size:
            return {}

        self.key, subkey = jax.random.split(self.key)
        batch = self.buffer.sample(subkey, self.config.batch_size)

        # ── Update Critic ──────────────────────────────────────────────
        critic_loss, critic_grads = self._critic_loss_and_grad(batch)
        critic_updates, self.critic_opt_state = self.critic_optimizer.update(
            critic_grads, self.critic_opt_state, self.critic_params
        )
        self.critic_params = optax.apply_updates(self.critic_params, critic_updates)

        # ── Update Actor ───────────────────────────────────────────────
        actor_loss, actor_grads, mean_log_prob = self._actor_loss_and_grad(batch)
        actor_updates, self.actor_opt_state = self.actor_optimizer.update(
            actor_grads, self.actor_opt_state, self.actor_params
        )
        self.actor_params = optax.apply_updates(self.actor_params, actor_updates)

        # ── Update Temperature ─────────────────────────────────────────
        alpha_loss, alpha_grad = self._alpha_loss_and_grad(mean_log_prob)
        alpha_updates, self.alpha_opt_state = self.alpha_optimizer.update(
            alpha_grad, self.alpha_opt_state, self.log_alpha
        )
        self.log_alpha = optax.apply_updates(self.log_alpha, alpha_updates)

        # ── Soft-update target network ─────────────────────────────────
        self.target_critic_params = jax.tree_util.tree_map(
            lambda tp, cp: self.config.tau * cp + (1.0 - self.config.tau) * tp,
            self.target_critic_params, self.critic_params,
        )

        return {
            "critic_loss": float(critic_loss),
            "actor_loss": float(actor_loss),
            "alpha_loss": float(alpha_loss),
            "alpha": float(self.alpha),
            "mean_log_prob": float(mean_log_prob),
        }

    # ── Private loss computations ──────────────────────────────────────

    def _critic_loss_and_grad(self, batch: Batch):
        """Compute critic loss and gradients."""

        # Target Q-value
        self.key, subkey = jax.random.split(self.key)
        next_actions, next_log_probs = _sample_batch_actions(
            self.actor_params, self.actor_model, batch.next_obs, subkey
        )
        target_q1, target_q2 = self.critic_model.apply(
            self.target_critic_params, batch.next_obs, next_actions
        )
        target_q = jnp.minimum(target_q1, target_q2) - self.alpha * next_log_probs
        target_value = batch.rewards + self.config.gamma * (1.0 - batch.dones) * target_q

        def critic_loss_fn(critic_params):
            q1, q2 = self.critic_model.apply(critic_params, batch.obs, batch.actions)
            loss = jnp.mean((q1 - target_value) ** 2) + jnp.mean((q2 - target_value) ** 2)
            return loss

        loss, grads = jax.value_and_grad(critic_loss_fn)(self.critic_params)
        return loss, grads

    def _actor_loss_and_grad(self, batch: Batch):
        """Compute actor loss and gradients."""
        self.key, subkey = jax.random.split(self.key)

        def actor_loss_fn(actor_params):
            actions, log_probs = _sample_batch_actions(
                actor_params, self.actor_model, batch.obs, subkey
            )
            q1, q2 = self.critic_model.apply(self.critic_params, batch.obs, actions)
            min_q = jnp.minimum(q1, q2)
            loss = jnp.mean(self.alpha * log_probs - min_q)
            return loss, log_probs.mean()

        (loss, mean_log_prob), grads = jax.value_and_grad(
            actor_loss_fn, has_aux=True
        )(self.actor_params)

        return loss, grads, mean_log_prob

    def _alpha_loss_and_grad(self, mean_log_prob):
        """Compute temperature loss and gradient."""

        def alpha_loss_fn(log_alpha):
            return -jnp.exp(log_alpha) * (mean_log_prob + self.target_entropy)

        loss, grad = jax.value_and_grad(alpha_loss_fn)(self.log_alpha)
        return loss, grad


# ═══════════════════════════════════════════════════════════════════════
# Batch-level action sampling (vmap helper)
# ═══════════════════════════════════════════════════════════════════════

def _sample_batch_actions(actor_params, actor_model, obs_batch, key):
    """Sample actions for a batch of observations.

    Parameters
    ----------
    actor_params : params
    actor_model : GaussianActor
    obs_batch : jnp.ndarray, shape (batch, obs_dim)
    key : PRNGKey

    Returns
    -------
    actions : shape (batch, action_dim)
    log_probs : shape (batch,)
    """
    batch_size = obs_batch.shape[0]
    keys = jax.random.split(key, batch_size)

    def _sample_single(obs, k):
        return sample_action(actor_params, actor_model, obs, k)

    actions, log_probs = jax.vmap(_sample_single)(obs_batch, keys)
    return actions, log_probs
