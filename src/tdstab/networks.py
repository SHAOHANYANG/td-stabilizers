"""Q-network for MinAtar: one convolution and one hidden layer, as in PQN."""

from __future__ import annotations

import flax.linen as nn
import jax.numpy as jnp


class QNetwork(nn.Module):
    """Returns per-action outputs of shape [batch, actions, num_outputs] and the
    post-activation hidden features of shape [batch, hidden_dim]."""

    num_actions: int
    num_outputs: int = 1
    norm: str = "layer_norm"
    hidden_dim: int = 128

    @nn.compact
    def __call__(self, obs: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        normalize = (lambda x: nn.LayerNorm()(x)) if self.norm == "layer_norm" else (lambda x: x)
        init = nn.initializers.he_normal()

        x = nn.Conv(16, kernel_size=(3, 3), strides=1, padding="VALID", kernel_init=init)(obs)
        x = nn.relu(normalize(x))
        x = x.reshape((x.shape[0], -1))
        x = nn.Dense(self.hidden_dim, kernel_init=init)(x)
        features = nn.relu(normalize(x))
        out = nn.Dense(self.num_actions * self.num_outputs)(features)
        return out.reshape((out.shape[0], self.num_actions, self.num_outputs)), features
