"""Off-policy policy evaluation on Baird's counterexample (Baird, 1995).

Seven states; the target policy always moves to the last state, all rewards are
zero, so the true value function is identically zero. With the standard
over-parameterised linear features, semi-gradient TD(0) diverges under the
uniform state distribution induced by the behaviour policy.

We run the expected (synchronous) semi-gradient update, which removes sampling
noise and isolates the effect of the function approximator and the loss.
"""

from __future__ import annotations

from dataclasses import dataclass

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax

from tdstab.losses import ValueHead, make_value_head

NUM_STATES = 7
TERMINAL_OF_TARGET_POLICY = 6


def baird_features() -> jnp.ndarray:
    """Rows are states: 2 e_i + e_7 for the six upper states, e_6 + 2 e_7 for the lower one."""
    features = jnp.zeros((NUM_STATES, 8))
    features = features.at[jnp.arange(6), jnp.arange(6)].set(2.0)
    features = features.at[:6, 7].set(1.0)
    features = features.at[6, 6].set(1.0)
    features = features.at[6, 7].set(2.0)
    return features


@dataclass(frozen=True)
class BairdConfig:
    model: str = "linear"  # "linear" | "mlp" | "mlp_ln"
    loss: str = "mse"  # "mse" | "mse_tanh" | "two_hot" | "hl_gauss"
    hidden_dim: int = 16
    num_bins: int = 51
    v_min: float = -10.0
    v_max: float = 40.0
    sigma_ratio: float = 0.75
    initial_value: float = 15.0  # initial prediction; equals the support midpoint
    gamma: float = 0.99
    lr: float = 0.01
    num_steps: int = 50_000
    log_every: int = 100


class ValueNetwork(nn.Module):
    model: str
    num_outputs: int
    hidden_dim: int
    output_bias: float

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        if self.model != "linear":
            x = nn.Dense(self.hidden_dim)(x)
            if self.model == "mlp_ln":
                x = nn.LayerNorm(use_bias=False, use_scale=False)(x)
            x = nn.relu(x)
        return nn.Dense(self.num_outputs, bias_init=nn.initializers.constant(self.output_bias))(x)


def bounded_regression_head(v_min: float, v_max: float) -> ValueHead:
    """Squared error on a tanh-squashed scalar confined to [v_min, v_max].

    A control that shares the bounded range of the categorical heads but keeps
    the regression loss; its initial prediction is the support midpoint.
    """
    center, half_range = 0.5 * (v_min + v_max), 0.5 * (v_max - v_min)
    to_value = lambda out: center + half_range * jnp.tanh(out[..., 0])
    return ValueHead(
        name="mse_tanh",
        num_outputs=1,
        to_value=to_value,
        loss=lambda out, target: 0.5 * jnp.square(to_value(out) - target),
        v_min=v_min,
        v_max=v_max,
    )


def make_run(config: BairdConfig):
    """Returns ``run(key) -> dict`` giving the value error and largest |value| over training."""
    features = baird_features()
    if config.loss == "mse_tanh":
        head = bounded_regression_head(config.v_min, config.v_max)
    else:
        head = make_value_head(
            config.loss, config.num_bins, config.v_min, config.v_max, config.sigma_ratio
        )
    # A scalar head starts at ``initial_value`` through its bias; categorical heads
    # start at the support midpoint because their initial logits are near uniform.
    network = ValueNetwork(
        model=config.model,
        num_outputs=head.num_outputs,
        hidden_dim=config.hidden_dim,
        output_bias=config.initial_value if config.loss == "mse" else 0.0,
    )
    optimizer = optax.sgd(config.lr)

    def values(params):
        return head.to_value(network.apply(params, features))

    def loss_fn(params):
        outputs = network.apply(params, features)
        bootstrap = jax.lax.stop_gradient(head.to_value(outputs)[TERMINAL_OF_TARGET_POLICY])
        targets = jnp.full((NUM_STATES,), config.gamma * bootstrap)
        return jnp.mean(head.loss(outputs, targets))

    def step(carry, _):
        params, opt_state = carry
        grads = jax.grad(loss_fn)(params)
        updates, opt_state = optimizer.update(grads, opt_state)
        return (optax.apply_updates(params, updates), opt_state), None

    def log_block(carry, _):
        carry, _ = jax.lax.scan(step, carry, None, config.log_every)
        v = values(carry[0])
        return carry, (jnp.sqrt(jnp.mean(jnp.square(v))), jnp.max(jnp.abs(v)))

    def run(key: jax.Array) -> dict[str, jnp.ndarray]:
        params = network.init(key, features)
        initial = values(params)
        _, (rmse, max_abs) = jax.lax.scan(
            log_block, (params, optimizer.init(params)), None, config.num_steps // config.log_every
        )
        first = jnp.sqrt(jnp.mean(jnp.square(initial)))
        return {
            "value_rmse": jnp.concatenate([first[None], rmse]),
            "value_max_abs": jnp.concatenate([jnp.max(jnp.abs(initial))[None], max_abs]),
        }

    return run
