"""Parallelised Q-learning (PQN) with interchangeable value losses.

The training loop follows Gallici et al. (2025): vectorised environments, no
replay buffer, Q(lambda) targets computed once per rollout and several epochs
of minibatch updates on that rollout. Three components can be toggled:

* the normalisation layer (``Config.norm``),
* the value loss / output parameterisation (``Config.loss``),
* a periodically synchronised target network (``Config.target_update_interval``).

``make_train`` returns a pure function ``train(key, lr)`` that can be jitted
and vmapped over seeds and learning rates.
"""

from __future__ import annotations

from typing import Any, Callable, NamedTuple

import gymnax
import jax
import jax.numpy as jnp
import optax
from gymnax.wrappers.purerl import LogWrapper

from tdstab.config import Config
from tdstab.diagnostics import dormant_fraction, effective_rank, global_norm
from tdstab.losses import make_value_head
from tdstab.networks import QNetwork


class Transition(NamedTuple):
    obs: jnp.ndarray
    action: jnp.ndarray
    reward: jnp.ndarray
    done: jnp.ndarray


class AgentState(NamedTuple):
    params: Any
    target_params: Any
    opt_state: Any
    num_updates: jnp.ndarray


def lambda_returns(
    rewards: jnp.ndarray,
    dones: jnp.ndarray,
    next_values: jnp.ndarray,
    gamma: float,
    lam: float,
) -> jnp.ndarray:
    """Peng's Q(lambda) targets for a rollout of shape [T, N].

    ``next_values[t]`` is the bootstrap value max_a Q(s_{t+1}, a). The recursion is
    G_t = r_t + gamma (1 - d_t) [(1 - lam) next_values[t] + lam G_{t+1}],
    truncated with a one-step target at the end of the rollout.
    """
    last = rewards[-1] + gamma * (1.0 - dones[-1]) * next_values[-1]

    def backward(next_return, inputs):
        reward, done, next_value = inputs
        mixed = (1.0 - lam) * next_value + lam * next_return
        ret = reward + gamma * (1.0 - done) * mixed
        return ret, ret

    _, returns = jax.lax.scan(
        backward, last, (rewards[:-1], dones[:-1], next_values[:-1]), reverse=True
    )
    return jnp.concatenate([returns, last[None]], axis=0)


def make_train(config: Config) -> Callable[[jax.Array, jax.Array], dict[str, jnp.ndarray]]:
    env, env_params = gymnax.make(config.env_name)
    eval_env = env
    env = LogWrapper(env)
    num_actions = env.action_space(env_params).n
    obs_shape = env.observation_space(env_params).shape
    eval_horizon = int(env_params.max_steps_in_episode)

    head = make_value_head(
        config.loss, config.num_bins, config.v_min, config.v_max, config.sigma_ratio
    )
    network = QNetwork(
        num_actions=num_actions,
        num_outputs=head.num_outputs,
        norm=config.norm,
        hidden_dim=config.hidden_dim,
    )
    use_target = config.target_update_interval > 0
    minibatch_size = config.batch_size // config.num_minibatches
    eps_decay_updates = max(config.eps_decay * config.num_updates, 1.0)

    def q_values(params, obs):
        outputs, _ = network.apply(params, obs)
        return head.to_value(outputs)

    def epsilon(num_updates):
        frac = jnp.clip(num_updates / eps_decay_updates, 0.0, 1.0)
        return config.eps_start + frac * (config.eps_finish - config.eps_start)

    def eps_greedy(key, q, eps):
        key_explore, key_action = jax.random.split(key)
        random_action = jax.random.randint(key_action, q.shape[:-1], 0, num_actions)
        explore = jax.random.uniform(key_explore, q.shape[:-1]) < eps
        return jnp.where(explore, random_action, jnp.argmax(q, axis=-1))

    def train(key: jax.Array, lr: jax.Array) -> dict[str, jnp.ndarray]:
        if config.lr_linear_decay:
            schedule = lambda count: lr * jnp.maximum(1.0 - count / config.num_grad_steps, 0.0)
        else:
            schedule = lambda count: lr
        optimizer = optax.chain(
            optax.clip_by_global_norm(config.max_grad_norm),
            optax.radam(learning_rate=schedule),
        )

        key, key_init, key_reset = jax.random.split(key, 3)
        params = network.init(key_init, jnp.zeros((1, *obs_shape)))
        agent = AgentState(
            params=params,
            target_params=params,
            opt_state=optimizer.init(params),
            num_updates=jnp.zeros((), jnp.int32),
        )
        obs, env_state = jax.vmap(env.reset, in_axes=(0, None))(
            jax.random.split(key_reset, config.num_envs), env_params
        )

        def update(carry, _):
            agent, obs, env_state, key = carry
            eps = epsilon(agent.num_updates)

            def env_step(carry, _):
                obs, env_state, key = carry
                key, key_action, key_step = jax.random.split(key, 3)
                action = eps_greedy(key_action, q_values(agent.params, obs), eps)
                next_obs, env_state, reward, done, info = jax.vmap(
                    env.step, in_axes=(0, 0, 0, None)
                )(jax.random.split(key_step, config.num_envs), env_state, action, env_params)
                transition = Transition(obs, action, reward, done.astype(jnp.float32))
                return (next_obs, env_state, key), (transition, info)

            (last_obs, env_state, key), (rollout, info) = jax.lax.scan(
                env_step, (obs, env_state, key), None, config.num_steps
            )

            # Bootstrap values come from the target network if there is one,
            # otherwise from the weights that generated the rollout.
            bootstrap_params = agent.target_params if use_target else agent.params
            all_obs = jnp.concatenate([rollout.obs, last_obs[None]], axis=0)
            flat_q = q_values(bootstrap_params, all_obs.reshape((-1, *obs_shape)))
            max_q = jnp.max(flat_q, axis=-1).reshape((config.num_steps + 1, config.num_envs))
            targets = lambda_returns(
                rollout.reward, rollout.done, max_q[1:], config.gamma, config.lam
            )

            batch = (
                rollout.obs.reshape((config.batch_size, *obs_shape)),
                rollout.action.reshape((config.batch_size,)),
                targets.reshape((config.batch_size,)),
            )

            def loss_fn(params, obs_mb, action_mb, target_mb):
                outputs, _ = network.apply(params, obs_mb)
                chosen = jnp.take_along_axis(outputs, action_mb[:, None, None], axis=1)[:, 0]
                loss = jnp.mean(head.loss(chosen, target_mb))
                return loss, jnp.mean(head.to_value(chosen))

            def minibatch_step(carry, minibatch):
                params, opt_state = carry
                (loss, q_mean), grads = jax.value_and_grad(loss_fn, has_aux=True)(
                    params, *minibatch
                )
                updates, opt_state = optimizer.update(grads, opt_state, params)
                params = optax.apply_updates(params, updates)
                return (params, opt_state), (loss, q_mean, global_norm(grads))

            def epoch(carry, key_epoch):
                permutation = jax.random.permutation(key_epoch, config.batch_size)
                minibatches = jax.tree_util.tree_map(
                    lambda x: x[permutation].reshape(
                        (config.num_minibatches, minibatch_size, *x.shape[1:])
                    ),
                    batch,
                )
                return jax.lax.scan(minibatch_step, carry, minibatches)

            key, key_epochs = jax.random.split(key)
            (params, opt_state), (loss, q_mean, grad_norm) = jax.lax.scan(
                epoch,
                (agent.params, agent.opt_state),
                jax.random.split(key_epochs, config.num_epochs),
            )

            num_updates = agent.num_updates + 1
            if use_target:
                sync = num_updates % config.target_update_interval == 0
                target_params = jax.tree_util.tree_map(
                    lambda new, old: jnp.where(sync, new, old), params, agent.target_params
                )
            else:
                target_params = params
            agent = AgentState(params, target_params, opt_state, num_updates)

            clipped = (targets < head.v_min) | (targets > head.v_max)
            metrics = {
                "episode_return": jnp.mean(info["returned_episode_returns"]),
                "episode_length": jnp.mean(info["returned_episode_lengths"]),
                "loss": jnp.mean(loss),
                "q_mean": jnp.mean(q_mean),
                "target_mean": jnp.mean(targets),
                "target_max": jnp.max(targets),
                "target_clip_frac": jnp.mean(clipped),
                "grad_norm": jnp.mean(grad_norm),
                "param_norm": global_norm(params),
            }
            return (agent, last_obs, env_state, key), metrics

        def evaluate(params, key):
            """Greedy rollouts; statistics are taken over the first episode of each env."""
            key_reset, key_steps = jax.random.split(key)
            obs, state = jax.vmap(eval_env.reset, in_axes=(0, None))(
                jax.random.split(key_reset, config.eval_num_envs), env_params
            )
            initial_value = jnp.max(q_values(params, obs), axis=-1)

            def step(carry, key_step):
                obs, state, alive, ret, disc_ret, discount, length = carry
                action = jnp.argmax(q_values(params, obs), axis=-1)
                obs, state, reward, done, _ = jax.vmap(eval_env.step, in_axes=(0, 0, 0, None))(
                    jax.random.split(key_step, config.eval_num_envs), state, action, env_params
                )
                ret = ret + alive * reward
                disc_ret = disc_ret + alive * discount * reward
                length = length + alive
                discount = discount * config.gamma
                alive = alive * (1.0 - done)
                return (obs, state, alive, ret, disc_ret, discount, length), None

            zeros = jnp.zeros(config.eval_num_envs)
            init = (obs, state, zeros + 1.0, zeros, zeros, zeros + 1.0, zeros)
            (_, _, _, ret, disc_ret, _, length), _ = jax.lax.scan(
                step, init, jax.random.split(key_steps, eval_horizon)
            )
            return {
                "eval_return": jnp.mean(ret),
                "eval_length": jnp.mean(length),
                "eval_discounted_return": jnp.mean(disc_ret),
                "eval_initial_value": jnp.mean(initial_value),
            }

        def representation_stats(params, obs):
            _, features = network.apply(params, obs)
            return {
                "feature_rank": effective_rank(features).astype(jnp.float32),
                "dormant_frac": dormant_fraction(features),
                "feature_norm": jnp.mean(jnp.linalg.norm(features, axis=-1)),
            }

        def eval_block(carry, key_eval):
            carry, train_metrics = jax.lax.scan(
                update, carry, None, config.updates_per_log * config.logs_per_eval
            )
            train_metrics = jax.tree_util.tree_map(
                lambda x: jnp.mean(x.reshape((config.logs_per_eval, -1)), axis=1), train_metrics
            )
            agent, obs = carry[0], carry[1]
            eval_metrics = evaluate(agent.params, key_eval)
            eval_metrics.update(representation_stats(agent.params, obs))
            return carry, (train_metrics, eval_metrics)

        key, key_evals = jax.random.split(key)
        _, (train_metrics, eval_metrics) = jax.lax.scan(
            eval_block, (agent, obs, env_state, key), jax.random.split(key_evals, config.num_evals)
        )
        train_metrics = jax.tree_util.tree_map(lambda x: x.reshape((-1,)), train_metrics)
        return {**train_metrics, **eval_metrics}

    return train


def num_parameters(config: Config) -> int:
    env, env_params = gymnax.make(config.env_name)
    head = make_value_head(config.loss, config.num_bins, config.v_min, config.v_max)
    network = QNetwork(
        num_actions=env.action_space(env_params).n,
        num_outputs=head.num_outputs,
        norm=config.norm,
        hidden_dim=config.hidden_dim,
    )
    params = network.init(
        jax.random.PRNGKey(0), jnp.zeros((1, *env.observation_space(env_params).shape))
    )
    return int(sum(x.size for x in jax.tree_util.tree_leaves(params)))
