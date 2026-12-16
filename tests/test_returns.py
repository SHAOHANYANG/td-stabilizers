import numpy as np

from tdstab.pqn import lambda_returns


def reference(rewards, dones, next_values, gamma, lam):
    horizon = rewards.shape[0]
    out = np.zeros_like(rewards)
    out[-1] = rewards[-1] + gamma * (1 - dones[-1]) * next_values[-1]
    for t in range(horizon - 2, -1, -1):
        mixed = (1 - lam) * next_values[t] + lam * out[t + 1]
        out[t] = rewards[t] + gamma * (1 - dones[t]) * mixed
    return out


def random_rollout(seed=0, horizon=16, num_envs=5):
    rng = np.random.default_rng(seed)
    rewards = rng.normal(size=(horizon, num_envs)).astype(np.float32)
    dones = (rng.random((horizon, num_envs)) < 0.15).astype(np.float32)
    next_values = rng.normal(size=(horizon, num_envs)).astype(np.float32)
    return rewards, dones, next_values


def test_matches_reference_recursion():
    rollout = random_rollout()
    for lam in (0.0, 0.65, 1.0):
        np.testing.assert_allclose(
            lambda_returns(*rollout, 0.99, lam), reference(*rollout, 0.99, lam), atol=1e-5
        )


def test_lambda_zero_is_one_step_td():
    rewards, dones, next_values = random_rollout(1)
    expected = rewards + 0.99 * (1 - dones) * next_values
    np.testing.assert_allclose(lambda_returns(rewards, dones, next_values, 0.99, 0.0), expected, atol=1e-5)


def test_lambda_one_is_discounted_return_within_episode():
    rewards = np.ones((4, 1), np.float32)
    dones = np.array([[0.0], [0.0], [0.0], [1.0]], np.float32)
    next_values = np.full((4, 1), 100.0, np.float32)
    out = np.asarray(lambda_returns(rewards, dones, next_values, 0.5, 1.0))
    np.testing.assert_allclose(out[:, 0], [1.875, 1.75, 1.5, 1.0], atol=1e-6)
