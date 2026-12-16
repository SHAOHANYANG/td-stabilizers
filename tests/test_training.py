import jax
import numpy as np
import pytest

from tdstab.config import Config
from tdstab.pqn import make_train

SMALL = dict(
    env_name="Breakout-MinAtar",
    total_timesteps=4096,
    num_envs=8,
    num_steps=8,
    num_minibatches=4,
    num_evals=2,
    logs_per_eval=2,
    eval_num_envs=4,
)


@pytest.mark.parametrize("loss", ["mse", "two_hot", "hl_gauss"])
@pytest.mark.parametrize("norm", ["layer_norm", "none"])
@pytest.mark.parametrize("target_update_interval", [0, 2])
def test_training_runs_and_is_finite(loss, norm, target_update_interval):
    config = Config(**SMALL, loss=loss, norm=norm, target_update_interval=target_update_interval)
    metrics = jax.jit(make_train(config))(jax.random.PRNGKey(0), 5e-4)
    assert metrics["loss"].shape == (config.num_evals * config.logs_per_eval,)
    assert metrics["eval_return"].shape == (config.num_evals,)
    for name, values in metrics.items():
        assert np.isfinite(np.asarray(values)).all(), name


def test_training_is_deterministic_given_the_seed():
    train = jax.jit(make_train(Config(**SMALL)))
    first = train(jax.random.PRNGKey(3), 5e-4)
    second = train(jax.random.PRNGKey(3), 5e-4)
    np.testing.assert_array_equal(first["loss"], second["loss"])
