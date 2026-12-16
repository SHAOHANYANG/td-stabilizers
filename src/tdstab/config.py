"""Experiment configuration."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class Config:
    # Environment
    env_name: str = "Breakout-MinAtar"
    total_timesteps: int = 10_000_000
    num_envs: int = 128
    num_steps: int = 32

    # Optimisation (defaults follow the PQN MinAtar configuration)
    num_epochs: int = 2
    num_minibatches: int = 32
    lr: float = 5e-4
    lr_linear_decay: bool = True
    max_grad_norm: float = 10.0
    gamma: float = 0.99
    lam: float = 0.65

    # Exploration
    eps_start: float = 1.0
    eps_finish: float = 0.05
    eps_decay: float = 0.1  # fraction of training over which epsilon is annealed

    # Network
    norm: str = "layer_norm"  # "layer_norm" | "none"
    hidden_dim: int = 128

    # Value loss
    loss: str = "mse"  # "mse" | "two_hot" | "hl_gauss"
    num_bins: int = 51
    v_min: float = -2.0
    v_max: float = 30.0
    sigma_ratio: float = 0.75  # HL-Gauss smoothing, in units of bin width

    # Target network: 0 disables it, K > 0 copies the online weights every K updates
    target_update_interval: int = 0

    # Logging and evaluation
    num_evals: int = 20
    logs_per_eval: int = 10
    eval_num_envs: int = 128

    def __post_init__(self) -> None:
        if self.norm not in ("layer_norm", "none"):
            raise ValueError(f"unknown norm: {self.norm}")
        if self.loss not in ("mse", "two_hot", "hl_gauss"):
            raise ValueError(f"unknown loss: {self.loss}")
        if (self.num_envs * self.num_steps) % self.num_minibatches != 0:
            raise ValueError("num_minibatches must divide num_envs * num_steps")
        if self.updates_per_log < 1:
            raise ValueError("total_timesteps is too small for the logging schedule")

    @property
    def batch_size(self) -> int:
        return self.num_envs * self.num_steps

    @property
    def updates_per_log(self) -> int:
        budget = self.total_timesteps // self.batch_size
        return budget // (self.num_evals * self.logs_per_eval)

    @property
    def num_updates(self) -> int:
        return self.updates_per_log * self.logs_per_eval * self.num_evals

    @property
    def num_grad_steps(self) -> int:
        return self.num_updates * self.num_epochs * self.num_minibatches

    def replace(self, **changes: Any) -> "Config":
        return dataclasses.replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "Config":
        fields = {f.name: f for f in dataclasses.fields(cls)}
        unknown = set(values) - set(fields)
        if unknown:
            raise KeyError(f"unknown config keys: {sorted(unknown)}")
        casted = {}
        for key, value in values.items():
            kind = fields[key].type
            if kind == "int":
                value = int(float(value))
            elif kind == "float":
                value = float(value)
            elif kind == "bool":
                value = bool(value)
            casted[key] = value
        return cls(**casted)
