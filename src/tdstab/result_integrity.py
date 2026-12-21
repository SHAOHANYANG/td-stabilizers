"""Offline checks for experiment artifacts; no JAX or GPU is required.

A non-finite training result can be a scientifically meaningful divergence.
Report it separately rather than deleting data or silently calling it corrupt.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

TRAIN_METRICS = (
    "episode_return", "episode_length", "loss", "q_mean", "target_mean",
    "target_max", "target_clip_frac", "grad_norm", "param_norm",
)
EVAL_METRICS = (
    "eval_return", "eval_length", "eval_discounted_return", "eval_initial_value",
    "feature_rank", "dormant_frac", "feature_norm",
)


class ResultIntegrityError(ValueError):
    """An artifact is incomplete, corrupt, or belongs to a different run."""


@dataclass(frozen=True)
class ResultCheck:
    nonfinite: dict[str, int]
    nonfinite_final_runs: int


def minatar_shapes(config, seeds: list[int], lrs: list[float]) -> dict[str, tuple[int, ...]]:
    shared = (len(lrs), len(seeds))
    return {
        **{k: (*shared, config.num_evals * config.logs_per_eval) for k in TRAIN_METRICS},
        **{k: (*shared, config.num_evals) for k in EVAL_METRICS},
    }


def check_metrics(
    metrics: Mapping[str, np.ndarray],
    shapes: Mapping[str, tuple[int, ...]],
    final_metric: str,
    final_window: int = 1,
) -> ResultCheck:
    missing = set(shapes) - set(metrics)
    if missing:
        raise ResultIntegrityError(f"missing metrics: {sorted(missing)}")
    nonfinite = {}
    for name, expected in shapes.items():
        values = np.asarray(metrics[name])
        if values.shape != expected:
            raise ResultIntegrityError(f"{name}: shape {values.shape} != {expected}")
        if values.dtype.kind not in "fiu":
            raise ResultIntegrityError(f"{name}: expected a real numeric array, got {values.dtype}")
        count = int(np.count_nonzero(~np.isfinite(values)))
        if count:
            nonfinite[name] = count
    final = np.asarray(metrics[final_metric])[..., -final_window:]
    return ResultCheck(nonfinite, int(np.count_nonzero(~np.isfinite(final).all(axis=-1))))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_pair(
    npz: Path,
    expected_metadata: Mapping,
    shapes: Mapping[str, tuple[int, ...]],
    final_metric: str = "eval_return",
    final_window: int = 2,
) -> ResultCheck:
    """Check both files, their run identity, arrays, and an optional checksum.

    Original committed results predate the checksum; they remain readable.
    """
    meta_path = npz.with_suffix(".json")
    if not npz.is_file() or not meta_path.is_file():
        raise ResultIntegrityError(f"missing NPZ/JSON pair: {npz.name}")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise ResultIntegrityError("metadata must be a JSON object")
        mismatches = [key for key, value in expected_metadata.items() if key not in meta or meta[key] != value]
        if mismatches:
            raise ResultIntegrityError(f"metadata mismatch: {', '.join(mismatches)}")
        if "npz_sha256" in meta and meta["npz_sha256"] != _sha256(npz):
            raise ResultIntegrityError("NPZ checksum mismatch")
        with np.load(npz, allow_pickle=False) as archive:
            # Read every array, including unexpected metrics, to detect bad ZIP members.
            if len(set(archive.files)) != len(archive.files):
                raise ResultIntegrityError("duplicate metric names")
            metrics = {name: archive[name] for name in archive.files}
        return check_metrics(metrics, shapes, final_metric, final_window)
    except ResultIntegrityError:
        raise
    except Exception as exc:
        raise ResultIntegrityError(f"unreadable result {npz.name}: {exc}") from exc


def write_pair(npz: Path, metrics: Mapping[str, np.ndarray], metadata: Mapping) -> None:
    """Stage both files and publish metadata last, with a content checksum.

    Removing the old metadata before publishing new arrays ensures a crash
    between the two replacements cannot masquerade as a completed old run.
    Workers must own disjoint runs (as in the existing sharding scheme).
    """
    npz.parent.mkdir(parents=True, exist_ok=True)
    meta_path = npz.with_suffix(".json")
    with tempfile.TemporaryDirectory(prefix=".staging-", dir=npz.parent) as directory:
        staged_npz = Path(directory) / npz.name
        staged_meta = staged_npz.with_suffix(".json")
        np.savez_compressed(staged_npz, **metrics)
        staged_meta.write_text(
            json.dumps({**metadata, "npz_sha256": _sha256(staged_npz)}, indent=2),
            encoding="utf-8",
        )
        meta_path.unlink(missing_ok=True)
        staged_npz.replace(npz)
        staged_meta.replace(meta_path)
