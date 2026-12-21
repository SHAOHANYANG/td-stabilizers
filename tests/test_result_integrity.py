"""Regression tests for cached experiment identity and offline result checks."""
from __future__ import annotations

import json
import runpy

import numpy as np
import pytest

from tdstab.config import Config
from tdstab import experiment as E
from tdstab.result_integrity import ResultIntegrityError, check_pair, minatar_shapes


@pytest.fixture
def spec(tmp_path):
    cfg = Config()
    run = E.Run("test", cfg, {})
    exp = E.Experiment("unit", [100, 101], [0.0005], [run])
    target = tmp_path / exp.name / f"{run.name}.npz"
    metadata = E.run_metadata(exp, run)
    shapes = minatar_shapes(cfg, exp.seeds, exp.lrs)
    metrics = {name: np.ones(shape, dtype=np.float32) for name, shape in shapes.items()}
    return exp, target, metadata, shapes, metrics


def save_legacy(target, meta, metrics):
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **metrics)
    target.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")


def no_training(*_args, **_kwargs):
    pytest.fail("cached result should not start training")


def test_valid_legacy_cache_is_skipped(spec, tmp_path, monkeypatch):
    exp, target, meta, shapes, metrics = spec
    save_legacy(target, meta, metrics)
    monkeypatch.setattr(E, "execute", no_training)
    E.run_experiment(exp, tmp_path)
    assert check_pair(target, meta, shapes).nonfinite == {}


@pytest.mark.parametrize("field,new_value", [
    ("seeds", [102, 103]),
    ("lrs", [0.0008]),
    ("config", {"total_timesteps": 1_000_000}),
    ("env_steps", 100),
])
def test_same_filename_different_identity_is_rejected(spec, tmp_path, monkeypatch, field, new_value):
    exp, target, meta, _, metrics = spec
    save_legacy(target, {**meta, field: new_value}, metrics)
    saved = target.read_bytes()
    monkeypatch.setattr(E, "execute", no_training)
    with pytest.raises(ResultIntegrityError, match="metadata mismatch"):
        E.run_experiment(exp, tmp_path)
    assert target.read_bytes() == saved


@pytest.mark.parametrize("missing", ["json", "npz"])
def test_one_missing_file_is_not_skipped(spec, tmp_path, monkeypatch, missing):
    exp, target, meta, _, metrics = spec
    save_legacy(target, meta, metrics)
    target.with_suffix(f".{missing}").unlink()
    monkeypatch.setattr(E, "execute", no_training)
    with pytest.raises(ResultIntegrityError, match="missing NPZ/JSON pair"):
        E.run_experiment(exp, tmp_path)


def test_corrupt_npz_is_rejected(spec, tmp_path, monkeypatch):
    exp, target, meta, _, metrics = spec
    save_legacy(target, meta, metrics)
    target.write_bytes(b"incomplete")
    monkeypatch.setattr(E, "execute", no_training)
    with pytest.raises(ResultIntegrityError, match="unreadable result"):
        E.run_experiment(exp, tmp_path)


def test_corrupt_json_is_rejected(spec):
    _, target, meta, shapes, metrics = spec
    save_legacy(target, meta, metrics)
    target.with_suffix(".json").write_text("{", encoding="utf-8")
    with pytest.raises(ResultIntegrityError, match="unreadable result"):
        check_pair(target, meta, shapes)


@pytest.mark.parametrize("issue", ["shape", "missing", "dtype"])
def test_invalid_metric_is_rejected(spec, issue):
    _, target, meta, shapes, metrics = spec
    if issue == "shape":
        metrics["eval_return"] = metrics["eval_return"][..., :-1]
    elif issue == "missing":
        metrics.pop("eval_return")
    else:
        metrics["eval_return"] = metrics["eval_return"].astype(str)
    save_legacy(target, meta, metrics)
    with pytest.raises(ResultIntegrityError):
        check_pair(target, meta, shapes)


def test_nonfinite_values_are_reported_not_erased(spec):
    _, target, meta, shapes, metrics = spec
    metrics["eval_return"][0, 1, -1] = np.nan
    metrics["loss"][0, 0, 0] = np.inf
    save_legacy(target, meta, metrics)
    check = check_pair(target, meta, shapes)
    assert check.nonfinite == {"loss": 1, "eval_return": 1}
    assert check.nonfinite_final_runs == 1


def test_overwrite_replaces_pair_and_adds_checksum(spec, tmp_path, monkeypatch):
    exp, target, meta, shapes, metrics = spec
    save_legacy(target, {**meta, "seeds": [5, 6]}, metrics)
    monkeypatch.setattr(E, "execute", lambda *_: (metrics, 0.1))
    monkeypatch.setattr(E, "parameter_count", lambda _: 123)
    E.run_experiment(exp, tmp_path, overwrite=True)
    metadata = json.loads(target.with_suffix(".json").read_text())
    assert metadata["seeds"] == exp.seeds
    assert len(metadata["npz_sha256"]) == 64
    assert check_pair(target, meta, shapes).nonfinite == {}
    # Rewrite valid-shaped arrays without updating metadata: checksum catches it.
    np.savez_compressed(target, **{**metrics, "loss": np.zeros(shapes["loss"])})
    with pytest.raises(ResultIntegrityError, match="checksum mismatch"):
        check_pair(target, meta, shapes)


def test_new_results_are_written_and_cached(spec, tmp_path, monkeypatch):
    exp, target, meta, shapes, metrics = spec
    monkeypatch.setattr(E, "execute", lambda *_: (metrics, 0.1))
    monkeypatch.setattr(E, "parameter_count", lambda _: 123)
    E.run_experiment(exp, tmp_path)
    check_pair(target, meta, shapes)
    monkeypatch.setattr(E, "execute", no_training)
    E.run_experiment(exp, tmp_path)


def test_smoke_defaults_and_protection():
    parse = runpy.run_path("scripts/run_experiment.py")["parse_args"]
    assert parse(["x.yaml"]).output_dir == "results/raw"
    assert parse(["x.yaml", "--num-seeds", "2"]).output_dir == "results/smoke"
    assert parse(["x.yaml", "--total-timesteps", "1e6", "--output-dir", "scratch"]).output_dir == "scratch"
    for args in [
        ["--num-seeds", "0"],
        ["--total-timesteps", "1.5"],
        ["--num-seeds", "2", "--output-dir", "results/raw", "--overwrite"],
    ]:
        with pytest.raises(SystemExit) as exc:
            parse(["x.yaml", *args])
        assert exc.value.code == 2


def test_directory_audit_reports_unexpected_and_missing_pairs(spec, tmp_path):
    _, target, meta, shapes, metrics = spec
    save_legacy(target, meta, metrics)
    audit = runpy.run_path("scripts/validate_results.py")["audit_directory"]
    expected = {"test": (meta, shapes, 2)}
    assert audit(target.parent, expected, "eval_return", 2) == []
    (target.parent / "unexpected.json").write_text("{}")
    target.with_suffix(".json").unlink()
    errors = audit(target.parent, expected, "eval_return", 2)
    assert len(errors) == 2
    assert any("unexpected result" in e for e in errors)
    assert any("missing NPZ/JSON pair" in e for e in errors)


def test_interruption_between_replacements_leaves_incomplete_pair(spec, monkeypatch):
    from pathlib import Path
    from tdstab.result_integrity import write_pair

    _, target, meta, shapes, metrics = spec
    save_legacy(target, meta, metrics)
    replace = Path.replace

    def interrupt(self, destination):
        if self.suffix == ".json":
            raise OSError("simulated interruption")
        return replace(self, destination)

    monkeypatch.setattr(Path, "replace", interrupt)
    with pytest.raises(OSError, match="simulated interruption"):
        write_pair(target, metrics, meta)
    assert target.is_file()
    assert not target.with_suffix(".json").exists()
    with pytest.raises(ResultIntegrityError, match="missing NPZ/JSON pair"):
        check_pair(target, meta, shapes)


@pytest.mark.skipif(__import__("shutil").which("bash") is None, reason="Bash required")
def test_parallel_launcher_reports_worker_failure(tmp_path):
    import os
    import subprocess
    from pathlib import Path

    original = Path("scripts/run_all.sh").resolve()
    fake = tmp_path / "python"
    fake.write_text(
        '#!/bin/sh\ncase "$*" in *"--shard 1/2"*) exit 23;; *) exit 0;; esac\n',
        encoding="utf-8",
    )
    fake.chmod(0o755)
    env = {**os.environ, "NUM_WORKERS": "2", "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"}
    result = subprocess.run(["bash", str(original)], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == 1
    assert "Worker 1 failed" in result.stderr
    result = subprocess.run(
        ["bash", str(original)], cwd=tmp_path, env={**env, "NUM_WORKERS": "0"},
        capture_output=True, text=True,
    )
    assert result.returncode == 2
