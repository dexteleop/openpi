"""Persist EE representation and normalization identity alongside trained weights."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import pathlib
from typing import Any

import numpy as np
from openpi_client.ee_schema import validate_model_fields


def validate_stats(stats: Mapping[str, Any] | None, *, quantiles: bool, state_dim: int = 18) -> None:
    for key, width in (("state", state_dim), ("actions", 20)):
        if not stats or key not in stats:
            raise ValueError(f"Missing EE statistics for {key}")
        stat = stats[key]
        fields = ["mean", "std"]
        if quantiles or stat.q01 is not None or stat.q99 is not None:
            fields += ["q01", "q99"]
        for field in fields:
            value = getattr(stat, field)
            if np.shape(value) != (width,) or not np.isfinite(value).all():
                raise ValueError(f"Expected {width} finite EE statistics for {key}.{field}")
        if np.any(stat.std < 0) or ("q01" in fields and np.any(stat.q01 > stat.q99)):
            raise ValueError(f"Invalid EE standard deviation or quantile order for {key}")


def _stats_digest(stats: Mapping[str, Any], *, quantiles: bool) -> str:
    digest = hashlib.sha256()
    validate_stats(stats, quantiles=quantiles)
    for key in ("actions", "state"):
        for field in ("mean", "std", "q01", "q99"):
            value = getattr(stats[key], field)
            digest.update(field.encode())
            if value is not None:
                digest.update(np.asarray(value, dtype="<f8").tobytes())
    return digest.hexdigest()


def manifest(contract: Mapping[str, Any], stats: Mapping[str, Any]) -> dict[str, Any]:
    validate_model_fields(contract)
    return {**contract, "stats_sha256": _stats_digest(stats, quantiles=contract["quantile_norm"])}


def write_manifest(
    directory: pathlib.Path | str,
    contract: Mapping[str, Any],
    stats: Mapping[str, Any],
    asset_id: str,
    backend: str,
) -> None:
    path = pathlib.Path(directory) / "ee_schema.json"
    saved = {**manifest(contract, stats), "asset_id": asset_id, "training_backend": backend}
    path.write_text(json.dumps(saved, indent=2, sort_keys=True))


def read_manifest(directory: pathlib.Path | str, contract: Mapping[str, Any] | None = None) -> dict[str, Any]:
    path = pathlib.Path(directory) / "ee_schema.json"
    if not path.is_file():
        raise ValueError(
            f"Missing EE checkpoint schema {path}. Verify the original training layout, tokenizer "
            "and statistics before migrating legacy weights."
        )
    saved = json.loads(path.read_text())
    validate_model_fields(saved)
    asset_id = pathlib.PurePath(saved.get("asset_id", ""))
    if not asset_id.parts or asset_id.is_absolute() or ".." in asset_id.parts:
        raise ValueError(f"Invalid asset_id in {path}")
    if saved.get("training_backend") not in ("jax", "pytorch"):
        raise ValueError(f"Missing training_backend in {path}")
    for key, expected in (contract or {}).items():
        if saved.get(key) != expected or type(saved.get(key)) is not type(expected):
            raise ValueError(f"EE checkpoint mismatch for {key}: saved {saved.get(key)!r}, expected {expected!r}")
    return saved


def verify_manifest(
    directory: pathlib.Path | str, contract: Mapping[str, Any], stats: Mapping[str, Any]
) -> dict[str, Any]:
    saved = read_manifest(directory, contract)
    verify_stats(saved, stats)
    return saved


def verify_stats(saved: Mapping[str, Any], stats: Mapping[str, Any]) -> None:
    if saved.get("stats_sha256") != _stats_digest(stats, quantiles=saved["quantile_norm"]):
        raise ValueError("EE checkpoint mismatch for stats_sha256")
