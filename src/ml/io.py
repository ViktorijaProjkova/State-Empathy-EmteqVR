"""Atomic training outputs, configuration fingerprints and software provenance."""

from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
from tempfile import NamedTemporaryFile

import pandas as pd

from .data import file_sha256


def read_json(path: Path) -> dict:
    """Read a local JSON object."""
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_write(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(value)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path: Path, value: dict) -> None:
    """Replace a JSON file only after its complete content has been written."""
    _atomic_write(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_csv(path: Path, table: pd.DataFrame) -> None:
    """Write a CSV file atomically without a synthetic row index."""
    _atomic_write(path, table.to_csv(index=False))


def fingerprint(payload: dict) -> str:
    """Hash a configuration and its input provenance deterministically."""
    content = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(content.encode()).hexdigest()


def software_versions() -> dict[str, str | None]:
    """Record exact training dependency versions, including absent optional libraries."""
    versions = {"python": platform.python_version()}
    for package in ("numpy", "pandas", "scipy", "scikit-learn", "joblib", "xgboost", "catboost", "PyYAML"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def artifact_paths(directory: Path, stem: str) -> dict[str, Path]:
    """Return the output locations for one experiment configuration."""
    return {
        "predictions": directory / "predictions" / f"{stem}.csv",
        "metrics": directory / "metrics" / f"{stem}.json",
        "configuration": directory / "configurations" / f"{stem}.json",
        "training_metadata": directory / "training_metadata" / f"{stem}.json",
        "checkpoint": directory / "training_metadata" / f"{stem}.partial.json",
    }


def completed_metrics(paths: dict[str, Path], expected_fingerprint: str) -> dict | None:
    """Reuse results only when the completion record and its three artifacts agree."""
    if not all(paths[name].is_file() for name in ("metrics", "predictions", "configuration", "training_metadata")):
        return None
    try:
        result = read_json(paths["metrics"])
        if result["configuration_fingerprint"] == expected_fingerprint and all(
            result["artifact_sha256"][name] == file_sha256(paths[name])
            for name in ("predictions", "configuration", "training_metadata")
        ):
            return result
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None
