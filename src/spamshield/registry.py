"""Versioned model artefacts: models/<version>/{model.joblib, metadata.json} + registry.json."""

from __future__ import annotations

import json
import re
from pathlib import Path

import joblib

from spamshield import config
from spamshield.data import sha256_file


class ArtefactError(RuntimeError):
    """Raised when a model artefact is missing or fails its integrity check."""


def _registry_path(models_dir: Path) -> Path:
    return Path(models_dir) / "registry.json"


def read_registry(models_dir: Path | None = None) -> dict:
    path = _registry_path(models_dir or config.models_dir())
    if not path.exists():
        return {"latest": None, "versions": []}
    return json.loads(path.read_text())


def next_version(models_dir: Path) -> str:
    nums = [int(m.group(1)) for v in read_registry(models_dir)["versions"] if (m := re.fullmatch(r"v(\d+)", v))]
    return f"v{max(nums, default=0) + 1}"


def save_artefact(model, metadata: dict, models_dir: Path, version: str) -> Path:
    out = Path(models_dir) / version
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "model.joblib", compress=3)
    metadata = {**metadata, "version": version, "model_sha256": sha256_file(out / "model.joblib")}
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2))
    registry = read_registry(models_dir)
    if version not in registry["versions"]:
        registry["versions"].append(version)
    registry["latest"] = version
    _registry_path(models_dir).write_text(json.dumps(registry, indent=2))
    return out


def load_artefact(models_dir: Path | None = None, version: str | None = None):
    """Load (model, metadata); verifies the SHA-256 of the model file. Never trains."""
    import os

    models_dir = Path(models_dir or config.models_dir())
    version = version or os.environ.get("SPAMSHIELD_MODEL_VERSION") or read_registry(models_dir)["latest"]
    if not version:
        raise ArtefactError(f"No model artefact found in {models_dir}. Run `python -m spamshield.train` first.")
    folder = models_dir / version
    if not (folder / "model.joblib").exists() or not (folder / "metadata.json").exists():
        raise ArtefactError(f"Artefact {version} is incomplete in {folder}.")
    metadata = json.loads((folder / "metadata.json").read_text())
    if sha256_file(folder / "model.joblib") != metadata.get("model_sha256"):
        raise ArtefactError(f"Integrity check failed for {version}: model file was modified.")
    return joblib.load(folder / "model.joblib"), metadata
