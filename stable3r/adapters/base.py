"""Common interface for externally installed reconstruction models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
import hashlib
import importlib
import subprocess
import sys
from typing import Any


@dataclass
class PredictionBatch:
    """Legacy point predictions, inference views, and explicit camera conventions.

    Point maps have shape [B, H, W, 3] in a shared world coordinate frame.
    ``camera_pose`` in the legacy dictionaries remains model-native; canonical
    cameras are separately exposed as [B, T, 4, 4] camera-to-world matrices.
    """

    preds: list[dict[str, Any]]
    views: list[dict[str, Any]]
    metadata: dict[str, Any]
    camera_poses_c2w: Any = None
    intrinsics: Any = None


class Adapter(ABC):
    @abstractmethod
    def predict(self, views: list[dict[str, Any]]) -> PredictionBatch:
        """Predict one scene; implementations must reset scene-specific state."""


def external_package_path(repo_root: str | Path, package: str) -> Path:
    """Locate a model package under its configured repository root."""
    root = Path(repo_root).expanduser().resolve()
    candidates = (root, root / "src")
    for candidate in candidates:
        if (candidate / package).is_dir():
            for name, loaded in list(sys.modules.items()):
                if name == package or name.startswith(package + "."):
                    loaded_file = getattr(loaded, "__file__", None)
                    if loaded_file and not Path(loaded_file).resolve().is_relative_to(candidate):
                        raise RuntimeError(
                            f"{package!r} is already imported from {loaded_file}; run each "
                            "external model in a separate process to avoid package collisions."
                        )
            # Keep this release package ahead of external similarly named modules.
            path = str(candidate)
            if path not in sys.path:
                sys.path.insert(1, path)
            return candidate
    raise FileNotFoundError(f"Cannot find {package}/ under {root} or {root}/src")


def import_factory(specification: str):
    module, separator, name = specification.partition(":")
    if not separator or not module or not name:
        raise ValueError("External adapter factory must use 'python.module:factory' syntax")
    factory = getattr(importlib.import_module(module), name)
    if not callable(factory):
        raise TypeError(f"{specification} is not callable")
    return factory


def source_revision(repo_root: str | Path) -> str | None:
    root = Path(repo_root).expanduser().resolve()
    try:
        result = subprocess.run(
            ["git", "-c", f"safe.directory={root}", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


_CHECKSUM_CACHE: dict[tuple[str, int, int], str] = {}


def checkpoint_sha256(weights: str | Path) -> str:
    path = Path(weights).expanduser().resolve()
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key not in _CHECKSUM_CACHE:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        _CHECKSUM_CACHE[key] = digest.hexdigest()
    return _CHECKSUM_CACHE[key]
