"""Reject accidentally selected foreign model packages before construction."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


_VENDOR_PACKAGES = ("pi3", "castle", "flash_attn.castle")
_RELEASE_ROOT = Path(__file__).resolve().parents[2]


def _check_paths(name: str, paths: list[str], expected: Path) -> None:
    if not paths or any(not Path(path).resolve().is_relative_to(expected) for path in paths):
        selected = ", ".join(paths) if paths else "an unknown origin"
        raise RuntimeError(
            f"Stable3R requires its bundled {name!r} code under {expected}, but "
            f"Python selected {selected}. Run Stable3R in a fresh process from a "
            "neutral working directory (or use the installed stable3r command), "
            "without foreign Pi3/CASTLE paths on PYTHONPATH. "
            "Run external baselines in separate processes; imported modules will "
            "not be replaced automatically."
        )


def ensure_release_vendor_packages() -> None:
    """Check selected top-level specs and all already imported vendor children.

    Validates bundled package origins before model construction.
    """
    for package in _VENDOR_PACKAGES:
        expected = (_RELEASE_ROOT / package.rsplit(".", 1)[-1]).resolve()
        for name, module in list(sys.modules.items()):
            if name != package and not name.startswith(package + "."):
                continue
            paths = []
            if module is not None:
                origin = getattr(module, "__file__", None)
                if origin:
                    paths.append(str(origin))
                paths.extend(str(path) for path in getattr(module, "__path__", ()))
            _check_paths(name, paths, expected)

        # Optional kernels register this alias lazily.
        if package == "flash_attn.castle":
            continue
        try:
            specification = importlib.util.find_spec(package)
        except (ImportError, ValueError) as exc:
            raise RuntimeError(
                f"Cannot resolve Stable3R's bundled {package!r}; use a fresh "
                "process from a neutral working directory and reinstall Stable3R "
                "if its bundled packages are missing."
            ) from exc
        if specification is None:
            raise RuntimeError(
                f"Stable3R's bundled {package!r} package is missing; reinstall "
                "Stable3R and run from a neutral working directory."
            )
        paths = []
        if specification.origin:
            paths.append(str(specification.origin))
        paths.extend(str(path) for path in specification.submodule_search_locations or ())
        _check_paths(package, paths, expected)
