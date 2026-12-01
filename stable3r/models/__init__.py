"""Public model loading interface.

``load_stable3r`` provides a PyTorch reference backend and optimized Triton
full-cache inference. ``MemoryConfig`` controls frame-level memory retention.
"""

from .loader import load_stable3r
from .inference import MemoryConfig, cache_stats, infer

__all__ = ["Stable3R", "load_stable3r", "infer", "MemoryConfig", "cache_stats"]


def __getattr__(name):
    if name == "Stable3R":
        from ._vendor_guard import ensure_release_vendor_packages

        ensure_release_vendor_packages()
        from .stable3r import Stable3R

        return Stable3R
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
