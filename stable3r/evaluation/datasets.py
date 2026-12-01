"""Portable dataset entry points with the legacy reconstruction preprocessing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .legacy.data import NRGBD, SevenScenes, TUMDynamics


def load_dataset(
    name: str,
    root: str | Path,
    resolution: int | tuple[int, int],
    kf_every: int,
    max_frames: int | None = None,
    **kwargs: Any,
):
    """Load one scene per item; ``resolution`` is (width, height).

    Frame selection is the original fixed-stride slice followed by a prefix
    cap. In NRGBD the original stride is min(kf_every, total_frames // 2).
    ``max_frames`` sets the frame cap. Dataset roots come from the configuration.
    """
    classes = {
        "7scenes": SevenScenes,
        "nrgbd": NRGBD,
        "neural_rgbd": NRGBD,
        "tum": TUMDynamics,
        "tum-dynamics": TUMDynamics,
        "tum_dynamics": TUMDynamics,
    }
    key = name.strip().lower()
    if key not in classes:
        raise ValueError(f"unknown dataset {name!r}; use 7scenes, nrgbd, or tum-dynamics")
    if kf_every < 1:
        raise ValueError("kf_every must be positive")
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"dataset root does not exist: {root}")
    options = dict(split="test", num_seq=1)
    options.update(kwargs)
    dataset = classes[key](
        ROOT=str(root),
        resolution=resolution,
        kf_every=int(kf_every),
        max_frames=max_frames if max_frames and max_frames > 0 else None,
        **options,
    )
    dataset.protocol = {
        "dataset": "nrgbd" if key == "neural_rgbd" else key,
        "selection": "legacy_fixed_stride_prefix",
        "kf_every": int(kf_every),
        "max_frames": max_frames if max_frames and max_frames > 0 else None,
        "resolution_wh": list(resolution) if isinstance(resolution, tuple) else [resolution, resolution],
        "steps": ["dataset_specific_order", "fixed_stride", "prefix_max_frames"],
        "nrgbd_stride_cap": key in {"nrgbd", "neural_rgbd"},
    }
    return dataset
