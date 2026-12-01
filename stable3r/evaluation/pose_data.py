"""Explicit roots and frame manifests for the legacy Table 3 sequence layout."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path


SINTEL_SEQUENCES = (
    "alley_2", "ambush_4", "ambush_5", "ambush_6", "cave_2", "cave_4",
    "market_2", "market_5", "market_6", "shaman_3", "sleeping_1",
    "sleeping_2", "temple_2", "temple_3",
)


@dataclass(frozen=True)
class PoseDatasetSpec:
    name: str
    root: Path
    image_subdirectory: str
    image_glob: str
    gt_name: str
    gt_format: str

    def image_directory(self, scene_id: str) -> Path:
        if self.name == "sintel":
            return self.root / "final" / scene_id
        return self.root / scene_id / self.image_subdirectory

    def gt_path(self, scene_id: str) -> Path:
        if self.name == "sintel":
            return self.root / "camdata_left" / scene_id
        return self.root / scene_id / self.gt_name


def pose_dataset_spec(name: str, root: str | Path) -> PoseDatasetSpec:
    name = name.strip().lower()
    aliases = {"tum-dynamics": "tum", "tum_dynamics": "tum", "scannetv2": "scannet"}
    name = aliases.get(name, name)
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"pose dataset root does not exist: {root}")
    if name == "sintel":
        # Accept the public dataset root or its explicitly supplied training root.
        if (root / "training" / "final").is_dir():
            root = root / "training"
        return PoseDatasetSpec(name, root, "final", "*.png", "camdata_left", "sintel")
    if name == "tum":
        return PoseDatasetSpec(name, root, "rgb_90", "*.png", "groundtruth_90.txt", "tum")
    if name == "scannet":
        return PoseDatasetSpec(name, root, "color_90", "*.jpg", "pose_90.txt", "replica")
    raise ValueError(f"unknown pose dataset {name!r}; use sintel, tum, or scannet")


def list_pose_sequences(spec: PoseDatasetSpec) -> list[str]:
    if spec.name == "sintel":
        return sorted(SINTEL_SEQUENCES)
    return sorted(path.name for path in spec.root.iterdir() if path.is_dir())


def pose_scene_manifest(
    spec: PoseDatasetSpec,
    scene_id: str,
    *,
    stride: int = 1,
    max_frames: int | None = 250,
) -> dict:
    if stride < 1:
        raise ValueError("pose stride must be positive")
    directory = spec.image_directory(scene_id)
    if not directory.is_dir():
        raise FileNotFoundError(f"missing pose image directory: {directory}")
    paths = sorted(path for path in directory.glob(spec.image_glob) if path.is_file())
    indices = list(range(len(paths)))[::stride]
    if max_frames and max_frames > 0:
        indices = indices[:max_frames]
    if len(indices) < 3:
        raise ValueError(f"{spec.name}/{scene_id}: need at least 3 selected frames for Sim3/evo, found {len(indices)}")
    selected = [paths[index] for index in indices]
    gt = spec.gt_path(scene_id)
    if not gt.exists():
        raise FileNotFoundError(f"missing pose GT: {gt}")
    frame_ids = [str(path.relative_to(spec.root)) for path in selected]
    identity = {"dataset": spec.name, "scene_id": scene_id, "frame_ids": frame_ids, "frame_indices": indices}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]
    return {
        **identity,
        "frame_count": len(selected),
        "source_frame_count": len(paths),
        "frame_manifest_id": digest,
        "paths": [str(path) for path in selected],
        "gt_path": str(gt),
        "gt_format": spec.gt_format,
        "stride": stride,
        "max_frames": max_frames,
        "sampling_steps": ["sorted_glob", "fixed_stride", "prefix_max_frames"],
        "gt_selection": "legacy_positional_stride_and_prefix",
    }


def preflight_pose_dataset(spec: PoseDatasetSpec, stride=1, max_frames=250, max_scenes=0, scene_ids=None) -> list[dict]:
    scenes = list(scene_ids) if scene_ids is not None else list_pose_sequences(spec)
    if (any(not isinstance(scene, str) or scene in {"", ".", ".."} or Path(scene).name != scene for scene in scenes)
            or len(set(scenes)) != len(scenes)):
        raise ValueError("scene_ids must contain unique plain scene names")
    if max_scenes:
        scenes = scenes[:max_scenes]
    if not scenes:
        raise ValueError(f"no pose scenes under {spec.root}")
    manifests, failures = [], []
    for scene in scenes:
        try:
            manifests.append(pose_scene_manifest(spec, scene, stride=stride, max_frames=max_frames))
        except (OSError, ValueError) as exc:
            failures.append(f"{scene}: {exc}")
    if failures:
        raise RuntimeError(
            f"pose preflight failed for {len(failures)}/{len(scenes)} {spec.name} scenes; "
            "no scenes were silently excluded:\n" + "\n".join(failures)
        )
    return manifests
