"""C2W trajectories evaluated with the retained evo Sim3 ATE/RPE protocol."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from .pose_evo import eval_metrics, load_traj


def c2w_to_trajectory(poses: Any):
    if hasattr(poses, "detach"):
        poses = poses.detach().float().cpu().numpy()
    poses = np.asarray(poses)
    if poses.ndim == 4 and poses.shape[0] == 1:
        poses = poses[0]
    if poses.ndim != 3 or poses.shape[-2:] != (4, 4):
        raise ValueError(f"pose evaluator requires [T,4,4] or [1,T,4,4] C2W, got {poses.shape}")
    if not np.isfinite(poses).all():
        raise ValueError("predicted C2W contains non-finite values")
    trajectory = []
    for pose in poses:
        xyz = pose[:3, -1]
        qx, qy, qz, qw = Rotation.from_matrix(pose[:3, :3]).as_quat()
        trajectory.append(np.concatenate([xyz, [qw, qx, qy, qz]]))
    return [np.stack(trajectory), np.arange(len(trajectory)).astype(float)]


def save_c2w_trajectory(path: str | Path, poses: Any) -> None:
    from evo.core.trajectory import PoseTrajectory3D
    from evo.tools.file_interface import write_tum_trajectory_file

    positions, timestamps = c2w_to_trajectory(poses)
    trajectory = PoseTrajectory3D(
        positions_xyz=positions[:, :3], orientations_quat_wxyz=positions[:, 3:], timestamps=timestamps
    )
    write_tum_trajectory_file(str(path), trajectory)


def evaluate_camera_poses(
    poses_c2w: Any,
    *,
    gt_path: str | Path,
    gt_format: str,
    scene_id: str,
    metric_path: str | Path,
    frame_manifest: dict,
) -> dict:
    """Keep positional GT selection and original equal-length timestamp replacement.

    Sintel GT is centered over its full source sequence before frame selection,
    exactly as in the retained reader. TUM/ScanNet preprocessed 90-frame files
    are aligned positionally to their corresponding preprocessed RGB folders.
    """
    pred = c2w_to_trajectory(poses_c2w)
    if len(pred[0]) != frame_manifest["frame_count"]:
        raise ValueError("pose output count differs from the selected-frame manifest")
    gt_all = load_traj(str(gt_path), traj_format=gt_format)
    indices = frame_manifest["frame_indices"]
    if len(gt_all[0]) <= max(indices):
        raise ValueError(f"{scene_id}: GT has {len(gt_all[0])} rows but manifest requests row {max(indices)}")
    gt = (gt_all[0][indices], gt_all[1][indices])
    metric_path = Path(metric_path)
    metric_path.parent.mkdir(parents=True, exist_ok=True)
    ate, rpe_t, rpe_r = eval_metrics(pred, gt, seq=scene_id, filename=str(metric_path))
    return {
        "scene_id": scene_id,
        "metrics": {"ate": float(ate), "rpe_trans": float(rpe_t), "rpe_rot": float(rpe_r)},
        "frame_manifest": frame_manifest,
        "frame_count": len(pred[0]),
        "gt_pose_count": len(gt[0]),
        "evaluation": {
            "pose_convention": "C2W",
            "ate_alignment": "Sim3",
            "ate_relation": "translation_part",
            "ate_statistic": "rmse",
            "rpe_alignment": "Sim3",
            "rpe_delta": 1,
            "rpe_delta_unit": "frames",
            "rpe_all_pairs": True,
            "rpe_relative_delta_tolerance": 0.01,
            "rpe_translation_unit": "meters",
            "rpe_rotation_unit": "degrees",
            "timestamp_rule": "replace_prediction_timestamps_when_lengths_equal_then_evo_associate",
        },
    }
