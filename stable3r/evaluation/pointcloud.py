# Adapted from Pi3 / StreamVGGT reconstruction evaluation utilities.
# See PROVENANCE.md and the retained upstream licenses.

from __future__ import annotations

import os.path as osp
import time
from typing import Any

import numpy as np
import open3d as o3d

from .legacy.utils import accuracy, completion


def pointcloud_colors(images, rgb_range):
    """Convert RGB explicitly; model-returned views can have different ranges."""
    if rgb_range == "minus_one_to_one":
        images = images * 0.5 + 0.5
    elif rgb_range != "zero_to_one":
        raise ValueError(f"unsupported RGB range {rgb_range!r}")
    return np.clip(images, 0, 1)


def _umeyama_alignment(
    src: np.ndarray,
    dst: np.ndarray,
    *,
    with_scale: bool = True,
) -> tuple[float, np.ndarray, np.ndarray]:
    if src.shape != dst.shape:
        raise ValueError(
            f"source/target point shapes differ: {src.shape} vs {dst.shape}"
        )
    if src.ndim != 2 or src.shape[1] != 3 or src.shape[0] == 0:
        raise ValueError(f"expected non-empty [N,3] points, got {src.shape}")

    n, dim = src.shape
    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst
    sigma = dst_c.T @ src_c / n
    u, singular_values, vt = np.linalg.svd(sigma)
    reflection = np.eye(dim)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        reflection[-1, -1] = -1
    rotation = u @ reflection @ vt
    if with_scale:
        var_src = (src_c**2).sum() / n
        scale = (
            singular_values * reflection.diagonal()
        ).sum() / var_src
    else:
        scale = 1.0
    translation = mu_dst - scale * rotation @ mu_src
    return float(scale), rotation, translation


def evaluate_saved_pointcloud(
    *,
    npy_path: str,
    save_path: str,
    scene_id: str,
    threshold: float = 0.1,
    write_aligned: bool = False,
    kdtree_workers: int = -1,
    alignment: str = "sim3_icp",
) -> dict[str, Any]:
    """Evaluate one saved reconstruction in a CPU worker process."""
    started = time.perf_counter()
    payload = np.load(npy_path, allow_pickle=True).item()
    images_all = payload["images_all"]
    pts_all = payload["pts_all"]
    pts_gt_all = payload["pts_gt_all"]
    masks_all = payload["masks_all"]

    valid = masks_all > 0
    pts_masked = pts_all[valid]
    pts_gt_masked = pts_gt_all[valid]
    images_masked = images_all[valid]
    finite = np.isfinite(pts_masked).all(axis=-1) & np.isfinite(
        pts_gt_masked
    ).all(axis=-1)
    pts_masked = pts_masked[finite].reshape(-1, 3)
    pts_gt_masked = pts_gt_masked[finite].reshape(-1, 3)
    images_masked = images_masked[finite].reshape(-1, 3)
    if pts_masked.shape[0] == 0:
        raise ValueError(f"{scene_id}: no finite valid points")

    if alignment == "sim3_icp":
        scale, rotation, translation = _umeyama_alignment(
            pts_masked, pts_gt_masked, with_scale=True)
        pts_masked = (scale * (rotation @ pts_masked.T)).T + translation
    elif alignment != "icp_only":
        raise ValueError(f"unsupported alignment {alignment!r}")
    colors = pointcloud_colors(images_masked, payload.get("rgb_range", "minus_one_to_one"))

    pointcloud = o3d.geometry.PointCloud()
    pointcloud.points = o3d.utility.Vector3dVector(pts_masked)
    pointcloud.colors = o3d.utility.Vector3dVector(colors)

    pointcloud_gt = o3d.geometry.PointCloud()
    pointcloud_gt.points = o3d.utility.Vector3dVector(pts_gt_masked)
    pointcloud_gt.colors = o3d.utility.Vector3dVector(colors)

    scene_file = scene_id.replace("/", "_")
    o3d.io.write_point_cloud(
        osp.join(save_path, f"{scene_file}-mask.ply"),
        pointcloud,
    )
    o3d.io.write_point_cloud(
        osp.join(save_path, f"{scene_file}-gt.ply"),
        pointcloud_gt,
    )

    registration = o3d.pipelines.registration.registration_icp(
        pointcloud,
        pointcloud_gt,
        threshold,
        np.eye(4),
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
    )
    pointcloud = pointcloud.transform(registration.transformation)
    if write_aligned:
        o3d.io.write_point_cloud(
            osp.join(save_path, f"{scene_file}-mask_align.ply"),
            pointcloud,
        )

    pointcloud.estimate_normals()
    pointcloud_gt.estimate_normals()
    gt_normals = np.asarray(pointcloud_gt.normals)
    pred_normals = np.asarray(pointcloud.normals)

    acc, acc_med, nc1, nc1_med = accuracy(
        pointcloud_gt.points,
        pointcloud.points,
        gt_normals,
        pred_normals,
        workers=kdtree_workers,
    )
    comp, comp_med, nc2, nc2_med = completion(
        pointcloud_gt.points,
        pointcloud.points,
        gt_normals,
        pred_normals,
        workers=kdtree_workers,
    )
    line = (
        f"Idx: {scene_id}, Acc: {acc}, Comp: {comp}, "
        f"NC1: {nc1}, NC2: {nc2} - "
        f"Acc_med: {acc_med}, Compc_med: {comp_med}, "
        f"NC1c_med: {nc1_med}, NC2c_med: {nc2_med}"
    )
    metrics = {
        "acc": float(acc),
        "comp": float(comp),
        "nc": float((nc1 + nc2) / 2),
        "acc_med": float(acc_med),
        "comp_med": float(comp_med),
        "nc_med": float((nc1_med + nc2_med) / 2),
        "nc1": float(nc1),
        "nc2": float(nc2),
        "nc1_med": float(nc1_med),
        "nc2_med": float(nc2_med),
    }
    return {
        "metrics": metrics,
        "scene_id": scene_id,
        "frame_manifest": payload.get("frame_manifest", []),
        "protocol": {
            **payload.get("protocol", {}),
            "icp_threshold": float(threshold),
            "alignment": alignment,
            "icp_estimation": "point_to_point",
            "normal_estimation": "open3d_default",
            "kdtree_workers": int(kdtree_workers),
        },
        "frame_count": int(pts_all.shape[0]),
        "line": line,
        "elapsed_s": time.perf_counter() - started,
        "num_points": int(pts_masked.shape[0]),
    }
