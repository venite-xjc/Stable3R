"""Prepare point maps using the retained mv_recon numerical protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate

from .legacy.criterion import L21, Regr3D_t_ScaleShiftInv


def _first(value: Any) -> Any:
    return value[0] if isinstance(value, (list, tuple)) else value


def frame_manifest(views: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Record selected labels in inference order without machine-specific roots."""
    if not views:
        raise ValueError("cannot create a frame manifest for zero views")
    frame_ids = [str(_first(view["label"])) for view in views]
    dataset = str(_first(views[0].get("dataset", "unknown")))
    canonical = json.dumps(
        {"dataset": dataset, "frame_ids": frame_ids},
        sort_keys=True,
        separators=(",", ":"),
    )
    return {
        "dataset": dataset,
        "scene_id": frame_ids[-1].rsplit("/", 1)[0],
        "frame_ids": frame_ids,
        "frame_count": len(frame_ids),
        "frame_manifest_id": hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16],
    }


def points_to_predictions(points: torch.Tensor | np.ndarray) -> list[dict[str, torch.Tensor]]:
    """Convert common-coordinate [T,H,W,3] or [1,T,H,W,3] maps.

    Adapters transform local camera-coordinate maps into common space with
    their C2W poses before calling this function.
    """
    tensor = torch.as_tensor(points)
    if tensor.ndim == 4:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 5 or tensor.shape[0] != 1 or tensor.shape[-1] != 3:
        raise ValueError(f"expected [T,H,W,3] or [1,T,H,W,3], got {tuple(tensor.shape)}")
    return [{"pts3d_in_other_view": tensor[:, i]} for i in range(tensor.shape[1])]


@torch.no_grad()
def prepare_pointcloud_payload(
    views: Sequence[Mapping[str, Any]],
    preds: Sequence[Mapping[str, Any]],
    *,
    protocol: Mapping[str, Any] | None = None,
    rgb_range: str = "minus_one_to_one",
) -> dict[str, Any]:
    """Apply legacy GT first-camera, median shift/scale, then center 224 crop.

    ``views`` may be native dataset views or the batch-size-one collated list.
    Predictions follow the original dust3r dictionary contract. Common-space
    maps use ``pts3d_in_other_view`` with shape [1,H,W,3]; self-view maps use
    ``pts3d_in_self_view`` plus a [1,7] translation/quaternion camera encoding.
    The inference tensors are cloned because the original criterion mutates
    its prediction point maps while removing median Z and matching GT scale.
    """
    if not views or len(views) != len(preds):
        raise ValueError("views and predictions must have the same nonzero length")
    if rgb_range not in {"minus_one_to_one", "zero_to_one"}:
        raise ValueError("rgb_range must be minus_one_to_one or zero_to_one")
    batch = list(views)
    if batch[0]["img"].ndim == 3:
        batch = default_collate([batch])
    if batch[0]["img"].ndim != 4 or batch[0]["img"].shape[0] != 1:
        raise ValueError("reconstruction evaluation expects batch size one")

    copied_preds = []
    for pred in preds:
        copied = {}
        for key, value in pred.items():
            if isinstance(value, (torch.Tensor, np.ndarray)):
                value = torch.as_tensor(value).clone()
                if key in {"pts3d_in_other_view", "pts3d_in_self_view", "pts3d"} and value.ndim == 3:
                    value = value.unsqueeze(0)
            copied[key] = value
        copied_preds.append(copied)

    criterion = Regr3D_t_ScaleShiftInv(L21, norm_mode=False, gt_scale=True)
    gt_pts, pred_pts, _, _, masks, monitoring = criterion.get_all_pts3d_t(batch, copied_preds)
    images_all, pts_all, pts_gt_all, masks_all = [], [], [], []
    for j, view in enumerate(batch):
        image = view["img"].permute(0, 2, 3, 1).detach().cpu().numpy()[0]
        mask = view["valid_mask"].detach().cpu().numpy()[0]
        pts = pred_pts[j].detach().cpu().numpy()[0]
        pts_gt = gt_pts[j].detach().cpu().numpy()[0]
        h, w = image.shape[:2]
        if h < 224 or w < 224:
            raise ValueError(f"center 224 crop needs image at least 224x224, got {h}x{w}")
        if pts.shape != pts_gt.shape or pts.shape[:2] != (h, w):
            raise ValueError(f"prediction/GT/image shapes differ: {pts.shape}, {pts_gt.shape}, {(h, w)}")
        cx, cy = w // 2, h // 2
        l, t, r, b = cx - 112, cy - 112, cx + 112, cy + 112
        images_all.append(image[None, t:b, l:r])
        pts_all.append(pts[None, t:b, l:r])
        pts_gt_all.append(pts_gt[None, t:b, l:r])
        masks_all.append(mask[None, t:b, l:r])
    manifest = frame_manifest(batch)
    protocol_info = dict(protocol or {})
    steps = [
        "gt_world_to_first_camera",
        "independent_valid_median_z_shift_full_input",
        "pred_match_gt_median_centered_radius_full_input",
        "center_crop_224",
        "gt_valid_mask_and_joint_finite",
        "point_to_point_icp",
        "open3d_default_estimate_normals",
        "bidirectional_nearest_neighbor",
        "equal_weight_scene_mean",
    ]
    alignment = protocol_info.get("effective_settings", {}).get("alignment", "sim3_icp")
    if alignment == "sim3_icp":
        steps.insert(5, "correspondence_umeyama_with_scale")
    protocol_info["pointcloud_steps"] = steps
    return {
        "images_all": np.concatenate(images_all, axis=0),
        "pts_all": np.concatenate(pts_all, axis=0),
        "pts_gt_all": np.concatenate(pts_gt_all, axis=0),
        "masks_all": np.concatenate(masks_all, axis=0),
        "frame_manifest": manifest,
        "protocol": protocol_info,
        "rgb_range": rgb_range,
        "normalization": {
            key: float(value.detach().cpu()) for key, value in monitoring.items()
        },
    }


def save_pointcloud_payload(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Save the legacy .npy structure plus selected-frame and protocol metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(path), dict(payload))
    manifest_path = path.with_suffix(".manifest.json")
    manifest_path.write_text(
        json.dumps(
            {"frame_manifest": payload.get("frame_manifest", {}), "protocol": payload.get("protocol", {}),
             "rgb_range": payload.get("rgb_range", "minus_one_to_one")},
            indent=2,
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )
    return path


def summarize_scene_metrics(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Equal-weight scene mean, including per-scene medians (not pooled medians)."""
    if not results:
        raise ValueError("cannot summarize zero scenes")
    keys = ("acc", "comp", "nc", "acc_med", "comp_med", "nc_med")
    return {
        "scene_count": len(results),
        "metrics": {
            key: sum(float(result["metrics"][key]) for result in results) / len(results)
            for key in keys
        },
    }
