# Adapted from Pi3/StreamPi3 relative-pose evaluation utilities.
# Upstream notices are retained under evaluation/legacy; see legacy/PROVENANCE.md.

"""
Image batching for relpose_unified.

- **Pi3 family**: Pi3_eval-style ``load_images`` / ``load_and_resize14``: fixed width, height ∝ aspect,
  multiples of ``spatial_round`` (default 14), then bilinear snap to exact multiples of 14.
- **VGGT family**:
  - **mv_recon**: fixed resize ``(W, H)`` (default 518×392 like ``--size 518``).
  - **pose_eval_load_fn**: port of ``vggt.utils.load_fn.load_and_preprocess_images``.
"""

from __future__ import annotations

from typing import List, Set, Tuple

import torch
import torch.nn.functional as F
import torchvision.transforms as tvf
from PIL import Image


def _round_to_multiple(x: float, m: int) -> int:
    if m <= 0:
        return int(x)
    return max(m, int(round(x / m)) * m)


def _pil_resize_hw(
    paths: List[str],
    target_w: int,
    target_h: int,
) -> torch.Tensor:
    to_tensor = tvf.ToTensor()
    tensors = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        img = img.resize((target_w, target_h), Image.Resampling.LANCZOS)
        tensors.append(to_tensor(img))
    return torch.stack(tensors, dim=0)


def compute_hw_pi3_family(
    w0: int,
    h0: int,
    new_width: int,
    spatial_round: int = 14,
) -> Tuple[int, int]:
    target_w = new_width
    target_h = _round_to_multiple(h0 * (target_w / w0), spatial_round)
    return target_w, target_h


def load_stack_pi3_family(
    paths: List[str],
    new_width: int,
    device: torch.device,
    spatial_round: int = 14,
) -> torch.Tensor:
    """
    ``(1, N, 3, H, W)`` float **[0, 1]**; Pi3_eval-style then exact multiple of 14 (``interpolate``).
    """
    if not paths:
        raise ValueError("empty paths")
    w0, h0 = Image.open(paths[0]).convert("RGB").size
    tw, th = compute_hw_pi3_family(w0, h0, new_width, spatial_round=spatial_round)
    imgs = _pil_resize_hw(paths, tw, th).to(device)
    m = 14
    oh, ow = imgs.shape[-2], imgs.shape[-1]
    ph, pw = oh // m, ow // m
    imgs = F.interpolate(
        imgs, (ph * m, pw * m), mode="bilinear", align_corners=False, antialias=True
    )
    return imgs.unsqueeze(0)


def load_stack_vggt_mv_recon_resolution(
    paths: List[str],
    device: torch.device,
    width: int = 518,
    height: int = 392,
) -> torch.Tensor:
    """
    Match ``eval/mv_recon`` for ``--size 518``: ``resolution = (518, 392)`` as **(W, H)**.

    Returns ``(N, 3, H, W)`` in **[0, 1]** on ``device``.
    """
    if not paths:
        raise ValueError("empty paths")
    to_tensor = tvf.ToTensor()
    tensors: List[torch.Tensor] = []
    for p in paths:
        img = Image.open(p)
        if img.mode == "RGBA":
            background = Image.new("RGBA", img.size, (255, 255, 255, 255))
            img = Image.alpha_composite(background, img)
        img = img.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
        tensors.append(to_tensor(img))
    return torch.stack(tensors, dim=0).to(device)


def load_stack_vggt_like_pose_evaluation(
    paths: List[str],
    device: torch.device,
    mode: str = "crop",
    target_size: int = 224,
) -> torch.Tensor:
    """
    Port of ``vggt.utils.load_fn.load_and_preprocess_images``: ``(N, 3, H, W)`` in **[0, 1]**.
    """
    if not paths:
        raise ValueError("empty paths")
    if mode not in ("crop", "pad"):
        raise ValueError(f"mode must be crop or pad, got {mode!r}")

    to_tensor = tvf.ToTensor()
    images: List[torch.Tensor] = []
    shapes: Set[Tuple[int, int]] = set()

    for image_path in paths:
        img = Image.open(image_path)
        if img.mode == "RGBA":
            background = Image.new("RGBA", img.size, (255, 255, 255, 255))
            img = Image.alpha_composite(background, img)
        img = img.convert("RGB")
        width, height = img.size

        if mode == "pad":
            if width >= height:
                new_width = target_size
                new_height = round(height * (new_width / width) / 14) * 14
            else:
                new_height = target_size
                new_width = round(width * (new_height / height) / 14) * 14
        else:
            new_width = target_size
            new_height = target_size

        img = img.resize((new_width, new_height), Image.Resampling.BICUBIC)
        t = to_tensor(img)

        if mode == "crop" and new_height > target_size:
            start_y = (new_height - target_size) // 2
            t = t[:, start_y : start_y + target_size, :]

        if mode == "pad":
            h_padding = target_size - t.shape[1]
            w_padding = target_size - t.shape[2]
            if h_padding > 0 or w_padding > 0:
                pad_top = h_padding // 2
                pad_bottom = h_padding - pad_top
                pad_left = w_padding // 2
                pad_right = w_padding - pad_left
                t = F.pad(
                    t,
                    (pad_left, pad_right, pad_top, pad_bottom),
                    mode="constant",
                    value=1.0,
                )

        shapes.add((t.shape[1], t.shape[2]))
        images.append(t)

    if len(shapes) > 1:
        print(
            f"[relpose_unified][vggt preprocess] Warning: different shapes before pad {shapes}"
        )
        max_height = max(s[0] for s in shapes)
        max_width = max(s[1] for s in shapes)
        padded: List[torch.Tensor] = []
        for t in images:
            h_padding = max_height - t.shape[1]
            w_padding = max_width - t.shape[2]
            if h_padding > 0 or w_padding > 0:
                pad_top = h_padding // 2
                pad_bottom = h_padding - pad_top
                pad_left = w_padding // 2
                pad_right = w_padding - pad_left
                t = F.pad(
                    t,
                    (pad_left, pad_right, pad_top, pad_bottom),
                    mode="constant",
                    value=1.0,
                )
            padded.append(t)
        images = padded

    stacked = torch.stack(images, dim=0).to(device)
    if len(paths) == 1 and stacked.dim() == 3:
        stacked = stacked.unsqueeze(0)
    return stacked

