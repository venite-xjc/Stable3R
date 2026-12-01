"""Portable wrappers for explicitly configured external baseline repositories.

These adapters use upstream inference with shared reconstruction and pose
evaluation data.
"""

from __future__ import annotations

from copy import deepcopy
from contextlib import contextmanager
from pathlib import Path
import importlib
import os
import pickle
import time

import torch

from .base import Adapter, PredictionBatch, checkpoint_sha256, external_package_path, source_revision


class _CheckpointTorchProxy:
    """Module-local torch facade; only the exact selected file has a policy."""

    def __init__(self, original, weights, trusted):
        self._original = original
        self._weights = Path(weights).expanduser().resolve()
        self._trusted = trusted

    def __getattr__(self, name):
        return getattr(self._original, name)

    def load(self, file, *args, **kwargs):
        selected = isinstance(file, (str, os.PathLike)) and Path(file).expanduser().resolve() == self._weights
        if selected:
            if self._trusted:
                # An upstream explicitly safe load remains safe.
                kwargs.setdefault("weights_only", False)
            else:
                # Use weights-only deserialization across PyTorch versions.
                kwargs["weights_only"] = True
        checkpoint = self._original.load(file, *args, **kwargs)
        if selected and not self._trusted and isinstance(checkpoint, dict) and "args" in checkpoint:
            # Saved architecture expressions use the legacy-checkpoint trust policy.
            raise RuntimeError(
                "CUT3R/TTT3R upstream evaluates a saved architecture expression. "
                "Only for a verified, trusted author checkpoint, explicitly set "
                "trusted_legacy_checkpoint: true; untrusted checkpoint args are not passed to upstream."
            )
        return checkpoint


@contextmanager
def _checkpoint_torch_scope(module, weights, *, trusted):
    """Restore the upstream module's exact torch handle, including on error."""
    present = hasattr(module, "torch")
    original = getattr(module, "torch", torch)
    module.torch = _CheckpointTorchProxy(original, weights, trusted)
    try:
        yield
    finally:
        if present:
            module.torch = original
        else:
            del module.torch


class _ExternalAdapter(Adapter):
    def __init__(self, *, repo_root, weights, device="cuda", precision="bf16", input_range="minus_one_to_one"):
        self.repo_root = Path(repo_root).expanduser().resolve()
        self.weights = Path(weights).expanduser().resolve()
        if not self.repo_root.is_dir():
            raise FileNotFoundError(self.repo_root)
        if not self.weights.is_file():
            raise FileNotFoundError(self.weights)
        self.device = torch.device(device)
        self.precision = precision
        self.input_range = input_range
        if input_range not in {"minus_one_to_one", "zero_to_one"}:
            raise ValueError("input_range must be minus_one_to_one or zero_to_one")
        if precision not in {"bf16", "fp16", "fp32", "auto"}:
            raise ValueError("precision must be bf16, fp16, fp32 or auto")

    def _frames(self, views, *, target_range="zero_to_one"):
        if not views:
            raise ValueError("A scene must contain at least one frame")
        frames = []
        for view in views:
            frame = {
                key: value.to(self.device) if torch.is_tensor(value) and key != "true_shape" else value
                for key, value in view.items()
            }
            image = frame["img"].to(self.device, dtype=torch.float32)
            if image.ndim == 3:
                image = image.unsqueeze(0)
            if image.ndim != 4 or image.shape[:2] != (1, 3):
                raise ValueError("Expected one scene, with RGB images shaped [1, 3, H, W]")
            if target_range != self.input_range:
                image = (image + 1) / 2 if target_range == "zero_to_one" else image * 2 - 1
            frame["img"] = image
            frames.append(frame)
        return frames

    def _autocast(self):
        if self.device.type != "cuda" or self.precision == "fp32":
            return torch.autocast(self.device.type, enabled=False)
        precision = self.precision
        if precision == "auto":
            precision = "bf16" if torch.cuda.get_device_capability(self.device)[0] >= 8 else "fp16"
        return torch.autocast("cuda", dtype=torch.bfloat16 if precision == "bf16" else torch.float16)

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _metadata(self, name, frames, elapsed, **details):
        return {
            "model": name,
            "external_repo": str(self.repo_root),
            "external_revision": source_revision(self.repo_root),
            "weights": str(self.weights),
            "weights_size_bytes": self.weights.stat().st_size,
            "input_range": self.input_range,
            "precision": self.precision,
            "frames": len(frames),
            "resolution_hw": list(frames[0]["img"].shape[-2:]),
            "elapsed_seconds": elapsed,
            "fps": len(frames) / max(elapsed, 1e-12),
            "point_coordinate_frame": "shared_world",
            "canonical_pose_convention": "OpenCV camera_to_world",
            "scene_cache_reset": True,
            **details,
        }


class RecurrentCrocoAdapter(_ExternalAdapter):
    """CUT3R / TTT3R forward, keeping their recurrent state update rules."""

    resolution = (512, 384)

    def __init__(self, *, variant="cut3r", reset_interval=0, model_update_type=None,
                 trusted_legacy_checkpoint=False, **options):
        options.setdefault("precision", "fp32")
        super().__init__(**options)
        if self.precision != "fp32":
            raise ValueError("CUT3R/TTT3R evaluation requires precision='fp32'; AMP is disabled by the upstream protocol")
        if variant not in {"cut3r", "ttt3r"}:
            raise ValueError("variant must be cut3r or ttt3r")
        self.variant = variant
        self.reset_interval = int(reset_interval)
        if not isinstance(trusted_legacy_checkpoint, bool):
            raise ValueError("trusted_legacy_checkpoint must be an explicit YAML/Python boolean")
        self.trusted_legacy_checkpoint = trusted_legacy_checkpoint
        self.legacy_checkpoint_sha256 = checkpoint_sha256(self.weights) if trusted_legacy_checkpoint else None
        external_package_path(self.repo_root, "dust3r")
        model_module = importlib.import_module("dust3r.model")
        model_class = model_module.ARCroco3DStereo
        self.decode_camera = importlib.import_module("dust3r.utils.camera").pose_encoding_to_camera
        try:
            with _checkpoint_torch_scope(model_module, self.weights, trusted=trusted_legacy_checkpoint):
                self.model = model_class.from_pretrained(str(self.weights)).to(self.device).eval()
        except pickle.UnpicklingError as exc:
            if not trusted_legacy_checkpoint:
                raise RuntimeError(
                    "CUT3R/TTT3R author legacy checkpoints contain Python configuration objects; "
                    "PyTorch 2.6 weights-only loading refuses them. Only after verifying the "
                    "author source/file and trusting the checkpoint, explicitly set "
                    "trusted_legacy_checkpoint: true. The upstream loader also evaluates its "
                    "architecture expression; never enable this for untrusted weights."
                ) from exc
            raise
        self.update_type = model_update_type or variant
        if getattr(self.model, "config", None) is not None:
            self.model.config.model_update_type = self.update_type
        if hasattr(self.model, "model_update_type"):
            self.model.model_update_type = self.update_type

    def predict(self, views):
        frames = self._frames(views, target_range="minus_one_to_one")
        for index, frame in enumerate(frames):
            _, _, height, width = frame["img"].shape
            if height % 16 or width % 16:
                raise ValueError("CUT3R/TTT3R need patch-aligned H,W divisible by 16; use resolution (512,384)")
            frame.setdefault("true_shape", torch.tensor([[height, width]], dtype=torch.int32))
            frame.setdefault("ray_map", torch.full((1, height, width, 6), float("nan"), device=self.device))
            frame.setdefault("img_mask", torch.tensor([True], device=self.device))
            frame.setdefault("ray_mask", torch.tensor([False], device=self.device))
            frame.setdefault("update", torch.tensor([True], device=self.device))
            frame.setdefault("reset", torch.tensor([False], device=self.device))
            frame.setdefault("idx", [index])
            frame.setdefault("instance", [str(index)])
            if self.reset_interval > 0:
                frame["reset"] = torch.tensor([(index + 1) % self.reset_interval == 0], device=self.device)
        self._sync()
        start = time.perf_counter()
        # Match the upstream point-cloud evaluation, which disables AMP here.
        with torch.no_grad(), torch.autocast(self.device.type, enabled=False):
            results = self.model(frames)
        self._sync()
        elapsed = time.perf_counter() - start
        preds = [dict(pred) for pred in results.ress]
        cameras = []
        for pred in preds:
            pose = pred.get("camera_pose")
            camera = self.decode_camera(pose.float()) if pose is not None else None
            if camera is not None:
                cameras.append(camera)
                pred["camera_pose_c2w"] = camera
            if "pts3d_in_other_view" not in pred:
                points = pred.get("pts3d_in_self_view", pred.get("pts3d"))
                if points is None:
                    raise KeyError("The upstream recurrent model did not return a point map")
                if camera is not None:
                    points = torch.einsum("bij,bhwj->bhwi", camera[:, :3, :3], points) + camera[:, None, None, :3, 3]
                pred["pts3d_in_other_view"] = points
            pred.setdefault("conf", torch.ones_like(pred["pts3d_in_other_view"][..., 0]))
        cameras_c2w = torch.stack(cameras, dim=1) if len(cameras) == len(preds) else None
        metadata = self._metadata(
            self.variant.upper(), frames, elapsed,
            native_pose_convention="OpenCV camera_to_world encoded as absT_quaR",
            model_update_type=self.update_type,
            reset_interval=self.reset_interval,
            trusted_legacy_checkpoint=getattr(self, "trusted_legacy_checkpoint", False),
            checkpoint_trust_policy="explicit_trust_exact_file_legacy_pickle" if getattr(self, "trusted_legacy_checkpoint", False) else "weights_only_exact_file",
            weights_sha256=getattr(self, "legacy_checkpoint_sha256", None),
            precision="fp32",
            returned_rgb_range="minus_one_to_one",
        )
        return PredictionBatch(preds, list(results.views), metadata, cameras_c2w)


class LingBotMapAdapter(_ExternalAdapter):
    resolution = (518, 392)

    def __init__(self, *, use_sdpa=False, num_scale_frames=8, camera_num_iterations=4,
                 keyframe_interval=1, checkpoint_variant="main", **options):
        super().__init__(**options)
        if checkpoint_variant != "main":
            raise ValueError("LingBot-Map evaluation supports the main checkpoint, not stage1 or long variants")
        if "stage1" in self.weights.name.lower() or "lingbot-map-long" in self.weights.name.lower():
            raise ValueError("Use the main lingbot-map.pt checkpoint; stage1 and long checkpoints are different experiments")
        self.checkpoint_variant = checkpoint_variant
        external_package_path(self.repo_root, "lingbot_map")
        self.num_scale_frames = int(num_scale_frames)
        self.keyframe_interval = int(keyframe_interval)
        model_class = importlib.import_module("lingbot_map.models.gct_stream").GCTStream
        self.decode_camera = importlib.import_module("lingbot_map.utils.pose_enc").pose_encoding_to_extri_intri
        self.model_options = {
            "img_size": 518, "patch_size": 14, "enable_3d_rope": True, "max_frame_num": 1024,
            "kv_cache_sliding_window": 64, "kv_cache_scale_frames": self.num_scale_frames,
            "kv_cache_cross_frame_special": True, "kv_cache_include_scale_frames": True,
            "use_sdpa": bool(use_sdpa), "camera_num_iterations": int(camera_num_iterations),
        }
        self.model = model_class(**self.model_options)
        try:
            checkpoint = torch.load(self.weights, map_location="cpu", weights_only=True)
        except TypeError:
            checkpoint = torch.load(self.weights, map_location="cpu")
        state = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        self.model.load_state_dict(state, strict=True)
        del checkpoint, state
        self.model.to(self.device).eval()

    def predict(self, views):
        frames = self._frames(views)
        images = torch.stack([frame["img"] for frame in frames], dim=1)
        self._sync()
        start = time.perf_counter()
        with torch.no_grad(), self._autocast():
            outputs = self.model.inference_streaming(
                images, num_scale_frames=self.num_scale_frames,
                keyframe_interval=self.keyframe_interval, output_device=None,
            )
        self._sync()
        elapsed = time.perf_counter() - start
        # Match the original public-benchmark bridge even when the API caller
        # has an enclosing autocast context: geometric unprojection is FP32.
        with torch.no_grad(), torch.autocast(self.device.type, enabled=False):
            depth, pose = outputs["depth"].float(), outputs["pose_enc"].float()
            if depth.ndim != 5 or depth.shape[-1] != 1:
                raise ValueError("LingBot-Map depth must have shape [B,T,H,W,1]")
            if pose.ndim != 3 or pose.shape[:2] != depth.shape[:2]:
                raise ValueError("LingBot-Map pose_enc must match depth batch/frame dimensions")
            batch, count, height, width, _ = depth.shape
            if batch != 1 or count != len(frames):
                raise ValueError("LingBot-Map returned a different scene/frame count from its input")
            # Public benchmark decodes the released main checkpoint as C2W.
            c2w_3x4, intrinsics = self.decode_camera(pose, (height, width), build_intrinsics=True)
            cameras = torch.eye(4, device=depth.device, dtype=depth.dtype).expand(batch, count, 4, 4).clone()
            cameras[..., :3, :] = c2w_3x4
            yy, xx = torch.meshgrid(
                torch.arange(height, device=depth.device, dtype=depth.dtype),
                torch.arange(width, device=depth.device, dtype=depth.dtype), indexing="ij",
            )
            pixels = torch.stack((xx, yy, torch.ones_like(xx)), dim=-1)
            rays = torch.einsum("bsij,hwj->bshwi", torch.inverse(intrinsics), pixels)
            local_points = rays * depth
            local_homogeneous = torch.cat((local_points, torch.ones_like(local_points[..., :1])), dim=-1)
            world = torch.einsum("bsij,bshwj->bshwi", cameras, local_homogeneous)[..., :3]
        confidence = outputs.get("depth_conf")
        preds = [
            {"pts3d_in_other_view": world[:, index],
             "conf": confidence[:, index].float() if confidence is not None else torch.ones_like(world[:, index, ..., 0]),
             "camera_pose": pose[:, index], "camera_pose_c2w": cameras[:, index]}
            for index in range(count)
        ]
        metadata = self._metadata(
            "LingBot-Map", frames, elapsed,
            native_pose_convention="Public LingBot-Map benchmark: decoded OpenCV camera_to_world",
            point_source="depth", num_scale_frames=self.num_scale_frames,
            keyframe_interval=self.keyframe_interval,
            checkpoint_variant=getattr(self, "checkpoint_variant", "main"),
            model_options=dict(getattr(self, "model_options", {})),
            returned_rgb_range="zero_to_one",
        )
        return PredictionBatch(preds, frames, metadata, cameras, intrinsics)


class LongStreamAdapter(_ExternalAdapter):
    resolution = (518, 392)

    def __init__(self, *, config=None, config_overrides=None, **options):
        super().__init__(**options)
        external_package_path(self.repo_root, "longstream")
        import yaml

        config_path = Path(config).expanduser().resolve() if config else self.repo_root / "configs" / "longstream_infer.yaml"
        with config_path.open("r", encoding="utf-8") as stream:
            self.config = yaml.safe_load(stream)
        self.config = deepcopy(self.config)
        for section, overrides in dict(config_overrides or {}).items():
            self.config.setdefault(section, {}).update(overrides)
        self.config.setdefault("model", {})["checkpoint"] = str(self.weights)
        model_class = importlib.import_module("longstream.core.model").LongStreamModel
        self.model = model_class(self.config["model"]).to(self.device).eval()
        self.config_path = config_path

    def predict(self, views):
        frames = self._frames(views)
        images = torch.stack([frame["img"] for frame in frames], dim=1)
        infer = self.config.get("inference", {})
        stride = int(infer.get("keyframe_stride", 8))
        selector_class = importlib.import_module("longstream.streaming.keyframe_selector").KeyframeSelector
        selector = selector_class(min_interval=stride, max_interval=stride, force_first=True, mode=infer.get("keyframe_mode", "fixed"))
        is_keyframe, keyframe_indices = selector.select_keyframes(images.shape[1], images.shape[0], images.device)
        refresh_module = importlib.import_module("longstream.streaming.refresh")
        mode = infer.get("mode", "streaming_refresh")
        streaming_mode = infer.get("streaming_mode", "causal")
        refresh = int(infer.get("refresh", 4))
        rel_pose_options = infer.get("rel_pose_head_cfg", {"num_iterations": 4})
        self._sync()
        start = time.perf_counter()
        with torch.no_grad(), self._autocast():
            if mode == "batch_refresh":
                outputs = refresh_module.run_batch_refresh(self.model, images, is_keyframe, keyframe_indices, streaming_mode, stride, refresh, rel_pose_options)
            elif mode in {"streaming", "streaming_refresh"}:
                outputs = refresh_module.run_streaming_refresh(self.model, images, is_keyframe, keyframe_indices, streaming_mode, int(infer.get("window_size", 5)), refresh, rel_pose_options)
            else:
                raise ValueError(f"Unsupported upstream LongStream inference mode {mode!r}")
        self._sync()
        elapsed = time.perf_counter() - start
        points = outputs["world_points"].to(self.device, dtype=torch.float32)
        confidence = outputs.get("world_points_conf")
        preds = [
            {"pts3d_in_other_view": points[:, index],
             "conf": confidence[:, index].to(self.device, dtype=torch.float32).squeeze(-1) if confidence is not None and confidence.ndim == 5 else (confidence[:, index].to(self.device, dtype=torch.float32) if confidence is not None else torch.ones_like(points[:, index, ..., 0]))}
            for index in range(points.shape[1])
        ]
        camera_module = importlib.import_module("longstream.utils.vendor.models.components.utils.pose_enc")
        if "rel_pose_enc" in outputs:
            compose = importlib.import_module("longstream.utils.camera").compose_abs_from_rel
            encodings = compose(outputs["rel_pose_enc"][0], keyframe_indices[0])[None]
        elif "pose_enc" in outputs:
            encodings = outputs["pose_enc"]
        else:
            encodings = None
        cameras = intrinsics = None
        if encodings is not None:
            extrinsics, intrinsics = camera_module.pose_encoding_to_extri_intri(encodings.float(), images.shape[-2:])
            homogeneous = torch.eye(4, device=extrinsics.device, dtype=extrinsics.dtype).expand(*extrinsics.shape[:2], 4, 4).clone()
            homogeneous[..., :3, :] = extrinsics
            cameras = torch.linalg.inv(homogeneous)
            for index, pred in enumerate(preds):
                pred["camera_pose_c2w"] = cameras[:, index]
        metadata = self._metadata(
            "LongStream", frames, elapsed, config=str(self.config_path),
            inference_config=infer, native_pose_convention="OpenCV world_to_camera, absolute composition of relative encodings",
            returned_rgb_range="zero_to_one",
        )
        return PredictionBatch(preds, frames, metadata, cameras, intrinsics)
