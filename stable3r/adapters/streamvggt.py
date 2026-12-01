"""Adapters calling an explicitly installed official StreamVGGT or VGGT model."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import importlib
import inspect
import time

import torch

from .base import Adapter, PredictionBatch, checkpoint_sha256, external_package_path, source_revision
from .frame_memory import FrameMemoryBridge


def _resolve_upstream_options(call, requested, optional_defaults=None, *, label):
    """Match configured options and defaults to the upstream API signature.
    """
    requested = dict(requested or {})
    optional_defaults = dict(optional_defaults or {})
    try:
        signature = inspect.signature(call)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"Cannot inspect {label}; use a documented upstream revision") from exc
    accepts_kwargs = any(parameter.kind == inspect.Parameter.VAR_KEYWORD
                         for parameter in signature.parameters.values())
    supported = {
        name for name, parameter in signature.parameters.items()
        if name not in {"self", "cls"} and parameter.kind in {
            inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY,
        }
    }
    unsupported = sorted(set(requested) - supported) if not accepts_kwargs else []
    if unsupported:
        raise ValueError(
            f"{label} does not support explicitly configured options {unsupported}; "
            f"supported keyword options: {sorted(supported)}. Remove them or select "
            "an upstream revision that implements them."
        )
    omitted = {key: value for key, value in optional_defaults.items()
               if key not in requested and key not in supported and not accepts_kwargs}
    effective = {key: value for key, value in optional_defaults.items()
                 if key not in omitted}
    effective.update(requested)
    declared_defaults = {
        name: parameter.default for name, parameter in signature.parameters.items()
        if name in supported and parameter.default is not inspect.Parameter.empty
    }
    return effective, omitted, declared_defaults


class StreamVGGTAdapter(Adapter):
    resolution = (518, 392)

    def __init__(
        self,
        *,
        repo_root,
        weights,
        device="cuda",
        precision="bf16",
        point_source="point",
        input_range="minus_one_to_one",
        memory=False,
        memory_mid=16,
        memory_sparse=4,
        memory_recent=0,
        anchor_gap=50,
        tau_phi=0.0,
        tau_nu=0.0,
        memory_backend="bridge",
        compute_weight_sha256=False,
        package="streamvggt",
        model_class_name=None,
        model_options=None,
        optional_model_defaults=None,
        inference_options=None,
        display_name=None,
        reset_auxiliary_state=False,
    ):
        if point_source not in {"point", "depth"}:
            raise ValueError("point_source must be 'point' or 'depth'")
        if input_range not in {"minus_one_to_one", "zero_to_one"}:
            raise ValueError("input_range must explicitly name the incoming RGB range")
        if precision not in {"bf16", "fp16", "fp32", "auto"}:
            raise ValueError("precision must be bf16, fp16, fp32 or auto")
        self.repo_root = Path(repo_root).expanduser().resolve()
        self.weights = Path(weights).expanduser().resolve()
        if not self.weights.is_file():
            raise FileNotFoundError(self.weights)
        external_package_path(self.repo_root, package)
        self.package = package
        self.device = torch.device(device)
        self.precision = precision
        self.point_source = point_source
        self.input_range = input_range
        self.memory = bool(memory)
        self.memory_backend = memory_backend
        self.memory_options = {
            "mid_mem": int(memory_mid),
            "sparse_mem": int(memory_sparse),
            "recent_mem": int(memory_recent),
            "anchor_gap_G": int(anchor_gap),
            "tau_phi": float(tau_phi),
            "tau_nu": float(tau_nu),
            "ferm_opts": {"anchor_policy": "incremental", "mid_policy": "global_rebuild"},
        }
        if self.memory and package != "streamvggt":
            raise ValueError("Frame-level memory applies to StreamVGGT streaming caches")
        if memory_backend not in {"bridge", "native"}:
            raise ValueError("memory_backend must be bridge or native")
        if self.memory and memory_backend == "bridge" and (memory_recent != 0 or tau_phi != 0 or tau_nu != 0):
            raise ValueError("The official-repo bridge supports recent_mem=0 and tau_phi=tau_nu=0")
        module = importlib.import_module(f"{package}.models.{package}")
        model_class = getattr(module, model_class_name or ("StreamVGGT" if package == "streamvggt" else "VGGT"))
        constructor_options, omitted_defaults, declared_defaults = _resolve_upstream_options(
            model_class, model_options, optional_model_defaults,
            label=f"{display_name or model_class.__name__} constructor",
        )
        self.inference_options = dict(inference_options or {})
        if self.inference_options:
            method = getattr(model_class, "inference", None)
            if method is None:
                raise ValueError("This upstream model has no inference method accepting inference_options")
            _resolve_upstream_options(method, self.inference_options, label=f"{model_class.__name__}.inference")
        self.model = model_class(**constructor_options)
        if self.weights.suffix == ".safetensors":
            from safetensors.torch import load_file

            state = load_file(str(self.weights), device="cpu")
        else:
            try:
                state = torch.load(self.weights, map_location="cpu", weights_only=True)
            except TypeError:
                state = torch.load(self.weights, map_location="cpu")
        if isinstance(state, dict):
            state = state.get("state_dict", state.get("model", state))
        if isinstance(state, dict) and state and all(key.startswith("module.") for key in state):
            state = {key[7:]: value for key, value in state.items()}
        # Match checkpoint keys and tensor shapes to the upstream model.
        self.model.load_state_dict(state, strict=True)
        del state
        self.model.to(self.device).eval()
        self._native_auxiliary_snapshot = []
        if reset_auxiliary_state:
            # Capture adaptive attributes for per-scene initialization.
            aggregator = getattr(self.model, "aggregator", None)
            if aggregator is not None:
                if hasattr(aggregator, "last_scores"):
                    value = aggregator.last_scores
                    snapshot = value.detach().clone() if torch.is_tensor(value) else value
                    self._native_auxiliary_snapshot.append(
                        (aggregator, "last_scores", snapshot, "aggregator.last_scores"))
                for path, module in aggregator.named_modules():
                    if hasattr(module, "num_anchor_tokens"):
                        self._native_auxiliary_snapshot.append(
                            (module, "num_anchor_tokens", module.num_anchor_tokens,
                             f"aggregator.{path}.num_anchor_tokens"))
        if self.memory and memory_backend == "native" and not hasattr(self.model, "inference_stream_framelevel_mem"):
            raise RuntimeError("The configured external repo has no native FERM method; select memory_backend='bridge'")
        self.decode_camera = importlib.import_module(f"{package}.utils.pose_enc").pose_encoding_to_extri_intri
        self.unproject = importlib.import_module(f"{package}.utils.geometry").unproject_depth_map_to_point_map
        self.provenance = {
            "model": display_name or ("FrameVGGT*" if self.memory else ("StreamVGGT" if package == "streamvggt" else "VGGT")),
            "external_repo": str(self.repo_root),
            "external_revision": source_revision(self.repo_root),
            "weights": str(self.weights),
            "weights_size_bytes": self.weights.stat().st_size,
            "weights_sha256": checkpoint_sha256(self.weights) if compute_weight_sha256 else None,
            "precision": precision,
            "input_range": input_range,
            "model_input_range": "zero_to_one",
            "recommended_resolution_wh": [518, 392],
            "point_source": point_source,
            "point_coordinate_frame": "shared_world",
            "native_pose_convention": "OpenCV world_to_camera encoded as absT_quaR_FoV",
            "canonical_pose_convention": "OpenCV camera_to_world",
            "memory_backend": memory_backend if self.memory else None,
            "memory_options": self.memory_options if self.memory else None,
            "model_options": constructor_options,
            "inference_options": self.inference_options,
            "scene_auxiliary_reset_policy": {
                "mode": "restore_constructor_snapshot" if reset_auxiliary_state else "unmodified_native",
                "attributes": [entry[3] for entry in self._native_auxiliary_snapshot],
                "uninspected_attributes": "not reset",
            },
        }
        if optional_model_defaults is not None:
            self.provenance.update(
                requested_model_options=dict(model_options or {}),
                omitted_optional_model_defaults=omitted_defaults,
                effective_model_options={**declared_defaults, **constructor_options},
            )

    def _autocast(self):
        if self.device.type != "cuda" or self.precision == "fp32":
            return torch.autocast(self.device.type, enabled=False)
        precision = self.precision
        if precision == "auto":
            precision = "bf16" if torch.cuda.get_device_capability(self.device)[0] >= 8 else "fp16"
        return torch.autocast("cuda", dtype=torch.bfloat16 if precision == "bf16" else torch.float16)

    def reset_scene_state(self):
        """Restore captured auxiliary attributes for a fresh scene.
        """
        for owner, attribute, initial, _ in getattr(self, "_native_auxiliary_snapshot", []):
            value = initial.detach().clone() if torch.is_tensor(initial) else initial
            setattr(owner, attribute, value)

    def predict(self, views):
        if not views:
            raise ValueError("A scene must contain at least one frame")
        self.reset_scene_state()
        frames = []
        for view in views:
            frame = dict(view)
            image = frame["img"]
            if image.ndim == 3:
                image = image.unsqueeze(0)
            if image.ndim != 4 or image.shape[0] != 1 or image.shape[1] != 3:
                raise ValueError("StreamVGGT evaluation requires one scene with images shaped [1, 3, H, W]")
            image = image.to(self.device, dtype=torch.float32)
            frame["img"] = (image + 1.0) / 2.0 if self.input_range == "minus_one_to_one" else image
            frames.append(frame)
        bridge = None
        if self.memory and self.memory_backend == "bridge":
            bridge = FrameMemoryBridge(
                self.model,
                mid_mem=self.memory_options["mid_mem"],
                sparse_mem=self.memory_options["sparse_mem"],
                anchor_gap=self.memory_options["anchor_gap_G"],
            )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        with torch.no_grad(), self._autocast(), bridge if bridge is not None else nullcontext():
            if self.memory and self.memory_backend == "native":
                results = self.model.inference_stream_framelevel_mem(frames, **self.memory_options)
            elif hasattr(self.model, "inference"):
                results = self.model.inference(frames, **self.inference_options)
            else:
                # The public standalone VGGT repository returns stacked dicts.
                images = torch.stack([frame["img"] for frame in frames], dim=1)
                results = self.model(images)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - start
        if hasattr(results, "ress"):
            preds = [
                {key: value.to(self.device) if torch.is_tensor(value) else value for key, value in pred.items()}
                for pred in results.ress
            ]
            returned_views = results.views
        else:
            selected_fields = ("world_points", "world_points_conf") if self.point_source == "point" else ("depth", "depth_conf")
            missing = [key for key in ("pose_enc", *selected_fields) if key not in results or results[key] is None]
            if missing:
                raise KeyError(
                    f"Stacked upstream output for selected point_source={self.point_source!r} "
                    f"is missing required fields: {', '.join(missing)}"
                )
            fields = (
                ("world_points", "pts3d_in_other_view"),
                ("world_points_conf", "conf"),
                ("depth", "depth"),
                ("depth_conf", "depth_conf"),
                ("pose_enc", "camera_pose"),
            )
            preds = [
                {
                    target: results[source][:, index]
                    for source, target in fields
                    if source in results and results[source] is not None
                }
                for index in range(len(frames))
            ]
            returned_views = frames
        pose_encodings = torch.stack([pred["camera_pose"] for pred in preds], dim=1).float()
        extrinsics_w2c, intrinsics = self.decode_camera(pose_encodings, frames[0]["img"].shape[-2:])
        homogeneous = torch.eye(4, device=extrinsics_w2c.device, dtype=extrinsics_w2c.dtype).expand(
            *extrinsics_w2c.shape[:2], 4, 4
        ).clone()
        homogeneous[..., :3, :] = extrinsics_w2c
        cameras_c2w = torch.linalg.inv(homogeneous)
        if self.point_source == "depth":
            depth = torch.stack([pred["depth"] for pred in preds], dim=1).float()
            world_points = self.unproject(depth[0], extrinsics_w2c[0], intrinsics[0])
            for index, pred in enumerate(preds):
                pred["pts3d_in_other_view"] = torch.as_tensor(world_points[index], device=self.device).unsqueeze(0)
                pred["conf"] = pred["depth_conf"]
        for index, pred in enumerate(preds):
            pred["camera_pose_c2w"] = cameras_c2w[:, index]
        # InfiniteVGGT/OVGGT return CPU copies of every input view. The shared
        # geometric criterion must receive GT and predictions on one device.
        # Existing Stream/Frame GPU views are unchanged by .to(same_device).
        returned_views = [
            {key: value.to(self.device) if torch.is_tensor(value) else value
             for key, value in view.items()}
            for view in returned_views
        ]
        metadata = dict(self.provenance)
        metadata.update({
            "frames": len(preds),
            "returned_rgb_range": "zero_to_one",
            "resolution_hw": list(frames[0]["img"].shape[-2:]),
            "elapsed_seconds": elapsed,
            "fps": len(preds) / max(elapsed, 1e-12),
            "scene_cache_reset": True,
            "scene_cache_reset_scope": "native KV initialization plus listed auxiliary attributes; not uninspected state",
        })
        if bridge is not None:
            metadata["max_retained_aggregator_frames"] = bridge.max_retained_frames
            metadata["camera_cache_policy"] = "unmodified official streaming camera cache"
        return PredictionBatch(preds, list(returned_views), metadata, cameras_c2w, intrinsics)
