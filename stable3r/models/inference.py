"""Streaming inference and optional frame-level cache management."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from numbers import Real
from typing import Any, Sequence

import torch


@dataclass(frozen=True)
class MemoryConfig:
    """Settings for optional frame-level bounded inference.

    Defaults retain 16 middle frames plus 4 sparse anchors.
    ``sparse_mem`` includes the permanently retained first frame.
    """

    mid_mem: int = 16
    sparse_mem: int = 4
    recent_mem: int = 0
    anchor_gap_G: int = 50
    tau_phi: float = 0.0
    tau_nu: float = 0.0
    anchor_policy: str = "incremental"
    mid_policy: str = "global_rebuild"
    use_gray_sharpness: bool = False

    def __post_init__(self) -> None:
        for field in ("mid_mem", "sparse_mem", "recent_mem", "anchor_gap_G"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field} must be an integer")
        if self.mid_mem < 0 or self.recent_mem < 0:
            raise ValueError("mid_mem and recent_mem must be non-negative")
        if self.sparse_mem < 1:
            raise ValueError("Bounded memory requires sparse_mem >= 1 (including frame 0)")
        if self.anchor_gap_G < 1:
            raise ValueError("anchor_gap_G must be positive")
        for field in ("tau_phi", "tau_nu"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{field} must be a finite real scalar")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{field} must be finite and non-negative")
        if self.anchor_policy not in {"incremental", "global_rebuild"}:
            raise ValueError("Unsupported anchor_policy")
        if self.mid_policy not in {"incremental", "global_rebuild"}:
            raise ValueError("Unsupported mid_policy")

    @property
    def compressed_frame_limit(self) -> int:
        """Maximum anchor + mid frames retained after compression, per layer."""
        return self.sparse_mem + self.mid_mem

    @property
    def forward_frame_limit(self) -> int:
        """Maximum frames attended after merging recent frames and adding the current frame."""
        return self.compressed_frame_limit + self.recent_mem + 1


def _tensor_storage_bytes(value: Any) -> int:
    tensors: list[torch.Tensor] = []
    pending = [value]
    # Iterative traversal avoids a recursive closure cycle retaining tensors
    # until Python's cyclic GC runs during long sequences.
    while pending:
        item = pending.pop()
        if isinstance(item, torch.Tensor):
            tensors.append(item)
        elif isinstance(item, dict):
            pending.extend(item.values())
        elif isinstance(item, (tuple, list)):
            pending.extend(item)
    seen: set[tuple[str, int]] = set()
    total = 0
    for tensor in tensors:
        storage = tensor.untyped_storage()
        identity = (str(tensor.device), storage.data_ptr())
        if identity not in seen:
            seen.add(identity)
            total += storage.nbytes()
    return total


def cache_stats(cache_layers: Sequence[Any], *, tokens_per_frame: int) -> dict[str, Any]:
    """Report backing-storage bytes and per-layer frame counts for live caches.

    Accepts the cache list returned by ``model.stream_forward``.
    """
    if tokens_per_frame < 1:
        raise ValueError("tokens_per_frame must be positive")
    frames: list[int] = []
    capacity_frames: list[int] = []
    tensors: list[torch.Tensor] = []
    for cache in cache_layers:
        if cache is None:
            frames.append(0)
            capacity_frames.append(0)
        elif hasattr(cache, "kc"):
            frame_count = int(cache.kc.shape[2])
            frames.append(frame_count)
            capacity_frames.append(frame_count)
            tensors.extend([cache.kc, cache.vc, cache.u, cache.qu_active])
        elif hasattr(cache, "kc_buf"):
            frames.append(int(cache.seq_len) // tokens_per_frame)
            capacity_frames.append(int(cache.capacity) // tokens_per_frame)
            tensors.extend([cache.kc_buf, cache.vc_buf, cache.u_buf, cache.qu_buf])
        else:
            raise TypeError(f"Unsupported cache type: {type(cache).__name__}")
    return {
        "layer_frames": frames,
        "layer_capacity_frames": capacity_frames,
        "max_layer_frames": max(frames, default=0),
        "cache_storage_bytes": _tensor_storage_bytes(tensors),
    }


def _prepare_frames(
    images: torch.Tensor | Sequence[torch.Tensor], device: torch.device,
) -> list[torch.Tensor]:
    if isinstance(images, torch.Tensor):
        if images.ndim == 3:
            frames = [images]
        elif images.ndim == 4:
            frames = list(images.unbind(0))
        elif images.ndim == 5:
            frames = list(images.unbind(1))
        else:
            raise ValueError("images must have shape [3,H,W], [T,3,H,W], or [B,T,3,H,W]")
    else:
        frames = list(images)
    if not frames:
        raise ValueError("At least one RGB frame is required")
    prepared: list[torch.Tensor] = []
    expected_shape = None
    for frame in frames:
        if not isinstance(frame, torch.Tensor) or not frame.is_floating_point():
            raise TypeError("Frames must be floating-point RGB tensors in [0, 1]")
        if frame.ndim == 3:
            frame = frame.unsqueeze(0)
        if frame.ndim != 4 or frame.shape[1] != 3:
            raise ValueError("Each frame must have shape [3,H,W] or [B,3,H,W]")
        if frame.shape[-2] % 14 or frame.shape[-1] % 14:
            raise ValueError("Frame height and width must be divisible by patch size 14")
        shape = tuple(frame.shape)
        if expected_shape is not None and shape != expected_shape:
            raise ValueError("All frames in a sequence must have the same shape")
        expected_shape = shape
        prepared.append(frame.to(device=device).contiguous())
    return prepared


def infer(
    model: torch.nn.Module,
    images: torch.Tensor | Sequence[torch.Tensor],
    *,
    memory_mode: str = "full",
    memory: MemoryConfig | None = None,
    return_stacked: bool = True,
    autocast_dtype: torch.dtype | str | None = "auto",
    return_cache_stats: bool = False,
) -> Any:
    """Infer a sequence using full cache or the original FERM implementation.

    ``images`` contains float RGB values in [0, 1]. Full-cache inference uses
    ``model.inference_stream``; bounded inference uses
    ``model.inference_stream_framelevel_mem`` with ``MemoryConfig`` settings.
    Bounded mode requires a model loaded with ``backend="reference"``.

    Returns dense predictions on the model device. Bounded mode controls
    temporal KV/U cache size. ``return_cache_stats=True`` returns
    ``(predictions, stats)``; the default returns the prediction dict/list.
    ``autocast_dtype="auto"`` selects BF16/FP16 for CUDA and FP32 for CPU.
    ``None`` explicitly disables autocast, including an outer autocast context.
    """
    if memory_mode not in {"full", "bounded"}:
        raise ValueError("memory_mode must be 'full' or 'bounded'")
    if memory is not None and not isinstance(memory, MemoryConfig):
        raise TypeError("memory must be a MemoryConfig instance")
    if memory_mode == "full" and memory is not None:
        raise ValueError("MemoryConfig applies only to memory_mode='bounded'")
    memory_config = memory or MemoryConfig()
    if memory_mode == "bounded":
        backend = getattr(model, "inference_backend", "reference")
        attention_backends = {
            block.attn.infer_backend
            for block in getattr(model, "decoder", [])
            if hasattr(getattr(block, "attn", None), "infer_backend")
        }
        if backend != "reference" or "triton" in attention_backends:
            raise ValueError(
                "Bounded memory requires load_stable3r(..., backend='reference'); "
                "the Triton cache layout is incompatible with FERM."
            )
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")
    frames = _prepare_frames(images, device)
    if autocast_dtype == "auto":
        if device.type == "cuda":
            major, _ = torch.cuda.get_device_capability(device)
            autocast_dtype = torch.bfloat16 if major >= 8 else torch.float16
        else:
            autocast_dtype = None
    if autocast_dtype not in {torch.float16, torch.bfloat16, None}:
        raise ValueError("autocast_dtype must be 'auto', float16, bfloat16, or None")
    autocast = torch.autocast(
        device_type=device.type, dtype=autocast_dtype,
        enabled=autocast_dtype is not None,
    )
    observations: dict[str, Any] = {
        "memory_mode": memory_mode,
        "frame_count": len(frames),
        "observed_max_layer_frames": 0,
        "observed_max_cache_storage_bytes": 0,
    }
    token_count = (frames[0].shape[-2] // 14) * (frames[0].shape[-1] // 14)
    token_count += int(getattr(model, "num_prefix_tokens", 5))

    def observe(_module, _inputs, output):
        layers = output.get("past_key_values") if isinstance(output, dict) else None
        if layers is not None:
            current = cache_stats(layers, tokens_per_frame=token_count)
            observations["observed_max_layer_frames"] = max(
                observations["observed_max_layer_frames"], current["max_layer_frames"],
            )
            observations["observed_max_cache_storage_bytes"] = max(
                observations["observed_max_cache_storage_bytes"], current["cache_storage_bytes"],
            )

    # The original streaming methods call ``self.forward`` directly rather
    # than ``self(...)``, which bypasses nn.Module forward hooks. Wrap only
    # for optional scalar observations, then restore the original attribute.
    original_forward = model.forward
    had_instance_forward = "forward" in model.__dict__

    def observed_forward(*args, **kwargs):
        result = original_forward(*args, **kwargs)
        observe(model, args, result)
        return result

    if return_cache_stats:
        model.forward = observed_forward
    try:
        model.eval()
        with torch.no_grad(), autocast:
            if memory_mode == "full":
                output = model.inference_stream(frames, return_stacked=return_stacked)
            else:
                output = model.inference_stream_framelevel_mem(
                    frames,
                    mid_mem=memory_config.mid_mem,
                    sparse_mem=memory_config.sparse_mem,
                    recent_mem=memory_config.recent_mem,
                    anchor_gap_G=memory_config.anchor_gap_G,
                    tau_phi=memory_config.tau_phi,
                    tau_nu=memory_config.tau_nu,
                    return_stacked=return_stacked,
                    ferm_opts={
                        "anchor_policy": memory_config.anchor_policy,
                        "mid_policy": memory_config.mid_policy,
                        "use_gray_sharpness": memory_config.use_gray_sharpness,
                    },
                )
    finally:
        if return_cache_stats:
            if had_instance_forward:
                model.forward = original_forward
            else:
                del model.forward
    if not return_cache_stats:
        return output
    if memory_mode == "bounded":
        observations["memory_config"] = asdict(memory_config)
        observations["compressed_frame_limit_per_layer"] = memory_config.compressed_frame_limit
        observations["forward_frame_limit_per_layer"] = memory_config.forward_frame_limit
    else:
        observations["forward_frame_limit_per_layer"] = len(frames)
    observations["output_storage_bytes"] = _tensor_storage_bytes(output)
    observations["cache_stats_scope"] = "cache backing tensors; excludes attention workspaces and model/output tensors"
    return output, observations
