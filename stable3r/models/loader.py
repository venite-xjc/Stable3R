"""Load the pretrained Stable3R model for streaming reconstruction."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from ._vendor_guard import ensure_release_vendor_packages
from ..provenance import resolve_checkpoint

LOGGER = logging.getLogger(__name__)


def _read_state_dict(path: Path) -> dict[str, torch.Tensor]:
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        raw: Any = load_file(str(path), device="cpu")
    else:
        raw = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(raw, Mapping):
        if "state_dict" in raw:
            raw = raw["state_dict"]
        elif "model" in raw and isinstance(raw["model"], Mapping):
            raw = raw["model"]
    if not isinstance(raw, Mapping) or not raw:
        raise TypeError("The checkpoint must contain a non-empty model state dict.")
    if not all(
        isinstance(key, str) and isinstance(value, torch.Tensor) for key, value in raw.items()
    ):
        raise TypeError("The model state dict must map string keys to tensors.")
    state = dict(raw)
    if all(key.startswith("module.") for key in state):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    if not any(".attn.qkv_u." in key for key in state):
        raise ValueError("This checkpoint has no Stable3R dense correction branch.")
    return state


def load_stable3r(
    weights: str | Path,
    device: str | torch.device = "cuda",
    *,
    backend: str = "reference",
    lookahead_window: int = 100,
) -> torch.nn.Module:
    """Build Stable3R and strictly load a paper-architecture checkpoint.

    Args:
        weights: A ``pytorch_model.bin`` / ``.pt`` / ``.safetensors`` file,
            or a checkpoint directory.
        device: PyTorch device on which inference will run.
        backend: ``reference`` preserves the original PyTorch dense-cache
            computation. ``triton`` enables the optimized full-cache kernels.
            Frame-level memory inference currently requires ``reference``.
        lookahead_window: Number of recent historical frames whose correction
            state is updated by a new frame. The released paper model uses 100.

    Returns:
        A checkpoint-compatible ``Stable3R`` instance
        in evaluation mode. It accepts RGB frames in [0, 1] through
        ``inference_stream`` and ``inference_stream_framelevel_mem``.

    Uses strict checkpoint loading and caller-selected BF16 autocast.
    """
    if backend not in {"reference", "triton"}:
        raise ValueError("backend must be 'reference' or 'triton'")
    if isinstance(lookahead_window, bool) or not isinstance(lookahead_window, int):
        raise TypeError("lookahead_window must be an integer")
    if lookahead_window < 0:
        raise ValueError("lookahead_window must be non-negative")
    target_device = torch.device(device)
    if backend == "triton" and target_device.type != "cuda":
        raise ValueError("The Triton backend requires a CUDA device.")

    ensure_release_vendor_packages()
    from .stable3r import Stable3R, Stable3RBlock

    checkpoint = resolve_checkpoint(weights)
    state = _read_state_dict(checkpoint)
    optimized = backend == "triton"
    model = Stable3R(
        freeze_encoder=True,
        decoder_size="large",
        pos_type="rope100",
        num_dec_blk_not_to_checkpoint=4,
        causal_global_attn=True,
        lookahead_layers=list(range(18)),
        lookahead_window=lookahead_window,
        train_attention_impl="castle_parallel",
        token_chunk_size=725,
        train_qkv_u=True,
        freeze_base_model=False,
        resident_qkvu_inference_weights=optimized,
        compact_inference_kq_cache=optimized,
        compact_inference_v_cache=False,
        compact_inference_u_cache=False,
    )
    model.load_state_dict(state, strict=True)
    del state
    for block in model.decoder:
        if isinstance(block, Stable3RBlock):
            block.attn.infer_backend = "triton" if optimized else "pytorch"
            block.attn.fused_qkvu_postprocess = optimized
    model.eval().requires_grad_(False)
    model.to(target_device)
    model.inference_backend = backend
    LOGGER.info(
        "Loaded Stable3R checkpoint %s (backend=%s, lookahead_window=%d)",
        checkpoint.name,
        backend,
        lookahead_window,
    )
    return model
