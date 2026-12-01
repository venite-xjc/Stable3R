"""Stable3R model, lookahead attention and streaming cache management."""

from __future__ import annotations
import importlib.util
import math
import sys
import types
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint
from pi3.models.dinov2.layers.layer_scale import LayerScale
from pi3.models.dinov2.layers.mlp import Mlp
from pi3.models.layers.attention import causal_frame_attention_mask
from pi3.models.pi3_training import Pi3
from pi3.models.layers.block import BlockRope
from pi3.utils.geometry import homogenize_points
from pi3.utils.ferm_kv import (
    compress_full_past_key_values,
    init_ferm_layer_states,
    pose_signature_from_camera_pose,
    default_sharpness_from_frame_gray,
)


def _apply_rope(rope, x: Tensor, pos: Optional[Tensor]) -> Tensor:
    if rope is None or pos is None:
        return x
    (b, h, f, t, d) = x.shape
    x_flat = x.reshape(b, h, f * t, d).contiguous()
    pos_flat = pos.reshape(b, f * t, pos.shape[-1]).contiguous()
    x_flat = rope(x_flat, pos_flat)
    return x_flat.reshape(b, h, f, t, d)


def _copy_block_state(dst: Stable3RBlock, src: BlockRope) -> None:
    dst.norm1.load_state_dict(src.norm1.state_dict())
    dst.norm2.load_state_dict(src.norm2.state_dict())
    dst.mlp.load_state_dict(src.mlp.state_dict())
    dst.ls1.load_state_dict(src.ls1.state_dict())
    dst.ls2.load_state_dict(src.ls2.state_dict())
    dst.attn.qkv.load_state_dict(src.attn.qkv.state_dict())
    dst.attn.proj.load_state_dict(src.attn.proj.state_dict())
    try:
        dst.attn.q_norm.load_state_dict(src.attn.q_norm.state_dict())
        dst.attn.k_norm.load_state_dict(src.attn.k_norm.state_dict())
    except Exception:
        pass


_CASTLE_BACKEND = None
_TRITON_INFER_BACKEND = None
_TRITON_QKVU_ROPE_KERNEL = None
_CASTLE_PARALLEL_IMPLS = {"castle_parallel", "castle"}
_STREAM_REPLAY_IMPLS = {"stream_replay", "dense_stream", "stream"}


@dataclass
class Stable3RCache:
    """Per-layer full-token key, value and lookahead caches."""

    kc: Tensor
    vc: Tensor
    u: Tensor
    qu_active: Tensor


@dataclass
class TritonStable3RCache:
    """Preallocated cache buffers for Triton streaming inference."""

    kc_buf: Tensor
    vc_buf: Tensor
    qu_buf: Tensor
    u_buf: Tensor
    seq_len: int
    capacity: int
    qu_capacity: int
    qu_max_capacity: int

    def _ensure_capacity(self, required: int):
        required_qu = min(required, self.qu_max_capacity)
        if required <= self.capacity and required_qu <= self.qu_capacity:
            return
        new_cap = self.capacity
        while new_cap < required:
            new_cap *= 2
        new_qu_capacity = self.qu_capacity
        while new_qu_capacity < required_qu:
            new_qu_capacity = min(new_qu_capacity * 2, self.qu_max_capacity)
        (batch, nheads, _, headdim) = self.kc_buf.shape
        (device, old) = (self.kc_buf.device, self.seq_len)
        if new_cap != self.capacity:
            new_kc = torch.empty(
                batch, nheads, new_cap, headdim, device=device, dtype=self.kc_buf.dtype
            )
            new_kc[:, :, :old, :].copy_(self.kc_buf[:, :, :old, :])
            self.kc_buf = new_kc
            new_vc = torch.empty(
                batch, nheads, new_cap, headdim, device=device, dtype=self.vc_buf.dtype
            )
            new_vc[:, :, :old, :].copy_(self.vc_buf[:, :, :old, :])
            self.vc_buf = new_vc
            new_u = torch.empty(
                batch, nheads, headdim, new_cap, device=device, dtype=self.u_buf.dtype
            )
            new_u[:, :, :, :old].copy_(self.u_buf[:, :, :, :old])
            self.u_buf = new_u
            self.capacity = new_cap
        if new_qu_capacity != self.qu_capacity:
            old_qu_capacity = self.qu_capacity
            new_qu = torch.empty(
                batch, nheads, new_qu_capacity, headdim, device=device, dtype=self.qu_buf.dtype
            )
            active_old = min(old, old_qu_capacity)
            if active_old > 0:
                global_idx = torch.arange(old - active_old, old, device=device, dtype=torch.long)
                src_idx = global_idx.remainder(old_qu_capacity)
                dst_idx = global_idx.remainder(new_qu_capacity)
                new_qu.index_copy_(2, dst_idx, self.qu_buf.index_select(2, src_idx))
            self.qu_buf = new_qu
            self.qu_capacity = new_qu_capacity


def _load_triton_infer_backend():
    global _TRITON_INFER_BACKEND, _TRITON_QKVU_ROPE_KERNEL
    if _TRITON_INFER_BACKEND is not None:
        return _TRITON_INFER_BACKEND
    castle_dir = Path(__file__).resolve().parents[2] / "castle"
    infer_v2_file = castle_dir / "inference_v2.py"
    if not infer_v2_file.exists():
        raise ImportError(f"Triton inference backend not found at {infer_v2_file}")
    _load_local_castle_backend()
    infer_spec = importlib.util.spec_from_file_location(
        "flash_attn.castle.inference_v2", infer_v2_file
    )
    infer_mod = importlib.util.module_from_spec(infer_spec)
    sys.modules["flash_attn.castle.inference_v2"] = infer_mod
    infer_spec.loader.exec_module(infer_mod)
    _TRITON_QKVU_ROPE_KERNEL = infer_mod._fused_qku_rope_from_factors_kernel
    u_update_file = castle_dir / "_infer_u_update_v2.py"
    u_spec = importlib.util.spec_from_file_location(
        "flash_attn.castle._infer_u_update_v2", u_update_file
    )
    u_mod = importlib.util.module_from_spec(u_spec)
    sys.modules["flash_attn.castle._infer_u_update_v2"] = u_mod
    u_spec.loader.exec_module(u_mod)
    attn_file = castle_dir / "_infer_attn_v2.py"
    attn_spec = importlib.util.spec_from_file_location(
        "flash_attn.castle._infer_attn_v2", attn_file
    )
    attn_mod = importlib.util.module_from_spec(attn_spec)
    sys.modules["flash_attn.castle._infer_attn_v2"] = attn_mod
    attn_spec.loader.exec_module(attn_mod)
    import triton

    _TRITON_INFER_BACKEND = (
        triton,
        u_mod._infer_u_update_v2_kernel,
        attn_mod._infer_attn_v2_kernel,
        infer_mod._fused_copy_3_kernel,
        infer_mod._get_infer_config_v2,
    )
    return _TRITON_INFER_BACKEND


def _load_local_castle_backend():
    global _CASTLE_BACKEND
    if _CASTLE_BACKEND is not None:
        return _CASTLE_BACKEND
    castle_dir = Path(__file__).resolve().parents[2] / "castle"
    init_file = castle_dir / "__init__.py"
    if not init_file.exists():
        raise ImportError(f"project-local CASTLE backend not found at {castle_dir}")
    parent = sys.modules.get("flash_attn")
    if parent is None:
        parent = types.ModuleType("flash_attn")
        parent.__path__ = []
        sys.modules["flash_attn"] = parent
    elif not hasattr(parent, "__path__"):
        parent.__path__ = []
    spec = importlib.util.spec_from_file_location(
        "flash_attn.castle", init_file, submodule_search_locations=[str(castle_dir)]
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"failed to create module spec for {init_file}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["flash_attn.castle"] = module
    setattr(parent, "castle", module)
    spec.loader.exec_module(module)
    from flash_attn.castle._bwd_attn import _bwd_attn_kernel
    from flash_attn.castle._bwd_d_update import _bwd_d_update_kernel
    from flash_attn.castle._bwd_preprocess import _bwd_preprocess_do_o_dot
    from flash_attn.castle._fwd_attn import _fwd_attn_kernel
    from flash_attn.castle._fwd_d_update import _fwd_d_update_kernel
    import triton

    _CASTLE_BACKEND = (
        triton,
        _fwd_d_update_kernel,
        _fwd_attn_kernel,
        _bwd_preprocess_do_o_dot,
        _bwd_attn_kernel,
        _bwd_d_update_kernel,
    )
    return _CASTLE_BACKEND


def _castle_block_causal_window_forward(
    qc: Tensor,
    kc: Tensor,
    vc: Tensor,
    qu: Tensor,
    ku: Tensor,
    vu: Tensor,
    num_frames: int,
    lookahead_window: int,
    softmax_scale: Optional[float] = None,
) -> Tuple[Tensor, Tensor, Tensor, float, int]:
    (triton, fwd_d_update, fwd_attn, _, _, _) = _load_local_castle_backend()
    (batch, seqlen, nheads, headdim) = qc.shape
    if (
        kc.shape != vc.shape
        or kc.shape != qu.shape
        or kc.shape != ku.shape
        or (kc.shape != vu.shape)
    ):
        raise ValueError("CASTLE backend expects qc/kc/vc/qu/ku/vu to have identical shapes")
    if kc.shape != (batch, seqlen, nheads, headdim):
        raise ValueError("CASTLE backend got inconsistent input shapes")
    if seqlen % num_frames != 0:
        raise ValueError(f"seqlen={seqlen} must be divisible by num_frames={num_frames}")
    if headdim > 128:
        raise ValueError(f"CASTLE backend supports headdim <= 128, got {headdim}")
    if qc.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError(f"CASTLE backend expects fp16/bf16 inputs, got {qc.dtype}")
    if not qc.is_cuda:
        raise RuntimeError("CASTLE backend requires CUDA tensors")
    frame_len = seqlen // num_frames
    softmax_scale = float(softmax_scale or 1.0 / math.sqrt(headdim))
    update_window = max(0, min(int(lookahead_window), num_frames - 1))
    seqlen_q_rounded = math.ceil(seqlen / 128) * 128
    lse = torch.empty((batch, nheads, seqlen_q_rounded), device=qc.device, dtype=torch.float32)
    tmp = torch.empty((batch, nheads, seqlen_q_rounded), device=qc.device, dtype=torch.float32)
    output = torch.empty_like(qc)
    d_aux = torch.zeros((batch, nheads, headdim, seqlen), device=qc.device, dtype=torch.float32)
    block_headdim = max(triton.next_power_of_2(headdim), 16)
    block = 64 if headdim > 64 else 128
    num_warps = 4 if headdim <= 64 else 8
    for diag_offset in range(num_frames):
        num_blk = num_frames - diag_offset
        if 1 <= diag_offset <= update_window:
            grid_d = (triton.cdiv(frame_len, block), batch * nheads * num_blk)
            fwd_d_update[grid_d](
                qu,
                ku,
                vu,
                d_aux,
                softmax_scale,
                qu.stride(0),
                qu.stride(2),
                qu.stride(1),
                ku.stride(0),
                ku.stride(2),
                ku.stride(1),
                vu.stride(0),
                vu.stride(2),
                vu.stride(1),
                d_aux.stride(0),
                d_aux.stride(1),
                d_aux.stride(2),
                d_aux.stride(3),
                nheads,
                frame_len,
                seqlen,
                headdim,
                diag_offset,
                BLOCK_T=block,
                BLOCK_HEADDIM=block_headdim,
                num_warps=num_warps,
                num_stages=1,
            )
        grid_attn = (triton.cdiv(frame_len, block), batch * nheads * num_blk)
        fwd_attn[grid_attn](
            qc,
            kc,
            vc,
            d_aux,
            output,
            lse,
            tmp,
            softmax_scale,
            qc.stride(0),
            qc.stride(2),
            qc.stride(1),
            kc.stride(0),
            kc.stride(2),
            kc.stride(1),
            vc.stride(0),
            vc.stride(2),
            vc.stride(1),
            d_aux.stride(0),
            d_aux.stride(1),
            d_aux.stride(2),
            d_aux.stride(3),
            output.stride(0),
            output.stride(2),
            output.stride(1),
            nheads,
            frame_len,
            seqlen,
            seqlen_q_rounded,
            headdim,
            diag_offset,
            IS_DIAG=diag_offset == 0,
            IS_FIRST_DIAG=diag_offset == 0,
            BLOCK_HEADDIM=block_headdim,
            BLOCK_M=block,
            BLOCK_N=block,
            num_warps=num_warps,
            num_stages=1,
        )
    return (output, lse, d_aux, softmax_scale, update_window)


def _castle_block_causal_window_backward(
    do: Tensor,
    qc: Tensor,
    kc: Tensor,
    vc: Tensor,
    qu: Tensor,
    ku: Tensor,
    vu: Tensor,
    o: Tensor,
    lse: Tensor,
    d_aux: Tensor,
    num_frames: int,
    lookahead_window: int,
    softmax_scale: float,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    (triton, _, _, bwd_preprocess, bwd_attn, bwd_d_update) = _load_local_castle_backend()
    if do.stride(-1) != 1:
        do = do.contiguous()
    (batch, seqlen, nheads, headdim) = qc.shape
    frame_len = seqlen // num_frames
    update_window = max(0, min(int(lookahead_window), num_frames - 1))
    seqlen_q_rounded = math.ceil(seqlen / 128) * 128
    dqc_accum = torch.zeros_like(qc, dtype=torch.float32)
    dkc_accum = torch.zeros_like(kc, dtype=torch.float32)
    dvc_accum = torch.zeros_like(vc, dtype=torch.float32)
    dqu_accum = torch.zeros_like(qu, dtype=torch.float32)
    dku_accum = torch.zeros_like(ku, dtype=torch.float32)
    dvu_accum = torch.zeros_like(vu, dtype=torch.float32)
    dd_aux = torch.zeros((batch, nheads, headdim, seqlen), device=qc.device, dtype=torch.float32)
    delta = torch.empty_like(lse)
    block_headdim = max(triton.next_power_of_2(headdim), 16)
    grid_preprocess = (triton.cdiv(seqlen, 128), batch * nheads)
    bwd_preprocess[grid_preprocess](
        o,
        do,
        delta,
        o.stride(0),
        o.stride(2),
        o.stride(1),
        do.stride(0),
        do.stride(2),
        do.stride(1),
        nheads,
        seqlen,
        seqlen_q_rounded,
        headdim,
        BLOCK_M=128,
        BLOCK_HEADDIM=block_headdim,
    )
    block_bwd = 64
    num_warps_bwd = 4
    for diag_offset in range(num_frames - 1, -1, -1):
        num_blk = num_frames - diag_offset
        grid_attn = (triton.cdiv(frame_len, block_bwd), batch * nheads * num_blk)
        bwd_attn[grid_attn](
            qc,
            kc,
            vc,
            d_aux,
            do,
            dqc_accum,
            dkc_accum,
            dvc_accum,
            dd_aux,
            lse,
            delta,
            softmax_scale,
            qc.stride(0),
            qc.stride(2),
            qc.stride(1),
            kc.stride(0),
            kc.stride(2),
            kc.stride(1),
            vc.stride(0),
            vc.stride(2),
            vc.stride(1),
            d_aux.stride(0),
            d_aux.stride(1),
            d_aux.stride(2),
            d_aux.stride(3),
            do.stride(0),
            do.stride(2),
            do.stride(1),
            dqc_accum.stride(0),
            dqc_accum.stride(2),
            dqc_accum.stride(1),
            dkc_accum.stride(0),
            dkc_accum.stride(2),
            dkc_accum.stride(1),
            dvc_accum.stride(0),
            dvc_accum.stride(2),
            dvc_accum.stride(1),
            dd_aux.stride(0),
            dd_aux.stride(1),
            dd_aux.stride(2),
            dd_aux.stride(3),
            nheads,
            frame_len,
            seqlen,
            seqlen_q_rounded,
            headdim,
            diag_offset,
            IS_DIAG=diag_offset == 0,
            BLOCK_HEADDIM=block_headdim,
            BLOCK_M=block_bwd,
            BLOCK_N=block_bwd,
            num_warps=num_warps_bwd,
            num_stages=1,
        )
        if 1 <= diag_offset <= update_window:
            grid_d = (triton.cdiv(frame_len, block_bwd), batch * nheads * num_blk)
            bwd_d_update[grid_d](
                qu,
                ku,
                vu,
                d_aux,
                dd_aux,
                dqu_accum,
                dku_accum,
                dvu_accum,
                softmax_scale,
                qu.stride(0),
                qu.stride(2),
                qu.stride(1),
                ku.stride(0),
                ku.stride(2),
                ku.stride(1),
                vu.stride(0),
                vu.stride(2),
                vu.stride(1),
                d_aux.stride(0),
                d_aux.stride(1),
                d_aux.stride(2),
                d_aux.stride(3),
                dd_aux.stride(0),
                dd_aux.stride(1),
                dd_aux.stride(2),
                dd_aux.stride(3),
                dqu_accum.stride(0),
                dqu_accum.stride(2),
                dqu_accum.stride(1),
                dku_accum.stride(0),
                dku_accum.stride(2),
                dku_accum.stride(1),
                dvu_accum.stride(0),
                dvu_accum.stride(2),
                dvu_accum.stride(1),
                nheads,
                frame_len,
                seqlen,
                headdim,
                diag_offset,
                BLOCK_T=block_bwd,
                BLOCK_HEADDIM=block_headdim,
                num_warps=num_warps_bwd,
                num_stages=1,
            )
    return (
        dqc_accum.to(qc.dtype),
        dkc_accum.to(kc.dtype),
        dvc_accum.to(vc.dtype),
        dqu_accum.to(qu.dtype),
        dku_accum.to(ku.dtype),
        dvu_accum.to(vu.dtype),
    )


class _CastleBlockCausalWindowFn(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx,
        qc: Tensor,
        kc: Tensor,
        vc: Tensor,
        qu: Tensor,
        ku: Tensor,
        vu: Tensor,
        num_frames: int,
        lookahead_window: int,
        softmax_scale: float,
    ) -> Tensor:
        (qc, kc, vc) = [x if x.stride(-1) == 1 else x.contiguous() for x in (qc, kc, vc)]
        (qu, ku, vu) = [x if x.stride(-1) == 1 else x.contiguous() for x in (qu, ku, vu)]
        (out, lse, d_aux, softmax_scale, update_window) = _castle_block_causal_window_forward(
            qc,
            kc,
            vc,
            qu,
            ku,
            vu,
            int(num_frames),
            int(lookahead_window),
            softmax_scale=float(softmax_scale),
        )
        ctx.save_for_backward(qc, kc, vc, qu, ku, vu, out, lse, d_aux)
        ctx.num_frames = int(num_frames)
        ctx.lookahead_window = int(update_window)
        ctx.softmax_scale = float(softmax_scale)
        return out

    @staticmethod
    def backward(ctx, do: Tensor):
        (qc, kc, vc, qu, ku, vu, out, lse, d_aux) = ctx.saved_tensors
        with torch.inference_mode():
            grads = _castle_block_causal_window_backward(
                do,
                qc,
                kc,
                vc,
                qu,
                ku,
                vu,
                out,
                lse,
                d_aux,
                ctx.num_frames,
                ctx.lookahead_window,
                ctx.softmax_scale,
            )
        return (*grads, None, None, None)


def _dense_attention_batch_impl(
    q: Tensor, k_flat: Tensor, v_flat: Tensor, u_flat: Tensor, *, scale: float
) -> Tensor:
    q_scaled = q * scale
    logits = torch.matmul(q_scaled, k_flat.transpose(-1, -2))
    penalty = F.silu(torch.matmul(q_scaled, u_flat.transpose(-1, -2)))
    attn = torch.softmax((logits - penalty).float(), dim=-1)
    return torch.matmul(attn, v_flat.float()).to(q.dtype)


class _DenseAttentionBatchRecomputeFn(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx, q: Tensor, k_flat: Tensor, v_flat: Tensor, u_flat: Tensor, scale: float
    ) -> Tensor:
        ctx.scale = float(scale)
        ctx.save_for_backward(q, k_flat, v_flat, u_flat)
        with torch.no_grad():
            return _dense_attention_batch_impl(q, k_flat, v_flat, u_flat, scale=ctx.scale)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        (q, k_flat, v_flat, u_flat) = ctx.saved_tensors
        requires = ctx.needs_input_grad[:4]
        detached = [
            tensor.detach().requires_grad_(req)
            for (tensor, req) in zip((q, k_flat, v_flat, u_flat), requires)
        ]
        grad_inputs = [tensor for (tensor, req) in zip(detached, requires) if req]
        with torch.enable_grad():
            out = _dense_attention_batch_impl(
                detached[0], detached[1], detached[2], detached[3], scale=ctx.scale
            )
        grads = torch.autograd.grad(out, grad_inputs, grad_out, allow_unused=True)
        grad_q = grad_k = grad_v = grad_u = None
        grad_iter = iter(grads)
        if requires[0]:
            grad_q = next(grad_iter)
        if requires[1]:
            grad_k = next(grad_iter)
        if requires[2]:
            grad_v = next(grad_iter)
        if requires[3]:
            grad_u = next(grad_iter)
        return (grad_q, grad_k, grad_v, grad_u, None)


class LookaheadAttention(nn.Module):
    """Full-token lookahead attention with PyTorch and Triton inference."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        qk_norm: bool = False,
        norm_layer: nn.Module = nn.LayerNorm,
        rope=None,
        num_register_tokens: int = 5,
        lookahead_window: int = 10,
        train_attention_impl: str = "stream_replay",
        token_chunk_size: int = 0,
        u_norm: bool = False,
        infer_backend: str = "triton",
        compact_inference_kq_cache: bool = True,
        compact_inference_v_cache: bool = False,
        compact_inference_u_cache: bool = False,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_register_tokens = int(num_register_tokens)
        self.lookahead_window = int(lookahead_window)
        if self.lookahead_window < 0:
            raise ValueError(f"lookahead_window must be non-negative, got {lookahead_window}")
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** (-0.5)
        self.train_attention_impl = str(train_attention_impl)
        self.token_chunk_size = int(token_chunk_size)
        self.u_norm_enabled = bool(u_norm)
        self.infer_backend = infer_backend
        self.compact_inference_kq_cache = bool(compact_inference_kq_cache)
        self.compact_inference_v_cache = bool(compact_inference_v_cache)
        self.compact_inference_cache_components = (
            "kq" if self.compact_inference_kq_cache else ""
        ) + ("v" if self.compact_inference_v_cache else "")
        self.compact_inference_u_cache = bool(compact_inference_u_cache)
        self.fused_qkvu_postprocess = True
        self._qkvu_rope_factors: Optional[Tensor] = None
        if self.train_attention_impl not in _STREAM_REPLAY_IMPLS | _CASTLE_PARALLEL_IMPLS:
            raise ValueError(
                f"train_attention_impl must be one of {sorted(_STREAM_REPLAY_IMPLS | _CASTLE_PARALLEL_IMPLS)}, got {self.train_attention_impl!r}"
            )
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.qkv_u = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.q_norm_u = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm_u = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.u_norm = nn.RMSNorm(self.head_dim) if self.u_norm_enabled else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)
        self.rope = rope
        self.inference_max_frames_hint: Optional[int] = None
        (_, _, v_u) = self.qkv_u.weight.data.chunk(3, dim=0)
        v_u.zero_()
        if self.qkv_u.bias is not None:
            (_, _, v_u_bias) = self.qkv_u.bias.data.chunk(3, dim=0)
            v_u_bias.zero_()
        self._qkv_fused = False

    def fuse_qkv_weights(self) -> None:
        if self._qkv_fused:
            return
        has_bias = self.qkv.bias is not None
        fused = nn.Linear(
            self.qkv.in_features,
            self.qkv.out_features + self.qkv_u.out_features,
            bias=has_bias,
            device=self.qkv.weight.device,
            dtype=self.qkv.weight.dtype,
        )
        fused.weight.data.copy_(torch.cat([self.qkv.weight.data, self.qkv_u.weight.data], dim=0))
        if has_bias:
            fused.bias.data.copy_(torch.cat([self.qkv.bias.data, self.qkv_u.bias.data], dim=0))
        fused.requires_grad_(False)
        self._fused_qkv = fused
        self._qkv_fused = True

    def unfuse_qkv_weights(self) -> None:
        if not self._qkv_fused:
            return
        del self._fused_qkv
        self._qkv_fused = False

    @property
    def num_prefix_tokens(self) -> int:
        return self.num_register_tokens


    def _project_qkv(
        self,
        x: Tensor,
        pos: Optional[Tensor],
        layer: nn.Linear,
        q_norm: nn.Module,
        k_norm: nn.Module,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        (b, f, t, _) = x.shape
        qkv = layer(x).reshape(b, f, t, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(3, 0, 4, 1, 2, 5)
        (q, k, v) = (qkv[0], qkv[1], qkv[2])
        q = q_norm(q)
        k = k_norm(k)
        if q.dtype != v.dtype:
            q = q.to(v.dtype)
        if k.dtype != v.dtype:
            k = k.to(v.dtype)
        q = _apply_rope(self.rope, q, pos)
        k = _apply_rope(self.rope, k, pos)
        return (q, k, v)

    def _project_current(
        self, x: Tensor, xpos: Optional[Tensor]
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        x_frame = x.unsqueeze(1)
        pos_frame = xpos.unsqueeze(1) if xpos is not None else None
        if self._qkv_fused:
            (b, f, t, _) = x_frame.shape
            fused_out = self._fused_qkv(x_frame)
            (qkv_out, qkv_u_out) = fused_out.split(self.qkv.out_features, dim=-1)
            qkv_out = qkv_out.reshape(b, f, t, 3, self.num_heads, self.head_dim)
            qkv_out = qkv_out.permute(3, 0, 4, 1, 2, 5)
            (qc, kc, vc) = (qkv_out[0], qkv_out[1], qkv_out[2])
            qc = self.q_norm(qc)
            kc = self.k_norm(kc)
            if qc.dtype != vc.dtype:
                qc = qc.to(vc.dtype)
            if kc.dtype != vc.dtype:
                kc = kc.to(vc.dtype)
            qc = _apply_rope(self.rope, qc, pos_frame)
            kc = _apply_rope(self.rope, kc, pos_frame)
            qkv_u_out = qkv_u_out.reshape(b, f, t, 3, self.num_heads, self.head_dim)
            (qu, ku, vu) = self._postprocess_current_qkvu(qkv_u_out, xpos)
            return (qc[:, :, 0], kc[:, :, 0], vc[:, :, 0], qu, ku, vu)
        (qc, kc, vc) = self._project_qkv(x_frame, pos_frame, self.qkv, self.q_norm, self.k_norm)
        (b, f, t, _) = x_frame.shape
        qkv_u_out = self.qkv_u(x_frame).reshape(b, f, t, 3, self.num_heads, self.head_dim)
        (qu, ku, vu) = self._postprocess_current_qkvu(qkv_u_out, xpos)
        return (qc[:, :, 0], kc[:, :, 0], vc[:, :, 0], qu, ku, vu)

    def _postprocess_current_qkvu(
        self, qkv_u_out: Tensor, xpos: Optional[Tensor]
    ) -> Tuple[Tensor, Tensor, Tensor]:
        (b, f, t, _, _, _) = qkv_u_out.shape
        if f != 1:
            raise ValueError("current qkv_u projection expects exactly one frame")
        qkv_u = qkv_u_out.permute(3, 0, 4, 1, 2, 5)
        qu_raw = qkv_u[0, :, :, 0]
        ku_raw = qkv_u[1, :, :, 0]
        vu = qkv_u[2, :, :, 0]
        can_fuse = (
            self.fused_qkvu_postprocess
            and self.infer_backend == "triton"
            and (xpos is not None)
            and isinstance(self.q_norm_u, nn.LayerNorm)
            and isinstance(self.k_norm_u, nn.LayerNorm)
            and (self.q_norm_u.weight is not None)
            and (self.q_norm_u.bias is not None)
            and (self.k_norm_u.weight is not None)
            and (self.k_norm_u.bias is not None)
            and (self.rope is not None)
            and hasattr(self.rope, "base")
            and hasattr(self.rope, "F0")
            and (self._qkvu_rope_factors is not None)
            and (self._qkvu_rope_factors.shape == (b, t, self.head_dim))
            and (self.head_dim % 4 == 0)
            and qu_raw.is_cuda
            and (qu_raw.dtype in (torch.float16, torch.bfloat16))
        )
        if not can_fuse:
            qu = self.q_norm_u(qu_raw.unsqueeze(2))
            ku = self.k_norm_u(ku_raw.unsqueeze(2))
            if qu.dtype != vu.dtype:
                qu = qu.to(vu.dtype)
            if ku.dtype != vu.dtype:
                ku = ku.to(vu.dtype)
            pos_frame = xpos.unsqueeze(1)
            qu = _apply_rope(self.rope, qu, pos_frame)
            ku = _apply_rope(self.rope, ku, pos_frame)
            return (qu[:, :, 0], ku[:, :, 0], vu)
        qu_norm = self.q_norm_u(qu_raw.unsqueeze(2))[:, :, 0]
        ku_norm = self.k_norm_u(ku_raw.unsqueeze(2))[:, :, 0]
        if qu_norm.dtype != vu.dtype:
            qu_norm = qu_norm.to(vu.dtype)
        if ku_norm.dtype != vu.dtype:
            ku_norm = ku_norm.to(vu.dtype)
        (triton, _, _, _, _) = _load_triton_infer_backend()
        assert _TRITON_QKVU_ROPE_KERNEL is not None
        assert self._qkvu_rope_factors is not None
        qu = torch.empty(
            b, self.num_heads, t, self.head_dim, device=qu_raw.device, dtype=qu_raw.dtype
        )
        ku = torch.empty_like(qu)
        block_q = triton.next_power_of_2(self.head_dim // 4)
        grid = (t, b * self.num_heads)
        _TRITON_QKVU_ROPE_KERNEL[grid](
            qu_norm,
            ku_norm,
            self._qkvu_rope_factors,
            qu,
            ku,
            qu_norm.stride(0),
            qu_norm.stride(1),
            qu_norm.stride(2),
            qu_norm.stride(3),
            ku_norm.stride(0),
            ku_norm.stride(1),
            ku_norm.stride(2),
            ku_norm.stride(3),
            self._qkvu_rope_factors.stride(0),
            self._qkvu_rope_factors.stride(1),
            self._qkvu_rope_factors.stride(2),
            qu.stride(0),
            qu.stride(1),
            qu.stride(2),
            qu.stride(3),
            ku.stride(0),
            ku.stride(1),
            ku.stride(2),
            ku.stride(3),
            self.num_heads,
            headdim=self.head_dim,
            BLOCK_Q=block_q,
            num_warps=1,
            num_stages=1,
        )
        return (qu, ku, vu)

    def _make_qkvu_rope_factors(self, xpos: Tensor) -> Tensor:
        (b, tokens, _) = xpos.shape
        quarter = self.head_dim // 4
        basis = torch.zeros(b, tokens, 1, self.head_dim, device=xpos.device, dtype=torch.float32)
        basis[..., :quarter] = 1.0
        basis[..., 2 * quarter : 3 * quarter] = 1.0
        from pi3.models.curope.curope2d import _kernels as curope_kernels

        curope_kernels.rope_2d(basis, xpos.contiguous(), self.rope.base, self.rope.F0)
        return basis[:, :, 0]

    def _project_sequence(
        self, x_frames: Tensor, pos_frames: Optional[Tensor]
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        (qc, kc, vc) = self._project_qkv(x_frames, pos_frames, self.qkv, self.q_norm, self.k_norm)
        (qu, ku, vu) = self._project_qkv(
            x_frames, pos_frames, self.qkv_u, self.q_norm_u, self.k_norm_u
        )
        return (qc, kc, vc, qu, ku, vu)

    def _infer_tokens_per_frame(self, x: Tensor, xpos: Tensor) -> int:
        total_tokens = x.shape[1]
        if total_tokens < self.num_prefix_tokens:
            raise ValueError("sequence shorter than prefix token count")
        zeros = (xpos[0] == 0).all(dim=-1)
        patch_positions = xpos[0][~zeros]
        unique_patch_positions = patch_positions.unique(dim=0).shape[0]
        return self.num_prefix_tokens + unique_patch_positions

    def _reshape_sequence(self, x: Tensor, xpos: Tensor) -> Tuple[Tensor, Tensor]:
        (b, total_tokens, c) = x.shape
        tokens_per_frame = self._infer_tokens_per_frame(x, xpos)
        if total_tokens % tokens_per_frame != 0:
            raise ValueError(
                f"invalid sequence length {total_tokens} for tokens_per_frame={tokens_per_frame}"
            )
        num_frames = total_tokens // tokens_per_frame
        return (
            x.reshape(b, num_frames, tokens_per_frame, c),
            xpos.reshape(b, num_frames, tokens_per_frame, xpos.shape[-1]),
        )

    def _update_active_u(
        self, u_active: Tensor, qu_active: Tensor, ku_current: Tensor, vu_current: Tensor
    ) -> Tensor:
        active_frames = u_active.shape[2]
        if active_frames == 0:
            return u_active
        qu_scaled = qu_active * self.scale
        gate = torch.einsum("bhatd,bhcd->bhatc", qu_scaled, ku_current).sigmoid()
        return u_active + torch.einsum("bhatc,bhcd->bhatd", gate, vu_current)

    def _apply_u_norm(self, u_flat: Tensor) -> Tensor:
        if self.u_norm_enabled:
            data_type = u_flat.dtype
            u_flat = self.u_norm(u_flat)
            u_flat = u_flat.to(data_type)
        return u_flat

    def _dense_attention(
        self,
        q: Tensor,
        k_cache: Union[Tensor, List[Tensor]],
        v_cache: Union[Tensor, List[Tensor]],
        u_cache: Union[Tensor, List[Tensor]],
    ) -> Tensor:
        if self.attn_drop.p != 0.0:
            raise ValueError("LookaheadAttention requires attn_drop=0.0")
        (k_flat, v_flat, u_flat) = self._flatten_dense_cache(q, k_cache, v_cache, u_cache)
        u_flat = self._apply_u_norm(u_flat)
        if u_flat.dtype != q.dtype:
            u_flat = u_flat.to(q.dtype)
        if self.training and torch.is_grad_enabled():
            return _DenseAttentionBatchRecomputeFn.apply(
                q, k_flat.clone(), v_flat.clone(), u_flat.clone(), self.scale
            )
        return _dense_attention_batch_impl(q, k_flat, v_flat, u_flat, scale=self.scale)

    def _flatten_dense_cache(
        self,
        q: Tensor,
        k_cache: Union[Tensor, List[Tensor]],
        v_cache: Union[Tensor, List[Tensor]],
        u_cache: Union[Tensor, List[Tensor]],
    ) -> Tuple[Tensor, Tensor, Tensor]:
        if isinstance(k_cache, Tensor):
            k_flat = k_cache.reshape(q.shape[0], self.num_heads, -1, self.head_dim)
            v_flat = v_cache.reshape(q.shape[0], self.num_heads, -1, self.head_dim)
            u_flat = u_cache.reshape(q.shape[0], self.num_heads, -1, self.head_dim)
        else:
            k_flat = torch.cat(k_cache, dim=2)
            v_flat = torch.cat(v_cache, dim=2)
            u_flat = torch.cat(u_cache, dim=2)
        return (k_flat, v_flat, u_flat)

    def _project_out(self, attn_out: Tensor) -> Tensor:
        (b, _, tokens_per_frame, c_per_head) = attn_out.shape
        del c_per_head
        attn_out = attn_out.transpose(1, 2).reshape(
            b, tokens_per_frame, self.num_heads * self.head_dim
        )
        attn_out = self.proj(attn_out)
        attn_out = self.proj_drop(attn_out)
        return attn_out

    def _project_out_sequence(self, attn_out: Tensor) -> Tensor:
        (b, seqlen, _, _) = attn_out.shape
        attn_out = attn_out.reshape(b, seqlen, self.num_heads * self.head_dim)
        attn_out = self.proj(attn_out)
        attn_out = self.proj_drop(attn_out)
        return attn_out

    def _stream_step(
        self, x: Tensor, xpos: Tensor, past_key_values: Optional[Stable3RCache]
    ) -> Tuple[Tensor, Stable3RCache]:
        (b, tokens_per_frame, c) = x.shape
        (qc, kc, vc, qu, ku, vu) = self._project_current(x, xpos)
        if past_key_values is None:
            kc_cache = kc.unsqueeze(2)
            vc_cache = vc.unsqueeze(2)
            u_cache = kc.new_zeros(b, self.num_heads, 1, tokens_per_frame, self.head_dim)
            qu_active = qu.unsqueeze(2)
        else:
            kc_cache = past_key_values.kc
            vc_cache = past_key_values.vc
            u_cache = past_key_values.u
            qu_active = past_key_values.qu_active
            active = qu_active.shape[2]
            if active > 0:
                updated = self._update_active_u(u_cache[:, :, -active:], qu_active, ku, vu)
                if active == u_cache.shape[2]:
                    u_cache = updated
                else:
                    u_cache = torch.cat([u_cache[:, :, :-active], updated], dim=2)
            kc_cache = torch.cat([kc_cache, kc.unsqueeze(2)], dim=2)
            vc_cache = torch.cat([vc_cache, vc.unsqueeze(2)], dim=2)
            u_cache = torch.cat(
                [u_cache, kc.new_zeros(b, self.num_heads, 1, tokens_per_frame, self.head_dim)],
                dim=2,
            )
            qu_active = torch.cat([qu_active, qu.unsqueeze(2)], dim=2)
        if self.lookahead_window == 0:
            qu_active = qu_active[:, :, :0]
        elif qu_active.shape[2] > self.lookahead_window:
            qu_active = qu_active[:, :, -self.lookahead_window :]
        out = self._project_out(self._dense_attention(qc, kc_cache, vc_cache, u_cache))
        new_cache = Stable3RCache(kc=kc_cache, vc=vc_cache, u=u_cache, qu_active=qu_active)
        return (out, new_cache)

    def _stream_step_triton(
        self, x: Tensor, xpos: Tensor, past_key_values: Optional[TritonStable3RCache]
    ) -> Tuple[Tensor, TritonStable3RCache]:
        (b, tokens_per_frame, c) = x.shape
        (qc, kc, vc, qu, ku, vu) = self._project_current(x, xpos)
        (triton, infer_u_update_kernel, infer_attn_kernel, fused_copy_kernel, get_config) = (
            _load_triton_infer_backend()
        )
        headdim = self.head_dim
        nheads = self.num_heads
        softmax_scale = self.scale
        cfg = get_config(headdim)
        BLOCK_HEADDIM = max(triton.next_power_of_2(headdim), 16)
        EVEN_HEADDIM = headdim == BLOCK_HEADDIM
        if past_key_values is None:
            if self.inference_max_frames_hint is None:
                capacity = max(tokens_per_frame * 16, 256)
            else:
                capacity = tokens_per_frame * max(1, self.inference_max_frames_hint)
            qu_max_capacity = max(1, self.lookahead_window) * tokens_per_frame
            qu_capacity = min(capacity, qu_max_capacity)
            compact_components = self.compact_inference_cache_components
            invalid_components = set(compact_components) - {"k", "v", "q"}
            if invalid_components:
                raise ValueError(
                    f"compact inference cache components must be drawn from 'kvq', got {compact_components!r}"
                )
            k_dtype = kc.dtype if "k" in compact_components else x.dtype
            v_dtype = vc.dtype if "v" in compact_components else x.dtype
            qu_dtype = qu.dtype if "q" in compact_components else x.dtype
            u_dtype = vu.dtype if self.compact_inference_u_cache else x.dtype
            kc_buf = torch.empty(b, nheads, capacity, headdim, device=x.device, dtype=k_dtype)
            vc_buf = torch.empty(b, nheads, capacity, headdim, device=x.device, dtype=v_dtype)
            qu_buf = torch.empty(b, nheads, qu_capacity, headdim, device=x.device, dtype=qu_dtype)
            u_buf = torch.empty(b, nheads, headdim, capacity, device=x.device, dtype=u_dtype)
            cache = TritonStable3RCache(
                kc_buf=kc_buf,
                vc_buf=vc_buf,
                qu_buf=qu_buf,
                u_buf=u_buf,
                seq_len=0,
                capacity=capacity,
                qu_capacity=qu_capacity,
                qu_max_capacity=qu_max_capacity,
            )
        else:
            cache = past_key_values
        seq_old = cache.seq_len
        seq_new = tokens_per_frame
        seq_total = seq_old + seq_new
        cache._ensure_capacity(seq_total)
        if seq_old > 0:
            update_start = max(0, seq_old - self.lookahead_window * tokens_per_frame)
            update_len = seq_old - update_start
            if update_len > 0:
                qu_ring_start = update_start % cache.qu_capacity
                u_view_cols = cache.u_buf[:, :, :, update_start:seq_old]
                block_u = cfg["block_u"]
                grid_u = (triton.cdiv(update_len, block_u), b * nheads)
                infer_u_update_kernel[grid_u](
                    cache.qu_buf,
                    u_view_cols,
                    ku,
                    vu,
                    softmax_scale,
                    cache.qu_buf.stride(0),
                    cache.qu_buf.stride(1),
                    cache.qu_buf.stride(2),
                    cache.qu_buf.stride(3),
                    u_view_cols.stride(0),
                    u_view_cols.stride(1),
                    u_view_cols.stride(2),
                    u_view_cols.stride(3),
                    ku.stride(0),
                    ku.stride(2),
                    ku.stride(1),
                    ku.stride(3),
                    vu.stride(0),
                    vu.stride(2),
                    vu.stride(1),
                    vu.stride(3),
                    nheads,
                    update_len,
                    seq_new,
                    headdim,
                    qu_ring_start,
                    cache.qu_capacity,
                    WIDEN_COMPACT_QU=cache.qu_buf.dtype != x.dtype,
                    BLOCK_T=block_u,
                    BLOCK_HEADDIM=BLOCK_HEADDIM,
                    EVEN_T=update_len % block_u == 0,
                    EVEN_HEADDIM=EVEN_HEADDIM,
                    num_warps=cfg["warps_u"],
                    num_stages=cfg["stages_u"],
                )
        block_d = max(triton.next_power_of_2(headdim), 16)
        grid_copy = (triton.cdiv(seq_new, 32), b * nheads)
        qu_write_offset = seq_old % cache.qu_capacity
        fused_copy_kernel[grid_copy](
            kc,
            vc,
            qu,
            cache.kc_buf,
            cache.vc_buf,
            cache.qu_buf,
            cache.u_buf,
            kc.stride(0),
            kc.stride(2),
            kc.stride(1),
            kc.stride(3),
            vc.stride(0),
            vc.stride(2),
            vc.stride(1),
            vc.stride(3),
            qu.stride(0),
            qu.stride(2),
            qu.stride(1),
            qu.stride(3),
            cache.kc_buf.stride(0),
            cache.kc_buf.stride(1),
            cache.kc_buf.stride(2),
            cache.kc_buf.stride(3),
            cache.qu_buf.stride(0),
            cache.qu_buf.stride(1),
            cache.qu_buf.stride(2),
            cache.qu_buf.stride(3),
            cache.u_buf.stride(0),
            cache.u_buf.stride(1),
            cache.u_buf.stride(2),
            cache.u_buf.stride(3),
            nheads,
            seq_new,
            headdim,
            seq_old,
            qu_write_offset,
            BLOCK_S=32,
            BLOCK_D=block_d,
            num_warps=4,
        )
        output = torch.empty_like(qc)
        (block_m, block_n) = (cfg["block_m"], cfg["block_n"])
        grid_attn = (triton.cdiv(seq_new, block_m), b * nheads)
        infer_attn_kernel[grid_attn](
            qc,
            cache.kc_buf,
            cache.vc_buf,
            cache.u_buf,
            output,
            softmax_scale,
            qc.stride(0),
            qc.stride(2),
            qc.stride(1),
            qc.stride(3),
            cache.kc_buf.stride(0),
            cache.kc_buf.stride(1),
            cache.kc_buf.stride(2),
            cache.kc_buf.stride(3),
            cache.vc_buf.stride(0),
            cache.vc_buf.stride(1),
            cache.vc_buf.stride(2),
            cache.vc_buf.stride(3),
            cache.u_buf.stride(0),
            cache.u_buf.stride(1),
            cache.u_buf.stride(2),
            cache.u_buf.stride(3),
            output.stride(0),
            output.stride(2),
            output.stride(1),
            output.stride(3),
            nheads,
            seq_new,
            seq_total,
            seq_old,
            headdim,
            WIDEN_COMPACT_V=cache.vc_buf.dtype != x.dtype,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_HEADDIM=BLOCK_HEADDIM,
            EVEN_M=seq_new % block_m == 0,
            EVEN_HEADDIM=EVEN_HEADDIM,
            num_warps=cfg["warps_attn"],
            num_stages=cfg["stages_attn"],
        )
        cache.seq_len = seq_total
        out = self._project_out(output)
        return (out, cache)

    def _stream_sequence_replay(
        self, x_frames: Tensor, pos_frames: Tensor
    ) -> Tuple[Tensor, Stable3RCache]:
        (qc, kc, vc, qu, ku, vu) = self._project_sequence(x_frames, pos_frames)
        (b, num_frames, tokens_per_frame, c) = x_frames.shape
        u_hist: List[Tensor] = []
        outputs: List[Tensor] = []
        for frame_idx in range(num_frames):
            active_start = max(0, frame_idx - self.lookahead_window)
            if active_start < frame_idx:
                updated = self._update_active_u(
                    torch.stack(u_hist[active_start:frame_idx], dim=2),
                    qu[:, :, active_start:frame_idx],
                    ku[:, :, frame_idx],
                    vu[:, :, frame_idx],
                )
                for offset, hist_idx in enumerate(range(active_start, frame_idx)):
                    u_hist[hist_idx] = updated[:, :, offset]
            u_hist.append(kc.new_zeros(b, self.num_heads, tokens_per_frame, self.head_dim))
            out_frame = self._dense_attention(
                qc[:, :, frame_idx],
                kc[:, :, : frame_idx + 1],
                vc[:, :, : frame_idx + 1],
                torch.stack(u_hist, dim=2),
            )
            outputs.append(self._project_out(out_frame))
        out = torch.cat(outputs, dim=1)
        active_start = (
            max(0, num_frames - self.lookahead_window) if self.lookahead_window > 0 else num_frames
        )
        qu_active = qu[:, :, active_start:]
        cache = Stable3RCache(kc=kc, vc=vc, u=torch.stack(u_hist, dim=2), qu_active=qu_active)
        return (out, cache)

    def _parallel_sequence_castle(self, x_frames: Tensor, pos_frames: Tensor) -> Tensor:
        (qc, kc, vc, qu, ku, vu) = self._project_sequence(x_frames, pos_frames)
        (b, _, num_frames, tokens_per_frame, _) = qc.shape

        def _to_castle_layout(tensor: Tensor) -> Tensor:
            return (
                tensor.permute(0, 2, 3, 1, 4)
                .reshape(b, num_frames * tokens_per_frame, self.num_heads, self.head_dim)
                .contiguous()
            )

        out = _CastleBlockCausalWindowFn.apply(
            _to_castle_layout(qc),
            _to_castle_layout(kc),
            _to_castle_layout(vc),
            _to_castle_layout(qu),
            _to_castle_layout(ku),
            _to_castle_layout(vu),
            num_frames,
            self.lookahead_window,
            self.scale,
        )
        return self._project_out_sequence(out)

    def _stream_sequence(
        self, x: Tensor, xpos: Tensor, past_key_values=None
    ) -> Tuple[Tensor, Union[Stable3RCache, TritonStable3RCache]]:
        (x_frames, pos_frames) = self._reshape_sequence(x, xpos)
        if self.infer_backend == "triton":
            outputs: List[Tensor] = []
            cache = past_key_values
            for frame_idx in range(x_frames.shape[1]):
                (out_frame, cache) = self._stream_step_triton(
                    x_frames[:, frame_idx], pos_frames[:, frame_idx], cache
                )
                outputs.append(out_frame)
            out = torch.cat(outputs, dim=1)
            assert cache is not None
            return (out, cache)
        if past_key_values is None and x_frames.shape[1] > 1:
            return self._stream_sequence_replay(x_frames, pos_frames)
        outputs: List[Tensor] = []
        cache = past_key_values
        for frame_idx in range(x_frames.shape[1]):
            (out_frame, cache) = self._stream_step(
                x_frames[:, frame_idx], pos_frames[:, frame_idx], cache
            )
            outputs.append(out_frame)
        out = torch.cat(outputs, dim=1)
        assert cache is not None
        return (out, cache)

    def forward(
        self,
        x: Tensor,
        attn_bias=None,
        xpos=None,
        past_key_values: Optional[Stable3RCache] = None,
        use_cache: bool = False,
    ) -> Union[Tensor, Tuple[Tensor, Stable3RCache]]:
        del attn_bias
        if xpos is None:
            raise ValueError("LookaheadAttention requires xpos")
        if past_key_values is not None or use_cache:
            (out, cache) = self._stream_sequence(x, xpos, past_key_values)
        else:
            (x_frames, pos_frames) = self._reshape_sequence(x, xpos)
            if x_frames.shape[1] > 1 and self.train_attention_impl in _CASTLE_PARALLEL_IMPLS:
                out = self._parallel_sequence_castle(x_frames, pos_frames)
                cache = None
            else:
                (out, cache) = self._stream_sequence_replay(x_frames, pos_frames)
        if use_cache:
            return (out, cache)
        return out


class Stable3RBlock(nn.Module):
    """Lookahead attention and feed-forward decoder block."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        ffn_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        init_values=None,
        drop_path: float = 0.0,
        act_layer: Callable[..., nn.Module] = nn.GELU,
        norm_layer: Callable[..., nn.Module] = nn.LayerNorm,
        ffn_layer: Callable[..., nn.Module] = Mlp,
        qk_norm: bool = False,
        rope=None,
        num_register_tokens: int = 5,
        lookahead_window: int = 10,
        train_attention_impl: str = "stream_replay",
        token_chunk_size: int = 0,
        u_norm: bool = False,
        infer_backend: str = "triton",
        compact_inference_kq_cache: bool = True,
        compact_inference_v_cache: bool = False,
        compact_inference_u_cache: bool = False,
    ) -> None:
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = LookaheadAttention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            proj_bias=proj_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
            qk_norm=qk_norm,
            norm_layer=norm_layer,
            rope=rope,
            num_register_tokens=num_register_tokens,
            lookahead_window=lookahead_window,
            train_attention_impl=train_attention_impl,
            token_chunk_size=token_chunk_size,
            u_norm=u_norm,
            infer_backend=infer_backend,
            compact_inference_kq_cache=compact_inference_kq_cache,
            compact_inference_v_cache=compact_inference_v_cache,
            compact_inference_u_cache=compact_inference_u_cache,
        )
        self.ls1 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path1 = nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = ffn_layer(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=act_layer,
            drop=drop,
            bias=ffn_bias,
        )
        self.ls2 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path2 = nn.Identity()
        self.sample_drop_ratio = drop_path

    def forward(
        self, x: Tensor, xpos=None, attn_mask=None, past_key_values=None, use_cache: bool = False
    ) -> Union[Tensor, Tuple[Tensor, Stable3RCache]]:
        del attn_mask
        if use_cache:
            (attn_out, new_cache) = self.attn(
                self.norm1(x), xpos=xpos, past_key_values=past_key_values, use_cache=True
            )
            x = x + self.ls1(attn_out)
            x = x + self.ls2(self.mlp(self.norm2(x)))
            return (x, new_cache)
        attn_out = self.attn(self.norm1(x), xpos=xpos, past_key_values=None, use_cache=False)
        x = x + self.ls1(attn_out)
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


def _is_lookahead_param_name(name: str) -> bool:
    return "qkv_u" in name or "q_norm_u" in name or "k_norm_u" in name


class Stable3R(Pi3):
    """Streaming 3D reconstruction with lookahead-updated geometric memory."""

    def __init__(
        self,
        lookahead_layers: Optional[List[int]] = None,
        lookahead_window: int = 100,
        train_attention_impl: str = "castle_parallel",
        freeze_base_model: bool = False,
        train_qkv_u: bool = True,
        token_chunk_size: int = 0,
        resident_qkvu_inference_weights: bool = True,
        compact_inference_kq_cache: bool = True,
        compact_inference_v_cache: bool = False,
        compact_inference_u_cache: bool = False,
        **backbone_options,
    ):
        self.token_chunk_size = int(token_chunk_size)
        self.train_attention_impl = str(train_attention_impl)
        self.resident_qkvu_inference_weights = bool(resident_qkvu_inference_weights)
        self.compact_inference_kq_cache = bool(compact_inference_kq_cache)
        self.compact_inference_v_cache = bool(compact_inference_v_cache)
        self.compact_inference_u_cache = bool(compact_inference_u_cache)
        super().__init__(**backbone_options)
        if lookahead_layers is None:
            lookahead_layers = list(range(self.num_global_decoder_blocks))
        self.lookahead_layers = sorted(
            (index for index in lookahead_layers if 0 <= index < self.num_global_decoder_blocks)
        )
        self.lookahead_window = lookahead_window
        self.train_qkv_u = train_qkv_u
        self.num_register_tokens = int(self.patch_start_idx)
        self._replace_global_blocks()
        self._set_qkv_u_trainable(self.train_qkv_u)
        if freeze_base_model:
            self._freeze_base()

    @property
    def num_prefix_tokens(self) -> int:
        return self.num_register_tokens

    def _set_qkv_u_trainable(self, trainable: bool) -> None:
        for name, param in self.named_parameters():
            if _is_lookahead_param_name(name):
                param.requires_grad_(trainable)

    def _freeze_base(self):
        for name, param in self.named_parameters():
            if self.train_qkv_u and _is_lookahead_param_name(name):
                param.requires_grad_(True)
            else:
                param.requires_grad_(False)

    def forward(
        self,
        imgs: torch.Tensor,
        causal_global_attn: Optional[bool] = None,
        stream_use_cache: bool = False,
        past_key_values: Optional[List[Optional[Any]]] = None,
    ) -> Dict[str, Any]:
        if causal_global_attn is None:
            causal_global_attn = self.causal_global_attn
        imgs = (imgs - self.image_mean) / self.image_std
        (B, N, _, H, W) = imgs.shape
        if stream_use_cache and N != 1:
            raise ValueError("stream_use_cache requires N==1 (single-frame steps with KV cache)")
        (patch_h, patch_w) = (H // 14, W // 14)
        imgs_bn = imgs.reshape(B * N, _, H, W)
        hidden = self.encoder(imgs_bn, is_training=True)
        if isinstance(hidden, dict):
            hidden = hidden["x_norm_patchtokens"]
        (hidden, pos, past_key_values) = self.decode(
            hidden,
            N,
            H,
            W,
            causal_global=causal_global_attn,
            stream_use_cache=stream_use_cache,
            past_key_values=past_key_values,
        )
        point_hidden = self.point_decoder(hidden, xpos=pos)
        camera_hidden = self.camera_decoder(hidden, xpos=pos)
        with torch.amp.autocast(device_type="cuda", enabled=False):
            point_hidden = point_hidden.float()
            ret = self.point_head([point_hidden[:, self.num_prefix_tokens :]], (H, W)).reshape(
                B, N, H, W, -1
            )
            (xy, z) = ret.split([2, 1], dim=-1)
            z = torch.exp(z)
            local_points = torch.cat([xy * z, z], dim=-1)
            conf = None
            camera_hidden = camera_hidden.float()
            camera_poses = self.camera_head(
                camera_hidden[:, self.num_prefix_tokens :], patch_h, patch_w
            ).reshape(B, N, 4, 4)
            global_points = None
            points = torch.einsum(
                "bnij, bnhwj -> bnhwi", camera_poses, homogenize_points(local_points)
            )[..., :3]
        out: Dict[str, Any] = dict(
            points=points,
            local_points=local_points,
            conf=conf,
            camera_poses=camera_poses,
            global_points=global_points,
        )
        if stream_use_cache:
            out["past_key_values"] = past_key_values
        return out

    def inference_stream(
        self, frames: List[torch.Tensor], return_stacked: bool = False
    ) -> Union[List[Dict[str, Any]], Dict[str, Any]]:
        frame_count = len(frames)
        if frame_count == 0:
            raise ValueError("inference_stream expects at least one frame")
        dense_attentions = [blk.attn for blk in self.decoder if isinstance(blk, Stable3RBlock)]
        if (
            self.resident_qkvu_inference_weights
            and (not self.training)
            and torch.is_autocast_enabled("cuda")
        ):
            autocast_dtype = torch.get_autocast_dtype("cuda")
            if autocast_dtype in (torch.float16, torch.bfloat16):
                self.prepare_qkvu_inference_weights(autocast_dtype)
        previous_hints = [attn.inference_max_frames_hint for attn in dense_attentions]
        try:
            for attn in dense_attentions:
                attn.inference_max_frames_hint = frame_count
            return self._inference_stream_full(frames, return_stacked=return_stacked)
        finally:
            for attn, previous_hint in zip(dense_attentions, previous_hints):
                attn.inference_max_frames_hint = previous_hint

    def prepare_qkvu_inference_weights(self, dtype: torch.dtype = torch.bfloat16) -> "Stable3R":
        if dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(f"qkv_u inference weights require float16 or bfloat16, got {dtype}")
        for blk in self.decoder:
            if isinstance(blk, Stable3RBlock):
                if blk.attn._qkv_fused:
                    continue
                if blk.attn.qkv_u.weight.dtype != dtype:
                    blk.attn.qkv_u.to(dtype=dtype)
        return self

    def decode(
        self,
        hidden,
        N,
        H,
        W,
        causal_global: bool = True,
        stream_use_cache: bool = False,
        past_key_values: Optional[List[Optional[Any]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[List[Optional[Any]]]]:
        (BN, hw, _) = hidden.shape
        B = BN // N
        final_output = []
        hidden = hidden.reshape(B * N, hw, -1)
        register_token = self.register_token.repeat(B, N, 1, 1).reshape(
            B * N, *self.register_token.shape[-2:]
        )
        prefix_tokens = [register_token]
        hidden = torch.cat(prefix_tokens + [hidden], dim=1)
        hw = hidden.shape[1]
        if self.pos_type.startswith("rope"):
            pos = self.position_getter(
                B * N, H // self.patch_size, W // self.patch_size, hidden.device
            )
        else:
            raise NotImplementedError
        if self.num_prefix_tokens > 0:
            pos = pos + 1
            pos_special = torch.zeros(
                B * N, self.num_prefix_tokens, 2, device=hidden.device, dtype=pos.dtype
            )
            pos = torch.cat([pos_special, pos], dim=1)
        dense_attentions = [blk.attn for blk in self.decoder if isinstance(blk, Stable3RBlock)]
        for attention in dense_attentions:
            attention._qkvu_rope_factors = None
        if (
            stream_use_cache
            and N == 1
            and dense_attentions
            and any(
                (
                    attention.fused_qkvu_postprocess and attention.infer_backend == "triton"
                    for attention in dense_attentions
                )
            )
        ):
            rope_factors = dense_attentions[0]._make_qkvu_rope_factors(pos.reshape(B, hw, 2))
            for attention in dense_attentions:
                attention._qkvu_rope_factors = rope_factors
        if stream_use_cache and past_key_values is None:
            past_key_values = [None] * self.num_global_decoder_blocks
        global_blk_idx = 0
        for i, blk in enumerate(self.decoder):
            if i % 2 == 0:
                pos = pos.reshape(B * N, hw, -1)
                hidden = hidden.reshape(B * N, hw, -1)
            else:
                pos = pos.reshape(B, N * hw, -1)
                hidden = hidden.reshape(B, N * hw, -1)
            attn_mask = None
            if (
                i % 2 == 1
                and causal_global
                and (not stream_use_cache)
                and (not isinstance(blk, Stable3RBlock))
            ):
                attn_mask = causal_frame_attention_mask(N, hw, hidden.dtype, hidden.device)
            use_blk_cache = stream_use_cache and i % 2 == 1
            past_kv = (
                past_key_values[global_blk_idx]
                if use_blk_cache and past_key_values is not None
                else None
            )
            if use_blk_cache:
                (hidden, new_kv) = blk(
                    hidden, xpos=pos, attn_mask=None, past_key_values=past_kv, use_cache=True
                )
                assert past_key_values is not None
                past_key_values[global_blk_idx] = new_kv
            elif (
                i >= self.num_dec_blk_not_to_checkpoint
                and self.training
                and (not stream_use_cache)
            ):
                hidden = checkpoint(
                    blk,
                    hidden,
                    xpos=pos,
                    attn_mask=attn_mask,
                    past_key_values=None,
                    use_cache=False,
                    use_reentrant=False,
                )
            elif i % 2 == 0:
                hidden = self._run_local_block_chunked(blk, hidden, pos)
            else:
                hidden = blk(
                    hidden, xpos=pos, attn_mask=attn_mask, past_key_values=None, use_cache=False
                )
            if i % 2 == 1:
                global_blk_idx += 1
            if i + 1 in [len(self.decoder) - 1, len(self.decoder)]:
                final_output.append(hidden.reshape(B * N, hw, -1))
        fused = torch.cat([final_output[0], final_output[1]], dim=-1)
        pos_out = pos.reshape(B * N, hw, -1)
        return (fused, pos_out, past_key_values)

    def stream_forward(
        self,
        imgs: torch.Tensor,
        past_key_values: Optional[List[Optional[Any]]] = None,
    ) -> Dict[str, Any]:
        return self.forward(
            imgs,
            causal_global_attn=True,
            stream_use_cache=True,
            past_key_values=past_key_values,
        )

    def fuse_qkv_weights(self) -> "Stable3R":
        for blk in self.decoder:
            if isinstance(blk, Stable3RBlock):
                blk.attn.fuse_qkv_weights()
        return self

    def unfuse_qkv_weights(self) -> "Stable3R":
        for blk in self.decoder:
            if isinstance(blk, Stable3RBlock):
                blk.attn.unfuse_qkv_weights()
        return self

    def _replace_global_blocks(self) -> None:
        norm_layer = partial(nn.LayerNorm, eps=1e-06)
        for global_idx in self.lookahead_layers:
            decoder_idx = global_idx * 2 + 1
            old_block = self.decoder[decoder_idx]
            new_block = Stable3RBlock(
                dim=self.dec_embed_dim,
                num_heads=old_block.attn.num_heads,
                mlp_ratio=old_block.mlp.fc1.out_features / self.dec_embed_dim,
                qkv_bias=old_block.attn.qkv.bias is not None,
                proj_bias=old_block.attn.proj.bias is not None,
                ffn_bias=old_block.mlp.fc1.bias is not None,
                drop=old_block.attn.proj_drop.p,
                attn_drop=old_block.attn.attn_drop.p,
                init_values=0.01,
                drop_path=old_block.sample_drop_ratio,
                act_layer=nn.GELU,
                norm_layer=norm_layer,
                ffn_layer=Mlp,
                qk_norm=not isinstance(old_block.attn.q_norm, nn.Identity),
                rope=old_block.attn.rope,
                num_register_tokens=self.num_register_tokens,
                lookahead_window=self.lookahead_window,
                train_attention_impl=self.train_attention_impl,
                token_chunk_size=self.token_chunk_size,
                compact_inference_kq_cache=self.compact_inference_kq_cache,
                compact_inference_v_cache=self.compact_inference_v_cache,
                compact_inference_u_cache=self.compact_inference_u_cache,
            )
            _copy_block_state(new_block, old_block)
            self.decoder[decoder_idx] = new_block

    def _run_local_block_chunked(self, blk: nn.Module, hidden: Tensor, pos: Tensor) -> Tensor:
        if self.token_chunk_size <= 0:
            return blk(hidden, xpos=pos, attn_mask=None, past_key_values=None, use_cache=False)
        tokens_per_frame = hidden.shape[1]
        frames_per_chunk = max(1, self.token_chunk_size // tokens_per_frame)
        if frames_per_chunk >= hidden.shape[0]:
            return blk(hidden, xpos=pos, attn_mask=None, past_key_values=None, use_cache=False)
        outputs: List[Tensor] = []
        for frame_start in range(0, hidden.shape[0], frames_per_chunk):
            frame_end = min(frame_start + frames_per_chunk, hidden.shape[0])
            outputs.append(
                blk(
                    hidden[frame_start:frame_end],
                    xpos=pos[frame_start:frame_end],
                    attn_mask=None,
                    past_key_values=None,
                    use_cache=False,
                )
            )
        return torch.cat(outputs, dim=0)

    def inference_stream_framelevel_mem(
        self,
        frames: List[torch.Tensor],
        mid_mem: int,
        sparse_mem: int,
        recent_mem: int,
        anchor_gap_G: int,
        tau_phi: float,
        tau_nu: float,
        *,
        return_stacked: bool = False,
        ferm_opts: Optional[Dict[str, Any]] = None,
    ) -> Union[List[Dict[str, Any]], Dict[str, Any]]:
        assert len(frames) > 0, "inference_stream_framelevel_mem expects a non-empty frames list"
        opts = dict(ferm_opts or {})
        _ferm_opts_allowed = frozenset(
            {"anchor_policy", "mid_policy", "use_gray_sharpness", "sharpness_override"}
        )
        _unknown = set(opts.keys()) - _ferm_opts_allowed
        assert not _unknown, f"ferm_opts contains unknown keys: {sorted(_unknown)}"
        anchor_policy = str(opts.get("anchor_policy", "incremental"))
        mid_policy = str(opts.get("mid_policy", "global_rebuild"))
        use_gray_sharpness = bool(opts.get("use_gray_sharpness", False))
        sharpness_override: Optional[List[float]] = opts.get("sharpness_override")
        num_layers = self.num_global_decoder_blocks
        past_key_values: List[Optional[Any]] = [None] * num_layers
        logical_ids: List[Optional[torch.Tensor]] = [None] * num_layers
        u_stores: List[Optional[torch.Tensor]] = [None] * num_layers
        qu_active_stores: List[Optional[torch.Tensor]] = [None] * num_layers
        ferm_states = init_ferm_layer_states(num_layers)
        sharp_hist: List[float] = []
        pose_rows: List[torch.Tensor] = []
        recent_buffers: List[List[_DenseRecentEntry]] = [[] for _ in range(num_layers)]
        outputs: List[Dict[str, Any]] = []
        for idx, fr in enumerate(frames):
            x = fr
            if x.dim() == 3:
                x = x.unsqueeze(0)
            x = x.unsqueeze(1)
            merged_logical_ids: List[Optional[torch.Tensor]] = [None] * num_layers
            recent_inserted_ids: List[set] = [set() for _ in range(num_layers)]
            forward_pkv: List[Optional[Any]] = [None] * num_layers
            if recent_mem > 0 and any((rb for rb in recent_buffers)):
                for li in range(num_layers):
                    if past_key_values[li] is None:
                        forward_pkv[li] = None
                        merged_logical_ids[li] = None
                        continue
                    cache_li: Stable3RCache = past_key_values[li]
                    (kc_base, vc_base) = (cache_li.kc, cache_li.vc)
                    u_base = u_stores[li]
                    base_logical = logical_ids[li]
                    existing_ids = set(base_logical.detach().cpu().tolist())
                    extras = [e for e in recent_buffers[li] if e.logical_id not in existing_ids]
                    layer_inserted = {e.logical_id for e in extras}
                    recent_inserted_ids[li] = layer_inserted
                    if not extras:
                        forward_pkv[li] = cache_li
                        merged_logical_ids[li] = base_logical
                        continue
                    extra_kc = torch.cat([e.kc for e in extras], dim=2)
                    extra_vc = torch.cat([e.vc for e in extras], dim=2)
                    extra_u = torch.cat([e.u for e in extras], dim=2)
                    extra_logical = torch.tensor(
                        [e.logical_id for e in extras],
                        device=base_logical.device,
                        dtype=torch.long,
                    )
                    all_kc = torch.cat([kc_base, extra_kc], dim=2)
                    all_vc = torch.cat([vc_base, extra_vc], dim=2)
                    all_u = torch.cat([u_base, extra_u], dim=2)
                    all_logical = torch.cat([base_logical, extra_logical])
                    sort_idx = torch.argsort(all_logical)
                    sorted_logical = all_logical[sort_idx]
                    gather_idx = sort_idx.to(device=all_kc.device, dtype=torch.long)
                    exp = gather_idx.view(1, 1, -1, 1, 1).expand_as(all_kc)
                    sorted_kc = torch.gather(all_kc, 2, exp)
                    sorted_vc = torch.gather(all_vc, 2, exp)
                    sorted_u = torch.gather(all_u, 2, exp)
                    qu_act = qu_active_stores[li]
                    merged_logical_ids[li] = sorted_logical.contiguous()
                    forward_pkv[li] = Stable3RCache(
                        kc=sorted_kc, vc=sorted_vc, u=sorted_u, qu_active=qu_act
                    )
            else:
                for li in range(num_layers):
                    forward_pkv[li] = past_key_values[li]
                    merged_logical_ids[li] = logical_ids[li]
            pred = self.forward(
                x,
                causal_global_attn=True,
                stream_use_cache=True,
                past_key_values=forward_pkv,
            )
            raw_pkv = pred["past_key_values"]
            assert raw_pkv is not None
            assert len(raw_pkv) == num_layers
            for li, item in enumerate(raw_pkv):
                if item is None:
                    continue
                cache_li: Stable3RCache = item
                num_frames_in_cache = cache_li.kc.shape[2]
                prev = merged_logical_ids[li]
                if prev is None:
                    assert num_frames_in_cache == 1
                    logical_ids[li] = torch.tensor(
                        [idx], device=cache_li.kc.device, dtype=torch.long
                    )
                else:
                    assert (
                        prev.numel() + 1 == num_frames_in_cache
                    ), f"layer {li}: expected T={prev.numel() + 1}, got {num_frames_in_cache}"
                    logical_ids[li] = torch.cat(
                        [prev, torch.tensor([idx], device=prev.device, dtype=torch.long)]
                    )
            if recent_mem > 0:
                for li, item in enumerate(raw_pkv):
                    if item is None:
                        continue
                    cache_li: Stable3RCache = item
                    frame_kc = cache_li.kc[:, :, -1:].detach().clone()
                    frame_vc = cache_li.vc[:, :, -1:].detach().clone()
                    frame_u = cache_li.u[:, :, -1:].detach().clone()
                    recent_buffers[li].append(
                        _DenseRecentEntry(logical_id=idx, kc=frame_kc, vc=frame_vc, u=frame_u)
                    )
                    if len(recent_buffers[li]) > recent_mem:
                        recent_buffers[li] = recent_buffers[li][-recent_mem:]
            if sharpness_override is not None:
                if len(sharpness_override) <= len(sharp_hist):
                    raise ValueError("sharpness_override must cover each incoming frame")
                sharp_hist.append(float(sharpness_override[len(sharp_hist)]))
            elif use_gray_sharpness:
                sharp_hist.append(default_sharpness_from_frame_gray(x[0, 0].detach().float()))
            else:
                sharp_hist.append(0.0)
            cp = pred["camera_poses"][0, 0].detach().float()
            pose_rows.append(pose_signature_from_camera_pose(cp).to(cp.device))
            pkv_three: List[Optional[Tuple[Any, ...]]] = []
            for li, item in enumerate(raw_pkv):
                if item is None:
                    pkv_three.append(None)
                    continue
                cache_li: Stable3RCache = item
                full_logical = logical_ids[li]
                strip_ids = recent_inserted_ids[li]
                if not strip_ids:
                    pkv_three.append(
                        (cache_li.kc, cache_li.vc, {"logical_frame_ids": full_logical})
                    )
                    u_stores[li] = cache_li.u
                    continue
                full_logical_list = full_logical.detach().cpu().tolist()
                keep_mask = torch.tensor(
                    [full_logical_list[p] not in strip_ids for p in range(len(full_logical_list))],
                    dtype=torch.bool,
                )
                keep_indices = torch.where(keep_mask)[0].to(
                    device=cache_li.kc.device, dtype=torch.long
                )
                exp = keep_indices.view(1, 1, -1, 1, 1).expand(
                    cache_li.kc.shape[0],
                    cache_li.kc.shape[1],
                    -1,
                    cache_li.kc.shape[3],
                    cache_li.kc.shape[4],
                )
                filt_kc = torch.gather(cache_li.kc, 2, exp)
                filt_vc = torch.gather(cache_li.vc, 2, exp)
                filt_u = torch.gather(cache_li.u, 2, exp)
                filt_logical = full_logical[keep_indices].contiguous()
                pkv_three.append((filt_kc, filt_vc, {"logical_frame_ids": filt_logical}))
                u_stores[li] = filt_u
            device_ = next((item.kc.device for item in raw_pkv if item is not None), x.device)
            sharp_t = torch.tensor(sharp_hist, device=device_, dtype=torch.float32)
            pose_t = torch.stack(pose_rows, dim=0).to(device=device_, dtype=torch.float32)
            compressed = compress_full_past_key_values(
                pkv_three,
                ferm_states,
                sparse_mem=sparse_mem,
                mid_mem=mid_mem,
                anchor_gap_G=anchor_gap_G,
                tau_phi=tau_phi,
                tau_nu=tau_nu,
                sharpness=sharp_t,
                pose_sig=pose_t,
                anchor_policy=anchor_policy,
                mid_policy=mid_policy,
            )
            assert compressed is not None
            for li, comp_item in enumerate(compressed):
                if comp_item is None:
                    past_key_values[li] = None
                    logical_ids[li] = None
                    u_stores[li] = None
                    qu_active_stores[li] = None
                    continue
                (new_kc, new_vc, new_meta) = (comp_item[0], comp_item[1], comp_item[2])
                new_logical = new_meta["logical_frame_ids"]
                pre_logical = pkv_three[li][2]["logical_frame_ids"]
                pre_u = u_stores[li]
                pre_lc = pre_logical.detach().cpu().tolist()
                pre_map = {pre_lc[p]: p for p in range(len(pre_lc))}
                new_lc = new_logical.detach().cpu().tolist()
                keep_pos = [pre_map[g] for g in new_lc]
                keep_idx = torch.tensor(keep_pos, device=pre_u.device, dtype=torch.long)
                exp = keep_idx.view(1, 1, -1, 1, 1).expand(
                    pre_u.shape[0], pre_u.shape[1], -1, pre_u.shape[3], pre_u.shape[4]
                )
                new_u = torch.gather(pre_u, 2, exp)
                raw_cache: Stable3RCache = raw_pkv[li]
                new_qu_active = raw_cache.qu_active
                compressed_frames = new_u.shape[2]
                max_active = min(self.lookahead_window, compressed_frames)
                if new_qu_active.shape[2] > max_active:
                    new_qu_active = new_qu_active[:, :, -max_active:]
                new_cache = Stable3RCache(
                    kc=new_kc.detach(),
                    vc=new_vc.detach(),
                    u=new_u.detach(),
                    qu_active=new_qu_active.detach(),
                )
                past_key_values[li] = new_cache
                logical_ids[li] = new_logical
                u_stores[li] = new_u.detach()
                qu_active_stores[li] = new_qu_active.detach()
            clean = {k: v for (k, v) in pred.items() if k != "past_key_values"}
            outputs.append(clean)
        if not return_stacked:
            return outputs
        assert len(outputs) > 0
        stacked: Dict[str, Any] = {}
        for k in outputs[0].keys():
            vals = [o[k] for o in outputs]
            stacked[k] = None if vals[0] is None else torch.cat(vals, dim=1)
        return stacked

    def _inference_stream_full(
        self, frames: List[torch.Tensor], return_stacked: bool = False
    ) -> Union[List[Dict[str, Any]], Dict[str, Any]]:
        past_key_values: List[Optional[Any]] = [None] * self.num_global_decoder_blocks
        outputs: List[Dict[str, Any]] = []
        for fr in frames:
            x = fr
            if x.dim() == 3:
                x = x.unsqueeze(0)
            x = x.unsqueeze(1)
            pred = self.forward(
                x,
                causal_global_attn=True,
                stream_use_cache=True,
                past_key_values=past_key_values,
            )
            past_key_values = pred["past_key_values"]
            clean = {
                k: v
                for (k, v) in pred.items()
                if k != "past_key_values"
            }
            outputs.append(clean)
        if not return_stacked:
            return outputs
        stacked: Dict[str, Any] = {}
        for k in outputs[0].keys():
            vals = [o[k] for o in outputs]
            stacked[k] = None if vals[0] is None else torch.cat(vals, dim=1)
        return stacked


@dataclass
class _DenseRecentEntry:
    logical_id: int
    kc: torch.Tensor
    vc: torch.Tensor
    u: torch.Tensor
