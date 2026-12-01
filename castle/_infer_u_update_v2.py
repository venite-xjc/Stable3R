"""Optimized inference kernel 1: U update (v2).

For each historical token s (s < L_old), accumulate all new-frame contributions:
  U_s += Σ_{t ∈ new_frame} σ(Qu_s · Ku_t / √d) · Vu_t

Optimizations:
  1. Half-precision tl.dot inputs use Tensor Cores / Matrix Cores.
  2. Pipelined prefetching with num_stages=2 hides global-memory latency.
  3. Portable settings support NVIDIA / AMD backends.

Preallocated cache layouts:
  Qu_cache: (batch, nheads, qu_capacity, headdim) — circular buffer
  U_cache:  (batch, nheads, headdim, max_len) — contiguous column-oriented storage
  Ku_new:   (batch, T_new, nheads, headdim)   — input layout
  Vu_new:   (batch, T_new, nheads, headdim)
"""

import triton
import triton.language as tl


@triton.jit
def _infer_u_update_v2_kernel(
    Qu_cache, U_cache, Ku_new, Vu_new,
    softmax_scale,
    stride_qub, stride_quh, stride_qus, stride_qud,
    stride_ub, stride_uh, stride_ud, stride_us,
    stride_kb, stride_ks, stride_kh, stride_kd,
    stride_vb, stride_vs, stride_vh, stride_vd,
    nheads, seq_old,
    seq_new: tl.constexpr,
    headdim: tl.constexpr,
    qu_ring_start, qu_ring_capacity,
    WIDEN_COMPACT_QU: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_HEADDIM: tl.constexpr,
    EVEN_T: tl.constexpr,
    EVEN_HEADDIM: tl.constexpr,
):
    tile_idx = tl.program_id(0)
    off_bh = tl.program_id(1)
    off_b = off_bh // nheads
    off_h = off_bh % nheads

    offs_s = tile_idx * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_d = tl.arange(0, BLOCK_HEADDIM)

    if tile_idx * BLOCK_T >= seq_old:
        return

    mask_s = offs_s < seq_old
    safe_s = tl.where(mask_s, offs_s, 0)
    qu_phys_s = qu_ring_start + safe_s
    qu_phys_s = tl.where(
        qu_phys_s >= qu_ring_capacity,
        qu_phys_s - qu_ring_capacity,
        qu_phys_s,
    )

    # Load a logically contiguous Qu tile with circular addressing: [BLOCK_T, BLOCK_HEADDIM].
    qu_ptrs = (Qu_cache
               + off_b * stride_qub + off_h * stride_quh
               + qu_phys_s[:, None] * stride_qus + offs_d[None, :] * stride_qud)
    if EVEN_T:
        if EVEN_HEADDIM:
            qu = tl.load(qu_ptrs)
        else:
            qu = tl.load(qu_ptrs, mask=offs_d[None, :] < headdim, other=0.0)
    else:
        if EVEN_HEADDIM:
            qu = tl.load(qu_ptrs, mask=mask_s[:, None], other=0.0)
        else:
            qu = tl.load(qu_ptrs, mask=mask_s[:, None] & (offs_d[None, :] < headdim), other=0.0)
    if WIDEN_COMPACT_QU:
        # The projected Qu values were BF16/FP16 before the former FP32 cache
        # widened them. Recreate that storage conversion immediately after
        # load, then leave the original dot expression unchanged.
        qu = qu.to(tl.float32)

    # Load U_cache[b, h, :, tile_s]: [BLOCK_HEADDIM, BLOCK_T].
    u_ptrs = (U_cache
              + off_b * stride_ub + off_h * stride_uh
              + offs_d[:, None] * stride_ud + safe_s[None, :] * stride_us)
    if EVEN_T:
        if EVEN_HEADDIM:
            u_acc = tl.load(u_ptrs).to(tl.float32)
        else:
            u_acc = tl.load(u_ptrs, mask=offs_d[:, None] < headdim, other=0.0).to(tl.float32)
    else:
        if EVEN_HEADDIM:
            u_acc = tl.load(u_ptrs, mask=mask_s[None, :], other=0.0).to(tl.float32)
        else:
            u_acc = tl.load(u_ptrs, mask=(offs_d[:, None] < headdim) & mask_s[None, :], other=0.0).to(tl.float32)

    # Iterate over new-frame tokens.
    offs_t = tl.arange(0, BLOCK_T)
    for start_t in tl.range(0, seq_new, BLOCK_T, num_stages=2):
        curr_t = start_t + offs_t
        mask_t = curr_t < seq_new
        safe_t = tl.where(mask_t, curr_t, 0)

        # Load Ku_new[b, t, h, :]: [BLOCK_T, BLOCK_HEADDIM].
        ku_ptrs = (Ku_new
                   + off_b * stride_kb + safe_t[:, None] * stride_ks
                   + off_h * stride_kh + offs_d[None, :] * stride_kd)
        if EVEN_HEADDIM:
            ku = tl.load(ku_ptrs, mask=mask_t[:, None], other=0.0)
        else:
            ku = tl.load(ku_ptrs, mask=mask_t[:, None] & (offs_d[None, :] < headdim), other=0.0)

        # Load Vu_new[b, t, h, :]: [BLOCK_T, BLOCK_HEADDIM].
        vu_ptrs = (Vu_new
                   + off_b * stride_vb + safe_t[:, None] * stride_vs
                   + off_h * stride_vh + offs_d[None, :] * stride_vd)
        if EVEN_HEADDIM:
            vu = tl.load(vu_ptrs, mask=mask_t[:, None], other=0.0)
        else:
            vu = tl.load(vu_ptrs, mask=mask_t[:, None] & (offs_d[None, :] < headdim), other=0.0)

        # G = σ(Qu @ Ku^T * scale) — [BLOCK_T, BLOCK_T]
        gate = tl.dot(qu, tl.trans(ku).to(qu.dtype)) * softmax_scale
        if not EVEN_T:
            gate = tl.where(mask_s[:, None], gate, -1e9)
        gate = tl.where(mask_t[None, :], gate, -1e9)
        gate = tl.sigmoid(gate)

        # U += Vu^T @ G^T with FP16 Tensor Core inputs and FP32 accumulation.
        # FP16 preserves Vu's original BF16 mantissa precision and retains more
        # significant bits in the sigmoid gate than BF16.
        u_acc += tl.dot(
            tl.trans(vu).to(tl.float16),
            tl.trans(gate).to(tl.float16),
        )

    # Write U_cache back to memory.
    u_out = u_acc.to(U_cache.dtype.element_ty)
    if EVEN_T:
        if EVEN_HEADDIM:
            tl.store(u_ptrs, u_out)
        else:
            tl.store(u_ptrs, u_out, mask=offs_d[:, None] < headdim)
    else:
        if EVEN_HEADDIM:
            tl.store(u_ptrs, u_out, mask=mask_s[None, :])
        else:
            tl.store(u_ptrs, u_out, mask=(offs_d[:, None] < headdim) & mask_s[None, :])
