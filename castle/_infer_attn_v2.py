"""Optimized inference kernel 2: attention (v2).

Each Qc token in the new frame attends to all L_total KV tokens:
  - Historical tokens (j < L_old): score = Sc - SiLU(Su), where Su = Qc @ U_j / √d.
  - New-frame tokens (j >= L_old): U_j = 0, score = Sc.

Optimizations:
  1. Read [0:seq_total] directly from preallocated buffers.
  2. Use the seq_old boundary to skip U loads for new-frame tokens.
  3. Half-precision tl.dot inputs use Tensor Cores / Matrix Cores.
  4. Pipelined prefetching with num_stages=2.
  5. Cross-platform NVIDIA / AMD support.

Layouts:
  Qc_new: (batch, T_new, nheads, headdim) — input layout
  Kc_buf: (batch, nheads, max_len, headdim) — preallocated; valid over [0:seq_total]
  Vc_buf: (batch, nheads, max_len, headdim) — preallocated; valid over [0:seq_total]
  U_buf:  (batch, nheads, headdim, max_len) — preallocated; valid over [0:seq_old]
"""

import triton
import triton.language as tl

from flash_attn.castle._utils import _silu


@triton.jit
def _infer_attn_v2_kernel(
    Qc_new, Kc_buf, Vc_buf, U_buf,
    Out, softmax_scale,
    # Qc_new strides: (batch, T_new, nheads, headdim)
    stride_qb, stride_qs, stride_qh, stride_qd,
    # Kc_buf strides: (batch, nheads, max_len, headdim)
    stride_kb, stride_kh, stride_ks, stride_kd,
    # Vc_buf strides: (batch, nheads, max_len, headdim)
    stride_vb, stride_vh, stride_vs, stride_vd,
    # U_buf strides: (batch, nheads, headdim, max_len)
    stride_ub, stride_uh, stride_ud, stride_us,
    # Out strides: (batch, T_new, nheads, headdim)
    stride_ob, stride_os, stride_oh, stride_od,
    nheads,
    seq_new: tl.constexpr,
    seq_total, seq_old,
    headdim: tl.constexpr,
    WIDEN_COMPACT_V: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_HEADDIM: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_HEADDIM: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_bh = tl.program_id(1)
    off_b = off_bh // nheads
    off_h = off_bh % nheads

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_HEADDIM)

    if start_m * BLOCK_M >= seq_new:
        return

    mask_m = offs_m < seq_new
    safe_m = tl.where(mask_m, offs_m, 0)

    # Load Qc_new[b, m, h, :]: [BLOCK_M, BLOCK_HEADDIM].
    qc_ptrs = (Qc_new
               + off_b * stride_qb + safe_m[:, None] * stride_qs
               + off_h * stride_qh + offs_d[None, :] * stride_qd)
    if EVEN_M:
        if EVEN_HEADDIM:
            qc = tl.load(qc_ptrs)
        else:
            qc = tl.load(qc_ptrs, mask=offs_d[None, :] < headdim, other=0.0)
    else:
        if EVEN_HEADDIM:
            qc = tl.load(qc_ptrs, mask=mask_m[:, None], other=0.0)
        else:
            qc = tl.load(qc_ptrs, mask=mask_m[:, None] & (offs_d[None, :] < headdim), other=0.0)

    # Standard FlashAttention online-softmax state with a linear denominator
    # in place of per-tile log-sum-exp evaluation.
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc_o = tl.zeros([BLOCK_M, BLOCK_HEADDIM], dtype=tl.float32)

    # ---- Part 1: historical tokens [0, seq_old), with U loads ----
    for start_n in tl.range(0, seq_old, BLOCK_N, num_stages=2):
        curr_n = start_n + offs_n
        mask_n = curr_n < seq_old
        safe_n = tl.where(mask_n, curr_n, 0)

        # Kc[b, h, n, :]
        kc_ptrs = (Kc_buf
                   + off_b * stride_kb + off_h * stride_kh
                   + safe_n[:, None] * stride_ks + offs_d[None, :] * stride_kd)
        if EVEN_HEADDIM:
            kc = tl.load(kc_ptrs, mask=mask_n[:, None], other=0.0)
        else:
            kc = tl.load(kc_ptrs, mask=mask_n[:, None] & (offs_d[None, :] < headdim), other=0.0)

        # S^C = Qc @ Kc^T * scale
        sc = tl.dot(qc, tl.trans(kc).to(qc.dtype)) * softmax_scale

        # U[b, h, :, n]: column-oriented storage.
        u_ptrs = (U_buf
                  + off_b * stride_ub + off_h * stride_uh
                  + offs_d[:, None] * stride_ud + safe_n[None, :] * stride_us)
        if EVEN_HEADDIM:
            u_tile = tl.load(u_ptrs, mask=mask_n[None, :], other=0.0)
        else:
            u_tile = tl.load(u_ptrs, mask=(offs_d[:, None] < headdim) & mask_n[None, :], other=0.0)

        # Su = Qc @ U * scale, qk = Sc - SiLU(Su)
        su = tl.dot(qc, u_tile.to(qc.dtype)) * softmax_scale
        qk = sc - _silu(su)

        # Mask out-of-range elements.
        qk = tl.where(mask_n[None, :], qk, float("-inf"))

        # online softmax
        m_ij = tl.maximum(tl.max(qk, 1), m_i)
        alpha = tl.exp(m_i - m_ij)
        p = tl.exp(qk - m_ij[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc_o = acc_o * alpha[:, None]

        # Vc[b, h, n, :]
        vc_ptrs = (Vc_buf
                   + off_b * stride_vb + off_h * stride_vh
                   + safe_n[:, None] * stride_vs + offs_d[None, :] * stride_vd)
        if EVEN_HEADDIM:
            vc = tl.load(vc_ptrs, mask=mask_n[:, None], other=0.0)
        else:
            vc = tl.load(vc_ptrs, mask=mask_n[:, None] & (offs_d[None, :] < headdim), other=0.0)

        if WIDEN_COMPACT_V:
            # Recreate the former BF16/FP16-source -> FP32-cache conversion
            # before entering the unchanged value dot expression.
            vc = vc.to(tl.float32)
        acc_o += tl.dot(p.to(vc.dtype), vc)
        m_i = m_ij

    # ---- Part 2: new-frame tokens [seq_old, seq_total), with U=0 ----
    for start_new in tl.static_range(0, seq_new, BLOCK_N):
        new_n = start_new + offs_n
        mask_n = new_n < seq_new
        safe_n = tl.where(mask_n, seq_old + new_n, seq_old)

        # Kc[b, h, n, :]
        kc_ptrs = (Kc_buf
                   + off_b * stride_kb + off_h * stride_kh
                   + safe_n[:, None] * stride_ks + offs_d[None, :] * stride_kd)
        if EVEN_HEADDIM:
            kc = tl.load(kc_ptrs, mask=mask_n[:, None], other=0.0)
        else:
            kc = tl.load(kc_ptrs, mask=mask_n[:, None] & (offs_d[None, :] < headdim), other=0.0)

        # Standard attention score (U=0).
        qk = tl.dot(qc, tl.trans(kc).to(qc.dtype)) * softmax_scale
        qk = tl.where(mask_n[None, :], qk, float("-inf"))

        # online softmax
        m_ij = tl.maximum(tl.max(qk, 1), m_i)
        alpha = tl.exp(m_i - m_ij)
        p = tl.exp(qk - m_ij[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc_o = acc_o * alpha[:, None]

        # Vc[b, h, n, :]
        vc_ptrs = (Vc_buf
                   + off_b * stride_vb + off_h * stride_vh
                   + safe_n[:, None] * stride_vs + offs_d[None, :] * stride_vd)
        if EVEN_HEADDIM:
            vc = tl.load(vc_ptrs, mask=mask_n[:, None], other=0.0)
        else:
            vc = tl.load(vc_ptrs, mask=mask_n[:, None] & (offs_d[None, :] < headdim), other=0.0)

        if WIDEN_COMPACT_V:
            vc = vc.to(tl.float32)
        acc_o += tl.dot(p.to(vc.dtype), vc)
        m_i = m_ij

    # Final normalization.
    acc_o = acc_o / l_i[:, None]

    # Write Out[b, m, h, :].
    out_ptrs = (Out
                + off_b * stride_ob + safe_m[:, None] * stride_os
                + off_h * stride_oh + offs_d[None, :] * stride_od)
    if EVEN_M:
        if EVEN_HEADDIM:
            tl.store(out_ptrs, acc_o)
        else:
            tl.store(out_ptrs, acc_o, mask=offs_d[None, :] < headdim)
    else:
        if EVEN_HEADDIM:
            tl.store(out_ptrs, acc_o, mask=mask_m[:, None])
        else:
            tl.store(out_ptrs, acc_o, mask=mask_m[:, None] & (offs_d[None, :] < headdim))
