"""Backward kernel B: KV-parallel attention gradients over query tiles.

Compute dV^C and dK^C with local accumulation followed by atomic_add.
Compute dQ^C with atomic_add.
Compute dD with atomic_add for off-diagonal blocks.
  D already includes all p=j+1..i contributions from forward kernel A.
"""

import triton
import triton.language as tl

from flash_attn.castle._utils import _silu, _silu_grad


@triton.heuristics({
    "EVEN_M": lambda args: args["frame_len"] % args["BLOCK_M"] == 0,
    "EVEN_N": lambda args: args["frame_len"] % args["BLOCK_N"] == 0,
    "EVEN_HEADDIM": lambda args: args["headdim"] == args["BLOCK_HEADDIM"],
})
@triton.jit
def _bwd_attn_kernel(
    QC, KC, VC, D_aux,
    DO, DQC, DKC, DVC,
    DD_aux,             # dD [batch, nheads, headdim, seqlen] float32
    LSE, Delta_buf,
    softmax_scale,
    stride_qcb, stride_qch, stride_qcm,
    stride_kcb, stride_kch, stride_kcn,
    stride_vcb, stride_vch, stride_vcn,
    stride_db, stride_dh, stride_dd, stride_ds,
    stride_dob, stride_doh, stride_dom,
    stride_dqcb, stride_dqch, stride_dqcm,
    stride_dkcb, stride_dkch, stride_dkcn,
    stride_dvcb, stride_dvch, stride_dvcn,
    stride_ddb, stride_ddh, stride_ddd, stride_dds,
    nheads, frame_len, seqlen, seqlen_q_rounded, headdim, diag_offset,
    IS_DIAG: tl.constexpr,
    BLOCK_HEADDIM: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_HEADDIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """pid(0): tile index in the KV frame; pid(1): batch*nheads*num_blocks."""
    start_n = tl.program_id(0)
    off_combined = tl.program_id(1)
    num_frames = seqlen // frame_len
    num_blk = num_frames - diag_offset
    off_hb = off_combined // num_blk
    block_idx = off_combined % num_blk
    off_b = off_hb // nheads
    off_h = off_hb % nheads

    q_frame = block_idx + diag_offset
    kv_frame = block_idx
    q_start = q_frame * frame_len
    kv_start = kv_frame * frame_len

    kv_block_start = start_n * BLOCK_N
    offs_n = kv_block_start + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_HEADDIM)
    safe_n = tl.where(offs_n < frame_len, offs_n, 0)

    # Base addresses.
    QC_base = QC + off_b * stride_qcb + off_h * stride_qch
    KC_base = KC + off_b * stride_kcb + off_h * stride_kch
    VC_base = VC + off_b * stride_vcb + off_h * stride_vch
    DO_base = DO + off_b * stride_dob + off_h * stride_doh
    DQC_base = DQC + off_b * stride_dqcb + off_h * stride_dqch
    DKC_base = DKC + off_b * stride_dkcb + off_h * stride_dkch
    DVC_base = DVC + off_b * stride_dvcb + off_h * stride_dvch
    LSE_base = LSE + off_hb * seqlen_q_rounded
    Delta_base = Delta_buf + off_hb * seqlen_q_rounded

    # Gradient accumulators.
    dvc_acc = tl.zeros([BLOCK_N, BLOCK_HEADDIM], dtype=tl.float32)
    dkc_acc = tl.zeros([BLOCK_N, BLOCK_HEADDIM], dtype=tl.float32)
    dd_acc = tl.zeros([BLOCK_HEADDIM, BLOCK_N], dtype=tl.float32)

    # Return early when the KV tile lies entirely outside the frame.
    if kv_block_start >= frame_len:
        dvc_ptrs = DVC_base + (kv_start + safe_n)[:, None] * stride_dvcn + offs_d[None, :]
        dkc_ptrs = DKC_base + (kv_start + safe_n)[:, None] * stride_dkcn + offs_d[None, :]
        if EVEN_HEADDIM:
            tl.atomic_add(dvc_ptrs, dvc_acc, mask=offs_n[:, None] < frame_len)
            tl.atomic_add(dkc_ptrs, dkc_acc, mask=offs_n[:, None] < frame_len)
        else:
            tl.atomic_add(dvc_ptrs, dvc_acc, mask=(offs_n[:, None] < frame_len) & (offs_d[None, :] < headdim))
            tl.atomic_add(dkc_ptrs, dkc_acc, mask=(offs_n[:, None] < frame_len) & (offs_d[None, :] < headdim))
        return

    # Load K^C and V^C into SRAM.
    kc_ptrs = KC_base + (kv_start + safe_n)[:, None] * stride_kcn + offs_d[None, :]
    vc_ptrs = VC_base + (kv_start + safe_n)[:, None] * stride_vcn + offs_d[None, :]
    if EVEN_N:
        if EVEN_HEADDIM:
            kc = tl.load(kc_ptrs)
            vc = tl.load(vc_ptrs)
        else:
            kc = tl.load(kc_ptrs, mask=offs_d[None, :] < headdim, other=0.0)
            vc = tl.load(vc_ptrs, mask=offs_d[None, :] < headdim, other=0.0)
    else:
        if EVEN_HEADDIM:
            kc = tl.load(kc_ptrs, mask=offs_n[:, None] < frame_len, other=0.0)
            vc = tl.load(vc_ptrs, mask=offs_n[:, None] < frame_len, other=0.0)
        else:
            kc = tl.load(kc_ptrs, mask=(offs_n[:, None] < frame_len) & (offs_d[None, :] < headdim), other=0.0)
            vc = tl.load(vc_ptrs, mask=(offs_n[:, None] < frame_len) & (offs_d[None, :] < headdim), other=0.0)

    # Off-diagonal blocks: preload the D tile and Q^U_{kv tile}.
    if not IS_DIAG:
        d_tile_ptrs = (D_aux + off_b * stride_db + off_h * stride_dh
                       + offs_d[:, None] * stride_dd + (kv_start + safe_n)[None, :] * stride_ds)
        if EVEN_N:
            if EVEN_HEADDIM:
                d_tile = tl.load(d_tile_ptrs)
            else:
                d_tile = tl.load(d_tile_ptrs, mask=offs_d[:, None] < headdim, other=0.0)
        else:
            if EVEN_HEADDIM:
                d_tile = tl.load(d_tile_ptrs, mask=offs_n[None, :] < frame_len, other=0.0)
            else:
                d_tile = tl.load(d_tile_ptrs, mask=(offs_d[:, None] < headdim) & (offs_n[None, :] < frame_len), other=0.0)



    # Iterate over all BLOCK_M tiles in the query frame.
    offs_m = tl.arange(0, BLOCK_M)
    num_block_m = tl.cdiv(frame_len, BLOCK_M)
    for block_m_idx in range(0, num_block_m):
        start_m = block_m_idx * BLOCK_M
        offs_m_curr = start_m + offs_m
        safe_m = tl.where(offs_m_curr < frame_len, offs_m_curr, 0)

        # Load a Q^C tile.
        qc_ptrs = QC_base + (q_start + safe_m)[:, None] * stride_qcm + offs_d[None, :]
        if EVEN_M & EVEN_HEADDIM:
            qc = tl.load(qc_ptrs)
        else:
            if EVEN_HEADDIM:
                qc = tl.load(qc_ptrs, mask=offs_m_curr[:, None] < frame_len, other=0.0)
            else:
                qc = tl.load(qc_ptrs, mask=(offs_m_curr[:, None] < frame_len) & (offs_d[None, :] < headdim), other=0.0)

        # Recompute S^C and S^U.
        sc = tl.dot(qc, tl.trans(kc))  # [M, N]
        if IS_DIAG:
            su = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        else:
            su = tl.dot(qc, d_tile.to(qc.dtype)) * softmax_scale

        qk = sc * softmax_scale - _silu(su)
        if not EVEN_N:
            qk = tl.where(offs_n[None, :] < frame_len, qk, float("-inf"))

        # P = exp(A - LSE)
        if EVEN_M:
            lse_i = tl.load(LSE_base + q_start + safe_m)
        else:
            lse_i = tl.load(LSE_base + q_start + safe_m, mask=offs_m_curr < frame_len, other=float("inf"))
        p = tl.exp(qk - lse_i[:, None])

        # dV^C += P^T @ dO
        do_ptrs = DO_base + (q_start + safe_m)[:, None] * stride_dom + offs_d[None, :]
        if EVEN_M & EVEN_HEADDIM:
            do = tl.load(do_ptrs)
        else:
            do = tl.load(do_ptrs, mask=(offs_m_curr[:, None] < frame_len) & (offs_d[None, :] < headdim), other=0.0)
        dvc_acc += tl.dot(tl.trans(p.to(do.dtype)), do)

        # dP = dO @ V^C^T,  dA = P * (dP - Delta)
        dp = tl.dot(do, tl.trans(vc))
        if EVEN_M:
            Di = tl.load(Delta_base + q_start + safe_m)
        else:
            Di = tl.load(Delta_base + q_start + safe_m, mask=offs_m_curr < frame_len, other=0.0)
        da = p * (dp - Di[:, None])  # [M, N]

        # dS^C = dA,  dS^U = -SiLU'(S^U) * dA
        dsc = da
        dsu = -_silu_grad(su) * da

        # dK^C += dS^C^T @ Q^C * scale
        dkc_acc += tl.dot(tl.trans(dsc.to(qc.dtype)), qc) * softmax_scale

        # dQ^C += dS^C @ K^C * scale (atomic)
        dqc_ptrs = DQC_base + (q_start + safe_m)[:, None] * stride_dqcm + offs_d[None, :]
        dqc = tl.dot(dsc.to(kc.dtype), kc) * softmax_scale
        if EVEN_M & EVEN_HEADDIM:
            tl.atomic_add(dqc_ptrs, dqc)
        else:
            if EVEN_HEADDIM:
                tl.atomic_add(dqc_ptrs, dqc, mask=offs_m_curr[:, None] < frame_len)
            else:
                tl.atomic_add(dqc_ptrs, dqc, mask=(offs_m_curr[:, None] < frame_len) & (offs_d[None, :] < headdim))

        if not IS_DIAG:
            # --- Backward pass through the D term ---
            # S^U_d = Q^C @ D * scale
            # dQ^C += dS^U @ D^T * scale (atomic addition to the same dqc_ptrs).
            dqc_su_d = tl.dot(dsu, tl.trans(d_tile)).to(tl.float32) * softmax_scale
            if EVEN_M & EVEN_HEADDIM:
                tl.atomic_add(dqc_ptrs, dqc_su_d)
            else:
                if EVEN_HEADDIM:
                    tl.atomic_add(dqc_ptrs, dqc_su_d, mask=offs_m_curr[:, None] < frame_len)
                else:
                    tl.atomic_add(dqc_ptrs, dqc_su_d, mask=(offs_m_curr[:, None] < frame_len) & (offs_d[None, :] < headdim))

            # dD += Q^C^T @ dS^U * scale  [BLOCK_HEADDIM, BLOCK_N]
            dd_acc += tl.dot(tl.trans(qc), dsu.to(qc.dtype)) * softmax_scale



    # Write dV^C and dK^C with atomic additions.
    dvc_ptrs = DVC_base + (kv_start + safe_n)[:, None] * stride_dvcn + offs_d[None, :]
    dkc_ptrs = DKC_base + (kv_start + safe_n)[:, None] * stride_dkcn + offs_d[None, :]
    if EVEN_N:
        if EVEN_HEADDIM:
            tl.atomic_add(dvc_ptrs, dvc_acc)
            tl.atomic_add(dkc_ptrs, dkc_acc)
        else:
            tl.atomic_add(dvc_ptrs, dvc_acc, mask=offs_d[None, :] < headdim)
            tl.atomic_add(dkc_ptrs, dkc_acc, mask=offs_d[None, :] < headdim)
    else:
        if EVEN_HEADDIM:
            tl.atomic_add(dvc_ptrs, dvc_acc, mask=offs_n[:, None] < frame_len)
            tl.atomic_add(dkc_ptrs, dkc_acc, mask=offs_n[:, None] < frame_len)
        else:
            tl.atomic_add(dvc_ptrs, dvc_acc, mask=(offs_n[:, None] < frame_len) & (offs_d[None, :] < headdim))
            tl.atomic_add(dkc_ptrs, dkc_acc, mask=(offs_n[:, None] < frame_len) & (offs_d[None, :] < headdim))

    # Write dD with atomic additions for off-diagonal blocks.
    if not IS_DIAG:
        dd_ptrs = (DD_aux + off_b * stride_ddb + off_h * stride_ddh
                   + offs_d[:, None] * stride_ddd + (kv_start + safe_n)[None, :] * stride_dds)
        if EVEN_N:
            if EVEN_HEADDIM:
                tl.atomic_add(dd_ptrs, dd_acc)
            else:
                tl.atomic_add(dd_ptrs, dd_acc, mask=offs_d[:, None] < headdim)
        else:
            if EVEN_HEADDIM:
                tl.atomic_add(dd_ptrs, dd_acc, mask=offs_n[None, :] < frame_len)
            else:
                tl.atomic_add(dd_ptrs, dd_acc, mask=(offs_d[:, None] < headdim) & (offs_n[None, :] < frame_len))
