"""Forward kernel B: row-parallel attention with S^U and online softmax.

Diagonal blocks: S^U=0, using standard FlashAttention.
Off-diagonal blocks: S^U = Q^C @ D * scale, A = S^C*scale - SiLU(S^U).
  D already includes all p=j+1..i contributions from kernel A.

Each program processes one BLOCK_M query-frame tile over all BLOCK_N KV-frame tiles.
"""

import triton
import triton.language as tl

from flash_attn.castle._utils import _silu


@triton.heuristics({
    "EVEN_M": lambda args: args["frame_len"] % args["BLOCK_M"] == 0,
    "EVEN_N": lambda args: args["frame_len"] % args["BLOCK_N"] == 0,
    "EVEN_HEADDIM": lambda args: args["headdim"] == args["BLOCK_HEADDIM"],
})
@triton.jit
def _fwd_attn_kernel(
    QC, KC, VC, D_aux,
    Out, Lse, TMP,
    softmax_scale,
    stride_qcb, stride_qch, stride_qcm,
    stride_kcb, stride_kch, stride_kcn,
    stride_vcb, stride_vch, stride_vcn,
    stride_db, stride_dh, stride_dd, stride_ds,
    stride_ob, stride_oh, stride_om,
    nheads, frame_len, seqlen, seqlen_q_rounded, headdim, diag_offset,
    IS_DIAG: tl.constexpr,
    IS_FIRST_DIAG: tl.constexpr,
    BLOCK_HEADDIM: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_HEADDIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """pid(0): tile index in the query frame; pid(1): batch*nheads*num_blocks."""
    start_m = tl.program_id(0)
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

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_HEADDIM)
    safe_m = tl.where(offs_m < frame_len, offs_m, 0)

    # Q^C, K^C and V^C pointers.
    qc_ptrs = (QC + off_b * stride_qcb + off_h * stride_qch
               + (q_start + safe_m)[:, None] * stride_qcm + offs_d[None, :])
    kc_ptrs = (KC + off_b * stride_kcb + off_h * stride_kch
               + kv_start * stride_kcn + offs_d[None, :])
    vc_ptrs = (VC + off_b * stride_vcb + off_h * stride_vch
               + kv_start * stride_vcn + offs_d[None, :])
    t_ptrs = TMP + off_hb * seqlen_q_rounded + q_start + safe_m

    # Initialize online softmax.
    if IS_FIRST_DIAG:
        lse_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
        m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
        acc_o = tl.zeros([BLOCK_M, BLOCK_HEADDIM], dtype=tl.float32)
    else:
        lse_ptrs = Lse + off_hb * seqlen_q_rounded + q_start + safe_m
        if EVEN_M:
            lse_i = tl.load(lse_ptrs)
        else:
            lse_i = tl.load(lse_ptrs, mask=offs_m < frame_len, other=float("-inf"))
        m_i = lse_i
        out_ptrs = (Out + off_b * stride_ob + off_h * stride_oh
                    + (q_start + safe_m)[:, None] * stride_om + offs_d[None, :])
        if EVEN_M:
            if EVEN_HEADDIM:
                acc_o = tl.load(out_ptrs).to(tl.float32)
            else:
                acc_o = tl.load(out_ptrs, mask=offs_d[None, :] < headdim, other=0.0).to(tl.float32)
        else:
            if EVEN_HEADDIM:
                acc_o = tl.load(out_ptrs, mask=offs_m[:, None] < frame_len, other=0.0).to(tl.float32)
            else:
                acc_o = tl.load(
                    out_ptrs,
                    mask=(offs_m[:, None] < frame_len) & (offs_d[None, :] < headdim),
                    other=0.0,
                ).to(tl.float32)

    # Load a Q^C tile: [BLOCK_M, BLOCK_HEADDIM].
    if EVEN_M & EVEN_N:
        if EVEN_HEADDIM:
            qc = tl.load(qc_ptrs)
        else:
            qc = tl.load(qc_ptrs, mask=offs_d[None, :] < headdim, other=0.0)
    else:
        if EVEN_HEADDIM:
            qc = tl.load(qc_ptrs, mask=offs_m[:, None] < frame_len, other=0.0)
        else:
            qc = tl.load(
                qc_ptrs,
                mask=(offs_m[:, None] < frame_len) & (offs_d[None, :] < headdim),
                other=0.0,
            )

    # Iterate over all BLOCK_N tiles in the KV frame.
    for start_n in range(0, frame_len, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        curr_n = start_n + offs_n
        safe_curr_n = tl.where(curr_n < frame_len, curr_n, 0)

        # Load a K^C tile: [BLOCK_N, BLOCK_HEADDIM].
        kc_tile_ptrs = kc_ptrs + (safe_curr_n[:, None]) * stride_kcn
        if EVEN_N & EVEN_M:
            if EVEN_HEADDIM:
                kc = tl.load(kc_tile_ptrs)
            else:
                kc = tl.load(kc_tile_ptrs, mask=offs_d[None, :] < headdim, other=0.0)
        else:
            if EVEN_HEADDIM:
                kc = tl.load(kc_tile_ptrs, mask=curr_n[:, None] < frame_len, other=0.0)
            else:
                kc = tl.load(
                    kc_tile_ptrs,
                    mask=(curr_n[:, None] < frame_len) & (offs_d[None, :] < headdim),
                    other=0.0,
                )

        # S^C = Q^C @ K^C^T  [BLOCK_M, BLOCK_N]
        sc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        sc += tl.dot(qc, tl.trans(kc))

        # Compute S^U.
        if IS_DIAG:
            su = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        else:
            # D includes all p=j+1..i contributions: S^U = Q^C @ D * scale.
            d_tile_ptrs = (
                D_aux + off_b * stride_db + off_h * stride_dh
                + offs_d[:, None] * stride_dd
                + (kv_start + safe_curr_n)[None, :] * stride_ds
            )
            if EVEN_N:
                if EVEN_HEADDIM:
                    d_tile = tl.load(d_tile_ptrs)
                else:
                    d_tile = tl.load(d_tile_ptrs, mask=offs_d[:, None] < headdim, other=0.0)
            else:
                if EVEN_HEADDIM:
                    d_tile = tl.load(d_tile_ptrs, mask=curr_n[None, :] < frame_len, other=0.0)
                else:
                    d_tile = tl.load(
                        d_tile_ptrs,
                        mask=(offs_d[:, None] < headdim) & (curr_n[None, :] < frame_len),
                        other=0.0,
                    )
            su = tl.dot(qc, d_tile.to(qc.dtype)) * softmax_scale

        # A = S^C * scale - SiLU(S^U)
        qk = sc * softmax_scale - _silu(su)
        if not EVEN_N:
            qk += tl.where(curr_n[None, :] < frame_len, 0, float("-inf"))

        # Update online softmax.
        m_ij = tl.maximum(tl.max(qk, 1), lse_i)
        p = tl.exp(qk - m_ij[:, None])
        l_ij = tl.sum(p, 1)
        acc_o_scale = tl.exp(m_i - m_ij)
        tl.store(t_ptrs, acc_o_scale)
        acc_o_scale = tl.load(t_ptrs)
        acc_o = acc_o * acc_o_scale[:, None]

        # Load a V^C tile.
        vc_tile_ptrs = vc_ptrs + (safe_curr_n[:, None]) * stride_vcn
        if EVEN_N & EVEN_M:
            if EVEN_HEADDIM:
                vc = tl.load(vc_tile_ptrs)
            else:
                vc = tl.load(vc_tile_ptrs, mask=offs_d[None, :] < headdim, other=0.0)
        else:
            if EVEN_HEADDIM:
                vc = tl.load(vc_tile_ptrs, mask=curr_n[:, None] < frame_len, other=0.0)
            else:
                vc = tl.load(
                    vc_tile_ptrs,
                    mask=(curr_n[:, None] < frame_len) & (offs_d[None, :] < headdim),
                    other=0.0,
                )
        p = p.to(vc.dtype)
        acc_o += tl.dot(p, vc)
        m_i = m_ij
        l_i_new = tl.exp(lse_i - m_ij) + l_ij
        lse_i = m_ij + tl.log(l_i_new)

    # Normalize and write the output.
    o_scale = tl.exp(m_i - lse_i)
    tl.store(t_ptrs, o_scale)
    o_scale = tl.load(t_ptrs)
    acc_o = acc_o * o_scale[:, None]

    lse_ptrs = Lse + off_hb * seqlen_q_rounded + q_start + safe_m
    if EVEN_M:
        tl.store(lse_ptrs, lse_i)
    else:
        tl.store(lse_ptrs, lse_i, mask=offs_m < frame_len)

    out_ptrs = (Out + off_b * stride_ob + off_h * stride_oh
                + (q_start + safe_m)[:, None] * stride_om + offs_d[None, :])
    if EVEN_M:
        if EVEN_HEADDIM:
            tl.store(out_ptrs, acc_o)
        else:
            tl.store(out_ptrs, acc_o, mask=offs_d[None, :] < headdim)
    else:
        if EVEN_HEADDIM:
            tl.store(out_ptrs, acc_o, mask=offs_m[:, None] < frame_len)
        else:
            tl.store(
                out_ptrs, acc_o,
                mask=(offs_m[:, None] < frame_len) & (offs_d[None, :] < headdim),
            )
