"""Forward kernel A: column-parallel D update.

D[:,T_j] += V^U_{T_p}^T @ sigmoid(Q^U_{T_j} @ K^U_{T_p}^T / sqrt(d))^T
Here T_p = T_{j + diag_offset} is the current query frame.

Each program processes one BLOCK_T token tile in the historical frame T_j.
"""

import triton
import triton.language as tl


@triton.heuristics({
    "EVEN_T": lambda args: args["frame_len"] % args["BLOCK_T"] == 0,
    "EVEN_HEADDIM": lambda args: args["headdim"] == args["BLOCK_HEADDIM"],
})
@triton.jit
def _fwd_d_update_kernel(
    QU, KU, VU, D_aux,
    softmax_scale,
    stride_qub, stride_quh, stride_qum,
    stride_kub, stride_kuh, stride_kun,
    stride_vub, stride_vuh, stride_vun,
    stride_db, stride_dh, stride_dd, stride_ds,
    nheads, frame_len, seqlen, headdim, diag_offset,
    BLOCK_T: tl.constexpr,
    BLOCK_HEADDIM: tl.constexpr,
    EVEN_T: tl.constexpr,
    EVEN_HEADDIM: tl.constexpr,
):
    """pid(0): tile index in the historical frame; pid(1): batch*nheads*num_blocks."""
    tile_idx = tl.program_id(0)
    off_combined = tl.program_id(1)
    num_frames = seqlen // frame_len
    num_blk = num_frames - diag_offset
    off_hb = off_combined // num_blk
    block_idx = off_combined % num_blk
    off_b = off_hb // nheads
    off_h = off_hb % nheads

    old_frame = block_idx
    prev_frame = block_idx + diag_offset
    old_start = old_frame * frame_len
    prev_start = prev_frame * frame_len

    offs_j = tile_idx * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_d = tl.arange(0, BLOCK_HEADDIM)
    safe_j = tl.where(offs_j < frame_len, offs_j, 0)

    if tile_idx * BLOCK_T >= frame_len:
        return

    # Load D[:,tile_j]: [BLOCK_HEADDIM, BLOCK_T].
    d_ptrs = (D_aux + off_b * stride_db + off_h * stride_dh
              + offs_d[:, None] * stride_dd
              + (old_start + safe_j)[None, :] * stride_ds)
    if EVEN_T:
        if EVEN_HEADDIM:
            d_acc = tl.load(d_ptrs).to(tl.float32)
        else:
            d_acc = tl.load(
                d_ptrs, mask=offs_d[:, None] < headdim, other=0.0
            ).to(tl.float32)
    else:
        if EVEN_HEADDIM:
            d_acc = tl.load(
                d_ptrs, mask=offs_j[None, :] < frame_len, other=0.0
            ).to(tl.float32)
        else:
            d_acc = tl.load(
                d_ptrs,
                mask=(offs_d[:, None] < headdim) & (offs_j[None, :] < frame_len),
                other=0.0,
            ).to(tl.float32)

    # Load Q^U_{tile_j}: [BLOCK_T, BLOCK_HEADDIM].
    qu_ptrs = (QU + off_b * stride_qub + off_h * stride_quh
               + (old_start + safe_j)[:, None] * stride_qum
               + offs_d[None, :])
    if EVEN_T:
        if EVEN_HEADDIM:
            qu = tl.load(qu_ptrs)
        else:
            qu = tl.load(qu_ptrs, mask=offs_d[None, :] < headdim, other=0.0)
    else:
        if EVEN_HEADDIM:
            qu = tl.load(qu_ptrs, mask=offs_j[:, None] < frame_len, other=0.0)
        else:
            qu = tl.load(
                qu_ptrs,
                mask=(offs_j[:, None] < frame_len) & (offs_d[None, :] < headdim),
                other=0.0,
            )

    # Iterate over all tiles in prev_frame.
    offs_p = tl.arange(0, BLOCK_T)
    for start_p in range(0, frame_len, BLOCK_T):
        curr_p = start_p + offs_p
        safe_p = tl.where(curr_p < frame_len, curr_p, 0)

        # Load K^U and V^U.
        ku_ptrs = (KU + off_b * stride_kub + off_h * stride_kuh
                   + (prev_start + safe_p)[:, None] * stride_kun
                   + offs_d[None, :])
        vu_ptrs = (VU + off_b * stride_vub + off_h * stride_vuh
                   + (prev_start + safe_p)[:, None] * stride_vun
                   + offs_d[None, :])
        if EVEN_T:
            if EVEN_HEADDIM:
                ku = tl.load(ku_ptrs)
                vu = tl.load(vu_ptrs)
            else:
                ku = tl.load(ku_ptrs, mask=offs_d[None, :] < headdim, other=0.0)
                vu = tl.load(vu_ptrs, mask=offs_d[None, :] < headdim, other=0.0)
        else:
            if EVEN_HEADDIM:
                ku = tl.load(ku_ptrs, mask=curr_p[:, None] < frame_len, other=0.0)
                vu = tl.load(vu_ptrs, mask=curr_p[:, None] < frame_len, other=0.0)
            else:
                ku = tl.load(
                    ku_ptrs,
                    mask=(curr_p[:, None] < frame_len) & (offs_d[None, :] < headdim),
                    other=0.0,
                )
                vu = tl.load(
                    vu_ptrs,
                    mask=(curr_p[:, None] < frame_len) & (offs_d[None, :] < headdim),
                    other=0.0,
                )

        # S = Q^U @ K^U^T * scale  [BLOCK_T, BLOCK_T]
        s = tl.dot(qu, tl.trans(ku)) * softmax_scale
        if not EVEN_T:
            s = tl.where(
                (offs_j[:, None] < frame_len) & (curr_p[None, :] < frame_len),
                s, -1e9,
            )
        g = tl.sigmoid(s)

        # D += V^U^T @ G^T  [BLOCK_HEADDIM, BLOCK_T]
        d_acc += tl.dot(tl.trans(vu).to(tl.float32), tl.trans(g))

    # Write D back to memory.
    d_out = d_acc.to(D_aux.dtype.element_ty)
    if EVEN_T:
        if EVEN_HEADDIM:
            tl.store(d_ptrs, d_out)
        else:
            tl.store(d_ptrs, d_out, mask=offs_d[:, None] < headdim)
    else:
        if EVEN_HEADDIM:
            tl.store(d_ptrs, d_out, mask=offs_j[None, :] < frame_len)
        else:
            tl.store(
                d_ptrs, d_out,
                mask=(offs_d[:, None] < headdim) & (offs_j[None, :] < frame_len),
            )
