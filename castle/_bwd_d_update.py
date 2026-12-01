"""Backward kernel A: column-parallel gradients for the D update.

Given dD accumulated by _bwd_attn_kernel, compute dQ^U, dK^U and dV^U
from the D-update backward pass. Restore D^{(k-1)} by subtracting the
current offset's contribution.

Forward: D[:,T_j] += V^U_{T_p}^T @ sigmoid(Q^U_{T_j} @ K^U_{T_p}^T / sqrt(d))^T
Backward:
  dD_old = dD (pass-through)
  dV^U_{T_p} += (dD @ G)^T    where G = sigmoid(S)
  dG = (V^U @ dD)^T           → [T_j, T_p]
  dS = dG * G * (1 - G)
  dQ^U_{T_j} += dS @ K^U / sqrt(d)
  dK^U_{T_p} += dS^T @ Q^U / sqrt(d)
  D^{(k-1)} = D^{(k)} - V^U^T @ G^T  (restoration)
"""

import triton
import triton.language as tl


@triton.heuristics({
    "EVEN_T": lambda args: args["frame_len"] % args["BLOCK_T"] == 0,
    "EVEN_HEADDIM": lambda args: args["headdim"] == args["BLOCK_HEADDIM"],
})
@triton.jit
def _bwd_d_update_kernel(
    QU, KU, VU,
    D_aux,              # D state, restored in place to D^{(k-1)}
    DD_aux,             # dD [batch, nheads, headdim, seqlen], float32 input/pass-through
    DQU, DKU, DVU,      # Gradient accumulation buffers (float32, atomic_add)
    softmax_scale,
    stride_qub, stride_quh, stride_qum,
    stride_kub, stride_kuh, stride_kun,
    stride_vub, stride_vuh, stride_vun,
    stride_db, stride_dh, stride_dd, stride_ds,
    stride_ddb, stride_ddh, stride_ddd, stride_dds,
    stride_dqub, stride_dquh, stride_dqum,
    stride_dkub, stride_dkuh, stride_dkun,
    stride_dvub, stride_dvuh, stride_dvun,
    nheads, frame_len, seqlen, headdim, diag_offset,
    BLOCK_T: tl.constexpr,
    BLOCK_HEADDIM: tl.constexpr,
    EVEN_T: tl.constexpr,
    EVEN_HEADDIM: tl.constexpr,
):
    """pid(0): tile index in the historical frame; pid(1): batch*nheads*num_blocks.
    Column-parallel layout mirrors the forward D-update kernel.
    """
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

    # Load dD[:,tile_j]: [BLOCK_HEADDIM, BLOCK_T].
    dd_ptrs = (DD_aux + off_b * stride_ddb + off_h * stride_ddh
               + offs_d[:, None] * stride_ddd
               + (old_start + safe_j)[None, :] * stride_dds)
    if EVEN_T:
        if EVEN_HEADDIM:
            dd_val = tl.load(dd_ptrs)
        else:
            dd_val = tl.load(dd_ptrs, mask=offs_d[:, None] < headdim, other=0.0)
    else:
        if EVEN_HEADDIM:
            dd_val = tl.load(dd_ptrs, mask=offs_j[None, :] < frame_len, other=0.0)
        else:
            dd_val = tl.load(
                dd_ptrs,
                mask=(offs_d[:, None] < headdim) & (offs_j[None, :] < frame_len),
                other=0.0,
            )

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

    # Accumulate dQ^U locally before the final atomic_add.
    dqu_acc = tl.zeros([BLOCK_T, BLOCK_HEADDIM], dtype=tl.float32)

    # Iterate over prev_frame tiles to compute gradients and restore D.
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

        # Recompute the forward intermediates S and G.
        s = tl.dot(qu, tl.trans(ku)) * softmax_scale  # [BLOCK_T, BLOCK_T]
        if not EVEN_T:
            s = tl.where(
                (offs_j[:, None] < frame_len) & (curr_p[None, :] < frame_len),
                s, -1e9,
            )
        g = tl.sigmoid(s)  # [BLOCK_T, BLOCK_T]

        # --- Backward pass ---
        # dV^U_{T_p} += (dD @ G)^T = G^T @ dD^T
        # dD: [BLOCK_HEADDIM, BLOCK_T],  G: [BLOCK_T, BLOCK_T]
        # d(V^U^T) = dD @ G → [D, T_j] @ [T_j, T_p] = [D, T_p]
        # dV^U = (dD @ G)^T → [T_p, D]
        # dD shape [BLOCK_HEADDIM, BLOCK_T(j)]
        # d(V^U^T) = dD @ (G^T)^T = dD @ G  → [D, T_j] @ [T_j, T_p] = [D, T_p]
        d_vu_t = tl.dot(dd_val.to(tl.float32), g)  # [BLOCK_HEADDIM, BLOCK_T]
        # dV^U = d_vu_t^T → [BLOCK_T, BLOCK_HEADDIM]
        dvu_tile = tl.trans(d_vu_t)

        dvu_add_ptrs = (DVU + off_b * stride_dvub + off_h * stride_dvuh
                        + (prev_start + safe_p)[:, None] * stride_dvun
                        + offs_d[None, :])
        if EVEN_T:
            if EVEN_HEADDIM:
                tl.atomic_add(dvu_add_ptrs, dvu_tile)
            else:
                tl.atomic_add(dvu_add_ptrs, dvu_tile, mask=offs_d[None, :] < headdim)
        else:
            if EVEN_HEADDIM:
                tl.atomic_add(dvu_add_ptrs, dvu_tile, mask=curr_p[:, None] < frame_len)
            else:
                tl.atomic_add(
                    dvu_add_ptrs, dvu_tile,
                    mask=(curr_p[:, None] < frame_len) & (offs_d[None, :] < headdim),
                )

        # dG = d(G^T)^T = (V^U @ dD)^T
        # d(G^T) = (V^U^T)^T @ dD = V^U @ dD → [T_p, D] @ [D, T_j] = [T_p, T_j]
        # dG = d(G^T)^T → [T_j, T_p]
        d_g_t = tl.dot(vu.to(tl.float32), dd_val)  # [BLOCK_T, BLOCK_T(j)], i.e. [T_p, T_j]
        dg = tl.trans(d_g_t)  # [T_j, T_p]

        # dS = dG * G * (1 - G)  [T_j, T_p]
        ds = dg * g * (1.0 - g)

        # dQ^U += dS @ K^U / sqrt(d)  [T_j, D]
        dqu_acc += tl.dot(ds.to(ku.dtype), ku) * softmax_scale

        # dK^U_{T_p} += dS^T @ Q^U / sqrt(d)  [T_p, D]
        dku_tile = tl.dot(tl.trans(ds.to(qu.dtype)), qu) * softmax_scale
        dku_add_ptrs = (DKU + off_b * stride_dkub + off_h * stride_dkuh
                        + (prev_start + safe_p)[:, None] * stride_dkun
                        + offs_d[None, :])
        if EVEN_T:
            if EVEN_HEADDIM:
                tl.atomic_add(dku_add_ptrs, dku_tile)
            else:
                tl.atomic_add(dku_add_ptrs, dku_tile, mask=offs_d[None, :] < headdim)
        else:
            if EVEN_HEADDIM:
                tl.atomic_add(dku_add_ptrs, dku_tile, mask=curr_p[:, None] < frame_len)
            else:
                tl.atomic_add(
                    dku_add_ptrs, dku_tile,
                    mask=(curr_p[:, None] < frame_len) & (offs_d[None, :] < headdim),
                )

    # Write dQ^U with atomic additions.
    dqu_add_ptrs = (DQU + off_b * stride_dqub + off_h * stride_dquh
                    + (old_start + safe_j)[:, None] * stride_dqum
                    + offs_d[None, :])
    if EVEN_T:
        if EVEN_HEADDIM:
            tl.atomic_add(dqu_add_ptrs, dqu_acc)
        else:
            tl.atomic_add(dqu_add_ptrs, dqu_acc, mask=offs_d[None, :] < headdim)
    else:
        if EVEN_HEADDIM:
            tl.atomic_add(dqu_add_ptrs, dqu_acc, mask=offs_j[:, None] < frame_len)
        else:
            tl.atomic_add(
                dqu_add_ptrs, dqu_acc,
                mask=(offs_j[:, None] < frame_len) & (offs_d[None, :] < headdim),
            )

    # Restore D^{(k-1)}: D -= V^U^T @ G^T.
    # Traverse the tiles again to subtract the increment.
    if EVEN_T:
        if EVEN_HEADDIM:
            d_curr = tl.load(d_ptrs).to(tl.float32)
        else:
            d_curr = tl.load(d_ptrs, mask=offs_d[:, None] < headdim, other=0.0).to(tl.float32)
    else:
        if EVEN_HEADDIM:
            d_curr = tl.load(d_ptrs, mask=offs_j[None, :] < frame_len, other=0.0).to(tl.float32)
        else:
            d_curr = tl.load(
                d_ptrs,
                mask=(offs_d[:, None] < headdim) & (offs_j[None, :] < frame_len),
                other=0.0,
            ).to(tl.float32)

    for start_p in range(0, frame_len, BLOCK_T):
        curr_p = start_p + offs_p
        safe_p = tl.where(curr_p < frame_len, curr_p, 0)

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

        s = tl.dot(qu, tl.trans(ku)) * softmax_scale
        if not EVEN_T:
            s = tl.where(
                (offs_j[:, None] < frame_len) & (curr_p[None, :] < frame_len),
                s, -1e9,
            )
        g = tl.sigmoid(s)
        d_curr -= tl.dot(tl.trans(vu).to(tl.float32), tl.trans(g))

    # Write the restored D state.
    d_restored = d_curr.to(D_aux.dtype.element_ty)
    if EVEN_T:
        if EVEN_HEADDIM:
            tl.store(d_ptrs, d_restored)
        else:
            tl.store(d_ptrs, d_restored, mask=offs_d[:, None] < headdim)
    else:
        if EVEN_HEADDIM:
            tl.store(d_ptrs, d_restored, mask=offs_j[None, :] < frame_len)
        else:
            tl.store(
                d_ptrs, d_restored,
                mask=(offs_d[:, None] < headdim) & (offs_j[None, :] < frame_len),
            )
