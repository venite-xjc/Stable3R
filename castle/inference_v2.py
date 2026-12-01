"""Fused RoPE and cache-write kernels used by Stable3R streaming inference."""


import triton
import triton.language as tl


@triton.jit
def _mul_rn_ftz_f32(lhs, rhs):
    return tl.inline_asm_elementwise(
        "mul.rn.ftz.f32 $0, $1, $2;",
        "=f,f,f",
        [lhs, rhs],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _fma_rn_ftz_f32(lhs, rhs, addend):
    return tl.inline_asm_elementwise(
        "fma.rn.ftz.f32 $0, $1, $2, $3;",
        "=f,f,f,f",
        [lhs, rhs, addend],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


# ── Fused RoPE using precomputed factors ──────────────────────────────


@triton.jit
def _fused_qku_rope_from_factors_kernel(
    Src_q, Src_k, Factors, Dst_q, Dst_k,
    stride_sqb, stride_sqh, stride_sqs, stride_sqd,
    stride_skb, stride_skh, stride_sks, stride_skd,
    stride_fb, stride_fs, stride_fd,
    stride_dqb, stride_dqh, stride_dqs, stride_dqd,
    stride_dkb, stride_dkh, stride_dks, stride_dkd,
    nheads,
    headdim: tl.constexpr,
    BLOCK_Q: tl.constexpr,
):
    """Apply RoPE to normalized Qu/Ku using exact cuRoPE2D factors.

    Factors are produced once per frame by the original CUDA RoPE kernel and
    shared by every Stable3R layer.  This preserves the reference trigonometric
    values while replacing ten dtype/layout kernels per layer with one pass.
    """
    off_s = tl.program_id(0)
    off_bh = tl.program_id(1)
    off_b = off_bh // nheads
    off_h = off_bh % nheads

    quarter = headdim // 4
    lane = tl.arange(0, BLOCK_Q)
    mask = lane < quarter
    off0 = lane
    off1 = lane + quarter
    off2 = lane + 2 * quarter
    off3 = lane + 3 * quarter

    q_base = (
        Src_q
        + off_b * stride_sqb
        + off_h * stride_sqh
        + off_s * stride_sqs
    )
    k_base = (
        Src_k
        + off_b * stride_skb
        + off_h * stride_skh
        + off_s * stride_sks
    )
    factor_base = Factors + off_b * stride_fb + off_s * stride_fs

    q0 = tl.load(q_base + off0 * stride_sqd, mask=mask, other=0.0).to(tl.float32)
    q1 = tl.load(q_base + off1 * stride_sqd, mask=mask, other=0.0).to(tl.float32)
    q2 = tl.load(q_base + off2 * stride_sqd, mask=mask, other=0.0).to(tl.float32)
    q3 = tl.load(q_base + off3 * stride_sqd, mask=mask, other=0.0).to(tl.float32)
    k0 = tl.load(k_base + off0 * stride_skd, mask=mask, other=0.0).to(tl.float32)
    k1 = tl.load(k_base + off1 * stride_skd, mask=mask, other=0.0).to(tl.float32)
    k2 = tl.load(k_base + off2 * stride_skd, mask=mask, other=0.0).to(tl.float32)
    k3 = tl.load(k_base + off3 * stride_skd, mask=mask, other=0.0).to(tl.float32)

    cos_y = tl.load(
        factor_base + off0 * stride_fd, mask=mask, other=0.0
    )
    sin_y = tl.load(
        factor_base + off1 * stride_fd, mask=mask, other=0.0
    )
    cos_x = tl.load(
        factor_base + off2 * stride_fd, mask=mask, other=0.0
    )
    sin_x = tl.load(
        factor_base + off3 * stride_fd, mask=mask, other=0.0
    )

    # Match cuRoPE2D's --use_fast_math FFMA order exactly.
    qy_u = _fma_rn_ftz_f32(
        q0, cos_y, -_mul_rn_ftz_f32(q1, sin_y)
    )
    qy_v = _fma_rn_ftz_f32(
        q0, sin_y, _mul_rn_ftz_f32(q1, cos_y)
    )
    qx_u = _fma_rn_ftz_f32(
        q2, cos_x, -_mul_rn_ftz_f32(q3, sin_x)
    )
    qx_v = _fma_rn_ftz_f32(
        q2, sin_x, _mul_rn_ftz_f32(q3, cos_x)
    )
    ky_u = _fma_rn_ftz_f32(
        k0, cos_y, -_mul_rn_ftz_f32(k1, sin_y)
    )
    ky_v = _fma_rn_ftz_f32(
        k0, sin_y, _mul_rn_ftz_f32(k1, cos_y)
    )
    kx_u = _fma_rn_ftz_f32(
        k2, cos_x, -_mul_rn_ftz_f32(k3, sin_x)
    )
    kx_v = _fma_rn_ftz_f32(
        k2, sin_x, _mul_rn_ftz_f32(k3, cos_x)
    )

    q_dst = (
        Dst_q
        + off_b * stride_dqb
        + off_h * stride_dqh
        + off_s * stride_dqs
    )
    k_dst = (
        Dst_k
        + off_b * stride_dkb
        + off_h * stride_dkh
        + off_s * stride_dks
    )
    tl.store(q_dst + off0 * stride_dqd, qy_u, mask=mask)
    tl.store(q_dst + off1 * stride_dqd, qy_v, mask=mask)
    tl.store(q_dst + off2 * stride_dqd, qx_u, mask=mask)
    tl.store(q_dst + off3 * stride_dqd, qx_v, mask=mask)
    tl.store(k_dst + off0 * stride_dkd, ky_u, mask=mask)
    tl.store(k_dst + off1 * stride_dkd, ky_v, mask=mask)
    tl.store(k_dst + off2 * stride_dkd, kx_u, mask=mask)
    tl.store(k_dst + off3 * stride_dkd, kx_v, mask=mask)


# ── Fused copy kernel: (B,T,H,D) → (B,H,buf,D) for kc/vc/qu ─────────────

@triton.jit
def _fused_copy_3_kernel(
    Src_kc, Src_vc, Src_qu,
    Dst_kc, Dst_vc, Dst_qu, Dst_u,
    stride_kb, stride_ks, stride_kh, stride_kd,
    stride_vb, stride_vs, stride_vh, stride_vd,
    stride_qb, stride_qs, stride_qh, stride_qd,
    stride_db, stride_dh, stride_ds, stride_dd,
    stride_qdb, stride_qdh, stride_qds, stride_qdd,
    stride_ub, stride_uh, stride_ud, stride_us,
    nheads, seq_len, headdim, kv_offset, qu_offset,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Copy kc/vc/qu together and zero the new tokens' U entries.

    K/V use a monotonically increasing ``kv_offset``; Qu uses circular ``qu_offset``.
    grid: (cdiv(seq_len, BLOCK_S), batch * nheads)
    """
    tile_s = tl.program_id(0)
    off_bh = tl.program_id(1)
    off_b = off_bh // nheads
    off_h = off_bh % nheads

    offs_s = tile_s * BLOCK_S + tl.arange(0, BLOCK_S)
    offs_d = tl.arange(0, BLOCK_D)
    mask = (offs_s[:, None] < seq_len) & (offs_d[None, :] < headdim)
    safe_s = tl.where(offs_s < seq_len, offs_s, 0)

    kc_src_base = off_b * stride_kb + off_h * stride_kh
    vc_src_base = off_b * stride_vb + off_h * stride_vh
    qu_src_base = off_b * stride_qb + off_h * stride_qh
    dst_base = off_b * stride_db + off_h * stride_dh
    qu_dst_base = off_b * stride_qdb + off_h * stride_qdh
    kc_src_offsets = (
        safe_s[:, None] * stride_ks + offs_d[None, :] * stride_kd
    )
    vc_src_offsets = (
        safe_s[:, None] * stride_vs + offs_d[None, :] * stride_vd
    )
    qu_src_offsets = (
        safe_s[:, None] * stride_qs + offs_d[None, :] * stride_qd
    )
    kv_dst_offsets = (
        (kv_offset + safe_s[:, None]) * stride_ds
        + offs_d[None, :] * stride_dd
    )
    qu_dst_offsets = (
        (qu_offset + safe_s[:, None]) * stride_qds
        + offs_d[None, :] * stride_qdd
    )

    kc = tl.load(
        Src_kc + kc_src_base + kc_src_offsets, mask=mask, other=0.0
    )
    tl.store(Dst_kc + dst_base + kv_dst_offsets, kc, mask=mask)
    vc = tl.load(
        Src_vc + vc_src_base + vc_src_offsets, mask=mask, other=0.0
    )
    tl.store(Dst_vc + dst_base + kv_dst_offsets, vc, mask=mask)
    qu = tl.load(
        Src_qu + qu_src_base + qu_src_offsets, mask=mask, other=0.0
    )
    tl.store(Dst_qu + qu_dst_base + qu_dst_offsets, qu, mask=mask)

    u_offsets = (
        offs_d[:, None] * stride_ud
        + (kv_offset + safe_s[None, :]) * stride_us
    )
    u_mask = (offs_d[:, None] < headdim) & (offs_s[None, :] < seq_len)
    u_base = off_b * stride_ub + off_h * stride_uh
    tl.store(Dst_u + u_base + u_offsets, 0.0, mask=u_mask)


def _get_infer_config_v2(headdim):
    """Select inference kernel configurations by head dimension."""
    if headdim > 64:
        return dict(
            block_u=32, warps_u=4, stages_u=2,
            block_m=32, block_n=128, warps_attn=4, stages_attn=2,
        )
    else:
        return dict(
            block_u=64, warps_u=4, stages_u=2,
            block_m=64, block_n=64, warps_attn=4, stages_attn=2,
        )
