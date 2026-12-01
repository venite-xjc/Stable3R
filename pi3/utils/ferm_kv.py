"""FrameVGGT-style frame-level KV (arXiv:2603.07690): anchor / mid / recent tiers + time-ordered gather."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
import torch.nn.functional as F

KVItem = Optional[Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]]
PastKeyValues = Optional[List[Optional[Tuple[Any, ...]]]]


def _infer_logical_ids(
    pk: torch.Tensor, meta: Optional[Dict[str, Any]]
) -> torch.Tensor:
    """(F,) int64 global frame ids aligned with dim=2 of ``pk``."""
    if meta is not None and "logical_frame_ids" in meta:
        lid = meta["logical_frame_ids"]
        if not isinstance(lid, torch.Tensor):
            raise TypeError("meta['logical_frame_ids'] must be a torch.Tensor")
        lid = lid.to(device=pk.device, dtype=torch.long).reshape(-1)
        if lid.numel() != pk.shape[2]:
            raise ValueError(
                f"logical_frame_ids length {lid.numel()} != pk.shape[2] {pk.shape[2]}"
            )
        return lid
    return torch.arange(pk.shape[2], device=pk.device, dtype=torch.long)


def _logical_cpu_list(logical: torch.Tensor) -> List[int]:
    """Materialize logical ids on CPU once (single sync) instead of many ``.item()`` calls."""
    return logical.detach().cpu().tolist()


def _logical_to_position_from_lc(order: List[int], lc: List[int]) -> Dict[int, int]:
    return {lc[p]: p for p in order}


def frame_key_prototypes(pk: torch.Tensor) -> torch.Tensor:
    """
    Per-frame key prototype (Eq. 5 style): pool over batch, heads, concat tokens.

    """
    b, h, t, tpf, d = pk.shape
    # x = pk.permute(2, 0, 1, 3, 4).reshape(t, -1).float()
    # x = F.normalize(x, dim=-1, eps=1e-6)
    x = pk.mean(dim=(0, 1, 3))  # (T, D) — mean over batch, heads, tokens
    x = F.normalize(x, dim=-1, eps=1e-6)
    return x


def _logical_to_position(order: List[int], logical: torch.Tensor) -> Dict[int, int]:
    lc = _logical_cpu_list(logical)
    return _logical_to_position_from_lc(order, lc)


def _mid_update_with_new_frame(
    mid_log: Set[int],
    g_new: int,
    mid_mem: int,
    order: List[int],
    logical: torch.Tensor,
    proto: torch.Tensor,
    *,
    pos_of: Optional[Dict[int, int]] = None,
) -> Set[int]:
    """
    Mid-term pool after trying to admit ``g_new``.

    **Pre:** ``mid_log`` is disjoint from anchors; ``g_new`` is not an anchor (caller checks).

    - If ``|mid|<mid_mem``: insert ``g_new`` when not already present.
    - If full and ``g_new`` not in mid: form ``pool = mid ∪ {g_new}``, compute margins,
      evict the **lowest** margin (tie: smaller global frame id).
    """
    M = set(mid_log)
    if mid_mem <= 0:
        return M
    if g_new in M:
        return M
    if len(M) < mid_mem:
        M.add(g_new)
        return M
    if pos_of is None:
        pos_of = _logical_to_position(order, logical)
    pool = set(M) | {g_new}
    gs_sorted = sorted(pool)
    idx_t = torch.tensor([pos_of[g] for g in gs_sorted], device=proto.device, dtype=torch.long)
    sub = proto[idx_t]
    dist = (1.0 - (sub @ sub.T)).clamp(min=0.0)
    dist.fill_diagonal_(float("inf"))
    scores_vec = dist.min(dim=1).values
    victim_idx = int(scores_vec.argmin().item())
    victim = gs_sorted[victim_idx]
    return pool - {victim}


def _simulate_mid_streaming(
    order: List[int],
    logical: torch.Tensor,
    proto: torch.Tensor,
    anchor_log: Set[int],
    mid_mem: int,
) -> Set[int]:
    """Rebuild mid by processing every non-anchor frame in time order (global anchor rebuild)."""
    M: Set[int] = set()
    if mid_mem <= 0:
        return M
    lc = _logical_cpu_list(logical)
    pos_of = _logical_to_position_from_lc(order, lc)
    for p in order:
        g = lc[p]
        if g in anchor_log:
            continue
        M = _mid_update_with_new_frame(
            M, g, mid_mem, order, logical, proto, pos_of=pos_of
        )
    return M


def _mid_kcenter_global_rebuild(
    candidate_logicals: Set[int],
    newest_logical: int,
    mid_mem: int,
    order: List[int],
    logical: torch.Tensor,
    proto: torch.Tensor,
    anchor_logicals: Set[int],
) -> Set[int]:
    """Mid-term selection via greedy k-center farthest-first traversal (paper Eq.5-6, Appendix B).

    Instead of incremental margin eviction, this rebuilds the mid-term set from scratch
    each step using a coverage-maximizing greedy algorithm:

    1. Seed with the newest frame as the distance reference point — **regardless of whether
       it is an anchor**.  If the newest frame is an anchor it participates in distance
       computation but does NOT occupy a mid-term slot.
    2. Greedily add the non-anchor candidate whose minimum cosine distance to all
       reference points (seed + already-selected mid frames) is largest (farthest-first).
    3. Repeat until ``mid_mem`` mid-term frames are selected or candidates are exhausted.

    This produces a more uniformly spread mid-term set compared to incremental eviction.
    """
    if mid_mem <= 0:
        return set()
    candidates = set(candidate_logicals) - anchor_logicals
    if not candidates:
        return set()

    lc = _logical_cpu_list(logical)
    pos_of = _logical_to_position_from_lc(order, lc)

    # Reference points used for distance computation (includes anchors like the seed),
    # but only non-anchor frames count toward the mid budget.
    reference_points: Set[int] = set()
    mid_selected: Set[int] = set()

    # Seed: always start from the newest frame for temporal recency
    if newest_logical in pos_of:
        reference_points.add(newest_logical)
        # If newest is NOT an anchor, it also occupies a mid slot
        if newest_logical not in anchor_logicals:
            mid_selected.add(newest_logical)
            candidates.discard(newest_logical)
    else:
        # fallback: pick the temporally latest non-anchor candidate
        latest = max(candidates)
        reference_points.add(latest)
        mid_selected.add(latest)
        candidates.discard(latest)

    device = proto.device
    while len(mid_selected) < mid_mem and candidates:
        cand_list = sorted(candidates)
        ref_list = sorted(reference_points)
        if not cand_list or not ref_list:
            break
        p_c = torch.tensor([pos_of[g] for g in cand_list], device=device, dtype=torch.long)
        p_r = torch.tensor([pos_of[g] for g in ref_list], device=device, dtype=torch.long)
        pc = proto[p_c]
        pr = proto[p_r]
        dist = (1.0 - (pc @ pr.T)).clamp(min=0.0)
        min_dist = dist.min(dim=1).values
        best_j = int(min_dist.argmax().item())
        best_g = cand_list[best_j]
        mid_selected.add(best_g)
        reference_points.add(best_g)
        candidates.discard(best_g)

    return mid_selected


def _positions_sorted_by_logical(
    positions: List[int], logical: torch.Tensor
) -> List[int]:
    n = logical.numel()
    if n > 0 and len(positions) == n and tuple(positions) == tuple(range(n)):
        try:
            return torch.argsort(logical, stable=True).tolist()
        except TypeError:
            return torch.argsort(logical).tolist()
    lc = _logical_cpu_list(logical)
    return sorted(positions, key=lambda p: lc[p])


def _phi_ok(
    pos: int,
    anchor_positions: Set[int],
    logical: torch.Tensor,
    sharpness: Optional[torch.Tensor],
    tau_phi: float,
    *,
    lc: Optional[List[int]] = None,
) -> bool:
    """Φ gate: ``sharpness`` / ``pose_sig`` are indexed by **logical frame id**, not KV slot."""
    if sharpness is None:
        return True
    if tau_phi <= 0.0:
        return True
    if lc is None:
        lc = _logical_cpu_list(logical)
    g_new = lc[pos]
    if g_new < 0 or g_new >= sharpness.numel():
        raise IndexError(
            f"sharpness length {sharpness.numel()} but logical frame id {g_new} out of range"
        )
    s_new = float(sharpness[g_new].item())
    if not anchor_positions:
        return True
    vals = []
    for a in anchor_positions:
        ga = lc[a]
        if ga < 0 or ga >= sharpness.numel():
            raise IndexError(
                f"sharpness length {sharpness.numel()} but anchor slot logical id {ga} out of range"
            )
        vals.append(float(sharpness[ga].item()))
    return min(abs(s_new - v) for v in vals) >= tau_phi


def _nu_ok(
    pos: int,
    anchor_positions: Set[int],
    logical: torch.Tensor,
    pose_sig: Optional[torch.Tensor],
    tau_nu: float,
    *,
    lc: Optional[List[int]] = None,
) -> bool:
    if pose_sig is None:
        return True
    if tau_nu <= 0.0:
        return True
    if lc is None:
        lc = _logical_cpu_list(logical)
    g_new = lc[pos]
    if g_new < 0 or g_new >= pose_sig.shape[0]:
        raise IndexError(
            f"pose_sig rows {pose_sig.shape[0]} but logical frame id {g_new} out of range"
        )
    sig_new = pose_sig[g_new]
    if not anchor_positions:
        return True
    dists = []
    for a in anchor_positions:
        ga = lc[a]
        if ga < 0 or ga >= pose_sig.shape[0]:
            raise IndexError(
                f"pose_sig rows {pose_sig.shape[0]} but anchor slot logical id {ga} out of range"
            )
        dists.append(torch.norm(sig_new - pose_sig[ga], p=2).item())
    return min(dists) >= tau_nu


def _slots_for_logicals(
    order: List[int],
    logical: torch.Tensor,
    ids: Set[int],
    *,
    lc: Optional[List[int]] = None,
) -> Set[int]:
    """Tensor dim=2 indices whose ``logical[p]`` is in ``ids``."""
    if lc is None:
        lc = _logical_cpu_list(logical)
    return {p for p in order if lc[p] in ids}


def select_anchor_logicals_global_rebuild(
    positions: List[int],
    logical: torch.Tensor,
    sparse_mem: int,
    anchor_gap_G: int,
    tau_phi: float,
    tau_nu: float,
    sharpness: Optional[torch.Tensor],
    pose_sig: Optional[torch.Tensor],
    *,
    lc: Optional[List[int]] = None,
) -> Set[int]:
    """Return set of **logical** frame ids chosen as anchors (ablation: full rebuild).

    **Precondition:** logical frame ``0`` must appear in ``u_log``. Spacing is defined
    relative to seeded anchors (always including the stream origin); without frame 0,
    ``g - t_last >= G`` has no meaningful baseline.
    """
    order = _positions_sorted_by_logical(list(positions), logical)
    if lc is None:
        lc = _logical_cpu_list(logical)
    u_log = {lc[p] for p in order}
    if not u_log:
        return set()
    if 0 not in u_log:
        raise ValueError(
            "global_rebuild anchor selection requires logical frame 0 in the KV window; "
            "got min(logical)=%r" % (min(u_log),)
        )
    anchor_L: Set[int] = {0}
    fifo: List[int] = []
    # Last promoted anchor time for the gap rule; start from strongest seeded anchor.
    t_last = max(anchor_L)

    for p in order:
        g = lc[p]  # global frame id
        if g in anchor_L:
            continue
        if g - t_last < anchor_gap_G:
            continue
        aps = _slots_for_logicals(order, logical, anchor_L, lc=lc)
        if not _phi_ok(p, aps, logical, sharpness, tau_phi, lc=lc):
            continue
        if not _nu_ok(p, aps, logical, pose_sig, tau_nu, lc=lc):
            continue
        anchor_L.add(g)
        fifo.append(g)
        t_last = g
        while len(anchor_L) > sparse_mem:
            if not fifo:
                nz = sorted(x for x in anchor_L if x != 0)
                if not nz:
                    break
                anchor_L.discard(nz[0])
                continue
            old_g = fifo.pop(0)
            if old_g not in anchor_L:
                continue
            anchor_L.discard(old_g)
    return anchor_L


@dataclass
class FERMLayerState:
    """Per-layer streaming state: anchors (logical + FIFO), mid-term logical ids, last anchor time."""

    anchor_logicals: Set[int] = field(default_factory=set)
    anchor_logical_fifo: List[int] = field(default_factory=list)
    t_last_promoted: int = 0
    mid_logicals: Set[int] = field(default_factory=set)

    def sync_from_anchor_positions(
        self, logical: torch.Tensor, anchor_pos: Set[int]
    ) -> None:
        """After a step, persist anchors that survived in the tier output."""
        lc = _logical_cpu_list(logical)
        self.anchor_logicals = {lc[p] for p in anchor_pos}
        self.anchor_logical_fifo = [
            int(logical[p].item())
            for p in _positions_sorted_by_logical(list(anchor_pos), logical)
            if lc[p] != 0
        ]
        if self.anchor_logicals:
            self.t_last_promoted = max(self.anchor_logicals)
        else:
            self.t_last_promoted = 0


def _ensure_anchor_state_has_frame_zero(
    state: FERMLayerState,
    logical: torch.Tensor,
    positions: List[int],
) -> None:
    """If logical frame 0 exists in this KV slice, persist it in anchor state (paper: keep frame 0)."""
    if 0 in state.anchor_logicals:
        return
    lc = _logical_cpu_list(logical)
    if any(lc[p] == 0 for p in positions):
        state.anchor_logicals.add(0)


def select_anchor_logicals_incremental(
    positions: List[int],
    logical: torch.Tensor,
    sparse_mem: int,
    anchor_gap_G: int,
    tau_phi: float,
    tau_nu: float,
    sharpness: Optional[torch.Tensor],
    pose_sig: Optional[torch.Tensor],
    state: FERMLayerState,
    newest_pos: int,
    *,
    lc: Optional[List[int]] = None,
) -> Set[int]:
    """Only the newest frame may be promoted; returns anchor **logical** ids."""
    order = _positions_sorted_by_logical(list(positions), logical)
    if lc is None:
        lc = _logical_cpu_list(logical)
    u_log = {lc[p] for p in order}

    if state.anchor_logicals - u_log:
        raise RuntimeError(
            f"anchor_logicals not subset of tensor logical ids: {sorted(state.anchor_logicals - u_log)}"
        )
    anchor_L: Set[int] = set(state.anchor_logicals)
    # Logical frame 0 must be an anchor whenever it appears in this slice (first step is
    # g_new==0 and skips the promotion block below, so seed here — do not rely on callers).
    if any(lc[p] == 0 for p in positions):
        anchor_L.add(0)
    fifo = [g for g in state.anchor_logical_fifo if g in anchor_L and g != 0]  # keep non-zero FIFO
    t_last = state.t_last_promoted

    g_new = lc[newest_pos]
    if g_new != 0 and g_new not in anchor_L:
        if g_new - t_last >= anchor_gap_G:
            aps = _slots_for_logicals(order, logical, anchor_L, lc=lc)
            if _phi_ok(newest_pos, aps, logical, sharpness, tau_phi, lc=lc) and _nu_ok(
                newest_pos, aps, logical, pose_sig, tau_nu, lc=lc
            ):
                anchor_L.add(g_new)
                fifo.append(g_new)
                t_last = g_new
                while len(anchor_L) > sparse_mem and sparse_mem > 0:
                    if not fifo:
                        nz = sorted(x for x in anchor_L if x != 0)
                        assert nz, (
                            "anchor_L exceeds sparse_mem but has no non-zero entries to evict; "
                            f"anchor_L={anchor_L}, sparse_mem={sparse_mem}"
                        )
                        anchor_L.discard(nz[0])
                        continue
                    old_g = fifo.pop(0)
                    assert old_g in anchor_L, (
                        f"FIFO entry {old_g} not in anchor_L={anchor_L}; "
                        "anchor_logical_fifo is out of sync with anchor_logicals"
                    )
                    anchor_L.discard(old_g)

    state.anchor_logicals = set(anchor_L)
    state.anchor_logical_fifo = list(fifo)
    state.t_last_promoted = int(t_last)
    return anchor_L


def assign_anchor_mid_tiers(
    *,
    positions: List[int],
    logical: torch.Tensor,
    proto: torch.Tensor,
    sparse_mem: int,
    mid_mem: int,
    anchor_gap_G: int,
    tau_phi: float,
    tau_nu: float,
    sharpness: Optional[torch.Tensor],
    pose_sig: Optional[torch.Tensor],
    anchor_policy: str,
    mid_policy: str = "incremental",
    state: FERMLayerState,
    newest_pos: int,
) -> Tuple[Set[int], Set[int]]:
    """Anchor → mid; returns dim=2 slot index sets. Recent is handled externally.

    Args:
        anchor_policy: ``"incremental"`` (only newest frame may become anchor) or
            ``"global_rebuild"`` (re-scan all frames in the slice; updates ``state`` anchors).
        mid_policy: ``"incremental"`` — margin eviction on the newest non-anchor frame, or
            for ``anchor_policy=global_rebuild`` with ``mid_policy=incremental``, full
            ``_simulate_mid_streaming`` rebuild; ``"global_rebuild"`` — k-center greedy
            farthest-first mid selection each step.
    """
    if not positions:
        return set(), set()
    order = _positions_sorted_by_logical(list(positions), logical)
    lc = _logical_cpu_list(logical)

    if anchor_policy == "incremental":
        _ensure_anchor_state_has_frame_zero(state, logical, positions)
        anchor_L = select_anchor_logicals_incremental(
            list(positions),
            logical,
            sparse_mem,
            anchor_gap_G,
            tau_phi,
            tau_nu,
            sharpness,
            pose_sig,
            state,
            newest_pos,
            lc=lc,
        )
    elif anchor_policy == "global_rebuild":
        anchor_L = select_anchor_logicals_global_rebuild(
            list(positions),
            logical,
            sparse_mem,
            anchor_gap_G,
            tau_phi,
            tau_nu,
            sharpness,
            pose_sig,
            lc=lc,
        )
    else:
        raise ValueError(f"Unknown anchor_policy={anchor_policy!r}")

    anchor = _slots_for_logicals(order, logical, anchor_L, lc=lc)
    anchor_log = {lc[p] for p in anchor}
    g_new = lc[newest_pos]

    if anchor_policy == "global_rebuild":
        state.sync_from_anchor_positions(logical, anchor)
        if mid_policy == "incremental":
            state.mid_logicals = _simulate_mid_streaming(
                order, logical, proto, anchor_log, mid_mem
            )
        elif mid_policy == "global_rebuild":
            all_logicals = {lc[p] for p in order}
            state.mid_logicals = _mid_kcenter_global_rebuild(
                all_logicals,
                g_new,
                mid_mem,
                order,
                logical,
                proto,
                anchor_logicals=anchor_log,
            )
        else:
            raise ValueError(f"Unknown mid_policy={mid_policy!r}")
    elif anchor_policy == "incremental":
        if mid_policy == "incremental":
            mid_log = set(state.mid_logicals)
            if g_new not in anchor_log:
                mid_log = _mid_update_with_new_frame(
                    mid_log, g_new, mid_mem, order, logical, proto
                )
            state.mid_logicals = set(mid_log)
        elif mid_policy == "global_rebuild":
            all_logicals = {lc[p] for p in order}
            mid_log = _mid_kcenter_global_rebuild(
                all_logicals,
                g_new,
                mid_mem,
                order,
                logical,
                proto,
                anchor_logicals=anchor_log,
            )
            state.mid_logicals = set(mid_log)
        else:
            raise ValueError(f"Unknown mid_policy={mid_policy!r}")

    mid_pos = _slots_for_logicals(order, logical, state.mid_logicals, lc=lc)
    return anchor, mid_pos


def gather_kv_by_frames(
    pk: torch.Tensor,
    pv: torch.Tensor,
    frame_indices: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Gather along time dim=2. ``frame_indices`` must be strictly increasing (temporal order).
    """
    if frame_indices.ndim != 1:
        raise ValueError("frame_indices must be 1-D")
    if frame_indices.numel() == 0:
        raise ValueError("empty frame_indices")
    idx = frame_indices.to(device=pk.device, dtype=torch.long)
    if not torch.all(idx[1:] > idx[:-1]):
        raise ValueError("frame_indices must be strictly increasing")
    exp = idx.view(1, 1, -1, 1, 1).expand(pk.shape[0], pk.shape[1], -1, pk.shape[3], pk.shape[4])
    gk = torch.gather(pk, 2, exp)
    gv = torch.gather(pv, 2, exp)
    return gk, gv


def _finalize_keep(
    anchor: Set[int],
    mid: Set[int],
    logical: torch.Tensor,
) -> List[int]:
    lc = _logical_cpu_list(logical)
    keep = set(anchor) | set(mid)
    for p in range(logical.numel()):
        if lc[p] == 0:
            keep.add(p)
            break
    return sorted(keep, key=lambda p: lc[p])


def compress_carry_layer(
    pk: torch.Tensor,
    pv: torch.Tensor,
    meta: Optional[Dict[str, Any]],
    state: FERMLayerState,
    *,
    sparse_mem: int,
    mid_mem: int,
    anchor_gap_G: int,
    tau_phi: float,
    tau_nu: float,
    sharpness: Optional[torch.Tensor],
    pose_sig: Optional[torch.Tensor],
    anchor_policy: str,
    mid_policy: str = "incremental",
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any], FERMLayerState]:
    """One layer (anchor + mid only): returns ``(new_k, new_v, meta, state)``."""
    # assert sparse_mem >= 1, f"sparse_mem must be >= 1, got {sparse_mem}"
    assert mid_mem >= 0, f"mid_mem must be non-negative, got {mid_mem}"
    f = pk.shape[2]
    logical = _infer_logical_ids(pk, meta)
    assert torch.unique(logical).numel() == logical.numel(), (
        f"duplicate logical_frame_ids in one KV slice: {logical.tolist()}"
    )
    positions = list(range(f))
    newest_pos = f - 1
    proto = frame_key_prototypes(pk)

    anchor, mid = assign_anchor_mid_tiers(
        positions=positions,
        logical=logical,
        proto=proto,
        sparse_mem=sparse_mem,
        mid_mem=mid_mem,
        anchor_gap_G=anchor_gap_G,
        tau_phi=tau_phi,
        tau_nu=tau_nu,
        sharpness=sharpness,
        pose_sig=pose_sig,
        anchor_policy=anchor_policy,
        mid_policy=mid_policy,
        state=state,
        newest_pos=newest_pos,
    )
    keep_list = _finalize_keep(anchor, mid, logical)
    idx = torch.tensor(keep_list, device=pk.device, dtype=torch.long)
    new_k, new_v = gather_kv_by_frames(pk, pv, idx)
    new_logical = logical[idx].contiguous()
    new_meta: Dict[str, Any] = {"logical_frame_ids": new_logical}
    return new_k, new_v, new_meta, state


def compress_full_past_key_values(
    past_key_values: PastKeyValues,
    layer_states: List[FERMLayerState],
    *,
    sparse_mem: int,
    mid_mem: int,
    anchor_gap_G: int,
    tau_phi: float,
    tau_nu: float,
    sharpness: Optional[torch.Tensor],
    pose_sig: Optional[torch.Tensor],
    anchor_policy: str,
    mid_policy: str = "incremental",
) -> PastKeyValues:
    """Compress each non-``None`` layer independently (anchor + mid only)."""
    if past_key_values is None:
        return None
    n = len(past_key_values)
    if len(layer_states) != n:
        raise ValueError("layer_states length must match past_key_values")

    out: List[Optional[Tuple[Any, ...]]] = []
    for li, item in enumerate(past_key_values):
        if item is None:
            out.append(None)
            continue
        if len(item) == 3:
            pk, pv, meta = item[0], item[1], item[2]
            if not isinstance(meta, dict):
                raise TypeError("3-tuple KV must carry meta dict as third element")
        else:
            pk, pv, meta = item[0], item[1], None
        new_k, new_v, new_meta, _ = compress_carry_layer(
            pk,
            pv,
            meta if isinstance(meta, dict) else None,
            layer_states[li],
            sparse_mem=sparse_mem,
            mid_mem=mid_mem,
            anchor_gap_G=anchor_gap_G,
            tau_phi=tau_phi,
            tau_nu=tau_nu,
            sharpness=sharpness,
            pose_sig=pose_sig,
            anchor_policy=anchor_policy,
            mid_policy=mid_policy,
        )
        out.append((new_k, new_v, new_meta))
    return out


def init_ferm_layer_states(num_layers: int) -> List[FERMLayerState]:
    return [FERMLayerState() for _ in range(num_layers)]


def default_sharpness_from_frame_gray(frame_rgb_chw: torch.Tensor) -> float:
    """
    Scalar sharpness for Φ (ablation default): mean gradient magnitude on luminance.

    ``frame_rgb_chw``: (3, H, W).
    """
    if frame_rgb_chw.dim() != 3 or frame_rgb_chw.shape[0] < 3:
        raise ValueError("expected CHW image with C>=3")
    x = frame_rgb_chw[:3]
    gray = (0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]).unsqueeze(0).unsqueeze(0)
    g = F.pad(gray, (1, 1, 1, 1), mode="replicate")
    dx = g[:, :, 1:-1, 2:] - g[:, :, 1:-1, :-2]
    dy = g[:, :, 2:, 1:-1] - g[:, :, :-2, 1:-1]
    mag = (dx[:, :, :, :-1] ** 2 + dy[:, :, :-1, :] ** 2).sqrt()
    return float(mag.mean().item())


def pose_signature_from_camera_pose(pose_4x4: torch.Tensor) -> torch.Tensor:
    """12-D pose vector (flattened R | t) for ν."""
    r = pose_4x4[:3, :3].reshape(-1)
    t = pose_4x4[:3, 3]
    return torch.cat([r, t], dim=0).float()
