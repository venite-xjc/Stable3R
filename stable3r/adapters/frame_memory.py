"""Frame-level memory bridge for the official StreamVGGT inference method.

The policy follows the paper's incremental anchors and k-center middle memory.
This bridge operates on the official aggregator's returned KV tensors and leaves
the camera-head cache under the control of StreamVGGT's own inference method.
It uses zero gates and zero recent-memory slots.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F


@dataclass
class _LayerState:
    logical_ids: list[int] = field(default_factory=list)
    anchors: set[int] = field(default_factory=set)
    anchor_fifo: list[int] = field(default_factory=list)
    last_anchor: int = 0


class FrameMemoryBridge:
    """Install one scene-scoped aggregator hook; remove it on context exit.

    ``mid_mem`` excludes anchors: 16 middle frames plus 4 anchors gives a
    20-frame carry cache. The incoming frame is processed before compression.
    """

    def __init__(self, model, *, mid_mem: int = 16, sparse_mem: int = 4, anchor_gap: int = 50):
        if mid_mem < 0 or sparse_mem < 1 or anchor_gap < 1:
            raise ValueError("mid_mem >= 0, sparse_mem >= 1 and anchor_gap >= 1 are required")
        self.model = model
        self.mid_mem = int(mid_mem)
        self.sparse_mem = int(sparse_mem)
        self.anchor_gap = int(anchor_gap)
        self.states = [_LayerState() for _ in range(model.aggregator.depth)]
        self.handle = None
        self.max_retained_frames = 0

    def __enter__(self):
        self.handle = self.model.aggregator.register_forward_hook(self._hook, with_kwargs=True)
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.handle is not None:
            self.handle.remove()
        self.handle = None

    def _hook(self, module, args, kwargs, output):
        if not kwargs.get("use_cache", False):
            raise RuntimeError("Frame memory requires StreamVGGT's cached streaming inference")
        if not isinstance(output, tuple) or len(output) != 3:
            raise RuntimeError("Expected aggregator output (tokens, patch_start_idx, past_key_values)")
        tokens, patch_start_idx, caches = output
        frame_id = int(kwargs["past_frame_idx"])
        if len(caches) != len(self.states):
            raise RuntimeError("Aggregator cache depth does not match memory state")
        compressed = []
        for state, item in zip(self.states, caches):
            if item is None:
                compressed.append(None)
                continue
            key, value = item[:2]
            if key.ndim != 5 or key.shape != value.shape:
                raise RuntimeError("Expected KV layout [B, heads, frames, tokens_per_frame, channels]")
            logical_ids = state.logical_ids + [frame_id]
            if len(logical_ids) != key.shape[2]:
                raise RuntimeError("Logical frame ids do not align with the official KV cache")
            if frame_id == 0:
                state.anchors.add(0)
            elif frame_id - state.last_anchor >= self.anchor_gap:
                state.anchors.add(frame_id)
                state.anchor_fifo.append(frame_id)
                state.last_anchor = frame_id
                while len(state.anchors) > self.sparse_mem:
                    state.anchors.remove(state.anchor_fifo.pop(0))

            # Same pooling, normalization and tie order as the paper evaluator.
            prototypes = F.normalize(key.mean(dim=(0, 1, 3)), dim=-1, eps=1e-6)
            positions = {logical: position for position, logical in enumerate(logical_ids)}
            candidates = set(logical_ids) - state.anchors
            reference = {frame_id}
            middle = set()
            if frame_id not in state.anchors and self.mid_mem > 0:
                middle.add(frame_id)
                candidates.discard(frame_id)
            while len(middle) < self.mid_mem and candidates:
                candidate_ids = sorted(candidates)
                reference_ids = sorted(reference)
                candidate_indices = torch.tensor(
                    [positions[g] for g in candidate_ids], device=key.device, dtype=torch.long
                )
                reference_indices = torch.tensor(
                    [positions[g] for g in reference_ids], device=key.device, dtype=torch.long
                )
                distances = (1.0 - prototypes[candidate_indices] @ prototypes[reference_indices].T).clamp(min=0.0)
                choice = candidate_ids[int(distances.min(dim=1).values.argmax().item())]
                middle.add(choice)
                reference.add(choice)
                candidates.remove(choice)
            retained = sorted(state.anchors | middle | {0})
            indices = torch.tensor([positions[g] for g in retained], device=key.device, dtype=torch.long)
            if len(retained) == len(logical_ids):
                compressed.append((key, value))
            else:
                expanded = indices.view(1, 1, -1, 1, 1).expand(
                    key.shape[0], key.shape[1], -1, key.shape[3], key.shape[4]
                )
                compressed.append((torch.gather(key, 2, expanded).detach(), torch.gather(value, 2, expanded).detach()))
            state.logical_ids = retained
            self.max_retained_frames = max(self.max_retained_frames, len(retained))
        return tokens, patch_start_idx, compressed
