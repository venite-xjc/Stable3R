"""CASTLE Triton helpers for SiLU and its derivative."""

import triton.language as tl
import triton


@triton.jit
def _silu(x):
    """SiLU(x) = x * sigmoid(x)"""
    return x * tl.sigmoid(x)


@triton.jit
def _silu_grad(x):
    """d/dx SiLU(x) = sigmoid(x) * (1 + x * (1 - sigmoid(x)))"""
    sig = tl.sigmoid(x)
    return sig * (1.0 + x * (1.0 - sig))
