"""Fused Ascend Triton helpers for Qwen3.8 MoE routing masks and shared-expert epilogue."""

# tl.constexpr is a runtime annotation from the optional Ascend Triton package.
# pyright: reportInvalidTypeForm=false

from __future__ import annotations

from importlib import import_module
from typing import Any

import torch

triton: Any = import_module("triton")
tl: Any = import_module("triton.language")


@triton.jit
def _ep_mask_probs_inv_kernel(
    probs_ptr,
    top_ptr,
    inv_ptr,
    out_probs_ptr,
    out_inv_ptr,
    n_elems,
    start,
    end,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elems
    p = tl.load(probs_ptr + offs, mask=mask, other=0.0)
    t = tl.load(top_ptr + offs, mask=mask, other=-1)
    iv = tl.load(inv_ptr + offs, mask=mask, other=0)
    keep = (t >= start) & (t < end)
    p_masked = tl.where(keep, p, 0.0).to(out_probs_ptr.dtype.element_ty)
    tl.store(out_probs_ptr + offs, p_masked, mask=mask)
    tl.store(out_inv_ptr + offs, tl.abs(iv), mask=mask)


def ep_mask_probs_inv(
    probs: torch.Tensor,
    top: torch.Tensor,
    inverse: torch.Tensor,
    start: int,
    end: int,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mask EP probabilities outside ``[start, end)`` + cast to ``dtype`` and abs ``inverse`` in 1 kernel."""
    n = probs.numel()
    if (
        probs.device.type != "npu"
        or n == 0
        or n != inverse.numel()
        or n != top.numel()
        or not (probs.is_contiguous() and top.is_contiguous() and inverse.is_contiguous())
    ):
        masked = probs.masked_fill((top < start) | (top >= end), 0).to(dtype)
        return masked, inverse.abs()
    out_probs = torch.empty(probs.shape, dtype=dtype, device=probs.device)
    out_inv = torch.empty_like(inverse)
    block = 1024 if n <= 16384 else 4096
    grid = (triton.cdiv(n, block),)
    _ep_mask_probs_inv_kernel[grid](probs, top, inverse, out_probs, out_inv, n, start, end, BLOCK=block)
    return out_probs, out_inv


@triton.jit
def _add_sigmoid_mul_kernel(
    routed_ptr,
    shared_ptr,
    gate_ptr,
    out_ptr,
    rows,
    cols,
    stride_g,
    BLOCK_COLS: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= rows:
        return
    offs = tl.arange(0, BLOCK_COLS)
    mask = offs < cols
    g = tl.load(gate_ptr + row * stride_g).to(tl.float32)
    sig = 1.0 / (1.0 + tl.exp(-g))
    idx = row * cols + offs
    r = tl.load(routed_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    s = tl.load(shared_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    res = (r + sig * s).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + idx, res, mask=mask)


def add_sigmoid_mul(routed: torch.Tensor, shared: torch.Tensor, shared_gate: torch.Tensor) -> torch.Tensor:
    """Compute ``routed + shared_gate.sigmoid() * shared`` in a single fused kernel for large batches."""
    if (
        routed.device.type != "npu"
        or routed.ndim != 2
        or routed.shape[0] < 32
        or shared.shape != routed.shape
        or shared_gate.shape[0] != routed.shape[0]
        or shared_gate.shape[1] != 1
        or not (routed.is_contiguous() and shared.is_contiguous())
        or routed.shape[1] > 4096
    ):
        return routed + shared_gate.sigmoid() * shared
    rows, cols = routed.shape
    out = torch.empty_like(routed)
    block_cols = int(triton.next_power_of_2(cols))
    _add_sigmoid_mul_kernel[(rows,)](
        routed, shared, shared_gate, out, rows, cols, shared_gate.stride(0), BLOCK_COLS=block_cols
    )
    return out
