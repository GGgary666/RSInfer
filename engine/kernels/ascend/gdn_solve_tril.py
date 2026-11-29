"""BNSD-native Triton triangular solve (I + A)^-1 avoiding BNSD<->BSND transposes."""

# tl.constexpr is a runtime annotation from the optional Ascend Triton package.
# pyright: reportInvalidTypeForm=false

from __future__ import annotations

from importlib import import_module
from typing import Any

import torch

triton: Any = import_module("triton")
tl: Any = import_module("triton.language")
_utils: Any = import_module("vllm_ascend.ops.triton.triton_utils")
_utils.init_device_properties_triton()
extract_slice: Any = _utils.extract_slice
insert_slice: Any = _utils.insert_slice


@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
@triton.jit(do_not_specialize=["total_t", "num_heads", "t_stride"])
def _solve_tril_16x16_bnsd_kernel(
    a_ptr,
    ad_ptr,
    cu_seqlens,
    chunk_indices,
    total_t,
    num_heads,
    t_stride,
    BT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    LARGE_BLOCK_T: tl.constexpr,
    EXTRACT_SLICE_STRIDE_1: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    if IS_VARLEN:
        i_n, i_t = (
            tl.load(chunk_indices + i_t * 2).to(tl.int32),
            tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32),
        )
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        seq_t = eos - bos
    else:
        bos, seq_t = 0, total_t

    head_a = a_ptr + (i_bh.to(tl.int64) * t_stride + bos) * BT
    head_ad = ad_ptr + (i_bh.to(tl.int64) * t_stride + bos) * 16

    base_t = i_t * LARGE_BLOCK_T
    NTASKS: tl.constexpr = 2
    N_BLOCKS: tl.constexpr = LARGE_BLOCK_T // 16 // NTASKS

    for taskid in range(0, NTASKS):
        base_t += taskid * (LARGE_BLOCK_T // NTASKS)
        b_a_mat = tl.zeros((N_BLOCKS, 16, 16), dtype=tl.float32)
        for blkid in range(0, N_BLOCKS):
            row_start_o = base_t + blkid * 16
            col_start_o = row_start_o % BT
            offs_rows_in_block = tl.arange(0, 16)
            offs_cols_in_block = tl.arange(0, 16)
            ptr_sub = (
                head_a
                + row_start_o * BT
                + col_start_o
                + offs_rows_in_block[:, None] * BT
                + offs_cols_in_block[None, :]
            )
            global_rows = row_start_o + offs_rows_in_block[:, None]
            global_cols = col_start_o + offs_cols_in_block[None, :]
            load_mask = (global_rows < seq_t) & (global_cols < BT)
            sub16 = tl.load(ptr_sub, mask=load_mask, other=0.0).to(tl.float32)
            b_a_mat = insert_slice(
                ful=b_a_mat,
                sub=sub16[None, :, :],
                offsets=[blkid, 0, 0],
                sizes=[1, 16, 16],
                strides=[1, 1, 1],
            )

        local_ori_a = tl.trans(b_a_mat, (1, 0, 2))
        local_ori_a = tl.reshape(local_ori_a, (16, 16 * N_BLOCKS))

        tmp = tl.arange(0, 16).to(tl.float32)
        rows = tmp[:, None]
        cols = tmp[None, :]
        is_lower = (rows > cols).to(b_a_mat.dtype)
        b_a_mat = -b_a_mat * is_lower

        for i in range(1, 16):
            nblks_vec16 = -extract_slice(local_ori_a, (i, 0), (1, 16 * N_BLOCKS), (EXTRACT_SLICE_STRIDE_1, 1))
            b_a = tl.reshape(nblks_vec16, (N_BLOCKS, 16))
            dot_tmp = tl.trans(b_a[:, :, None] * b_a_mat, (1, 0, 2))
            dot_product = tl.sum(dot_tmp, 0)
            b_a = b_a + dot_product
            b_a_mat = insert_slice(
                ful=b_a_mat, sub=b_a[:, None, :], offsets=[0, i, 0], sizes=[N_BLOCKS, 1, 16], strides=[1, 1, 1]
            )

        on_diagonal = rows == cols
        b_a_mat = tl.where(on_diagonal, b_a_mat + 1.0, b_a_mat)
        b_a_mat = tl.reshape(b_a_mat, (N_BLOCKS * 16, 16))

        offs_rows_to_store = tl.arange(0, N_BLOCKS * 16)
        offs_cols_to_store = tl.arange(0, 16)
        p_ai = head_ad + base_t * 16 + offs_rows_to_store[:, None] * 16 + offs_cols_to_store[None, :]
        global_store_rows = base_t + offs_rows_to_store[:, None]
        store_mask = global_store_rows < seq_t
        tl.store(p_ai, b_a_mat.to(p_ai.dtype.element_ty, fp_downcast_rounding="rtne"), mask=store_mask)


@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
@triton.jit(do_not_specialize=["total_t", "num_heads", "t_stride"])
def _merge_16x16_to_64x64_bnsd_kernel(
    a_ptr,
    ad_ptr,
    ai_ptr,
    cu_seqlens,
    chunk_indices,
    total_t,
    num_heads,
    t_stride,
    BT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    if IS_VARLEN:
        i_n, i_t_val = (
            tl.load(chunk_indices + i_t * 2).to(tl.int32),
            tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32),
        )
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        seq_t = eos - bos
        i_t = i_t_val
    else:
        bos, seq_t = 0, total_t

    base = i_bh.to(tl.int64) * t_stride + bos
    head_a = a_ptr + base * 64
    head_ad = ad_ptr + base * 16
    head_ai = ai_ptr + base * 64

    offs_m = i_t * 64 + 16 + tl.arange(0, 16)
    offs_n = tl.arange(0, 16)
    mask_ad = (offs_m[:, None] < seq_t) & (offs_n[None, :] < 16)
    ai_22 = tl.load(head_ad + offs_m[:, None] * 16 + offs_n[None, :], mask=mask_ad, other=0.0).to(tl.float32)

    mask_a = (offs_m[:, None] < seq_t) & (offs_n[None, :] < 64)
    a_21 = tl.load(head_a + offs_m[:, None] * 64 + offs_n[None, :], mask=mask_a, other=0.0).to(tl.float32)
    tmp = tl.dot(ai_22, a_21, input_precision="ieee")

    offs_m = i_t * 64 + tl.arange(0, 16)
    mask_ad = (offs_m[:, None] < seq_t) & (offs_n[None, :] < 16)
    ai_11 = tl.load(head_ad + offs_m[:, None] * 16 + offs_n[None, :], mask=mask_ad, other=0.0).to(tl.float32)
    ai_21 = -tl.dot(tmp, ai_11, input_precision="ieee")

    offs_m = i_t * 64 + 48 + tl.arange(0, 16)
    offs_n = tl.arange(0, 16)
    mask_ad = (offs_m[:, None] < seq_t) & (offs_n[None, :] < 16)
    ai_44 = tl.load(head_ad + offs_m[:, None] * 16 + offs_n[None, :], mask=mask_ad, other=0.0).to(tl.float32)

    offs_n = 32 + tl.arange(0, 16)
    mask_a = (offs_m[:, None] < seq_t) & (offs_n[None, :] < 64)
    a_43 = tl.load(head_a + offs_m[:, None] * 64 + offs_n[None, :], mask=mask_a, other=0.0).to(tl.float32)
    tmp = tl.dot(ai_44, a_43, input_precision="ieee")

    offs_m = i_t * 64 + 32 + tl.arange(0, 16)
    offs_n = tl.arange(0, 16)
    mask_ad = (offs_m[:, None] < seq_t) & (offs_n[None, :] < 16)
    ai_33 = tl.load(head_ad + offs_m[:, None] * 16 + offs_n[None, :], mask=mask_ad, other=0.0).to(tl.float32)
    ai_43 = -tl.dot(tmp, ai_33, input_precision="ieee")

    ai_22_32 = tl.zeros((32, 32), tl.float32)
    ai_22_32 = insert_slice(ai_22_32, ai_33, (0, 0), (16, 16), (1, 1))
    ai_22_32 = insert_slice(ai_22_32, ai_44, (16, 16), (16, 16), (1, 1))
    ai_22_32 = insert_slice(ai_22_32, ai_43, (16, 0), (16, 16), (1, 1))

    offs_m = i_t * 64 + 32 + tl.arange(0, 32)
    offs_n = tl.arange(0, 32)
    mask_a = (offs_m[:, None] < seq_t) & (offs_n[None, :] < 64)
    a_21_32 = tl.load(head_a + offs_m[:, None] * 64 + offs_n[None, :], mask=mask_a, other=0.0).to(tl.float32)
    tmp = tl.dot(ai_22_32, a_21_32, input_precision="ieee")

    ai_11_32 = tl.zeros((32, 32), tl.float32)
    ai_11_32 = insert_slice(ai_11_32, ai_11, (0, 0), (16, 16), (1, 1))
    ai_11_32 = insert_slice(ai_11_32, ai_22, (16, 16), (16, 16), (1, 1))
    ai_11_32 = insert_slice(ai_11_32, ai_21, (16, 0), (16, 16), (1, 1))

    ai_21_32 = -tl.dot(tmp, ai_11_32, input_precision="ieee")

    offs_m = i_t * 64 + tl.arange(0, 32)
    offs_n = tl.arange(0, 32)
    mask_store = (offs_m[:, None] < seq_t) & (offs_n[None, :] < 64)
    ptr_ai = head_ai + offs_m[:, None] * 64 + offs_n[None, :]
    tl.store(ptr_ai, ai_11_32.to(ptr_ai.dtype.element_ty, fp_downcast_rounding="rtne"), mask=mask_store)

    offs_m = i_t * 64 + 32 + tl.arange(0, 32)
    offs_n = 32 + tl.arange(0, 32)
    mask_store = (offs_m[:, None] < seq_t) & (offs_n[None, :] < 64)
    ptr_ai = head_ai + offs_m[:, None] * 64 + offs_n[None, :]
    tl.store(ptr_ai, ai_22_32.to(ptr_ai.dtype.element_ty, fp_downcast_rounding="rtne"), mask=mask_store)

    offs_n = tl.arange(0, 32)
    mask_store = (offs_m[:, None] < seq_t) & (offs_n[None, :] < 64)
    ptr_ai = head_ai + offs_m[:, None] * 64 + offs_n[None, :]
    tl.store(ptr_ai, ai_21_32.to(ptr_ai.dtype.element_ty, fp_downcast_rounding="rtne"), mask=mask_store)

    offs_m = i_t * 64 + tl.arange(0, 32)
    offs_n = 32 + tl.arange(0, 32)
    mask_store = (offs_m[:, None] < seq_t) & (offs_n[None, :] < BT)
    ptr_ai = head_ai + offs_m[:, None] * BT + offs_n[None, :]
    zero_block = tl.zeros((32, 32), dtype=ptr_ai.dtype.element_ty)
    tl.store(ptr_ai, zero_block, mask=mask_store)


def solve_tril_bnsd(
    a_bnsd: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_indices_large_block: torch.Tensor,
    chunk_indices_bt: torch.Tensor,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """Compute ``(I + A)^-1`` directly on ``[B, H, T, 64]`` BNSD layout without transposes."""
    bs, heads, total_t, bt = a_bnsd.shape
    assert bt == 64
    a_c = a_bnsd.contiguous()
    ad = torch.empty((bs, heads, total_t, 16), device=a_c.device, dtype=torch.float32)
    large_block_t = 1216
    _solve_tril_16x16_bnsd_kernel[len(chunk_indices_large_block), bs * heads](
        a_ptr=a_c,
        ad_ptr=ad,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices_large_block,
        total_t=total_t,
        num_heads=heads,
        t_stride=total_t,
        BT=bt,
        LARGE_BLOCK_T=large_block_t,
        EXTRACT_SLICE_STRIDE_1=large_block_t // 32,
        num_warps=1,
        num_stages=4,
    )
    ai = torch.empty((bs, heads, total_t, bt), device=a_c.device, dtype=output_dtype)
    _merge_16x16_to_64x64_bnsd_kernel[len(chunk_indices_bt), bs * heads](
        a_ptr=a_c,
        ad_ptr=ad,
        ai_ptr=ai,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices_bt,
        total_t=total_t,
        num_heads=heads,
        t_stride=total_t,
        BT=bt,
        num_warps=4,
        num_stages=3,
    )
    return ai
