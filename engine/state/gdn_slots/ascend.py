"""Copy or clear only the selected GDN pool slots on Ascend."""

# Triton resolves its constexpr annotations.
# pyright: reportInvalidTypeForm=false

from functools import cache
from importlib import import_module
from typing import Any

import torch

triton: Any = import_module("triton")
tl: Any = import_module("triton.language")


@triton.jit(do_not_specialize=["slots"])
def _init_slots(pool, src, dst, slots, layers: tl.constexpr, layer_stride: tl.constexpr,
                slot_width: tl.constexpr, tile_width: tl.constexpr, tiles_per_slot: tl.constexpr):
    offsets = tl.arange(0, tile_width)
    for work in range(tl.program_id(0), slots * layers * tiles_per_slot, tl.num_programs(0)):
        tile = work % tiles_per_slot
        row = work // tiles_per_slot % slots
        layer = work // (tiles_per_slot * slots)
        at = layer.to(tl.int64) * layer_stride + tile * tile_width + offsets
        valid = tile * tile_width + offsets < slot_width
        to = tl.load(dst + row).to(tl.int64) * slot_width
        if src is not None:
            old = tl.load(src + row).to(tl.int64) * slot_width
            value = tl.load(pool + at + old, valid, other=0)
        else:
            value = tl.full((tile_width,), 0, pool.dtype.element_ty)
        tl.store(pool + at + to, value, valid)


@cache
def _vector_cores(device: int | None) -> int:
    return int(triton.runtime.driver.active.utils.get_device_properties(device)["num_vectorcore"])


def init_slots(pool: torch.Tensor, dst: torch.Tensor, src: torch.Tensor | None = None) -> None:
    """Write only the named recurrent slots; copy sources are disjoint from destinations."""
    if not dst.numel() or not pool.numel():
        return
    cores = _vector_cores(pool.device.index)
    width, tile = pool.stride(1), 8192
    tiles = triton.cdiv(width, tile)
    _init_slots[(min(cores, dst.numel() * pool.shape[0] * tiles),)](
        pool, src, dst, dst.numel(), pool.shape[0], pool.stride(0), width, tile, tiles)
