"""The captured GDN chunk must preserve live and reusable prefix states across replays."""

from __future__ import annotations

from importlib import import_module
from typing import Any

import pytest
import torch

from kernels.ascend.gdn import GdnOperators
from kernels.ascend.gdn_triton import copy_rows
from layers.gdn.unit import PrefillChunk
from platforms.ascend import AclRecorder

npu: Any = import_module("torch_npu").npu
import_module("triton")
import_module("torch._dynamo")


@pytest.mark.parametrize(("capacity", "key_heads", "value_heads", "lengths"), [
    (128, 4, 8, (97, 128, 65, 127)),
    (512, 8, 16, (511, 257, 512, 413)),
])
def test_ragged_tail_and_changing_state_slots(capacity: int, key_heads: int, value_heads: int,
                                              lengths: tuple[int, ...]) -> None:
    npu.set_device(0)
    torch.manual_seed(8210)
    dtype, dim = torch.bfloat16, 128
    widths = (key_heads * dim, key_heads * dim, value_heads * dim)
    conv = torch.zeros(2, 4, 3, sum(widths), device="npu", dtype=dtype)
    reference = torch.randn(2, 4, value_heads, dim, dim, device="npu") * 0.02
    actual = reference.clone()
    ops = GdnOperators()
    sample = PrefillChunk(ops.chunk, capacity, conv, actual, copy_rows)
    recorder = AclRecorder(npu)
    with recorder.warmup():
        sample.forward()
    with recorder.capture() as graph:
        sample.output = sample.forward()
    sample.graph = graph
    try:
        for i, length in enumerate(lengths):
            x = torch.randn(length, sum(widths), device="npu", dtype=dtype) * 0.25
            g = -torch.rand(1, length, value_heads, device="npu") * 0.18
            beta = torch.rand(1, length, value_heads, device="npu", dtype=dtype)
            slot = torch.tensor([1 + i % 3], device="npu")
            offsets = torch.tensor([0, length], dtype=torch.int32, device="npu")
            q, k, v = x.split(widths, dim=-1)
            expected = ops.chunk(q.view(1, length, key_heads, dim), k.view(1, length, key_heads, dim),
                                 v.view(1, length, value_heads, dim), g, beta, reference[i % 2], slot,
                                 offsets, lengths=[length], save_intermediate=True)
            found = sample.replay(x, g, beta, actual[i % 2], slot)
            for want, result in zip(expected, found, strict=True):
                assert want is not None
                torch.testing.assert_close(result, want, rtol=0, atol=0)
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    finally:
        npu.synchronize()
        graph.close()


@pytest.mark.parametrize(("height", "width", "padded"), [(17, 5, False), (48, 64, False), (64, 32, True)])
def test_prefill_state_copy_preserves_other_slots(height: int, width: int, padded: bool) -> None:
    npu.set_device(0)
    torch.manual_seed(186)
    source = torch.randn(5, 3, height, width, device="npu", dtype=torch.bfloat16)
    storage = torch.randn(6, 3, width, height + (9 if padded else 0), device="npu")
    target = storage[..., :height].transpose(-1, -2)
    expected = storage.cpu()
    src = torch.tensor([4, 0, 3], dtype=torch.int32, device="npu")
    dst = torch.tensor([1, 5, 2], dtype=torch.int32, device="npu")
    expected[..., :height].transpose(-1, -2)[dst.cpu().long()] = source.cpu()[src.cpu().long()].float()
    copy_rows(source, target, src, dst, len(dst))
    torch.testing.assert_close(storage.cpu(), expected, rtol=0, atol=0)

    # An overlapping permutation reads the original source rows before any destination changes.
    expected_target = expected[..., :height].transpose(-1, -2)
    expected_target[dst.cpu().long()] = expected_target[:len(dst)].clone()
    copy_rows(target, target, None, dst, len(dst))
    torch.testing.assert_close(storage.cpu(), expected, rtol=0, atol=0)
