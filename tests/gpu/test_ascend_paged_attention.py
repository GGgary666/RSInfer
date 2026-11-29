"""Ascend paged attention must attend the same query positions across layouts."""

from __future__ import annotations

from importlib import import_module
from importlib.util import find_spec
from itertools import accumulate
from typing import Any

import pytest
import torch

from kernels.ascend.unit import Operators

PAGE_SIZE = 128
npu: Any = import_module("torch_npu").npu
# Keep the backend loaded through pytest's import isolation and NPU graph shutdown.
if find_spec("triton") is not None:
    import_module("triton")
import_module("torch._dynamo")


@pytest.mark.parametrize("heads,kv_heads,head_dim,counts,lengths,window", [
    (16, 2, 256, (9,), (1834,), None),
    (16, 2, 256, (16, 16, 16), (1031, 4096, 16297), None),
    (16, 2, 256, (1, 9, 4), (1834, 3333, 16321), None),
    (8, 4, 128, (6, 6, 6), (32, 481, 2800), None),
    (8, 2, 128, (1,), (640,), 512),
    (8, 2, 128, (1, 1, 1), (1, 571, 897), 255),
    (16, 4, 128, (1,), (4097,), 1024),
    (8, 2, 128, (1, 1), (387, 350), None),
    (16, 2, 256, (1,), (8194,), None),
])
@pytest.mark.parametrize("force_bsnd", [False, True])
def test_paged_causal_attention_keeps_the_query_span(
    heads: int, kv_heads: int, head_dim: int, counts: tuple[int, ...], lengths: tuple[int, ...], window: int | None,
    force_bsnd: bool,
) -> None:
    npu.set_device(0)
    torch.manual_seed(27577)
    device, dtype = torch.device("npu", 0), torch.bfloat16
    sizes = [(length + PAGE_SIZE - 1) // PAGE_SIZE for length in lengths]
    page_ends = list(accumulate(sizes))
    table = torch.tensor(
        [list(range(end - count, end)) + [0] * (max(sizes) - count)
         for end, count in zip(page_ends, sizes, strict=True)],
        dtype=torch.int32, device=device,
    )
    keys = torch.randn((sum(sizes), PAGE_SIZE, kv_heads, head_dim), dtype=dtype, device=device)
    values = torch.randn_like(keys)
    q = torch.randn((sum(counts), heads, head_dim), dtype=dtype, device=device)
    scale = head_dim ** -0.5
    query_ends = list(accumulate(counts))
    ops = Operators(None)

    def reference(current: list[int]) -> torch.Tensor:
        expected: list[torch.Tensor] = []
        for queries, steps, end, count, length in zip(
            q.split(counts), counts, page_ends, sizes, current, strict=True,
        ):
            queries = queries.float().transpose(0, 1)
            key, value = [
                tensor[end - count:end].flatten(0, 1)[:length].transpose(0, 1).float()
                .repeat_interleave(heads // kv_heads, dim=0)
                for tensor in (keys, values)
            ]
            row_positions = torch.arange(length - steps, length, device=device)
            col_positions = torch.arange(length, device=device)
            mask = col_positions[None, :] > row_positions[:, None]
            if window is not None:
                mask |= col_positions[None, :] < row_positions[:, None] - window
            logits = torch.bmm(queries, key.transpose(1, 2)) * scale
            reduced = torch.bmm(logits.masked_fill(mask, float("-inf")).softmax(-1), value)
            expected.append(reduced.transpose(0, 1))
        return torch.cat(expected)

    def check(output: torch.Tensor, current: list[int]) -> None:
        expected = reference(current)
        for actual, want in zip(output.split(counts), expected.split(counts), strict=True):
            error = (actual.float() - want).norm() / want.norm()
            assert float(error) < 0.009

    metadata: dict[str, Any] = {}
    actual = list(lengths)
    check(ops.attention(q, keys, values, table, query_ends, actual, scale, True, window=window, force_bsnd=force_bsnd), actual)
    ops.attention(q, keys, values, table, query_ends, actual, scale, True, window=window, force_bsnd=force_bsnd, capture=metadata)
    graph = npu.NPUGraph()
    with npu.graph(graph, stream=npu.Stream(device=device)):
        captured = ops.attention(q, keys, values, table, query_ends, actual, scale, True, window=window, force_bsnd=force_bsnd, capture=metadata)
    try:
        graph.replay()
        check(captured, actual)
        shortened = [max(steps, length - 3) for steps, length in zip(counts, actual, strict=True)]
        metadata["update"](shortened)
        graph.replay()
        check(captured, shortened)
        npu.synchronize()
    finally:
        graph.reset()
