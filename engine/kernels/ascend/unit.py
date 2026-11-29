"""Use torch_npu's CANN operators with the A3 block-table layout used by vLLM Ascend."""

from __future__ import annotations

from importlib import import_module
from importlib.util import find_spec
from itertools import pairwise
from typing import Any

import torch
import torch.nn.functional as F

from core.contracts.kernels import Implementation, KernelFn, Solution
from kernels.ascend.attention import DecodeTasks


class Operators:
    def __init__(self, catalog: Any) -> None:
        self.ops = import_module("torch_npu")
        self.catalog = catalog
        self.mask: torch.Tensor | None = None

    def attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, blocks: torch.Tensor, ends: list[int],
                  lengths: list[int], scale: float, causal: bool, *,
                  capture: dict[str, Any] | None = None, window: int | None = None,
                  force_bsnd: bool = False) -> torch.Tensor:
        if causal and (self.mask is None or self.mask.device != q.device):
            self.mask = torch.ones((2048, 2048), dtype=torch.bool).triu_(1).to(q.device)
        qn, kn, vn = q.contiguous(), k.flatten(2), v.flatten(2)
        sizes = [end - start for start, end in pairwise((0, *ends))] if causal or force_bsnd else []
        width = max(sizes, default=0)
        # A3's TND paged causal kernel can produce incorrect output for short
        # extensions wider than eight positions. BSND uses each row's query count.
        # The A3 windowed causal FIA kernel needs two query positions to align the
        # mask to the right-hand KV boundary. An extra leading query cannot influence the real one.
        singleton = causal and width == 1 and len(sizes) == len(q)
        window_singleton = singleton and window is not None
        if singleton and window is None:
            # The last query can see the entire live KV extent, including its own position.
            causal = False
        short_extend = force_bsnd or window_singleton or 8 < width <= 16
        ragged = short_extend and len(q) != len(sizes) * width
        if window_singleton:
            qn = torch.stack((torch.zeros_like(qn), qn), dim=1)
        elif ragged:
            qn = torch.stack([F.pad(row, (0, 0, 0, 0, 0, width - count))
                              for row, count in zip(qn.split(sizes), sizes, strict=True)])
        elif short_extend:
            qn = qn.view(len(sizes), width, q.shape[1], q.shape[2])
        args = dict(input_layout="BSND" if short_extend else "TND", block_table=blocks, block_size=k.shape[1],
                    actual_seq_lengths=[2] * len(sizes) if window_singleton else (sizes if short_extend else ends),
                    num_heads=q.shape[1], num_key_value_heads=k.shape[2], scale=scale, sparse_mode=3 if causal else 0,
                    atten_mask=self.mask if causal else None)
        if window is not None:
            args.update(sparse_mode=4 if causal else 0, pre_tokens=window, next_tokens=0 if causal else 2147483647)
        if capture is not None:
            tasks = capture.get("tasks")
            if tasks is None:
                tasks = DecodeTasks(self.ops, qn, kn, vn, args, blocks.shape[1] * k.shape[1], lengths)
                capture.update(tasks=tasks, update=tasks.update)
            output = tasks.attention(qn, kn, vn, args, lengths)
        else:
            output, _ = self.ops.npu_fused_infer_attention_score(qn, kn, vn, actual_seq_lengths_kv=lengths, **args)
        if window_singleton:
            return output[:, 1].contiguous()
        if ragged:
            return torch.cat([output[row, :count] for row, count in enumerate(sizes)])
        return output.view_as(q)

    def store(self, k_cache: torch.Tensor, v_cache: torch.Tensor, slots: torch.Tensor,
              k: torch.Tensor, v: torch.Tensor) -> None:
        # The catalog registers this solution for the A3 page size.
        self.ops.npu_scatter_pa_kv_cache(key=k.contiguous(), value=v.contiguous(),
                                        key_cache=k_cache.unflatten(0, (-1, 128)),
                                        value_cache=v_cache.unflatten(0, (-1, 128)),
                                        slot_mapping=slots.contiguous(), cache_mode="Norm")

    def rms(self, x: torch.Tensor, w: torch.Tensor, eps: float, residual: torch.Tensor | None = None
            ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            return self.ops.npu_rms_norm(x, w, eps)[0]
        normed, _, summed = self.ops.npu_add_rms_norm(x, residual, w, eps)
        return normed, summed

    def gemma_rms(self, x: torch.Tensor, w: torch.Tensor, eps: float, residual: torch.Tensor | None = None
                  ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            return self.ops.npu_gemma_rms_norm(x, w, eps)[0]
        summed = x + residual
        return self.ops.npu_gemma_rms_norm(summed, w, eps)[0], summed

    def rms_gated(self, x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None, z: torch.Tensor | None = None,
                  eps: float = 1e-6, group_size: int | None = None, norm_before_gate: bool = True,
                  upcast: bool = True) -> torch.Tensor:
        if (z is None or bias is not None or group_size is not None or not norm_before_gate or not upcast
                or not x.numel() or x.stride(-1) != 1 or z.ndim not in (2, 3)
                or z.stride(-1) != 1 or z.stride(-2) != x.shape[-1] or z.shape[-1] != x.shape[-1]
                or z.numel() != x.numel() or not w.is_contiguous()
                or not (x.ndim == 2 or (x.ndim == 3 and z.ndim == 3 and x.shape == z.shape))):
            definition = self.catalog.definition("norm.rms_gated@1")
            return self.catalog.resolve(definition.reference)(x, w, bias, z, eps, group_size, norm_before_gate, upcast)
        from kernels.ascend.gdn_triton import rms_silu

        return rms_silu(x, w, z, eps)


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        if not any("ascend" in device.capabilities for device in ctx.platform.devices()):
            return
        ops = Operators(ctx.use("kernels.catalog@1"))

        def register(name: str, fn: KernelFn, shapes: dict[str, list[int]], *, capturable: bool = True) -> None:
            solution = Solution(f"ascend.{name}", name, f"{fn.__module__}:{fn.__name__}", library="torch_npu",
                                requires=["ascend"], shapes=shapes, capturable=capturable)
            ctx.register("kernels.catalog@1", Implementation(solution, fn), label=f"solution {solution.id}")

        layout = {"fp32": [0], "kv_as_q": [1], "page_size": [128], "head_dim": [64, 128, 256]}
        register("attn.block_paged@1", ops.attention, layout)
        register("kv.store@1", ops.store, layout)
        register("norm.rms@1", ops.rms, {"fp32": [0]})
        register("norm.gemma_rms@1", ops.gemma_rms, {})
        register("act.silu_and_mul@1", ops.ops.npu_swiglu, {"fp32": [0]})
        if find_spec("triton") is not None:
            from kernels.ascend.sampling import accept as ascend_accept, sample as ascend_sample

            register("sample.seeded@1", ascend_sample, {}, capturable=False)
            register("spec.accept@1", ascend_accept, {}, capturable=False)
        if find_spec("fla_npu") is not None and find_spec("triton") is not None:
            from kernels.ascend.gdn import GdnOperators
            from kernels.ascend.gdn_triton import copy_rows
            from kernels.ascend.gdn_verify import commit, verify_conv, verify_rule

            gdn = GdnOperators()
            shape = {"fp32": [0], "conv_as_x": [1], "conv_width_first": [1], "head_k_dim": [128], "head_v_dim": [128]}
            register("gdn.conv1d_fn@1", gdn.conv_prefill, shape, capturable=False)
            register("gdn.chunk_delta_rule@1", gdn.chunk, shape, capturable=False)
            register("gdn.copy_rows@1", copy_rows, shape)
            register("gdn.gating@1", gdn.gating, shape)
            register("gdn.qkvzba_conv1d_update@1", gdn.conv_decode, shape)
            register("gdn.packed_decode@1", gdn.recurrent, shape)
            register("gdn.track_states@1", gdn.track, shape)
            register("norm.rms_gated@1", ops.rms_gated, {"hidden": [64, 128, 256]})
            register("gdn.verify_conv1d_update@1", verify_conv, shape)
            register("gdn.verify_recurrent@1", verify_rule, shape)
            register("gdn.commit_states@1", commit, shape)
