"""Assemble the FLA-NPU convolutions and delta-rule operators for the catalog."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from importlib import import_module
from itertools import accumulate
from types import ModuleType
from typing import Any

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class Chunks:
    source: torch.Tensor
    offsets: list[int]
    indices: list[int]
    device_offsets: torch.Tensor
    device_indices: torch.Tensor
    solve_indices: torch.Tensor


class GdnOperators:
    def __init__(self) -> None:
        self.chunks: Chunks | None = None

    @cached_property
    def fla(self) -> ModuleType:
        return import_module("fla_npu.ops.ascendc")

    @cached_property
    def solve_tril(self) -> Any:
        return import_module("kernels.ascend.gdn_solve_tril").solve_tril_bnsd

    def chunk_metadata(self, offsets: torch.Tensor, lengths: Sequence[int]) -> Chunks:
        if self.chunks is None or self.chunks.source is not offsets:
            cu = list(accumulate(lengths, initial=0)) if lengths else offsets.tolist()
            pairs = [value for i, (start, end) in enumerate(zip(cu, cu[1:]))
                     for chunk in range((end - start + 63) // 64) for value in (i, chunk)]
            # vLLM Ascend's first triangular solve groups 19 chunks of 64 per launch tile.
            solve_tile = 1216
            solve_pairs = [(i, block) for i, (start, end) in enumerate(zip(cu, cu[1:]))
                           for block in range((end - start + solve_tile - 1) // solve_tile)]
            self.chunks = Chunks(offsets, cu, pairs, offsets.to(torch.int64),
                                 torch.tensor(pairs, dtype=torch.int64, device=offsets.device).view(-1, 2),
                                 torch.tensor(solve_pairs, dtype=torch.int64, device=offsets.device).view(-1, 2))
        return self.chunks

    @staticmethod
    def gating(a_log: torch.Tensor, a: torch.Tensor, b: torch.Tensor,
               dt_bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        g = -a_log.float().exp() * F.softplus(a.float() + dt_bias.float())
        return g.unsqueeze(0), b.sigmoid().unsqueeze(0)

    def conv_prefill(self, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, activation: str | None,
                     states: torch.Tensor, has_initial_state: torch.Tensor, indices: torch.Tensor,
                     offsets: torch.Tensor, lengths: Sequence[int]) -> torch.Tensor:
        return self.fla.causal_conv1d_fn(
            x.T.contiguous(), weight, bias, conv_states=states, query_start_loc=offsets,
            cache_indices=indices.to(torch.int32), has_initial_state=has_initial_state,
            activation=activation, pad_slot_id=-1, null_block_id=0,
        ).T

    def conv_decode(self, qkvz: torch.Tensor, ba: torch.Tensor, states: torch.Tensor, weight: torch.Tensor,
                    bias: torch.Tensor | None, indices: torch.Tensor, qkv_dim: int, v_dim: int,
                    value_heads: int, value_dim: int, activation: str
                    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x, z = qkvz.split((qkv_dim, v_dim), dim=-1)
        b, a = ba.split(value_heads, dim=-1)
        x = self.fla.causal_conv1d_update(
            x.contiguous(), states, weight, bias=bias, activation=activation,
            conv_state_indices=indices.to(torch.int32), null_block_id=-1, out=torch.zeros_like(x),
        )
        return x, z.view(-1, value_heads, value_dim), b, a

    def chunk(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor,
              states: torch.Tensor, indices: torch.Tensor, offsets: torch.Tensor, *,
              lengths: Sequence[int] = (), save_intermediate: bool = True,
              fixed_chunks: list[Chunks] | None = None, direct_initial: bool = False
              ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        meta = fixed_chunks[0] if fixed_chunks else self.chunk_metadata(offsets, lengths)
        if fixed_chunks is not None and not fixed_chunks:
            fixed_chunks.append(meta)
        chunk_size = 64
        from kernels.ascend.gdn_triton import copy_rows

        if direct_initial:
            initial = states.transpose(-1, -2)
        else:
            initial = states.new_empty((len(indices), states.shape[1], states.shape[3], states.shape[2]))
            copy_rows(states, initial.transpose(-1, -2), indices, None, len(indices))
        # The installed A3 operators expose the stages separately. Keep the
        # recurrent state in FP32 and retain chunk boundaries for the radix cache.
        from kernels.ascend.gdn_triton import pack_prefill, prep_gb_bnsd

        qh, kh, vh = pack_prefill(q, k, v)
        gh, bh = prep_gb_bnsd(g, beta, meta.device_offsets, meta.device_indices)
        varlen = {"cu_seqlens": meta.offsets, "chunk_indices": meta.indices}
        a = self.fla.chunk_scaled_dot_kkt(kh, gh, bh, chunk_size=chunk_size, **varlen)
        # Ascend's SolveTri can return invalid coefficients for ragged chunks.
        # Use the FP32-input Triton solve and cast only the inverse.
        a = self.solve_tril(a, meta.device_offsets, meta.solve_indices, meta.device_indices, output_dtype=v.dtype)
        w, u = self.fla.recompute_w_u_fwd(kh, vh, bh, a, chunk_size, g=gh, **varlen)
        h, values, final = self.fla.chunk_fwd_h(
            kh, w, u, g=gh, initial_state=initial, output_final_state=True, **varlen)
        out = self.fla.chunk_fwd_o(qh, kh, values, h, q.shape[-1] ** -0.5,
                                   g=gh, output_layout="BNSD",
                                   **varlen)
        final = final.transpose(-1, -2)
        if not direct_initial:
            copy_rows(final, states, None, indices, len(indices))
        return out.transpose(1, 2), final, h.transpose(-1, -2) if save_intermediate else None

    def recurrent(self, qkv: torch.Tensor, a: torch.Tensor, b: torch.Tensor, a_log: torch.Tensor,
                  dt_bias: torch.Tensor, scale: float, states: torch.Tensor, indices: torch.Tensor,
                  value_heads: int, value_dim: int) -> torch.Tensor:
        from kernels.ascend.gdn_triton import gates, pack_qkv

        key_heads = (qkv.shape[-1] // value_dim - value_heads) // 2
        q, k, v = pack_qkv(qkv, key_heads, value_heads, value_dim)
        g, beta = gates(a_log, a, b, dt_bias)
        # FLA expects a leading offset followed by one length per sequence.
        # Captured buckets can have unused lanes with no recurrent state.
        active = indices >= 0
        seq_lengths = torch.cat((torch.zeros(1, device=q.device, dtype=torch.int32), active.to(torch.int32)))
        out = self.fla.recurrent_gated_delta_rule(
            q, k, v, states, beta=beta.squeeze(0), scale=scale,
            actual_seq_lengths=seq_lengths,
            ssm_state_indices=indices.to(torch.int32), g=g.squeeze(0),
        )
        return out.masked_fill(~active[:, None, None], 0).unsqueeze(0)

    @staticmethod
    def l2norm(x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.square().sum(dim=-1, keepdim=True) + 1e-6)).to(x.dtype)

    @staticmethod
    def track(conv: torch.Tensor, temporal: torch.Tensor, indices: torch.Tensor, mask: torch.Tensor,
              dst: torch.Tensor) -> None:
        from kernels.ascend.gdn_triton import track_states

        track_states(conv, temporal, indices, mask, dst)
