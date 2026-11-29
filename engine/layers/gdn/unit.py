# Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
"""``layers.gdn``: the linear-attention (GDN) shell with its backend (``layers.gdn@1``). Adapted
from SGLang's ``RadixLinearAttention`` and ``GDNAttnBackend`` (srt/layers/attention/linear/
gdn_backend.py, hybrid_linear_attn_backend.py, e838360; LICENSE.sglang), the plain paths without
speculation or state tracking. ``prepare`` is ``_forward_metadata`` (``query_start_loc``,
``mamba_cache_indices``) plus ``has_initial_state``; ``forward`` is ``forward_decode`` /
``forward_extend`` (prefill and mixed steps, as SGLang's MIXED mode), with the solutions
``resolve`` fixed at start from ``gdn.backend`` and its per-phase overrides. It takes the layer's
two input projections as they come out of the GEMMs, as SGLang's CUDA path hands them over
(``Qwen3_5GatedDeltaNet.forward``): a decode step unpacks them in the kernel that steps the conv
(``fused_qkvzba_causal_conv1d_update_contiguous``) and reads q, k and v from the packed result
(``packed_decode``); a prefill step works on views of them
(``qwen3_5_gdn_prefill_projection_views``).

For the prefix cache it keeps a row's state where the step's ``StateTrack`` says, in another slot
(doc/specs/prefix-cache.md; SGLang's ``mamba_track_*`` of the ``extra_buffer`` strategy,
hybrid_linear_attn_backend.py and gdn_backend.py): inside a prefill chunk from the chunk kernel's
state before each chunk of 64 (``h``) and from the input before the conv
(``_track_mamba_state_extend``, ``_init_track_conv_indices``); at the end of a row's input, its own
slot copied over, every layer in one kernel after the last GDN layer when it decodes
(``_track_mamba_state_decode``), in the graph too. At the end of a prefill row we copy its conv state
as well, where SGLang reads the window from the input: the same values once the row has as many
tokens as the window, and right for a shorter one.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from core.contracts.plan import GRAPH, GDNBackend, PersistentBatch, PlanKey
from core.contracts.records import BatchPlan
from core.contracts.state import StateDecl
from layers.solutions import Kernels

KIND = "gdn.slots"
FLA_CHUNK = 64
"""The chunk of ``gdn.chunk_delta_rule@1``: its ``h`` has the state before each one."""
PAD_SLOT = -1
"""SGLang's ``pad_slot_id``, the slot of a padded lane: a kernel reads and writes no state for it,
and what it returns for the lane is undefined."""


def on_device(values: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Host ``values`` on ``device`` without waiting for the work queued there: from pinned memory,
    ``non_blocking``, as SGLang's ``ForwardBatch`` copies its inputs. A blocking copy would wait
    for the step still running, and so would the next step's preparation."""
    if device.type not in ("cuda", "npu"):
        return values.to(device)
    return values.pin_memory().to(device, non_blocking=True)


@dataclass(frozen=True)
class GraphBinding:
    """``Binding``: the fixed metadata buffers of the graph buckets; an eager step's are its own."""

    generation: int
    tensors: Mapping[str, torch.Tensor]

    def buffers(self) -> Mapping[str, torch.Tensor]:
        return self.tensors


@dataclass(frozen=True)
class Metadata:
    decode: bool
    query_start_loc: torch.Tensor
    mamba_cache_indices: torch.Tensor
    has_initial_state: torch.Tensor
    extend_seq_lens_cpu: Sequence[int] = ()
    graph: bool = False
    """The metadata of a graph bucket: fixed buffers, filled before each replay."""
    track: Track | None = None
    """The step's ``StateTrack`` rows (in a graph bucket always there, masked)."""
    verify: bool = False
    """A verify step (doc/specs/mtp.md): each row's ``steps`` tokens, states kept after each in the
    intermediate buffers at the row's lane (``lanes``), committed after the acceptance (``commit``)."""
    steps: int = 0
    lanes: torch.Tensor | None = None


@dataclass(frozen=True)
class Track:
    """Pool slots (an item ``i`` is slot ``i + 1``) and indices, on the device."""

    mask: torch.Tensor | None = None
    """Decode: per lane, whether it keeps its state; ``dst`` per lane (0, padding, where not)."""
    dst: torch.Tensor | None = None
    final_src: torch.Tensor | None = None
    """Prefill: rows that keep their state at the end of their input: from their slot ..."""
    final_dst: torch.Tensor | None = None
    """... to these."""
    h_src: torch.Tensor | None = None
    """Prefill: rows that keep a state inside their input: from these entries of ``h`` ..."""
    h_dst: torch.Tensor | None = None
    """... to these slots, with the conv window of the input before the position."""
    conv_window: torch.Tensor | None = None
    """``[h rows, conv width - 1]``: the input tokens of that window."""


class PrefillChunk:
    """One row's gated delta-rule graph; zero beta and log-decay preserve state across padding."""

    def __init__(self, chunk: Any, capacity: int, conv: torch.Tensor, temporal: torch.Tensor,
                 copy_rows: Callable[..., None] | None = None) -> None:
        self.chunk, self.capacity = chunk, capacity
        self.copy_rows = copy_rows
        vh, vd, kd = temporal.shape[-3:]
        channels = conv.shape[-1]
        kh = (channels - vh * vd) // (2 * kd)
        self.x = torch.zeros(capacity, channels, device=conv.device, dtype=conv.dtype)
        q, k, v = self.x.split((kh * kd, kh * kd, vh * vd), dim=-1)
        self.qkv = (q.view(1, capacity, kh, kd), k.view(1, capacity, kh, kd), v.view(1, capacity, vh, vd))
        self.g = torch.zeros(1, capacity, vh, device=conv.device, dtype=torch.float32)
        self.beta = torch.zeros_like(self.g, dtype=conv.dtype)
        self.state = (torch.zeros_like(temporal[0, :1]) if copy_rows is None else
                      temporal.new_zeros((1, vh, kd, vd)).transpose(-1, -2))
        self.slot = torch.zeros(1, device=conv.device, dtype=torch.int64)
        self.offsets = torch.tensor([0, capacity], device=conv.device, dtype=torch.int32)
        self.metadata: list[Any] = []
        self.graph: Any = None
        self.output: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def forward(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.chunk(*self.qkv, self.g, self.beta, self.state, self.slot, self.offsets,
                          lengths=[self.capacity], save_intermediate=True, fixed_chunks=self.metadata,
                          **({"direct_initial": True} if self.copy_rows is not None else {}))

    def replay(self, x: torch.Tensor, g: torch.Tensor, beta: torch.Tensor, states: torch.Tensor,
               slots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.output is not None
        n = x.shape[0]
        self.x[:n].copy_(x)
        self.g[:, :n].copy_(g)
        self.beta[:, :n].copy_(beta)
        if n != self.capacity:
            self.x[n:].zero_()
            self.g[:, n:].zero_()
            self.beta[:, n:].zero_()
        if self.copy_rows is None:
            torch.index_select(states, 0, slots.to(torch.int64), out=self.state)
        else:
            self.copy_rows(states, self.state, slots, None, len(slots))
        self.graph.replay()
        out, final, h = self.output
        if self.copy_rows is None:
            states.index_copy_(0, slots.to(torch.int64), final)
        else:
            self.copy_rows(final, states, None, slots, len(slots))
        return out[:, :n], final, h[:, :(n + FLA_CHUNK - 1) // FLA_CHUNK]


class GDNAttnBackend:
    """``layers.gdn@1``."""

    def __init__(self, kernels: Kernels, states: Any, dtype: str, speculative: bool = False,
                 conv_width_first: bool = False) -> None:
        self.kernels = kernels
        self.states = states
        self.speculative = speculative
        """Speculation is on (``spec.algorithm``): the verify step's kernels are resolved too."""
        self.dtype = dtype
        self.conv_width_first = conv_width_first
        """The activations' dtype (``model.dtype``): some kernels take bf16 / fp16 only, and some want
        the conv state in the activations' dtype."""
        self.forward_metadata: Metadata | None = None
        self.graph_metadata: dict[int, Metadata] = {}
        self.verify_metadata: dict[int, Metadata] = {}
        """Graph buckets of verify steps (doc/specs/mtp.md), by rows."""
        self.generation = 0
        self.graph_buffers: dict[str, torch.Tensor] = {}
        self.prefill_chunks: dict[int, PrefillChunk] = {}
        self.prefill_valid: Callable[[], bool] | None = None
        self.replay_prefill = False
        self.tracked: set[int] = set()
        """Buckets whose last replay kept states: their mask is cleared before the next one."""
        self._verify_h2d_cols: dict[int, torch.Tensor] = {}
        self._verify_h2d_mask: dict[int, torch.Tensor] = {}
        self._verify_cursor = 0
        self._deferred_prepare: tuple[PersistentBatch, BatchPlan, PlanKey] | None = None

    def prepare_proposal(self, batch: PersistentBatch, plan: BatchPlan, key: PlanKey) -> None:
        self._deferred_prepare = (batch, plan, key)

    def prepare_target(self) -> None:
        pending, self._deferred_prepare = self._deferred_prepare, None
        if pending is not None:
            self.prepare(*pending)

    @property
    def binding(self) -> GraphBinding:
        return GraphBinding(self.generation, self.graph_buffers)

    def resolve(self, states: Sequence[StateDecl]) -> Mapping[str, Mapping[str, str]]:
        tensors = next(d.tensors for d in states if d.kind == KIND)
        _, head_v_dim, head_k_dim = tensors["temporal"][0]
        shape = {"head_k_dim": head_k_dim, "head_v_dim": head_v_dim, "fp32": int(self.dtype == "f32"),
                 "conv_as_x": int(tensors["conv"][1] == self.dtype),
                 "conv_width_first": int(self.conv_width_first)}
        decode = {"gdn.qkvzba_conv1d_update@1": shape, "gdn.packed_decode@1": shape, "gdn.track_states@1": shape}
        if self.speculative:  # a verify step runs with the decode backend
            decode |= {"gdn.verify_conv1d_update@1": shape, "gdn.verify_recurrent@1": shape,
                       "gdn.commit_states@1": shape}
        return self.kernels.resolve({
            "prefill": {"gdn.conv1d_fn@1": shape, "gdn.gating@1": shape, "gdn.chunk_delta_rule@1": shape,
                        **({"gdn.copy_rows@1": shape} if self.conv_width_first else {})},
            "decode": decode})

    def prepare(self, batch: PersistentBatch, plan: BatchPlan, key: PlanKey) -> None:
        self.replay_prefill = key.phase == "prefill" and self.prefill_valid is not None and self.prefill_valid()
        mapping = batch.binding.buffers()[f"slots.{KIND}"]
        device = mapping.device
        if key.bucket and plan.draft_tokens:
            self.forward_metadata = self._verify_bucket(batch, plan, key.bucket, mapping)
            return
        if key.bucket:
            # The bucket's fixed buffers; a padded lane has no slot (PAD_SLOT), as SGLang's padded
            # rows (MambaAttnBackendBase._replay_metadata): lanes sharing one slot would race on it.
            size, n = key.bucket, len(plan.rows)
            m = self.graph_metadata.get(size)
            if m is None:
                mask = torch.zeros(size, dtype=torch.bool, device=device)
                dst = torch.zeros(size, dtype=mapping.dtype, device=device)
                m = Metadata(True, torch.arange(size + 1, dtype=torch.int32, device=device),
                             torch.zeros(size, dtype=mapping.dtype, device=device),
                             torch.zeros(size, dtype=torch.bool, device=device), graph=True, track=Track(mask, dst))
                self.graph_metadata[size] = m
                self.graph_buffers.update({f"{size}.query_start_loc": m.query_start_loc,
                                           f"{size}.mamba_cache_indices": m.mamba_cache_indices,
                                           f"{size}.track_mask": mask, f"{size}.track_dst": dst})
                self.generation += 1
            m.mamba_cache_indices[n:].fill_(PAD_SLOT)
            if n:
                rows = on_device(torch.tensor(list(plan.rows.values()), dtype=torch.int64) + 1, device)
                m.mamba_cache_indices[:n].copy_(mapping[rows])
            lanes = self._decode_track(batch, plan, size)
            if lanes is not None or size in self.tracked:  # the last replay of this bucket kept states
                mask, dst = lanes or ([False] * size, [0] * size)
                assert m.track is not None and m.track.mask is not None and m.track.dst is not None
                m.track.mask.copy_(on_device(torch.tensor(mask), device))
                m.track.dst.copy_(on_device(torch.tensor(dst, dtype=mapping.dtype), device))
                self.tracked.discard(size)
                if lanes is not None:
                    self.tracked.add(size)
            self.forward_metadata = m
            return
        rows = on_device(torch.tensor(list(plan.rows.values()), dtype=torch.int64), device)
        extend = on_device(torch.tensor(list(plan.num_tokens.values()), dtype=torch.int32), device)
        prefix = on_device(torch.tensor(list(plan.positions.values()), dtype=torch.int64), device)
        bs = rows.shape[0]
        decode = plan.phase == "decode"
        if decode and plan.draft_tokens:  # a verify step: SGLang's TARGET_VERIFY metadata
            steps = plan.draft_tokens
            lanes = self._decode_track(batch, plan, bs)
            track = None if lanes is None else Track(on_device(torch.tensor(lanes[0]), device),
                                                     on_device(torch.tensor(lanes[1], dtype=mapping.dtype), device))
            self.forward_metadata = Metadata(
                True, torch.arange(bs + 1, dtype=torch.int32, device=device) * steps, mapping[rows + 1], prefix > 0,
                [steps] * bs, track=track, verify=True, steps=steps, lanes=torch.arange(bs, device=device))
            return
        if decode:
            query_start_loc = torch.arange(0, bs + 1, dtype=torch.int32, device=device)
        else:
            query_start_loc = torch.cat([torch.zeros(1, dtype=torch.int32, device=device),
                                         torch.cumsum(extend, dim=0, dtype=torch.int32)])
        # get_mamba_indices: req_index_to_mamba_index_mapping[req_pool_indices]
        cache_indices = mapping[rows + 1]
        if decode:
            lanes = self._decode_track(batch, plan, bs)
            track = None if lanes is None else Track(on_device(torch.tensor(lanes[0]), device),
                                                     on_device(torch.tensor(lanes[1], dtype=mapping.dtype), device))
        else:
            track = self._prefill_track(batch, plan, mapping, device)
        self.forward_metadata = Metadata(decode, query_start_loc, cache_indices, prefix > 0,
                                         [int(n) for n in plan.num_tokens.values()], track=track)

    def _verify_bucket(self, batch: PersistentBatch, plan: BatchPlan, size: int, mapping: torch.Tensor) -> Metadata:
        """A verify bucket's fixed buffers (``MambaAttnBackendBase._replay_metadata`` in ``TARGET_VERIFY``):
        a padded lane has no slot (``PAD_SLOT``); its tracking lanes as a decode bucket's."""
        device, steps, n = mapping.device, plan.draft_tokens, len(plan.rows)
        m = self.verify_metadata.get(size)
        if m is None:
            m = Metadata(True, torch.arange(size + 1, dtype=torch.int32, device=device) * steps,
                         torch.zeros(size, dtype=mapping.dtype, device=device),
                         torch.zeros(size, dtype=torch.bool, device=device), [steps] * size, graph=True,
                         track=Track(torch.zeros(size, dtype=torch.bool, device=device),
                                     torch.zeros(size, dtype=mapping.dtype, device=device)),
                         verify=True, steps=steps, lanes=torch.arange(size, device=device))
            self.verify_metadata[size] = m
            assert m.track is not None and m.track.mask is not None and m.track.dst is not None
            self.graph_buffers.update({f"verify.{size}.query_start_loc": m.query_start_loc,
                                       f"verify.{size}.mamba_cache_indices": m.mamba_cache_indices,
                                       f"verify.{size}.track_mask": m.track.mask, f"verify.{size}.track_dst": m.track.dst})
            self.generation += 1
        assert m.track is not None and m.track.mask is not None and m.track.dst is not None
        lanes = self._decode_track(batch, plan, size)
        mask, dst = lanes or ([False] * size, [0] * size)
        if device.type == "npu":
            # The slot ledger is current before prepare. One host transfer replaces a
            # gather and separate slot and tracking updates on the graph stream.
            ids = batch.ids(KIND)
            slots = [ids[int(r)][0] + 1 if r != -1 else 0 for r in plan.rows.values()]
            slots += [PAD_SLOT] * (size - n)
            cols_ring = self._verify_h2d_cols.get(size)
            mask_ring = self._verify_h2d_mask.get(size)
            if cols_ring is None or cols_ring.dtype != mapping.dtype or mask_ring is None:
                cols_ring = self._verify_h2d_cols[size] = torch.empty((8, 2, size), dtype=mapping.dtype, pin_memory=True)
                mask_ring = self._verify_h2d_mask[size] = torch.empty((8, size), dtype=torch.bool, pin_memory=True)
            ring_idx = self._verify_cursor % 8
            self._verify_cursor += 1
            cols_pin = cols_ring[ring_idx]
            mask_pin = mask_ring[ring_idx]
            cols_arr = cols_pin.numpy()
            cols_arr[0] = slots
            cols_arr[1] = dst
            mask_pin.numpy()[:] = mask
            m.mamba_cache_indices.copy_(cols_pin[0], non_blocking=True)
            m.track.dst.copy_(cols_pin[1], non_blocking=True)
            m.track.mask.copy_(mask_pin, non_blocking=True)
        else:
            m.mamba_cache_indices[n:].fill_(PAD_SLOT)
            if n:
                rows = on_device(torch.tensor(list(plan.rows.values()), dtype=torch.int64) + 1, device)
                m.mamba_cache_indices[:n].copy_(mapping[rows])
            m.track.mask.copy_(on_device(torch.tensor(mask), device))
            m.track.dst.copy_(on_device(torch.tensor(dst, dtype=mapping.dtype), device))
        return m

    def _decode_track(self, batch: PersistentBatch, plan: BatchPlan, lanes: int) -> tuple[list[bool], list[int]] | None:
        """Per lane (the plan's rows, then padding), whether it keeps its state and where;
        ``None``: no row does."""
        rows, dst, _ = batch.track(KIND)
        lane = {int(r): i for i, r in enumerate(plan.rows.values())}
        # Only the plan's rows: a graph's warm-up and capture run the padding row, while the batch
        # still has the last step's StateTrack.
        kept = [(lane[r], d) for r, d in zip(rows, dst, strict=True) if r in lane]
        if not kept:
            return None
        mask, slots = [False] * lanes, [0] * lanes
        for i, d in kept:
            mask[i], slots[i] = True, d + 1
        return mask, slots

    def _prefill_track(self, batch: PersistentBatch, plan: BatchPlan, mapping: torch.Tensor,
                       device: torch.device) -> Track | None:
        """``_init_track_ssm_indices`` and ``_init_track_conv_indices``: where each tracked row's
        state comes from."""
        rows, dst, upto = batch.track(KIND)
        if not rows:
            return None
        lane = {int(r): i for i, r in enumerate(plan.rows.values())}
        positions = [int(p) for p in plan.positions.values()]
        lengths = [int(n) for n in plan.num_tokens.values()]
        starts = [0]
        chunks = [0]
        for n in lengths:
            starts.append(starts[-1] + n)
            chunks.append(chunks[-1] + (n - 1) // FLA_CHUNK + 1)
        width = self.states.bind(self.states.pools()[2]).buffers()["conv"].shape[-2 if self.conv_width_first else -1]
        final_src: list[int] = []
        final_dst: list[int] = []
        h_src: list[int] = []
        h_dst: list[int] = []
        window: list[list[int]] = []
        for r, d, at in zip(rows, dst, upto, strict=True):
            i = lane[r]
            rel = at - positions[i]
            if rel == lengths[i]:
                final_src.append(int(r) + 1)
                final_dst.append(d + 1)
            elif 0 < rel < lengths[i] and rel % FLA_CHUNK == 0 and rel >= width:
                h_src.append(chunks[i] + rel // FLA_CHUNK)
                h_dst.append(d + 1)
                window.append(list(range(starts[i] + rel - width, starts[i] + rel)))
            else:
                raise ValueError(f"row {r} keeps its state at {at}, {rel} into an input of {lengths[i]} tokens: "
                                 f"not its end nor a multiple of {FLA_CHUNK} inside it")

        def dev(values: list[int]) -> torch.Tensor:
            return on_device(torch.tensor(values, dtype=torch.int64), device)

        src = mapping[dev(final_src)].to(torch.int64) if final_src else None
        return Track(None, None, src, dev(final_dst) if final_dst else None, dev(h_src) if h_src else None,
                     dev(h_dst) if h_dst else None, dev([x for w in window for x in w]).view(len(window), width)
                     if window else None)

    def prefill_sample(self, capacity: int) -> PrefillChunk:
        conv, temporal, _ = self.states.pools()
        return PrefillChunk(self.kernels("prefill", "gdn.chunk_delta_rule@1"), capacity, conv, temporal,
                            self.kernels("prefill", "gdn.copy_rows@1"))

    def release_graphs(self) -> None:
        for chunk in self.prefill_chunks.values():
            chunk.graph.close()
        self.prefill_chunks.clear()
        self.prefill_valid, self.replay_prefill = None, False
        self.graph_metadata.clear()
        self.verify_metadata.clear()
        self.graph_buffers.clear()
        self.tracked.clear()
        self._verify_h2d_cols.clear()
        self._verify_h2d_mask.clear()
        self._deferred_verify = None
        self.forward_metadata = None
        self.generation += 1

    def forward(self, layer: int, projected_qkvz: torch.Tensor, projected_ba: torch.Tensor,
                conv_weights: torch.Tensor, bias: torch.Tensor | None, activation: str, A_log: torch.Tensor,
                dt_bias: torch.Tensor, num_k_heads: int, num_v_heads: int, head_k_dim: int, head_v_dim: int
                ) -> tuple[torch.Tensor, torch.Tensor]:
        """``projected_qkvz`` ``[tokens, conv_dim + HV * head_v_dim]`` is ``[q | k | v | z]``,
        ``projected_ba`` ``[tokens, 2 * HV]`` is ``[b | a]``. Returns the core output
        ``[1, tokens, HV, head_v_dim]`` and ``z`` ``[tokens, HV, head_v_dim]`` (a view of the
        projection where the kernels left it there)."""
        m = self.forward_metadata
        if m is None:
            raise RuntimeError("layers.gdn ran before prepare")
        cache = self.states.bind(layer).buffers()
        conv_states, ssm_states = cache["conv"], cache["temporal"]
        q_dim = k_dim = num_k_heads * head_k_dim
        v_dim = num_v_heads * head_v_dim
        qkv_dim = q_dim + k_dim + v_dim
        cache_indices = m.mamba_cache_indices
        if m.verify:
            return self._verify(m, layer, projected_qkvz, projected_ba, conv_states, ssm_states, conv_weights, bias,
                                activation, A_log, dt_bias, num_k_heads, num_v_heads, head_k_dim, head_v_dim)
        if m.decode:
            phase = GRAPH if m.graph else "decode"
            mixed_qkv, z, b, a = self.kernels(phase, "gdn.qkvzba_conv1d_update@1")(
                projected_qkvz, projected_ba, conv_states, conv_weights, bias, cache_indices, qkv_dim, v_dim,
                num_v_heads, head_v_dim, activation)
            out = self.kernels(phase, "gdn.packed_decode@1")(
                mixed_qkv, a, b, A_log, dt_bias, head_k_dim ** -0.5, ssm_states, cache_indices, num_v_heads,
                head_v_dim)
            if m.track is not None:
                conv_pool, temporal_pool, last = self.states.pools()
                if layer == last:  # every layer's state is final now
                    self.kernels(phase, "gdn.track_states@1")(conv_pool, temporal_pool, cache_indices, m.track.mask,
                                                               m.track.dst)
            return out, z

        # qwen3_5_gdn_prefill_projection_views: the prefill kernels take strided views
        tokens = projected_qkvz.shape[0]
        mixed_qkv = projected_qkvz[:, :qkv_dim]
        z = projected_qkvz[:, qkv_dim:].view(tokens, num_v_heads, head_v_dim)
        b, a = projected_ba[:, :num_v_heads], projected_ba[:, num_v_heads:]
        t = m.track
        if t is not None and t.h_dst is not None and t.conv_window is not None:
            # the conv state at a position inside the input: the input before it (forward_extend)
            window = mixed_qkv[t.conv_window]
            conv_states[t.h_dst] = (window if self.conv_width_first else window.transpose(1, 2)).to(conv_states.dtype)
        mixed_qkv = self.kernels("prefill", "gdn.conv1d_fn@1")(  # _convolve_prefill
            mixed_qkv.transpose(0, 1), conv_weights, bias, activation, conv_states,
            m.has_initial_state, cache_indices, m.query_start_loc,
            m.extend_seq_lens_cpu).transpose(0, 1)[: mixed_qkv.shape[0]]
        actual_seq_len = mixed_qkv.shape[0]
        query, key, value = torch.split(mixed_qkv, [q_dim, k_dim, v_dim], dim=-1)
        query = query.view(1, actual_seq_len, num_k_heads, head_k_dim)
        key = key.view(1, actual_seq_len, num_k_heads, head_k_dim)
        value = value.view(1, actual_seq_len, num_v_heads, head_v_dim)
        g, beta = self.kernels("prefill", "gdn.gating@1")(A_log, a, b, dt_bias)  # _prefill_gates
        chunk = self.kernels("prefill", "gdn.chunk_delta_rule@1")
        kwargs = ({"lengths": m.extend_seq_lens_cpu, "save_intermediate": t is not None and t.h_src is not None}
                  if self.conv_width_first else {})
        recorded = None
        if self.replay_prefill and len(m.extend_seq_lens_cpu) == 1:
            cap = max(FLA_CHUNK, 1 << (actual_seq_len - 1).bit_length())
            recorded = self.prefill_chunks.get(cap)
        if recorded is None:
            core_attn_out, _, h = chunk(query, key, value, g, beta, ssm_states, cache_indices,
                                        m.query_start_loc, **kwargs)
        else:
            core_attn_out, _, h = recorded.replay(mixed_qkv, g, beta, ssm_states, cache_indices)
        if t is not None:  # _track_mamba_state_extend
            ascend = self.conv_width_first and ssm_states.device.type == "npu"
            if t.h_src is not None and t.h_dst is not None:
                selected = h.squeeze(0)
                if ascend:
                    self.kernels("prefill", "gdn.copy_rows@1")(selected, ssm_states, t.h_src, t.h_dst, len(t.h_src))
                else:
                    ssm_states[t.h_dst] = selected[t.h_src].to(ssm_states.dtype)
            if t.final_src is not None and t.final_dst is not None:
                if ascend:
                    conv_pool, temporal_pool, last = self.states.pools()
                    if layer == last:
                        self.kernels("decode", "gdn.track_states@1")(
                            conv_pool, temporal_pool, t.final_src, torch.ones_like(t.final_src, dtype=torch.bool),
                            t.final_dst)
                else:
                    ssm_states[t.final_dst] = ssm_states[t.final_src]
                    conv_states[t.final_dst] = conv_states[t.final_src]
        return core_attn_out, z


    def _verify(self, m: Metadata, layer: int, projected_qkvz: torch.Tensor, projected_ba: torch.Tensor,
                conv_states: torch.Tensor, ssm_states: torch.Tensor, conv_weights: torch.Tensor,
                bias: torch.Tensor | None, activation: str, A_log: torch.Tensor, dt_bias: torch.Tensor,
                num_k_heads: int, num_v_heads: int, head_k_dim: int, head_v_dim: int
                ) -> tuple[torch.Tensor, torch.Tensor]:
        """``forward_extend`` in ``TARGET_VERIFY``: ``causal_conv1d_update`` over each row's tokens with
        the intermediate conv windows, then ``target_verify`` (the gated delta rule keeping the state
        after each token, the row's own left as it is)."""
        assert m.lanes is not None
        tokens, bs, steps = projected_qkvz.shape[0], m.mamba_cache_indices.shape[0], m.steps
        q_dim = k_dim = num_k_heads * head_k_dim
        qkv_dim = q_dim + k_dim + num_v_heads * head_v_dim
        z = projected_qkvz[:, qkv_dim:].view(tokens, num_v_heads, head_v_dim)
        b, a = projected_ba[:, :num_v_heads], projected_ba[:, num_v_heads:]
        conv_window, kept = self.states.verify_buffers(layer)
        x = projected_qkvz[:, :qkv_dim].reshape(bs, steps, qkv_dim).transpose(1, 2)
        mixed_qkv = self.kernels("decode", "gdn.verify_conv1d_update@1")(
            x, conv_states, conv_weights, bias, activation, m.mamba_cache_indices, conv_window, m.lanes)
        mixed_qkv = mixed_qkv.transpose(1, 2).reshape(tokens, qkv_dim)
        query, key, value = torch.split(mixed_qkv, [q_dim, k_dim, num_v_heads * head_v_dim], dim=-1)
        out = self.kernels("decode", "gdn.verify_recurrent@1")(
            A_log, dt_bias, query.reshape(1, tokens, num_k_heads, head_k_dim),
            key.reshape(1, tokens, num_k_heads, head_k_dim), value.reshape(1, tokens, num_v_heads, head_v_dim),
            a, b, ssm_states, m.mamba_cache_indices, kept, m.lanes, steps)
        return out, z

    def commit(self, steps: torch.Tensor, track_steps: torch.Tensor) -> None:
        m = self.forward_metadata
        if m is None or not m.verify or m.lanes is None:
            raise RuntimeError("layers.gdn: commit after no verify step")
        conv_pool, temporal_pool, _ = self.states.pools()
        conv_window, kept = self.states.verify_pools()
        n = steps.shape[0]  # the real lanes; a graph bucket's are more
        cache = m.mamba_cache_indices[:n]
        dst = m.track.dst[:n] if m.track is not None and m.track.dst is not None else torch.zeros_like(cache)
        if m.track is not None and m.track.mask is not None:  # a lane without a tracking slot keeps nothing
            track_steps = torch.where(m.track.mask[:n], track_steps, torch.full_like(track_steps, -1))
        else:
            track_steps = torch.full_like(track_steps, -1)
        self.kernels("decode", "gdn.commit_states@1")(conv_pool, temporal_pool, conv_window, kept, cache,
                                                       m.lanes[:n], steps, dst, track_steps)


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        kernels = Kernels(ctx.use("kernels.catalog@1"), config, "gdn")
        ctx.provide("layers.gdn@1", GDNAttnBackend(kernels, ctx.use("state.gdn.slots@1"), config["model.dtype"],
                                                   speculative=bool(config["spec.algorithm"]),
                                                   conv_width_first=config["gdn.conv_width_first"]))


if TYPE_CHECKING:
    _: type[GDNBackend] = GDNAttnBackend
