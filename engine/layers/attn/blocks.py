"""Block-table metadata for attention over physical KV pages."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import accumulate
from typing import Any

import torch

from core.contracts.plan import GRAPH, PersistentBatch, PlanKey
from core.contracts.records import BatchPlan
from layers.attn.paged import on_device
from layers.solutions import Kernels

BLOCK_PAGED = "attn.block_paged@1"


@dataclass(frozen=True)
class Metadata:
    phase: str
    blocks: torch.Tensor
    slots: torch.Tensor
    ends: list[int]
    lengths: list[int]
    causal: bool
    graph: dict[str, Any] | None = None
    """Operator-owned workspace and length updater for this bucket, populated during capture."""
    block_rows: list[list[int]] | None = None
    """Physical page IDs last uploaded to the captured block table."""


@dataclass
class Binding:
    generation: int = 0
    tensors: dict[str, torch.Tensor] = field(default_factory=dict[str, torch.Tensor])


def copy_metadata(destination: torch.Tensor, source: torch.Tensor) -> None:
    if destination.device.type in ("cuda", "npu"):
        destination.copy_(source.pin_memory(), non_blocking=True)
    else:
        destination.copy_(source)


class BlockAttnBackend:
    def __init__(self, kernels: Kernels, kv: Any, page_size: int) -> None:
        self.kernels, self.kv, self.page_size = kernels, kv, page_size
        self.metadata: Metadata | None = None
        self.split_proposal = False
        self.graphs: dict[tuple[int, int], Metadata] = {}
        self._pin_rings: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, list[int]]] = {}
        self.binding = Binding()

    def release_graphs(self) -> None:
        for m in self.graphs.values():
            if m.graph is not None:
                if (t := m.graph.get("tasks")) is not None and hasattr(t, "close"):
                    t.close()
                for g in m.graph.get("block_draft", {}).values():
                    if (t := g.get("tasks")) is not None and hasattr(t, "close"):
                        t.close()
        self.metadata = None
        self.graphs.clear()
        self._pin_rings.clear()
        self.binding = Binding(self.binding.generation + 1)

    def prepare(self, batch: PersistentBatch, plan: BatchPlan, key: PlanKey) -> None:
        req_to_token = batch.binding.buffers()["req_to_token"]
        device = req_to_token.device
        page_size = self.page_size
        pages = batch.ids("kv.paged")
        lengths: list[int] = []
        query_sizes: list[int] = []
        table: list[list[int]] = []
        slots: list[int] = []
        for row, start, count in zip(plan.rows.values(), plan.positions.values(), plan.num_tokens.values(), strict=True):
            start, count = int(start), int(count)
            length = start + count
            n_pages = -(-length // page_size)
            ids = [-1] if row == -1 else pages[int(row)][:n_pages]
            if len(ids) != n_pages:
                raise ValueError(f"row {row} has {len(ids)} pages for {length} tokens")
            # Storage page 0 is the padding page. Scheduler item 0 starts at storage page 1.
            blocks = [i + 1 for i in ids]
            table.append(blocks)
            slots.extend(blocks[p // page_size] * page_size + p % page_size for p in range(start, length))
            lengths.append(length)
            query_sizes.append(count)
        causal = key.phase == "prefill" or bool(plan.draft_tokens)
        if key.bucket:
            steps = plan.draft_tokens or 1
            graph_key = (key.bucket, steps)
            width = -(-req_to_token.shape[1] // page_size)
            pad = key.bucket - len(table)
            table += [[] for _ in range(pad)]
            slots += [-1] * pad * steps
            lengths += [steps] * pad
            m = self.graphs.get(graph_key)
            if device.type in ("cuda", "npu"):
                ring = self._pin_rings.get(graph_key)
                if ring is None or ring[0].shape[2] != width:
                    ring = (torch.empty((8, key.bucket, width), dtype=torch.int32, pin_memory=True),
                            torch.empty((8, key.bucket * steps), dtype=torch.int64, pin_memory=True), [0])
                    self._pin_rings[graph_key] = ring
                pin_blocks_ring, pin_slots_ring, cursor = ring
                slot_idx = cursor[0] % 8
                cursor[0] += 1
                slot_pin = pin_slots_ring[slot_idx]
                slot_pin.numpy()[:] = slots
            else:
                pin_blocks_ring, slot_idx, slot_pin = None, 0, None
            if m is None:
                if pin_blocks_ring is not None and slot_pin is not None:
                    blk_pin = pin_blocks_ring[slot_idx]
                    blk_arr = blk_pin.numpy()
                    blk_arr.fill(0)
                    for i, row_b in enumerate(table):
                        if row_b:
                            blk_arr[i, :len(row_b)] = row_b
                    blocks = torch.empty((key.bucket, width), dtype=torch.int32, device=device)
                    blocks.copy_(blk_pin, non_blocking=True)
                    device_slots = torch.empty(key.bucket * steps, dtype=torch.int64, device=device)
                    device_slots.copy_(slot_pin, non_blocking=True)
                else:
                    host_blocks = torch.tensor([b + [0] * (width - len(b)) for b in table], dtype=torch.int32)
                    blocks = on_device(host_blocks, device)
                    device_slots = on_device(torch.tensor(slots, dtype=torch.int64), device)
                m = self.graphs[graph_key] = Metadata(GRAPH, blocks, device_slots,
                    list(range(steps, key.bucket * steps + 1, steps)), lengths, causal, {}, table)
                self.binding.tensors.update({f"blocks.{key.bucket}.{steps}.table": blocks,
                                             f"blocks.{key.bucket}.{steps}.slots": device_slots})
                self.binding.generation += 1
            else:
                assert m.block_rows is not None
                if table != m.block_rows:
                    if pin_blocks_ring is not None:
                        blk_pin = pin_blocks_ring[slot_idx]
                        blk_arr = blk_pin.numpy()
                        blk_arr.fill(0)
                        for i, row_b in enumerate(table):
                            if row_b:
                                blk_arr[i, :len(row_b)] = row_b
                        m.blocks.copy_(blk_pin, non_blocking=True)
                    else:
                        host_blocks = torch.tensor([b + [0] * (width - len(b)) for b in table], dtype=torch.int32)
                        copy_metadata(m.blocks, host_blocks)
                    m.block_rows[:] = table
                if slot_pin is not None:
                    m.slots.copy_(slot_pin, non_blocking=True)
                else:
                    copy_metadata(m.slots, torch.tensor(slots, dtype=torch.int64))
                m.lengths[:] = lengths
                if m.graph is not None:
                    target = m.graph.get("tasks")
                    if target is not None:
                        if self.split_proposal:
                            target.wait_previous(lengths)
                        else:
                            target.update(lengths)
                    by_stage = m.graph.get("block_draft", {})
                    first = [group["tasks"] for (stage, _, _), group in by_stage.items()
                             if "tasks" in group and (stage == 0 or not self.split_proposal)]
                    if self.split_proposal:
                        remaining = [group["tasks"] for (stage, _, _), group in by_stage.items()
                                     if stage > 0 and "tasks" in group]
                        if remaining and (target is None or remaining[0].stream is not target.stream):
                            remaining[0].wait_previous(lengths)
                    if first:
                        first[0].update_group(lengths, first)
            self.metadata = m
            return
        width = max(map(len, table))
        block_table = on_device(torch.tensor([b + [0] * (width - len(b)) for b in table], dtype=torch.int32), device)
        self.metadata = Metadata(key.phase, block_table, on_device(torch.tensor(slots, dtype=torch.int64), device),
                                 list(accumulate(query_sizes)), lengths, causal)

    def prepare_proposal(self, batch: PersistentBatch, plan: BatchPlan, key: PlanKey) -> None:
        self.split_proposal = True
        try:
            self.prepare(batch, plan, key)
        finally:
            self.split_proposal = False

    def prepare_remainder(self) -> None:
        m = self.metadata
        if m is not None and m.graph is not None:
            remaining = [group["tasks"] for (stage, _, _), group in m.graph.get("block_draft", {}).items()
                         if stage > 0 and "tasks" in group]
            if remaining:
                remaining[0].update_group(m.lengths, remaining, ordered=True)

    def prepare_target(self) -> None:
        m = self.metadata
        if m is not None and m.graph is not None and (target := m.graph.get("tasks")) is not None:
            target.update_group(m.lengths, [target], ordered=True)

    def forward(self, layer: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, num_heads: int,
                num_kv_heads: int, head_dim: int, scaling: float) -> torch.Tensor:
        m = self.metadata
        if m is None:
            raise RuntimeError("block-table attention ran before prepare")
        cache = self.kv.bind(layer).buffers()
        keys, values = cache["k"], cache["v"]
        self.kernels(m.phase, "kv.store@1")(keys, values, m.slots, k.reshape(-1, num_kv_heads, head_dim),
                                          v.reshape(-1, num_kv_heads, head_dim))
        out = self.kernels(m.phase, BLOCK_PAGED)(
            q.reshape(-1, num_heads, head_dim), keys.view(-1, self.page_size, num_kv_heads, head_dim),
            values.view(-1, self.page_size, num_kv_heads, head_dim), m.blocks, m.ends, m.lengths, scaling,
            m.causal, **({"capture": m.graph} if m.graph is not None else {}))
        return out.reshape(-1, num_heads * head_dim)

    def write_block_context(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> None:
        m = self.metadata
        if m is None:
            raise RuntimeError("block context write ran before prepare")
        cache = self.kv.bind(layer).buffers()
        self.kernels(m.phase, "kv.store@1")(cache["k"], cache["v"], m.slots, k, v)

    def forward_block_draft(self, layer: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                            window: int | None, causal: bool, stage: int = 0) -> torch.Tensor:
        m = self.metadata
        if m is None:
            raise RuntimeError("block draft ran before prepare")
        self.write_block_context(layer, k, v)
        cache = self.kv.bind(layer).buffers()
        _, nk, dim = k.shape
        shape = (-1, self.page_size, nk, dim)
        capture = (m.graph.setdefault("block_draft", {}).setdefault((stage, window, causal), {})
                   if m.graph is not None else None)
        out = self.kernels(m.phase, BLOCK_PAGED)(q, cache["k"].view(shape), cache["v"].view(shape),
            m.blocks, m.ends, m.lengths, dim ** -0.5, causal, capture=capture, window=window, force_bsnd=True)
        return out.reshape(len(q), -1)
