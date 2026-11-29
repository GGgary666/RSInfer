"""state.kv_paged, state.gdn_slots and worker.batch: SGLang's layouts (``MHATokenToKVPool``,
``MambaPool``, ``HybridReqToTokenPool``), item copies and clears, and the persistent batch's
deltas, its Resync answers and its tables."""

from __future__ import annotations

from unittest.mock import Mock

import pytest
import torch

from core.contracts.columns import Column, ragged
from core.contracts.plan import PlanKey
from core.contracts.records import AddedRow, BatchPlan, RowDelta, StateAssign, StateOps
from core.kernels.unit import KernelCatalog
from layers.attn.blocks import BlockAttnBackend
from layers.solutions import Kernels
from models.qwen38.config import Qwen3_5TextConfig as Config
from models.qwen38.unit import states
from platforms.torch_eager import TorchEagerPlatform
from state.gdn_slots.unit import MambaPool
from state.kv_paged.unit import KVPool
from tests.units.support.worker import FailingAlloc, tiny_config
from worker.batch.unit import PersistentBatch

CFG = Config.from_hf(tiny_config().to_dict())


def test_kv_pages_are_token_slots_with_a_padding_page() -> None:
    pool = KVPool(TorchEagerPlatform(), 4, 8)
    decls = [s for s in states(CFG, "f32", 4) if s.kind == "kv.paged"]
    pool.declare(decls)
    k = pool.bind(3).k
    assert k.shape == (9 * 4, 2, 16) and pool.capacity() == 8 and list(pool.scratch()) == [-1]
    # item i is page i + 1; the padding page 0 is the scratch item
    assert pool.slots([0, 7]).tolist() == [4, 5, 6, 7, 32, 33, 34, 35]
    assert pool.slots(pool.scratch()).tolist() == [0, 1, 2, 3]
    k[pool.slots([2])] = 1.0
    pool.copy([2], [5])
    assert bool((k[24:28] == 1).all()) and not k[:12].any()
    pool.declare(decls)
    assert pool.bind(3).k.data_ptr() == k.data_ptr() and pool.generation == 0
    with pytest.raises(ValueError, match="pages of 16 tokens, not kv.paged 4"):
        KVPool(TorchEagerPlatform(), 16, 8).declare(decls)


def test_gdn_slots_are_one_tensor_per_state_across_layers() -> None:
    pool = MambaPool(TorchEagerPlatform(), 3)
    pool.declare([s for s in states(CFG, "f32", 4) if s.kind == "gdn.slots"])
    assert pool.conv is not None and pool.temporal is not None
    assert pool.conv.shape == (3, 4, 2 * 16 + 48, 3) and pool.temporal.shape == (3, 4, 4, 12, 8)
    assert pool.temporal.dtype == torch.float32 and pool.mamba_layer_ids == [0, 1, 2]
    assert pool.capacity() == 3 and list(pool.scratch()) == [-1]
    pool.bind(2).temporal[1] = 2.0  # slot 1: item 0
    pool.copy([0], [2])
    assert bool((pool.temporal[2, 3] == 2).all())
    pool.clear([0])
    assert not pool.temporal[:, 1].any() and bool((pool.temporal[2, 3] == 2).all())


def test_the_scratch_items_are_outside_the_items_the_ledger_hands_out() -> None:
    """Warm-up and padded rows write the scratch items (§5.2, probe P6). The ledger hands out
    ``0 .. capacity - 1``; requests holding item 0 or the last item keep their state."""
    kv, gdn = KVPool(TorchEagerPlatform(), 4, 8), MambaPool(TorchEagerPlatform(), 3)
    kv.declare([s for s in states(CFG, "f32", 4) if s.kind == "kv.paged"])
    gdn.declare([s for s in states(CFG, "f32", 4) if s.kind == "gdn.slots"])
    assert gdn.conv is not None and gdn.temporal is not None
    k, conv = kv.k_buffer[3].normal_(), gdn.conv.normal_()
    k_before, conv_before = k.clone(), conv.clone()
    for pool in (kv, gdn):
        pool.copy([pool.capacity() - 1], pool.scratch())
        pool.clear(pool.scratch())
    assert torch.equal(k[:4], k_before[32:]) and torch.equal(k[4:], k_before[4:])
    assert not conv[:, 0].any() and torch.equal(conv[:, 1:], conv_before[:, 1:])


@pytest.mark.parametrize("kind", ["kv.paged", "gdn.slots"])
def test_a_store_whose_new_allocation_failed_allocates_the_old_declarations_again(kind: str) -> None:
    """A change rebuilding a store's buffers may run out of device memory half-way; the runtime then
    rolls back, and the old model declares its old states again. Its old buffers are gone already,
    so the store allocates them again rather than take them as unchanged (#46 review)."""
    platform = FailingAlloc(TorchEagerPlatform())
    pool: KVPool | MambaPool = KVPool(platform, 4, 8) if kind == "kv.paged" else MambaPool(platform, 3)
    old = [s for s in states(CFG, "f32", 4) if s.kind == kind]
    pool.declare(old)
    platform.arm()
    with pytest.raises(torch.OutOfMemoryError):
        pool.declare([s for s in states(CFG, "bf16", 4, ssm_dtype="bf16") if s.kind == kind])
    pool.declare(old)
    for d in old:
        assert all(t.dtype == torch.float32 for t in pool.bind(d.layer).buffers().values())
    assert pool.generation > 0  # what was bound before the failed change is stale


def plan(rows: list[int], prev: list[int]) -> BatchPlan:
    return BatchPlan(Column.of("i32", rows), Column.of("i32", [1] * len(rows)), Column.of("i32", [0] * len(rows)),
                     Column.of("i64", [7] * (len(rows) - sum(prev))), Column.of("u8", prev), "decode", 0)


def test_the_batch_applies_deltas_into_req_to_token_and_answers_resync() -> None:
    batch = PersistentBatch(TorchEagerPlatform(), 4, 16, 4)
    rows = [AddedRow(0, 10), AddedRow(2, 12)]
    assert "waits for a full delta" in batch.check(RowDelta(rows), plan([0, 2], [0, 0]))  # a new batch
    added = RowDelta(rows, full=True)
    assert batch.check(added, plan([0, 2], [0, 0])) == ""
    assert "previous token" in batch.check(added, plan([0], [1]))
    assert "row 1 is not" in batch.check(added, plan([1], [0]))
    pages = StateAssign("kv.paged", Column.of("i32", [0, 2]), *ragged("i32", [[3], [0, 2]]))
    slots = StateAssign("gdn.slots", Column.of("i32", [0, 2]), *ragged("i32", [[5], [0]]))
    batch.apply(added, StateOps([pages, slots]))
    t = batch.binding.buffers()
    # item i is page or slot i + 1; index 0 (padding) is no item's
    assert t["req_to_token"][1, :4].tolist() == [16, 17, 18, 19]
    assert t["req_to_token"][3, :8].tolist() == [4, 5, 6, 7, 12, 13, 14, 15]
    assert t["slots.gdn.slots"].tolist() == [0, 6, 0, 1, 0] and batch.ids("kv.paged") == {0: [3], 2: [0, 2]}
    batch.record([2], torch.tensor([42]))
    assert batch.check(RowDelta(), plan([2], [1])) == "" and t["last_token"][3] == 42
    assert "row 3 is removed" in batch.check(RowDelta(removed=Column.of("i32", [3])), plan([2], [1]))
    assert "row 2 is not" in batch.check(RowDelta([AddedRow(0, 10)], full=True), plan([2], [1]))


def kv_pages(row: int, items: list[int]) -> StateOps:
    return StateOps([StateAssign("kv.paged", Column.of("i32", [row]), *ragged("i32", [items]))])


def test_graph_block_table_reuse_updates_slots_and_refreshes_changed_pages() -> None:
    batch = PersistentBatch(TorchEagerPlatform(), 4, 16, 4)
    batch.apply(RowDelta([AddedRow(0, 10)], full=True), kv_pages(0, [3, 4]))
    kernels = Kernels(KernelCatalog([]), {"attn.backend": "auto", "attn.prefill_backend": "",
                                        "attn.decode_backend": ""}, "attn")
    backend = BlockAttnBackend(kernels, None, 4)

    def prepare(position: int) -> None:
        step = BatchPlan(Column.of("i32", [0]), Column.of("i32", [1]), Column.of("i32", [position]),
                         Column.of("i64", [7]), Column.of("u8", [0]), "decode", 0)
        backend.prepare(batch, step, PlanKey("decode", 2))

    prepare(2)
    metadata = backend.metadata
    assert metadata is not None and metadata.blocks.tolist() == [[4, 0, 0, 0], [0, 0, 0, 0]]
    version = metadata.blocks._version
    prepare(3)
    assert backend.metadata is metadata and metadata.blocks._version == version
    assert metadata.slots.tolist() == [19, -1] and metadata.lengths == [4, 1]
    prepare(4)
    assert metadata.blocks.tolist() == [[4, 5, 0, 0], [0, 0, 0, 0]]
    batch.apply(RowDelta([AddedRow(0, 11)], full=True), kv_pages(0, [2, 5]))
    prepare(4)
    assert metadata.blocks.tolist() == [[3, 6, 0, 0], [0, 0, 0, 0]] and metadata.slots.tolist() == [24, -1]


def test_block_proposal_waits_before_launch_and_updates_each_attention_stage() -> None:
    batch = PersistentBatch(TorchEagerPlatform(), 4, 16, 4)
    batch.apply(RowDelta([AddedRow(0, 10)], full=True), kv_pages(0, [2, 5]))
    kernels = Kernels(KernelCatalog([]), {"attn.backend": "auto", "attn.prefill_backend": "",
                                        "attn.decode_backend": ""}, "attn")
    backend = BlockAttnBackend(kernels, None, 4)
    view = BatchPlan(Column.of("i32", [0]), Column.of("i32", [2]), Column.of("i32", [3]),
                     Column.of("i64", []), Column.of("u8", [0]), "decode", 0, 2)
    key = PlanKey("decode", 2)
    backend.prepare(batch, view, key)
    m = backend.metadata
    assert m is not None and m.graph is not None
    first, tail_window, tail_full, target = Mock(), Mock(), Mock(), Mock()
    m.graph.update(tasks=target, block_draft={
        (0, 128, True): {"tasks": first},
        (1, 128, True): {"tasks": tail_window},
        (1, None, False): {"tasks": tail_full},
    })

    backend.prepare_proposal(batch, view, key)
    lengths = [5, 2]
    target.wait_previous.assert_called_once_with(lengths)
    tail_window.wait_previous.assert_called_once_with(lengths)
    first.update_group.assert_called_once_with(lengths, [first])
    tail_window.update_group.assert_not_called()
    target.update_group.assert_not_called()
    backend.prepare_remainder()
    tail_window.update_group.assert_called_once_with(lengths, [tail_window, tail_full], ordered=True)
    backend.prepare_target()
    target.update_group.assert_called_once_with(lengths, [target], ordered=True)

    backend.prepare(batch, view, key)
    target.update.assert_called_once_with(lengths)
    first.update_group.assert_called_with(lengths, [first, tail_window, tail_full])


def test_the_speculation_tables_are_kept_when_asked_again_and_made_again_when_their_shape_changed() -> None:
    """``core.plan`` makes them before it records verify graphs over them and the executor asks
    again: the same tables, the same generation, or the graphs just recorded would be stale. A
    new ``spec.num_draft_tokens`` makes new ones and frees the old (doc/specs/mtp.md)."""
    batch = PersistentBatch(TorchEagerPlatform(), 4, 16, 4)
    batch.prepare_spec(4, 8, "f32")
    tables, generation, held = dict(batch.tensors), batch.generation, len(batch.allocated)
    batch.prepare_spec(4, 8, "f32")
    assert batch.generation == generation and all(batch.tensors[k] is v for k, v in tables.items())
    batch.prepare_spec(3, 8, "f32")
    assert batch.generation == generation + 1 and len(batch.allocated) == held
    assert batch.tensors["spec.drafts"].shape == (5, 2) and batch.tensors["spec.hidden"].shape == (5, 8)


def test_a_delta_beyond_the_limits_of_the_batch_changes_nothing() -> None:
    """More pages than a row holds, a row outside the batch, items for a row it does not have: the
    scheduler admitted what this worker cannot hold, so ``apply`` raises before changing anything."""
    batch = PersistentBatch(TorchEagerPlatform(), 4, 6, 4)  # 6 tokens a row: 2 whole pages
    full = RowDelta([AddedRow(0, 10)], full=True)
    for delta, state, error in ((full, kv_pages(0, [0, 1, 2]), "3 pages of 4 tokens, more than 6 tokens"),
                                (RowDelta([AddedRow(4, 14)], full=True), StateOps(), "outside the batch of 4 rows"),
                                (full, kv_pages(1, [0]), "row 1 is given kv.paged items")):
        with pytest.raises(ValueError, match=error):
            batch.apply(delta, state)
        assert batch.rows == {} and batch.rebuilt and not batch.binding.buffers()["req_to_token"].any()
    batch.apply(full, kv_pages(0, [0, 1]))  # a request of 6 tokens fits
    assert batch.binding.buffers()["req_to_token"].shape == (5, 8) and not batch.rebuilt
    with pytest.raises(ValueError, match="3 pages"):
        batch.apply(RowDelta(), kv_pages(0, [2]))
    assert batch.ids("kv.paged") == {0: [0, 1]}
