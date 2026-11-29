# Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
"""The speculative step of ``executors.pytorch`` (doc/specs/mtp.md): SGLang's ``EAGLEWorkerV2`` for a
chain (srt/speculative/eagle_worker_v2.py, eagle_worker_common.py, spec_utils.py, e838360;
LICENSE.sglang). With graphs, the draft's decode forwards, the verify and the draft extend replay
(``core.plan``); the accept and the commit run eagerly between them.

A decode step of D tokens per row, from the length ``L`` the row is at, its last accepted token ``b``
(``last_token``) and its first draft ``d1`` with the draft model's hidden state there (``spec.drafts``,
``spec.hidden``, left by its last step):

1. ``draft``: the draft model's D - 2 decode forwards, ``d1`` at ``L``, then each argmax at the next;
2. ``verify``: the target over ``[b, d1 .. d_{D-1}]`` at ``L .. L + D - 1``;
3. ``accept`` (``spec.accept@1``), and the GDN states of the accepted step committed (``commit``,
   with the prefix cache's boundary: ``StateTrack`` ``upto = -grid``);
4. ``draft_extend``: the draft model over the same D positions on the target's hidden states and
   predictions, its row at the accepted end giving the next ``d1`` and hidden state.

A prefill step runs the draft model's extend over its chunk after the target's, the inputs shifted by
one (``_draft_extend_for_prefill``): the last one is the next prompt token (``BatchPlan.next_tokens``)
or, ending the prompt, the token just sampled.

Where a row is: a row with ``from_previous`` is where its last step left it (``committed``), which
the scheduler may not know yet; that step's accepted lengths are copied to the host once its verify
finished, and the next step waits for that (``settle``), as SGLang's next step waits for the
published ``new_seq_lens``. A row without drafts of its own (added again by a full delta) verifies
placeholder drafts and accepts one token: a plain decode step, then its draft extend.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from core.contracts.columns import Column
from core.contracts.records import BatchPlan

KIND = "gdn.slots"


def _draft_token(out: torch.Tensor) -> torch.Tensor:
    return out if out.ndim == 1 else out.argmax(dim=-1)


def on_device(values: torch.Tensor, device: torch.device) -> torch.Tensor:
    if device.type not in ("cuda", "npu"):
        return values.to(device)
    return values.pin_memory().to(device, non_blocking=True)


@dataclass
class Accepted:
    """A decode step's accepted lengths on their way to the host."""

    rows: list[int]
    starts: list[int]
    lengths: torch.Tensor
    """``[rows]`` on the host (pinned on CUDA); filled once ``event`` passed."""
    event: Any


def view(rows: Sequence[int], num_tokens: Sequence[int], positions: Sequence[int], phase: str,
         draft_tokens: int = 0) -> BatchPlan:
    """A step as the backends see one forward of it."""
    return BatchPlan(Column.of("i32", rows), Column.of("i32", num_tokens), Column.of("i32", positions),
                     Column.of("i64", []), Column.of("u8", [0] * len(rows)), phase, 0, draft_tokens)  # type: ignore[arg-type]


def track_steps(starts: torch.Tensor, accept_lens: torch.Tensor, grid: int) -> torch.Tensor:
    """``_verify_commit_step_indices``: the step whose state is at the boundary of ``grid`` the accepted
    tokens cross, or -1."""
    end = starts + accept_lens
    crosses = starts // grid != end // grid
    return torch.where(crosses, (end // grid * grid - starts - 1).clamp_min(0), torch.full_like(starts, -1))


def spec_draft_tokens(config: Any) -> int:
    """``spec.num_draft_tokens`` when speculation is on, else 0; the keys checked as SGLang checks them
    (doc/specs/mtp.md §2.1)."""
    algorithm = config["spec.algorithm"]
    if not algorithm:
        return 0
    if algorithm != "eagle":
        raise ValueError(f"spec.algorithm = {algorithm!r}: only \"\" (off) and \"eagle\" (the MTP layer drafts)")
    steps, topk, tokens = config["spec.num_steps"], config["spec.eagle_topk"], config["spec.num_draft_tokens"]
    if topk != 1:
        raise ValueError(f"spec.eagle_topk = {topk}: only a chain (1) is supported")
    if steps < 1 or tokens != steps + 1:
        raise ValueError(f"spec.num_draft_tokens = {tokens} must be spec.num_steps + 1 = {steps + 1} for a chain")
    return tokens


class Speculative:
    def __init__(self, plans: Any, batch: Any, sampler: Any, draft_tokens: int, hidden_size: int, dtype: str) -> None:
        self.plans, self.batch, self.sampler = plans, batch, sampler
        self.draft_tokens = draft_tokens
        batch.prepare_spec(draft_tokens, hidden_size, dtype)
        self.pending: Accepted | None = None
        self.commit_stream: Any = None
        self._commit_pending = False
        self._commit_keepalive: tuple[torch.Tensor, ...] = ()
        self._h2d_pin: torch.Tensor | None = None
        self._d2h_len_pin: torch.Tensor | None = None
        self._accept_events: list[Any] = []
        self._ring_cursor = 0
        self.lanes: torch.Tensor | None = None
        self.positions_within_step: torch.Tensor | None = None

    def wait_commit(self, device: torch.device) -> None:
        """Ensure any pending asynchronous GDN commit finishes on ``device`` before target/state ops."""
        if not self._commit_pending:
            return
        if device.type == "npu" and self.commit_stream is not None:
            torch.get_device_module(device).current_stream(device).wait_stream(self.commit_stream)
        self._commit_pending = False
        self._commit_keepalive = ()

    def settle(self) -> None:
        """The last decode step's rows are where its accepted lengths left them (waits for its verify)."""
        p, self.pending = self.pending, None
        if p is None:
            return
        if p.event is not None:
            p.event.synchronize()
        rows = [r for r in p.rows if r in self.batch.rows]  # a row removed since keeps nothing
        lengths = dict(zip(p.rows, (int(x) for x in p.lengths.tolist()), strict=True))
        starts = dict(zip(p.rows, p.starts, strict=True))
        self.batch.speculated(rows, [starts[r] + lengths[r] for r in rows])

    def prefill(self, plan: BatchPlan, rows: list[int], num_tokens: list[int], positions: list[int],
                input_ids: torch.Tensor, pos: torch.Tensor, last_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The target's prefill and the draft model's extend; the sampled token of each row, and the logits."""
        self.wait_commit(input_ids.device)
        logits, hidden = self.plans.prefill_hidden(self.batch, plan, input_ids, pos, last_index)
        sampled = self.sampler.sample(logits, self.batch.sampling(rows),
                                      [p + n - 1 for p, n in zip(positions, num_tokens, strict=True)]).to(torch.int64)
        if not getattr(self.plans, "block_draft", False):
            nexts = [int(x) for x in plan.next_tokens.values()]
            nexts_dev = on_device(torch.tensor(nexts, dtype=torch.int64), sampled.device)
            tails = torch.where(nexts_dev >= 0, nexts_dev, sampled)
            shifted = torch.roll(input_ids, -1)
            shifted[last_index] = tails
            draft_logits, draft_hidden = self.plans.draft(self.batch, plan, shifted, pos, hidden, last_index)
            self._keep(rows, _draft_token(draft_logits), draft_hidden)
        self.batch.record(rows, sampled)
        self.batch.speculated(rows, [p + n for p, n in zip(positions, num_tokens, strict=True)])
        return sampled, logits

    def decode(self, plan: BatchPlan, rows: list[int], positions: list[int], bonus: torch.Tensor,
               state_track: tuple[list[int], list[int], list[int]], *,
               row_slots: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, Accepted]:
        """One verify step; the tokens ``[rows, D]`` and accepted lengths ``[rows]`` on the device."""
        d, bs, batch = self.draft_tokens, len(rows), self.batch
        block = bool(getattr(self.plans, "block_draft", False))
        prev = [int(x) for x in plan.from_previous.values()]
        starts = [c if f and (c := batch.committed(r)) is not None else p for r, p, f in zip(rows, positions, prev, strict=True)]
        # Drafts are the row's own once it ran since it was added (a full delta adds every row again),
        # whether the scheduler names its token (from_previous, a step in flight) or gives it.
        own = [batch.has_drafts(r) for r in rows]
        tables = batch.binding.buffers()
        device = bonus.device
        idx = row_slots if row_slots is not None else on_device(torch.tensor(rows, dtype=torch.int64) + 1, device)
        slot = self._ring_cursor % 8
        self._ring_cursor += 1
        packed: torch.Tensor | None = None
        if device.type == "npu":
            # Dispatch contiguous position vectors from a pre-pinned ring buffer.
            proposal_positions = [] if block else [s + i for i in range(d - 2) for s in starts]
            verify_positions = [s + i for s in starts for i in range(d)]
            total_pos = bs + len(proposal_positions) + len(verify_positions)
            cap = max(bs, int(getattr(batch, "max_rows", bs)), 128) * (2 * d)
            if self._h2d_pin is None or self._h2d_pin.shape[1] < total_pos:
                self._h2d_pin = torch.empty((8, max(total_pos, cap)), dtype=torch.int64, pin_memory=True)
            h2d_slot = self._h2d_pin[slot][:total_pos]
            h2d_arr = h2d_slot.numpy()
            h2d_arr[:bs] = starts
            if proposal_positions:
                h2d_arr[bs:bs + len(proposal_positions)] = proposal_positions
            h2d_arr[bs + len(proposal_positions):] = verify_positions
            packed = h2d_slot.to(device, non_blocking=True)
            start = packed[:bs]
            positions_all = packed[bs + len(proposal_positions):]
        else:
            start = on_device(torch.tensor(starts, dtype=torch.int64), device)
            if self.positions_within_step is None or self.positions_within_step.device != device:
                self.positions_within_step = torch.arange(d, device=device)
            positions_all = (start[:, None] + self.positions_within_step).flatten()
        if self.lanes is None or len(self.lanes) < bs or self.lanes.device != device:
            self.lanes = torch.arange(max(bs, int(getattr(batch, "max_rows", bs))), device=device)
        lanes = self.lanes[:bs]
        verify_view = view(rows, [d] * bs, starts, "decode", d)
        target_hidden: torch.Tensor | None = None
        if block:
            logits, drafts = self.plans.verify_block(
                batch, verify_view, bonus, positions_all, before_target=lambda: self.wait_commit(device))
        else:
            self.wait_commit(device)
            hidden = tables["spec.hidden"].index_select(0, idx)
            token = tables["spec.drafts"].select(1, 0).index_select(0, idx)
            proposed = [bonus, token]
            set_step = getattr(self.plans, "set_draft_step", None)
            ones = [1] * bs
            for i in range(d - 2):
                if set_step is not None:
                    set_step(i)
                positions_i = packed[(i + 1) * bs:(i + 2) * bs] if packed is not None else start + i
                logits, hidden = self.plans.draft(batch, view(rows, ones, [s + i for s in starts], "decode"),
                                                  token, positions_i, hidden, lanes)
                token = _draft_token(logits)
                proposed.append(token)
            input_ids = torch.stack(proposed, dim=1)
            drafts = input_ids[:, 1:]
            logits, target_hidden = self.plans.verify(batch, verify_view, input_ids.flatten(), positions_all)
        logits = logits.view(bs, d, -1)
        params = batch.sampling(rows)
        tokens, accept = self.sampler.accept(logits, drafts, params, start)
        if not block and not all(own):  # placeholder drafts: one token, drawn as plain decode
            plain = self.sampler.sample(logits[:, 0], params, starts).to(tokens.dtype)
            mask = on_device(torch.tensor(own), device)
            tokens[:, 0] = torch.where(mask, tokens[:, 0], plain)
            accept = torch.where(mask, accept, torch.ones_like(accept))
        accept = accept.to(torch.int64)
        _, _, uptos = state_track
        grids = {-u for u in uptos if u < 0}
        if len(grids) > 1:
            raise ValueError(f"a speculative step's rows track at different grids {sorted(grids)}")
        kept = track_steps(start, accept, grids.pop()) if grids else torch.full_like(start, -1)
        npu = torch.get_device_module(device) if device.type == "npu" else None
        steps = accept - 1
        try:
            if npu is None or not block:
                self.plans.commit(steps, kept)
            else:
                if self.commit_stream is None:
                    self.commit_stream = npu.Stream(device=device)
                stream = self.commit_stream
                stream.wait_stream(npu.current_stream(device))
                steps.record_stream(stream)
                kept.record_stream(stream)
                with npu.stream(stream):
                    self.plans.commit(steps, kept)
                self._commit_pending = True
                self._commit_keepalive = (accept, kept, steps)
            last = tokens.gather(1, steps.view(-1, 1)).view(-1)
            record_dev = getattr(batch, "record_dev", None)
            if record_dev is not None:
                record_dev(rows, idx, last)
            else:
                batch.record(rows, last)
            # Publish the accepted lengths before draft extend, as EAGLE v2 does: the next
            # step can prepare its CPU metadata while the GPU finishes extending the draft.
            lengths = accept
            event = None
            if device.type in ("cuda", "npu"):
                cap_len = max(bs, int(getattr(batch, "max_rows", bs)), 128)
                if self._d2h_len_pin is None or self._d2h_len_pin.dtype != accept.dtype or self._d2h_len_pin.shape[1] < bs:
                    self._d2h_len_pin = torch.empty((8, cap_len), dtype=accept.dtype, pin_memory=True)
                lengths = self._d2h_len_pin[slot][:bs]
                lengths.copy_(accept, non_blocking=True)
                if not self._accept_events:
                    dev_api = torch.get_device_module(device)
                    self._accept_events = [dev_api.Event() for _ in range(8)]
                event = self._accept_events[slot]
                event.record()
            # Over the verify step's D positions: a decode view with its draft tokens, which attends as the
            # verify step does (an extend), and replays on its metadata when it was replayed.
            if target_hidden is not None:
                draft_logits, draft_hidden = self.plans.draft(batch, verify_view, tokens.flatten(),
                                                              positions_all, target_hidden, lanes * d + steps)
                self._keep(rows, _draft_token(draft_logits), draft_hidden, idx)
        except BaseException:
            if npu is not None and self.commit_stream is not None:
                npu.current_stream(device).wait_stream(self.commit_stream)
            self._commit_pending = False
            self._commit_keepalive = ()
            raise
        done = Accepted(rows, starts, lengths, event)
        self.pending = done
        return tokens, accept, done

    def _keep(self, rows: list[int], first: torch.Tensor, hidden: torch.Tensor,
              idx: torch.Tensor | None = None) -> None:
        tables = self.batch.binding.buffers()
        if idx is None:
            idx = on_device(torch.tensor(rows, dtype=torch.int64) + 1, first.device)
        if first.device.type == "npu":
            tables["spec.drafts"].select(1, 0).index_copy_(0, idx, first.to(torch.int64))
            tables["spec.hidden"].index_copy_(0, idx, hidden.to(tables["spec.hidden"].dtype))
        else:
            tables["spec.drafts"][idx, 0] = first.to(torch.int64)
            tables["spec.hidden"][idx] = hidden.to(tables["spec.hidden"].dtype)
