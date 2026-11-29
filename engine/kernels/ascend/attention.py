"""Record paged decode and update the CANN task when sequence lengths change."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch


class DecodeTasks:
    def __init__(self, ops: Any, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, args: dict[str, Any],
                 max_tokens: int, lengths: list[int]) -> None:
        self.ops = ops
        self.lengths = lengths.copy()
        self.shared: Any = None
        self.native_eligible = True
        self.tasks: list[tuple[Any, Callable[[list[int]], None]]] = []
        dev_idx = q.device.index or 0
        streams = getattr(ops, "_rsi_fia_streams", None)
        if streams is None:
            streams = {}
            ops._rsi_fia_streams = streams
        stream = streams.get(dev_idx)
        if stream is None:
            stream = ops.npu.Stream(device=q.device)
            streams[dev_idx] = stream
        self.stream = stream
        # All decoder layers and buckets on this device share the largest FIA workspace buffer.
        needed = ops._npu_fused_infer_attention_score_get_max_workspace(
            q, k, v, actual_seq_lengths_kv=[max_tokens] * len(lengths), **args)
        workspaces = getattr(ops, "_rsi_fia_workspaces", None)
        if workspaces is None:
            workspaces = {}
            ops._rsi_fia_workspaces = workspaces
        ws = workspaces.get(dev_idx)
        if ws is None or needed.nbytes > ws.nbytes:
            ws = needed
            workspaces[dev_idx] = ws
        else:
            del needed
        self.workspace = ws

    def attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, args: dict[str, Any],
                  lengths: list[int]) -> torch.Tensor:
        ops = self.ops
        workspace = self.workspace
        output, lse = ops._npu_fused_infer_attention_score_infer_output(
            q, v, input_layout=args["input_layout"], block_table=args["block_table"],
            num_heads=args["num_heads"], num_key_value_heads=args["num_key_value_heads"])

        def call(seq_lengths: list[int]) -> None:
            ops.npu_fused_infer_attention_score.out(
                q, k, v, actual_seq_lengths_kv=seq_lengths, workspace=workspace, out=[output, lse], **args)

        if ops.npu.is_current_stream_capturing():
            stream = ops.npu.current_stream()
            ops.npu.graph_task_group_begin(stream)
            call(lengths)
            handle = ops.npu.graph_task_group_end(stream)
            self.tasks.append((handle, call))
            if self.native_eligible:
                from kernels.ascend.fia_native import SharedAttention

                tensors = (q, k, v, output, lse, args["block_table"])
                eligible = all(t.is_contiguous() and ops.get_npu_format(t) in (0, 2) for t in tensors if t.numel())
                if eligible and self.shared is None:
                    try:
                        self.shared = SharedAttention(q, k, v, output, lse, args)
                    except (AttributeError, OSError):
                        eligible = False
                if eligible and self.shared is not None and self.shared.signature == SharedAttention.key(q, k, v, args):
                    self.shared.layers.append((handle, q.data_ptr(), k.data_ptr(), v.data_ptr(),
                                               output.data_ptr(), lse.data_ptr()))
                else:
                    self.native_eligible = False
                    self.close()
        else:
            call(lengths)
        return output

    def wait_previous(self, lengths: list[int]) -> None:
        if self.tasks and lengths != self.lengths:
            self.stream.wait_stream(self.ops.npu.current_stream())

    def _run_updates(self, changed: list[DecodeTasks], lengths: list[int], stream: Any) -> None:
        npu = self.ops.npu
        for group in changed:
            reused = (group.shared is not None and bool(group.tasks)
                      and group.shared.update(self.ops, stream, lengths, group.workspace))
            if not reused:
                for handle, call in group.tasks:
                    npu.graph_task_update_begin(stream, handle)
                    call(lengths)
                    npu.graph_task_update_end(stream)
            group.lengths = lengths.copy()

    def update_group(self, lengths: list[int], groups: list[DecodeTasks], *, ordered: bool = False) -> None:
        changed = [group for group in groups if group.tasks and group.lengths != lengths]
        if not changed:
            return
        npu = self.ops.npu
        current = npu.current_stream()
        if ordered:
            with npu.stream(self.stream):
                self._run_updates(changed, lengths, self.stream)
            current.wait_stream(self.stream)
        else:
            self._run_updates(changed, lengths, current)

    def update(self, lengths: list[int]) -> None:
        self.update_group(lengths, [self])

    def close(self) -> None:
        if self.shared is not None:
            self.shared.close()
            self.shared = None
