"""Reuse the public ACLNN attention executor across same-layout layers of an ACL graph."""
from __future__ import annotations

import ctypes as c
from functools import cache
from types import MappingProxyType
from typing import Any

import torch

P, I, U = c.c_void_p, c.c_int64, c.c_uint64
DTYPES = MappingProxyType({torch.float32: 0, torch.float16: 1, torch.int32: 3, torch.bool: 12, torch.bfloat16: 27})


def bind(lib: Any, name: str, returns: Any, *parameters: Any) -> Any:
    f = getattr(lib, name)
    f.argtypes, f.restype = list(parameters), returns
    return f


@cache
def api() -> Any:
    return Functions()


class Functions:
    def __init__(self) -> None:
        base = c.CDLL("libnnopbase.so")
        op = c.CDLL("libopapi_transformer.so")
        self.tensor = bind(base, "aclCreateTensor", P, c.POINTER(I), U, c.c_int, c.POINTER(I), I, c.c_int,
                           c.POINTER(I), U, P)
        self.array = bind(base, "aclCreateIntArray", P, c.POINTER(I), U)
        self.tensors = bind(base, "aclCreateTensorList", P, c.POINTER(P), U)
        self.free_tensor = bind(base, "aclDestroyTensor", c.c_int, P)
        self.free_list = bind(base, "aclDestroyTensorList", c.c_int, P)
        self.free_array = bind(base, "aclDestroyIntArray", c.c_int, P)
        self.repeat = bind(base, "aclSetAclOpExecutorRepeatable", c.c_int, P)
        self.release = bind(base, "aclDestroyAclOpExecutor", c.c_int, P)
        self.input = bind(base, "aclSetInputTensorAddr", c.c_int, P, U, P, P)
        self.output = bind(base, "aclSetOutputTensorAddr", c.c_int, P, U, P, P)
        self.list_input = bind(base, "aclSetDynamicInputTensorAddr", c.c_int, P, U, U, P, P)
        self.prepare = bind(op, "aclnnFusedInferAttentionScoreV5GetWorkspaceSize", c.c_int, *([P] * 31),
                            I, c.c_double, I, I, c.c_char_p, I, I, I, I, I, c.c_bool, I, I, I, I,
                            P, P, c.POINTER(U), c.POINTER(P))
        self.launch = bind(op, "aclnnFusedInferAttentionScoreV5", c.c_int, P, U, P, P)

    def descriptor(self, t: torch.Tensor) -> int:
        dims = (I * t.ndim)(*t.shape)
        stride = (I * t.ndim)(*t.stride())
        return self.tensor(dims, t.ndim, DTYPES[t.dtype], stride, 0, 2, dims, t.ndim, t.data_ptr())

    def lengths(self, lengths: list[int]) -> int:
        return self.array((I * len(lengths))(*lengths), len(lengths))


def check(result: int) -> None:
    if result != 0:
        raise RuntimeError(f"ACLNN attention executor returned {result}")


class SharedAttention:
    def __init__(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor,
                 lse: torch.Tensor, args: dict[str, Any]) -> None:
        self.lib = f = api()
        self.q = f.descriptor(q)
        self.kd, self.vd = f.descriptor(k), f.descriptor(v)
        self.ks, self.vs = f.tensors((P * 1)(self.kd), 1), f.tensors((P * 1)(self.vd), 1)
        if (mask := args.get("atten_mask")) is not None:
            self.mask = f.descriptor(mask)
        else:
            self.mask = None
        self.table = f.descriptor(args["block_table"])
        self.out, self.lse = f.descriptor(out), f.descriptor(lse)
        self.query_lens = f.lengths(args["actual_seq_lengths"])
        self.opts = (args["num_heads"], args["scale"], args.get("pre_tokens", 2147483647),
                     args.get("next_tokens", 2147483647), args["input_layout"].encode(),
                     args["num_key_value_heads"], args["sparse_mode"], 0, args["block_size"], 0, False, 0, 0, 0, 0)
        self.signature = self.key(q, k, v, args)
        self.layers: list[tuple[Any, int, int, int, int, int]] = []

    @staticmethod
    def key(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, args: dict[str, Any]) -> tuple[Any, ...]:
        return (q.shape, k.shape, v.shape, q.dtype, k.dtype, v.dtype,
                args["block_table"].data_ptr(), args["input_layout"], args["scale"], args["num_heads"],
                args["num_key_value_heads"], args["sparse_mode"], args.get("pre_tokens"), args.get("next_tokens"),
                args["block_size"], tuple(args["actual_seq_lengths"]),
                args["atten_mask"].data_ptr() if args.get("atten_mask") is not None else 0)

    def close(self) -> None:
        if not self.q:
            return
        f = self.lib
        f.free_array(self.query_lens)
        f.free_list(self.ks)
        f.free_list(self.vs)
        for tensor in (self.q, self.table, self.mask, self.out, self.lse):
            if tensor:
                f.free_tensor(tensor)
        self.q = 0
        self.layers.clear()

    def update(self, ops: Any, stream: Any, lengths: list[int], workspace: torch.Tensor) -> bool:
        f = self.lib
        lens = f.lengths(lengths)
        executor, size = P(), U()
        tensors: list[Any] = [None] * 31
        tensors[:7] = [self.q, self.ks, self.vs, None, self.mask, self.query_lens, lens]
        tensors[14] = self.table
        repeatable = False
        try:
            rc = f.prepare(*tensors, *self.opts, self.out, self.lse, c.byref(size), c.byref(executor))
            if rc or size.value > workspace.nbytes:
                return False
            check(f.repeat(executor))
            repeatable = True
            buffer, raw = workspace.data_ptr(), stream.npu_stream
            for handle, q, k, v, out, lse in self.layers:
                check(f.input(executor, 0, self.q, q))
                check(f.list_input(executor, 1, 0, self.ks, k))
                check(f.list_input(executor, 2, 0, self.vs, v))
                check(f.output(executor, 0, self.out, out))
                if lse:
                    check(f.output(executor, 1, self.lse, lse))
                ops.npu.graph_task_update_begin(stream, handle)
                try:
                    check(f.launch(buffer, size, executor, raw))
                finally:
                    ops.npu.graph_task_update_end(stream)
            return True
        finally:
            if repeatable or executor.value is not None:
                f.release(executor)
            f.free_array(lens)
