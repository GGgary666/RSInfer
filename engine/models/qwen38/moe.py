"""The Qwen3.5/3.6 MoE text decoder with Ascend dynamic W8A8 projections."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cached_property
from importlib import import_module
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from core.contracts.model import WeightDecl
from core.contracts.records import PrefixCopy
from models.qwen38.config import Dims, Qwen3_5TextConfig
from models.qwen38.dflash import DFlash
from models.qwen38.unit import Qwen3_5ForCausalLM

LANGUAGE_MODEL = "model.language_model."
FRACTAL_NZ = 29
DRAFT_WEIGHT = "mtp.head.weight_i8"
DRAFT_SCALE = "mtp.head.scale"

Index = tuple[int | slice, ...]


@dataclass(frozen=True)
class Part:
    name: str
    index: Index
    transpose: bool = False
    squeeze: int | None = None
    src_slice: Index | None = None
    qkv_split: tuple[int, int, int, int] | None = None


class MoeWeights:
    """Assemble QKV, GDN and local experts from the msModelSlim safetensors."""

    def __init__(self, cfg: Qwen3_5TextConfig, size: int, rank: int, npu: Any, *, draft: bool = False,
                 mtp: bool = True, tp: bool = False) -> None:
        self.npu = npu
        self.decls: list[WeightDecl] = []
        self.parts: dict[str, Part] = {}
        self.required: dict[str, set[str]] = defaultdict(set)
        self.nz: set[str] = set()
        self.quantize_on_load: set[str] = set()
        self.shared_down_nz = False
        tp_size, tp_rank = (size, rank) if tp else (1, 0)
        if tp_size > 1 and (
                cfg.num_attention_heads % tp_size or cfg.num_key_value_heads % tp_size
                or cfg.linear_num_key_heads % tp_size or cfg.linear_num_value_heads % tp_size
                or cfg.shared_expert_intermediate_size % tp_size):
            raise ValueError(f"TP size {tp_size} must divide attention, GDN and shared-expert dimensions")
        h, d = cfg.hidden_size, Dims.of(cfg)
        local_q_size = d.q_size // tp_size
        local_kv_size = d.kv_size // tp_size
        q_width = local_q_size * (1 + cfg.attn_output_gate)
        self.head = "model.embed_tokens.weight" if cfg.tie_word_embeddings else "lm_head.weight"
        self.sharded_head = tp_size > 1 and not cfg.tie_word_embeddings and cfg.vocab_size % tp_size == 0
        local_vocab = cfg.vocab_size // tp_size if self.sharded_head else cfg.vocab_size
        # The quantized projection amortizes activation quantization at large vocabulary widths.
        self.quantized_draft_head = draft and cfg.vocab_size >= 65536 and h % 32 == 0 and local_vocab % 32 == 0
        if self.quantized_draft_head:
            self.add(DRAFT_WEIGHT, (h, local_vocab), "i8", nz=True)
            self.add(DRAFT_SCALE, (local_vocab,))
        self.plain("model.embed_tokens.weight", "embed_tokens.weight", (cfg.vocab_size, h))
        self.plain("model.norm.weight", "norm.weight", (h,))
        if not cfg.tie_word_embeddings:
            if self.sharded_head:
                vocab_slice = (slice(tp_rank * local_vocab, (tp_rank + 1) * local_vocab),)
                self.plain_nz("lm_head.weight", "lm_head.weight", (h, local_vocab), src_slice=vocab_slice)
            else:
                self.plain("lm_head.weight", "lm_head.weight", (cfg.vocab_size, h))
        for layer, kind in enumerate(cfg.layers_block_type):
            p = f"layers.{layer}."
            for norm in ("input_layernorm.weight", "post_attention_layernorm.weight"):
                self.plain("model." + p + norm, p + norm, (h,))
            if kind == "attention":
                qkv = tuple(zip(("q_proj", "k_proj", "v_proj"), (q_width, local_kv_size, local_kv_size), strict=True))
                qkv_slices: tuple[Index | None, ...] | None = None
                if tp_size > 1:
                    qkv_slices = (
                        (slice(tp_rank * q_width, (tp_rank + 1) * q_width),),
                        (slice(tp_rank * local_kv_size, (tp_rank + 1) * local_kv_size),),
                        (slice(tp_rank * local_kv_size, (tp_rank + 1) * local_kv_size),),
                    )
                self.packed(p + "self_attn.", "model." + p + "qkv_proj", h, qkv, quantized=True, nz=True,
                            src_slices=qkv_slices)
                o_slice = (slice(None), slice(tp_rank * local_q_size, (tp_rank + 1) * local_q_size)) if tp_size > 1 else None
                if tp_size > 1:
                    self.plain_nz("model." + p + "o_proj.weight", p + "self_attn.o_proj.weight", (local_q_size, h),
                                  src_slice=o_slice)
                else:
                    self.plain("model." + p + "o_proj.weight", p + "self_attn.o_proj.weight", (h, local_q_size),
                               src_slice=o_slice)
                for name, shape in (("q_norm", (cfg.head_dim,)), ("k_norm", (cfg.head_dim,))):
                    self.plain("model." + p + name + ".weight", p + "self_attn." + name + ".weight", shape)
            else:
                self.gdn(cfg, d, p + "linear_attn.", tp_size, tp_rank)
            self.moe(cfg, p + "mlp.", size, rank, tp_size, tp_rank)
        if draft and mtp:
            self.mtp(cfg, d, size, rank, tp_size, tp_rank)

    def add(self, name: str, shape: tuple[int, ...], dtype: str = "bf16", *, nz: bool = False) -> None:
        self.decls.append(WeightDecl(name, shape, dtype))
        if nz:
            self.nz.add(name)

    def part(self, src: str, dest: str, index: Index = (), *, transpose: bool = False,
             squeeze: int | None = None, src_slice: Index | None = None,
             qkv_split: tuple[int, int, int, int] | None = None) -> None:
        name = src if src == "lm_head.weight" or src.startswith("mtp.") else LANGUAGE_MODEL + src
        self.parts[name] = Part(dest, index, transpose, squeeze, src_slice, qkv_split)
        self.required[dest].add(name)

    def plain(self, dest: str, src: str, shape: tuple[int, ...], dtype: str = "bf16",
              *, src_slice: Index | None = None) -> None:
        self.add(dest, shape, dtype)
        self.part(src, dest, src_slice=src_slice)

    def plain_nz(self, dest: str, src: str, shape: tuple[int, ...], dtype: str = "bf16",
                 *, src_slice: Index | None = None) -> None:
        self.add(dest, shape, dtype, nz=True)
        self.part(src, dest, transpose=True, src_slice=src_slice)

    def packed(self, src: str, dest: str, h: int, parts: tuple[tuple[str, int], ...], *,
               quantized: bool = False, expert_ids: range | None = None, quantize_on_load: bool = False,
               nz: bool | None = None, src_slices: tuple[Index | None, ...] | None = None,
               qkv_splits: tuple[tuple[int, int, int, int] | None, ...] | None = None) -> None:
        """Join output channels, arranging int8/FRACTAL_NZ weights as [K, N] for CANN's matmul."""
        n = sum(width for _, width in parts)
        prefix = () if expert_ids is None else (len(expert_ids),)
        use_nz = expert_ids is not None if nz is None else nz
        transposed = quantized or expert_ids is not None or use_nz
        self.add(dest + ".weight", prefix + ((h, n) if transposed else (n, h)),
                 "i8" if quantized or quantize_on_load else "bf16", nz=use_nz)
        if quantized or quantize_on_load:
            self.add(dest + ".scale", prefix + (n,))
        if quantize_on_load:
            self.quantize_on_load.add(dest + ".weight")
        for e, expert in enumerate((None,) if expert_ids is None else expert_ids):
            base = src if expert is None else f"{src}{expert}."
            index: Index = () if expert is None else (e,)
            offset = 0
            for idx_part, (name, width) in enumerate(parts):
                outputs = slice(offset, offset + width)
                s_slice = None if src_slices is None else src_slices[idx_part]
                q_split = None if qkv_splits is None else qkv_splits[idx_part]
                self.part(base + name + ".weight", dest + ".weight",
                          index + ((slice(None), outputs) if transposed else (outputs,)), transpose=transposed,
                          src_slice=s_slice, qkv_split=q_split)
                if quantized:
                    self.part(base + name + ".weight_scale", dest + ".scale", index + (outputs,), squeeze=-1,
                              src_slice=s_slice)
                offset += width

    def gdn(self, cfg: Qwen3_5TextConfig, d: Dims, src: str, tp_size: int = 1, tp_rank: int = 0) -> None:
        dest = "model." + src
        local_conv = d.conv_dim // tp_size
        local_val = d.value_dim // tp_size
        local_vh = cfg.linear_num_value_heads // tp_size
        in_slices: tuple[Index | None, ...] | None = None
        in_splits: tuple[tuple[int, int, int, int] | None, ...] | None = None
        if tp_size > 1:
            in_slices = (
                None,
                (slice(tp_rank * local_val, (tp_rank + 1) * local_val),),
                (slice(tp_rank * local_vh, (tp_rank + 1) * local_vh),),
                (slice(tp_rank * local_vh, (tp_rank + 1) * local_vh),),
            )
            in_splits = ((d.key_dim, d.value_dim, tp_rank, tp_size), None, None, None)
        self.packed(src, dest + "in_proj", cfg.hidden_size, (("in_proj_qkv", local_conv), ("in_proj_z", local_val),
                    ("in_proj_b", local_vh), ("in_proj_a", local_vh)),
                    src_slices=in_slices, qkv_splits=in_splits)
        self.add(dest + "conv1d.weight", (cfg.linear_conv_kernel_dim, local_conv))
        self.part(src + "conv1d.weight", dest + "conv1d.weight", transpose=True, squeeze=1,
                  qkv_split=(d.key_dim, d.value_dim, tp_rank, tp_size) if tp_size > 1 else None)
        vh_slice = (slice(tp_rank * local_vh, (tp_rank + 1) * local_vh),) if tp_size > 1 else None
        out_slice = (slice(None), slice(tp_rank * local_val, (tp_rank + 1) * local_val)) if tp_size > 1 else None
        self.plain(dest + "dt_bias", src + "dt_bias", (local_vh,), src_slice=vh_slice)
        self.plain(dest + "A_log", src + "A_log", (local_vh,), "f32", src_slice=vh_slice)
        self.plain(dest + "norm.weight", src + "norm.weight", (cfg.linear_value_head_dim,))
        if tp_size > 1:
            self.plain_nz(dest + "out_proj.weight", src + "out_proj.weight", (local_val, cfg.hidden_size),
                          src_slice=out_slice)
        else:
            self.plain(dest + "out_proj.weight", src + "out_proj.weight", (cfg.hidden_size, local_val),
                       src_slice=out_slice)

    def moe(self, cfg: Qwen3_5TextConfig, src: str, size: int, rank: int, tp_size: int = 1, tp_rank: int = 0) -> None:
        h, w = cfg.hidden_size, cfg.moe_intermediate_size
        is_draft = src.startswith("mtp.")
        dest = src if is_draft else "model." + src
        local = cfg.num_experts // size
        expert_ids = range(rank * local, (rank + 1) * local)
        quantize_on_load = is_draft and h % 32 == 0 and w % 32 == 0
        self.packed(src + "experts.", dest + "experts.gate_up", h, (("gate_proj", w), ("up_proj", w)),
                    quantized=not is_draft, expert_ids=expert_ids, quantize_on_load=quantize_on_load)
        self.packed(src + "experts.", dest + "experts.down", w, (("down_proj", h),),
                    quantized=not is_draft, expert_ids=expert_ids, quantize_on_load=quantize_on_load)
        if not is_draft and cfg.shared_expert_intermediate_size:
            shared = cfg.shared_expert_intermediate_size // tp_size
            raw_n = cfg.num_experts + 2 * shared + 1
            padded_n = ((raw_n + 31) // 32) * 32
            gs_name = dest + "gate_shared.weight"
            s_row = (slice(tp_rank * shared, (tp_rank + 1) * shared),) if tp_size > 1 else None
            s_col = (slice(None), slice(tp_rank * shared, (tp_rank + 1) * shared)) if tp_size > 1 else None
            self.add(gs_name, (h, padded_n), nz=True)
            self.part(src + "gate.weight", gs_name, (slice(None), slice(0, cfg.num_experts)), transpose=True)
            self.part(src + "shared_expert.gate_proj.weight", gs_name,
                      (slice(None), slice(cfg.num_experts, cfg.num_experts + shared)), transpose=True, src_slice=s_row)
            self.part(src + "shared_expert.up_proj.weight", gs_name,
                      (slice(None), slice(cfg.num_experts + shared, cfg.num_experts + 2 * shared)),
                      transpose=True, src_slice=s_row)
            self.part(src + "shared_expert_gate.weight", gs_name,
                      (slice(None), slice(cfg.num_experts + 2 * shared, raw_n)), transpose=True)
            if tp_size > 1 and shared % 32 == 0 and h % 32 == 0:
                self.plain_nz(dest + "shared_expert.down.weight", src + "shared_expert.down_proj.weight",
                              (shared, h), src_slice=s_col)
                self.shared_down_nz = True
            else:
                self.plain(dest + "shared_expert.down.weight", src + "shared_expert.down_proj.weight",
                           (h, shared), src_slice=s_col)
        else:
            self.plain(dest + "gate.weight", src + "gate.weight", (cfg.num_experts, h))
            if cfg.shared_expert_intermediate_size:
                shared = cfg.shared_expert_intermediate_size // tp_size
                s_row = (slice(tp_rank * shared, (tp_rank + 1) * shared),) if tp_size > 1 else None
                s_col = (slice(None), slice(tp_rank * shared, (tp_rank + 1) * shared)) if tp_size > 1 else None
                self.packed(src + "shared_expert.", dest + "shared_expert.gate_up", h,
                            (("gate_proj", shared), ("up_proj", shared)), src_slices=(s_row, s_row))
                self.plain(dest + "shared_expert.down.weight", src + "shared_expert.down_proj.weight",
                           (h, shared), src_slice=s_col)
                self.plain(dest + "shared_expert_gate.weight", src + "shared_expert_gate.weight", (1, h))

    def mtp(self, cfg: Qwen3_5TextConfig, d: Dims, size: int, rank: int, tp_size: int = 1, tp_rank: int = 0) -> None:
        h = cfg.hidden_size
        local_q_size = d.q_size // tp_size
        local_kv_size = d.kv_size // tp_size
        q_width = local_q_size * (1 + cfg.attn_output_gate)
        for name in ("pre_fc_norm_embedding", "pre_fc_norm_hidden", "norm"):
            self.plain("mtp." + name + ".weight", "mtp." + name + ".weight", (h,))
        if tp_size > 1:
            self.plain_nz("mtp.fc.weight", "mtp.fc.weight", (2 * h, h))
        else:
            self.plain("mtp.fc.weight", "mtp.fc.weight", (h, 2 * h))
        p = "mtp.layers.0."
        for name in ("input_layernorm", "post_attention_layernorm"):
            self.plain(p + name + ".weight", p + name + ".weight", (h,))
        qkv = tuple(zip(("q_proj", "k_proj", "v_proj"), (q_width, local_kv_size, local_kv_size), strict=True))
        qkv_slices: tuple[Index | None, ...] | None = None
        if tp_size > 1:
            qkv_slices = (
                (slice(tp_rank * q_width, (tp_rank + 1) * q_width),),
                (slice(tp_rank * local_kv_size, (tp_rank + 1) * local_kv_size),),
                (slice(tp_rank * local_kv_size, (tp_rank + 1) * local_kv_size),),
            )
        self.packed(p + "self_attn.", p + "qkv_proj", h, qkv, nz=tp_size > 1, src_slices=qkv_slices)
        o_slice = (slice(None), slice(tp_rank * local_q_size, (tp_rank + 1) * local_q_size)) if tp_size > 1 else None
        if tp_size > 1:
            self.plain_nz(p + "o_proj.weight", p + "self_attn.o_proj.weight", (local_q_size, h), src_slice=o_slice)
        else:
            self.plain(p + "o_proj.weight", p + "self_attn.o_proj.weight", (h, local_q_size), src_slice=o_slice)
        for name, shape in (("q_norm", (cfg.head_dim,)), ("k_norm", (cfg.head_dim,))):
            self.plain(p + name + ".weight", p + "self_attn." + name + ".weight", shape)
        self.moe(cfg, p + "mlp.", size, rank, tp_size, tp_rank)

    def allocate(self, decl: WeightDecl) -> torch.Tensor | None:
        if decl.name in self.nz:
            dtype = torch.int8 if decl.format == "i8" else torch.bfloat16
            return self.npu.empty_with_format(decl.shape, dtype=dtype, device=torch.device("npu"),
                                              acl_format=FRACTAL_NZ)
        return None

    def wants_weight(self, name: str) -> bool:
        return name in self.parts

    def load_weights(self, incoming: Iterable[tuple[str, torch.Tensor]], tensors: Mapping[str, torch.Tensor]
                     ) -> set[str]:
        pending: dict[str, torch.Tensor] = {}
        derived: set[str] = set()
        remaining = {name: sources.copy() for name, sources in self.required.items()}
        for name, tensor in incoming:
            part = self.parts[name]
            target = tensors[part.name]
            staged = len(self.required[part.name]) > 1 or part.name in self.nz
            quantize_on_load = part.name in self.quantize_on_load
            if staged:
                if part.name not in pending:
                    pending[part.name] = torch.zeros(target.shape,
                                                     dtype=torch.bfloat16 if quantize_on_load else target.dtype)
                dest = pending[part.name]
            else:
                dest = target
            if part.qkv_split is not None:
                k_dim, v_dim, r, sz = part.qkv_split
                q_part, k_part, v_part = tensor.split((k_dim, k_dim, v_dim), dim=0)
                lk, lv = k_dim // sz, v_dim // sz
                tensor = torch.cat((q_part[r * lk:(r + 1) * lk], k_part[r * lk:(r + 1) * lk],
                                    v_part[r * lv:(r + 1) * lv]), dim=0)
            elif part.src_slice is not None:
                tensor = tensor[part.src_slice]
            if part.squeeze is not None:
                tensor = tensor.squeeze(part.squeeze)
            if part.transpose:
                tensor = tensor.t()
            out = dest[part.index]
            if out.shape != tensor.shape or (out.dtype == torch.int8 and tensor.dtype != torch.int8):
                raise ValueError(f"{name}: expected {tuple(out.shape)} {out.dtype}, got {tuple(tensor.shape)} {tensor.dtype}")
            remaining[part.name].remove(name)
            out.copy_(tensor)
            if not staged and self.quantized_draft_head and part.name == self.head:
                q, scale = self.npu.npu_dynamic_quant(target, dst_type=torch.int8)
                tensors[DRAFT_WEIGHT].copy_(self.npu.npu_format_cast(q.t().contiguous(), FRACTAL_NZ))
                tensors[DRAFT_SCALE].copy_(scale)
                derived.update((DRAFT_WEIGHT, DRAFT_SCALE))
            if staged and not remaining[part.name]:
                packed = pending.pop(part.name)
                if quantize_on_load:
                    experts, inputs, outputs = packed.shape
                    rows = packed.transpose(-1, -2).reshape(experts * outputs, inputs).to(target.device)
                    quantized, scale = self.npu.npu_dynamic_quant(rows, dst_type=torch.int8)
                    packed = quantized.view(experts, outputs, inputs).transpose(-1, -2).contiguous()
                    scale_name = part.name.removesuffix(".weight") + ".scale"
                    tensors[scale_name].copy_(scale.view(experts, outputs))
                    derived.add(scale_name)
                if part.name in self.nz:
                    dev_nd = packed.to(target.device)
                    if self.quantized_draft_head and part.name == self.head:
                        q, scale = self.npu.npu_dynamic_quant(dev_nd.t().contiguous(), dst_type=torch.int8)
                        tensors[DRAFT_WEIGHT].copy_(self.npu.npu_format_cast(q.t().contiguous(), FRACTAL_NZ))
                        tensors[DRAFT_SCALE].copy_(scale)
                        derived.update((DRAFT_WEIGHT, DRAFT_SCALE))
                    packed = self.npu.npu_format_cast(dev_nd, FRACTAL_NZ)
                target.copy_(packed)
        return {name for name, missing in remaining.items() if not missing} | derived


class MoeCausalLM(Qwen3_5ForCausalLM):
    def __init__(self, cfg: Qwen3_5TextConfig, page_size: int, services: Mapping[str, Any],
                 state_dtypes: Mapping[str, str], group: Any, *, draft_tokens: int = 0, lanes: int = 0,
                 draft_path: str = "", tensor_parallel: bool = False) -> None:
        if not 0 < cfg.num_experts_per_tok <= cfg.num_experts or cfg.num_experts % group.size:
            raise ValueError("Invalid Qwen MoE routing or expert parallel size")
        self.npu = import_module("torch_npu")
        from models.qwen38 import moe_triton

        self._moe_triton = moe_triton
        self.npu.npu.config.allow_internal_format = True
        self.group = group
        self.tp = tensor_parallel and group.size > 1
        tp_size = group.size if tensor_parallel else 1
        tp_rank = group.rank if tensor_parallel else 0
        self.tp_size = tp_size
        self.block_draft = (DFlash(Path(draft_path), cfg.num_hidden_layers, cfg.hidden_size,
                                   cfg.vocab_size, draft_tokens, tp_size=tp_size, tp_rank=tp_rank)
                            if draft_path else None)
        self.checkpoint = MoeWeights(cfg, group.size, group.rank, self.npu, draft=bool(draft_tokens),
                                     mtp=self.block_draft is None, tp=tensor_parallel)
        super().__init__(cfg, "bf16", page_size, services, state_dtypes, conv_width_first=True,
                         weight_decls=self.checkpoint.decls, draft_tokens=draft_tokens, lanes=lanes,
                         tp_size=tp_size)
        self._qk_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        if self.block_draft is not None:
            self._assembly.states[:] = [state for state in self._assembly.states if state.layer < cfg.num_hidden_layers]
            self._assembly.states.extend(self.block_draft.states(page_size, state_dtypes["kv_dtype"]))

    def scratch_bytes(self) -> int:
        return super().scratch_bytes() + (self.block_draft.weight_bytes if self.block_draft is not None else 0)

    def start(self) -> None:
        super().start()
        if self.block_draft is not None and not self.holder.asleep:
            top = self._layer_weights()[self.cfg.num_hidden_layers]
            self.block_draft.load(top["model.embed_tokens.weight"].device, self.npu, group=self.group)

    def _logits(self, pruned_states: torch.Tensor) -> torch.Tensor:
        if not self.checkpoint.sharded_head and self.checkpoint.head not in self.checkpoint.nz:
            return super()._logits(pruned_states)
        top = self._layer_weights()[self.cfg.num_hidden_layers]
        head = top[self.checkpoint.head]
        local = (pruned_states @ head if self.checkpoint.head in self.checkpoint.nz
                 else self.embedding.logits(pruned_states, head))
        if not self.checkpoint.sharded_head:
            return local
        return self.group.all_gather(local).transpose(0, 1).reshape(local.shape[0], self.cfg.vocab_size)

    def _draft_tokens(self, states: torch.Tensor) -> torch.Tensor:
        logits = self._draft_logits_local(states)
        if not self.checkpoint.sharded_head:
            return logits.argmax(dim=-1)
        vals, idx = logits.max(dim=-1)
        idx = idx + (self.group.rank if self.tp else 0) * logits.shape[-1]
        all_vals = self.group.all_gather(vals)
        all_idx = self.group.all_gather(idx)
        best = all_vals.argmax(dim=0, keepdim=True)
        return all_idx.gather(0, best).squeeze(0)

    def propose_block(self, bonus: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        assert self.block_draft is not None
        top = self._layer_weights()[self.cfg.num_hidden_layers]
        states = self.block_draft.propose(bonus, positions, top["model.embed_tokens.weight"], self.attn)
        return self._draft_tokens(states).view(len(bonus), -1)

    def propose_first(self, bonus: torch.Tensor, positions: torch.Tensor
                      ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        draft = self.block_draft
        assert draft is not None
        top = self._layer_weights()[self.cfg.num_hidden_layers]
        state = draft.begin(bonus, positions, top["model.embed_tokens.weight"])
        return draft.advance(state, self.attn, 0, draft.first_stage), state[1]

    def propose_last(self, state: tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]],
                     batch: int) -> torch.Tensor:
        draft = self.block_draft
        assert draft is not None
        x = draft.advance(state, self.attn, draft.first_stage, len(draft.layers))
        return self._draft_tokens(draft.finish(x, batch)).view(batch, -1)

    def declare_weights(self, declarations: list[WeightDecl]) -> None:
        self.weights.declare(declarations, allocate=self.checkpoint.allocate)

    def copy_prefix(self, command: PrefixCopy, ready: bool) -> bool:
        """Share the KV pages and GDN checkpoint between equivalent replica ranks."""
        group = self.group
        domain = group.world_rank // group.size
        send = domain == command.source_domain
        install = domain == command.destination_domain
        stores = self.stores
        sizes = {kind: store.capacity() for kind, store in stores.items()}
        valid = all(kind in sizes and 0 < count <= sizes[kind] for kind, count in command.counts.items())
        valid = valid and ({kind: len(ids) for kind, ids in command.items.items()} == command.counts
                           if send or install else not command.items)
        valid = valid and all(len(ids) == len(set(ids)) and all(0 <= i < sizes[kind] for i in ids)
                              for kind, ids in command.items.items())
        if not group.prefix_ready(ready and valid):
            return False
        top = self._layer_weights()[self.cfg.num_hidden_layers]
        device = top["model.embed_tokens.weight"].device
        indices = {kind: torch.tensor(ids, device=device, dtype=torch.int64).add_(1)
                   for kind, ids in command.items.items()}
        for declaration in self.assembly.states:
            kind = declaration.kind
            if not (count := command.counts.get(kind, 0)):
                continue
            buffers = stores[kind].bind(declaration.layer).buffers()
            for _, tensor in sorted(buffers.items()):
                if declaration.tokens_per_item:
                    tensor = tensor.unflatten(0, (-1, declaration.tokens_per_item))
                data = (tensor.index_select(0, indices[kind]) if send
                        else tensor.new_empty((count, *tensor.shape[1:])))
                group.broadcast_prefix(data, command.source_domain)
                if install:
                    tensor.index_copy_(0, indices[kind], data)
        return True

    def _draft_logits_local(self, pruned_states: torch.Tensor) -> torch.Tensor:
        if not self.checkpoint.quantized_draft_head:
            return super()._draft_logits(pruned_states)
        # Acceptance uses the target's original BF16 head.
        weights = self._layer_weights()[self.cfg.num_hidden_layers]
        quantized, token_scale = self.npu.npu_dynamic_quant(pruned_states, dst_type=torch.int8)
        return self.npu.npu_quant_matmul(quantized, weights[DRAFT_WEIGHT], weights[DRAFT_SCALE],
                                        pertoken_scale=token_scale, output_dtype=pruned_states.dtype)

    def _mtp_fc(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if "mtp.fc.weight" in self.checkpoint.nz:
            return x @ weight
        return self.linear.forward(x, weight)

    def _draft_logits(self, pruned_states: torch.Tensor) -> torch.Tensor:
        local = self._draft_logits_local(pruned_states)
        if not self.checkpoint.sharded_head or not self.checkpoint.quantized_draft_head:
            return local
        return self.group.all_gather(local).transpose(0, 1).reshape(local.shape[0], self.cfg.vocab_size)

    @cached_property
    def fused_rope(self) -> Any:
        cfg, d = self.cfg, self.dims
        q_heads = cfg.num_attention_heads // self.tp_size
        kv_heads = cfg.num_key_value_heads // self.tp_size
        tiles = (q_heads, kv_heads, cfg.head_dim, d.rotary_dim)
        width = (d.q_size // self.tp_size) * (1 + bool(cfg.attn_output_gate)) + 2 * (d.kv_size // self.tp_size)
        # This vendor kernel loads the entire row into one vector core's UB.
        if not all(x > 0 and x & (x - 1) == 0 for x in tiles) or d.rotary_dim < 32 or width > 12 * 1024:
            return None
        import_module("vllm_ascend.ops.triton.triton_utils").init_device_properties_triton()
        return import_module("vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_mrope").triton_split_qkv_rmsnorm_mrope

    def self_attention(self, layer_id: int, positions: torch.Tensor, hidden_states: torch.Tensor,
                       w: Mapping[str, torch.Tensor]) -> torch.Tensor:
        cfg, d = self.cfg, self.dims
        q_heads = cfg.num_attention_heads // self.tp_size
        kv_heads = cfg.num_key_value_heads // self.tp_size
        q_size = d.q_size // self.tp_size
        kv_size = d.kv_size // self.tp_size
        has_gate = bool(cfg.attn_output_gate)
        qkv_scale = w.get("qkv_proj.scale")
        qkv_key = "mtp.layers.0.qkv_proj.weight" if layer_id == self.draft_layer else f"model.layers.{layer_id}.qkv_proj.weight"
        if qkv_scale is not None:
            quant, scale = self.npu.npu_dynamic_quant(hidden_states, dst_type=torch.int8)
            qkv = self.npu.npu_quant_matmul(quant, w["qkv_proj.weight"], qkv_scale, pertoken_scale=scale,
                                            output_dtype=hidden_states.dtype)
        elif qkv_key in self.checkpoint.nz:
            qkv = hidden_states @ w["qkv_proj.weight"]
        else:
            qkv = self.linear.forward(hidden_states, w["qkv_proj.weight"])
        if self.fused_rope is not None:
            cos_sin = self._step_cos_sin
            if cos_sin is None:
                maximum = max(cfg.max_position_embeddings, self.rope.max_context or 0)
                cache = self.rope.cos_sin_cache(d.rotary_dim, maximum, cfg.rope_theta, qkv.device, maximum - 1)
                # Text positions are identical on all three MRoPE axes.
                cos_sin = cache.index_select(0, positions).to(qkv.dtype).unsqueeze(0).repeat(3, 1, 1)
                self._step_cos_sin = cos_sin
            gen = self._cached[0]
            qk = self._qk_cache.get((gen, layer_id))
            if qk is None:
                if len(self._qk_cache) >= len(cfg.layers_block_type):
                    self._qk_cache.clear()
                qk = (1.0 + w["q_norm.weight"], 1.0 + w["k_norm.weight"])
                self._qk_cache[(gen, layer_id)] = qk
            q, k, v, gate = self.fused_rope(
                qkv, qk[0], qk[1], cos_sin,
                q_heads, kv_heads, cfg.head_dim, cfg.rms_norm_eps,
                [d.rotary_dim // 2, 0, 0], False, rope_dim=d.rotary_dim, has_gate=has_gate)
        else:
            q_gate, k, v = qkv.split([q_size * (1 + has_gate), kv_size, kv_size], dim=-1)
            q, k, gate = self.rope.qk_norm_rope_gate(
                positions, q_gate, k, w["q_norm.weight"], w["k_norm.weight"], cfg.rms_norm_eps, q_heads,
                kv_heads, cfg.head_dim, d.rotary_dim, cfg.max_position_embeddings, cfg.rope_theta, has_gate)
        output = self.attn.forward(layer_id, q, k, v, q_heads, kv_heads, cfg.head_dim,
                                   cfg.head_dim ** -0.5)
        if has_gate and gate is not None:
            output = self.act.sigmoid_mul(output, gate)
        o_w = w["o_proj.weight"]
        o_key = "mtp.layers.0.o_proj.weight" if layer_id == self.draft_layer else f"model.layers.{layer_id}.o_proj.weight"
        if o_key in self.checkpoint.nz:
            out = output @ o_w
        else:
            out = self.linear.forward(output, o_w)
        if self.tp:
            return self.group.reduce_inplace(out)
        return out

    def linear_attention(self, layer_id: int, hidden_states: torch.Tensor, w: Mapping[str, torch.Tensor]
                         ) -> torch.Tensor:
        cfg, d = self.cfg, self.dims
        local_kh = cfg.linear_num_key_heads // self.tp_size
        local_vh = cfg.linear_num_value_heads // self.tp_size
        local_conv = d.conv_dim // self.tp_size
        local_val = d.value_dim // self.tp_size
        projections = self.linear.forward(hidden_states, w["linear_attn.in_proj.weight"])
        projected_states_qkvz, projected_states_ba = projections.split(
            (local_conv + local_val, 2 * local_vh), dim=-1)
        conv_weight = w["linear_attn.conv1d.weight"]
        core_attn_out, z = self.gdn.forward(
            layer_id, projected_states_qkvz, projected_states_ba,
            conv_weight.squeeze(1) if conv_weight.ndim == 3 else conv_weight, None, cfg.hidden_act,
            w["linear_attn.A_log"], w["linear_attn.dt_bias"], local_kh, local_vh,
            cfg.linear_key_head_dim, cfg.linear_value_head_dim)
        z_shape_og = z.shape
        if core_attn_out.ndim == 4 and core_attn_out.shape[0] == 1 and not core_attn_out.is_contiguous():
            core_attn_out = core_attn_out.squeeze(0)
        else:
            core_attn_out = core_attn_out.reshape(-1, core_attn_out.shape[-1])
        if z.is_contiguous():
            z = z.reshape(-1, z.shape[-1])
        core_attn_out = self.norm.rms_gated(core_attn_out, w["linear_attn.norm.weight"], z, cfg.rms_norm_eps)
        core_attn_out = core_attn_out.reshape(z_shape_og)
        core_attn_out = core_attn_out.reshape(*core_attn_out.shape[:-2],
                                              core_attn_out.shape[-2] * core_attn_out.shape[-1])
        out_w = w["linear_attn.out_proj.weight"]
        if f"model.layers.{layer_id}.linear_attn.out_proj.weight" in self.checkpoint.nz:
            out = core_attn_out @ out_w
        else:
            out = self.linear.forward(core_attn_out, out_w)
        if self.tp:
            return self.group.reduce_inplace(out)
        return out

    def expert_gemm(self, x: torch.Tensor, scale: torch.Tensor, groups: torch.Tensor,
                    w: Mapping[str, torch.Tensor], name: str, dtype: torch.dtype) -> torch.Tensor:
        p = "mlp.experts." + name
        return self.npu.npu_grouped_matmul(
            x=[x], weight=[w[p + ".weight"]], scale=[w[p + ".scale"]], per_token_scale=[scale],
            group_list=groups, group_list_type=1, split_item=2, group_type=0, output_dtype=dtype)[0]

    def mlp(self, x: torch.Tensor, w: Mapping[str, torch.Tensor]) -> torch.Tensor:
        cfg = self.cfg
        # The checkpoint uses renormalized softmax over the selected experts.
        gate_shared = w.get("mlp.gate_shared.weight")
        shared_dim = cfg.shared_expert_intermediate_size // self.tp_size
        if gate_shared is not None:
            proj = x @ gate_shared
            pad = proj.shape[-1] - (cfg.num_experts + 2 * shared_dim + 1)
            if pad > 0:
                logits, gate_up, shared_gate, _ = proj.split((cfg.num_experts, 2 * shared_dim, 1, pad), dim=-1)
            else:
                logits, gate_up, shared_gate = proj.split((cfg.num_experts, 2 * shared_dim, 1), dim=-1)
        else:
            logits = F.linear(x, w["mlp.gate.weight"])
            gate_up, shared_gate = None, None
        probs, top, _ = self.npu.npu_moe_gating_top_k(logits, k=cfg.num_experts_per_tok, group_select_mode=1,
                                                     norm_type=0, renorm=1)
        count = cfg.num_experts // self.group.size
        start, end = self.group.rank * count, (self.group.rank + 1) * count
        quantized = "mlp.experts.gate_up.scale" in w
        routed_input, inverse, groups, scale = self.npu.npu_moe_init_routing_v2(
            x, top, active_num=top.numel(), expert_num=cfg.num_experts, expert_tokens_num_type=1,
            expert_tokens_num_flag=True, active_expert_range=[start, end],
            quant_mode=1 if quantized else -1, **({"x_dtype": torch.int8} if quantized else {}))
        groups = groups.to(torch.int64)
        if quantized:
            y = self.expert_gemm(routed_input, scale, groups, w, "gate_up", x.dtype)
            quant, scale = self.npu.npu_dynamic_quant(self.act.silu_and_mul(y), dst_type=torch.int8)
            y = self.expert_gemm(quant, scale, groups, w, "down", x.dtype)
        else:
            y = self.npu.npu_grouped_matmul(
                x=[routed_input], weight=[w["mlp.experts.gate_up.weight"]],
                group_list=groups, group_list_type=1, split_item=2, group_type=0)[0]
            y = self.npu.npu_grouped_matmul(
                x=[self.act.silu_and_mul(y)], weight=[w["mlp.experts.down.weight"]],
                group_list=groups, group_list_type=1, split_item=2, group_type=0)[0]
        if self.group.size > 1:
            probs, inv = self._moe_triton.ep_mask_probs_inv(probs, top, inverse, start, end, x.dtype)
            routed = self.npu.npu_moe_token_unpermute(y, inv, probs=probs)
        else:
            routed = self.npu.npu_moe_token_unpermute(y, inverse, probs=probs.to(x.dtype))
        if not self.tp:
            routed = self.group.reduce(routed)
        if not shared_dim:
            return self.group.reduce_inplace(routed) if self.tp else routed
        if gate_up is not None and shared_gate is not None:
            down_in = self.act.silu_and_mul(gate_up)
            down_w = w["mlp.shared_expert.down.weight"]
            shared = down_in @ down_w if self.checkpoint.shared_down_nz else self.linear.forward(down_in, down_w)
            combined = self._moe_triton.add_sigmoid_mul(routed, shared, shared_gate)
            return self.group.reduce_inplace(combined) if self.tp else combined
        else:
            gate_up = self.linear.forward(x, w["mlp.shared_expert.gate_up.weight"])
            shared = self.linear.forward(self.act.silu_and_mul(gate_up), w["mlp.shared_expert.down.weight"])
            shared_term = F.linear(x, w["mlp.shared_expert_gate.weight"]).sigmoid() * shared
        if self.tp:
            return self.group.reduce_inplace(routed + shared_term)
        return routed + shared_term
