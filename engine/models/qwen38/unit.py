# Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
"""``models.qwen38``: Qwen3.8 dense text, ``model@1``. Adapted from SGLang's
``Qwen3_5ForCausalLM`` (srt/models/qwen3_5.py, e838360; LICENSE.sglang) for TP1, without
speculation, LoRA or quantization, with the calls of its CUDA path: the fused Q/K norm, RoPE and
gate split of an attention layer, its fused output gate, and a GDN layer's projections handed to
the backend as they are.

What moved: the parameters are declared to ``state.weights@1`` (``params``, SGLang's names, with
its fused ``qkv_proj``, ``gate_up_proj``, ``in_proj_qkvz``, ``in_proj_ba``) instead of living in
``nn.Module``s; ``load_weights`` is SGLang's, registered with the store; each op goes through a
layer unit (``layers.*``), which runs the kernel the catalog selects; ``RadixAttention`` and
``RadixLinearAttention`` are the backends ``layers.attn`` and ``layers.gdn``, prepared for the step
by the executor. The residual stream is ``GemmaRMSNorm``'s fused add (``forward_native``).
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import Any

import msgspec
import torch

from core.contracts.model import Assembly, WeightDecl
from core.contracts.state import StateDecl
from models.qwen38.config import Dims, Qwen3_5TextConfig

# (param_name, shard_name, shard_id)
STACKED_PARAMS_MAPPING: tuple[tuple[str, str, str | int | tuple[int, ...]], ...] = (
    ("qkv_proj", "q_proj", "q"),
    ("qkv_proj", "k_proj", "k"),
    ("qkv_proj", "v_proj", "v"),
    ("gate_up_proj", "gate_proj", 0),
    ("gate_up_proj", "up_proj", 1),
    # GDN
    ("in_proj_qkvz.", "in_proj_qkv.", (0, 1, 2)),
    ("in_proj_qkvz.", "in_proj_z.", 3),
    ("in_proj_ba.", "in_proj_b.", 0),
    ("in_proj_ba.", "in_proj_a.", 1),
)


def attention_params(cfg: Qwen3_5TextConfig, dtype: str, p: str) -> list[WeightDecl]:
    """A full-attention decoder layer's parameters under the prefix ``p``."""
    d = Dims.of(cfg)
    h = cfg.hidden_size
    q_heads = cfg.num_attention_heads * (1 + cfg.attn_output_gate)
    return [WeightDecl(p + "qkv_proj.weight", ((q_heads + 2 * cfg.num_key_value_heads) * cfg.head_dim, h), dtype),
            WeightDecl(p + "o_proj.weight", (h, d.q_size), dtype),
            WeightDecl(p + "q_norm.weight", (cfg.head_dim,), dtype), WeightDecl(p + "k_norm.weight", (cfg.head_dim,), dtype)]


def mlp_params(cfg: Qwen3_5TextConfig, dtype: str, p: str) -> list[WeightDecl]:
    h = cfg.hidden_size
    return [WeightDecl(p + "mlp.gate_up_proj.weight", (2 * cfg.intermediate_size, h), dtype),
            WeightDecl(p + "mlp.down_proj.weight", (h, cfg.intermediate_size), dtype),
            WeightDecl(p + "input_layernorm.weight", (h,), dtype), WeightDecl(p + "post_attention_layernorm.weight", (h,), dtype)]


def mtp_params(cfg: Qwen3_5TextConfig, dtype: str) -> list[WeightDecl]:
    """``Qwen3_5ForCausalLMMTP``'s own parameters, under ``mtp.`` (its checkpoint names, with SGLang's
    fused ``qkv_proj`` and ``gate_up_proj``): ``fc``, the two norms before it, one full-attention
    decoder layer and the final norm. The embedding and the LM head are the target's."""
    h = cfg.hidden_size
    return [WeightDecl("mtp.fc.weight", (h, 2 * h), dtype), WeightDecl("mtp.pre_fc_norm_embedding.weight", (h,), dtype),
            WeightDecl("mtp.pre_fc_norm_hidden.weight", (h,), dtype),
            *attention_params(cfg, dtype, "mtp.layers.0."), *mlp_params(cfg, dtype, "mtp.layers.0."),
            WeightDecl("mtp.norm.weight", (h,), dtype)]


def params(cfg: Qwen3_5TextConfig, dtype: str) -> list[WeightDecl]:
    """The parameters of SGLang's ``Qwen3_5ForCausalLM``, by its names. ``A_log`` is fp32 there."""
    d = Dims.of(cfg)
    h = cfg.hidden_size

    def w(name: str, *shape: int, fmt: str = dtype) -> WeightDecl:
        return WeightDecl(name, shape, fmt)

    out = [w("model.embed_tokens.weight", cfg.vocab_size, h)]
    for i, kind in enumerate(cfg.layers_block_type):
        p = f"model.layers.{i}."
        if kind == "attention":
            q_heads = cfg.num_attention_heads * (1 + cfg.attn_output_gate)
            out += [w(p + "qkv_proj.weight", (q_heads + 2 * cfg.num_key_value_heads) * cfg.head_dim, h),
                    w(p + "o_proj.weight", h, d.q_size),
                    w(p + "q_norm.weight", cfg.head_dim), w(p + "k_norm.weight", cfg.head_dim)]
        else:
            nv = cfg.linear_num_value_heads
            out += [w(p + "linear_attn.in_proj_qkvz.weight", 2 * d.key_dim + 2 * d.value_dim, h),
                    w(p + "linear_attn.in_proj_ba.weight", 2 * nv, h),
                    w(p + "linear_attn.conv1d.weight", d.conv_dim, 1, cfg.linear_conv_kernel_dim),
                    w(p + "linear_attn.dt_bias", nv), w(p + "linear_attn.A_log", nv, fmt="f32"),
                    w(p + "linear_attn.norm.weight", cfg.linear_value_head_dim),
                    w(p + "linear_attn.out_proj.weight", h, d.value_dim)]
        out += [w(p + "mlp.gate_up_proj.weight", 2 * cfg.intermediate_size, h),
                w(p + "mlp.down_proj.weight", h, cfg.intermediate_size),
                w(p + "input_layernorm.weight", h), w(p + "post_attention_layernorm.weight", h)]
    out.append(w("model.norm.weight", h))
    if not cfg.tie_word_embeddings:
        out.append(w("lm_head.weight", cfg.vocab_size, h))
    return out


DTYPE_BYTES = MappingProxyType({"bf16": 2, "f16": 2, "f32": 4})

STATE_DTYPES = MappingProxyType({"bf16": "bf16", "bfloat16": "bf16", "f16": "f16", "float16": "f16", "f32": "f32",
                                  "float32": "f32"})
"""The state dtypes stage 2 keeps, in the platform's names and SGLang's."""


def state_dtype(key: str, value: str, auto: str) -> str:
    """A state dtype key (stage2-contract.md §5.5.3): ``auto`` is ``auto``'s value; anything but bf16,
    f16 and f32 (FP8 and FP4 KV among them) is refused at start."""
    if value == "auto":
        return auto
    if value not in STATE_DTYPES:
        raise ValueError(f"{key} = {value!r}: stage 2 keeps states in bf16, f16 or f32 (or auto)")
    return STATE_DTYPES[value]


def states(cfg: Qwen3_5TextConfig, dtype: str, page_size: int, *, kv_dtype: str | None = None,
           conv_dtype: str | None = None, ssm_dtype: str = "f32", conv_width_first: bool = False,
           tp_size: int = 1) -> list[StateDecl]:
    """KV per full-attention layer (``MHATokenToKVPool``), conv and temporal state per GDN layer
    (``Mamba2StateShape``: conv ``(conv_dim, K - 1)``, temporal ``(HV, V, K)``). KV and conv are in
    ``dtype`` unless given, temporal in ``ssm_dtype`` (``Mamba2StateDType``)."""
    if (tp_size < 1 or cfg.num_key_value_heads % tp_size or cfg.linear_num_key_heads % tp_size
            or cfg.linear_num_value_heads % tp_size):
        raise ValueError(f"TP size {tp_size} must divide KV and GDN head counts")
    d = Dims.of(cfg)
    local_kv_heads = cfg.num_key_value_heads // tp_size
    local_vh = cfg.linear_num_value_heads // tp_size
    local_conv_dim = d.conv_dim // tp_size
    conv = (local_conv_dim, cfg.linear_conv_kernel_dim - 1)
    if conv_width_first:
        conv = (conv[1], conv[0])
    out: list[StateDecl] = []
    for i, kind in enumerate(cfg.layers_block_type):
        if kind == "attention":
            kv = ((page_size, local_kv_heads, cfg.head_dim), kv_dtype or dtype)
            out.append(StateDecl("kv.paged", i, {"k": kv, "v": kv}, "request", tokens_per_item=page_size))
        else:
            temporal = (local_vh, cfg.linear_value_head_dim, cfg.linear_key_head_dim)
            out.append(StateDecl("gdn.slots", i, {"conv": (conv, conv_dtype or dtype),
                                                  "temporal": (temporal, ssm_dtype)}, "slot"))
    return out


class Qwen3_5ForCausalLM:
    """``model@1``; with ``draft_tokens`` (speculation on, doc/specs/mtp.md) also the draft model, its
    MTP layer (``DraftModel``)."""

    def __init__(self, cfg: Qwen3_5TextConfig, dtype: str, page_size: int, services: Mapping[str, Any],
                 state_dtypes: Mapping[str, str] | None = None, *, draft_tokens: int = 0, lanes: int = 0,
                 conv_width_first: bool = False, weight_decls: list[WeightDecl] | None = None,
                 tp_size: int = 1) -> None:
        self.cfg, self.dims = cfg, Dims.of(cfg)
        s = services
        self.weights, self.kv, self.gdn_states = s["state.weights@1"], s["state.kv.paged@1"], s["state.gdn.slots@1"]
        self.holder = s["state.holder@1"]
        self.linear, self.embedding, self.norm = s["layers.linear@1"], s["layers.embedding@1"], s["layers.norm@1"]
        self.rope, self.act, self.attn, self.gdn = (s["layers.rope@1"], s["layers.activation@1"], s["layers.attn@1"],
                                                    s["layers.gdn@1"])
        decls = states(cfg, dtype, page_size, conv_width_first=conv_width_first, tp_size=tp_size, **(state_dtypes or {}))
        weights = params(cfg, dtype) if weight_decls is None else weight_decls
        self.draft_tokens, self.lanes = draft_tokens, lanes
        self._dtype = dtype
        self._conv_width_first = conv_width_first
        if draft_tokens:  # the draft model's one attention layer keeps its KV in the same pages
            kv = next(d for d in decls if d.kind == "kv.paged")
            decls.append(msgspec.structs.replace(kv, layer=cfg.num_hidden_layers))
            if weight_decls is None:
                weights += mtp_params(cfg, dtype)
        self._assembly = Assembly(["layers.attn@1" if k == "attention" else "layers.gdn@1"
                                   for k in cfg.layers_block_type], decls, weights)
        self._views: list[Any] = []
        self._cached: tuple[int, list[Mapping[str, torch.Tensor]]] = (-1, [])
        self._step_cos_sin: torch.Tensor | None = None
        self._plus1_cache: tuple[int, list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor | None] = (-1, [], None)

    @property
    def assembly(self) -> Assembly:
        return self._assembly

    @property
    def backends(self) -> Mapping[str, Any]:
        return {"layers.attn@1": self.attn, "layers.gdn@1": self.gdn}

    @property
    def stores(self) -> Mapping[str, Any]:
        return {"kv.paged": self.kv, "gdn.slots": self.gdn_states}

    def start(self) -> None:
        a = self._assembly
        self.declare_weights(a.weights)
        # The pools are sized from what is left once the weights are allocated (state.holder@1).
        weights = self.weights.bind("").buffers().values()
        self.holder.size(a.states, sum(t.numel() * t.element_size() for t in weights) + self.scratch_bytes())
        for kind, store in self.stores.items():
            declarations = [s for s in a.states if s.kind == kind]
            if declarations:
                store.declare(declarations)
        self.weights.load()
        self._views = [self.weights.bind(f"model.layers.{i}.") for i in range(self.cfg.num_hidden_layers)]
        self._views.append(self.weights.bind(""))
        if self.draft_tokens and getattr(self, "block_draft", None) is None:
            self._views += [self.weights.bind("mtp."), self.weights.bind("mtp.layers.0.")]

    def declare_weights(self, declarations: list[WeightDecl]) -> None:
        self.weights.declare(declarations)

    def close(self) -> None:
        self._views.clear()
        self._cached = (-1, [])

    def scratch_bytes(self) -> int:
        """What speculation keeps besides the states, from the same budget: the GDN states after each
        token of a verify step, per lane (``state.gdn_slots``'s intermediate buffers)."""
        if not self.draft_tokens:
            return 0
        per_step = 0
        for d in self._assembly.states:
            if d.kind != "gdn.slots":
                continue
            for name, (shape, dtype) in d.tensors.items():
                if (name == "temporal" and 2 <= self.draft_tokens <= 8 and self._conv_width_first
                        and len(shape) == 3 and shape[1:] == (128, 128) and dtype == "f32"):
                    per_step += shape[0] * 257 * 4
                else:
                    per_step += math.prod(shape) * DTYPE_BYTES[dtype]
        return per_step * self.lanes * self.draft_tokens

    @property
    def draft_layer(self) -> int:
        return self.cfg.num_hidden_layers

    @property
    def hidden_size(self) -> int:
        return self.cfg.hidden_size

    @property
    def dtype(self) -> str:
        return self._dtype

    # -------------------------------------------------------------- weights

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]], params_dict: Mapping[str, torch.Tensor]
                     ) -> set[str]:
        """``Qwen3_5ForCausalLM.load_weights`` with TP1's weight loaders."""
        loaded_params: set[str] = set()
        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue
            if "mtp" in name and not (self.draft_tokens and name.startswith("mtp.")):
                continue
            if "visual" in name:
                continue
            if "language_model" in name:
                name = name.replace(r"model.language_model.", r"model.")
            if ".self_attn." in name:
                name = name.replace(".self_attn", "")

            for param_name, weight_name, shard_id in STACKED_PARAMS_MAPPING:
                if weight_name not in name:
                    continue
                if "mlp.experts" in name:
                    continue
                name = name.replace(weight_name, param_name)
                if name not in params_dict:
                    continue
                self._load_shard(name, params_dict[name], loaded_weight, shard_id)
                break
            else:
                if name not in params_dict:
                    continue
                default_weight_loader(params_dict[name], loaded_weight)
            loaded_params.add(name)
        return loaded_params

    def output_sizes(self, name: str) -> list[int]:
        """``MergedColumnParallelLinear.output_sizes`` of a fused parameter."""
        cfg, d = self.cfg, self.dims
        if "gate_up_proj" in name:
            return [cfg.intermediate_size, cfg.intermediate_size]
        if "in_proj_qkvz" in name:
            return [d.key_dim, d.key_dim, d.value_dim, d.value_dim]
        if "in_proj_ba" in name:
            return [cfg.linear_num_value_heads, cfg.linear_num_value_heads]
        raise KeyError(name)

    def _load_shard(self, name: str, param: torch.Tensor, loaded_weight: torch.Tensor,
                    shard_id: str | int | tuple[int, ...]) -> None:
        if isinstance(shard_id, str):  # QKVParallelLinear.weight_loader
            cfg = self.cfg
            q_size = cfg.num_attention_heads * (1 + cfg.attn_output_gate) * cfg.head_dim
            kv_size = cfg.num_key_value_heads * cfg.head_dim
            offset, size = {"q": (0, q_size), "k": (q_size, kv_size), "v": (q_size + kv_size, kv_size)}[shard_id]
            param.narrow(0, offset, size).copy_(loaded_weight)
            return
        sizes = self.output_sizes(name)
        if isinstance(shard_id, tuple):  # Qwen3_5GatedDeltaNet._make_packed_weight_loader
            chunks = loaded_weight.split([sizes[i] for i in shard_id], dim=0)
            for idx, chunk in zip(shard_id, chunks, strict=True):
                self._load_shard(name, param, chunk, idx)
            return
        param.narrow(0, sum(sizes[:shard_id]), sizes[shard_id]).copy_(loaded_weight)  # MergedColumnParallelLinear

    def _layer_weights(self) -> list[Mapping[str, torch.Tensor]]:
        generation = self.weights.bind("").generation
        if self._cached[0] != generation:
            self._cached = (generation, [v.buffers() for v in self._views])
        return self._cached[1]

    # -------------------------------------------------------------- forward

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, last_index: torch.Tensor) -> torch.Tensor:
        return self._logits(self._hidden(input_ids, positions)[last_index])

    def forward_hidden(self, input_ids: torch.Tensor, positions: torch.Tensor, last_index: torch.Tensor
                       ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self._hidden(input_ids, positions)
        return self._logits(hidden[last_index]), hidden

    def _logits(self, pruned_states: torch.Tensor) -> torch.Tensor:
        """``LogitsProcessor``: the LM head on each row's last hidden state."""
        top = self._layer_weights()[self.cfg.num_hidden_layers]
        return self.embedding.logits(pruned_states, top["model.embed_tokens.weight" if self.cfg.tie_word_embeddings
                                                         else "lm_head.weight"])

    def _draft_logits(self, pruned_states: torch.Tensor) -> torch.Tensor:
        return self._logits(pruned_states)

    def _mtp_fc(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return self.linear.forward(x, weight)

    def draft_forward(self, input_ids: torch.Tensor, positions: torch.Tensor, hidden: torch.Tensor,
                      last_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``Qwen3_5ForCausalLMMTP.forward``: ``fc`` over the normed embedding and the normed hidden
        state, its one decoder layer (``Qwen3_5AttentionDecoderLayer``, KV as ``draft_layer``), its
        final norm, the shared LM head."""
        eps = self.cfg.rms_norm_eps
        weights = self._layer_weights()
        top, mtp, layer = weights[self.cfg.num_hidden_layers], weights[-2], weights[-1]
        embeds = self.norm.gemma_rms(self.embedding.embed(input_ids, top["model.embed_tokens.weight"]),
                                     mtp["pre_fc_norm_embedding.weight"], eps)
        hidden = self.norm.gemma_rms(hidden, mtp["pre_fc_norm_hidden.weight"], eps)
        hidden_states = self._mtp_fc(torch.cat([embeds, hidden], dim=-1), mtp["fc.weight"])
        residual = hidden_states
        hidden_states = self.norm.gemma_rms(hidden_states, layer["input_layernorm.weight"], eps)
        hidden_states = self.self_attention(self.draft_layer, positions, hidden_states, layer)
        # All tokens write draft KV. The only attention layer has already run,
        # so the pointwise remainder only needs the logits-producing rows.
        hidden_states, residual = self.norm.gemma_rms(
            hidden_states.index_select(0, last_index), layer["post_attention_layernorm.weight"], eps,
            residual.index_select(0, last_index))
        hidden_states = self.mlp(hidden_states, layer)
        hidden_states, _ = self.norm.gemma_rms(hidden_states, mtp["norm.weight"], eps, residual)
        return self._draft_logits(hidden_states), hidden_states

    def _hidden(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """The decoder over the step's tokens: every token's hidden state after the final norm."""
        cfg, eps = self.cfg, self.cfg.rms_norm_eps
        weights = self._layer_weights()
        top = weights[cfg.num_hidden_layers]
        hidden_states = self.embedding.embed(input_ids, top["model.embed_tokens.weight"])
        use_add_rms = top["model.norm.weight"].device.type == "npu"
        layer_plus1: list[tuple[torch.Tensor, torch.Tensor]] = []
        top_plus1: torch.Tensor = top["model.norm.weight"]
        if use_add_rms:
            gen = self._cached[0]
            if self._plus1_cache[0] != gen or self._plus1_cache[2] is None:
                layer_plus1 = [
                    ((1.0 + weights[i]["input_layernorm.weight"]).contiguous(),
                     (1.0 + weights[i]["post_attention_layernorm.weight"]).contiguous())
                    for i in range(len(cfg.layers_block_type))
                ]
                top_plus1 = (1.0 + top["model.norm.weight"]).contiguous()
                self._plus1_cache = (gen, layer_plus1, top_plus1)
            else:
                layer_plus1, top_plus1 = self._plus1_cache[1], self._plus1_cache[2]
        norm_fn = self.norm.rms if use_add_rms else self.norm.gemma_rms
        residual: torch.Tensor | None = None
        draft = getattr(self, "block_draft", None)
        target_set = set(draft.target_layers) if draft is not None else ()
        features: list[torch.Tensor] = []
        capture_prev = False
        self._step_cos_sin = None
        try:
            for layer_id, kind in enumerate(cfg.layers_block_type):
                w = weights[layer_id]
                in_w, post_w = (layer_plus1[layer_id] if use_add_rms
                                else (w["input_layernorm.weight"], w["post_attention_layernorm.weight"]))
                if residual is None:
                    residual = hidden_states
                    hidden_states = norm_fn(hidden_states, in_w, eps)
                else:
                    hidden_states, residual = norm_fn(hidden_states, in_w, eps, residual)
                    assert residual is not None
                    if capture_prev:
                        features.append(residual)
                if kind == "attention":
                    hidden_states = self.self_attention(layer_id, positions, hidden_states, w)
                else:
                    hidden_states = self.linear_attention(layer_id, hidden_states, w)
                hidden_states, residual = norm_fn(hidden_states, post_w, eps, residual)
                hidden_states = self.mlp(hidden_states, w)
                capture_prev = layer_id in target_set
            final_w = top_plus1 if use_add_rms else top["model.norm.weight"]
            hidden_states, residual = norm_fn(hidden_states, final_w, eps, residual)
            if capture_prev:
                assert residual is not None
                features.append(residual)
            if draft is not None:
                draft.save_context(torch.cat(features, dim=-1), positions, self.attn)
            return hidden_states
        finally:
            self._step_cos_sin = None

    def mlp(self, x: torch.Tensor, w: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """``Qwen2MoeMLP``: ``gate_up_proj``, ``SiluAndMul``, ``down_proj``."""
        gate_up = self.linear.forward(x, w["mlp.gate_up_proj.weight"])
        return self.linear.forward(self.act.silu_and_mul(gate_up), w["mlp.down_proj.weight"])

    def self_attention(self, layer_id: int, positions: torch.Tensor, hidden_states: torch.Tensor,
                       w: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """``Qwen3_5AttentionDecoderLayer.self_attention`` with ``forward_prepare_cuda_fused``."""
        cfg, d = self.cfg, self.dims
        head_dim, num_heads = cfg.head_dim, cfg.num_attention_heads
        has_gate = bool(cfg.attn_output_gate)
        qkv = self.linear.forward(hidden_states, w["qkv_proj.weight"])
        q_gate, k, v = qkv.split([d.q_size * (1 + has_gate), d.kv_size, d.kv_size], dim=-1)
        q, k, gate = self.rope.qk_norm_rope_gate(
            positions, q_gate, k, w["q_norm.weight"], w["k_norm.weight"], cfg.rms_norm_eps, num_heads,
            cfg.num_key_value_heads, head_dim, d.rotary_dim, cfg.max_position_embeddings, cfg.rope_theta, has_gate)

        attn_output = self.attn.forward(layer_id, q, k, v, num_heads, cfg.num_key_value_heads, head_dim,
                                        head_dim ** -0.5)
        if gate is not None:
            attn_output = self.act.sigmoid_mul(attn_output, gate)
        return self.linear.forward(attn_output, w["o_proj.weight"])

    def linear_attention(self, layer_id: int, hidden_states: torch.Tensor, w: Mapping[str, torch.Tensor]
                         ) -> torch.Tensor:
        """``Qwen3_5GatedDeltaNet.forward``: input projections, the core attention
        (``RadixLinearAttention``, which takes the projections apart), gated norm, output
        projection."""
        cfg = self.cfg
        if "linear_attn.in_proj.weight" in w:
            projections = self.linear.forward(hidden_states, w["linear_attn.in_proj.weight"])
            projected_states_qkvz, projected_states_ba = projections.split(
                (self.dims.conv_dim + self.dims.value_dim, 2 * cfg.linear_num_value_heads), dim=-1)
        else:
            projected_states_qkvz = self.linear.forward(hidden_states, w["linear_attn.in_proj_qkvz.weight"])
            projected_states_ba = self.linear.forward(hidden_states, w["linear_attn.in_proj_ba.weight"])

        conv_weight = w["linear_attn.conv1d.weight"]
        core_attn_out, z = self.gdn.forward(
            layer_id, projected_states_qkvz, projected_states_ba,
            conv_weight.squeeze(1) if conv_weight.ndim == 3 else conv_weight, None, cfg.hidden_act, w["linear_attn.A_log"],
            w["linear_attn.dt_bias"], cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.linear_key_head_dim,
            cfg.linear_value_head_dim)

        z_shape_og = z.shape
        if core_attn_out.ndim == 4 and core_attn_out.shape[0] == 1 and not core_attn_out.is_contiguous():
            core_attn_out = core_attn_out.squeeze(0)
        else:
            core_attn_out = core_attn_out.reshape(-1, core_attn_out.shape[-1])
        if z.is_contiguous():  # a view of the projection (use_strided_prefill_z) goes to the norm as it is
            z = z.reshape(-1, z.shape[-1])
        core_attn_out = self.norm.rms_gated(core_attn_out, w["linear_attn.norm.weight"], z, cfg.rms_norm_eps)
        core_attn_out = core_attn_out.reshape(z_shape_og)
        core_attn_out = core_attn_out.reshape(*core_attn_out.shape[:-2],
                                              core_attn_out.shape[-2] * core_attn_out.shape[-1])
        out_w = w["linear_attn.out_proj.weight"]
        if out_w.shape[0] == core_attn_out.shape[-1] and out_w.shape[1] == cfg.hidden_size:
            return core_attn_out @ out_w
        return self.linear.forward(core_attn_out, out_w)


def default_weight_loader(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
    """Default weight loader."""
    if param.numel() == 1 and loaded_weight.numel() == 1:
        param.fill_(loaded_weight.item())
    else:
        assert param.size() == loaded_weight.size(), (
            f"Attempted to load weight ({loaded_weight.size()}) into parameter ({param.size()})")
        param.copy_(loaded_weight)


def hf_config(path: str, inline: dict[str, Any]) -> dict[str, Any]:
    if path:
        with open(os.path.join(path, "config.json")) as f:
            return json.load(f)
    if not inline:
        raise ValueError("models.qwen38 needs model.path or model.hf_config")
    return inline


class Unit:
    SERVICES = ("state.weights@1", "state.holder@1", "state.kv.paged@1", "state.gdn.slots@1", "layers.linear@1",
                "layers.embedding@1", "layers.norm@1", "layers.rope@1", "layers.activation@1", "layers.attn@1",
                "layers.gdn@1")

    def __init__(self, ctx: Any, config: Any) -> None:
        cfg = Qwen3_5TextConfig.from_hf(hf_config(config["model.path"], dict(config["model.hf_config"])))
        services = {name: ctx.use(name) for name in self.SERVICES}
        dtype = config["model.dtype"]
        state_dtypes = {
            "kv_dtype": state_dtype("state.kv.dtype", config["state.kv.dtype"], dtype),
            "conv_dtype": state_dtype("state.gdn.conv_dtype", config["state.gdn.conv_dtype"], "bf16"),
            "ssm_dtype": state_dtype("state.gdn.ssm_dtype", config["state.gdn.ssm_dtype"],
                                     STATE_DTYPES.get(cfg.mamba_ssm_dtype, "f32"))}
        # Speculation (doc/specs/mtp.md); executors.pytorch, which declares the keys, checks them.
        draft_tokens = config["spec.num_draft_tokens"] if config["spec.algorithm"] else 0
        self.model: Qwen3_5ForCausalLM
        draft_path = config["qwen.dflash_path"]
        if draft_path and not (cfg.num_experts and draft_tokens):
            raise ValueError("qwen.dflash_path requires speculative decoding on a Qwen MoE target")
        if cfg.num_experts:
            from models.qwen38.moe import MoeCausalLM

            group = ctx.get("comm.group@1")
            if group is None:
                raise RuntimeError("Qwen MoE requires the worker communication unit")
            model = MoeCausalLM(cfg, config["state.kv.page_size"], services, state_dtypes, group,
                                draft_tokens=draft_tokens, lanes=config["batch.max_rows"] if draft_tokens else 0,
                                draft_path=draft_path, tensor_parallel=bool(config["qwen.tensor_parallel"]))
            self.model = model
            loader = model.checkpoint.load_weights
        else:
            self.model = Qwen3_5ForCausalLM(cfg, dtype, config["state.kv.page_size"], services, state_dtypes,
                                            draft_tokens=draft_tokens, lanes=config["batch.max_rows"] if draft_tokens else 0,
                                            conv_width_first=config["gdn.conv_width_first"])
            loader = self.model.load_weights
        ctx.register("state.weights@1", loader, label="load_weights")
        ctx.effect(lambda: self.model.close, label="Qwen weight bindings")
        self.model.start()
        ctx.provide("model@1", self.model)
