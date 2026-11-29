"""Parallel block proposals for a Qwen target with Ascend paged attention."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from core.contracts.state import StateDecl


@dataclass(frozen=True)
class DraftLayer:
    qkv: torch.Tensor
    out: torch.Tensor
    gate_up: torch.Tensor
    down: torch.Tensor
    query_norm: torch.Tensor
    key_norm: torch.Tensor
    input_norm: torch.Tensor
    post_norm: torch.Tensor
    window: int | None
    causal: bool


class DFlash:
    def __init__(self, directory: Path, target_layers: int, target_dim: int, vocabulary: int, depth: int,
                 *, tp_size: int = 1, tp_rank: int = 0) -> None:
        cfg = json.loads((directory / "config.json").read_text())
        draft = cfg["dflash_config"]
        self.directory = directory
        self.first_layer = target_layers
        self.target_layers = tuple(int(i) for i in draft["target_layer_ids"])
        self.width = int(cfg["hidden_size"])
        self.heads = int(cfg["num_attention_heads"])
        self.kv_heads = int(cfg["num_key_value_heads"])
        self.dim = int(cfg["head_dim"])
        if tp_size < 1 or not 0 <= tp_rank < tp_size or self.heads % tp_size or self.kv_heads % tp_size:
            raise ValueError(f"Invalid DFlash TP config: tp_size={tp_size}, tp_rank={tp_rank}")
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.local_heads = self.heads // tp_size
        self.local_kv_heads = self.kv_heads // tp_size
        self.group: Any = None
        self.eps = float(cfg["rms_norm_eps"])
        self.theta = float(cfg["rope_parameters"]["rope_theta"])
        self.block_types: tuple[str, ...] = tuple(cfg["layer_types"])
        self.window = int(cfg.get("sliding_window") or 0)
        self.mask_id = int(draft["mask_token_id"])
        self.causal: bool | None = draft.get("causal")
        self.max_position_embeddings = max(262144, int(cfg.get("max_position_embeddings") or 0))
        if (cfg.get("architectures") != ["DFlashDraftModel"] or cfg.get("hidden_act", "silu") != "silu"
                or cfg["rope_parameters"].get("rope_type", "default") != "default"
                or cfg.get("attention_bias", False) or min(self.heads, self.kv_heads, self.dim) <= 0
                or self.heads % self.kv_heads or self.dim % 2 or not self.block_types
                or len(self.block_types) != int(cfg["num_hidden_layers"])
                or set(self.block_types) - {"full_attention", "sliding_attention"}
                or ("sliding_attention" in self.block_types and self.window <= 0)):
            raise ValueError("Unsupported DFlash attention or feed-forward architecture")
        if (self.width != target_dim or int(cfg["vocab_size"]) != vocabulary
                or not self.target_layers or not 0 <= self.mask_id < vocabulary
                or tuple(sorted(set(self.target_layers))) != self.target_layers
                or any(not 0 <= i < target_layers for i in self.target_layers)
                or not 2 <= depth <= int(draft["block_size"])):
            raise ValueError("The DFlash checkpoint does not match the target geometry or verify width")
        self.layers: list[DraftLayer] = []

    @property
    def weight_bytes(self) -> int:
        # The context projection keeps its own K/V slices from the packed QKV weights.
        file_bytes = (self.directory / "model.safetensors").stat().st_size
        fc_bytes = len(self.target_layers) * self.width * self.width * 2
        ctx_kv_bytes = len(self.block_types) * self.width * self.local_kv_heads * self.dim * 4
        if self.tp_size == 1:
            return file_bytes + ctx_kv_bytes
        return (file_bytes - fc_bytes) // self.tp_size + fc_bytes + ctx_kv_bytes

    def states(self, page: int, dtype: str) -> list[StateDecl]:
        layout = ((page, self.local_kv_heads, self.dim), dtype)
        return [StateDecl("kv.paged", self.first_layer + i, {"k": layout, "v": layout},
                          "request", tokens_per_item=page) for i in range(len(self.block_types))]

    def load(self, device: torch.device, npu: Any, group: Any = None) -> None:
        self.npu = npu
        self.group = group
        self.freq = self.theta ** (torch.arange(0, self.dim, 2, device=device, dtype=torch.float32) / -self.dim)
        self.mask_id_dev = torch.tensor([self.mask_id], device=device)
        self.layers.clear()
        with safe_open(self.directory / "model.safetensors", framework="pt", device="cpu") as weights:
            def packed(names: list[str], shard_dim: int | None = None) -> torch.Tensor:
                matrices: list[torch.Tensor] = []
                for name in names:
                    t = weights.get_tensor(name)
                    if shard_dim is not None and self.tp_size > 1:
                        t = t.chunk(self.tp_size, dim=shard_dim)[self.tp_rank]
                    matrices.append(t)
                return npu.npu_format_cast(torch.cat(matrices).t().contiguous().to(device), 29)

            self.context_proj = packed(["fc.weight"])
            self.context_norm = weights.get_tensor("hidden_norm.weight").to(device)
            self.output_norm = weights.get_tensor("norm.weight").to(device)
            ctx_names: list[str] = []
            for i, kind in enumerate(self.block_types):
                prefix = f"layers.{i}."
                ctx_names.extend((prefix + "self_attn.k_proj.weight", prefix + "self_attn.v_proj.weight"))

                def matrix(*names: str, shard_dim: int | None = None) -> torch.Tensor:
                    return packed([prefix + name + ".weight" for name in names], shard_dim=shard_dim)

                def norm(name: str) -> torch.Tensor:
                    return weights.get_tensor(prefix + name + ".weight").to(device)

                window = self.window if kind == "sliding_attention" else None
                self.layers.append(DraftLayer(
                    matrix("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", shard_dim=0),
                    matrix("self_attn.o_proj", shard_dim=1),
                    matrix("mlp.gate_proj", "mlp.up_proj", shard_dim=0),
                    matrix("mlp.down_proj", shard_dim=1),
                    norm("self_attn.q_norm"), norm("self_attn.k_norm"), norm("input_layernorm"),
                    norm("post_attention_layernorm"), window, bool(window if self.causal is None else self.causal),
                ))
            self.all_context_kv = packed(ctx_names, shard_dim=0)
            cos_sin_max = self.max_position_embeddings
            phase = torch.arange(cos_sin_max, device=device, dtype=torch.float32)[:, None] * self.freq
            phase = torch.cat((phase, phase), dim=-1).view(cos_sin_max, 1, self.dim)
            self.cos_cache = phase.cos().to(self.context_norm.dtype).contiguous()
            self.sin_cache = phase.sin().to(self.context_norm.dtype).contiguous()

    def _rms(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return self.npu.npu_rms_norm(x, w, self.eps)[0]

    def _rotary(self, positions: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if dtype == self.cos_cache.dtype:
            return (self.cos_cache.index_select(0, positions).unsqueeze(0),
                    self.sin_cache.index_select(0, positions).unsqueeze(0))
        phase = positions.float()[:, None] * self.freq
        phase = torch.cat((phase, phase), dim=-1).view(1, -1, 1, self.dim)
        return phase.cos().to(dtype), phase.sin().to(dtype)

    def _heads(self, x: torch.Tensor, heads: int, norm: torch.Tensor,
               cos_sin: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        x = self._rms(x.reshape(1, -1, heads, self.dim), norm)
        return self.npu.npu_rotary_mul(x, *cos_sin).view(-1, heads, self.dim)

    def save_context(self, auxiliary: torch.Tensor, positions: torch.Tensor, attn: Any) -> None:
        features = self._rms(auxiliary @ self.context_proj, self.context_norm)
        cos_sin = self._rotary(positions, auxiliary.dtype)
        kv_chunks = (features @ self.all_context_kv).chunk(2 * len(self.layers), dim=-1)
        for i, layer in enumerate(self.layers):
            k = self._heads(kv_chunks[2 * i], self.local_kv_heads, layer.key_norm, cos_sin)
            v = kv_chunks[2 * i + 1].reshape(-1, self.local_kv_heads, self.dim)
            attn.write_block_context(self.first_layer + i, k, v)

    def propose(self, bonus: torch.Tensor, positions: torch.Tensor, embeddings: torch.Tensor, attn: Any) -> torch.Tensor:
        state = self.begin(bonus, positions, embeddings)
        x = self.advance(state, attn, 0, len(self.layers))
        return self.finish(x, len(bonus))

    @property
    def first_stage(self) -> int:
        return max(1, len(self.layers) // 3)

    def begin(self, bonus: torch.Tensor, positions: torch.Tensor, embeddings: torch.Tensor
              ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        batch = len(bonus)
        depth = len(positions) // batch
        start = embeddings.index_select(0, bonus)
        noise = embeddings.index_select(0, self.mask_id_dev)
        x = torch.cat((start[:, None], noise.view(1, 1, -1).expand(batch, depth - 1, -1)), dim=1).flatten(0, 1)
        return x, self._rotary(positions, x.dtype)

    def advance(self, state: tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]], attn: Any,
                start: int, end: int) -> torch.Tensor:
        x, cos_sin = state
        q_width, kv_width = self.local_heads * self.dim, self.local_kv_heads * self.dim
        h = self._rms(x, self.layers[start].input_norm)
        for i in range(start, end):
            layer = self.layers[i]
            q, k, v = (h @ layer.qkv).split((q_width, kv_width, kv_width), dim=-1)
            q = self._heads(q, self.local_heads, layer.query_norm, cos_sin)
            k = self._heads(k, self.local_kv_heads, layer.key_norm, cos_sin)
            v = v.reshape(-1, self.local_kv_heads, self.dim)
            output = attn.forward_block_draft(self.first_layer + i, q, k, v, layer.window, layer.causal,
                                              int(i >= self.first_stage))
            attn_out = output @ layer.out
            if self.tp_size > 1 and self.group is not None:
                attn_out = self.group.reduce_inplace(attn_out)
            h, _, x = self.npu.npu_add_rms_norm(attn_out, x, layer.post_norm, self.eps)
            mlp_out = self.npu.npu_swiglu(h @ layer.gate_up) @ layer.down
            if self.tp_size > 1 and self.group is not None:
                mlp_out = self.group.reduce_inplace(mlp_out)
            if i + 1 < end:
                h, _, x = self.npu.npu_add_rms_norm(mlp_out, x, self.layers[i + 1].input_norm, self.eps)
            else:
                x = x + mlp_out
        return x

    def finish(self, x: torch.Tensor, batch: int) -> torch.Tensor:
        return self._rms(x.view(batch, -1, self.width)[:, 1:].reshape(-1, self.width), self.output_norm)
