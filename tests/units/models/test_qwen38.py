"""models.qwen38 and core.state.weights: SGLang's parameters of Qwen3.5, filled from an HF
checkpoint by SGLang's ``load_weights``; dummy weights; ``refit`` in place; every worker unit
passes the manifest rules."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import msgspec
import pytest
import torch

from core.common.framework import FrameworkModules
from core.manifest.checks import check_tree
from core.state.weights.unit import Refit, WeightStore
from models.qwen38.config import Qwen3_5TextConfig as Config
from models.qwen38.dflash import DFlash
from models.qwen38.moe import DRAFT_SCALE, DRAFT_WEIGHT, LANGUAGE_MODEL, MoeWeights
from models.qwen38.unit import Qwen3_5ForCausalLM, params
from platforms.torch_eager import TorchEagerPlatform
from tests.units.support.worker import ENGINE, WORKER_UNITS, hf_model, save_checkpoint, tiny_config


def store_for(path: str, cfg: Config) -> tuple[WeightStore, Qwen3_5ForCausalLM]:
    store = WeightStore(TorchEagerPlatform(), path, 1234)
    model = Qwen3_5ForCausalLM(cfg, "f32", 4, defaultdict[str, Any](lambda: None))
    store.declare(params(cfg, "f32"))
    store.register(model.load_weights)
    return store, model


def test_load_weights_fuses_the_hf_checkpoint_into_sglangs_parameters(tmp_path: Path) -> None:
    hf_cfg = tiny_config()
    hf = hf_model(hf_cfg)
    cfg = Config.from_hf(hf_cfg.to_dict())
    assert ["attention" if t == "full_attention" else t for t in hf_cfg.layer_types or []] == cfg.layers_block_type
    store, _ = store_for(str(save_checkpoint(hf, tmp_path)), cfg)
    store.load()
    got, want = store.tensors, {k: v.detach() for k, v in hf.state_dict().items()}
    a, g = "model.layers.3.", "model.layers.0.linear_attn."
    assert torch.equal(got[a + "qkv_proj.weight"],
                       torch.cat([want[a + f"self_attn.{p}_proj.weight"] for p in "qkv"]))
    assert torch.equal(got[a + "q_norm.weight"], want[a + "self_attn.q_norm.weight"])
    assert torch.equal(got[g + "in_proj_qkvz.weight"], torch.cat([want[g + "in_proj_qkv.weight"],
                                                                   want[g + "in_proj_z.weight"]]))
    assert torch.equal(got[g + "in_proj_ba.weight"], torch.cat([want[g + "in_proj_b.weight"],
                                                                 want[g + "in_proj_a.weight"]]))
    assert torch.equal(got["model.layers.1.mlp.gate_up_proj.weight"],
                       torch.cat([want["model.layers.1.mlp.gate_proj.weight"], want["model.layers.1.mlp.up_proj.weight"]]))
    assert got[g + "A_log"].dtype == torch.float32 and torch.equal(got["lm_head.weight"], want["lm_head.weight"])
    assert store.version == f"1:{tmp_path}"


def test_a_checkpoint_without_a_declared_weight_is_refused(tmp_path: Path) -> None:
    hf_cfg = tiny_config()
    cfg = Config.from_hf(hf_cfg.to_dict())
    hf = hf_model(hf_cfg)
    del hf.lm_head
    hf.config.tie_word_embeddings = True
    store, _ = store_for(str(save_checkpoint(hf, tmp_path)), cfg)
    with pytest.raises(RuntimeError, match="no weights for"):
        store.load()


def test_qwen_moe_loads_only_local_experts_and_requires_every_packed_shard() -> None:
    cfg = msgspec.structs.replace(Config.from_hf(tiny_config().to_dict()), num_experts=4, num_experts_per_tok=2,
                                  moe_intermediate_size=6, shared_expert_intermediate_size=8)

    class Npu:
        def npu_format_cast(self, value: torch.Tensor, fmt: int) -> torch.Tensor:
            assert fmt == 29
            return value

    loader = MoeWeights(cfg, size=2, rank=1, npu=Npu(), draft=True)
    prefix = "layers.0.mlp.experts."
    packed = "model." + prefix + "gate_up.weight"
    expert0 = loader.parts[LANGUAGE_MODEL + prefix + "2.gate_proj.weight"]
    assert expert0.name == packed
    assert not loader.wants_weight(LANGUAGE_MODEL + prefix + "0.gate_proj.weight")
    h, width = cfg.hidden_size, cfg.moe_intermediate_size
    target = torch.zeros((2, h, 2 * width), dtype=torch.int8)
    shards = [
        (f"{LANGUAGE_MODEL}{prefix}{expert}.{projection}_proj.weight",
         (torch.arange(width * h).view(width, h) + 11 * expert + j).to(torch.int8))
        for expert in (2, 3) for j, projection in enumerate(("gate", "up"))
    ]
    assert loader.load_weights(shards[:-1], {packed: target}) == set()
    assert not torch.count_nonzero(target)
    assert loader.load_weights(reversed(shards), {packed: target}) == {packed}
    assert torch.equal(target[0], torch.cat([shards[0][1], shards[1][1]]).T)
    assert torch.equal(target[1], torch.cat([shards[2][1], shards[3][1]]).T)

    draft_experts = "mtp.layers.0.mlp.experts."
    draft_packed = draft_experts + "gate_up.weight"
    draft_target = torch.empty_like(target, dtype=torch.bfloat16)
    draft_shards = [(name.replace(LANGUAGE_MODEL + prefix, draft_experts), value.to(torch.bfloat16))
                    for name, value in shards]
    assert not loader.wants_weight(draft_experts + "0.gate_proj.weight")
    assert loader.load_weights(draft_shards, {draft_packed: draft_target}) == {draft_packed}
    assert torch.equal(draft_target, target.to(torch.bfloat16))

    gdn = cfg.layers_block_type.index("linear_attention")
    prefix = f"layers.{gdn}.linear_attn."
    projected = f"model.{prefix}in_proj.weight"
    conv = f"model.{prefix}conv1d.weight"
    ds = {d.name: d for d in loader.decls}
    projection_target = torch.empty(ds[projected].shape, dtype=torch.bfloat16)
    conv_target = torch.empty(ds[conv].shape, dtype=torch.bfloat16)
    width, conv_dim = conv_target.shape
    v_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
    parts = tuple(torch.full((n, h), i + 1, dtype=torch.bfloat16)
                  for i, n in enumerate((conv_dim, v_dim, cfg.linear_num_value_heads, cfg.linear_num_value_heads)))
    names = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")
    conv_checkpoint = torch.arange(width * conv_dim, dtype=torch.float32).view(conv_dim, 1, width).to(torch.bfloat16)
    packed_shards = [(f"{LANGUAGE_MODEL}{prefix}{n}.weight", t) for n, t in zip(names, parts, strict=True)]
    packed_shards.append((f"{LANGUAGE_MODEL}{prefix}conv1d.weight", conv_checkpoint))
    assert loader.load_weights(reversed(packed_shards), {projected: projection_target, conv: conv_target}) == {projected, conv}
    assert torch.equal(projection_target, torch.cat(parts))
    assert torch.equal(conv_target, conv_checkpoint.squeeze(1).T)


@pytest.mark.parametrize("tied", [True, False])
def test_qwen_moe_refills_the_quantized_draft_head_with_its_source(tied: bool) -> None:
    cfg = msgspec.structs.replace(Config.from_hf(tiny_config().to_dict()), vocab_size=65536, hidden_size=32,
                                  tie_word_embeddings=tied, num_experts=4, num_experts_per_tok=2,
                                  moe_intermediate_size=6, shared_expert_intermediate_size=8)

    class Npu:
        def npu_dynamic_quant(self, value: torch.Tensor, *, dst_type: torch.dtype
                              ) -> tuple[torch.Tensor, torch.Tensor]:
            scale = value[:, 0].float() / 32
            return (value.float() / scale[:, None]).to(dst_type), scale

        def npu_format_cast(self, value: torch.Tensor, fmt: int) -> torch.Tensor:
            assert fmt == 29
            return value

    loader = MoeWeights(cfg, size=1, rank=0, npu=Npu(), draft=True)
    name = "model.embed_tokens.weight" if tied else "lm_head.weight"
    checkpoint_name = LANGUAGE_MODEL + "embed_tokens.weight" if tied else name
    shape = (cfg.vocab_size, cfg.hidden_size)
    buffers = {name: torch.empty(shape, dtype=torch.bfloat16),
               DRAFT_WEIGHT: torch.empty((cfg.hidden_size, cfg.vocab_size), dtype=torch.int8),
               DRAFT_SCALE: torch.empty((cfg.vocab_size,), dtype=torch.bfloat16)}
    for expected in (1.0, 2.0):
        weight = torch.full(shape, expected, dtype=torch.bfloat16)
        loaded = loader.load_weights([(checkpoint_name, weight)], buffers)
        assert loaded == set(buffers)
        assert torch.equal(buffers[name], weight)
        assert bool((buffers[DRAFT_WEIGHT] == 32).all())
        assert bool((buffers[DRAFT_SCALE] == expected / 32).all())


def test_qwen_moe_quantizes_complete_draft_expert_weights_on_load_and_refit() -> None:
    cfg = msgspec.structs.replace(Config.from_hf(tiny_config().to_dict()), hidden_size=32,
                                  num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32)

    class Npu:
        def npu_format_cast(self, value: torch.Tensor, fmt: int) -> torch.Tensor:
            assert fmt == 29 and value.dtype == torch.int8
            return value

        def npu_dynamic_quant(self, value: torch.Tensor, *, dst_type: torch.dtype
                              ) -> tuple[torch.Tensor, torch.Tensor]:
            assert value.ndim == 2 and value.dtype == torch.bfloat16
            scale = value[:, 0].float() / 8
            return (value.float() / scale[:, None]).to(dst_type), scale

    loader = MoeWeights(cfg, size=2, rank=1, npu=Npu(), draft=True)
    prefix = "mtp.layers.0.mlp.experts."
    packed = prefix + "gate_up.weight"
    scales = prefix + "gate_up.scale"
    declarations = {decl.name: decl for decl in loader.decls}
    assert declarations[packed].format == "i8"
    buffers = {packed: torch.zeros(declarations[packed].shape, dtype=torch.int8),
               scales: torch.zeros(declarations[scales].shape, dtype=torch.bfloat16)}
    for refit in (1, 2):
        inputs = []
        expected = []
        for expert in (2, 3):
            weights = []
            for projection, multiplier in (("gate", 1), ("up", 2)):
                channels = ((torch.arange(32) + 1) * (refit * expert * multiplier)).bfloat16()
                shard = channels[:, None].repeat(1, 32)
                shard[:, 1] *= 2
                inputs.append((f"{prefix}{expert}.{projection}_proj.weight", shard))
                weights.append(shard)
            expected.append(torch.cat(weights))
        original = {name: buf.clone() for name, buf in buffers.items()}
        assert loader.load_weights(inputs[:-1], buffers) == set()
        assert all(torch.equal(buf, original[name]) for name, buf in buffers.items())
        assert loader.load_weights(reversed(inputs), buffers) == set(buffers)
        raw = torch.stack(expected)
        scale = raw[:, :, 0] / 8
        assert torch.equal(buffers[scales], scale)
        assert torch.equal(buffers[packed], (raw / scale[:, :, None]).transpose(1, 2).to(torch.int8))


def test_block_draft_declares_its_own_paged_layers_and_checks_the_target(tmp_path: Path) -> None:
    config = dict(architectures=["DFlashDraftModel"], hidden_size=64, vocab_size=128,
                  num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                  rms_norm_eps=1e-6, num_hidden_layers=2, rope_parameters={"rope_theta": 1e4},
                  layer_types=["sliding_attention", "full_attention"], sliding_window=32,
                  dflash_config=dict(block_size=8, mask_token_id=127, target_layer_ids=[1, 3]))
    (tmp_path / "config.json").write_bytes(msgspec.json.encode(config))
    draft = DFlash(tmp_path, target_layers=5, target_dim=64, vocabulary=128, depth=7)
    pages = draft.states(128, "bf16")
    assert draft.target_layers == (1, 3)
    assert [state.layer for state in pages] == [5, 6]
    assert all(state.tensors == {"k": ((128, 2, 16), "bf16"), "v": ((128, 2, 16), "bf16")}
               and state.tokens_per_item == 128 for state in pages)
    for layers, width, depth in ((3, 64, 7), (5, 96, 8), (5, 64, 9)):
        with pytest.raises(ValueError, match="geometry or verify width"):
            DFlash(tmp_path, layers, width, 128, depth)


def test_dummy_weights_then_refit_in_place_and_abort(tmp_path: Path) -> None:
    hf_cfg = tiny_config()
    cfg = Config.from_hf(hf_cfg.to_dict())
    store, _ = store_for("", cfg)
    store.load()
    w = store.tensors["model.norm.weight"]
    assert store.version == "1:dummy:1234" and bool(((w >= -1e-3) & (w < 1e-3)).all())
    same_size = store.tensors["model.layers.0.input_layernorm.weight"]
    assert torch.equal(w, same_size)  # one seed per parameter: only its size and dtype matter
    addresses = {n: t.data_ptr() for n, t in store.tensors.items()}
    refit = Refit(store)
    refit.prepare({"path": str(save_checkpoint(hf_model(hf_cfg), tmp_path))})
    refit.execute({})
    assert not torch.equal(store.tensors["model.norm.weight"], same_size) and store.version == f"2:{tmp_path}"
    refit.abort()
    assert torch.equal(store.tensors["model.norm.weight"], same_size) and store.version == "1:dummy:1234"
    assert {n: t.data_ptr() for n, t in store.tensors.items()} == addresses and store.generation == 0


def test_a_refit_that_fails_halfway_is_undone_by_loading_the_previous_checkpoint_again(tmp_path: Path) -> None:
    """The new checkpoint lacks a weight, so the refit fails after overwriting the others. It kept
    no copy, only where the old contents came from; abort loads that again, as SGLang's
    ``update_weights_from_disk`` rolls back."""
    hf_cfg = tiny_config()
    cfg = Config.from_hf(hf_cfg.to_dict())
    first = save_checkpoint(hf_model(hf_cfg, seed=0), tmp_path / "a")
    broken = hf_model(hf_cfg, seed=1)
    del broken.lm_head
    broken.config.tie_word_embeddings = True
    second = save_checkpoint(broken, tmp_path / "b")
    store, _ = store_for(str(first), cfg)
    store.load()
    want = {n: t.clone() for n, t in store.tensors.items()}
    addresses = {n: t.data_ptr() for n, t in store.tensors.items()}
    refit = Refit(store)
    refit.prepare({"path": str(second)})
    with pytest.raises(RuntimeError, match="no weights for"):
        refit.execute({})
    assert not torch.equal(store.tensors["model.norm.weight"], want["model.norm.weight"])
    assert refit.previous == (str(first), 1, str(first))
    refit.abort()
    assert all(torch.equal(store.tensors[n], t) for n, t in want.items()) and store.version == f"1:{first}"
    assert {n: t.data_ptr() for n, t in store.tensors.items()} == addresses and refit.previous is None


def test_the_worker_units_pass_the_manifest_rules() -> None:
    errors, _ = check_tree(ENGINE, None, FrameworkModules.default())
    assert [e for e in errors if e.subject in WORKER_UNITS] == []
