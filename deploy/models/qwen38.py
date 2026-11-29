"""Qwen3.8 (``Qwen3_5ForConditionalGeneration``, ``Qwen3_5ForCausalLM``): what the engine's units
need to serve it (``models.qwen38``, ``state.gdn_slots``), and random-weight checkpoints in its
layout for tests.

A recipe is what ``rsinfer`` knows about one model family: ``matches`` a ``config.json``,
``add_arguments`` for the flags only it has, ``config`` for the config keys only its units read,
``WORKER_ONLY`` for the worker units only it runs, and ``checkpoint``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import uuid
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from deploy.models.hf import TOKENIZER_FILES, cut, read_config, text_config

NAME = "qwen38"
SERVED_NAME = "Qwen3.8-27B"
PAGE_SIZE = 16
"""``--page-size`` by default: SGLang's page size here."""
ARCHITECTURES = frozenset({"Qwen3_5ForConditionalGeneration", "Qwen3_5ForCausalLM"})
MODEL_TYPES = frozenset({"qwen3_5", "qwen3_5_text"})
MOE_ARCHITECTURES = frozenset({"Qwen3_5MoeForConditionalGeneration", "Qwen3_5MoeForCausalLM"})
MOE_TYPES = frozenset({"qwen3_5_moe", "qwen3_5_moe_text"})
WORKER_ONLY = frozenset({"models.qwen38", "layers.attn", "layers.gdn", "layers.linear", "layers.norm", "layers.rope",
                         "layers.activation", "state.gdn_slots", "kernels.triton", "kernels.flashinfer", "kernels.cuda",
                         "kernels.torch_graph", "kernels.ascend"})
"""Worker units of this family alone: a worker serving another family does not load them."""


def matches(cfg: dict[str, Any]) -> bool:
    return (bool(ARCHITECTURES & set(cfg.get("architectures") or [])) or cfg.get("model_type") in MODEL_TYPES
            or is_moe(cfg))


def is_moe(cfg: dict[str, Any]) -> bool:
    return (bool(MOE_ARCHITECTURES & set(cfg.get("architectures") or []))
            or text_config(cfg).get("model_type") in MOE_TYPES)


def add_arguments(group: argparse._ArgumentGroup) -> None:
    group.add_argument("--ssm-dtype", default="auto", help="state.gdn.ssm_dtype (SGLang's --mamba-ssm-dtype)")
    group.add_argument("--conv-dtype", default="bf16", help="state.gdn.conv_dtype (SGLANG_MAMBA_CONV_DTYPE); f32 to "
                       "match an f32 HF reference")
    group.add_argument("--qwen-moe-dp-size", type=int, help="number of independent Qwen MoE replicas; defaults to "
                       "one replica per die. Consecutive ranks within a replica share its experts")
    group.add_argument("--qwen-dflash-model", type=Path, metavar="DIR",
                       help="local DFlash proposal checkpoint for the Ascend Qwen MoE target")
    group.add_argument("--qwen-moe-prefix-peer", action="store_true",
                       help="share reusable prefix states between Qwen MoE replicas over HCCL")


def moe_mesh(args: argparse.Namespace) -> dict[str, int]:
    ranks = len(args.rank_gpus)
    domains = ranks if args.qwen_moe_dp_size is None else args.qwen_moe_dp_size
    if domains < 1 or ranks % domains:
        raise SystemExit("--qwen-moe-dp-size must divide the number of Ascend ranks")
    return {"dp": domains, "tp": ranks // domains} if domains > 1 else {"tp": ranks}


def moe_worker_env(tp: int = 1) -> dict[str, str]:
    if find_spec("vllm_ascend") is None:
        raise SystemExit("Qwen W8A8 MoE needs the vLLM Ascend Triton kernels in the worker environment")
    spec = find_spec("fla_npu")
    if spec is None or spec.origin is None:
        raise SystemExit("Qwen W8A8 MoE needs the A3 FLA-NPU package in the worker environment")
    opp = Path(spec.origin).parent / "opp" / "vendors" / "fla_npu_transformer"
    paths = [str(opp)] if opp.is_dir() else []
    paths += [p for p in os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(os.pathsep) if p]
    env = {"ASCEND_CUSTOM_OPP_PATH": os.pathsep.join(dict.fromkeys(paths))}
    if tp > 1:
        mode = os.environ.get("HCCL_OP_EXPANSION_MODE", "AIV")
        if mode:
            env["HCCL_OP_EXPANSION_MODE"] = mode
        if mode.upper() == "AIV":
            det = os.environ.get("HCCL_DETERMINISTIC", "true")
            if det and det.lower() not in ("0", "false", "no", "off"):
                env["HCCL_DETERMINISTIC"] = det
        env["HCCL_BUFFSIZE"] = os.environ.get("HCCL_BUFFSIZE", "1024")
    return env


def config(args: argparse.Namespace, cfg: dict[str, Any], model: Path) -> dict[str, Any]:
    """The keys of this family's units. ``cfg`` is the config served (cut to ``--layers``)."""
    import msgspec

    from models.qwen38.config import Qwen3_5TextConfig
    from models.qwen38.unit import states

    text = Qwen3_5TextConfig.from_hf(cfg)
    moe = is_moe(cfg)
    asc: dict[str, Any] = {}
    draft_path: Path | None = getattr(args, "qwen_dflash_model", None)
    if draft_path and not (moe and args.speculative_algorithm):
        raise SystemExit("--qwen-dflash-model requires speculative decoding on a Qwen MoE target")
    if moe:
        if args.device != "npu" or args.dtype != "bf16" or args.kv_dtype not in ("auto", "bf16"):
            raise SystemExit("Qwen W8A8 MoE requires Ascend with BF16 activations and KV")
        if args.dummy:
            raise SystemExit("Qwen W8A8 MoE requires the quantized checkpoint")
        if args.speculative_algorithm:
            if not draft_path and not text_config(cfg).get("mtp_num_hidden_layers"):
                raise SystemExit("Qwen W8A8 MoE speculation requires the checkpoint's MTP layer")
            if args.speculative_num_draft_tokens > 16:
                raise SystemExit("Ascend paged attention supports at most 16 verification tokens per row")
        if (args.page_size != 128 or args.conv_dtype not in ("auto", "bf16", "bfloat16")
                or args.ssm_dtype not in ("auto", "f32", "float32")):
            raise SystemExit("Qwen W8A8 MoE requires 128-token KV pages, BF16 conv state and FP32 SSM state")
        if len(set(args.rank_gpus)) != len(args.rank_gpus):
            raise SystemExit("Qwen W8A8 MoE requires one worker per Ascend die")
        mesh = moe_mesh(args)
        tp = mesh["tp"]
        if text.num_experts % tp:
            raise SystemExit("the number of experts must divide evenly across the ranks of each replica")
        if tp > 1 and (text.num_attention_heads % tp or text.num_key_value_heads % tp
                       or text.linear_num_key_heads % tp or text.linear_num_value_heads % tp
                       or text.shared_expert_intermediate_size % tp):
            raise SystemExit("TP size must divide Qwen attention, GDN and shared expert dimensions")
        domains = mesh.get("dp", 1)
        asc = {"gdn.backend": "ascend", "gdn.conv_width_first": True,
               "frontend.chat_template_kwargs": {"enable_thinking": False}, "sched.domains": domains,
               "sched.independent_domains": True, "qwen.tensor_parallel": tp > 1}
        if args.qwen_moe_prefix_peer and domains == 1:
            raise SystemExit("--qwen-moe-prefix-peer requires at least two Qwen MoE replicas")
        if mesh["tp"] > 1 or args.qwen_moe_prefix_peer:
            meet = args.run.resolve() / "comm"
            meet.mkdir(parents=True, exist_ok=True)
            asc |= {"comm.size": len(args.rank_gpus), "comm.device_backend": "hccl", "comm.domains": domains,
                    "comm.rendezvous": f"file://{meet / uuid.uuid4().hex}"}
        if args.qwen_moe_prefix_peer:
            asc |= {"comm.prefix_peer": True, "sched.prefix_peer": True}
    else:
        tp = 1
    decls = states(text, args.dtype, args.page_size, conv_width_first=moe, tp_size=tp)
    if draft_path:
        from models.qwen38.dflash import DFlash

        draft_path = draft_path.resolve()
        for name in ("config.json", "model.safetensors"):
            if not (draft_path / name).is_file():
                raise SystemExit(f"--qwen-dflash-model requires {draft_path / name}")
        draft = DFlash(draft_path, text.num_hidden_layers, text.hidden_size, text.vocab_size,
                       args.speculative_num_draft_tokens, tp_size=tp)
        decls.extend(draft.states(args.page_size, "bf16"))
        asc["qwen.dflash_path"] = str(draft_path)
    if moe and len({d.kind for d in decls}) != 2:
        asc["alloc.radix_cache"] = False
    return {"alloc.states": msgspec.json.decode(msgspec.json.encode(decls)), "model.dtype": args.dtype,
            "state.gdn.ssm_dtype": args.ssm_dtype, "state.gdn.conv_dtype": args.conv_dtype,
            **asc,
            **({"model.hf_config": cfg} if args.layers else {"model.path": str(model)})}


def mtp_tensors(t: dict[str, Any], dtype: Any, seed: int) -> dict[str, Any]:
    """The MTP layer of a Qwen3.5 checkpoint (``Qwen3_5ForCausalLMMTP``, ``mtp_num_hidden_layers`` 1),
    random: ``fc``, the two norms before it, one gated full-attention decoder layer, the final norm."""
    import torch

    g = torch.Generator().manual_seed(seed + 1)
    h, heads, kv, hd, inter = (t["hidden_size"], t["num_attention_heads"], t["num_key_value_heads"],
                               t.get("head_dim", t["hidden_size"] // t["num_attention_heads"]), t["intermediate_size"])

    def w(*shape: int) -> Any:
        return (0.02 * torch.randn(*shape, generator=g)).to(dtype).contiguous()

    def norm(n: int) -> Any:
        return (0.1 * torch.randn(n, generator=g)).to(dtype).contiguous()

    p = "mtp.layers.0."
    return {"mtp.fc.weight": w(h, 2 * h), "mtp.pre_fc_norm_embedding.weight": norm(h),
            "mtp.pre_fc_norm_hidden.weight": norm(h), p + "self_attn.q_proj.weight": w(heads * hd * 2, h),
            p + "self_attn.k_proj.weight": w(kv * hd, h), p + "self_attn.v_proj.weight": w(kv * hd, h),
            p + "self_attn.o_proj.weight": w(h, heads * hd), p + "self_attn.q_norm.weight": norm(hd),
            p + "self_attn.k_norm.weight": norm(hd), p + "mlp.gate_proj.weight": w(inter, h),
            p + "mlp.up_proj.weight": w(inter, h), p + "mlp.down_proj.weight": w(h, inter),
            p + "input_layernorm.weight": norm(h), p + "post_attention_layernorm.weight": norm(h),
            "mtp.norm.weight": norm(h)}


def checkpoint(args: argparse.Namespace) -> int:
    """Random weights in a Qwen3.8 checkpoint's layout (``model.language_model.*``, a ``visual`` tensor
    the loader skips, and the MTP layer, ``mtp.*``, which speculation drafts with; doc/specs/mtp.md),
    with HF's initialization and a seed, the config cut to ``--layers``: for tests that compare
    against HF."""
    import torch
    from safetensors.torch import save_file
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    source = args.config.resolve()
    cfg = read_config(source)
    if is_moe(cfg):
        raise SystemExit("Qwen W8A8 MoE uses the original quantized checkpoint")
    if args.layers:
        cfg = cut(cfg, args.layers)
    t = text_config(cfg)
    dtype = {"bf16": torch.bfloat16, "f32": torch.float32}[args.dtype]
    device = "cuda" if torch.cuda.is_available() and args.device == "cuda" else "cpu"
    torch.manual_seed(args.seed)
    hf_cfg = Qwen3_5TextConfig(**{k: v for k, v in t.items() if k not in ("model_type",)})
    with torch.device(device):
        model = Qwen3_5ForCausalLM._from_config(hf_cfg, dtype=dtype)  # pyright: ignore[reportPrivateUsage]
        with torch.no_grad():
            for p in model.parameters():
                if p.dim() == 1:  # as tests/units/support/worker.py: a misplaced norm weight shows
                    p.add_(0.1 * torch.randn_like(p))
    multimodal = "text_config" in cfg
    tensors: dict[str, torch.Tensor] = {}
    for name, value in model.state_dict().items():
        if multimodal and name.startswith("model."):
            name = "model.language_model." + name[len("model."):]
        tensors[name] = value.detach().to("cpu").contiguous()
    tensors |= mtp_tensors(t, dtype, args.seed)
    tensors["model.visual.patch_embed.proj.weight"] = torch.zeros(8, 8, dtype=dtype)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    names = sorted(tensors)
    half = len(names) // 2
    index: dict[str, str] = {}
    for i, part in enumerate((names[:half], names[half:])):
        file = f"model-{i + 1:05d}-of-00002.safetensors"
        save_file({n: tensors[n] for n in part}, str(out / file), metadata={"format": "pt"})
        index |= {n: file for n in part}
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": index}, indent=1))
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    tokenizer = (args.tokenizer or source).resolve()
    for name in TOKENIZER_FILES:
        if (tokenizer / name).is_file() and tokenizer != out:
            shutil.copy(tokenizer / name, out / name)
    size = sum(v.numel() * v.element_size() for v in tensors.values())
    print(f"{out}: {t['num_hidden_layers']} layers, {size / 2**30:.2f} GiB of {args.dtype} weights", file=sys.stderr)
    return 0
