"""Ascend NPU implementations of ``spec.accept@1`` and ``sample.seeded@1``."""

# tl.constexpr is a runtime annotation from the optional Ascend Triton package.
# pyright: reportInvalidTypeForm=false

from __future__ import annotations

from collections.abc import Sequence
from importlib import import_module
from typing import Any

import torch

torch_npu: Any = import_module("torch_npu")
triton: Any = import_module("triton")
tl: Any = import_module("triton.language")

_TOP_K_ALL = 1 << 30
_SAMPLING_EPS = 1e-6


def _on_device(values: Sequence[float] | Sequence[int] | torch.Tensor,
               dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    if isinstance(values, torch.Tensor):
        return values.to(device=device, dtype=dtype)
    return torch.tensor(list(values), dtype=dtype, device=device)


@triton.jit
def _murmur3_mix(h, k):
    k1 = (k * 0xCC9E2D51) & 0xFFFFFFFF
    k1 = ((k1 << 15) | (k1 >> 17)) & 0xFFFFFFFF
    k1 = (k1 * 0x1B873593) & 0xFFFFFFFF
    h = h ^ k1
    h = ((h << 13) | (h >> 19)) & 0xFFFFFFFF
    return (h * 5 + 0xE6546B64) & 0xFFFFFFFF


@triton.jit
def _murmur_coins_kernel(
    seeds_ptr,
    starts_ptr,
    out_ptr,
    n_rows,
    n_cols,
    stride_out,
    BLOCK_COLS: tl.constexpr,
):
    """Compute MurmurHash3 coins in ``[0, 1 - 2^-24]`` for each ``(seed, start, col)``."""
    pid = tl.program_id(0)
    if pid >= n_rows:
        return
    seed = tl.load(seeds_ptr + pid).to(tl.int64)
    start = tl.load(starts_ptr + pid).to(tl.int64)
    cols = tl.arange(0, BLOCK_COLS).to(tl.int64)
    mask = cols < n_cols

    h = tl.zeros([BLOCK_COLS], dtype=tl.int64)
    h = _murmur3_mix(h, seed & 0xFFFFFFFF)
    h = _murmur3_mix(h, (seed >> 32) & 0xFFFFFFFF)
    h = _murmur3_mix(h, start & 0xFFFFFFFF)
    h = _murmur3_mix(h, cols & 0xFFFFFFFF)
    h = h ^ 16
    h = h ^ (h >> 16)
    h = (h * 0x85EBCA6B) & 0xFFFFFFFF
    h = h ^ (h >> 13)
    h = (h * 0xC2B2AE35) & 0xFFFFFFFF
    h = h ^ (h >> 16)
    u = h.to(tl.float32) * (1.0 / 4294967295.0)
    u = tl.minimum(u, 1.0 - (1.0 / 16777216.0))
    tl.store(out_ptr + pid * stride_out + cols, u, mask=mask)


def _seeded_coins_npu(seeds: torch.Tensor, starts: torch.Tensor, cols: int) -> torch.Tensor:
    """Compute ``[bs, cols]`` uniform coins in ``[0, 1)`` on NPU in one Triton launch."""
    bs = seeds.shape[0]
    if bs == 0:
        return torch.empty((0, cols), dtype=torch.float32, device=seeds.device)
    out = torch.empty((bs, cols), dtype=torch.float32, device=seeds.device)
    block_cols = max(16, int(triton.next_power_of_2(cols)))
    _murmur_coins_kernel[(bs,)](seeds.contiguous(), starts.contiguous(), out, bs, cols, out.stride(0), BLOCK_COLS=block_cols)
    return out


def _draw_from_cdf(q: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Sample a token index per row from row probability vectors ``q`` and uniform ``u`` in ``[0, 1)``."""
    cdf = q.cumsum(dim=-1)
    scaled_u = (u * cdf[:, -1]).unsqueeze(-1)
    return torch.searchsorted(cdf, scaled_u, right=True).squeeze(-1).clamp_max(q.shape[-1] - 1)


def _first_false_count(ok: torch.Tensor) -> torch.Tensor:
    """Count leading True entries per row without CANN's slow int64 Cumprod."""
    stop = torch.cat([~ok, torch.ones((ok.shape[0], 1), dtype=torch.bool, device=ok.device)], dim=1)
    return stop.to(torch.int8).argmax(dim=1)


def accept(
    logits: torch.Tensor,
    drafts: torch.Tensor,
    temperatures: Sequence[float],
    top_ps: Sequence[float],
    top_ks: Sequence[int],
    seeds: Sequence[int],
    starts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``spec.accept@1`` on Ascend NPU without unnecessary full-vocab sort/scatter."""
    bs, steps, vocab = logits.shape
    device = logits.device
    drafts = drafts.to(torch.int64)
    ks = [1 if 0 <= t < _SAMPLING_EPS else (_TOP_K_ALL if k == -1 else int(k)) for t, k in zip(temperatures, top_ks)]
    if all(k == 1 for k in ks):
        predict = logits.argmax(dim=-1)
        return predict, 1 + _first_false_count(drafts == predict[:, :-1])

    temps = [1.0 if 0 <= t < _SAMPLING_EPS else float(t) for t in temperatures]
    scaled = logits.float()
    if any(t != 1.0 for t in temps):
        scaled = scaled / _on_device(temps, torch.float32, device).view(-1, 1, 1)

    no_filter = all(k >= vocab for k in ks) and all(p >= 1.0 for p in top_ps)
    coins = _seeded_coins_npu(_on_device(seeds, torch.int64, device), starts.to(torch.int64), steps + 1)
    rows = torch.arange(bs, device=device)

    if not no_filter:
        max_k = max(ks)
        if max_k <= 2048:
            # Exact top-k + top-p renormalization restricted to the top max_k entries.
            top_vals, top_idx = scaled.topk(max_k, dim=-1, sorted=True)
            k_dev = _on_device(ks, torch.int64, device).repeat_interleave(steps).view(bs * steps, 1)
            ranks = torch.arange(max_k, device=device).view(1, -1)
            top_vals = top_vals.view(bs * steps, max_k)
            top_vals = torch.where(ranks < k_dev, top_vals, -float("inf"))
            top_probs = torch.softmax(top_vals, dim=-1)
            p_dev = _on_device(list(top_ps), torch.float32, device).repeat_interleave(steps).view(bs * steps, 1)
            before = top_probs.cumsum(dim=-1) - top_probs
            top_probs = torch.where(before < p_dev, top_probs, 0.0)
            top_probs = (top_probs / top_probs.sum(dim=-1, keepdim=True)).view(bs, steps, max_k)

            draft_matches = top_idx[:, :-1] == drafts.unsqueeze(-1)
            p_all = (top_probs[:, :-1] * draft_matches.to(top_probs.dtype)).sum(dim=-1)
            ok = (p_all > 0) & (coins[:, :steps - 1] < p_all)
            accepted = _first_false_count(ok)
            refused = torch.where(
                accepted < steps - 1,
                drafts[rows, accepted.clamp_max(steps - 2)],
                torch.full((bs,), -1, dtype=torch.int64, device=device),
            )
            q_sub = top_probs[rows, accepted]
            q_idx = top_idx[rows, accepted]
            q_sub = torch.where(q_idx == refused.view(-1, 1), 0.0, q_sub)
            drawn_sub = _draw_from_cdf(q_sub, coins[:, steps])
            drawn = q_idx.gather(-1, drawn_sub.unsqueeze(-1)).squeeze(-1)
            tokens = torch.cat([drafts, drafts[:, :1]], dim=1)
            tokens[rows, accepted] = drawn
            return tokens, accepted + 1

        k_dev = _on_device([vocab if k >= vocab else int(k) for k in ks], torch.int32, device).repeat_interleave(steps)
        p_dev = _on_device([float(p) for p in top_ps], torch.float32, device).repeat_interleave(steps)
        scaled = torch_npu.npu_top_k_top_p(scaled.view(bs * steps, vocab), p=p_dev, k=k_dev).view(bs, steps, vocab)

    d_pad = torch.cat([drafts, torch.zeros((bs, 1), dtype=torch.int64, device=device)], dim=1)
    draft_logits = scaled.gather(-1, d_pad.unsqueeze(-1)).squeeze(-1)[:, :-1]
    lse = torch.logsumexp(scaled, dim=-1)[:, :-1]
    p_all = torch.nan_to_num((draft_logits - lse).exp(), nan=0.0, posinf=0.0, neginf=0.0)
    ok = (p_all > 0) & (coins[:, :steps - 1] < p_all)
    accepted = _first_false_count(ok)
    refused = torch.where(
        accepted < steps - 1,
        drafts[rows, accepted.clamp_max(steps - 2)],
        torch.full((bs,), -1, dtype=torch.int64, device=device),
    )
    q = torch.softmax(scaled[rows, accepted], dim=-1)
    has_ref = refused >= 0
    ref_idx = refused.clamp_min(0)
    q[rows, ref_idx] = torch.where(has_ref, torch.zeros_like(q[rows, ref_idx]), q[rows, ref_idx])
    drawn = _draw_from_cdf(q, coins[:, steps])
    tokens = torch.cat([drafts, drafts[:, :1]], dim=1)
    tokens[rows, accepted] = drawn
    return tokens, accepted + 1


def sample(
    logits: torch.Tensor,
    temperatures: Sequence[float],
    top_ps: Sequence[float],
    top_ks: Sequence[int],
    seeds: Sequence[int],
    positions: Sequence[int] | torch.Tensor,
) -> torch.Tensor:
    """``sample.seeded@1`` on Ascend NPU via on-device inverse-CDF draw (zero host sync)."""
    if all(0 <= t < _SAMPLING_EPS or k == 1 for t, k in zip(temperatures, top_ks)):
        return torch.argmax(logits, dim=-1).to(torch.int32)

    bs, vocab = logits.shape
    device = logits.device
    temps = [1.0 if 0 <= t < _SAMPLING_EPS else float(t) for t in temperatures]
    ks = [1 if 0 <= t < _SAMPLING_EPS else (_TOP_K_ALL if k == -1 else int(k)) for t, k in zip(temperatures, top_ks)]
    scaled = logits.float()
    if any(t != 1.0 for t in temps):
        scaled = scaled / _on_device(temps, torch.float32, device).view(-1, 1)

    seed_dev = _on_device(seeds, torch.int64, device)
    pos_dev = (positions.to(device, dtype=torch.int64) if isinstance(positions, torch.Tensor)
               else _on_device(positions, torch.int64, device))
    coins = _seeded_coins_npu(seed_dev, pos_dev, 1)[:, 0]

    no_filter = all(k >= vocab for k in ks) and all(p >= 1.0 for p in top_ps)
    if not no_filter:
        max_k = max(ks)
        if max_k <= 2048:
            top_vals, top_idx = scaled.topk(max_k, dim=-1, sorted=True)
            k_dev = _on_device(ks, torch.int64, device).view(bs, 1)
            ranks = torch.arange(max_k, device=device).view(1, -1)
            top_vals = torch.where(ranks < k_dev, top_vals, -float("inf"))
            top_probs = torch.softmax(top_vals, dim=-1)
            p_dev = _on_device(list(top_ps), torch.float32, device).view(bs, 1)
            before = top_probs.cumsum(dim=-1) - top_probs
            top_probs = torch.where(before < p_dev, top_probs, 0.0)
            top_probs = top_probs / top_probs.sum(dim=-1, keepdim=True)
            drawn_sub = _draw_from_cdf(top_probs, coins)
            return top_idx.gather(-1, drawn_sub.unsqueeze(-1)).squeeze(-1).to(torch.int32)
        k_dev = _on_device([vocab if k >= vocab else int(k) for k in ks], torch.int32, device)
        p_dev = _on_device([float(p) for p in top_ps], torch.float32, device)
        scaled = torch_npu.npu_top_k_top_p(scaled, p=p_dev, k=k_dev)

    probs = torch.softmax(scaled, dim=-1)
    return _draw_from_cdf(probs, coins).to(torch.int32)
