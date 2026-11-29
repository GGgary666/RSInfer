"""Verification of a contiguous span of candidate tokens on Ascend GDN."""

# The Ascend Triton annotations are resolved by the compiler.
# pyright: reportInvalidTypeForm=false

from importlib import import_module
from typing import Any

import torch

triton: Any = import_module("triton")
tl: Any = import_module("triton.language")


@triton.jit
def _conv_window4(x, state, weights, bias, kept, out, row, col, valid, slot, lane,
                  channels: tl.constexpr, steps: tl.constexpr, x_strides: tl.constexpr,
                  use_silu: tl.constexpr, block: tl.constexpr):
    # Keep the seed window and filters in registers across verify positions.
    at = slot * 3 * channels + col
    oldest = tl.load(state + at, valid, other=0)
    middle = tl.load(state + at + channels, valid, other=0)
    newest = tl.load(state + at + 2 * channels, valid, other=0)
    w0 = tl.load(weights + col, valid, other=0).to(tl.float32)
    w1 = tl.load(weights + col + channels, valid, other=0).to(tl.float32)
    w2 = tl.load(weights + col + 2 * channels, valid, other=0).to(tl.float32)
    w3 = tl.load(weights + col + 3 * channels, valid, other=0).to(tl.float32)
    base = tl.full((block,), 0.0, tl.float32)
    if bias is not None:
        base += tl.load(bias + col, valid, other=0).to(tl.float32)
    for step in tl.static_range(steps):
        token = tl.load(x + row * x_strides[0] + col * x_strides[1] + step * x_strides[2], valid, other=0)
        acc = base + oldest.to(tl.float32) * w0
        acc += middle.to(tl.float32) * w1
        acc += newest.to(tl.float32) * w2
        acc += token.to(tl.float32) * w3
        if use_silu:
            acc *= tl.sigmoid(acc)
        tl.store(out + (row * steps + step) * channels + col, acc, valid)
        next_at = (lane * steps + step) * 3 * channels + col
        tl.store(kept + next_at, middle, valid)
        tl.store(kept + next_at + channels, newest, valid)
        tl.store(kept + next_at + 2 * channels, token, valid)
        oldest, middle, newest = middle, newest, token


@triton.jit
def _verify_conv(x, state, weights, bias, indices, lanes, kept, out,
                 channels: tl.constexpr, width: tl.constexpr, steps: tl.constexpr,
                 x_strides: tl.constexpr, use_silu: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * block + tl.arange(0, block)
    valid = col < channels
    slot = tl.load(indices + row).to(tl.int64)
    lane = tl.load(lanes + row).to(tl.int64)
    if slot >= 0:
        if width == 4:
            _conv_window4(x, state, weights, bias, kept, out, row, col, valid, slot, lane,
                          channels, steps, x_strides, use_silu, block)
        else:
            for step in tl.static_range(steps):
                acc = tl.full((block,), 0.0, tl.float32)
                if bias is not None:
                    acc += tl.load(bias + col, valid, other=0).to(tl.float32)
                for tap in tl.static_range(width):
                    at = step + tap
                    if at < width - 1:
                        value = tl.load(state + (slot * (width - 1) + at) * channels + col, valid, other=0)
                    else:
                        value = tl.load(x + row * x_strides[0] + col * x_strides[1]
                                        + (at - width + 1) * x_strides[2], valid, other=0)
                    w = tl.load(weights + tap * channels + col, valid, other=0)
                    acc += value.to(tl.float32) * w.to(tl.float32)
                if use_silu:
                    acc *= tl.sigmoid(acc)
                tl.store(out + (row * steps + step) * channels + col, acc, valid)
                for tap in tl.static_range(width - 1):
                    at = step + 1 + tap
                    if at < width - 1:
                        value = tl.load(state + (slot * (width - 1) + at) * channels + col, valid, other=0)
                    else:
                        value = tl.load(x + row * x_strides[0] + col * x_strides[1]
                                        + (at - width + 1) * x_strides[2], valid, other=0)
                    tl.store(kept + ((lane * steps + step) * (width - 1) + tap) * channels + col, value, valid)
    else:
        for step in tl.static_range(steps):
            tl.store(out + (row * steps + step) * channels + col, 0, valid)


def verify_conv(x: torch.Tensor, state: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None,
                activation: str | None, indices: torch.Tensor, intermediate: torch.Tensor,
                lanes: torch.Tensor) -> torch.Tensor:
    """Record the width-first convolution window after each candidate token."""
    if activation not in (None, "silu", "swish"):
        raise ValueError(f"unsupported GDN activation: {activation}")
    rows, channels, steps = x.shape
    out = x.new_empty((rows, steps, channels))
    width = weight.shape[0]
    if width == 4:
        tile = 1024 if rows >= 4 else 512
    else:
        tile = 1024 if rows * steps * channels >= 1 << 18 else 256
    _verify_conv[(rows, triton.cdiv(channels, tile))](
        x, state, weight, bias, indices, lanes, intermediate, out,
        channels, width, steps, x.stride(), activation is not None, tile)
    return out.transpose(1, 2)


@triton.jit
def _prep_verify(q, k, a_log, dt_bias, a, b, q_out, k_out, decay_out, beta_out,
                 tokens: tl.constexpr, kh: tl.constexpr, vh: tl.constexpr, kd: tl.constexpr,
                 q_stride: tl.constexpr, k_stride: tl.constexpr, a_stride: tl.constexpr, b_stride: tl.constexpr,
                 scale: tl.constexpr, key_tile: tl.constexpr, vh_tile: tl.constexpr, normalize: tl.constexpr):
    pid = tl.program_id(0)
    if pid < tokens * kh:
        t = pid // kh
        h = pid % kh
        kk = tl.arange(0, key_tile)
        mk = kk < kd
        qv = tl.load(q + t * q_stride + h * kd + kk, mk, other=0).to(tl.float32)
        kv = tl.load(k + t * k_stride + h * kd + kk, mk, other=0).to(tl.float32)
        if normalize:
            qv = (qv * tl.rsqrt(tl.sum(qv * qv, 0) + 1e-6)).to(q.dtype.element_ty).to(tl.float32)
            kv = (kv * tl.rsqrt(tl.sum(kv * kv, 0) + 1e-6)).to(k.dtype.element_ty).to(tl.float32)
        tl.store(q_out + (t * kh + h) * kd + kk, qv * scale, mk)
        tl.store(k_out + (t * kh + h) * kd + kk, kv, mk)
    else:
        g_blk = pid - tokens * kh
        t_idx = g_blk * 16 + tl.arange(0, 16)
        vh_idx = tl.arange(0, vh_tile)
        mv = vh_idx < vh
        mask_tv = (t_idx[:, None] < tokens) & mv[None, :]
        neg_decay = -tl.exp(tl.load(a_log + vh_idx, mv, other=0).to(tl.float32))
        dt = tl.load(dt_bias + vh_idx, mv, other=0).to(tl.float32)
        g = tl.load(a + t_idx[:, None] * a_stride + vh_idx[None, :], mask_tv, other=0).to(tl.float32) + dt[None, :]
        ex = tl.exp(-tl.abs(g))
        sp = tl.maximum(g, 0.0) + tl.where(ex < 1e-4, ex, tl.log(1.0 + ex))
        dec = tl.exp(neg_decay[None, :] * sp)
        bv = tl.sigmoid(tl.load(b + t_idx[:, None] * b_stride + vh_idx[None, :], mask_tv, other=0).to(tl.float32)).to(
            b.dtype.element_ty).to(tl.float32)
        tl.store(decay_out + t_idx[:, None] * vh + vh_idx[None, :], dec, mask_tv)
        tl.store(beta_out + t_idx[:, None] * vh + vh_idx[None, :], bv, mask_tv)


@triton.jit
def _verify_rule(q, k, v, decay_buf, beta_buf, state, indices, intermediate, lanes, out,
                 steps: tl.constexpr, kh: tl.constexpr, vh: tl.constexpr, kd: tl.constexpr, vd: tl.constexpr,
                 v_stride: tl.constexpr, key_tile: tl.constexpr, value_tile: tl.constexpr):
    lane = tl.program_id(0)
    head = tl.program_id(1)
    vk = tl.program_id(2) * value_tile + tl.arange(0, value_tile)
    kk = tl.arange(0, key_tile)
    mv, mk = vk < vd, kk < kd
    valid = mv[:, None] & mk[None, :]
    row = tl.load(lanes + lane).to(tl.int64)
    slot = tl.load(indices + lane).to(tl.int64)
    if slot >= 0:
        matrix = vk[:, None] * kd + kk[None, :]
        head_stride: tl.constexpr = vd * kd
        cell = (slot * vh + head) * head_stride
        memory = tl.load(state + cell + matrix, valid, other=0).to(tl.float32)
        key_head = head // (vh // kh)
        for step in tl.static_range(steps):
            t = lane * steps + step
            qv = tl.load(q + (t * kh + key_head) * kd + kk, mk, other=0).to(tl.float32)
            kv = tl.load(k + (t * kh + key_head) * kd + kk, mk, other=0).to(tl.float32)
            vv = tl.load(v + t * v_stride + head * vd + vk, mv, other=0).to(tl.float32)
            dec = tl.load(decay_buf + t * vh + head).to(tl.float32)
            beta = tl.load(beta_buf + t * vh + head).to(tl.float32)
            kv_mem = dec * tl.sum(memory * kv[None, :], 1)
            delta = (vv - kv_mem) * beta
            memory = memory * dec + delta[:, None] * kv[None, :]
            y = tl.sum(memory * qv[None, :], 1)
            tl.store(out + (t * vh + head) * vd + vk, y, mv)
            dst = ((row * steps + step) * vh + head) * head_stride
            tl.store(intermediate + dst + matrix, memory, valid)
    else:
        for step in tl.static_range(steps):
            tl.store(out + ((lane * steps + step) * vh + head) * vd + vk, 0, mv)


def _use_cube_lowrank(steps: int, kh: int, vh: int, kd: int, vd: int, ssm_dtype: torch.dtype,
                      intermediate: torch.Tensor) -> bool:
    return (2 <= steps <= 8 and kd == 128 and vd == 128 and vh % kh == 0 and ssm_dtype == torch.float32
            and intermediate.is_contiguous() and intermediate.dtype == torch.float32
            and intermediate.shape[-1] == vd + kd + 1)


@triton.jit
def _prep_pack_inline_gram(
    q_ptr, k_ptr, a_log_ptr, dt_bias_ptr, a_ptr, b_ptr,
    kq_vh_ptr, gram_ptr, dec_ptr, beta_ptr, inter_ptr, lanes_ptr,
    q_stride: tl.constexpr, k_stride: tl.constexpr, a_stride: tl.constexpr, b_stride: tl.constexpr,
    kh: tl.constexpr, vh: tl.constexpr, kd: tl.constexpr, vd: tl.constexpr,
    steps: tl.constexpr, steps_pad: tl.constexpr,
    scale: tl.constexpr, normalize: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // kh
    h = pid % kh
    lane = tl.load(lanes_ptr + row).to(tl.int64)
    kk = tl.arange(0, kd)
    st = tl.arange(0, steps_pad)
    ms = st < steps
    mask_tk = ms[:, None]
    tok = row * steps + st
    qv = tl.load(q_ptr + tok[:, None] * q_stride + h * kd + kk[None, :], mask=mask_tk, other=0.0).to(tl.float32)
    kv = tl.load(k_ptr + tok[:, None] * k_stride + h * kd + kk[None, :], mask=mask_tk, other=0.0).to(tl.float32)
    if normalize:
        qv = (qv * tl.rsqrt(tl.sum(qv * qv, 1)[:, None] + 1e-6)).to(q_ptr.dtype.element_ty).to(tl.float32)
        kv = (kv * tl.rsqrt(tl.sum(kv * kv, 1)[:, None] + 1e-6)).to(k_ptr.dtype.element_ty).to(tl.float32)
        qv = tl.where(mask_tk, qv, 0.0)
        kv = tl.where(mask_tk, kv, 0.0)
    q_scaled = qv * scale

    kk_gram = tl.sum(kv[:, None, :] * kv[None, :, :], 2)
    qk_gram = tl.sum(q_scaled[:, None, :] * kv[None, :, :], 2)
    g_base = gram_ptr + (row * kh + h) * (2 * steps) * steps
    mask_gg = ms[:, None] & ms[None, :]
    tl.store(g_base + st[:, None] * steps + st[None, :], kk_gram, mask=mask_gg)
    tl.store(g_base + (steps + st[:, None]) * steps + st[None, :], qk_gram, mask=mask_gg)

    ratio: tl.constexpr = vh // kh
    pkt_stride: tl.constexpr = vd + kd + 1
    for sub in tl.static_range(ratio):
        vh_idx = h * ratio + sub
        vh_base = kq_vh_ptr + (row * vh + vh_idx) * (2 * steps) * kd
        tl.store(vh_base + st[:, None] * kd + kk[None, :], kv, mask=mask_tk)
        tl.store(vh_base + (steps + st[:, None]) * kd + kk[None, :], q_scaled, mask=mask_tk)
        pkt_base = inter_ptr + ((lane * steps + st[:, None]) * vh + vh_idx) * pkt_stride
        tl.store(pkt_base + vd + kk[None, :], kv, mask=mask_tk)

    vh_offs = h * ratio + tl.arange(0, ratio)
    neg_dec = -tl.exp(tl.load(a_log_ptr + vh_offs).to(tl.float32))
    dt = tl.load(dt_bias_ptr + vh_offs).to(tl.float32)
    g = tl.load(a_ptr + tok[:, None] * a_stride + vh_offs[None, :], mask=mask_tk, other=0.0).to(tl.float32) + dt[None, :]
    ex = tl.exp(-tl.abs(g))
    sp = tl.maximum(g, 0.0) + tl.where(ex < 1e-4, ex, tl.log(1.0 + ex))
    dec = tl.exp(neg_dec[None, :] * sp)
    bv = tl.sigmoid(
        tl.load(b_ptr + tok[:, None] * b_stride + vh_offs[None, :], mask=mask_tk, other=0.0).to(tl.float32)
    ).to(b_ptr.dtype.element_ty).to(tl.float32)
    tl.store(dec_ptr + tok[:, None] * vh + vh_offs[None, :], dec, mask=mask_tk)
    tl.store(beta_ptr + tok[:, None] * vh + vh_offs[None, :], bv, mask=mask_tk)


@triton.jit
def _scan_from_bmm_8(
    prod_t_ptr, gram_ptr, dec_ptr, beta_ptr, v_ptr,
    indices_ptr, lanes_ptr, out_ptr, inter_ptr,
    kh: tl.constexpr, vh: tl.constexpr, kd: tl.constexpr, vd: tl.constexpr,
    v_stride: tl.constexpr, steps: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    slot = tl.load(indices_ptr + row).to(tl.int64)
    lane = tl.load(lanes_ptr + row).to(tl.int64)
    vv = tl.arange(0, vd)
    if slot < 0:
        for t in tl.static_range(steps):
            tl.store(out_ptr + ((row * steps + t) * vh + head) * vd + vv, 0.0)
        return
    h = head // (vh // kh)
    g_base = gram_ptr + (row * kh + h) * (2 * steps) * steps
    p_base = (row * vh + head) * (2 * steps) * vd
    pkt_stride: tl.constexpr = vd + kd + 1

    dp = 1.0
    d0 = tl.zeros((vd,), dtype=tl.float32)
    d1 = tl.zeros((vd,), dtype=tl.float32)
    d2 = tl.zeros((vd,), dtype=tl.float32)
    d3 = tl.zeros((vd,), dtype=tl.float32)
    d4 = tl.zeros((vd,), dtype=tl.float32)
    d5 = tl.zeros((vd,), dtype=tl.float32)
    d6 = tl.zeros((vd,), dtype=tl.float32)
    d7 = tl.zeros((vd,), dtype=tl.float32)

    for t in tl.static_range(steps):
        tok = row * steps + t
        decay = tl.load(dec_ptr + tok * vh + head).to(tl.float32)
        beta = tl.load(beta_ptr + tok * vh + head).to(tl.float32)
        dp *= decay
        d0 *= decay
        d1 *= decay
        d2 *= decay
        d3 *= decay
        d4 *= decay
        d5 *= decay
        d6 *= decay
        d7 *= decay
        sk = tl.load(prod_t_ptr + p_base + t * vd + vv).to(tl.float32)
        sq = tl.load(prod_t_ptr + p_base + (steps + t) * vd + vv).to(tl.float32)
        vv_val = tl.load(v_ptr + tok * v_stride + head * vd + vv).to(tl.float32)
        pred = sk * dp
        if t > 0:
            pred += d0 * tl.load(g_base + t * steps + 0)
        if t > 1:
            pred += d1 * tl.load(g_base + t * steps + 1)
        if t > 2:
            pred += d2 * tl.load(g_base + t * steps + 2)
        if t > 3:
            pred += d3 * tl.load(g_base + t * steps + 3)
        if t > 4:
            pred += d4 * tl.load(g_base + t * steps + 4)
        if t > 5:
            pred += d5 * tl.load(g_base + t * steps + 5)
        if t > 6:
            pred += d6 * tl.load(g_base + t * steps + 6)
        delta = (vv_val - pred) * beta
        if t == 0:
            d0 = delta
        if t == 1:
            d1 = delta
        if t == 2:
            d2 = delta
        if t == 3:
            d3 = delta
        if t == 4:
            d4 = delta
        if t == 5:
            d5 = delta
        if t == 6:
            d6 = delta
        if t == 7:
            d7 = delta
        y = sq * dp
        if t >= 0:
            y += d0 * tl.load(g_base + (steps + t) * steps + 0)
        if t >= 1:
            y += d1 * tl.load(g_base + (steps + t) * steps + 1)
        if t >= 2:
            y += d2 * tl.load(g_base + (steps + t) * steps + 2)
        if t >= 3:
            y += d3 * tl.load(g_base + (steps + t) * steps + 3)
        if t >= 4:
            y += d4 * tl.load(g_base + (steps + t) * steps + 4)
        if t >= 5:
            y += d5 * tl.load(g_base + (steps + t) * steps + 5)
        if t >= 6:
            y += d6 * tl.load(g_base + (steps + t) * steps + 6)
        if t >= 7:
            y += d7 * tl.load(g_base + (steps + t) * steps + 7)
        tl.store(out_ptr + (tok * vh + head) * vd + vv, y.to(out_ptr.dtype.element_ty))
        pkt_base = inter_ptr + ((lane * steps + t) * vh + head) * pkt_stride
        tl.store(pkt_base + vv, delta)
        tl.store(pkt_base + vd + kd, decay)


@triton.jit
def _commit_factors_pkt(
    pool_ptr, inter_ptr, indices_ptr, lanes_ptr, steps_ptr, track_targets_ptr, track_steps_ptr,
    rows: tl.constexpr, layers: tl.constexpr, pool_layer_stride: tl.constexpr, inter_layer_stride: tl.constexpr,
    vh: tl.constexpr, kd: tl.constexpr, vd: tl.constexpr, steps_per_lane: tl.constexpr, bv: tl.constexpr,
):
    pid = tl.program_id(0)
    v_blks: tl.constexpr = vd // bv
    total = layers * rows * vh * v_blks
    kk = tl.arange(0, kd)
    pkt_stride: tl.constexpr = vd + kd + 1
    for work in range(pid, total, tl.num_programs(0)):
        vb = work % v_blks
        tmp0 = work // v_blks
        head = tmp0 % vh
        tmp = tmp0 // vh
        row = tmp % rows
        layer = tmp // rows
        vv = vb * bv + tl.arange(0, bv)
        slot = tl.load(indices_ptr + row).to(tl.int64)
        if slot >= 0:
            lane = tl.load(lanes_ptr + row).to(tl.int64)
            acc_step = tl.load(steps_ptr + row).to(tl.int32)
            target = tl.load(track_targets_ptr + row).to(tl.int64)
            tracked = tl.load(track_steps_ptr + row).to(tl.int32)

            s_ptr = pool_ptr + layer.to(tl.int64) * pool_layer_stride
            state = tl.load(s_ptr + (slot * vh + head) * vd * kd + vv[:, None] * kd + kk[None, :]).to(tl.float32)

            pkt_layer = (inter_ptr + layer.to(tl.int64) * inter_layer_stride
                         + lane * steps_per_lane * vh * pkt_stride + head * pkt_stride)
            end_t = acc_step
            if tracked > end_t:
                end_t = tracked
            for t in range(steps_per_lane):
                if t <= end_t:
                    pkt_base = pkt_layer + t * vh * pkt_stride
                    dec = tl.load(pkt_base + vd + kd).to(tl.float32)
                    dv = tl.load(pkt_base + vv).to(tl.float32)
                    kv = tl.load(pkt_base + vd + kk).to(tl.float32)
                    state = state * dec + dv[:, None] * kv[None, :]
                    if t == tracked:
                        tl.store(s_ptr + (target * vh + head) * vd * kd + vv[:, None] * kd + kk[None, :], state)
                    if t == acc_step:
                        tl.store(s_ptr + (slot * vh + head) * vd * kd + vv[:, None] * kd + kk[None, :], state)


def verify_rule(a_log: torch.Tensor, dt_bias: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                a: torch.Tensor, b: torch.Tensor, ssm_states: torch.Tensor, cache_indices: torch.Tensor,
                intermediate: torch.Tensor, lanes: torch.Tensor, steps: int,
                use_qk_l2norm_in_kernel: bool = True) -> torch.Tensor:
    """Keep candidate states (or exact low-rank factors) in FP32 until sampling selects the state to commit."""
    _, tokens, vh, vd = v.shape
    _, _, kh, kd = k.shape
    rows = tokens // steps
    if _use_cube_lowrank(steps, kh, vh, kd, vd, ssm_states.dtype, intermediate):
        dev = v.device
        kq_vh = torch.empty((rows, vh, 2 * steps, kd), dtype=torch.float32, device=dev)
        gram = torch.empty((rows, kh, 2 * steps, steps), dtype=torch.float32, device=dev)
        dec_buf = torch.empty((tokens, vh), dtype=torch.float32, device=dev)
        beta_buf = torch.empty((tokens, vh), dtype=torch.float32, device=dev)
        inter_flat = intermediate.view(-1)
        _prep_pack_inline_gram[(rows * kh,)](
            q, k, a_log, dt_bias, a, b, kq_vh, gram, dec_buf, beta_buf, inter_flat, lanes,
            q.stride(1), k.stride(1), a.stride(0), b.stride(0), kh, vh, kd, vd, steps,
            triton.next_power_of_2(steps), kd ** -0.5, use_qk_l2norm_in_kernel)
        s_active = torch.index_select(ssm_states, 0, cache_indices.clamp_min(0).to(torch.int64))
        prods = torch.bmm(kq_vh.view(rows * vh, 2 * steps, kd), s_active.view(rows * vh, vd, kd).transpose(-1, -2))
        out = torch.empty(v.shape, device=dev, dtype=v.dtype)
        _scan_from_bmm_8[(rows, vh)](
            prods.view(rows, vh, 2 * steps, vd), gram, dec_buf, beta_buf, v, cache_indices, lanes, out.squeeze(0),
            inter_flat, kh, vh, kd, vd, v.stride(1), steps)
        return out
    key_tile = triton.next_power_of_2(kd)
    vh_tile = triton.next_power_of_2(vh)
    # 64 value rows per program maximizes 48-core parallelism at rows > 4; 128 wins at rows <= 4.
    val_tile = min(triton.next_power_of_2(vd), max(1, (8192 if rows > 4 else 16384) // key_tile))
    q_pre = torch.empty((tokens, kh, kd), dtype=torch.float32, device=v.device)
    k_pre = torch.empty((tokens, kh, kd), dtype=torch.float32, device=v.device)
    dec_pre = torch.empty((tokens, vh), dtype=torch.float32, device=v.device)
    beta_pre = torch.empty((tokens, vh), dtype=torch.float32, device=v.device)
    _prep_verify[(tokens * kh + triton.cdiv(tokens, 16),)](
        q, k, a_log, dt_bias, a, b, q_pre, k_pre, dec_pre, beta_pre,
        tokens, kh, vh, kd, q.stride(1), k.stride(1), a.stride(0), b.stride(0),
        kd ** -0.5, key_tile, vh_tile, use_qk_l2norm_in_kernel)
    out = torch.empty(v.shape, device=v.device, dtype=v.dtype)
    _verify_rule[(rows, vh, triton.cdiv(vd, val_tile))](
        q_pre, k_pre, v, dec_pre, beta_pre, ssm_states, cache_indices, intermediate, lanes, out,
        steps, kh, vh, kd, vd, v.stride(1), key_tile, val_tile)
    return out


@triton.jit
def _commit(pool, intermediate, indices, lanes, steps, track_targets, track_steps,
            rows: tl.constexpr, layers: tl.constexpr, pool_layer_stride: tl.constexpr,
            intermediate_layer_stride: tl.constexpr, steps_per_lane: tl.constexpr,
            width: tl.constexpr, tile_width: tl.constexpr, tiles_per_slot: tl.constexpr):
    cols = tl.arange(0, tile_width)
    for work in range(tl.program_id(0), rows * layers * tiles_per_slot, tl.num_programs(0)):
        tile = work % tiles_per_slot
        span = work // tiles_per_slot
        lane_index = span % rows
        layer = span // rows
        slot = tl.load(indices + lane_index).to(tl.int64)
        if slot >= 0:
            lane = tl.load(lanes + lane_index).to(tl.int64)
            step = tl.load(steps + lane_index).to(tl.int64)
            target = tl.load(track_targets + lane_index).to(tl.int64)
            tracked = tl.load(track_steps + lane_index).to(tl.int64)
            at = tile * tile_width + cols
            src = intermediate + layer.to(tl.int64) * intermediate_layer_stride + (lane * steps_per_lane + step) * width
            dest = pool + layer.to(tl.int64) * pool_layer_stride
            value = tl.load(src + at, at < width, other=0)
            tl.store(dest + slot * width + at, value, at < width)
            if tracked >= 0:
                track_src = src + (tracked - step) * width
                cached = tl.load(track_src + at, at < width, other=0)
                tl.store(dest + target * width + at, cached, at < width)


def commit(conv: torch.Tensor, temporal: torch.Tensor, inter_conv: torch.Tensor, inter_temporal: torch.Tensor,
           indices: torch.Tensor, lanes: torch.Tensor, steps: torch.Tensor, track_targets: torch.Tensor,
           track_steps: torch.Tensor) -> None:
    """Publish only the accepted state and the state at a crossed cache boundary."""
    props = triton.runtime.driver.active.utils.get_device_properties(conv.device.index)
    tile = 8192
    w_conv = conv.stride(1)
    tiles_conv = triton.cdiv(w_conv, tile)
    _commit[(min(props["num_vectorcore"], tiles_conv * conv.shape[0] * indices.numel()),)](
        conv, inter_conv, indices, lanes, steps, track_targets, track_steps, indices.numel(),
        conv.shape[0], conv.stride(0), inter_conv.stride(0), inter_conv.shape[2], w_conv, tile, tiles_conv)
    layers_t, _, steps_per_lane = inter_temporal.shape[:3]
    vh, vd, kd = temporal.shape[-3:]
    if (2 <= steps_per_lane <= 8 and kd == 128 and vd == 128 and temporal.dtype == torch.float32
            and inter_temporal.is_contiguous() and inter_temporal.dtype == torch.float32
            and inter_temporal.shape[-1] == vd + kd + 1):
        _commit_factors_pkt[(props["num_vectorcore"],)](
            temporal, inter_temporal, indices, lanes, steps, track_targets, track_steps,
            indices.numel(), layers_t, temporal.stride(0), inter_temporal.stride(0),
            vh, kd, vd, steps_per_lane, 64)
        return
    w_temp = temporal.stride(1)
    tiles_temp = triton.cdiv(w_temp, tile)
    _commit[(min(props["num_vectorcore"], tiles_temp * layers_t * indices.numel()),)](
        temporal, inter_temporal, indices, lanes, steps, track_targets, track_steps, indices.numel(),
        layers_t, temporal.stride(0), inter_temporal.stride(0), steps_per_lane, w_temp, tile, tiles_temp)
