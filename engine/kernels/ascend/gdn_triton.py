"""GDN projections, gating and masked copies on Ascend vector cores."""

# tl.constexpr is a runtime annotation from the optional Ascend Triton package.
# pyright: reportInvalidTypeForm=false

from importlib import import_module
from typing import Any

import torch

triton: Any = import_module("triton")
tl: Any = import_module("triton.language")


@triton.jit
def _pack_qkv(packed, query_key, value, tokens: tl.constexpr, input_stride: tl.constexpr,
              key_heads: tl.constexpr, value_heads: tl.constexpr, head_dim: tl.constexpr,
              head_tile: tl.constexpr, channel_tile: tl.constexpr, key_tiles: tl.constexpr,
              tiles_per_row: tl.constexpr):
    tile = tl.program_id(0)
    row, group = tile // tiles_per_row, tile % tiles_per_row
    heads = tl.arange(0, head_tile)
    channels = tl.arange(0, channel_tile)
    if group < 2 * key_tiles:
        part = group // key_tiles
        h = group % key_tiles * head_tile + heads
        cols = h[:, None] * head_dim + channels[None, :]
        x = tl.load(packed + row * input_stride + part * key_heads * head_dim + cols,
                    (h[:, None] < key_heads) & (channels[None, :] < head_dim), other=0).to(tl.float32)
        y = x * tl.rsqrt(tl.sum(x * x, 1)[:, None] + 1e-6)
        tl.store(query_key + (part * tokens + row) * key_heads * head_dim + cols, y,
                 (h[:, None] < key_heads) & (channels[None, :] < head_dim))
    else:
        h = (group - 2 * key_tiles) * head_tile + heads
        cols = h[:, None] * head_dim + channels[None, :]
        valid = (h[:, None] < value_heads) & (channels[None, :] < head_dim)
        values = tl.load(packed + row * input_stride + 2 * key_heads * head_dim + cols, valid, other=0)
        tl.store(value + row * value_heads * head_dim + cols, values, valid)


def pack_qkv(packed: torch.Tensor, key_heads: int, value_heads: int, head_dim: int
             ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens = packed.shape[0]
    qk = packed.new_empty((2, tokens, key_heads, head_dim))
    v = packed.new_empty((tokens, value_heads, head_dim))
    heads_per_tile = 8
    key_tiles = triton.cdiv(key_heads, heads_per_tile)
    tiles_per_row = 2 * key_tiles + triton.cdiv(value_heads, heads_per_tile)
    _pack_qkv[(tokens * tiles_per_row,)](packed, qk, v, tokens, packed.stride(0), key_heads, value_heads, head_dim,
                                        heads_per_tile, triton.next_power_of_2(head_dim), key_tiles, tiles_per_row)
    return qk[0], qk[1], v


@triton.jit
def _gates(a_log, a, b, dt, g, beta, tokens: tl.constexpr, heads: tl.constexpr, a_stride: tl.constexpr,
           b_stride: tl.constexpr, tile: tl.constexpr):
    i = tl.program_id(0) * tile + tl.arange(0, tile)
    row, head = i // heads, i % heads
    valid = row < tokens
    x = tl.load(a + row * a_stride + head, valid, other=0).to(tl.float32)
    x += tl.load(dt + head).to(tl.float32)
    ex = tl.exp(-tl.abs(x))
    softplus = tl.maximum(x, 0.0) + tl.where(ex < 1e-4, ex, tl.log(1.0 + ex))
    decay = -tl.exp(tl.load(a_log + head).to(tl.float32)) * softplus
    gate = tl.sigmoid(tl.load(b + row * b_stride + head, valid, other=0).to(tl.float32))
    tl.store(g + i, decay, valid)
    tl.store(beta + i, gate, valid)


def gates(a_log: torch.Tensor, a: torch.Tensor, b: torch.Tensor,
          dt_bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    tokens, heads = a.shape
    g = a.new_empty((tokens, heads), dtype=torch.float32)
    beta = b.new_empty((tokens, heads))
    tile = 64 if tokens <= 64 else 512
    _gates[(triton.cdiv(tokens * heads, tile),)](a_log, a, b, dt_bias, g, beta, tokens, heads,
                                               a.stride(0), b.stride(0), tile)
    return g.unsqueeze(0), beta.unsqueeze(0)


@triton.jit(do_not_specialize=["tokens", "hidden_t_stride", "hidden_h_stride", "gate_stride"])
def _rms_silu(hidden, gate, weight, out, tokens, heads: tl.constexpr, head_dim: tl.constexpr, eps: tl.constexpr,
              hidden_t_stride, hidden_h_stride, gate_stride,
              tile_heads: tl.constexpr, tile_dim: tl.constexpr, tiles_per_token: tl.constexpr):
    pid = tl.program_id(0)
    num_p = tl.num_programs(0)
    total = tokens * tiles_per_token
    d = tl.arange(0, tile_dim)
    dm = d < head_dim
    w = tl.load(weight + d, dm, other=0).to(tl.float32)
    h_base = tl.arange(0, tile_heads)
    for tile in range(pid, total, num_p):
        token = tile // tiles_per_token
        h = tile % tiles_per_token * tile_heads + h_base
        mask = (h[:, None] < heads) & dm[None, :]
        x = tl.load(hidden + token.to(tl.int64) * hidden_t_stride + h[:, None].to(tl.int64) * hidden_h_stride + d[None, :],
                    mask, other=0).to(tl.float32)
        z = tl.load(gate + token.to(tl.int64) * gate_stride + h[:, None].to(tl.int64) * head_dim + d[None, :], mask,
                    other=0).to(tl.float32)
        inv_std = tl.rsqrt(tl.sum(x * x, 1) / head_dim + eps)
        y = (x * inv_std[:, None] * w[None, :]) * (z * tl.sigmoid(z))
        out_row = token.to(tl.int64) * heads + h
        tl.store(out + out_row[:, None] * head_dim + d[None, :], y, mask)


def rms_silu(x: torch.Tensor, weight: torch.Tensor, z: torch.Tensor, eps: float) -> torch.Tensor:
    if z.ndim == 2:
        z = z.unsqueeze(0)
    tokens, heads, head_dim = z.shape
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if x.ndim == 3:
        hidden_t_stride, hidden_h_stride = x.stride(0), x.stride(1)
    else:
        hidden_t_stride, hidden_h_stride = heads * x.stride(0), x.stride(0)
    tile_dim = triton.next_power_of_2(head_dim)
    tile_heads = min(32, 4096 // tile_dim) if tokens * heads > 2048 else 8
    tiles_per_token = triton.cdiv(heads, tile_heads)
    total = tokens * tiles_per_token
    _rms_silu[(min(48, total),)](
        x, z, weight, out, tokens, heads, head_dim, eps, hidden_t_stride, hidden_h_stride, z.stride(0),
        tile_heads, tile_dim, tiles_per_token)
    return out


@triton.jit(do_not_specialize=["T", "g_t_stride", "b_t_stride"])
def _prep_gb_bnsd(g_in, b_in, offsets, chunk_indices, gh_out, bh_out,
                  T, H: tl.constexpr, H_PAD: tl.constexpr,
                  g_t_stride, b_t_stride):
    i_c = tl.program_id(0)
    i_n = tl.load(chunk_indices + i_c * 2).to(tl.int64)
    i_k = tl.load(chunk_indices + i_c * 2 + 1).to(tl.int64)
    bos = tl.load(offsets + i_n).to(tl.int64)
    eos = tl.load(offsets + i_n + 1).to(tl.int64)
    ts = tl.arange(0, 64)
    hs = tl.arange(0, H_PAD)
    t_idx = bos + i_k * 64 + ts
    mask = (t_idx[:, None] < eos) & (hs[None, :] < H)
    gv = tl.load(g_in + t_idx[:, None] * g_t_stride + hs[None, :], mask, other=0.0).to(tl.float32)
    bv = tl.load(b_in + t_idx[:, None] * b_t_stride + hs[None, :], mask, other=0.0).to(tl.float32)
    gh = tl.cumsum(gv, axis=0)
    dst = hs[None, :].to(tl.int64) * T + t_idx[:, None]
    tl.store(gh_out + dst, gh, mask)
    tl.store(bh_out + dst, bv, mask)


def prep_gb_bnsd(g: torch.Tensor, beta: torch.Tensor, device_offsets: torch.Tensor,
                 device_indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    _, tokens, heads = g.shape
    gh = torch.empty((1, heads, tokens), dtype=torch.float32, device=g.device)
    bh = torch.empty((1, heads, tokens), dtype=torch.float32, device=g.device)
    _prep_gb_bnsd[(device_indices.shape[0],)](
        g, beta, device_offsets, device_indices, gh, bh, tokens, heads,
        triton.next_power_of_2(heads), g.stride(1), beta.stride(1))
    return gh, bh


@triton.jit
def _copy_saved_states(pool, indices, mask, targets, lanes: tl.constexpr, layers: tl.constexpr,
                       layer_stride: tl.constexpr, slot_width: tl.constexpr, tile_width: tl.constexpr,
                       tiles_per_slot: tl.constexpr):
    offsets = tl.arange(0, tile_width)
    for lane in range(lanes):
        if tl.load(mask + lane):
            source = tl.load(indices + lane).to(tl.int64) * slot_width
            target = tl.load(targets + lane).to(tl.int64) * slot_width
            for tile in range(tl.program_id(0), layers * tiles_per_slot, tl.num_programs(0)):
                layer_base = (tile // tiles_per_slot).to(tl.int64) * layer_stride
                columns = (tile % tiles_per_slot) * tile_width + offsets
                data = tl.load(pool + layer_base + source + columns, columns < slot_width, other=0)
                tl.store(pool + layer_base + target + columns, data, columns < slot_width)


def track_states(conv: torch.Tensor, temporal: torch.Tensor, indices: torch.Tensor, mask: torch.Tensor,
                 dst: torch.Tensor) -> None:
    properties = triton.runtime.driver.active.utils.get_device_properties(conv.device.index)
    cores = properties["num_vectorcore"]
    tile_width = 8192
    for pool in (conv, temporal):
        slot_width = pool.stride(1)
        tiles_per_slot = triton.cdiv(slot_width, tile_width)
        tiles = pool.shape[0] * tiles_per_slot
        _copy_saved_states[(min(cores, tiles),)](pool, indices, mask, dst, mask.numel(), pool.shape[0],
                                                pool.stride(0), slot_width, tile_width, tiles_per_slot)


@triton.jit
def _prefill_pack_one(src, dst, tokens, head, n, src_stride, head_stride, dim_stride,
                      dim: tl.constexpr, normalize: tl.constexpr, tile: tl.constexpr):
    cols = tl.arange(0, tile)
    valid = (tokens[:, None] < n) & (cols[None, :] < dim)
    x = tl.load(src + tokens[:, None] * src_stride + head * head_stride + cols[None, :] * dim_stride, valid, other=0)
    if normalize:
        xf = x.to(tl.float32)
        x = (xf * tl.rsqrt(tl.sum(xf * xf, 1) + 1e-6)[:, None]).to(x.dtype)
    tl.store(dst + (head * n + tokens[:, None]) * dim + cols[None, :], x, valid)


@triton.jit(do_not_specialize=["tokens"])
def _prefill_pack(q, k, v, qh, kh, vh, tokens, key_heads: tl.constexpr,
                  kd: tl.constexpr, vd: tl.constexpr,
                  q_strides: tl.constexpr, k_strides: tl.constexpr, v_strides: tl.constexpr,
                  tile_tokens: tl.constexpr, tile_k: tl.constexpr, tile_v: tl.constexpr):
    head = tl.program_id(0)
    t = tl.program_id(1) * tile_tokens + tl.arange(0, tile_tokens)
    if head < key_heads:
        _prefill_pack_one(q, qh, t, head, tokens, q_strides[0], q_strides[1], q_strides[2], kd, True, tile_k)
    elif head < 2 * key_heads:
        _prefill_pack_one(k, kh, t, head - key_heads, tokens, k_strides[0], k_strides[1], k_strides[2], kd, True, tile_k)
    else:
        _prefill_pack_one(v, vh, t, head - 2 * key_heads, tokens, v_strides[0], v_strides[1], v_strides[2], vd, False,
                          tile_v)


def pack_prefill(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
                 ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack token-major projections into the head-major arrays used by FLA."""
    _, tokens, key_heads, kd = q.shape
    _, _, value_heads, vd = v.shape
    qh = q.new_empty((1, key_heads, tokens, kd))
    kh, vh = torch.empty_like(qh), v.new_empty((1, value_heads, tokens, vd))
    tile = 16
    _prefill_pack[(2 * key_heads + value_heads, triton.cdiv(tokens, tile))](
        q, k, v, qh, kh, vh, tokens, key_heads, kd, vd, q.stride()[1:], k.stride()[1:], v.stride()[1:],
        tile, triton.next_power_of_2(kd), triton.next_power_of_2(vd))
    return qh, kh, vh


@triton.jit
def _copy_rows(source, target, source_rows, target_rows, size: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    src = row if source_rows is None else tl.load(source_rows + row)
    dst = row if target_rows is None else tl.load(target_rows + row)
    offsets = tl.program_id(1) * block + tl.arange(0, block)
    valid = offsets < size
    value = tl.load(source + src.to(tl.int64) * size + offsets, valid, other=0)
    tl.store(target + dst.to(tl.int64) * size + offsets, value, valid)


@triton.jit
def _transpose_rows(source, target, source_rows, target_rows, heads: tl.constexpr,
                    height: tl.constexpr, width: tl.constexpr, sh: tl.constexpr, th: tl.constexpr,
                    transpose_src: tl.constexpr, tile: tl.constexpr):
    row, head, chunk = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    src = row if source_rows is None else tl.load(source_rows + row)
    dst = row if target_rows is None else tl.load(target_rows + row)
    num_cols: tl.constexpr = triton.cdiv(width, tile)
    y = (chunk // num_cols) * tile + tl.arange(0, tile)
    x = (chunk % num_cols) * tile + tl.arange(0, tile)
    rbase = (src.to(tl.int64) * heads + head) * sh
    wbase = (dst.to(tl.int64) * heads + head) * th
    if transpose_src:
        value = tl.load(source + rbase + x[:, None]*height+y[None, :],
                        (x[:, None]<width)&(y[None, :]<height), other=0)
        tl.store(target + wbase + y[:, None]*width+x[None, :], tl.trans(value),
                 (y[:, None]<height)&(x[None, :]<width))
    else:
        value = tl.load(source + rbase + y[:, None]*width+x[None, :],
                        (y[:, None]<height)&(x[None, :]<width), other=0)
        tl.store(target + wbase + x[:, None]*height+y[None, :], tl.trans(value),
                 (x[:, None]<width)&(y[None, :]<height))


def copy_rows(source: torch.Tensor, target: torch.Tensor, src: torch.Tensor | None, dst: torch.Tensor | None,
              rows: int) -> None:
    if not rows:
        return
    source_t = source.ndim == 4 and source.transpose(-1, -2).is_contiguous()
    target_t = target.ndim == 4 and target.transpose(-1, -2).is_contiguous()
    overlaps = source.untyped_storage().data_ptr() == target.untyped_storage().data_ptr()
    # Small unaligned rows can share a 32-byte DMA write with the next row.
    aligned = target.stride(0) * target.element_size() % 32 == 0
    if source_t != target_t and source.ndim == 4:
        aligned = aligned and all(n % 16 == 0 for n in source.shape[-2:])
    if (overlaps or not aligned or not (source.is_contiguous() or source_t)
            or not (target.is_contiguous() or target_t)):
        values = source[:rows] if src is None else source.index_select(0, src.long())
        if overlaps and src is None:
            values = values.clone()
        if dst is None:
            target[:rows].copy_(values)
        elif target.is_contiguous():
            target.index_copy_(0, dst.long(), values.to(target.dtype))
        else:
            packed = target.contiguous()
            packed.index_copy_(0, dst.long(), values.to(target.dtype))
            target.copy_(packed)
        return
    if source.ndim == 4 and source.stride(-1) != target.stride(-1):
        _, heads, height, width = source.shape
        tile = 32
        tiles = triton.cdiv(height, tile) * triton.cdiv(width, tile)
        head_size = height * width
        _transpose_rows[(rows, heads, tiles)](
            source, target, src, dst, heads, height, width, head_size, head_size,
            source.stride(-2) == 1, tile)
        return
    width = target[0].numel()
    tile = 4096
    _copy_rows[(rows, triton.cdiv(width, tile))](source, target, src, dst, width, tile)
