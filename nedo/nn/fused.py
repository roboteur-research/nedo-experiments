"""Fused 4-stage Triton inference pipeline for LearnedOptimizer(width=96, depth=1).

Pipeline per solver iteration (batch size 1):
1. fused_reduce: mask pinned gradients and compute partial peak/square statistics for free-vertex RMS.
2. fused_encode: build normalized 9-channel node features, run input_encoder (9->96->96) + norm1.
3. fused_update: gather neighbor mean, run graph block (projection + norm2 + 96->384->96 GELU MLP)
                 + output_norm, accumulate fixed-point mean pool, and compute direction head.
4. fused_finish: run scale_head on pooled features, update log_scale, and scale direction -> update.

The vertices form one or more groups (contiguous ranges), each with its own RMS, pool and log_scale: a batch of
separate graphs in one set of launches. Every program works on one tile of consecutive vertices of one group, read
from a tile table (see `_tiles`).
"""
import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice

from ..state import History

WIDTH = 96
TINY = tl.constexpr(1.1754943508222875e-38)
INV_SQRT2 = tl.constexpr(0.7071067811865476)
POOL_SCALE = tl.constexpr(4294967296.0)  # 2**32 fixed-point for deterministic atomic_add
MIN_LOG_SCALE = tl.constexpr(-20.0)


@triton.jit
def _weights(W, k0, n0, OUT: tl.constexpr, K: tl.constexpr, N: tl.constexpr):
    k = k0 + tl.arange(0, K)
    n = n0 + tl.arange(0, N)
    return tl.load(W + k[:, None] * OUT + n[None, :])


@triton.jit
def _linear(xa, xb, W, B, n0, OUT: tl.constexpr, N: tl.constexpr):
    acc = tl.dot(xa, _weights(W, 0, n0, OUT, 64, N), out_dtype=tl.float32)
    acc = tl.dot(xb, _weights(W, 64, n0, OUT, 32, N), acc, out_dtype=tl.float32)
    return acc + tl.load(B + n0 + tl.arange(0, N))[None, :]


@triton.jit
def _normalize(a, b, EPS: tl.constexpr):
    mean = (tl.sum(a, 1) + tl.sum(b, 1)) * (1.0 / 96.0)
    a = a - mean[:, None]
    b = b - mean[:, None]
    variance = (tl.sum(a * a, 1) + tl.sum(b * b, 1)) * (1.0 / 96.0)
    scale = 1.0 / tl.sqrt(variance + EPS)
    return a * scale[:, None], b * scale[:, None]


@triton.jit
def _silu(x):
    return x * tl.sigmoid(x)


@triton.jit
def _gelu(x):
    return 0.5 * x * (1.0 + libdevice.erf(x * INV_SQRT2))


@triton.jit
def _tile(TILES, pid, N, SIZE: tl.constexpr, ONE_GROUP: tl.constexpr):
    """(first vertex, end vertex, group, group size, 1 if the group's first tile) of tile `pid`.
    With one group of N vertices the tiles are regular and the table is not read (it costs ~1 us per call)."""
    if ONE_GROUP:
        return pid * SIZE, N, 0, N, (pid == 0).to(tl.int32)
    at = TILES + 5 * pid
    return tl.load(at), tl.load(at + 1), tl.load(at + 2), tl.load(at + 3), tl.load(at + 4)


@triton.jit
def fused_reduce(G, PIN, RAW, STAT, POOL, TILES, N, GROUPS, PARTS: tl.constexpr, ROWS: tl.constexpr,
                 ONE_GROUP: tl.constexpr):
    pid = tl.program_id(0)
    start, end, group, size, first = _tile(TILES, pid, N, ROWS, ONE_GROUP)
    rows = start + tl.arange(0, ROWS)
    col = tl.arange(0, 4)
    valid = rows < end
    mask = valid[:, None] & (col < 3)[None, :]
    at = rows[:, None] * 3 + col[None, :]
    free = valid & (tl.load(PIN + rows, valid, 1) == 0)
    raw = tl.where(free[:, None], tl.load(G + at, mask, 0.0), 0.0)
    tl.store(RAW + at, raw, mask)
    peak = tl.max(tl.max(tl.abs(raw), 1), 0)
    scaled = raw / tl.where(peak > 0, peak, 1.0)
    tl.store(STAT + pid, peak)
    tl.store(STAT + PARTS + pid, tl.sum(tl.sum(scaled * scaled, 1), 0))
    tl.store(STAT + 2 * PARTS + pid, tl.sum(free.to(tl.float32), 0))
    if pid < GROUPS:  # there are at least as many parts as groups
        tl.store(POOL + pid * 128 + tl.arange(0, 128), tl.zeros((128,), tl.int64))


@triton.jit
def fused_encode(RAW, LG, LU, LS, PIN, STAT, PART_GROUP, TILES, W1, B1, W2, B2, GAMMA, BETA, H0, V, N,
                 PARTS: tl.constexpr, BM: tl.constexpr, EPS: tl.constexpr, ONE_GROUP: tl.constexpr):
    start, end, group, size, first = _tile(TILES, tl.program_id(0), N, BM, ONE_GROUP)
    part = tl.arange(0, PARTS)
    mine = tl.load(PART_GROUP + part) == group  # the statistics parts of this group (-1 pads the table)
    peaks = tl.load(STAT + part, mine, 0.0)
    squares = tl.load(STAT + PARTS + part, mine, 0.0)
    free = tl.load(STAT + 2 * PARTS + part, mine, 0.0)
    peak = tl.max(peaks, 0)
    ratio = peaks / tl.where(peak > 0, peak, 1.0)
    mean_square = tl.sum(squares * ratio * ratio, 0) / tl.maximum(3.0 * tl.sum(free, 0), 1.0)
    rms = tl.maximum(peak * tl.sqrt(tl.maximum(mean_square, TINY)), TINY)

    rows = start + tl.arange(0, BM)
    col = tl.arange(0, 16)
    inside = rows < end
    valid = inside[:, None]
    at = rows[:, None] * 3 + col[None, :]
    is_update = (col >= 6) & (col < 9)
    x = tl.load(RAW + at, valid & (col < 3)[None, :], 0.0)
    x += tl.load(LG + at - 3, valid & ((col >= 3) & (col < 6))[None, :], 0.0)
    x += tl.load(LU + at - 6, valid & is_update[None, :], 0.0)
    pinned = tl.load(PIN + rows, inside, 1) != 0
    x = tl.where(pinned[:, None] & (col >= 3)[None, :], 0.0, x)
    step = tl.maximum(tl.exp(tl.load(LS + 3 * group + col - 6, is_update, 0.0)), TINY)
    x = x / tl.where(col < 6, rms, step)[None, :]
    dtype = W1.dtype.element_ty
    f = (10.0 * libdevice.tanh(x * 0.1)).to(dtype)

    w = _weights(W1, 0, 0, 96, 16, 64)
    xa = _silu(tl.dot(f, w, out_dtype=tl.float32) + tl.load(B1 + tl.arange(0, 64))[None, :]).to(dtype)
    w = _weights(W1, 0, 64, 96, 16, 32)
    xb = _silu(tl.dot(f, w, out_dtype=tl.float32) + tl.load(B1 + 64 + tl.arange(0, 32))[None, :]).to(dtype)
    ha = _linear(xa, xb, W2, B2, 0, 96, 64)
    hb = _linear(xa, xb, W2, B2, 64, 96, 32)
    ca = tl.arange(0, 64)
    cb = 64 + tl.arange(0, 32)
    tl.store(H0 + rows[:, None] * 96 + ca[None, :], ha.to(H0.dtype.element_ty), valid)
    tl.store(H0 + rows[:, None] * 96 + cb[None, :], hb.to(H0.dtype.element_ty), valid)
    ha, hb = _normalize(ha, hb, EPS)
    ha = ha * tl.load(GAMMA + ca)[None, :] + tl.load(BETA + ca)[None, :]
    hb = hb * tl.load(GAMMA + cb)[None, :] + tl.load(BETA + cb)[None, :]
    tl.store(V + rows[:, None] * 96 + ca[None, :], ha.to(V.dtype.element_ty), valid)
    tl.store(V + rows[:, None] * 96 + cb[None, :], hb.to(V.dtype.element_ty), valid)


@triton.jit
def fused_update(V, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, H0, P, BP, W3, B3, W4, B4, D1, BD1, D2, BD2, POOL, DIRECTION,
                 TILES, N, PADDED: tl.constexpr, BM: tl.constexpr, EPS: tl.constexpr, ONE_GROUP: tl.constexpr):
    pid = tl.program_id(0)
    start, end, group, size, first = _tile(TILES, pid, N, BM, ONE_GROUP)
    rows = start + tl.arange(0, BM)  # rows past `end` are computed and dropped
    ca = tl.arange(0, 64)
    cb = 64 + tl.arange(0, 32)
    dtype = W3.dtype.element_ty

    ma = tl.zeros((BM, 64), tl.float32)
    mb = tl.zeros((BM, 32), tl.float32)
    deg_limit = tl.load(BLOCK_DEGREE + pid)
    for slot in range(deg_limit):
        source = tl.load(NEIGHBORS + slot * PADDED + rows)
        ma += tl.load(V + source[:, None] * 96 + ca[None, :]).to(tl.float32)
        mb += tl.load(V + source[:, None] * 96 + cb[None, :]).to(tl.float32)
    inverse = tl.load(INV_DEGREE + rows)[:, None]
    ma *= inverse
    mb *= inverse
    ra = tl.load(H0 + rows[:, None] * 96 + ca[None, :]).to(tl.float32)
    rb = tl.load(H0 + rows[:, None] * 96 + cb[None, :]).to(tl.float32)
    pa = ma.to(dtype)
    pb = mb.to(dtype)
    ra += _linear(pa, pb, P, BP, 0, 96, 64)
    rb += _linear(pa, pb, P, BP, 64, 96, 32)
    xa, xb = _normalize(ra, rb, EPS)
    xa = xa.to(dtype)
    xb = xb.to(dtype)

    ha = tl.zeros((BM, 64), tl.float32)
    hb = tl.zeros((BM, 32), tl.float32)
    for chunk in range(6):
        t = _gelu(_linear(xa, xb, W3, B3, chunk * 64, 384, 64)).to(dtype)
        ha = tl.dot(t, _weights(W4, chunk * 64, 0, 96, 64, 64), ha, out_dtype=tl.float32)
        hb = tl.dot(t, _weights(W4, chunk * 64, 64, 96, 64, 32), hb, out_dtype=tl.float32)
    ha += tl.load(B4 + ca)[None, :] + ra
    hb += tl.load(B4 + cb)[None, :] + rb

    ha, hb = _normalize(ha, hb, EPS)
    keep = (rows < end)[:, None]
    tl.atomic_add(POOL + group * 128 + ca, (tl.sum(tl.where(keep, ha, 0.0), 0) * POOL_SCALE).to(tl.int64))
    tl.atomic_add(POOL + group * 128 + cb, (tl.sum(tl.where(keep, hb, 0.0), 0) * POOL_SCALE).to(tl.int64))
    xa = ha.to(dtype)
    xb = hb.to(dtype)
    ua = _silu(_linear(xa, xb, D1, BD1, 0, 96, 64)).to(dtype)
    ub = _silu(_linear(xa, xb, D1, BD1, 64, 96, 32)).to(dtype)
    direction = libdevice.tanh(_linear(ua, ub, D2, BD2, 0, 16, 16))
    dcol = tl.arange(0, 16)
    tl.store(DIRECTION + rows[:, None] * 4 + dcol[None, :], direction, mask=keep & (dcol < 4)[None, :])


@triton.jit
def fused_finish(POOL, DIRECTION, LS, S1, BS1, S2, BS2, UPDATE, LS_NEW, PEAK, TILES, N, ROWS: tl.constexpr,
                 ONE_GROUP: tl.constexpr):
    pid = tl.program_id(0)
    start, end, group, size, first = _tile(TILES, pid, N, ROWS, ONE_GROUP)
    k = tl.arange(0, 128)
    pooled = tl.load(POOL + group * 128 + k).to(tl.float32) * (1.0 / POOL_SCALE) / size
    y = _silu(tl.sum(pooled[:, None] * tl.load(S1 + k[:, None] * 128 + k[None, :]), 0) + tl.load(BS1 + k))
    col = tl.arange(0, 4)
    z = tl.sum(y[:, None] * tl.load(S2 + k[:, None] * 4 + col[None, :]), 0) + tl.load(BS2 + col)
    previous = tl.load(LS + 3 * group + col, col < 3, 0.0)
    log_scale = tl.maximum(previous + (2.0 * libdevice.tanh(z * 0.5) - 1.0), MIN_LOG_SCALE)
    if first != 0:
        tl.store(LS_NEW + 3 * group + col, log_scale, col < 3)
    rows = start + tl.arange(0, ROWS)
    mask = (rows < end)[:, None] & (col < 3)[None, :]
    update = tl.exp(log_scale)[None, :] * tl.load(DIRECTION + rows[:, None] * 4 + col[None, :], mask, 0.0)
    tl.store(UPDATE + rows[:, None] * 3 + col[None, :], update, mask)
    tl.store(PEAK + pid, tl.max(tl.max(tl.abs(update), 1), 0))


def _pack_weight(linear, device, *, columns=None, rows=None, scale=None, out_dtype=torch.float16):
    w = linear.weight.detach().double().T
    if scale is not None:
        w = scale.detach().double()[:, None] * w
    out = torch.zeros(rows or w.shape[0], columns or w.shape[1], dtype=torch.float64, device=device)
    out[:w.shape[0], :w.shape[1]] = w
    return out.to(out_dtype).contiguous()


def _pack_bias(linear, device, *, size=None, norm=None):
    b = linear.bias.detach().double()
    if norm is not None:
        b = b + norm.bias.detach().double() @ linear.weight.detach().double().T
    out = torch.zeros(size or len(b), dtype=torch.float64, device=device)
    out[:len(b)] = b
    return out.float()


def _tiles(bounds, size, device):
    """Cut every group's vertex range into tiles of at most `size` vertices: (tiles, 5) int32 rows of
    (first vertex, end vertex, group, group size, 1 if the group's first tile). One kernel program per tile."""
    rows = [(first, min(first + size, end), group, end - start, int(first == start))
            for group, (start, end) in enumerate(bounds) for first in range(start, end, size)]
    return torch.tensor(rows, dtype=torch.int32, device=device)


class FusedOptimizer:
    """Fused FP16 Triton inference kernel for LearnedOptimizer(width=96, depth=1).

    `bounds` are the contiguous vertex ranges [(start, end), ...] of the optimizer groups, which together cover all
    vertices, and `graphs` their MeshGraphs in local indices. Each group gets its own gradient normalisation and step
    scale (`history.log_scale` is (1, groups, 3)): the same as solving the groups as a batch of separate graphs,
    which is what the network was trained on, so a stiff, heavy body does not drown out a light one."""

    @staticmethod
    def supports(network) -> bool:
        return network.width == WIDTH and network.depth == 1 and not network.coarse

    def __init__(self, network, graphs, bounds):
        device = graphs[0].row_ptr.device
        if not self.supports(network):
            raise ValueError("fused inference requires width=96 and depth=1")
        vertices = bounds[-1][1]
        largest = max(end - start for start, end in bounds)
        block, warps = (32, 2) if largest < 12000 else (64, 4)
        self.groups = len(bounds)
        self.vertices = vertices
        self.warps = warps
        padded = vertices + block  # a group's last tile reads (and drops) up to a block past the group's end

        encoder = network.input_encoder
        block0 = network.blocks[0]
        mlp = block0.mlp
        direction = network.direction_head
        scale = network.scale_head
        norm1 = block0.norm1
        norm2 = block0.norm2
        out_norm = network.output_norm

        self.eps = norm1.eps
        self.w1 = _pack_weight(encoder[0], device, rows=16)
        self.b1 = _pack_bias(encoder[0], device)
        self.w2 = _pack_weight(encoder[2], device)
        self.b2 = _pack_bias(encoder[2], device)
        self.gamma = norm1.weight.detach().float().clone()
        self.beta = norm1.bias.detach().float().clone()
        self.p = _pack_weight(block0.projection, device)
        self.bp = _pack_bias(block0.projection, device)
        self.w3 = _pack_weight(mlp[0], device, scale=norm2.weight)
        self.b3 = _pack_bias(mlp[0], device, norm=norm2)
        self.w4 = _pack_weight(mlp[2], device)
        self.b4 = _pack_bias(mlp[2], device)
        self.d1 = _pack_weight(direction[0], device, scale=out_norm.weight)
        self.bd1 = _pack_bias(direction[0], device, norm=out_norm)
        self.d2 = _pack_weight(direction[2], device, columns=16)
        self.bd2 = _pack_bias(direction[2], device, size=16)
        self.s1 = _pack_weight(scale[0], device, columns=128, rows=128, scale=out_norm.weight, out_dtype=torch.float32)
        self.bs1 = _pack_bias(scale[0], device, size=128, norm=out_norm)
        self.s2 = _pack_weight(scale[2], device, columns=4, rows=128, out_dtype=torch.float32)
        self.bs2 = _pack_bias(scale[2], device, size=4)

        self.padded = padded
        self.blocks = _tiles(bounds, block, device)
        self.block = block
        counts = torch.cat([graph.row_ptr[1:] - graph.row_ptr[:-1] for graph in graphs])
        degree = max(int(counts.max()), 1)
        # Coalesced SoA neighbor table (degree, padded) + per-block max degree to skip padded slots.
        self.neighbors = torch.full((degree, padded), padded, dtype=torch.int32, device=device)
        rows = torch.repeat_interleave(torch.arange(vertices, device=device), counts)
        first_slot = torch.cumsum(counts, 0) - counts
        slots = torch.arange(len(rows), device=device) - first_slot[rows]
        self.neighbors[slots, rows] = torch.cat(
            [graph.neighbors.to(torch.int32) + start for graph, (start, _) in zip(graphs, bounds)])
        self.block_degree = torch.stack(
            [counts[first:end].max() for first, end in self.blocks[:, :2].tolist()]).to(torch.int32).clamp_min(1)
        self.inverse_degree = torch.ones(padded, device=device)
        self.inverse_degree[:vertices] = 1 / counts.clamp_min(1)

        self.stat_rows = max(64, triton.next_power_of_2(triton.cdiv(largest, 256)))
        self.parts = _tiles(bounds, self.stat_rows, device)
        self.parts_padded = triton.next_power_of_2(len(self.parts))
        self.part_group = torch.full((self.parts_padded,), -1, dtype=torch.int32, device=device)
        self.part_group[:len(self.parts)] = self.parts[:, 2]
        self.chunks = _tiles(bounds, 512, device)
        # Left by a call for the solver's convergence check: per part of `parts`, the gradient's largest component
        # (first third of `stat`) and its squares summed in units of that (second third); and `update_peak`, the
        # largest update component per chunk of `chunks`.
        self.stat = torch.zeros(3 * self.parts_padded, device=device)
        self.update_peak = torch.zeros(len(self.chunks), device=device)
        self.h0 = torch.zeros(padded, WIDTH, dtype=torch.float16, device=device)
        # Extra zero row at index `padded` acts as a sentinel for padded neighbor slots.
        self.v = torch.zeros(padded + 1, WIDTH, dtype=torch.float16, device=device)
        self.pool = torch.zeros(128 * self.groups, dtype=torch.int64, device=device)
        self.direction = torch.zeros(padded, 4, device=device)

    def __call__(self, *, gradient, history, pinned, graph):
        if gradient.shape[0] != 1:
            raise ValueError(f"fused inference requires batch size 1, got {gradient.shape[0]}")
        raw, update, log_scale = torch.empty_like(gradient), torch.empty_like(gradient), torch.empty_like(history.log_scale)
        pinned_u8 = pinned.view(torch.uint8)
        n, one = self.vertices, self.groups == 1
        fused_reduce[(len(self.parts),)](
            gradient, pinned_u8, raw, self.stat, self.pool, self.parts, n, self.groups, self.parts_padded,
            self.stat_rows, one, num_warps=4)
        fused_encode[(len(self.blocks),)](
            raw, history.last_gradient, history.last_update, history.log_scale, pinned_u8, self.stat, self.part_group,
            self.blocks, self.w1, self.b1, self.w2, self.b2, self.gamma, self.beta, self.h0, self.v, n,
            self.parts_padded, self.block, self.eps, one, num_warps=self.warps, num_stages=1)
        fused_update[(len(self.blocks),)](
            self.v, self.neighbors, self.block_degree, self.inverse_degree, self.h0, self.p, self.bp,
            self.w3, self.b3, self.w4, self.b4, self.d1, self.bd1, self.d2, self.bd2, self.pool, self.direction,
            self.blocks, n, self.padded, self.block, self.eps, one, num_warps=self.warps, num_stages=1)
        fused_finish[(len(self.chunks),)](
            self.pool, self.direction, history.log_scale, self.s1, self.bs1, self.s2, self.bs2,
            update, log_scale, self.update_peak, self.chunks, n, 512, one, num_warps=4)
        return update, History(raw, update, log_scale)
