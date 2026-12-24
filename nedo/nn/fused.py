"""Fused 4-stage Triton inference pipeline for LearnedOptimizer(width=96, depth=1), with or without a coarse level.

Pipeline per solver iteration (batch size 1):
1. fused_reduce: mask pinned gradients and compute partial peak/square statistics for free-vertex RMS.
2. fused_encode: build normalized 9-channel node features, run input_encoder (9->96->96) + norm1.
3. fused_update: gather neighbor mean, run graph block (projection + norm2 + 96->384->96 GELU MLP)
                 + output_norm, accumulate fixed-point mean pool, and compute direction head.
4. fused_finish: run scale_head on pooled features, update log_scale, and scale direction -> update.

The vertices form one or more groups (contiguous ranges), each with its own RMS, pool and log_scale: a batch of
separate graphs in one set of launches. Every program works on one tile of consecutive vertices of one group, read
from a tile table (see `_tiles`).

A coarse level (`network.coarse`, `CoarseLevel`) rides along in the same four launches, each group with coarse
nodes of its own: stage 1 also zeroes the coarse nodes' feature sums; stage 2 also adds every vertex's features
into its coarse node's sum (fixed point, so deterministic); stage 3 also runs one program per 16 coarse nodes
(`_coarse_level`) that does the whole coarse level, its nodes' neighbors' encoder included (computed again, not
read: a launch of its own for them cost ~14 us), and leaves the fine head's output before the tanh; stage 4 adds
the coarse head's output through `_prolongation` (to the cluster's vertices, then the smoothing neighbor means,
as one precomputed linear map) and takes the tanh.
"""
import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice

from ..state import History
from .network import RAISE_GATE, RAISE_LIVE, coarse_spacings

WIDTH = 96
TINY = tl.constexpr(1.1754943508222875e-38)
INV_SQRT2 = tl.constexpr(0.7071067811865476)
POOL_SCALE = tl.constexpr(4294967296.0)  # 2**32 fixed-point for deterministic atomic_add
MIN_LOG_SCALE = tl.constexpr(-20.0)
# Coarse neighbors encoded at once by `_coarse_level`. With the coarse level fused_update runs 4 warps: at the fine
# level's 2 (scenes under 12K vertices) the coarse programs took 32-46 us against the fine ones' 22-26; at 4 and
# SLOTS 4 the launch takes 25-35 us (crumple, trampoline: coarse degree 9, 22), 8 slots spill.
SLOTS = 4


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
def fused_reduce(G, PIN, RAW, LG, LU, STAT, POOL, TILES, N, GROUPS, CSUM, CSUM_SIZE, PARTS: tl.constexpr,
                 ROWS: tl.constexpr, ONE_GROUP: tl.constexpr, COARSE: tl.constexpr, ZERO: tl.constexpr,
                 SECANT: tl.constexpr):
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
    if SECANT:  # along the last move: the energy's slope before it, and how much the move changed that slope
        last = tl.load(LG + at, mask, 0.0)
        move = tl.where(free[:, None], tl.load(LU + at, mask, 0.0), 0.0)
        tl.store(STAT + 3 * PARTS + pid, tl.sum(tl.sum(last * move, 1), 0))
        tl.store(STAT + 4 * PARTS + pid, tl.sum(tl.sum((raw - last) * move, 1), 0))
    if pid < GROUPS:  # there are at least as many parts as groups
        tl.store(POOL + pid * 128 + tl.arange(0, 128), tl.zeros((128,), tl.int64))
    if COARSE:  # the coarse nodes' feature sums, ZERO entries per program
        zero = pid * ZERO + tl.arange(0, ZERO)
        tl.store(CSUM + zero, tl.zeros((ZERO,), tl.int64), zero < CSUM_SIZE)


@triton.jit
def _encoder(f, W1, B1, W2, B2):
    """input_encoder of the features `f` (rows, 16): the hidden features in two parts, (rows, 64) and (rows, 32)."""
    dtype = W1.dtype.element_ty
    w = _weights(W1, 0, 0, 96, 16, 64)
    xa = _silu(tl.dot(f, w, out_dtype=tl.float32) + tl.load(B1 + tl.arange(0, 64))[None, :]).to(dtype)
    w = _weights(W1, 0, 64, 96, 16, 32)
    xb = _silu(tl.dot(f, w, out_dtype=tl.float32) + tl.load(B1 + 64 + tl.arange(0, 32))[None, :]).to(dtype)
    return _linear(xa, xb, W2, B2, 0, 96, 64), _linear(xa, xb, W2, B2, 64, 96, 32)


@triton.jit
def _norm1(ha, hb, GAMMA, BETA, EPS: tl.constexpr):
    ha, hb = _normalize(ha, hb, EPS)
    ha = ha * tl.load(GAMMA + tl.arange(0, 64))[None, :] + tl.load(BETA + tl.arange(0, 64))[None, :]
    hb = hb * tl.load(GAMMA + 64 + tl.arange(0, 32))[None, :] + tl.load(BETA + 64 + tl.arange(0, 32))[None, :]
    return ha, hb


@triton.jit
def _encode(f, W1, B1, W2, B2, GAMMA, BETA, H0, V, rows, valid, EPS: tl.constexpr):
    """input_encoder and norm1 of the features `f` (BM, 16) of `rows`: to H0 and V."""
    ha, hb = _encoder(f, W1, B1, W2, B2)
    ca = tl.arange(0, 64)
    cb = 64 + tl.arange(0, 32)
    tl.store(H0 + rows[:, None] * 96 + ca[None, :], ha.to(H0.dtype.element_ty), valid)
    tl.store(H0 + rows[:, None] * 96 + cb[None, :], hb.to(H0.dtype.element_ty), valid)
    ha, hb = _norm1(ha, hb, GAMMA, BETA, EPS)
    tl.store(V + rows[:, None] * 96 + ca[None, :], ha.to(V.dtype.element_ty), valid)
    tl.store(V + rows[:, None] * 96 + cb[None, :], hb.to(V.dtype.element_ty), valid)


@triton.jit
def fused_encode(RAW, LG, LU, LS, PIN, STAT, PART_GROUP, TILES, W1, B1, W2, B2, GAMMA, BETA, H0, V, N, CLUSTER, CSUM,
                 PARTS: tl.constexpr, BM: tl.constexpr, EPS: tl.constexpr, ONE_GROUP: tl.constexpr,
                 COARSE: tl.constexpr):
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
    f = 10.0 * libdevice.tanh(x * 0.1)
    if COARSE:  # into the vertex's coarse node: the sum of its vertices' features
        node = tl.load(CLUSTER + rows, inside, 0)
        tl.atomic_add(CSUM + node[:, None] * 16 + col[None, :], (f * POOL_SCALE).to(tl.int64),
                      mask=valid & (col < 9)[None, :], sem="relaxed")
    _encode(f.to(W1.dtype.element_ty), W1, B1, W2, B2, GAMMA, BETA, H0, V, rows, valid, EPS)


@triton.jit
def _block(ma, mb, ra, rb, P, BP, W3, B3, W4, B4, EPS: tl.constexpr):
    """The graph block after the neighbor mean (ma, mb) of the rows with residual (ra, rb), then output_norm
    (its affine part is folded into the heads): the normalized hidden features in two parts."""
    dtype = W3.dtype.element_ty
    pa = ma.to(dtype)
    pb = mb.to(dtype)
    ra += _linear(pa, pb, P, BP, 0, 96, 64)
    rb += _linear(pa, pb, P, BP, 64, 96, 32)
    xa, xb = _normalize(ra, rb, EPS)
    xa = xa.to(dtype)
    xb = xb.to(dtype)

    ha = tl.zeros((ra.shape[0], 64), tl.float32)
    hb = tl.zeros((ra.shape[0], 32), tl.float32)
    for chunk in range(6):
        t = _gelu(_linear(xa, xb, W3, B3, chunk * 64, 384, 64)).to(dtype)
        ha = tl.dot(t, _weights(W4, chunk * 64, 0, 96, 64, 64), ha, out_dtype=tl.float32)
        hb = tl.dot(t, _weights(W4, chunk * 64, 64, 96, 64, 32), hb, out_dtype=tl.float32)
    ha += tl.load(B4 + tl.arange(0, 64))[None, :] + ra
    hb += tl.load(B4 + 64 + tl.arange(0, 32))[None, :] + rb
    return _normalize(ha, hb, EPS)


@triton.jit
def _head(ha, hb, D1, BD1, D2, BD2):
    """direction_head (before its tanh), in 16 columns of which 3 are used."""
    dtype = D1.dtype.element_ty
    xa = ha.to(dtype)
    xb = hb.to(dtype)
    ua = _silu(_linear(xa, xb, D1, BD1, 0, 96, 64)).to(dtype)
    ub = _silu(_linear(xa, xb, D1, BD1, 64, 96, 32)).to(dtype)
    return _linear(ua, ub, D2, BD2, 0, 16, 16)


@triton.jit
def _update(V, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, H0, P, BP, W3, B3, W4, B4, D1, BD1, D2, BD2, POOL, DIRECTION,
            TILES, N, pid, PADDED: tl.constexpr, BM: tl.constexpr, EPS: tl.constexpr, ONE_GROUP: tl.constexpr,
            TANH: tl.constexpr):
    start, end, group, size, first = _tile(TILES, pid, N, BM, ONE_GROUP)
    rows = start + tl.arange(0, BM)  # rows past `end` are computed and dropped
    ca = tl.arange(0, 64)
    cb = 64 + tl.arange(0, 32)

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
    ha, hb = _block(ma, mb, ra, rb, P, BP, W3, B3, W4, B4, EPS)

    keep = (rows < end)[:, None]
    tl.atomic_add(POOL + group * 128 + ca, (tl.sum(tl.where(keep, ha, 0.0), 0) * POOL_SCALE).to(tl.int64))
    tl.atomic_add(POOL + group * 128 + cb, (tl.sum(tl.where(keep, hb, 0.0), 0) * POOL_SCALE).to(tl.int64))
    direction = _head(ha, hb, D1, BD1, D2, BD2)
    if TANH:
        direction = libdevice.tanh(direction)
    dcol = tl.arange(0, 16)
    tl.store(DIRECTION + rows[:, None] * 4 + dcol[None, :], direction, mask=keep & (dcol < 4)[None, :])


@triton.jit
def _coarse_features(CSUM, COUNT, nodes, inside, rms):
    """Input features (rows, 16; FP16) of coarse `nodes`: the mean of their vertices', the gradient channels over
    `rms` and soft-clipped again. Zero where not `inside`."""
    col = tl.arange(0, 16)
    x = tl.load(CSUM + nodes[:, None] * 16 + col[None, :], inside[:, None] & (col < 9)[None, :], 0).to(tl.float32)
    x = x * (1.0 / POOL_SCALE) / tl.load(COUNT + nodes, inside, 1.0)[:, None]
    return tl.where((col < 6)[None, :], 10.0 * libdevice.tanh(x / rms * 0.1), x).to(tl.float16)


@triton.jit
def _coarse_level(CTILES, CN, CSUM, COUNT, CRANGE, GROUP_VERTICES, CNEIGHBORS, CBLOCK_DEGREE, CINV_DEGREE,
                  W1, B1, W2, B2, GAMMA, BETA, P, BP, W3, B3, W4, B4, D1, BD1, D2, BD2, CDIRECTION, CPADDED, tile,
                  BM: tl.constexpr, SLOTS: tl.constexpr, EPS: tl.constexpr, ONE_GROUP: tl.constexpr):
    """The whole coarse level of tile `tile` of coarse nodes, to its head's output (CDIRECTION). The neighbors'
    encoder outputs are computed here again (SLOTS neighbors of every node at once), not read: that saves a
    launch (a coarse level of its own costs one fine update's depth, ~14 us)."""
    start, end, group, size, first = _tile(CTILES, tile, CN, BM, ONE_GROUP)
    if ONE_GROUP:
        begin, finish = 0, CN
    else:
        begin, finish = tl.load(CRANGE + 2 * group), tl.load(CRANGE + 2 * group + 1)
    # rms of the gradient channels of the coarse features over the group's vertices (a node counts once per vertex)
    square = tl.zeros((1024,), tl.float32)
    for first_node in range(begin, finish, 1024):
        nodes = first_node + tl.arange(0, 1024)
        inside = nodes < finish
        count = tl.load(COUNT + nodes, inside, 1.0)
        for c in tl.static_range(3):
            mean = tl.load(CSUM + nodes * 16 + c, inside, 0).to(tl.float32) * (1.0 / POOL_SCALE) / count
            square += mean * mean * count
    rms = tl.sqrt(tl.maximum(tl.sum(square, 0) / (3.0 * tl.load(GROUP_VERTICES + group)), TINY))

    rows = start + tl.arange(0, BM)
    inside = rows < end
    ra, rb = _encoder(_coarse_features(CSUM, COUNT, rows, inside, rms), W1, B1, W2, B2)
    ma = tl.zeros((BM, 64), tl.float32)
    mb = tl.zeros((BM, 32), tl.float32)
    degree = tl.load(CBLOCK_DEGREE + tile)
    for first_slot in range(0, degree, SLOTS):
        slot = first_slot + tl.arange(0, SLOTS)
        source = tl.load(CNEIGHBORS + slot[None, :] * CPADDED + rows[:, None], (slot < degree)[None, :], CN)
        source = tl.reshape(source, (BM * SLOTS,))  # row-major: node, then slot
        used = source < CN  # padded slots name a node past the end
        ha, hb = _encoder(_coarse_features(CSUM, COUNT, source, used, rms), W1, B1, W2, B2)
        ha, hb = _norm1(ha, hb, GAMMA, BETA, EPS)
        ma += tl.sum(tl.reshape(tl.where(used[:, None], ha, 0.0), (BM, SLOTS, 64)), 1)
        mb += tl.sum(tl.reshape(tl.where(used[:, None], hb, 0.0), (BM, SLOTS, 32)), 1)
    inverse = tl.load(CINV_DEGREE + rows, inside, 1.0)[:, None]
    ha, hb = _block(ma * inverse, mb * inverse, ra, rb, P, BP, W3, B3, W4, B4, EPS)
    direction = _head(ha, hb, D1, BD1, D2, BD2)
    dcol = tl.arange(0, 16)
    tl.store(CDIRECTION + rows[:, None] * 4 + dcol[None, :], direction, mask=inside[:, None] & (dcol < 4)[None, :])


@triton.jit
def fused_update(V, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, H0, P, BP, W3, B3, W4, B4, D1, BD1, D2, BD2, POOL, DIRECTION,
                 TILES, N, CT, CTILES, CN, CSUM, COUNT, CRANGE, GROUP_VERTICES, CNEIGHBORS, CBLOCK_DEGREE, CINV_DEGREE,
                 CW1, CB1, CW2, CB2, CGAMMA, CBETA, CP, CBP, CW3, CB3, CW4, CB4, CD1, CBD1, CD2, CBD2, CDIRECTION,
                 CPADDED, PADDED: tl.constexpr, BM: tl.constexpr, CBM: tl.constexpr, SLOTS: tl.constexpr,
                 EPS: tl.constexpr, ONE_GROUP: tl.constexpr, COARSE: tl.constexpr):
    """With COARSE the first CT programs are `_coarse_level`'s (tiles of CBM coarse nodes), the rest the fine
    level's, whose direction is then left before the tanh (fused_finish adds the coarse one first)."""
    pid = tl.program_id(0)
    if COARSE:
        if pid < CT:
            _coarse_level(CTILES, CN, CSUM, COUNT, CRANGE, GROUP_VERTICES, CNEIGHBORS, CBLOCK_DEGREE, CINV_DEGREE,
                          CW1, CB1, CW2, CB2, CGAMMA, CBETA, CP, CBP, CW3, CB3, CW4, CB4, CD1, CBD1, CD2, CBD2,
                          CDIRECTION, CPADDED, pid, CBM, SLOTS, EPS, ONE_GROUP)
        else:
            _update(V, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, H0, P, BP, W3, B3, W4, B4, D1, BD1, D2, BD2, POOL,
                    DIRECTION, TILES, N, pid - CT, PADDED, BM, EPS, ONE_GROUP, False)
    else:
        _update(V, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, H0, P, BP, W3, B3, W4, B4, D1, BD1, D2, BD2, POOL,
                DIRECTION, TILES, N, pid, PADDED, BM, EPS, ONE_GROUP, True)


@triton.jit
def fused_finish(POOL, DIRECTION, LS, S1, BS1, S2, BS2, UPDATE, LS_NEW, PEAK, TILES, N, PROLONG_NODE,
                 PROLONG_WEIGHT, PROLONG_DEGREE, CDIRECTION, SENTINEL, PADDED, STAT, PART_GROUP, ROWS: tl.constexpr,
                 ONE_GROUP: tl.constexpr, PROLONG: tl.constexpr, PARTS: tl.constexpr, RAISE: tl.constexpr,
                 GATE: tl.constexpr, LIVE: tl.constexpr):
    """With PROLONG, DIRECTION is the fine head's output before the tanh, and the coarse one's (CDIRECTION)
    is added through the prolongation table first. With RAISE > 0 the controller's raise of the step scale is
    replaced by the secant's (`network.secant_raise`), from the sums fused_reduce left in STAT."""
    pid = tl.program_id(0)
    start, end, group, size, first = _tile(TILES, pid, N, ROWS, ONE_GROUP)
    k = tl.arange(0, 128)
    pooled = tl.load(POOL + group * 128 + k).to(tl.float32) * (1.0 / POOL_SCALE) / size
    y = _silu(tl.sum(pooled[:, None] * tl.load(S1 + k[:, None] * 128 + k[None, :]), 0) + tl.load(BS1 + k))
    col = tl.arange(0, 4)
    z = tl.sum(y[:, None] * tl.load(S2 + k[:, None] * 4 + col[None, :]), 0) + tl.load(BS2 + col)
    previous = tl.load(LS + 3 * group + col, col < 3, 0.0)
    controller = 2.0 * libdevice.tanh(z * 0.5) - 1.0
    log_scale = previous + controller
    if RAISE > 0:
        part = tl.arange(0, PARTS)
        mine = tl.load(PART_GROUP + part) == group
        slope = tl.sum(tl.load(STAT + 3 * PARTS + part, mine, 0.0), 0)
        change = tl.sum(tl.load(STAT + 4 * PARTS + part, mine, 0.0), 0)
        measured = (slope < 0) & (change > 0)
        secant = tl.minimum(tl.log(tl.where(measured, -slope / change, 1.0)), RAISE)
        asks = tl.min(tl.where(col < 3, controller, 1.0e30), 0) >= GATE
        raised = asks & (secant > controller) & (col < 3)
        lowest = tl.min(tl.where(raised & (previous >= LIVE), previous, 1.0e30), 0)
        base = tl.where((previous < LIVE) & (lowest < 1.0e29), lowest, previous)
        log_scale = tl.where(raised, base + secant, log_scale)
    log_scale = tl.maximum(log_scale, MIN_LOG_SCALE)
    if first != 0:
        tl.store(LS_NEW + 3 * group + col, log_scale, col < 3)
    rows = start + tl.arange(0, ROWS)
    mask = (rows < end)[:, None] & (col < 3)[None, :]
    direction = tl.load(DIRECTION + rows[:, None] * 4 + col[None, :], mask, 0.0)
    if PROLONG:
        inside = rows < end
        for slot in range(PROLONG_DEGREE):
            node = tl.load(PROLONG_NODE + slot * PADDED + rows, inside, SENTINEL)
            weight = tl.load(PROLONG_WEIGHT + slot * PADDED + rows, inside, 0.0)
            direction += weight[:, None] * tl.load(CDIRECTION + node[:, None] * 4 + col[None, :])
        direction = libdevice.tanh(direction)
    update = tl.exp(log_scale)[None, :] * direction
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


def _pack_level(level, device):
    """Weights of a level (the network, or its `CoarseLevel`) as fused_encode and fused_update take them:
    (W1, B1, W2, B2, GAMMA, BETA), (P, BP, W3, B3, W4, B4, D1, BD1, D2, BD2); norm2 and output_norm folded in."""
    encoder, block, out_norm, direction = level.input_encoder, level.blocks[0], level.output_norm, level.direction_head
    encode = (_pack_weight(encoder[0], device, rows=16), _pack_bias(encoder[0], device),
              _pack_weight(encoder[2], device), _pack_bias(encoder[2], device),
              block.norm1.weight.detach().float().clone(), block.norm1.bias.detach().float().clone())
    update = (_pack_weight(block.projection, device), _pack_bias(block.projection, device),
              _pack_weight(block.mlp[0], device, scale=block.norm2.weight),
              _pack_bias(block.mlp[0], device, norm=block.norm2),
              _pack_weight(block.mlp[2], device), _pack_bias(block.mlp[2], device),
              _pack_weight(direction[0], device, scale=out_norm.weight),
              _pack_bias(direction[0], device, norm=out_norm),
              _pack_weight(direction[2], device, columns=16), _pack_bias(direction[2], device, size=16))
    return encode, update


def _tiles(bounds, size, device):
    """Cut every group's vertex range into tiles of at most `size` vertices: (tiles, 5) int32 rows of
    (first vertex, end vertex, group, group size, 1 if the group's first tile). One kernel program per tile."""
    rows = [(first, min(first + size, end), group, end - start, int(first == start))
            for group, (start, end) in enumerate(bounds) for first in range(start, end, size)]
    return torch.tensor(rows, dtype=torch.int32, device=device)


def _neighbor_table(graphs, bounds, tiles, padded, device):
    """Coalesced SoA neighbor table (degree, padded) of the graphs put side by side at `bounds` (padded slots
    point at row `padded`, a zero row of V), each tile's largest degree (to skip padded slots), 1 / degree."""
    nodes = bounds[-1][1]
    counts = torch.cat([graph.row_ptr[1:] - graph.row_ptr[:-1] for graph in graphs])
    degree = max(int(counts.max()), 1)
    neighbors = torch.full((degree, padded), padded, dtype=torch.int32, device=device)
    rows = torch.repeat_interleave(torch.arange(nodes, device=device), counts)
    first_slot = torch.cumsum(counts, 0) - counts
    slots = torch.arange(len(rows), device=device) - first_slot[rows]
    neighbors[slots, rows] = torch.cat(
        [graph.neighbors.to(torch.int32) + start for graph, (start, _) in zip(graphs, bounds)])
    block_degree = torch.stack(
        [counts[first:end].max() for first, end in tiles[:, :2].tolist()]).to(torch.int32).clamp_min(1)
    inverse_degree = torch.ones(padded, device=device)
    inverse_degree[:nodes] = 1 / counts.clamp_min(1)
    return neighbors, block_degree, inverse_degree


def _prolongation(graph, smooth):
    """The map from coarse node outputs to vertices of `CoarseLevel.forward` (each vertex takes its cluster's,
    then `smooth` times the mean over its neighbors), as a coalesced sparse (vertices, coarse nodes) float64."""
    vertices, device = len(graph.row_ptr) - 1, graph.row_ptr.device
    counts = graph.row_ptr[1:] - graph.row_ptr[:-1]
    rows = torch.repeat_interleave(torch.arange(vertices, device=device), counts)
    mean = torch.sparse_coo_tensor(torch.stack((rows, graph.neighbors)), 1 / counts.double()[rows],
                                   (vertices, vertices), check_invariants=False)
    nodes = len(graph.coarse.row_ptr) - 1
    operator = torch.sparse_coo_tensor(
        torch.stack((torch.arange(vertices, device=device), graph.cluster)),
        torch.ones(vertices, dtype=torch.float64, device=device), (vertices, nodes), check_invariants=False)
    for _ in range(smooth):
        operator = torch.sparse.mm(mean, operator)
    return operator.coalesce()


class FusedOptimizer:
    """Fused FP16 Triton inference kernel for LearnedOptimizer(width=96, depth=1), with or without a coarse level.

    `bounds` are the contiguous vertex ranges [(start, end), ...] of the optimizer groups, which together cover all
    vertices, and `graphs` their MeshGraphs in local indices (with their coarse nodes if the network has a coarse
    level). Each group gets its own gradient normalisation and step scale (`history.log_scale` is (1, groups, 3))
    and coarse level: the same as solving the groups as a batch of separate graphs, which is what the network was
    trained on, so a stiff, heavy body does not drown out a light one."""

    @staticmethod
    def supports(network) -> bool:
        return network.width == WIDTH and network.depth == 1 and len(coarse_spacings(network.coarse)) < 2

    def __init__(self, network, graphs, bounds, scale_raise=0.0):
        """`scale_raise`: `solver.scale_raise` (see `network.secant_raise`); 0 = the network as trained."""
        device = graphs[0].row_ptr.device
        self.scale_raise = float(scale_raise)
        if not self.supports(network):
            raise ValueError("fused inference requires width=96, depth=1 and at most one coarse level")
        vertices = bounds[-1][1]
        largest = max(end - start for start, end in bounds)
        block, warps = (32, 2) if largest < 12000 else (64, 4)
        self.groups = len(bounds)
        self.vertices = vertices
        self.warps = warps
        padded = vertices + block  # a group's last tile reads (and drops) up to a block past the group's end

        self.eps = network.blocks[0].norm1.eps
        self.encode_weights, self.update_weights = _pack_level(network, device)
        scale, out_norm = network.scale_head, network.output_norm
        self.s1 = _pack_weight(scale[0], device, columns=128, rows=128, scale=out_norm.weight, out_dtype=torch.float32)
        self.bs1 = _pack_bias(scale[0], device, size=128, norm=out_norm)
        self.s2 = _pack_weight(scale[2], device, columns=4, rows=128, out_dtype=torch.float32)
        self.bs2 = _pack_bias(scale[2], device, size=4)

        self.padded = padded
        self.blocks = _tiles(bounds, block, device)
        self.block = block
        self.neighbors, self.block_degree, self.inverse_degree = _neighbor_table(
            graphs, bounds, self.blocks, padded, device)

        self.stat_rows = max(64, triton.next_power_of_2(triton.cdiv(largest, 256)))
        self.parts = _tiles(bounds, self.stat_rows, device)
        self.parts_padded = triton.next_power_of_2(len(self.parts))
        self.part_group = torch.full((self.parts_padded,), -1, dtype=torch.int32, device=device)
        self.part_group[:len(self.parts)] = self.parts[:, 2]
        self.chunks = _tiles(bounds, 512, device)
        # Left by a call for the solver's convergence check: per part of `parts`, the gradient's largest component
        # (`stat`'s first `parts_padded` entries) and its squares summed in units of that (the next); and
        # `update_peak`, the largest update component per chunk of `chunks`. Then in `stat`: free vertices, and
        # the two sums of the secant along the last move (`fused_reduce`).
        self.stat = torch.zeros(5 * self.parts_padded, device=device)
        self.update_peak = torch.zeros(len(self.chunks), device=device)
        self.h0 = torch.zeros(padded, WIDTH, dtype=torch.float16, device=device)
        # Extra zero row at index `padded` acts as a sentinel for padded neighbor slots.
        self.v = torch.zeros(padded + 1, WIDTH, dtype=torch.float16, device=device)
        self.pool = torch.zeros(128 * self.groups, dtype=torch.int64, device=device)
        self.direction = torch.zeros(padded, 4, device=device)

        self.coarse = bool(network.coarse)
        if not self.coarse:  # placeholders for the coarse arguments the kernels compile out
            self.cn, self.ctiles, self.csum, self.cluster, self.count = 0, self.blocks, self.pool, self.blocks, self.stat
            self.crange, self.group_vertices, self.cneighbors = self.blocks, self.stat, self.blocks
            self.cblock_degree, self.cinverse_degree, self.zero = self.blocks, self.stat, 1
            self.coarse_encode_weights, self.coarse_update_weights = self.encode_weights, self.update_weights
            self.prolong_node, self.prolong_weight, self.prolong_degree = self.blocks, self.stat, 0
            self.cdirection, self.cpadded, self.cblock = self.direction, 0, 16
            return
        if any(graph.cluster is None for graph in graphs):
            raise ValueError("a network with a coarse level needs graphs with coarse nodes (MeshGraph.build(coarse=))")
        level = network.coarse_level
        self.coarse_encode_weights, self.coarse_update_weights = _pack_level(level, device)
        sizes = [len(graph.coarse.row_ptr) - 1 for graph in graphs]
        ends = torch.tensor(sizes).cumsum(0).tolist()
        cbounds = list(zip([0] + ends[:-1], ends))
        self.cn = ends[-1]
        # Few coarse programs, so their latency is one program's: 16 nodes each (as a launch of its own the
        # coarse level took 14-16 us at 16 nodes per program, 19.5 at 32; sphere, crumple, 2-4 warps).
        self.cblock = 16
        self.cpadded = self.cn + self.cblock
        self.ctiles = _tiles(cbounds, self.cblock, device)
        self.cneighbors, self.cblock_degree, self.cinverse_degree = _neighbor_table(
            [graph.coarse for graph in graphs], cbounds, self.ctiles, self.cpadded, device)
        self.crange = torch.tensor(cbounds, dtype=torch.int32, device=device).flatten()
        self.group_vertices = torch.tensor([end - start for start, end in bounds], dtype=torch.float32, device=device)
        self.cluster = torch.cat([graph.cluster + first for graph, (first, _) in zip(graphs, cbounds)]).to(torch.int32)
        self.count = torch.bincount(self.cluster, minlength=self.cn).float()
        self.csum = torch.zeros(self.cn, 16, dtype=torch.int64, device=device)  # fixed point, as `pool`
        self.zero = triton.next_power_of_2(triton.cdiv(self.csum.numel(), len(self.parts)))
        self.cdirection = torch.zeros(self.cpadded + 1, 4, device=device)  # row `cpadded` stays zero
        # Per vertex up to `prolong_degree` (coarse node, weight) pairs; padded slots name row `cpadded`, weight 0.
        operators = [_prolongation(graph, level.smooth) for graph in graphs]
        per_row = torch.cat([torch.bincount(op.indices()[0], minlength=op.shape[0]) for op in operators])
        self.prolong_degree = int(per_row.max())
        self.prolong_node = torch.full((self.prolong_degree, padded), self.cpadded, dtype=torch.int32, device=device)
        self.prolong_weight = torch.zeros(self.prolong_degree, padded, device=device)
        rows = torch.cat([op.indices()[0] + start for op, (start, _) in zip(operators, bounds)])
        slots = torch.arange(len(rows), device=device) - (torch.cumsum(per_row, 0) - per_row)[rows]
        self.prolong_node[slots, rows] = torch.cat(
            [op.indices()[1] + first for op, (first, _) in zip(operators, cbounds)]).to(torch.int32)
        self.prolong_weight[slots, rows] = torch.cat([op.values() for op in operators]).float()

    def __call__(self, *, gradient, history, pinned, graph):
        if gradient.shape[0] != 1:
            raise ValueError(f"fused inference requires batch size 1, got {gradient.shape[0]}")
        raw, update, log_scale = torch.empty_like(gradient), torch.empty_like(gradient), torch.empty_like(history.log_scale)
        pinned_u8 = pinned.view(torch.uint8)
        n, one, coarse = self.vertices, self.groups == 1, self.coarse
        ct = len(self.ctiles) if coarse else 0
        fused_reduce[(len(self.parts),)](
            gradient, pinned_u8, raw, history.last_gradient, history.last_update, self.stat, self.pool, self.parts, n,
            self.groups, self.csum, self.csum.numel() if coarse else 0, self.parts_padded, self.stat_rows, one, coarse,
            self.zero, self.scale_raise > 0, num_warps=4)
        fused_encode[(len(self.blocks),)](
            raw, history.last_gradient, history.last_update, history.log_scale, pinned_u8, self.stat, self.part_group,
            self.blocks, *self.encode_weights, self.h0, self.v, n, self.cluster, self.csum,
            self.parts_padded, self.block, self.eps, one, coarse, num_warps=self.warps, num_stages=1)
        fused_update[(ct + len(self.blocks),)](
            self.v, self.neighbors, self.block_degree, self.inverse_degree, self.h0, *self.update_weights,
            self.pool, self.direction, self.blocks, n, ct, self.ctiles, self.cn, self.csum, self.count, self.crange,
            self.group_vertices, self.cneighbors, self.cblock_degree, self.cinverse_degree,
            *self.coarse_encode_weights, *self.coarse_update_weights, self.cdirection, self.cpadded,
            self.padded, self.block, self.cblock, SLOTS, self.eps, one, coarse,
            num_warps=4 if coarse else self.warps, num_stages=1)
        fused_finish[(len(self.chunks),)](
            self.pool, self.direction, history.log_scale, self.s1, self.bs1, self.s2, self.bs2,
            update, log_scale, self.update_peak, self.chunks, n, self.prolong_node, self.prolong_weight,
            self.prolong_degree, self.cdirection, self.cpadded, self.padded, self.stat, self.part_group, 512, one,
            coarse, self.parts_padded, self.scale_raise, RAISE_GATE, RAISE_LIVE, num_warps=4)
        return update, History(raw, update, log_scale)
