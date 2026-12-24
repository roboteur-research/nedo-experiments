from dataclasses import dataclass
import math

import torch
from torch import nn

from ..state import History

MIN_LOG_SCALE = -20.0
RAISE_GATE = 0.9  # `secant_raise` acts when the scale controller asks for at least this much of its +1 on every axis
RAISE_LIVE = -16.0  # log scale below which an axis' moves are float32 rounding of positions (spacing 1.2e-7 m at 1 m)


def soft_clip(value: torch.Tensor) -> torch.Tensor:
    return 10.0 * torch.tanh(value / 10.0)


def free_rms(value: torch.Tensor, pinned: torch.Tensor) -> torch.Tensor:
    peak = value.abs().amax(dim=(1, 2), keepdim=True)
    scaled = value / torch.where(peak > 0, peak, torch.ones_like(peak))
    count = ((~pinned).sum() * value.shape[-1]).clamp_min(1)
    mean_square = scaled.square().sum(dim=(1, 2), keepdim=True) / count
    tiny = torch.finfo(value.dtype).tiny
    return (peak * mean_square.clamp_min(tiny).sqrt()).clamp_min(tiny)


def feature_channels(raw_gradient, history, mask, gradient_rms, update_scale):
    return torch.cat((
        soft_clip(raw_gradient / gradient_rms),
        soft_clip(history.last_gradient.masked_fill(mask, 0) / gradient_rms),
        soft_clip(history.last_update.masked_fill(mask, 0) / update_scale),
    ), dim=-1)


def node_features(
    *, gradient: torch.Tensor, history: History, pinned: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    mask = pinned[None, :, None]
    raw_gradient = gradient.detach().masked_fill(mask, 0)
    gradient_rms = free_rms(raw_gradient, pinned)
    tiny = torch.finfo(history.last_update.dtype).tiny
    update_scale = history.log_scale.exp().clamp_min(tiny)
    return feature_channels(raw_gradient, history, mask, gradient_rms, update_scale), raw_gradient


def secant_raise(log_scale, controller, raw_gradient, history, mask, cap):
    """The log step scale (batch, 1, 3) after the controller's answer, with its raise opened up; inference only
    (`solver.scale_raise` = `cap`, in e-folds per iteration). The controller can raise the log scale by at most 1
    per iteration, so after rest a new load costs an iteration per e-fold the scale has sunk. The last move u
    (the network's update as the solver accepted it) took the energy's slope along itself from s = g_last . u to
    g . u, both known here; for a quadratic the minimum along u is at s / (s - g . u) times the move, i.e. the
    scale was that factor too small. When the controller asks for at least RAISE_GATE on every axis (the factor is
    of the whole move, so it is no measure for one axis alone) and the log of that factor (at most `cap`) is more
    than it asks for, the raise is that log. An axis below RAISE_LIVE then starts from the lowest axis that is
    not: its moves were rounding, so its scale says nothing, and left alone it stays e-folds behind the others
    (the controller sees pooled features, not which axis lags). The controller's vote is what keeps rest alone:
    there the slopes are float noise and it does not ask for its +1. Across a step boundary the two gradients
    belong to different steps; the new step's is then far larger (no raise) or, at rest, as much noise as within
    a step."""
    move = history.last_update.masked_fill(mask, 0)
    last = history.last_gradient.masked_fill(mask, 0)
    slope = (last * move).sum(dim=(1, 2), keepdim=True)
    change = ((raw_gradient - last) * move).sum(dim=(1, 2), keepdim=True)
    measured = (slope < 0) & (change > 0)
    secant = torch.where(measured, -slope / change, 1.0).log().clamp_max(cap).to(log_scale.dtype)
    before = history.log_scale
    raised = (controller >= RAISE_GATE).all(dim=-1, keepdim=True) & (secant > controller)
    lowest = before.masked_fill(~raised | (before < RAISE_LIVE), torch.inf).amin(dim=-1, keepdim=True)
    start = torch.where((before < RAISE_LIVE) & lowest.isfinite(), lowest, before)
    return torch.where(raised, start + secant, log_scale)


def packed_node_features(*, gradient, history, pinned, lengths, node_ids):
    mask = pinned[:, None]
    raw_gradient = gradient.detach().masked_fill(mask, 0)
    tiny = torch.finfo(raw_gradient.dtype).tiny
    peak = torch.segment_reduce(raw_gradient.abs().amax(-1), "max", lengths=lengths, unsafe=True)
    scaled = raw_gradient / torch.where(peak > 0, peak, 1.0)[node_ids, None]
    free_count = torch.segment_reduce((~pinned).to(raw_gradient.dtype), "sum", lengths=lengths, unsafe=True)
    count = (free_count * 3).clamp_min(1)
    mean_square = torch.segment_reduce(scaled.square().sum(-1), "sum", lengths=lengths, unsafe=True) / count
    gradient_rms = (peak * mean_square.clamp_min(tiny).sqrt()).clamp_min(tiny)[node_ids, None]
    update_scale = history.log_scale.exp().clamp_min(tiny).squeeze(1)[node_ids]
    return feature_channels(raw_gradient, history, mask, gradient_rms, update_scale), raw_gradient


def coarse_spacings(coarse) -> list[int]:
    """`network.coarse` as the list of its levels' spacings: 0 = none, N = one level, [N, M, ...] = a hierarchy."""
    return list(coarse) if isinstance(coarse, (list, tuple)) else [coarse] if coarse else []


def clusters(edges: torch.Tensor, vertices: int, spacing: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Coarse nodes of a mesh graph, for any mesh: seeds at least `spacing` edges apart (greedy, in vertex order),
    every vertex joined to its nearest seed (so a connected part always has a node of its own, and has exactly one
    if `spacing` exceeds its diameter). Returns the coarse node of every vertex and the directed edges between
    coarse nodes whose vertices share an edge (with loops, as `edges` has them)."""
    adjacency = [[] for _ in range(vertices)]
    for source, destination in edges.T.tolist():
        adjacency[destination].append(source)
    seeds, taken, reached = [], [False] * vertices, [-1] * vertices
    for vertex in range(vertices):
        if taken[vertex]:
            continue
        seeds.append(vertex)
        frontier, reached[vertex] = [vertex], vertex
        for _ in range(spacing):  # everything closer than `spacing` edges can no longer be a seed
            following = []
            for v in frontier:
                taken[v] = True
                for w in adjacency[v]:
                    if reached[w] != vertex:
                        reached[w] = vertex
                        following.append(w)
            frontier = following
            if not frontier:
                break
    owner = [-1] * vertices
    for node, seed in enumerate(seeds):
        owner[seed] = node
    frontier = seeds
    while frontier:
        following = []
        for v in frontier:
            for w in adjacency[v]:
                if owner[w] < 0:
                    owner[w] = owner[v]
                    following.append(w)
        frontier = following
    owner = torch.tensor(owner, device=edges.device)
    return owner, torch.unique(owner[edges], dim=1)


@dataclass(frozen=True)
class MeshGraph:
    neighbors: torch.Tensor
    row_ptr: torch.Tensor
    # For a network with coarse levels (`LearnedOptimizer.coarse`): every vertex's coarse node, and their graph,
    # which has the next level's in turn.
    cluster: torch.Tensor | None = None
    coarse: "MeshGraph | None" = None

    @classmethod
    def build(cls, edges: torch.Tensor, vertices: int, coarse=0) -> "MeshGraph":
        """`coarse` > 0: with the coarse nodes of `clusters` at that spacing; a list of spacings: a hierarchy, each
        level's nodes clustered at its spacing in edges of the level below."""
        sources, destinations = edges
        neighbors = sources[destinations.argsort(stable=True)]
        counts = torch.bincount(destinations, minlength=vertices)
        row_ptr = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        spacings = coarse_spacings(coarse)
        if not spacings:
            return cls(neighbors, row_ptr)
        cluster, coarse_edges = clusters(edges, vertices, spacings[0])
        return cls(neighbors, row_ptr, cluster, cls.build(coarse_edges, int(cluster.max()) + 1, spacings[1:]))

    def neighbor_mean(self, values):
        mean = torch.nn.functional.embedding_bag(
            self.neighbors, values.flatten(1).float(), self.row_ptr,
            mode="mean", include_last_offset=True)
        return mean.to(values.dtype).reshape_as(values)


class NormalizeBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value: torch.Tensor) -> torch.Tensor:
        return value

    @staticmethod
    def backward(ctx, gradient: torch.Tensor) -> tuple[torch.Tensor]:
        dims = tuple(range(1, gradient.ndim))
        peak = gradient.abs().amax(dim=dims, keepdim=True)
        scaled = gradient / torch.where(peak > 0, peak, torch.ones_like(peak))
        norm = scaled.square().sum(dim=dims, keepdim=True).sqrt()
        return (scaled / torch.where(norm > 0, norm, torch.ones_like(norm)),)


class NormalizePackedBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, lengths, node_ids):
        ctx.save_for_backward(lengths, node_ids)
        return value

    @staticmethod
    def backward(ctx, gradient):
        lengths, node_ids = ctx.saved_tensors
        peak = torch.segment_reduce(gradient.abs().amax(-1), "max", lengths=lengths, unsafe=True)
        scaled = gradient / torch.where(peak > 0, peak, 1.0)[node_ids, None]
        norm = torch.segment_reduce(scaled.square().sum(-1), "sum", lengths=lengths, unsafe=True).sqrt()
        return scaled / torch.where(norm > 0, norm, 1.0)[node_ids, None], None, None


class MeanGraphBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.projection = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x: torch.Tensor, graph: MeshGraph) -> torch.Tensor:
        mean = graph.neighbor_mean(self.norm1(x))
        x = x + self.projection(mean)
        return x + self.mlp(self.norm2(x))


class CoarseLevel(nn.Module):
    """The optimizer once more, on the coarse nodes of a `MeshGraph`: a coarse node sees the mean of its vertices'
    features (the gradients in units of their rms over the coarse nodes), neighbors are the adjacent coarse nodes.
    Its output goes back to the node's vertices, is smoothed over the mesh (`smooth` neighbor means: a field that
    jumps between clusters costs membrane energy) and is added to the fine level's direction before the tanh:
    the update stays within the step scale, which is what the scale controller steers by (a correction on top
    of the bounded direction made it collapse the scale). The output layer starts at zero: no correction.

    `spacings`: this level's node spacing and those of the levels above it, each a `CoarseLevel` of the one
    below (`coarse_level`), to which this level's nodes are the vertices: it sees the mean of their (pooled)
    features, and its correction, smoothed over this level's graph, is added to this level's output per node
    before that goes down. So the coarsest correction reaches the vertices through every level's interpolation,
    as in a multigrid V-cycle, and all smoothing above the first level is on coarse graphs."""

    def __init__(self, width: int, depth: int, spacings: list[int]):
        super().__init__()
        self.smooth = min(spacings[0] // 2, 4)
        if len(spacings) > 1:
            self.coarse_level = CoarseLevel(width, depth, spacings[1:])
        self.input_encoder = nn.Sequential(nn.Linear(9, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(MeanGraphBlock(width) for _ in range(depth))
        self.output_norm = nn.LayerNorm(width)
        self.direction_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))
        nn.init.zeros_(self.direction_head[-1].weight)
        nn.init.zeros_(self.direction_head[-1].bias)

    def forward(self, features, graph: MeshGraph, lengths, node_ids):
        """features (N, 9) of the vertices of several meshes back to back: `lengths` vertices each, mesh
        `node_ids` of every vertex. Returns the vertices' correction (N, 3)."""
        cluster, nodes = graph.cluster, len(graph.coarse.row_ptr) - 1
        count = features.new_zeros(nodes).index_add(0, cluster, features.new_ones(len(cluster)))
        pooled = features.new_zeros(nodes, 9).index_add(0, cluster, features) / count.clamp_min(1)[:, None]
        tiny = torch.finfo(features.dtype).tiny
        square = torch.segment_reduce(pooled[cluster, :3].square().sum(-1), "sum", lengths=lengths, unsafe=True)
        rms = (square / (3 * lengths).clamp_min(1)).clamp_min(tiny).sqrt()
        # Of each coarse node; one without vertices (only in a training bucket's padding) is the last mesh's, as
        # the padding is: the level above needs every mesh's nodes back to back.
        mesh = node_ids.new_full((nodes,), len(lengths) - 1).scatter(0, cluster, node_ids)
        hidden = self.input_encoder(torch.cat((soft_clip(pooled[:, :6] / rms[mesh, None]), pooled[:, 6:]), dim=-1))
        for block in self.blocks:
            hidden = block(hidden, graph.coarse)
        correction = self.direction_head(self.output_norm(hidden))
        if hasattr(self, "coarse_level"):
            sizes = lengths.new_zeros(len(lengths)).index_add(0, mesh, torch.ones_like(mesh))
            correction = correction + self.coarse_level(pooled, graph.coarse, sizes, mesh)
        correction = correction[cluster]
        for _ in range(self.smooth):
            correction = graph.neighbor_mean(correction)
        return correction


class LearnedOptimizer(nn.Module):
    """Graph neural optimizer predicting per-vertex updates and adaptive log step scales."""

    def __init__(self, width: int = 96, depth: int = 1, initial_scale: float = 1e-4, coarse=0):
        super().__init__()
        self.width = width
        self.depth = depth
        self.initial_scale = initial_scale
        self.coarse = coarse
        if coarse:
            self.coarse_level = CoarseLevel(width, depth, coarse_spacings(coarse))
        self.input_encoder = nn.Sequential(nn.Linear(9, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(MeanGraphBlock(width) for _ in range(depth))
        self.output_norm = nn.LayerNorm(width)
        self.direction_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))
        self.scale_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))
        nn.init.zeros_(self.direction_head[-1].weight)
        nn.init.zeros_(self.direction_head[-1].bias)
        nn.init.zeros_(self.scale_head[-1].weight)
        nn.init.constant_(self.scale_head[-1].bias, math.log(3.0))

    def forward(
        self, *, gradient: torch.Tensor, history: History,
        pinned: torch.Tensor, graph: MeshGraph, scale_raise: float = 0.0,
    ) -> tuple[torch.Tensor, History]:
        """`scale_raise` > 0: `secant_raise` (inference)."""
        batch, vertices, _ = gradient.shape
        features, raw_gradient = node_features(gradient=gradient, history=history, pinned=pinned)
        hidden, direction = self.encode(  # one mesh
            features.flatten(0, 1), graph, pinned.new_full((1,), vertices, dtype=torch.long),
            pinned.new_zeros(vertices, dtype=torch.long))
        hidden = hidden.reshape(batch, vertices, *hidden.shape[1:])
        direction = NormalizeBackward.apply(direction.reshape(batch, vertices, 3))
        controller = self.scale_controller(hidden.mean(dim=1, keepdim=True))
        log_scale = history.log_scale + NormalizeBackward.apply(controller).to(history.log_scale.dtype)
        if scale_raise:
            log_scale = secant_raise(log_scale, controller, raw_gradient, history, pinned[None, :, None], scale_raise)
        log_scale = log_scale.clamp_min(MIN_LOG_SCALE)
        update = log_scale.exp() * direction
        return update, History(raw_gradient, update, log_scale)

    def forward_packed(self, features, graph, previous_log_scale, lengths, node_ids):
        hidden, direction = self.encode(features, graph, lengths, node_ids)
        direction = NormalizePackedBackward.apply(direction, lengths, node_ids)
        pooled = hidden.new_zeros(lengths.shape[0], hidden.shape[1]).index_add(0, node_ids, hidden)
        pooled = pooled / lengths.clamp_min(1)[:, None]
        controller = NormalizeBackward.apply(self.scale_controller(pooled[:, None]))
        log_scale = (previous_log_scale + controller.to(previous_log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
        return log_scale.exp().squeeze(1)[node_ids] * direction, log_scale

    def encode(self, features, graph: MeshGraph, lengths, node_ids) -> tuple[torch.Tensor, torch.Tensor]:
        """`lengths`, `node_ids`: the meshes the vertices belong to, as in `CoarseLevel.forward`."""
        features = features.to(self.input_encoder[0].weight.dtype)
        hidden = self.input_encoder(features)
        for block in self.blocks:
            hidden = block(hidden, graph)
        normalized = self.output_norm(hidden)
        direction = self.direction_head(normalized)
        if self.coarse:
            direction = direction + self.coarse_level(features, graph, lengths, node_ids)
        return normalized, torch.tanh(direction)

    def initial_history(self, positions):
        return History.zeros(positions, self.initial_scale)

    def scale_controller(self, features):
        return 2.0 * torch.tanh(self.scale_head(features) / 2.0) - 1.0


def forward_packed(network: LearnedOptimizer, features, graph, previous_log_scale, lengths, node_ids):
    return network.forward_packed(features, graph, previous_log_scale, lengths, node_ids)
