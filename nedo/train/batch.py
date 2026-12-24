from dataclasses import dataclass
import itertools
import math
from types import SimpleNamespace

import torch
from torch.autograd.function import once_differentiable
import warp as wp

from ..collision.body import (BARRIER_GAP, PAIR_MARGIN, BodyShape, allocate_contact_outputs, contact_point,
                              held_backward, hold_outside_planes, pair_plane_struct, query_components, release_held,
                              swept_plane)
from ..collision.dat import DAT
from ..energy.kernels import EnergyTrajectory, trajectory_energy, trajectory_gradient, trajectory_total_energy
from ..energy.physical import EnergyTerms, set_trajectory_state
from ..nn.network import MeshGraph, coarse_spacings, forward_packed, packed_node_features
from ..solver.solver import StepResult
from ..state import BodyContact, ContactPairs, ContactSnapshot, History
from ..warp_utils import KernelLauncher, exclusive_stream, from_torch, no_gc, warp_stream


# The options of the inference modules (collision/body.py, energy/kernels.py): the same rounding, so training's
# planes and energy gradients are inference's (upstream turned fuse_fp off here; near-parallel edge pairs and
# equidistant collider faces then got other weights and planes, at the 1e-3 level of a move).
wp.set_module_options({"enable_backward": False})

_TOTAL_ENERGY_BINS = 256
_MAX_STATIC_BUCKETS = 16


@dataclass
class EpisodeCache:
    """Transient per-frame Warp trajectory template and reusable per-step gradient cache."""

    trajectory_ct: object = None
    bins: int = 0
    pair_count: int = 0
    refs: object = None
    grad: torch.Tensor | None = None
    grad_key: tuple[float, float] | None = None
    pending_grad: tuple[tuple[float, float], torch.Tensor] | None = None
    # `train.dat`: contact work queued on the GPU whose host side waits for the episode's next iteration (`settle`):
    # ("contacts", row, reference, collect) a re-detection (`_Dat.refresh`), or ("walk", row, reference, collect,
    # flags, target) a walk to the start guess after its first projection and the detection ahead of it (`_walk`);
    # `collect` is `detect_batch`'s, `flags` the projection's refresh flags (`read_later`).
    pending: tuple | None = None

    def commit_gradient(self):
        if self.pending_grad is not None:
            self.grad_key, self.grad = self.pending_grad
            self.pending_grad = None

    def clear_gradient(self):
        self.grad = None
        self.grad_key = None
        self.pending_grad = None


@wp.kernel
def _physical_energy_batch(trajectories: wp.array[EnergyTrajectory]):
    row, index = wp.tid()
    t = trajectories[row]
    if index < t.count:
        trajectory_energy(index, t, True)


@wp.kernel
def _physical_gradient_batch(trajectories: wp.array[EnergyTrajectory]):
    row, index = wp.tid()
    t = trajectories[row]
    if index < t.count:
        trajectory_gradient(index, t)


@wp.kernel
def _physical_total_energy_batch(trajectories: wp.array[EnergyTrajectory]):
    row, index = wp.tid()
    t = trajectories[row]
    if index < t.count:
        trajectory_total_energy(index, t)


class _TotalEnergy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, candidate, total, summed_gradient, node_ids):
        ctx.save_for_backward(summed_gradient, node_ids)
        return total

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        summed_gradient, node_ids = ctx.saved_tensors
        return grad_output[node_ids, None] * summed_gradient, None, None, None


class _TrajectoryBatchBuffer:
    """Ring buffer of pinned host + device EnergyTrajectory arrays to avoid per-step alloc/ctypes churn."""

    def __init__(self, slots: int = 4):
        self._slots = slots
        self._cursor = 0
        self._capacity = 0
        self._device = None
        self._ring = []

    def _ensure(self, count: int, device: torch.device):
        if count <= self._capacity and device == self._device:
            return
        self._capacity = max(count, self._capacity * 2, 8)
        self._device = device
        c_type = EnergyTrajectory.ctype
        dev_str = str(device)
        self._ring = []
        for _ in range(self._slots):
            host = wp.empty(self._capacity, dtype=EnergyTrajectory, device="cpu", pinned=device.type == "cuda")
            dev = wp.empty(self._capacity, dtype=EnergyTrajectory, device=dev_str)
            buf = (c_type * self._capacity).from_address(host.ptr)
            self._ring.append((host, dev, buf))

    def upload(self, device: torch.device, ctype_list) -> wp.array:
        n = len(ctype_list)
        self._ensure(n, device)
        host, dev, buf = self._ring[self._cursor]
        self._cursor = (self._cursor + 1) % self._slots
        for i, ct in enumerate(ctype_list):
            buf[i] = ct
        wp.copy(dev, host, count=n)
        return dev


_TRAJECTORY_BUFFER = _TrajectoryBatchBuffer()


def _patch_vec3_1d(arr, ptr: int, n: int):
    arr.data = ptr
    arr.grad = 0
    arr.shape[0] = n
    arr.strides[0] = 12
    arr.ndim = 1


def _patch_f32_2d(arr, ptr: int, rows: int, cols: int):
    arr.data = ptr
    arr.grad = 0
    arr.shape[0] = rows
    arr.shape[1] = cols
    arr.strides[0] = cols * 4
    arr.strides[1] = 4
    arr.ndim = 2


def cache_episode_trajectory(episode):
    """Build and cache the static per-frame EnergyTrajectory ctypes template on an episode."""
    cache = getattr(episode, "_cache", None)
    if cache is None:
        return
    state = episode.state
    inertial = state.inertial.contiguous()
    current = state.positions.contiguous()
    trajectory = episode.solver.energy.build_trajectory(
        state.body_contact, state.collision_snapshot.contacts, 0.0, 0.0)
    trajectory.inertial = from_torch(inertial, dtype=wp.vec3)
    trajectory.current = from_torch(current, dtype=wp.vec3)
    cache.trajectory_ct = trajectory.__ctype__()
    cache.bins = episode.solver.energy.bins
    cache.pair_count = len(trajectory.vertices) + len(trajectory.first_edges)
    cache.refs = (state.body_contact, state.collision_snapshot, inertial, current)
    cache.clear_gradient()


@wp.kernel
def _closest_batch(candidate: wp.array2d[wp.vec3], current: wp.array2d[wp.vec3], next: wp.array2d[wp.vec3],
                   faces: wp.array2d[wp.int32], meshes: wp.array[wp.uint64], swept: int,
                   points: wp.array2d[wp.vec3], motion: wp.array2d[wp.vec3], ids: wp.array2d[wp.int64],
                   bary: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3], clearance: wp.array2d[float]):
    """`_closest` in collision/body.py for a batch of episodes."""
    row, i = wp.tid()
    p, d, face, weights, n, gap = contact_point(candidate[row, i], current[row], next[row], faces, meshes[row], 1.0e8)
    if swept != 0 and face >= wp.int64(0):
        p, d, n = swept_plane(candidate[row, i], p, d, n, current[row], next[row], faces, meshes[row])
    points[row, i] = p
    motion[row, i] = d
    ids[row, i] = face
    bary[row, i] = weights
    normals[row, i] = n
    clearance[row, i] = gap


@torch.no_grad()
def query_body_batch(queries, candidate, body_next, body_current, *, swept=False):
    """`BodyContactQuery.query` for a batch of episodes."""
    with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
        ids = [query.refit(body_next[row], update_bounds=False) for row, query in enumerate(queries)]
        meshes = torch.tensor(ids, dtype=torch.int64).to(candidate.device, non_blocking=True)
        tensors, outputs = allocate_contact_outputs(candidate)
        wp.launch(_closest_batch, candidate.shape[:2], inputs=[
            from_torch(candidate, dtype=wp.vec3), from_torch(body_current, dtype=wp.vec3),
            from_torch(body_next, dtype=wp.vec3), from_torch(queries[0].faces),
            from_torch(meshes, dtype=wp.uint64), int(swept)], outputs=outputs)
        shape_count = len(queries[0].components)
        if shape_count == 1:
            return [BodyContact.single(*(tensor[row] for tensor in tensors)) for row in range(len(candidate))]
        shapes = wp.array([shape for query in queries for shape in query.shapes],
                          dtype=BodyShape, device=str(candidate.device))
        collisions = query_components(candidate, body_next, body_current, shapes, shape_count, swept=swept)
    return [BodyContact(*(tensor[row] for tensor in (*tensors, *collisions))) for row in range(len(candidate))]


@torch.no_grad()
def detect_batch(detectors, positions, radius):
    """Contact pairs of each detector's episode at `positions`. Returns a function of rows (default all) that waits
    for the pair counts (one host read) and collects those rows' pairs; the caller can queue other GPU work before
    calling it. A row's pairs are collected once (its detector's buffers are not used again before)."""
    if len(set(detectors)) != len(detectors):
        pairs = [detector.detect(x, radius, capture=False) for detector, x in zip(detectors, positions)]
        return lambda rows=None: pairs if rows is None else [pairs[row] for row in rows]
    # Captured: one graph replay per episode instead of ~30 eager launches (the query is deterministic, so the pairs
    # are bitwise those of the eager query). One graph per detector; detectors are pooled per garment.
    queries = [detector.get_query(x.float(), radius, detector.config.edge_eps, capture=True)
               for detector, x in zip(detectors, positions)]
    summaries = read_later(torch.stack([query.run(x) for query, x in zip(queries, positions)]))

    def collect(rows=None):
        counts = summaries()
        return [detectors[row].collect_pairs(queries[row], counts[row])
                for row in (range(len(detectors)) if rows is None else rows)]
    return collect


class BatchedEnergy:
    def __init__(self, episodes, body_stiffness, cloth_stiffness):
        self.episodes = episodes
        self.sizes = [len(e.solver.model.rest) for e in episodes]
        self.bins = max(e.solver.energy.bins for e in episodes)
        self.body_stiffness = float(body_stiffness)
        self.cloth_stiffness = float(cloth_stiffness)
        self.ctypes = []
        self.counts = []
        for episode in episodes:
            cache = getattr(episode, "_cache", None)
            ct = None if cache is None else cache.trajectory_ct
            if ct is None:
                trajectory = episode.solver.energy.build_trajectory(
                    episode.state.body_contact, episode.state.collision_snapshot.contacts,
                    self.body_stiffness, self.cloth_stiffness if episode.cloth_contact else 0.0)
                ct = trajectory.__ctype__()
                bins = episode.solver.energy.bins
                pair_count = len(trajectory.vertices) + len(trajectory.first_edges)
            else:
                bins = cache.bins
                pair_count = cache.pair_count
            cloth_k = self.cloth_stiffness if episode.cloth_contact else 0.0
            count = max(bins, pair_count) if cloth_k else bins
            ct.body_k = self.body_stiffness
            ct.cloth_k = cloth_k
            ct.count = count
            self.ctypes.append(ct)
            self.counts.append(count)
        self.count = max(self.counts)

    def _patch_io(self, candidate, grad, inertial, current, *, rows=None, values=None):
        cand_ptr = candidate.data_ptr()
        grad_ptr = grad.data_ptr()
        in_ptr = None if inertial is None else inertial.data_ptr()
        cur_ptr = None if current is None else current.data_ptr()
        val_ptr = None if values is None else values.data_ptr()
        val_row_bytes = _TOTAL_ENERGY_BINS * 4
        selected_set = None if rows is None else set(rows)
        active = []
        max_count = 0
        offset = 0
        for row, (ct, size, count) in enumerate(zip(self.ctypes, self.sizes, self.counts)):
            if selected_set is None or row in selected_set:
                byte_off = offset * 12
                _patch_vec3_1d(ct.x, cand_ptr + byte_off, size)
                if in_ptr is not None:
                    _patch_vec3_1d(ct.inertial, in_ptr + byte_off, size)
                if cur_ptr is not None:
                    _patch_vec3_1d(ct.current, cur_ptr + byte_off, size)
                if val_ptr is not None:
                    _patch_f32_2d(ct.values, val_ptr + row * val_row_bytes, 1, _TOTAL_ENERGY_BINS)
                _patch_vec3_1d(ct.summed_gradient, grad_ptr + byte_off, size)
                active.append(ct)
                if count > max_count:
                    max_count = count
            offset += size
        return active, max_count

    @torch.no_grad()
    def gradient(self, candidate, inertial=None, current=None, rows=None, out=None):
        grad = torch.zeros_like(candidate) if out is None else out.zero_()
        active, max_count = self._patch_io(candidate, grad, inertial, current, rows=rows)
        if active:
            with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
                dev_arr = _TRAJECTORY_BUFFER.upload(candidate.device, active)
                wp.launch(_physical_gradient_batch, (len(active), max_count), inputs=[dev_arr])
        return grad

    @torch.no_grad()
    def total_and_gradient(self, candidate, inertial=None, current=None):
        values = candidate.new_zeros((len(self.sizes), _TOTAL_ENERGY_BINS))
        grad = torch.zeros_like(candidate)
        active, max_count = self._patch_io(candidate, grad, inertial, current, values=values)
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            dev_arr = _TRAJECTORY_BUFFER.upload(candidate.device, active)
            wp.launch(_physical_total_energy_batch, (len(active), max_count), inputs=[dev_arr])
        return values.sum(-1), grad

    def total_energy(self, candidate, node_ids, inertial=None, current=None):
        total, grad = self.total_and_gradient(candidate, inertial, current)
        return _TotalEnergy.apply(candidate, total, grad, node_ids), grad

    @torch.no_grad()
    def raw(self, candidate, inertial, current):
        values = candidate.new_zeros((len(self.sizes), 8, self.bins))
        gradients = candidate.new_zeros((8, len(candidate), 3))
        trajectories = [
            e.solver.energy.build_trajectory(
                e.state.body_contact, e.state.collision_snapshot.contacts,
                self.body_stiffness, self.cloth_stiffness if e.cloth_contact else 0.0)
            for e in self.episodes]
        offset = 0
        for row, (trajectory, size) in enumerate(zip(trajectories, self.sizes)):
            nodes = slice(offset, offset + size)
            set_trajectory_state(trajectory, candidate[nodes], inertial[nodes], current[nodes],
                                 values[row], gradients[:, nodes])
            offset += size
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            dev_arr = wp.array(trajectories, dtype=EnergyTrajectory, device=str(candidate.device))
            wp.launch(_physical_energy_batch, (len(self.sizes), self.count), inputs=[dev_arr])
        return values.sum(-1), gradients

    def terms(self, candidate, inertial, current, node_ids):
        values, gradients = self.raw(candidate, inertial, current)
        return EnergyTerms.apply(candidate, values, gradients, node_ids)


def read_later(tensor):
    """Queue a copy of `tensor` to the host; returns a function that waits for that copy only (not for GPU work
    queued after it, as `.tolist()` would) and returns the values as a list."""
    if not tensor.is_cuda:
        return tensor.tolist
    host = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True)
    host.copy_(tensor, non_blocking=True)
    copied = torch.cuda.Event()
    copied.record()

    def read():
        copied.synchronize()
        return host.tolist()
    return read


def device_tensor(values, like):
    """`like.new_tensor(values)` without a host sync: built pinned and copied asynchronously."""
    return torch.tensor(values, dtype=like.dtype, pin_memory=like.is_cuda).to(like.device, non_blocking=True)


def join_graphs(graphs):
    neighbors = []
    rows = []
    vertices = 0
    edge_count = 0
    for graph in graphs:
        neighbors.append(graph.neighbors + vertices)
        rows.append(graph.row_ptr[:-1] + edge_count)
        vertices += len(graph.row_ptr) - 1
        edge_count += len(graph.neighbors)
    rows.append(graphs[-1].row_ptr.new_full((1,), edge_count))
    if graphs[0].cluster is None:
        return MeshGraph(torch.cat(neighbors), torch.cat(rows))
    offsets = itertools.accumulate((len(graph.coarse.row_ptr) - 1 for graph in graphs), initial=0)
    return MeshGraph(torch.cat(neighbors), torch.cat(rows),
                     torch.cat([graph.cluster + offset for graph, offset in zip(graphs, offsets)]),
                     join_graphs([graph.coarse for graph in graphs]))


def _valid_scales(log_scales: torch.Tensor) -> torch.Tensor:
    scales = log_scales.detach().exp()
    return (torch.isfinite(scales) & (scales >= torch.finfo(scales.dtype).tiny)).all(dim=(1, 2))


def _finite_proposals(proposal: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    return torch.segment_reduce(
        torch.isfinite(proposal).all(-1).float(), "min", lengths=lengths, unsafe=True).bool()


def _grads_finite_tensor(gradients) -> torch.Tensor:
    return torch.stack(torch._foreach_norm(gradients, float("inf"))).isfinite().all()


def _pack_episode_inputs(group, sizes):
    states = [e.state for e in group]
    candidate = torch.cat([s.candidate for s in states]).detach()
    all_cached = all(
        (cache := getattr(e, "_cache", None)) is not None and cache.trajectory_ct is not None
        for e in group
    )
    inertial = None if all_cached else torch.cat([s.inertial for s in states]).detach()
    current = None if all_cached else torch.cat([s.positions for s in states]).detach()

    offset = 0
    pin_indices = []
    pin_targets = []
    for episode, size in zip(group, sizes):
        if episode.solver.has_pins:
            pin_indices.append(episode.solver.pin_indices + offset)
            pin_targets.append(episode.control.pin_targets)
        offset += size
    # The candidates' pins are not set to their targets: they are there already but for DAT's truncation (as in
    # inference, where DAT moves pins like any vertex).
    pins = torch.cat(pin_indices) if pin_indices else None
    targets = torch.cat(pin_targets) if pin_targets else None
    return states, candidate, inertial, current, pins, targets


def _compute_gradients(group, sizes, energy, candidate, inertial, current, *, out=None):
    keys = [(energy.body_stiffness, energy.cloth_stiffness if e.cloth_contact else 0.0) for e in group]
    missing = []
    for row, (episode, key) in enumerate(zip(group, keys)):
        cache = getattr(episode, "_cache", None)
        if cache is None or cache.grad_key != key or cache.grad is None:
            missing.append(row)

    if not missing:
        cached = [e._cache.grad for e in group]
        grad = torch.cat(cached) if out is None else torch.cat(cached, out=out)
    elif len(missing) == len(group):
        grad = energy.gradient(candidate, inertial, current, out=out)
    else:
        grad = energy.gradient(candidate, inertial, current, rows=missing, out=out)
        missing_set = set(missing)
        offset = 0
        for row, (episode, size) in enumerate(zip(group, sizes)):
            if row not in missing_set:
                grad[offset:offset + size].copy_(episode._cache.grad)
            offset += size
    return grad, keys


class _Barrier:
    """`train.barrier` over a batch: the collider barrier's kernels (collision/body.py) as `Solver.hold_outside`
    and `release_held` run them, plus `held_backward`, each one launch over the batch's vertices, with the
    episodes' frame planes, their pairs of edges and faces with collider edges and corners (`PairPlanes`) and
    their pins back to back (a launch per episode costs ~25 us of host time each). What the kernels write into
    the pairs (the plane normals a hold laid, the loads a release found) goes back to the episodes."""

    launcher = KernelLauncher()

    def __init__(self, group):
        contacts = [episode.state.body_contact for episode in group]
        self.points = torch.cat([contact.collision_points for contact in contacts])
        self.normals = torch.cat([contact.collision_normals for contact in contacts])
        self.exempt = torch.cat([episode.solver._exempt for episode in group])
        self.loads = [episode.solver.base_energy.barrier_load for episode in group]
        self.sizes = [len(item) for item in self.loads]
        self.with_pairs = group[0].solver.barrier_pairs  # (`solver.barrier_pairs`: the same for all episodes)
        self.pairs = group[0].solver._no_pair_planes
        if self.with_pairs:
            self.episode_pairs = [episode.solver.pair_plane_tensors for episode in group]
            self.joined = {name: torch.cat([tensors[name] for tensors in self.episode_pairs])
                           for name in self.episode_pairs[0] if name != "base"}
            starts = torch.tensor([0, *itertools.accumulate(self.sizes)][:-1], dtype=torch.int32)
            self.joined["base"] = torch.repeat_interleave(starts, torch.tensor(self.sizes)).to(self.points.device)
            self.pairs = pair_plane_struct(self.joined)
        radius = group[0].solver.model.config.body_contact_radius
        self.gap, self.margin = BARRIER_GAP * radius, PAIR_MARGIN * radius

    def _launch(self, kernel, positions, *rest):
        with wp.ScopedStream(warp_stream(positions.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(kernel, len(positions), [
                (positions, wp.vec3), self.exempt, (self.points, wp.vec3), (self.normals, wp.vec3), *rest])

    def _to_episodes(self, name):
        if not self.with_pairs:
            return
        torch._foreach_copy_([tensors[name] for tensors in self.episode_pairs], self.joined[name].split(self.sizes))

    def hold(self, positions):
        """`positions` held outside the collider, as a new tensor (`Solver.hold_outside`)."""
        held = torch.empty_like(positions)
        self._launch(hold_outside_planes, positions, float(self.gap), float(self.margin), self.pairs,
                     (held, wp.vec3))
        self._to_episodes("normals")
        return held

    def release(self, gradient, positions):
        """The gradient at `positions` without the held load, which goes to each episode's `barrier_load` and
        pairs (`Solver.release_held`)."""
        load = gradient.new_empty((len(positions), self.points.shape[1]))
        self._launch(release_held, positions, float(1.01 * self.gap), (gradient, wp.vec3), load, self.pairs)
        torch._foreach_copy_(self.loads, load.split(self.sizes))
        self._to_episodes("load")

    def backward(self, gradient, positions):
        """`gradient` with respect to the output `positions` of `hold` made that with respect to its input."""
        self._launch(held_backward, positions, float(1.01 * self.gap), (gradient, wp.vec3), self.pairs)


class _HeldOutside(torch.autograd.Function):
    """A batch's proposal held outside the collider planes, with its backward (`_Barrier`); the dynamic path's
    form of what `iterate_and_backward` does by hand."""

    @staticmethod
    def forward(ctx, proposal, barrier):
        held = barrier.hold(proposal.detach())
        ctx.barrier = barrier
        ctx.save_for_backward(held)
        return held

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        held, = ctx.saved_tensors
        grad = grad.clone()
        ctx.barrier.backward(grad, held)
        return grad, None


class _BatchedDat:
    """DAT for a batch of episodes in one `DAT.project`: their meshes back to back (`DAT.bind`), their contact pairs
    renumbered to match, a refresh flag per episode (`DAT.project(rows=)`). Per vertex the arithmetic of the
    episode's own projection (the truncation is a min over its pairs). A projection per episode costs ~0.3 ms of host
    time (7 launches, all with new arrays) for ~30 us of GPU work."""

    def __init__(self):
        self.dat = None
        self.capacity = None  # vertices, faces, edges
        self.zeros = None

    def project(self, episodes, snapshots, proposal, current):
        """`proposal`, `current`: the episodes' vertices back to back. Returns the projected positions and the
        refresh flags (int32 per episode, on the GPU)."""
        solvers = [episode.solver for episode in episodes]
        dats = [solver.dat for solver in solvers]
        pairs = [snapshot.contacts for snapshot in snapshots]
        sizes = [len(solver.model.rest) for solver in solvers]
        counts = (sizes, [len(dat.faces) for dat in dats], [len(dat.edges) for dat in dats])
        if (self.dat is None or (self.dat.query_radius, self.dat.gamma) != (dats[0].query_radius, dats[0].gamma)
                or any(sum(n) > limit for n, limit in zip(counts, self.capacity))):
            self.capacity = [2 * sum(n) for n in counts]
            device = current.device
            model = SimpleNamespace(rest=torch.empty((self.capacity[0], 3), device=device),
                                    faces=torch.empty((self.capacity[1], 3), dtype=torch.int32, device=device),
                                    edges=torch.empty((self.capacity[2], 2), dtype=torch.int32, device=device))
            self.dat = DAT(model, query_radius=dats[0].query_radius, gamma=dats[0].gamma)
            self.zeros = torch.zeros(self.capacity[0], dtype=torch.int32, device=device)
        # Every index of the batch in one tensor: faces, edges, the pairs' vertices, faces, edges, each plus its
        # episode's offset; then every vertex's episode (row).
        offsets = [list(itertools.accumulate(n, initial=0)) for n in counts]
        kinds = (([dat.faces.view(-1) for dat in dats], offsets[0]),
                 ([dat.edges.view(-1) for dat in dats], offsets[0]),
                 ([p.vertex_ids for p in pairs], offsets[0]), ([p.face_ids for p in pairs], offsets[1]),
                 ([p.edge_a for p in pairs], offsets[2]), ([p.edge_b for p in pairs], offsets[2]),
                 ([self.zeros[:size] for size in sizes], range(len(sizes))))
        pieces = [piece for tensors, _ in kinds for piece in tensors]
        lengths = [len(piece) for piece in pieces]
        joined = torch.cat(pieces)
        shifts, repeats = device_tensor(
            [shift for tensors, shifts in kinds for shift in shifts[:len(tensors)]] + lengths,
            self.zeros.new_empty(0, dtype=torch.int64)).split(len(pieces))
        joined += torch.repeat_interleave(shifts, repeats, output_size=len(joined))
        faces, edges, vertex_ids, face_ids, edge_a, edge_b, rows = joined.split(
            [sum(lengths[k * len(dats):(k + 1) * len(dats)]) for k in range(len(kinds))])
        self.dat.bind(faces.view(-1, 3), edges.view(-1, 2))
        snapshot = ContactSnapshot(torch.cat([snapshot.reference for snapshot in snapshots]),
                                   ContactPairs(vertex_ids, face_ids, edge_a, edge_b))
        flags = torch.zeros(len(episodes), dtype=torch.int32, device=current.device)
        projection = self.dat.project(snapshot, proposal, current, refresh_out=flags, rows=rows)
        return projection.positions, flags


_BATCHED_DAT = _BatchedDat()


class _Dat:
    """`train.dat` over a batch: the episodes' proposals projected from their candidates (as `Solver._truncate`,
    `_BatchedDat`), with a refresh flag per episode; after their host read, the contacts of the flagged episodes
    re-detected at their projected positions (`refresh`)."""

    def __init__(self, group, sizes, candidate):
        self.group = group
        self.candidate = candidate
        self.nodes = [slice(start, start + size) for start, size in
                      zip(itertools.accumulate(sizes, initial=0), sizes)]
        self.flags = None
        self.max_log_scale = group[0].solver.max_log_scale

    def project(self, proposal):
        """The projected positions, and per vertex the share of the move they keep: DAT moves every vertex along its
        proposed move, by its truncation times its share of the ball (`projected - candidate = scale (proposal -
        candidate)`). The backward takes the loss gradient times that scale, the scale held constant."""
        projected, self.flags = _BATCHED_DAT.project(
            self.group, [episode.state.collision_snapshot for episode in self.group], proposal, self.candidate)
        move = proposal - self.candidate
        squared = (move * move).sum(-1)
        scale = torch.where(squared > 0, ((projected - self.candidate) * move).sum(-1) / squared, 1.0)
        return projected, scale[:, None]

    def refresh(self, flags, projected):
        """As `Solver._truncate`: contacts detected anew at the projected positions of the episodes whose projection
        asked for it (left the ball, or truncated at its border), but not at the end of a frame (the next frame
        detects anew; the step's stick commit sees the same pairs in contact either way). The detection is queued
        now; its pairs are collected, the trajectory rebuilt and the cached gradient dropped at the episode's next
        iteration (`settle`), when the GPU has long finished it: no host sync here."""
        rows = [row for row, (flag, episode) in enumerate(zip(flags, self.group))
                if flag and episode.state.iteration + 1 < episode.solver.config.iterations]
        if not rows:
            return
        references = [projected[self.nodes[row]].clone() for row in rows]
        collect = detect_batch([self.group[row].solver.detector for row in rows], references,
                               self.group[0].solver.config.query_radius)
        for index, (row, reference) in enumerate(zip(rows, references)):
            self.group[row]._cache.pending = ("contacts", index, reference, collect)


class _Truncated(torch.autograd.Function):
    """A batch's proposal projected by DAT (`_Dat.project`), with its backward; the dynamic path's form of what
    `iterate_and_backward` does by hand."""

    @staticmethod
    def forward(ctx, proposal, dat):
        projected, scale = dat.project(proposal.detach())
        ctx.save_for_backward(scale)
        return projected

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        scale, = ctx.saved_tensors
        return grad * scale, None


def _walk(group, start, target):
    """`Solver.prepare`'s walk with DAT for a garment's episodes (their states at the frame start, contacts detected
    at `start`; rows of `start`, `target`): from the frame's positions towards the start guesses through DAT. The
    first projection is made here, and the detection ahead of it (`DAT.walk_reference`) that the walk needs if the
    projection asks for a re-detection (most frame starts; wasted at the others). Whether it does is read at the
    episode's next iteration (`settle`), when the GPU has long finished both."""
    projected, flags = _BATCHED_DAT.project(group, [episode.state.collision_snapshot for episode in group],
                                            target.view(-1, 3), start.view(-1, 3))
    flags = read_later(flags)
    candidates = projected.view(len(group), -1, 3)
    references = group[0].solver.dat.walk_reference(projected, target.view(-1, 3)).view(len(group), -1, 3)
    collect = detect_batch([episode.solver.detector for episode in group], references.unbind(),
                           group[0].solver.config.query_radius)
    for row, episode in enumerate(group):
        episode.state.candidate = candidates[row]
        episode._cache.pending = ("walk", row, references[row], collect, flags, target[row])


def settle(episodes):
    """The contact work of `train.dat` deferred to the episodes' next iteration (`EpisodeCache.pending`), done
    before their candidates and contacts are used: a re-detection's pairs collected, trajectory rebuilt (which drops
    the cached gradient); the walks that go on, as `Solver.prepare` (projections 2-8, each followed by a detection
    ahead if it asks for one), batched over the episodes: a host read per projection and per detection."""
    walking = []
    for episode in episodes:
        pending, episode._cache.pending = episode._cache.pending, None
        if pending is None:
            continue
        kind, row, reference, collect, *walk = pending
        if kind == "contacts":
            episode.state.collision_snapshot = ContactSnapshot(reference, collect([row])[0])
            cache_episode_trajectory(episode)
            continue
        flags, target = walk
        if flags()[row]:
            episode.state.collision_snapshot = ContactSnapshot(reference, collect([row])[0])
            walking.append((episode, target))
    walked = [episode for episode, _ in walking]
    for _ in range(7):
        if not walking:
            break
        group, targets = [episode for episode, _ in walking], [target for _, target in walking]
        sizes = [len(target) for target in targets]
        projected, flags = _BATCHED_DAT.project(group, [episode.state.collision_snapshot for episode in group],
                                                torch.cat(targets), torch.cat([e.state.candidate for e in group]))
        for episode, candidate in zip(group, projected.split(sizes)):
            episode.state.candidate = candidate
        walking = [item for item, flag in zip(walking, flags.tolist()) if flag]
        if walking:
            group, targets = [episode for episode, _ in walking], [target for _, target in walking]
            references = group[0].solver.dat.walk_reference(
                torch.cat([episode.state.candidate for episode in group]), torch.cat(targets))
            references = references.split([len(target) for target in targets])
            found = detect_batch([episode.solver.detector for episode in group], references,
                                 group[0].solver.config.query_radius)()
            for episode, reference, pairs in zip(group, references, found):
                episode.state.collision_snapshot = ContactSnapshot(reference, pairs)
    for episode in walked:
        cache_episode_trajectory(episode)


def _finalize_results(selected, group, sizes, keys, proposal, raw_gradients, updates,
                      log_scales, after, proposal_grad):
    positions = proposal.split(sizes)
    grad_slices = raw_gradients.split(sizes)
    update_slices = updates.split(sizes)
    next_grads = proposal_grad.split(sizes)
    for row, (episode, key) in enumerate(zip(group, keys)):
        cache = getattr(episode, "_cache", None)
        if cache is not None:
            cache.pending_grad = (key, next_grads[row])
    return [
        (index, StepResult(positions[row], History(grad_slices[row][None], update_slices[row][None],
                                                   log_scales[row:row + 1]), after[row]))
        for row, index in enumerate(selected)
    ]


def _pack(segments, raw_neighbors, raw_rows, lengths, edges, vertex_offsets, edge_offsets, pad_v, pad_e):
    """A batch's graph from its meshes' graphs back to back (`raw_*`) and their sizes and offsets, each followed by
    the padding's: (mesh of every vertex, neighbors, row_ptr). Neighbors are shifted by their mesh's vertex offset,
    row starts by its edge offset; padded edges are spread evenly across the padding vertices (avoids a
    single-vertex hotspot)."""
    b = len(segments) - 1
    v_off, e_off, n_pad, e_pad = vertex_offsets[b], edge_offsets[b], lengths[b], edges[b]
    node_ids = torch.repeat_interleave(segments, lengths, output_size=len(pad_v) - 1)
    edge_ids = torch.repeat_interleave(segments, edges, output_size=len(pad_e))
    padded = v_off + ((pad_e - e_off) * n_pad) // e_pad.clamp_min(1)
    neighbors = torch.where(edge_ids < b, raw_neighbors + vertex_offsets[edge_ids], padded)
    padded = e_off + ((pad_v - v_off) * e_pad) // n_pad
    rows = torch.where(node_ids < b, raw_rows + edge_offsets[node_ids], padded[:-1])
    return node_ids, neighbors, torch.cat((rows, padded[-1:]))


class _StaticGraphBucket:
    """Bucketed static-shape compiled forward + backward CUDA Graphs for packed LearnedOptimizer.
    `coarse`: the network's number of coarse levels; the bucket then has room for n_cap / 4 nodes of the first,
    n_cap / 16 of the second, ..., each with 8 edges per node."""

    def __init__(self, compiled, static_grads, batch_size: int, n_cap: int, e_cap: int,
                 device: torch.device, capture_stream, coarse: int):
        self.batch_size = batch_size
        self.n_cap = n_cap
        self.e_cap = e_cap
        self.c_caps = [n_cap // 4 ** level for level in range(1, coarse + 1)]

        self.gradient = torch.zeros(n_cap, 3, device=device)
        self.last_gradient = torch.zeros(n_cap, 3, device=device)
        self.last_update = torch.zeros(n_cap, 3, device=device)
        self.log_scale = torch.zeros(batch_size + 1, 1, 3, device=device)
        self.pinned = torch.ones(n_cap, dtype=torch.bool, device=device)
        # Per-step integers, one host->device copy; rows: vertex counts, edge counts, vertex offsets, edge offsets of
        # the episodes, each followed by the padding's (vertices and edges past the batch form one more segment);
        # then the same four for the graphs of every coarse level.
        self._lens_host = torch.zeros((4 + 4 * coarse, batch_size + 1), dtype=torch.int64, pin_memory=True)
        self._lens_np = self._lens_host.numpy()
        self._lens = torch.zeros((4 + 4 * coarse, batch_size + 1), dtype=torch.int64, device=device)
        self.lengths = self._lens[0]
        # The episodes' graphs (neighbors, row starts) back to back; `_pack_graph` offsets them in the graph.
        # Per coarse level the same, and the coarse node of every node of the level below.
        self.raw_neighbors = torch.zeros(e_cap, dtype=torch.int64, device=device)
        self.raw_rows = torch.zeros(n_cap, dtype=torch.int64, device=device)
        self.raw_cluster = [torch.zeros(cap, dtype=torch.int64, device=device) for cap in (n_cap, *self.c_caps[:-1])]
        self.raw_coarse_neighbors = [torch.zeros(8 * cap, dtype=torch.int64, device=device) for cap in self.c_caps]
        self.raw_coarse_rows = [torch.zeros(cap, dtype=torch.int64, device=device) for cap in self.c_caps]
        self.upstream_grad = torch.zeros(n_cap, 3, device=device)
        self._segments = torch.arange(batch_size + 1, device=device, dtype=torch.int64)
        self._pad_v = torch.arange(n_cap + 1, device=device, dtype=torch.int64)
        self._pad_e = torch.arange(e_cap, device=device, dtype=torch.int64)

        # Valid non-empty dummy inputs for warmup/capture: one vertex (and coarse node) per episode, all edges in
        # the padding.
        for level, (nodes, edges) in enumerate(((n_cap, e_cap), *((cap, 8 * cap) for cap in self.c_caps))):
            self._lens[4 * level, :batch_size] = 1
            self._lens[4 * level, batch_size] = nodes - batch_size
            self._lens[4 * level + 1, batch_size] = edges
            self._lens[4 * level + 2] = self._segments
        self.pinned[:batch_size].fill_(False)

        capture_stream.wait_stream(torch.cuda.current_stream(device))
        override_fn = getattr(torch.autograd.graph, "set_override_stale_capture_stream", None)
        if override_fn is not None:
            override_fn(True)
        warn_fn = getattr(torch.autograd.graph, "set_warn_on_accumulate_grad_stream_mismatch", None)
        if warn_fn is not None:
            warn_fn(False)

        graph_pool = torch.cuda.graph_pool_handle()
        with torch.cuda.stream(capture_stream):
            for _ in range(3):
                torch._foreach_zero_(static_grads)
                self._pack_graph()
                u, ls, rg = compiled(self.gradient, self.last_gradient, self.last_update, self.log_scale,
                                     self.pinned, self.lengths, self.node_ids, self.neighbors, self.row_ptr,
                                     *self.levels)
                u.backward(self.upstream_grad)
            del u, ls, rg

            self.fwd_graph = torch.cuda.CUDAGraph()
            self.bwd_graph = torch.cuda.CUDAGraph()
            # The finiteness checks of the network outputs and the parameter gradients ride along in the graphs.
            with no_gc(), torch.cuda.graph(self.fwd_graph, pool=graph_pool, stream=capture_stream):
                self._pack_graph()
                self.updates, self.next_log_scale, self.raw_gradient = compiled(
                    self.gradient, self.last_gradient, self.last_update, self.log_scale,
                    self.pinned, self.lengths, self.node_ids, self.neighbors, self.row_ptr, *self.levels)
                self.scales_valid = _valid_scales(self.next_log_scale[:batch_size])
            with no_gc(), torch.cuda.graph(self.bwd_graph, pool=graph_pool, stream=capture_stream):
                torch._foreach_zero_(static_grads)
                self.updates.backward(self.upstream_grad)
                self.grads_finite = _grads_finite_tensor(static_grads).reshape(1)
            torch._foreach_zero_(static_grads)
        torch.cuda.current_stream(device).wait_stream(capture_stream)

    def pack_inputs(self, states, group, sizes, graphs, n_verts: int) -> torch.Tensor:
        batch_size = self.batch_size
        torch.cat([s.history.last_gradient[0] for s in states], out=self.last_gradient[:n_verts])
        torch.cat([s.history.last_update[0] for s in states], out=self.last_update[:n_verts])
        torch.cat([s.history.log_scale for s in states], out=self.log_scale[:batch_size])
        torch.cat([e.solver.model.pinned for e in group], out=self.pinned[:n_verts])
        if n_verts < self.n_cap:
            self.pinned[n_verts:].fill_(True)

        edges = [len(graph.neighbors) for graph in graphs]
        e_off = sum(edges)
        info = self._lens_np
        info[0] = (*sizes, self.n_cap - n_verts)
        info[1] = (*edges, self.e_cap - e_off)
        info[2] = (0, *itertools.accumulate(sizes))
        info[3] = (0, *itertools.accumulate(edges))
        torch.cat([graph.neighbors for graph in graphs], out=self.raw_neighbors[:e_off])
        torch.cat([graph.row_ptr[:-1] for graph in graphs], out=self.raw_rows[:n_verts])
        below = n_verts
        for level, cap in enumerate(self.c_caps):
            nodes = [len(graph.coarse.row_ptr) - 1 for graph in graphs]
            edges = [len(graph.coarse.neighbors) for graph in graphs]
            c_off, e_off = sum(nodes), sum(edges)
            if c_off >= cap or e_off > 8 * cap:
                raise ValueError(f"{c_off} nodes with {e_off} edges of coarse level {level + 1} do not fit a bucket "
                                 f"of {self.n_cap} vertices")
            info[4 * level + 4] = (*nodes, cap - c_off)
            info[4 * level + 5] = (*edges, 8 * cap - e_off)
            info[4 * level + 6] = (0, *itertools.accumulate(nodes))
            info[4 * level + 7] = (0, *itertools.accumulate(edges))
            torch.cat([graph.cluster for graph in graphs], out=self.raw_cluster[level][:below])
            graphs = [graph.coarse for graph in graphs]
            torch.cat([graph.neighbors for graph in graphs], out=self.raw_coarse_neighbors[level][:e_off])
            torch.cat([graph.row_ptr[:-1] for graph in graphs], out=self.raw_coarse_rows[level][:c_off])
            below = c_off
        self._lens.copy_(self._lens_host, non_blocking=True)
        return self.lengths[:batch_size]

    def _pack_graph(self):
        """Captured in the forward graph: node ids and the batch's graph (see `_pack`), from `_lens` and the raw
        graphs; per coarse level also (in `levels`, three each) the coarse node of every node of the level below
        (the padding's spread evenly over the padding's coarse nodes) and the coarse graph."""
        b = self.batch_size
        self.node_ids, self.neighbors, self.row_ptr = _pack(
            self._segments, self.raw_neighbors, self.raw_rows, *self._lens[:4], self._pad_v, self._pad_e)
        self.levels, node_ids = (), self.node_ids
        for level, cap in enumerate(self.c_caps):
            below, lens = self._lens[4 * level:4 * level + 4], self._lens[4 * level + 4:4 * level + 8]
            coarse_ids, neighbors, row_ptr = _pack(
                self._segments, self.raw_coarse_neighbors[level], self.raw_coarse_rows[level], *lens,
                self._pad_v[:cap + 1], self._pad_e[:8 * cap])
            padding = self._pad_v[:len(node_ids)] - below[2, b]
            padded = lens[2, b] + (padding * lens[0, b]) // below[0, b]
            cluster = torch.where(node_ids < b, self.raw_cluster[level] + lens[2][node_ids], padded)
            self.levels, node_ids = (*self.levels, cluster, neighbors, row_ptr), coarse_ids

    def backward(self, proposal_grad: torch.Tensor, n_verts: int, *, has_pins: bool):
        self.upstream_grad[:n_verts].copy_(proposal_grad)
        if has_pins:
            self.upstream_grad[:n_verts].masked_fill_(self.pinned[:n_verts, None], 0.0)
        if n_verts < self.n_cap:
            self.upstream_grad[n_verts:].zero_()
        self.bwd_graph.replay()


class TrainingBatch:
    def __init__(self, network):
        self.network = network
        self.features = torch.compile(packed_node_features, dynamic=True)
        self.forward = torch.compile(lambda *args: forward_packed(network, *args), dynamic=True)
        self._compiled_combined = None
        self._buckets = {}
        self._capture_stream = None
        self._static_grads = None

    def _ensure_static_grads(self):
        if self._static_grads is None:
            self._trainable = [p for p in self.network.parameters() if p.requires_grad]
            grads = []
            for p in self._trainable:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                grads.append(p.grad)
            self._static_grads = grads
        else:
            for p, grad in zip(self._trainable, self._static_grads):
                if p.grad is not grad:
                    p.grad = grad
        return self._static_grads

    def _get_bucket(self, batch_size: int, n_verts: int, n_edges: int, device: torch.device):
        if device.type != "cuda" or not self.network.training:
            return None
        # Ensure n_cap > n_verts strictly (>= 64 dummy vertices) and tie e_cap to 8 * n_cap.
        n_cap = max(4096, ((n_verts + 64 + 4095) // 4096) * 4096)
        e_cap = max(8 * n_cap, ((n_edges + 32767) // 32768) * 32768)
        key = (batch_size, n_cap, e_cap)
        bucket = self._buckets.get(key)
        if bucket is not None or len(self._buckets) >= _MAX_STATIC_BUCKETS:
            return bucket
        if self._capture_stream is None:
            self._capture_stream = exclusive_stream(device)  # all buckets' graphs; never destroyed
        if self._compiled_combined is None:
            network = self.network

            def _combined(gradient, last_gradient, last_update, log_scale, pinned, lengths, node_ids,
                          neighbors, row_ptr, *levels):
                """`levels`: per coarse level (cluster of the level below's nodes, neighbors, row_ptr)."""
                history = History(last_gradient, last_update, log_scale)
                features, raw_grad = packed_node_features(
                    gradient=gradient, history=history, pinned=pinned, lengths=lengths, node_ids=node_ids)
                graph = cluster = None
                for level in range(len(levels) - 3, -1, -3):  # from the coarsest down
                    graph, cluster = MeshGraph(levels[level + 1], levels[level + 2], cluster, graph), levels[level]
                graph = MeshGraph(neighbors, row_ptr, cluster, graph)
                updates, next_log_scale = forward_packed(network, features, graph, log_scale, lengths, node_ids)
                return updates, next_log_scale, raw_grad

            self._compiled_combined = torch.compile(_combined, mode="default", dynamic=True)
        bucket = _StaticGraphBucket(
            self._compiled_combined, self._ensure_static_grads(), batch_size, n_cap, e_cap,
            device, self._capture_stream, len(coarse_spacings(self.network.coarse)))
        self._buckets[key] = bucket
        return bucket

    def _dynamic_iterate_and_backward(self, episodes, selected, *, body_stiffness, cloth_stiffness,
                                      static_grads=None):
        if static_grads is not None:
            torch._foreach_zero_(static_grads)
        else:
            self.network.zero_grad(set_to_none=True)
        completed = self.iterate(episodes, selected,
                                 body_stiffness=body_stiffness, cloth_stiffness=cloth_stiffness)
        losses = torch.stack([r.energy for _, r in completed]) if completed else None
        if losses is not None:
            losses.sum().backward()
        grads = static_grads if static_grads is not None else [
            p.grad for p in self.network.parameters() if p.grad is not None
        ]
        finite = not grads or bool(_grads_finite_tensor(grads))
        return completed, (losses.detach() if losses is not None else None), finite

    def iterate_and_backward(self, episodes, selected, *, body_stiffness, cloth_stiffness, ahead=None):
        """Fused forward + energy + optimistic backward with bucketed CUDA Graphs and single D2H sync.
        `ahead(completed)`, if given, is called with the results before that sync and returns a function that is
        called after it when the results stand (no NaN fallback); its value is returned last (else None)."""
        if not selected:
            return [], None, True, None

        group = [episodes[i] for i in selected]
        settle(group)
        sizes = [len(e.state.positions) for e in group]
        n_verts = sum(sizes)
        graphs = [e.solver.graph for e in group]
        n_edges = sum(len(g.neighbors) for g in graphs)
        device = group[0].state.positions.device

        bucket = self._get_bucket(len(selected), n_verts, n_edges, device)
        if bucket is None:
            return *self._dynamic_iterate_and_backward(
                episodes, selected, body_stiffness=body_stiffness, cloth_stiffness=cloth_stiffness), None

        static_grads = self._ensure_static_grads()
        states, candidate, inertial, current, pins, targets = _pack_episode_inputs(group, sizes)
        energy = BatchedEnergy(group, body_stiffness, cloth_stiffness)
        _, keys = _compute_gradients(group, sizes, energy, candidate, inertial, current,
                                     out=bucket.gradient[:n_verts])
        barrier = _Barrier(group) if group[0].solver.barrier else None
        if barrier:  # what the network sees, as `Solver.network_inputs`; the cached gradient stays whole
            barrier.release(bucket.gradient[:n_verts], candidate)
        lengths = bucket.pack_inputs(states, group, sizes, graphs, n_verts)

        bucket.fwd_graph.replay()
        updates_slice = bucket.updates[:n_verts].detach()
        log_scales_slice = bucket.next_log_scale[:len(selected)].detach()
        proposal = candidate + updates_slice
        if pins is not None:
            proposal[pins] = targets
        if barrier:  # as `Solver.evaluate_update`, then DAT; the loss is taken at the result
            proposal = barrier.hold(proposal)
        moved = proposal
        dat = _Dat(group, sizes, candidate) if group[0].solver.dat is not None else None
        if dat:
            moved, scale = dat.project(proposal)
            log_scales_slice = log_scales_slice.clamp_max(dat.max_log_scale)  # the history's, as `evaluate_update`
        after, proposal_grad = energy.total_and_gradient(moved, inertial, current)
        upstream = proposal_grad  # also the next iteration's gradient (cached), so a copy is changed
        if dat or barrier:
            upstream = proposal_grad * scale if dat else proposal_grad.clone()
        if barrier:
            barrier.backward(upstream, proposal)
        bucket.backward(upstream, n_verts, has_pins=pins is not None)

        episode_ok = torch.isfinite(after) & _finite_proposals(moved, lengths) & bucket.scales_valid
        checks = read_later(torch.cat((episode_ok, bucket.grads_finite, *(() if dat is None else (dat.flags,)))))
        changed = pins is not None or barrier is not None or dat is not None
        updates_out = (moved - candidate) if changed else updates_slice.clone()
        completed = _finalize_results(
            selected, group, sizes, keys, moved, bucket.raw_gradient[:n_verts].clone(),
            updates_out, log_scales_slice.clone(), after, proposal_grad)
        # Host work on these results that does not depend on the checks, done while the GPU still runs the step.
        # Its GPU work runs behind the checks, which are read without waiting for it.
        finish_ahead = ahead(completed) if ahead is not None else None
        checks = checks()
        batch_size = len(selected)
        if not all(checks[:batch_size]):
            # Rare NaN fallback: re-run only the finite subset cleanly without poisoning grads. The results change,
            # so the work done ahead is dropped.
            valid_selected = [idx for idx, ok in zip(selected, checks[:batch_size]) if ok]
            return *self._dynamic_iterate_and_backward(
                episodes, valid_selected, body_stiffness=body_stiffness, cloth_stiffness=cloth_stiffness,
                static_grads=static_grads), None
        if dat:
            dat.refresh(checks[batch_size + 1:], moved)
        return completed, after.detach(), bool(checks[batch_size]), None if finish_ahead is None else finish_ahead()

    def iterate(self, episodes, selected, *, body_stiffness, cloth_stiffness):
        if not selected:
            return []

        group = [episodes[i] for i in selected]
        settle(group)
        sizes = [len(e.state.positions) for e in group]
        states, candidate, inertial, current, pins, targets = _pack_episode_inputs(group, sizes)
        pinned = torch.cat([e.solver.model.pinned for e in group])

        energy = BatchedEnergy(group, body_stiffness, cloth_stiffness)
        gradient, keys = _compute_gradients(group, sizes, energy, candidate, inertial, current)
        barrier = _Barrier(group) if group[0].solver.barrier else None
        if barrier:  # a new tensor: the cached gradients stay whole
            barrier.release(gradient, candidate)
        graph = join_graphs([e.solver.graph for e in group])
        lengths = torch.tensor(sizes).to(candidate.device, non_blocking=True)
        node_ids = torch.repeat_interleave(
            torch.arange(len(sizes), device=candidate.device), lengths, output_size=len(candidate))
        history = History(torch.cat([s.history.last_gradient[0] for s in states]),
                          torch.cat([s.history.last_update[0] for s in states]),
                          torch.cat([s.history.log_scale for s in states]))

        features, raw_gradient = self.features(
            gradient=gradient, history=history, pinned=pinned,
            lengths=lengths, node_ids=node_ids)
        updates, log_scales = self.forward(features, graph, history.log_scale, lengths, node_ids)
        proposal = candidate + updates
        if pins is not None:
            proposal[pins] = targets
        if barrier:
            proposal = _HeldOutside.apply(proposal, barrier)
        dat = _Dat(group, sizes, candidate) if group[0].solver.dat is not None else None
        if dat:
            proposal = _Truncated.apply(proposal, dat)
            log_scales = log_scales.clamp_max(dat.max_log_scale)

        after, proposal_grad = energy.total_energy(proposal, node_ids, inertial, current)
        episode_ok = torch.isfinite(after) & _finite_proposals(proposal, lengths) & _valid_scales(log_scales)
        flags = torch.cat((episode_ok, *(() if dat is None else (dat.flags,)))).tolist()
        if not all(flags[:len(selected)]):
            # Re-run only the finite subset as a clean batch; zeroing weights does not isolate NaN grads.
            valid_selected = [index for index, ok in zip(selected, flags) if ok]
            return self.iterate(episodes, valid_selected,
                                body_stiffness=body_stiffness, cloth_stiffness=cloth_stiffness)
        if dat:
            dat.refresh(flags[len(selected):], proposal.detach())

        return _finalize_results(
            selected, group, sizes, keys, proposal, raw_gradient, proposal - candidate,
            log_scales, after, proposal_grad)


@torch.no_grad()
def prepare_batch(episodes):
    """Start-of-frame setup of `episodes` (predicted positions, body and cloth contacts), batched per garment.
    Queues the GPU work and returns a function that reads the cloth-contact counts (a host sync) and fills in the
    states; the caller may do other host work in between."""
    launched = []
    groups = {}
    for episode in episodes:
        groups.setdefault((episode.sequence.garment, episode.solver.has_pins), []).append(episode)
    for group in groups.values():
        solver = group[0].solver
        positions = torch.stack([e.state.positions for e in group])
        velocity = torch.stack([e.state.velocity for e in group])
        timesteps = device_tensor([e.solver.model.config.dt for e in group], positions)[:, None, None]
        damping = device_tensor([
            math.exp(-e.solver.model.config.damping_rate * e.solver.model.config.dt)
            if e.solver.model.config.damping_rate else 1.0
            for e in group
        ], positions)[:, None, None]
        inertial = positions + timesteps * damping * velocity
        gravity_step = device_tensor([
            e.solver.model.config.gravity * (e.solver.model.config.dt ** 2) for e in group
        ], positions)[:, None]
        mode = solver.config.initialization
        if mode == "extrapolated":
            raise NotImplementedError("solver.initialization=extrapolated is inference only (Solver.predict)")
        if mode == "inertial" or not bool((gravity_step != 0).any()):
            target = inertial
        elif mode == "gravity":
            target = inertial.clone()
            target[..., 1] -= gravity_step
        else:
            prev_vel = torch.stack([
                e.state.velocity if e.state.previous_velocity is None else e.state.previous_velocity
                for e in group
            ])
            dy = torch.minimum(((prev_vel[..., 1] - velocity[..., 1]) * timesteps[..., 0]).clamp_min(0.0), gravity_step)
            target = inertial.clone()
            target[..., 1] -= dy
        if solver.has_pins:
            pin_targets = torch.stack([e.control.pin_targets for e in group])
            inertial[:, solver.pin_indices] = pin_targets
            if target is not inertial:
                target[:, solver.pin_indices] = pin_targets

        def body_contacts():
            return query_body_batch([e.solver.body_query for e in group], positions,
                                    torch.stack([e.control.body_next for e in group]),
                                    torch.stack([e.control.body_current for e in group]), swept=solver.barrier)

        if solver.barrier:  # as `Solver.prepare`: the start guess is held outside the planes, then detected at
            contacts = body_contacts()
            if target is inertial:
                target = inertial.clone()
            for row, episode in enumerate(group):
                target[row] = episode.solver.hold_start(positions[row], target[row], contacts[row], episode.control)
        # With DAT as `Solver.prepare` (contacts not reused): detected at the frame start, then the walk (`finish`).
        reference = positions if solver.dat is not None else target.clone()
        detected = detect_batch([e.solver.detector for e in group], reference, solver.config.query_radius)
        if not solver.barrier:  # the body query (independent of the cloth contacts) is queued while the GPU detects
            contacts = body_contacts()
        launched.append((group, positions, inertial, target, reference, contacts, detected))

    def finish():
        for group, positions, inertial, target, reference, contacts, detected in launched:
            for row, (episode, pairs) in enumerate(zip(group, detected())):
                state = episode.state
                state.body_contact = contacts[row]
                state.inertial = inertial[row]
                state.candidate = target[row]
                state.collision_snapshot = ContactSnapshot(reference[row], pairs)
                state.iteration = 0
                if state.history is None:
                    state.history = episode.solver.network.initial_history(state.positions[None])
            if group[0].solver.dat is not None:
                _walk(group, positions, target)
            for episode in group:
                cache_episode_trajectory(episode)
    return finish
