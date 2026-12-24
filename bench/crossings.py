"""Does anything pass through anything: edges of the deformable mesh through its triangles, per saved frame.

    python bench/crossings.py outputs/sphere [outputs/two-layers ...] [--frames 0:181:10] [--jobs 16] [--body 6]

For every edge and every triangle sharing no vertex with it, an exact-in-spirit test in float64 (signed volumes;
touching and coplanar cases count as no crossing). Prints per rollout the frames with crossings, the worst frame,
crossings between parts (layers, bodies) and within one, and how many mesh edges ("rings") apart the two
primitives are (1 = an edge of one touches a neighbour of the other, which `solver.filter_rings: 2` keeps out of
contact detection). Distances and parts count stitches as the contact filter does (`Topology`; the scene is read
from the rollout's plan.yaml): panels sewn together are one part, and an edge and a triangle that share a
stitched vertex (0 rings) are left out like those sharing a vertex: the two sides of a seam are never detected,
and the stitches' slack lets them overlap by up to a few mm.
Crossings in the first frame are in the asset. `--body N`: also deformable edges through collider triangles and
collider edges through deformable triangles, every N-th frame (the triangles the solver collides with: without
the hands under `exclude_hand_contact`).
Depth of a crossing: the shorter part of the edge beyond the triangle's plane, along the normal.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from scipy import sparse
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent


def mesh_edges(faces):
    e = np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1)
    return np.unique(e, axis=0)


def _volume(a, b, c, d):
    """6 × signed volume of (a, b, c, d), rows."""
    return np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a)


def crossings(x, faces, edges):
    """Edge–triangle crossings of one frame: (edge ids, face ids, depth [m]); pairs sharing a vertex are skipped."""
    x = x.astype(np.float64)
    tri = x[faces]
    seg = x[edges]
    # a crossing point lies within rt of the triangle's centroid and within re of the edge's midpoint
    tc, sc = tri.mean(1), seg.mean(1)
    rt = np.linalg.norm(tri - tc[:, None], axis=2).max(1)
    re = 0.5 * np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1)
    big_t, big_e = np.quantile(rt, 0.999), np.quantile(re, 0.999)
    small_t, small_e = np.flatnonzero(rt <= big_t), np.flatnonzero(re <= big_e)
    pairs = [cKDTree(tc[small_t]).sparse_distance_matrix(cKDTree(sc[small_e]), big_t + big_e, output_type="ndarray")]
    pairs = [np.stack((small_t[pairs[0]["i"]], small_e[pairs[0]["j"]]), 1)]
    # the few large primitives: against everything by bounding box
    lo_t, hi_t, lo_e, hi_e = tri.min(1), tri.max(1), seg.min(1), seg.max(1)
    for t in np.flatnonzero(rt > big_t):
        hit = np.flatnonzero(((lo_e <= hi_t[t]) & (hi_e >= lo_t[t])).all(1))
        pairs.append(np.stack((np.full(len(hit), t), hit), 1))
    for e in np.flatnonzero(re > big_e):
        hit = np.flatnonzero(((lo_t <= hi_e[e]) & (hi_t >= lo_e[e])).all(1) & (rt <= big_t))
        pairs.append(np.stack((hit, np.full(len(hit), e)), 1))
    f, e = np.concatenate(pairs).T
    keep = ((lo_t[f] <= hi_e[e]) & (hi_t[f] >= lo_e[e])).all(1)
    f, e = f[keep], e[keep]
    keep = (faces[f][:, :, None] != edges[e][:, None, :]).all((1, 2))
    f, e = f[keep], e[keep]
    a, b, c = (tri[f, i] for i in range(3))
    p, q = seg[e, 0], seg[e, 1]
    sp, sq = _volume(a, b, c, p), _volume(a, b, c, q)
    keep = sp * sq < 0
    f, e, a, b, c, p, q, sp, sq = f[keep], e[keep], a[keep], b[keep], c[keep], p[keep], q[keep], sp[keep], sq[keep]
    u, v, w = _volume(p, q, a, b), _volume(p, q, b, c), _volume(p, q, c, a)
    keep = ((u > 0) & (v > 0) & (w > 0)) | ((u < 0) & (v < 0) & (w < 0))
    area2 = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    depth = np.minimum(np.abs(sp), np.abs(sq)) / area2
    return e[keep], f[keep], depth[keep]


class Topology:
    """Mesh-edge distances as the contact filter counts them (`collision/topology.py`): stitched vertices (stitch
    ratio 0 or 1) are one vertex, a vertex sewn into an edge (ratio in between) is a vertex of that edge, so
    panels sewn together are one part and a pair across a seam is as far apart as it would be in one mesh."""

    def __init__(self, faces, edges, vertex_count, stitches=None):
        group = np.arange(vertex_count)
        sewn = {}
        if stitches is not None:
            s, r = stitches
            end = (r == 0) | (r == 1)
            partner = np.where(r[end] == 0, s[end, 1], s[end, 2])
            merged = sparse.coo_matrix((np.ones(end.sum()), (s[end, 0], partner)), shape=(vertex_count,) * 2)
            group = connected_components(merged, directed=False)[1]
            for (i, j, k), ratio in zip(s, r):
                if 0 < ratio < 1:
                    sewn.setdefault(tuple(sorted((group[j], group[k]))), set()).add(group[i])
        self.group, self.edges, self.faces = group, edges, faces
        self.edge_sets = [{group[a], group[b]} | sewn.get(tuple(sorted((group[a], group[b]))), set()) for a, b in edges]
        rows = [(u, v) for vs in self.edge_sets for u in vs for v in vs if u != v]
        n = group.max() + 1
        self.graph = sparse.coo_matrix((np.ones(len(rows)), tuple(np.array(rows).T)), shape=(n, n)).tocsr()
        self.part = connected_components(self.graph, directed=False)[1]
        index = {tuple(e): k for k, e in enumerate(edges)}
        self.face_sets = [set().union(*(self.edge_sets[index[tuple(sorted((t[i], t[(i + 1) % 3])))]]
                                        for i in range(3))) for t in faces]

    def rings(self, e, f, limit=6):
        """Hops between the closest vertices of each (edge, face) pair: 0 = they share a (stitched) vertex,
        limit + 1 beyond the limit, inf between parts."""
        if not len(e):
            return np.zeros(0)
        sources = np.array(sorted(set().union(*(self.edge_sets[k] for k in e))))
        dist = dijkstra(self.graph, directed=False, indices=sources, unweighted=True, limit=limit)
        row = {g: k for k, g in enumerate(sources)}
        hops = np.array([min(dist[row[u], v] for u in self.edge_sets[a] for v in self.face_sets[b])
                         for a, b in zip(e, f)])
        apart = self.part[self.group[self.edges[e, 0]]] != self.part[self.group[self.faces[f, 0]]]
        return np.where(apart, np.inf, np.minimum(hops, limit + 1))


def scene_data(folder):
    """From the recorded scene the rollout's plan.yaml names: (stitch indices, ratios) of the garment, None
    without; the collider triangles the solver collides with (without the hands under `exclude_hand_contact`),
    None for all of the rollout's."""
    plan = yaml.safe_load((Path(folder) / "plan.yaml").read_text())
    if "scene" in plan or "sequence" not in plan:  # generated (infer.load_plan_and_scene): no garment
        return None, None
    sequence = (ROOT / "examples/configs" / plan["sequence"]).resolve()
    garment = np.load(sequence / "garment.npz")
    stitched = None
    if "stitch_indices" in garment and len(garment["stitch_indices"]):
        stitched = garment["stitch_indices"], garment["stitch_ratio"]
    colliding = np.load(sequence / "body.npz")["body_triangles_without_hands"] if plan.get("exclude_hand_contact") else None
    return stitched, colliding


def collider_crossings(x, faces, edges, body, body_faces, body_edges):
    """Edges of the deformable mesh through collider triangles plus collider edges through its triangles."""
    xx = np.concatenate((x, body))
    return (len(crossings(xx, body_faces + len(x), edges)[0]) +
            len(crossings(xx, faces, body_edges + len(x))[0]))


def _frame(args):
    x, faces, edges, body, body_faces, body_edges = args
    found = crossings(x, faces, edges)
    return found, None if body is None else collider_crossings(x, faces, edges, body, body_faces, body_edges)


def report(folder, frames, jobs, body_stride=0):
    """Prints and returns per frame the crossings that count (not at a seam), and with `body_stride` the collider
    crossings of every that many-th frame (-1 where not looked at)."""
    d = np.load(Path(folder) / "rollout.npz")
    positions, faces, times = d["positions"], d["faces"], d["times"]
    edges = mesh_edges(faces)
    stitched, colliding = scene_data(folder)
    topology = Topology(faces, edges, len(positions[0]), stitched)
    body_faces = d["body_faces"] if colliding is None else colliding
    body_edges = mesh_edges(body_faces) if len(body_faces) else np.zeros((0, 2), int)
    index = np.arange(len(positions))[frames]
    looked = (index % body_stride == 0) if body_stride and len(body_faces) else np.zeros(len(index), bool)
    with ProcessPoolExecutor(jobs) as pool:
        found = list(pool.map(_frame, ((positions[i], faces, edges, d["body_positions"][i] if look else None,
                                        body_faces, body_edges) for i, look in zip(index, looked))))
    counts, seam, across, hop_counts, depths = [], 0, 0, {}, []
    for (e, f, depth), _ in found:
        hops = topology.rings(e, f)
        counts.append(int((hops > 0).sum()))
        seam += int((hops == 0).sum())
        across += int(np.isinf(hops).sum())
        for h in hops[np.isfinite(hops) & (hops > 0)]:
            hop_counts[int(h)] = hop_counts.get(int(h), 0) + 1
        depths.append(depth[hops > 0])
    counts, depths = np.array(counts), np.concatenate(depths)
    worst = int(counts.argmax())
    first = f"; {counts[0]} in the first frame (the asset)" if index[0] == 0 and counts[0] else ""
    print(f"{folder}: {(counts > 0).sum()} of {len(counts)} frames with crossings, worst {counts[worst]} at frame "
          f"{index[worst]} (t = {times[index[worst]]:.2f} s); between parts {across}, within "
          f"{counts.sum() - across}{first}")
    if seam:
        print(f"  not counted: {seam} between primitives that share a stitched vertex (a seam's slack)")
    if len(depths):
        print("  within, by rings apart: " + ", ".join(f"{h}: {n}" for h, n in sorted(hop_counts.items())))
        print(f"  depth [mm] median {1e3 * np.median(depths):.2f}, 90 % {1e3 * np.quantile(depths, 0.9):.2f}, "
              f"max {1e3 * depths.max():.2f}")
    body = np.array([-1 if n is None else n for _, n in found])
    if looked.any():
        hit = body[looked]
        print(f"  collider: {(hit > 0).sum()} of {looked.sum()} frames looked at with crossings, worst {hit.max()}")
    return counts, body


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", nargs="+")
    parser.add_argument("--frames", default="::", help="python slice of the saved frames, start:stop:step")
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--body", type=int, default=0, metavar="N",
                        help="also collider crossings, every N-th saved frame (tens of seconds a frame on garments)")
    args = parser.parse_args()
    frames = slice(*(int(s) if s else None for s in args.frames.split(":")))
    for folder in args.folders:
        report(folder, frames, args.jobs, args.body)
