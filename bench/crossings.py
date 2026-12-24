"""Does anything pass through anything: edges of the deformable mesh through its triangles, per saved frame.

    python bench/crossings.py outputs/sphere [outputs/two-layers ...] [--frames 0:181:10] [--jobs 16]

For every edge and every triangle sharing no vertex with it, an exact-in-spirit test in float64 (signed volumes;
touching and coplanar cases count as no crossing). Prints per rollout the frames with crossings, the worst frame,
crossings between components (layers, bodies) and within one, and how many mesh edges ("rings") apart the two
primitives are (0 = would share a vertex; 1 = an edge of one touches a neighbour of the other, which
`solver.filter_rings: 2` keeps out of contact detection).
Depth of a crossing: the shorter part of the edge beyond the triangle's plane, along the normal.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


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


def collider_crossings(x, faces, body, body_faces):
    """Is the deformable mesh cut by a collider mesh in one frame: (its edges through collider triangles, collider
    edges through its triangles), each as `crossings` returns them, with ids into `mesh_edges(faces)` / `body_faces`
    and `mesh_edges(body_faces)` / `faces`. The first is what a vertex-only barrier lets happen; the second also
    catches a collider corner through a face."""
    both = np.concatenate((x, body))
    return (crossings(both, body_faces + len(x), mesh_edges(faces)),
            crossings(both, faces, mesh_edges(body_faces) + len(x)))


def rings(faces, edges, vertex_count, e, f, limit=6):
    """Mesh-edge hops between the closest vertices of each (edge, face) pair; limit + 1 beyond, inf across parts."""
    graph = sparse.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(vertex_count,) * 2).tocsr()
    sources = np.unique(edges[e])
    if not len(sources):
        return np.zeros(0)
    dist = dijkstra(graph, directed=False, indices=sources, unweighted=True, limit=limit)
    row = np.searchsorted(sources, edges[e])
    hops = np.min([dist[row[:, i]][np.arange(len(e)), faces[f][:, j]] for i in range(2) for j in range(3)], axis=0)
    return hops


def _frame(args):
    x, faces, edges = args
    return crossings(x, faces, edges)


def report(folder, frames, jobs):
    d = np.load(Path(folder) / "rollout.npz")
    positions, faces, component = d["positions"], d["faces"], d["component_id"]
    edges = mesh_edges(faces)
    index = np.arange(len(positions))[frames]
    with ProcessPoolExecutor(jobs) as pool:
        found = list(pool.map(_frame, ((positions[i], faces, edges) for i in index)))
    counts, across, hop_counts, depths = [], 0, {}, []
    for e, f, depth in found:
        hops = rings(faces, edges, len(component), e, f)
        counts.append(len(e))
        across += int(np.isinf(hops).sum())
        for h in hops[np.isfinite(hops)]:
            hop_counts[int(h)] = hop_counts.get(int(h), 0) + 1
        depths.append(depth[np.isfinite(hops)])
    counts, depths = np.array(counts), np.concatenate(depths)
    worst = int(counts.argmax())
    print(f"{folder}: {(counts > 0).sum()} of {len(counts)} frames with crossings, worst {counts[worst]} at frame "
          f"{index[worst]} (t = {d['times'][index[worst]]:.2f} s); between components {across}, within "
          f"{counts.sum() - across}")
    if len(depths):
        print("  within, by rings apart: " + ", ".join(f"{h}: {n}" for h, n in sorted(hop_counts.items())))
        print(f"  depth [mm] median {1e3 * np.median(depths):.2f}, 90 % {1e3 * np.quantile(depths, 0.9):.2f}, "
              f"max {1e3 * depths.max():.2f}")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", nargs="+")
    parser.add_argument("--frames", default="::", help="python slice of the saved frames, start:stop:step")
    parser.add_argument("--jobs", type=int, default=16)
    args = parser.parse_args()
    frames = slice(*(int(s) if s else None for s in args.frames.split(":")))
    for folder in args.folders:
        report(folder, frames, args.jobs)
