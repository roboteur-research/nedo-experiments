"""Penetration check for a mixed cloth + tet rollout: signed distance of every tet-body vertex to the cloth surface.

    python bench/mixed_report.py outputs/trampoline

Cloth is component 0, the bodies 1.. . A body that starts on one side of the cloth must stay there, so the sign of
the distance along the cloth normal may not flip. Prints the smallest same-side distance per body.
"""
import sys

import numpy as np
from scipy.spatial import cKDTree
import trimesh

NEAR = 0.02  # only vertices this close to the cloth are judged [m]
CANDIDATES = 12  # nearest cloth triangles (by centroid) tested per vertex

data = np.load(f"{sys.argv[1]}/rollout.npz")
positions, times, component, faces = data["positions"], data["times"], data["component_id"], data["faces"]
cloth_faces = faces[component[faces[:, 0]] == 0]
bodies = np.unique(component)[1:]
side = {}
worst = {body: (np.inf, 0.0) for body in bodies}
flipped = {body: 0 for body in bodies}
for frame in range(len(times)):
    triangles = positions[frame][cloth_faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    tree = cKDTree(triangles.mean(1))
    for body in bodies:
        points = positions[frame, component == body]
        _, candidates = tree.query(points, k=CANDIDATES)
        repeated = np.repeat(points, CANDIDATES, axis=0)
        closest = trimesh.triangles.closest_point(triangles[candidates.ravel()], repeated)
        distance = np.linalg.norm(repeated - closest, axis=1).reshape(len(points), CANDIDATES)
        best = distance.argmin(1)
        rows = np.arange(len(points))
        offset = points - closest.reshape(len(points), CANDIDATES, 3)[rows, best]
        signed = np.einsum("ij,ij->i", offset, normals[candidates[rows, best]])
        if frame == 0:
            side[body] = np.sign(np.median(signed))
        # Judge a vertex only where it faces the triangle: beside an edge the projection on the normal says nothing.
        near = (distance[rows, best] < NEAR) & (np.abs(signed) > 0.5 * distance[rows, best])
        if near.any():
            same_side = side[body] * signed[near]
            flipped[body] += int((same_side < -1e-4).sum())
            if same_side.min() < worst[body][0]:
                worst[body] = (float(same_side.min()), float(times[frame]))
for body in bodies:
    print(f"body {body}: min distance to cloth {1e3 * worst[body][0]:.2f} mm at t = {worst[body][1]:.2f} s; "
          f"vertex-frames on the wrong side: {flipped[body]}")
