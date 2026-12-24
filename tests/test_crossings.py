"""Nothing passes through anything: no edge of a sheet through a triangle of the same sheet (bench/crossings.py).

One coarse sheet (22 mm cells, soft legacy bending) dropped onto the sphere folds tightly where it lands; with
`solver.filter_rings: 2` neighbouring triangles one ring apart are left out of contact detection and DAT and fold
through each other within 0.5 s. `sphere.yaml` keeps them in (`filter_rings: 1`).

Run: CUDA_VISIBLE_DEVICES=3 .venv/bin/python tests/test_crossings.py  (also pytest-compatible)
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

from crossings import crossings, mesh_edges
from infer import Simulation, load_plan_and_scene

DEV = torch.device("cuda")
WEIGHTS = ROOT / "checkpoints/2026-12-08.pt"


def _crossings_while_landing(overrides=()):
    """Most crossings seen in any of the frames every 10 steps over the first 0.6 s."""
    plan, config, scene = load_plan_and_scene(ROOT / "examples/configs/sphere.yaml", DEV,
                                              ["scene.layers=1", *overrides])
    sim = Simulation(plan, config, scene, WEIGHTS)
    faces = sim.model.faces.cpu().numpy()
    edges = mesh_edges(faces)
    worst = 0
    for _ in range(18):
        sim.advance(10)
        worst = max(worst, len(crossings(sim.state.positions.cpu().numpy(), faces, edges)[0]))
    return worst


def test_sheet_does_not_cross_itself():
    assert _crossings_while_landing() == 0
    # The control: without detection between neighbours one ring apart the same drop does cross itself (12-36 at
    # worst in 3 runs of the scene). If this stops failing the case no longer tests anything.
    assert _crossings_while_landing(["solver.filter_rings=2"]) > 0


def test_rings_count_stitches():
    """Two panels sewn along an edge are one part, and an edge and a triangle across the seam that share a
    stitched vertex are 0 rings apart (never detected, like those sharing a vertex); one sewn into the middle of
    an edge belongs to that edge."""
    import numpy as np
    from crossings import Topology

    # panel A: 0 1 2 / 1 3 2 (seam 2-3); panel B: 4 5 6 / 5 7 6, vertex 4 sewn to 2, 5 to 3, 8 into edge 4-5
    faces = np.array([[0, 1, 2], [1, 3, 2], [4, 5, 6], [5, 7, 6], [4, 8, 9]])
    edges = mesh_edges(faces)
    edge = lambda a, b: int(np.flatnonzero((edges == sorted((a, b))).all(1))[0])
    plain = Topology(faces, edges, 10)
    sewn = Topology(faces, edges, 10, (np.array([[4, 2, 3], [5, 2, 3], [8, 4, 5]]), np.array([0.0, 1.0, 0.5])))
    pairs = np.array([edge(0, 2), edge(1, 3), edge(0, 1)]), np.array([2, 3, 3])
    assert np.isinf(plain.rings(*pairs)).all()
    assert sewn.rings(*pairs).tolist() == [0, 0, 1]
    assert sewn.rings(np.array([edge(8, 9)]), np.array([1])).tolist() == [0]


if __name__ == "__main__":
    test_rings_count_stitches()
    test_sheet_does_not_cross_itself()
    print("ok")
