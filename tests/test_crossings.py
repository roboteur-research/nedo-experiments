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


if __name__ == "__main__":
    test_sheet_does_not_cross_itself()
    print("ok")
