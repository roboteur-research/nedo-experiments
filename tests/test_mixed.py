"""Mixed cloth + tet models and per-body optimizer groups.

Run: CUDA_VISIBLE_DEVICES=3 .venv/bin/python tests/test_mixed.py  (also pytest-compatible)
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from examples.scenes import _sheet, _soft_ball
from infer import Simulation, load_plan_and_scene
from nedo.config import Material, PhysicsConfig, TetMaterial, inference_weights, load_checkpoint
from nedo.energy import Energy
from nedo.model import ModelBuilder, TetModelBuilder
from nedo.nn.fused import FusedOptimizer, GroupedOptimizer
from nedo.nn.network import LearnedOptimizer, MeshGraph
from nedo.state import History

DEV = torch.device("cuda")
WEIGHTS = ROOT / "checkpoints/2026-12-08.pt"


def mixed_model():
    sheet, faces = _sheet(9, 0.2, 0.3)
    ball, tets = _soft_ball(4, 0.05)
    rest = torch.as_tensor(np.concatenate((sheet, ball)), dtype=torch.float32, device=DEV)
    faces = torch.as_tensor(faces, device=DEV)
    tets = torch.as_tensor(tets + len(sheet), device=DEV)
    cloth, tet = Material(density=0.3), TetMaterial(density=900.0)
    model = TetModelBuilder(rest, tets, cloth_faces=faces).build(tet, PhysicsConfig(), cloth_material=cloth)
    return model, rest, faces, tets, len(sheet)


def test_mixed_model():
    model, rest, faces, tets, cloth_vertices = mixed_model()
    cloth_only = ModelBuilder(rest[:cloth_vertices], faces).build(Material(density=0.3), PhysicsConfig())
    tet_only = TetModelBuilder(rest[cloth_vertices:], tets - cloth_vertices).build(TetMaterial(density=900.0), PhysicsConfig())
    # Cloth triangles lead, the tets' boundary follows; everything else is the two models side by side.
    assert torch.equal(model.faces[:len(faces)], faces)
    assert len(model.faces) == len(faces) + len(tet_only.faces)
    assert (model.face_area[:len(faces)] > 0).all() and (model.face_area[len(faces):] == 0).all()
    assert len(model.edges) == len(cloth_only.edges) + len(tet_only.edges)
    assert len(model.bending_indices) == len(cloth_only.bending_indices)
    assert torch.allclose(model.vertex_mass, torch.cat((cloth_only.vertex_mass, tet_only.vertex_mass)))
    assert Energy(model).cloth_faces == len(faces)
    assert Energy(tet_only).cloth_faces == 0 and Energy(cloth_only).cloth_faces == len(faces)


def _graph(edges, vertices):
    loops = torch.arange(vertices, device=DEV).expand(2, -1)
    return MeshGraph.build(torch.cat((edges.T, edges.T.flip(0), loops), dim=1), vertices)


def test_groups_are_independent():
    """A group's update depends only on its own gradient, and equals what the network gives for it alone."""
    weights = inference_weights(load_checkpoint(WEIGHTS))
    network = LearnedOptimizer(**weights["config"]["network"]).to(DEV).eval()
    network.load_state_dict(weights["network"])
    model, _, _, _, cloth_vertices = mixed_model()
    total = len(model.rest)
    graph_edges = model.graph_edges
    cloth_edges = graph_edges[graph_edges[:, 0] < cloth_vertices]
    tet_edges = graph_edges[graph_edges[:, 0] >= cloth_vertices] - cloth_vertices
    graphs = [_graph(cloth_edges, cloth_vertices), _graph(tet_edges, total - cloth_vertices)]
    grouped = GroupedOptimizer(network, graphs, [(0, cloth_vertices), (cloth_vertices, total)])

    generator = torch.Generator().manual_seed(0)
    gradient = torch.randn((1, total, 3), generator=generator).to(DEV)
    pinned = torch.zeros(total, dtype=torch.bool, device=DEV)

    def history():
        zero = torch.zeros((1, total, 3), device=DEV)
        return History(zero.clone(), zero.clone(), torch.full((1, 2, 3), -9.0, device=DEV))

    update, after = grouped(gradient=gradient, history=history(), pinned=pinned, graph=None)
    louder = gradient.clone()
    louder[:, cloth_vertices:] *= 1000.0
    update_louder, after_louder = grouped(gradient=louder, history=history(), pinned=pinned, graph=None)
    assert torch.equal(update[:, :cloth_vertices], update_louder[:, :cloth_vertices])
    assert torch.equal(after.log_scale[:, 0], after_louder.log_scale[:, 0])
    assert torch.isfinite(update).all() and update.abs().max() > 0

    alone = FusedOptimizer(network, graphs[0], cloth_vertices)
    zero = torch.zeros((1, cloth_vertices, 3), device=DEV)
    update_alone, _ = alone(
        gradient=gradient[:, :cloth_vertices].contiguous(),
        history=History(zero.clone(), zero.clone(), torch.full((1, 1, 3), -9.0, device=DEV)),
        pinned=pinned[:cloth_vertices], graph=None)
    assert torch.equal(update[:, :cloth_vertices], update_alone)


def _hanging_sheet(balls: str, groups: bool = True):
    overrides = ["scene.pin=two_corners", "scene.sheet_height=0.5", "scene.resolution=31", f"scene.balls={balls}",
                 f"scene.groups={str(groups).lower()}"]
    plan, config, scene = load_plan_and_scene(ROOT / "examples/configs/jelly.yaml", DEV, overrides)
    sim = Simulation(plan, config, scene, WEIGHTS)
    sim.advance(90)  # 0.3 s: the ball (if any) lands at 0.22 s
    return sim.state.positions[:31 * 31].clone()


def test_cloth_unaffected_by_distant_ball():
    """A soft ball bouncing 0.6 m away must not change how a hanging sheet swings (they never touch)."""
    ball = "[{radius: 0.06, cells: 8, centre: [0.6, 0.3, 0.0]}]"
    alone = _hanging_sheet("[]")
    grouped = _hanging_sheet(ball)
    def rms(positions):
        return float((positions - alone).norm(dim=1).square().mean().sqrt())

    # Measured: 0.3 mm between two identical runs (the solve is not bitwise deterministic), 0.3 mm grouped.
    assert rms(grouped) < 2e-3, rms(grouped)
    # Without groups the ball's impact drowns the cloth's gradient (measured 3.5-8 mm): the failure the groups fix.
    assert rms(_hanging_sheet(ball, groups=False)) > 5 * rms(grouped)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
