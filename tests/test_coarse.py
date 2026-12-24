"""The network's coarse level: clusters of any mesh, the training batch against single meshes, growing a checkpoint,
the fused kernels against the PyTorch network (groups included) and in a captured cloth + tet scene.

Run: CUDA_VISIBLE_DEVICES=3 .venv/bin/python tests/test_coarse.py  (also pytest-compatible)
"""
from dataclasses import asdict
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from examples.scenes import _sheet
from nedo.config import NetworkConfig, load_checkpoint
from nedo.nn.fused import FusedOptimizer
from nedo.nn.network import LearnedOptimizer, MeshGraph
from nedo.state import History
from nedo.train.batch import TrainingBatch
from nedo.train.runner import load_grown

DEV = torch.device("cuda")


def _sheet_edges(resolution):
    """Directed edges with loops of a sheet, as `Solver` builds them; vertex count."""
    vertices, faces = _sheet(resolution, 0.5, 0.0)
    faces = torch.as_tensor(faces, device=DEV)
    pairs = torch.cat((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    loops = torch.arange(len(vertices), device=DEV).expand(2, -1)
    return torch.unique(torch.cat((pairs.T, pairs.T.flip(0), loops), dim=1), dim=1), len(vertices)


def _hops(edges, vertices, source):
    distance = torch.full((vertices,), -1, device=DEV)
    distance[source] = 0
    for d in range(vertices):
        reached = edges[1][(distance[edges[0]] == d) & (distance[edges[1]] < 0)]
        if not len(reached):
            break
        distance[reached] = d + 1
    return distance


def test_clusters():
    edges, vertices = _sheet_edges(20)
    graph = MeshGraph.build(edges, vertices, 4)
    nodes = len(graph.coarse.row_ptr) - 1
    sizes = torch.bincount(graph.cluster, minlength=nodes)
    assert vertices / 30 < nodes < vertices / 8 and int(sizes.min()) > 0
    for node in range(nodes):  # every cluster hangs together, with every vertex less than 4 edges from its seed
        members = graph.cluster == node
        inside = edges[:, members[edges[0]] & members[edges[1]]]
        distance = _hops(inside, vertices, int(members.nonzero()[0]))[members]
        assert int(distance.min()) >= 0 and int(distance.max()) <= 6
    # Two sheets without a common edge, spacing beyond their size: one node each.
    both = torch.cat((edges, edges + vertices), dim=1)
    graph = MeshGraph.build(both, 2 * vertices, 10 ** 6)
    assert graph.cluster.tolist() == [0] * vertices + [1] * vertices
    assert graph.coarse.neighbors.tolist() == [0, 1]
    # A hierarchy: the second level clusters the first level's nodes.
    edges, vertices = _sheet_edges(40)
    graph = MeshGraph.build(edges, vertices, [4, 4])
    first, second = len(graph.coarse.row_ptr) - 1, len(graph.coarse.coarse.row_ptr) - 1
    assert graph.coarse.coarse.cluster is None and len(graph.coarse.cluster) == first
    assert first / 30 < second < first / 6 and int(torch.bincount(graph.coarse.cluster, minlength=second).min()) > 0


def test_training_batch_matches_single_meshes(coarse=4):
    """The bucket's packed graph (offsets, padding, coarse nodes) gives every mesh what it gets alone."""
    torch.manual_seed(0)
    network = LearnedOptimizer(**asdict(NetworkConfig(coarse=coarse))).to(DEV).train()
    level = network
    while hasattr(level, "coarse_level"):
        level = level.coarse_level
        torch.nn.init.normal_(level.direction_head[-1].weight, std=0.1)
    cases = []
    for resolution in (12, 20, 15):
        edges, vertices = _sheet_edges(resolution)
        history = History(torch.randn(1, vertices, 3, device=DEV), 1e-4 * torch.randn(1, vertices, 3, device=DEV),
                          torch.full((1, 1, 3), -9.0, device=DEV))
        pinned = torch.arange(vertices, device=DEV) < 2
        cases.append((torch.randn(vertices, 3, device=DEV), history, pinned, MeshGraph.build(edges, vertices, coarse)))
    sizes = [len(gradient) for gradient, *_ in cases]
    bucket = TrainingBatch(network)._get_bucket(len(cases), sum(sizes), sum(len(c[3].neighbors) for c in cases), DEV)
    bucket.pack_inputs([SimpleNamespace(history=history) for _, history, _, _ in cases],
                       [SimpleNamespace(solver=SimpleNamespace(model=SimpleNamespace(pinned=pinned)))
                        for _, _, pinned, _ in cases], sizes, [graph for *_, graph in cases], sum(sizes))
    bucket.gradient[:sum(sizes)] = torch.cat([gradient for gradient, *_ in cases])
    bucket.fwd_graph.replay()
    packed = bucket.updates[:sum(sizes)].detach().split(sizes)
    for (gradient, history, pinned, graph), update in zip(cases, packed):
        with torch.no_grad():
            alone, _ = network(gradient=gradient[None], history=history, pinned=pinned, graph=graph)
        assert torch.allclose(update, alone[0], rtol=1e-3, atol=1e-9), float((update - alone[0]).abs().max())
    # The (coarsest) coarse level is part of that: without it the updates differ.
    with torch.no_grad():
        level.direction_head[-1].weight.zero_()
        gradient, history, pinned, graph = cases[0]
        without, _ = network(gradient=gradient[None], history=history, pinned=pinned, graph=graph)
    assert float((packed[0] - without[0]).abs().max()) > 1e-6


def test_training_batch_three_levels():
    test_training_batch_matches_single_meshes([4, 4])


def test_grown_network_starts_as_the_checkpoint(start=0, grown=4):
    plain = LearnedOptimizer(**asdict(NetworkConfig(coarse=start))).to(DEV)
    for head in (plain.direction_head, *([plain.coarse_level.direction_head] if start else [])):
        torch.nn.init.normal_(head[-1].weight, std=0.1)
    checkpoint = {"network": plain.state_dict(), "config": {"network": asdict(NetworkConfig(coarse=start))}}
    grown = LearnedOptimizer(**asdict(NetworkConfig(coarse=grown))).to(DEV)
    new = load_grown(grown, checkpoint)
    level = grown.coarse_level.coarse_level if start else grown.coarse_level
    assert len(new) == len(list(level.parameters()))
    torch.nn.init.normal_(level.direction_head[-1].weight, std=0.1)
    try:
        load_grown(grown, checkpoint)
    except ValueError:
        return
    raise AssertionError("a coarse level that changes the function was accepted")


def test_third_level_grown_from_two():
    test_grown_network_starts_as_the_checkpoint(4, [4, 4])


def _grown_released():
    """The released network with a coarse level whose output is not zero: a realistic fine level, a coarse one
    that matters (16-62 % of the largest update)."""
    torch.manual_seed(0)
    network = LearnedOptimizer(**asdict(NetworkConfig(coarse=4))).to(DEV).eval()
    load_grown(network, load_checkpoint(ROOT / "checkpoints/2026-12-08.pt"))
    torch.nn.init.normal_(network.coarse_level.direction_head[-1].weight, std=0.1)
    return network


def test_fused_two_level():
    """The fused kernels with a coarse level give the PyTorch network's update, per optimizer group, to FP16
    rounding; the coarse level's own part of it too; groups stay independent."""
    from test_mixed import mixed_model
    network = _grown_released()
    model, _, _, _, cloth = mixed_model()
    sheet_edges, sheet = _sheet_edges(40)
    tet_edges = model.graph_edges[model.graph_edges[:, 0] >= cloth] - cloth
    loops = torch.arange(len(model.rest) - cloth, device=DEV).expand(2, -1)
    tet_edges = torch.cat((tet_edges.T, tet_edges.T.flip(0), loops), dim=1)
    # One group (a sheet), and two (that sheet and a soft ball, as one scene).
    meshes = [(sheet_edges, sheet), (tet_edges, len(model.rest) - cloth)]
    graphs = [MeshGraph.build(edges, vertices, 4) for edges, vertices in meshes]
    random = torch.Generator().manual_seed(1)
    head = network.coarse_level.direction_head[-1].weight.detach().clone()
    for count in (1, 2):
        sizes = [vertices for _, vertices in meshes[:count]]
        bounds = [(sum(sizes[:i]), sum(sizes[:i + 1])) for i in range(count)]
        total = bounds[-1][1]
        noise = [torch.randn(1, total, 3, generator=random).to(DEV) for _ in range(3)]
        gradient = noise[0]
        gradient[:, sheet:] *= 100.0
        history = History(noise[1], 1e-4 * noise[2], torch.full((1, count, 3), -9.0, device=DEV))
        pinned = torch.arange(total, device=DEV) < 40

        def updates(head):
            with torch.no_grad():
                network.coarse_level.direction_head[-1].weight.copy_(head)
                fused, after = FusedOptimizer(network, graphs[:count], bounds)(
                    gradient=gradient, history=history, pinned=pinned, graph=None)
                alone = [network(gradient=gradient[:, a:b], pinned=pinned[a:b], graph=graph, history=History(
                    history.last_gradient[:, a:b], history.last_update[:, a:b], history.log_scale[:, i:i + 1]))
                    for i, ((a, b), graph) in enumerate(zip(bounds, graphs))]
            return fused, after, alone

        fused, after, alone = updates(head)
        fused_off, _, alone_off = updates(torch.zeros_like(head))
        for i, (a, b) in enumerate(bounds):
            update, log_scale = alone[i][0][0], alone[i][1].log_scale[0, 0]
            # Measured 2.5-3.2e-3 (trained two-level network: 6-9e-3; plain networks 2-6e-3): FP16 hidden features.
            error = float((fused[0, a:b] - update).abs().max() / update.abs().max())
            assert error < 2e-2, (count, i, error)
            assert float((after.log_scale[0, i] - log_scale).abs().max()) < 1e-2
            # The coarse level's part of the update (FP16 rounding of the fine level cancels): measured 1-2e-3.
            effect, expected = fused[0, a:b] - fused_off[0, a:b], update - alone_off[i][0][0]
            assert float((expected.abs().max() / update.abs().max())) > 0.05  # it matters
            error = float((effect - expected).abs().max() / expected.abs().max())
            assert error < 2e-2, (count, i, error)
    # Groups stay independent: a louder ball leaves the sheet's update as it was, bit for bit.
    gradient[:, sheet:] *= 1000.0
    with torch.no_grad():
        network.coarse_level.direction_head[-1].weight.copy_(head)
        louder, louder_after = FusedOptimizer(network, graphs, bounds)(
            gradient=gradient, history=history, pinned=pinned, graph=None)
    assert torch.equal(louder[:, :sheet], fused[:, :sheet])
    assert torch.equal(louder_after.log_scale[:, 0], after.log_scale[:, 0])


def test_two_level_scene_in_the_step_graph():
    """A cloth + tet scene (optimizer groups, each with its coarse level) runs with a two-level network through the
    captured step graph. With the coarse head at zero it is the released network (its update the same bit for bit),
    so the scene must move as with that one."""
    from infer import Simulation, load_plan_and_scene
    network = _grown_released()
    with torch.no_grad():
        network.coarse_level.direction_head[-1].weight.zero_()
    ball = "[{radius: 0.06, cells: 8, centre: [0.0, 0.62, 0.0]}]"
    plan, config, scene = load_plan_and_scene(
        ROOT / "examples/configs/jelly.yaml", DEV,
        ["scene.pin=two_corners", "scene.sheet_height=0.5", "scene.resolution=31", f"scene.balls={ball}"])
    positions = []
    with tempfile.TemporaryDirectory() as folder:
        weights = Path(folder) / "two-level.pt"
        torch.save({"network": network.state_dict(), "config": {"network": asdict(NetworkConfig(coarse=4))}}, weights)
        for path in (weights, ROOT / "checkpoints/2026-12-08.pt"):
            sim = Simulation(plan, config, scene, path)
            sim.advance(90)  # the ball lands on the sheet at ~0.1 s
            positions.append(sim.state.positions.clone())
            if path == weights:
                solver = sim.solver
                assert len(solver.group_bounds) == 2 and solver.iteration_graph is not None
                assert solver.iteration_graph.network.coarse
    # Two identical runs differ by ~0.3 mm here (test_mixed): the solve is not bitwise deterministic.
    assert float((positions[0] - positions[1]).norm(dim=1).square().mean().sqrt()) < 2e-3


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
