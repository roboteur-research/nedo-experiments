"""The network's coarse level: clusters of any mesh, the training batch against single meshes, growing a checkpoint.

Run: CUDA_VISIBLE_DEVICES=3 .venv/bin/python tests/test_coarse.py  (also pytest-compatible)
"""
from dataclasses import asdict
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from examples.scenes import _sheet
from nedo.config import NetworkConfig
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


def test_training_batch_matches_single_meshes():
    """The bucket's packed graph (offsets, padding, coarse nodes) gives every mesh what it gets alone."""
    torch.manual_seed(0)
    network = LearnedOptimizer(**asdict(NetworkConfig(coarse=4))).to(DEV).train()
    torch.nn.init.normal_(network.coarse_level.direction_head[-1].weight, std=0.1)
    cases = []
    for resolution in (12, 20, 15):
        edges, vertices = _sheet_edges(resolution)
        history = History(torch.randn(1, vertices, 3, device=DEV), 1e-4 * torch.randn(1, vertices, 3, device=DEV),
                          torch.full((1, 1, 3), -9.0, device=DEV))
        pinned = torch.arange(vertices, device=DEV) < 2
        cases.append((torch.randn(vertices, 3, device=DEV), history, pinned, MeshGraph.build(edges, vertices, 4)))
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
    # The coarse level is part of that: without it the updates differ.
    with torch.no_grad():
        network.coarse_level.direction_head[-1].weight.zero_()
        gradient, history, pinned, graph = cases[0]
        without, _ = network(gradient=gradient[None], history=history, pinned=pinned, graph=graph)
    assert float((packed[0] - without[0]).abs().max()) > 1e-6


def test_grown_network_starts_as_the_checkpoint():
    plain = LearnedOptimizer(**asdict(NetworkConfig())).to(DEV)
    torch.nn.init.normal_(plain.direction_head[-1].weight, std=0.1)
    checkpoint = {"network": plain.state_dict(), "config": {"network": asdict(NetworkConfig())}}
    grown = LearnedOptimizer(**asdict(NetworkConfig(coarse=4))).to(DEV)
    new = load_grown(grown, checkpoint)
    assert len(new) == len(list(grown.coarse_level.parameters()))
    torch.nn.init.normal_(grown.coarse_level.direction_head[-1].weight, std=0.1)
    try:
        load_grown(grown, checkpoint)
    except ValueError:
        return
    raise AssertionError("a coarse level that changes the function was accepted")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
