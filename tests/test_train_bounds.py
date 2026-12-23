"""Training CUDA graphs: recapturing the optimizer graph, or destroying contact-query graphs, must not free memory
the batch graphs replay with; each family of graphs is captured on a stream of its own. The step scale's floor
passes gradients in training.

Run: CUDA_VISIBLE_DEVICES=3 .venv/bin/python tests/test_train_bounds.py  (also pytest-compatible)
"""
from dataclasses import asdict
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")  # as train.py: freed pages get unmapped

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from examples.scenes import _sheet
from nedo.collision.hash import Detector, _capture_stream
from nedo.config import PhysicsConfig, SolverConfig
from nedo.model import Material, ModelBuilder
from nedo.nn.network import MIN_LOG_SCALE, Floor, LearnedOptimizer, MeshGraph, packed_node_features
from nedo.state import History
from nedo.train import load_train_config
from nedo.train.batch import TrainingBatch
from nedo.train.runner import GraphedOptimizers, build_optimizers

DEV = torch.device("cuda")


def _workspaces(stream):
    """Addresses of the allocated cuBLAS-workspace-sized blocks on `stream`."""
    size = torch.backends.cuda.cublas_workspace_size()
    return {block["address"] for segment in torch.cuda.memory_snapshot() if segment["stream"] == stream.cuda_stream
            for block in segment["blocks"] if block["state"] == "active_allocated" and block["size"] == size}


def test_optimizer_recaptures_keep_bucket_workspace():
    """A batch without a static bucket (more than 16 shapes seen) takes the dynamic path, which swaps the gradient
    tensors, so the optimizer graph is recaptured twice. The buckets' graphs replay with the cuBLAS workspace of
    their capture stream, and destroying any graph captured on that stream frees it. With a new pool stream per
    optimizer capture, capture 32 landed on the buckets' stream (32 streams per pool); its destruction freed the
    workspace and the next capture's empty_cache unmapped it: the training crashes (Xid 31, write fault at the
    workspace) on the next backward replay that uses it."""
    config = load_train_config(ROOT / "train.yaml")
    network = LearnedOptimizer(**asdict(config.network)).to(DEV).train()
    optim = GraphedOptimizers(build_optimizers(network, config.train), network, DEV, batch_size=2)
    batch = TrainingBatch(network)
    bucket = batch._get_bucket(2, 30000, 200000, DEV)
    stream = batch._capture_stream
    held = _workspaces(stream)
    assert held, "bucket graphs captured without a cuBLAS workspace: the check below would test nothing"
    for step in range(40):  # 2 eager warm-up steps, then 38 captures, as many dynamic-path steps would cause
        if step % 2:
            network.zero_grad(set_to_none=True)
            for p in network.parameters():
                p.grad = torch.zeros_like(p)
        else:
            batch._ensure_static_grads()
        optim.step([p.grad for p in network.parameters()], 2)
    torch.cuda.synchronize()
    assert held <= _workspaces(stream), "optimizer recaptures freed the cuBLAS workspace of the bucket graphs"
    torch.cuda.empty_cache()
    bucket.fwd_graph.replay()
    bucket.bwd_graph.replay()
    torch.cuda.synchronize()



def test_graph_streams_are_their_own():
    """Bucket, optimizer and contact-query graphs each have a capture stream that the pool never hands out again
    (`torch.cuda.Stream()` cycles through 32 streams)."""
    config = load_train_config(ROOT / "train.yaml")
    network = LearnedOptimizer(**asdict(config.network)).to(DEV).train()
    optim = GraphedOptimizers(build_optimizers(network, config.train), network, DEV, batch_size=2)
    batch = TrainingBatch(network)
    batch._get_bucket(2, 30000, 200000, DEV)
    grads = batch._ensure_static_grads()
    for _ in range(3):
        optim.step(grads, 2)
    streams = {batch._capture_stream.cuda_stream, optim._stream.cuda_stream, _capture_stream(DEV).cuda_stream}
    assert len(streams) == 3
    pool = {torch.cuda.Stream(device=DEV).cuda_stream for _ in range(64)}
    assert not streams & pool


def test_query_graph_destruction_keeps_bucket_workspace():
    """Contact-query graphs are destroyed with their detector (or when a detector re-captures). With a pool stream
    per capture, the 32nd landed on the buckets' capture stream and its destruction freed their cuBLAS workspace."""
    config = load_train_config(ROOT / "train.yaml")
    network = LearnedOptimizer(**asdict(config.network)).to(DEV).train()
    batch = TrainingBatch(network)
    bucket = batch._get_bucket(2, 30000, 200000, DEV)
    held = _workspaces(batch._capture_stream)
    assert held, "bucket graphs captured without a cuBLAS workspace: the check below would test nothing"
    vertices, faces = _sheet(20, 0.5, 0.0)
    rest = torch.as_tensor(vertices, dtype=torch.float32, device=DEV)
    model = ModelBuilder(rest, torch.as_tensor(faces, device=DEV)).build(Material(), PhysicsConfig())
    solver = SolverConfig(vt_buffer_size=256, ee_buffer_size=512)
    for _ in range(40):
        detector = Detector(model, solver)
        detector.detect(rest, 0.02, capture=True)
        assert detector.captured_query.graph is not None
        del detector
    torch.cuda.synchronize()
    assert held <= _workspaces(batch._capture_stream), "destroyed query graphs freed the buckets' cuBLAS workspace"
    torch.cuda.empty_cache()
    bucket.fwd_graph.replay()
    bucket.bwd_graph.replay()
    torch.cuda.synchronize()


def test_floor_passes_gradient_to_the_controller():
    """The log step scale's floor is straight-through in training: at the floor, with the controller answering
    "smaller", the loss still reaches the controller (the clamp's own gradient is zero there, so a controller that
    stalled the solver was never corrected). Its value is the clamp's, in both network paths: inference is
    unchanged."""
    values = torch.linspace(MIN_LOG_SCALE - 3, MIN_LOG_SCALE + 3, 1001, device=DEV)
    assert torch.equal(Floor.apply(values), values.clamp_min(MIN_LOG_SCALE))
    torch.manual_seed(0)
    network = LearnedOptimizer().to(DEV)
    torch.nn.init.normal_(network.direction_head[-1].weight, std=0.1)
    torch.nn.init.normal_(network.scale_head[-1].weight, std=0.1)
    torch.nn.init.constant_(network.scale_head[-1].bias, -3.0)  # the controller answers about -2.8
    vertices = 64
    ring = torch.arange(vertices, device=DEV)
    graph = MeshGraph.build(torch.stack((torch.cat((ring, ring.roll(1))), torch.cat((ring.roll(1), ring)))), vertices)
    pinned = torch.zeros(vertices, dtype=torch.bool, device=DEV)
    gradient = torch.randn(1, vertices, 3, device=DEV)
    history = History(torch.randn_like(gradient), 1e-9 * torch.randn_like(gradient),
                      gradient.new_full((1, 1, 3), MIN_LOG_SCALE))
    lengths, node_ids = ring.new_full((1,), vertices), torch.zeros_like(ring)
    features, _ = packed_node_features(gradient=gradient[0], history=History(
        history.last_gradient[0], history.last_update[0], history.log_scale), pinned=pinned, lengths=lengths,
        node_ids=node_ids)
    for path in ("forward", "forward_packed"):
        network.zero_grad()
        if path == "forward":
            update, log_scale = network(gradient=gradient, history=history, pinned=pinned, graph=graph)
            update, log_scale = update[0], log_scale.log_scale
        else:
            update, log_scale = network.forward_packed(features, graph, history.log_scale, lengths, node_ids)
        assert torch.equal(log_scale, history.log_scale), path  # at the floor, as clamped
        ((gradient[0] + update) ** 2).sum().backward()  # an energy whose gradient at the start is `gradient`
        controller = network.scale_head[-1].bias.grad
        assert bool(torch.isfinite(controller).all()) and float(controller.abs().sum()) > 0, (path, controller)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
