"""Graph lifetimes in inference: destroying a step graph must not free memory that another live one replays
with, and no graph may be destroyed by a garbage collection during a capture.

Run: CUDA_VISIBLE_DEVICES=3 TRITON_CACHE_DIR=$HOME/.cache/triton .venv/bin/python tests/test_graph_streams.py
(also pytest-compatible)
"""
import gc
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")  # freed pages get unmapped

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bench.model_dynamics import Case, grid
from examples.scenes import _sheet
from nedo.collision.hash import Detector, GridQuery
from nedo.config import PhysicsConfig, SolverConfig
from nedo.model import Material, ModelBuilder
from nedo.nn.network import LearnedOptimizer

DEV = torch.device("cuda")


def _workspaces():
    """Addresses of the allocated cuBLAS-workspace-sized blocks on streams other than the default one."""
    size = torch.backends.cuda.cublas_workspace_size()
    return {block["address"] for segment in torch.cuda.memory_snapshot() if segment["stream"] != 0
            for block in segment["blocks"] if block["state"] == "active_allocated" and block["size"] == size}


def _simulation():
    rest, faces = grid(8, 8, 0.1, 0.1)
    sim = Case(rest, faces, rest, np.zeros_like(rest)).simulation(4)
    sim.solver.network = LearnedOptimizer(width=32).to(DEV).eval()  # not fusable: its graph uses cuBLAS
    sim.advance(2)
    return sim


def test_rebuilds_keep_live_workspace():
    """A step graph replays with the cuBLAS workspace of its capture stream, and destroying any graph captured on
    that stream frees it. On PyTorch's pool streams (32, round robin) the 32nd rebuild after it landed on its
    stream; replaying it then wrote into unmapped memory (Xid 31, illegal memory access)."""
    live = _simulation()
    torch.cuda.synchronize()
    held = _workspaces()
    assert held, "step graph captured without a cuBLAS workspace: the check below would test nothing"
    for _ in range(40):  # as many rebuilds in the viewer, or scenes in eval_network
        _simulation()
    torch.cuda.synchronize()
    assert held <= _workspaces(), "destroyed step graphs freed the cuBLAS workspace of a live one"
    torch.cuda.empty_cache()
    live.advance(2)
    torch.cuda.synchronize()


def _detector():
    vertices, faces = _sheet(20, 0.5, 0.0)
    rest = torch.as_tensor(vertices, dtype=torch.float32, device=DEV)
    model = ModelBuilder(rest, torch.as_tensor(faces, device=DEV)).build(Material(), PhysicsConfig())
    detector = Detector(model, SolverConfig(vt_buffer_size=256, ee_buffer_size=512))
    return detector, rest


def test_no_collection_during_capture():
    """A collection that runs while a graph is being captured and frees a dropped graph destroys it
    (`CUDAGraph::reset`), which CUDA does not permit while a stream is capturing: the capture fails. Here the
    garbage is a captured contact query held in a cycle; the capture of the next one collects where an automatic
    collection could run (any allocation), if automatic collection is on."""
    calculate = GridQuery.calculate

    def collecting(query):
        if torch.cuda.is_current_stream_capturing() and gc.isenabled():
            gc.collect()
        calculate(query)

    dropped, rest = _detector()
    dropped.detect(rest, 0.02, capture=True)
    dropped.cycle = dropped
    del dropped
    detector, rest = _detector()
    GridQuery.calculate = collecting
    try:
        detector.detect(rest, 0.02, capture=True)
    finally:
        GridQuery.calculate = calculate
    torch.cuda.synchronize()
    assert detector.captured_query.graph is not None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
