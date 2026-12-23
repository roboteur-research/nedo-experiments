"""Inference step graphs: destroying one must not free memory that another live one replays with.

Run: CUDA_VISIBLE_DEVICES=3 TRITON_CACHE_DIR=$HOME/.cache/triton .venv/bin/python tests/test_graph_streams.py
(also pytest-compatible)
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")  # freed pages get unmapped

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bench.model_dynamics import Case, grid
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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
