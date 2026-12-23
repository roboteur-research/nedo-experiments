"""The evaluation state set rests on this: a snapshot put back gives the same time step (`bench/eval_states.py`).

Run: CUDA_VISIBLE_DEVICES=3 TRITON_CACHE_DIR=$HOME/.cache/triton .venv/bin/python tests/test_eval_states.py
(also pytest-compatible)
"""
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))

import eval_states as es

WEIGHTS = ROOT / "checkpoints/2026-12-08.pt"
K = 5


def _step(sim, snap, history):
    """End positions of the step from `snap` with the network history `history`."""
    es.iterate(sim, es.open_step(sim, snap, history), K)
    return sim.state.candidate.clone()


@torch.no_grad()
def test_snapshot_restores_the_step():
    """Two sheets sliding off the sphere on each other (collider slip, cloth-cloth stick points, barrier load).
    The step from a snapshot put back after the simulation has moved on ends where it ended the first time, to
    the noise of repeating a step (rms 0.04 um at K = 5, largest 0.2-0.3; at K = 15 0.07 and 0.6-1.5); without
    the stick points it does not."""
    with tempfile.TemporaryDirectory() as directory:
        frozen = es.Frozen(Path(directory))
        frozen.freeze(["sphere"])
        sim, _ = frozen.build("sphere", ["scene.layers=2", "scene.resolution=31", "scene.side=0.7",
                                         "scene.settle_seconds=10"], WEIGHTS, K, eager=True)
    sim.advance(150)
    snap, history = es.snapshot(sim), sim.state.history.clone()
    assert sim.solver.base_energy.stick_points()[0] > 50 and float(snap["body_slip"].abs().max()) > 0
    first = _step(sim, snap, history)
    es.restore(sim, snap)
    sim.advance(30)  # every piece of state moves on
    again = _step(sim, snap, history)
    sim.advance(30)
    es.restore(sim, snap)
    sim.solver.base_energy.clear_stick_points()
    sim.state.history = history.clone()
    control = es.next_control(sim)
    sim.solver.prepare(sim.state, control)
    es.iterate(sim, control, K)
    rms = lambda difference: 1e6 * float(difference.square().sum(1).mean().sqrt())
    exact, without = rms(again - first), rms(sim.state.candidate - first)
    print(f"rms difference of the step's end: restored {exact:.3f} um, without stick points {without:.2f} um")
    assert exact < 0.2 and without > 10 * exact, (exact, without)


if __name__ == "__main__":
    test_snapshot_restores_the_step()
    print("ok")
