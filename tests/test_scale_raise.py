"""The first step after rest: `solver.scale_raise` lets the step scale climb back in one iteration, and leaves rest
alone (`nedo.nn.network.secant_raise`).

Run: CUDA_VISIBLE_DEVICES=3 TRITON_CACHE_DIR=$HOME/.cache/triton .venv/bin/python tests/test_scale_raise.py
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
K = 15
RAISE = 6.0


def _raises(sim):
    """Hook the network of `sim` (eager path): the list it returns gets, per network call, the largest raise of
    the log step scale (over groups and axes)."""
    rows, update = [], sim.solver.network_update

    def network_update(inputs):
        out, history = update(inputs)
        rows.append(float((history.log_scale - inputs["history"].log_scale).max()))
        return out, history

    sim.solver.network_update = network_update
    return rows


@torch.no_grad()
def test_first_step_after_rest():
    """A sheet at rest on top of the sphere gets a bump of upward velocity (0.5 m/s at its centre). Without the
    secant raise the step scale climbs back by its +1 per iteration (4-5 iterations of the step's 15); with it,
    one iteration raises it by what is missing, and the step ends closer to its converged answer (measured
    0.2-0.45 of the error). At rest the raise never acts: no iteration raises the scale by more than the
    controller's own +1. The fused kernels and the PyTorch network give the same raise."""
    cap = [*es.CAP, "material.tri_ke=10", "material.tri_ka=20"]
    with tempfile.TemporaryDirectory() as directory:
        frozen = es.Frozen(Path(directory))
        frozen.freeze(["sphere"])
        build = lambda eager, scale_raise: frozen.build(
            "sphere", [*cap, f"solver.scale_raise={scale_raise}"], WEIGHTS, K, eager=eager)[0]
        resting = build(False, 0.0)
        off, on = build(True, 0.0), build(True, RAISE)
    resting.advance(1200)
    rest, history = es.snapshot(resting), resting.state.history.clone()
    model = resting.model
    distance = (model.rest - model.rest.mean(0)).norm(dim=1) / (model.rest.amax(0) - model.rest.amin(0)).max()
    kicked = {**rest, "velocity": rest["velocity"].clone()}
    kicked["velocity"][:, 1] += (0.5 * torch.exp(-0.5 * (distance / 0.1) ** 2)).cpu()

    es.iterate(off, es.open_step(off, kicked, history), 300)
    converged = off.state.candidate.clone()
    error, raised = {}, {}
    for name, sim in (("off", off), ("on", on)):
        rows = _raises(sim)
        es.iterate(sim, es.open_step(sim, kicked, history), K)
        error[name] = 1e6 * float((sim.state.candidate - converged).square().sum(1).mean().sqrt())
        raised[name] = max(rows)
    print(f"kicked step at K = {K}: error {error['off']:.3f} -> {error['on']:.3f} um, largest raise of the log scale "
          f"in one iteration {raised['off']:.2f} -> {raised['on']:.2f}")
    assert raised["off"] < 1.0001 and raised["on"] > 2.0, raised
    assert error["on"] < 0.75 * error["off"], error

    # the second iteration of the kicked step, where the raise acts: both network paths
    control = es.open_step(on, kicked, history)
    es.iterate(on, control, 1)
    inputs = on.solver.network_inputs(on.state, on.state.candidate)
    fused, fused_history = on.solver.inference_network()(**inputs)
    plain, plain_history = on.solver.network(**inputs, scale_raise=RAISE)
    lift = fused_history.log_scale - inputs["history"].log_scale
    assert float(lift.min()) > 2.0, lift
    assert float((fused_history.log_scale - plain_history.log_scale).abs().max()) < 1e-2
    assert float((fused - plain).abs().max() / plain.abs().max()) < 2e-2

    es.restore(on, rest)
    on.state.history = history.clone()
    rows = _raises(on)
    on.advance(100)
    print(f"at rest, 100 steps: largest raise in one iteration {max(rows):.3f}")
    assert max(rows) < 1.0001, max(rows)


if __name__ == "__main__":
    test_first_step_after_rest()
    print("ok")
