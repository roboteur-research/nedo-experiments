"""Regression tests for solver defects found by the dynamics study (`bench/model_dynamics.py`, `bench/solver_defects.py`).

Run: CUDA_VISIBLE_DEVICES=3 TRITON_CACHE_DIR=$HOME/.cache/triton .venv/bin/python tests/test_solver_defects.py
(also pytest-compatible)
"""
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bench.model_dynamics import LAM, MU, N, SIDE, Case, _swung, energy_rises, grid

DRIFT = np.array([0.2, 0.2, 0.1])  # 0.3 m/s: 1 mm per step, half the DAT ball of a 5 mm query radius


def _coast(gravity: float, overrides=(), steps: int = 30, K: int = 15):
    """A free tilted sheet thrown at DRIFT with nothing but gravity acting on it. Returns (error of the mean
    velocity against v0 - g t [mm/s], largest departure of a vertex from rigid translation [mm])."""
    c, s = math.cos(0.5), math.sin(0.5)
    rest, faces = grid(N, N, SIDE, SIDE)
    tilted, _ = grid(N, N, SIDE, SIDE, origin=(-0.15, 0, -0.15), eu=(c, s, 0))
    xs, vs = Case(rest, faces, tilted, np.zeros_like(rest) + DRIFT, gravity=gravity).engine(K, steps, overrides=overrides)
    exact = DRIFT - np.array([0.0, gravity * steps / 300, 0.0])
    shape = xs[-1] - tilted
    return 1e3 * np.linalg.norm(vs[-1].mean(0) - exact), 1e3 * np.abs(shape - shape.mean(0)).max()


def test_coasting_without_gravity():
    """Gravity exactly 0: the start guess of a step used to be cut off at the DAT ball around the last contact
    detection (every other step at this speed) and 15 iterations did not make up for it: 47 mm/s lost by step 3,
    150-200 mm/s after 30. Now as with gravity 1e-6: 1.4 mm/s."""
    error, distortion = _coast(0.0)
    assert error < 5.0 and distortion < 0.5, (error, distortion)


def test_coasting_without_gravity_eager():
    """The same in the eager path (`Solver.prepare`), which had the same branch."""
    error, distortion = _coast(0.0, overrides=("solver.cuda_graph=false",))
    assert error < 5.0 and distortion < 0.5, (error, distortion)


def test_inertial_initialization():
    """`solver.initialization: inertial` took the same path whatever the gravity. (Tiny gravity here: with real
    gravity this mode starts every step g dt^2 short and 15 iterations leave gravity 3 % weak - not this defect.)"""
    for overrides in (("solver.initialization=inertial",), ("solver.initialization=inertial", "solver.cuda_graph=false")):
        error, distortion = _coast(1e-6, overrides=overrides)
        assert error < 5.0 and distortion < 0.5, (overrides, error, distortion)


def _swing(stiffness: float, K: int, log_scale_cap: float | None = None, steps: int = 345, overrides=()):
    """The sheet pinned along its top edge, hanging at rest, turned 10 degrees about the hinge and released;
    membrane `stiffness` x base. Returns (swing energy after `steps` over the initial - converged implicit Euler
    gives 0.81 at 345 -, number of steps in which the mechanical energy rose). Energies from the float64 reference."""
    rest, faces = grid(N, N, SIDE, SIDE, origin=(0, 0, -SIDE / 2), eu=(0, -1, 0))
    pins = np.zeros(N * N, dtype=bool)
    pins[:N] = True
    case = Case(rest, faces, rest, np.zeros_like(rest), pins=pins, mu=stiffness * MU, lam=stiffness * LAM)
    reference = case.reference()
    hanging = reference.rest_state(rest)
    sim = replace(case, x0=_swung(hanging, 10.0)).simulation(K, overrides=overrides)
    if log_scale_cap is not None:
        sim.solver.max_log_scale = log_scale_cap  # read when the step graph is captured, at the first step
    frames = [(sim.state.positions.double().cpu(), sim.state.velocity.double().cpu())]
    for _ in range(steps):
        sim.advance(1)
        frames.append((sim.state.positions.double().cpu(), sim.state.velocity.double().cpu()))
    xs, vs = (torch.stack(part).numpy() for part in zip(*frames))
    energy = reference.energy(xs, vs) - float(reference.potential_terms(hanging).sum())
    return energy[-1] / energy[0], energy_rises(energy, energy[0])[0]


def test_pinned_swing_base_material():
    """Inside the range where the learned optimizer is sound, the swing loses what implicit Euler loses."""
    for K in (15, 60):
        ratio, rises = _swing(1.0, K)
        assert abs(ratio - 0.81) < 0.02 and rises == 0, (K, ratio, rises)


def test_pinned_swing_extrapolated_start():
    """`solver.initialization: extrapolated` at K = 8 swings nearly like converged implicit Euler: 0.80 of the energy
    kept, 1 rising step (adaptive start at K = 8: 0.76, 26-28 rising steps), graph and eager path."""
    for path in ("true", "false"):
        ratio, rises = _swing(1.0, 8, overrides=("solver.initialization=extrapolated", f"solver.cuda_graph={path}"))
        assert abs(ratio - 0.81) < 0.025 and rises <= 3, (path, ratio, rises)


def test_pinned_swing_stiff_membrane_capped_step_scale():
    """tri_ke/tri_ka 25/50 gains energy (see `known_defect_...`) because the network's step scale runs up to the
    solver's cap, the DAT ball (2.1 mm here), and stays there. Capped at e^-9 m = 0.12 mm it cannot, and the swing is
    implicit Euler's again - which shows the cause; it is not a general fix (contact needs the large steps).
    (e^-8: 0-10 rising steps, run to run.)"""
    ratio, rises = _swing(2.5, 60, log_scale_cap=-9.0)
    assert abs(ratio - 0.81) < 0.02 and rises == 0, (ratio, rises)


def known_defect_pinned_swing_stiff_membrane():
    """Not a test: the open defect. The same swing at 25/50 with the solver as it is ends with 0.92-1.09 of its
    energy instead of 0.81, the energy rising in 33-70 of 345 steps. Turn into a test when a network fixes it."""
    return _swing(2.5, 60)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    ratio, rises = known_defect_pinned_swing_stiff_membrane()
    print(f"known defect: pinned swing at tri_ke/tri_ka 25/50, K 60: energy {ratio:.2f} of initial (implicit Euler 0.81), "
          f"rising in {rises} of 345 steps")
