"""Time integrators (`physics.integrator`): BDF2 against a float64 converged BDF2 solve, its order in dt, and the
default implicit Euler path.

Run: CUDA_VISIBLE_DEVICES=3 .venv/bin/python tests/test_integrator.py  (also pytest-compatible)
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

import model_dynamics as md  # Case (engine on a bare sheet) and Reference (float64 Newton solve per step)

N = 11  # 0.3 m sheet, 3 cm cells


def _pendulum(angle_degrees=0.0, rate=0.0):
    """The sheet hinged along its top edge (the z axis), turned about it by `angle_degrees` and let go; with
    `rate` [rad/s] instead it starts from its hanging equilibrium, swinging about the hinge at that rate."""
    rest, faces = md.grid(N, N, md.SIDE, md.SIDE, origin=(0, 0, -md.SIDE / 2), eu=(0, -1, 0))
    pins = np.zeros(N * N, dtype=bool)
    pins[:N] = True
    case = md.Case(rest, faces, md._swung(rest, angle_degrees), np.zeros_like(rest), pins=pins)
    if rate:
        hanging = case.reference().rest_state(rest)
        case = md.replace(case, x0=hanging, v0=rate * np.stack((-hanging[:, 1], hanging[:, 0], 0 * hanging[:, 0]), 1))
    return case


def test_bdf2_matches_reference():
    """Engine BDF2 at K = 60 lands on the converged float64 BDF2 trajectory, far from the Euler one."""
    case, steps = _pendulum(30.0), 30
    reference = case.reference()
    bdf2 = reference.rollout(case.x0, case.v0, steps, "bdf2")
    euler = case.reference().rollout(case.x0, case.v0, steps, "euler")
    apart = np.abs(bdf2[0][-1] - euler[0][-1]).max()  # 1.2 mm
    assert apart > 5e-4, apart
    for graph in ("true", "false"):
        xs, vs = case.engine(60, steps, overrides=("physics.integrator=bdf2", f"solver.cuda_graph={graph}"))
        error = np.abs(xs - bdf2[0]).max()  # 1-3 um
        assert error < 0.02 * apart, (graph, error, apart)
        speed = np.abs(bdf2[1][-1]).max()
        assert np.abs(vs[-1] - bdf2[1][-1]).max() < 0.02 * speed, graph


def test_bdf2_second_order():
    """A smooth swing (about 10 degrees, started at the bottom so that no stretch mode rings), positions after 0.4 s
    against the float64 midpoint rule at dt = 1/2400: halving dt from 1/200 to 1/400 divides the engine's error by
    4 under BDF2 (measured 3.7; 0.12 -> 0.033 mm) and by 2 under Euler (1.03 -> 0.55 mm)."""
    case, seconds = _pendulum(rate=1.2), 0.4
    truth = case.reference(1 / 2400).rollout(case.x0, case.v0, round(seconds * 2400), "midpoint")[0][-1]
    orders = {}
    for integrator in ("euler", "bdf2"):
        coarse, fine = (np.abs(case.engine(60, round(seconds * rate), dt=1 / rate,
                                           overrides=(f"physics.integrator={integrator}",))[0][-1] - truth).max()
                        for rate in (200, 400))
        orders[integrator] = math.log2(coarse / fine)
    assert 0.7 < orders["euler"] < 1.3, orders
    assert orders["bdf2"] > 1.6, orders


def test_drag_rate():
    """`physics.damping_rate` c slows a coasting sheet as exp(-c t) under both integrators (to 1 %)."""
    rest, faces = md.grid(N, N, md.SIDE, md.SIDE)
    case = md.Case(rest, faces, rest, np.zeros_like(rest) + np.array([0.3, 0.0, 0.2]), gravity=md.TINY_G)
    rate, steps = 5.0, 60
    for integrator in ("euler", "bdf2"):
        _, vs = case.engine(30, steps, overrides=(f"physics.integrator={integrator}", f"physics.damping_rate={rate}"))
        speed = np.linalg.norm(vs.mean(1), axis=1)
        measured = -math.log(speed[-1] / speed[10]) / ((steps - 10) * md.DT)
        assert abs(measured / rate - 1) < 0.01, (integrator, measured)


def test_euler_unchanged():
    """Default is implicit Euler: x_hat = x + dt v, inertia over dt^2, v = (x_new - x) / dt."""
    rest, faces = md.grid(N, N, md.SIDE, md.SIDE)
    case = md.Case(rest, faces, rest, np.zeros_like(rest) + np.array([0.3, 0.5, 0.0]))
    sim = case.simulation(15)
    solver, state = sim.solver, sim.state
    assert sim.model.config.integrator == "euler" and not solver.bdf2
    dt = sim.model.config.dt
    for _ in range(3):
        x, v = state.positions.clone(), state.velocity.clone()
        sim.advance(1)
        assert solver.base_energy.inertia_dt == dt
        # the in-graph kernel's division can differ from torch's by an ulp
        assert torch.allclose(state.velocity, (state.positions - x) / dt, rtol=0, atol=1e-6)
        assert torch.equal(state.previous_velocity, v)
        assert torch.equal(state.previous_positions, x)
    inertial, _ = solver.predict(state, None)
    assert torch.allclose(inertial, state.positions + dt * state.velocity, rtol=0, atol=1e-7)  # FMA or not


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
