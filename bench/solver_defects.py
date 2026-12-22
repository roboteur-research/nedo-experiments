"""Reproductions of two solver defects found by `bench/model_dynamics.py` (out/model/dynamics.md), eager path,
with the solve looked at from inside a step.

coast   A free sheet coasting at 0.3 m/s (1 mm per step), no forces. Per step: how far the start candidate is from
        the inertial position (the exact answer), and how far the candidate is after 1, 2, 4, ... iterations.
        Before the fix, with gravity exactly 0 the start candidate was cut off at the DAT ball
        (0.425 x query_radius around the positions of the last contact detection) every other step.
swing   A sheet pinned along its top edge, turned 10 degrees and released; membrane `--scale` x base.
        Per step: the incremental potential (float64, `model_dynamics.Reference`) above its converged minimum at
        the start candidate, at its lowest iterate and at the last; the step scale; the change of the mechanical
        energy. `--cap`, `--initial` and `--carry` bound the network's log step scale (in every iteration, at the
        start of the run, at the start of every step); `--show N` lists step N iteration by iteration.

Run: CUDA_VISIBLE_DEVICES=3 TRITON_CACHE_DIR=$HOME/.cache/triton .venv/bin/python bench/solver_defects.py swing --scale 2.5 -K 60
"""
import argparse
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bench.model_dynamics import LAM, MU, N, SIDE, Case, _swung, grid
from nedo.state import Control, History

EAGER = ("solver.cuda_graph=false",)


def _iterate(solver, state, control):
    """One solver iteration; returns the network's log step scale (before the cap) and its largest update [m]."""
    update, history = solver.network_update(solver.network_inputs(state, state.candidate.detach()))
    solver.accept(state, solver.evaluate_update(state, control, update, history, compute_energy=False))
    return history.log_scale.flatten().tolist(), float(update[0][~solver.model.pinned].abs().max())


def coast(args):
    c, s = math.cos(0.5), math.sin(0.5)
    rest, faces = grid(N, N, SIDE, SIDE)
    tilted, _ = grid(N, N, SIDE, SIDE, origin=(-0.15, 0, -0.15), eu=(c, s, 0))
    drift = np.array([0.2, 0.2, 0.1])
    sim = Case(rest, faces, tilted, np.zeros_like(rest) + drift, gravity=args.gravity).simulation(args.K, overrides=EAGER)
    solver, state = sim.solver, sim.state
    control = Control(sim.scene.body_at(0.0), sim.scene.body_at(0.0))
    distance = lambda a, b: 1e3 * float((a - b).norm(dim=1).mean())
    marks = [k for k in (1, 2, 4, 8, 15, 30, 60, 120) if k <= args.K]
    print(f"gravity {args.gravity:g}, K {args.K}, DAT ball {1e3 * solver.dat.radius:.3f} mm; distances in mm, mean over vertices")
    print(" step  inertial-x0  start-x0  start-inertial | candidate-inertial after k = " + ", ".join(map(str, marks)) + " | velocity error [mm/s]")
    for step in range(1, args.steps + 1):
        x0 = state.positions.clone()
        solver.prepare(state, control)
        line = f" {step:4d}  {distance(state.inertial, x0):11.3f}  {distance(state.candidate, x0):8.3f}  {distance(state.candidate, state.inertial):14.3f} |"
        target = state.inertial
        for k in range(1, args.K + 1):
            _iterate(solver, state, control)
            if k in marks:
                line += f" {distance(state.candidate, target):.3f}"
        solver.finish(state)
        print(line, f"| {1e3 * np.linalg.norm(state.velocity.mean(0).cpu().numpy() - drift):.1f}")


def swing(args):
    rest, faces = grid(N, N, SIDE, SIDE, origin=(0, 0, -SIDE / 2), eu=(0, -1, 0))
    pins = np.zeros(N * N, dtype=bool)
    pins[[0, N - 1] if args.corners else slice(N)] = True
    case = Case(rest, faces, rest, np.zeros_like(rest), pins=pins, mu=args.scale * MU, lam=args.scale * LAM)
    reference = case.reference()
    hanging = reference.rest_state(rest)
    rest_energy = float(reference.potential_terms(hanging).sum())
    sim = replace(case, x0=_swung(hanging, 10.0)).simulation(args.K, overrides=(*EAGER, *args.set))
    solver, state = sim.solver, sim.state
    if args.cap is not None:
        solver.max_log_scale = args.cap
    if args.initial is not None:
        state.history = History.zeros(state.positions[None])
        state.history.log_scale.fill_(args.initial)
    body = sim.scene.body_at(0.0)
    control = Control(body, body, sim.scene.pins_at(0.0))
    h, free = reference.dt, reference.free
    inertia = reference.mass3 / (h * h)
    energy = lambda: float(reference.energy(state.positions.double().cpu(), state.velocity.double().cpu())) - rest_energy
    start_energy = last_energy = energy()
    print(f"tri_ke/tri_ka {10 * args.scale:g}/{20 * args.scale:g}, K {args.K}, log step scale cap {solver.max_log_scale}; "
          "f = incremental potential above its converged minimum [J]")
    print(" step  dE/E0     f start    f lowest (at k)  f end     distance to converged [um]  log step scale at the end (x, y, z)")
    rising = worse = 0
    for step in range(1, args.steps + 1):
        x0, v0 = state.positions.double().cpu(), state.velocity.double().cpu()
        target = torch.where(free.view(-1, 3), x0 + h * v0, x0)
        solver.prepare(state, control)
        if args.carry is not None:
            state.history.log_scale.clamp_(max=args.carry)

        def potential():
            value, gradient = reference._objective(state.candidate.double().cpu(), target, inertia)
            return float(value), float(torch.where(free, gradient, 0.0).norm())

        values, detail = [potential()], []
        for _ in range(args.K):
            detail.append(_iterate(solver, state, control))
            values.append(potential())
        converged = reference.solve(state.candidate.double().cpu(), target, h)
        lowest = float(reference._objective(converged, target, inertia)[0])
        distance = float((state.candidate.double().cpu() - converged).norm(dim=1).max())
        solver.finish(state)
        now = energy()
        f = np.array([v[0] for v in values]) - lowest
        change = (now - last_energy) / start_energy
        last_energy = now
        rising += change > 1e-5
        worse += f[-1] > 1.5 * f.min() + 1e-12
        print(f" {step:4d}  {change:+.5f}  {f[0]:.2e}   {f.min():.2e} ({int(f.argmin()):3d})   {f[-1]:.2e}  {1e6 * distance:8.1f}"
              f"                    {np.round(detail[-1][0], 1).tolist()}")
        if step == args.show:
            for k, ((scale, update), (_, gradient)) in enumerate(zip(detail, values[1:]), 1):
                print(f"        k {k:3d}  f {f[k]:.2e}  |gradient| {gradient:.2e} N  largest update {1e6 * update:7.1f} um  log step scale {np.round(scale, 2).tolist()}")
    print(f"swing energy / initial after {args.steps} steps: {last_energy / start_energy:.3f}; steps where it rose: {rising}; "
          f"steps that ended above 1.5 x their own lowest iterate: {worse}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("coast")
    p.add_argument("--gravity", type=float, default=0.0)
    p.add_argument("-K", type=int, default=15)
    p.add_argument("--steps", type=int, default=8)
    p = sub.add_parser("swing")
    p.add_argument("--scale", type=float, default=2.5, help="membrane stiffness over base (tri_ke 10, tri_ka 20)")
    p.add_argument("-K", type=int, default=60)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--corners", action="store_true", help="pin the two top corners instead of the top edge")
    p.add_argument("--cap", type=float, help="upper bound of the log step scale (default: the solver's, from the DAT ball)")
    p.add_argument("--initial", type=float, help="log step scale at the start of the run (default log 1e-4 = -9.2)")
    p.add_argument("--carry", type=float, help="upper bound of the log step scale at the start of every step")
    p.add_argument("--show", type=int, default=0, help="list this step iteration by iteration")
    p.add_argument("--set", action="append", default=[], help="scene override, e.g. solver.dat=false")
    args = parser.parse_args()
    {"coast": coast, "swing": swing}[args.command](args)


if __name__ == "__main__":
    main()
