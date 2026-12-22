"""How stiff a cloth can the current learned solver handle? Sweeps membrane stiffness, density and bending.

Run: CUDA_VISIBLE_DEVICES=3 TRITON_CACHE_DIR=$HOME/.cache/triton .venv/bin/python bench/stiffness_limits.py \
         OUT.jsonl [drape hang strip density bending]
Appends one JSON row per case to OUT.jsonl. tri_ka = 2 tri_ke throughout.
  drape   - one sheet falling onto the sphere, 6 s, eager solver (stretch, rest speed, end-of-step residual
            |g_i| / (m_i gravity) at the accepted positions)
  hang    - sheet swinging from two pinned corners, 4 s
  strip   - 1 m x 0.1 m strip hanging from its top edge at rest, against linear theory rho g L^2 / (2 Y)
  density, bending - the drape at K = 15 and the default membrane
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

from infer import Simulation, load_plan_and_scene  # noqa: E402
import model_cloth_statics as statics  # noqa: E402

DEV = torch.device("cuda")
WEIGHTS = ROOT / "checkpoints/2026-12-08.pt"
STIFFNESS = (10, 30, 100, 300, 1000, 3000)
ITERATIONS = (15, 30, 60)


def build(config, overrides):
    plan, cfg, scene = load_plan_and_scene(ROOT / "examples/configs" / f"{config}.yaml", DEV, overrides)
    return Simulation(plan, cfg, scene, WEIGHTS)


def drape(overrides, seconds=6.0):
    sim = build("sphere", ["scene.layers=1", "scene.settle_seconds=10", "solver.cuda_graph=false", *overrides])
    solver = sim.solver
    free = ~sim.model.pinned
    weight = (sim.model.vertex_mass * sim.model.config.gravity)[free]
    rows, finish = [], solver.finish

    def hooked(state, **kw):
        g = solver.energy.gradient(state.candidate, state.inertial, state.positions, state.body_contact,
                                   cloth_pairs=state.collision_snapshot.contacts,
                                   reference=state.collision_snapshot.reference)
        r = g[free].norm(dim=1) / weight
        v = (state.candidate - state.positions)[free].norm(dim=1) / sim.dt
        ratio = sim.model.edge_ratios(state.candidate)
        rows.append(torch.stack((r.mean(), r.max(), v.square().mean().sqrt(), ratio.max(),
                                 torch.quantile(ratio, 0.99))).tolist())
        return finish(state, **kw)

    solver.finish = hooked
    sim.advance(round(seconds / sim.dt))
    r = np.array(rows)
    t = (np.arange(len(r)) + 1) * sim.dt
    moving, rest = (t >= 0.2) & (t < 0.6), t >= seconds - 1
    return {
        "finite": bool(torch.isfinite(sim.state.positions).all() and np.isfinite(r).all()),
        "stretch_max": float(r[:, 3].max()),
        "stretch_rest_max": float(r[rest, 3].max()),
        "stretch_rest_p99": float(r[rest, 4].mean()),
        "v_rest_mm_s": float(1e3 * np.sqrt((r[rest, 2] ** 2).mean())),
        "res_move_mean": float(r[moving, 0].mean()), "res_move_max": float(r[moving, 1].mean()),
        "res_rest_mean": float(r[rest, 0].mean()), "res_rest_max": float(r[rest, 1].mean()),
        "height_end": float(sim.state.positions[:, 1].mean()),
    }


def hang(overrides, seconds=4.0, stride=3):
    sim = build("jelly", ["scene.pin=two_corners", "scene.sheet_height=0.5", "scene.resolution=31",
                          "scene.balls=[]", *overrides])
    free = ~sim.model.pinned
    mass = sim.model.vertex_mass[free]

    def height():
        return float((sim.state.positions[free, 1] * mass).sum() / mass.sum())

    heights, stretch, speed = [height()], [], []
    for _ in range(round(seconds / sim.dt) // stride):
        sim.advance(stride)
        heights.append(height())
        ratio = sim.model.edge_ratios(sim.state.positions)
        stretch.append((float(ratio.max()), float(torch.quantile(ratio, 0.99))))
        speed.append(float(sim.state.velocity[free].square().sum(1).mean().sqrt()))
    h, s = np.array(heights), np.array(stretch)
    last = round(1 / sim.dt) // stride
    # Turning points of the centre of mass: bottom of the first swing, far-side peak, next bottom, return peak.
    turns, sign = [], -1
    best = 0
    for i in range(1, len(h)):
        if (h[i] - h[best]) * sign > 0:
            best = i
        elif (h[best] - h[i]) * sign > 0.002:
            turns.append(float(h[best]))
            sign, best = -sign, i
    peaks = [(turns[i] - turns[0]) / (h[0] - turns[0]) for i in (1, 3) if len(turns) > i]
    return {
        "finite": bool(torch.isfinite(sim.state.positions).all() and np.isfinite(h).all()),
        "stretch_max": float(s[:, 0].max()),
        "stretch_rest_max": float(s[-last:, 0].mean()),
        "stretch_rest_p99": float(s[-last:, 1].mean()),
        "v_rest_mm_s": float(1e3 * np.sqrt((np.array(speed[-last:]) ** 2).mean())),
        "drop_m": float(h[0] - turns[0]) if turns else None,
        "peaks": [round(float(p), 3) for p in peaks],
    }


def strip(ke, iterations, density=0.2, gravity=9.81, length=1.0):
    ka = 2 * ke
    Y, _ = statics.lame(ke, ka)
    result = statics.hang(statics.grid_strip(length, 0.1, 0.02),
                          statics.material(density=density, tri_ke=ke, tri_ka=ka), gravity, iterations=iterations)
    _, _, ratio_exact, worst, _, _ = statics.hang_fit(result, ke, ka)
    theory = density * gravity * length**2 / (2 * Y)
    return {
        "finite": bool(np.isfinite(result["tip"])), "Y": Y,
        "tip_mm": float(1e3 * result["tip"]), "theory_mm": 1e3 * theory, "tip_ratio": float(result["tip"] / theory),
        "strain_over_exact": float(ratio_exact), "strain_worst_row": float(worst),
        "v_max_mm_s": 1e3 * result["speed"], "residual": result["residual"],
    }


def cases(section):
    if section == "strip":
        for ke in STIFFNESS:
            for k in ITERATIONS:
                yield {"tri_ke": ke, "K": k}, lambda ke=ke, k=k: strip(ke, k)
    elif section in ("drape", "hang"):
        run = drape if section == "drape" else hang
        for ke in STIFFNESS:
            for k in ITERATIONS:
                overrides = [f"material.tri_ke={ke}", f"material.tri_ka={2 * ke}", f"solver.iterations={k}"]
                yield {"tri_ke": ke, "K": k}, lambda run=run, o=overrides: run(o)
    else:
        key, values = {"density": ("density", (0.05, 0.2, 1.0, 3.0)),
                       "bending": ("edge_ke", (1e-4, 1e-3, 1e-2, 1e-1))}[section]
        for value in values:
            overrides = [f"material.{key}={value}", "solver.iterations=15"]
            yield {key: value, "K": 15}, lambda o=overrides: drape(o)


def main():
    out, *sections = sys.argv[1:]
    for section in sections or ("strip", "hang", "drape", "density", "bending"):
        for label, run in cases(section):
            try:
                result = run()
            except Exception as error:  # a blow-up is a result of this sweep
                result = {"error": f"{type(error).__name__}: {error}"[:300]}
            line = json.dumps({"section": section, **label, **result})
            print(line, flush=True)
            with open(out, "a") as handle:
                handle.write(line + "\n")
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
