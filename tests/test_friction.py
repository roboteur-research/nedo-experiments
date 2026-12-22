"""Static friction: loaded contacts hold still below the friction angle and slide with Coulomb friction above it.

Run: CUDA_VISIBLE_DEVICES=3 .venv/bin/python tests/test_friction.py  (also pytest-compatible)
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from infer import Simulation, load_plan_and_scene

DEV = torch.device("cuda")
WEIGHTS = ROOT / "checkpoints/2026-12-08.pt"
FRICTION = 0.6  # friction angle 31 degrees
GRAVITY = 9.81


def _incline(angle_degrees: float, layers: int = 1, *, platform=None, overrides=(), height=0.003, gap=0.004):
    """Flat sheets (20 cm, stacked `gap` apart) dropped from `height` onto a slab tilted about z; downhill is -x.
    `platform(t)` moves the slab. Returns the simulation and the downhill unit vector."""
    plan, config, scene = load_plan_and_scene(
        ROOT / "examples/configs/sphere.yaml", DEV,
        [f"scene.layers={layers}", "scene.side=0.2", "scene.resolution=21", f"scene.layer_gap={gap}",
         "scene.layer_rotation_step_degrees=0", f"material.friction={FRICTION}",
         f"material.cloth_friction={FRICTION}", *overrides])
    angle = math.radians(angle_degrees)
    c, s = math.cos(angle), math.sin(angle)
    rotation = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], device=DEV)
    slab = trimesh.creation.box(extents=[4.0, 0.1, 4.0])
    for _ in range(3):
        slab = slab.subdivide()
    slab.apply_translation([0.0, -0.05, 0.0])
    slab_vertices = torch.tensor(slab.vertices, dtype=torch.float32, device=DEV) @ rotation.T
    scene.body_faces = torch.tensor(slab.faces, dtype=torch.long, device=DEV)
    scene.body_fn = (lambda t: slab_vertices) if platform is None else (lambda t: slab_vertices + platform(t))
    flat = scene.rest.clone()
    flat[:, 1] += height - flat[:, 1].min()
    scene.positions = flat @ rotation.T
    return Simulation(plan, config, scene, WEIGHTS), np.array([-c, -s, 0.0])


def _layer_centres(sim):
    positions = sim.state.positions.cpu().numpy()
    return np.array([positions[sim.scene.components == layer].mean(0) for layer in np.unique(sim.scene.components)])


def test_holds_below_friction_angle():
    """At 20 degrees a sheet stays put (rate-only friction let it creep at 3.7 mm/s)."""
    sim, downhill = _incline(20.0)
    sim.advance(150)
    start = _layer_centres(sim)
    sim.advance(600)
    moved = (_layer_centres(sim) - start) @ downhill
    assert abs(moved[0]) < 2e-5, moved  # 20 um in 2 s

    sim, downhill = _incline(20.0, overrides=["physics.friction_stick=false"])
    sim.advance(150)
    start = _layer_centres(sim)
    sim.advance(600)
    creep = float((_layer_centres(sim) - start)[0] @ downhill) / 2.0
    expected = 0.01 * (1.0 - math.sqrt(1.0 - math.tan(math.radians(20.0)) / FRICTION))  # friction_eps = 0.01
    assert abs(creep - expected) < 0.1 * expected, (creep, expected)


def test_slides_above_friction_angle():
    """At 40 degrees it accelerates at g (sin - mu cos). Solved to convergence: at the scene's 15 iterations the
    sheet lags this by 9 %, with or without static friction."""
    sim, downhill = _incline(40.0, overrides=["solver.iterations=60"])
    sim.advance(90)
    first = float(sim.state.velocity.mean(0).cpu().numpy() @ downhill)
    sim.advance(90)
    second = float(sim.state.velocity.mean(0).cpu().numpy() @ downhill)
    angle = math.radians(40.0)
    expected = GRAVITY * (math.sin(angle) - FRICTION * math.cos(angle))
    acceleration = (second - first) / (90 * sim.dt)
    assert abs(acceleration - expected) < 0.02 * expected, (acceleration, expected)


def test_stacked_sheets_hold():
    """Cloth on cloth: three stacked sheets at 12 degrees all stay put (rate friction: each layer creeps 2 mm/s).
    They start resting on each other at their loaded gaps: a dropped stack slides about for up to a second.
    (Only at rest in the world: on a moving slab the upper sheets creep as with rate friction.)

    Not steeper: a pair's stored displacement is the difference of its sides' world-space offsets, each on a
    leash of friction_eps * dt, so a layer's offset is the sum of the slips of all interfaces below it, collider
    included. Here the layers reach 0.18 / 0.39 / 0.60 of the leash; at 20 degrees three layers need ~1.0 (half the
    runs creep, top layer ~1 mm/s) and four ~1.4 (the top always creeps)."""
    sim, downhill = _incline(12.0, layers=3, height=0.00196, gap=0.00199)
    sim.advance(150)
    start = _layer_centres(sim)
    sim.advance(600)
    moved = (_layer_centres(sim) - start) @ downhill
    assert np.abs(moved).max() < 1e-5, moved


def test_rides_a_moving_platform():
    """The stored slip is relative to the collider: a sheet on a tilted slab that speeds up to 0.3 m/s rides along."""
    def platform(t):  # reaches 0.3 m/s with at most 1.5 m/s^2
        return torch.tensor([0.3 * (t - 0.2 * (1.0 - math.exp(-t / 0.2))), 0.0, 0.0], device=DEV)

    sim, downhill = _incline(20.0, platform=platform)
    sim.advance(150)
    start = _layer_centres(sim)[0] - platform(sim.state.frame * sim.dt).cpu().numpy()
    sim.advance(600)
    moved = _layer_centres(sim)[0] - platform(sim.state.frame * sim.dt).cpu().numpy() - start
    assert np.abs(moved).max() < 1e-4, moved  # 0.1 mm against 0.6 m of travel


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
