"""Static friction: loaded contacts hold still below the friction angle and slide with Coulomb friction above it.

Run: CUDA_VISIBLE_DEVICES=3 .venv/bin/python tests/test_friction.py  (also pytest-compatible)
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh
import warp as wp

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from infer import Simulation, load_plan_and_scene
from nedo.energy.kernels import StickTable, _pair_key, _pair_slip, _resolve_cloth_pair, _step_slip, _stick_find
from nedo.state import ContactPairs

DEV = torch.device("cuda")
WEIGHTS = ROOT / "checkpoints/2026-12-08.pt"
FRICTION = 0.6  # friction angle 31 degrees
GRAVITY = 9.81


# Sheets set down, not dropped: they start just out of contact (radius 2 mm) and sink 10-70 um into it.
# (Starting inside the contact layer instead throws a stack of 5 or more apart, with or without static friction.)
SET_DOWN = dict(height=0.002, gap=0.00201)


def _turn(angle: float) -> torch.Tensor:
    """Rotation by `angle` about the vertical axis."""
    c, s = math.cos(angle), math.sin(angle)
    return torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], device=DEV)


def _incline(angle_degrees: float, layers: int = 1, *, platform=None, turn=None, overrides=(), height=0.003,
             gap=0.004, grid_step=0.0):
    """Flat sheets (20 cm, stacked `gap` apart, each grid turned `grid_step` degrees against the one below) dropped
    from `height` onto a slab tilted about z; downhill is -x. `platform(t)` moves the slab, `turn(t)` is its angle
    about the vertical axis through the origin. Returns the simulation and the downhill unit vector."""
    plan, config, scene = load_plan_and_scene(
        ROOT / "examples/configs/sphere.yaml", DEV,
        [f"scene.layers={layers}", "scene.side=0.2", "scene.resolution=21", f"scene.layer_gap={gap}",
         f"scene.layer_rotation_step_degrees={grid_step}", f"material.friction={FRICTION}",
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
    if turn is not None:
        scene.body_fn = lambda t: slab_vertices @ _turn(turn(t)).T
    else:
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
    """Cloth on cloth: a stack of 8 on a 20 degree slope stays put, every layer of it (rate friction: each layer
    creeps 3.7 mm/s on the one below, 59 mm in 2 s at the top). A stick point per contact pair, so depth does not
    matter. Grids turned against each other, and aligned (vertex on vertex: 35 contact pairs per vertex).
    Set down, not dropped: a dropped stack tumbles for a second or two before it holds (it does).
    The aligned stack is solved with 30 iterations: with 15 its top two sheets slide a few cm while they are set
    down, hang over the edge, and the hanging part never rests (the stack holds all the same, but 1 run in ~10
    moves > 20 um)."""
    for grid_step, overrides in ((18.0, ()), (0.0, ("solver.iterations=30",))):
        sim, downhill = _incline(20.0, layers=8, grid_step=grid_step, overrides=overrides, **SET_DOWN)
        sim.advance(300)
        start = _layer_centres(sim)
        sim.advance(600)
        moved = (_layer_centres(sim) - start) @ downhill
        assert np.abs(moved).max() < 2e-5, moved  # 20 um in 2 s; rate friction: 7 mm per layer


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


def test_stack_rides_a_moving_platform():
    """Stick points are material, not in the world: three sheets on a tilted slab that speeds up to 0.3 m/s, and on
    a level slab that goes round a circle (0.3 m/s, 0.9 m/s^2) without turning, ride along. The motion starts once
    they rest. They give a little while the acceleration sets in (it jumps to 1 m/s^2, with which the slope asks
    for 81 % of what friction can hold), then hold; with rate friction they creep 16 mm and 0.4 mm.
    (At 1.5 m/s^2, 91 %, each interface gives 30-50 um, and in 1 run of ~30 the bottom sheet slips 0.3 mm on the
    slab.)"""
    def ease(t):  # distance at unit final speed, reached with time constant 0.3 s; starts at 0.5 s
        t = max(t - 0.5, 0.0)
        return t - 0.3 * (1.0 - math.exp(-t / 0.3))

    def straight(t):
        return torch.tensor([0.3 * ease(t), 0.0, 0.0], device=DEV)

    def circle(t):
        return torch.tensor([0.1 * (math.cos(3.0 * ease(t)) - 1.0), 0.0, 0.1 * math.sin(3.0 * ease(t))], device=DEV)

    for angle, platform in ((20.0, straight), (0.0, circle)):
        sim, _ = _incline(angle, layers=3, platform=platform, grid_step=18.0, **SET_DOWN)
        sim.advance(150)
        start = _layer_centres(sim) - platform(sim.state.frame * sim.dt).cpu().numpy()
        sim.advance(600)
        moved = _layer_centres(sim) - platform(sim.state.frame * sim.dt).cpu().numpy() - start
        assert np.abs(moved).max() < 2e-4, moved


def test_stack_turns_with_a_turntable():
    """Stick points are carried by the faces they are on: three sheets on a level slab that spins up to 1 rad/s
    turn with it as one. In world-space anything a pair stores goes stale by separation * angle; with rate
    friction the top sheet lags the bottom one by 4 mrad after 2 s.
    (Checked sheet against sheet. The bottom sheet itself slips on the slab, 0.6 mrad here and outwards at
    omega^2 r dt when off the axis, 0.7 mm/s at 0.2 m: the collider's displacement is taken at the point that ends
    up under the vertex, not at the one that starts there.)"""
    def turn(t):
        t = max(t - 0.5, 0.0)
        return t - 0.2 * (1.0 - math.exp(-t / 0.2))

    sim, _ = _incline(0.0, layers=3, turn=turn, grid_step=18.0, **SET_DOWN)
    layer = sim.scene.components

    def in_slab_frame():
        return (sim.state.positions @ _turn(turn(sim.state.frame * sim.dt))).cpu().numpy()[:, [0, 2]]

    sim.advance(150)
    start = in_slab_frame()
    sim.advance(600)
    end = in_slab_frame()
    angles, centres = [], []
    for k in np.unique(layer):
        a, b = start[layer == k], end[layer == k]
        h = (a - a.mean(0)).T @ (b - b.mean(0))
        angles.append(math.atan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1]))
        centres.append(b.mean(0) - a.mean(0))
    angles, centres = np.array(angles), np.array(centres)
    assert np.abs(angles - angles[0]).max() < 3e-4, angles  # sheet against sheet [rad]
    assert np.abs(centres - centres[0]).max() < 3e-5, centres
    assert abs(angles[0]) < 2e-3 and np.abs(centres[0]).max() < 1e-4, (angles, centres)  # bottom sheet on the slab


@wp.kernel
def _pair_slips(vertex_count: int, x: wp.array[wp.vec3], current: wp.array[wp.vec3],
                faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
                vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32],
                first_edges: wp.array[wp.int32], second_edges: wp.array[wp.int32],
                radius: float, edge_epsilon: float, table: StickTable,
                stick: wp.array[wp.vec3], step: wp.array[wp.vec3], stuck: wp.array[int]):
    """Per pair in contact that has a stick point: tangential slip from it and from the step displacement."""
    pair = wp.tid()
    hit, separation, ids, weights = _resolve_cloth_pair(
        pair, vertex_count, x, faces, edges, vertices, face_ids, first_edges, second_edges, radius, edge_epsilon)
    distance = wp.length(separation)
    if not hit or distance >= radius or distance <= 0.0:
        return
    key, flip = _pair_key(pair, vertex_count, vertices, face_ids, first_edges, second_edges)
    found, _ = _stick_find(table, key)
    if not found:
        return
    normal = separation / distance
    a = _pair_slip(ids, weights, x, current, table, key, flip)
    b = _step_slip(ids, weights, x, current)
    stick[pair] = a - wp.dot(a, normal) * normal
    step[pair] = b - wp.dot(b, normal) * normal
    stuck[pair] = 1


def test_stick_points_are_material():
    """The slip read from a pair's stick point: zero after any rigid motion of everything, and equal to the
    relative displacement of the two sides when one sheet moves; also when the pair lists name an edge pair the
    other way round than when it stuck (the detector's order is not fixed)."""
    sim, _ = _incline(20.0, layers=3, grid_step=18.0, **SET_DOWN)
    sim.advance(30)
    energy, config = sim.solver.base_energy, sim.model.config
    rest = sim.state.positions.clone()
    pairs = sim.solver.detect(rest).contacts
    turned = ContactPairs(pairs.vertex_ids, pairs.face_ids, pairs.edge_a.clone(), pairs.edge_b.clone())
    turned.edge_a[::2], turned.edge_b[::2] = pairs.edge_b[::2], pairs.edge_a[::2]
    count = len(pairs.vertex_ids) + len(pairs.edge_a)

    def slips(x, listed):
        stick, step = torch.zeros((count, 3), device=DEV), torch.zeros((count, 3), device=DEV)
        stuck = torch.zeros(count, dtype=torch.int32, device=DEV)
        wp.launch(_pair_slips, count, inputs=[
            len(pairs.vertex_ids), wp.from_torch(x.contiguous(), dtype=wp.vec3), wp.from_torch(rest, dtype=wp.vec3),
            energy.static[1], energy.static[6], *energy._pair_arrays(listed), config.cloth_contact_radius,
            energy.solver_config.edge_eps, energy.stick, wp.from_torch(stick, dtype=wp.vec3),
            wp.from_torch(step, dtype=wp.vec3), wp.from_torch(stuck)])
        return stick[stuck > 0], step[stuck > 0]

    rigid = rest @ (_turn(0.7) @ torch.tensor([[0.8, -0.6, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]], device=DEV)).T
    rigid = rigid + torch.tensor([0.3, -0.1, 0.2], device=DEV)
    slid = rest.clone()
    slid[torch.as_tensor(sim.scene.components, device=DEV) == 2] += torch.tensor([12e-6, 4e-6, 15e-6], device=DEV)
    for committed, listed in ((pairs, pairs), (turned, pairs), (pairs, turned)):
        energy.clear_stick_points()
        energy.stick_commit(rest, rest, sim.solver.last_body_contact, committed)  # every pair sticks where it is
        stick, _ = slips(rigid, listed)
        assert len(stick) > 5000 and stick.norm(dim=1).max() < 2e-7, (len(stick), stick.norm(dim=1).max())
        stick, step = slips(slid, listed)
        moved = step.norm(dim=1) > 1e-6
        assert moved.sum() > 2000 and (stick - step).norm(dim=1).max() < 2e-8, (stick - step).norm(dim=1).max()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
