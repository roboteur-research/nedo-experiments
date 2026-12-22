"""Bending with `Material.bend_stiffness` (hinge weight D L^2 / A): resolution independent, nearly direction
independent on the criss-cross grid of examples/scenes.py::_sheet, curvature yield; legacy edge_ke unchanged.

Run: CUDA_VISIBLE_DEVICES=3 .venv/bin/python tests/test_bending.py  (also pytest-compatible)

Expected stiffness of the criss-cross grid (bench/bending_resolution.py `form`, float64): a free strip along a grid
axis has D_eff = 0.80 D, along a diagonal 1.00 D, no bend-twist coupling. Not 1.0 along the axes because the
grid has two vertex classes (8- and 4-valent) whose relative offset relaxes under bending; the weights are exact
for affine (vertices on the surface) cylindrical bending.
Cantilevers: 5 % tip deflection, critical drag, D_eff from moment / curvature of the centre line. Parameters are
where the engine is accurate: here D dt^2 / (rho h^4) <= 1.7 (the study's runs settled up to ~5 in these units and
failed to come to rest from ~6: stiff bending on fine cells is outside the learned solver's range), and loads per
vertex (>= 2e-7 N) well above float32 membrane noise (tri_ke 1: ~2e-8 N). ~75 s on a busy GPU.
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from examples.scenes import _sheet
from infer import Simulation, load_plan_and_scene
from nedo.config import Material, PhysicsConfig, SolverConfig
from nedo.energy import Energy
from nedo.model import ModelBuilder
from nedo.scene import Scene

DEV = torch.device("cuda")
WEIGHTS = ROOT / "checkpoints/2026-12-08.pt"
D, DENSITY, LENGTH, WIDTH = 1.5e-4, 0.5, 0.2, 0.04
AXIS, DIAGONAL = 0.80, 1.00  # D_eff / D of the criss-cross grid along an axis / a diagonal


def _strip(h, along="x"):
    """LENGTH x WIDTH strip cut from `_sheet` (same faces); (u, v) = (along, across) rest coordinates."""
    n = round(LENGTH / h) + 1
    vertices, faces = _sheet(n, LENGTH, 0.0)
    i, j = np.divmod(np.arange(n * n), n)
    across = j if along == "x" else i
    keep = np.all(across[faces] <= round(WIDTH / h), axis=1)
    used, faces = np.unique(faces[keep], return_inverse=True)
    uv = np.stack((i, j), 1)[used] * h if along == "x" else np.stack((j, i), 1)[used] * h
    return uv, faces.reshape(-1, 3)


def _bias_strip(s):
    """The criss-cross grid cut at 45 degrees: vertices (p s, q s) with p + q even, cell side s sqrt 2; cells at
    p + q odd, their diagonal along the strip in odd columns p, across it in even ones; half cells at the border."""
    P, Q = round(LENGTH / s), round(WIDTH / s)
    pq = [(p, q) for p in range(P + 1) for q in range(Q + 1) if (p + q) % 2 == 0]
    ids = {v: k for k, v in enumerate(pq)}
    faces = []
    for p in range(P + 1):
        for q in range(Q + 1):
            if (p + q) % 2:
                w, s_, e, n = (ids.get(c, -1) for c in ((p - 1, q), (p, q - 1), (p + 1, q), (p, q + 1)))
                if min(w, s_, e, n) < 0:
                    faces.append([c for c in (w, s_, e, n) if c >= 0])
                else:
                    faces += [[w, s_, e], [w, e, n]] if p % 2 else [[w, s_, n], [s_, e, n]]
    return np.array(pq) * s, np.array(faces)


def _cantilever(uv, faces, clamp, stride, iterations=20):
    """Strip along u clamped at u <= clamp, centred, in the xz-plane; returns D_eff / D. The curvature is taken on
    every `stride`-th centre-line vertex, so that all are of one vertex class (the two classes of the criss-cross
    grid sit at different heights when bent)."""
    rest = np.stack((uv[:, 0] - LENGTH / 2, np.zeros(len(uv)), uv[:, 1] - WIDTH / 2), 1)
    span = LENGTH - clamp
    gravity = 0.05 * 8 * AXIS * D / (DENSITY * span ** 3)
    omega = 3.516 * math.sqrt(AXIS * D / (DENSITY * span ** 4))
    overrides = ["scene.balls=[]", f"material.bend_stiffness={D}", f"material.density={DENSITY}",
                 "material.tri_ke=1.0", "material.tri_ka=2.0", "material.bend_damping=0.0",
                 f"physics.gravity={gravity}", f"physics.damping_rate={2 * omega}", f"solver.iterations={iterations}"]
    plan, config, _ = load_plan_and_scene(ROOT / "examples/configs/jelly.yaml", DEV, overrides)
    x0 = torch.as_tensor(rest, dtype=torch.float32, device=DEV)
    pin = torch.as_tensor(uv[:, 0] <= clamp + 1e-9, device=DEV)
    targets = x0[pin].clone()
    scene = Scene.procedural(
        rest=x0, faces=torch.as_tensor(faces, dtype=torch.long, device=DEV), positions=x0.clone(),
        velocity=torch.zeros_like(x0), components=np.zeros(len(rest), dtype=np.int64), times=np.array([0.0, 1e6]),
        device=DEV, pin_mask=pin, pins_at=lambda _t: targets)
    sim = Simulation(plan, config, scene, WEIGHTS)
    sim.advance(int(12 / omega / sim.dt))
    x = sim.state.positions.double().cpu().numpy()
    assert float(sim.state.velocity.norm(dim=1).max()) < 1e-4
    mass = sim.model.vertex_mass.double().cpu().numpy()
    centre = np.flatnonzero(np.abs(uv[:, 1] - WIDTH / 2) < 1e-9)
    centre = centre[np.argsort(uv[centre, 0])][::stride]
    u, w = uv[centre, 0], -x[centre, 1]
    moment = np.array([gravity * (mass * np.clip(uv[:, 0] - s, 0, None)).sum() / WIDTH for s in u[1:-1]])
    curvature = (w[2:] - 2 * w[1:-1] + w[:-2]) / (u[1] - u[0]) ** 2
    use = u[1:-1] >= clamp + WIDTH - 1e-9  # one width from the clamp
    return (moment[use] ** 2).sum() / (moment[use] * curvature[use]).sum() / D


def test_resolution_independent():
    """Along x at 20, 10 and 6.7 mm cells: D_eff / D = 0.80 within 4 %, spread over resolution < 4 %."""
    ratios = []
    for h in (0.02, 0.01, 0.2 / 30):
        ratios.append(_cantilever(*_strip(h), clamp=h, stride=2))
    print("  D_eff / D along x at h = 20, 10, 6.7 mm:", np.round(ratios, 4))
    assert all(abs(r / AXIS - 1) < 0.04 for r in ratios), ratios
    assert max(ratios) / min(ratios) < 1.04, ratios


def test_direction():
    """Along z (same as x) and along a diagonal (1.00) of the criss-cross grid, within 4 %."""
    along_z = _cantilever(*_strip(0.01, along="z"), clamp=0.01, stride=2)
    diagonal = _cantilever(*_bias_strip(0.01), clamp=0.02, stride=1)  # cells 14 mm; centre-line spacing 2 s
    print(f"  D_eff / D along z {along_z:.4f}, along a diagonal {diagonal:.4f}")
    assert abs(along_z / AXIS - 1) < 0.04, along_z
    assert abs(diagonal / DIAGONAL - 1) < 0.04, diagonal


def _sheet_model(n, material):
    vertices, faces = _sheet(n, 0.2, 0.0)
    rest = torch.as_tensor(vertices, dtype=torch.float32, device=DEV)
    return ModelBuilder(rest, torch.as_tensor(faces, device=DEV)).build(material, PhysicsConfig(gravity=0.0))


def test_weights():
    """Legacy (bend_stiffness None): weights bitwise edge_ke * L and the yield state bitwise bend_yield, as before.
    New: D L^2 / A, A = rest area of the edge's two triangles."""
    legacy = _sheet_model(9, Material(edge_ke=0.0123, bend_yield=0.02))
    rest, hinges = legacy.rest, legacy.bending_indices
    length = (rest[hinges[:, 3]] - rest[hinges[:, 2]]).norm(dim=-1)
    assert torch.equal(legacy.bending_weight, 0.0123 * length)
    state = Energy(legacy, SolverConfig()).bending_state
    assert torch.equal(state[:, 1], torch.full_like(state[:, 1], 0.02))

    model = _sheet_model(9, Material(edge_ke=0.0123, bend_stiffness=2e-4, bend_yield=5.0))
    x = rest.double()
    area = lambda a, b, c: 0.5 * torch.linalg.cross(x[b] - x[a], x[c] - x[a]).norm(dim=-1)
    A = area(hinges[:, 0], hinges[:, 2], hinges[:, 3]) + area(hinges[:, 1], hinges[:, 2], hinges[:, 3])
    assert torch.allclose(model.bending_weight.double(), 2e-4 * length.double() ** 2 / A, rtol=1e-6)
    assert torch.allclose(model.bend_yield.double(), 5.0 * A / length.double(), rtol=1e-6)


def _hinge_angles(energy, x):
    import warp as wp
    from nedo.energy.kernels import hinge_angles
    out = torch.zeros(len(energy.model.bending_indices), device=DEV)
    wp.launch(hinge_angles, len(out), inputs=[wp.from_torch(x.contiguous(), dtype=wp.vec3), energy.static[4],
                                              wp.from_torch(out)])
    return out


def test_plastic_yield_curvature():
    """Sheets at 20, 10 and 5 mm cells wrapped onto a cylinder (axis along z): no hinge flows at 0.98 of the yield
    curvature, and at 1.5 x the plastic curvature committed, rest angle / (A / L), is (k - k_y) / (1 + H) at every
    resolution. Below yield the energy per area is D k^2 / 2, so the yield moment is D k_y."""
    k_y, hardening = 4.0, 0.3
    for n in (11, 21, 41):
        h = 0.2 / (n - 1)
        material = Material(tri_ke=0.0, tri_ka=0.0, bend_stiffness=D, bend_yield=k_y, bend_hardening=hardening)
        for factor in (0.98, 1.5):
            energy = Energy(_sheet_model(n, material), SolverConfig())
            k = factor * k_y
            rest = energy.model.rest
            x = torch.stack((torch.sin(k * rest[:, 0]) / k, (1 - torch.cos(k * rest[:, 0])) / k, rest[:, 2]), 1)
            angles = _hinge_angles(energy, x)
            if factor < 1:
                # only edges along z bend: 1/2 D k^2 per area over the (n - 2) (n - 1) cells they cover
                bending = float(energy.evaluate(x, x, x, None, cloth_pairs=None)[1]["bending"])
                expected = 0.5 * D * k * k * (n - 2) * (n - 1) * h * h
                assert abs(bending / expected - 1) < 2e-3, (n, bending, expected)
            energy.plastic_flow(x)
            rest_angle = energy.bending_state[:, 0]
            scale = energy.model.bend_yield / k_y  # A / L
            bent = angles.abs() > 1e-6
            if factor < 1:
                assert rest_angle.abs().max() < 1e-7, (n, rest_angle.abs().max())
            else:
                plastic_curvature = (rest_angle[bent] / scale[bent]).abs()
                expected = (k - k_y) / (1 + hardening)
                assert (plastic_curvature / expected - 1).abs().max() < 1e-3, (n, plastic_curvature, expected)
                assert rest_angle[~bent].abs().max() < 1e-7


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
