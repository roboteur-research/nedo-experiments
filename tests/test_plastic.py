"""Elastoplastic bending: gradient consistency and return-map semantics.

Run: CUDA_VISIBLE_DEVICES=3 ext/nedo-standalone/.venv/bin/python tests/test_plastic.py  (also pytest-compatible)
"""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nedo.config import Material, PhysicsConfig, SolverConfig
from nedo.energy import Energy
from nedo.model import ModelBuilder

DEV = torch.device("cuda")
PHYSICS = PhysicsConfig(gravity=0.0)


def grid(n, noise, seed=0):
    g = torch.Generator().manual_seed(seed)
    u = torch.linspace(0, 1, n)
    x, z = torch.meshgrid(u, u, indexing="ij")
    rest = torch.stack((x, torch.zeros_like(x), z), -1).reshape(-1, 3)
    a = torch.arange(n * n).reshape(n, n)[:-1, :-1].flatten()
    b = a + n
    faces = torch.stack((torch.stack((a, b + 1, b), 1), torch.stack((a, a + 1, b + 1), 1)), 1).reshape(-1, 3)
    bent = rest + noise * torch.randn(rest.shape, generator=g)
    return rest.to(DEV), faces.to(DEV), bent.to(DEV)


def bending_only(rest, faces, **plastic):
    material = Material(tri_ke=0.0, tri_ka=0.0, edge_ke=1.0, **plastic)
    return Energy(ModelBuilder(rest, faces).build(material, PHYSICS), SolverConfig())


def total(energy, x):
    return float(energy.evaluate(x, x, x, None, cloth_pairs=None)[0])


def fd_gradient(energy, x, eps=1e-3):
    out = torch.zeros_like(x)
    for i in range(len(x)):
        for d in range(3):
            hi, lo = x.clone(), x.clone()
            hi[i, d] += eps
            lo[i, d] -= eps
            # inertia is centred on the evaluation point by `total`, so only bending varies to first order
            out[i, d] = (float(energy.evaluate(hi, x, x, None, cloth_pairs=None)[0])
                         - float(energy.evaluate(lo, x, x, None, cloth_pairs=None)[0])) / (2 * eps)
    return out


def check_gradient(energy, x):
    analytic = energy.gradient(x, x, x, None, cloth_pairs=None)
    numeric = fd_gradient(energy, x)
    # inertia adds m*eps^2/dt^2 to both FD samples and cancels; tolerance covers float32 differencing
    err = (analytic - numeric).abs().max() / numeric.abs().max()
    assert err < 2e-2, f"gradient mismatch: rel err {err:.3e}"
    return analytic


def test_elastic_unchanged():
    """No plastic parameters: empty state array, energy is 1/2 k L angle^2 as upstream."""
    rest, faces, bent = grid(5, 0.08)
    energy = bending_only(rest, faces)
    assert energy.bending_state is None and not energy.plastic
    check_gradient(energy, bent)
    flat = total(energy, rest)
    assert abs(flat) < 1e-6 and total(energy, bent) > 1e-3


def test_plastic_gradient():
    """Gradient of the incremental elastoplastic potential, with hinges on both sides of yield."""
    rest, faces, bent = grid(5, 0.08)
    energy = bending_only(rest, faces, bend_yield=0.15, bend_hardening=0.5)
    state = energy.bending_state
    state[:, 0] = 0.2 * torch.randn(len(state), device=DEV, generator=torch.Generator(DEV).manual_seed(1))
    check_gradient(energy, bent)


def fold(angle):
    """Two unit triangles sharing the edge (0,0,0)-(0,0,1), folded by `angle`."""
    rest = torch.tensor([[1.0, 0, 0], [-1.0, 0, 0], [0, 0, 0], [0, 0, 1.0]], device=DEV)
    faces = torch.tensor([[0, 2, 3], [1, 3, 2]], device=DEV)
    x = rest.clone()
    x[1] = torch.tensor([-math.cos(angle), math.sin(angle), 0.0])
    return rest, faces, x


def test_return_map():
    """Load past yield, commit, unload: rest angle and hardened yield match the closed form."""
    y0, hard = 0.1, 0.25
    rest, faces, _ = fold(0.0)
    energy = bending_only(rest, faces, bend_yield=y0, bend_hardening=hard)
    state = energy.bending_state

    # below yield nothing flows
    energy.plastic_flow(fold(0.05)[2])
    assert state[0, 0].abs() < 1e-6 and abs(float(state[0, 1]) - y0) < 1e-6

    x = fold(0.6)[2]
    angle = float(_angle(energy, x))
    assert abs(abs(angle) - 0.6) < 1e-4
    energy.plastic_flow(x)
    flow = (abs(angle) - y0) / (1 + hard)
    assert abs(abs(float(state[0, 0])) - flow) < 1e-5
    assert abs(float(state[0, 1]) - (y0 + hard * flow)) < 1e-5
    # the loaded configuration now sits exactly on the hardened yield surface
    assert abs(abs(angle - float(state[0, 0])) - float(state[0, 1])) < 1e-5
    # committing twice at the same configuration is a no-op
    before = state.clone()
    energy.plastic_flow(x)
    assert torch.allclose(state, before, atol=1e-6)
    # unloaded at the new rest angle: zero bending force, and the flat sheet is now the strained one
    relaxed = fold(abs(float(state[0, 0])))[2]  # fold(a) has dihedral sign(angle) * a
    grad = energy.gradient(relaxed, relaxed, relaxed, None, cloth_pairs=None)
    assert grad.abs().max() < 1e-4, grad
    assert energy.gradient(rest, rest, rest, None, cloth_pairs=None).abs().max() > 1e-2


def test_rest_shape():
    """bend_rest_shape: the (curved) rest mesh is stress-free."""
    _, faces, bent = grid(5, 0.08)
    curved = bending_only(bent, faces, bend_rest_shape=True)
    assert curved.gradient(bent, bent, bent, None, cloth_pairs=None).abs().max() < 1e-4
    flat = bending_only(bent, faces)
    assert flat.gradient(bent, bent, bent, None, cloth_pairs=None).abs().max() > 1e-2


def _angle(energy, x):
    import warp as wp
    from nedo.energy.kernels import hinge_angles
    out = torch.zeros(len(energy.model.bending_indices), device=DEV)
    wp.launch(hinge_angles, len(out), inputs=[wp.from_torch(x, dtype=wp.vec3), energy.static[4], wp.from_torch(out)])
    return out[0]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
