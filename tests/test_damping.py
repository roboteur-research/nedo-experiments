"""Kelvin-Voigt damping: its gradient is that of the dissipation potential, and rigid motion is not damped.

Run: CUDA_VISIBLE_DEVICES=3 .venv/bin/python tests/test_damping.py  (also pytest-compatible)
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from examples.scenes import _soft_ball
from nedo.config import Material, PhysicsConfig, SolverConfig, TetMaterial
from nedo.energy import Energy, TetEnergy
from nedo.energy.tet import DAMPING_STRAIN_CAP
from nedo.model import ModelBuilder, TetModelBuilder
from tests.test_plastic import grid

DEV = torch.device("cuda")
PHYSICS = PhysicsConfig(gravity=0.0)


def _damping_gradient(build, start, end):
    """Gradient at `end` of a step that began at `start`, minus the same without damping."""
    damped, plain = build(True), build(False)
    return (damped.gradient(end, end, start, None, cloth_pairs=None)
            - plain.gradient(end, end, start, None, cloth_pairs=None))


def _green(f):
    return 0.5 * (f.transpose(-1, -2) @ f - torch.eye(2, dtype=f.dtype, device=f.device))


def _dihedral(x, hinges):
    x0, x1, x2, x3 = (x[hinges[:, k]] for k in range(4))
    first, second, edge = torch.linalg.cross(x2 - x0, x3 - x0), torch.linalg.cross(x3 - x1, x2 - x1), x3 - x2
    n1, n2 = first / first.norm(dim=1, keepdim=True), second / second.norm(dim=1, keepdim=True)
    tangent = edge / edge.norm(dim=1, keepdim=True)
    return torch.atan2((tangent * torch.linalg.cross(n1, n2)).sum(1), (n1 * n2).sum(1))


def _check(analytic, potential, end):
    x = end.double().requires_grad_()
    reference, = torch.autograd.grad(potential(x), x)
    error = float((analytic.double() - reference).abs().max() / reference.abs().max())
    assert error < 1e-3, error


def _rigid_motion(x):
    angle = 0.3
    c, s = np.cos(angle), np.sin(angle)
    rotation = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=x.dtype, device=x.device)
    return x @ rotation.T + torch.tensor([0.2, -0.1, 0.05], dtype=x.dtype, device=x.device)


def test_membrane_damping():
    rest, faces, start = grid(5, 0.05)
    end = start + 0.02 * torch.randn(start.shape, generator=torch.Generator().manual_seed(1)).to(DEV)
    time, material = 0.004, dict(tri_ke=7.0, tri_ka=11.0, edge_ke=0.0)

    def build(damped):
        return Energy(ModelBuilder(rest, faces).build(Material(damping=time if damped else 0.0, **material), PHYSICS),
                      SolverConfig())

    model = build(True).model

    def potential(x):
        def strain(p):
            edges = torch.stack((p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]]), -1)
            return _green(edges @ model.dm_inverse.double())
        change = strain(x) - strain(start.double())
        density = material["tri_ke"] * change.square().sum((-1, -2)) + 0.5 * material["tri_ka"] * (
            change.diagonal(dim1=-1, dim2=-2).sum(-1).square())
        return time / PHYSICS.dt * (model.face_area.double() * density).sum()

    _check(_damping_gradient(build, start, end), potential, end)
    assert float(_damping_gradient(build, start, _rigid_motion(start)).abs().max()) < 1e-4


def test_bending_damping():
    rest, faces, start = grid(5, 0.05)
    end = start + 0.02 * torch.randn(start.shape, generator=torch.Generator().manual_seed(2)).to(DEV)
    time = 0.02

    def build(damped):
        material = Material(tri_ke=0.0, tri_ka=0.0, edge_ke=1.0, bend_damping=time if damped else 0.0)
        return Energy(ModelBuilder(rest, faces).build(material, PHYSICS), SolverConfig())

    model = build(True).model

    def potential(x):
        change = _dihedral(x, model.bending_indices) - _dihedral(start.double(), model.bending_indices)
        return 0.5 * time / PHYSICS.dt * (model.bending_weight.double() * change.square()).sum()

    _check(_damping_gradient(build, start, end), potential, end)
    assert float(_damping_gradient(build, start, _rigid_motion(start)).abs().max()) < 1e-4


def test_tet_damping():
    ball, tets = _soft_ball(3, 0.05)
    rest = torch.as_tensor(ball, dtype=torch.float32, device=DEV)
    tets = torch.as_tensor(tets, device=DEV)
    start = rest + 0.004 * torch.randn(rest.shape, generator=torch.Generator().manual_seed(3)).to(DEV)
    time = 0.002
    mu, lam = TetMaterial(young_modulus=5e4, lame_shift=False).lame
    shear, bulk = 2.0 * mu * time / PHYSICS.dt, (lam + 2.0 * mu / 3.0) * time / PHYSICS.dt
    q0 = shear * DAMPING_STRAIN_CAP ** 2

    def build(damped):
        material = TetMaterial(young_modulus=5e4, damping=time if damped else 0.0)
        return TetEnergy(Energy(TetModelBuilder(rest, tets).build(material, PHYSICS), SolverConfig()))

    model = build(True).model

    def q(x):  # dE : S of every tet, S uncapped
        def strain(p):
            corners = p[model.tets]
            f = (corners[:, 1:] - corners[:, :1]).transpose(1, 2) @ model.tet_dm_inverse.double()
            return 0.5 * (f.transpose(-1, -2) @ f)
        change = strain(x) - strain(start.double())
        trace = change.diagonal(dim1=-1, dim2=-2).sum(-1)
        deviator = change - trace[:, None, None] / 3.0 * torch.eye(3, dtype=x.dtype, device=x.device)
        return shear * deviator.square().sum((-1, -2)) + bulk * trace.square()

    def potential(x):
        value = q(x)
        density = torch.where(value > q0, (q0 * value).sqrt() - 0.5 * q0, 0.5 * value)
        return (model.tet_volume.double() * density).sum()

    for size, capped in ((5e-5, False), (2e-3, True)):  # below the cap everywhere; above it in ~40 % of the tets
        end = start + size * torch.randn(rest.shape, generator=torch.Generator().manual_seed(4)).to(DEV)
        assert bool((q(end.double()) > q0).any()) == capped
        gradient = _damping_gradient(build, start, end)
        _check(gradient, potential, end)
    # rigid motion: float32 round-off only (2e-5 of the gradient of the last deformation)
    rigid = _damping_gradient(build, start, _rigid_motion(start))
    assert float(rigid.abs().max()) < 1e-3 * float(gradient.abs().max())


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
