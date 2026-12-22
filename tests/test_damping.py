"""Kelvin-Voigt damping: its gradient is that of the dissipation potential, and rigid motion is not damped.

Run: CUDA_VISIBLE_DEVICES=3 .venv/bin/python tests/test_damping.py  (also pytest-compatible)
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nedo.config import Material, PhysicsConfig, SolverConfig
from nedo.energy import Energy
from nedo.model import ModelBuilder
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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
