"""Stable Neo-Hookean tetrahedral elasticity wrapped around the base physical energy."""
import torch
import warp as wp

from ..warp_utils import KernelLauncher, from_torch, warp_stream

wp.set_module_options({"enable_backward": False})

# Green-strain change per step (pure shear) above which the damping's dissipation potential grows like |dE|
# instead of |dE|^2. Far above physical rates (0.3 per step = 90/s at dt 1/300); it bounds the damping stress in
# the solver's transient iterates, which move vertices ~1 mm whatever the element size and so stretch the 50 um
# sliver tets of our procedural balls by |dF| ~ 40, where the uncapped potential (~|dF|^4) explodes.
DAMPING_STRAIN_CAP = wp.constant(0.3)


@wp.func
def _tet_kinematics(x: wp.array[wp.vec3], tets: wp.array2d[wp.int32], dm: wp.mat33, t: int):
    i, j, k, l = tets[t, 0], tets[t, 1], tets[t, 2], tets[t, 3]
    f = wp.matrix_from_cols(x[j] - x[i], x[k] - x[i], x[l] - x[i]) * dm
    f0 = wp.vec3(f[0, 0], f[1, 0], f[2, 0])
    f1 = wp.vec3(f[0, 1], f[1, 1], f[2, 1])
    f2 = wp.vec3(f[0, 2], f[1, 2], f[2, 2])
    c0, c1, c2 = wp.cross(f1, f2), wp.cross(f2, f0), wp.cross(f0, f1)
    return i, j, k, l, f0, f1, f2, c0, c1, c2


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _tet_energy(
    x: wp.array[wp.vec3],
    tets: wp.array2d[wp.int32],
    dm_inverse: wp.array[wp.mat33],
    volume: wp.array[float],
    mu: float,
    lam: float,
    values: wp.array[float],
):
    t = wp.tid()
    _i, _j, _k, _l, f0, f1, f2, c0, _c1, _c2 = _tet_kinematics(x, tets, dm_inverse[t], t)
    stretch = wp.dot(f0, c0) - 1.0 - mu / lam
    invariant = wp.dot(f0, f0) + wp.dot(f1, f1) + wp.dot(f2, f2)
    values[t] = volume[t] * (0.5 * mu * (invariant - 3.0) + 0.5 * lam * stretch * stretch - 0.5 * mu * mu / lam)


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _tet_gradient(
    x: wp.array[wp.vec3],
    tets: wp.array2d[wp.int32],
    dm_inverse: wp.array[wp.mat33],
    volume: wp.array[float],
    mu: float,
    lam: float,
    start: wp.array[wp.vec3],
    shear_damping: float,
    bulk_damping: float,
    gradient: wp.array[wp.vec3],
):
    t = wp.tid()
    dm = dm_inverse[t]
    i, j, k, l, f0, f1, f2, c0, c1, c2 = _tet_kinematics(x, tets, dm, t)
    pressure = lam * (wp.dot(f0, c0) - 1.0 - mu / lam)
    stress = wp.matrix_from_cols(mu * f0 + pressure * c0, mu * f1 + pressure * c1, mu * f2 + pressure * c2)
    if shear_damping > 0.0:
        # Kelvin-Voigt (see TetEnergy): F S, S = dphi/dE of the dissipation potential in the Green-strain change dE
        # since the start of the step: S = shear_damping dev(dE) + bulk_damping tr(dE) I up to q = dE:S = q0, scaled
        # by sqrt(q0 / q) above (phi = q/2, then sqrt(q0 q) - q0/2).
        f = wp.matrix_from_cols(f0, f1, f2)
        p = wp.matrix_from_cols(start[j] - start[i], start[k] - start[i], start[l] - start[i]) * dm
        change = 0.5 * (wp.transpose(f) * f - wp.transpose(p) * p)
        trace = wp.trace(change)
        identity = wp.identity(n=3, dtype=float)
        s = shear_damping * (change - (trace / 3.0) * identity) + (bulk_damping * trace) * identity
        q = wp.ddot(change, s)
        q0 = shear_damping * DAMPING_STRAIN_CAP * DAMPING_STRAIN_CAP
        if q > q0:
            s = s * wp.sqrt(q0 / q)
        stress = stress + f * s
    h = volume[t] * stress * wp.transpose(dm)
    gj = wp.vec3(h[0, 0], h[1, 0], h[2, 0])
    gk = wp.vec3(h[0, 1], h[1, 1], h[2, 1])
    gl = wp.vec3(h[0, 2], h[1, 2], h[2, 2])
    wp.atomic_add(gradient, i, -gj - gk - gl)
    wp.atomic_add(gradient, j, gj)
    wp.atomic_add(gradient, k, gk)
    wp.atomic_add(gradient, l, gl)


class TetEnergy:
    """Add Stable Neo-Hookean tetrahedral elasticity to the base physical objective."""

    def __init__(self, base):
        wp.init()
        model = base.model
        self.base = base
        self.model = model
        material = model.tet_material
        self.mu, self.lam = material.lame
        # Kelvin-Voigt damping, gradient path only: per tet volume * phi(dE), dE the Green-strain change since the
        # start of the step, phi = time/dt (mu |dE|^2 + lam/2 tr(dE)^2) with the linear Lame parameters (lame_shift
        # adds mu to lam for the Neo-Hookean term) below DAMPING_STRAIN_CAP. Rigid motion is not damped.
        bulk = (self.lam - self.mu if material.lame_shift else self.lam) + 2.0 * self.mu / 3.0
        self.shear_damping = 2.0 * self.mu * material.damping / model.config.dt
        self.bulk_damping = bulk * material.damping / model.config.dt
        self.launcher = KernelLauncher()
        self._tets_i32 = model.tets.to(torch.int32).contiguous()
        self._dm_inv = model.tet_dm_inverse.contiguous()
        if model.tet_stiffness_scale is not None:
            self._volume = (model.tet_volume * model.tet_stiffness_scale).contiguous()
        else:
            self._volume = model.tet_volume.contiguous()
        self._tets_wp = from_torch(self._tets_i32)
        self._dm_inv_wp = from_torch(self._dm_inv, dtype=wp.mat33)
        self._volume_wp = from_torch(self._volume)

    @torch.no_grad()
    def evaluate(self, candidate, *args, **kwargs):
        value, terms = self.base.evaluate(candidate, *args, **kwargs)
        values = candidate.new_empty(len(self._tets_i32))
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(
                _tet_energy,
                len(self._tets_i32),
                inputs=[
                    (candidate, wp.vec3), self._tets_wp, self._dm_inv_wp, self._volume_wp,
                    self.mu, self.lam, values,
                ],
            )
        elastic = values.sum()
        terms["tet_elasticity"] = elastic
        return value + elastic, terms

    @torch.no_grad()
    def gradient(self, candidate, inertial, current, *args, **kwargs):
        """`current`: positions at the start of the step (the damping's reference)."""
        gradient = self.base.gradient(candidate, inertial, current, *args, **kwargs)
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(
                _tet_gradient,
                len(self._tets_i32),
                inputs=[
                    (candidate, wp.vec3), self._tets_wp, self._dm_inv_wp, self._volume_wp,
                    self.mu, self.lam, (current, wp.vec3), self.shear_damping, self.bulk_damping,
                    (gradient, wp.vec3),
                ],
            )
        return gradient
