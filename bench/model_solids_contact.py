"""Is the physical MODEL right for tet soft bodies and contact? Measured vs theory, independent of solver convergence.

    CUDA_VISIBLE_DEVICES=3 TRITON_CACHE_DIR=$HOME/.cache/triton .venv/bin/python bench/model_solids_contact.py

No arguments; prints one row per check as it goes and the whole table at the end (~7 min on a shared GPU).
Static checks let the scene come to rest under global drag (`physics.damping_rate`) and print the rest speed and
the drift over further steps; dynamic checks sweep the iteration count K and the time step.

1 material   E, nu of a block at small strain: (a) from the stress kernel alone, (b) a column under its own weight
2 beam       cantilever tip deflection vs beam theory and vs a linear FE solve of the same mesh (locking)
3 squash     volume and force of a cube squeezed between frictionless plates; where it goes unstable / inverts
4 contact    resting gap of cloth and tet blocks vs the penalty law, ground reaction vs weight
5 bounce     energy kept by a dropped ball vs K and dt; momentum balance; ringing bar vs implicit Euler
6 cloth+ball trampoline: pin reaction vs weight, cloth-ball clearance
7 scales     what dt = 1/300 means for the default soft-body materials (analytic)
"""
import gc
import math
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree
import torch
import trimesh
import warp as wp

wp.config.log_level = wp.LOG_WARNING  # no banner / module-load lines between the table rows
torch.set_num_threads(8)  # the CPU parts (FE solve, float64 Hessians) are small; the machine is shared
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from examples.scenes import _cuboid_tets, _soft_ball
from infer import Simulation, load_plan_and_scene
from nedo.config import TetMaterial
from nedo.energy.tet import _tet_gradient
from nedo.scene import Scene

DEV = torch.device("cuda")
WEIGHTS = ROOT / "checkpoints/2026-12-08.pt"
G = 9.81
RADIUS, STIFFNESS = 0.002, 1000.0  # contact defaults (PhysicsConfig)
ROWS = []


def row(check, case, quantity, measured, theory=None, note=""):
    ratio = "" if theory in (None, 0) or not np.isfinite(theory) else f"{measured / theory:.3f}"
    cells = (check, case, quantity, f"{measured:.5g}", "" if theory is None else f"{theory:.5g}", ratio, note)
    ROWS.append(cells)
    print(" | ".join(cells), flush=True)


def print_table():
    head = ("check", "case", "quantity", "measured", "theory", "meas/th", "note")
    widths = [max(len(r[i]) for r in [head, *ROWS]) for i in range(len(head))]
    print()
    for r in [head, tuple("-" * w for w in widths), *ROWS]:
        print(" | ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip())


def T(a, dtype=torch.float32):
    return torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=DEV)


def slab(side=3.0, thick=0.5, top=True):
    """Box collider with its top (or bottom) face on y = 0."""
    box = trimesh.creation.box(extents=[side, thick, side])
    box.apply_translation([0, -thick / 2 if top else thick / 2, 0])
    return T(box.vertices), T(box.faces, torch.long)


TET_BASE = ["physics.dt=0.0033333333333333335", "physics.damping_rate=0.0", "physics.body_contact_stiffness=1000.0",
            "physics.cloth_contact_stiffness=1000.0", "solver.dat=true", "solver.query_radius=0.005",
            "solver.iterations=30", "material.lame_shift=true"]


def tet_sim(rest_np, tets_np, *, pos_np=None, pin_np=None, ground=True, collider=None, overrides=()):
    """Tet-only scene (`material` = the tets) on the settings of the squishy-ball scene. `collider` = (faces, body_at)
    replaces the ground slab."""
    plan, config, _ = load_plan_and_scene(ROOT / "examples/configs/beam-stiffness-ratio.yaml", DEV,
                                          [*TET_BASE, *overrides])
    rest = T(rest_np)
    positions = rest.clone() if pos_np is None else T(pos_np)
    kw = {}
    if collider is not None:
        kw.update(body_faces=collider[0], body_at=collider[1])
    elif ground:
        gv, gf = slab()
        kw.update(body_faces=gf, body_at=lambda _t: gv)
    if pin_np is not None:
        pin_mask = T(pin_np, torch.bool)
        targets = positions[pin_mask].clone()
        kw.update(pin_mask=pin_mask, pins_at=lambda _t: targets)
    scene = Scene.procedural(rest=rest, positions=positions, velocity=torch.zeros_like(rest),
                             components=np.zeros(len(rest), dtype=np.int64), times=np.array([0.0, 1e9]),
                             device=DEV, tets=T(tets_np, torch.long), **kw)
    return Simulation(plan, config, scene, WEIGHTS)


def unpermute(sim, tensor):
    return (tensor if sim.inv_perm is None else tensor[sim.inv_perm]).double().cpu().numpy()


def pos(sim):
    """Positions in the scene's own vertex order (the solver Morton-orders unpinned scenes)."""
    return unpermute(sim, sim.state.positions)


def mass(sim):
    return unpermute(sim, sim.model.vertex_mass)


def vrms(sim):
    return float(sim.state.velocity.norm(dim=1).pow(2).mean().sqrt())


def ground_force(sim, component=0):
    """Upward reaction of collider `component` on the deformables [N]."""
    return -float(sim.solver.body_wrench(sim.state)[component, 0, 1])


def free(sim):
    del sim
    gc.collect()
    torch.cuda.empty_cache()


def linearised(e, nu, shift):
    """Small-strain E, nu of the kernel's energy: mu_eff = mu, lam_eff = lam_kernel - mu."""
    mu, lam = TetMaterial(young_modulus=e, poisson_ratio=nu, lame_shift=shift).lame
    lam -= mu
    return mu * (3 * lam + 2 * mu) / (lam + mu), lam / (2 * (lam + mu))


# ---------------------------------------------------------------------------------------------- 1 material

def check_material_kernel():
    """Homogeneous strain on a cube, nodal forces from the engine's `_tet_gradient`: no solver involved."""
    side, n, eps, e = 0.1, 4, 1e-3, 1e5
    rest, tets = _cuboid_tets(n, n, n, side / n)
    pin = np.zeros(len(rest), bool)
    pin[0] = True
    sim = tet_sim(rest, tets, pin_np=pin, ground=False)
    energy = sim.solver.energy
    top, right = T(rest[:, 1] > side - 1e-9, torch.bool), T(rest[:, 0] > side - 1e-9, torch.bool)

    def stress(mu, lam, ey, el):
        x = (sim.scene.rest.double() * torch.tensor([1 + el, 1 + ey, 1 + el], device=DEV)).float().contiguous()
        g = torch.zeros_like(x)
        wp.launch(_tet_gradient, len(energy._tets_i32), device=str(DEV), inputs=[
            wp.from_torch(x, dtype=wp.vec3), energy._tets_wp, energy._dm_inv_wp, energy._volume_wp, mu, lam,
            wp.from_torch(x, dtype=wp.vec3), 0.0, 0.0, wp.from_torch(g, dtype=wp.vec3)])
        wp.synchronize()
        return float(g[top, 1].double().sum()) / side ** 2, float(g[right, 0].double().sum()) / side ** 2

    for shift in (True, False):
        for nu in (0.3, 0.4, 0.45):
            mu, lam = TetMaterial(young_modulus=e, poisson_ratio=nu, lame_shift=shift).lame
            # lateral strain that frees the sides (the lateral stress is linear in it at this strain)
            s0, s1 = stress(mu, lam, eps, 0.0)[1], stress(mu, lam, eps, -0.5 * eps)[1]
            el = 0.5 * eps * s0 / (s1 - s0)
            e_eff, nu_eff = stress(mu, lam, eps, el)[0] / eps, -el / eps
            e_th, nu_th = linearised(e, nu, shift)
            case = f"kernel, lame_shift={shift}, configured E=1e5 nu={nu}"
            row("1 material", case, "E_eff [Pa]", e_eff, e_th, f"configured {e:.0f}: x{e_eff / e:.3f}")
            row("1 material", case, "nu_eff", nu_eff, nu_th, f"configured {nu}")
    free(sim)


def check_column():
    """Column on frictionless ground under its own weight (1 % strain at the base). Uniaxial stress rho g (H - y):
    layer-mean u_y(y) = c - rho g (H y - y^2/2) / E, lateral strain nu rho g (H - y) / E. Bottom layer left out."""
    e, rho = 1e5, 1000.0
    cases = [(True, nu, mesh) for nu in (0.3, 0.4, 0.45) for mesh in ((4, 8), (8, 16))]
    cases += [(False, nu, (8, 16)) for nu in (0.3, 0.4, 0.45)]
    cases += [(True, 0.4, (8, 16), 60)]
    for shift, nu, (nx, ny), *rest_args in cases:
        iters = rest_args[0] if rest_args else 30
        cell = 0.1 / ny
        rest, tets = _cuboid_tets(nx, ny, nx, cell)
        height, width = ny * cell, nx * cell
        rest[:, [0, 2]] -= width / 2
        start = rest.copy()
        start[:, 1] += 0.0019
        sim = tet_sim(rest, tets, pos_np=start, overrides=[
            f"material.young_modulus={e}", f"material.poisson_ratio={nu}",
            f"material.lame_shift={'true' if shift else 'false'}", "material.friction=0.0",
            "physics.damping_rate=10.0", f"solver.iterations={iters}"])
        ys = np.unique(rest[:, 1])

        def fit():
            p = pos(sim)
            uy = np.array([(p - rest)[rest[:, 1] == y, 1].mean() for y in ys])
            basis = np.stack([np.ones_like(ys), -rho * G * (height * ys - ys ** 2 / 2)], 1)
            e_eff = 1 / np.linalg.lstsq(basis[1:], uy[1:], rcond=None)[0][1]
            lateral = np.zeros(len(ys))
            for axis in (0, 2):
                hi, lo = rest[:, axis] > width / 2 - 1e-9, rest[:, axis] < -width / 2 + 1e-9
                lateral += [(p[(rest[:, 1] == y) & hi, axis].mean() - p[(rest[:, 1] == y) & lo, axis].mean() - width)
                            / (2 * width) for y in ys]
            load = rho * G * (height - ys)
            return e_eff, e_eff * (lateral[1:] * load[1:]).sum() / (load[1:] ** 2).sum()

        sim.advance(900)
        first = fit()
        sim.advance(300)
        e_eff, nu_eff = fit()
        e_th, nu_th = linearised(e, nu, shift)
        case = f"column {nx}x{ny}x{nx}, lame_shift={shift}, nu={nu}, K={iters}"
        note = f"rest {vrms(sim) * 1e3:.3f} mm/s; +1 s changes it {abs(e_eff / first[0] - 1):.0e}"
        row("1 material", case, "E_eff [Pa]", e_eff, e_th, note)
        row("1 material", case, "nu_eff", nu_eff, nu_th, f"configured {nu}; +1 s changes it {abs(nu_eff - first[1]):.0e}")
        free(sim)


# ---------------------------------------------------------------------------------------------- 2 beam

def linear_fe(rest, tets, fixed, mu, lam, rho, g):
    """Static small-strain solution on the same linear tets, lumped gravity load as in the engine: u (N, 3)."""
    corners = rest[tets]
    dm = np.transpose(corners[:, 1:] - corners[:, :1], (0, 2, 1))
    volume = np.linalg.det(dm) / 6
    inverse = np.linalg.inv(dm)
    grads = np.concatenate([-inverse.sum(1, keepdims=True), inverse], 1)  # (M, 4, 3) shape-function gradients
    ke = (lam * np.einsum("mai,mbj->mabij", grads, grads) + mu * np.einsum("maj,mbi->mabij", grads, grads)
          + mu * np.einsum("mak,mbk->mab", grads, grads)[..., None, None] * np.eye(3))
    ke *= volume[:, None, None, None, None]
    shape = (len(tets), 4, 4, 3, 3)
    rows = np.broadcast_to(3 * tets[:, :, None, None, None] + np.arange(3)[None, None, None, :, None], shape)
    cols = np.broadcast_to(3 * tets[:, None, :, None, None] + np.arange(3)[None, None, None, None, :], shape)
    size = 3 * len(rest)
    stiffness = sp.coo_matrix((ke.ravel(), (rows.ravel(), cols.ravel())), shape=(size, size)).tocsr()
    lumped = np.zeros(len(rest))
    np.add.at(lumped, tets.ravel(), np.repeat(volume * rho / 4, 4))
    force = np.zeros((len(rest), 3))
    force[:, 1] = -lumped * g
    dofs = np.repeat(~fixed, 3)
    u = np.zeros(size)
    u[dofs] = spla.spsolve(stiffness[dofs][:, dofs].tocsc(), force.ravel()[dofs])
    return u.reshape(-1, 3)


def check_beam():
    """Cantilever L = 0.2, h = 0.025 (square section), E = 1e6, g = 1: tip deflection 2 % of L.
    Beam theory = Euler-Bernoulli 3 rho g L^4 / (2 E h^2) with the Timoshenko shear term (+1.6 %)."""
    length, h, e, g, rho = 0.2, 0.025, 1e6, 1.0, 1000.0
    for nu in (0.3, 0.45):
        mu, lam = e / (2 * (1 + nu)), e * nu / ((1 + nu) * (1 - 2 * nu))
        theory = 3 * rho * g * length ** 4 / (2 * e * h ** 2) * (1 + 0.8 * (1 + nu) * (h / length) ** 2)
        for n in (1, 2, 4, 8):
            cell = h / n
            rest, tets = _cuboid_tets(round(length / cell), n, n, cell)
            pin, tip = rest[:, 0] < 1e-9, rest[:, 0] > length - 1e-9
            u_fe = linear_fe(rest, tets, pin, mu, lam, rho, g)
            fe = -u_fe[tip, 1].mean()
            case = f"cantilever nu={nu}, {n} cell(s) across ({len(rest)} verts)"
            row("2 beam", case, "tip deflection, linear FE same mesh [mm]", fe * 1e3, theory * 1e3,
                f"locking; sideways {abs(u_fe[tip, 2].mean()) / fe:.0%} of it (Kuhn mesh bias)")
            for offset in ((0.0, 3.2, 12.8) if (n == 2 and nu == 0.3) else (0.0,) if n < 8 else ()):
                shifted = rest + offset
                sim = tet_sim(shifted, tets, pos_np=shifted + u_fe, pin_np=pin, ground=False, overrides=[
                    f"material.young_modulus={e}", f"material.poisson_ratio={nu}", f"physics.gravity={g}",
                    "physics.damping_rate=20.0", "physics.body_contact_stiffness=0.0",
                    "physics.cloth_contact_stiffness=0.0", "solver.dat=false"])
                sim.advance(900)
                first = -(pos(sim) - shifted)[tip, 1].mean()
                sim.advance(600)
                tip_now = -(pos(sim) - shifted)[tip, 1].mean()
                where = "" if offset == 0 else f", beam {offset} m from the origin"
                row("2 beam", case + where, "tip deflection, simulated from the FE state [mm]", tip_now * 1e3, fe * 1e3,
                    f"rest {vrms(sim) * 1e3:.3f} mm/s; last 2 s moved it {(tip_now - first) * 1e3:+.3f} mm")
                free(sim)


# ---------------------------------------------------------------------------------------------- 3 squash

def uniaxial_model(mu, lam, stretch):
    """Homogeneous uniaxial stress in the kernel's energy, F = diag(a, stretch, a): J and nominal stress."""
    j = 1 + mu / lam * (1 - 1 / stretch)
    return j, mu * (stretch - j / stretch ** 2)


def stability_onset(nu, n):
    """Largest axial stretch at which homogeneous uniaxial compression between frictionless rigid plates stops being
    a minimum of the discrete energy (float64 Hessian of the kernel's formula; no solver)."""
    rest, tets = _cuboid_tets(n, n, n, 1.0 / n)
    rest[:, [0, 2]] -= 0.5
    mu, lam = TetMaterial(young_modulus=1.0, poisson_ratio=nu).lame
    x_rest, t = torch.tensor(rest, dtype=torch.float64), torch.tensor(tets)
    dm = (x_rest[t][:, 1:] - x_rest[t][:, :1]).transpose(1, 2)
    dm_inverse, volume = torch.linalg.inv(dm), torch.linalg.det(dm) / 6

    def energy(flat):
        corners = flat.reshape(-1, 3)[t]
        f = (corners[:, 1:] - corners[:, :1]).transpose(1, 2) @ dm_inverse
        j = torch.linalg.det(f)
        return (volume * (0.5 * mu * ((f * f).sum((1, 2)) - 3) + 0.5 * lam * (j - 1 - mu / lam) ** 2)).sum()

    on_plate = (rest[:, 1] < 1e-9) | (rest[:, 1] > 1 - 1e-9)
    mask = np.ones((len(rest), 3), bool)
    mask[on_plate, 1] = False  # plates fix y there; x, z slide
    dofs = np.flatnonzero(mask.ravel())

    def lowest(stretch):
        a = math.sqrt(uniaxial_model(mu, lam, stretch)[0] / stretch)
        x = x_rest * torch.tensor([a, stretch, a], dtype=torch.float64)
        hessian = torch.autograd.functional.hessian(energy, x.reshape(-1)).numpy()[np.ix_(dofs, dofs)]
        p = x.numpy()
        rigid = np.zeros((3, len(rest), 3))  # translations in x, z and rotation about y cost nothing
        rigid[0, :, 0] = rigid[1, :, 2] = 1
        rigid[2, :, 0], rigid[2, :, 2] = p[:, 2], -p[:, 0]
        q = np.linalg.qr(rigid.reshape(3, -1)[:, dofs].T)[0]
        project = np.eye(len(dofs)) - q @ q.T
        return np.linalg.eigvalsh(project @ hessian @ project + q @ q.T)[0]

    collapse = mu / (lam + mu)  # below this stretch the homogeneous solution itself ceases to exist
    stable = 0.95
    for stretch in np.arange(0.90, collapse + 0.02, -0.05):
        if lowest(stretch) < 0:
            unstable = stretch
            for _ in range(4):
                mid = 0.5 * (stable + unstable)
                stable, unstable = (stable, mid) if lowest(mid) < 0 else (mid, unstable)
            return 0.5 * (stable + unstable)
        stable = stretch
    return None


def check_squash():
    """5 cm cube, E = 5e4, between frictionless ground and a plate that descends 50 % in 1.5 s, holds 1 s, lifts."""
    side, n, e, ramp, hold, dt = 0.05, 10, 5e4, 450, 300, 1 / 300
    cell = side / n
    for nu in (0.45, 0.4, 0.3):
        rest, tets = _cuboid_tets(n, n, n, cell)
        rest[:, [0, 2]] -= side / 2
        start = rest.copy()
        start[:, 1] += RADIUS
        (gv, gf), (pv, pf) = slab(1.0, 0.2), slab(1.0, 0.2, top=False)

        def lid(t):
            step = t / dt
            down = min(step / ramp, 1.0) - min(max((step - ramp - hold) / ramp, 0.0), 1.0)
            return side + 2 * RADIUS - 0.5 * side * down

        sim = tet_sim(rest, tets, pos_np=start, collider=(
            torch.cat((gf, pf + len(gv))), lambda t: torch.cat((gv, pv + pv.new_tensor([0.0, lid(t), 0.0])))),
            overrides=["material.young_modulus=50000.0", f"material.poisson_ratio={nu}", "material.friction=0.0",
                       "physics.gravity=0.0", "physics.damping_rate=10.0"])
        mu, lam = sim.model.tet_material.lame
        bottom, top = rest[:, 1] < 1e-9, rest[:, 1] > side - 1e-9

        def measure(overall=False):
            """Axial stretch (between the face means; `overall`: of the whole block, valid after it buckles),
            per-tet volume ratio, plate force."""
            p = pos(sim)
            corners = p[tets]
            j = np.linalg.det(np.transpose(corners[:, 1:] - corners[:, :1], (0, 2, 1))) / cell ** 3
            height = np.ptp(p[:, 1]) if overall else p[top, 1].mean() - p[bottom, 1].mean()
            return height / side, j, ground_force(sim, 1) * -1

        case = f"cube nu={nu}"
        for fraction in (0.1, 0.5, 0.9):
            sim.advance(round(ramp * fraction) - sim.state.frame)
            stretch, j, force = measure()
            j_th, p_th = uniaxial_model(mu, lam, stretch)
            at = f"{case}, squeezed {1 - stretch:.0%}"
            row("3 squash", at, "volume ratio J", j.mean(), j_th,
                f"small-strain nu: {1 - (1 - 2 * nu) * (1 - stretch):.4f}; incompressible: 1; min J {j.min():.3f}")
            row("3 squash", at, "plate force [N]", force, -p_th * side ** 2, "homogeneous uniaxial stress, closed form")
        sim.advance(ramp + hold - sim.state.frame)
        stretch, j, force = measure(overall=True)
        j_th, p_th = uniaxial_model(mu, lam, stretch)
        at = f"{case}, plate held 1 s at 50 % (block squeezed {1 - stretch:.0%})"
        row("3 squash", at, "volume ratio J", j.mean(), j_th, f"rest {vrms(sim) * 1e3:.2f} mm/s")
        row("3 squash", at, "min J over tets", j.min(), None, f"{int((j <= 0).sum())} of {len(j)} tets inverted")
        row("3 squash", at, "plate force [N]", force, -p_th * side ** 2, "drop = it left the homogeneous state")
        sim.advance(ramp + 300)
        _, j, _ = measure()
        row("3 squash", f"{case}, released", "J min / max", j.min(), 1.0, f"max {j.max():.4f}; shape recovered")
        free(sim)
    for nu, n in ((0.3, 3), (0.3, 6), (0.4, 3), (0.4, 6), (0.45, 6)):
        onset = stability_onset(nu, n)
        mu, lam = TetMaterial(young_modulus=1.0, poisson_ratio=nu).lame
        row("3 squash", f"model stability nu={nu}, {n} cells per side (float64 Hessian)",
            "compression where the homogeneous state stops being stable", float("nan") if onset is None else 1 - onset, None,
            f"none down to {1 - mu / (lam + mu) - 0.02:.0%}, where the homogeneous solution ends"
            if onset is None else "mesh dependent; elements can invert beyond it (finite energy at J = 0)")


# ---------------------------------------------------------------------------------------------- 4 contact

def check_contact():
    """Collider contact is per vertex: force k p^2 / r, p = r - gap. So a vertex carrying load f rests at the gap
    r - sqrt(f r / k), and a stiff body of weight W on N vertices at r - sqrt(W r / (k N))."""
    for density, stiffness in ((0.2, 1000.0), (2.0, 1000.0), (0.2, 100.0)):
        plan, config, scene = load_plan_and_scene(ROOT / "examples/configs/jelly.yaml", DEV, [
            "scene.balls=[]", "scene.side=0.2", "scene.resolution=21", "scene.sheet_height=0.0021",
            f"material.density={density}", f"physics.body_contact_stiffness={stiffness}",
            "physics.damping_rate=10.0", "solver.iterations=30"])
        sim = Simulation(plan, config, scene, WEIGHTS)
        sim.advance(900)
        p, m = pos(sim), mass(sim)
        theory = RADIUS - np.sqrt(m * G * RADIUS / stiffness)
        inner = m > 0.99 * m.max()
        case = f"sheet {density} kg/m2, 1 cm cells, k={stiffness:.0f}"
        row("4 contact", case, "gap to the ground [mm]", p[inner, 1].mean() * 1e3, theory[inner].mean() * 1e3,
            f"worst vertex off by {np.abs(p[:, 1] - theory).max() * 1e6:.2f} um; rest {vrms(sim) * 1e3:.4f} mm/s")
        row("4 contact", case, "ground reaction [N]", ground_force(sim), m.sum() * G, "body_wrench vs weight")
        free(sim)
    for n, rho, e in ((4, 1000.0, 1e5), (8, 1000.0, 1e5), (2, 1000.0, 1e6), (2, 8000.0, 1e6), (4, 8000.0, 1e6)):
        side = 0.1
        rest, tets = _cuboid_tets(n, n, n, side / n)
        rest[:, [0, 2]] -= side / 2
        start = rest.copy()
        start[:, 1] += 0.0019
        sim = tet_sim(rest, tets, pos_np=start, overrides=[
            f"material.young_modulus={e}", f"material.density={rho}", "material.friction=0.0",
            "physics.damping_rate=10.0"])
        sim.advance(900)
        p, weight = pos(sim), mass(sim).sum() * G
        bottom = rest[:, 1] < 1e-9
        gap = RADIUS - math.sqrt(weight * RADIUS / (STIFFNESS * bottom.sum()))
        case = f"10 cm cube, {rho:.0f} kg/m3, E={e:.0e}, {bottom.sum()} base verts ({weight / bottom.sum():.2f} N each)"
        row("4 contact", case, "mean gap to the ground [mm]", p[bottom, 1].mean() * 1e3, gap * 1e3,
            f"min {p[bottom, 1].min() * 1e3:.3f} mm; negative = below the collider surface; rest {vrms(sim) * 1e3:.3f} mm/s")
        row("4 contact", case, "ground reaction [N]", ground_force(sim), weight, "body_wrench vs weight")
        law = (STIFFNESS * np.maximum(RADIUS - p[bottom, 1], 0.0) ** 2 / RADIUS).sum()
        row("4 contact", case, "k p^2 / r summed over the base vertices [N]", law, weight,
            "more than the weight = some vertex inside the layer got no force")
        free(sim)


# ---------------------------------------------------------------------------------------------- 5 bounce

def bounce(e, iterations, dt, *, radius=0.06, cells=8, drop=0.2):
    """A ball (0.9 kg) dropped with its lowest point `drop` above the contact layer; first contact episode.
    `momentum` = sum over the contact steps of |M dv - dt (F_ground - M g)| / impulse: zero when every implicit
    Euler step is solved, so it is the solver's error, not the model's."""
    verts, tets = _soft_ball(cells, radius)
    verts[:, 1] += radius + RADIUS + drop
    sim = tet_sim(verts, tets, overrides=[f"material.young_modulus={e}", "material.poisson_ratio=0.4",
                                          f"physics.dt={dt}", f"solver.iterations={iterations}"])
    m = sim.model.vertex_mass.double()
    total = float(m.sum())
    vy, force, lowest = [], [], []
    for _ in range(int(2.2 * math.sqrt(2 * drop / G) / dt)):
        sim.advance(1)
        vy.append(float((sim.state.velocity[:, 1].double() * m).sum() / total))
        force.append(ground_force(sim))
        lowest.append(float(sim.state.positions[:, 1].min()))
        if len(force) > 2 and force[-1] == 0 and force[-2] > 0:
            break
    vy, force = np.array(vy), np.array(force)
    first = int(np.flatnonzero(force > 0)[0])
    last = len(force) - 2
    residual = total * np.diff(vy)[first - 1:last] - dt * (force[first:last + 1] - total * G)
    free(sim)
    return dict(v_in=vy[first - 1], kept=(vy[last] / vy[first - 1]) ** 2, contact=(last - first + 1) * dt,
                sink=-min(lowest), momentum=np.abs(residual).sum() / (dt * force[first:last + 1].sum()),
                mass=total, peak=force.max())


def check_bounce():
    drop = 0.2
    for e in (5e4, 1e6):
        runs = [(k, 300) for k in (15, 30, 60, 120)] + [(60, rate) for rate in (600, 1200, 2400, 4800)]
        for iterations, rate in runs:
            r = bounce(e, iterations, 1 / rate, drop=drop)
            steps = r["contact"] * rate
            # one half-cycle of a linear oscillator of that duration under implicit Euler
            euler = math.cos(math.pi / steps) ** (2 * steps) if steps > 2 else 0.0
            case = f"ball E={e:.0e} (0.9 kg, 2 m/s), K={iterations}, dt=1/{rate}"
            row("5 bounce", case, "kinetic energy kept by the bounce", r["kept"], euler,
                f"theory = 1 mode under implicit Euler; contact {r['contact'] * 1e3:.1f} ms = {steps:.0f} steps; "
                f"momentum error {r['momentum']:.1%} of the impulse; deepest vertex {r['sink'] * 1e3:.1f} mm below "
                f"the collider surface")
            if iterations == 60 and rate == 300:
                row("5 bounce", case, "impact speed [m/s]", -r["v_in"], math.sqrt(2 * G * drop),
                    f"implicit Euler free fall: {math.sqrt(2 * G * drop) - G / (2 * rate):.4f}")
            if rate == 4800:  # Hertz impact of an elastic sphere on a rigid plane (small-strain theory, rough here)
                stiff = e / (1 - 0.4 ** 2)
                dent = (15 * r["mass"] * r["v_in"] ** 2 / (16 * math.sqrt(0.06) * stiff)) ** 0.4
                row("5 bounce", case, "contact time [ms]", r["contact"] * 1e3, 2.94 * dent / -r["v_in"] * 1e3,
                    f"Hertz; its indentation {dent * 1e3:.0f} mm of a 60 mm radius, plus the contact layer")
                row("5 bounce", case, "peak ground force [N]", r["peak"], 4 / 3 * stiff * math.sqrt(0.06) * dent ** 1.5,
                    "Hertz")
    # The same stiff ball on thin collider plates: once a vertex is past the mid-plane, the nearest face is the far one.
    for thickness, iterations in ((0.02, 30), (0.01, 30), (0.005, 30), (0.005, 120)):
        verts, tets = _soft_ball(8, 0.06)
        verts[:, 1] += 0.06 + RADIUS + drop
        plate_vertices, plate_faces = slab(3.0, thickness)
        sim = tet_sim(verts, tets, collider=(plate_faces, lambda _t: plate_vertices), overrides=[
            "material.young_modulus=1000000.0", "material.poisson_ratio=0.4", f"solver.iterations={iterations}"])
        lowest = 0.0
        for _ in range(240):
            sim.advance(1)
            lowest = min(lowest, float(sim.state.positions[:, 1].min()))
        under = int((sim.state.positions[:, 1] < -thickness).sum())
        row("5 bounce", f"ball E=1e+06 on a {thickness * 1e3:.0f} mm collider plate, K={iterations}, dt=1/300",
            "deepest vertex below the plate's top face [mm]", -lowest * 1e3, thickness * 1e3,
            f"> 1 = through the plate; {under} of {len(verts)} vertices are under it 0.8 s later")
        free(sim)


def check_ring():
    """Free-free bar (0.2 x 0.025 x 0.025, zero gravity) released from its first longitudinal mode shape:
    omega = (pi / L) sqrt(E / rho). Implicit Euler multiplies the amplitude by 1 / sqrt(1 + (omega dt)^2) per step."""
    length, h, n, rho, amplitude = 0.2, 0.025, 2, 1000.0, 1e-3
    for e, iterations, rate in ((5e4, 15, 300), (5e4, 60, 300), (5e4, 60, 1200), (1e6, 30, 300), (1e6, 120, 300)):
        dt = 1 / rate
        rest, tets = _cuboid_tets(round(length / (h / n)), n, n, h / n)
        shape = np.cos(math.pi * rest[:, 0] / length)
        start = rest.copy()
        start[:, 0] += amplitude * shape
        sim = tet_sim(rest, tets, pos_np=start, ground=False, overrides=[
            f"material.young_modulus={e}", f"physics.dt={dt}", f"solver.iterations={iterations}",
            "physics.gravity=0.0", "physics.body_contact_stiffness=0.0", "physics.cloth_contact_stiffness=0.0",
            "solver.dat=false"])
        m = mass(sim)
        weights = m * shape / (m * shape ** 2).sum()
        omega = math.pi / length * math.sqrt(e / rho)
        q = [amplitude]
        for _ in range(max(8, int(1.5 * 2 * math.pi / omega / dt) + 3)):
            sim.advance(1)
            q.append(float(((pos(sim) - rest)[:, 0] * weights).sum()))
        q = np.array(q)
        a, b = np.linalg.lstsq(np.stack([q[1:-1], q[:-2]], 1), q[2:], rcond=None)[0]  # q+ = 2 r cos(th) q - r^2 q-
        decay = math.sqrt(max(-b, 1e-30))
        phase = math.acos(min(max(a / (2 * decay), -1.0), 1.0))
        case = f"ringing bar E={e:.0e}, omega dt={omega * dt:.2f}, K={iterations}, dt=1/{rate}"
        row("5 bounce", case, "amplitude kept per step", decay, 1 / math.sqrt(1 + (omega * dt) ** 2),
            f"per period {decay ** (2 * math.pi / max(phase, 1e-9)):.3f}; exact physics: 1")
        row("5 bounce", case, "phase per step [rad]", phase, math.atan(omega * dt), f"exact physics: {omega * dt:.4f}")
        free(sim)


# ---------------------------------------------------------------------------------------------- 6 cloth + ball

def point_triangle_distance(points, triangles, k=16):
    _, candidates = cKDTree(triangles.mean(1)).query(points, k=k)
    repeated = np.repeat(points, k, axis=0)
    closest = trimesh.triangles.closest_point(triangles[candidates.ravel()], repeated)
    return np.linalg.norm(repeated - closest, axis=1).reshape(len(points), k).min(1)


def cloth_ball_clearance(sim):
    """Vertex-triangle distances between the cloth and the tet surfaces, both ways (solver vertex order)."""
    x = sim.state.positions.double().cpu().numpy()
    faces = sim.model.faces.cpu().numpy()
    count = sim.solver.base_energy.cloth_faces
    cloth_faces, ball_faces = faces[:count], faces[count:]
    return np.concatenate((point_triangle_distance(x[np.unique(ball_faces)], x[cloth_faces]),
                           point_triangle_distance(x[np.unique(cloth_faces)], x[ball_faces])))


def check_cloth_ball():
    for iterations in (15, 30):
        plan, config, scene = load_plan_and_scene(ROOT / "examples/configs/trampoline.yaml", DEV, [
            "scene.balls=[{radius: 0.06, cells: 10, centre: [0.0, 0.314, 0.0]}]", "physics.damping_rate=5.0",
            f"solver.iterations={iterations}"])
        sim = Simulation(plan, config, scene, WEIGHTS)
        m, pinned = sim.model.vertex_mass.double(), sim.model.pinned
        hanging = float(m[~pinned].sum()) * G  # ball + free part of the sheet
        sim.advance(1200)
        first = float(sim.state.positions[:, 1].min())
        sim.advance(300)
        x = sim.state.positions.contiguous()
        # elastic pull of the sheet on its pinned border = gradient there without contact, minus the pins' own weight
        gradient = sim.solver.energy.gradient(x, x.clone(), x.clone(), None, cloth_pairs=None).double()
        reaction = float(gradient[pinned, 1].sum() - m[pinned].sum() * G)
        distance = cloth_ball_clearance(sim)
        case = f"trampoline, one ball (0.9 kg) at the centre, K={iterations}"
        row("6 cloth+ball", case, "vertical pull on the pinned border [N]", reaction, hanging,
            f"ball + free sheet weight; rest {vrms(sim) * 1e3:.3f} mm/s; lowest point moved "
            f"{(float(x[:, 1].min()) - first) * 1e3:+.3f} mm in the last 1 s")
        row("6 cloth+ball", case, "min cloth-ball clearance [mm]", distance.min() * 1e3, RADIUS * 1e3,
            f"{int((distance < RADIUS).sum())} vertices inside the 2 mm radius, mean "
            f"{distance[distance < RADIUS].mean() * 1e3:.2f} mm; sag {(0.25 - float(x[~pinned, 1].min())) * 1e3:.0f} mm")
        free(sim)
    plan, config, scene = load_plan_and_scene(ROOT / "examples/configs/jelly.yaml", DEV, [
        "scene.balls=[{radius: 0.06, cells: 10, centre: [0.0, 0.063, 0.0]}]", "scene.sheet_height=0.13",
        "physics.damping_rate=5.0", "solver.iterations=30"])
    sim = Simulation(plan, config, scene, WEIGHTS)
    sim.advance(1200)
    x = sim.state.positions.double().cpu().numpy()
    ball = sim.scene.components == 1
    distance = cloth_ball_clearance(sim)
    case = "jelly: sheet draped over a ball on the ground"
    row("6 cloth+ball", case, "ground reaction [N]", ground_force(sim), float(sim.model.vertex_mass.sum()) * G,
        f"sheet + ball weight; rest {vrms(sim) * 1e3:.2f} mm/s")
    row("6 cloth+ball", case, "min cloth-ball clearance [mm]", distance.min() * 1e3, RADIUS * 1e3, "sheet weight only")
    row("6 cloth+ball", case, "ball-ground gap, lowest vertex [mm]", x[ball, 1].min() * 1e3, None,
        f"{int((x[ball, 1] < RADIUS).sum())} ball vertices in the layer carry 8.9 N")
    free(sim)


# ---------------------------------------------------------------------------------------------- 7 scales

def check_scales():
    """Analytic: wave travel per step against the element size, and what implicit Euler leaves of the lowest
    vibration mode (free sphere, spheroidal mode: omega ~ 2.6 c_s / R)."""
    dt = 1 / 300
    for name, e, nu, rho, radius, cell in (("jelly / trampoline ball", 5e4, 0.4, 1000.0, 0.06, 0.012),
                                           ("squishy-ball", 1e5, 0.4, 1000.0, 0.15, 0.006),
                                           ("same ball in rubber (not a scene)", 5e6, 0.4, 1000.0, 0.06, 0.012)):
        mu, lam = e / (2 * (1 + nu)), e * nu / ((1 + nu) * (1 - 2 * nu))
        c_p, c_s = math.sqrt((lam + 2 * mu) / rho), math.sqrt(mu / rho)
        omega = 2.6 * c_s / radius
        per_step = 1 / math.sqrt(1 + (omega * dt) ** 2)
        case = f"{name}: E={e:.0e}, R={radius}, cell~{cell * 1e3:.0f} mm"
        row("7 scales", case, "P-wave travel per step / cell", c_p * dt / cell, None,
            f"c_p {c_p:.1f} m/s, c_s {c_s:.1f} m/s, bar sqrt(E/rho) {math.sqrt(e / rho):.1f} m/s; "
            f"crosses the ball in {2 * radius / (c_p * dt):.1f} steps")
        row("7 scales", case, "lowest wobble: amplitude kept per period", per_step ** (2 * math.pi / math.atan(omega * dt)),
            None, f"~{omega / (2 * math.pi):.0f} Hz, omega dt = {omega * dt:.2f}; physical value 1 (no material damping)")


if __name__ == "__main__":
    for check in (check_material_kernel, check_column, check_beam, check_squash, check_contact, check_bounce,
                  check_ring, check_cloth_ball, check_scales):
        check()
    print_table()
