"""Cloth statics: is the physical model (membrane + bending) what its parameters say?

Run (no arguments): CUDA_VISIBLE_DEVICES=3 TRITON_CACHE_DIR=$HOME/.cache/triton .venv/bin/python bench/model_cloth_statics.py
Takes ~8.5 min on the shared GPU; section names (`A B C D`) as arguments run a subset.

Everything is measured at rest (global drag `physics.damping_rate` kills the motion), so the learned solver's
per-step accuracy does not enter. Three independent things are compared:
  theory  - closed forms (linear elasticity, beam theory, elastica) with the parameters the code claims;
  ref     - a float64 re-implementation of the energy in this file (`Ref`), minimised by Newton;
  engine  - the simulator at rest (float32, learned solver).
`Ref` is first checked against the engine's energy values and gradient, so "ref" is the engine's model.
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from infer import Simulation, load_plan_and_scene  # noqa: E402
from nedo.scene import Scene  # noqa: E402

torch.set_num_threads(8)  # the float64 reference runs on the CPU; the machine is shared
DEV = torch.device("cuda")
WEIGHTS = ROOT / "checkpoints/2026-12-08.pt"
F64 = torch.float64
TABLE = []  # (section, check, measured, theory, note)


def row(section, check, measured, theory, note=""):
    TABLE.append((section, check, measured, theory, note))
    print(f"  [{section}] {check}: measured {measured} | theory {theory} | {note}", flush=True)


# ---------------------------------------------------------------- meshes (strip coordinates u along, v across)

def grid_strip(length, width, h, diag="pos"):
    """Right-triangle grid, cell side h. diag "pos": diagonals along (+u,+v) as in examples/scenes.py::_sheet."""
    nu, nv = round(length / h), round(width / h)
    i, j = np.meshgrid(np.arange(nu + 1), np.arange(nv + 1), indexing="ij")
    uv = np.stack((i, j), -1).reshape(-1, 2) * h
    idx = np.arange((nu + 1) * (nv + 1)).reshape(nu + 1, nv + 1)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    if diag == "pos":
        faces = np.concatenate((np.stack((a, b, c), 1), np.stack((a, c, d), 1)))
    else:
        faces = np.concatenate((np.stack((a, b, d), 1), np.stack((b, c, d), 1)))
    return uv, faces, i.ravel(), h


def diamond_strip(length, width, s, diag):
    """The same grid cut at 45 degrees: vertices at (p s, q s), p + q even; the cell side is s sqrt(2).
    diag "u": the cells' diagonals run along the strip, "v": across it."""
    P, Q = round(length / s), round(width / s)
    assert P % 2 == 0 and Q % 2 == 0
    ids = -np.ones((P + 1, Q + 1), dtype=np.int64)
    pq = [(p, q) for p in range(P + 1) for q in range(Q + 1) if (p + q) % 2 == 0]
    for n, (p, q) in enumerate(pq):
        ids[p, q] = n
    faces = []
    for p in range(P + 1):
        for q in range(Q + 1):
            if (p + q) % 2 == 0:
                continue
            w, e = (ids[p - 1, q] if p > 0 else -1), (ids[p + 1, q] if p < P else -1)
            s_, n_ = (ids[p, q - 1] if q > 0 else -1), (ids[p, q + 1] if q < Q else -1)
            corners = [w, s_, e, n_]
            if min(corners) < 0:  # a cell cut in half by the strip's border
                faces.append([c for c in corners if c >= 0])
            elif diag == "u":
                faces += [[w, s_, e], [w, e, n_]]
            else:
                faces += [[w, s_, n_], [s_, e, n_]]
    pq = np.array(pq)
    return pq * s, np.array(faces), pq[:, 0], s


# ---------------------------------------------------------------- float64 reference model

class Ref:
    """The energy as nedo/energy/kernels.py::stretching/bending + gravity define it, rebuilt from the rest mesh.
    psi = mu/2 (|F|^2 - 2J) + (ka + mu)/2 (J - 1)^2 per rest area; 1/2 edge_ke L theta^2 per interior edge."""

    def __init__(self, rest, faces, pinned, material, gravity):
        self.material, self.gravity = material, gravity
        X = torch.as_tensor(np.asarray(rest), dtype=F64)
        self.faces = f = torch.as_tensor(np.asarray(faces), dtype=torch.long)
        e1, e2 = X[f[:, 1]] - X[f[:, 0]], X[f[:, 2]] - X[f[:, 0]]
        normal = torch.linalg.cross(e1, e2)
        self.area = 0.5 * normal.norm(dim=1)
        b0 = e1 / e1.norm(dim=1, keepdim=True)
        b1 = torch.linalg.cross(normal / normal.norm(dim=1, keepdim=True), b0)
        dm = torch.stack((torch.stack(((e1 * b0).sum(1), (e2 * b0).sum(1)), 1),
                          torch.stack(((e1 * b1).sum(1), (e2 * b1).sum(1)), 1)), 1)
        self.dm_inv = torch.linalg.inv(dm)
        owner = {}
        for t, tri in enumerate(f.tolist()):
            for k in range(3):
                owner.setdefault(tuple(sorted((tri[k], tri[(k + 1) % 3]))), []).append(tri[(k + 2) % 3])
        hinges = [(o[0], o[1], a, b) for (a, b), o in owner.items() if len(o) == 2]
        self.hinges = torch.tensor(hinges, dtype=torch.long).reshape(-1, 4)
        self.hinge_length = (X[self.hinges[:, 3]] - X[self.hinges[:, 2]]).norm(dim=1)
        vertex_area = torch.zeros(len(X), dtype=F64)
        for k in range(3):
            vertex_area.index_add_(0, f[:, k], self.area / 3)
        self.mass = material["density"] * vertex_area
        self.free = torch.as_tensor(~np.asarray(pinned))

    def hinge_angles(self, x):
        x0, x1, x2, x3 = (x[self.hinges[:, k]] for k in range(4))
        n1, n2 = torch.linalg.cross(x2 - x0, x3 - x0), torch.linalg.cross(x3 - x1, x2 - x1)
        edge = x3 - x2
        n1, n2 = n1 / n1.norm(dim=1, keepdim=True), n2 / n2.norm(dim=1, keepdim=True)
        sine = (edge / edge.norm(dim=1, keepdim=True) * torch.linalg.cross(n1, n2)).sum(1)
        return torch.atan2(sine, (n1 * n2).sum(1))

    def terms(self, x):
        m = self.material
        f = self.faces
        a, b = x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]]
        f0 = a * self.dm_inv[:, 0, 0, None] + b * self.dm_inv[:, 1, 0, None]
        f1 = a * self.dm_inv[:, 0, 1, None] + b * self.dm_inv[:, 1, 1, None]
        J = torch.linalg.cross(f0, f1).norm(dim=1)
        invariant = (f0 * f0).sum(1) + (f1 * f1).sum(1)
        density = 0.5 * m["tri_ke"] * (invariant - 2 * J) + 0.5 * (m["tri_ka"] + m["tri_ke"]) * (J - 1) ** 2
        stretch = (self.area * density).sum()
        bend = (0.5 * m["edge_ke"] * self.hinge_length * self.hinge_angles(x) ** 2).sum()
        return stretch, bend, self.gravity * (self.mass * x[:, 1]).sum()

    def gradient(self, x):
        x = x.clone().requires_grad_(True)
        return torch.autograd.grad(sum(self.terms(x)), x)[0]

    def solve(self, start, iterations=25):
        """Newton with a dense Hessian and backtracking from `start`; returns positions and the largest residual
        force relative to the largest vertex weight."""
        x = torch.as_tensor(np.asarray(start), dtype=F64).clone()
        free = self.free.nonzero().flatten()

        def total(z):
            return sum(self.terms(x.index_put((free,), z.reshape(-1, 3))))

        z = x[free].reshape(-1).clone()
        scale = float(self.gravity * self.mass.max())
        grad_fn = torch.func.grad(total)
        hess_fn = torch.func.hessian(total)
        damping = 0.0
        for _ in range(iterations):
            g = grad_fn(z)
            if float(g.abs().max()) < 1e-6 * scale:
                break
            H = hess_fn(z)
            e0, step, t = float(total(z)), None, 0.0
            for _ in range(12):
                L, info = torch.linalg.cholesky_ex(H + damping * torch.eye(len(z), dtype=F64))
                if info == 0:
                    step = -torch.cholesky_solve(g[:, None], L)[:, 0]
                    t = 1.0
                    # near the solution the energy cannot resolve the decrease in float64: go by the gradient
                    if float(grad_fn(z + step).abs().max()) > 0.5 * float(g.abs().max()):
                        while t > 1e-6 and float(total(z + t * step)) > e0 + 1e-4 * t * float(g @ step):
                            t *= 0.5
                    if t > 1e-6:
                        break
                damping = max(10 * damping, 1e-8 * float(H.diagonal().mean()))
            else:
                break  # no descent within rounding: converged as far as float64 goes
            z = z + t * step
            damping *= 0.1
        x[free] = z.reshape(-1, 3)
        return x.numpy(), float(grad_fn(z).abs().max()) / scale


# ---------------------------------------------------------------- engine

def material(**changes):
    # bend_stiffness=null: these checks are of the legacy hinge weights (edge_ke * L)
    return {"density": 0.2, "tri_ke": 10.0, "tri_ka": 20.0, "edge_ke": 1e-3, "bend_stiffness": "null", **changes}


def build(rest, faces, pinned, mat, gravity, damping, iterations=60):
    overrides = ["scene.balls=[]", *(f"material.{k}={v}" for k, v in mat.items()), f"physics.gravity={gravity}",
                 f"physics.damping_rate={damping}", f"solver.iterations={iterations}"]
    plan, config, _ = load_plan_and_scene(ROOT / "examples/configs/jelly.yaml", DEV, overrides)
    rest = torch.as_tensor(rest, dtype=torch.float32, device=DEV)
    pin = torch.as_tensor(pinned, dtype=torch.bool, device=DEV)
    targets = rest[pin].clone()
    scene = Scene.procedural(
        rest=rest, faces=torch.as_tensor(faces, dtype=torch.long, device=DEV), positions=rest.clone(),
        velocity=torch.zeros_like(rest), components=np.zeros(len(rest), dtype=np.int64),
        times=np.array([0.0, 1e6]), device=DEV, pin_mask=pin, pins_at=lambda _t: targets)
    return Simulation(plan, config, scene, WEIGHTS)


def settle(sim, steps, tail=5, stride=20):
    """Advance and return the mean of the last `tail` snapshots (float32 jitter), the largest speed, the
    engine's own static residual |dE/dx| / weight (rms over free vertices) and the contact energy (must be 0)."""
    sim.advance(steps - tail * stride)
    mean = np.zeros(tuple(sim.state.positions.shape))
    for _ in range(tail):
        terms = sim.advance(stride, measure=True)
        mean += sim.state.positions.cpu().numpy().astype(np.float64) / tail
    x = sim.state.positions.contiguous()
    gradient = sim.solver.base_energy.gradient(x, x, x, cloth_pairs=None)  # inertia and damping vanish at x = x0
    free = ~sim.model.pinned
    weight = sim.model.vertex_mass[free] * sim.model.config.gravity
    residual = float(gradient[free].norm() / weight.norm())
    contact = abs(float(terms["cloth_contact"])) + abs(float(terms["body_contact"]))
    assert contact == 0.0, contact
    return mean, float(sim.state.velocity.norm(dim=1).max()), residual


# ---------------------------------------------------------------- theory

def lame(tri_ke, tri_ka):
    """Small-strain reading: 2D Lame mu = tri_ke, lambda = tri_ka."""
    return 4 * tri_ke * (tri_ke + tri_ka) / (2 * tri_ke + tri_ka), tri_ka / (2 * tri_ke + tri_ka)


def uniaxial(s1, tri_ke, tri_ka):
    """Exact uniaxial response of the energy: lateral stretch and nominal stress [N/m] at axial stretch s1."""
    bulk = tri_ke + tri_ka
    s2 = s1 * (tri_ke + bulk) / (tri_ke + bulk * s1 * s1)
    return s2, tri_ke * (s1 - s2) + bulk * (s1 * s2 - 1) * s2


def uniaxial_stretch(tension, tri_ke, tri_ka):
    lo, hi = np.ones_like(tension), np.full_like(tension, 5.0)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        low = uniaxial(mid, tri_ke, tri_ka)[1] < tension
        lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
    return 0.5 * (lo + hi)


def elastica(load, n=400):
    """Heavy cantilever, clamped horizontal, inextensible: theta'' = -load (1 - s) cos(theta), theta the angle
    below the horizontal, load = q L^3 / D. Returns the tip position (x, drop) in units of L."""
    def rhs(s, t, k):
        c = math.cos(t)
        return k, -load * (1 - s) * c, c, math.sin(t)

    def shoot(k0):
        h = 1.0 / n
        y = (0.0, k0, 0.0, 0.0)  # theta, theta', x, drop
        for i in range(n):
            s = i * h
            k1 = rhs(s, y[0], y[1])
            k2 = rhs(s + h / 2, y[0] + h / 2 * k1[0], y[1] + h / 2 * k1[1])
            k3 = rhs(s + h / 2, y[0] + h / 2 * k2[0], y[1] + h / 2 * k2[1])
            k4 = rhs(s + h, y[0] + h * k3[0], y[1] + h * k3[1])
            y = tuple(y[j] + h / 6 * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j]) for j in range(4))
        return y

    lo, hi = 0.0, 0.5 * load  # theta'(0) = M(0) / D <= load / 2
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if shoot(mid)[1] > 0 else (mid, hi)
    y = shoot(0.5 * (lo + hi))
    return y[2], y[3]


def hinge_form(uv, faces, h, period):
    """Bending energy density of the hinge model on a smooth surface, 1/2 kappa^T M kappa in units of edge_ke * h,
    kappa = (k_uu, k_vv, k_uv), from the hinges whose midpoint lies in a 4 x 4 period window (float64, exact
    kinematics of the mesh with its vertices on the surface).
    Returns M, the cylindrical stiffness M_uu, the beam stiffness of a free strip along u (twist and transverse
    curvature relax), the same for a developable strip (k_uu k_vv = k_uv^2), and the twist k_uv/k_uu of each."""
    rest = np.stack((uv[:, 0], np.zeros(len(uv)), uv[:, 1]), 1)
    ref = Ref(rest, faces, np.zeros(len(uv), bool), material(edge_ke=1.0), 0.0)
    centre = uv.mean(0) + 0.1234 * period  # no hinge midpoint on the window's border
    mid = 0.5 * (uv[ref.hinges[:, 2]] + uv[ref.hinges[:, 3]]) - centre
    inside = torch.as_tensor((np.abs(mid) < 2 * period).all(1))
    scale = 1e-3

    def energy(kappa):
        d = uv - centre
        w = 0.5 * (kappa[0] * d[:, 0] ** 2 + kappa[1] * d[:, 1] ** 2 + 2 * kappa[2] * d[:, 0] * d[:, 1])
        x = torch.as_tensor(np.stack((uv[:, 0], scale * w, uv[:, 1]), 1), dtype=F64)
        e = 0.5 * ref.hinge_length * ref.hinge_angles(x) ** 2
        return float(e[inside].sum()) / (4 * period) ** 2 / scale ** 2 / h

    basis = np.eye(3)
    M = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            M[i, j] = 2 * energy(basis[i]) if i == j else energy(basis[i] + basis[j]) - energy(basis[i]) - energy(basis[j])
    S = np.linalg.inv(M)
    betas = np.linspace(-1, 1, 20001)
    developable = np.stack((np.ones_like(betas), betas ** 2, betas), 1)
    values = np.einsum("ni,ij,nj->n", developable, M, developable)
    k = values.argmin()
    return M, M[0, 0], 1 / S[0, 0], values[k], S[0, 2] / S[0, 0], betas[k]


# ---------------------------------------------------------------- checks

def check_energy():
    """A. No solver: engine energy and gradient against the float64 reference and the closed form."""
    print("\nA. energy and gradient (no solver)")
    uv, faces, _, h = grid_strip(0.2, 0.2, 0.01)
    rest = np.stack((uv[:, 0] - 0.1, np.zeros(len(uv)), uv[:, 1] - 0.1), 1)
    mat = material(tri_ke=10.0, tri_ka=20.0, edge_ke=1.0)
    pinned = np.arange(len(uv)) == 0  # one pin: pinned scenes keep their vertex order
    sim = build(rest, faces, pinned, mat, 9.81, 0.0)
    energy = sim.solver.base_energy

    def engine_terms(x):
        x = torch.as_tensor(x, dtype=torch.float32, device=DEV).contiguous()
        _, terms = energy.evaluate(x, x, x, cloth_pairs=None)
        gradient = energy.gradient(x, x, x, cloth_pairs=None)
        return {k: float(v) for k, v in terms.items()}, gradient.cpu().numpy().astype(np.float64)

    # Homogeneous stretch (s1, s2) with principal axes at angle phi to the mesh, rigidly rotated in 3D.
    axis = np.array([0.3, 0.5, 0.81]); axis /= np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    rigid = np.eye(3) + math.sin(0.9) * K + (1 - math.cos(0.9)) * K @ K
    worst, spread = 0.0, 0.0
    for s1, s2 in ((1.01, 1.0), (1.1, 1.0), (1.2, 0.9), (1.05, 1.05), (0.9, 1.0), (1.5, 0.8)):
        values = []
        for phi in np.radians(np.arange(0, 180, 15)):
            c, s = math.cos(phi), math.sin(phi)
            R = np.array([[c, -s], [s, c]])
            F = R @ np.diag([s1, s2]) @ R.T
            flat = rest[:, [0, 2]] @ F.T
            x = np.stack((flat[:, 0], np.zeros(len(flat)), flat[:, 1]), 1) @ rigid.T
            values.append(engine_terms(x)[0]["stretching"])
        density = 0.5 * 10 * (s1 - s2) ** 2 + 0.5 * 30 * (s1 * s2 - 1) ** 2
        values = np.array(values) / (density * 0.04)
        worst, spread = max(worst, abs(values - 1).max()), max(spread, np.ptp(values))
    row("A", "membrane energy at homogeneous stretch, 6 states x 12 mesh angles: engine / psi", f"1 +- {worst:.1e}",
        "1", f"spread over mesh angle {spread:.1e} (float32)")

    # A wrinkled, stretched state: gradient and terms against the reference.
    rng = np.random.default_rng(0)
    x = rest * [1.04, 1.0, 0.98] + [0, 1, 0] * (0.01 * np.sin(25 * rest[:, :1]) * np.cos(18 * rest[:, 2:]))
    x = (x + 2e-4 * rng.standard_normal(x.shape)) @ rigid.T
    x = x.astype(np.float32).astype(np.float64)
    ref = Ref(rest.astype(np.float32).astype(np.float64), faces, np.zeros(len(uv), bool), mat, 9.81)
    terms, gradient = engine_terms(x)
    xt = torch.as_tensor(x)
    stretch, bend, gravity = (float(v) for v in ref.terms(xt))
    reference = ref.gradient(xt).numpy()
    error = np.linalg.norm((gradient - reference)[~pinned]) / np.linalg.norm(reference[~pinned])
    row("A", "wrinkled+stretched sheet: engine energy terms / float64 ref (stretch, bend, gravity)",
        f"{terms['stretching'] / stretch:.5f}, {terms['bending'] / bend:.5f}, {terms['gravity'] / gravity:.5f}",
        "1, 1, 1", "")
    row("A", "same state: |engine gradient - ref gradient| / |ref gradient|", f"{error:.1e}", "0",
        "so Ref below = the engine's model")
    for ke, ka in ((10.0, 20.0), (25.0, 40.0), (10.0, 2.0)):
        Y, nu = lame(ke, ka)
        e = 1e-6
        s2, P = uniaxial(1 + e, ke, ka)
        row("A", f"tangent of the exact uniaxial law at 0, tri_ke {ke:g} tri_ka {ka:g}: Y, nu",
            f"{P / e:.3f}, {(1 - s2) / e:.4f}", f"{Y:.3f}, {nu:.4f}", "closed form")


def stations_of(station, values):
    """Mean of a per-vertex value over each cross-section (station) of a strip."""
    return np.array([values[station == p].mean() for p in range(station.max() + 1)])


def hang(mesh, mat, gravity, *, damping=20.0, iterations=60, steps=1500, width=0.1, length=1.0):
    """Strip hanging from its pinned top row; returns per-interval tension and strains and the solve's state."""
    uv, faces, station, du = mesh
    rest = np.stack((uv[:, 1] - width / 2, -uv[:, 0], np.zeros(len(uv))), 1)
    sim = build(rest, faces, station == 0, mat, gravity, damping, iterations)
    x, speed, residual = settle(sim, steps)
    mass = sim.model.vertex_mass.cpu().numpy().astype(np.float64)
    count = station.max() + 1
    along = stations_of(station, -x[:, 1])
    below = np.array([mass[station > p].sum() for p in range(count - 1)])
    tension = gravity * below / width  # N per rest width, in the interval (p, p + 1)
    strain = np.diff(along) / du - 1
    edges = [(p, x[(station == p) & (uv[:, 1] < 1e-9), 0], x[(station == p) & (uv[:, 1] > width - 1e-9), 0])
             for p in range(count)]
    lateral = {p: float(b[0] - a[0]) / width - 1 for p, a, b in edges if len(a) and len(b)}
    return dict(tension=tension, strain=strain, lateral=lateral, du=du, tip=along[-1] - length, speed=speed,
                residual=residual, mass=mass.sum(), sim=sim)


def hang_fit(result, ke, ka, width=0.1, length=1.0):
    """Stiffness and Poisson ratio from the part of the strip more than 3 widths below the clamp and above the
    last 10 % (where the strain vanishes)."""
    du, tension, strain = result["du"], result["tension"], result["strain"]
    u = (np.arange(len(strain)) + 0.5) * du
    use = (u > 3 * width) & (u < 0.9 * length)
    Y = (tension[use] ** 2).sum() / (tension[use] * strain[use]).sum()
    exact = uniaxial_stretch(tension, ke, ka)
    ratio = strain[use] / (exact[use] - 1)
    # lateral strain at station p against the mean axial strain of the two adjacent intervals
    pairs = [(0.5 * (strain[p - 1] + strain[p]), e, 0.5 * (exact[p - 1] + exact[p]))
             for p, e in result["lateral"].items() if 0 < p < len(strain) and 3 * width < p * du < 0.9 * length]
    axial, lateral, exact_axial = (np.array(v) for v in zip(*pairs))
    nu = -(axial * lateral).sum() / (axial ** 2).sum()
    exact_lateral = uniaxial(exact_axial, ke, ka)[0] - 1
    return Y, nu, ratio.mean(), np.abs(ratio - 1).max(), (lateral / exact_lateral).mean(), strain[use].max()


def check_membrane():
    print("\nB. membrane: strip 1 m x 0.1 m hanging under its own weight")
    density = 0.2
    base = None
    for ke, ka in ((10.0, 20.0), (25.0, 40.0), (10.0, 2.0)):
        Y, nu = lame(ke, ka)
        mat = material(density=density, tri_ke=ke, tri_ka=ka)
        for h in (0.02, 0.01):
            if (ke, ka) != (10.0, 20.0) and h == 0.01:
                continue
            gravity = 0.01 * Y / density  # 1 % strain at the top
            r = hang(grid_strip(1.0, 0.1, h), mat, gravity)
            Ye, nue, mean, worst, lat, top = hang_fit(r, ke, ka)
            if base is None:
                base = (Ye, nue, r["tip"])
            tag = f"ke {ke:g} ka {ka:g} h {h * 100:g} cm, strain <= {top * 100:.2f} %"
            row("B", f"{tag}: Y_eff [N/m] (linear fit)", f"{Ye:.3f}", f"{Y:.3f}",
                f"ratio {Ye / Y:.4f}; strain / exact nonlinear law {mean:.4f} (worst row {worst:.1e})")
            row("B", f"{tag}: nu_eff", f"{nue:.4f}", f"{nu:.4f}",
                f"lateral strain / exact law {lat:.4f}; v_max {r['speed']:.1e} m/s, residual {r['residual']:.1e}")
            tip = density * gravity / (2 * Y)
            row("B", f"{tag}: tip extension [mm]", f"{r['tip'] * 1e3:.4f}", f"{tip * 1e3:.4f}",
                f"ratio {r['tip'] / tip:.4f} (clamp holds the top 1-2 widths laterally: stiffer there)")
    # equilibrium: other iteration counts, damping, run length
    Y, nu = lame(10.0, 20.0)
    mat = material(density=density)
    variants = []
    for iterations, damping, steps in ((30, 20.0, 1500), (15, 20.0, 1500), (60, 8.0, 3000), (60, 20.0, 3000)):
        r = hang(grid_strip(1.0, 0.1, 0.02), mat, 0.01 * Y / density, damping=damping, iterations=iterations,
                 steps=steps)
        Ye, nue = hang_fit(r, 10.0, 20.0)[:2]
        variants.append((Ye / base[0] - 1, nue / base[1] - 1, r["tip"] / base[2] - 1))
    worst = np.abs(np.array(variants)).max(0)
    row("B", "equilibrium: 15/30/60 iterations, drag 8/20 1/s, 5/10 s: change of Y_eff, nu_eff, tip",
        f"{worst[0]:.1e}, {worst[1]:.1e}, {worst[2]:.1e}", "0", "relative, worst of 4 variants vs the first run")
    # mesh direction: the same grid cut on the bias
    for diag in ("u", "v"):
        r = hang(diamond_strip(1.0, 0.1, 0.0125, diag), mat, 0.01 * Y / density)
        Ye, nue, mean, worst, lat, top = hang_fit(r, 10.0, 20.0)
        row("B", f"bias cut (grid at 45 deg, diagonals along {'the strip' if diag == 'u' else 'the width'}): Y_eff, nu_eff",
            f"{Ye:.3f}, {nue:.4f}", f"{Y:.3f}, {nu:.4f}", f"ratio {Ye / Y:.4f}, {nue / nu:.4f}")
    # large strain
    for ke, ka in ((10.0, 20.0), (10.0, 2.0)):
        Y, nu = lame(ke, ka)
        mat = material(density=density, tri_ke=ke, tri_ka=ka)
        for h in (0.02, 0.01):
            if (ke, ka) != (10.0, 20.0) and h == 0.01:
                continue
            gravity = 0.25 * Y / density
            r = hang(grid_strip(1.0, 0.1, h), mat, gravity, steps=3000)
            Ye, nue, mean, worst, lat, top = hang_fit(r, ke, ka)
            u = (np.arange(len(r["strain"])) + 0.5) * r["du"]
            k = np.argmin(abs(u - 0.3))
            secant = r["tension"][k] / r["strain"][k]
            s = 1 + r["strain"][k]
            tangent = (uniaxial(s + 1e-5, ke, ka)[1] - uniaxial(s - 1e-5, ke, ka)[1]) / 2e-5
            row("B", f"large strain, ke {ke:g} ka {ka:g} h {h * 100:g} cm: strain / exact nonlinear law",
                f"{mean:.4f} (worst row {worst:.1e})", "1",
                f"lateral {lat:.4f}; v_max {r['speed']:.1e}, residual {r['residual']:.1e}")
            row("B", f"  secant stiffness at {r['strain'][k] * 100:.1f} % strain [N/m]", f"{secant:.2f}",
                f"{Y:.2f} (small strain)", f"softens: secant {secant / Y:.3f} Y, tangent {tangent / Y:.3f} Y; -> tri_ke = {ke / Y:.3f} Y at large stretch")


def cantilever(mesh, mat, gravity, *, axis="x", clamp, length, width, damping, steps, iterations=60):
    uv, faces, station, du = mesh
    centred = np.stack((uv[:, 0] - length / 2, np.zeros(len(uv)), uv[:, 1] - width / 2), 1)
    rest = centred if axis == "x" else np.ascontiguousarray(centred[:, ::-1])
    pinned = station <= clamp
    sim = build(rest, faces, pinned, mat, gravity, damping, iterations)
    x, speed, residual = settle(sim, steps)
    return dict(x=x, rest=rest, pinned=pinned, speed=speed, residual=residual, sim=sim)


def bend_fit(x, mesh, rest, mass, gravity, *, axis, width, fit_from):
    """Bending rigidity from the moment-curvature relation of the centre line's deflection (the cantilever is
    statically determinate, so the moment is known), over the vertices beyond `fit_from`. Also tip drop, and the
    tip's twist angle over the tip's slope."""
    uv, faces, station, du = mesh
    count = station.max() + 1
    drop = stations_of(station, -x[:, 1])
    centre = np.flatnonzero(np.abs(uv[:, 1] - width / 2) < 1e-9)
    centre = centre[np.argsort(uv[centre, 0])]
    u, w = uv[centre, 0], -x[centre, 1]
    step = u[1] - u[0]
    assert np.allclose(np.diff(u), step)
    moment = np.array([gravity * (mass * np.clip(uv[:, 0] - s, 0, None)).sum() / width for s in u])
    curvature = np.zeros(len(u))
    curvature[1:-1] = (w[2:] - 2 * w[1:-1] + w[:-2]) / step ** 2
    use = (u >= fit_from - 1e-9) & (np.arange(len(u)) < len(u) - 1)
    D = (moment[use] ** 2).sum() / (moment[use] * curvature[use]).sum()
    last = station >= count - 2
    side = (rest[:, 2] if axis == "x" else rest[:, 0])[last]
    twist = np.polyfit(side, -x[last, 1] - (-x[last, 1]).mean(), 1)[0]
    slope = (drop[-1] - drop[-3]) / (2 * du)
    return D, drop[-1], twist / slope


def check_bending():
    print("\nC. bending: cantilever strip 0.2 m x 0.04 m, clamped rows pinned")
    length, width = 0.2, 0.04
    print("  hinge model on a smooth surface (float64 kinematics), D / (edge_ke * cell side):")
    forms = {}
    for name, mesh in (("grid", grid_strip(0.2, 0.2, 0.01)), ("bias-u", diamond_strip(0.2, 0.2, 0.01, "u")),
                       ("bias-v", diamond_strip(0.2, 0.2, 0.01, "v"))):
        cell = mesh[3] * (1.0 if name == "grid" else math.sqrt(2))
        M, cyl, free, dev, twist, dev_twist = hinge_form(mesh[0], mesh[1], cell, cell if name == "grid" else 2 * mesh[3])
        forms[name] = (cyl, free, dev, twist)
        print(f"    {name}: cylindrical {cyl:.4f}, free strip {free:.4f} (twist k_uv/k_uu {twist:+.3f}), "
              f"developable strip {dev:.4f} (twist {dev_twist:+.3f});  M = {np.round(M, 4).tolist()}")
    row("C", "hinge model, strip along a grid axis: D/(edge_ke h) cylindrical / free strip / developable",
        "-", f"{forms['grid'][0]:.3f} / {forms['grid'][1]:.3f} / {forms['grid'][2]:.3f}", "kinematics, float64")
    row("C", "hinge model, strip along the cells' diagonals: same three", "-",
        f"{forms['bias-u'][0]:.3f} / {forms['bias-u'][1]:.3f} / {forms['bias-u'][2]:.3f}", "h = cell side")
    row("C", "hinge model, strip across the cells' diagonals: same three", "-",
        f"{forms['bias-v'][0]:.3f} / {forms['bias-v'][1]:.3f} / {forms['bias-v'][2]:.3f}", "")

    # Engine runs use edge_ke = 0.02, a 10x softer membrane (Y = 3 N/m) and density 0.5. With the defaults the
    # load that gives a 5 % deflection (5e-8 N per vertex at h = 1 cm) is below float32's membrane force noise
    # (Y * 1e-8 m) and the strip never settles; and the learned solver does not come to rest (or blows up) when
    # the hinge stiffness per vertex, edge_ke / h, is more than a few times the inertia m / dt^2 (seen with
    # edge_ke 1 at h <= 1 cm and 0.05 at h = 5 mm, density 0.2). Statics only depend on density * gravity.
    # Bending is linear in edge_ke; the float64 reference repeats each case with the default material.
    edge_ke, density = 0.02, 0.5
    cases = [("grid along x", "grid", lambda h: grid_strip(length, width, h), "x", 1, (0.02, 0.01, 0.2 / 30)),
             ("grid along z", "grid", lambda h: grid_strip(length, width, h), "z", 1, (0.01,)),
             ("grid along x, other diagonal", "grid", lambda h: grid_strip(length, width, h, "neg"), "x", 1, (0.01,)),
             ("bias, diagonals along strip", "bias-u", lambda h: diamond_strip(length, width, h / math.sqrt(2), "u"), "x", 2,
              (0.01 * math.sqrt(2), 0.005 * math.sqrt(2))),
             ("bias, diagonals across strip", "bias-v", lambda h: diamond_strip(length, width, h / math.sqrt(2), "v"), "x", 2,
              (0.01 * math.sqrt(2), 0.005 * math.sqrt(2)))]
    for name, form, make, axis, clamp, sizes in cases:
        for h in sizes:
            mesh = make(h)
            du = mesh[3]
            span = length - clamp * du
            D0 = forms[form][1] * edge_ke * h
            gravity = 0.05 * 8 * D0 / (density * span ** 3)  # 5 % tip deflection
            omega = 3.516 * math.sqrt(D0 / (density * span ** 4))
            mat = material(density=density, edge_ke=edge_ke, tri_ke=1.0, tri_ka=2.0)
            r = cantilever(mesh, mat, gravity, axis=axis, clamp=clamp, length=length, width=width,
                           damping=2 * omega, steps=int(25 / omega * 300), iterations=40)
            mass = r["sim"].model.vertex_mass.cpu().numpy().astype(np.float64)
            fit = dict(axis=axis, width=width, fit_from=clamp * du + width)
            D, drop, twist = bend_fit(r["x"], mesh, r["rest"], mass, gravity, **fit)
            ref = Ref(r["rest"], mesh[1], r["pinned"], mat, gravity)
            polished, ref_residual = ref.solve(r["x"])
            Dp, drop_p, twist_p = bend_fit(polished, mesh, r["rest"], mass, gravity, **fit)
            # the default bending stiffness, float64 only
            soft = material(density=density)
            ref_soft = Ref(r["rest"], mesh[1], r["pinned"], soft, gravity * 1e-3 / edge_ke)
            xs, _ = ref_soft.solve(polished)
            Ds = bend_fit(xs, mesh, r["rest"], mass, gravity * 1e-3 / edge_ke, **fit)[0]
            tag = f"{name}, h {h * 1e3:.1f} mm ({round(span / du)} rows)"
            if r["residual"] > 0.5 or abs(D / Dp - 1) > 0.05:
                tag += " [ENGINE NOT AT REST: use ref]"
            row("C", f"{tag}: D_eff / (edge_ke h)", f"{D / (edge_ke * h):.4f}",
                f"{forms[form][1]:.4f} free strip ({forms[form][0]:.3f} cyl.)",
                f"ref (Newton from engine state) {Dp / (edge_ke * h):.4f}, ref with the default material {Ds / (1e-3 * h):.4f}; "
                f"tip/L {drop / span:.4f} vs ref {drop_p / span:.4f}; twist/slope {twist:+.3f} (ref {twist_p:+.3f}, form {forms[form][3]:+.3f}); "
                f"v_max {r['speed']:.1e}, engine residual {r['residual']:.1e}, ref residual {ref_residual:.0e}")
            if name == "grid along x" and h == 0.01:
                base = (mesh, mat, gravity, omega, D, drop, fit, mass)
    # equilibrium: half the load (linearity), fewer iterations, other damping
    mesh, mat, gravity, omega, D, drop, fit, mass = base
    changes = []
    for scale, iterations, damping, time_ in ((0.5, 40, 2.0, 25), (1.0, 20, 2.0, 25), (1.0, 60, 1.0, 40), (1.0, 40, 4.0, 60)):
        r = cantilever(mesh, mat, gravity * scale, axis="x", clamp=1, length=length, width=width,
                       damping=damping * omega, steps=int(time_ / omega * 300), iterations=iterations)
        Dv, dropv, _ = bend_fit(r["x"], mesh, r["rest"], mass, gravity * scale, **fit)
        changes.append((Dv / D - 1, dropv / scale / drop - 1))
    changes = np.abs(np.array(changes))
    row("C", "equilibrium (grid along x, 10 mm): half load / 20 iterations / drag x0.5 with 60 iterations / drag x2 (base: 40 iterations, critical drag): change of D_eff, tip/load",
        ", ".join(f"{a:.1e}" for a in changes[:, 0]) + " | " + ", ".join(f"{a:.1e}" for a in changes[:, 1]), "0", "relative")

    # Large deflection: Peirce's cantilever test. Load chosen so that the chord should hang near 41.5 degrees.
    print("  large deflection (Peirce cantilever test)")
    h = 0.2 / 30
    mesh = grid_strip(length, width, h)
    span = length - h
    mat = material(density=density, edge_ke=edge_ke)  # default membrane: 0.14 % stretch at the clamp
    D_small = forms["grid"][1] * mat["edge_ke"] * h
    load = 8 * D_small / span ** 3  # weight per area for which bending length c = span / 2
    gravity = load / density
    r = cantilever(mesh, mat, gravity, axis="x", clamp=1, length=length, width=width, damping=6.0, steps=4500)
    ref = Ref(r["rest"], mesh[1], r["pinned"], mat, gravity)
    polished, ref_residual = ref.solve(r["x"])
    uv, _, station, _ = mesh
    predicted = math.degrees(math.atan2(*elastica(8.0)[::-1]))
    for label, x in (("engine", r["x"]), ("ref (Newton from engine state)", polished)):
        tip = x[station == station.max()].mean(0) - r["rest"][station == 1].mean(0)
        theta = math.atan2(-tip[1], tip[0])
        if not 0.05 < theta < 1.5:
            row("C", f"Peirce, {label}: chord angle [deg]", f"{math.degrees(theta):.2f}", f"{predicted:.2f}",
                f"NOT AT REST: v_max {r['speed']:.1e}, engine residual {r['residual']:.1e}")
            continue
        c = span * (math.cos(theta / 2) / (8 * math.tan(theta))) ** (1 / 3)
        lo, hi = 1.0, 60.0
        for _ in range(40):  # elastica load number that reproduces the chord angle
            mid = 0.5 * (lo + hi)
            ex, ey = elastica(mid)
            lo, hi = (mid, hi) if math.atan2(ey, ex) < theta else (lo, mid)
        D_elastica = load * span ** 3 / (0.5 * (lo + hi))
        ex, ey = elastica(0.5 * (lo + hi))
        last = station >= station.max() - 1
        twist = np.polyfit(r["rest"][last, 2], x[last, 1] - x[last, 1].mean(), 1)[0]
        row("C", f"Peirce, {label}: chord angle [deg], bending length c [mm]", f"{math.degrees(theta):.2f}, {c * 1e3:.2f}",
            f"{predicted:.2f}, {span / 2 * 1e3:.2f} if D = {forms['grid'][1]:.3f} edge_ke h (elastica)",
            f"D from Peirce's formula {load * c ** 3 / (mat['edge_ke'] * h):.4f} edge_ke h, from the exact elastica "
            f"{D_elastica / (mat['edge_ke'] * h):.4f} (small deflection: {forms['grid'][1]:.3f} free, {forms['grid'][2]:.3f} developable, "
            f"{forms['grid'][0]:.3f} cyl.); chord length/L {np.hypot(tip[0], tip[1]) / span:.4f} vs elastica {math.hypot(ex, ey):.4f}; "
            f"tip twist {math.degrees(math.atan(twist)):+.1f} deg"
            + (f"; v_max {r['speed']:.1e}, engine residual {r['residual']:.1e}" if label == "engine" else f"; ref residual {ref_residual:.0e}"))


def check_context():
    print("\nD. the scenes' materials (g = 9.81)")
    print("  scene      rho    Y      nu     h      D(axis strip..cyl)  D range by direction   bend.len c   1 m hanging: top strain, extension")
    for name in ("sphere", "crumple", "franka", "jelly", "two-layers"):
        plan, config, scene = load_plan_and_scene(ROOT / f"examples/configs/{name}.yaml", DEV, [])
        m = config.material
        tri = scene.rest[scene.faces]
        area = 0.5 * torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]).norm(dim=1)
        h = math.sqrt(2 * float(area.mean()))
        Y, nu = lame(m.tri_ke, m.tri_ka)
        D = m.edge_ke * h
        weight = m.density * 9.81
        s = np.linspace(0, 1, 2001)
        stretch = uniaxial_stretch(weight * (1 - s), m.tri_ke, m.tri_ka)
        extension = np.trapezoid(stretch - 1, s)
        c = (0.739 * D / weight) ** (1 / 3)
        print(f"  {name:10s} {m.density:.2f}  {Y:6.1f} {nu:.3f}  {h * 1e3:5.1f}mm  {0.739 * D:.2e}..{D:.2e} N m  "
              f"{0.522 * D:.1e}..{2.707 * D:.1e}   {c * 1e3:5.1f} mm = {c / h:.1f} h   "
              f"{(stretch[0] - 1) * 100:5.1f} % (linear {weight / Y * 100:.1f} %), {extension * 1e3:5.1f} mm")
        row("D", f"{name}: rho {m.density:g} kg/m2, ke {m.tri_ke:g} ka {m.tri_ka:g} edge_ke {m.edge_ke:g}, h {h * 1e3:.1f} mm",
            f"Y {Y:.1f} N/m, nu {nu:.2f}, D {0.739 * D:.1e} N m (axis strip), c {c * 1e3:.1f} mm = {c / h:.1f} h",
            "real fabric (ranges recalled, see report): Y 1e3-1e5 N/m woven, 1e2-5e3 knit; D 1e-6-1e-4 N m; c 15-50 mm",
            f"1 m hanging: top strain {(stretch[0] - 1) * 100:.1f} %, extension {extension * 1e3:.0f} mm "
            f"(real: < 0.2 % woven, ~ 1 % soft knit)")


def main():
    started = time.time()
    torch.manual_seed(0)
    checks = {"A": check_energy, "B": check_membrane, "C": check_bending, "D": check_context}
    for name in sys.argv[1:] or checks:  # optional: a subset of the sections, e.g. `C D`
        checks[name]()
    print("\n" + "=" * 100 + "\nSUMMARY  (measured | theory | note)\n" + "=" * 100)
    for section, check, measured, theory, note in TABLE:
        print(f"{section} | {check} | {measured} | {theory} | {note}")
    print(f"\n{time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
