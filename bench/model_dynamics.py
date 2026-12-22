"""Dynamics checks of the physical model: time integration, conservation laws, numerical damping.

Every check is run three ways, to split the error into its sources:
  model   — the discrete cloth model integrated with the implicit midpoint rule (second order, no numerical
            damping): what the mesh + material would do in continuous time. Against textbook theory = model check.
  IE      — the same model with implicit Euler solved to convergence (Newton, float64): what the engine's scheme
            gives with a perfect solver. IE vs model = the integrator.
  K=...   — the engine (learned optimizer, K iterations per step). Engine vs IE = the solver not converging.
The reference (`Reference`) is an independent float64 torch implementation of the membrane/bending/gravity energy.

The reference runs on the CPU in worker processes (32, one thread each) while the engine runs on the GPU;
3 min on an idle machine, 10 on a busy one.

Run: CUDA_VISIBLE_DEVICES=3 TRITON_CACHE_DIR=$HOME/.cache/triton .venv/bin/python bench/model_dynamics.py
Env: INTEGRATOR=bdf2 runs the engine and the reference column with BDF2 instead of implicit Euler; KS=15,30,60.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
import math
import multiprocessing
import os
import sys
from pathlib import Path

import numpy as np
import scipy.linalg
import scipy.special
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DEV = torch.device("cpu")  # of the reference; the engine is on cuda
WEIGHTS = ROOT / "checkpoints/2026-12-08.pt"
CONFIG = ROOT / "examples/configs/jelly.yaml"
KS = tuple(int(k) for k in os.environ.get("KS", "15,30,60,120").split(","))
SCHEME = os.environ.get("INTEGRATOR", "euler")  # the engine's physics.integrator, and the reference's scheme
G = 9.81
DT = 1 / 300
# Base material (config.yaml): areal density, shear modulus, Lame lambda [N/m], hinge stiffness.
RHO, MU, LAM, BEND = 0.2, 10.0, 20.0, 1e-3
E2D = 4 * MU * (LAM + MU) / (LAM + 2 * MU)  # uniaxial (plane stress) stiffness of the membrane, 30 N/m


def grid(nu: int, nv: int, lu: float, lv: float, origin=(0, 0, 0), eu=(1, 0, 0), ev=(0, 0, 1)):
    """nu x nv vertices spanning lu x lv from `origin` along unit vectors eu, ev; triangulated like `_sheet`."""
    u, v = np.meshgrid(np.linspace(0, lu, nu), np.linspace(0, lv, nv), indexing="ij")
    vertices = np.asarray(origin, float) + u[..., None] * np.asarray(eu, float) + v[..., None] * np.asarray(ev, float)
    a = np.arange(nu * nv).reshape(nu, nv)[:-1, :-1].ravel()
    b = a + nv
    faces = np.stack((np.stack((a, b + 1, b), 1), np.stack((a, a + 1, b + 1), 1)), 1).reshape(-1, 3)
    return vertices.reshape(-1, 3), faces


# ---------------------------------------------------------------------------------------------------- engine

@dataclass
class Case:
    """One cloth mesh, nothing else in the scene: an initial state and a material. Trajectories come back as
    (positions, velocities), each (steps + 1, N, 3) float64 in this vertex order."""
    rest: np.ndarray
    faces: np.ndarray
    x0: np.ndarray
    v0: np.ndarray
    pins: np.ndarray | None = None  # bool mask, held at x0
    gravity: float = G
    mu: float = MU
    lam: float = LAM
    bend: float = BEND

    def simulation(self, K: int, dt=DT, bend_damping=0.0, overrides=()):
        # Imported here: the reference's worker processes import this module and must not load the engine.
        from infer import Simulation, load_plan_and_scene
        from nedo.scene import Scene

        cuda = torch.device("cuda")
        plan, config, _ = load_plan_and_scene(CONFIG, cuda, [
            "scene.balls=[]", "scene.resolution=3", f"physics.dt={dt!r}", f"physics.gravity={self.gravity!r}",
            f"solver.iterations={K}", f"material.tri_ke={self.mu!r}", f"material.tri_ka={self.lam!r}",
            f"material.edge_ke={self.bend!r}", "material.bend_stiffness=null",  # legacy hinge weights
            f"material.density={RHO!r}", "material.damping=0.0",
            f"material.bend_damping={bend_damping!r}", f"physics.integrator={SCHEME}", *overrides])
        tensor = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=cuda)
        pin_mask = pin_targets = None
        if self.pins is not None:
            pin_mask = torch.as_tensor(self.pins, device=cuda)
            pin_targets = tensor(self.x0)[pin_mask]
        scene = Scene.procedural(
            rest=tensor(self.rest), faces=torch.as_tensor(self.faces, dtype=torch.long, device=cuda),
            positions=tensor(self.x0), velocity=tensor(self.v0), components=np.zeros(len(self.rest), dtype=np.int64),
            times=np.array([0.0, 1e9]), device=cuda, pin_mask=pin_mask, pins_at=lambda _t: pin_targets)
        return Simulation(plan, config, scene, WEIGHTS)

    def engine(self, K: int, steps: int, **kwargs):
        """The engine with K iterations per step."""
        sim = self.simulation(K, **kwargs)
        order = slice(None) if sim.inv_perm is None else sim.inv_perm
        xs, vs = [sim.state.positions[order].double().cpu()], [sim.state.velocity[order].double().cpu()]
        for _ in range(steps):
            sim.advance(1)
            xs.append(sim.state.positions[order].double().cpu())
            vs.append(sim.state.velocity[order].double().cpu())
        return torch.stack(xs).numpy(), torch.stack(vs).numpy()

    def reference(self, dt=DT):
        return Reference(self.rest, self.faces, pins=self.pins, dt=dt, gravity=self.gravity,
                         mu=self.mu, lam=self.lam, bend=self.bend)

    def exact(self, scheme: str, steps: int = 0, dt=DT):
        """Future of the model with a converged solve: scheme "euler" (the engine's) or "midpoint" (no numerical
        damping) give a trajectory; "rest" gives the static equilibrium next to x0."""
        return POOL.submit(_exact, self, scheme, steps, dt)


POOL: ProcessPoolExecutor = None


def _exact(case: Case, scheme: str, steps: int, dt: float):
    reference = case.reference(dt)
    if scheme == "rest":
        return reference.rest_state(case.x0)
    return reference.rollout(case.x0, case.v0, steps, scheme)


# ------------------------------------------------------------------------------------------------- reference

def _triangle_energy(x, dm_inverse, area, mu, bulk):
    """Membrane energy of triangles x (..., 3, 3); also the per-element function for vmap(hessian)."""
    a, b = x[..., 1, :] - x[..., 0, :], x[..., 2, :] - x[..., 0, :]
    f0 = a * dm_inverse[..., 0, 0, None] + b * dm_inverse[..., 1, 0, None]
    f1 = a * dm_inverse[..., 0, 1, None] + b * dm_inverse[..., 1, 1, None]
    ratio = torch.linalg.cross(f0, f1).norm(dim=-1)  # area ratio J
    return area * (0.5 * mu * ((f0 * f0).sum(-1) + (f1 * f1).sum(-1) - 2.0 * ratio) + 0.5 * bulk * (ratio - 1.0) ** 2)


def _hinge_energy(x, weight):
    """Hinges x (..., 4, 3) = (two opposite vertices, two edge vertices); 1/2 weight angle^2, flat rest."""
    x0, x1, x2, x3 = x.unbind(-2)
    unit = lambda v: v / v.norm(dim=-1, keepdim=True)
    n1, n2, edge = unit(torch.linalg.cross(x2 - x0, x3 - x0)), unit(torch.linalg.cross(x3 - x1, x2 - x1)), unit(x3 - x2)
    angle = torch.atan2((edge * torch.linalg.cross(n1, n2)).sum(-1), (n1 * n2).sum(-1))
    return 0.5 * weight * angle * angle


class Reference:
    """The cloth model in float64 with a converged implicit solve per step.

    Energy: membrane area (mu/2 (I1 - 2J) + (mu + lam)/2 (J - 1)^2), hinges 1/2 bend |edge| angle^2, gravity along
    -y, masses = density x a third of each adjacent triangle. `scheme`: "euler" (the engine's) or "midpoint".
    """

    def __init__(self, rest, faces, *, pins=None, dt=DT, gravity=G, rho=RHO, mu=MU, lam=LAM, bend=BEND):
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64, device=DEV)
        rest = t(rest)
        self.faces = faces = torch.as_tensor(faces, dtype=torch.long, device=DEV)
        self.n, self.dt, self.gravity, self.mu, self.bulk = len(rest), dt, gravity, mu, mu + lam
        tri = rest[faces]
        a, b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        normal = torch.linalg.cross(a, b)
        self.area = 0.5 * normal.norm(dim=1)
        e1 = a / a.norm(dim=1, keepdim=True)
        e2 = torch.linalg.cross(normal / normal.norm(dim=1, keepdim=True), e1)
        dm = torch.stack((torch.stack(((a * e1).sum(1), (b * e1).sum(1)), 1),
                          torch.stack(((a * e2).sum(1), (b * e2).sum(1)), 1)), 1)
        self.dm_inverse = torch.linalg.inv(dm)
        self.mass = torch.zeros(self.n, dtype=torch.float64, device=DEV)
        for corner in range(3):
            self.mass.index_add_(0, faces[:, corner], rho * self.area / 3)
        # Hinges: every edge shared by two triangles.
        opposite = {}
        hinges = []
        for face in faces.tolist():
            for k in range(3):
                i, j, o = face[k], face[(k + 1) % 3], face[(k + 2) % 3]
                key = (min(i, j), max(i, j))
                if key in opposite:
                    hinges.append((opposite[key], o, *key))
                else:
                    opposite[key] = o
        self.hinges = torch.tensor(hinges, dtype=torch.long, device=DEV)
        self.weight = bend * (rest[self.hinges[:, 3]] - rest[self.hinges[:, 2]]).norm(dim=1)
        free = torch.ones(self.n, dtype=torch.bool, device=DEV)
        if pins is not None:
            free[torch.as_tensor(pins, device=DEV)] = False
        self.free = free.repeat_interleave(3)  # per dof
        self.mass3 = self.mass.repeat_interleave(3)
        self._tri_hessian = torch.func.vmap(torch.func.hessian(_triangle_energy), in_dims=(0, 0, 0, None, None))
        self._hinge_hessian = torch.func.vmap(torch.func.hessian(_hinge_energy))
        # The Hessian is assembled in LAPACK's upper banded storage (the grid numbering keeps the band narrow):
        # per element type, which block entries to keep (upper triangle, free dofs) and where they go.
        dofs = [(3 * cells[:, :, None] + torch.arange(3, device=DEV)).flatten(1) for cells in (faces, self.hinges)]
        self.band = max(int((d.amax(1) - d.amin(1)).max()) for d in dofs)
        self._scatter = []
        for d in dofs:
            row, col = d[:, :, None].expand(-1, -1, d.shape[1]), d[:, None, :].expand(-1, d.shape[1], -1)
            keep = (row <= col) & self.free[row] & self.free[col]
            self._scatter.append((keep, ((self.band + row - col) * 3 * self.n + col)[keep]))
        self._factor = None  # (h, banded Cholesky factor of M / h^2 + Hessian), reused while it converges
        self.factorizations = self.shifted = 0

    def t(self, a):
        return a.double() if torch.is_tensor(a) else torch.as_tensor(np.asarray(a), dtype=torch.float64, device=DEV)

    def potential_terms(self, x):
        """(stretching, bending, gravity) energies, shape (..., 3); x is (..., N, 3)."""
        x = self.t(x)
        stretch = _triangle_energy(x[..., self.faces, :], self.dm_inverse, self.area, self.mu, self.bulk).sum(-1)
        bend = _hinge_energy(x[..., self.hinges, :], self.weight).sum(-1)
        return torch.stack((stretch, bend, self.gravity * (self.mass * x[..., 1]).sum(-1)), -1)

    def kinetic(self, v):
        return 0.5 * (self.mass[:, None] * self.t(v) ** 2).sum((-1, -2))

    def energy(self, x, v):
        """Mechanical energy (kinetic + stretching + bending + gravity) of each frame, numpy."""
        return (self.kinetic(v) + self.potential_terms(x).sum(-1)).cpu().numpy()

    def _objective(self, x, target, mass):
        """Value and gradient (3N) of |x - target|^2_M / (2 h^2) + U(x); `mass` = M / h^2 per dof."""
        with torch.enable_grad():
            y = x.detach().requires_grad_()
            potential = self.potential_terms(y).sum()
            (gradient,) = torch.autograd.grad(potential, y)
        offset = (x - target).flatten()
        return potential.detach() + 0.5 * (mass * offset * offset).sum(), gradient.flatten() + mass * offset

    def _factorize(self, x, mass, h):
        size = 3 * self.n
        banded = torch.zeros((self.band + 1) * size, dtype=torch.float64, device=DEV)
        blocks = (self._tri_hessian(x[self.faces], self.dm_inverse, self.area, self.mu, self.bulk).flatten(1, 2).flatten(2),
                  self._hinge_hessian(x[self.hinges], self.weight).flatten(1, 2).flatten(2))
        for (keep, index), block in zip(self._scatter, blocks):
            banded.index_add_(0, index, block[keep])
        banded = banded.view(self.band + 1, size)
        banded[-1] += torch.where(self.free, mass, 1.0)  # pinned dofs: identity rows
        banded = banded.cpu().numpy()
        shift = 0.0
        while True:
            try:
                factor = scipy.linalg.cholesky_banded(banded, check_finite=False)
                break
            except np.linalg.LinAlgError:  # indefinite: regularise
                bump = max(10 * shift, 1e-3 * float(banded[-1].mean())) - shift
                banded[-1] += bump
                shift += bump
        self.factorizations += 1
        self.shifted += shift > 0
        self._factor = (h, factor)

    def _newton_step(self, gradient):
        rhs = torch.where(self.free, -gradient, 0.0).cpu().numpy()
        return self.t(scipy.linalg.cho_solve_banded((self._factor[1], False), rhs, check_finite=False))

    def solve(self, start, target, h, tolerance=1e-11):
        """argmin over the free vertices of |x - target|^2_M / (2 h^2) + U(x): Newton from `start` with a Hessian
        that is kept while the steps contract by more than 3x; stops when the step is below `tolerance` [m]."""
        mass = self.mass3 / (h * h)
        x = start.clone()
        value, gradient = self._objective(x, target, mass)
        previous = math.inf
        for _ in range(100):
            if self._factor is None or self._factor[0] != h:
                self._factorize(x, mass, h)
            step = self._newton_step(gradient)
            if float(step.abs().max()) > 0.3 * previous:
                self._factorize(x, mass, h)
                step = self._newton_step(gradient)
            size, scale = float(step.abs().max()), 1.0
            while True:
                trial = x + scale * step.view(-1, 3)
                trial_value, trial_gradient = self._objective(trial, target, mass)
                if trial_value <= value + 1e-13 * abs(float(value)) or scale < 1e-6:
                    break
                scale *= 0.5
            x, value, gradient = trial, trial_value, trial_gradient
            if size < tolerance:
                return x
            previous = size if scale == 1.0 else math.inf
        # Where the sheet is under compression the Hessian is indefinite (it wants to wrinkle) and the regularised
        # steps only creep along that direction: accept once they are below the engine's float32 resolution
        # (BDF2 on the stiffer pendulum sheets stalled at 9e-8 m).
        if size < 2e-7:
            return x
        raise RuntimeError(f"reference Newton did not converge: last step {size:.3e} m")

    def rollout(self, x0, v0, steps: int, scheme: str = "euler"):
        """Positions and velocities after every step, (steps + 1, N, 3) numpy."""
        x, v = self.t(x0), self.t(v0)
        xs, vs = [x], [v]
        if scheme == "bdf2":
            # First step implicit Euler, then x - x_hat = 4/9 dt^2 M^-1 f(x), i.e. the Euler objective with h = 2/3 dt.
            dt = self.dt
            for step in range(steps):
                if step == 0:
                    target, h = x + dt * v, dt
                else:
                    target, h = 4 / 3 * x - xs[-2] / 3 + dt * (8 / 9 * v - 2 / 9 * vs[-2]), 2 / 3 * dt
                # A fresh Hessian per step, from x_hat: reusing the factor (or starting from an extrapolation) made
                # Newton stall on the 60 deg swing.
                self._factor = None
                new = self.solve(target, target, h)
                v = (new - x) / dt if step == 0 else (3 * new - 4 * x + xs[-2]) / (2 * dt)
                x = new
                xs.append(x)
                vs.append(v)
            return torch.stack(xs).cpu().numpy(), torch.stack(vs).cpu().numpy()
        h = self.dt if scheme == "euler" else 0.5 * self.dt
        guess = x + h * v
        for _ in range(steps):
            reached = self.solve(guess, x + h * v, h)
            if scheme == "euler":
                new, new_v = reached, (reached - x) / h
            else:  # implicit midpoint: an Euler half step to the midpoint, then reflect
                new, new_v = 2 * reached - x, 2 * (reached - x) / h - v
            guess = new + h * new_v + (h if scheme == "euler" else 0.25 * h) * (new_v - v)  # constant acceleration
            x, v = new, new_v
            xs.append(x)
            vs.append(v)
        return torch.stack(xs).cpu().numpy(), torch.stack(vs).cpu().numpy()

    def rest_state(self, x0):
        """Static equilibrium near x0 (backward-Euler gradient flow with growing steps)."""
        x = self.t(x0)
        for h in (0.01, 0.03, 0.1, 0.3, 1.0, 10.0, 100.0):
            for _ in range(5):
                x = self.solve(x, x, h)
        return x.cpu().numpy()


# ---------------------------------------------------------------------------------------------------- output

REF = "IE" if SCHEME == "euler" else "BDF2"  # the converged reference of the engine's scheme
COLUMNS = ("theory", f"{REF} th.", "model", REF, *(f"K={K}" for K in KS))


def section(title: str):
    print(f"\n{title}\n{'':58s}" + "".join(f"{c:>9s}" for c in COLUMNS), flush=True)


def row(label: str, fmt: str = ".4f", **cells):
    """One table row. Cells: theory (textbook, continuous time), ie_theory (closed form of the scheme), model,
    ie (the reference: the scheme, converged), engine (dict K -> value)."""
    values = {"theory": cells.get("theory"), f"{REF} th.": cells.get("ie_theory"), "model": cells.get("model"),
              REF: cells.get("ie"), **{f"K={K}": v for K, v in cells.get("engine", {}).items()}}
    text = lambda v: "-" if v is None else v if isinstance(v, str) else "nan" if math.isnan(v) else format(v, fmt)
    print(f"{label:58s}" + "".join(f"{text(values.get(c)):>9s}" for c in COLUMNS), flush=True)


# -------------------------------------------------------------------------------------------------- analysis

def centre(mass, xs):
    return (mass[:, None] * xs).sum(-2) / mass.sum()


def mode_fit(q, dt):
    """A single damped mode sampled once per step obeys q[n+1] = a q[n] + b q[n-1] exactly (for either scheme):
    least squares for a, b gives the phase advance and amplitude factor per step.
    Returns (period [s], fraction of the energy lost per period)."""
    (a, b), *_ = np.linalg.lstsq(np.stack((q[1:-1], q[:-2]), 1), q[2:])
    factor = math.sqrt(-b)
    phase = math.acos(a / (2 * factor))
    return 2 * math.pi * dt / phase, 1 - factor ** (4 * math.pi / phase)


def euler_mode(omega, dt):
    """The scheme (SCHEME) on a linear oscillator: (period, fraction of the energy lost per period).
    Implicit Euler: closed form. BDF2: the principal root (2 + sqrt(1 + 2z)) / (3 - 2z), z = i omega dt."""
    theta = omega * dt
    if SCHEME == "bdf2":
        root = (2 + np.sqrt(1 + 2j * theta)) / (3 - 2j * theta)
        phase = float(np.angle(root))
        return 2 * math.pi * dt / phase, 1 - abs(root) ** (4 * math.pi / phase)
    return 2 * math.pi * dt / math.atan(theta), 1 - (1 + theta * theta) ** (-2 * math.pi / math.atan(theta))


def scheme_fall(steps, dt=DT):
    """Displacement under gravity alone after each step of SCHEME, from rest (BDF2: Euler first step)."""
    x = np.zeros(steps + 1)
    v = np.zeros(steps + 1)
    for n in range(steps):
        if SCHEME == "euler" or n == 0:
            v[n + 1] = v[n] - G * dt
            x[n + 1] = x[n] + dt * v[n + 1]
        else:
            x[n + 1] = 4 / 3 * x[n] - x[n - 1] / 3 + dt * (8 / 9 * v[n] - 2 / 9 * v[n - 1]) - 4 / 9 * G * dt * dt
            v[n + 1] = (3 * x[n + 1] - 4 * x[n] + x[n - 1]) / (2 * dt)
    return x


def midpoint_omega(q, dt):
    """Angular frequency of a mode from its midpoint-rule trajectory, with the rule's own (second order) period
    error removed: its phase advance per step is 2 atan(omega dt / 2)."""
    return 2 / dt * math.tan(math.pi * dt / mode_fit(q, dt)[0])


def mode_rows(label, q_of, dt, omega, euler, engine, theory_omega, unit="s"):
    """Rows for a single-mode oscillation: period and energy loss per period. `q_of(xs)` is the modal coordinate,
    `omega` the model's frequency (IE th. is implicit Euler applied to it), `euler` the reference trajectory,
    `engine` a dict K -> trajectory."""
    predicted = euler_mode(omega, dt)
    fits = {K: mode_fit(q_of(xs), dt) for K, (xs, _) in engine.items()}
    reference = mode_fit(q_of(euler[0]), dt)
    scale = 1e3 if unit == "ms" else 1.0
    row(f"{label}: period [{unit}]", ".2f" if unit == "ms" else ".4f", theory=scale * 2 * math.pi / theory_omega,
        ie_theory=scale * predicted[0], model=scale * 2 * math.pi / omega,
        ie=scale * reference[0], engine={K: scale * f[0] for K, f in fits.items()})
    row("   energy lost per period [%]", ".1f", theory=0.0, ie_theory=100 * predicted[1], model=0.0,
        ie=100 * reference[1], engine={K: 100 * f[1] for K, f in fits.items()})


def energy_rises(energy, scale):
    """(steps where the mechanical energy rises by more than 1e-5 of `scale`, largest rise as % of `scale`)."""
    change = np.diff(energy) / scale
    return int((change > 1e-5).sum()), 100 * max(float(change.max()), 0.0)


# ---------------------------------------------------------------------------------------------------- checks
# Each check is a generator: it submits its reference jobs, yields, then runs the engine and prints its rows.

SIDE, N = 0.3, 31  # the square test sheet: 0.3 m, 1 cm cells
TINY_G = 1e-6  # "no gravity": at exactly 0 the engine takes another code path, which is broken (see free flight)


def check_mass():
    rest, faces = grid(N, N, SIDE, SIDE)
    case = Case(rest, faces, rest, np.zeros_like(rest))
    yield
    sim = case.simulation(15)
    order = sim.inv_perm
    mass = sim.model.vertex_mass[order].double().cpu().numpy().reshape(N, N)
    lumped = case.reference().mass.numpy().reshape(N, N)
    cell = RHO * (SIDE / (N - 1)) ** 2
    section("6. Mass (engine value under K=15, the reference's lumping under model)")
    for label, theory, pick in (
            ("total mass [g]", RHO * SIDE**2, lambda m: m.sum()),
            ("interior vertex [mg]", cell, lambda m: m[N // 2, N // 2]),
            ("edge vertex [mg] (theory: half a cell)", cell / 2, lambda m: m[0, N // 2]),
            ("corner on the diagonal [mg] (theory: quarter cell)", cell / 4, lambda m: m[0, 0]),
            ("corner off the diagonal [mg]", cell / 4, lambda m: m[0, -1])):
        unit = 1e3 if "[g]" in label else 1e6
        row(label, ".4f", theory=unit * theory, model=unit * pick(lumped), engine={15: unit * pick(mass)})
    # Moments about a hinge along one edge, the quantities a pendulum needs.
    arm = rest[:, 0].reshape(N, N)
    row("first moment about an edge / (M L / 2)", ".5f", theory=1.0, engine={15: (mass * arm).sum() / (mass.sum() * SIDE / 2)})
    row("inertia about an edge / (M L^2 / 3)", ".5f", theory=1.0, engine={15: (mass * arm**2).sum() / (mass.sum() * SIDE**2 / 3)})


def check_free_flight():
    c, s = math.cos(0.5), math.sin(0.5)
    rest, faces = grid(N, N, SIDE, SIDE)
    tilted, _ = grid(N, N, SIDE, SIDE, origin=(-0.15, 0, -0.15), eu=(c, s, 0))
    launch = np.array([1.0, 2.0, 0.5])
    throw = Case(rest, faces, tilted, np.zeros_like(rest) + launch)
    drop = Case(rest, faces, tilted, np.zeros_like(rest))
    drift = np.array([0.2, 0.2, 0.1])  # 0.3 m/s: 1 mm per step
    coast = Case(rest, faces, tilted, np.zeros_like(rest) + drift, gravity=0.0)
    yield
    mass = throw.reference().mass.numpy()
    total = mass.sum()

    section("1. Free flight: tilted sheet thrown at (1, 2, 0.5) m/s, 0.6 s (theory = exact parabola)")
    steps = 180
    index = np.arange(steps + 1)
    time = index * DT
    runs = {K: throw.engine(K, steps) for K in KS}
    start = centre(mass, tilted)
    euler = start + launch * time[:, None] + np.array([0, 1.0, 0]) * scheme_fall(steps)[:, None]
    momentum = lambda vs: (mass[:, None] * vs).sum(1)
    exact_momentum = total * (launch - np.array([0, G, 0]) * time[:, None])
    row("COM fall below the straight line [m]", theory=-0.5 * G * time[-1] ** 2, ie_theory=euler[-1, 1] - start[1] - launch[1] * time[-1],
        engine={K: centre(mass, xs[-1])[1] - start[1] - launch[1] * time[-1] for K, (xs, _) in runs.items()})
    row("gravity from the momentum change [m/s^2]", theory=G, ie_theory=G,
        engine={K: -(momentum(vs)[-1, 1] - total * launch[1]) / (total * time[-1]) for K, (_, vs) in runs.items()})
    row("COM distance from IE th. at 0.6 s [mm]", ".3f", ie_theory=0.0,
        engine={K: 1e3 * np.linalg.norm(centre(mass, xs[-1]) - euler[-1]) for K, (xs, _) in runs.items()})
    for label, at in (("after the first step", 1), ("at 0.6 s", steps)):
        row(f"momentum error / mass {label} [mm/s]", ".3f", theory=0.0, ie_theory=0.0,
            engine={K: 1e3 * np.linalg.norm(momentum(vs)[at] - exact_momentum[at]) / total for K, (_, vs) in runs.items()})
    row("largest vertex departure from rigid motion [mm]", ".3f", theory=0.0, ie_theory=0.0,
        engine={K: 1e3 * np.abs(xs - tilted - (centre(mass, xs) - start)[:, None]).max() for K, (xs, _) in runs.items()})

    # Speed limit: the per-step displacement that the penetration-free truncation (DAT) lets through.
    for label, overrides in (("query_radius 5 mm", ()), ("query_radius 20 mm", ("solver.query_radius=0.02",))):
        speeds = {}
        for K in (15, 60):
            _, vs = drop.engine(K, 300, overrides=overrides)
            speeds[K] = np.linalg.norm(momentum(vs), axis=1) / total
        row(f"speed after 1 s of free fall [m/s], {label}", ".3f", theory=G, ie_theory=G, engine={K: v[-1] for K, v in speeds.items()})
        behind = {K: np.flatnonzero(v[30:] < 0.99 * G * DT * np.arange(30, 301)) for K, v in speeds.items()}
        row("   speed at which it falls 1 % behind [m/s]", ".2f",
            engine={K: float(speeds[K][30 + late[0]]) if len(late) else "never" for K, late in behind.items()})
    # float32 world coordinates: the inertia term resolves accelerations to about ulp(x) / dt^2.
    for offset in (2.0, 8.0, 32.0):
        far = replace(drop, x0=tilted + np.array([offset, offset, 0.0]))
        row(f"fall velocity error after 0.5 s, {offset:g} m from origin [mm/s]", ".1f", theory=0.0, ie_theory=0.0, engine={
            K: 1e3 * np.linalg.norm(momentum(far.engine(K, 150, overrides=("solver.query_radius=0.02",))[1])[-1] / total + np.array([0, G * 0.5, 0]))
            for K in (15, 120)})
    # Exactly zero gravity (also solver.initialization=inertial) skips the predictor loop.
    for label, case in (("gravity = 0", coast), ("gravity = 1e-6", replace(coast, gravity=TINY_G))):
        runs = {K: case.engine(K, 150) for K in KS}
        row(f"coasting 0.3 m/s, {label}: velocity error [mm/s]", ".1f", theory=0.0, ie_theory=0.0,
            engine={K: 1e3 * np.linalg.norm(momentum(vs)[-1] / total - drift) for K, (_, vs) in runs.items()})
        row("   largest vertex departure from rigid motion [mm]", ".2f", theory=0.0, ie_theory=0.0,
            engine={K: 1e3 * np.abs(xs - tilted - (centre(mass, xs) - start)[:, None]).max() for K, (xs, _) in runs.items()})


def _pendulum(**material) -> Case:
    """The test sheet hanging from its pinned top edge (y = 0, along z), unstretched."""
    rest, faces = grid(N, N, SIDE, SIDE, origin=(0, 0, -SIDE / 2), eu=(0, -1, 0))
    pins = np.zeros(N * N, dtype=bool)
    pins[:N] = True
    return Case(rest, faces, rest, np.zeros_like(rest), pins=pins, **material)


def _swung(hanging: np.ndarray, angle_degrees: float):
    """The hanging shape turned about the hinge towards +x."""
    c, s = math.cos(math.radians(angle_degrees)), math.sin(math.radians(angle_degrees))
    return hanging @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T


def _first_swing(mass, xs, energy, dt):
    """Release at rest from one side: (time of the first return to that side, energy lost by then as a fraction of
    `energy[0]`, steps with an energy rise). The angle is that of the centre of mass about the hinge."""
    com = centre(mass, xs)
    angle = np.arctan2(com[:, 0], -com[:, 1])
    rises = energy_rises(energy, energy[0])[0]
    crossed = np.flatnonzero(angle < 0)
    back = np.flatnonzero((angle[1:-1] > 0) & (angle[1:-1] >= angle[:-2]) & (angle[1:-1] > angle[2:])) + 1
    back = back[back > crossed[0]] if len(crossed) else back[:0]
    if not len(back):
        return math.nan, math.nan, rises
    j = back[0]
    a, b, c = angle[j - 1 : j + 2]
    period = (j + 0.5 * (a - c) / (a - 2 * b + c)) * dt
    return period, 1 - np.interp(period / dt, np.arange(len(energy)), energy) / energy[0], rises


def check_pendulum():
    materials = {"cloth": {}, "membrane x 4": dict(mu=4 * MU, lam=4 * LAM), "membrane x 10": dict(mu=10 * MU, lam=10 * LAM),
                 "stiffer bending (edge_ke 0.1)": dict(bend=0.1),
                 "plate (edge_ke 10, membrane x 10)": dict(bend=10.0, mu=10 * MU, lam=10 * LAM)}
    hanging_jobs = {name: _pendulum(**material).exact("rest") for name, material in materials.items()}
    hanging = _pendulum()
    rest_state = hanging_jobs["cloth"].result()  # stretched by its weight (1 % at the top)
    mass = hanging.reference().mass.numpy()

    # (a) The first mode of a hanging curtain, u = J0(j01 sqrt(distance from the free end / L)), 2 cm at the tip.
    root = scipy.special.jn_zeros(0, 1)[0]
    from_top = -hanging.rest[:, 1]
    shape = scipy.special.j0(root * np.sqrt(1 - from_top / SIDE))
    swing = rest_state.reshape(N, N, 3).copy()
    swing[..., 0] += 0.02 * shape.reshape(N, N)
    shift = np.diff(swing[..., 0], axis=0)
    spacing = -np.diff(rest_state.reshape(N, N, 3)[..., 1], axis=0)
    swing[1:, :, 1] = -np.cumsum(np.sqrt(spacing**2 - shift**2), axis=0)  # keep the lengths along the curtain
    curtain = replace(hanging, x0=swing.reshape(-1, 3))
    curtain_coordinate = lambda xs: ((mass * shape) * (xs[..., 0] - rest_state[:, 0])).sum(-1) / (mass * shape**2).sum()
    curtain_steps = lambda dt: round(1.15 / dt)
    curtain_jobs = {(scheme, dt): curtain.exact(scheme, curtain_steps(dt), dt)
                    for scheme, dt in (("midpoint", DT), (SCHEME, DT), (SCHEME, 1 / 150), (SCHEME, 1 / 600))}

    # (b) The hanging shape turned about the hinge and released: the default cloth from 10 and 60 degrees, then
    # stiffer materials, up to a plate (bending x 1e4, membrane x 10).
    releases = {}  # label -> (case, energy hanging at rest)
    for name, angle in (("cloth", 10.0), ("cloth", 60.0), *((name, 10.0) for name in list(materials)[1:])):
        case = _pendulum(**materials[name])
        at_rest = hanging_jobs[name].result()
        releases[f"{name}, {angle:g} deg"] = (
            replace(case, x0=_swung(at_rest, angle)), float(case.reference().potential_terms(at_rest).sum()))
    steps = 345
    release_jobs = {(label, scheme): case.exact(scheme, steps) for label, (case, _) in releases.items() for scheme in ("midpoint", SCHEME)}
    yield

    section("2. Pendulum: the 0.3 m sheet hinged along its top edge")
    curtain_omega = midpoint_omega(curtain_coordinate(curtain_jobs["midpoint", DT].result()[0]), DT)
    for dt in (DT, 1 / 150, 1 / 600):
        mode_rows(f"curtain mode 1, dt 1/{round(1 / dt)}", curtain_coordinate, dt, curtain_omega, curtain_jobs[SCHEME, dt].result(),
                  {K: curtain.engine(K, curtain_steps(dt), dt=dt) for K in KS}, theory_omega=root / 2 * math.sqrt(G / SIDE))
    damped = {K: curtain.engine(K, curtain_steps(DT), bend_damping=0.02) for K in KS}
    row("   same at dt 1/300 with bend_damping 0.02 [%]", ".1f", engine={K: 100 * mode_fit(curtain_coordinate(xs), DT)[1] for K, (xs, _) in damped.items()})

    plate = math.sqrt(1.5 * G / SIDE)  # uniform plate hinged at an edge
    for label, (case, rest_energy) in releases.items():
        reference = case.reference()
        energy_of = lambda run: reference.energy(*run) - rest_energy  # above hanging at rest
        model, euler = (_first_swing(mass, job.result()[0], energy_of(job.result()), DT) for job in (release_jobs[label, "midpoint"], release_jobs[label, SCHEME]))
        runs = {K: case.engine(K, steps) for K in KS}
        engine = {K: _first_swing(mass, run[0], energy_of(run), DT) for K, run in runs.items()}
        is_plate = "plate" in label
        amplitude = 1 + math.radians(10.0) ** 2 / 16
        row(f"{label}: back after [s]", theory=2 * math.pi / plate * amplitude if is_plate else None,
            ie_theory=euler_mode(plate, DT)[0] * amplitude if is_plate else None,
            model=model[0], ie=euler[0], engine={K: e[0] for K, e in engine.items()})
        row("   swing energy lost by then [%]", ".1f", theory=0.0, ie_theory=100 * euler_mode(plate, DT)[1] if is_plate else None,
            model=100 * model[1], ie=100 * euler[1], engine={K: 100 * e[1] for K, e in engine.items()})
        row(f"   steps with an energy rise, of {steps}", "d", ie=euler[2], engine={K: e[2] for K, e in engine.items()})
        if "cloth" in label:
            damped = {K: _first_swing(mass, run[0], energy_of(run), DT) for K in KS for run in [case.engine(K, steps, bend_damping=0.02)]}
            row("   energy lost with bend_damping 0.02 [%]", ".1f", engine={K: 100 * e[1] for K, e in damped.items()})


def check_elastic():
    """A strip stretched 5 % between two pinned ends, no gravity: its first longitudinal and transverse modes."""
    length, width, rows, stretch = 0.4, 0.04, 41, 1.05
    rest, faces = grid(rows, 5, length, width)
    pins = np.zeros(len(rest), dtype=bool)
    pins[:5] = pins[-5:] = True
    taut = Case(rest, faces, rest * np.array([stretch, 1, 1]), np.zeros_like(rest), pins=pins, gravity=TINY_G)
    taut = replace(taut, x0=taut.exact("rest").result())
    mass = taut.reference().mass.numpy()
    shape = np.sin(math.pi * rest[:, 0] / length)
    cases, jobs = {}, {}
    for name, axis, amplitude, seconds in (("longitudinal", 0, 0.0025, 0.3), ("transverse", 1, 0.005, 0.9)):
        x0 = taut.x0.copy()
        x0[:, axis] += amplitude * shape
        cases[name] = (replace(taut, x0=x0), axis, seconds)
        for scheme, dt in (("midpoint", DT), (SCHEME, DT), (SCHEME, 1 / 150), (SCHEME, 1 / 600)):
            jobs[name, scheme, dt] = cases[name][0].exact(scheme, round(seconds / dt), dt)
    yield

    section("3. Elastic: 0.4 m x 4 cm strip held at 5 % stretch, no gravity (theory = linear bar / string)")
    wave = math.pi / length
    tension = E2D * (stretch - 1)
    theory = {"longitudinal": wave * math.sqrt(E2D / RHO), "transverse": wave * math.sqrt(tension / (stretch * RHO))}
    for name, (case, axis, seconds) in cases.items():
        coordinate = lambda xs: ((mass * shape) * (xs[..., axis] - taut.x0[:, axis])).sum(-1) / (mass * shape**2).sum()
        omega = midpoint_omega(coordinate(jobs[name, "midpoint", DT].result()[0]), DT)
        for dt in (DT, 1 / 150, 1 / 600):
            mode_rows(f"{name}, dt 1/{round(1 / dt)}", coordinate, dt, omega, jobs[name, SCHEME, dt].result(),
                      {K: case.engine(K, round(seconds / dt), dt=dt) for K in KS}, theory_omega=theory[name], unit="ms")


def _spin(mass, run):
    """Per frame: (angular momentum about the centre of mass along y, kinetic energy in the centre-of-mass frame,
    rms distance from the centre of mass)."""
    xs, vs = run
    arm = xs - centre(mass, xs)[:, None]
    relative = vs - centre(mass, vs)[:, None]
    return ((mass[:, None] * np.cross(arm, relative)).sum(1)[:, 1], 0.5 * (mass[:, None] * relative**2).sum((1, 2)),
            np.sqrt((mass * (arm**2).sum(2)).sum(1) / mass.sum()))


def _euler_rigid_spin(rate, dt, steps):
    """Implicit Euler on a rigid body spinning about a principal axis: the angle per step obeys
    tan(next) = sin(angle) / (2 - cos(angle)). Returns (angular momentum, kinetic energy) over the initial ones."""
    angle = math.atan(rate * dt)
    for _ in range(steps - 1):
        angle = math.atan2(math.sin(angle), 2 - math.cos(angle))
    return math.sin(angle) / (rate * dt), (2 * math.sin(angle / 2) / (rate * dt)) ** 2


def check_rotation():
    rest, faces = grid(N, N, SIDE, SIDE, origin=(-SIDE / 2, 0, -SIDE / 2))
    travel = np.array([0.5, 0.2, 0.3])
    spinning = lambda rate: Case(rest, faces, rest, travel + rate * np.stack((rest[:, 2], 0 * rest[:, 0], -rest[:, 0]), 1), gravity=TINY_G)
    variants = [(10.0, DT), (10.0, 1 / 150), (10.0, 1 / 600), (20.0, DT)]
    jobs = {(rate, dt, scheme): spinning(rate).exact(scheme, round(1 / dt), dt)
            for rate, dt in variants for scheme in (("midpoint", SCHEME) if dt == DT else (SCHEME,))}
    # A closed system with nothing rigid about it: the resting sheet poked in the middle (1 m/s, 5 cm wide).
    poke = np.exp(-(rest**2).sum(1) / (2 * 0.05**2))
    poked = Case(rest, faces, rest, np.stack((0 * poke, poke, 0 * poke), 1), gravity=TINY_G)
    jobs["poke"] = poked.exact(SCHEME, 300)
    yield

    reference = poked.reference()
    mass = reference.mass.numpy()
    budget = {}
    section("4. Rotation: free flat sheet spinning in its plane + translation (0.5, 0.2, 0.3) m/s, no gravity, 1 s")
    for rate, dt in variants:
        case, steps = spinning(rate), round(1 / dt)
        runs = {K: case.engine(K, steps, dt=dt) for K in KS}
        euler = jobs[rate, dt, SCHEME].result()
        model = jobs[rate, dt, "midpoint"].result() if dt == DT else None
        spins = {name: _spin(mass, run) for name, run in (("model", model), ("ie", euler), *runs.items()) if run is not None}
        rigid = _euler_rigid_spin(rate, dt, steps) if SCHEME == "euler" else (None, None)
        tag = f"{rate:g} rad/s, dt 1/{round(1 / dt)}"
        cells = lambda value: dict(model=value(spins["model"]) if model is not None else None, ie=value(spins["ie"]),
                                   engine={K: value(spins[K]) for K in KS})
        row(f"{tag}: angular momentum, end / start", theory=1.0, ie_theory=rigid[0], **cells(lambda s: s[0][-1] / s[0][0]))
        if dt == DT:
            row("   spin kinetic energy, end / start", theory=1.0, ie_theory=rigid[1], **cells(lambda s: s[1][-1] / s[1][0]))
            row("   size (rms radius), end / rest", **cells(lambda s: s[2][-1] / s[2][0]))
            row("   size, largest / rest", **cells(lambda s: s[2].max() / s[2][0]))
            moved = lambda run: 1e3 * np.linalg.norm(centre(mass, run[1][-1]) - travel)
            row("   linear momentum error / mass, end [mm/s]", ".2f", theory=0.0, ie_theory=0.0, model=moved(model), ie=moved(euler),
                engine={K: moved(run) for K, run in runs.items()})
        if (rate, dt) == (10.0, DT):
            budget["spinning sheet"] = (case, euler, runs)
    budget["poked sheet"] = (poked, jobs["poke"].result(), {K: poked.engine(K, 300) for K in KS})

    section("5. Energy budget of a closed system (no gravity, contact or damping), 300 steps: energy must not rise")
    for label, (case, euler, runs) in budget.items():
        energies = {name: reference.energy(*run) for name, run in (("ie", euler), *runs.items())}
        counts = {name: energy_rises(energy, energy[0]) for name, energy in energies.items()}
        row(f"{label}: steps with an energy rise", "d", theory=0, ie=counts["ie"][0], engine={K: counts[K][0] for K in KS})
        row("   largest rise in one step [% of initial energy]", ".4f", theory=0.0, ie=counts["ie"][1], engine={K: counts[K][1] for K in KS})
        row("   energy, end / start", theory=1.0, ie=energies["ie"][-1] / energies["ie"][0], engine={K: energies[K][-1] / energies[K][0] for K in KS})


def main():
    global POOL
    rest, faces = grid(N, N, SIDE, SIDE)
    Case(rest, faces, rest, np.zeros_like(rest)).engine(15, 2)  # warp prints its module loads here, not in the table
    print("\n" + __doc__.split("\n\n")[1])
    # One thread per reference worker: the variables are read when a worker imports numpy and torch.
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with ProcessPoolExecutor(max_workers=32, mp_context=multiprocessing.get_context("spawn")) as POOL:
        checks = [check() for check in (check_free_flight, check_pendulum, check_elastic, check_rotation, check_mass)]
        for check in checks:
            next(check)  # submit the reference jobs of every check before the engine starts
        for check in checks:
            for _ in check:
                pass


if __name__ == "__main__":
    main()
