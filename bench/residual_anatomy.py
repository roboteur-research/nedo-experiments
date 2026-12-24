"""What limits the learned solver's convergence within a time step? Measurements without training.

    residual_anatomy.py states                      # once: saved states (1M network, K = 30, graph path)
    residual_anatomy.py anatomy|curves|reach|folds|oracles|loop|once|probe [--cases swing,cap-100-] [--weights CKPT] [--tag=-T]
    residual_anatomy.py rollout --stiffness 1000 --ks 15 --variants plain,T16,T4 [--weights CKPT] [--tag=-T]

Scenes: `drape` (a 51x51 sheet falling onto the sphere), `cap` (a small sheet on top of the sphere: contact and
friction, no folds) and `swing` (a sheet pinned at two corners: no contact), at tri_ke 10 / 100 / 1000 with
tri_ka = 2 tri_ke. A case is scene-tri_ke-phase, phase = impact | slide | fall (in motion), rest, or kick (the
first step after rest). Every measured step is restarted from its saved state, run BURN_IN steps at the K under
test (the network's own history), and then taken apart:

  anatomy  x_K against x* (the same step solved to convergence in float64): residual, error, and the error by
           wavelength (mass-weighted graph-Laplacian modes of the rest mesh), direction, energy term and place.
  curves   the same per iteration, to 60 iterations.
  reach    how far one iteration carries a change (hops on the mesh).
  folds    the drape once its folds touch (no x*): engine residual against K, what DAT lets through.
  oracles  one ingredient of the step replaced by an ideal one at equal K: exact line search on the network's
           update, a Galerkin coarse-grid correction before every network iteration, Newton and PCG from the same
           start, other start guesses.
  loop     the coarse correction and the extrapolated start kept on over consecutive steps.
  once     closed loop as `loop` with ONE coarse correction per step (before the first iteration): moves only or
           moves and turns per node, 4 / 8 / 16 h, from the current, a one step old or the rest Hessian, or probed
           from the engine's float32 gradient (`-probe`, no Hessian).
  probe    the probed coarse matrix against the exact one by probe step; gradient evaluations per rebuild, also
           on example scenes (--scenes).
  rollout  a whole stiff swing with exact coarse corrections on one or several levels before every iteration:
           period, sway, energy.

x* and all residuals come from `Mirror`, a float64 copy of the step's incremental potential built from the
engine's own tensors and checked against the engine's float32 gradient at every measured step (the difference is
the engine's float32 floor, reported). Cloth self-contact is not in the mirror: such steps are skipped with a note.
Results: out/model/residual-anatomy/<experiment><tag>.json and a table on stdout. Report with the findings:
out/model/residual-anatomy.md. Each experiment takes < 10 min; `oracles` and `loop` only one scene at a time
(--cases drape | cap | swing, with --tag=-drape ...).
"""
import argparse, gc, json, math, sys, time
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
from infer import Simulation, load_plan_and_scene  # noqa: E402
from nedo.state import History  # noqa: E402
import eval_states as ev  # noqa: E402  (snapshot / restore of a simulation)
from eval_states import next_control, walk  # noqa: E402

DEV = torch.device("cuda")
WEIGHTS = ev.GENERATOR  # the 1M network, in the main checkout's outputs/
OUT = ROOT / "out/model/residual-anatomy"
SCENES = {
    "drape": ("sphere", ["scene.layers=1", "scene.settle_seconds=10"]),
    # A sheet that covers only the top of the sphere: body contact and friction, but no fold touches another.
    "cap": ("sphere", ["scene.layers=1", "scene.settle_seconds=10", "scene.side=0.6", "scene.resolution=31"]),
    "swing": ("jelly", ["scene.pin=two_corners", "scene.sheet_height=0.5", "scene.resolution=31", "scene.balls=[]"]),
}
# Snapshot times [s] with extra overrides for the run that makes them. The sheets touch the sphere at 0.143 s.
# The swing loses only 14 % per period to implicit Euler, so its rest state is made with global drag.
# The drape's folds touch each other from ~0.3 s: `slide` and `rest` are for the `folds` experiment only.
TIMES = {"drape": {"impact": (0.2, ()), "slide": (0.5, ()), "rest": (5.0, ())},
         "cap": {"impact": (0.19, ()), "slide": (0.34, ()), "rest": (5.0, ())},
         "swing": {"fall": (0.3, ()), "rest": (12.0, ("physics.damping_rate=3.0",))}}
STIFFNESS = (10, 100, 1000)
STATE_K, BURN_IN = 30, 10
KS = (5, 8, 15, 30)
BANDS = ("rigid", ">32h", "16-32h", "8-16h", "4-8h", "<4h")  # wavelength in vertex spacings h


def build(scene, ke, K, eager, weights, extra=()):
    config, overrides = SCENES[scene]
    plan, cfg, built = load_plan_and_scene(
        ROOT / "examples/configs" / f"{config}.yaml", DEV,
        [*overrides, *extra, f"material.tri_ke={ke}", f"material.tri_ka={2 * ke}", f"solver.iterations={K}",
         f"solver.cuda_graph={not eager}"])
    return Simulation(plan, cfg, built, weights)


def make_states(weights):
    (OUT / "states").mkdir(parents=True, exist_ok=True)
    for scene, times in TIMES.items():
        for ke in STIFFNESS:
            for extra in dict.fromkeys(e for _, e in times.values()):
                sim = build(scene, ke, STATE_K, False, weights, extra)
                for phase, (t, _) in ((p, v) for p, v in times.items() if v[1] == extra):
                    sim.advance(round(t / sim.dt) - sim.state.frame)
                    speed = 1e3 * float(ev.free_speed(sim).square().mean().sqrt())
                    stretch = float(sim.model.edge_ratios(sim.state.positions).max())
                    torch.save(ev.snapshot(sim), OUT / "states" / f"{scene}-{ke}-{phase}.pt")
                    print(f"{scene}-{ke}-{phase}: t={t} v_rms {speed:.2f} mm/s, max edge stretch {stretch:.3f}", flush=True)
                del sim
                ev.cleanup()


# ------------------------------------------------------------------------------------------------ float64 mirror

def _triangle(x, dm, area, mu, bulk):
    """Membrane energy of triangles x (..., 3, 3): area (mu/2 (I1 - 2 J) + bulk/2 (J - 1)^2)."""
    a, b = x[..., 1, :] - x[..., 0, :], x[..., 2, :] - x[..., 0, :]
    f0 = a * dm[..., 0, 0, None] + b * dm[..., 1, 0, None]
    f1 = a * dm[..., 0, 1, None] + b * dm[..., 1, 1, None]
    ratio = torch.linalg.cross(f0, f1).norm(dim=-1)
    return area * (0.5 * mu * ((f0 * f0).sum(-1) + (f1 * f1).sum(-1) - 2.0 * ratio) + 0.5 * bulk * (ratio - 1.0) ** 2)


def _angle(x):
    """Dihedral angle of hinges x (..., 4, 3) = (two opposite vertices, two edge vertices)."""
    x0, x1, x2, x3 = x.unbind(-2)
    unit = lambda v: v / v.norm(dim=-1, keepdim=True)
    n1, n2, edge = unit(torch.linalg.cross(x2 - x0, x3 - x0)), unit(torch.linalg.cross(x3 - x1, x2 - x1)), unit(x3 - x2)
    return torch.atan2((edge * torch.linalg.cross(n1, n2)).sum(-1), (n1 * n2).sum(-1))


def _hinge(x, weight, damping, start_angle):
    """Bending energy plus the Kelvin-Voigt dissipation potential on the angle change since the step's start."""
    angle = _angle(x)
    rate = angle - start_angle
    rate = torch.atan2(torch.sin(rate), torch.cos(rate))
    return 0.5 * weight * (angle * angle + damping * rate * rate)


def _contact(x, start, points, shift, normals, slip, load, radius, stiffness, friction, eps):
    """Body contact of vertices x (..., 3) against their frozen planes (..., shapes, 3): cubic penalty, plus the
    friction work at a given normal `load` (the engine's friction force is its gradient with the load held)."""
    x = x[..., None, :]
    penetration = (radius - ((x - points) * normals).sum(-1)).clamp_min(0.0)
    relative = x - start[..., None, :] - shift + slip
    tangent = relative - (relative * normals).sum(-1, keepdim=True) * normals
    distance = ((tangent * tangent).sum(-1) + 1e-40).sqrt()
    ratio = distance / eps
    work = torch.where(distance < eps, distance * ratio * (1.0 - ratio / 3.0), distance - eps / 3.0)
    return (stiffness * penetration ** 3 / (3.0 * radius) + friction * load * work).sum(-1)


class Mirror:
    """One time step's incremental potential in float64, from the engine's tensors after `Solver.prepare`:
    inertia, gravity, membrane, bending (+ bending damping), body contact and friction (with the stored slip).
    Friction is no potential (its normal load depends on x): `gradient` is the engine's force field, and energy
    and Hessian take the load as given (`load`, default: at x), as a Newton solver with lagged friction does."""

    def __init__(self, sim, state):
        model, energy = sim.model, sim.solver.base_energy
        cfg, material = model.config, model.material
        assert model.tets is None and energy.bending_state is None and material.damping == 0.0
        self.n, self.free = len(model.rest), ~model.pinned
        self.mass, self.gravity, self.h = model.vertex_mass.double(), cfg.gravity, energy.inertia_dt
        self.weight_unit = (self.mass * cfg.gravity)[self.free]  # a vertex's weight, the unit of residuals
        self.faces, self.dm, self.area = model.faces, model.dm_inverse.double(), model.face_area.double()
        self.mu, self.bulk = material.tri_ke, material.tri_ke + material.tri_ka
        self.hinges, self.weight = model.bending_indices, model.bending_weight.double()
        self.inertial, self.start = state.inertial.double(), state.positions.double()
        self.damping = material.bend_damping / cfg.dt
        self.start_angle = _angle(self.start[self.hinges])
        self.body = None
        if state.body_contact is not None:
            b = state.body_contact
            slip = energy.body_slip.double() if energy.body_slip is not None else torch.zeros_like(b.collision_points).double()
            self.body = (self.start, b.collision_points.double(), b.collision_displacement.double(),
                         b.collision_normals.double(), slip)
            self.contact = (cfg.body_contact_radius, cfg.body_contact_stiffness, material.friction,
                            cfg.friction_eps * cfg.dt)
        self.vertex_ids = torch.arange(self.n, device=DEV)[:, None]
        self._tri_hessian = torch.func.vmap(torch.func.hessian(_triangle), in_dims=(0, 0, 0, None, None))
        self._hinge_hessian = torch.func.vmap(torch.func.hessian(_hinge), in_dims=(0, 0, None, 0))
        self._contact_hessian = torch.func.vmap(torch.func.hessian(_contact),
                                                in_dims=(0, 0, 0, 0, 0, 0, 0, None, None, None, None))

    def load(self, x):
        """Normal load [N] of every (vertex, collider component) contact at x."""
        if self.body is None:
            return None
        radius, stiffness = self.contact[:2]
        _, points, _, normals, _ = self.body
        penetration = (radius - ((x[:, None] - points) * normals).sum(-1)).clamp_min(0.0)
        return stiffness * penetration * penetration / radius

    def terms(self, x, load=None):
        """(inertia, gravity, membrane, bending, contact + friction) energies at x (N, 3) float64."""
        offset = x - self.inertial
        contact = x.new_zeros(())
        if self.body is not None:
            contact = _contact(x, *self.body, self.load(x).detach() if load is None else load, *self.contact).sum()
        return torch.stack((
            0.5 * (self.mass[self.free, None] * offset[self.free] ** 2).sum() / self.h ** 2,
            self.gravity * (self.mass * x[:, 1]).sum(),
            _triangle(x[self.faces], self.dm, self.area, self.mu, self.bulk).sum(),
            _hinge(x[self.hinges], self.weight, self.damping, self.start_angle).sum(),
            contact))

    def energy(self, x, load=None):
        return self.terms(x, load).sum()

    def gradient(self, x, load=None):
        with torch.enable_grad():
            y = x.detach().requires_grad_()
            (g,) = torch.autograd.grad(self.energy(y, load), y)
        return g * self.free[:, None]

    def residual(self, x):
        """Mean over free vertices of |g_i| / (m_i gravity): the engine's score, in vertex weights."""
        return float((self.gradient(x)[self.free].norm(dim=1) / self.weight_unit).mean())

    def blocks(self, x, load=None):
        """Element Hessians: [(cells (E, k), blocks (E, 3k, 3k), term name)] for membrane, bending and contact."""
        out = [(self.faces, self._tri_hessian(x[self.faces], self.dm, self.area, self.mu, self.bulk), "membrane"),
               (self.hinges, self._hinge_hessian(x[self.hinges], self.weight, self.damping, self.start_angle), "bending")]
        if self.body is not None:
            load = self.load(x) if load is None else load
            out.append((self.vertex_ids, self._contact_hessian(x, *self.body, load, *self.contact)[:, None, :, None, :],
                        "contact"))
        return [(cells, b.flatten(1, 2).flatten(2), name) for cells, b, name in out]

    def hessian(self, x, load=None, project=False):
        """Dense (3N, 3N) Hessian at lagged load; pinned dofs are identity rows. `project`: element blocks made
        positive semi-definite (then the matrix is positive definite)."""
        H = torch.zeros(3 * self.n, 3 * self.n, dtype=torch.float64, device=DEV)
        for cells, block, _ in self.blocks(x, load):
            if project:
                values, vectors = torch.linalg.eigh(block)
                block = (vectors * values.clamp_min(0.0)[:, None, :]) @ vectors.mT
            dofs = (3 * cells[:, :, None] + torch.arange(3, device=DEV)).flatten(1)
            H.index_put_((dofs[:, :, None].expand_as(block), dofs[:, None, :].expand_as(block)), block, accumulate=True)
        H.diagonal().add_((self.mass / self.h ** 2).repeat_interleave(3))
        fixed = (~self.free).repeat_interleave(3)
        H[fixed] = 0.0
        H[:, fixed] = 0.0
        H.diagonal()[fixed] = 1.0
        return H

    def spd_hessian(self, x, load=None):
        """(H, Cholesky factor): the true Hessian if it is positive definite, else the projected one."""
        H = self.hessian(x, load)
        factor, info = torch.linalg.cholesky_ex(H)
        if int(info):
            H = self.hessian(x, load, project=True)
            factor = torch.linalg.cholesky(H)
        return H, factor

    def search(self, x, step, load, gradient):
        """Backtracking line search on the energy at lagged load; returns the step length taken. Near convergence
        the energy change drowns in its float64 rounding (1e-13 relative is allowed for), so the step is taken."""
        value, slope, scale = self.energy(x, load), float((gradient * step).sum()), 1.0
        allowed = value + 1e-13 * value.abs()
        while self.energy(x + scale * step, load) > allowed + 1e-4 * scale * slope and scale > 1e-8:
            scale *= 0.5
        return scale

    def newton(self, x, steps=100, tolerance=1e-9, trace=None):
        """Newton with line search and lagged friction from x, until a step is below `tolerance` [m] (else it
        raises). With `trace` (a list that gets every iterate) it just runs `steps` steps."""
        for _ in range(steps):
            load, g = self.load(x), self.gradient(x)
            _, factor = self.spd_hessian(x, load)
            step = -torch.cholesky_solve(g.reshape(-1, 1), factor).view(-1, 3)
            x = x + self.search(x, step, load, g) * step
            if trace is not None:
                trace.append(x)
            elif float(step.abs().max()) < tolerance:
                return x
        if trace is None:
            raise RuntimeError(f"mirror Newton did not converge: last step {float(step.abs().max()):.2e} m")
        return x

    def stiffness_ratio(self, x):
        """Largest eigenvalue of the Hessian relative to the inertia term M / h^2, 1 + (omega_max h)^2: the
        condition number of the step's problem (its smallest is ~1). Power iteration."""
        scale = (self.h ** 2 / self.mass).sqrt().repeat_interleave(3) * self.free.repeat_interleave(3)
        H = self.hessian(x)
        v = torch.ones(3 * self.n, dtype=torch.float64, device=DEV)
        for _ in range(200):
            w = scale * (H @ (scale * v))
            v = w / w.norm()
        return float(v @ (scale * (H @ (scale * v))))


# ------------------------------------------------------------------------------------------------ one step, opened

def open_step(sim, snap, K):
    """Restore `snap`, run BURN_IN steps at K iterations; returns (state, control) the next step starts from.
    `snap["kick"]` (set by `each_case` for the phase `kick`, on the rest state): that step starts with a bump
    of upward velocity, 0.5 m/s at the sheet's centre and 0.1 of its width wide: the first step after rest."""
    ev.restore(sim, snap)
    sim.solver.config = replace(sim.solver.config, iterations=K)
    sim.advance(BURN_IN)
    if snap["kick"]:
        rest = sim.model.rest
        distance = (rest - rest.mean(0)).norm(dim=1) / (rest.amax(0) - rest.amin(0)).max()
        sim.state.velocity[:, 1] += 0.5 * torch.exp(-0.5 * (distance / 0.1) ** 2) * ~sim.model.pinned
    return sim.state, next_control(sim)


def begin(sim, base, control):
    """A fresh copy of the step starting at `base`, prepared (start guess in `candidate`). Contacts are detected
    anew rather than carried over, so that every run of the step starts identically."""
    state = replace(base, history=base.history.clone(), collision_snapshot=None)
    sim.solver.prepare(state, control)
    return state


def shift(sim, state, control, displacement):
    """Move the candidate by `displacement` (float64), through pins and DAT like a network update."""
    solver = sim.solver
    state.candidate = solver._truncate(state, solver.constrain(state.candidate + displacement.float(), control)).detach()


def iterate(sim, state, control, K, rescale=None, correct=None, correct_once=False, log=None, seen=True):
    """K network iterations as in the eager `Solver.step`; returns the iterates (K + 1, N, 3) float64.
    `rescale(state, update, history) -> (update, history)` replaces the network's step. `correct(state)` returns
    a displacement applied before every network iteration (`correct_once`: before the first only), so the step
    ends with a network iteration; the network sees its own update plus the correction as its last update, or
    with `seen` off its own update only (networks trained on the solver we run read a last move of many step
    scales as "too far" and take their scale to the floor).
    `log`: a list that gets, per iteration, (log step scale per axis, rms of the network's update, rms of what
    DAT let through, the engine's float32 gradient)."""
    solver, xs = sim.solver, [state.candidate.double()]
    for k in range(K):
        if correct is not None and not (k and correct_once):
            shift(sim, state, control, correct(state))
            if k and seen:
                state.history = History(state.history.last_gradient, (state.candidate - before)[None],
                                        state.history.log_scale)
        inputs = solver.network_inputs(state, state.candidate.detach())
        update, history = solver.network_update(inputs)
        if rescale is not None:
            update, history = rescale(state, update, history)
        before = state.candidate
        solver.accept(state, solver.evaluate_update(state, control, update, history, compute_energy=False))
        if log is not None:
            log.append((history.log_scale.flatten().tolist(), float(update.square().mean().sqrt()),
                        float((state.candidate - before).square().mean().sqrt()), inputs["gradient"][0]))
        xs.append(state.candidate.double())
    return torch.stack(xs)


def check_mirror(sim, state, mirror):
    """Engine float32 gradient against the mirror at the start guess, mean |difference| in vertex weights: the
    float32 floor of the engine's gradient. A model mismatch (e.g. cloth self-contact) would be far above it."""
    engine = sim.solver.network_inputs(state, state.candidate)["gradient"][0].double()
    exact = mirror.gradient(state.candidate.double())
    floor = float(((engine - exact)[mirror.free].norm(dim=1) / mirror.weight_unit).mean())
    # In units of the membrane force of a 1 um edge error the floor measures ~0.006; allow 0.05.
    if floor > 0.05e-6 * mirror.mu / float(mirror.weight_unit.mean()):
        raise SelfContact(f"mirror and engine gradients differ by {floor:.2g} vertex weights")
    return floor


class SelfContact(Exception):
    """The step has forces the mirror does not model (folds of the cloth touching, which comes and goes in an
    impact): it cannot be measured against x*."""


# ------------------------------------------------------------------------------------------------ decompositions

class Modes:
    """Mass-orthonormal eigenvectors of the rest mesh's graph Laplacian, ordered from long to short wavelength,
    each assigned a wavelength by Weyl's law: mode j has wavelength sqrt(pi N / j) vertex spacings."""

    def __init__(self, model):
        n, mass = len(model.rest), model.vertex_mass.double()
        adjacency = torch.zeros(n, n, dtype=torch.float64, device=DEV)
        adjacency[model.edges[:, 0], model.edges[:, 1]] = 1.0
        adjacency = adjacency + adjacency.T
        self.adjacency = adjacency
        root = mass.rsqrt()
        laplacian = (torch.diag(adjacency.sum(1)) - adjacency) * root[:, None] * root[None, :]
        _, vectors = torch.linalg.eigh(laplacian)
        self.basis, self.mass = vectors * root[:, None], mass  # basis.T M basis = 1
        wavelength = (math.pi * n / torch.arange(n, device=DEV).clamp_min(1)).sqrt()
        self.band = torch.bucketize(-wavelength, torch.tensor([-32.0, -16.0, -8.0, -4.0], device=DEV)) + 1
        self.band[0] = 0

    def power(self, field, dual=False):
        """Per band, sum_i m_i |field_i|^2 of a displacement field (N, 3); `dual`: a force field, in the M^-1
        norm. The bands add up to the whole."""
        coefficients = self.basis.T @ (field if dual else field * self.mass[:, None])
        return torch.zeros(len(BANDS), dtype=torch.float64, device=DEV).index_add_(0, self.band, coefficients.square().sum(1))

    def hops(self, vertex):
        """Edge distance of every vertex from `vertex`."""
        distance = torch.full((len(self.mass),), -1, dtype=torch.long, device=DEV)
        frontier = torch.zeros(len(self.mass), dtype=torch.float64, device=DEV)
        frontier[vertex] = 1.0
        for d in range(len(self.mass)):
            new = (frontier > 0) & (distance < 0)
            if not bool(new.any()):
                break
            distance[new] = d
            frontier = self.adjacency @ new.double()
        return distance


def normals(model, x):
    tri = x[model.faces]
    face = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    out = torch.zeros_like(x)
    for corner in range(3):
        out.index_add_(0, model.faces[:, corner], face)
    return out / out.norm(dim=1, keepdim=True)


def rms_um(power, mass):
    return 1e6 * (power / mass.sum()).sqrt()


def anatomy_row(sim, mirror, modes, xs, star):
    """Residual, error and where the error is, for the last iterate of `xs` against the converged `star`."""
    model, free = sim.model, mirror.free
    x, error = xs[-1], (xs[-1] - star) * mirror.free[:, None]
    normal = normals(model, star)
    out_of_plane = (error * normal).sum(1, keepdim=True) * normal
    total, power_n = modes.power(error), modes.power(out_of_plane)
    row = {
        "res_start": mirror.residual(xs[0]), "res": mirror.residual(x),
        "err_start_um": float(rms_um(modes.power((xs[0] - star) * free[:, None]).sum(), modes.mass)),
        "err_um": float(rms_um(total.sum(), modes.mass)), "err_max_um": 1e6 * float(error.norm(dim=1).max()),
        "err_bands": (total / total.sum()).tolist(),
        "out_of_plane": float(power_n.sum() / total.sum()),
        "out_of_plane_bands": (power_n / total.sum()).tolist(),
        "res_bands": (lambda p: (p / p.sum()).tolist())(modes.power(mirror.gradient(x), dual=True)),
        "gap": float((mirror.energy(x, mirror.load(star)) - mirror.energy(star)) /
                     (mirror.energy(xs[0], mirror.load(star)) - mirror.energy(star))),
    }
    # Error energy 1/2 e^T H e by term, H at x*.
    flat = error.flatten()
    parts = {"inertia": float((mirror.mass[:, None] * error.square()).sum() / mirror.h ** 2)}
    for cells, block, name in mirror.blocks(star):
        local = error[cells].flatten(1)
        parts[name] = float(torch.einsum("ei,eij,ej->", local, block, local))
    whole = sum(parts.values())
    row["energy_terms"] = {name: value / whole for name, value in parts.items()}
    # Where: share of the error power in the 5 % of vertices with the largest error, and at vertices in contact.
    per_vertex = modes.mass * error.square().sum(1)
    top = per_vertex.topk(max(1, len(per_vertex) // 20)).values.sum()
    row["top5_share"] = float(top / per_vertex.sum())
    load = mirror.load(star)
    if load is not None:
        touching = load.sum(1) > 0
        row["contact_vertices"] = float(touching.double().mean())
        row["contact_share"] = float(per_vertex[touching].sum() / per_vertex.sum())
    if bool(model.pinned.any()):
        near = torch.stack([modes.hops(int(p)) for p in model.pinned.nonzero().flatten()]).amin(0) <= 4
        row["pin_vertices"] = float(near.double().mean())
        row["pin_share"] = float(per_vertex[near].sum() / per_vertex.sum())
    return row


# ------------------------------------------------------------------------------------------------ experiments

def cases(names, folds=False):
    """Selected cases; by default those the mirror models, with `folds` the drape's self-contact states.
    The phase `kick` is the rest state with a velocity bump on the measured step (`open_step`)."""
    for scene, times in TIMES.items():
        for ke in STIFFNESS:
            for phase in (*times, "kick"):
                name = f"{scene}-{ke}-{phase}"
                if (names is None or name.startswith(names)) and folds == (scene == "drape" and phase != "impact"):
                    yield name, scene, ke


def each_case(args, folds=False):
    """(name, eager simulation, snapshot, graph-Laplacian modes) per selected case; one simulation per scene and
    stiffness."""
    sim, key = None, None
    for name, scene, ke in cases(args.cases, folds):
        if key != (scene, ke):
            del sim
            ev.cleanup()
            sim, key = build(scene, ke, 15, True, args.weights), (scene, ke)
            modes = Modes(sim.model)
        snap = torch.load(OUT / "states" / f"{name.replace('kick', 'rest')}.pt", weights_only=True)
        yield name, sim, {**snap, "kick": name.endswith("kick")}, modes


def solve_step(sim, snap, K, iterations=None, log=None):
    """Burn in at K, run the next step for `iterations` (default K) network iterations, converge it.
    Returns (state before the step, control, mirror, iterates, x*, float32 floor of the engine's gradient),
    or None (with a note) if the step has cloth self-contact."""
    base, control = open_step(sim, snap, K)
    state = begin(sim, base, control)
    mirror = Mirror(sim, state)
    try:
        floor = check_mirror(sim, state, mirror)
        xs = iterate(sim, state, control, iterations or K, log=log)
        check_mirror(sim, state, mirror)
        star = mirror.newton(xs[-1])
    except (SelfContact, RuntimeError) as found:  # RuntimeError: no x*, a network that left the step far from it
        print(f"K={K}: step skipped, {found}", flush=True)
        return None
    return base, control, mirror, xs, star, floor


def error_um(mirror, modes, x, star):
    """Mass-weighted rms distance of the free vertices from x* [um], per band of `BANDS`."""
    return rms_um(modes.power((x - star) * mirror.free[:, None]), modes.mass)


def run_anatomy(args):
    rows = []
    for name, sim, snap, modes in each_case(args):
        for K in KS:
            if (solved := solve_step(sim, snap, K)) is None:
                continue
            base, control, mirror, xs, star, floor = solved
            row = {"case": name, "K": K, "float32_gradient_floor": floor, "stiffness_ratio": mirror.stiffness_ratio(star),
                   # the best a float32 position can do: residual of x* rounded to float32
                   "float32_position_floor": mirror.residual(star.float().double()),
                   "v_rms_mm_s": 1e3 * float(base.velocity[mirror.free].square().sum(1).mean().sqrt()),
                   "log_scale": base.history.log_scale.flatten().tolist(),
                   **anatomy_row(sim, mirror, modes, xs, star)}
            rows.append(row)
            bands = " ".join(f"{100 * b:3.0f}" for b in row["err_bands"])
            terms = " ".join(f"{k[:3]} {100 * v:3.0f}" for k, v in row["energy_terms"].items())
            print(f"{name:18s} K={K:2d} res {row['res_start']:9.3g} -> {row['res']:9.3g}  err {row['err_start_um']:8.2f}"
                  f" -> {row['err_um']:8.2f} um (max {row['err_max_um']:8.1f})  gap {row['gap']:8.2e}  bands% {bands}"
                  f"  normal {100 * row['out_of_plane']:3.0f}%  energy% {terms}  top5 {100 * row['top5_share']:3.0f}%"
                  f"  floors {row['float32_gradient_floor']:.2g} {row['float32_position_floor']:.2g}"
                  f"  stiffness ratio {row['stiffness_ratio']:.0f}", flush=True)
    return rows


def run_curves(args):
    """Residual and error per wavelength band after every iteration of one step (burn-in at K = 15), to 60."""
    rows, shown, spans = [], (0, 1, 2, 3, 5, 8, 10, 15, 20, 30, 45, 60), ((0, 5), (5, 15), (15, 30), (30, 60))
    for name, sim, snap, modes in each_case(args):
        log = []
        if (solved := solve_step(sim, snap, 15, iterations=60, log=log)) is None:
            continue
        _, _, mirror, xs, star, _ = solved
        bands = torch.stack([error_um(mirror, modes, x, star) for x in xs])
        total = bands.square().sum(1).sqrt()
        row = {"case": name, "res": [mirror.residual(x) for x in xs], "err_um": total.tolist(),
               "err_bands_um": bands.tolist(), "log_scale": [entry[0] for entry in log],
               # the residual's share per band, in the M^-1 norm
               "res_bands": [(lambda p: (p / p.sum()).tolist())(modes.power(mirror.gradient(x), dual=True)) for x in xs],
               "dat_passed": [entry[2] / entry[1] for entry in log],
               "float32_position_floor": mirror.residual(star.float().double()),
               # factor per iteration by which the error shrinks over each span of iterations: whole, then per band
               "rates": {f"{a}-{b}": ((torch.cat((total[None], bands.T))[:, b] / torch.cat((total[None], bands.T))[:, a])
                                      ** (1 / (b - a))).tolist() for a, b in spans}}
        rows.append(row)
        print(f"\n{name}: k | residual | error um | by band {' '.join(BANDS)} | log scale | DAT passed")
        for k in shown:
            scale = f"{sum(row['log_scale'][k - 1]) / 3:6.2f} {row['dat_passed'][k - 1]:5.2f}" if k else ""
            print(f"  {k:2d} {row['res'][k]:9.3g} {row['err_um'][k]:9.3f} | "
                  + " ".join(f"{b:8.3f}" for b in row["err_bands_um"][k]) + f" | {scale}")
        for span, rates in row["rates"].items():
            print(f"  rate {span:>5s}: {rates[0]:.3f} | " + " ".join(f"{r:8.3f}" for r in rates[1:]))
        print(f"  float32 position floor of the residual: {row['float32_position_floor']:.2g}", flush=True)
    return rows


def run_folds(args):
    """The drape once its folds touch (cloth self-contact, not in the mirror): the engine's float32 residual
    only, and how much of the network's update DAT lets through."""
    rows = []
    for name, sim, snap, modes in each_case(args, folds=True):
        free = ~sim.model.pinned
        unit = (sim.model.vertex_mass * sim.model.config.gravity)[free].double()
        score = lambda g: float((g[free].norm(dim=1) / unit).mean())
        for K in (*KS, 60):
            base, control = open_step(sim, snap, K)
            state, log = begin(sim, base, control), []
            pairs = [len(t) for t in state.collision_snapshot.contacts.tensors()]
            xs = iterate(sim, state, control, K, log=log)
            end = sim.solver.network_inputs(state, state.candidate)["gradient"][0].double()
            power = modes.power(end, dual=True)
            row = {"case": name, "K": K, "pairs": [pairs[0], pairs[2]], "res_start": score(log[0][3].double()),
                   "res": score(end), "res_bands": (power / power.sum()).tolist(),
                   "dat_passed": sum(entry[2] / entry[1] for entry in log) / K,
                   "log_scale": sum(log[-1][0]) / 3}
            # x* stand-in where the network itself converges: the same step after 240 iterations in all.
            far = iterate(sim, state, control, 240 - K)[-1]
            row["res_240"] = score(sim.solver.network_inputs(state, state.candidate)["gradient"][0].double())
            text = f"no reference: res {row['res_240']:.3g} at 240 iterations"
            if row["res_240"] < 0.05 * row["res"]:
                error = modes.power((xs[-1] - far) * free[:, None])
                row["err_um"], row["err_bands"] = float(rms_um(error.sum(), modes.mass)), (error / error.sum()).tolist()
                text = f"err {row['err_um']:7.2f} um  bands% " + " ".join(f"{100 * b:3.0f}" for b in row["err_bands"])
            rows.append(row)
            print(f"{name:18s} K={K:2d} pairs {pairs[0]:4d} vt {pairs[2]:4d} ee  res {row['res_start']:8.3g} -> "
                  f"{row['res']:8.3g}  res bands% " + " ".join(f"{100 * b:3.0f}" for b in row["res_bands"])
                  + f"  DAT passed {row['dat_passed']:.2f}  log scale {row['log_scale']:.1f}  {text}", flush=True)
    return rows


def run_reach(args):
    """How far a change travels per iteration, in mesh edges ("hops") from the changed vertex (the sheet's centre).
    net: one network evaluation with a 3 rms bump on one vertex's gradient: change of the direction output
         (update / the step scale of the same evaluation) by hop, and the change of the log step scale, which is
         global.
    step: the start guess of that vertex moved by 200 um: distance between the moved and the unmoved run after
         k iterations, by hop, next to the distance between two unmoved runs (the engine is not deterministic)."""
    rows = []
    for name, sim, snap, modes in each_case(args):
        base, control = open_step(sim, snap, 15)
        state = begin(sim, base, control)
        rest = sim.model.rest
        centre = int((rest - rest.mean(0)).norm(dim=1).argmin())
        hops = modes.hops(centre)
        by_hop = lambda change: [float(change[hops == d].max()) for d in range(6)] + [float(change[hops >= 6].max())]

        inputs = sim.solver.network_inputs(state, state.candidate)
        update, history = sim.solver.network_update(inputs)
        bumped = inputs["gradient"].clone()
        bumped[0, centre, 1] += 3 * bumped.square().mean().sqrt()
        changed, changed_history = sim.solver.network_update({**inputs, "gradient": bumped})
        direction = lambda u, h: u[0] / h.log_scale[0].exp()
        net = by_hop((direction(changed, changed_history) - direction(update, history)).norm(dim=1))
        scale = float((changed_history.log_scale - history.log_scale).mean())

        runs = []
        for moved in (0.0, 0.0, 2e-4):
            state = begin(sim, base, control)
            state.candidate = state.candidate.clone()
            state.candidate[centre, 1] += moved
            runs.append(iterate(sim, state, control, 8))
        step = {k: {"moved_um": by_hop(1e6 * (runs[2] - runs[0])[k].norm(dim=1)),
                    "noise_um": max(by_hop(1e6 * (runs[1] - runs[0])[k].norm(dim=1)))} for k in (1, 2, 3, 5, 8)}
        rows.append({"case": name, "hops_to_edge": int(hops.max()), "net_direction": net, "net_log_scale": scale,
                     "step": step})
        print(f"{name}: by hop 0 1 2 3 4 5 | largest beyond")
        print("  network, direction: " + " ".join(f"{v:7.2g}" for v in net[:6]) + f" | {net[6]:7.2g}"
              f"   log step scale {scale:+.3f}")
        for k, s in step.items():
            print(f"  {k} iterations [um]:  " + " ".join(f"{v:7.3g}" for v in s["moved_um"][:6])
                  + f" | {s['moved_um'][6]:7.3g}   noise {s['noise_um']:.2g}", flush=True)
    return rows


# ------------------------------------------------------------------------------------------------ oracles

def line_search(mirror, x, u):
    """The factor a > 0 that minimises the energy (friction load held at x) along x + a u: a scan over
    2^-6 .. 2^8, then golden section."""
    load = mirror.load(x)
    f = lambda a: float(mirror.energy(x + a * u, load))
    grid = [2.0 ** j for j in range(-6, 9)]
    values = [f(a) for a in grid]
    best = min(range(len(grid)), key=values.__getitem__)
    lo, hi = grid[max(best - 1, 0)], grid[min(best + 1, len(grid) - 1)]
    ratio = (math.sqrt(5) - 1) / 2
    a, b = hi - ratio * (hi - lo), lo + ratio * (hi - lo)
    fa, fb = f(a), f(b)
    for _ in range(20):
        if fa < fb:
            hi, b, fb = b, a, fa
            a = hi - ratio * (hi - lo)
            fa = f(a)
        else:
            lo, a, fa = a, b, fb
            b = lo + ratio * (hi - lo)
            fb = f(b)
    return 0.5 * (lo + hi)


def axis_search(mirror, x, u, start):
    """Per-axis factors c (3,) minimising the energy along x + c * u (the network's step scale is per axis):
    Newton in that subspace from c = start, curvature by differences of the gradient."""
    load = mirror.load(x)
    c = torch.full((3,), start, dtype=torch.float64, device=DEV)
    value, eps = mirror.energy(x + c * u, load), 1e-3 * start
    for _ in range(8):
        g = mirror.gradient(x + c * u, load)
        curvature = torch.stack([((mirror.gradient(x + (c + eps * axis) * u, load) - g) * u).sum(0) / eps
                                 for axis in torch.eye(3, dtype=torch.float64, device=DEV)])
        values, vectors = torch.linalg.eigh(0.5 * (curvature + curvature.T))
        step = -(vectors / values.clamp_min(1e-3 * values.abs().max())) @ (vectors.T @ (g * u).sum(0))
        length = 1.0
        while mirror.energy(x + (c + length * step) * u, load) > value and length > 1e-4:
            length *= 0.5
        if length <= 1e-4:
            break
        c = c + length * step
        value = mirror.energy(x + c * u, load)
    return c.clamp_min(1e-3 * start)


def exact_scale(mirror, per_axis, feed_back):
    """`rescale` for `iterate`: the network's update times the energy-minimising factor (one, or one per axis).
    `feed_back`: the network's step-scale state takes the factor too; else the network keeps its own scale."""
    def rescale(state, update, history):
        x, u = state.candidate.double(), update[0].double() * mirror.free[:, None]
        factor = line_search(mirror, x, u)
        factor = axis_search(mirror, x, u, factor) if per_axis else torch.full((3,), factor, device=DEV)
        factor = factor.float()
        scale = history.log_scale + factor.log() if feed_back else history.log_scale
        return update * factor, History(history.last_gradient, history.last_update, scale)
    return rescale


def prolongation(model, factor):
    """(N, coarse nodes) bilinear interpolation from a regular grid of `factor` vertex spacings laid over the
    rest sheet. Pinned vertices get no correction."""
    rest = model.rest.double()
    axes = (rest.amax(0) - rest.amin(0)).argsort()[1:]  # the plane of the flat rest sheet
    uv = rest[:, axes] - rest[:, axes].amin(0)
    spacing = factor * math.sqrt(float(model.face_area.sum()) / len(rest))
    cells = (uv.amax(0) / spacing).ceil()
    t = uv / uv.amax(0) * cells
    corner = torch.minimum(t.floor(), cells - 1)
    f, corner, width = t - corner, corner.long(), int(cells[1]) + 1
    P = torch.zeros(len(rest), (int(cells[0]) + 1) * width, dtype=torch.float64, device=DEV)
    rows = torch.arange(len(rest), device=DEV)
    for du in (0, 1):
        for dv in (0, 1):
            weight = (f[:, 0] if du else 1 - f[:, 0]) * (f[:, 1] if dv else 1 - f[:, 1])
            P[rows, (corner[:, 0] + du) * width + corner[:, 1] + dv] += weight
    P[model.pinned] = 0.0
    return P[:, P.sum(0) > 0]


def block_jacobi(H):
    """r -> D^-1 r with D the 3x3 diagonal blocks of H (one per vertex); works on a vector or on columns."""
    dofs = torch.arange(len(H), device=DEV).view(-1, 3)
    inverse = torch.linalg.inv(H[dofs[:, :, None], dofs[:, None, :]])
    return lambda r: (inverse @ r.view(len(dofs), 3, -1)).view(r.shape)


def coarse_space(sim, factor, smooth=True):
    """H -> P (3N, 3 coarse nodes): three displacement dofs per node of `prolongation`. `smooth`: the bilinear
    interpolation after one damped block-Jacobi sweep with H (as in smoothed aggregation), which takes the kinks
    out of it; they cost membrane residual on stiff cloth."""
    bilinear = torch.kron(prolongation(sim.model, factor), torch.eye(3, dtype=torch.float64, device=DEV))
    return lambda H: bilinear - 2 / 3 * block_jacobi(H)(H @ bilinear) if smooth else bilinear


def coarse_correction(sim, mirror, factor, smooth=True):
    """`correct` for `iterate`: the Galerkin coarse-grid Newton step, P (P^T H P)^-1 P^T (-g), with H the
    projected Hessian at the current iterate, backtracked on the energy."""
    space = coarse_space(sim, factor, smooth)

    def correct(state):
        x = state.candidate.double()
        load, g = mirror.load(x), mirror.gradient(x)
        H = mirror.hessian(x, load, project=True)
        P = space(H)
        step = (P @ torch.linalg.solve(P.T @ H @ P, -(P.T @ g.flatten()))).view(-1, 3)
        return mirror.search(x, step, load, g) * step

    return correct


def pcg(mirror, x, counts, space=None):
    """Preconditioned CG on the Newton system at x. Returns {k: x + the step after k CG iterations, backtracked
    on the energy} for k in `counts`: one linearisation and k Hessian products. Preconditioner: block Jacobi
    (3x3 per vertex), plus, with `space` (from `coarse_space`), the coarse solve P (P^T H P)^-1 P^T (additive
    two-level)."""
    load, g = mirror.load(x), mirror.gradient(x)
    H, _ = mirror.spd_hessian(x, load)
    precondition = block_jacobi(H)
    if space is not None:
        P, jacobi = space(H), precondition
        factor = torch.linalg.cholesky(P.T @ H @ P)
        precondition = lambda r: jacobi(r) + P @ torch.cholesky_solve((P.T @ r)[:, None], factor)[:, 0]
    r = -g.flatten()
    z = precondition(r)
    p, d, out = z.clone(), torch.zeros_like(r), {}
    for k in range(1, max(counts) + 1):
        Hp, rz = H @ p, r @ z
        alpha = rz / (p @ Hp)
        d, r = d + alpha * p, r - alpha * Hp
        z = precondition(r)
        p = z + (r @ z) / rz * p
        if k in counts:
            step = d.view(-1, 3)
            out[k] = x + mirror.search(x, step, load, g) * step
    return out


def run_oracles(args):
    """At equal K from the same state and network history: what does the step gain if one ingredient is ideal?
    Every entry is (residual [vertex weights], rms error against x* [um])."""
    rows = []
    for name, sim, snap, modes in each_case(args):
        for K in (5, 8, 15):
            if (solved := solve_step(sim, snap, K, iterations=30)) is None:
                continue
            base, control, mirror, xs, star, _ = solved
            score = lambda x: (mirror.residual(x), float(error_um(mirror, modes, x, star).square().sum().sqrt()))

            def network(start=None, **how):
                state = begin(sim, base, control)
                if start is not None:
                    walk(sim.solver, state, start.float())
                return iterate(sim, state, control, K, **how)

            # Coarse grids of 2, 4, 8 vertex spacings, and one cell for the whole sheet (4 nodes: 64 > its width).
            coarse = {factor: coarse_correction(sim, mirror, factor) for factor in (2, 4, 8, 64)}
            row = {"case": name, "K": K, "start": score(xs[0]), "inertial": score(mirror.inertial),
                   "net": score(xs[K]), "net15": score(xs[15]), "net30": score(xs[30]),
                   "coarse_nodes": {factor: prolongation(sim.model, factor).shape[1] for factor in coarse},
                   # exact line search on the network's update: one factor, the same fed back to the network's
                   # scale state, a factor per axis (fed back)
                   "ls": score(network(rescale=exact_scale(mirror, False, False))[-1]),
                   "ls_fb": score(network(rescale=exact_scale(mirror, False, True))[-1]),
                   "ls3_fb": score(network(rescale=exact_scale(mirror, True, True))[-1])}
            for factor, correct in coarse.items():
                row[f"coarse{factor}"] = score(network(correct=correct)[-1])  # before every network iteration
            row["coarse4_first"] = score(network(correct=coarse[4], correct_once=True)[-1])
            row["coarse4_bilinear"] = score(network(correct=coarse_correction(sim, mirror, 4, smooth=False))[-1])
            trace = []
            mirror.newton(xs[0], steps=8, trace=trace)
            row["newton"] = [score(x) for x in trace]
            row["newton_vs_star_um"] = 1e6 * float((trace[-1] - star).abs().max())
            row["pcg"] = {k: score(x) for k, x in pcg(mirror, xs[0], (5, 8, 15, 30)).items()}
            for factor in (2, 4):
                two_level = pcg(mirror, xs[0], (5, 8, 15, 30), coarse_space(sim, factor))
                row[f"pcg_coarse{factor}"] = {k: score(x) for k, x in two_level.items()}
            # Start guesses: constant acceleration in all three axes (the engine's: vertical only, clamped), and x*.
            extrapolated = mirror.inertial + sim.dt * (base.velocity - base.previous_velocity).double() * mirror.free[:, None]
            for label, start in (("extrapolated", extrapolated), ("star", star)):
                ys = network(start=start)
                row[f"start_{label}"] = [score(ys[0]), score(ys[-1])]
            reach = lambda key: next((n + 1 for n, s in enumerate(row["newton"]) if s[0] <= row[key][0]), None)
            row["newton_steps_to"] = {"net15": reach("net15"), "net30": reach("net30")}
            rows.append(row)
            cell = lambda s: f"{s[0]:.3g}/{s[1]:.3g}"
            print(f"{name} K={K}, residual / error um: start {cell(row['start'])}, network {cell(row['net'])}"
                  f" (15 its {cell(row['net15'])}, 30 its {cell(row['net30'])})\n"
                  f"  line search {cell(row['ls'])}, fed back {cell(row['ls_fb'])}, per axis {cell(row['ls3_fb'])}\n"
                  f"  coarse 4h every iteration {cell(row['coarse4'])}, first only {cell(row['coarse4_first'])},"
                  f" bilinear {cell(row['coarse4_bilinear'])}; every iteration 2h {cell(row['coarse2'])}, 8h {cell(row['coarse8'])},"
                  f" one cell {cell(row['coarse64'])}\n"
                  f"  PCG {K} its: Jacobi {cell(row['pcg'][K])}, + coarse 4h {cell(row['pcg_coarse4'][K])},"
                  f" + coarse 2h {cell(row['pcg_coarse2'][K])};"
                  f" Newton steps 1.. " + " ".join(cell(s) for s in row["newton"][:4])
                  + f"; to the network's residual at 15 / 30 its: {row['newton_steps_to']['net15']} / "
                  f"{row['newton_steps_to']['net30']} steps; after 8 it is within {row['newton_vs_star_um']:.2g} um of x*\n"
                  f"  start extrapolated {cell(row['start_extrapolated'][0])} -> {cell(row['start_extrapolated'][1])},"
                  f" start at x* -> {cell(row['start_star'][1])}", flush=True)
    return rows


def levels_of(label):
    """"T4+R16" -> [("T", 4), ("R", 16)]: coarse levels. T / R: bilinear nodes that many h apart which move / move
    and turn (`coarse_basis`). N: the network's own coarse level of that number (`network_basis`)."""
    return [(level[0], int(level[1:])) for level in label.split("+")]


def network_basis(sim, level):
    """(3N, 3m): what a network coarse level can add to the vertices, a move per node. `level` 1: the two-level
    network's (`CoarseLevel`: nodes 4 edges apart, a node's value to its vertices, two neighbor means); 2: of a
    level on top of it built the same way (clusters of the first level's nodes, ~16 edges; the third level that
    was tried, CODE.md), its values passed down through the first."""
    from nedo.nn.network import MeshGraph, clusters
    model, nodes = sim.model, len(sim.model.rest)
    loops = torch.arange(nodes, device=DEV).expand(2, -1)
    edges, graphs = torch.cat((model.edges.T, model.edges.T.flip(0), loops), dim=1), []
    for _ in range(level):
        graph = MeshGraph.build(edges, nodes)
        owner, edges = clusters(edges, nodes, 4)
        nodes = int(owner.max()) + 1
        graphs.append((graph, owner))
    P = torch.eye(nodes, dtype=torch.float64, device=DEV)
    for graph, owner in reversed(graphs):
        P = graph.neighbor_mean(graph.neighbor_mean(P[owner]))
    P[model.pinned] = 0.0
    return torch.kron(P, torch.eye(3, dtype=torch.float64, device=DEV))


def rigid_basis(model, x):
    """(3N, k <= 6): the rigid motions of the whole mesh at x (moves, turns about the centre of mass) that leave
    the pinned vertices where they are (two pins: the turn about the line through them)."""
    eye = torch.eye(3, dtype=torch.float64, device=DEV)
    mass = model.vertex_mass.double()
    arm = x - (mass[:, None] * x).sum(0) / mass.sum()
    turns = torch.linalg.cross(eye[None].expand(len(x), 3, 3), arm[:, None, :].expand(-1, 3, -1))  # (N, axis, xyz)
    modes = torch.cat((eye[None].expand(len(x), 3, 3), turns), dim=1).mT  # (N, xyz, 6)
    held = modes[model.pinned].reshape(-1, 6)
    if len(held):
        _, values, vectors = torch.linalg.svd(held)
        modes = modes @ vectors[int((values > 1e-9 * values.max()).sum()):].T
    return modes.reshape(3 * len(x), -1)


def coarse_steps(sim, mirror, levels, x, blocks=False):
    """A `CoarseStep` per level of `levels`, with the Hessian and the bases at x. `blocks`: T and R levels without
    coupling between nodes. Besides `levels_of`'s kinds: G, the mesh's rigid motions (`rigid_basis`), and M, the
    same with the mass matrix over dt^2 in place of the Hessian (a rigid motion costs no elastic energy): the
    step's net force and torque moving the mesh as a rigid body, which needs no Hessian."""
    H = mirror.hessian(x, mirror.load(x), project=True)
    steps = []
    for kind, number in levels:
        if kind == "N":
            P = network_basis(sim, number)
            steps.append(CoarseStep.of(P, P.T @ H @ P))
        elif kind in "GM":
            P = rigid_basis(sim.model, x)
            inertia = (mirror.mass / mirror.h ** 2).repeat_interleave(3)[:, None]
            steps.append(CoarseStep.of(P, P.T @ H @ P if kind == "G" else P.T @ (inertia * P)))
        else:
            steps.append(CoarseStep(sim, H, x, number, kind == "R", blocks))
    return steps


def galerkin(sim, mirror, levels, steps=None):
    """`correct` for `iterate`: exact Galerkin corrections on `levels`, one after the other, each from the
    gradient where the one before left the cloth. Hessian and bases at the current iterate, or the given `steps`
    (`coarse_steps` at a step's start guess, or of an earlier step)."""
    def correct(state):
        x = moved = state.candidate.double()
        for step in steps or coarse_steps(sim, mirror, levels, x):
            moved = moved + step(mirror, moved)
        return moved - x

    return correct


def run_loop(args):
    """Closed loop, motion cases: an oracle kept on for BURN_IN + 1 consecutive steps from the saved state, so
    that what it gains feeds the next step's start as in a rollout (`oracles` changes one step only, after a
    burn-in with the plain network). Per variant: the residual of every step, and the last step's error.
    Variants: plain, coarse4, extrapolated, both, or levels as `levels_of` reads them (T16, T4+T16, R16)."""
    variants = {"plain": (None, False), "coarse4": ("T4", False), "extrapolated": (None, True), "both": ("T4", True)}
    variants = {label: variants.get(label, (label, False)) for label in args.variants}
    rows = []
    for name, sim, snap, modes in each_case(args):
        if name.endswith(("rest", "kick")):
            continue
        free = ~sim.model.pinned[:, None]
        for K in args.ks:
            row = {"case": name, "K": K}
            for label, (levels, extrapolate) in variants.items():
                ev.restore(sim, snap)
                sim.solver.config = replace(sim.solver.config, iterations=K)
                residuals = []
                try:
                    for _ in range(BURN_IN + 1):
                        state, control = sim.state, next_control(sim)
                        acceleration = state.velocity - state.previous_velocity
                        sim.solver.prepare(state, control)
                        mirror = Mirror(sim, state)
                        check_mirror(sim, state, mirror)
                        if extrapolate:
                            walk(sim.solver, state, state.inertial + sim.dt * acceleration * free)
                        correct = galerkin(sim, mirror, levels_of(levels)) if levels else None
                        xs = iterate(sim, state, control, K, correct=correct, seen=not args.unseen)
                        check_mirror(sim, state, mirror)
                        residuals.append(mirror.residual(xs[-1]))
                        sim.solver.finish(state)
                        sim.body = sim._scheduled_body = control.body_next
                    star = mirror.newton(xs[-1])
                except (SelfContact, RuntimeError) as found:  # RuntimeError: no x* for the last step
                    print(f"{name} K={K} {label}: skipped at step {len(residuals) + 1}, {found}", flush=True)
                    continue
                error = lambda x: float(error_um(mirror, modes, x, star).square().sum().sqrt())
                row[label] = {"res": residuals, "err_start_um": error(xs[0]), "err_um": error(xs[-1])}
            rows.append(row)
            print(f"{name} K={K}, last step residual / start error -> error um: " + ", ".join(
                f"{label} {v['res'][-1]:.3g} / {v['err_start_um']:.3g} -> {v['err_um']:.3g}"
                for label, v in row.items() if label in variants), flush=True)
    return rows


# ------------------------------------------------------------------------------------------------ one coarse step

def elastic_hessian(mirror, x):
    """Projected Hessian of inertia, membrane and bending at x, without contact (for the rest shape)."""
    body, mirror.body = mirror.body, None
    try:
        return mirror.hessian(x, project=True)
    finally:
        mirror.body = body


def coarse_basis(sim, factor, x, rotations):
    """(3N, 3m) or, with `rotations`, (3N, 6m): per node of `prolongation` (bilinear weights w, a partition of
    unity) a move, w_ic e_a, and a turn about the node's centre c (w-weighted mean of x), w_ic e_a x (x_i - c),
    the turn scaled by 1 / (node spacing). Columns are grouped per node: node(j) = j // 3 (moves) then (turns)."""
    w = prolongation(sim.model, factor)
    eye = torch.eye(3, dtype=torch.float64, device=DEV)
    moves = torch.kron(w, eye)
    if not rotations:
        return moves
    centre = (w.T @ x) / w.sum(0)[:, None]
    arm = (x[:, None, :] - centre[None]) / (factor * math.sqrt(float(sim.model.face_area.sum()) / len(x)))
    turns = torch.linalg.cross(eye[None, None, :, :].expand(len(x), len(centre), 3, 3),
                               arm[:, :, None, :].expand(-1, -1, 3, -1))  # (N, m, axis, xyz)
    turns = (w[:, :, None, None] * turns).permute(0, 3, 1, 2).reshape(3 * len(x), 3 * len(centre))
    return torch.cat((moves, turns), dim=1)


class CoarseStep:
    """One Galerkin coarse correction d = P A^-1 P^T (-g) with A = P^T H P, from a Hessian H at some x (current,
    lagged, rest) and the basis P built there (smoothed once with block Jacobi on that H, unless `smooth` is off).
    `blocks`: A kept only within each node (no coupling between nodes; per-cluster solves). Or from a given
    (P, A): `CoarseStep.of`."""

    def __init__(self, sim, H, x, factor, rotations, blocks=False, smooth=True):
        P = coarse_basis(sim, factor, x, rotations)
        P = P - 2 / 3 * block_jacobi(H)(H @ P) if smooth else P
        A = P.T @ H @ P
        if blocks:
            node = torch.arange(A.shape[0], device=DEV) // 3 % (A.shape[0] // (6 if rotations else 3))
            A = A * (node[:, None] == node[None, :])
        self._set(P, A)

    @classmethod
    def of(cls, P, A):
        step = cls.__new__(cls)
        step._set(P, A)
        return step

    def _set(self, P, A):
        self.P, self.A = P, A
        values, vectors = torch.linalg.eigh(0.5 * (A + A.T))
        keep = values > 1e-12 * values.max()  # a turn of a node with all its vertices in one line is no dof
        self.inverse = (vectors[:, keep] / values[keep]) @ vectors[:, keep].T
        self.unknowns = int(keep.sum())

    searched = True  # off: the correction is taken whole, without the backtracking on the energy

    def __call__(self, mirror, x):
        load, g = mirror.load(x), mirror.gradient(x)
        step = (self.P @ (self.inverse @ (self.P.T @ -g.flatten()))).view(-1, 3)
        return mirror.search(x, step, load, g) * step if self.searched else step


def element_adjacency(n, cells):
    """(N, N) sparse float: 1 where two vertices share a cell (triangle, hinge), and on the diagonal: what the
    Hessian couples (without cloth self-contact)."""
    rows, cols = [], []
    for cell in cells:
        k = cell.shape[1]
        rows.append(cell[:, :, None].expand(-1, k, k).flatten())
        cols.append(cell[:, None, :].expand(-1, k, k).flatten())
    diagonal = torch.arange(n, device=DEV)
    index = torch.stack((torch.cat((*rows, diagonal)), torch.cat((*cols, diagonal))))
    return torch.sparse_coo_tensor(index, torch.ones(index.shape[1], device=DEV), (n, n)).coalesce()


def probe_colours(support, adjacency):
    """`support` (N, m) bool: the vertices of each coarse node's basis functions. Greedy colouring of the nodes so
    that no node meets (through the Hessian's reach, `adjacency`) two nodes of one colour: then H applied to the sum
    of one colour's basis columns of one dof separates into its nodes, and one gradient difference per colour and
    dof gives every coarse entry. Returns (colour (m,), interact (m, m) bool)."""
    S = support.float()
    interact = (S.T @ torch.sparse.mm(adjacency, S)) > 0
    two = ((interact.float() @ interact.float()) > 0).tolist()
    colour = [-1] * len(two)
    for j, row in enumerate(two):
        used = {colour[i] for i, near in enumerate(row) if near}
        colour[j] = next(c for c in range(len(two)) if c not in used)
    return torch.tensor(colour, device=DEV), interact


def engine_gradient(sim, state, x):
    """The engine's float32 gradient at x (N, 3) for the prepared step, as the network sees it (float64 copy)."""
    return sim.solver.network_inputs(state, x.float().contiguous())["gradient"][0].double()


def probed_step(sim, state, x, factor, rotations, eps, adjacency, smooth=None):
    """A CoarseStep whose A = P^T H P comes from finite differences of the engine's float32 gradient along the
    bilinear basis P at x, (g(x + eps u) - g(x)) / eps, u = the sum of one colour's columns of one dof
    (`probe_colours`); no Hessian. `smooth`: a Hessian H to smooth P with first (then P's supports are wider; the
    test of whether smoothing matters, not an engine option). Returns (step, gradient evaluations)."""
    P = coarse_basis(sim, factor, x, rotations)
    if smooth is not None:
        P = P - 2 / 3 * block_jacobi(smooth)(smooth @ P)
    n, columns = len(x), P.shape[1]
    dofs = 6 if rotations else 3
    nodes = columns // dofs
    node = torch.arange(columns, device=DEV) // 3 % nodes  # node of each column
    dof = torch.arange(columns, device=DEV) % 3 + 3 * (torch.arange(columns, device=DEV) >= 3 * nodes)
    reach = P.view(n, 3, columns).abs().sum(1) > 0
    support = torch.zeros(n, nodes, device=DEV).index_add_(1, node, reach.float()) > 0
    colour, interact = probe_colours(support, adjacency)
    partner = torch.full((nodes, int(colour.max()) + 1), -1, dtype=torch.long, device=DEV)
    i, j = interact.nonzero().unbind(1)
    partner[i, colour[j]] = j
    column_of = torch.full((nodes, dofs), -1, dtype=torch.long, device=DEV)
    column_of[node, dof] = torch.arange(columns, device=DEV)
    g0 = engine_gradient(sim, state, x)
    A = torch.zeros(columns, columns, dtype=torch.float64, device=DEV)
    for c in range(partner.shape[1]):
        for a in range(dofs):
            u = P[:, column_of[colour == c, a]].sum(1).view(n, 3)
            response = (engine_gradient(sim, state, x + eps * u) - g0).flatten() / eps
            target = partner[node, c]
            rows = (target >= 0).nonzero().flatten()
            A[rows, column_of[target[rows], a]] = P[:, rows].T @ response
    engine_gradient(sim, state, x)  # the barrier's load (`release_held`) back to that at x
    return CoarseStep.of(P, A), partner.shape[1] * dofs


PROBE_EPS = 1e-4  # [m] probe step of `probed_step` in `once` (--probe-eps)
# variant: (spacing, rotations, Hessian: current | lagged | lag5 | rest | bilinear (current, P not smoothed) |
# probe (bilinear, A probed from the engine's gradient) | probe5 (the same, rebuilt every 5th step), blocks);
# "plain" and "every4" (the `oracles` correction before every iteration) apart.
ONCE = {f"{'R' if r else 'T'}{f}{'' if h == 'current' else '-' + h}{'-blocks' if b else ''}": (f, r, h, b)
        for h in ("current", "lagged", "lag5", "rest", "bilinear", "probe", "probe5") for f in (4, 8, 16)
        for r in (False, True) for b in (False, True)}


def run_once(args):
    """Closed loop as `loop` (BURN_IN + 1 steps from the saved state, motion cases): ONE coarse correction per step,
    before the network's first iteration, against plain and the correction before every iteration (`every4`).
    Variants (--variants): T|R (moves only | moves and turns) x spacing 4 | 8 | 16 h, with -lagged (A and P from
    the previous step's start), -lag5 (rebuilt every 5th step), -rest (from the rest shape, without contact: fixed
    for the run), -blocks (A without coupling between nodes). Per variant: every step's residual, the last step's
    error against its x*, unknowns."""
    rows = []
    for name, sim, snap, modes in each_case(args):
        if name.endswith(("rest", "kick")):
            continue
        rest = sim.model.rest.double()
        adjacency = element_adjacency(len(rest), (sim.model.faces, sim.model.bending_indices))
        for K in args.ks:
            row = {"case": name, "K": K}
            for label in args.variants:
                ev.restore(sim, snap)
                sim.solver.config = replace(sim.solver.config, iterations=K)
                residuals, previous, fixed, unknowns, probes = [], None, None, None, None
                try:
                    for _ in range(BURN_IN + 1):
                        state, control = sim.state, next_control(sim)
                        sim.solver.prepare(state, control)
                        mirror = Mirror(sim, state)
                        check_mirror(sim, state, mirror)
                        correct, once = None, True
                        if label == "every4":
                            correct, once = coarse_correction(sim, mirror, 4), False
                        elif label != "plain":
                            factor, rotations, source, blocks = ONCE[label]
                            x0 = state.candidate.double()
                            if source == "rest":
                                if fixed is None:
                                    fixed = CoarseStep(sim, elastic_hessian(mirror, rest), rest, factor, rotations, blocks)
                                step = fixed
                            elif source in ("lag5", "probe5") and previous is not None and len(residuals) % 5:
                                step = previous
                            else:
                                if source.startswith("probe"):
                                    now, probes = probed_step(sim, state, x0, factor, rotations, PROBE_EPS, adjacency)
                                else:
                                    now = CoarseStep(sim, mirror.hessian(x0, mirror.load(x0), project=True), x0,
                                                     factor, rotations, blocks, smooth=source != "bilinear")
                                step = previous if source == "lagged" and previous is not None else now
                                previous = now
                            unknowns = step.unknowns
                            correct = lambda state, step=step, mirror=mirror: step(mirror, state.candidate.double())
                        xs = iterate(sim, state, control, K, correct=correct, correct_once=once)
                        check_mirror(sim, state, mirror)
                        residuals.append(mirror.residual(xs[-1]))
                        sim.solver.finish(state)
                        sim.body = sim._scheduled_body = control.body_next
                    star = mirror.newton(xs[-1])
                except (SelfContact, RuntimeError) as found:
                    print(f"{name} K={K} {label}: skipped at step {len(residuals) + 1}, {found}", flush=True)
                    continue
                error = lambda x: float(error_um(mirror, modes, x, star).square().sum().sqrt())
                row[label] = {"res": residuals, "err_start_um": error(xs[0]), "err_um": error(xs[-1]),
                              "unknowns": unknowns, "probes": probes}
            rows.append(row)
            print(f"{name} K={K}, last step residual ; error um: " + ", ".join(
                f"{label} {v['res'][-1]:.3g} ; {v['err_um']:.3g}" for label, v in row.items()
                if isinstance(v, dict)), flush=True)
    return rows


def run_rollout(args):
    """What a viewer would see if coarse levels were exact: the stiff-fabric swing of `bench/stiff_scenes.py`
    (41 x 41 sheet hung from two corners, released flat) run for --seconds at K iterations with the Galerkin
    corrections of `levels_of(variant)` before every network iteration (Hessian and bases from each step's start
    guess), or `plain`. Variant suffixes: -once (before the step's first iteration only), -lagN (Hessian and bases
    rebuilt every Nth step), -blocks (no coupling between nodes), -raw (corrections taken whole, no backtracking
    on the energy: what an engine without a line search would do). Per run its period, return heights, sway and
    energy rises
    (`stiff_scenes.swing_metrics`: compare with the K = 240 reference of out/eval/stiffer-report.md) and the
    largest edge stretch."""
    import numpy as np
    import stiff_scenes as S
    rows = []
    for ke in STIFFNESS:
        for K in args.ks:
            for label in args.variants:
                plan, cfg, built = load_plan_and_scene(
                    ROOT / "examples/configs/jelly.yaml", DEV,
                    [*S.overrides("swing", ke, K), f"scene.duration={args.seconds}", "solver.cuda_graph=false"])
                sim = Simulation(plan, cfg, built, args.weights)
                mass, frames, started = sim.model.vertex_mass.double(), [], time.monotonic()
                levels, *options = label.split("-")
                lag = next((int(option[3:]) for option in options if option.startswith("lag")), 1)
                for _ in range(round(args.seconds / sim.dt)):
                    state, control = sim.state, next_control(sim)
                    sim.solver.prepare(state, control)
                    mirror, correct = Mirror(sim, state), None
                    if label != "plain":
                        if state.frame % lag == 0:
                            steps = coarse_steps(sim, mirror, levels_of(levels), state.candidate.double(),
                                                 "blocks" in options)
                            for step in steps:
                                step.searched = "raw" not in options
                        correct = galerkin(sim, mirror, None, steps)
                    iterate(sim, state, control, K, correct=correct, correct_once="once" in options,
                            seen=not args.unseen)
                    sim.solver.finish(state)
                    sim.body = sim._scheduled_body = control.body_next
                    if state.frame % plan["save_stride"] == 0:
                        x, v = state.positions.double(), state.velocity.double()
                        terms = mirror.terms(x)
                        ratio = sim.model.edge_ratios(state.positions)
                        frames.append({"t": state.frame * sim.dt, "ke": 0.5 * float((mass * v.square().sum(1)).sum()),
                                       "pe": float(terms[1:].sum()), "gravity": float(terms[1]),
                                       "com": ((mass[:, None] * x).sum(0) / mass.sum()).tolist(),
                                       "ymin": float(x[:, 1].min()), "ymax": float(x[:, 1].max()),
                                       "s99": float(ratio.quantile(0.99)), "smax": float(ratio.max())})
                        if not math.isfinite(frames[-1]["ke"]):
                            break
                f = {key: np.array([frame[key] for frame in frames]) for key in frames[0]}
                rise, rises = S.energy_rises(f, "swing", abs(float(f["gravity"][0])))
                row = {"ke": ke, "K": K, "variant": label, "steps": sim.state.frame, **S.swing_metrics(f),
                       "E_rise": rise, "E_rises": rises, "s99": float(f["s99"].max()), "smax": float(f["smax"].max()),
                       "seconds": time.monotonic() - started}
                rows.append(row)
                print(f"swing tri_ke {ke} K={K} {label}: period {row['period']:.3f} s, return {row['return1']:.2f} / "
                      f"{row['return3']:.2f}, sway {row['x_amp_end']:.3f} m, energy rise {rise:.4f} ({rises} frames), "
                      f"stretch p99 {row['s99']:.3f} max {row['smax']:.2f}, {row['seconds']:.0f} s", flush=True)
                del sim
                ev.cleanup()
    return rows


PROBE_EPSILONS = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2)  # [m]


def scene_probes(names, spacing=8):
    """Gradient evaluations per rebuild of a probed move + turn coarse matrix on example scenes (any mesh): nodes =
    the network's `clusters` at `spacing` edges, each node's basis on its cluster plus one ring (a smoothed
    partition of unity), colours by `probe_colours`. {scene: (vertices, nodes, colours, probes)}."""
    from nedo.nn.network import clusters
    out = {}
    for name in names:
        plan, cfg, scene = load_plan_and_scene(ROOT / "examples/configs" / f"{name}.yaml", DEV, ["solver.cuda_graph=false"])
        model = Simulation(plan, cfg, scene, WEIGHTS).model
        n = len(model.rest)
        loops = torch.arange(n, device=DEV).expand(2, -1)
        edges = torch.cat((model.edges.T, model.edges.T.flip(0), loops), dim=1)
        owner, _ = clusters(edges, n, spacing)
        member = torch.zeros(n, int(owner.max()) + 1, device=DEV)
        member[torch.arange(n, device=DEV), owner] = 1.0
        ring = torch.sparse_coo_tensor(edges, torch.ones(edges.shape[1], device=DEV), (n, n)).coalesce()
        support = torch.sparse.mm(ring, member) > 0
        cells = [model.faces] + ([model.bending_indices] if model.bending_indices is not None else [])
        if getattr(model, "tets", None) is not None:
            cells.append(model.tets)
        colour, _ = probe_colours(support, element_adjacency(n, cells))
        out[name] = (n, member.shape[1], int(colour.max()) + 1, 6 * (int(colour.max()) + 1))
        print(f"{name}: {n} vertices, {member.shape[1]} nodes at {spacing} edges, {out[name][2]} colours, "
              f"{out[name][3]} gradient evaluations per rebuild (moves and turns)", flush=True)
        del model
        ev.cleanup()
    return out


def run_probe(args):
    """The probed coarse matrix (`probed_step`) against the exact one, one step per motion case after a burn-in at
    K = 8: relative error of A (against the true and the projected Hessian's), and how much of the exact
    correction's energy drop the probed correction gets (no line search), per probe step eps; colours and
    gradient evaluations per rebuild for T4 / R8 / R16, bilinear and smoothed; then the same counts on example
    scenes (`scene_probes`)."""
    rows = []
    for name, sim, snap, modes in each_case(args):
        if name.endswith(("rest", "kick")):
            continue
        base, control = open_step(sim, snap, 8)
        state = begin(sim, base, control)
        mirror = Mirror(sim, state)
        try:
            check_mirror(sim, state, mirror)
        except SelfContact as found:
            print(f"{name}: skipped, {found}", flush=True)
            continue
        adjacency = element_adjacency(len(sim.model.rest), (sim.model.faces, sim.model.bending_indices))
        x0 = state.candidate.double()
        load, g = mirror.load(x0), mirror.gradient(x0)
        e0 = mirror.energy(x0, load)
        row = {"case": name, "counts": {}, "eps": {}}
        H, Hp = mirror.hessian(x0, load), mirror.hessian(x0, load, project=True)
        for label, (factor, rotations) in {"T4": (4, False), "R8": (8, True), "R16": (16, True)}.items():
            for smooth in (None, Hp):
                _, probes = probed_step(sim, state, x0, factor, rotations, PROBE_EPS, adjacency, smooth)
                row["counts"][label + ("-smoothed" if smooth is not None else "")] = probes
        exact = CoarseStep(sim, Hp, x0, 8, True, smooth=False)
        P = exact.P
        A_true, A_proj = P.T @ H @ P, P.T @ Hp @ P
        drop = lambda step: float(e0 - mirror.energy(x0 + (step.P @ (step.inverse @ (step.P.T @ -g.flatten()))).view(-1, 3), load))
        best = drop(exact)
        for eps in PROBE_EPSILONS:
            probed, _ = probed_step(sim, state, x0, 8, True, eps, adjacency)
            error = lambda B: float((probed.A - B).norm() / B.norm())
            row["eps"][str(eps)] = {"drop": drop(probed) / best, "err_true": error(A_true), "err_projected": error(A_proj)}
        rows.append(row)
        print(f"{name}: probes per rebuild {row['counts']}; probed R8 by eps: energy drop / exact, |A - A_true| / "
              "|A_true| " + "  ".join(f"{e}: {v['drop']:.3f} {v['err_true']:.2g}" for e, v in row["eps"].items()),
              flush=True)
    return {"cases": rows, "scenes": scene_probes(args.scenes)}


def main():
    global STIFFNESS, PROBE_EPS
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("experiment", choices=["states", "anatomy", "curves", "folds", "reach", "oracles", "loop", "once",
                                          "probe", "rollout"])
    p.add_argument("--seconds", type=float, default=6.0, help="of `rollout`")
    p.add_argument("--unseen", action="store_true",
                   help="of `loop` and `rollout`: the network is not shown the corrections (`iterate`'s `seen`)")
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--cases", type=lambda s: tuple(s.split(",")),
                   help="case names or their beginnings, e.g. swing,cap-100- (cap-100 also selects cap-1000-...)")
    p.add_argument("--tag", default="")
    p.add_argument("--variants", type=lambda s: s.split(","),
                   help="of `loop` (default plain,coarse4,extrapolated,both) and `once` (default plain,every4, "
                        "T4,R4,T8,R8,T16,R16 and their -lagged)")
    p.add_argument("--ks", type=lambda s: tuple(int(k) for k in s.split(",")), default=(5, 8, 15),
                   help="of `loop`, `once` and `rollout`")
    p.add_argument("--probe-eps", type=float, default=PROBE_EPS, help="[m] probe step of `once`'s -probe variants")
    p.add_argument("--scenes", type=lambda s: s.split(","), default=["sphere", "crumple", "trampoline", "two-layers"],
                   help="of `probe`: example scenes to count gradient evaluations per rebuild on")
    p.add_argument("--stiffness", type=lambda s: tuple(int(ke) for ke in s.split(",")), default=STIFFNESS,
                   help="tri_ke values of the states and cases")
    args = p.parse_args()
    STIFFNESS, PROBE_EPS = args.stiffness, args.probe_eps
    if args.variants is None:
        args.variants = (["plain", "coarse4", "extrapolated", "both"] if args.experiment == "loop" else
                         ["plain", "T16", "T4"] if args.experiment == "rollout" else
                         ["plain", "every4", *(f"{t}{f}{h}" for h in ("", "-lagged") for f in (4, 8, 16) for t in "TR")])
    gc.disable()  # see eval_network.cleanup
    torch.set_grad_enabled(False)
    started = time.monotonic()
    if args.experiment == "states":
        make_states(args.weights)
        return
    rows = {"anatomy": run_anatomy, "curves": run_curves, "folds": run_folds, "reach": run_reach,
            "oracles": run_oracles, "loop": run_loop, "once": run_once, "probe": run_probe,
            "rollout": run_rollout}[args.experiment](args)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{args.experiment}{args.tag}.json").write_text(json.dumps(
        {"weights": str(args.weights), "code": ev.git_head(), "rows": rows}, indent=1))
    print(f"{time.monotonic() - started:.0f} s")


if __name__ == "__main__":
    main()
