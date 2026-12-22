"""Bending rigidity of `Material.bend_stiffness` (hinge weight D L^2 / A) against beam theory, by mesh and direction.

Run: CUDA_VISIBLE_DEVICES=3 TRITON_CACHE_DIR=$HOME/.cache/triton .venv/bin/python bench/bending_resolution.py [form] [elastic] [plastic]
Harness of bench/model_cloth_statics.py (cantilever 0.2 x 0.04 m, 5 % tip deflection, critical drag, D_eff from
moment / curvature of the centre line, float64 reference `Ref` minimised by Newton from the engine's state).
  form    - hinge energy on a smooth surface (float64, no solver): cylindrical / free-strip stiffness by direction,
            affine and with the criss-cross grid's two vertex classes relaxed (what the solve does).
  elastic - cantilevers: criss-cross grid along x at 3 cell sizes, along z, bias cut; one-diagonal grid.
  plastic - cantilever loaded past yield, new (criss-cross) and legacy (one-diagonal) mode at 3 cell sizes: tip drop,
            engine against a float64 elastoplastic reference.
~10 min on the shared GPU.
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT))

import model_cloth_statics as statics  # noqa: E402
from infer import Simulation, load_plan_and_scene  # noqa: E402
from nedo.scene import Scene  # noqa: E402

DEV, F64 = statics.DEV, torch.float64
LENGTH, WIDTH = 0.2, 0.04
DENSITY = 0.5
D = 0.739 * 0.02 * 0.01  # the study's legacy runs (edge_ke 0.02) at h = 10 mm along a grid axis: 1.48e-4 N m


# ---------------------------------------------------------------- meshes

def criss_strip(length, width, h):
    """Right-triangle grid with alternating diagonals (as examples/scenes.py::_sheet)."""
    uv, pos, station, _ = statics.grid_strip(length, width, h, "pos")
    neg = statics.grid_strip(length, width, h, "neg")[1]
    cells = len(pos) // 2
    i, j = np.divmod(np.arange(cells), round(width / h))
    odd = (i + j) % 2 == 1
    faces = np.where(np.concatenate((odd, odd))[:, None], neg, pos)
    return uv, faces, station, h


def criss_diamond(length, width, s):
    """The criss-cross grid cut at 45 degrees (cell side s sqrt 2): diamond cells, diagonals alternating between
    along and across the strip by cell column."""
    along, _, station, _ = statics.diamond_strip(length, width, s, "u")
    faces_u = statics.diamond_strip(length, width, s, "u")[1]
    faces_v = statics.diamond_strip(length, width, s, "v")[1]
    # both lists enumerate the cells in the same order; full cells give 2 faces, border half-cells 1
    out, iu, iv = [], 0, 0
    P, Q = round(length / s), round(width / s)
    for p in range(P + 1):
        for q in range(Q + 1):
            if (p + q) % 2 == 0:
                continue
            full = 0 < p < P and 0 < q < Q
            n = 2 if full else 1
            out += (faces_u[iu:iu + n] if p % 2 == 1 else faces_v[iv:iv + n]).tolist()
            iu, iv = iu + n, iv + n
    return along, np.array(out), station, s


def hinge_weights(rest, ref):
    """L^2 / A per hinge of a fresh `ref` (hinge_length still the lengths), A = rest area of the two triangles."""
    X = torch.as_tensor(rest, dtype=F64)
    H = ref.hinges
    area = lambda a, b, c: 0.5 * torch.linalg.cross(X[b] - X[a], X[c] - X[a]).norm(dim=1)
    A = area(H[:, 0], H[:, 2], H[:, 3]) + area(H[:, 1], H[:, 2], H[:, 3])
    return ref.hinge_length ** 2 / A


def make_ref(rest, faces, pinned, mat, gravity):
    """Float64 reference; in bend_stiffness mode its per-hinge `hinge_length` holds the weight (edge_ke = 1)."""
    if mat.get("bend_stiffness") is None:
        return statics.Ref(rest, faces, pinned, mat, gravity)
    ref = statics.Ref(rest, faces, pinned, {**mat, "edge_ke": 1.0}, gravity)
    ref.hinge_length = mat["bend_stiffness"] * hinge_weights(rest, ref)
    return ref


# ---------------------------------------------------------------- engine

def build(rest, faces, pinned, mat, gravity, damping, iterations):
    overrides = ["scene.balls=[]", *(f"material.{k}={'null' if v is None else v}" for k, v in mat.items()),
                 f"physics.gravity={gravity}", f"physics.damping_rate={damping}", f"solver.iterations={iterations}"]
    plan, config, _ = load_plan_and_scene(ROOT / "examples/configs/jelly.yaml", DEV, overrides)
    rest = torch.as_tensor(rest, dtype=torch.float32, device=DEV)
    pin = torch.as_tensor(pinned, dtype=torch.bool, device=DEV)
    targets = rest[pin].clone()
    scene = Scene.procedural(
        rest=rest, faces=torch.as_tensor(faces, dtype=torch.long, device=DEV), positions=rest.clone(),
        velocity=torch.zeros_like(rest), components=np.zeros(len(rest), dtype=np.int64),
        times=np.array([0.0, 1e6]), device=DEV, pin_mask=pin, pins_at=lambda _t: targets)
    return Simulation(plan, config, scene, statics.WEIGHTS)


def cantilever(mesh, mat, gravity, axis, clamp, omega, iterations=40, settle=25.0):
    uv, faces, station, du = mesh
    centred = np.stack((uv[:, 0] - LENGTH / 2, np.zeros(len(uv)), uv[:, 1] - WIDTH / 2), 1)
    rest = centred if axis == "x" else np.ascontiguousarray(centred[:, ::-1])
    pinned = station <= clamp
    sim = build(rest, faces, pinned, mat, gravity, 2 * omega, iterations)
    x, speed, residual = statics.settle(sim, int(settle / omega * 300))
    mass = sim.model.vertex_mass.cpu().numpy().astype(np.float64)
    return x, rest, pinned, mass, speed, residual, sim


def bend_fit(x, mesh, rest, mass, gravity, *, axis, width, fit_from):
    """statics.bend_fit on every other centre-line vertex: the criss-cross grid has two vertex classes (8- and
    4-valent, alternating along a grid line) that sit at different heights when bent, so second differences over
    neighbours mix that offset into the curvature. Every other vertex is one class (also on the bias cut)."""
    uv, faces, station, du = mesh
    centre = np.flatnonzero(np.abs(uv[:, 1] - width / 2) < 1e-9)
    centre = centre[np.argsort(uv[centre, 0])]
    if np.allclose(np.diff(uv[centre, 0]), du):  # grid strip: neighbours alternate class
        centre = centre[::2]
    u, w = uv[centre, 0], -x[centre, 1]
    step = u[1] - u[0]
    moment = np.array([gravity * (mass * np.clip(uv[:, 0] - s, 0, None)).sum() / width for s in u])
    curvature = np.zeros(len(u))
    curvature[1:-1] = (w[2:] - 2 * w[1:-1] + w[:-2]) / step ** 2
    use = (u >= fit_from - 1e-9) & (np.arange(len(u)) < len(u) - 1)
    D_eff = (moment[use] ** 2).sum() / (moment[use] * curvature[use]).sum()
    _, drop, twist = statics.bend_fit(x, mesh, rest, mass, gravity, axis=axis, width=width, fit_from=fit_from)
    return D_eff, drop, twist


def material(**changes):
    return {"density": DENSITY, "tri_ke": 1.0, "tri_ka": 2.0, "edge_ke": 0.02, "bend_stiffness": D,
            "bend_damping": 0.0, **changes}


# ---------------------------------------------------------------- checks

def form_table():
    """affine: every vertex on the smooth surface. relaxed: the out-of-plane offset of each vertex class (i, j mod 2)
    minimised too, which is what a solve does: the criss-cross grid has two classes (8- and 4-valent vertices) and
    relaxes, the one-diagonal grid has one and does not."""
    print("\nhinge energy on a smooth surface (float64, no solver), in units of D (new) or edge_ke h (legacy)")
    h = 0.01
    sheets = {"one-diagonal": statics.grid_strip(0.2, 0.2, h)[:2], "criss-cross": criss_strip(0.2, 0.2, h)[:2]}
    for label, (uv, faces) in sheets.items():
        rest = np.stack((uv[:, 0], np.zeros(len(uv)), uv[:, 1]), 1)
        for weight in ("legacy", "new"):
            ref = statics.Ref(rest, faces, np.zeros(len(uv), bool), statics.material(edge_ke=1.0), 0.0)
            ref.hinge_length = ref.hinge_length / h if weight == "legacy" else hinge_weights(rest, ref)
            for kind, M in zip(("affine", "relaxed"), quadratic_form(uv, ref, h)):
                rows = [directional(M, math.radians(deg)) for deg in range(0, 180, 5)]
                cyl, free = [r[0] for r in rows], [r[1] for r in rows]
                print(f"  {label:13s} {weight:6s} {kind:7s}: cylindrical {min(cyl):.3f}..{max(cyl):.3f}, free strip {min(free):.3f}..{max(free):.3f}; "
                      + ", ".join(f"{d} deg {rows[d // 5][0]:.3f}/{rows[d // 5][1]:.3f} (twist {rows[d // 5][2]:+.2f})" for d in (0, 45, 90, 135))
                      + f";  M = {np.round(M, 4).tolist()}")


def quadratic_form(uv, ref, h):
    """M with energy density 1/2 k^T M k, k = (k_uu, k_vv, k_uv), from the hinges in a window of 4 x 4 periods
    (2 h): affine, and with the vertex classes' offsets eliminated (Schur complement)."""
    period = 2 * h
    ij = np.round(uv / h).astype(int)
    vertex_class = (ij[:, 0] % 2) * 2 + ij[:, 1] % 2
    centre = uv.mean(0) + 0.1234 * period
    mid = 0.5 * (uv[ref.hinges[:, 2]] + uv[ref.hinges[:, 3]]) - centre
    inside = torch.as_tensor((np.abs(mid) < 2 * period).all(1))
    scale = 1e-4

    def energy(v):  # v = (k_uu, k_vv, k_uv, offset of class 0..3 in units of h^2)
        d = uv - centre
        w = 0.5 * (v[0] * d[:, 0] ** 2 + v[1] * d[:, 1] ** 2 + 2 * v[2] * d[:, 0] * d[:, 1]) + h * h * v[3:][vertex_class]
        x = torch.as_tensor(np.stack((uv[:, 0], scale * w, uv[:, 1]), 1), dtype=F64)
        return float((0.5 * ref.hinge_length * ref.hinge_angles(x) ** 2)[inside].sum()) / (4 * period) ** 2 / scale ** 2

    E, Q = np.eye(7), np.zeros((7, 7))
    single = [energy(E[i]) for i in range(7)]
    for i in range(7):
        for j in range(7):
            Q[i, j] = 2 * single[i] if i == j else energy(E[i] + E[j]) - single[i] - single[j]
    M, coupling, offsets = Q[:3, :3], Q[:3, 3:], Q[3:, 3:]
    return M, M - coupling @ np.linalg.pinv(offsets, rcond=1e-9) @ coupling.T


def directional(M, phi):
    """Cylindrical and free-strip stiffness of a strip at angle phi to the mesh u axis, and its twist k_uv/k_uu."""
    c, s = math.cos(phi), math.sin(phi)
    T = np.array([[c * c, s * s, -2 * s * c], [s * s, c * c, 2 * s * c], [s * c, -s * c, c * c - s * s]])
    Mr = T.T @ M @ T
    S = np.linalg.inv(Mr)
    return Mr[0, 0], 1 / S[0, 0], S[0, 2] / S[0, 0]


def elastic():
    print(f"\ncantilever {LENGTH} x {WIDTH} m, D = {D:.3e} N m, 5 % tip deflection; D_eff / D (engine | float64 ref); "
          "theory = free strip of the relaxed form (`form`)")
    cases = [("criss-cross, along x", lambda h: criss_strip(LENGTH, WIDTH, h), "x", 1, (0.02, 0.01, 0.2 / 30), 0.8),
             ("criss-cross, along z", lambda h: criss_strip(LENGTH, WIDTH, h), "z", 1, (0.01,), 0.8),
             ("criss-cross, bias", lambda h: criss_diamond(LENGTH, WIDTH, h / math.sqrt(2)), "x", 2,
              (0.01 * math.sqrt(2), 0.005 * math.sqrt(2)), 1.0),
             ("one-diagonal, along x", lambda h: statics.grid_strip(LENGTH, WIDTH, h), "x", 1, (0.02, 0.01), 0.8),
             ("one-diagonal, bias, diagonals along", lambda h: statics.diamond_strip(LENGTH, WIDTH, h / math.sqrt(2), "u"), "x", 2,
              (0.01 * math.sqrt(2),), 2.0),
             ("one-diagonal, bias, diagonals across", lambda h: statics.diamond_strip(LENGTH, WIDTH, h / math.sqrt(2), "v"), "x", 2,
              (0.01 * math.sqrt(2),), 0.667)]
    mat = material()
    for name, make, axis, clamp, sizes, theory in cases:
        for h in sizes:
            mesh = make(h)
            span = LENGTH - clamp * mesh[3]
            gravity = 0.05 * 8 * D / (DENSITY * span ** 3)
            omega = 3.516 * math.sqrt(D / (DENSITY * span ** 4))
            x, rest, pinned, mass, speed, residual, _ = cantilever(mesh, mat, gravity, axis, clamp, omega)
            fit = dict(axis=axis, width=WIDTH, fit_from=clamp * mesh[3] + WIDTH)
            De, drop, twist = bend_fit(x, mesh, rest, mass, gravity, **fit)
            polished, ref_residual = make_ref(rest, mesh[1], pinned, mat, gravity).solve(x)
            Dr, drop_r, twist_r = bend_fit(polished, mesh, rest, mass, gravity, **fit)
            print(f"  {name:38s} h {h * 1e3:5.1f} mm: {De / D:.4f} | {Dr / D:.4f} (theory {theory:.3f})"
                  f"   tip/L {drop / span:.4f} | {drop_r / span:.4f} (0.05 at D_eff = D)"
                  f"   twist/slope {twist:+.3f} | {twist_r:+.3f}   v_max {speed:.1e}, residual {residual:.1e}", flush=True)


class PlasticRef(statics.Ref):
    """Ref with the elastoplastic hinge energy minimised over the plastic increment from a flat, virgin state:
    w (e^2/2 + |dp| (y + H |dp| / 2)), dp = sign(t) max(|t| - y, 0) / (1 + H), e = t - dp (nedo/energy/kernels.py
    plastic_return). For loading that grows monotonically at every hinge this one step equals the loading path."""

    def __init__(self, *args, yield_angle, hardening, **kwargs):
        super().__init__(*args, **kwargs)
        self.yield_angle, self.hardening = yield_angle, hardening

    def terms(self, x):
        stretch, _, gravity = super().terms(x)
        t = self.hinge_angles(x)
        flow = torch.clamp(t.abs() - self.yield_angle, min=0) / (1 + self.hardening)
        elastic = t.abs() - flow
        weight = self.material["edge_ke"] * self.hinge_length
        bend = (weight * (0.5 * elastic ** 2 + flow * (self.yield_angle + 0.5 * self.hardening * flow))).sum()
        return stretch, bend, gravity


def plastic():
    """Cantilever loaded past first yield: clamp moment 1.5 x M_y, M_y = D k_y (new) / edge_ke theta_y (legacy,
    free strip along a grid axis). Legacy parameters match the new ones at h = 10 mm (same D_eff and M_y there)."""
    print("\nelastoplastic cantilever along x, H = 0.3, clamp moment 1.5 M_y: tip / L (engine | float64 ref)")
    hardening = 0.3
    span0 = LENGTH - 0.01
    yield_curvature = 0.05 * 8 * D / span0 ** 3 * span0 ** 2 / 2 / D / 1.5  # M_y = D k_y = clamp moment / 1.5 at 10 mm
    edge_ke = 0.8 * D / (0.739 * 0.01)  # legacy one-diagonal grid: D_eff = 0.739 edge_ke h = 0.8 D at h = 10 mm
    modes = {"new, criss-cross": (criss_strip, material(bend_yield=yield_curvature, bend_hardening=hardening)),
             "legacy, one-diagonal": (statics.grid_strip, material(bend_stiffness=None, edge_ke=edge_ke,
                                                                    bend_yield=D * yield_curvature / edge_ke,
                                                                    bend_hardening=hardening))}
    for label, (make, mat) in modes.items():
        for h in (0.02, 0.01, 0.2 / 30):
            mesh = make(LENGTH, WIDTH, h)
            span = LENGTH - mesh[3]
            load = 0.05 * 8 * D / span0 ** 3  # the same load at every h
            omega = 3.516 * math.sqrt(0.8 * D / (DENSITY * span ** 4))
            x, rest, pinned, mass, speed, residual, sim = cantilever(mesh, mat, load / DENSITY, "x", 1, omega)
            ref = make_ref(rest, mesh[1], pinned, mat, load / DENSITY)
            if mat["bend_stiffness"] is None:
                yield_angle = torch.full_like(ref.hinge_length, mat["bend_yield"])
            else:
                # k_y A / L = k_y D L / w (ref.hinge_length holds the weights w here)
                yield_angle = mat["bend_yield"] * mat["bend_stiffness"] * hinge_lengths(rest, ref) / ref.hinge_length
            plastic_ref = PlasticRef(rest, mesh[1], pinned, {**mat, "edge_ke": ref.material["edge_ke"]}, load / DENSITY,
                                     yield_angle=yield_angle, hardening=hardening)
            plastic_ref.hinge_length = ref.hinge_length
            polished, ref_residual = plastic_ref.solve(x)
            elastic, _ = ref.solve(polished)
            station = mesh[2]
            tip = lambda z: statics.stations_of(station, -z[:, 1])[-1] / span
            flowed = int((sim.solver.base_energy.bending_state[:, 0].abs() > 1e-6).sum())
            print(f"  {label:21s} h {h * 1e3:5.1f} mm: tip/L {tip(x):.4f} | {tip(polished):.4f}   elastic (ref) {tip(elastic):.4f}"
                  f"   hinges flowed {flowed}; v_max {speed:.1e}, residual {residual:.1e}, ref residual {ref_residual:.0e}", flush=True)


def hinge_lengths(rest, ref):
    X = torch.as_tensor(rest, dtype=F64)
    return (X[ref.hinges[:, 3]] - X[ref.hinges[:, 2]]).norm(dim=1)


if __name__ == "__main__":
    torch.manual_seed(0)
    parts = {"form": form_table, "elastic": elastic, "plastic": plastic}
    for name in sys.argv[1:] or parts:
        parts[name]()
