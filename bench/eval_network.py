"""Score a network checkpoint on fixed conditions, so that checkpoints can be compared.

    eval_network.py --make-bank                       # once: ext/eval_bank/, released checkpoint at K = 60
    eval_network.py --weights CKPT [--iterations 5,8,10,15,30] [--out DIR] [--quick] [--parts bank,checks,scenes]
                    [--set solver.initialization=extrapolated ...]   # a solver/physics option on top of the bank

Writes DIR/eval.json (everything, incl. per-state numbers) and DIR/eval.md (one table: rows = metrics, columns = K).
Run with the repo .venv, CUDA_VISIBLE_DEVICES and TRITON_CACHE_DIR set (see CODE.md).
Fair comparison: all scenes are built from the YAML copies frozen in ext/eval_bank/configs and checked against the
bank's fingerprints, but the code is not frozen: score the checkpoints to compare with the same code (eval.json
records the commit), and re-score the baseline after changes to nedo/ or examples/scenes.py.

1. bank: restart from every saved state of `ext/eval_bank/` and run WINDOW steps at K iterations. The first BURN_IN
   steps let the network's own history (step scale) settle from its initial value; the rest are scored. Residual of
   a step = mean over free vertices of |g_i| / (m_i gravity), g = the gradient of the incremental potential at the
   accepted end-of-step positions (a force: m (x - x_inertial)/dt^2 + m g + dU/dx, contact, friction, damping).
   A window "blows up" if positions go non-finite or an edge stretches > 4x (it is then left out of the means).
   Compare checkpoints by the geometric mean over states: the arithmetic mean is dominated by trampoline and franka.
   Run to run (released checkpoint, same code) the geomean moved 0.5-12 %: franka's windows and the first-contact
   step of the drape landing vary 3-14x between runs. The geomean of per-state step medians ignores such single
   steps and moved 1-4 %.
2. checks: 40 degree slide (acceleration / exact), 20 degree hold (slip in 2 s), free fall, swinging pinned sheet
   (first return height, steps on which mechanical energy rises), single-sheet drape (v_rms in the last s of 8 s).
3. scenes: whole example scenes to the end: completes?, max edge stretch, max collider penetration.
"""
import argparse, gc, hashlib, json, math, shutil, subprocess, sys, time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import trimesh
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from infer import Simulation, compute_metrics, load_plan_and_scene  # noqa: E402
from nedo.state import State  # noqa: E402

DEV = torch.device("cuda")
RELEASED = ROOT / "checkpoints/2026-12-08.pt"
BANK_DIR = ROOT / "ext/eval_bank"
BANK_K = 60
WINDOW, BURN_IN = 30, 10
BLOWUP_STRETCH = 4.0

# Bank scenes: (config, overrides, snapshot times [s] with what happens in the scored part of the window,
# t + 0.033 ... t + 0.1 s). The sheets of `sphere` touch it at 0.143 s.
DRAPE = ["scene.layers=1", "scene.settle_seconds=10"]  # one sheet, the sphere does not turn
SWING = ["scene.pin=two_corners", "scene.sheet_height=0.5", "scene.resolution=31", "scene.balls=[]"]
BANK = {
    "drape1": ("sphere", DRAPE,
               {0.02: "free fall", 0.1: "landing", 0.2: "after impact", 0.6: "sliding off the sphere", 4.0: "rest"}),
    "drape5": ("sphere", [],
               {0.1: "landing", 0.25: "after impact", 0.5: "draping", 3.0: "sphere rotating, sliding", 5.5: "hold"}),
    "crumple": ("crumple", [],
                {1.0: "squeeze", 2.0: "squeeze, compact", 2.7: "pressed, static", 3.9: "release", 6.0: "rest"}),
    "trampoline": ("trampoline", [],
                   {0.1: "balls falling", 0.3: "impact", 0.6: "rebound", 2.0: "bouncing", 3.5: "rolling"}),
    "franka": ("franka", [],
               {0.5: "dropped", 5.5: "carried fast", 16.5: "manipulated", 21.5: "near rest", 26.5: "stretched"}),
    "jump": ("jump", [],
             {0.5: "standing", 2.0: "moving", 3.5: "jumping", 6.0: "jumping, stretched", 9.0: "jumping"}),
}
SCENES = ["sphere", "crumple", "franka", "trampoline", "ballet", "two-layers"]
QUICK = {"iterations": [8, 15], "checks": ["incline40", "swing"], "scenes": ["crumple"]}

# Scene parameters are frozen with the bank: `--make-bank` copies every scene YAML it uses (and the base config) to
# BANK_DIR/configs, and everything is built from those copies. It also records a fingerprint of each built scene
# (mesh and resolved parameters); a build that differs (the code changed how a scene is generated) is an error.
FINGERPRINTS = {}  # key -> fingerprint; filled by --make-bank, else loaded from the manifest and checked
RECORDING = False
NEW_PARAMS = set()  # parameters not in the bank's fingerprints, reported in eval.json and eval.md
SET = []  # --set overrides (section.key=value) applied to every scene; exempt from the fingerprint check


def checked(sim, key):
    m = sim.model
    tensors = [m.rest, m.faces] + ([m.tets] if getattr(m, "tets", None) is not None else [])
    mesh = hashlib.sha256(b"".join(t.detach().cpu().numpy().tobytes() for t in tensors)).hexdigest()[:16]
    params = {s: {k: v for k, v in asdict(getattr(sim.config, s)).items() if k not in ("iterations", "cuda_graph")}
              for s in ("material", "physics", "solver")}
    found = {"mesh": mesh, "params": json.loads(json.dumps(params, default=str))}
    if RECORDING:
        FINGERPRINTS[key] = found
        return sim
    ref = FINGERPRINTS[key]
    diffs = ["mesh"] if found["mesh"] != ref["mesh"] else []
    exempt = {entry.split("=", 1)[0] for entry in SET}
    diffs += [f"{s}.{k}: {ref['params'][s][k]} -> {v}" for s, d in found["params"].items() for k, v in d.items()
              if k in ref["params"][s] and ref["params"][s][k] != v and f"{s}.{k}" not in exempt]
    for s, d in found["params"].items():  # parameters the code added since: fine if their default is the old physics
        NEW_PARAMS.update(f"{s}.{k}={v}" for k, v in d.items() if k not in ref["params"][s])
    if diffs:
        raise RuntimeError(f"scene '{key}' differs from the bank's ({'; '.join(diffs)}): the code changed since the "
                           "bank was built; rebuild it (--make-bank) and re-score the baselines")
    return sim


def build(config, overrides, weights, K, eager=False):
    plan, cfg, scene = load_plan_and_scene(BANK_DIR / "configs" / f"{config}.yaml", DEV,
                                           [*overrides, *SET, f"solver.iterations={K}", f"solver.cuda_graph={not eager}"])
    return checked(Simulation(plan, cfg, scene, weights), " ".join([config, *overrides])), cfg


def freeze_configs():
    names = {c for c, _, _ in BANK.values()} | {"sphere", "jelly", *SCENES}
    (BANK_DIR / "configs").mkdir()
    shutil.copy(ROOT / "config.yaml", BANK_DIR / "configs/config.yaml")
    for name in names:
        plan = yaml.safe_load((ROOT / "examples/configs" / f"{name}.yaml").read_text())
        assert plan["base_config"] == "../../config.yaml", plan["base_config"]
        plan["base_config"] = "config.yaml"
        if "sequence" in plan:
            plan["sequence"] = str((ROOT / "examples/configs" / plan["sequence"]).resolve())
        (BANK_DIR / "configs" / f"{name}.yaml").write_text(yaml.safe_dump(plan, sort_keys=False))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def git_head():
    run = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return run("rev-parse", "--short", "HEAD") + ("-dirty" if run("status", "--porcelain", "--untracked-files=no") else "")


def cleanup():
    """Free dropped simulations and their GPU memory before the next build."""
    gc.collect()
    torch.cuda.empty_cache()


def free_speed(sim):
    return sim.state.velocity[~sim.model.pinned].norm(dim=1)


# ---------------------------------------------------------------- state bank

STICK_TABLE = ("stick_keys", "stick_coords", "stick_stamp", "stick_state")  # `Energy` tensors of the cloth-cloth stick points

def snapshot(sim):
    """Everything a restart needs: kinematic state plus the material state kept in the energy
    (plastic bending state, static friction: stored collider slip and the table of cloth-cloth stick points).
    The network history is not kept."""
    energy, state = sim.solver.base_energy, sim.state
    clone = lambda t: None if t is None else t.detach().cpu().clone()
    return {"frame": state.frame, "positions": clone(state.positions), "velocity": clone(state.velocity),
            "previous_velocity": clone(state.previous_velocity), "bending_state": clone(energy.bending_state),
            "body_slip": clone(energy.body_slip), "rest": clone(sim.model.rest),
            **{name: clone(getattr(energy, name)) for name in STICK_TABLE}}


def restore(sim, snap):
    """Put a bank snapshot into a freshly built (or reused) Simulation of the same scene. Energy state is written
    in place: a captured step graph holds pointers to it. A new State object makes the solver re-prepare
    (contacts, body planes) and start a fresh network history."""
    if not torch.equal(sim.model.rest.cpu(), snap["rest"]):
        raise RuntimeError("scene rebuilt differently from the bank (rest shape / vertex order)")
    energy = sim.solver.base_energy
    for name in ("bending_state", "body_slip"):
        if (getattr(energy, name) is None) != (snap[name] is None):
            raise RuntimeError(f"energy state {name} present in only one of bank / scene")
        if snap[name] is not None:
            getattr(energy, name).copy_(snap[name])
    if "stick_keys" in snap:
        for name in STICK_TABLE:
            getattr(energy, name).copy_(snap[name])
    else:  # a bank from before the per-pair stick points (per-vertex anchors): cloth-cloth contacts start unstuck
        energy.clear_stick_points()
    sim.state = State(snap["positions"].to(DEV), snap["velocity"].to(DEV),
                      previous_velocity=snap["previous_velocity"].to(DEV), frame=snap["frame"])
    sim.body = sim._scheduled_body = sim.scene.body_at(snap["frame"] * sim.dt)


def make_bank(weights):
    if BANK_DIR.exists() and any(BANK_DIR.iterdir()):
        sys.exit(f"{BANK_DIR} exists; delete it to rebuild (every checkpoint must be scored on the same bank)")
    BANK_DIR.mkdir(parents=True, exist_ok=True)
    freeze_configs()
    global RECORDING
    RECORDING = True
    manifest = {"weights": str(weights), "weights_sha256": sha256(weights), "K": BANK_K, "code": git_head(),
                "scenes": {}, "fingerprints": FINGERPRINTS}
    for name, (config, overrides, times) in BANK.items():
        sim, _ = build(config, overrides, weights, BANK_K)
        states, info = [], []
        for t, what in times.items():
            sim.advance(round(t / sim.dt) - sim.state.frame)
            speed = free_speed(sim)
            states.append(snapshot(sim))
            info.append({"t": t, "frame": sim.state.frame, "what": what,
                         "v_rms_mm_s": 1e3 * float(speed.square().mean().sqrt()),
                         "edge_max": float(sim.model.edge_ratios(sim.state.positions).max())})
            print(f"bank {name} t={t} {what}: v_rms {info[-1]['v_rms_mm_s']:.1f} mm/s", flush=True)
        torch.save({"config": config, "overrides": overrides, "states": states}, BANK_DIR / f"{name}.pt")
        manifest["scenes"][name] = {"config": config, "overrides": overrides, "states": info}
        del sim
        cleanup()
    incline(weights, BANK_K, 40.0)  # record the fingerprints of what the checks and whole-scene runs build
    for config, overrides in [("sphere", DRAPE), ("jelly", SWING), *[(s, []) for s in SCENES]]:
        build(config, overrides, weights, BANK_K)
        cleanup()
    (BANK_DIR / "manifest.json").write_text(json.dumps(manifest, indent=1))


def residual_recorder(sim):
    """Record the end-of-step residual of every step into the returned list (GPU scalars): hooks the two places a
    step ends, `Solver.finish` (eager path, and a graph step that is not resident) and `_finalize_resident` (graph,
    resident)."""
    solver, rows = sim.solver, []
    free = ~sim.model.pinned
    weight = (sim.model.vertex_mass * sim.config.physics.gravity)[free]
    assert bool((weight > 0).all())

    def record(energy, candidate, inertial, positions, body, pairs):
        g = energy.gradient(candidate, inertial, positions, body, cloth_pairs=pairs)
        solver.release_held(g, candidate, body)  # what the collider barrier carries is no residual
        rows.append((g[free].norm(dim=1) / weight).mean())

    finish, finalize = solver.finish, solver._finalize_resident

    def hooked_finish(state, **kw):
        record(solver.energy, state.candidate, state.inertial, state.positions, state.body_contact,
               state.collision_snapshot.contacts)
        return finish(state, **kw)

    def hooked_finalize(graph, state, steps, **kw):
        assert steps == 1 and kw["compute_energy"], "residual needs one measured step per advance"
        record(graph.energy, graph.state.candidate, graph.state.inertial, graph.state.positions, graph.body,
               graph.active_pairs())
        return finalize(graph, state, steps, **kw)

    solver.finish, solver._finalize_resident = hooked_finish, hooked_finalize
    return rows


def run_window(sim, rows):
    """WINDOW steps from the restored state; `rows` from `residual_recorder`.
    Returns (per-step residuals, blew_up, reason)."""
    rows.clear()
    stretch = []
    try:
        for _ in range(WINDOW):
            sim.advance(1, measure=True)
            stretch.append(sim.model.edge_ratios(sim.state.positions).max())
    except Exception as error:  # a diverged state can overflow buffers; that counts as a blow-up
        return [float(r) for r in rows], True, f"{type(error).__name__}: {str(error)[:120]}"
    rows = torch.stack(rows).tolist()
    stretch = float(torch.stack(stretch).max())
    finite = bool(torch.isfinite(sim.state.positions).all()) and all(math.isfinite(r) for r in rows)
    reason = "" if finite and stretch <= BLOWUP_STRETCH else f"finite={finite} stretch={stretch:.2f}"
    return rows, bool(reason), reason


def eval_bank(weights, K, eager=False, without=()):
    manifest = json.loads((BANK_DIR / "manifest.json").read_text())
    out = {}
    for name in manifest["scenes"]:
        if name in without:
            continue
        bank = torch.load(BANK_DIR / f"{name}.pt", weights_only=True)
        sim, _ = build(bank["config"], bank["overrides"], weights, K, eager)  # one per scene, reused for its states
        recorded = residual_recorder(sim)
        states = []
        for snap, info in zip(bank["states"], manifest["scenes"][name]["states"]):
            restore(sim, snap)
            rows, blew, reason = run_window(sim, recorded)
            scored = rows[BURN_IN:]
            states.append({"t": info["t"], "what": info["what"], "blowup": blew, "reason": reason,
                           "residual": float(np.mean(scored)) if not blew else None, "per_step": rows})
            print(f"  K={K} {name} t={info['t']}: residual {states[-1]['residual']} {reason}", flush=True)
            if blew:  # do not reuse a simulation that diverged
                del sim
                cleanup()
                sim, _ = build(bank["config"], bank["overrides"], weights, K, eager)
                recorded = residual_recorder(sim)
        out[name] = states
        del sim
        cleanup()
    good = [s["residual"] for v in out.values() for s in v if not s["blowup"]]
    medians = [np.median(s["per_step"][BURN_IN:]) for v in out.values() for s in v if not s["blowup"]]
    return {"states": out,
            "mean": float(np.mean(good)), "geomean": float(np.exp(np.mean(np.log(good)))),
            "geomedian": float(np.exp(np.mean(np.log(medians)))),
            "per_scene": {n: float(np.mean([s["residual"] for s in v if not s["blowup"]] or [np.nan]))
                          for n, v in out.items()},
            "blowups": [f"{n}@{s['t']}" for n, v in out.items() for s in v if s["blowup"]]}


# ---------------------------------------------------------------- checks with exact answers

FRICTION, GRAVITY = 0.6, 9.81


def incline(weights, K, angle_degrees):
    """tests/test_friction.py::_incline: a 20 cm sheet dropped 3 mm onto a slab tilted about z; downhill is -x."""
    plan, cfg, scene = load_plan_and_scene(
        BANK_DIR / "configs/sphere.yaml", DEV,
        ["scene.layers=1", "scene.side=0.2", "scene.resolution=21", "scene.layer_gap=0.004",
         "scene.layer_rotation_step_degrees=0", f"material.friction={FRICTION}",
         f"material.cloth_friction={FRICTION}", *SET, f"solver.iterations={K}"])
    angle = math.radians(angle_degrees)
    c, s = math.cos(angle), math.sin(angle)
    rotation = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], device=DEV)
    slab = trimesh.creation.box(extents=[4.0, 0.1, 4.0])
    for _ in range(3):
        slab = slab.subdivide()
    slab.apply_translation([0.0, -0.05, 0.0])
    slab_vertices = torch.tensor(slab.vertices, dtype=torch.float32, device=DEV) @ rotation.T
    scene.body_faces = torch.tensor(slab.faces, dtype=torch.long, device=DEV)
    scene.body_fn = lambda t: slab_vertices
    flat = scene.rest.clone()
    flat[:, 1] += 0.003 - flat[:, 1].min()
    scene.positions = flat @ rotation.T
    return checked(Simulation(plan, cfg, scene, weights), "incline"), torch.tensor([-c, -s, 0.0], device=DEV)


def check_incline40(weights, K):
    sim, downhill = incline(weights, K, 40.0)
    sim.advance(90)
    v1 = float(sim.state.velocity.mean(0) @ downhill)
    sim.advance(90)
    v2 = float(sim.state.velocity.mean(0) @ downhill)
    a = math.radians(40.0)
    return {"accel_ratio": (v2 - v1) / (90 * sim.dt) / (GRAVITY * (math.sin(a) - FRICTION * math.cos(a)))}


def check_incline20(weights, K):
    sim, downhill = incline(weights, K, 20.0)
    sim.advance(150)
    start = sim.state.positions.mean(0)
    sim.advance(600)
    return {"slip_um_2s": 1e6 * float((sim.state.positions.mean(0) - start) @ downhill)}


def check_drape(weights, K):
    """Single sheet onto the sphere (no rotation): free fall over the first 0.1 s, then v_rms in the last s of 8."""
    sim, cfg = build("sphere", DRAPE, weights, K)
    sim.advance(30)  # the sheet starts 0.1 m above the sphere: contact at 0.143 s
    mass = sim.model.vertex_mass
    vy = float((sim.state.velocity[:, 1] * mass).sum() / mass.sum())
    row = {"freefall_v_ratio": vy / (-cfg.physics.gravity * 30 * sim.dt)}
    for second in range(8):
        acc = 0.0
        for _ in range(30):
            sim.advance(10)
            acc += float(free_speed(sim).square().mean())
    row["v_rms_last_mm_s"] = 1e3 * (acc / 30) ** 0.5
    row["finite"] = bool(torch.isfinite(sim.state.positions).all())
    return row


def check_swing(weights, K):
    """A 31x31 sheet pinned at two adjacent corners, released horizontal, 4 s (as in the iterations study)."""
    sim, cfg = build("jelly", SWING, weights, K)
    mass, g = sim.model.vertex_mass.double(), cfg.physics.gravity
    side = float(sim.scene.rest[:, 0].max() - sim.scene.rest[:, 0].min())
    unit = float(mass.sum()) * g * side / 2  # potential energy released when the sheet hangs straight down
    ys, energy = [], []
    for _ in range(1200):
        terms = sim.advance(1, measure=True)
        x, v = sim.state.positions.double(), sim.state.velocity.double()
        ke = 0.5 * float((mass * v.square().sum(1)).sum())
        pe = float((mass * x[:, 1]).sum()) * g
        energy.append(ke + pe + float(terms["stretching"]) + float(terms["bending"]))
        ys.append(float((mass * x[:, 1]).sum() / mass.sum()))
    ys, energy = np.array(ys), np.array(energy)
    low = ys.min()
    peaks = [i for i in range(5, len(ys) - 5) if ys[i] == ys[i - 5:i + 6].max() and ys[i] - low > 0.05 * (0.5 - low)]
    return {"return_height": float((ys[peaks[0]] - low) / (0.5 - low)) if peaks else None,
            "energy_rises": int((np.diff(energy) > 1e-7 * unit).sum())}


CHECKS = {"incline40": check_incline40, "incline20": check_incline20, "drape": check_drape, "swing": check_swing}


# ---------------------------------------------------------------- whole scenes

def run_scene(weights, K, name):
    """An example scene to its end, measured at its check_stride like infer.py's metrics.jsonl."""
    sim, _ = build(name, [], weights, K)
    plan, scene, state = sim.plan, sim.scene, sim.state
    steps = plan.get("steps", int(np.floor(float(scene.times[-1] - scene.times[0]) / sim.dt + 1e-7)))
    edge_max, depth = 0.0, 0.0
    row = {"steps": steps}
    try:
        while sim.state.frame < steps:
            sim.advance(min(plan["check_stride"], steps - sim.state.frame))
            m = compute_metrics(sim.state, sim.model, sim.solver, None, sim.body, {}, sim.dt, 0.0)
            edge_max, depth = max(edge_max, m["edge_max"]), max(depth, m.get("body_max_depth_mm", 0.0))
        row["completes"] = bool(torch.isfinite(sim.state.positions).all())
    except Exception as error:  # report the failure and go on with the next scene
        row.update(completes=False, failure=f"{type(error).__name__}: {str(error)[:160]}")
    row.update(reached=sim.state.frame, edge_max=edge_max, depth_mm=depth)
    return row


# ---------------------------------------------------------------- report

def table(result):
    Ks = result["iterations"]
    res = result["by_K"]
    lines = []

    def line(label, fn):
        cells = []
        for k in Ks:
            try:
                cells.append(fn(res[str(k)]))
            except (KeyError, TypeError, IndexError):
                cells.append("–")
        if any(c != "–" for c in cells):
            lines.append(f"| {label} | " + " | ".join(cells) + " |")

    g = lambda v: f"{v:.3g}"
    line("**bank residual, geomean of states** [vertex weights]", lambda r: g(r["bank"]["geomean"]))
    line("bank residual, geomean of per-state step medians", lambda r: g(r["bank"]["geomedian"]))
    line("bank residual, mean of states", lambda r: g(r["bank"]["mean"]))
    for name in BANK:
        line(f"bank: {name}", lambda r, n=name: g(r["bank"]["per_scene"][n]))
    line("bank windows blown up", lambda r: ", ".join(r["bank"]["blowups"]) or "0")
    line("40° slide: acceleration / exact", lambda r: f"{r['checks']['incline40']['accel_ratio']:.3f}")
    line("20° hold: slip in 2 s [µm]", lambda r: f"{r['checks']['incline20']['slip_um_2s']:.2f}")
    line("free fall 0.1 s: v / (g t)", lambda r: f"{r['checks']['drape']['freefall_v_ratio']:.4f}")
    line("swing: first return height / drop", lambda r: f"{r['checks']['swing']['return_height']:.3f}")
    line("swing: steps with energy rise (of 1200)", lambda r: str(r["checks"]["swing"]["energy_rises"]))
    line("drape 1 layer: v_rms last s of 8 [mm/s]", lambda r: f"{r['checks']['drape']['v_rms_last_mm_s']:.3f}")
    for name in SCENES:
        def cell(r, n=name):
            s = r["scenes"][n]
            head = "ok" if s["completes"] else f"FAIL@{s['reached']}"
            return f"{head} {s['edge_max']:.2f} / {s['depth_mm']:.1f}"
        line(f"{name}: completes, max stretch / depth [mm]", cell)
    header = "| metric | " + " | ".join(f"K={k}" for k in Ks) + " |\n|---|" + "---|" * len(Ks)
    return header + "\n" + "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", type=Path, default=RELEASED)
    p.add_argument("--iterations", default="5,8,10,15,30")
    p.add_argument("--out", type=Path)
    p.add_argument("--quick", action="store_true", help=f"K {QUICK['iterations']} (unless --iterations is given), "
                   f"bank + {QUICK['checks']} + {QUICK['scenes']}")
    p.add_argument("--parts", default="bank,checks,scenes")
    p.add_argument("--eager", action="store_true", help="bank on the eager solver path (solver.cuda_graph=false)")
    p.add_argument("--without", default="", help="bank scenes to leave out, e.g. trampoline: its optimizer groups "
                   "need the fused network, which a network with a coarse level does not have")
    p.add_argument("--make-bank", action="store_true")
    p.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                   help="override for every scene (e.g. solver.initialization=extrapolated); repeatable")
    a = p.parse_args()
    SET.extend(a.set)
    weights = a.weights.resolve()
    if a.make_bank:
        make_bank(weights)
        return
    Ks = [int(k) for k in a.iterations.split(",")]
    if a.quick and "--iterations" not in sys.argv:
        Ks = QUICK["iterations"]
    checks = QUICK["checks"] if a.quick else list(CHECKS)
    scenes = QUICK["scenes"] if a.quick else SCENES
    parts = a.parts.split(",")
    out = a.out or ROOT / "out/eval" / weights.stem
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((BANK_DIR / "manifest.json").read_text())
    FINGERPRINTS.update(manifest["fingerprints"])
    result = {"weights": str(weights), "weights_sha256": sha256(weights), "code": git_head(),
              "bank": {"weights_sha256": manifest["weights_sha256"], "K": manifest["K"], "code": manifest["code"]},
              "window": WINDOW, "burn_in": BURN_IN, "quick": a.quick, "eager": a.eager, "set": SET, "iterations": Ks,
              "by_K": {}, "seconds": {}}
    started = time.monotonic()
    for K in Ks:
        r = result["by_K"][str(K)] = {}
        t0 = time.monotonic()
        if "bank" in parts:
            r["bank"] = eval_bank(weights, K, a.eager, a.without.split(","))
        if "checks" in parts:
            r["checks"] = {}
            for c in checks:
                r["checks"][c] = CHECKS[c](weights, K)
                print(f"K={K} {c}: {r['checks'][c]}", flush=True)
                cleanup()
        if "scenes" in parts:
            r["scenes"] = {}
            for name in scenes:
                r["scenes"][name] = run_scene(weights, K, name)
                print(f"K={K} {name}: {r['scenes'][name]}", flush=True)
                cleanup()
        result["seconds"][str(K)] = round(time.monotonic() - t0, 1)
        (out / "eval.json").write_text(json.dumps(result, indent=1))  # partial results survive a crash
    result["seconds"]["total"] = round(time.monotonic() - started, 1)
    result["new_params"] = sorted(NEW_PARAMS)
    text = table(result)
    (out / "eval.json").write_text(json.dumps(result, indent=1))
    head = (f"`{weights.name}` (sha256 {result['weights_sha256']}), code {result['code']}, bank by "
            f"{manifest['weights_sha256']} at K={manifest['K']}; window {WINDOW} steps, first {BURN_IN} unscored"
            f"{', eager path' if a.eager else ''}{', quick' if a.quick else ''}"
            f"{''.join(f', --set {s}' for s in SET)}; {result['seconds']['total']:.0f} s"
            f"{'; parameters newer than the bank: ' + ', '.join(result['new_params']) if NEW_PARAMS else ''}\n\n")
    (out / "eval.md").write_text(head + text + "\n")
    print(head + text)


if __name__ == "__main__":
    main()
