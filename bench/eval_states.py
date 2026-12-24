"""Saved simulation states with the converged answer of their next time step, and the one-step accuracy score.

A case is WARM_UP + MEASURED consecutive states of a scene and, for each of the last MEASURED, x*: the positions
the time step from that state converges to. x* belongs to the state (and the physics), not to a network, so it is
computed once, when the set is built (`eval_network.py --make-states`), by solvers that do not share a path:
REFERENCE_ITERATIONS iterations of two networks and, where the float64 `Mirror` of `residual_anatomy.py` models
the step (cloth without self-contact or plasticity), Newton on it. `ref_um` = the distance between the two that
agree best: what x* is known to.

Scoring a network at K iterations (`score_case`): it solves the step of every state of the case in turn on the
eager path, each from its saved state, so that its errors do not move the states; only its history (step scale,
last gradient and update) is carried from one to the next, starting from that of the run that made the states.
A state is put back with everything that makes its step what it is (`snapshot`; contacts are detected anew,
collider pose and pins follow from the frame). The measured steps are compared with x*; per case, geomeans over
them:
  err_um  rms distance of the free vertices from x* [um] (x 0.3 = the velocity error it leaves, mm/s at dt 1/300)
  share   err_um / need_um, need_um = the same distance for the default (adaptive) start guess: the share of the
          step's needed correction that is still missing. Meaningless where the start guess is already the answer
          (rest, free flight: `need_um` below MOVING_UM, about what x* is known to); read `err_um` there.
  long    the share of the error's power that is long-wave (survives SMOOTH averaging sweeps over mesh neighbours)
  res     the old score: mean |g_i| / (m_i g) at the end of the step [vertex weights]
Why the history is made this way (measured, CODE.md): the error of a step depends on the history it starts with
as much as on the network (a K = 60 history at a K = 5 step: 2-4x the error), so it has to be the candidate's own
at its K; from a run of its own the states would differ per candidate, and x* with them. Several measured steps
because right after a first contact one step's error at K = 5 moves 2-3x with details of the history.
What it cannot see: anything that needs more than one step to show (energy gain, drift, not coming to rest), and
the states a low-K run gets itself into. The behaviour checks of `eval_network.py` are for those.
"""
import gc, hashlib, json, math, shutil, subprocess, sys
from dataclasses import asdict, replace
from pathlib import Path

import torch
import trimesh
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from infer import Simulation, load_plan_and_scene  # noqa: E402
from nedo.state import Control, History, State  # noqa: E402

DEV = torch.device("cuda")


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


# The main checkout: weights, the state set and the baselines live there, also when this file is in a worktree.
MAIN = Path(git("rev-parse", "--path-format=absolute", "--git-common-dir")).parent
STATES_DIR = MAIN / "ext/eval_states_v3"
# x* of the same states' steps on `solver.filter_rings: 1` (the base config's since the set was frozen on 2), used
# by a scoring with --set RINGS1; built by `eval_network.py --make-rings1` (`make_rings1`)
R1_DIR = MAIN / "ext/eval_states_v3_r1"
RINGS1 = "solver.filter_rings=1"
RELEASED = MAIN / "checkpoints/2026-12-08.pt"
GENERATOR, GENERATOR_K = MAIN / "outputs/train-1m/weights_1000000.pt", 60  # the run the states are taken from
REFEREES = (GENERATOR, RELEASED)
REFERENCE_ITERATIONS = 400
WARM_UP, MEASURED = 3, 4
MOVING_UM = 5.0  # a case is "moving" if its start guess is at least this far from x* (at rest and in free flight
#                  it is < 2 um, about what x* is known to; in motion 6-510)
CERTIFIED = 0.1  # a moving step has an x* if it is known to this share of the start guess's distance from it
SMOOTH = 32  # sweeps of the long-wave filter: of a wave 12 / 24 / 48 edges long, 6 / 48 / 83 % of the power passes
SET = []  # --set overrides (section.key=value) applied to every scene; exempt from the fingerprint check
NEW_PARAMS = set()  # parameters the code has and the frozen fingerprints lack


def git_head():
    return git("rev-parse", "--short", "HEAD") + ("-dirty" if git("status", "--porcelain", "--untracked-files=no") else "")


def engine():
    """Identifies the code a score depends on besides the weights: the committed nedo/, examples/scenes.py and
    infer.py (short hashes), "-dirty" if one of them has uncommitted changes. Scorings are comparable, and the
    state set's x* valid, for the same engine (commits that do not touch these keep it)."""
    paths = ("nedo", "examples/scenes.py", "infer.py")
    ids = [git("rev-parse", "--short", f"HEAD:{path}") for path in paths]
    return "-".join(ids) + ("-dirty" if git("status", "--porcelain", "--untracked-files=no", "--", *paths) else "")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def cleanup():
    """Free dropped simulations and their GPU memory before the next build."""
    gc.collect()
    torch.cuda.empty_cache()


def free_speed(sim):
    return sim.state.velocity[~sim.model.pinned].norm(dim=1)


# ---------------------------------------------------------------- frozen scenes

class Frozen:
    """Scene YAMLs frozen in `directory/configs`, and in `directory/manifest.json` a fingerprint (mesh, resolved
    parameters) of every scene built from them. A later build that differs is an error: the code changed how the
    scene is made. Without a manifest the fingerprints are being recorded (the set is being made)."""

    def __init__(self, directory):
        self.dir = directory
        self.recording = not (directory / "manifest.json").exists()
        self.fingerprints = {} if self.recording else json.loads((directory / "manifest.json").read_text())["fingerprints"]

    def freeze(self, names):
        (self.dir / "configs").mkdir(parents=True)
        shutil.copy(ROOT / "config.yaml", self.dir / "configs/config.yaml")
        for name in names:
            plan = yaml.safe_load((ROOT / "examples/configs" / f"{name}.yaml").read_text())
            assert plan["base_config"] == "../../config.yaml", plan["base_config"]
            plan["base_config"] = "config.yaml"
            if "sequence" in plan:  # recorded scenes live in the main checkout's ext/
                plan["sequence"] = str((MAIN / "examples/configs" / plan["sequence"]).resolve())
            (self.dir / "configs" / f"{name}.yaml").write_text(yaml.safe_dump(plan, sort_keys=False))

    def load(self, config, overrides, K, eager=False):
        return load_plan_and_scene(self.dir / "configs" / f"{config}.yaml", DEV,
                                   [*overrides, *SET, f"solver.iterations={K}", f"solver.cuda_graph={not eager}"])

    def build(self, config, overrides, weights, K, eager=False):
        plan, cfg, scene = self.load(config, overrides, K, eager)
        return self.check(Simulation(plan, cfg, scene, weights), " ".join([config, *overrides])), cfg

    def check(self, sim, key, exempt=()):
        """`exempt`: parameters (section.key) the caller set on purpose, as --set ones."""
        m = sim.model
        tensors = [m.rest, m.faces] + ([m.tets] if getattr(m, "tets", None) is not None else [])
        mesh = hashlib.sha256(b"".join(t.detach().cpu().numpy().tobytes() for t in tensors)).hexdigest()[:16]
        params = {s: {k: v for k, v in asdict(getattr(sim.config, s)).items() if k not in ("iterations", "cuda_graph")}
                  for s in ("material", "physics", "solver")}
        found = {"mesh": mesh, "params": json.loads(json.dumps(params, default=str))}
        if self.recording:
            self.fingerprints[key] = found
            return sim
        ref = self.fingerprints[key]
        diffs = ["mesh"] if found["mesh"] != ref["mesh"] else []
        exempt = {entry.split("=", 1)[0] for entry in SET} | set(exempt)
        diffs += [f"{s}.{k}: {ref['params'][s][k]} -> {v}" for s, d in found["params"].items() for k, v in d.items()
                  if k in ref["params"][s] and ref["params"][s][k] != v and f"{s}.{k}" not in exempt]
        for s, d in found["params"].items():  # parameters the code added since: fine if their default is the old physics
            NEW_PARAMS.update(f"{s}.{k}={v}" for k, v in d.items() if k not in ref["params"][s])
        if diffs:
            raise RuntimeError(f"scene '{key}' differs from the one frozen in {self.dir} ({'; '.join(diffs)}): the "
                               "code changed since; rebuild the set and re-score the baselines")
        return sim


FRICTION = 0.6


def incline(frozen, weights, K, angle_degrees, overrides=(), eager=False):
    """tests/test_friction.py::_incline: a 20 cm sheet dropped 3 mm onto a slab tilted about z; downhill is -x.
    Returns (simulation, downhill unit vector)."""
    overrides = ["scene.layers=1", "scene.side=0.2", "scene.resolution=21", "scene.layer_gap=0.004",
                 "scene.layer_rotation_step_degrees=0", f"material.friction={FRICTION}",
                 f"material.cloth_friction={FRICTION}", *overrides]
    plan, cfg, scene = frozen.load("sphere", overrides, K, eager)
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
    sim = frozen.check(Simulation(plan, cfg, scene, weights), " ".join(["incline", str(angle_degrees), *overrides]))
    return sim, torch.tensor([-c, -s, 0.0], device=DEV)


# ---------------------------------------------------------------- snapshots

def snapshot(sim):
    """Everything a restart needs besides what the frame gives (collider pose, pins) and what is detected anew
    (contacts): the kinematic state, and the state kept in `Energy`: plastic `bending_state`, the stored collider
    slip, the load the collider barrier carried in the last iteration (friction reads it one iteration late), and
    the cloth-cloth stick points (the live slots of the table only). The network history is not kept."""
    energy, state = sim.solver.base_energy, sim.state
    clone = lambda t: None if t is None else t.detach().cpu().clone()
    stick = None
    if energy.stick_state.numel():
        commit = int(energy.stick_state[0])
        slots = (energy.stick_stamp[commit & 1] == commit).nonzero().flatten()
        stick = {"state": clone(energy.stick_state), "slots": slots.cpu(),
                 "keys": clone(energy.stick_keys[commit & 1, slots]), "coords": clone(energy.stick_coords[commit & 1, slots])}
    return {"frame": state.frame, "positions": clone(state.positions), "velocity": clone(state.velocity),
            "previous_velocity": clone(state.previous_velocity), "bending_state": clone(energy.bending_state),
            "body_slip": clone(energy.body_slip), "barrier_load": clone(energy.barrier_load), "stick": stick,
            "rest": clone(sim.model.rest)}


def restore(sim, snap):
    """Put a snapshot into a Simulation of the same scene. Energy state is written in place: a captured step graph
    holds pointers to it. A new State object makes the solver re-prepare (contacts, body planes) and start a fresh
    network history."""
    if not torch.equal(sim.model.rest.cpu(), snap["rest"]):
        raise RuntimeError("scene rebuilt differently from the snapshot's (rest shape / vertex order)")
    energy = sim.solver.base_energy
    for name in ("bending_state", "body_slip", "barrier_load"):
        if (getattr(energy, name) is None) != (snap[name] is None):
            raise RuntimeError(f"energy state {name} present in only one of snapshot / scene")
        if snap[name] is not None:
            getattr(energy, name).copy_(snap[name])
    if snap["stick"] is not None:
        stick = snap["stick"]
        commit, slots = int(stick["state"][0]), stick["slots"].to(DEV)
        energy.stick_stamp.fill_(-1)
        energy.stick_state.copy_(stick["state"])
        energy.stick_keys[commit & 1, slots] = stick["keys"].to(DEV)
        energy.stick_coords[commit & 1, slots] = stick["coords"].to(DEV)
        energy.stick_stamp[commit & 1, slots] = commit
    sim.state = State(snap["positions"].to(DEV), snap["velocity"].to(DEV),
                      previous_velocity=snap["previous_velocity"].to(DEV), frame=snap["frame"])
    sim.body = sim._scheduled_body = sim.scene.body_at(snap["frame"] * sim.dt)


# ---------------------------------------------------------------- one step, on the eager path

def next_control(sim):
    """The Control of the step after `sim.state` (as `Simulation._advance` builds it)."""
    t = (sim.state.frame + 1) * sim.dt
    body = sim.scene.body_at(t)
    pins = sim.scene.pins_at(t).to(body.device) if sim.solver.has_pins else None
    return Control(sim._scheduled_body, body, pins, None)


def walk(solver, state, target):
    """Move the prepared step's candidate to `target` through DAT, re-detecting on the way (as `Solver.prepare`)."""
    state.candidate = state.positions.detach()
    for _ in range(8):
        projection = solver.dat.project(state.collision_snapshot, target, state.candidate)
        state.candidate = projection.positions.detach()
        if not projection.needs_refresh[0]:
            break
        state.collision_snapshot = solver.detect(state.candidate)


def iterate(sim, control, iterations):
    for _ in range(iterations):
        sim.solver.accept(sim.state, sim.solver.iterate(sim.state, control, compute_energy=False))


def residual(sim, x):
    """Mean over free vertices of |g_i| / (m_i g) at x for the prepared step [vertex weights]; g without what the
    collider barrier carries."""
    free = ~sim.model.pinned
    g = sim.solver.network_inputs(sim.state, x)["gradient"][0]
    return float((g[free].norm(dim=1) / (sim.model.vertex_mass * sim.config.physics.gravity)[free]).mean())


def distance_um(sim, a, b):
    """rms distance of the free vertices between two float64 position sets [um]."""
    return 1e6 * float((a - b)[~sim.model.pinned].square().sum(1).mean().sqrt())


def open_step(sim, snap, history=None):
    """Restore `snap` and prepare its step (start guess in `sim.state.candidate`); the network starts with
    `history` (a `History`, not modified; None: its initial one). Returns the step's Control."""
    restore(sim, snap)
    sim.state.history = None if history is None else history.clone()
    control = next_control(sim)
    sim.solver.prepare(sim.state, control)
    return control


def smoother(sim):
    """field (N, 3) -> its long-wave part: SMOOTH sweeps of averaging every vertex with its mesh neighbours."""
    model = sim.model
    edges = model.edges if model.graph_edges is None else model.graph_edges
    index, other = torch.cat((edges[:, 0], edges[:, 1])), torch.cat((edges[:, 1], edges[:, 0]))
    degree = torch.zeros(len(model.rest), dtype=torch.float64, device=DEV).index_add_(
        0, index, torch.ones(len(index), dtype=torch.float64, device=DEV)).clamp_min(1.0)[:, None]

    def smooth(field):
        for _ in range(SMOOTH):
            field = 0.5 * field + 0.5 * torch.zeros_like(field).index_add_(0, index, field[other]) / degree
        return field

    return smooth


def geomean(values):
    return math.exp(sum(math.log(v) for v in values) / len(values))


def certified(star):
    """Whether a measured step has an x*: at rest (the start guess within MOVING_UM of it) always, in motion if
    the solvers agree on it to CERTIFIED of the start guess's distance. Else they did not converge (franka's
    dragged states, the can) or the step has more than one answer; such a step is not scored."""
    return star["need_um"] < MOVING_UM or star["ref_um"] <= CERTIFIED * star["need_um"]


def score_case(sim, case, K, smooth):
    """The case at K iterations (see the top of this file): {err_um, share, res, long}, geomeans over the measured
    steps with a certified x* (`long`: mean)."""
    sim.solver.config = replace(sim.solver.config, iterations=K)
    free = ~sim.model.pinned[:, None]
    history = History(*(t.to(DEV) for t in case["history"]))
    rows, first = [], len(case["steps"]) - len(case["stars"])
    for index, snap in enumerate(case["steps"]):
        iterate(sim, open_step(sim, snap, history), K)
        history = sim.state.history
        if index >= first and certified(case["stars"][index - first]):
            star, x = case["stars"][index - first], sim.state.candidate
            error = (x.double() - star["x"]) * free
            err = distance_um(sim, x.double(), star["x"])
            rows.append((err, err / star["need_um"], residual(sim, x),
                         float(smooth(error).square().sum() / error.square().sum())))
    err, share, res, long = zip(*rows)
    return {"err_um": geomean(err), "share": geomean(share), "res": geomean(res), "long": sum(long) / len(long)}


def residual_at_star(sim, snap, x):
    """The engine's residual at x (an x*, float64) for the step of `snap`. Far above the value stored when the set
    was built = x* no longer solves the step: the physics changed, rebuild the set."""
    open_step(sim, snap)
    if sim.solver.dat is not None:
        walk(sim.solver, sim.state, x.float())
    return residual(sim, x.float())


# ---------------------------------------------------------------- the state set

DRAPE = ["scene.layers=1", "scene.settle_seconds=10"]  # one sheet falls onto the sphere (touches at 0.143 s)
CAP = [*DRAPE, "scene.side=0.6", "scene.resolution=31"]  # covers only the top of the sphere: no folds
SWING = ["scene.pin=two_corners", "scene.sheet_height=0.5", "scene.resolution=31", "scene.balls=[]"]
STIFFNESS = (10, 100, 300)  # tri_ke of the cloth scenes below marked `sweep` (tri_ka = 2 tri_ke)
# scene: config (or "incline", the 40 degree slope), overrides, `generate`: overrides of the run that makes the
# states only, and cases {name: (time [s], phase)} in order of time. Group of a case = "ke<tri_ke> <phase>" in a
# sweep, else "<group> <phase>"; a group is either all moving or all at rest. The case `kick` is the case before
# it with a bump of upward velocity (0.5 m/s at the sheet's centre, 0.1 of its width wide): the first step
# after rest.
SCENES = {
    "drape": dict(config="sphere", overrides=DRAPE, sweep=True, cases={
        "fall": (0.05, "free"), "touch": (0.15, "closing"), "impact": (0.2, "closing"), "slide": (0.5, "smooth"),
        "rest": (5.0, "rest")}),
    "cap": dict(config="sphere", overrides=CAP, sweep=True, cases={
        "impact": (0.19, "closing"), "slide": (0.34, "smooth"), "rest": (5.0, "rest"), "kick": (5.0, "kick")}),
    "swing": dict(config="jelly", overrides=SWING, sweep=True, cases={"fall": (0.3, "smooth"), "rise": (0.75, "smooth")}),
    # the swing loses only 14 % per period to implicit Euler: its rest state is made with global drag
    "hang": dict(config="jelly", overrides=SWING, generate=["physics.damping_rate=3.0"], sweep=True, cases={
        "rest": (12.0, "rest"), "kick": (12.0, "kick")}),
    "slope": dict(config="incline", overrides=[], sweep=True, cases={"slide": (0.3, "smooth")}),
    "stack": dict(config="sphere", overrides=[], sweep=True, cases={  # 5 sheets; the sphere turns from 2 s
        "touch": (0.16, "stacked"), "impact": (0.25, "stacked"), "draping": (0.5, "stacked"),
        "turning": (3.0, "stacked"), "hold": (5.5, "rest")}),
    "trampoline": dict(config="trampoline", overrides=[], group="cloth+tet", cases={
        "falling": (0.1, ""), "impact": (0.3, ""), "rebound": (0.6, ""), "bouncing": (2.0, ""), "rolling": (3.5, "")}),
    "crumple": dict(config="crumple", overrides=[], group="plastic", cases={
        "squeeze": (1.0, ""), "compact": (2.0, ""), "pressed": (2.7, "rest"), "release": (3.9, ""),
        "rest": (6.0, "rest")}),
    # no x* (`certified`): 400 iterations of either network leave the can at a residual of 8-19 vertex weights
    "can": dict(config="can", overrides=[], group="plastic", cases={"crush": (1.2, ""), "released": (3.6, "")}),
    "jump": dict(config="jump", overrides=[], group="garment", cases={
        "standing": (0.5, ""), "jumping": (3.5, ""), "stretched": (6.0, "")}),
    # no x* for `carried fast` and `stretched` (cloth dragged by the gripper: residual 2-94 after 400 iterations)
    "franka": dict(config="franka", overrides=[], group="franka", cases={
        "dropped": (0.5, ""), "carried fast": (5.5, ""), "manipulated": (16.5, ""), "near rest": (21.5, "rest"),
        "stretched": (26.5, "")}),
}


def build_scene(frozen, scene, ke, weights, K, eager, generating=False):
    spec = SCENES[scene]
    overrides = [*spec["overrides"], *(spec.get("generate", []) if generating else [])]
    if ke is not None:
        overrides += [f"material.tri_ke={ke}", f"material.tri_ka={2 * ke}"]
    if spec["config"] == "incline":
        return incline(frozen, weights, K, 40.0, overrides, eager)[0]
    return frozen.build(spec["config"], overrides, weights, K, eager)[0]


def make_cases(sim, spec):
    """Run the scene and save every case: `steps` = WARM_UP + MEASURED consecutive states ending `MEASURED - 1`
    steps after the case's time, `history` = the run's network history at the first, `measured` = how many of
    the last get an x* (a kick: only the kicked state)."""
    cases = []
    for name, (t, _) in spec["cases"].items():
        if name == "kick":
            rest = sim.model.rest
            distance = (rest - rest.mean(0)).norm(dim=1) / (rest.amax(0) - rest.amin(0)).max()
            bump = (0.5 * torch.exp(-0.5 * (distance / 0.1) ** 2) * ~sim.model.pinned).cpu()
            state = {**cases[-1]["steps"][-1], "velocity": cases[-1]["steps"][-1]["velocity"].clone()}
            state["velocity"][:, 1] += bump
            cases.append({**cases[-1], "name": name, "steps": [*cases[-1]["steps"][:-1], state], "measured": 1})
            continue
        sim.advance(round(t / sim.dt) - WARM_UP - sim.state.frame)
        history = sim.state.history
        case = {"name": name, "steps": [snapshot(sim)], "measured": MEASURED,
                "history": tuple(t.cpu() for t in (history.last_gradient, history.last_update, history.log_scale))}
        for _ in range(WARM_UP + MEASURED - 1):
            sim.advance(1)
            case["steps"].append(snapshot(sim))
        cases.append({**case, "v_rms_mm_s": 1e3 * float(free_speed(sim).square().mean().sqrt()),
                      "edge_max": float(sim.model.edge_ratios(sim.state.positions).max())})
    return cases


def reference(sims, snap):
    """x* of the step of `snap`: {x (float64), need_um, ref_um, ref (who agreed), res_star, ...}.
    Candidates: REFERENCE_ITERATIONS iterations of each simulation's network from the default start guess, and
    Newton on the float64 mirror of the step from the first of them where the mirror models the step. x* is the
    mirror's if it is one of the two candidates closest to each other, else the network's with the lower residual."""
    from residual_anatomy import Mirror, SelfContact, check_mirror  # imports this module

    found, note = {}, None
    for label, sim in sims.items():
        control = open_step(sim, snap)
        start = sim.state.candidate.double()
        iterate(sim, control, REFERENCE_ITERATIONS)
        found[label] = (sim.state.candidate.double(), residual(sim, sim.state.candidate))
    first, sim = next(iter(sims.items()))
    model = sim.model
    if model.tets is None and sim.solver.base_energy.bending_state is None and len(model.rest) <= 4000:
        mirror = Mirror(sim, sim.state)
        try:
            check_mirror(sim, sim.state, mirror)
            found["newton"] = (mirror.newton(found[first][0]), None)
        except (SelfContact, RuntimeError) as why:
            note = str(why)[:120]
    labels = list(found)
    gaps = {(a, b): distance_um(sim, found[a][0], found[b][0]) for i, a in enumerate(labels) for b in labels[i + 1:]}
    pair = min(gaps, key=gaps.get)
    best = "newton" if "newton" in pair else min(pair, key=lambda label: found[label][1])
    return {"x": found[best][0].cpu(), "ref": f"{best} ({' = '.join(pair)})", "ref_um": gaps[pair],
            "need_um": distance_um(sim, start, found[best][0]), "mirror": note,
            "gaps_um": {" - ".join(k): v for k, v in gaps.items()},
            "res_iterated": {label: r for label, (_, r) in found.items() if r is not None},
            "res_star": residual_at_star(sim, snap, found[best][0])}


def summary(stars):
    """A case's measured steps in the manifest: how many are `certified` (0: the case is not scored), and over
    those (all, if none is) the start guess's distance from x*, what x* is known to, the residual at it."""
    good = [s for s in stars if certified(s)]
    shown = good or stars
    return {"certified": len(good), "need_um": geomean([s["need_um"] for s in shown]),
            "ref_um": max(s["ref_um"] for s in shown), "res_star": max(s["res_star"] for s in shown),
            "res_iterated": max(max(s["res_iterated"].values()) for s in shown),
            "ref": sorted({s["ref"] for s in shown}), "mirror": sorted({s["mirror"] for s in stars if s["mirror"]})}


def make_scene(frozen, scene, ke):
    """Build the cases of one scene (at one stiffness, or None) into `frozen.dir`; returns their manifest entries."""
    spec, stem = SCENES[scene], scene if ke is None else f"{scene}-{ke}"
    sim = build_scene(frozen, scene, ke, GENERATOR, GENERATOR_K, False, generating=True)
    cases = make_cases(sim, spec)
    del sim
    cleanup()
    sims = {w.stem: build_scene(frozen, scene, ke, w, 15, True) for w in REFEREES}
    entries = {}
    for case in cases:
        case["stars"] = [reference(sims, snap) for snap in case["steps"][-case["measured"]:]]
        t, phase = spec["cases"][case["name"]]
        info = {"file": f"{stem}.pt", "group": f"{spec.get('group') or f'ke{ke}'} {phase}".strip(), "t": t,
                "v_rms_mm_s": case["v_rms_mm_s"], "edge_max": case["edge_max"], **summary(case["stars"])}
        entries[f"{stem} {case['name']}"] = info
        print(json.dumps({f"{stem} {case['name']}": {k: v for k, v in info.items() if k != "file"}}), flush=True)
    torch.save(cases, frozen.dir / f"{stem}.pt")
    del sims
    cleanup()
    return entries


def make_states(frozen):
    """Build the set into `frozen.dir` (STATES_DIR): one file per scene and stiffness; returns the manifest."""
    manifest = {"generator": str(GENERATOR), "generator_sha256": sha256(GENERATOR), "K": GENERATOR_K,
                "referees": [str(w) for w in REFEREES], "reference_iterations": REFERENCE_ITERATIONS,
                "code": git_head(), "engine": engine(), "cases": {}, "fingerprints": frozen.fingerprints}
    for scene, spec in SCENES.items():
        for ke in STIFFNESS if spec.get("sweep") else (None,):
            manifest["cases"].update(make_scene(frozen, scene, ke))
    return manifest


def answers(overrides):
    """The directory of the x* (and manifest) a scoring with these --set overrides is compared with: the set's own,
    on each scene's frozen physics (filter_rings 2; jump, franka 1), or with RINGS1 R1_DIR's."""
    return R1_DIR if RINGS1 in overrides else STATES_DIR


def load_manifest(overrides):
    return json.loads((answers(overrides) / "manifest.json").read_text())


def load_cases(stem, manifest):
    """The cases of one scene file, x* on the GPU: the set's or, for the stems `manifest` (R1_DIR's) lists as
    `rebuilt`, R1_DIR's x* (and states, where regenerated)."""
    cases = torch.load(STATES_DIR / f"{stem}.pt", weights_only=True)
    if stem in manifest.get("rebuilt", ()):
        rebuilt = torch.load(R1_DIR / f"{stem}.pt", weights_only=True)
        assert [c["name"] for c in cases] == [c["name"] for c in rebuilt], stem
        cases = [{**case, **new} for case, new in zip(cases, rebuilt)]
    return [{**case, "stars": [{**star, "x": star["x"].to(DEV)} for star in case["stars"]]} for case in cases]


def frozen_rings(frozen, scene):
    """`solver.filter_rings` of a scene of the set as frozen."""
    config = "sphere" if SCENES[scene]["config"] == "incline" else SCENES[scene]["config"]
    plan = yaml.safe_load((frozen.dir / "configs" / f"{config}.yaml").read_text())
    base = yaml.safe_load((frozen.dir / "configs" / plan["base_config"]).read_text())
    return plan.get("solver", {}).get("filter_rings", base["solver"]["filter_rings"])


def make_rings1(frozen):
    """R1_DIR: the set's cases on `solver.filter_rings: 1`, for every scene file frozen on rings 2 (`rebuilt`; those
    frozen on rings 1, jump and franka, stay the set's: `kept`). A case whose states hold no crossing keeps its
    states, with x* re-solved on rings 1 (`reference`, same referees). A case whose states hold crossings (edges
    through triangles sharing no vertex: creases rings 2 let cross, which rings 1 would not have made) is
    `regenerated`: made anew by the generator's run on rings 1, with its x* (a kick after it too).
    `<stem>.pt`: per case {name, stars}, regenerated ones also {steps, history, measured}. The manifest's case
    entries are what scoring reads, plus `crossings` [(all, one ring apart)] per scored state and `on_v3_states`:
    on the set's own states, the rings-1 x*'s distance from the set's (`v3_um`, largest; `v3_share` = over the
    rings-1 `need_um`, geomean), the set's x* in the rings-1 residual (`res_v3`) and the crossings in the states,
    at the set's x* and at the rings-1 x*. Returns the manifest."""
    from concurrent.futures import ThreadPoolExecutor
    from crossings import Topology, crossings, mesh_edges

    v3 = json.loads((STATES_DIR / "manifest.json").read_text())
    manifest = {"rings": 1, "states": str(STATES_DIR), "states_engine": v3["engine"], "generator": v3["generator"],
                "K": GENERATOR_K, "referees": v3["referees"], "reference_iterations": REFERENCE_ITERATIONS,
                "code": git_head(), "engine": engine(), "rebuilt": [], "kept": [], "cases": {}}
    SET.append(RINGS1)
    pool = ThreadPoolExecutor(4)
    for stem in dict.fromkeys(info["file"][:-3] for info in v3["cases"].values()):
        scene, _, ke = stem.partition("-")
        ke = int(ke) if ke else None
        if frozen_rings(frozen, scene) == 1:
            manifest["kept"].append(stem)
            manifest["cases"].update({n: info for n, info in v3["cases"].items() if info["file"] == f"{stem}.pt"})
            continue
        referees = lambda: {w.stem: build_scene(frozen, scene, ke, w, 15, True) for w in REFEREES}
        sims = referees()
        sim = next(iter(sims.values()))
        assert sim.config.solver.filter_rings == 1
        faces = sim.model.faces.cpu().numpy()
        edges = mesh_edges(faces)
        topology = Topology(faces, edges, len(sim.model.rest))

        def count(positions):  # [(all, one ring apart)] crossings at each of the positions
            hops = [topology.rings(*found[:2]) for found in
                    pool.map(lambda x: crossings(x.cpu().numpy(), faces, edges), positions)]
            return [(int(len(h)), int((h == 1).sum())) for h in hops]

        cases = torch.load(STATES_DIR / f"{stem}.pt", weights_only=True)
        states = {case["name"]: count([snap["positions"] for snap in case["steps"]]) for case in cases}
        crossed = {case["name"] for case in cases if any(n for n, _ in states[case["name"]])}
        crossed |= {case["name"] for before, case in zip(cases, cases[1:]) if case["name"] == "kick" and before["name"] in crossed}
        fresh = {}
        if crossed:
            del sims, sim
            cleanup()
            generator = build_scene(frozen, scene, ke, GENERATOR, GENERATOR_K, False, generating=True)
            fresh = {case["name"]: case for case in make_cases(generator, SCENES[scene]) if case["name"] in crossed}
            del generator
            cleanup()
            sims = referees()
            sim = next(iter(sims.values()))
        out = []
        for case in cases:
            name, measured = f"{stem} {case['name']}", case["steps"][-case["measured"]:]
            stars = [reference(sims, snap) for snap in measured]
            v3_um = [distance_um(sim, star["x"].to(DEV), old["x"].to(DEV)) for star, old in zip(stars, case["stars"])]
            res_v3 = [residual_at_star(sim, snap, old["x"].to(DEV)) for snap, old in zip(measured, case["stars"])]
            good = [i for i, star in enumerate(stars) if certified(star)] or range(len(stars))
            on_v3 = {"need_um": geomean([stars[i]["need_um"] for i in good]), "v3_um": max(v3_um[i] for i in good),
                     "v3_share": geomean([v3_um[i] / stars[i]["need_um"] for i in good]),
                     "res_v3": max(res_v3[i] for i in good), "crossings": states[case["name"]],
                     "crossings_x_v3": count([old["x"] for old in case["stars"]]),
                     "crossings_x_r1": count([star["x"] for star in stars])}
            entry, info = {"name": case["name"], "stars": stars}, {"crossings": states[case["name"]]}
            if case["name"] in fresh:
                new = fresh[case["name"]]
                entry.update(steps=new["steps"], history=new["history"], measured=new["measured"],
                             stars=[reference(sims, snap) for snap in new["steps"][-new["measured"]:]])
                info = {"v_rms_mm_s": new["v_rms_mm_s"], "edge_max": new["edge_max"],
                        "crossings": count([snap["positions"] for snap in new["steps"]])}
            out.append(entry)
            manifest["cases"][name] = {**v3["cases"][name], **info, **summary(entry["stars"]),
                                       "regenerated": case["name"] in fresh, "on_v3_states": on_v3}
            print(json.dumps({name: {k: v for k, v in manifest["cases"][name].items() if k != "file"}}), flush=True)
        torch.save(out, R1_DIR / f"{stem}.pt")
        manifest["rebuilt"].append(stem)
        del sims, sim
        cleanup()
    return manifest
