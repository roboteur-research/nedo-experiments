"""Score a network checkpoint, or an engine change, on fixed conditions; compare scorings.

    eval_network.py --weights CKPT [--iterations 5,8,15,30] [--out DIR] [--repeats N] [--parts step,checks]
                    [--set solver.initialization=extrapolated ...]   # a solver option on top
    eval_network.py --compare BASELINE_DIR DIR [DIR ...]     # ratios to the baseline, marked against its noise
    eval_network.py --make-states                            # once per physics: the state set (eval_states.py)
    eval_network.py --make-rings1                            # x* of the set's steps on filter_rings 1 (R1_DIR)

`--set solver.filter_rings=1` scores on the contact physics the example scenes run (the set is frozen on rings 2
but jump and franka): every scene on rings 1, against the x* of the same states re-solved on rings 1
(ext/eval_states_v3_r1). Without it the set's own physics and x*, as always. Reports say which.

Writes DIR/eval.json (every run, per case) and DIR/eval.md. Run with the repo .venv, CUDA_VISIBLE_DEVICES and
TRITON_CACHE_DIR set (see CODE.md). It scores the code it is run from (any worktree); weights, the state set and
the baselines (out/eval/v3) are the main checkout's. Scenes are built from YAMLs frozen with the state set and
checked against its fingerprints. Scorings are comparable if they have the same `engine` (eval.json; the
committed nedo/, examples/scenes.py, infer.py): after a change there re-score the baseline, and rebuild the state
set if the change is to the physics (`step` then stops, saying so).

Parts (default: step,checks):
  step    one-step accuracy: for every saved state, ONE time step at K iterations against that step's converged
          answer (eval_states.py), as the share of the start guess's error that is left. Rows are groups of
          states: cloth stiffness x phase (free flight, smooth swinging and sliding, contact closing, rest,
          stacked sheets, kick = the first step after rest), cloth + tets, plastic, garment, franka. Never one
          mean over all of them: "all" is the geomean of the moving groups but franka and plastic, "ke<stiffness>"
          that of one stiffness. "all" hides trade-offs between stiffnesses and everything at rest.
  checks  closed-loop behaviour, each tied to a failure we have had, as value and pass / fail against CHECKS' bands
          (the range the converged engine gives, widened by its run-to-run spread).
  bank    the old score (30-step windows from ext/eval_bank, residual in vertex weights), for continuity.
  scenes  whole example scenes to the end: completes?, max edge stretch, max collider depth.
`--repeats N` runs everything N times; the spread is the noise `--compare` marks differences against, so score a
baseline with repeats (3-5) once.
"""
import argparse, json, math, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
from crossings import crossings, mesh_edges  # noqa: E402
from infer import Simulation, compute_metrics  # noqa: E402
from nedo.nn.network import MIN_LOG_SCALE  # noqa: E402
import eval_states as es  # noqa: E402
from eval_states import MAIN, RELEASED, cleanup, free_speed, geomean, git_head, restore, sha256  # noqa: E402

STATES = es.Frozen(es.STATES_DIR)
BANK = es.Frozen(MAIN / "ext/eval_bank")
SCENES = ["sphere", "crumple", "franka", "trampoline", "ballet", "two-layers"]
WITHOUT = []  # --without
GRAVITY = 9.81


# ---------------------------------------------------------------- one-step accuracy

def eval_step(weights, Ks, manifest):
    """{case: {K: {err_um, share, res, long}}} for every case of the state set."""
    out = {}
    for stem in dict.fromkeys(info["file"][:-3] for info in manifest["cases"].values()):
        scene, _, ke = stem.partition("-")
        if scene in WITHOUT:
            continue
        sim = es.build_scene(STATES, scene, int(ke) if ke else None, weights, Ks[0], eager=True)
        smooth = es.smoother(sim)
        for case in es.load_cases(stem, manifest):
            name, steps = f"{stem} {case['name']}", case["steps"][-len(case["stars"]):]
            if not manifest["cases"][name]["certified"]:
                continue
            snap, star = [(snap, star) for snap, star in zip(steps, case["stars"]) if es.certified(star)][-1]
            now = es.residual_at_star(sim, snap, star["x"])
            if now > 3 * star["res_star"] + 0.01:
                raise RuntimeError(f"{name}: its saved x* no longer solves the step (residual {now:.3g}, was "
                                   f"{star['res_star']:.3g} when the set was built): the physics changed; rebuild the "
                                   "set (--make-states) and re-score the baselines")
            out[name] = {str(K): es.score_case(sim, case, K, smooth) for K in Ks}
        del sim
        cleanup()
    return out


def step_weights(manifest, cases):
    """The rows of the step tables as {row: ({case: weight}, moving)}: a row's number is the weighted geomean of its
    cases'. A group weighs its cases equally; "all" (the moving groups but franka: chaotic, half of its states
    without x*, and plastic: x* known to 7-10 % only) and "ke<stiffness>" weigh their groups equally."""
    groups = {}
    for name, info in manifest["cases"].items():
        if name in cases:
            groups.setdefault(info["group"], []).append(name)
    rows = {f"{group} ({len(names)})": ({name: 1 / len(names) for name in names},
                                        all(manifest["cases"][name]["need_um"] >= es.MOVING_UM for name in names))
            for group, names in groups.items()}
    moving = {label: weights for label, (weights, moves) in rows.items()
              if moves and not label.startswith(("franka", "plastic"))}
    heads = {"all": moving, **{f"ke{ke}": {label: weights for label, weights in moving.items() if label.startswith(f"ke{ke} ")}
                               for ke in es.STIFFNESS}}
    heads = {label: ({name: weight / len(members) for weights in members.values() for name, weight in weights.items()}, True)
             for label, members in heads.items() if members}
    return {**heads, **rows}


def step_rows(manifest, step, K, cases=None):
    """{row: {err_um, share, long, res}} at K, from the scored cases (those also in `cases`, if given): weighted
    geomeans (`long`: mean) as `step_weights` says; `share` only for rows whose cases all move."""
    rows = {}
    for label, (weights, moves) in step_weights(manifest, set(step) if cases is None else cases & set(step)).items():
        mean = lambda key, f=math.log: sum(weight * f(step[name][str(K)][key]) for name, weight in weights.items())
        rows[label] = {"err_um": math.exp(mean("err_um")), "share": math.exp(mean("share")) if moves else None,
                       "long": mean("long", float), "res": math.exp(mean("res"))}
    return rows


# ---------------------------------------------------------------- behaviour checks

WATCH = 30  # steps between looks at the stretch and the collider depth


def look(sim, worst):
    """Keep the largest edge stretch and collider depth [mm] seen in `worst`."""
    m = compute_metrics(sim.state, sim.model, sim.solver, None, sim.body, {}, sim.dt, 0.0)
    worst["stretch"] = max(worst["stretch"], m["edge_max"])
    worst["depth_mm"] = max(worst["depth_mm"], m.get("body_max_depth_mm", 0.0))


def advance(sim, steps, worst):
    while steps > 0:
        sim.advance(min(WATCH, steps))
        steps -= WATCH
        look(sim, worst)


def rest_speed(sim, steps, worst):
    """v_rms [mm/s] of the free vertices over the next `steps` steps, sampled every 10."""
    squares = []
    for _ in range(steps // 10):
        advance(sim, 10, worst)
        squares.append(free_speed(sim).square().mean())
    return 1e3 * float(torch.stack(squares).mean().sqrt())


def com_speed(sim):
    mass = sim.model.vertex_mass[:, None]
    return 1e3 * float(((mass * sim.state.velocity).sum(0) / mass.sum()).norm())


def check_slide(weights, K, worst):
    """A sheet sliding down a 40 degree slope: acceleration over the exact g (sin - mu cos). Under-solved, it lags."""
    sim, downhill = es.incline(STATES, weights, K, 40.0)
    advance(sim, 90, worst)
    v1 = float(sim.state.velocity.mean(0) @ downhill)
    advance(sim, 90, worst)
    v2 = float(sim.state.velocity.mean(0) @ downhill)
    a = math.radians(40.0)
    return {"accel_ratio": (v2 - v1) / (90 * sim.dt) / (GRAVITY * (math.sin(a) - es.FRICTION * math.cos(a)))}


def check_swing(weights, K, worst, stiffness=()):
    """A 31x31 sheet pinned at two adjacent corners, released horizontal, 4 s: steps on which its mechanical energy
    rises (implicit Euler only loses energy; an inexact solve gains some), and how high it comes back."""
    sim, cfg = STATES.build("jelly", [*es.SWING, *stiffness], weights, K)
    mass, g = sim.model.vertex_mass.double(), cfg.physics.gravity
    side = float(sim.scene.rest[:, 0].max() - sim.scene.rest[:, 0].min())
    unit = float(mass.sum()) * g * side / 2  # potential energy released when the sheet hangs straight down
    ys, energy = [], []
    for step in range(1200):
        terms = sim.advance(1, measure=True)
        x, v = sim.state.positions.double(), sim.state.velocity.double()
        ke = 0.5 * float((mass * v.square().sum(1)).sum())
        pe = float((mass * x[:, 1]).sum()) * g
        energy.append(ke + pe + float(terms["stretching"]) + float(terms["bending"]))
        ys.append(float((mass * x[:, 1]).sum() / mass.sum()))
        if step % WATCH == 0:
            look(sim, worst)
    ys, energy = np.array(ys), np.array(energy)
    low = ys.min()
    peaks = [i for i in range(5, len(ys) - 5) if ys[i] == ys[i - 5:i + 6].max() and ys[i] - low > 0.05 * (0.5 - low)]
    return {"return_height": float((ys[peaks[0]] - low) / (0.5 - low)) if peaks else None,
            "energy_rises": int((np.diff(energy) > 1e-7 * unit).sum())}


def check_stiff_swing(weights, K, worst):
    """The same at 10x the membrane stiffness, where a network's step-scale control has gained energy."""
    return check_swing(weights, K, worst, ["material.tri_ke=100", "material.tri_ka=200"])


def check_drape(weights, K, worst):
    """One sheet onto the sphere: v_rms over the last of 8 s."""
    sim, _ = STATES.build("sphere", es.DRAPE, weights, K)
    advance(sim, 2100, worst)
    return {"rest_mm_s": rest_speed(sim, 300, worst)}


def check_cup(weights, K, worst):
    """The plastic cup: v_rms over 0.5 s, 2 s after the scene's end."""
    sim, _ = STATES.build("cup", [], weights, K)
    advance(sim, round(float(sim.scene.times[-1]) / sim.dt) + 450, worst)
    return {"rest_mm_s": rest_speed(sim, 150, worst)}


def check_crumple(weights, K, worst):
    """The crumpled sheet after its release: v_rms over the last of 10 s."""
    sim, _ = STATES.build("crumple", [], weights, K)
    advance(sim, 2700, worst)
    return {"rest_mm_s": rest_speed(sim, 300, worst)}


def check_can(weights, K, worst):
    """The crushed can, released at 3.2 s: rms speed of its centre of mass over 5.3-6.3 s, and that over the same
    of 3.3-4.3 s. It must slow down (a start guess that kept the acceleration of a mode the solve barely moves
    made it speed up and leave the ground)."""
    sim, _ = STATES.build("can", [], weights, K)

    def speed(steps):  # rms over `steps` steps, sampled every 10: the can rocks
        squares = []
        for _ in range(steps // 10):
            advance(sim, 10, worst)
            squares.append(com_speed(sim) ** 2)
        return math.sqrt(sum(squares) / len(squares))

    advance(sim, 990, worst)
    after_release = speed(300)
    advance(sim, 300, worst)
    return {"speed_mm_s": speed(300), "after_release_mm_s": after_release}


def check_trampoline(weights, K, worst):
    """The first ball on the trampoline: the share of its fall it comes back up (too little = numerical damping)."""
    sim, _ = STATES.build("trampoline", [], weights, K)
    ball = sim.model.groups == 1
    ys = [float(sim.state.positions[ball, 1].mean())]
    for step in range(300):
        sim.advance(1)
        ys.append(float(sim.state.positions[ball, 1].mean()))
        if step % WATCH == 0:
            look(sim, worst)
    low = int(np.argmin(ys))
    return {"recovered": (max(ys[low:]) - ys[low]) / (ys[0] - ys[low])}


def floor_watch(sim):
    """Hook the network of `sim` (eager path): per iteration, for every optimizer group and axis where the network
    put its log step scale at the floor, Q = dt² rms over the group's free vertices of (gradient / mass), over the
    step scale: how many times the floor's step the gradient asks for. Returns the list it fills, a (groups, 3)
    tensor per iteration, 0 where the scale is above the floor."""
    solver, model = sim.solver, sim.model
    dt = model.config.dt
    free = [start + (~model.pinned[start:end]).nonzero().flatten() for start, end in solver.group_bounds]
    rows, update = [], solver.network_update

    def network_update(inputs):
        out, history = update(inputs)
        a = inputs["gradient"][0]
        rms = torch.stack([(a[i] / model.vertex_mass[i, None]).square().mean(0).sqrt() for i in free])
        scale = history.log_scale[0]
        rows.append(torch.where(scale <= MIN_LOG_SCALE, dt * dt * rms / scale.exp(), 0.0))
        return out, history

    solver.network_update = network_update
    return rows


# Stalled: at the floor with Q above this. Healthy networks reach the floor only at rest, at Q <= 2e3; stalled ones
# sit there while the cloth slides at Q ~ 2e4 (the step's whole correction) and after a landing at 1e7-6e8 (CODE.md
# "Step-scale floor"). The cases below all move: a healthy network does not reach the floor in them.
STALL_Q = 1e4
# The cases of the stall check: (scene, steps). Eager, so kept short: a stall shows within the first landing.
STALL_CASES = {"slide": (("incline", None), 180), "slide, tri_ke 300": (("slope", 300), 180),
               "swing": (("swing", None), 450), "swing, tri_ke 100": (("swing", 100), 450)}


def check_stall(weights, K, worst):
    """Share of the iterations in which the step scale sits at its floor while the gradient asks for far more
    (Q > STALL_Q): a controller that does not climb out of the floor stops the solver (CODE.md "Step-scale
    floor"). The 40° slide and the pinned swing, on soft and stiff cloth, on the eager path."""
    out = {}
    for name, ((scene, ke), steps) in STALL_CASES.items():
        if scene == "incline":
            sim = es.incline(STATES, weights, K, 40.0, eager=True)[0]
        else:
            sim = es.build_scene(STATES, scene, ke, weights, K, eager=True)
        rows = floor_watch(sim)
        advance(sim, steps, worst)
        out[name] = float((torch.stack(rows) > STALL_Q).flatten(1).any(1).float().mean())
        del sim, rows
        cleanup()
    return out


# The cases of the crossings check: (scene, overrides of its recorded build, saved state (file, case), steps).
# Each starts from the state set's state at the impact (no crossing in it) and runs on `solver.filter_rings: 1`.
CROSSING_CASES = {"folded drape": ("sphere", es.DRAPE, ("drape-10", "impact"), 60),
                  "stack": ("sphere", [], ("stack-10", "impact"), 45),
                  "garment": ("jump", [], ("jump", "jumping"), 60)}
CROSSING_STATES = {}  # saved states, loaded once


def check_crossings(weights, K, worst):
    """Edges through triangles of the cloth (bench/crossings.py) at the end of a few steps of folding: one sheet
    landing on the sphere, 5 sheets landing on each other on it, the dancer's garment while she jumps. Counted
    on another thread while the next case runs."""
    counts = {}
    with ThreadPoolExecutor(1) as counter:
        for name, (config, overrides, (stem, case), steps) in CROSSING_CASES.items():
            if stem not in CROSSING_STATES:
                CROSSING_STATES[stem] = {c["name"]: c["steps"][0] for c in
                                         torch.load(es.STATES_DIR / f"{stem}.pt", weights_only=True)}
            plan, cfg, scene = STATES.load(config, [*overrides, "solver.filter_rings=1"], K)
            sim = STATES.check(Simulation(plan, cfg, scene, weights), " ".join([config, *overrides]),
                               exempt=["solver.filter_rings"])
            es.restore(sim, CROSSING_STATES[stem][case])
            advance(sim, steps, worst)
            faces = sim.model.faces.cpu().numpy()
            counts[name] = counter.submit(lambda x, f: len(crossings(x, f, mesh_edges(f))[0]),
                                          sim.state.positions.cpu().numpy(), faces)
            del sim
            cleanup()
        return {name: count.result() for name, count in counts.items()}


# check: (function, {value: (label, lowest and highest value that pass, "log" | "lin": how its noise is taken)}).
# The bands are around what the engine gives converged, in the comments (released network at K = 60, 2 runs; the
# stiff swing: K = 120 and 240, either network), wide enough for the run-to-run spread at K = 30.
CHECKS = {
    "slide": (check_slide, {"accel_ratio": ("40° slide: acceleration / exact", 0.97, 1.02, "lin")}),  # 0.998
    "swing": (check_swing, {"energy_rises": ("swing: steps with energy rise (of 1200)", 0, 0, "lin"),  # 0
                            "return_height": ("swing: first return height / drop", 0.77, 0.81, "lin")}),  # 0.790
    "stiff_swing": (check_stiff_swing, {
        "energy_rises": ("swing, tri_ke 100: steps with energy rise (of 1200)", 0, 0, "lin"),  # 0
        "return_height": ("swing, tri_ke 100: first return height / drop", 0.76, 0.79, "lin")}),  # 0.773-0.777
    "drape": (check_drape, {"rest_mm_s": ("drape: v_rms in the last s of 8 [mm/s]", 0, 0.05, "log")}),  # 0.011-0.012
    "cup": (check_cup, {"rest_mm_s": ("cup: v_rms 2 s after its end [mm/s]", 0, 1.0, "log")}),  # 0.32-0.40
    # 0.33-0.38; chaotic below K = 60 (K = 15: 0.06-2.6 over 5 runs), so one FAIL means little
    "crumple": (check_crumple, {"rest_mm_s": ("crumple: v_rms in the last s of 10 [mm/s]", 0, 1.5, "log")}),
    # 5.9-6.2 (extrapolated start: 60-1200)
    "can": (check_can, {"speed_mm_s": ("can: speed of its centre of mass, 5.3-6.3 s [mm/s]", 0, 30.0, "log")}),
    # 0.945-0.947
    "trampoline": (check_trampoline, {"recovered": ("trampoline: share of the ball's fall recovered", 0.93, 0.96, "lin")}),
    # released: 0 at every K (0.001: 3 iterations of the slide at K = 15)
    "stall": (check_stall, {name: (f"stall: share of iterations at the floor, {name}", 0, 0.001, "lin")
                            for name in STALL_CASES}),
    # released network, 4 runs at K = 5 / 8 / 15 / 30: 0 in all. Controls at K = 5 and 15: rings 2 (`--set
    # solver.filter_rings=2`) drape 8-34, stack 31-40, garment 7-8; DAT off drape 69-120, stack 1e4, garment 3-17
    "crossings": (check_crossings, {name: (f"crossings: {name}, edges through triangles", 0, 0, "lin")
                                    for name in CROSSING_CASES}),
}
WORST = {"stretch": ("largest edge stretch in the checks", 0, 3.2, "lin"),  # 2.87 (the cup under its punch)
         "depth_mm": ("largest collider depth in the checks [mm]", 0, 1.0, "lin")}  # 0


def eval_checks(weights, K):
    """{check: values}, plus `stretch`, `depth_mm` (the worst of all checks) and `failures` (checks that raised
    or ended non-finite: a blow-up)."""
    out, worst, failures = {}, {"stretch": 0.0, "depth_mm": 0.0}, []
    for name, (function, _) in CHECKS.items():
        if name in WITHOUT:
            continue
        started = time.monotonic()
        try:
            out[name] = function(weights, K, worst)
            if not all(v is None or math.isfinite(v) for v in out[name].values()):
                failures.append(name)
        except Exception as error:  # a diverged run can overflow buffers; that is a failed check, the rest go on
            out[name] = {"error": f"{type(error).__name__}: {str(error)[:160]}"}
            failures.append(name)
        out[name]["seconds"] = round(time.monotonic() - started, 1)
        print(f"K={K} {name}: {out[name]}, worst so far {worst}", flush=True)
        cleanup()
    return {**out, **worst, "failures": failures}


def check_rows(checks):
    """{label: (value or None, passes)} of one K, in table order; checks left out are left out."""
    rows = {}
    for name, (_, values) in CHECKS.items():
        for key, (label, low, high, _) in values.items() if name in checks else ():
            value = checks[name].get(key)
            rows[label] = (value, value is not None and low <= value <= high)
    for key, (label, low, high, _) in WORST.items():
        rows[label] = (checks[key], low <= checks[key] <= high)
    rows["checks that blew up"] = (len(checks["failures"]), not checks["failures"])
    return rows


# ---------------------------------------------------------------- the old score: windows from the state bank

WINDOW, BURN_IN = 30, 10
BLOWUP_STRETCH = 4.0


def bank_snapshot(sim, snap):
    """A snapshot of the bank (whole stick tables, no barrier load) in the form `restore` takes."""
    commit = int(snap["stick_state"][0])
    slots = (snap["stick_stamp"][commit & 1] == commit).nonzero().flatten()
    load = sim.solver.base_energy.barrier_load
    kept = ("frame", "positions", "velocity", "previous_velocity", "bending_state", "body_slip", "rest")
    return {**{k: snap[k] for k in kept},
            "barrier_load": None if load is None else torch.zeros_like(load).cpu(),
            "stick": {"state": snap["stick_state"], "slots": slots, "keys": snap["stick_keys"][commit & 1, slots],
                      "coords": snap["stick_coords"][commit & 1, slots]}}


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


def eval_bank(weights, K):
    """Restart from every state of the bank and run WINDOW steps at K; the first BURN_IN let the network's history
    settle, the rest are scored: mean over the steps of the residual (mean over free vertices of |g_i| / (m_i g)).
    A window that blows up (non-finite, or an edge stretched > 4x) is left out of the means. Franka's windows are
    chaotic (3-14x between runs): compare on `geomean_no_franka`."""
    manifest = json.loads((BANK.dir / "manifest.json").read_text())
    out = {}
    for name in manifest["scenes"]:
        if name in WITHOUT:
            continue
        bank = torch.load(BANK.dir / f"{name}.pt", weights_only=True)
        sim, _ = BANK.build(bank["config"], bank["overrides"], weights, K)  # one per scene, reused for its states
        recorded = residual_recorder(sim)
        states = []
        for snap, info in zip(bank["states"], manifest["scenes"][name]["states"]):
            restore(sim, bank_snapshot(sim, snap))
            rows, blew, reason = run_window(sim, recorded)
            states.append({"t": info["t"], "what": info["what"], "blowup": blew, "reason": reason,
                           "residual": float(np.mean(rows[BURN_IN:])) if not blew else None})
            print(f"  K={K} {name} t={info['t']}: residual {states[-1]['residual']} {reason}", flush=True)
            if blew:  # do not reuse a simulation that diverged
                del sim
                cleanup()
                sim, _ = BANK.build(bank["config"], bank["overrides"], weights, K)
                recorded = residual_recorder(sim)
        out[name] = states
        del sim
        cleanup()
    good = lambda names: [s["residual"] for n in names for s in out.get(n, ()) if not s["blowup"]]
    return {"states": out, "geomean": geomean(good(out)),
            "geomean_no_franka": geomean(good([n for n in out if n != "franka"])),
            "franka": geomean(good(["franka"])) if good(["franka"]) else None,
            "blowups": [f"{n}@{s['t']}" for n, v in out.items() for s in v if s["blowup"]]}


# ---------------------------------------------------------------- whole scenes

def run_scene(weights, K, name):
    """An example scene to its end, measured at its check_stride like infer.py's metrics.jsonl."""
    sim, _ = STATES.build(name, [], weights, K)
    plan, scene = sim.plan, sim.scene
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


# ---------------------------------------------------------------- report and comparison

def flat(manifest, run, K, cases):
    """One run's comparable numbers at K: {row: (value, "log" | "lin")}; the step rows from `cases` only."""
    rows = {}
    if "step" in run:
        rows.update({f"step: {label}": (row["err_um"], "log")
                     for label, row in step_rows(manifest, run["step"], K, cases).items()})
    if "checks" in run:
        checks = run["checks"][str(K)]
        for name, (_, values) in CHECKS.items():
            rows.update({label: (checks.get(name, {}).get(key), kind) for key, (label, _, _, kind) in values.items()})
        rows.update({label: (checks[key], kind) for key, (label, _, _, kind) in WORST.items()})
    if "bank" in run:
        bank = run["bank"][str(K)]
        rows.update({"bank residual, geomean without franka": (bank["geomean_no_franka"], "log"),
                     "bank residual, franka": (bank["franka"], "log"),
                     "bank residual, geomean of all states": (bank["geomean"], "log")})
    return rows


def table(header, Ks, rows):
    """Markdown table; rows = {label: [cell per K]}."""
    lines = [f"| {header} | " + " | ".join(f"K={k}" for k in Ks) + " |", "|---|" + "---|" * len(Ks)]
    return "\n".join(lines + [f"| {label} | " + " | ".join(cells) + " |" for label, cells in rows.items()])


def physics(overrides):
    """Which contact physics a scoring with these --set overrides ran and was compared with."""
    if es.RINGS1 in overrides:
        return f"physics: filter_rings 1 in every scene, x* from {es.R1_DIR.name}"
    return f"physics: the set's as frozen (filter_rings 2; jump, franka 1), x* from {es.STATES_DIR.name}"


def report(result, manifest):
    """eval.md of a scoring: the first run's numbers."""
    Ks, run = result["iterations"], result["runs"][0]
    text = [f"**{physics(result['set'])}**",
            f"`{Path(result['weights']).name}` (sha256 {result['weights_sha256']}), code {result['code']}, engine "
            f"{result['engine']}"
            f"{'' if result['engine'] == manifest['engine'] else ' (the states were built on ' + manifest['engine'] + ')'}"
            f"{''.join(f', --set {s}' for s in result['set'])}; {len(result['runs'])} run(s), the first shown; "
            f"seconds per part: {run['seconds']}"
            f"{'; parameters newer than the frozen scenes: ' + ', '.join(result['new_params']) if result['new_params'] else ''}"]
    g = lambda v: f"{v:.3g}"
    if "step" in run:
        by_K = [step_rows(manifest, run["step"], K) for K in Ks]
        cell = lambda row: f"{100 * row['share']:.3g} %" if row["share"] is not None else f"{row['err_um']:.2g} µm"
        text.append(table("one step: error left, % of the start guess's (µm where the start guess is the answer)",
                          Ks, {label: [cell(rows[label]) for rows in by_K] for label in by_K[0]}))
        text.append(table("one step: share of the error that is long-wave [%]", Ks,
                          {label: [f"{100 * rows[label]['long']:.0f}" for rows in by_K] for label in by_K[0]}))
        text.append(table("one step: residual [vertex weights]", Ks,
                          {label: [g(rows[label]["res"]) for rows in by_K] for label in by_K[0]}))
    if "checks" in run:
        by_K = [check_rows(run["checks"][str(K)]) for K in Ks]
        cell = lambda value, passes: ("–" if value is None else g(value)) + (" ok" if passes else " FAIL")
        text.append(table("behaviour check (pass band in CHECKS)", Ks,
                          {label: [cell(*rows[label]) for rows in by_K] for label in by_K[0]}))
    if "bank" in run:
        bank = [run["bank"][str(K)] for K in Ks]
        rows = {"bank residual, geomean without franka": [g(b["geomean_no_franka"]) for b in bank],
                "bank residual, franka": ["–" if b["franka"] is None else g(b["franka"]) for b in bank],
                "bank residual, geomean of all states": [g(b["geomean"]) for b in bank],
                "bank windows blown up": [", ".join(b["blowups"]) or "0" for b in bank]}
        text.append(table("old score [vertex weights]", Ks, rows))
    if "scenes" in run:
        cell = lambda s: ("ok" if s["completes"] else f"FAIL@{s['reached']}") + f" {s['edge_max']:.2f} / {s['depth_mm']:.1f}"
        text.append(table("scene: completes, max stretch / depth [mm]", Ks,
                          {name: [cell(run["scenes"][str(K)][name]) for K in Ks] for name in SCENES}))
    return "\n\n".join(text)


# Two-sided 99 % points of Student's t by degrees of freedom: how many sigma a difference must exceed when sigma
# itself comes from that few repeats (3 from 10 degrees on).
T99 = {1: 63.7, 2: 9.92, 3: 5.84, 4: 4.60, 5: 4.03, 6: 3.71, 7: 3.50, 8: 3.36, 9: 3.25}


def compare(directories):
    """Every scoring against the first: ratio (log rows) or `baseline -> value` (lin rows) per row and K, from the
    means over each one's runs; `*` = beyond the baseline's run-to-run noise at 99 % (it needs >= 2 runs; the
    checks, one number per run, need 5 or more to resolve much). Step rows are taken over the cases both scored."""
    results = [json.loads((Path(d) / "eval.json").read_text()) for d in directories]
    base = results[0]
    manifest = es.load_manifest(base["set"])
    transform = lambda value, kind: math.log(value) if kind == "log" else value
    g = lambda v: f"{v:.3g}"

    def numbers(result, K, cases=None):
        """{row: (kind, [transformed value per run])}; rows a run lacks (None) are left out."""
        runs = [flat(manifest, run, K, cases) for run in result["runs"]]
        return {label: (kind, [transform(run[label][0], kind) for run in runs])
                for label, (_, kind) in runs[0].items() if all(run[label][0] is not None for run in runs)}

    def noise(K, cases=None):
        """{row: (sigma of one run, its degrees of freedom)} of the baseline at K. A step row's from the variances
        of its cases over the runs: the cases are measured independently, so a row of n cases has n times the
        degrees of freedom of a single number."""
        runs = base["runs"]
        out = {label: (float(np.std(values, ddof=1)), len(runs) - 1) for label, (_, values) in numbers(base, K, cases).items()}
        step = [run["step"] for run in runs if "step" in run]
        for label, (weights, _) in step_weights(manifest, set(step[0]) if cases is None else cases).items() if step else ():
            variance = {name: float(np.var([math.log(s[name][str(K)]["err_um"]) for s in step], ddof=1)) for name in weights}
            out[f"step: {label}"] = (math.sqrt(sum(weight ** 2 * variance[name] for name, weight in weights.items())),
                                     len(weights) * (len(runs) - 1))
        return out

    print(f"baseline: {directories[0]} ({base['weights']}, code {base['code']}{''.join(' --set ' + s for s in base['set'])}), "
          f"{len(base['runs'])} runs; {physics(base['set'])}")
    if len(base["runs"]) > 1:
        rows = {}
        for K in base["iterations"]:
            kinds = numbers(base, K)
            for label, (sigma, _) in noise(K).items():
                rows.setdefault(label, []).append(f"{100 * sigma:.1f} %" if kinds[label][0] == "log" else g(sigma))
        rows = {label: cells for label, cells in rows.items() if len(cells) == len(base["iterations"])}
        print("\n" + table("run-to-run noise of the baseline, 1 sigma (% of the value; absolute for the checks without %)",
                           base["iterations"], rows))
    for directory, result in zip(directories[1:], results[1:]):
        Ks = [K for K in base["iterations"] if K in result["iterations"]]
        cases = set(base["runs"][0].get("step", ())) & set(result["runs"][0].get("step", ()))
        rows = {}
        for K in Ks:
            ours, theirs = numbers(result, K, cases), numbers(base, K, cases)
            sigmas = noise(K, cases) if len(base["runs"]) > 1 else {}
            for label, (kind, values) in ours.items():
                if label not in theirs:
                    continue
                a, b = theirs[label][1], values
                difference = float(np.mean(b) - np.mean(a))
                sigma, freedom = sigmas.get(label, (math.inf, 1))
                if kind == "log":  # three repeats can agree to 0.1 % by chance; no ratio within 1-2 % is marked
                    sigma = max(sigma, 0.005)
                beyond = abs(difference) > T99.get(freedom, 3.0) * sigma * math.sqrt(1 / len(a) + 1 / len(b))
                cell = f"{math.exp(difference):.3g}" if kind == "log" else f"{g(np.mean(a))} → {g(np.mean(b))}"
                rows.setdefault(label, []).append(cell + (" *" if beyond else ""))
        rows = {label: cells for label, cells in rows.items() if len(cells) == len(Ks)}
        print(f"\n{directory} ({result['weights']}, code {result['code']}{''.join(' --set ' + s for s in result['set'])}), "
              f"{len(result['runs'])} runs" + ("" if result["engine"] == base["engine"] else
                                                f"; engine {result['engine']}, NOT the baseline's {base['engine']}")
              + ("" if es.answers(result["set"]) == es.answers(base["set"]) else
                 f"; {physics(result['set'])}, NOT the baseline's: step rows compare different x*"))
        print(table("ratio to the baseline (step, bank, speeds) or baseline → value; * = beyond its noise", Ks, rows))


def make_states():
    if es.STATES_DIR.exists() and any(es.STATES_DIR.iterdir()):
        sys.exit(f"{es.STATES_DIR} exists; delete it to rebuild (then every baseline must be re-scored)")
    STATES.freeze(sorted({spec["config"] for spec in es.SCENES.values()} - {"incline"} | {"sphere", "jelly", "cup", *SCENES}))
    manifest = es.make_states(STATES)
    eval_checks(RELEASED, 15)  # records the fingerprints of what the checks and the whole-scene runs build
    for name in SCENES:
        STATES.build(name, [], RELEASED, 15)
        cleanup()
    (es.STATES_DIR / "manifest.json").write_text(json.dumps(manifest, indent=1))


def make_rings1():
    es.R1_DIR.mkdir()  # fails if it exists: delete it to rebuild (then every rings-1 baseline must be re-scored)
    manifest = es.make_rings1(STATES)
    (es.R1_DIR / "manifest.json").write_text(json.dumps(manifest, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", type=Path, default=RELEASED)
    p.add_argument("--iterations", default="5,8,15,30")
    p.add_argument("--out", type=Path)
    p.add_argument("--parts", default="step,checks", help="of step, checks, bank, scenes")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                   help="override for every scene (e.g. solver.initialization=extrapolated); repeatable")
    p.add_argument("--without", default="", help="scenes (of the state set, the bank) and checks to leave out, e.g. "
                   "trampoline (optimizer groups need the fused network: width 96, depth 1)")
    p.add_argument("--compare", nargs="+", type=Path, metavar="DIR", help="with one DIR: its eval.md again, from "
                   "its eval.json (after a change of the tables or the pass bands)")
    p.add_argument("--make-states", action="store_true")
    p.add_argument("--make-rings1", action="store_true", help=f"x* of the set's steps on rings 1, into {es.R1_DIR}")
    a = p.parse_args()
    torch.set_grad_enabled(False)
    if a.compare and len(a.compare) == 1:
        result = json.loads((a.compare[0] / "eval.json").read_text())
        text = report(result, es.load_manifest(result["set"]))
        (a.compare[0] / "eval.md").write_text(text + "\n")
        return print(text)
    if a.compare:
        return compare(a.compare)
    if a.make_states:
        return make_states()
    if a.make_rings1:
        return make_rings1()
    es.SET.extend(a.set)
    print(physics(es.SET), flush=True)
    WITHOUT.extend(a.without.split(","))
    weights = a.weights.resolve()
    Ks = [int(k) for k in a.iterations.split(",")]
    parts = a.parts.split(",")
    out = a.out or MAIN / "out/eval" / weights.stem
    out.mkdir(parents=True, exist_ok=True)
    manifest = es.load_manifest(es.SET)
    result = {"weights": str(weights), "weights_sha256": sha256(weights), "code": git_head(), "engine": es.engine(),
              "set": es.SET, "without": WITHOUT, "iterations": Ks, "states_engine": manifest["engine"], "runs": []}
    for _ in range(a.repeats):
        run = {"seconds": {}}
        for part in parts:
            started = time.monotonic()
            if part == "step":
                run["step"] = eval_step(weights, Ks, manifest)
            elif part == "checks":
                run["checks"] = {str(K): eval_checks(weights, K) for K in Ks}
            elif part == "bank":
                run["bank"] = {str(K): eval_bank(weights, K) for K in Ks}
            elif part == "scenes":
                run["scenes"] = {str(K): {name: run_scene(weights, K, name) for name in SCENES} for K in Ks}
            run["seconds"][part] = round(time.monotonic() - started, 1)
        result["runs"].append(run)
        (out / "eval.json").write_text(json.dumps(result, indent=1))  # finished runs survive a crash
    result["new_params"] = sorted(es.NEW_PARAMS)
    (out / "eval.json").write_text(json.dumps(result, indent=1))
    (out / "eval.md").write_text(report(result, manifest) + "\n")
    print(report(result, manifest))


if __name__ == "__main__":
    main()
