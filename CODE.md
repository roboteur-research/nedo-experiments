# NeDO engine — state of the code

Goal: physically plausible, real-time (3080-class) deformable simulation built on NeDO
(Neural Deformable Optimizer, https://zhoujingyu.com/nedo/). Rigid bodies come from MuJoCo, coupled through contact; not NeDO-rigid.

The repo root is a vendored copy of the upstream standalone (github.com/zhojyu/nedo @ 7fdfb8c, Apache-2.0);
the first commit is pristine upstream, so `git diff 864cf92` = our changes.

## Layout

- `nedo/` — the engine (upstream + our changes). `infer.py` runs a scene YAML → `outputs/<name>/rollout.npz`;
  its `Simulation` class (scene build + `advance(steps)`) is shared with the viewer. `render.py` → mp4, fixed camera
  (`render.center`, or fitted to the whole rollout; a wide frame if the motion travels sideways).
  `train.py`/`nedo/train` = upstream cloth-only training. Data in `ext/datasets/` (`train.yaml` points there;
  `prepare_data.py` writes `nedo_garments/` and the motion cache into it). Changes: fewer host syncs — SMPL
  `parents` stays on the CPU (smplx indexed a list with it), small host→GPU copies are pinned + async
  (`batch.device_tensor`), see "Training step" below; opt-in inference physics in the training step
  (`train.barrier`, `stick`, `damping`, "Training on the solver we run"); the batch kernels compile with the
  inference modules' options (upstream had `fuse_fp` off there, a rounding-level change of the default).
  CUDA graphs in training: destroying a graph frees the cuBLAS workspaces of its capture stream, which other
  graphs captured on that stream replay with (`CUDAGraph::reset`). A pool stream per optimizer capture wrapped
  onto the buckets' capture stream after 32 captures and crashed 1M-step runs (Xid 31 write fault at the
  workspace). `torch.cuda.Stream()` is never ours alone (32 pool streams, round robin), so each family of graphs
  captures on a stream of its own, never destroyed (`warp_utils.exclusive_stream`): the batch buckets (never
  destroyed), the optimizer graph (recaptured after each dynamic-path step), the contact-query graphs (one per
  detector; destroyed only with their detector, which the pool keeps). `tests/test_train_bounds.py`.
- `view.py` — interactive viewer (viser, in the browser). See below.
- `examples/scenes.py`, `examples/configs/*.yaml` — scenes. Ours: `cup`, `crumple`, `can` (plasticity),
  `jelly`, `trampoline` (cloth + tets), `rigid-trampoline` (+ MuJoCo bodies).
- `tests/test_*.py` (plastic, mixed, rigid, friction, damping, bending, integrator, solver_defects,
  train_bounds, train_physics, graph_streams, collider_barrier, coarse, eval_states, crossings, scale_raise) — plain-python tests (no
  pytest installed), also pytest-compatible. `test_integrator` imports `bench/model_dynamics.py` (float64
  reference), `test_crossings` `bench/crossings.py`.
  `tests/run.py` runs them, a process per file, and prints the time of each file and test.
- `bench/`
  - `run_standalone.py` — runs configs sequentially (whole rollouts, outputs, renders), flags GPU contention.
    `--tag=-x --extra=" --set a.b=c"` for variants. Its steps/s include infer.py's metrics; for timing use:
  - `step_time.py` — ms per step per scene and phase, alone on GPU 1 (takes the lock per A/B pair, checks for
    other processes), with counts (iterations, detections, pairs, graph builds). A/B of two trees
    (`--a-root/--b-root`) or overrides (`--b-set`), alternated run by run, ratio with a 95 % interval. Per run
    also the largest edge stretch at the end and, flagged ANOMALY, any seconds at > 3× the run's median step
    time. Every scene runs to its end (jelly to 2.8 of 4 s). See "Measurements".
  - `shape_report.py` — bbox extent and mean |dihedral| over time; the shape-retention metric.
  - `crossings.py ROLLOUT_DIR...` — does anything pass through anything: edges through triangles of the
    deformable mesh per saved frame (float64 signed volumes), between components or within one by rings
    apart, depth. ~10 s for sphere's 181 frames on 16 cores. See "Self-contact between near neighbours".
  - `eval_network.py` — scores a checkpoint or an engine change and compares scorings; `eval_states.py` — its
    saved states with their converged steps, and the one-step score (see "Network evaluation").
  - `residual_anatomy.py` — one step taken apart against its converged solution (see "What limits convergence").
  - `model_dynamics.py` — dynamics checks (free flight, pendulum, elastic modes, spin, energy, mass) as a
    measured-vs-theory table: engine at K = 15…120 against its own float64 reference (same model, converged
    implicit Euler / implicit midpoint), which splits integrator damping from solver error. ~5–10 min.
    `INTEGRATOR=bdf2` runs engine and reference with BDF2; `KS=15,30,60` picks the iteration counts.
  - `bench_newton.py`, `newton_sphere_layers.py` — newton-neural timing (comparison only).
- `.venv/` (gitignored) — what we run with. `./setup_env.sh` builds it self-contained from `requirements.lock`
  (the exact package set: torch 2.14.1+cu126, warp 1.18.0, triton 3.8.0, viser 1.1.1, mujoco-core 4.2.0, …)
  on a uv-managed CPython 3.14.8 in `.python/`; only `uv` is needed on the machine. The interpreter brings its
  own headers, which Triton needs to compile its launcher stub (a venv on a system Python without the `-dev`
  package fails at the first kernel). `environment.yml` is upstream's looser list; the lock is what counts.
- `ext/` (gitignored): `nedo-standalone/` (pristine upstream), `newton-neural/` (PR #8 @ c810b38, own `.venv`), `nedo-examples/` (assets),
  `dl/nedo.pdf|txt` (paper).
- `out/` (gitignored) — collected videos. `outputs/` (gitignored) — run outputs.

## Running

```
export CUDA_VISIBLE_DEVICES=1 TRITON_CACHE_DIR=$HOME/.cache/triton   # GPU 1 is ours (0 trains); ~/.triton is read-only
PY=.venv/bin/python
$PY bench/run_standalone.py --render crumple        # or: $PY infer.py --config ... --weights checkpoints/2026-12-08.pt --output ...
$PY tests/run.py                                     # every test file, a process each, timed; or: tests/run.py friction rigid
$PY bench/step_time.py --b-root ../other-worktree    # step time A/B (see "Measurements"); takes the GPU 1 lock itself
$PY view.py --config examples/configs/crumple.yaml --probe 0.04   # then open http://<host>:8080
```

Timings only count alone on the GPU: `bench/step_time.py` holds our GPU lock and checks for other processes.
`infer.py` refuses to overwrite an output dir (the bench runner deletes it first).
`infer.py --set section.key=value` overrides scene YAML entries.
Test suite: 16 files, ~2.5 min alone on the GPU (3.6 min on a shared one; per file 4–24 s, of which ~2 s
imports and ~1 s process start and exit; slowest tests: bending's resolution sweep 11 s, train_physics' bucket
path 12 s (compiles), integrator's BDF2 checks 5–6 s each, train_bounds' 40 recaptures 7 s). Cheap enough to run
whole; no fast subset.

## How the solver works

Per step: inertial prediction → K fixed iterations of {analytic energy gradient → GNN (1 mean-aggregation block,
width 96, 113,574 params, FP16 fused Triton) → `exp(log_scale)·direction` update → DAT truncation
(penetration-free)} → `v=(x_new-x)/dt`. No line search, no Hessian. The net sees only gradients and its own last
update, so new energies work zero-shot. Contact = cubic penalty + smoothed Coulomb friction
(with a static regime, ours, see "Coming to rest"). The network sets its own step scale, raising it by at most one
e-fold per iteration; where it asks for all of that, the raise is what a secant along the last move measures
(ours, `solver.scale_raise`, see "Step scale after rest").

Inference runs as one CUDA graph per step (`nedo/solver/graph.py`), GPU-resident across steps. Consequence:
anything that must happen every step has to be a kernel captured in that graph — host-side per-step code does not
run in the resident path. Step logic exists three times: eager (`Solver.step`), graph (`IterationGraph`), and the
co-sim solvers (`DeformableBody`, `JointBody`).
Each step graph object captures on a stream that no other live one holds (`warp_utils.owned_stream`: exclusive
streams, recycled once the owner is gone), not on a shared family stream: destroying a graph frees the cuBLAS
workspace of its capture stream (see training, above), the step graphs come and go independently (viewer rebuilds,
recapture on contact overflow, eval scenes), and with a non-fused network they use cuBLAS. On PyTorch's pool
streams the 32nd rebuild freed a live graph's workspace (Xid 31; `tests/test_graph_streams.py`). The fused
network uses no cuBLAS, so the shipped checkpoints were not exposed. Contact-query graphs share one stream.
Every capture (inference and training) runs with automatic GC off (`warp_utils.no_gc`): a collection inside a
capture that frees a dropped graph in a reference cycle destroys it, which CUDA forbids while a stream is
capturing ("operation not permitted when stream is capturing", the capture fails). `eval_network.py` used to
turn GC off for this; the viewer was exposed on rebuilds. `test_graph_streams.py` covers both.
Runs are not bitwise reproducible: two identical runs differ after the first step (sphere 1 µm, trampoline 9,
rigid-trampoline 18) and drift apart by cm within 300 steps.

Time integrator (`physics.integrator`, default `euler`): implicit Euler minimises |x − x̂|²_M / (2 dt²) + U(x),
x̂ = x + dt v. `bdf2` (ours, plain solver only; `DeformableBody`, `JointBody` and training raise) minimises the same
with dt² → β dt², β = 4/9, x̂ = 4/3 x − 1/3 x_prev + dt (8/9 v − 2/9 v_prev), and ends the step with
v = (3 x_new − 4 x + x_prev) / (2 dt). Gravity stays in U; forces, friction (displacement over the step),
Kelvin–Voigt damping, stick, plasticity and DAT are per step and unchanged. Mechanics:
- Global drag `damping_rate` c is implicit under BDF2 (force −c M v_new): x̂'s velocity part and β scale by
  1/(1 + ⅔ c dt) (`Solver.bdf2_drag`, `step_beta`); decay rate c, as Euler's exp(−c dt) per step gives.
- `Energy.inertia_dt` (dt or √β dt) is the only dt the inertia kernels see; `Solver.prepare` sets it per step,
  so a captured graph bakes the value it was captured with.
- The first step has no history: it is implicit Euler, run eagerly (`Solver.step`), so the graph is only
  ever captured for BDF2 steps. `State.previous_positions` (kept for both integrators) is the history; in the graph
  it is a resident tensor written by `_maybe_finish`.
- `body_wrench` gets the step displacement / dt as "velocity" (friction needs the displacement). The wrench is
  f(x_new); applied over dt it is the change of M (3 v − v_prev) / 2, which sums to the momentum change, so the
  MuJoCo coupling stays momentum-consistent. The viewer's grab spring is a physical N/m and is unchanged.

Colliders are kinematic triangle meshes (`body_at(t)` vertex positions; MuJoCo bodies are fed in the same way);
cloth–body contact is penalty against
per-step frozen planes, one per connected collider component. The planes are also a barrier (ours, next section).

## Collider barrier (ours)

A vertex's contact plane against a collider component (closest point at the collider's end-of-step pose, outward
normal, frozen for the step) is a hard one-sided constraint: no free vertex ends a step closer to it than
`BARRIER_GAP` = 0.1 contact radii. The penalty layer in front of it is unchanged, so resting cloth (gap ~1.95 of
2 mm) never meets it. Plain solver, eager and graph. Four parts (kernels in `nedo/collision/body.py`, called
from `Solver.prepare` / `network_inputs` / `evaluate_update` and `IterationGraph.prepare` / `iteration`):

- `Solver.hold_outside`: the start guess and every proposal of the network are moved out to the gap, before
  DAT. The order matters: the half-space is convex and DAT only shortens the move from a position inside it, so
  both guarantees hold. DAT can leave a vertex short of the barrier (cloth pinched between a collider and cloth).
  The start guess is held outside whichever it is (adaptive, extrapolated: after `predict` has chosen), and the
  walk to it detects ahead towards the held guess.
- `swept_plane` in the body query (`swept=True`): the nearest surface of the moved collider is the wrong side
  once a thin collider has moved more than half its thickness into a vertex, or right over it. Sign of that:
  the plane, carried back by the collider's displacement, lies in front of where the vertex started. The plane
  is then the first face on the vertex's way relative to the collider (a ray from x + motion to x), facing the
  start, if that face's own motion took it over the vertex (another limb of a deforming body in between does
  not count). A static collider never gets there.
- `Solver.release_held`: at a held vertex the gradient's part into the plane is taken out before the network
  sees it, and kept in `Energy.barrier_load` (N, components) [N]. Without this the loads the barrier carries
  own the network's gradient normalisation and the rest goes unsolved (an 8 kg cube resting on 9 vertices kept a
  residual of 12 % of its weight). `barrier_load`, one iteration late, counts in `body_wrench` (so MuJoCo gets
  the whole reaction) and in friction (`_barrier_friction`; the penalty alone carries at most 0.81 k r per
  vertex, 1.6 N at the defaults, and that cube slid off a 20° slope). `Energy.evaluate` leaves that friction
  work out. `bench/eval_network.py` scores the gradient after it.
- `Solver.mark_exempt`, once per step (`mark_let_go`): the barrier leaves alone pins and the ends of every
  cloth edge that a collider has got through or that is stretched beyond `BARRIER_YIELD` = 2 rest lengths.
  Needed because the barrier is per vertex: a collider feature thinner than the cloth's cells (fingers
  through the ballet skirt; in `two-layers` a 4 mm thin part of the body mesh against 8 mm cells) gets between
  vertices, the cloth is then held on both sides of it, stays caught and is stretched. The penalty alone lets
  it back through, as it always did. "Got through": the ends' contact planes of one component face away from
  each other (normals > 120° apart; at 90°, a box's edge, cloth just lies around a corner) and each end is
  behind the other's plane. Both criteria are needed, per-step edge stretch over whole runs:
  - `ballet`, where the right hand catches the skirt at step ~1650 on any code: before the barrier an edge
    beyond 10 rest lengths in 16 of 32 runs, for 1–96 steps (median 27), 35–410 edges beyond 2 at once, gone
    at the end (≤ 9 edges beyond 2). With the stretch limit alone 2 of 33 runs kept the skirt on the hand to
    the end (680 edges beyond 2). With both: 15 of 24 beyond 10, for 4–191 steps (median 32), 35–400 edges
    (one run 1600), none caught at the end (≤ 11 edges).
  - `two-layers` (body catches the garment at step ~280): peak 3.5–7.5 before the barrier (12 runs), 3.3–5.9
    with both (24 runs); without the stretch limit 4 of 24 beyond 10 and one never let go (73 at step 900;
    without either, 125 at the end of one run of ~35). No edge of one layer through a triangle of the other
    at the end of any run. Stretch limits 3 and 4 let 2 and 1 of 12 runs reach 17–24.
  Solids are not exempt: nothing gets through them, and a box corner stretches a soft ball's surface beyond 2
  (the ball then slipped 1 mm in).

Off while training unless `train.barrier` ("Training on the solver we run"), and under `JointBody` /
`DeformableBody`: their colliders are DAT primitives, so joint DAT is the barrier there (vertex–face and edge–edge).

Guaranteed: a vertex of a solid, or of cloth none of whose edges is let go (above), against the plane it
started the step in front of. That is the collider itself where it is convex or flat, at any speed, for
static, animated and MuJoCo-driven colliders, at any K (a projection, not a solve). Not covered:
- Cloth edges and faces against collider edges and corners: a 5 mm plate falling edge-on passes between the
  vertices of 1 cm cells; an edge between two held vertices dips h²/8R into a sphere. On dancers thin body
  parts still get through the cloth and catch it for 0.1–0.6 s, as before the barrier (above).
- Concave parts of one connected collider mesh. There is one plane per component per step, so a vertex sliding
  along a floor enters a wall of the same mesh by up to a step's travel (7 / 15 mm at 3 / 6 m/s, unchanged from
  before) and is put back the next step if the wall is thicker than twice that. Floor and wall as two meshes
  are exact.
- Open collider meshes (inside is by ray parity, as before); a vertex that starts a run inside a collider
  (pushed out through the nearest surface in one step, with the velocity that gives).

Measured, before → after (`tests/test_collider_barrier.py`; both the released and the 1M network):
- 0.9 kg ball of E = 1e6 Pa at 2 m/s on a collider plate: lowest vertex 10 mm deep at K = 15 (through a 10 mm
  plate), 17–25 mm at K = 8 with 19–72 vertices left under a 10 / 5 mm plate → 0.2 mm above it (the barrier
  gap) at K = 30, 15, 8.
- Sheet thrown at a static 5 mm plate at 10 m/s, K = 8: all of it through → none (at K = 15 the penalty held).
- 5 mm plate rising through a falling sheet at 2, 4, 8 m/s: the whole sheet under it → carried, never closer
  than 0.2 mm, K = 15 and 8. A 5 mm MuJoCo plate dropped flat on the trampoline: through to the ground →
  caught at 0.2 and 0.5 kg. At 1 kg it still goes through: cloth wrapped around a thin rim has the plate
  between its vertices like cloth around a finger, and is let go (with the stretch limit alone that plate
  was caught, at an edge stretch of 2.03).
- 8 kg cube of E = 1e6 Pa on 9 or 25 vertices: 2.2 / 0.5 mm inside the ground → 0.2 mm above, reaction =
  weight to 0.01 % (the penalty's share 19 / 51 %), holds on a 20° slope; rest speed 0.07 mm/s (was 0.002–0.013).
  Gaps inside the layer (sheets, lighter cubes) are the same to the µm.
- Scenes, compared before the got-through rule and the merge of 59a3695 (sphere, franka, cup, can, crumple,
  rigid-trampoline, breakdancing × 3; jump, rumba, ballet, two-layers × 3; jelly, trampoline, squishy-ball,
  teapot-flat, basketball × 1): all complete; resting gaps (1st percentile of the vertices in contact to
  0.05 mm), rest positions and shape within the run-to-run spread. Largest depth below the nearest body
  surface on the dancers (check steps): jump 2.0–26 → 0.7–2.8 mm, ballet 5.6–7.9 → 2.2–4.7, two-layers
  6.7–7.3 → 1.3–5.1 (what is left: concave parts, cloth under cloth, let-go vertices). On the code as it is:
  13 scenes once (all complete, stretch and depth as before), ballet × 24 and two-layers × 8 to the end
  (above), the state bank ("Network evaluation"), and `rigid-trampoline` × 6, where 1–4 ball or cloth
  vertices used to be 0.1–2.2 mm inside the box or the capsule in 1–4 of 241 saved frames (exact shape
  test): none.
- Seen on the way, not changed: the signed distance's single parity ray called a vertex centimetres outside a
  box "inside" 3 times in the ~10⁸ queries of the per-frame checks of these runs (an exact box test says
  outside). The solver asks for the sign far less often (it is cached while a vertex has moved less than its
  distance), but the barrier takes such a sign at its word, as the penalty did.
- A ball's bounce (`bench/model_solids_contact.py`): the soft one as before (energy kept 0.27, momentum error
  of the reported wrench 3.8 % at K = 15, 0.2 % at 30). The stiff one hits a wall instead of a 2 mm cushion:
  keeps 0.15 / 0.11 / 0.09 at K = 15 / 30 / 60 (was 0.20 / 0.16 / 0.15), wrench error 33 / 30 / 15 % (53 / 26
  / 7): at high K the barrier's share, one iteration late, is the less accurate.
Cost: two more kernels per iteration (2.5–3.3 µs each whatever the size) and one per step, ~80–100 µs per step
at K = 15 (the kernels alone, best of 60 replays). Whole scenes alone on the GPU, against the code before it
(`bench/step_time.py`, "Measurements"): sphere +3.1 %, crumple +7.4 %, trampoline +2.6 %, rigid-trampoline
+3.2 % (intervals ±0.7–2 %); breakdancing (path unchanged) none at ±2.8 %.

## Self-contact between near neighbours (`solver.filter_rings`, `rest_exclusion_radius`)

Cloth–cloth contact and DAT see only the pairs detection lists. `filter_rings: 2` (base config, training)
leaves out pairs one ring apart (a vertex and a triangle at a neighbour of it, edges whose ends are neighbours),
`1` only pairs sharing a vertex. Left out, a pair has no penalty and no DAT, so it can pass through: DAT's
guarantee holds for the listed pairs only. `bench/crossings.py` counts edges through triangles in a rollout.
- `sphere` on rings 2 (legacy bending, 22 mm cells): crossings in 95 % of the frames, 50–110 at worst, all
  one ring apart (none further, none between layers), up to 16 mm deep (median 4): the two sides of a crease
  one cell wide, folded 130–175°, mostly within 2 rows of a sheet's border, on the ground and over the
  sphere. From the landing (0.33 s), new ones while the sphere turns, 29 of 186 still there at the end. Not
  the solve (K = 60: the same), not the collider barrier (off: the same), not the stack (one sheet: fewer,
  12–36 at worst); 10× the bending stiffness or rings 1 remove all of them (3 runs each).
- Rings 1 puts pairs that touch in the rest shape into contact for good: the ballet garment has 37 vertex–
  triangle pairs one ring apart closer than the contact radius (slivers); pushed apart, the skirt there is
  60 mm off within 0.1 s. `rest_exclusion_radius` (any detector; was tets only) leaves out the pairs closer
  than it in the rest shape. Grid scenes need none (one ring apart is ≥ h/√2: sphere 15.6 mm, crumple 3.5).
- `sphere: filter_rings 1`: 0 crossings (17 runs of 6–10 s). Step time, rest after the turn (0.016–0.018 vs
  0.016–0.025 mm/s, 4 runs each) and the 5-layer drape's rest at 8 s (9 of 10 at 0.013–0.015 mm/s, one at
  0.11; rings 2: 9 at 0.013–0.016, one at 0.23) unchanged.
- `ballet: filter_rings 1, rest_exclusion_radius 0.002` (= contact radius): crossings in 75–84 % of the
  frames, 100–130 at worst (2 mm median depth) → none in 12 of 17 runs, 1–2 frames in 4, 15 frames with ≤ 3
  at once in one (those at a sliver, i.e. excluded pairs; the others not looked at). The skirt's first
  0.2 s as close to rings 2 as two rings-2 runs are to each other; stretch peaks in the same spread; 2–3 %
  slower (6.67–7.13 s vs 6.41–6.79 for the 13 s scene; pairs one ring apart within the 7 mm query radius).
  The hand's catch at ~5.6 s held the skirt to the end in 1 of 17 runs (622 edges beyond 2; 0 of 9 on
  rings 2 here, 0 of 24 before): chance or not, not known.
- Not fixed, rings 2: the co-simulated scenes (`breakdancing`, `basketball`, `kick`, own detector in
  `collision/joint.py`) cross one ring apart in nearly every frame. Not looked into: `rumba` (stitched
  panels, rings 1) and `kick` count crossings between components and, in rumba, 2–6 rings apart (seams?).
  None: `two-layers`, `jump`, `franka` (already rings 1), `trampoline`, `jelly`, `crumple`, `cup`, `can`,
  `rigid-trampoline`.
- `bench/eval_network.py` does not see either change (its scenes are frozen with rings 2): on this code its
  step rows are 0.85–1.06 of the released network's baseline ("all" 0.98–1.00), none beyond noise (1 run).
- Base config and training stay on rings 2: cells near the contact radius (`can`: one ring apart 1.5 mm) need
  the rest exclusion too, and the eval state set is frozen on 2. Creases this tight are also a bending-model
  question (legacy bending at 22 mm cells lets a hinge fold flat).

## Cloth + tets in one scene (ours)

One mesh, one solve, one contact set: `TetModelBuilder(..., cloth_faces=, groups=)` builds a `Model` whose `faces`
are the cloth triangles followed by the tets' boundary triangles (zero rest area, so no membrane energy).
Cloth–tet contact is then ordinary self-contact (DAT + penalty), two-way by construction.

- `Energy.cloth_faces` (count of faces with area > 0) replaces upstream's "tets ⇒ no cloth elasticity".
- Optimizer groups (`Model.groups`, `Scene.groups`): per-vertex body id, contiguous runs, no edges across.
  `FusedOptimizer` (`nedo/nn/fused.py`) gives each group its own gradient normalisation, pool and step scale
  (`history.log_scale` is `(1, groups, 3)`), in the same four kernel launches: every kernel program works on a
  tile of one group, read from a tile table (`_tiles`). With one group the table is skipped at compile time and
  the output is bitwise upstream's; with several it equals separate per-group networks up to summation order.
  Needed: with upstream's single normalisation a ball hitting the ground wrecks the solve of a sheet that does not
  even touch it (14 cm error at 100 iterations; with groups it matches the sheet-only solve to < 0.5 mm).
- Vertex order: `reorder_scene` sorts by (group, Morton). Pinned scenes are not reordered, so their generator must
  emit groups contiguously.
- Scene YAML: `material` = cloth, `tet_material` = tets (a tet-only scene keeps upstream's `material` = tets).
  Friction for all contact comes from `material`.
- Scenes: `jelly` (sheet drapes over a soft ball, a second ball lands on it), `trampoline` (two balls on a
  border-pinned sheet); both from `_jelly_scene`. Balls (`_soft_ball`): geodesic surface relaxed to equal
  area per vertex, BCC interior, Delaunay, ODT-smoothed, remaining slivers removed by moving interior vertices;
  deterministic, ~1 s at 10 cells (1391 vertices, 6277 tets, 1280 surface triangles; min dihedral 21°, radius
  ratio ≥ 0.42; the cube-mapped grid it replaced had 0.7° and 48 µm tets). An icosahedron face points down: the
  per-vertex contact penalty makes the resting height depend on orientation (~0.1 mm), so a ball set down off a
  minimum rolls into one.
- Not covered: mixed scenes under `DeformableBody`/`JointBody`; groups in the non-fused (training) network path;
  cloth and tets sharing vertices (glued) need both in one group.
- `bench/mixed_report.py` — signed distance of body vertices to the cloth over a rollout (penetration check).

## Rigid bodies via MuJoCo (ours)

`rigid: {mjcf: <inline MJCF>}` in a scene YAML. `nedo/rigid.py` `RigidWorld` owns the MuJoCo model (`mujoco-core`
4.2.0, CPU, ~8 µs/step) and turns every geom into a triangle mesh appended to the scene's colliders. MuJoCo does
everything rigid (joints, rigid–rigid and rigid–ground contact); NeDO sees moving kinematic colliders.
The MJCF is run y-up with the solver's dt and gravity; a geom is one collider component.

- Reaction: `Solver.body_wrench(state)` → per collider component, contact + friction force and torque about the
  origin, from the body-contact planes of the last step (`solver.last_body_contact`) — the same terms the vertex
  gradient uses, plus what the collider barrier carries (`Energy.barrier_load`, one iteration late).
  Checked: bodies at rest load the ground with their weight to 0.1 %, also where the barrier carries them.
- Exchange per step (`Simulation.advance`): `rigid.predict()` (step under last step's wrench) → deformable step
  against the predicted poses → `rigid.correct(wrench)` (restore, redo the step under the wrench the deformables
  just produced). The plain one-step-late version gains energy at every contact (a sphere dropped from 0.45 m
  rebounded to 0.52, 0.61, 0.72 m); with the corrector rebounds decay for 10 g … 1 kg spheres and settled bodies
  carry 0.99–1.01 × their weight. A 5 mm plate dropped flat from 0.45 m onto the sheet (it used to fall through)
  comes back to 0.444–0.450 m at 0.2 kg (6 runs) and 0.337–0.339 at 0.5 kg, lower each time; the cloth around
  its rim is let go by the barrier (72 vertices), and at 1 kg the plate goes through.
- A diverged MuJoCo state raises (MuJoCo itself would only log to `MUJOCO_LOG.TXT` and reset to the initial
  state — seen once, with the one-step-late coupling).
- Consequences: one host round trip and GPU sync per step (no multi-step graph batches), so a rigid scene runs
  slower than its deformable part alone (rigid-trampoline 2.64 ms per step, 1.26× real time, vs trampoline
  1.61 ms, 2.07×; the scenes differ, see "Measurements").
- Limits: body contact is deformable-vertex against collider-triangle only, so a sharp rigid corner can pass
  between cloth vertices; box colliders are 12 triangles. Rigid scenes need the plain solver (no co-sim bodies).
  Not tried: joints/actuators (should just work, MuJoCo-side), very stiff stacks (rigid on cloth on ground).

## Elastoplastic bending (ours)

Paper eq. 16, per hinge: `Φ = min_dp k/2 (θ − p − dp)² + kH/2 (α + |dp|)² + k θy |dp|`.

- `Material.bend_yield` (rad, None = elastic), `bend_hardening` (H), `bend_rest_shape` (rest angles from the rest
  mesh instead of flat — needed for shells like the can).
- State: `Energy.bending_state[h] = (rest angle p, yield half-width θy + Hα, H)`. Empty array = flat elastic, i.e.
  upstream behaviour bit-for-bit in the formula; training path untouched.
- `plastic_return` in `nedo/energy/kernels.py` is the closed-form return map, used inside `bending()` so the
  gradient is that of the incremental potential.
- `plastic_flow` commits `p`, yield at end of step. Three call sites: `Solver.finish`, `Solver._finalize_resident`,
  and `_maybe_plastic_flow` inside the captured graph (gated like `_maybe_finish`).
- The state lives in `Energy`, not `State`: one solver = one trajectory. On a contact-buffer overflow the resident
  batch is replayed from the host state with plastic state already advanced; harmless (flow is idempotent at a
  fixed configuration) but not exact.
- Not wired into `DeformableBody`/`JointBody` (they get the energy but never commit flow).
- `Material.bend_stiffness` D [N m], opt-in (None = upstream `½ edge_ke L θ²`, bit for bit, what the network
  was trained on): hinge weight `D L²/A`, A = rest area of the edge's two triangles (`model.py::_hinges`, both
  builders). Resolution independent. With it `bend_yield` is a curvature κ_y [1/m]; the per-hinge yield angle
  `κ_y A/L` is in `Model.bend_yield`, copied by `Energy` into `bending_state[:,1]`; a hinge yields at moment
  D κ_y per length; H unchanged. In legacy mode both stiffness and yield angle scale with the mesh size.
- The effective rigidity is still a mesh property. One-diagonal grid: 0.67–2 D (0.8 along the axes), with
  bend–twist coupling. Criss-cross grid (`_sheet`, can tube: all our scenes): 0.80 D along the axes, 1.00 along
  the diagonals, no coupling, first yield at D κ_y. Measured: `bench/bending_resolution.py`,
  `tests/test_bending.py` (valid where D dt²/(ρ h⁴) ≲ 1.7; stiffer and the solver stops settling).
- Our scenes were converted at equal stiffness and yield moment along the grid axes (D = 0.924 edge_ke h).
  Crumple springs back more on the new mesh (radius of gyration 90 vs 81 mm; squeezed 55, flat 122).
- Membrane stays elastic: shapes are held by creases only, so expect partial springback.

## Interactive viewer (`view.py`, ours)

One loop thread: `Simulation.advance(substeps)` → copy positions to host → push vertices to viser meshes → sleep to
the frame period. `substeps = round(1 / (fps · dt))` (5 at 60 fps, dt 1/300), adjustable in the GUI. Status shows
pace (simulated / wall, ≤ 1 by construction) and headroom (simulated / time spent stepping). The scene's collider
schedule keeps playing and holds its last pose.

- Scene switching without restarting the process: a dropdown of every config in the start config's directory, and
  a "Parameters" folder with one field per entry of the sections `--set` reaches (`scene`, `material`,
  `tet_material`, `physics`, `solver`, `rigid.mjcf`), showing effective values. Booleans are checkboxes, the rest
  text fields holding YAML. "Restart" rebuilds the scene with the edited fields as overrides (all parameters need a
  rebuild — most are baked into the captured graph); "Default parameters" undoes the edits.
  GUI callbacks only post a request; the loop thread builds. The new scene is built and stepped once before the
  old one is dropped, so a bad value shows as an error in the panel and the running scene continues.
  Rebuild takes 0.1–3 s (longer the first time a mesh size is seen: Triton compiles); GPU memory returns to
  baseline after 30 rebuilds.
- Values go through `infer.parse_value`: YAML, plus `1e-5`-style numbers that PyYAML would read as strings
  (this also fixed `--set solver.edge_eps=1e-5` on the command line).

- Mouse pull: left-drag on the deformable. `nedo/energy/grab.py` `GrabEnergy` wraps the solver energy with 12
  spring slots (nearest vertices to the click); stiffness = slider × mean vertex mass / dt². The captured step graph
  holds the slot tensors' pointers, so they are only ever written in place — no recapture. viser reports the drag
  point on a camera-facing plane through the click. Plain `Solver` only (not `DeformableBody`/`JointBody` scenes).
- `--probe R`: a kinematic sphere appended to the scene's collider, steered by a gizmo. It follows the gizmo at
  ≤ 0.6 m/s (2 mm/step) so it cannot tunnel. It is its own connected component, so it gets its own contact planes.
  Not offered for co-simulated body scenes.
- Viewer geometry is in solver (Morton) vertex order; no un-permute needed since faces come from the model.
- Checked headless: `--frames N` prints timing; synthetic drag/probe events; headless-Chrome screenshot. Not yet
  tried by a human with a real mouse.

## Coming to rest: static friction and bending damping (ours)

Upstream cloth never rests, and it is the model, not the solver (energy never rises; a 300-iteration re-solve
reproduces the motion). Its friction is Coulomb smoothed over a slip speed `friction_eps` = 1 cm/s and viscous
below, so a loaded contact creeps at `eps · (1 − √(1 − T/μN))`; and nothing damps the cloth (`damping_rate` is
global drag, terminal fall speed g/rate). A smaller `friction_eps` is not a fix: the 15-iteration solve goes
inexact (energy rises on a quarter of the steps).

**Static friction** (`physics.friction_stick`; dataclass default off = upstream, base `config.yaml` on).
Friction acts on the tangential displacement since the contact last stuck instead of on one step's; that
displacement is kept within the smoothing length `friction_eps·dt` (33 µm), so a sliding contact drags its
reference along and sliding friction is unchanged. State lives in `Energy`, committed at the end of each step
by `Energy.stick_commit` (eager `finish`, `_finalize_resident`, and in the graph behind `_finish_gate`).
- Collider contact: per (vertex, collider component) stored slip `body_slip`, relative to the collider's own
  motion. Exact for a translating collider (sheet rides a slab accelerating to 0.3 m/s with < 0.1 mm slip).
  `body_wrench` uses it too. Not exact for a turning one, two second-order errors (upstream's plane query and
  ours): the collider's displacement is taken at the point that ends up under the vertex, not the one that
  starts there, so the slab seems to move outwards by ω² r dt² per step (a sheet 0.2 m off the axis of a
  1 rad/s turntable drifts out at ω² r dt = 0.67 mm/s, stick on or off, K = 15 or 60); and the stored slip is a
  world vector that does not turn with the collider (a centred sheet turns 0.43 mrad/s against the slab).
- Cloth on cloth (also cloth on tet surface): one stick point per contact pair, in material coordinates
  (`StickTable`, `stick_pair_update` in kernels.py). The slip of a pair is where its reference point (the
  vertex; or the point at a stored parameter on the lower-numbered edge) now is, minus where it was when the
  contact stuck, carried by the frame of a triangle of the other side: `a + b1 (b − a) + b2 (c − a) + h n`,
  for the pair's face, or its other edge plus the vertex opposite to it in an adjacent face (`edge_frame`).
  Three numbers (b1, b2, h), not two barycentrics: the closest point of a clamped pair (vertex beyond the
  face's border) or of parallel edges stops moving while the vertex slides on, and those pairs carry 6 %
  (turned grids) to 65 % (grids vertex on vertex) of the load of a stack. With the height the slip is known in
  full, the friction kernel takes its tangential part, and the closest-point weights only say where the force
  is applied (so parameter jumps of near-parallel edges do not matter). It is a function of the current
  positions of the pair's own vertices: rigid motion of both sides gives zero (measured: 0.05 µm, float32,
  after turning a stack by 0.8 rad), pairs share no frame, there is no depth limit, and `current` is not read
  for a stuck pair.
  - Commit, per pair of the step's contact lists in contact at the end of the step: slip within the leash →
    the entry is copied bit for bit (a resting contact does not drift); beyond it → the stick point is put
    one leash behind; no entry yet → this step's slip. Whenever it is rewritten, and also once it is more
    than a quarter leash off along the contact normal, the stick point is put level with the reference point:
    the gap closing or opening is no slip, but would read as slip once the normal turns against the frame.
    Pairs not in contact get no entry: an opened contact forgets. A pair without entry (new, or no free
    slot) gets upstream's friction on the step's displacement.
  - Storage: open-addressing hash table keyed by (vertex, face) / (lower edge, higher edge), linear probing
    (≤ 64), two buffers; commit c writes buffer c & 1 and stamps its slots with c (claimed with `atomic_max`),
    so stale slots are empty without clearing and no work is proportional to the table size. 16 slots per
    face, rounded up to a power of two, 56 bytes each: sphere 29 MB, two-layers 59, squishy-ball 235.
    Loaded pairs per face measured: ≤ 0.5 in the example scenes, ~4 in a dense flat stack, 14–20 with grids
    exactly vertex on vertex (35 per vertex; 8 such sheets at K = 30: 88–112K pairs in 131K slots, 0–0.7 %
    find no slot, the stack holds). A pair without slot gets upstream's friction for the step
    (`Energy.stick_points()` counts both). Not done: growing the table when pairs are dropped.
  - Edge pairs are keyed with the lower edge first and read either way round (both detectors list a < b in
    practice; `test_stick_points_are_material` reads them flipped).
  - Lookups happen only for pairs within the contact radius (sphere: 7 % of the candidates), so the cost is
    in the commit: one pass over the pair lists per step.
  - Not exact: an edge's frame follows one of its two faces, so a hinge that flexes under a stuck edge pair
    reads as slip (gap × angle); forces are applied with the current closest-point weights, so the friction
    "energy" is no exact potential (its change along a 30 µm slide is 0.7 % above the integral of its
    gradient; the value path and the gradient kernels give the same forces to rounding).
  - Rejected: the per-vertex world anchors this replaces (a layer's offset is the sum of the slips of all
    interfaces below: 3 layers at 20° were the limit; and they hold only at rest in the world: equal trailing
    offsets cancel into rate friction on a moving slab); anchors fixed in the world with a per-pair clamp
    (every pair collects separation × rotation angle: a stack on a turntable slid apart by 9–21 cm).
    Not built, judged on paper: stored closest-point weights only, i.e. two barycentrics / two edge
    parameters (blind for clamped and parallel pairs, see above); a stored slip vector advanced by each
    step's displacement
    (inherits the rate formula's separation × rotation, 2 µm per step for a pair tilted 17° on the
    turntable); per-vertex rows of slots (a row overflows where meshes differ in resolution or grids are
    aligned: up to 12 face and 22 edge partners measured; the hash only when the whole table is full).
- Off in the co-sim solvers (`disable_stick`), which do not commit the state: there the table is empty and every
  pair takes upstream's path. Off while training unless `train.stick` (committed at each frame's end by
  `Solver.finish`, as inference does per step).
- A sheet set down on a fully pinned sheet never rests at K = 15 with stick on (thrown about at 0.1 m/s; 8 of 8
  runs, 6 of 8 with the per-vertex anchors, 0 of 2 with stick off, 0 of 1 at K = 60). It starts at the first
  rebound, the step after the pairs stuck. Guess, not tested: friction stored as displacement is a spring whose
  stiffness goes with the load (μN · 2 / leash, 140 × its resting value at that moment), which the 15
  iterations cannot follow against fixed points. See the pinned-sheet solver defect.

**Damping** is Kelvin–Voigt, i.e. on strain rate, so rigid motion and free fall are untouched: a dissipation
potential in the strain change since the start of the step, added in the gradient path only (not in `evaluate`,
so energy values do not see it; training only with `train.damping`). `material.bend_damping` and
`material.damping` (membrane) are relaxation times in seconds; the solver sees stiffness × (1 + time/dt).
- Base config: `bend_damping: 0.02`, `damping: 0`. Bending damping is free (no measurable cost in speed or
  accuracy). Membrane damping settles trampoline-like scenes faster but costs convergence: a sheet sliding at 40°
  reaches 91 % of the right acceleration at 15 iterations without it, 73 % with 0.003 s. Above ~0.01 s it adds
  solver noise instead.
- Tets: `tet_material.damping` [s], the same term with the linear Lamé parameters, and the force stops growing
  above a strain change of 0.3 per step. The cap is needed: the solver's early iterates move vertices ~1 mm
  whatever the element size, which stretches the 48 µm sliver tets of `_soft_ball` by |ΔF| ~ 36, where the
  uncapped term's gradient is 200× the elastic one (that was the blow-up of the first attempt; not groups,
  not the sheet). Default 0: under Euler it only costs bounce energy (kept 0.28 → 0.16 at 0.003). Under BDF2
  use 0.003 (resting ball 280 → 11 mm/s, bounce kept 0.71 → 0.44). At 15 iterations 0.01 makes a resting ball
  roll away (6 of 8 runs; fine at 30, and a sliver-free cube rests at 0.0): the slivers set the limit.
  Those numbers are for the old cube-mapped balls. With the sliver-free mesh no resting ball rolls away at 0,
  0.003 or 0.01 (0 of 16 runs each; rest 7.4 / 4.2 / 1.6 mm/s) and no tet inverts in a bounce. Cap kept.

Measured, last second of the run, v_rms, new vs stick and damping off:
sheet draped over the sphere 0.012–0.015 mm/s at 8 s vs 6–10; sheet on a 20° slope < 20 µm in 2 s vs 3.7 mm/s.
The 5-layer drape at 8 s: 0.024–0.032 mm/s with ≤ 0.04 mm of vertex movement in that second in 13 of 16 runs;
in 3 a fold of 70–190 vertices where the sheets meet the ground keeps shaking in place (0.65–0.83 mm/s over
all vertices, peaks 100 mm/s, ≤ 1 mm net). Per-vertex anchors: 0.03–2.3 mm/s, 0.3–22 mm net (7 runs, 3 with
snaps); stick off 2.9–3.2 mm/s.
Stacks of 2, 3, 5, 8 sheets on a 20° slope, grids aligned or turned 18° per layer, set down or dropped, 12 runs
each, largest movement of any layer over 2 s once settled (1 s set down, 3 s dropped): medians 0.0–9 µm;
worst ≤ 0.4 µm for 2 and 3, ≤ 18 for 5 and 8, but for: 8 aligned set down, where the top sheet moved
79 and 121 µm in 2 of 12 (see below), and 8 turned dropped, 82 µm in one run and one stack still sliding after
3 s (22 mm). Per-vertex anchors: 0 for 2, up to 3.8 mm for 3, 13–16 mm for 5, 2–41 mm for 8 (medians); stick
off 15 / 22 / 34–38 / 36–63 mm. Under BDF2 the same (5 turned: ≤ 5 µm, 8 aligned at K = 30: 0.2).
Three sheets on a slab that speeds up to 0.3 m/s (20°, 1.5 m/s² at once, 91 % of what friction holds): 79 µm
with turned grids, 165–195 with aligned ones (they give while the acceleration sets in, 30–50 µm per
interface, then hold; anchors and off: 16 and 24 mm); on a level slab going round a circle (0.9 m/s²): 10 µm
(0.38 and 0.59 mm); on a 1 rad/s turntable the top sheet turns 0.006–0.085 mrad against the bottom one in 2 s
(1.0–3.0 and 1.8–3.9 mrad), all three 0.55–0.64 mrad against the slab (collider contact, above).
Sliding: a sheet on a wider sheet at 40°, K = 60, accelerates at 1.004 g (sin θ − μ cos θ) (anchors 1.004, on
the slab 0.999); a sheet launched at 0.1 m/s on another stops after 755 µm (764) and springs back 32 µm (20),
the leash being 33.
What a deep stack does at K = 15 while it is set down is the solver's, with or without stick: the top one or
two sheets slide 1–5 cm, and where they then hang over the edge the hanging part keeps moving at ~1 mm/s rms.
The stack below holds; the top sheet of 8 aligned ones then moves > 20 µm per second in 5 of 40 runs (110–410
µm in 3). K = 30 sets the stack down in place and at rest (0.02 mm/s, 0.1 µm). Dropped 4 mm apart, or started
inside the contact layer, a stack of 5 or more tumbles for 1–3 s first. Seen once in ~60 set-down stacks of 8
and not caught again: all layers and the bottom sheet on the slab creeping 0.7–3.5 mm/s.
Cost: none measurable. Per-pair stick points against per-vertex anchors, back to back on a GPU shared with two
other jobs (so ~3× the step times of the table below), ms per step, medians: sphere 6.5 / 6.5 (3 runs each,
6.2–6.9), crumple 14.0 / 14.1, two-layers 3.9 / 4.0; stick off is the same. In one process taking turns:
sphere with the commit pass 2 % above without it. The gradient kernels alone, eager: 164–180 vs 154–175 µs.
No scene fails (sphere, crumple, two-layers, franka, trampoline, jelly, rigid-trampoline, jump, basketball,
breakdancing, kick; stretch and penetration within the run-to-run spread).

What still does not rest, and why:
- Soft balls on the trampoline: 36 mm/s at 10 s (before: 10–29, it varies). They roll, and rolling without slip
  dissipates nothing; what stopped them before was friction creep. Damping in the tets does not settle them
  (7–21 mm/s at 0.003); `material.damping=0.003` (the sheet's membrane) does: 5 mm/s.
  With a stick point per pair the cloth–ball contact really sticks, and dissipates less still. With the old
  cube-mapped balls: they rebound 1–6 % higher (first: 400–403 vs 396–399 mm from 450), move at 190 / 160 mm/s
  at 4 s (medians of 46 runs; per-vertex anchors 120 / 100 of 30), and in 4 of 43 runs the first ball knocks
  the second over the border of the sheet (0 of 31). With the sliver-free balls (4 s runs): no ball leaves the
  sheet (0 of 25; anchors 0 of 16); in 2 of 25 the second ball overhangs the pinned edge by ~25 mm at 1.2 s,
  which `mixed_report` flags (1–3 vertex-frames), and rolls back. No ball vertex crosses the sheet; smallest
  clearance 1.03–1.45 mm vs 1.15–1.47. `jelly` and `rigid-trampoline`: no change (1.38–1.47 vs 1.37–1.48 mm).
- `crumple` had zero collider friction, so the released ball coasted (33 mm/s). Now 0.3: rests at 0.3 mm/s, stays
  compact, and keeps more shape (mean |dihedral| 0.25 vs 0.15–0.21).
- `jelly`: the second ball rolls off the ground slab (~3.3 s).
- Dropping 5 vertex-aligned sheets 4 mm apart tunnels while landing (worse with upstream settings).

## Is the model physical (checked against theory; `bench/model_*.py`, reports in `out/model/`, not in git)

Each check compares the engine with a closed form and with a float64 re-implementation of the energy solved to
convergence, so model, time integrator and solver errors are told apart.

Right:
- Membrane: 2D Lamé μ = `tri_ke`, λ = `tri_ka`; Y = 4μ(μ+λ)/(2μ+λ), ν = λ/(2μ+λ), to 0.1 %, independent of mesh
  direction and resolution. Mass, gravity, energy terms.
- Tets with `lame_shift: true`: E and ν as configured (0.5 %). Contact penalty: resting gaps as the formula
  says; ground reaction = weight. Friction: tests/test_friction.py.

Wrong or missing in the model:
- Bending: weight `edge_ke · L` makes the rigidity D = c · edge_ke · h: it halves when the mesh is refined, and
  on a one-diagonal grid c runs 0.52–2.0 with direction, with bend–twist coupling. `bend_yield` likewise.
  Fixed for our scenes by `bend_stiffness` and criss-cross sheets (see "Elastoplastic bending"); upstream's
  scenes and the dancer garments still use the legacy weights.
- `lame_shift: false` (the two beam scenes and the teapots) is a different material: ν 0.3 acts as 0.167.
- Colliders: the penalty is per vertex, so the resting gap depends on the mesh. (The layer used to be all there
  was: a stiff ball passed a 10 mm plate. Now a barrier per vertex, see "Collider barrier" for what it leaves.)
- Positions are absolute float32: a few metres from the origin forces lose resolution (gravity off by 0.7 % at
  8 m; stiff beams never rest).

Time integrator (implicit Euler at 1/300 s; independent of the solver):
- An oscillation of frequency f loses 1 − exp(−4π² f dt) of its energy per period: a swinging cloth 14 % per
  swing (26 % from 60°), a 15 Hz stretch mode 86 %. A free spin at 10 rad/s loses 22 % of its angular momentum
  per second. A soft ball keeps 27 % of its energy in a bounce (~80 % as dt → 0), a stiffer one less.

Solver (learned optimizer at the iteration counts we use):
- K = 15 on the base material: linear momentum drifts (a sheet spinning at 10 rad/s gains 43 mm/s per second),
  energy rises on ~10 % of the steps of a poked free sheet; clean from K = 30–60.
- Fixed: with gravity exactly 0 (twist, teapots) or `initialization: inertial` a coasting sheet lost most of
  its momentum. DAT keeps every vertex within 0.425 `query_radius` of the last contact detection; the
  start-of-step guess was walked there through re-detections only when it included gravity, otherwise it got
  one projection and stopped at that ball. Now always walked (≤ 8 rounds), each detection on the way made ahead,
  towards the guess (`DAT.walk_reference`, "Where the time goes"); `DeformableBody` walks with detections at the
  vertices (ahead tore its garment); `JointBody` still projects once.
- Open: a stiff membrane gains energy, more so with more iterations. It is the network's own step-scale control:
  the scale climbs to its only bound, `max_log_scale` = log(DAT ball) (unbounded without DAT), the potential
  goes up within the step and the step ends 50–150 µm off. Pinned swing at density 0.2: sound at tri_ke/ka
  10/20 for any K, 20/40 only at K = 15, 25/50 and up at none; it follows stiffness over density, and dt 1/600
  is clean. More K is worse because the scale only comes back after ~40 iterations (trained on budgets ≤ 30).
  A lower cap cures a given case (−9 for 25/50) but under-solves other scenes; needs retraining.
  `bench/solver_defects.py`, `tests/test_solver_defects.py`.
- Stiff bending (edge_ke 0.1 and up) and plates do not converge.
- Stiffer cloth (`bench/stiffness_limits.py`, tri_ka = 2 tri_ke): nothing blows up to Y = 9000 N/m, but the
  residual in motion grows with stiffness (K = 15: 0.06 / 0.18 / 0.8 / 3.3 / 13 / 38 vertex weights at
  Y = 30 / 90 / 300 / 900 / 3000 / 9000). Statics stay right to Y = 900; at 9000 a hanging strip is 20 % short
  even at K = 60 and jitters. 4× the iterations buys ~3× the stiffness. Low density acts like high stiffness:
  the number that matters is about Y dt²/(ρ h²).

Parameters, not errors: the scenes' cloth is rubber-like. Y is 30–90 N/m (real knits ~1e2–5e3, wovens
~1e3–1e5, recalled not looked up), a hanging metre stretches 1–3 cm, and the law softens with strain where
fabric stiffens. Tets at E = 5e4–1e5 Pa are gelatin-like; linear tets lock in bending (a beam 2 cells thick
bends 30–50 % of the right amount).

## Training step: where the time goes (ours)

A step = one iteration of 8 of the 12 pool episodes: pack → forward graph → energy → backward graph → one
host read of the finiteness checks (it decides acceptance and the optimizer step) → optimizer graph → bookkeeping
(accept, frame ends, resets, next-frame setup). GPU work ≈ 3.8 ms/step, about 2.3 of it the FP32 network
forward/backward (GEMM-bound), ~0.35 the Muon step (hundreds of tiny kernels).
The host thread is the other bound: everything after the check read until the next forward is serial Python while
the GPU has little queued. Made output-preserving (checked bitwise in real runs: detection pairs, packed graph, stand-in states):
- Contact detection in training replays a captured graph per detector (was ~30 eager launches).
- Graph packing (node ids, offsets, padding) runs inside the forward graph; the finiteness checks of the network
  outputs and parameter gradients inside the forward/backward graphs.
- `EpisodePool.prepare_ahead`: before the check read, episodes finishing a frame get their next frame set up
  (velocity, edge check, body/cloth contacts) on stand-in episodes; `accept_many` installs a stand-in only if the
  result stands (else it is dropped; nothing but contact-query scratch was written).
- Host reads (`batch.read_later`) wait on an event after their copy, not for the whole queue, so the stand-ins'
  GPU work runs behind the read.
- A resumed pool's sequences are moved to the GPU (else every `control_at` was a blocking copy).
Measured alone on the GPU, alternating old/new: late regime (resumed at 500k) 163–165 → 194 steps/s, GPU busy
74–77 → 92 %; early (from scratch) 128–129 → 146–147. Two processes on one GPU were GPU-bound before and after
(188 → 193 total, 99 %): one process now does what two did. Not output-preserving, so not done: merging SMPL posing calls (batch size changes the bits),
lagging any check by a step, pipelining the next step's selection (generator order). Resets cost ~5 ms each
(SMPL posing ~4 ms of small ops), ~27 % of the early step, ~4 % late.

## Training on the solver we run (ours; `train.barrier`, `stick`, `damping`)

Training (`nedo/train/batch.py`: one iteration of 8 episodes per step, loss = the step's energy at the proposal,
backpropagated through the move) shares the energy with inference but not what the plain solver does around the
network. The gap, per ingredient of inference (base config) → training before → what it changes → state:

| ingredient | training before | changes | in the batch path |
|---|---|---|---|
| collider barrier: swept planes, start guess and proposals held outside, held load out of the gradient, its friction (one iteration late), let-go edges | none | the gradient seen, the move, the start | `train.barrier`, done |
| static friction (collider slip, cloth stick points, committed per step) | empty tables (`friction_stick` ignored) | friction in the gradient | `train.stick`, done (`Solver.finish` commits per frame) |
| Kelvin–Voigt damping (base `bend_damping` 0.02, membrane 0) | not in the trajectory gradient although the material has it | the gradient | `train.damping`, done |
| start guess `adaptive` | `inertial` (train.yaml) | the start | config only (`prepare_batch` had it) |
| start guess `extrapolated` (opt-in) | raises | the start | small–medium: a gradient at a midpoint per frame, per-episode `last_acceleration`; not built (not a default) |
| DAT truncation, ball refresh, `max_log_scale` cap; the walk to the start guess with re-detections | none (`runner.train` raises "DAT is only supported for inference") | the move, the history (last update, scale cap), the pair set, the start | not built, see below |
| plasticity | elastic only | the gradient (return map), state per frame | config only in principle (the trajectory carries `bending_state`, `finish` commits flow); material sampling has no "some elastic, some plastic"; untested |
| tets / soft bodies, optimizer groups | garments only | a whole energy, per-group normalisation | redesign: tet data, `TetEnergy` in the batched trajectory kernel, groups in the packed network path |
| BDF2 (opt-in), FP16 fused network | Euler, FP32 | | not wanted / rounding only |

Why upstream has `solver.dat: false`: the batch path has no DAT at all (no projection, no refresh, no walk) and
`runner.train` refuses it; the contact ramp (stiffness 1/300 → 1 over 100k steps) stands in for it early on.

How the options run (default off = upstream's training, bit for bit but for the module options below):
- Barrier: `prepare_batch` queries the planes swept, marks let-go vertices (`Solver.mark_exempt`) and holds the
  start guess outside before detecting at it (as `Solver.prepare`). Per iteration `batch._Barrier` runs the
  barrier's kernels once over the batch: `release_held` on the network's input gradient (the cached gradient stays
  whole; loads to each episode's `Energy.barrier_load`, which the trajectory kernels read for the barrier's
  friction), `hold_outside_planes` on the proposal before the loss, and `held_backward` (collision/body.py) on the
  loss gradient: at a vertex at a plane the normal component is dropped (the projection's Jacobian I − n n^T;
  "at a plane" = within 1.01 gaps, as `release_held` says held). Last update = held proposal − candidate.
- Stick: `Solver(stick=True)` allocates the tables per episode (16 slots per face, ~30 MB per garment episode);
  `EnergyTrajectory` already read them. Damping: `Energy.trajectory_damping` puts the Kelvin–Voigt terms of
  `elasticity_gradient` into `trajectory_gradient` / `trajectory_total_energy` (gradient only, as inference).
- Not saved in a checkpoint: barrier loads and stick state (a resumed frame starts them empty).
- The batch module now compiles with the inference modules' Warp options. Upstream had `fuse_fp` off there; the
  batch body query then picked another of two equidistant collider faces (concave body regions, 1–2 % of the
  vertices: planes 0.2 mm apart, normals off by up to 0.05) and near-parallel edge pairs got other weights,
  which moved single vertices by up to 5e-3 of an iteration's largest move. A rounding change of the default.

Equivalence (`tests/test_train_physics.py`, real training episodes, released network on the PyTorch path both
sides): with all options and the adaptive start, the training step's move equals `Solver.iterate`'s (DAT off) for
the same state, history and barrier loads to 2.6e-4 / 0.7e-4 of the iteration's largest move (two episodes,
contact scale 1/300 and 1/30, both training paths, 3 frames of 10 iterations), which is what the inference solver
differs from itself when an iteration is repeated (atomics). Frame starts (planes, held start, detection) agree
to < 1e-6 m and the stick state each side commits gives the same moves. The barrier held up to 1050 vertices,
1385 vertices had collider slip stored, 68–92 cloth stick points. Options off: 1.27 of the move. The bucket path's
hand-made backward and the dynamic path's autograd give the same parameter gradients (1e-6 at the first step).

Cost, all three + adaptive, in one process taking turns with the options off (blocks of 250 steps, 12 per side,
GPU 0 shared with a scoring job, so relative only): late regime (resumed 1M pool) 0.88 of the steps/s (170 → 151),
early (from scratch) 0.89. Of that (5-way, noisier): barrier ~0.955, stick ~0.965, damping and adaptive none
measurable. The barrier is ~0.33 ms of host time per step (cat of planes, three launches, the loads copied back;
a launch per episode instead was 0.6 ms). Smoke runs of the recipes (2 min from scratch): episodes end done / stretch
97.8 / 2.2 % (baselines at the same steps 96–97.4 / 2.6–3.9 %), no dropped or non-finite, losses finite.

DAT in the batch path, not built — what it takes:
- per iteration and episode `DAT.project` (5–7 launches; ~1 ms of host per step for 8 episodes, ~+20 %, unless
  DAT learns to take a batch of meshes with offset pair lists: a rewrite of its buffers and launches);
- its backward: the truncated move is the proposal's scaled per vertex (`fractions` × ball budget), so the loss
  gradient times that scale, the scale held constant;
- the ball refresh: the flag rides on the check read; refreshed episodes re-detect (a host sync each), rebuild
  their trajectory and drop the cached gradient; the history's scale clamped to `max_log_scale`;
- the walk to the start guess: 1–8 detections per frame and episode in sequence, each a host sync, in
  `prepare_batch` (today one batched, captured detection per frame, overlapped with the step by `prepare_ahead`);
- ~16 MB of DAT buffers per episode.
So ~150 lines and an estimated 20–40 % of the throughput; the equivalence would hold only with the walk. What it
would change in what the network sees is the smaller part by the inference measurements: DAT passes 94–102 % of
the update in folded drapes ("What limits convergence"), the scale cap binds only in the stiff energy gain.
Recipes, 1M steps: `train_1m_solver.yaml` (plain; controls: the plain 1M seeds) and
`train_coarse_stiff_1m_solver.yaml` (two-level stiff; controls: `train-coarse-stiff-1m` and its seed 2; asks
whether its step-scale stall goes away). Not run yet.

## Network evaluation (`bench/eval_network.py`, `bench/eval_states.py`, ours)

One command judges a checkpoint or an engine change. It scores the code it is run from (any worktree); weights,
the state set and the baselines are the main checkout's (found through git, no path to set up).
```
bench/eval_network.py --weights CKPT --out DIR [--repeats N] [--iterations 5,8,15,30] [--parts step,checks]
                      [--set solver.initialization=extrapolated] [--without trampoline]
bench/eval_network.py --compare out/eval/v3/train-1m DIR [DIR ...]   # ratios; * = beyond the baseline's noise
bench/eval_network.py --compare DIR                                  # DIR/eval.md again, from its eval.json
bench/eval_network.py --make-states                                  # the state set, once per change of physics
```
Alone on a GPU, K = 5, 8, 15, 30: `step` 48–49 s, `checks` 92–94 s + 84 s of stall check (eager; measured on a
GPU shared with a training). `DIR/eval.json` holds every run and case.

**One-step accuracy** (`step`): what networks and solver changes are compared on. For saved states, ONE time
step at K iterations against x*, the positions that step converges to, as the rms distance of the free vertices
[µm] and as the share of the start guess's distance that is left ("51 %" = half of the correction the step
needed is still missing). The residual, the old score, is reported next to it and sees little of this (it is
54–90 % short-wave, the leftover error long-wave), and so is the long-wave share of the error.
- State set `ext/eval_states_v3/` (9 min to build; 340 MB; `--make-states`, from the 1M network at K = 60):
  77 cases, each 7 consecutive states. Cloth at tri_ke 10 / 100 / 300 (tri_ka = 2 tri_ke): a sheet draped on
  the sphere (free fall, first touch, impact, sliding with folds, rest), a small sheet on top of it (impact,
  slide, rest, kick), the pinned swing (falling, rising; at rest; kicked), a sheet sliding down the 40° slope,
  5 stacked sheets (touch, impact, draping, sphere turning, hold). Once each: `trampoline` (cloth + tets, 5),
  `crumple` (plastic, 5), `jump` (garment on a dancer, 3), `franka` (5), `can` (2). Rows of the table are
  groups, stiffness × phase (`ke100 smooth`, …), all moving or all at rest (start guess < 5 µm from x*: read
  µm there, the share means nothing); "ke10 / ke100 / ke300" and "all" are geomeans over the moving groups
  (not franka, not plastic). "all" hides trade-offs between stiffnesses and everything at rest.
- x* is a property of the state, computed at build time by solvers that share no path: 400 iterations of the
  1M and of the released network and, where the float64 `Mirror` of `residual_anatomy.py` models the step
  (cloth without self-contact: 36 cases), Newton on it. Known to the distance between the two that agree
  best: 0.01–0.09 µm at tri_ke 10, 0.03–0.4 at 100, 0.1–2.5 at 300, which in motion is 0.02 / 0.1 / 0.3 % of
  the start guess's distance (medians; worst 5 %), 3–4 % for trampoline, garment and franka, 8 % for crumple
  (≤ 10 % required, else the step is not scored). A snapshot holds everything of the step:
  positions, velocities, plastic rest angles, collider slip, the live cloth-cloth stick points, the load the
  barrier carried in the last iteration; contacts are detected anew, collider pose and pins follow from the
  frame. A snapshot put back after the simulation moved on gives the step to the noise of repeating it at
  once (rms 0.04 µm at K = 5, 0.07 at 15; largest vertex 0.2–0.3 and 0.6–1.5 µm), and not without its stick
  points (`tests/test_eval_states.py`). Scoring first checks that x* still solves the step (the engine's
  residual at it) and stops if not: the physics changed, rebuild the set and re-score the baselines.
- No x*, so not scored: the `can` (400 iterations of either network leave a residual of 8–19 vertex weights:
  its stiff plastic shell does not converge), franka's "carried fast" and "stretched" (cloth dragged by the
  gripper: residual 2–94), and 7 single steps of 5 more cases where the two networks differ by 10–30 % of
  the correction (one with both at the residual floor, a stack sliding on the turning sphere: more than one
  answer). So franka has 2 moving cases left and is no group to judge by. tri_ke 1000 was not tried. Not in the
  set either: `rigid-trampoline` (its deformable step is the plain solver's and could be scored, but a
  snapshot would have to hold the MuJoCo state; not done) and the co-simulated body scenes (`DeformableBody`,
  `JointBody` step differently: no `prepare` / `iterate` to score one step with).
- The network's history decides as much as the network: a K = 60 history at a K = 5 step gives 2–4× the error
  of the network's own (drape impact 108 vs 26 µm), a cold one 18 µm instead of 0.03 at rest. So a candidate
  first solves the 3 states before the 4 measured ones at its K, each from its saved state (its errors do not
  move the states, x* stays valid), carrying only its history, which starts as the generator's. Measured on
  3 scenes, both networks: 3 such steps give the error of 10, or of 10 from a cold history, to 1–5 % (drape
  impact at K = 5: ±20 %); starting from the released network's own K = 60 history instead of the 1M's: ≤ 5 %,
  but +50 % for that impact at K = 5 (+15–40 % at K = 8).
  Letting the candidate run free before the measured step instead moves it off the saved states: the kick's
  error then depends on how long it rested (38 → 99 µm from 3 to 10 steps at K = 8). The step 2 after a first
  touch at K = 5 moves 2–3× with any detail of the history, hence 4 measured steps per case, not 1.
- Repeatability, 1 σ of one run (released network, 3 runs): "all" 0.2 / 1.0 / 1.0 / 2.1 % at K = 5 / 8 / 15 /
  30, ke100 and ke300 0.1–0.3 % at K ≤ 8 and 1.2–2.7 % above, ke10 0.7 / 3.3 / 2.8 / 6.6 % (from K = 15 soft
  cloth is at the float32 floor: 0.3–2 µm errors made of 0.1 µm noise). With one fixed history a step repeats
  to 3 digits at K ≤ 8: the noise is float noise in the warm-up, amplified.
- On the eager path (`Solver.prepare` + `iterate`), one step at a time; the captured graph's own prepare is
  only exercised by the checks. What one step cannot see: energy gain, drift, not coming to rest, and the
  states a low-K run gets itself into (the saved ones come from K = 60). The checks are for those.

**Behaviour checks** (`checks`), closed loop on the graph path, each tied to a failure we have had. Pass band =
around the converged engine's value (K = 60), wide enough for the spread at K = 30; values of the released
network at K = 5 / 8 / 15 / 30 (4–5 runs; the stall check 1 run) / 60 (2 runs):

| check | catches | band | 5 | 8 | 15 | 30 | 60 |
|---|---|---|---|---|---|---|---|
| 40° slide, acceleration / exact | sluggish, under-solved sliding | 0.97–1.02 | 0.55–0.56 | 0.71–0.72 | 0.91–0.92 | 0.98 | 1.00 |
| swing, steps with an energy rise (of 1200) | energy gained by an inexact solve | 0 | 209–228 | 85–90 | 0 | 0 | 0 |
| swing, first return height / drop | the same, as damping | 0.77–0.81 | 0.70 | 0.72 | 0.78 | 0.79 | 0.79 |
| swing at tri_ke 100, energy rises | the step scale gaining energy on stiff cloth | 0 | 421–539 | 486–504 | 376–464 | 241–263 | 40–42 |
| swing at tri_ke 100, return height | | 0.76–0.79 | 1.12–1.17 | 1.01–1.07 | 0.58–0.61 | 0.69 | 0.75 |
| drape, v_rms in the last s of 8 [mm/s] | cloth that does not rest | < 0.05 | 0.029–0.033 | 0.028–0.029 | 0.012–0.014 | 0.011–0.013 | 0.011–0.012 |
| cup, v_rms 2 s after its end [mm/s] | the same, plastic | < 1 | 3.4–22 | 4.6–14 | 1.3–2.5 | 0.21–0.37 | 0.32–0.40 |
| crumple, v_rms in the last s of 10 [mm/s] | the same, crushed ball | < 1.5 | 0.8–2.4 | 0.3–1.3 | 0.06–2.6 | 0.17–1.1 | 0.33–0.38 |
| can, speed of its centre of mass at 5.3–6.3 s [mm/s] | the released can speeding up along the ground | < 30 | 18–28 | 19–41 | 6–14 | 11–14 | 6 |
| trampoline, share of the ball's fall recovered | balls bouncing too little | 0.93–0.96 | 0.69–0.71 | 0.73–0.75 | 0.84–0.86 | 0.92 | 0.945–0.947 |
| stall: share of iterations at the step-scale floor with Q > 1e4, on the slide, the slide at tri_ke 300, the swing, the swing at tri_ke 100 (eager) | a controller that stops the solver ("Step-scale floor") | ≤ 0.001 | 0 | 0 | 0 | 0 | |
| largest edge stretch / collider depth [mm] in all of them | blow-ups, tunnelling | < 3.2 / < 1 | 2.7–2.8 / 0 | 2.9 / 0 | 2.9 / 0 | 2.9 / 0 | 2.9 / 0 |

So the released network at its usual K = 15 fails slide, cup and trampoline, and the stiff swing at every K up
to 60: that swing (two corners pinned, released horizontal) is clean only from K = 120 for either network (0
rises, return 0.773–0.777 at K = 120 and 240; the 1M network at K = 60: 31 rises, 0.759). The crumple check is
weak: 40× between runs at K = 15, one FAIL means little. The slow ones: stall (38 s at K = 30, eager), crumple
(8 s), drape (6), can (5), cup (5); the rest ≤ 4 s each.

**Comparing** (`--compare BASELINE DIR…`): per row and K the ratio to the baseline (step rows, speeds) or
`baseline → value`, with `*` where the difference is beyond the baseline's run-to-run noise at 99 %. The noise
of a step row is pooled from its cases' variances over the baseline's repeats (independent measurements, so 3
repeats suffice); a check is one number per run and needs ≥ 5 repeats to resolve anything (Student's t).
`eval.json` records the `engine` (hashes of the committed `nedo/`, `examples/scenes.py`, `infer.py`):
scorings with the same engine are comparable whatever else was committed since; `--compare` says when they
are not.

Baselines, `out/eval/v3/` (engine cfee9dc-baf2aa3-a89c278, i.e. master 9107e6c), error left [%] at K = 5 / 8 /
15 / 30:

| scoring | all | ke10 | ke100 | ke300 |
|---|---|---|---|---|
| released `2026-12-08` (3 runs) | 51.5 / 28.8 / 9.5 / 2.2 | 32.6 / 10.5 / 1.56 / 0.098 | 55.9 / 38.4 / 15.1 / 4.2 | 79.3 / 59.4 / 30.6 / 14.2 |
| `train-1m` (2 runs) | 49.9 / 26.2 / 8.9 / 1.9 | 30.9 / 8.9 / 1.48 / 0.084 | 53.6 / 34.9 / 13.5 / 3.5 | 78.9 / 57.0 / 28.6 / 12.8 |
| `train-1m-seed2` (step only) | 51.1 / 28.5 / 10.8 / 2.3 | 32.8 / 10.8 / 2.67 / 0.166 | 55.7 / 37.3 / 14.1 / 3.7 | 78.2 / 57.9 / 29.5 / 12.6 |
| `train-1m-seed3` (step only) | 51.7 / 27.7 / 9.2 / 1.9 | 33.6 / 10.0 / 1.53 / 0.088 | 55.3 / 35.8 / 14.1 / 3.4 | 79.3 / 58.8 / 30.5 / 12.4 |
| older release `2026-12-05` | 53.2 / 31.7 / 12.5 / 2.8 | 35.5 / 14.1 / 3.27 / 0.19 | 57.7 / 40.0 / 17.4 / 5.0 | 80.6 / 60.2 / 32.2 / 15.0 |
| `train-1m-extrapolated` (`--set solver.initialization=extrapolated`) | 27.6 / 14.0 / 4.9 / 1.2 | 12.4 / 3.4 / 0.65 / 0.058 | 31.0 / 19.2 / 7.0 / 1.7 | 55.4 / 39.2 / 19.0 / 8.4 |

Also there: `2026-12-08-K60` (the checks at K = 60), `bank/<network>` (the old score on this engine),
`ft2-control` and `ft2-coarse4` (a fine-tuned control and a two-level network, `--without trampoline`),
`ft3-{fix,control}-{d2,cs,1m}` (the step-scale floor fine-tunes, "Step-scale floor") and `ft3-start-*` (the
stall check alone on the 1M networks and the release).
By group, released network: smooth motion is what stiffness costs (ke10 / ke100 / ke300 smooth: 26 / 74 / 94 %
left at K = 5, 1.8 / 33 / 65 % at 15, 0.1 / 13 / 44 % at 30; closing 16 / 32 / 72 % at K = 5 and 0.3 / 8 / 20 %
at 15), the first step after rest is the worst soft-cloth case at low K (kick 65 / 23 / 2 %), stacks 43–64 %
→ 5–23 % (K = 5 → 15), trampoline 56 / 41 / 26 / 14 %, garment 38 / 20 / 7 / 3 %. Crumple hardly converges
within a step (93 / 89 / 80 / 65 %). Franka's two cases end farther from x* than the start guess at its scene's
K = 5 (114 %; 121 % at 8, 32 % at 15). 44–50 % of the error's power is long-wave ("all"), 62–70 % on ke100 and
ke300 smooth.

How much to believe a difference:
- Scoring noise: above, 0.2–2 % on "all", 0.1–1.4 % on ke100 / ke300 up to K = 15.
- Training noise is larger. Seeds 2 and 3 of the 1M recipe over seed 1: ke100 0.96–1.07, ke300 0.97–1.06;
  "all" 1.03 / 1.09 / 1.21 / 1.23 and 1.04 / 1.05 / 1.04 / 0.98. Seed 2's excess is one thing, the
  first step after rest on soft cloth (ke10 kick 2.0 / 8.7 / 16× at K = 8 / 15 / 30, rest rows 1.4–2.0×; its
  moving rows 0.81–1.13): a geomean counts 0.06 → 1 µm like 60 → 1000. So: a recipe has to beat ~7 % on the
  ke100 / ke300 rows; read ke10 from K = 15 on group by group, it is about errors below 2 µm.
- The checks need several runs per side: cup, crumple and can move 10–140 % (1 σ of the log) between runs.

What the score says about earlier conclusions (ratios of the error left, K = 5 / 8 / 15 / 30):
- More iterations: 52 → 29 → 9.5 → 2.2 %. 12-05 against 12-08: 1.03 / 1.10 / 1.31 / 1.31 (ke10 1.09 / 1.34 /
  2.1 / 1.95); the old score on this engine says 1.10 / 1.13 / 1.60 / 1.56. Same verdict.
- Extrapolated start (1M network): "all" × 0.55 / 0.53 / 0.55 / 0.62; smooth × 0.15–0.24 (ke10, K ≤ 15),
  0.22–0.24 (ke100), 0.50 (ke300); closing × 0.29–0.88, stacks × 0.39–0.86, trampoline × 0.5; kick × 0.85–1.08,
  rest and free flight × 1.0. Its checks: slide 0.79 / 0.997 / 0.998 / 0.998, swing rises 1 / 0 / 0 / 0,
  trampoline 0.82 / 0.81 / 0.90 / 0.945, and the two known failures: the can 25–35× faster at K = 15–30
  (~1 m/s), the cup 80× (K = 15) and 7× (30). All as measured before ("Extrapolated start guess"): it helps
  wherever the acceleration carries on, also while a sheet lands, and not on a velocity jump.
- The three 1M seeds against the release: 0.97–1.00 at K = 5, 0.91–0.99 at 8, 0.93–1.13 at 15, 0.87–1.08 at 30
  ("all"). On tri_ke 100, which the bank does not have, all three are better from K = 8: 0.91–0.97 / 0.90–0.94 /
  0.80–0.88; seed 1 is on "all" at every K, beyond the scoring noise (the old score: 0.99 / 1.00 at K = 8 / 15,
  with 1–9 % noise).
- **Contradicted**: "the 1M network is 8 % behind the release at K = 5" (old score, 5–14 % over the seeds). On
  the error it is level: 0.97 / 0.99 / 1.00 ("all"), 0.95–1.03 on ke10. The one-step residual still shows it
  for seeds 2 and 3 (1.06–1.12 on ke10): it was a statement about the residual, which is short-wave. Residual
  and error also disagree in sign elsewhere at the 10 % level (seed 3 on ke100 at K ≤ 8: residual 1.07–1.10,
  error 0.93–0.99; seed 1 on the trampoline: 1.04–1.14 against 0.96–1.02).
- New: the 1M network leaves the released can moving at 24–40 mm/s at K = 15–30 (release: 6–14), over the band
  in one of two runs at each; its drape rests at 0.005–0.009 mm/s, 2–4× below the release's. The older release
  12-05 fails the drape at every K (0.77 / 0.76 / 0.08 / 0.18 mm/s) and crumple at K = 30 (15 mm/s).
- Not what "the 1M network has the stiff-swing fix" suggests: that was the 10° swing of a sheet pinned along
  an edge (`bench/solver_defects.py`; 0 rises from K = 30). On the check's swing at tri_ke 100 the 1M network
  has 492 / 527 / 442 / 287 rises at K = 5 / 8 / 15 / 30 and the release 495 / 491 / 420 / 250 (means of 2 and
  3 runs); neither gains more with more iterations there, both are clean from K = 120.
- A two-level network against its fine-tuned control (`ft2-coarse4` / `ft2-control`, the two-level one on
  the PyTorch path, 85 s): ke100 smooth × 0.64 / 0.53 / 0.38 / 0.30, ke300 smooth × 0.80 / 0.77 / 0.69 / 0.56,
  closing × 0.76 / 0.51 (ke100, K = 8 / 15), crumple × 0.80 … 0.44, garment × 0.75–0.87; worse on the first
  step after rest (× 1.25–1.84 at K ≤ 15), on the soft stack (× 1.2–1.6 from K = 8) and on franka (× 1.25–1.75):
  each a finding of "Two-level network" below, made there with other tools. The gains on stiff smooth motion
  are smaller here (1.3–2.6× at K ≤ 15 against 2.3–3.2× in closed loop): one step from fixed states does not
  compound, and "smooth" includes sliding in contact.

Retired with this: `--quick`, `--make-bank`, `--eager`, the K = 10 column, the 20° hold and free-fall checks
(0.05 µm and 1.0000 in every scoring ever made; `tests/test_friction.py` and `test_integrator.py` hold them),
the script outside the repo that took franka out of the mean, and the scoring checkout in a temp folder.
Not worth their time in the old full suite, so no longer routine: whole-scene completions (`--parts scenes`:
half or more of its 9–12 min; every scene completed in every scoring, and ballet's stretch varies 4–20×
between seeds; 55 s at K = 15 now), bank runs at K = 45 / 60 (soft cloth is at the float32 floor from K = 30;
for a high-K question use `--iterations 60` and read the ke100 / ke300 rows), the stiff sweeps of scratch
scripts (drape, strip and swing up to tri_ke 3000: a repeat moved the strip residual 25 % and rest speeds
1.8×; the ke100 / ke300 rows and the stiff swing check stand in, tri_ke ≥ 1000 has no stand-in).

### The old score (`--parts bank`, optional) and what it found

Windows of 30 steps (10 unscored) from the 30 states of `ext/eval_bank/` (soft cloth only; released network at
K = 60), residual |g_i| / (m_i g) at the end of each step on the graph path, geomean over states; the report
now also gives the geomean without franka, which is what to compare on (franka's windows are chaotic). Kept
for continuity; the bank cannot be rebuilt (`--make-bank` is gone), so it ends with the next change to one of
its scenes. `--parts scenes` runs six whole scenes to the end (completes, max stretch, collider depth).
Everything below was measured with it.

Baseline on the current bank (code f71d00b, `out/eval/v2/`), geomean residual [vertex weights] at
K = 5 / 8 / 10 / 15 / 30: released 2026-12-08 1.99 / 0.76 / 0.52 / 0.26 / 0.10. Noise between identical runs:
headline up to 4 % (15 % at K = 30, one drape landing state), step medians up to 4 %. On the old bank the older
release 2026-12-05 was 20–90 % worse than 12-08 and diverged on franka at K ≥ 15.
**Scores from before the collider barrier (all in this section) are 3–7 % higher than the same network scores
now; re-score a baseline before comparing.** Released network, quick, 3 runs each, geomean without franka at
K = 5 / 8 / 15 / 30: 1.97–2.01 / 0.741–0.745 / 0.224–0.244 / 0.075–0.092 on the code before it (59a3695),
1.88–1.91 / 0.689–0.700 / 0.214–0.233 / 0.074–0.087 with it (−5 / −7 / −6 / −2 %). It is the solve, not the
definition: the residual is now taken after `release_held` (what the barrier carries is no residual), and
that changed no bank state's score (new / old 1.000 on all 30; 0.999 on drape5 after impact at K = 5, with
0.3 held vertices per scored step). The states that moved are impacts and a body running into cloth, whose
start guess no longer lies inside the collider: drape1 landing −30 / −45 / −67 % at K = 5 / 8 / 15, drape5
after impact −29 / −24 / −13 / −12 %, jump −9 … −31 %; the rest within ±10 % or their run-to-run spread.
Franka (geomean of its 5 states): 1.95–2.04 / 0.85–1.01 / 0.51–0.53 / 0.28–0.40 before, 1.80–2.29 /
0.87–0.96 / 0.51–0.53 / 0.33–0.39 with it; its "carried fast" state 20 → 45 at K = 30 with 4.4× between runs.
Checks the same: 40° slide 0.54–0.56 / 0.72 / 0.91–0.92 / 0.98, 20° hold < 0.05 µm in 2 s, drape rest
0.013–0.015 mm/s at K = 15 (at K = 5 two of three runs did not rest before, none of five with it).
On the current bank 12-05 scores 0.89–0.91 / 0.38–0.41 at K = 8 / 15 (quick, two runs): the level of our 500k
re-runs below. Upstream's README describes 12-05 (500k steps, 48 min 47 s on a 4090 = 171 steps/s, "98 minutes"
struck out); nothing says how 12-08, which shipped with the training code, was trained. So the shipped recipe
does reproduce the checkpoint it documents; 12-08 is a better run of unknown recipe (1M steps matches it).

How much to believe a difference (`out/eval/curves-report.md`: ~110 checkpoints of 8 runs, quick mode):
- The headline's noise is franka. Its windows are chaotic and a blown-up one is dropped from the mean (moves
  the score up to 20 %). Late checkpoints 10k apart (weights within 0.1 % of each other) spread 1.12× / 1.23×
  at K = 8 / 15 on the headline but ±3 % on the geomean without franka. **Compare networks on the geomean
  without franka, and report franka separately.** Repeats of one checkpoint: 1–5 % (20 % with a franka blow-up).
- Seeds of one recipe at 1M differ ~10 % without franka (K = 8: 0.72 vs 0.79; K = 15: 0.219 vs 0.244). On that
  measure the 1M recipes are level: budgets 0.79 / 0.242, both 0.84 / 0.244. The gaps quoted below between
  plain, budgets and both at 1M are mostly franka. 500k → 1M is real but smaller than the headline says:
  0.82–0.86 / 0.27–0.32 → 0.72–0.79 / 0.22–0.24.
- Three seeds of the plain 1M recipe, full suite (`out/eval/score3-report.md`), without franka at
  K = 5 / 8 / 10 / 15 / 30: 2.12 / 0.73 / 0.46 / 0.217 / 0.067, 2.29 / 0.77 / 0.51 / 0.243 / 0.078,
  2.10 / 0.73 / 0.47 / 0.225 / 0.068; released 2.00 / 0.74 / 0.48 / 0.229 / 0.079 (K = 45 / 60: 0.053 / 0.034
  against 0.039–0.044 / 0.030–0.031). So our 1M networks are the released one at K ≤ 15 and better from 30 up;
  the default checkpoint stays the released one. Material ranges `both-mid` / `both-wide` (node runs): no win
  on the soft bank below K = 45, worse at K = 5, franka stuck near 18–22, stiff swing at K = 15 worse.
  The 1M network's tri_ke 10 drape that did not rest (7.5 mm/s) did not recur in 4 repeats (0.005–0.04).
- Mid-run (LR still high) checkpoints jitter up to 1.38× even 10k apart; a run cut short does not rank recipes:
  the final order of plain / budgets / both holds only from 900k on, and score(100k) / score(1M) is 1.9–5.0.

Training recipe options (ours; defaults = upstream): `train.material_log` (names in `material_ranges` sampled
log-uniformly, default `[edge_ke]`), `train.tri_ka_ratio: [lo, hi]` (tri_ka = tri_ke × ratio, replaces the tri_ka
range). The run also writes `episodes.jsonl` (one line per ended episode: reason done/stretch/dropped/nonfinite,
K, horizon, material) and logs `loss_max`, `accepted_mean`, `ends`, `max_memory_gb`. An episode costs
horizon × K × pool/batch training steps (128 × 60 × 1.5 = 11.5k). The edge-ratio check rejects mostly at high K
(K = 60: 8–20 % of episodes), not at high stiffness.

Upstream's recipe re-run unchanged, twice (`outputs/train-repro` seed 317, `train-seed2` seed 318; 500k steps,
~100 min each): 2.34 / 0.93 / 0.72 / 0.31 / 0.12 and 2.38 / 0.91 / 0.62 / 0.34 / 0.12, i.e. 16–37 % worse than
the released network at K ≤ 15 and ~20 % at 30, with the two seeds within 8 % of each other: a real gap, not
seed variance. Consistently worse on crumple (1.2–1.8×), franka (1.2–4×) and the resting drape (0.04–0.06
mm/s vs 0.013–0.03); no consistent gap on trampoline, jump, slide, swing, free fall. All scenes complete.
Training twice as long closes the gap: the same recipe at 1M steps with the schedule stretched
(`outputs/train-1m`, `train_1m.yaml`) scores 2.14 / 0.76 / 0.49 / 0.24 / 0.08 — level with the released
network at K = 8–15, better at 30 (also without franka), 8 % behind at K = 5, crumple still 1.6× at K = 5.
The drape rests at 0.005–0.009 mm/s (released 0.013–0.032). Curve at K = 15: 0.53 / 0.30 / 0.27 / 0.24 at
250k / 500k / 750k / 1M. So the shipped 500k recipe is not what produced the release; use 1M as the baseline
recipe. One crash in ~2M training steps (illegal memory access at step 665,600): the pooled capture stream bug,
fixed (see the top of this file).
The pristine upstream code on the same 500k recipe (`outputs/train-upstream`) scores 2.23 / 0.87 / 0.68 / 0.33 /
0.127, inside the spread of our two runs: our engine changes cost nothing in training (to within ~10 %).

Recipe experiments (`train_{budgets,stiff,both}*.yaml`; runs started from the `train-exp` checkout
`.cache/wt-trainexp`), 500k steps each, against the two 500k re-runs:
- `train_budgets.yaml` (budgets 5–60, low ones doubled; materials as upstream): 2.22 / 0.85 / 0.56 / 0.27 /
  0.086, i.e. 6–8 % better at K = 5–8 (inside the seed spread) and 15–27 % at 10–30; sound at K = 45 and 60
  (franka residual 0.5 / 0.07 where the released network has 6.3 / 3.3); drape rests at 0.010 mm/s. But it is
  broken on stiff cloth: a hanging strip at tri_ke 3000 comes out shorter than its rest length, and the
  stiff pinned swing gains more energy than before (×1.9–2.8 at 100/200).
- `train_stiff.yaml` (tri_ke 5–300 log-uniform, tri_ka 1–3× tri_ke, density 0.05–1; budgets as upstream):
  costs on the soft-cloth bank (2.84 / 0.97 / 0.65 / 0.35 / 0.136, mostly K = 5 and franka), fixes the stiff
  strip (1.03 of theory at 3000) and the pinned swing at K ≥ 30 (0.80–0.83 with 0–12 rising steps; released
  1.05–1.20). The swing at K = 15 stays wrong for every network (0.86–1.9).
- `train_both.yaml`: 2.88 / 1.04 / 0.70 / 0.37 / 0.124; stiff strip and swing as `stiff`, drape rest as
  `budgets` (0.012 mm/s), K = 45 / 60 sound except franka.
- Stiff cloth in motion is not helped by any of them: drape residual at tri_ke 300 / 1000 is 2.7–3.6 / 12–13
  for all five networks. Training on it makes the solve stable, not faster.
At 1M steps neither experiment beats the plain recipe trained as long (`train_1m.yaml`, 2.14 / 0.76 / 0.49 /
0.24 / 0.078): `budgets` scores 2.40 / 0.91 / 0.58 / 0.28 / 0.094 and is still broken on stiff cloth (strip at
tri_ke 1000–3000 far shorter than rest, 100/200 swing gains energy at every K); `both` scores 3.23 / 0.99 /
0.63 / 0.32 / 0.100 with franka 2.5–8× worse, i.e. its soft-cloth cost grows. And the plain 1M network
already has the stiff-cloth fixes: strip 0.99 of theory at tri_ke 1000 and 3000, pinned swing at 25/50 and
100/200 right from K = 30 (0.81, 0 rising steps; the released network gains energy there). So the
stiff-membrane energy gain was under-training, not the material range. What the 500k comparison showed
(budgets ahead of its controls) did not hold. Still open for the 1M network: K = 5 (8 % behind the release),
crumple at K = 5–8, the 100/200 swing at K = 15 (0.91, 114 rising steps), and one stiff-sweep drape at
tri_ke 10 that did not rest (7.5 mm/s, one run). One seed each; `train_1m_seed2.yaml` and `train_2m.yaml` are
running (`.cache/run_training.sh` starts runs detached, with resume).

## What limits convergence (`bench/residual_anatomy.py`, ours; report `out/model/residual-anatomy.md`)

No training: single steps (sheets on the sphere and a pinned swing, tri_ke 10 / 100 / 1000, in motion, at rest,
first step after rest) compared with the same step converged in float64, and re-run with one ingredient made
ideal. `Mirror` in that script is a float64 copy of the step's incremental potential built from the engine's
tensors (inertia, gravity, membrane, bending + damping, body contact, friction with stored slip, dense Hessian);
it agrees with the engine's gradient to the float32 floor (3e-5 … 0.013 vertex weights) and has no cloth
self-contact, so steps with folds touching are skipped. Experiments: `states` (once), `anatomy`, `curves`,
`reach`, `folds`, `oracles`, `loop`; `--cases` takes beginnings of names (`swing`, `cap-100-`); < 10 min each
(`oracles` and `loop` per scene). `--stiffness 10,30,100,300` sets the tri_ke values of states and cases,
`--variants plain,coarse4` those of `loop`; a step without x* (a network that diverged) is skipped with a note.

- κ = largest Hessian eigenvalue over M/dt²: 30–300 at tri_ke 10, 230–870 at 100, 1900–7300 at 1000. It sets the
  rate: the error shrinks by 0.60–0.75 per iteration at tri_ke 10, 0.77–0.95 at 100, 0.89–0.993 at 1000,
  geometrically, the same factor in every wavelength band (the network is no smoother), down to the float32 floor
  (residual of the float32-rounded solution: 0.0006–0.0024 at tri_ke 10, 0.005–0.025 at 100, 0.05–0.25 at 1000;
  reached at 20–30 iterations on soft cloth). Error left after K = 5 / 15
  / 30 as a share of the start guess's: 12–23 / 0–2 / 0 % (soft), 47–72 / 11–38 / 2–17 % (100), 84–98 / 66–90 /
  41–73 % (1000). At 1000 the backlog grows: the swing is 1 mm off its step solution at K = 5.
- The leftover error is long-wavelength where the sheet allows it (free 50 h sheet at tri_ke ≥ 100: 56–89 % of the
  power above 32 h; pinned sheet: 67–98 % in its mean displacement), in the step's softest modes (error energy
  50–85 % inertia), in-plane, and not at contacts or pins. The residual (vertex weights) is 54–90 % below 4 h:
  it does not see that error. In draped folds the error is at 4–16 h and shorter.
- One network evaluation reaches exactly one hop, plus global channels (gradient normalisation, step scale: one
  vertex's gradient can move every vertex's step). A change travels ~1 hop per iteration at the percent level
  (light cone 3). DAT clips nothing in the folded drape (94–102 % of the update passes).
- At equal K, one step (plain / oracle residual; K = 8): exact line search on the network's direction 0.9–1.1× in
  motion at tri_ke ≥ 100, 1.0–1.4× soft; 1.2–3.6× on the first step after rest (tri_ke ≤ 100), the only place the
  scale matters. Galerkin coarse correction before every iteration, 4 h grid: 1.6–6.4× at tri_ke ≤ 100 in smooth
  motion (2 h 2.3–7.8×, 8 h ~0.75 of 4 h, one cell for the whole sheet 0.9–2.3×), 1.3–2.6× at 1000 with error
  2–11× lower. K-step Jacobi-PCG is no better than the network (0.7–1.6×, worse with contact): no one-level
  first-order method has headroom. One Newton step reaches the K = 15 residual in 16 of 23 cases, two the K = 30
  one in 16; at contact onset Newton is slower than the network (cubic penalty). Start guess extrapolated with
  the last acceleration in all axes: 1.9–4× at tri_ke ≤ 100 in smooth motion, nothing at 1000, 2–3× worse on a
  velocity jump (the engine's start is within 0–21 % of the plain inertial one).
- Kept on over 11 steps (`loop`): coarse 4 h 1.9–5.5× lower residual at K = 8 and 2.8–9× at K = 15 for tri_ke 100
  smooth motion, extrapolated start 2–5×, and they multiply (swing-100 at K = 15: 4.1 → 0.10; plain K = 30 1.08).
  Nothing at contact onset. At tri_ke 1000 the coarse correction lowers the error 1.3–5× but not the residual, and
  destabilises K = 8: the fine level does not smooth at that κ.
- The released network behaves the same (residual 1.03×, error 1.02× over 62 rows; oracle gains within ±30 %).
- Not covered: cloth self-contact beyond the engine residual (stiff folds at rest plateau at ~1.1 vertex weights
  for any K), tets, plasticity, stiff bending, anything learned.

## Extrapolated start guess (`solver.initialization: extrapolated`, ours, opt-in)

Start guesses (`Solver.predict`): `inertial` x̂ (what training uses), `adaptive` (default) x̂ plus the last step's
vertical acceleration clamped to [0, g dt²], `extrapolated`: per optimizer group, B = x̂ + β dt w a in all axes,
a = v − v_prev, w = clamp(a_n·a_n−1 / max(|a_n|², |a_n−1|²), 0, 1) per vertex (a_n−1 in
`Solver.last_acceleration`, one solver = one trajectory), instead of the adaptive A, if E(B) − E(A) < −0.5 ·
½|B − A|²_M / h² (`EXTRAPOLATION_MARGIN`; an
extrapolation that lands on the solution passes at 1). E(B) − E(A) = g(midpoint)·(B − A), exact for a quadratic,
one gradient evaluation (the step's own contacts: body planes, the cloth snapshot; none without DAT). The DAT
walk then goes to the chosen start. Eager `Solver.prepare` and the captured `IterationGraph.prepare`;
`DeformableBody`, `JointBody` and training raise.
- Why that guard: on velocity jumps (an impact, a kick) the extrapolation is 2–4× farther from x* than A, and its
  energy is then higher. Measured on 96 single steps (`bench/residual_anatomy.py` cases × 4 steps): the energy
  sign picks the closer start in all but rest steps at the float32 floor; per-vertex guards (magnitude clamps,
  relative to |v|, per-vertex force gates, skipping vertices in contact) all lose part of the gain or the kick.
- Why the consistency weight w: without it a K = 5 drape failed to rest in 2 of 17 runs (1.3–1.5 mm/s at 8 s).
  There 96 % of the kinetic energy was in 1 % of the vertices, a fold tip bouncing on the ground (free fall for
  ~10 steps, a touchdown, again): every touchdown is a velocity jump that the extrapolation carried on, and the
  group energy test let it through. From that saved state: energy test alone rests 0 of 4, with w 3 of 4,
  adaptive 3 of 4; from scratch with w 9 of 9. w alone (no energy test) is not enough: K = 5 drape 7 of 9, crumple
  4 of 4 still at 4–12 mm/s at 10 s. Accelerations that keep their direction keep w ≈ 1, so smooth motion is
  unaffected.
- Cost: `_extrapolation` + one gradient + 3 small kernels + one reduction per group: +17 µs per step crumple,
  +38 sphere, +37 trampoline (3 groups); each captured alone, min of 300 replays.
- Closed loop (analysis cases, 11 steps from the saved states, 1M network, mean of the last 5 steps; kick = the
  first step after rest): error vs x* [µm] adaptive → extrapolated at K = 8 / 15: drape-10 impact 4.6 → 0.77 /
  0.48 → 0.072; drape-100 120 → 77 / 47 → 16; cap-10 impact 9.4 → 1.9 / 0.78 → 0.16; cap-100 impact 106 → 68 /
  33 → 22; cap-10 slide 3.5 → 1.7 / 0.25 → 0.17; cap-100 slide 28 → 12 / 8.5 → 3.2; swing-10 fall 38 → 3.4 /
  10.7 → 0.76; swing-100 fall 260 → 123 / 122 → 17. Kicks: level ±20 % but swing-100-kick 1.2× worse; rest:
  level or better. K that matches today's K = 15 error: drape-10 ≈ 9, drape-100 ≈ 10, cap-10 impact ≈ 10,
  cap-100 impact ≈ 12, cap-10 slide ≈ 14, cap-100 slide ≈ 10, swing-10 ≈ 6, swing-100 ≈ 8; kicks 15.
  (Energy test alone: drape-100 8, swing-100 7, otherwise within ±1.)
- Bank (graph path; geomean without franka, 3 runs vs 7): 1M network 2.10 / 0.729 / 0.218 → 1.44 / 0.553 /
  0.183 at K = 5 / 8 / 15 (spread ≤ 3 %; energy test alone 1.98 / 0.626 / 0.184); franka 2.30 / 0.85 / 0.37 →
  1.60 / 0.73 / 0.35; no blow-ups. Released network, energy test alone (2 runs each): 1.96 / 0.744 / 0.228 →
  1.76 / 0.657 / 0.213.
- Checks (1M, K = 5 / 8 / 15, 2 runs): 40° slide 0.59 / 0.79 / 0.93 → 0.79–0.82 / 0.997 / 0.998; swing energy
  rises 185–203 / 56–70 / 0 → 0–2 / 0 / 0, return height 0.70 / 0.74 / 0.79 → 0.79 / 0.78 / 0.79 (= converged);
  hold, free fall unchanged; drape rest 0.007–0.008 / 0.006 / 0.0052–0.0059 mm/s (K = 15 over 4 runs; adaptive
  0.0050–0.0054), K = 5 drape rests in 9 of 9.
- Trampoline: the first ball recovers 0.89–0.91 of its fall (adaptive 0.83–0.84, adaptive K = 60 0.95, energy
  test alone 0.92–0.94): less numerical damping, below the converged answer, not an energy gain.
- Why not the default, energy gain on bodies rolling or sliding on the ground. `can` (K = 30): after the release
  the can accelerates along the ground and falls off it, COM speed 60 → 800–1200 mm/s by 6.3 s (3 of 4 runs, the
  fourth at 240 mm/s and growing; energy test alone 2 of 2); adaptive and adaptive K = 60 slow down, 60 → 9 mm/s.
  Scaling the extrapolation by 0.5 or 0.8 does not stop it. Mechanism: the acceleration is consistent
  (w ≈ 1) and lowers the step's energy, but the solve barely moves that mode (free motion in frictional contact):
  when the end of a step stays near its start, the adaptive start keeps the velocity (momentum) while the
  extrapolated start keeps the acceleration, so an under-converged rigid mode accelerates on. Slower to settle,
  same cause: `cup` 3.1–3.6 mm/s at 2 s after its end (2 runs; adaptive 0.3–0.43), `crumple` 0.2–2.0 mm/s at 10 s
  (4 runs; adaptive 0.06–1.2 over 7, adaptive K = 60 0.07–0.43 over 4). Crumple's late motion is 90 % rigid
  rocking of the crushed ball; it is not a feedback at rest: from a state made with the adaptive start the
  extrapolated start rests (0.07–0.15 mm/s, adaptive 0.34), from one made with the extrapolated start neither does.
  Whole scenes (sphere, trampoline, crumple, jelly, rigid-trampoline, 4 runs each, energy test alone) complete
  with max stretch in the same range; collider depth events in both modes alike (sporadic, 0.1–6 mm).
- Not done: `DeformableBody`, `JointBody` (the energy test needs the step's gradient at their 5 start-guess call
  sites, one of them a captured kernel launch; not worth it while opt-in). Not tested: BDF2, `view.py` grab.

Per scene (released network; rule: a scene takes the smallest K of 6 / 8 / 10 / 12 at which the extrapolated
start is at least as accurate as its own setting today, i.e. completes, scene quantities within today's spread
or closer to a K = 60 default-start run, rest speed, stretch, depth, crossings no worse, its eval groups no worse
than K = 15 default, checks no worse; ≥ 4 runs per setting, `--set` on the scene YAML):
- Uses it: `beam-mass-ratio`, K = 12 (was 15). Trajectory rms to the K = 60 mean 0.037–0.047 mm (today
  0.10–0.13; the sag is 4.9 mm, first overshoot 7.1), first overshoot of the tip −7.14 … −7.06 mm (today
  −7.13 … −7.08, K = 60 −6.95; 12 runs each), rest speed at 2 s 0.004–0.009 mm/s (0.026–0.035). K = 10 overshoots
  to −7.25. Step 0.706 → 0.592 ms (B/A 0.842 [0.820, 0.863]), 11.8 → 14.1× real time.
- Not: `sphere` (5-layer drape held to 10 s): does not rest at 8 / 10 / 12 in 3 / 3 / 2 of 4 / 4 / 6 runs
  (0.06–0.63 mm/s; today 0.017–0.019, K = 60 0.012–0.013, default start at K = 12 0.021–0.024 in 4 of 4: the
  start, not K); its eval groups at tri_ke 10 (closing 1.7 / 3.9× at K = 10 / 8) only from 12.
  `trampoline`: first ball's rebound 364–401 mm at K ≤ 10 (today 402–407, K = 60 433–434); at 12 the small ball
  leaves the sheet in 2 of 4 runs (0 of 8 today and K = 60). `rigid-trampoline`: soft ball rebound 277–339 mm
  at every K (today 344–350, K = 60 400–403). `jelly`: at K = 10 the big ball rolls 0.3–0.4 m away with the
  sheet in 3 of 4 runs; at 12 fine in 16 of 16 (ball and sheet drift between today's and K = 60's, second ball
  rolls off the slab at 2.77–2.90 s, today 2.82–2.87, K = 60 2.68), but with the scene run on to 8 s the sheet
  and ball move at 1.0–1.8 mm/s (today 0.4–0.9, K = 60 1.7) and the drape check stays at 0.8 mm/s in 1 of 9
  runs at K = 10 and 12 (default K = 15: 0 of 6): not demonstrably safe one step above a failure.
  `squishy-ball`: the ball rolls away (end speed 91–295 mm/s at K = 8–12, today 70–74, K = 60 31–33).
  `teapot-random` (K = 30): NaN at K ≤ 10 in 4 of 4 runs, at 12 in 2 of 4. `beam-stiffness-ratio`: farther from
  K = 60 at every K (trajectory rms 71–144 mm, today 54; tip sag 421 … 373 mm, today 424, K = 60 427).
  `twist` (K = 10, so 6 / 8): eval groups for its self-contact (stacked × 1.5–1.7, closing × 1.3–3.9 at K = 8).
- Not candidates: `can`, `cup`, `crumple` (the failure above; the checks agree: cup 1.0–7.7 mm/s at every K,
  crumple FAIL in 3 of 12); co-sim scenes (not implemented); scenes already at K = 5 (`ballet`, `rumba`, `jump`,
  `two-layers`, `franka`, `teapot-flat`; nothing to lower).
- Eval on the released network (`--set solver.initialization=extrapolated`, 3 runs) against K = 15 default:
  "all" × 2.53 / 1.63 / 1.16 / 0.84 at K = 6 / 8 / 10 / 12; ke100 / ke300 smooth × 0.27–0.69, ke10 smooth
  1.67 / 1.02 / 0.63 / 0.41, cloth+tet 0.95 / 0.80 / 0.70 / 0.62; closing worse to K = 10, stacked level at 12;
  kick, garment, franka worse at every K (× 1.4–2.3 at 12). Checks (3 runs): slide 0.95, then 0.997 from 8;
  swing at tri_ke 10 clean from 8; stiff swing return 1.96 / 1.81 / 1.18 / 0.95 (band 0.76–0.79; default
  start 0.57–0.58 at 15, 0.65 at 12, 0.78 at 10): it gains energy on stiff pinned cloth; trampoline 0.69–0.86
  (default 15 0.84–0.86).

## Step scale after rest: the secant raise (`solver.scale_raise`, ours, default 6)

The network steers its own step size: a log step scale per optimizer group and axis, carried across steps, changed
per iteration by the controller head's answer in (−3, +1), floor −20. What happens on the first step after rest
(`kick` cases of the state set: a 0.5 m/s bump on a sheet at rest; tri_ke 10 / 100 / 300; released, `train-1m` and
two-level `train-coarse-stiff-1m-solver`; per iteration against an exact line search on the float64 `Mirror` and
against x*; scratch scripts, not in git):
- At rest the scale sits at −14…−15, within an e-fold of L = dt² rms(g / m), the float noise of the gradient as a
  length; an axis nothing pulls on sinks further (two-level, hanging sheet: x at the floor). How long the cloth
  rested does not matter (1 to 1000 steps: ±0.3).
- The kicked step needs −9.5…−10.5. The gap at its start is 3.4–5.7 e-folds (10 for an axis at the floor) for
  every network, stiffness and K, and the same for a bump at the centre, at one corner, or a uniform kick; a line
  search per axis asks for the same factor as one for all (±0.5). The controller answers +1.00 on all axes for
  3–5 iterations: that many of the step's 8–15 move the cloth by < 10 % of what is missing.
- The direction is usable meanwhile: cosine to x* − x 0.62–0.70 at tri_ke 10, 0.42–0.56 at 100, 0.3–0.5 at 300
  (0.75–0.98 with ideal per-vertex lengths), 0.85–0.95 once the scale is there (soft). So it is the climb rate,
  not one scale per body: the controller knows (it saturates), its +1 bound is the limit.
- What one scale per body does cost comes after the climb, and stays: after a corner bump the controller holds
  or lowers the scale (pooled features: a sheet mostly at rest) while the line search asks 2.7–4× more for 6
  iterations (that case ends where it did, 1.5 → 1.6 µm at K = 15). And an axis left far below the others at
  rest stays e-folds behind (two-level, hanging sheet at tri_ke 10: x climbs from −20 to −12 in 30 iterations
  with its line search asking +2…+3.6 all along; its 9.6 µm at K = 30 against the plain network's 0.08 is that).
- L does not predict the scale: log scale − log L at the first iteration of ordinary moving steps is −6…−1.5
  (−10 franka), at rest −2…+2, on kicks −5…−8 where −0.7 (tri_ke 10) … −3 (100) would be right.

The change (`nn.network.secant_raise`; fused kernels and PyTorch path, so every solver: eager, captured graph,
`DeformableBody`, `JointBody`; training untouched): every network call already has the last move u, the gradient
before it and the gradient now, so the energy's slope along u before and after; for a quadratic the minimum along
u is at slope / (slope − slope after) times the move. On the axes where the controller answers ≥ 0.9
(`RAISE_GATE`) and the log of that factor (at most `scale_raise`) is more than its answer, the raise is that log,
taken from no lower than 1 e-fold (`RAISE_LEVEL`) below the highest of those axes. `fused_reduce` leaves the two
sums per statistics part (only with the option; without it the kernels compile to what they were),
`fused_finish` applies them; no flag for "first iteration of a step": across a step boundary the new gradient
is far larger (factor ≪ 1, no raise) or, at rest, as much noise as within a step. On the kicked step the second
iteration raises by 3.4–4.9 and the line search then asks for −0.5…+0.1: one iteration lost instead of 3–5.
`tests/test_scale_raise.py`: the kicked step (error ×0.35–0.45 at K = 15), both network paths give the same raise,
and 100 rest steps without one.
- Why it leaves rest alone: at rest the controller does not answer ≥ 0.9 while the slopes are noise, and at the
  floor the move changes no gradient (no curvature measured, no raise). No raise above +1 in any rest case of the
  state set, nor in 100 steps of the test; `test_bending` (the cantilever rests, its measured stiffness is
  unchanged) and `test_integrator` (K = 60 swings, BDF2's order) pass with it on. It also acts in ordinary motion
  (the controller at +1 in a step's first iterations: 15 of 350 calls on a sheet landing and sliding) and
  helps there a little.
EVAL-TABLE
- Tried and dropped on the way (plain `train-1m`, kick error [µm] at K = 8 / 15 / 30; cap = sheet on the sphere,
  hang = sheet pinned at two corners):
  - Scale at the step's first iteration bounded below by log L − 2: acts on 16–21 of 21 ordinary steps (harmless
    there: ±15 %, the controller cuts back); kick cap-100 108 / 12.5 / 0.9 → 37 / 9.1 / 1.0, hang-10 38 / 5.6 /
    0.074 → 13 / 1.9 / 0.037, cap-10 no change, hang-100 133 / 87 / 42 → 293 / 222 / 105 (farther than the start
    guess: the stiff pinned sheet again, as with the fixed reset to −9.2 tried before). Only when L jumped ×e²
    since the previous step, or with the network seeing the raised scale: the same. log L − 4: cap-10 1.3–1.7×
    worse.
  - A blind larger raise where the controller saturates (+2 / +3 / +5 instead of +1): the kick gets what the
    number happens to match (cap-10 +5: 4.9 / 0.17, +3: 6.7 / 0.51; hang-100 +3: 163 / 87 / 49, worse), ordinary
    steps pay (cap-10 impact at K = 15 0.77 → 1.4 / 0.66 / 5.1, slide 0.36 → 0.52 / 0.52 / 2.1). The amount has
    to be measured.
  - The secant per axis instead of one for the group: an axis whose move is e-folds smaller than the others'
    measures their cross-talk (two-level hang-10: x gets +1 where y, z get +3.5 and then stays at −17…−19,
    14.5 µm at K = 30, worse than without). With the gate at 0.2 that axis recovers (0.44 µm) but the rule then
    acts at rest (a raise of 2.5 e-folds within 100 rest steps of the test). The common level does it without
    (0.023 µm; level 0 / 1 / 2 e-folds: 0.023 / 0.023 / 0.045 on that case, 3.6 / 3.0 / 2.6 µm at K = 15 on the
    plain network's, so 1).
- Not tried: the scale estimate as a network input (the controller already asks for all it can; an input cannot
  lift the bound, and a wider bound means retraining the controller); a per-vertex or per-cluster scale (what
  it could gain is the corner-bump case above, after the climb; nothing on the climb).
- Not checked: tri_ke 1000; BDF2 beyond the tests; kicks from colliders that start to move or pins released
  (only velocity bumps, and the state set's landings); the co-simulated scenes beyond running (EVAL-COSIM).

## Step-scale floor: networks that stall there (open; no engine guard, and the training fixes tried do not repair it)

The log step scale (per group and axis, carried across steps) is clamped at `MIN_LOG_SCALE` = −20 (2 nm). At the
floor a move no longer changes the float32 gradient, so the inputs are a fixed point (gradient = last gradient,
last update / scale = last direction, 0.6–0.9 rms, not saturated) and the controller's answer to it decides.
- 40° slide, K = 15, eager, the step the sheet lands (gradient 3e-7 → 2e-2): `train-1m-d2` answers −0.8, then the
  unchanged gradient (move 1.4e-7 m) with −3.0, floor at iteration 3; from then −1.9…−3 every iteration, gradient
  constant, the sheet slides on at 0.168 m/s. `train-1m` on that step: −2.9 (to −18.7), then +1.0 ten times in a
  row; released: +1 from iteration 1. No runaway in the features: the controller's answer is absorbing.
- Who (the stall check below, eager, 1 run, K = 15 / 30; swing 1200 steps here): `train-1m-d2` slide 0.98 / 0.98,
  slide at tri_ke 300 0.98 / 0.98, swing 0.02 / 0.09; `train-coarse-1m` slide 0.003 / 0.21; `train-stiff-1m-d2`
  slide 0 / 0.27, swing 0.002 / 0.013; `train-coarse-stiff-1m` slide 0.001 / 0.42, slide at tri_ke 300 0.007 /
  0.024 (their K = 30 slide failures are this). The stiff swing: 0 for all. Released and `train-1m`: 0 (but
  see below). Not this: the cup speeds (scale ≥ −18.2 in the cup for d2 and two-level at K = 15 and the released network at K = 5, where
  one eager run left at 5.8 m/s, and 15); the first step after rest (scale at −14…−16, climbs at +1 per iteration).
- Healthy networks use the floor too, at converged rest: the released network ends 835 of 2141 steps there in
  `test_bending`'s 20 mm cantilever (K = 20, tiny loads; on any axis), 10 of 480 in `test_integrator`'s K = 60
  swings (eager); touches it at drape rest (K = 15 / 30: 1 / 3 iterations of 36000); `train-1m` once at the
  slide's landing. Elsewhere ≥ −19.7 (crumple), −17.2 (cup), −16.8 (can), −15 (swing). So no floor above −20 is
  below every legitimate rest step.
- Guards tried and dropped (each breaks rest or does not cure):
  - Scale at the floor read as log(initial_scale) = −9.2, in the network (both paths, so every solver): d2 slide
    0 → 1.05 / 0.95 / 0.99 at K = 8 / 15 / 30, two-level 0.91 / 0.97 / 0.95, stiff d2 0.69 → 1.00, stiff two-level
    0.83 → 0.91 (K = 30); d2 drape rest unchanged. But the released cantilever no longer rests (test_bending) and
    BDF2's order in test_integrator falls to −2.8.
  - Reset to −9.2 at the start of a step that ended at the floor: d2 slide 0.98 (K = 15), 0.68 (K = 30, it dies
    again within the step); the cantilever does not rest.
  - Higher floor: d2 slide (K = 15) 0.36 / 0.57 / 0.985 at −18 / −16 / −14; at −14 the released cantilever's
    statics are off (D_eff spread 9.5 %, test allows 4 %); −16 passes but cures half.
- What separates stall from rest: Q = dt² rms over the free vertices of (g / m), per axis, over the floor's step
  e^−20: the gradient in floor steps. Healthy networks at the floor (all at rest): cantilever ≤ 60 (any network),
  drape rest 80–170, the tri_ke 100 hang at rest 510–2000 (released, K = 15: 125 of 6000 iterations at the
  floor). Rest noise in floor steps wherever the scale is (released, K = 15, 400 steps from the state set's rest
  states): tri_ke 10 median 60–180, tri_ke 300 median 1.1–1.2e3, 99th percentile 0.9–1.4e4 (stiff hangs at
  tri_ke 300 / 1000 do not rest at K ≤ 15: 26–106 mm/s). Stalls: after the slide's landing 1e4–3e8 (median 5e7),
  sliding on at the floor (stiff d2, K = 30) median 2e4, which is the whole correction of a sliding step; d2's
  swing 1e4–1e6; `train-1m`'s landing touch 4–5e4 (1–2 iterations). So no Q threshold is a clean engine guard
  (stalls go down to the size of a step's correction, stiff rest noise up to 1e4). In the stall check's cases
  (all in motion) healthy networks never reach the floor (released: log scale ≥ −16.7), so there Q > 1e4 is safe.
- **Stall check** (`eval_network.py`, `stall` in CHECKS; eager path, `floor_watch` hooks the network): share of
  iterations with some axis at the floor and Q > 1e4, on the 40° slide (180 steps), the same at tri_ke 300, the
  pinned swing (450 steps) and the swing at tri_ke 100; pass ≤ 0.001 (3 iterations of the slide at K = 15).
  84 s for the released network at K = 5 / 8 / 15 / 30, 2–4× that for depth-2 (PyTorch path).
  Released: 0 everywhere; `train-1m`: 0 but for the slide at K = 5 (0.02: its landing touch takes a few steps of
  5 iterations to climb out; its fine-tunes 0). A stall's onset is chaotic: two runs of `train-coarse-stiff-1m`
  at K = 30 gave 0.16 and 0.42 on the slide; read it as pass/fail.
- Training fixes tried (60k-step fine-tunes, each against a control fine-tuned identically without the change;
  commit 8e139eb, reverted): (a) the floor straight-through in training (`clamp_min` forward, identity backward,
  both network paths; inference bit for bit unchanged); (b) 5 % of frames started at the floor, the last update
  rescaled with the scale so the inputs are those of any frame start (`EpisodePool.accept_many`).
  - In training's own states they work: the pool of the 1M run with every episode put at the floor, `ft-d2`
    control climbs +0.2…0.7 per iteration (1 of 9 episodes stays at the floor), the fixed one +0.5…1 (none
    stays); the normalised controller gradient there points up in every episode.
  - They do not repair the stall. d2 (from weights only: fresh optimizer state, the 1M run's pool; `--resume`
    of a checkpoint built by a scratch script): slide 0.81 / 0 / 0 / 0 → 0 / 0 / 0 / 0.44 at K = 5 / 8 / 15 / 30,
    stall share 0 / 0.98 / 0.98 / 0.98 → 0.97 / 0.98 / 0.98 / 0.94; at the stall it now answers −3.00 on every
    axis (control −1.5…−2.6) although its update is a descent direction (cos(g, u) −0.98 / −1.0 on x / y).
    Two-level stiff (`train-coarse-stiff-1m`): slide at K = 30 0.85 → 0.82, stall 0.21 → 0.13. Also tried on d2,
    none repairs (stall at K = 8 / 15, eager): 10× the LR (3e-5) 0.91 / 0.95 (control 0.98 / 0.98); 10 % of the
    pool's episodes a flat sheet dropped onto a static slab tilted 0–45° (as training data) 0.93 / 0.93 (control
    0.98 / 0.98).
  - Costs: on the plain network (`train-1m` fine-tune) the released can moves at 0.8–1.6 m/s at K = 5 in 4 of 4
    runs (control 11–20 mm/s); step score "all" × 1.07 / 1.08 / 1.04 / 1.01, ke10 × 1.20 / 1.24 at K = 5 / 8.
  - Where the slide stall comes from: not the landing's free fall (started in contact: the same), not float
    rounding of the stored last update (the network's own update stored instead, as training does: the same).
    The collider barrier (training had none) makes it permanent: without it every d2 network
    stalls from the landing for 30–48 steps (fixed 36, control 48), then climbs out; with it, never. `train-1m`:
    no stall either way. So what training would need is the barrier's held states (proposals projected,
    gradient into the plane released), and even then the landing onset is d2's own: not known how to train it
    away. Not tried: a from-scratch run with (a) + (b). Training with the barrier now exists (`train.barrier`,
    "Training on the solver we run"); `train_coarse_stiff_1m_solver.yaml` is the run that asks this.

## Fine-tuning ("rung 2": judge a network change in ~10 minutes)

```
train.py --config train_ft.yaml --resume outputs/ft-start/checkpoint.pt --output outputs/ft-<name> [--steps N]
bench/eval_network.py --weights outputs/ft-<name>/weights_1060000.pt --out out/eval/ft-<name>   # --parts step: 50 s
bench/eval_network.py --compare out/eval/v3/ft2-control out/eval/ft-<name>   # the fine-tuned control, never the start
```
Continues the 1M run from step 1M (its pool, optimizer state and sampler; `--steps` = absolute end step, keep the
YAML's schedule end equal to it) for 60k steps: 9–11 min on GPU 0 shared with a training and a scoring job (90–125
steps/s); a score 2.4 min alone on a GPU. `out/eval/v3/ft2-control` is the control of `train_ft_stiff.yaml`
(`--without trampoline --parts step`, as networks with a coarse level were scored before they had fused kernels); a fine-tune on another
range needs its own control. `outputs/ft-start/checkpoint.pt` = `train-1m/checkpoint.pt` + the pool's `ends`
counter (that run's code did not save it yet). Any config may resume a checkpoint: the configured network may
have parameters the checkpoint lacks if it still starts as the checkpoint's function (a new part ends in a layer
of zeros; `runner.load_grown` compares the two networks bit for bit on a random input and refuses otherwise).
They get an AdamW of their own at `train.new_parameter_lr_scale` × the LR (30 in `train_ft.yaml`). At 1× a new
input's weights stayed at rms < 1e-3 over 30k steps (Muon moves each entry ~6e-7 per step at LR 3e-6).
A fine-tune's own checkpoint cannot be resumed with new parameters (its "new" optimizer is not mapped back).
A run of which only weights exist (`train-1m-d2`, `train-stiff-1m-d2`, trained on the other node) resumes from a
checkpoint put together from its weights, fresh optimizer state (`build_optimizers(...)`'s empty state dicts) and
the pool, sampler and step of a run on the same recipe (`ft-start`); no code change. Its control starts from the
same file.

What it measures (on the old score: bank geomean at K = 5 / 8 / 15 / 30, median of 3 scores):
- Scoring noise is small: 1M network 2.13 / 0.741 / 0.235 / 0.080, spread 1–5 %; the code here vs f71d00b
  agrees (2.14 / 0.757 / 0.239 / 0.078).
- Training noise is not: the 1M run's own late checkpoints (960k–990k, LR ≤ 1e-6) score 0.79–0.84 at K = 8 and
  0.26–0.29 at 15, the 1M one 0.75 / 0.23: the start is a lucky draw. Fine-tuning the unchanged network at LR
  1e-6, 3e-6, 1e-5 (cosine to 1e-7) lands in that band, 0.82–0.85 / 0.26–0.28 (5–17 % worse than the start),
  without order in the LR; 3e-7 stays closest (2.23 / 0.76 / 0.25 / 0.078). So a single fine-tune carries
  ~±10 % of training noise: compare against the fine-tuned control (same LR), never the start, and treat
  differences < ~15 % as none. LR 3e-6 chosen: inside the band, high enough for the unchanged weights to adapt.
- Not known: whether a fine-tune's verdict predicts that of a full run.
- Tried with it, negative: the remaining iteration budget as a network input (two inputs through a zero-initialised
  layer; branch `worktree-agent-a414fa38a5984b02a`, not merged). Scores equal to the fine-tuned controls at
  K = 5 / 8 / 15 / 30 and the new weights stay at rms 0.003 (other inputs 0.39), as the no-headroom analysis
  above predicted.

## Two-level network (`network.coarse`, ours; experiment, report `out/model/two-level.md`)

`network.coarse: N` (default 0 = the network as before; old checkpoints load unchanged) adds `nn.network.CoarseLevel`:
the optimizer once more (encoder, one mean-aggregation block, head; 113,574 → 217,545 parameters) on coarse nodes.
- Coarse nodes (`network.clusters`, any triangle mesh, built once per mesh in `MeshGraph.build`): greedy seeds at
  least N mesh edges apart, every vertex joined to its nearest seed; coarse edges between clusters that share a
  mesh edge. N = 4: 15–21 vertices per node (sheets and all training garments), 8: 53–76, N beyond the mesh:
  one node per connected part.
- A coarse node sees the mean of its vertices' 9 input features, the gradient channels re-normalised to unit rms
  over the coarse nodes. Its head's output goes back to the node's vertices, is smoothed by N/2 neighbor means on
  the fine graph and added to the fine level's direction **before the tanh**. As an update of its own (added after
  the tanh, bounded or not) it wrecks the trained step-scale controller: updates beyond the scale read as "too
  large", the scale falls to its floor and the solver stops (soft cloth, first step after a converged one).
- Fused (`nn/fused.py`), in the plain network's four launches, every optimizer group with coarse nodes of its own
  (`Solver` builds the group graphs with them), so cloth + tet scenes run. Reduce also zeroes the coarse feature
  sums; encode adds every vertex's 9 features into its node's sum (int64 fixed point, deterministic); update gets
  one extra program per 16 coarse nodes (`_coarse_level`) that does the whole coarse level: the group's coarse rms
  (each program sums it from the sums), the node's encoder, its neighbors' encoders again (4 neighbors per dot;
  reading them would need a launch of its own, which measured 14 µs, the depth of one update program), block and
  head; the fine programs leave their head's output before the tanh. Finish adds the coarse output through one
  precomputed sparse map (cluster → vertices, then the N/2 smoothing means; `_prolongation`, ≤ 6–7 nodes per
  vertex on sheets, 14 in the trampoline's tets) and takes the tanh. The update launch runs 4 warps with a coarse
  level (2 made the coarse programs the launch's tail, 32–46 µs). Without a coarse level the kernels compile to
  what they were: output bit for bit the same (released network, one group, groups, both tile sizes).
  Equal to the PyTorch network to FP16 rounding: largest update difference 5.7–8.5e-3 of the largest update
  (the trained two-level network, sheets of 1.6K / 14.4K vertices, cloth + tet groups each against its own
  network), where its fine level alone (coarse head zeroed) differs by 7.1e-3 and plain networks by 2–6e-3; the
  coarse level's own part of the update agrees to 3.6e-3 of its size (rms 2e-3; one smoothing mean too few
  would be 5e-2 of the update, a coarse output 3 % off 6e-3). `tests/test_coarse.py`: groups, independence,
  captured cloth + tet scene. `trampoline` with the stiff two-level network runs (stretch ≤ 1.27, no ball
  vertex through the sheet, clearance ≥ 1.33 mm).
  Cost per network call, each launch captured alone, min of 300 replays, on GPU 1 shared with trainings (alone
  not measured yet): plain / two-level µs, sphere 37 / 43, crumple 31 / 39, trampoline 36 / 48 (update launch
  +2 / +4 / +9, finish +2–3, encode +0–1). The rejected layouts: the coarse block and head as a launch of their
  own +16–17 µs; at 2 warps (scenes < 12K vertices) +14–34.
- Step score on the fused path (`train-coarse-stiff-1m-solver`, 2 runs; scorings in the worktree of c1b4b9d,
  `out/eval/fused2/`): against its PyTorch-path scores (`--without trampoline`) "all" 1.00 / 1.00 / 0.997 / 1.02
  at K = 5 / 8 / 15 / 30, ke100 / ke300 0.97–1.02, ke10 1.11 at K = 30 only (float floor), franka 1.33 at K = 5
  (2 chaotic cases): the same network. Cloth + tet (trampoline, now scored) against plain `train-1m`: ×0.71 /
  0.66 / 0.54 / 0.46. All groups against `train-1m`: "all" ×0.875 / 0.84 / 0.68 / 0.55.
- Equal accuracy (K = 10 and 12 scored for both, log error interpolated): the plain `train-1m` error at K = 15 is
  reached by the two-level network at K = 12.6 ("all"), 14.8 (ke10: no gain), 11.2 (ke100), 11.7 (ke300).
  Per iteration it costs +6 / +8 / +12 µs (sphere / crumple / trampoline, above) on plain iterations of
  ~107 / 80 / 97 µs, i.e. +5–12 %. Estimated from those (not measured), at the plain K = 15's error the
  two-level step costs 0.91–0.95× ("all"), 0.84–0.86× (ke100), 0.87–0.89× (ke300) and 1.03–1.10× (ke10, slower);
  in the plain K = 15's time it runs K ≈ 13.3–14.2 and leaves 0.77–0.89× the error ("all"; ke100 0.55–0.66,
  ke300 0.75–0.83, ke10 1.13–1.33).
  Step times alone on GPU 1 (`step_time.py --set solver.iterations=K --b-set weights=…`): not measured yet.
- Training: the static buckets pack the coarse graphs like the fine ones (`batch._pack`; room for n_cap / 4 coarse
  nodes, a clear error beyond). `train_ft_coarse.yaml` grows the 1M network (control: `train_ft_stiff.yaml`, both
  on tri_ke 5–300). From scratch, not run: `train_coarse_1m.yaml` (the plain 1M recipe with the level; controls
  are the plain 1M seeds; the depth-2 arm is `train_1m_depth2.yaml`) and `train_coarse_stiff_1m.yaml` (on
  `train_stiff_1m.yaml`, next to `train_stiff_1m_depth2.yaml`). `tests/test_coarse.py`: clusters, the bucket
  against single meshes, growing a checkpoint.

What 60k-step fine-tunes show (gain = fine-tuned control / two-level, both on the PyTorch path; closed loop of
`residual_anatomy.py anatomy --stiffness 10,30,100,300`; three two-level networks trained apart agree to ±20 %;
two controls differ by ≤ 12 %, once 1.4×; all scored on the solver of ea78f44, before the collider barrier and
the walk-ahead detection):
- Smooth motion (pinned swing, free drape), residual ; error against the converged step, K = 5 / 8 / 15:
  tri_ke 100 1.9–2.5 ; 2.7–2.9 / 2.1 ; 2.4–2.6 / 2.2–3.2 ; 2.8–3.1, tri_ke 300 1.7–2.0 ; 2.3–2.8 / 1.8–2.5 ; 2.6–2.7 /
  1.4–2.2 ; 2.7–3.2, tri_ke 30 1.2–1.8 ; 1.8–1.9 / 1.7–2.1 ; 1.5–1.7 / 1.4–1.9 ; 0.9–1.6, tri_ke 10 0.8–1.9 ; 1.0–2.0.
  The long-wave (> 16 h) part of the error falls 3–11×. The exact 4 h coarse solve on the same cases (oracle,
  `loop`): 3–8 ; 2.6–11. So the learned level recovers 30–70 % of the oracle's gain (in log) at tri_ke 100–300 and
  20–60 % at 30; at tri_ke 100–300 K = 8 has the error of plain K ≈ 14–15 and the residual of K ≈ 12–13 (at 30:
  K ≈ 10).
- Contact (cap on the sphere): 1.0–1.4 ; 0.8–1.2 (the oracle: 0.4–1.2 ; 1.2–1.8). At rest (tri_ke ≥ 30, K ≤ 8) 2–7×.
  The first step after rest is worse: error 0.5–0.8× at K = 5–8.
- Soft-cloth bank without trampoline (PyTorch path, 3 scorings, spread ≤ 5 %), geomean without franka at K = 5 / 8 /
  15 / 30: 0.94 / 0.31 / 0.092 / 0.026 against the control's 1.68 / 0.44 / 0.123 / 0.032; four two-level networks
  0.90–0.98 / 0.30–0.35 / 0.088–0.097 / 0.025–0.028, four plain ones (1M start, controls, a soft-range fine-tune)
  1.24–1.68 / 0.40–0.44 / 0.111–0.123 / 0.030–0.036. Crumple 2–10× better, jump 1.2–1.4×, single drape 0.9–1.3×; the
  5-layer drape is 13–24 % worse, in every clustered two-level network. 40° slide 0.91 / 1.05–1.09 / 1.00 of exact
  (control 0.64 / 0.83 / 0.94): 5–9 % too fast at K = 8. Swing: 0–2 steps with an energy rise at K = 8 (109–120).
- Franka is not settled by fine-tunes. Its states "carried fast" and "stretched" (cloth dragged by contact
  and friction; after an event the step scale runs to its bound and stays) end at residual 30–77 / 6–33 at
  K = 15 in all eight two-level networks, against 7–10 / 1.2–1.5 for the control, the 1M start and the depth-2
  network, but also at 37 / 12 and 84 / 8.9 in two more plain networks (a soft-range fine-tune, the control at
  LR 3e-5). In the main two-level network the correction is the trigger (its output zeroed: 14 / 4.1). Tried on
  it and removed: a per-vertex gate on the correction read from the fine latent, mean |feature| per node as extra
  coarse inputs (both trained: no change), zeroing the correction within 2 edges of collider contact at
  inference (franka 17 / 3.4, crumple 2–25× worse than the control).
- One node per connected part: half of that at tri_ke ≥ 100 (1.2–1.7 ; 1.4–2.7), nothing below.
  8 h nodes: level with 4 h at tri_ke ≥ 100, ~0.9 of it at 30. Coarse level on the first 3 iterations only (no
  retraining): the residual gain stays at K ≤ 8 (1.5–2.2), half the error gain; first iteration only: no error gain.
  240k steps instead of 60k: residual gain +3–45 %, error gain unchanged. Trained on tri_ke 5–25 only (against a
  soft-range control): the error gain on stiff cloth stays (tri_ke 100 2.3–3.6, 300 2.0–2.9).
- The equal-size alternative, a second block on the fine graph (`network.depth: 2`, grown with the new block as
  the identity; one run): level with the coarse level on soft cloth (tri_ke ≤ 30: 1.1–2.4 ; 1.2–2.3), better at
  contact (1.1–2.0 ; 1.0–2.5), no loss on the first step after rest, franka intact, slide 0.78 / 0.92 / 0.98; but
  half the gain or less on stiff cloth in smooth motion (tri_ke 100–300: 1.3–1.8 ; 1.2–1.6) and at rest, bank
  without franka 1.26 / 0.40 / 0.103 / 0.030 (crumple not helped), swing energy rises 248 / 181 at K = 5 / 8. So
  the coarse graph is what reaches stiff cloth, and depth is the safer gain on soft scenes.
- Not known: coarse level and depth 2 together; depth 2 has no fused kernels.

From scratch, 1M steps, scored with the step score and checks (`out/eval/arch-report.md`; without trampoline,
PyTorch path for all; the path itself moves "all" by 0.97–1.03). Error left as a ratio, all / ke10 / ke100 / ke300
at K = 5 | 8 | 15:
- Soft recipe, against three plain seeds: two-level .87/.78/.94/.92 | .88/.80/.89/.96 | .75/.68/.68/.88;
  depth 2 .89/.79/.93/.97 | .83/.76/.82/.94 | .81/1.01/.60/.90.
- Stiff recipe (tri_ke 5–300), against its plain control: two-level .86/.78/.98/.94 | .80/.70/.80/.94 |
  .65/.74/.52/.68; depth 2 .87/.79/.97/1.00 | .73/.52/.84/.91 | .61/.50/.61/.74.
- In iterations: either reaches the plain network's K = 15 error at K ≈ 12–14 on the geomeans; two-level at
  K ≈ 9–10 on smooth stiff motion. The large gains are there and at K = 30 (×0.3–0.55).
- The fine-tune had predicted this: two-level against its control 0.93 / 0.94 / 0.82 / 0.59 (60k-step fine-tune)
  vs 0.89 / 0.93 / 0.81 / 0.55 (from scratch) on "all" at K = 5 / 8 / 15 / 30.
- Two-level loses on the first step after rest on stiff cloth (×1.2–1.3) and the soft stack (×1.3–1.45).
- The stiff recipe on a plain network: stiff smooth motion ×0.6–0.85, soft cloth ×1.1–1.9, garment ×1.2–1.7,
  franka 2–2.5×, cup and can checks fail by orders of magnitude. With the two-level network on top it is the
  best-behaved network so far (checks: only the stiff swing fails from K = 15; cup and crumple pass at every K)
  and no worse than the soft seeds on soft cloth (≈ ×0.9–1.0).
- All four depth-2 / two-level networks stall at the step-scale floor on the 40° slide (d2 at K ≥ 8, the others
  at K = 30; "Step-scale floor"): their slide failures, and part of their soft-cloth scores, are that. Read
  their comparisons with the stall check next to them. Fine-tunes do not repair it.
- Second batch (`out/eval/arch-report-2.md`, with the stall check on every network):
  - Two-level on the stiff recipe reproduces on the step score: seeds 1 / 2 against the soft seeds ×0.68 / 0.70
    on "all" at K = 15 (seed 2 / seed 1 ≤ 1.08, ke300 1.17). Not on the stall check: seed 1 stalls on the slide
    (K = 5, 30) and on ke300 at every K, seed 2 passes almost everywhere. Seed 2 is the best-behaved network
    there is (97 of 128 check cells pass; seed 1 and the released network 91).
  - Depth 2 stalls by architecture on the soft recipe (both seeds, slide from K = 8); on the stiff recipe
    mildly (one seed). Two-level + depth 2 has the best step score (×0.52 of the stiff control at K = 15, where
    two-level has 0.65–0.67 and depth 2 0.61; nothing at K = 5) and inherits the stall.
  - tri_ke 5–100 instead of 5–300 keeps the stiff gain to K = 15 and loses 17–23 % of it at K = 30; no gain on
    soft cloth against the stiff range. Not worth a recipe of its own.
  - Plain networks and the released one pass the stall check everywhere (seed 1: one of two runs on the slide
    at K = 8).
- Running: plain, depth 2 and two-level (stiff) trained on the solver we run (`train_*_solver.yaml`): the test of
  whether training with the collider barrier cures the stall.

## Measurements (RTX 6000 Ada ≈ 4090-class; 3080 assumed ≈ half; dt = 1/300 unless noted)

Step time alone on GPU 1, `bench/step_time.py`, every scene at K = 15 (`--set solver.iterations=15`; code
8c829d5 + `DeformableBody` without the walk-ahead; mean of 2 runs, each a process of its own, range in brackets;
host load 52–73 of 120 threads, which puts host-bound scenes ~2–10 % above quieter hours: sphere 2.07 → 2.11,
rigid-trampoline 2.64 → 2.98). ms per step over the whole scene and its phases, × real time = dt / that,
detections per step (walk + iterations; co-sim: all joint detections), candidate pairs (vt + ee), largest edge
stretch at the end of either run. At the scene's own K (A/B runs of the same code, 2 each): ballet 1.43 ms
(K = 5), rumba 1.07 (5), jump 0.87 (5), two-layers 1.39 (5), franka 0.82 (5), basketball 7.33 (20), kick 19.4
(40), teapot-random 1.28 (30), beam-mass-ratio 0.59 (12, extrapolated start: 14.1× real time; its row below
is K = 15 with the default start, which a re-run of the table now gets only with
`--set solver.initialization=adaptive`).

| scene (verts) | ms per step | × rt | phases | detections | pairs | stretch |
|---|---|---|---|---|---|---|
| sphere (13.0K) | 2.11 (2.10–2.11) | 1.58 | landing 2.35, turning 2.25, rest 2.02 | 0.86 | 163K | 1.15 |
| crumple (3.7K) | 1.50 (1.49–1.50) | 2.22 | free 1.44, squeeze 1.57, rest 1.43 | 0.12 | 25K | 1.09 |
| trampoline (5.8K) | 1.62 (1.62–1.62) | 2.05 | impact 1.71, rest 1.58 | 0.90 | 12K | 1.17 |
| rigid-trampoline (4.4K) | 2.98 (2.83–3.13) | 1.12 | impact 3.15, rest 2.84 | 0.72 | 3.4K | 1.14 |
| jelly (5.8K), to 2.8 s | 1.54 (1.52–1.56) | 2.16 | impact 1.59, rest 1.50 | 1.23 | 16K | 1.09 |
| cup (1.7K) | 1.62 (1.60–1.64) | 2.06 | | 0.23 | 2.0K | 1.08 |
| can (5.4K) | 1.42 (1.42–1.42) | 2.35 | | 0.10 | 338K | 1.13 |
| squishy-ball (76.3K) | 7.00 (6.99–7.00) | 0.48 | | 1.03 | 2.3M | 1.70 |
| breakdancing (14.0K), co-sim | 4.79 (4.76–4.82) | 0.70 | first 8 s 4.15, last 7.4 s 4.81 | 1.49 | 4.6M | 1.63 |
| basketball (21.0K), co-sim | 6.13 (6.09–6.18) | 0.54 | | 1.48 | 5.8M | 1.74 |
| kick (30.5K), co-sim | 10.07 (10.00–10.14) | 0.33 | | 1.47 | 12M | 2.15 |
| ballet (20.8K) | 2.69 (2.69–2.69) | 1.24 | | 2.04 | 146K | 2.57 |
| rumba (15.7K) | 2.26 (2.26–2.26) | 1.47 | | 1.55 | 214K | 1.42 |
| jump (8.4K) | 1.74 (1.73–1.74) | 1.92 | | 1.27 | 166K | 1.24 |
| two-layers (23.1K) | 2.87 (2.87–2.87) | 1.16 | | 1.38 | 618K | 1.37 |
| franka (6.4K) | 2.00 (1.99–2.01) | 1.67 | | 0.16 | 311K | 1.28 |
| twist (2.5K), dt 1/600 | 1.68 (1.66–1.69) | 0.99 | | 1.23 | 12K | 3.09 |
| teapot-flat (1.5K), dt 1/120 | 0.71 (0.70–0.72) | 11.7 | | 0 | 0 | 1.00 |
| teapot-random (1.5K), dt 1/300 | 0.68 (0.67–0.69) | 4.9 | | 0 | 0 | NaN: diverges at K = 15 (also on ea78f44); fine at its own 30 |
| beam-mass-ratio (153), dt 1/120 | 0.71 (0.71–0.71) | 11.7 | | 0 | 0 | 1.02 |
| beam-stiffness-ratio (153), dt 1/120 | 0.70 (0.69–0.71) | 11.9 | | 0 | 0 | 2.41 |

No ANOMALY in any of these runs (no second at > 3× its run's median), nor in the A/B runs of ballet, rumba,
jump, two-layers, franka, rigid-trampoline, kick, basketball on 8c829d5 itself (2 each, to the end): only
breakdancing tore ("Where the time goes", walk-ahead).

K = 8 and the extrapolated start (code a9aaa29; median of 6 runs; extrapolated / adaptive alternated in one
invocation, 95 % interval):

| scene | extrapolated / adaptive, K = 15 | K = 8 all | × rt | extrapolated, K = 8 |
|---|---|---|---|---|
| sphere | 1.024 [1.009, 1.039] | 1.32 | 2.52 | 1.028 [1.012, 1.044] |
| crumple | 1.018 [1.003, 1.033] | 0.93 | 3.58 | 1.027 [1.015, 1.039] |
| trampoline | 1.016 [1.012, 1.021] | 0.93 | 3.57 | 1.041 [1.032, 1.051] |
| rigid-trampoline | 1.025 [1.012, 1.038] | 2.14 | 1.56 | none at ±6.3 % |
| breakdancing, first 8 s (with walk-ahead) | (not supported) | 2.87 | 1.16 | – |

- Per iteration (K = 15 vs 8): sphere 107 µs, trampoline 97, crumple 80, rigid-trampoline ~70; what is left at
  K = 0 (crumple ~0.29 ms, sphere ~0.46) is the walk, detections, collider query, host. K = 8 saves 36–42 % of
  the step on the plain scenes, 27 % on breakdancing, 19 % on rigid-trampoline, not 47 %. The extrapolated
  start costs 2–4 % per step.
- breakdancing sets no `solver.query_radius` (base 2 cm; sphere got 1.2–1.4× faster going to 6 mm) and lists
  ~330 candidate pairs per vertex.
- Taking the walk-ahead out of `DeformableBody` (8c829d5 → this code, 3 pairs): breakdancing whole run 9.55 →
  4.82 ms (8c829d5 tore in 3 of 3: last 7.4 s 30.8 ms ±73 % → 4.86, B/A 0.124 [0.033, 0.464]); first 8 s
  3.96 → 4.17, 1.055 [1.004, 1.109]; basketball 6.69 → 7.33, 1.096 [1.007, 1.192]; kick 18.8 → 19.4, none at
  ±7.4 %. Unchanged paths, none detectable: sphere ±1.7 %, crumple ±2.6 %, trampoline ±0.9 % (4 pairs); ballet,
  rumba, jump, two-layers, franka, rigid-trampoline ±5–80 % (2 pairs; B/A 0.97–1.01).
- Resolution of the tool, A vs A (8 pairs alternated A B, B A, …): no difference detectable at ±0.8
  (trampoline), ±1.1 (sphere), ±1.2 (breakdancing), ±1.3 (crumple), ±1.8 % (rigid-trampoline) over a whole run;
  phases ±1–3.5 %. With plain A B A B order two of five scenes came out "differs" by 1–2 % (host load drifting
  during the invocation): the alternation matters. Absolute ms move ~2 % with host load (crumple 1.46 at load
  ~33, 1.49 at ~48); compare within one invocation.
- Changes timed against the commit before them (B/A over the whole run, 6 pairs, 95 % interval):
  - Collider barrier (a9aaa29 vs b0d1e63): sphere 1.031 [1.021, 1.042], crumple 1.074 [1.062, 1.086] (all its
    phases 1.065–1.087), trampoline 1.026 [1.019, 1.033], rigid-trampoline 1.032 [1.011, 1.052]; breakdancing
    (path unchanged) none at ±2.8 %. As estimated from the kernels (3 % / 7–8 %, "Collider barrier").
  - Walk-ahead detection (f072631 vs ea78f44): sphere 0.962 [0.952, 0.972] (turning 0.920, rest none at
    ±2.9 %), trampoline 0.971 [0.965, 0.978] (impact 0.939), breakdancing's first 8 s 0.953 [0.947, 0.959];
    crumple none at ±1.8 %, rigid-trampoline none at ±3.1 % (impact 0.980 [0.973, 0.988]). It tore
    breakdancing's garment; out of `DeformableBody` since (above).
  - Exclusive capture streams (b3b0afa vs 5aff0a0): none at ±1.1 (sphere, crumple), ±1.4 (trampoline), ±1.7 %
    (breakdancing); rigid-trampoline 0.977 [0.956, 0.999], at the edge of that host-bound scene's noise.
- Peak VRAM ≤ 5 GB (older measurement).

Where the time goes (crumple at 1K / 3.7K / 14.6K / 58K vertices: 1.28 / 1.31 / 1.86 / 9.4 ms per step, before
the barrier and on a shared GPU; 3.7K is 1.46 now):
- Small scenes are bound by a fixed ~70–85 µs per iteration, not by GPU throughput. It is not launch latency:
  an empty kernel in the graph costs 1 µs, and an iteration has 17 (gradient 5, network 4, DAT 7, accept 1), so
  merging kernels has ≤ 3 % to give. It is each kernel's own serial depth. Above ~15K vertices it is ~10 ns per
  vertex per iteration (that sweep is inflated: the 6 mm contact query radius stays fixed, so candidate pairs
  explode with resolution).
- Per iteration, each stage captured alone in a graph [µs]: gradient / network / DAT / rest.
  crumple 20 / 29 / 15 / 8; sphere 64 / 36 / 65 / 0; franka 35 / 30 / 20 / 7; two-layers 42 / 55 / 27 / 7;
  trampoline 26 / 33 / 13 / 10 (87 for the network before its groups shared launches); squishy-ball 98 / 167 /
  38 / 94. The network is 20–40 % and barely depends on size below ~13K vertices (27 → 36 µs from 1K to 13K);
  its tile size and warp count are already at the optimum (swept 16–128 rows, 1–8 warps).
- Outside the iterations the cost is contact re-detection, plus the collider query (10–180 µs). A detection is
  due once a vertex would leave the DAT ball (0.425 `query_radius`) around the last detection's reference; almost
  all happen on the walk to the start guess, few in the iterations. One costs ~60 µs (trampoline, jelly, crumple;
  ~0.65 iteration), ~115 µs in sphere (~1.2 iterations). Triggers: bodies in flight, hundreds to thousands of
  vertices wanting 1.4–3× the ball radius in a step (up to 6×); at rest a single creeping vertex now and then.
  Other geometry is near when they trigger (trampoline: nearest vertex of another body 2–27 mm), so they cannot
  be skipped. Per step over the scene, now (before the walk-ahead): trampoline 0.9 (1.4; 2.9 while the balls
  fall), sphere 0.9 (1.3; 4 while it turns), jelly 2.7 (4.4; 8, the walk's cap, once a ball rolls off the slab),
  breakdancing 0.36 (0.44, first 5 s), crumple 0.14 (unchanged; the earlier "~4 while it squeezes" no longer
  holds). That was 7–14 % of a moving scene's step, 1 % of crumple's.
  `solver.query_radius` trades detections against candidate pairs; the scene configs sit at their optimum (swept
  4–30 mm), `sphere` did not (2 cm default → 6 mm: 1.2–1.4× faster).
  Counted in the graph: `IterationGraph.last_status[DETECTED]` (walk) and `[DETECTED + 1]` (iterations).
  - Walk-ahead (`DAT.walk_reference`): a detection on the walk is made at the candidate moved towards the guess
    by up to 0.9 ball radius. Sound for any reference (unlisted pairs are ≥ `query_radius` apart there, vertices
    stay within the ball around it); one detection covers up to 1.9 radii instead of one, and the ball is centred
    on the guess, which leaves the iterations room. Pairs, contact radius, ball and step-scale cap unchanged.
    Eager and graph paths of `Solver` (`JointBody` has no walk). 35–40 % fewer detections. Step time alone on
    the GPU against the code before it ("Measurements"): sphere 0.962, trampoline 0.971 (intervals ±0.6–1 %);
    0.92–0.94 in sphere's turning and trampoline's impact; crumple and rigid-trampoline unchanged at ±2–3 %;
    sphere at rest unchanged at ±2.9 % (an in-process comparison had it 1.06 slower: not reproduced).
    No contact pair missing from the candidates at any step end (fresh detection, 4 scenes, before and after),
    no crossing between bodies or layers, bank score unchanged.
  - Not in `DeformableBody` (it had it, eager and graph, from f072631 to 8c829d5): there it tore breakdancing's
    garment and body in 7 of 8 whole runs (0 of 4 before it, 0 of 8 after taking it out, one of them to 35.5 s
    only). At ~32 s an arm
    sweeps over the garment where the animated body overlaps itself; ~70–700 cloth vertices lie where the
    animated body goes. On every code the arm lags its animation by ~30 mm there. Without the walk-ahead it
    catches up; with it ~200 body vertices stay behind (1–40 m off their target by the end, body edges 37×,
    cloth edges 25–800×), held by cloth 1 mm away. No cloth–body crossing (edge/triangle test every 15 steps,
    one torn run), no cloth inside the body (winding number, another): DAT held, the body gave. The torn tail
    then runs at 25–85 ms per step (10–18 detections per step, up to 18 M pairs); one run tore at 22 s.
    Not explained: which property of the walk does it. Re-detecting at the vertices once the walk is done
    (the iterations then start centred, as before) still tore 3 of 4 runs, and walking only the cloth ahead 1
    of 3: it is the walk, not the ball the iterations start in, and not only the body's references.
    Cost of taking it out (A/B, `bench/step_time.py`): breakdancing's first 8 s 1.055 [1.004, 1.109],
    basketball 1.096 [1.007, 1.192], kick 1.035 [0.997, 1.074] (neither tore with it, 2 runs each).
  - Rejected: a margin m (detect at `query_radius` + 2m, ball radius + m; same separation, same step-scale cap).
    Fewer detections still (trampoline 0.4 at 2 mm), but a detection costs 15–25 % more and the iterations scan
    more pairs in dense contact (sphere at rest ~25 % slower, breakdancing +19 % at 4 mm): no net gain at 0.5–4 mm.
- Host traffic is small: positions to the host 0.01–0.1 ms; a separate `advance` call per step +0.1–0.3 ms.
- Rigid coupling: +0.8 ms per step (3.1 vs 2.3): predict, wrench, correct and `body_at` are 0.2 ms together, the
  rest is stepping one step per call instead of a batch.

Accuracy against the iteration count K, current network (full report: `out/iterations-report.md`, not in git):

| check | K=5 | 8 | 10 | 15 | 30 | 60 |
|---|---|---|---|---|---|---|
| 40° slide, acceleration / exact | 0.55 | 0.72 | 0.84 | 0.91 | 0.98 | 1.00 |
| trampoline, fraction of the fall recovered | 0.78–0.81 | 0.79–0.81 | 0.79–0.80 | 0.82–0.83 | 0.90 | 0.94 |
| swinging sheet, steps where energy rises (of 1200) | 149–181 | 48–58 | 6–9 | 0 | 0 | 0 |
| single drape, rest speed [mm/s] | 0.03–0.78 | 0.03 | 0.02 | 0.014 | 0.012 | 0.011 |
| residual in motion, vertex weights (single drape) | 0.97 | 0.73 | 0.22 | 0.070 | 0.030 | 0.0095 |
| ms per step, crumple (K = 8, 15 re-measured with the barrier, the rest before it) | 0.69 | 0.93 | 0.95 | 1.46–1.49 | 2.41 | 4.58 |

10 is a mild loss, 8 starts to break (energy gain, residual spikes in crumple), 5 is not usable. Not sensitive to
K: the static friction hold, free fall, stretch, shape retention, cloth–ball clearance. Cost is ~0.29 ms + 0.08
ms per iteration at 3.7K vertices, so a network as good at 8 as today's at 15 buys 1.6× (crumple, trampoline,
sphere 1.6–1.7×; breakdancing 1.4×, rigid-trampoline 1.2×), not 15/8.

Convergence within a step (max |x_k − x_60| over vertices): at rest the prediction is already right and the
iterations move nothing (0.4 µm before, 0.4 µm after 15). In motion every iteration counts and 15 are far from
enough: crumple while squeezed 428 µm at k=0, 215 at k=15, 104 at k=30; sphere drape landing 550 / 132 / 75;
franka 385 / 248 / 144. After a rest the step scale has decayed to e^-16 and needs ~8 iterations of the first
disturbed step to climb back (it grows at most e per iteration).

Early exit (`solver.tolerance`, metres, default 0 = off; graph path of the plain solver): a step stops once the
network's largest update is below the tolerance, unless some part of the mesh saw its gradient jump since recent
steps (so a new load gets a full step). At 2e-7 a resting drape runs ~5 iterations instead of 15 (step 2×
faster) and rests at 0.03 instead of 0.01 mm/s; free fall also exits early; moving scenes run all iterations.
Not a default: 5e-7 already under-solves (the drape never settles, 0.7 mm/s). A kicked resting sheet responds
no worse than without it (closer to the 60-iteration answer, in fact, as its step scale decays less).
`IterationGraph.last_status[SPENT]` counts the iterations run.

Shape retention after release, mean |dihedral| (rad), plastic vs elastic: crumple 0.25 vs 0.00 (0.15–0.21 before
the collider got friction; rollouts are not bitwise deterministic and crumpling is chaotic, so it varies run to
run), cup 0.14 vs 0.006,
can keeps 6.8 cm of 12 cm (crushed to 4.5) while the elastic tube does not stay crushed.

Mixed scenes: no body vertex crosses the cloth (min clearance 1.4 mm at 2 mm contact radius, both scenes); on the
trampoline the first ball rebounds to 0.37 m from a 0.45 m drop and both settle in the dimple.

BDF2 vs implicit Euler (dt 1/300; "ref" = float64 converged solve of the same scheme; engine K = 15/30/60;
`bench/model_dynamics.py`, the rest from scratch scripts):

| check | Euler ref / K=15,30,60 | BDF2 ref / K=15,30,60 |
|---|---|---|
| hanging sheet 1.09 Hz, energy lost per period | 13.6 / 13.8, 13.6, 13.6 % | 0.1 / −0.2, 0.1, 0.1 % |
| released at 10° / 60°, lost by the first return | 15.5 / 25.8 % | 0.1 / 1.1 % (engine within 0.5) |
| 15 Hz stretch: lost per period; period (model 67.0 ms) | 86 %; 69.2 (K=15: 71.4) ms | 12 %; 69.4 (K=15: 69.5) ms |
| 3.3 Hz transverse: lost per period | 35 % | 0.4 % |
| free spin, angular momentum after 1 s, 10 / 20 rad/s | 0.78 / 0.53 | 1.00 / 0.99 |
| soft ball E 5e4, kinetic energy kept by a bounce | 0.27 (0.75 at dt 1/4800) | 0.74 (0.81 at 1/4800) |
| trampoline, first rebound / drop | 0.83, 0.91, 0.94 | 0.99, 1.14, 1.15 (energy from the 2nd ball) |
| COM drift after 1 s spinning at 10 rad/s [mm/s] | 39, 15, 3.4 | 33, 1.9, 2.1 |

What BDF2 breaks or makes worse:
- Mixed cloth + tet scenes: with so little damping the trampoline ball rebounds nearly to its drop height,
  comes down over the pinned border and rolls off the ground slab (4 of 4 runs at tet damping 0; stays on at
  0.003). It does not pass through the sheet: the negative clearances `bench/mixed_report.py` printed were the
  ball overhanging the sheet's edge and folds of the sheet; no cloth vertex is inside a ball. With the
  sliver-free balls 1–3 frames have an inverted tet (old mesh 3–55).
- The pinned stiff-membrane energy gain of the solver ("Is the model physical") is no longer absorbed:
  membrane × 4 gains 10–26 % in one swing (Euler: loses 1.5–3 % instead of 15.6), × 10 gains 50–60 %.
- K = 15 is noisier: a single drape settles in 4–5 s instead of ~1 s, and in 1 of 5 runs had not settled at 8 s
  (2.5 mm/s rms, 0.2 m/s spikes); rest floor 0.025 vs 0.013 mm/s. K ≥ 20–30 rests. K = 5 scenes (franka) end at
  7 vs 0.7 mm/s. Stiff bending (edge_ke 0.1) rises on 171/51/13 steps of 345 (Euler 122/7/0).
- Mechanical energy is not monotone under BDF2 even when converged (spinning sheet: 122 of 300 steps rise, by
  ≤ 0.05 %), so "steps with an energy rise" no longer isolates solver error.
- A soft ball resting on the ground keeps bouncing (8 Hz, reaction 0.1–2.5 × weight after 5 s; mean over 3 s =
  weight to 0.05 %): `test_rigid`'s reaction check fails under BDF2 for that reason.
Unchanged: gravity/free fall (BDF2 exact to 0.1 mm vs Euler's 9 mm lag), plastic shape retention (cup, can,
crumple within run-to-run spread), static friction, all 11 example scenes run to the end.

newton-neural PR for reference: 9/9 toy examples pass; matched 5-layer sphere scene 4.8–7.1 ms/step vs 2.7 ms here;
tied to private SolverVBD internals; inference-only. Not used.
