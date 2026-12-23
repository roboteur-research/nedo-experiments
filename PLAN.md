# Plan

Intent: a physically plausible, real-time (small scenes, 3080) simulator built on NeDO, covering what the paper
shows but the released code doesn't. In scope: crumpling/plasticity, soft bodies, rigid bodies interacting with
deformables. Out of scope for now: glass shatter. Tearing: low priority.

Base decided: the standalone NeDO code, vendored at the repo root. Rigid bodies via MuJoCo (CPU, `mujoco-core`) coupled
through contact. Newton PR not used.

## TODO

- [x] Explore and benchmark both codebases (CODE.md).
- [x] Elastoplastic bending + rest-shape bending; scenes `cup`, `crumple`, `can`; unit tests.
- [x] Interactive viewer (`view.py`, viser): real-time pacing, mouse pull, gizmo-driven probe collider,
  config dropdown and parameter editing with in-process rebuild.
  Open: hands-on feel/tuning by a human; grab on co-simulated body scenes.
- [x] Cloth + tets in one scene (one mesh, one solve, per-body optimizer groups); scenes `jelly`, `trampoline`.
  Open: try groups on upstream's multi-body scenes (teapots, two-layers).
- [x] Rigid coupling: MuJoCo bodies as colliders, contact wrench fed back, predictor–corrector per step;
  scene `rigid-trampoline`.
  Open: coupling costs 0.8 ms per step, mostly from stepping one step per call (CODE.md); articulated/actuated
  MuJoCo models (a robot handling cloth); drag rigid bodies in the viewer; stiff stacks; edge/corner contact.
- [x] Cloth at rest: static friction (`physics.friction_stick`) and strain-rate bending damping
  (`material.bend_damping`), both on in the base config.
  Cloth on cloth sticks per contact pair, in material coordinates: stacks of any depth, moving and turning
  frames (CODE.md).
  Open: collider contact under rotation (its displacement is taken one step off, and its stored slip does not
  turn with the collider: a sheet creeps on a turntable); deep stacks at K = 15 (the top sheets slide a few cm
  while set down, then hang over the edge and never quite rest; fine at K = 30); a sheet set on a fully pinned
  sheet never rests at K = 15 with stick on; the stick table does not grow when it is full; rebuild the
  evaluation state bank (it holds per-vertex anchors, not stick points, and the trampoline's old ball mesh).
  Damping for tets exists (`tet_material.damping`, capped), off by default: under Euler it only costs bounce.
  Membrane damping exists but costs convergence, so off.
  Stick in the co-sim solvers. Stacks of 5 vertex-aligned sheets tunnel while landing (also upstream).
- [ ] Plasticity follow-ups, as needed: wire into `DeformableBody`; in-plane plasticity if springback of formed
  shapes is too strong (crumple opens more on the criss-cross mesh).
- [ ] Model validity (CODE.md "Is the model physical"). Done: bending independent of resolution
  (`bend_stiffness`), opt-in BDF2 (below), zero-gravity solver defect, colliders are a barrier for vertices
  (CODE.md "Collider barrier"). In progress: the pinned-sheet
  solver defect, how stiff a cloth the network handles. Open: the barrier's gaps (cloth edges against
  collider edges and corners, so thin features still get between vertices and the barrier has to let
  overstretched cloth go; concave single-mesh colliders at speed; open meshes. Collider primitives in DAT, as
  `JointBody` has, or a second plane per component would close them); the barrier's cost alone on a GPU and
  its two per-iteration kernels (one could move into DAT's first kernel); the MuJoCo coupling is not strictly
  dissipative where the barrier carries the contact; per-vertex contact penalty;
  `lame_shift: false` scenes; float32 absolute positions; realistic
  (10–1000× stiffer) fabric needs a network trained for it; unstructured meshes for isotropic bending.
- [x] Exact speedups (CODE.md "Where the time goes"): groups share the network launches (mixed scenes 1.5×),
  `sphere` query radius (1.2–1.4×), opt-in early exit `solver.tolerance` (2× at rest).
  Tried, nothing to gain: network tile size, merging small kernels, other scenes' query radius.
  Open: contact re-detection is the largest cost outside the iterations (3–4 per step in fast scenes);
  the first step after a rest is under-solved (step scale has to climb back).
- [ ] A better network (CODE.md "Network evaluation"). Done: pipeline reproduces the released network at 1M
  steps; budgets 5–60 help on the soft-cloth bank and at long budgets; a stiffer material range fixes the
  stiff-membrane energy gain at K ≥ 30. In training: 1M-step runs of `budgets` and `both`.
  Open: stiff cloth in motion is as slow to converge as before (needs more than a wider range: the remaining
  budget as an input, a deeper or two-level network); the stiff swing at K = 15; K = 5; our energies in the
  loop (tets, plasticity, DAT, stick); training data of our own.
  Training branch `train-exp` merged into master (recipe options, crash fix, +18 % throughput); the
  in-flight runs below still execute from its checkout `.cache/wt-trainexp`.
  In flight (2026-12-22), all detached from any session:
  - here: `outputs/train-1m-seed2` (GPU 0), `outputs/train-2m` (GPU 1), started by `.cache/run_training.sh`;
  - node a6000: `/workspace/nedo/outputs/train-both-{mid,wide}-1m` under `supervise.sh`.
  When they finish: score each like the others (full suite, K 45/60, stiff sweep, swing) on the bank at code
  f71d00b into `out/eval/v2/`; repeat the 1M network's tri_ke 10 drape (one run did not rest); decide the
  default checkpoint; then make `.venv-sa` the `.venv` on both machines (runs still use the old one), remove
  `/workspace/cache` on the node, and retire the `.cache/wt-trainexp` worktree.
- [x] Second-order integrator: opt-in `physics.integrator: bdf2` (plain solver, eager + graph). Removes the swing,
  spin and bounce damping of implicit Euler (CODE.md).
  Open before it can be a default: the pinned stiff-membrane energy gain (needs a retrained network), K ≥ 30
  for clean rest, mixed scenes need `tet_material.damping` 0.003 (else balls bounce off the trampoline);
  co-sim solvers and training.
- [ ] Time on an actual 3080; pick dt/iteration budgets per scene class.
- [ ] Tearing (cut edge on stretch threshold; topology rebuild + graph recapture).
- [ ] Training without SMPL/HOOD data, with tets and DAT in the loop — only if zero-shot quality falls short.
