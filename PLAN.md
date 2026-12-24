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
  sheet never rests at K = 15 with stick on; the stick table does not grow when it is full.
  Damping for tets exists (`tet_material.damping`, capped), off by default: under Euler it only costs bounce.
  Membrane damping exists but costs convergence, so off.
  Stick in the co-sim solvers. Stacks of 5 vertex-aligned sheets tunnel while landing (also upstream).
- [ ] Plasticity follow-ups, as needed: wire into `DeformableBody`; in-plane plasticity if springback of formed
  shapes is too strong (crumple opens more on the criss-cross mesh).
- [ ] Model validity (CODE.md "Is the model physical"). Done: bending independent of resolution
  (`bend_stiffness`), opt-in BDF2 (below), zero-gravity solver defect, colliders are a barrier for vertices
  (CODE.md "Collider barrier"). In progress: the pinned-sheet
  solver defect, how stiff a cloth the network handles. Open: the barrier's gaps (cloth edges against
  collider edges and corners, so thin features still get between vertices and the barrier has to let go of
  cloth they got through or overstretched: a dancer's hand still catches a skirt for 0.1–0.6 s in half the
  `ballet` runs, as before the barrier, and cloth around a thin plate's rim is let go too, so a 1 kg plate
  goes through the trampoline; concave single-mesh colliders at speed; open meshes. Collider primitives in
  DAT, as `JointBody` has, or a second plane per component would close them); the barrier's cost alone on a
  GPU and its two per-iteration kernels (one could move into DAT's first kernel); per-vertex contact penalty;
  `lame_shift: false` scenes; float32 absolute positions; realistic
  (10–1000× stiffer) fabric needs a network trained for it; unstructured meshes for isotropic bending.
  Self-crossings (CODE.md "Self-contact between near neighbours"): `filter_rings: 2` left creases one ring
  apart out of contact and DAT; `sphere` and `ballet` now on 1 (ballet with `rest_exclusion_radius`). Open:
  the base config and training stay on 2 (cells near the contact radius need the rest exclusion; the eval set
  is frozen on 2); the co-simulated scenes (breakdancing, basketball, kick) cross the same way, and rumba /
  kick also between components (not looked into); the 1-in-17 ballet run whose skirt stayed on the hand.
- [x] Exact speedups (CODE.md "Where the time goes"): groups share the network launches (mixed scenes 1.5×),
  `sphere` query radius (1.2–1.4×), opt-in early exit `solver.tolerance` (2× at rest), contact detections on the
  walk to the start guess made ahead (35–40 % fewer; 2–6 % per step on moving scenes, 6–13 % in fast phases;
  plain solver only).
  Tried, nothing to gain: network tile size, merging small kernels, other scenes' query radius, a wider
  detection margin.
  Open: ~1 detection per step remains while bodies move fast (removing it needs a per-step detection radius on
  the GPU or incremental candidate updates; the margin sweep suggests little is left);
  the first step after a rest is under-solved (step scale has to climb back; a plain reset does not fix it).
- [ ] A better network (CODE.md "Network evaluation"). Done: pipeline reproduces the released network at 1M
  steps (three seeds: level with it at K = 5–15 without franka, better at K ≥ 30). Recipe changes (budgets,
  stiffer material ranges incl. mid/wide) gave no win on soft cloth and are closed. Default checkpoint stays
  the released 2026-12-08: no network of ours beats it at K ≤ 15.
  How we measure (CODE.md "Network evaluation"): `bench/eval_network.py` scores one step against its converged
  answer on saved states at tri_ke 10 / 100 / 300 (repeats to 0.2–2 %), runs closed-loop behaviour checks, and
  compares scorings against measured noise; baselines in `out/eval/v3/`. The claims above are from the old
  score (soft cloth, residual). On the new one seed 1 of the 1M recipe is 3–12 % better than the release at
  every K and all three seeds 3–20 % on tri_ke 100 from K = 8, level at K = 5; but its released can moves 2–4×
  faster. Open: decide the default checkpoint on that (checks of seeds 2, 3 not run); a certified x* for the
  can, franka's dragged states and tri_ke 1000 (none of the solvers we have converges them); more repeats of
  the checks (cup, crumple, can vary 10–140 % between runs); score coarse networks' controls on the PyTorch
  path too.
  What limits convergence is measured (CODE.md "What limits convergence"): conditioning, not the step scale;
  the network is level with the best one-level first-order method. So, in this order:
  - [x] Extrapolated start guess (energy test + acceleration-consistency weight): opt-in
    `solver.initialization: extrapolated` (CODE.md): K ≈ 6–10 reaches today's K = 15 error on smooth steps, bank
    −31 / −24 / −16 % at K = 5 / 8 / 15. Not the default: it gains energy where the solve barely moves a mode
    (the released can slides off the ground; cup, crumple settle slower). Open: a start that keeps the velocity
    of such modes (or a network trained with this start), then default; co-sim solvers. The stalled modes are
    rigid/sheet-scale, what a two-level network is meant to converge: retest with it. Per-scene use with
    the released network: only `beam-mass-ratio` qualified (K 15 → 12); sphere, jelly, trampoline,
    rigid-trampoline, squishy-ball, twist, teapot-random, beam-stiffness-ratio did not (draped cloth does not
    rest, bodies roll away or rebound low, stiff pinned cloth gains energy, teapot diverges; CODE.md).
  - Two-level network: built (`network.coarse`, CODE.md "Two-level network", `out/model/two-level.md`) and
    judged with 60k-step fine-tunes of the 1M network. A coarse level 4 edges apart recovers about half of the
    exact coarse solve's gain on stiff cloth in smooth motion (tri_ke 100–300: error 2.3–3.2× lower at equal K,
    K = 8 ≈ plain K 14–15), 1.2–1.8× on the soft bank without franka; worse on the first step after rest and
    on the 5-layer drape; franka's two hard states fail in all two-level networks (and in 2 of 5 plain
    fine-tunes). A second fine block (depth 2) instead: level on soft cloth, better at contact and franka,
    half the gain or less on stiff cloth. From scratch at 1M steps (CODE.md, `out/eval/arch-report.md`) the
    fine-tune's verdict holds: either change is worth 1–3 iterations at K = 15 on the geomeans (error ×0.6–0.9),
    two-level ~5 on smooth stiff motion; neither makes K = 8 as good as K = 15. Two-level on the stiff recipe
    is the best-behaved network so far. Running: two-level + depth 2, a second two-level seed, two-level on
    tri_ke 5–100, a second depth-2 seed.
    All four depth-2 / two-level 1M networks stall at the step-scale floor on the 40° slide (CODE.md
    "Step-scale floor"); the eval's stall check now flags it. No engine guard (the floor is also healthy
    networks' rest). Tried in 60k-step fine-tunes and reverted: straight-through floor + 5 % of frames started
    at the floor (works in training's own states, repairs neither d2 nor two-level stiff, costs the plain
    network's can at K = 5), also at 10× LR and with slide episodes in training. The collider barrier (inference
    only) makes the stall permanent. Open: a from-scratch d2 run with the fix (commit 8e139eb) to see whether
    the stall forms at all; the barrier in training.
    Fused kernels built (the coarse level rides in the four launches, +5–12 % per iteration; cloth + tet scenes
    run; CODE.md "Two-level network"). At the plain K = 15 error the stiff two-level network needs K ≈ 12.6
    ("all"), 11.2–11.7 (ke100, ke300), 14.8 (ke10); estimated 0.84–0.95× the step time, slower on soft cloth.
    Open: measure that (`step_time.py --b-set weights=...`, GPU 1 alone) and decide; the first-step loss; retest
    the extrapolated start with it.
    In scenes (CODE.md "Stiffer fabric in scenes", `out/stiff/`): with it tri_ke 100 is good at K = 15 (K = 8
    for garments) and 300 usable at 15, where the released network gains energy, over-stretches, tears the dress
    (300, K = 8) or is over-damped (30 at K = 15); drapes on colliders show no difference. Scene `swing-stiff`.
    Open: step times of those scenes; whether to make it the default checkpoint and stiffen the example scenes.
  - tri_ke 1000 needs more than that: a fine level that smooths at κ of thousands (train the two-level
    network on stiff cloth, or more levels). No oracle short of Newton got it under K = 15.
  - Dropped: a step-scale reset after rest (mixed: 1.2–3× better on 3 kick cases, 1.4× worse on swing-100),
    step-size control in motion, the remaining budget as an input (no measured headroom). On the coarse
    level: a per-vertex gate on its correction, pooled |feature| inputs, a contact mask, acting on the first
    iterations only.
  - [ ] Train on the solver we run (CODE.md "Training on the solver we run"). Built, opt-in, each equal to the
    inference move (test): collider barrier, static friction, Kelvin–Voigt damping in the training step; with the
    adaptive start ~0.88 of the steps/s. Next: the two 1M runs `train_1m_solver.yaml` (vs the plain seeds) and
    `train_coarse_stiff_1m_solver.yaml` (vs its two seeds; does the slide stall go away), scored with the step
    score, checks and stall check. Not built: DAT and the walk to the start (~150 lines, est. 20–40 % throughput;
    do it only if these runs show the mismatch matters), plasticity (config-level, untested), tets (redesign).
  Open besides: the stiff swing at K = 15; K = 5; stiff folds at rest plateau at ~1 vertex weight for any K;
  training data of our own.
  2M steps is no better than 1M (`out/eval/score2m-report.md`: within seed spread at K = 5–15, worse at
  K = 30, where its swing gains energy). Longer training is closed too.
  Housekeeping once no job uses the old env: make `.venv-sa` the `.venv` here (node a6000 is done) and retire
  `.cache/wt-trainexp`.
- [x] Second-order integrator: opt-in `physics.integrator: bdf2` (plain solver, eager + graph). Removes the swing,
  spin and bounce damping of implicit Euler (CODE.md).
  Open before it can be a default: the pinned stiff-membrane energy gain (needs a retrained network), K ≥ 30
  for clean rest, mixed scenes need `tet_material.damping` 0.003 (else balls bounce off the trampoline);
  co-sim solvers and training.
- [x] Timing we can trust: `bench/step_time.py` (alone on GPU 1, A/B alternated, ±1–2 % resolution); baseline
  and the barrier / walk-ahead / streams costs settled (CODE.md "Measurements"). Test suite is ~2 min: left whole.
  It reports the end-of-run edge stretch and flags slow stretches of a run (that is how the torn breakdancing
  garment showed: the walk-ahead tore it in 7 of 8 runs; `DeformableBody` walks without it now, CODE.md).
  Open: why the walk-ahead tears that garment (it is the walk, not the iterations; unexplained), then whether
  `DeformableBody` can have it back (5–10 % on breakdancing, basketball); breakdancing has no tuned
  `query_radius`; kernels per step cannot be counted with the conditional graphs (profilers miss or undercount
  them).
- [ ] Time on an actual 3080; pick dt/iteration budgets per scene class. Extrapolated start per scene done
  (above: one scene); lower K with the default start not looked at per scene.
- [ ] Tearing (cut edge on stretch threshold; topology rebuild + graph recapture).
- [ ] Training without SMPL/HOOD data, with tets in the loop — only if zero-shot quality falls short.
