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
  Open: fuse the per-group network launches if many small bodies get slow; a proper tet mesher for round bodies;
  try groups on upstream's multi-body scenes (teapots, two-layers).
- [x] Rigid coupling: MuJoCo bodies as colliders, contact wrench fed back, predictor–corrector per step;
  scene `rigid-trampoline`.
  Open: per-step host round trip is the cost (find where the time goes, batch if possible); articulated/actuated
  MuJoCo models (a robot handling cloth); drag rigid bodies in the viewer; stiff stacks; edge/corner contact.
- [x] Cloth at rest: static friction (`physics.friction_stick`) and strain-rate bending damping
  (`material.bend_damping`), both on in the base config.
  Open: cloth-on-cloth stick only holds at rest in the world frame. Doing it in a moving or turning frame needs
  per-pair stick points in material coordinates (persistent pair storage); per-vertex anchors cannot (CODE.md).
  Damping for tets: the same strain-rate term (gradient verified) blew up the mixed trampoline scene at every
  value while tet-only was fine; removed, cause not found. Membrane damping exists but costs convergence, so off.
  Stick in the co-sim solvers. Stacks of 5 vertex-aligned sheets tunnel while landing (also upstream).
- [ ] Plasticity follow-ups, as needed: wire into `DeformableBody`; resolution-independent bending stiffness and
  yield (curvature-based); in-plane plasticity if springback of formed shapes is too strong.
- [ ] Time on an actual 3080; pick dt/iteration budgets per scene class.
- [ ] Tearing (cut edge on stretch threshold; topology rebuild + graph recapture).
- [ ] Training without SMPL/HOOD data, with tets and DAT in the loop — only if zero-shot quality falls short.
