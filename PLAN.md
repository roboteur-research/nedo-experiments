# Plan

Intent: a physically plausible, real-time (small scenes, 3080) simulator built on NeDO, covering what the paper
shows but the released code doesn't. In scope: crumpling/plasticity, soft bodies, rigid bodies interacting with
deformables. Out of scope for now: glass shatter. Tearing: low priority.

Base decided: the standalone NeDO code, vendored at the repo root. Rigid bodies via MuJoCo (mujoco-warp) coupled
through contact. Newton PR not used.

## TODO

- [x] Explore and benchmark both codebases (CODE.md).
- [x] Elastoplastic bending + rest-shape bending; scenes `cup`, `crumple`, `can`; unit tests.
- [x] Interactive viewer (`view.py`, viser): real-time pacing, mouse pull, gizmo-driven probe collider.
  Open: hands-on feel/tuning by a human; grab on co-simulated body scenes.
- [ ] Cloth + tets in one scene (today a scene is one or the other), so soft bodies and sheets interact.
- [ ] Rigid coupling: two-way contact between NeDO deformables and MuJoCo bodies. Today colliders are
  kinematic meshes with no force feedback.
- [ ] Plasticity follow-ups, as needed: wire into `DeformableBody`; resolution-independent bending stiffness and
  yield (curvature-based); in-plane plasticity if springback of formed shapes is too strong.
- [ ] Time on an actual 3080; pick dt/iteration budgets per scene class.
- [ ] Tearing (cut edge on stretch threshold; topology rebuild + graph recapture).
- [ ] Training without SMPL/HOOD data, with tets and DAT in the loop — only if zero-shot quality falls short.
