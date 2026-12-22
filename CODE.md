# NeDO engine — state of the code

Goal: physically plausible, real-time (3080-class) deformable simulation built on NeDO
(Neural Deformable Optimizer, https://zhoujingyu.com/nedo/). Rigid bodies are planned via MuJoCo, not NeDO-rigid.

The repo root is a vendored copy of the upstream standalone (github.com/zhojyu/nedo @ 7fdfb8c, Apache-2.0);
the first commit is pristine upstream, so `git diff 864cf92` = our changes.

## Layout

- `nedo/` — the engine (upstream + our changes). `infer.py` runs a scene YAML → `outputs/<name>/rollout.npz`;
  its `Simulation` class (scene build + `advance(steps)`) is shared with the viewer. `render.py` → mp4.
- `view.py` — interactive viewer (viser, in the browser). See below. `train.py`/`nedo/train` = upstream cloth-only training (needs SMPL/HOOD data; untouched).
- `examples/scenes.py`, `examples/configs/*.yaml` — scenes. Ours: `cup`, `crumple`, `can` (plasticity).
- `tests/test_plastic.py` — plain-python tests (no pytest installed), also pytest-compatible.
- `bench/`
  - `run_standalone.py` — runs configs sequentially, steps/s from `metrics.jsonl`, flags GPU contention.
    `--tag=-x --extra=" --set a.b=c"` for variants.
  - `shape_report.py` — bbox extent and mean |dihedral| over time; the shape-retention metric.
  - `bench_newton.py`, `newton_sphere_layers.py` — newton-neural timing (comparison only).
- `.venv/` (gitignored) — what we run with: py3.14, exact pins in `environment.yml` (torch 2.14.1+cu126,
  warp 1.18.0, viser 1.1.1, …).
- `ext/` (gitignored): `nedo-standalone/` (pristine upstream), `newton-neural/` (PR #8 @ c810b38, own `.venv`), `nedo-examples/` (assets),
  `dl/nedo.pdf|txt` (paper).
- `out/` (gitignored) — collected videos. `outputs/` (gitignored) — run outputs.

## Running

```
export CUDA_VISIBLE_DEVICES=3 TRITON_CACHE_DIR=$HOME/.cache/triton   # ~/.triton is read-only in the sandbox
PY=.venv/bin/python
$PY bench/run_standalone.py --render crumple        # or: $PY infer.py --config ... --weights checkpoints/2026-12-08.pt --output ...
$PY tests/test_plastic.py
$PY view.py --config examples/configs/crumple.yaml --probe 0.04   # then open http://<host>:8080
```

GPU 3 is shared; timings only count when no foreign process is active. `infer.py` refuses to overwrite an output dir
(the bench runner deletes it first). `infer.py --set section.key=value` overrides scene YAML entries.

## How the solver works

Per step: inertial prediction → K fixed iterations of {analytic energy gradient → GNN (1 mean-aggregation block,
width 96, 113,574 params, FP16 fused Triton) → `exp(log_scale)·direction` update → DAT truncation
(penetration-free)} → `v=(x_new-x)/dt`. No line search, no Hessian. The net sees only gradients and its own last
update, so new energies work zero-shot. Contact = cubic penalty + smoothed Coulomb friction.

Inference runs as one CUDA graph per step (`nedo/solver/graph.py`), GPU-resident across steps. Consequence:
anything that must happen every step has to be a kernel captured in that graph — host-side per-step code does not
run in the resident path. Step logic exists three times: eager (`Solver.step`), graph (`IterationGraph`), and the
co-sim solvers (`DeformableBody`, `JointBody`).

Colliders are kinematic triangle meshes only (`body_at(t)` vertex positions); cloth–body contact is penalty against
per-step frozen planes, one per connected collider component. A scene is cloth or tets, not both.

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
- Yield is an angle per hinge, so it is mesh-resolution dependent — as is upstream's bending stiffness
  (`½ edge_ke · L · θ²`). At 5 mm cells θy = 0.02 rad ≈ 25 cm bend radius (foil-like).
- Membrane stays elastic: shapes are held by creases only, so expect partial springback.

## Interactive viewer (`view.py`, ours)

One loop thread: `Simulation.advance(substeps)` → copy positions to host → push vertices to viser meshes → sleep to
the frame period. `substeps = round(1 / (fps · dt))` (5 at 60 fps, dt 1/300), adjustable in the GUI. Status shows
pace (simulated / wall, ≤ 1 by construction) and headroom (simulated / time spent stepping). The scene's collider
schedule keeps playing and holds its last pose. Reset reloads the scene (plastic state included).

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

## Measurements (RTX 6000 Ada ≈ 4090-class; 3080 assumed ≈ half; all dt = 1/300, uncontended)

| scene | verts | iters | × real time |
|---|---|---|---|
| franka | 6.4K | 5 | 4.5 |
| rumba (stitch) | 15.7K | 5 | 2.8 |
| two-layers | 23.1K | 5 | 2.1 |
| sphere 5 layers | 13.0K | 15 | 1.28 |
| crumple (plastic) | 3.7K | 15 | 2.2 |
| cup (plastic) | 1.7K | 25 | 1.4 |
| can (plastic) | 5.4K | 30 | 1.27 |
| squishy-ball (tets) | 76.3K | 15 | 0.51 |
| breakdancing (+soft body) | 14.0K | 15 | 0.65 |
| kick (+soft body) | 30.5K | 40 | 0.17 |

Cost is ~linear in iterations; crumple is stable from 10 (2.9×) to 30 (1.25×) iterations. Peak VRAM ≤ 5 GB.

Shape retention after release, mean |dihedral| (rad), plastic vs elastic: crumple 0.20 vs 0.00, cup 0.14 vs 0.006,
can keeps 6.8 cm of 12 cm (crushed to 4.5) while the elastic tube does not stay crushed.

newton-neural PR for reference: 9/9 toy examples pass; matched 5-layer sphere scene 4.8–7.1 ms/step vs 2.7 ms here;
tied to private SolverVBD internals; inference-only. Not used.
