"""Newton-neural counterpart of the standalone `sphere` scene: N cloth layers dropped on a static sphere.

Used for like-for-like timing against ext/nedo-standalone (sphere.yaml: 5 layers of 51x51, 1.1 m, 15 iters, dt 1/300).
Run with ext/newton-neural/.venv python.
"""
import argparse, json, sys, time

if "--video" in sys.argv:  # no X in the sandbox: pyglet must pick EGL before anything imports its window module
    import pyglet
    pyglet.options["headless"] = True

import newton
import newton.viewer
import numpy as np
import torch
import warp as wp

from newton_neural.examples.nedo_scene import ExampleNeDO, finish, look_at, shape_cfg, xform

p = argparse.ArgumentParser()
p.add_argument("--layers", type=int, default=5)
p.add_argument("--res", type=int, default=51)
p.add_argument("--iters", type=int, default=15)
p.add_argument("--detector", default="bvh")
p.add_argument("--precision", default=None)
p.add_argument("--frames", type=int, default=300)
p.add_argument("--video", default=None, help="mp4 path; renders with headless ViewerGL")
a = p.parse_args()

R, SIDE, GAP = 0.2, 1.1, 0.008
C = (0.0, 0.0, R)
builder = newton.ModelBuilder()
builder.add_ground_plane(cfg=shape_cfg(ke=1.0e3))
builder.add_shape_sphere(-1, xform=xform(*C), radius=R, cfg=shape_cfg(ke=1.0e3))
n = a.res - 1
cell = SIDE / n
for i in range(a.layers):
    rot = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(np.radians(18.0 * i)))
    corner = wp.quat_rotate(rot, wp.vec3(-SIDE / 2, -SIDE / 2, 0.0))
    builder.add_cloth_grid(
        pos=wp.vec3(corner[0], corner[1], 2 * R + 0.1 + GAP * i), rot=rot, vel=wp.vec3(0.0),
        dim_x=n, dim_y=n, cell_x=cell, cell_y=cell, mass=0.4 * cell * cell, particle_radius=0.003,
        tri_ke=20.0, tri_ka=40.0, tri_kd=0.0, edge_ke=3.0e-3, edge_kd=0.0,
    )
model = finish(builder, soft_ke=1.0e3, soft_mu=0.6)


class Ex(ExampleNeDO):
    def __init__(self, viewer):
        super().__init__(
            viewer, None, model, sim_dt=1.0 / 300.0, camera=look_at((1.6, -1.6, 1.0), (0.0, 0.0, 0.2)),
            solver_options={
                "iterations": a.iters, "precision": a.precision,
                "particle_enable_self_contact": True, "particle_self_contact_detector": a.detector,
                "particle_self_contact_margin": 0.005, "particle_self_contact_gap": 0.002,
            },
            pipeline_options={"soft_contact_gap": 0.01},
        )


viewer = newton.viewer.ViewerGL(width=960, height=720, headless=True) if a.video else newton.viewer.ViewerNull(num_frames=a.frames)
ex = Ex(viewer)
writer = None
if a.video:
    import subprocess
    writer = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "960x720",
                               "-r", "60", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", a.video], stdin=subprocess.PIPE)
wp.synchronize()
times = []
for _ in range(a.frames):
    t = time.perf_counter()
    ex.step()
    wp.synchronize()
    times.append(time.perf_counter() - t)
    if writer:
        ex.render()
        writer.stdin.write(np.ascontiguousarray(viewer.get_frame().numpy()[..., :3]).tobytes())
if writer:
    writer.stdin.close(); writer.wait()
q = ex.state_0.particle_q.numpy()
ms = np.array(times) * 1e3
print("RESULT " + json.dumps({
    "layers": a.layers, "res": a.res, "particles": model.particle_count, "tris": model.tri_count, "iters": a.iters,
    "detector": a.detector, "precision": a.precision,
    "ms_step_med": round(float(np.median(ms)) / ex.substeps, 3), "ms_step_p95": round(float(np.percentile(ms, 95)) / ex.substeps, 3),
    "ms_step_max": round(float(ms.max()) / ex.substeps, 3),
    "eff_fps60": round(1000 / float(np.median(ms)), 1), "finite": bool(np.isfinite(q).all()),
    "min_dist_sphere": round(float(np.linalg.norm(q - np.array(C), axis=1).min()), 4), "min_z": round(float(q[:, 2].min()), 4),
    "torch_mem_mb": round(torch.cuda.max_memory_allocated() / 2**20),
}), flush=True)
