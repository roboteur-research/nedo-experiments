"""Time the newton-neural nedo_* examples headless. Run with ext/newton-neural/.venv python.

Usage: bench_newton.py [--frames N] [--detector bvh|hash_grid] [names...]
Prints one JSON line per example.
"""
import argparse, importlib, json, os, subprocess, time

import numpy as np
import newton.viewer
import torch
import warp as wp

NAMES = ["rigid_chain", "box_stack", "chain_on_ground", "cloth_hang", "cloth_sphere",
         "cloth_on_boxes", "tet_drop", "box_on_soft", "grasp"]


def foreign_gpu_procs():
    """Other compute processes on the GPU we run on (contention indicator)."""
    uuid = wp.get_device("cuda:0").uuid if hasattr(wp.get_device("cuda:0"), "uuid") else None
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout
    idx = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    gu = subprocess.run(["nvidia-smi", "-i", idx, "--query-gpu=uuid", "--format=csv,noheader"],
                        capture_output=True, text=True).stdout.strip()
    return sum(1 for l in out.splitlines() if l.startswith(gu) and int(l.split(",")[1]) != os.getpid())


p = argparse.ArgumentParser()
p.add_argument("--frames", type=int, default=300)
p.add_argument("--detector", default="bvh")
p.add_argument("names", nargs="*", default=NAMES)
a = p.parse_args()

for name in a.names:
    mod = importlib.import_module(f"newton_neural.examples.example_nedo_{name}")
    args = argparse.Namespace(self_contact_detector=a.detector)
    t0 = time.perf_counter()
    ex = mod.Example(newton.viewer.ViewerNull(num_frames=a.frames), args)
    build = time.perf_counter() - t0
    f0 = foreign_gpu_procs()
    wp.synchronize()
    times = []
    for _ in range(a.frames):
        t = time.perf_counter()
        ex.step()
        wp.synchronize()
        times.append(time.perf_counter() - t)
    f1 = foreign_gpu_procs()
    ok = True
    try:
        ex.test_final()
    except Exception as e:  # report the example's own acceptance check
        ok = f"{type(e).__name__}: {e}"
    m = ex.model
    ms = np.array(times) * 1e3
    print("RESULT " + json.dumps({
        "example": name, "detector": a.detector, "particles": m.particle_count, "tris": m.tri_count,
        "tets": m.tet_count, "bodies": m.body_count, "substeps": ex.substeps,
        "iters": int(getattr(ex.solver, "iterations", -1)),
        "ms_frame_med": round(float(np.median(ms)), 3), "ms_frame_p95": round(float(np.percentile(ms, 95)), 3),
        "ms_step_med": round(float(np.median(ms)) / ex.substeps, 3),
        "rt_factor": round((1000 / 60) / float(np.median(ms)), 2),
        "build_s": round(build, 1), "foreign_gpu_procs": [f0, f1], "test_final": ok,
        "torch_mem_mb": round(torch.cuda.max_memory_allocated() / 2**20),
    }), flush=True)
