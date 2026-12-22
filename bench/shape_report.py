"""Shape-retention metrics of sheet rollouts over time: does a deformed sheet keep its shape?

Usage: shape_report.py OUTPUT_DIR... [--times t0 t1 ...]
Per folder and time: bounding-box extent [m] (x, y, z) and mean |dihedral angle| [rad] over interior edges.
A flat sheet has y-extent ~0 and angle ~0.
"""
import argparse
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("folders", nargs="+", type=Path)
p.add_argument("--times", nargs="*", type=float)
a = p.parse_args()


def hinges(faces):
    """(H, 4) vertex ids: the two opposite vertices, then the shared edge, for every interior edge."""
    edges = {}
    for f in faces:
        for i in range(3):
            edges.setdefault(tuple(sorted((f[i], f[(i + 1) % 3]))), []).append(f[(i + 2) % 3])
    return np.array([(o[0], o[1], e[0], e[1]) for e, o in edges.items() if len(o) == 2])


def mean_fold(x, h):
    x0, x1, x2, x3 = (x[h[:, i]] for i in range(4))
    n1, n2 = np.cross(x2 - x0, x3 - x0), np.cross(x3 - x1, x2 - x1)
    cos = (n1 * n2).sum(1) / (np.linalg.norm(n1, axis=1) * np.linalg.norm(n2, axis=1) + 1e-30)
    return float(np.arccos(np.clip(cos, -1, 1)).mean())


for folder in a.folders:
    d = np.load(folder / "rollout.npz")
    pos, t = d["positions"], d["times"]
    h = hinges(d["faces"])
    times = a.times or np.linspace(0, t[-1], 6)
    print(folder.name)
    for q in times:
        i = int(np.argmin(np.abs(t - q)))
        ext = np.ptp(pos[i], axis=0)
        print(f"  t={t[i]:5.2f}s  extent x {ext[0]:.3f} y {ext[1]:.3f} z {ext[2]:.3f}   mean|angle| {mean_fold(pos[i], h):.3f}")
