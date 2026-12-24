"""How much DAT changes the moves of a scene, per iteration index within the step (eager path).

    python bench/dat_audit.py SCENE [--steps N] [--set solver.dat_every=3 ...] [--json FILE]

Runs the scene eagerly (`solver.cuda_graph=false`, so per-call hooks see every projection) with the released
network and, for every projection inside the iterations (not the walk to the start guess), records over the free
vertices: how many DAT's planes cut (fraction < 1) and by how much, how many the ball clipped, and the share of
the proposed move lost, sum (d - kept) . d / sum d . d with d = proposed - origin (origin: the previous iterate,
or under `solver.dat_every` the anchor). Under `solver.dat_every` the ball-only passes and the full passes forced
by a would-be refresh are counted apart. Prints a table per iteration index; ends with the largest edge stretch.
"""
import argparse, json, sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from infer import Simulation, load_plan_and_scene  # noqa: E402

# per (iteration, kind): calls, vertices, cut, clipped, sum of cut depth (1 - fraction), d.d, (d - kept).d,
# steps with any cut
FIELDS = ["calls", "verts", "cut", "clipped", "depth", "dd", "lost", "steps_cut"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scene")
    p.add_argument("--steps", type=int, default=0, help="0: to the scene's end")
    p.add_argument("--set", action="append", default=[])
    p.add_argument("--weights", type=Path, default=ROOT / "checkpoints/2026-12-08.pt")
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    plan, config, scene = load_plan_and_scene(ROOT / f"examples/configs/{a.scene}.yaml", torch.device("cuda"),
                                              [*a.set, "solver.cuda_graph=false"])
    sim = Simulation(plan, config, scene, a.weights)
    solver, dat = sim.solver, sim.solver.dat
    K = config.solver.iterations
    free = ~sim.model.pinned
    acc = torch.zeros((K, 2, len(FIELDS)), dtype=torch.float64, device="cuda")
    ctx = {"k": None}
    orig_project, orig_truncate = dat.project, solver._truncate

    def project(snapshot, proposed, current, **kw):
        out = orig_project(snapshot, proposed, current, **kw)
        k = ctx["k"]
        if k is not None:
            kind = int(snapshot.contacts is solver._empty_pairs)  # 1: ball only
            d, f = dat._displacement[free].double(), dat._fractions[free].double()
            kept = (out.positions - current)[free].double()
            dd = (d * d).sum(1)
            cut = f < 1.0
            clipped = (kept * kept).sum(1) < (f * f * dd) * (1 - 1e-6)
            row = acc[k, kind]
            row += torch.stack([torch.ones((), device="cuda", dtype=torch.float64), free.sum().double(),
                                cut.sum().double(), clipped.sum().double(), (1 - f)[cut].sum(), dd.sum(),
                                ((d - kept) * d).sum(), cut.any().double()])
        return out

    def truncate(state, proposed):
        ctx["k"] = state.iteration
        try:
            return orig_truncate(state, proposed)
        finally:
            ctx["k"] = None

    dat.project, solver._truncate = project, truncate
    total = plan.get("steps", int(float(scene.times[-1] - scene.times[0]) / sim.dt + 1e-7))
    steps = min(a.steps or total, total)
    sim.advance(steps)
    finite = bool(torch.isfinite(sim.state.positions).all())
    stretch = float(sim.model.edge_ratios(sim.state.positions).max())
    acc = acc.cpu()
    rows = []
    print(f"{a.scene} K={K} {' '.join(a.set)}: {steps} steps, finite {finite}, stretch at the end {stretch:.3f}")
    print("k  kind  calls  cut%verts  mean-cut-depth  clipped%verts  lost%move  steps-with-cut%  rms-move-um")
    for k in range(K):
        for kind in (0, 1):
            r = dict(zip(FIELDS, acc[k, kind].tolist()))
            if not r["calls"]:
                continue
            row = {"k": k, "kind": "ball" if kind else "dat", "calls": int(r["calls"]),
                   "cut": r["cut"] / r["verts"], "depth": r["depth"] / max(r["cut"], 1),
                   "clipped": r["clipped"] / r["verts"], "lost": r["lost"] / max(r["dd"], 1e-300),
                   "steps_cut": r["steps_cut"] / r["calls"], "rms_um": 1e6 * (r["dd"] / r["verts"]) ** 0.5}
            rows.append(row)
            print(f"{k:2d} {row['kind']:5s} {row['calls']:6d} {100 * row['cut']:9.4f} {row['depth']:14.3f} "
                  f"{100 * row['clipped']:13.4f} {100 * row['lost']:9.3f} {100 * row['steps_cut']:15.1f} "
                  f"{row['rms_um']:12.2f}")
    if a.json:
        a.json.write_text(json.dumps({"scene": a.scene, "set": a.set, "K": K, "steps": steps, "finite": finite,
                                      "stretch": stretch, "rows": rows}))


if __name__ == "__main__":
    main()
