"""Contact wrenches on colliders and two-way coupling with MuJoCo rigid bodies.

Run: CUDA_VISIBLE_DEVICES=3 .venv/bin/python tests/test_rigid.py  (also pytest-compatible)
"""
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from infer import Simulation, load_plan_and_scene

DEV = torch.device("cuda")
WEIGHTS = ROOT / "checkpoints/2026-12-08.pt"


def test_ground_reaction_is_weight():
    """A soft ball and a sheet at rest on the ground push on it with their weight, and with no net torque."""
    overrides = ["scene.sheet_height=0.004", "scene.sheet_centre=[1.0, 1.0]", "scene.resolution=31",
                 "scene.balls=[{radius: 0.06, cells: 8, centre: [0.0, 0.063, 0.0]}]"]
    plan, config, scene = load_plan_and_scene(ROOT / "examples/configs/jelly.yaml", DEV, overrides)
    sim = Simulation(plan, config, scene, WEIGHTS)
    mass = sim.model.vertex_mass
    sim.advance(600)  # 2 s: the ball has stopped bouncing
    assert float(sim.solver.body_wrench(sim.state).abs().max()) > 0
    wrench = torch.stack([(sim.advance(1), sim.solver.body_wrench(sim.state))[1] for _ in range(30)]).mean(0)
    weight = float(mass.sum()) * config.physics.gravity
    force, torque = wrench[0, 0], wrench[0, 1]
    assert abs(float(force[1]) + weight) < 0.01 * weight, (float(force[1]), weight)
    assert float(force[[0, 2]].abs().max()) < 0.02 * weight
    centre = (sim.state.positions * mass[:, None]).sum(0) / mass.sum()
    about_centre = torque - torch.linalg.cross(centre, force)
    # The ball and the sheet are 1.4 m apart, so the 1 % allowed on the force (they still bounce a little) is this
    # much torque. Measured: up to 0.5 % of weight x 1.4 m; a wrong point of application would show up as the
    # lighter body's share of the weight.
    assert float(about_centre.abs().max()) < 0.01 * weight * 1.4, float(about_centre.abs().max()) / (weight * 1.4)


def _drop_sphere(density: float, seconds: float = 2.0, height: float = 0.45):
    mjcf = (f'<mujoco><worldbody><geom type="plane" size="1.5 1.5 0.1" zaxis="0 1 0"/>'
            f'<body pos="0 {height} 0"><freejoint/><geom type="sphere" size="0.05" density="{density}"/></body>'
            f'</worldbody></mujoco>')
    overrides = ["scene.balls=[]", "scene.ground=false", "scene.resolution=41", f"rigid.mjcf={yaml.safe_dump(mjcf)}"]
    plan, config, scene = load_plan_and_scene(ROOT / "examples/configs/trampoline.yaml", DEV, overrides)
    sim = Simulation(plan, config, scene, WEIGHTS)
    heights = []
    for _ in range(int(seconds / sim.dt)):
        sim.advance(1)
        heights.append(float(sim.rigid.data.xpos[1, 1]))
    heights = np.array(heights)
    peaks = [heights[i] for i in range(1, len(heights) - 1) if heights[i - 1] <= heights[i] > heights[i + 1]]
    return heights, peaks


def test_rigid_bounce_loses_energy():
    """A rigid sphere on the trampoline is caught by the sheet and never rebounds higher than before.
    (With the wrench applied one step late, each rebound was ~15 % higher than the last.)"""
    for density in (2000.0, 100.0):  # 1 kg and 50 g
        heights, peaks = _drop_sphere(density)
        assert np.isfinite(heights).all()
        assert heights.min() > 0.06  # held by the sheet (at 0.25 m), well above the ground
        assert len(peaks) >= 2 and peaks[0] < 0.45, peaks
        assert all(later < earlier + 1e-3 for earlier, later in zip(peaks, peaks[1:])), peaks


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
