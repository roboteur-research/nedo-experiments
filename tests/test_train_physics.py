"""Training on the solver we run: with `train.barrier`, `stick`, `damping` (and the inference start guess) the
training step moves an episode as the inference solver (`Solver.prepare` / `iterate` / `finish`, DAT off) moves the
same state with the same network, in both training paths (static bucket graphs, dynamic autograd path). The states
are synchronised before every iteration (candidate, history, the barrier's last loads), so each comparison is one
iteration; the frame start and the stick state committed at a frame's end are each side's own.

Needs the training data in ext/datasets (train.yaml). Run: CUDA_VISIBLE_DEVICES=0 .venv/bin/python
tests/test_train_physics.py  (also pytest-compatible)
"""
from dataclasses import replace
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nedo.config import load_checkpoint
from nedo.nn.network import LearnedOptimizer
from nedo.solver import Solver
from nedo.state import State
from nedo.train import load_train_config
from nedo.train.batch import TrainingBatch
from nedo.train.pool import EpisodePool

DEV = torch.device("cuda")
WEIGHTS = ROOT / "checkpoints/2026-12-08.pt"
ITERATIONS, FRAMES = 10, 3
TOLERANCE = 1e-3  # of the largest move of the iteration


def _run(*, options: bool, dynamic: bool, seed: int, contact_scale: float = 1.0):
    """Largest difference between the training and the inference move over all iterations, as a share of that
    iteration's largest move; the most vertices the barrier held in an iteration; the inference solver (to look at
    its stick state). `contact_scale`: of the contact stiffness, as training ramps it (1/300 at its start)."""
    config = load_train_config(ROOT / "train.yaml")
    config = replace(
        config, seed=seed, solver=replace(config.solver, initialization="adaptive" if options else "inertial"),
        train=replace(config.train, pool_size=1, batch_size=1, iteration_budgets=[ITERATIONS], horizons=[FRAMES],
                      horizon_caps={}, horizon_unlock_steps=0, barrier=options, stick=options, damping=options))
    checkpoint = load_checkpoint(WEIGHTS)
    network = LearnedOptimizer(**checkpoint["config"]["network"]).to(DEV)
    network.load_state_dict(checkpoint["network"])
    network.train()
    pool = EpisodePool(config, network, DEV, torch.Generator().manual_seed(seed))
    batch = TrainingBatch(network)
    if dynamic:
        batch._get_bucket = lambda *args: None
    episode = pool.episodes[0]
    # The inference solver: built with the network in eval mode (barrier and stick on by its own rule), run
    # eagerly with the PyTorch network (FP32, as training; the fused FP16 kernels are inference's own rounding).
    network.eval()
    solver = Solver(episode.solver.model, network, episode.sequence.body_faces.to(DEV),
                    config=replace(config.solver, dat=False, iterations=ITERATIONS))
    network.train()
    assert solver.barrier and solver.base_energy.body_slip is not None
    body_k = config.physics.body_contact_stiffness * contact_scale
    cloth_k = config.physics.cloth_contact_stiffness * contact_scale
    state = State(episode.state.positions.clone(), episode.state.velocity.clone())
    worst, held = 0.0, 0
    with torch.no_grad():
        for frame in range(FRAMES):
            solver.prepare(state, episode.control)
            start = (state.candidate - episode.state.candidate).abs().max().item()
            assert start < 1e-6 or not options, f"frame {frame}: start guesses differ by {start} m"
            for iteration in range(ITERATIONS):
                state.candidate = episode.state.candidate.clone()
                state.history = episode.state.history.clone()
                if options:
                    solver.base_energy.barrier_load.copy_(episode.solver.base_energy.barrier_load)
                before = state.candidate.clone()
                expected = solver.iterate(state, episode.control, body_stiffness=body_k, cloth_stiffness=cloth_k,
                                          compute_energy=False).positions
                with torch.enable_grad():
                    completed, _, finite, ahead = batch.iterate_and_backward(
                        pool.episodes, [0], body_stiffness=body_k, cloth_stiffness=cloth_k, ahead=pool.prepare_ahead)
                assert finite and len(completed) == 1
                moved = completed[0][1].positions
                move = (expected - before).norm(dim=1).max().item()
                worst = max(worst, (moved - expected).norm(dim=1).max().item() / move)
                if options:
                    held = max(held, (solver.base_energy.barrier_load > 0).any(dim=1).sum().item())
                pool.accept_many(completed, frame * ITERATIONS + iteration + 1, ahead)
                pool.prepare_pending()
            if frame + 1 < FRAMES:
                state.candidate = episode.state.positions.clone()
                solver.finish(state)
    return worst, held, solver


def _check(dynamic):
    # Measured: 2.6e-4 / 0.7e-4 of the move, what the inference solver differs from itself when an iteration is
    # repeated (atomics); with upstream's fuse_fp off in the training module up to 5e-3, see train/batch.py.
    for seed, contact_scale in ((1, 1 / 300), (3, 1 / 30)):
        worst, held, solver = _run(options=True, dynamic=dynamic, seed=seed, contact_scale=contact_scale)
        slipping = (solver.base_energy.body_slip != 0).any(dim=2).any(dim=1).sum().item()
        print(f"seed {seed}, contact scale {contact_scale:.4f}, dynamic {dynamic}: worst move difference "
              f"{worst:.2e} of the move; up to {held} vertices held by the barrier, {slipping} with collider slip, "
              f"{solver.base_energy.stick_points()[0]} cloth stick points")
        assert worst < TOLERANCE, f"training and inference moves differ by {worst:.2e} of the move"
        assert held > 0 and slipping > 0, "the barrier or the stick state never acted: the check is empty"


def test_static_path_moves_as_inference():
    _check(dynamic=False)


def test_dynamic_path_moves_as_inference():
    _check(dynamic=True)


def test_without_options_training_differs():
    """The check has teeth: today's training step (no barrier, stick, damping; inertial start) does not move as
    the inference solver."""
    worst, _, _ = _run(options=False, dynamic=False, seed=1, contact_scale=1 / 300)
    print(f"options off: worst move difference {worst:.2e} of the move")
    assert worst > 10 * TOLERANCE


if __name__ == "__main__":
    test_static_path_moves_as_inference()
    test_dynamic_path_moves_as_inference()
    test_without_options_training_differs()
