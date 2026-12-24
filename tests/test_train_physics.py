"""Training on the solver we run: with `train.barrier`, `stick`, `damping` (and the inference start guess) the
training step moves an episode as the inference solver (`Solver.prepare` / `iterate` / `finish`) moves the same
state with the same network, in both training paths (static bucket graphs, dynamic autograd path); with `train.dat`
as well, against the inference solver with DAT. The states are synchronised before every iteration (candidate,
history, the barrier's last loads, the contacts), so each comparison is one iteration; the frame start (with DAT
its walk and detections), the re-detections in the iterations and the stick state committed at a frame's end are
each side's own.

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
from nedo.train.batch import TrainingBatch, settle
from nedo.train.pool import EpisodePool

DEV = torch.device("cuda")
WEIGHTS = ROOT / "checkpoints/2026-12-08.pt"
ITERATIONS, FRAMES = 10, 3
TOLERANCE = 1e-3  # of the largest move of the iteration


def _run(*, options: bool, dynamic: bool, seed: int, contact_scale: float = 1.0, dat: bool = False):
    """Largest difference between the training and the inference move over all iterations, as a share of that
    iteration's largest move; the most vertices the barrier held in an iteration; the inference solver (to look at
    its stick state); with `dat`, the most vertices DAT truncated in an iteration and the iterations in which both
    sides re-detected (they must agree). `contact_scale`: of the contact stiffness, as training ramps it (1/300 at
    its start)."""
    config = load_train_config(ROOT / "train.yaml")
    config = replace(
        config, seed=seed, solver=replace(config.solver, initialization="adaptive" if options else "inertial",
                                          barrier_pairs=options),  # (the barrier's edge and corner pairs too)
        train=replace(config.train, pool_size=1, batch_size=1, iteration_budgets=[ITERATIONS], horizons=[FRAMES],
                      horizon_caps={}, horizon_unlock_steps=0, barrier=options, stick=options, damping=options,
                      dat=dat))
    checkpoint = load_checkpoint(WEIGHTS)
    network = LearnedOptimizer(**checkpoint["config"]["network"]).to(DEV)
    network.load_state_dict(checkpoint["network"])
    network.train()
    pool = EpisodePool(config, network, DEV, torch.Generator().manual_seed(seed))
    batch = TrainingBatch(network)
    if dynamic:
        batch._get_bucket = lambda *args: None
    episode = pool.episodes[0]
    settle(pool.episodes)
    # The inference solver: built with the network in eval mode (barrier and stick on by its own rule), run
    # eagerly with the PyTorch network (FP32, as training; the fused FP16 kernels are inference's own rounding).
    network.eval()
    solver = Solver(episode.solver.model, network, episode.sequence.body_faces.to(DEV),
                    config=replace(config.solver, dat=dat, iterations=ITERATIONS))
    network.train()
    assert solver.barrier and solver.base_energy.body_slip is not None
    body_k = config.physics.body_contact_stiffness * contact_scale
    cloth_k = config.physics.cloth_contact_stiffness * contact_scale
    state = State(episode.state.positions.clone(), episode.state.velocity.clone())
    worst, held, dat_stats = 0.0, 0, {"truncated": 0, "redetected": [], "walked": [], "repeat": 0.0}

    def iterate_inference():
        """One inference iteration from training's state (candidate, history, barrier loads, contacts)."""
        state.candidate = episode.state.candidate.clone()
        state.history = episode.state.history.clone()
        if options:
            solver.base_energy.barrier_load.copy_(episode.solver.base_energy.barrier_load)
            for name, tensor in solver.pair_plane_tensors.items():  # the planes its last hold laid, their loads
                tensor.copy_(episode.solver.pair_plane_tensors[name])
        state.collision_snapshot = episode.state.collision_snapshot
        return solver.iterate(state, episode.control, body_stiffness=body_k, cloth_stiffness=cloth_k,
                              compute_energy=False).positions

    with torch.no_grad():
        for frame in range(FRAMES):
            solver.prepare(state, episode.control)
            start = (state.candidate - episode.state.candidate).abs().max().item()
            # 5 µm: float32 round-off through the walk reaches 1–2 µm on some runs (seen in 1 of ~5); the DAT
            # ball the walk works in is 8.5 mm.
            assert start < 5e-6 or not options, f"frame {frame}: start guesses differ by {start} m"
            if dat:  # the walk ended at the same detection
                ours, theirs = state.collision_snapshot, episode.state.collision_snapshot
                assert (ours.reference - theirs.reference).abs().max().item() < 5e-6
                assert [len(t) for t in ours.contacts.tensors()] == [len(t) for t in theirs.contacts.tensors()]
                if not torch.equal(theirs.reference, episode.state.positions):  # re-detected on the walk
                    dat_stats["walked"].append(frame)
            for iteration in range(ITERATIONS):
                before, snapshot = episode.state.candidate.clone(), episode.state.collision_snapshot
                expected = iterate_inference()
                move = (expected - before).norm(dim=1).max().item()
                inference_redetected = state.collision_snapshot is not snapshot
                if dat:  # how many vertices DAT truncated; the inference solver against itself
                    dat_stats["truncated"] = max(dat_stats["truncated"], (solver.dat._fractions < 1).sum().item())
                    again = (iterate_inference() - expected).norm(dim=1).max().item() / move
                    dat_stats["repeat"] = max(dat_stats["repeat"], again)
                with torch.enable_grad():
                    completed, _, finite, ahead = batch.iterate_and_backward(
                        pool.episodes, [0], body_stiffness=body_k, cloth_stiffness=cloth_k, ahead=pool.prepare_ahead)
                assert finite and len(completed) == 1
                moved = completed[0][1].positions
                worst = max(worst, (moved - expected).norm(dim=1).max().item() / move)
                if options:
                    held = max(held, (solver.base_energy.barrier_load > 0).any(dim=1).sum().item())
                pool.accept_many(completed, frame * ITERATIONS + iteration + 1, ahead)
                pool.prepare_pending()
                settle(pool.episodes)  # what training defers to the episode's next iteration
                if dat and iteration + 1 < ITERATIONS:  # (training does not re-detect at a frame's end)
                    sides = (inference_redetected, episode.state.collision_snapshot is not snapshot)
                    assert sides[0] == sides[1], f"frame {frame}, iteration {iteration}: re-detected {sides}"
                    if sides[0]:
                        dat_stats["redetected"].append((frame, iteration))
            if frame + 1 < FRAMES:
                state.candidate = episode.state.positions.clone()
                solver.finish(state)
    return worst, held, solver, dat_stats


def _check(dynamic, dat):
    # Measured without DAT: 2.6e-4 / 0.7e-4 of the move, what the inference solver differs from itself when an
    # iteration is repeated (atomics); with upstream's fuse_fp off in the training module up to 5e-3, see
    # train/batch.py. With DAT (seed 4: a garment with pins, which DAT moves like any vertex): see CODE.md.
    cases = ((1, 1 / 300), (4, 1 / 30)) if dat else ((1, 1 / 300), (3, 1 / 30))
    for seed, contact_scale in cases:
        worst, held, solver, dat_stats = _run(options=True, dynamic=dynamic, seed=seed, contact_scale=contact_scale,
                                              dat=dat)
        slipping = (solver.base_energy.body_slip != 0).any(dim=2).any(dim=1).sum().item()
        print(f"seed {seed}, contact scale {contact_scale:.4f}, dynamic {dynamic}, dat {dat}: worst move difference "
              f"{worst:.2e} of the move; up to {held} vertices held by the barrier, {slipping} with collider slip, "
              f"{solver.base_energy.stick_points()[0]} cloth stick points")
        assert worst < TOLERANCE, f"training and inference moves differ by {worst:.2e} of the move"
        assert held > 0 and slipping > 0, "the barrier or the stick state never acted: the check is empty"
        if dat:
            print(f"  DAT: up to {dat_stats['truncated']} vertices truncated, contacts re-detected in iterations "
                  f"(frame, iteration) {dat_stats['redetected']} and on the walk to the start of frames "
                  f"{dat_stats['walked']}; inference against itself {dat_stats['repeat']:.2e}")
            assert dat_stats["truncated"] > 0 and dat_stats["redetected"] and dat_stats["walked"], \
                "DAT never acted: the check is empty"


def test_static_path_moves_as_inference():
    _check(dynamic=False, dat=False)


def test_dynamic_path_moves_as_inference():
    _check(dynamic=True, dat=False)


def test_static_path_with_dat_moves_as_inference():
    _check(dynamic=False, dat=True)


def test_dynamic_path_with_dat_moves_as_inference():
    _check(dynamic=True, dat=True)


def test_without_options_training_differs():
    """The check has teeth: today's training step (no barrier, stick, damping; inertial start) does not move as
    the inference solver."""
    worst, *_ = _run(options=False, dynamic=False, seed=1, contact_scale=1 / 300)
    print(f"options off: worst move difference {worst:.2e} of the move")
    assert worst > 10 * TOLERANCE


if __name__ == "__main__":
    test_static_path_moves_as_inference()
    test_dynamic_path_moves_as_inference()
    test_static_path_with_dat_moves_as_inference()
    test_dynamic_path_with_dat_moves_as_inference()
    test_without_options_training_differs()
