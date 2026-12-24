import copy
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import torch

from ..config import inference_weights, load_checkpoint, resolve_device, save_checkpoint
from ..nn.network import LearnedOptimizer, MeshGraph
from ..state import History
from ..warp_utils import exclusive_stream, no_gc
from .batch import TrainingBatch
from .pool import EpisodePool


def learning_rate(config, step: int) -> float:
    nodes = config.lr_schedule
    for left, right in zip(nodes, nodes[1:]):
        if step <= right["step"]:
            span = right["step"] - left["step"]
            fraction = 1.0 if span <= 0 else max(0.0, (step - left["step"]) / span)
            if right["interpolation"] == "cosine":
                fraction = 0.5 * (1 - math.cos(math.pi * fraction))
            return left["rate"] + fraction * (right["rate"] - left["rate"])
    return nodes[-1]["rate"]


def load_grown(network, checkpoint) -> list:
    """Load a checkpoint's weights into `network`, which may have parameters the checkpoint lacks (a network grown
    by a new option, e.g. a coarse level); they are returned. The grown network must start as the function of the
    checkpoint's own network, bit for bit on a random input (a new part ends in a layer of zeros; all-zero inner
    layers would never train). Compared on the CPU: on the GPU a coarse level's sums over its nodes' vertices
    differ between two runs."""
    loaded = network.load_state_dict(checkpoint["network"], strict=False)
    if loaded.unexpected_keys:
        raise ValueError(f"checkpoint parameters the network does not have: {loaded.unexpected_keys}")
    if not loaded.missing_keys:
        return []
    reference = LearnedOptimizer(**checkpoint["config"]["network"])
    reference.load_state_dict(checkpoint["network"])
    vertices, random = 256, torch.Generator().manual_seed(0)
    ring = torch.arange(vertices)
    edges = torch.stack((torch.cat((ring, ring.roll(1), ring)), torch.cat((ring.roll(1), ring, ring))))
    noise = [torch.randn(1, vertices, 3, generator=random) for _ in range(3)]
    inputs = {"gradient": noise[0], "pinned": ring < 2, "graph": MeshGraph.build(edges, vertices, network.coarse),
              "history": History(noise[1], 1e-4 * noise[2], noise[0].new_full((1, 1, 3), -9.0))}
    with torch.no_grad():
        (update, history), (expected, expected_history) = copy.deepcopy(network).cpu()(**inputs), reference(**inputs)
    if not (torch.equal(update, expected) and torch.equal(history.log_scale, expected_history.log_scale)):
        raise ValueError(f"with its new parameters the network is not the checkpoint's function: {loaded.missing_keys}")
    return [p for name, p in network.named_parameters() if name in loaded.missing_keys]


def contact_scale(config, step: int) -> float:
    duration = config.train.contact_ramp_steps
    fraction = min(max(step, 0) / duration, 1.0) if duration else 1.0
    return config.train.contact_scale_start + fraction * (1 - config.train.contact_scale_start)


def build_optimizers(network, config, new=()):
    """`new`: parameters a resumed checkpoint lacks; they get an AdamW of their own ("new", not in the checkpoint)
    at `new_parameter_lr_scale` times the learning rate (the group's "lr_scale", see `GraphedOptimizers.set_lr`)."""
    rate = learning_rate(config, 0)
    matrix = []
    other = []
    heads = [network.direction_head, network.scale_head]
    level = network
    while hasattr(level, "coarse_level"):  # every coarse level's
        level = level.coarse_level
        heads.append(level.direction_head)
    output_ids = {id(p) for head in heads for p in head[-1].parameters()}
    new_ids = {id(p) for p in new}
    for parameter in network.parameters():
        if id(parameter) in new_ids:
            continue
        if config.optimizer == "muon" and parameter.ndim == 2 and id(parameter) not in output_ids:
            matrix.append(parameter)
        else:
            other.append(parameter)
    optimizers = {"adamw": torch.optim.AdamW(other, lr=rate, weight_decay=config.weight_decay,
                                             fused=True, capturable=True)}
    if matrix:
        optimizers["muon"] = torch.optim.Muon(matrix, lr=rate, weight_decay=config.weight_decay,
                                              adjust_lr_fn="match_rms_adamw")
    if new:
        scale = config.new_parameter_lr_scale
        optimizers["new"] = torch.optim.AdamW([{"params": list(new), "lr_scale": scale}], lr=rate * scale,
                                              weight_decay=config.weight_decay, fused=True, capturable=True)
    return optimizers


class GraphedOptimizers:
    """Wrap AdamW + compiled Muon with a single CUDA Graph once lazy optimizer states exist."""

    def __init__(self, optimizers, network, device, batch_size: int):
        self.optimizers = optimizers
        self.network = network
        self.device = device
        self.batch_size = batch_size
        self._graph = None
        self._stream = None
        self._captured_grads = None
        self._warmup_calls = 0

        if "muon" in optimizers:
            optimizer = optimizers["muon"]
            for group in optimizer.param_groups:
                group["lr"] = torch.tensor(float(group["lr"]), device=device)
            optimizer.step = torch.compile(optimizer.step, mode="default", fullgraph=True)
        for name in ("adamw", "new"):
            if device.type == "cuda" and name in optimizers:
                for group in optimizers[name].param_groups:
                    group["capturable"] = True
                    group["lr"] = torch.tensor(float(group["lr"]), device=device)

    def set_lr(self, rate: float):
        for optimizer in self.optimizers.values():
            for group in optimizer.param_groups:
                value = rate * group.get("lr_scale", 1.0)  # only the "new" optimizer's group has a scale
                if isinstance(group["lr"], torch.Tensor):
                    group["lr"].fill_(value)
                else:
                    group["lr"] = value

    def step(self, gradients, divisor: int):
        if self.device.type != "cuda" or divisor != self.batch_size or not gradients:
            if gradients:
                torch._foreach_div_(gradients, divisor)
            for optimizer in self.optimizers.values():
                optimizer.step()
            return

        if self._graph is not None and len(gradients) == len(self._captured_grads) and all(
            a is b for a, b in zip(gradients, self._captured_grads)
        ):
            self._graph.replay()
            return

        if self._warmup_calls < 2:
            # First two steps initialize lazy optimizer states and compile Muon before capture.
            torch._foreach_div_(gradients, divisor)
            for optimizer in self.optimizers.values():
                optimizer.step()
            self._warmup_calls += 1
            return

        # Capture the real step (stream capture records without executing) then replay once.
        # Destroying a CUDAGraph frees the cuBLAS workspaces of its capture stream (CUDAGraph::reset ->
        # clearCublasWorkspacesForStream), also those that other live graphs captured on that stream replay
        # with. So one stream of our own, and the old graph goes before the new capture allocates its workspace.
        # (A pool stream per capture wrapped onto TrainingBatch's capture stream every 32 captures; the
        # buckets' backward then wrote into the freed, unmapped workspace: illegal memory access. A single pool
        # stream is not ours either: the pool hands it out again 32 streams later, see `exclusive_stream`.)
        self._captured_grads = list(gradients)
        self._graph = None
        if self._stream is None:
            self._stream = exclusive_stream(self.device)
        self._stream.wait_stream(torch.cuda.current_stream(self.device))
        self._graph = torch.cuda.CUDAGraph()
        with no_gc(), torch.cuda.graph(self._graph, stream=self._stream):
            torch._foreach_div_(self._captured_grads, self.batch_size)
            for optimizer in self.optimizers.values():
                optimizer.step()
        torch.cuda.current_stream(self.device).wait_stream(self._stream)
        self._graph.replay()


def train(config, output, *, resume=None, steps=None):
    if config.solver.dat:
        raise ValueError("solver.dat is inference's switch; DAT in training is train.dat")
    if not 1 <= config.train.batch_size <= config.train.pool_size:
        raise ValueError(f"batch_size ({config.train.batch_size}) must lie in [1, pool_size={config.train.pool_size}]")

    device = resolve_device()
    total_steps = config.train.steps if steps is None else steps
    if type(total_steps) is not int or total_steps < 1:
        raise ValueError("training steps must be a positive integer")
    torch.manual_seed(config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    network = LearnedOptimizer(**asdict(config.network)).to(device).train()
    checkpoint = None if resume is None else load_checkpoint(resume)
    new = [] if checkpoint is None else load_grown(network, checkpoint)
    optimizers = build_optimizers(network, config.train, new)

    start = 0
    saved = None
    if checkpoint is not None:
        for name, optimizer in optimizers.items():
            if name != "new":
                optimizer.load_state_dict(checkpoint["optimizers"][name])
        start = checkpoint["step"]
        saved = checkpoint["pool"]
        generator.set_state(checkpoint["sampler_rng"])
    if start >= total_steps:
        raise ValueError(f"requested total steps ({total_steps}) must exceed checkpoint step ({start})")

    optim = GraphedOptimizers(optimizers, network, device, config.train.batch_size)

    pool = EpisodePool(config, network, device, generator, saved=saved, step=start)
    batch = TrainingBatch(network)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    start_event = {
        "event": "start",
        "device": str(device),
        "sequences": len(pool.dataset),
        "parameters": sum(p.numel() for p in network.parameters()),
        "step": start,
    }
    print(json.dumps(start_event), flush=True)
    window_loss_max, window_accepted, window_steps = None, 0, 0
    parameters = list(network.parameters())  # module traversal is ~0.1 ms; the set of parameters never changes

    for step in range(start + 1, total_steps + 1):
        log_step = step == 1 or step % config.train.log_every == 0 or step == total_steps
        scale = contact_scale(config, step)
        rate = learning_rate(config.train, step)
        optim.set_lr(rate)

        selected = torch.randperm(len(pool.episodes), generator=generator)[:config.train.batch_size].tolist()
        # `ahead`: the next frames of the episodes this step finishes, set up while the GPU runs the step.
        completed, losses, finite, ahead = batch.iterate_and_backward(
            pool.episodes, selected,
            body_stiffness=config.physics.body_contact_stiffness * scale,
            cloth_stiffness=config.physics.cloth_contact_stiffness * scale,
            ahead=pool.prepare_ahead)
        accepted = {index for index, _ in completed}
        for index in selected:
            if index not in accepted:
                pool.reset(index, step, "dropped")

        gradients = [p.grad for p in parameters if p.grad is not None]
        if completed and finite:
            # Average after backward because NormalizeBackward cancels loss scaling.
            # Rejected samples contribute zero to this mean.
            optim.step(gradients, len(selected))
            pool.accept_many(completed, step, ahead)
        elif not finite:
            for index, _ in completed:
                pool.reset(index, step, "nonfinite")
        pool.prepare_pending()
        window_accepted += len(completed) if finite else 0
        window_steps += 1
        if losses is not None:  # stays on the GPU until the log step
            window_loss_max = torch.maximum(window_loss_max, losses.max()) if window_loss_max is not None else losses.max()

        if log_step:
            values = losses.detach().tolist() if losses is not None else []
            record = {
                "step": step,
                "loss": sum(values) / len(values) if values else None,
                "accepted": len(completed) if finite else 0,
                "learning_rate": rate,
                "contact_scale": scale,
                "resets": pool.resets,
                "seconds": time.monotonic() - started,
                # Since the previous log line: max per-episode loss, mean accepted episodes per step.
                "loss_max": None if window_loss_max is None else window_loss_max.item(),
                "accepted_mean": window_accepted / window_steps,
                "ends": dict(pool.ends),
            }
            if device.type == "cuda":
                record["max_memory_gb"] = torch.cuda.max_memory_allocated(device) / 2**30
            window_loss_max, window_accepted, window_steps = None, 0, 0
            line = json.dumps(record)
            print(line, flush=True)
            with (output / "train.jsonl").open("a") as handle:
                handle.write(line + "\n")
            with (output / "episodes.jsonl").open("a") as handle:
                handle.writelines(json.dumps(item) + "\n" for item in pool.ended)
            pool.ended.clear()

        if step % config.train.save_every == 0 or step == total_steps:
            payload = {
                "config": config.to_dict(),
                "step": step,
                "network": network.state_dict(),
                "optimizers": {name: optimizer.state_dict() for name, optimizer in optimizers.items()},
                "pool": pool.checkpoint(),
                "sampler_rng": generator.get_state(),
            }
            save_checkpoint(output / "checkpoint.pt", payload)
            save_checkpoint(output / f"weights_{step:06d}.pt", inference_weights(payload))
    return output / "checkpoint.pt"
