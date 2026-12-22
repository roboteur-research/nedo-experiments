import torch
import warp as wp

from ..warp_utils import KernelLauncher, from_torch, warp_stream

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _grab_springs(
    x: wp.array[wp.vec3], ids: wp.array[wp.int32], targets: wp.array[wp.vec3], stiffness: wp.array[float],
    values: wp.array[float], gradient: wp.array[wp.vec3],
):
    slot = wp.tid()
    k = stiffness[slot]
    if k > 0.0:
        gap = x[ids[slot]] - targets[slot]
        if values.shape[0] > 0:
            wp.atomic_add(values, 0, 0.5 * k * wp.dot(gap, gap))
        if gradient.shape[0] > 0:
            wp.atomic_add(gradient, ids[slot], k * gap)


class GrabEnergy:
    """Zero-rest-length springs from vertices to targets, for interactive dragging.

    A fixed number of slots: `ids` (vertex), `targets` (world position), `stiffness` [N/m] (0 = idle slot).
    Change them only in place: a captured step graph holds their pointers, so edits apply without recapture.
    """

    def __init__(self, base, slots: int, device):
        wp.init()
        self.base = base
        self.ids = torch.zeros(slots, dtype=torch.int32, device=device)
        self.targets = torch.zeros((slots, 3), device=device)
        self.stiffness = torch.zeros(slots, device=device)
        self.launcher = KernelLauncher()
        self._empty_values = self.stiffness.new_empty(0)
        self._empty_vectors = self.targets.new_empty((0, 3))

    def _springs(self, candidate, values, gradient):
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(_grab_springs, len(self.ids), inputs=[
                (candidate, wp.vec3), self.ids, (self.targets, wp.vec3), self.stiffness,
                values, (gradient, wp.vec3)])

    @torch.no_grad()
    def evaluate(self, candidate, *args, **kwargs):
        value, terms = self.base.evaluate(candidate, *args, **kwargs)
        values = candidate.new_zeros(1)
        self._springs(candidate, values, self._empty_vectors)
        terms["grab"] = values[0]
        return value + values[0], terms

    @torch.no_grad()
    def gradient(self, candidate, *args, **kwargs):
        gradient = self.base.gradient(candidate, *args, **kwargs)
        self._springs(candidate, self._empty_values, gradient)
        return gradient
