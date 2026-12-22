import torch
import warp as wp

from ..warp_utils import KernelLauncher, from_torch, warp_stream

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _stitch_constraints(
    x: wp.array[wp.vec3], indices: wp.array2d[wp.int64], ratios: wp.array[float], stiffness: float,
    ids: wp.array[wp.int64], targets: wp.array[wp.vec3], attachment_stiffness: float,
    values: wp.array[float], gradient: wp.array[wp.vec3],
):
    row = wp.tid()
    if row < indices.shape[0]:
        i, j, k = indices[row, 0], indices[row, 1], indices[row, 2]
        r = ratios[row]
        gap = (x[i] - x[j]) - r * (x[k] - x[j])
        if values.shape[0] > 0:
            wp.atomic_add(values, 0, 0.5 * stiffness * wp.dot(gap, gap))
        if gradient.shape[0] > 0:
            force = stiffness * gap
            wp.atomic_add(gradient, i, force)
            wp.atomic_add(gradient, j, -(1.0 - r) * force)
            wp.atomic_add(gradient, k, -r * force)
    if row < ids.shape[0]:
        gap = x[ids[row]] - targets[row]
        if values.shape[0] > 0:
            wp.atomic_add(values, 1, 0.5 * attachment_stiffness * wp.dot(gap, gap))
        if gradient.shape[0] > 0:
            wp.atomic_add(gradient, ids[row], attachment_stiffness * gap)


class StitchEnergy:
    def __init__(self, base, indices, ratios, stiffness, attachment_ids, attachment_stiffness):
        wp.init()
        self.base = base
        self.indices = indices.contiguous()
        self.ratios = ratios.contiguous()
        self.stiffness = stiffness
        self.attachment_ids = attachment_ids.contiguous()
        self.attachment_stiffness = attachment_stiffness
        self.targets = None
        self.launcher = KernelLauncher()
        self.empty_values = ratios.new_empty(0)
        self.empty_vectors = ratios.new_empty((0, 3))
        self._indices_wp = from_torch(self.indices)
        self._ratios_wp = from_torch(self.ratios)
        self._ids_wp = from_torch(self.attachment_ids)
        self._empty_targets_wp = from_torch(self.empty_vectors, dtype=wp.vec3)

    def _constraints(self, candidate, values, gradient):
        if len(self.attachment_ids) and self.targets is None:
            raise ValueError("body attachment targets must be set before evaluation")
        count = max(len(self.indices), len(self.attachment_ids))
        if count:
            if self.targets is None:
                targets = self._empty_targets_wp
            else:
                targets = (self.targets, wp.vec3)
            with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
                self.launcher.launch(_stitch_constraints, count, inputs=[
                    (candidate, wp.vec3), self._indices_wp, self._ratios_wp,
                    self.stiffness, self._ids_wp, targets, self.attachment_stiffness,
                    values, (gradient, wp.vec3)])

    @torch.no_grad()
    def evaluate(self, candidate, *args, **kwargs):
        value, terms = self.base.evaluate(candidate, *args, **kwargs)
        values = candidate.new_zeros(2)
        self._constraints(candidate, values, self.empty_vectors)
        terms["stitch"] = values[0]
        if len(self.attachment_ids):
            terms["attachment"] = values[1]
        return value + values.sum(), terms

    @torch.no_grad()
    def gradient(self, candidate, *args, **kwargs):
        gradient = self.base.gradient(candidate, *args, **kwargs)
        self._constraints(candidate, self.empty_values, gradient)
        return gradient
