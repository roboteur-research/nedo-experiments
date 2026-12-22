"""MuJoCo rigid bodies as colliders of the deformable solver, coupled two-way through contact wrenches."""
import mujoco
import numpy as np
import torch
import trimesh

PLANE_HALF_SIZE = 5.0  # half extent given to infinite MuJoCo planes [m]
PLANE_THICKNESS = 0.5


def _geom_mesh(model, geom: int) -> trimesh.Trimesh:
    """Surface of a MuJoCo geom in its own frame."""
    kind, size = model.geom_type[geom], model.geom_size[geom]
    types = mujoco.mjtGeom
    if kind == types.mjGEOM_PLANE:  # a slab whose top face is the plane z = 0
        half = [extent if extent > 0 else PLANE_HALF_SIZE for extent in size[:2]]
        slab = trimesh.creation.box(extents=[2 * half[0], 2 * half[1], PLANE_THICKNESS])
        slab.apply_translation([0, 0, -PLANE_THICKNESS / 2])
        return slab
    if kind == types.mjGEOM_SPHERE:
        return trimesh.creation.icosphere(subdivisions=3, radius=size[0])
    if kind == types.mjGEOM_ELLIPSOID:
        sphere = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
        sphere.apply_scale(size)
        return sphere
    if kind == types.mjGEOM_CAPSULE:
        return trimesh.creation.capsule(height=2 * size[1], radius=size[0])
    if kind == types.mjGEOM_CYLINDER:
        return trimesh.creation.cylinder(radius=size[0], height=2 * size[1], sections=48)
    if kind == types.mjGEOM_BOX:
        return trimesh.creation.box(extents=2 * size)
    if kind == types.mjGEOM_MESH:
        mesh = model.geom_dataid[geom]
        vertices = model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
        faces = model.mesh_face[model.mesh_faceadr[mesh]:model.mesh_faceadr[mesh] + model.mesh_facenum[mesh]]
        return trimesh.Trimesh(vertices, faces, process=False)
    raise ValueError(f"unsupported geom type {kind} for a deformable collider")


class RigidWorld:
    """A MuJoCo model stepped alongside the deformable solver.

    Every geom becomes part of the solver's collider mesh (`faces`, `vertices()`), moved by its body's pose.
    Coupling per time step: `predict()` → deformable step against the predicted poses → `correct(wrench)`.
    MuJoCo handles everything rigid: joints, actuators, rigid-rigid and rigid-ground contact.
    The model is used y-up with the solver's time step and gravity, whatever the MJCF says.
    """

    def __init__(self, mjcf: str, dt: float, gravity: float, device):
        self.model = mujoco.MjModel.from_xml_string(mjcf)
        self.model.opt.timestep = dt
        self.model.opt.gravity[:] = (0.0, -gravity, 0.0)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        meshes = [_geom_mesh(self.model, geom) for geom in range(self.model.ngeom)]
        counts = [len(mesh.vertices) for mesh in meshes]
        starts = np.cumsum([0] + counts[:-1])
        self.device = device
        self.faces = torch.as_tensor(
            np.concatenate([mesh.faces + start for mesh, start in zip(meshes, starts)]), dtype=torch.long, device=device)
        self._local = torch.as_tensor(np.concatenate([mesh.vertices for mesh in meshes]), dtype=torch.float32, device=device)
        self._vertex_geom = torch.as_tensor(np.repeat(np.arange(len(meshes)), counts), dtype=torch.long, device=device)
        self._component_body = None
        self._saved = np.empty(mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_INTEGRATION))

    def vertices(self) -> torch.Tensor:
        """World positions of the collider vertices at the current poses."""
        position = torch.as_tensor(self.data.geom_xpos, dtype=torch.float32, device=self.device)
        rotation = torch.as_tensor(self.data.geom_xmat, dtype=torch.float32, device=self.device).reshape(-1, 3, 3)
        geom = self._vertex_geom
        return (rotation[geom] @ self._local[:, :, None]).squeeze(-1) + position[geom]

    def bind(self, components, offset: int):
        """Tell which body each collider component of the solver belongs to. `components` are the body query's
        face tensors; this world's vertices start at `offset` in the solver's collider vertex array."""
        first = np.array([int(part[0, 0]) for part in components]) - offset
        geom = self._vertex_geom.cpu().numpy()[np.clip(first, 0, None)]
        self._component_body = np.where(first >= 0, self.model.geom_bodyid[geom], 0)  # 0 = world: gets no force

    def predict(self):
        """Advance one time step under the contact wrench of the previous step. The deformable step then runs
        against these predicted poses."""
        mujoco.mj_getState(self.model, self.data, self._saved, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_step(self.model, self.data)

    def correct(self, wrench: torch.Tensor):
        """Redo the step under `wrench` (`Solver.body_wrench`: per component, force and torque about the world
        origin), the reaction the deformables actually produced during it. Without this the bodies get the force
        one step late, which adds energy at every contact (a dropped ball rebounds higher each bounce)."""
        mujoco.mj_setState(self.model, self.data, self._saved, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        wrench = wrench.double().cpu().numpy()
        applied = self.data.xfrc_applied
        applied[:] = 0.0
        np.add.at(applied[:, :3], self._component_body, wrench[:, 0])
        np.add.at(applied[:, 3:], self._component_body, wrench[:, 1])
        applied[:, 3:] -= np.cross(self.data.xipos, applied[:, :3])  # MuJoCo wants torque about the centre of mass
        applied[0] = 0.0  # the world body takes no force
        mujoco.mj_step(self.model, self.data)
        # On a diverged state MuJoCo only logs a warning and resets to the initial state; that must not pass silently.
        if self.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
            raise RuntimeError(f"MuJoCo went unstable at t = {self.data.time:.4f} s (bad accelerations)")
