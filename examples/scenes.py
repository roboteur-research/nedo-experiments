import math

import numpy as np
from scipy.spatial import ConvexHull, Delaunay
from scipy.spatial.transform import Rotation
import torch
import trimesh

from nedo.scene import Scene


def _to_tensor(values, device, dtype=torch.float32) -> torch.Tensor:
    return torch.as_tensor(np.ascontiguousarray(values), dtype=dtype, device=device)


def _cloth_sphere_scene(scene: dict, device) -> Scene:
    n = scene["resolution"]
    side = scene["side"]
    radius = scene["sphere_radius"]
    u = np.linspace(-side / 2, side / 2, n)
    x, z = np.meshgrid(u, u, indexing="ij")
    base = np.stack((x, np.full_like(x, 2 * radius + scene["height"]), z), axis=-1).reshape(-1, 3)

    layers = []
    for i in range(scene["layers"]):
        angle = math.radians(i * scene.get("layer_rotation_step_degrees", 0.0))
        c, s = math.cos(angle), math.sin(angle)
        rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        layers.append(base @ rotation.T + [0, i * scene["layer_gap"], 0])
    rest = _to_tensor(np.concatenate(layers), device)

    a = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
    b = a + n
    tri = np.stack((np.stack((a, b + 1, b), 1), np.stack((a, a + 1, b + 1), 1)), 1).reshape(-1, 3)
    faces = _to_tensor(np.concatenate([tri + i * n * n for i in range(scene["layers"])]), device, torch.long)

    sphere = trimesh.creation.icosphere(subdivisions=scene["sphere_subdivisions"], radius=radius)
    ground = trimesh.creation.box(extents=[scene["ground_side"], scene["ground_thickness"], scene["ground_side"]])
    for _ in range(3):
        ground = ground.subdivide()
    ground.apply_translation([0, -scene["ground_thickness"] / 2, 0])
    sphere_vertices = _to_tensor(sphere.vertices, device)
    ground_vertices = _to_tensor(ground.vertices, device)
    body_faces = _to_tensor(np.concatenate((sphere.faces, ground.faces + len(sphere.vertices))), device, torch.long)
    sphere_offset = rest.new_tensor([0, radius, 0])

    def body_at(t: float) -> torch.Tensor:
        fraction = np.clip((t - scene["settle_seconds"]) / scene["rotation_seconds"], 0.0, 1.0)
        angle = 2 * math.pi * (6 * fraction**5 - 15 * fraction**4 + 10 * fraction**3)
        c, s = math.cos(angle), math.sin(angle)
        rotation = _to_tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]], device)
        return torch.cat((sphere_vertices @ rotation.T + sphere_offset, ground_vertices))

    duration = scene["settle_seconds"] + scene["rotation_seconds"] + scene["hold_seconds"]
    return Scene.procedural(
        rest=rest,
        faces=faces,
        positions=rest.clone(),
        velocity=torch.zeros_like(rest),
        components=np.repeat(np.arange(scene["layers"]), n * n),
        body_faces=body_faces,
        times=np.array([0.0, duration]),
        body_at=body_at,
        device=device,
    )


def _twist_scene(plan: dict, directory, dt: float, device) -> Scene:
    scene = plan["scene"]
    cloth = Scene.from_dir(directory / plan["sequence"], device)
    rest = cloth.rest
    mask = torch.isclose(rest[:, 1], rest[:, 1].min()) | torch.isclose(rest[:, 1], rest[:, 1].max())
    initial = rest[mask].clone()
    twist_steps = round(2 * math.pi * scene["turns_per_side"] / scene["angular_velocity"] / dt) + 1

    def pins_at(t: float) -> torch.Tensor:
        elapsed = min(max(0.0, t - dt), (twist_steps - 1) * dt)
        angle = initial[:, 1].sign() * elapsed * scene["angular_velocity"]
        target = initial.clone()
        target[:, 0] = initial[:, 0] * angle.cos() + initial[:, 2] * angle.sin()
        target[:, 2] = -initial[:, 0] * angle.sin() + initial[:, 2] * angle.cos()
        return target

    cloth.times = np.array([0.0, twist_steps * dt])
    cloth.pin_mask = mask
    cloth.pins_fn = pins_at
    cloth.prescribe_before_step = True
    return cloth


def _squishy_ball_scene(plan: dict, directory, device) -> Scene:
    scene = plan["scene"]
    with np.load((directory / plan["sequence"]).resolve()) as mesh:
        vertices = mesh["vertices"].astype(np.float64)
        tets = mesh["tets"].astype(np.int64)
    center = (vertices.min(0) + vertices.max(0)) / 2
    vertices = (vertices - center) * (scene["diameter"] / np.ptp(vertices, axis=0).max())
    for axis, degrees in enumerate(scene.get("tilt_degrees", [0.0, 0.0, 0.0])):
        rot = trimesh.transformations.rotation_matrix(math.radians(degrees), np.eye(3)[axis])[:3, :3]
        vertices = vertices @ rot.T
    vertices[:, 1] += scene["drop_height"] - vertices[:, 1].min()
    rest = _to_tensor(vertices, device)

    ground = trimesh.creation.box(extents=[scene["ground_side"], scene["ground_thickness"], scene["ground_side"]])
    ground.apply_translation([0, -scene["ground_thickness"] / 2, 0])
    ground_vertices = _to_tensor(ground.vertices, device)
    ground_faces = _to_tensor(ground.faces, device, torch.long)

    return Scene.procedural(
        rest=rest,
        positions=rest.clone(),
        velocity=torch.zeros_like(rest),
        components=np.zeros(len(rest), dtype=np.int64),
        body_faces=ground_faces,
        times=np.array([0.0, scene["duration"]]),
        body_at=lambda _t: ground_vertices,
        device=device,
        tets=_to_tensor(tets, device, torch.long),
    )


def _teapot_scene(plan: dict, directory, device) -> Scene:
    scene = plan["scene"]
    with np.load((directory / plan["sequence"]).resolve()) as mesh:
        rest_np = mesh["rest"].astype(np.float64)
        tets = mesh["tets"].astype(np.int64)
        has_skin = "skin_tets" in mesh
        skin_tets = _to_tensor(mesh["skin_tets"], device, torch.long) if has_skin else None
        skin_weights = _to_tensor(mesh["skin_weights"], device) if has_skin else None
        skin_faces = _to_tensor(mesh["faces"], device, torch.long) if has_skin else None
    init = scene["initialization"]
    if init == "flat":
        start_np = rest_np.copy()
        start_np[:, 1] = 0.0
    elif init == "random":
        rng = np.random.default_rng(scene["seed"])
        start_np = rng.uniform(rest_np.min(0), rest_np.max(0), rest_np.shape)
    else:
        raise ValueError(f"unknown teapot initialization: {init}")

    rest = _to_tensor(rest_np, device)
    return Scene.procedural(
        rest=rest,
        positions=_to_tensor(start_np, device),
        velocity=torch.zeros_like(rest),
        components=np.zeros(len(rest), dtype=np.int64),
        times=np.array([0.0, scene["duration"]]),
        device=device,
        tets=_to_tensor(tets, device, torch.long),
        skin_tets=skin_tets,
        skin_weights=skin_weights,
        skin_faces=skin_faces,
    )


def _cuboid_tets(nx: int, ny: int, nz: int, cell_size: float):
    """Build a Kuhn-split tetrahedral cuboid (6 tetrahedra per cell) with positive volumes."""
    ids = np.arange((nx + 1) * (ny + 1) * (nz + 1)).reshape(nx + 1, ny + 1, nz + 1)
    gx, gy, gz = np.meshgrid(np.arange(nx + 1), np.arange(ny + 1), np.arange(nz + 1), indexing="ij")
    rest = np.stack((gx, gy, gz), axis=-1).reshape(-1, 3).astype(np.float64) * cell_size
    cx, cy, cz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    cells = np.stack((cx, cy, cz), axis=-1).reshape(-1, 3)
    tets = []
    for order in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        corner = cells.copy()
        corners = [cells]
        for axis in order:
            corner = corner.copy()
            corner[:, axis] += 1
            corners.append(corner)
        tets.append(np.stack([ids[c[:, 0], c[:, 1], c[:, 2]] for c in corners], axis=1))
    tets = np.concatenate(tets, axis=0)
    edges = rest[tets[:, 1:]] - rest[tets[:, :1]]
    flip = np.linalg.det(edges) < 0
    tets[flip] = tets[flip][:, [0, 2, 1, 3]]
    return rest, tets


def _layered_beam_scene(plan: dict, device) -> Scene:
    scene = plan["scene"]
    nx, ny, nz = scene["cells"]
    cell_size = scene["cell_size"]
    rest_np, tets_np = _cuboid_tets(nx, ny, nz, cell_size)
    dist = rest_np[:, 0].copy()
    pin_np = dist < 1e-8
    band_len = nx * cell_size / scene["bands"]
    tet_band = np.floor(dist[tets_np].mean(1) / band_len).astype(np.int64) % 2

    if scene.get("vertical", False):
        rest_np = rest_np[:, [1, 0, 2]].copy()
        rest_np[:, 1] *= -1.0

    tet_density = None
    if "band_densities" in scene:
        densities = np.asarray(scene["band_densities"], dtype=np.float32)
        tet_density = _to_tensor(densities[tet_band], device)

    tet_stiffness_scale = None
    if "band_young" in scene:
        youngs = np.asarray(scene["band_young"], dtype=np.float64)
        base_young = float((plan.get("material") or {}).get("young_modulus", youngs[0]))
        tet_stiffness_scale = _to_tensor((youngs[tet_band] / base_young).astype(np.float32), device)

    rest = _to_tensor(rest_np, device)
    pin_mask = _to_tensor(pin_np, device, torch.bool)
    pin_targets = rest[pin_mask].clone()

    return Scene.procedural(
        rest=rest,
        positions=rest.clone(),
        velocity=torch.zeros_like(rest),
        components=np.zeros(len(rest), dtype=np.int64),
        times=np.array([0.0, scene["duration"]]),
        device=device,
        pin_mask=pin_mask,
        pins_at=lambda _t: pin_targets,
        tets=_to_tensor(tets_np, device, torch.long),
        tet_density=tet_density,
        tet_stiffness_scale=tet_stiffness_scale,
        tet_components=tet_band,
    )


def _sheet(n: int, side: float, height: float):
    """Flat n x n square sheet in the xz-plane, centred on the y-axis; vertex (i, j) is i * n + j.
    The cells' diagonals alternate (criss-cross): no bend-twist coupling, beam rigidity 0.8 bend_stiffness along
    the axes and 1.0 along the diagonals (all diagonals one way: 0.67-2, coupled to twist)."""
    u = np.linspace(-side / 2, side / 2, n)
    x, z = np.meshgrid(u, u, indexing="ij")
    vertices = np.stack((x, np.full_like(x, height), z), axis=-1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing="ij")
    a = (i * n + j).ravel()
    b = a + n
    odd = ((i + j) % 2 == 1).ravel()
    first = np.where(odd[:, None], np.stack((a, a + 1, b), 1), np.stack((a, b + 1, b), 1))
    second = np.where(odd[:, None], np.stack((a + 1, b + 1, b), 1), np.stack((a, a + 1, b + 1), 1))
    faces = np.stack((first, second), 1).reshape(-1, 3)
    return vertices, faces


def _ramp(t: float, start: float, seconds: float) -> float:
    """Quintic smoothstep from 0 at `start` to 1 at `start + seconds`."""
    f = float(np.clip((t - start) / seconds, 0.0, 1.0))
    return 6 * f**5 - 15 * f**4 + 10 * f**3


def _kinematic_scene(sheet, parts, offsets_at, duration, device) -> Scene:
    """Sheet plus rigid collider `parts` (trimeshes); `offsets_at(t)` gives one translation per part."""
    vertices, faces = sheet
    rest = _to_tensor(vertices, device)
    part_vertices = [_to_tensor(part.vertices, device) for part in parts]
    starts = np.cumsum([0] + [len(part.vertices) for part in parts[:-1]])
    body_faces = _to_tensor(np.concatenate([part.faces + s for part, s in zip(parts, starts)]), device, torch.long)

    def body_at(t: float) -> torch.Tensor:
        return torch.cat([v + v.new_tensor(o) for v, o in zip(part_vertices, offsets_at(t))])

    return Scene.procedural(
        rest=rest,
        faces=_to_tensor(faces, device, torch.long),
        positions=rest.clone(),
        velocity=torch.zeros_like(rest),
        components=np.zeros(len(rest), dtype=np.int64),
        body_faces=body_faces,
        times=np.array([0.0, duration]),
        body_at=body_at,
        device=device,
    )


def _cup_scene(scene: dict, device) -> Scene:
    """A punch presses a sheet through a ring and retracts: a plastic sheet keeps the cup."""
    tube, punch_radius = scene["ring_tube"], scene["punch_radius"]
    top = scene["ring_height"] + tube
    ring = trimesh.creation.torus(scene["ring_radius"], tube, major_sections=64, minor_sections=24)
    ring.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
    punch = trimesh.creation.icosphere(subdivisions=4, radius=punch_radius)
    press, hold, retract = scene["press_seconds"], scene["hold_seconds"], scene["retract_seconds"]
    clearance = scene["punch_clearance"]

    def offsets_at(t: float):
        down = _ramp(t, scene["settle_seconds"], press) - _ramp(t, scene["settle_seconds"] + press + hold, retract)
        return [(0.0, scene["ring_height"], 0.0),
                (0.0, top + clearance + punch_radius - down * (clearance + scene["punch_depth"]), 0.0)]

    duration = scene["settle_seconds"] + press + hold + retract + scene["rest_seconds"]
    sheet = _sheet(scene["resolution"], scene["side"], top + scene["sheet_gap"])
    return _kinematic_scene(sheet, [ring, punch], offsets_at, duration, device)


def _crumple_scene(scene: dict, device) -> Scene:
    """Four walls and a lid close on a sheet lying on the ground, then open: a plastic sheet stays a wad."""
    reach, thick = scene["wall_reach"], scene["wall_thickness"]

    def box(extents, centre):
        part = trimesh.creation.box(extents=extents)
        part.apply_translation(centre)
        return part

    # Each part is built with its working face on the origin plane; offsets_at slides it along its normal.
    parts = [
        box([2 * reach, thick, 2 * reach], [0, -thick / 2, 0]),  # ground, top face y = 0
        box([thick, reach, 2 * reach], [thick / 2, reach / 2 - thick, 0]),  # +x wall, inner face x = 0
        box([thick, reach, 2 * reach], [-thick / 2, reach / 2 - thick, 0]),  # -x wall
        box([2 * reach, reach, thick], [0, reach / 2 - thick, thick / 2]),  # +z wall
        box([2 * reach, reach, thick], [0, reach / 2 - thick, -thick / 2]),  # -z wall
        box([2 * reach, thick, 2 * reach], [0, thick / 2, 0]),  # lid, bottom face y = 0
    ]
    squeeze, press, hold, release = (scene[k] for k in ("squeeze_seconds", "press_seconds", "hold_seconds",
                                                        "release_seconds"))
    t_press = scene["settle_seconds"] + squeeze
    t_release = t_press + press + hold

    def offsets_at(t: float):
        opened = _ramp(t, t_release, release)
        closed = _ramp(t, scene["settle_seconds"], squeeze) * (1.0 - opened)
        half = 0.5 * (scene["box_start"] + (scene["box_end"] - scene["box_start"]) * closed)
        lid = scene["lid_start"] + (scene["lid_end"] - scene["lid_start"]) * _ramp(t, t_press, press) * (1.0 - opened)
        lid += opened * reach  # lift the lid out of view once released
        return [(0, 0, 0), (half, 0, 0), (-half, 0, 0), (0, 0, half), (0, 0, -half), (0, lid, 0)]

    vertices, faces = _sheet(scene["resolution"], scene["side"], scene["sheet_height"])
    rng = np.random.default_rng(scene["seed"])
    vertices[:, 1] += rng.uniform(-1.0, 1.0, len(vertices)) * scene["sheet_noise"]  # break the buckling symmetry
    duration = t_release + release + scene["rest_seconds"]
    return _kinematic_scene((vertices, faces), parts, offsets_at, duration, device)


def _can_scene(scene: dict, device) -> Scene:
    """A plate crushes an upright open tube against the ground and lifts: a plastic shell stays crushed.
    Needs material.bend_rest_shape, or the tube's own curvature counts as bending strain."""
    sections, rows, radius, height = scene["sections"], scene["rows"], scene["radius"], scene["height"]
    theta = np.arange(sections) * (2 * np.pi / sections)
    y = scene["gap"] + np.linspace(0.0, height, rows)
    ring = np.stack((radius * np.cos(theta), np.zeros(sections), radius * np.sin(theta)), axis=-1)
    vertices = (ring[None] + np.stack((np.zeros(rows), y, np.zeros(rows)), axis=-1)[:, None]).reshape(-1, 3)
    a = (np.arange(rows - 1)[:, None] * sections + np.arange(sections)[None]).ravel()
    b = (np.arange(rows - 1)[:, None] * sections + (np.arange(sections)[None] + 1) % sections).ravel()
    # criss-cross diagonals, as in `_sheet` (with an odd section count two cells at the seam share a direction)
    odd = ((np.arange(rows - 1)[:, None] + np.arange(sections)[None]) % 2 == 1).ravel()[:, None]
    u = a + sections
    faces = np.concatenate((np.where(odd, np.stack((a, u, b), 1), np.stack((a, u, b + sections), 1)),
                            np.where(odd, np.stack((b, u, b + sections), 1), np.stack((a, b + sections, b), 1))))

    reach, thick = scene["plate_side"], scene["plate_thickness"]
    ground = trimesh.creation.box(extents=[reach, thick, reach])
    ground.apply_translation([0, -thick / 2, 0])
    plate = trimesh.creation.box(extents=[reach, thick, reach])
    plate.apply_translation([0, thick / 2, 0])  # bottom face y = 0
    top = scene["gap"] + height + scene["gap"]
    press, hold, lift = scene["press_seconds"], scene["hold_seconds"], scene["lift_seconds"]

    def offsets_at(t: float):
        down = _ramp(t, scene["settle_seconds"], press) - _ramp(t, scene["settle_seconds"] + press + hold, lift)
        return [(0, 0, 0), (0, top - down * (top - scene["crushed_height"]), 0)]

    duration = scene["settle_seconds"] + press + hold + lift + scene["rest_seconds"]
    return _kinematic_scene((vertices, faces), [ground, plate], offsets_at, duration, device)


def _radius_ratio(p):
    """3 inradius / circumradius of tets `p` (M, 4, 3): 1 regular, 0 flat, negative inverted."""
    a, b, c = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]
    bc, ca, ab = np.cross(b, c), np.cross(c, a), np.cross(a, b)
    vol6 = (a * bc).sum(1)
    centre = (a * a).sum(1)[:, None] * bc + (b * b).sum(1)[:, None] * ca + (c * c).sum(1)[:, None] * ab
    area = sum(np.sqrt((n * n).sum(1)) for n in (bc, ca, ab, bc + ca + ab))  # twice the surface area
    return 6.0 * vol6 * np.abs(vol6) / (area * np.sqrt((centre * centre).sum(1)))  # circumradius = |centre| / 2 vol6


def _soft_ball(cells: int, radius: float):
    """Tetrahedral ball without slivers; about as many vertices, tets and surface triangles as a `cells`^3 grid.
    Surface: geodesic sphere of frequency 0.8 cells, relaxed toward equal area per vertex. Interior: BCC lattice of
    spacing 2 radius / cells. Delaunay, then 30 rounds of ODT smoothing (each interior vertex moves to the
    volume-weighted mean of its tets' circumcentres), then the tets left below radius ratio 0.45 are fixed by a
    pattern search on their interior vertices, connectivity kept. At cells 8-10: min dihedral 21 deg, radius ratio
    >= 0.42 (the cube mapped onto a sphere that this replaced: 1 deg, 0.001). Deterministic, ~1 s at cells 10.
    Turned so that a face centre of the icosahedron points down (-y): with per-vertex contact the resting height
    depends on the orientation, and that is one of its minima (an icosahedron vertex is a maximum: a ball set down
    on one rolls away from it)."""
    freq = max(2, round(0.8 * cells))
    ico = trimesh.creation.icosahedron()
    i, j = (g.ravel() for g in np.meshgrid(np.arange(freq + 1), np.arange(freq + 1)))
    i, j = i[i + j <= freq, None] / freq, j[i + j <= freq, None] / freq
    a, b, c = (ico.vertices[ico.faces[:, k], None] for k in range(3))
    surface = (a + (b - a) * i + (c - a) * j).reshape(-1, 3)
    surface /= np.linalg.norm(surface, axis=1, keepdims=True)
    surface = surface[np.sort(np.unique(surface.round(9), axis=0, return_index=True)[1])]
    for _ in range(20):  # toward equal areas per vertex (the contact penalty is per vertex)
        tri = ConvexHull(surface).simplices
        p = surface[tri]
        weight = np.repeat(np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1), 3)
        centre = np.repeat(p.mean(1), 3, axis=0)
        surface = np.stack([np.bincount(tri.ravel(), weight * centre[:, d], len(surface)) for d in range(3)], 1)
        surface /= np.linalg.norm(surface, axis=1, keepdims=True)
    # BCC: half-step grid points whose coordinates are all even (cube corners) or all odd (cube centres)
    grid = np.stack(np.meshgrid(*[np.arange(-cells, cells + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
    interior = grid[(grid % 2 == grid[:, :1] % 2).all(1)] / cells
    interior = interior[np.linalg.norm(interior, axis=1) < 1.0 - 1.0 / cells]
    s, k = math.sin(0.1), math.cos(0.1)  # turned off the surface's symmetry planes: no cospherical ties
    interior = interior @ np.array([[k, -s, 0], [s, k, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, k, -s], [0, s, k]])
    vertices, free = np.concatenate((surface, interior)), np.arange(len(surface) + len(interior)) >= len(surface)

    for _ in range(30):
        tets = Delaunay(vertices).simplices
        p = vertices[tets]
        a, b, c = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]
        vol6 = np.einsum("ij,ij->i", a, np.cross(b, c))
        with np.errstate(divide="ignore", invalid="ignore"):
            centre = p[:, 0] + ((a * a).sum(1)[:, None] * np.cross(b, c) + (b * b).sum(1)[:, None] * np.cross(c, a)
                                + (c * c).sum(1)[:, None] * np.cross(a, b)) / (2.0 * vol6[:, None])
        outside = ~(np.linalg.norm(centre, axis=1) <= 1.0)  # (or flat): use the centroid
        centre[outside] = p[outside].mean(1)
        weight = np.repeat(np.abs(vol6), 4)
        mass = np.bincount(tets.ravel(), weight, len(vertices))
        moved = np.stack([np.bincount(tets.ravel(), weight * np.repeat(centre[:, d], 4), len(vertices))
                          for d in range(3)], 1)
        vertices[free] = moved[free] / mass[free, None]
    tets = Delaunay(vertices).simplices.astype(np.int64)
    flip = np.linalg.det(vertices[tets[:, 1:]] - vertices[tets[:, :1]]) < 0
    tets[flip] = tets[flip][:, [0, 2, 1, 3]]

    order = np.argsort(tets.ravel(), kind="stable")
    start = np.searchsorted(tets.ravel()[order], np.arange(len(vertices) + 1))
    dirs = np.concatenate((np.eye(3), -np.eye(3), np.stack(np.meshgrid(*[[-1, 1]] * 3), -1).reshape(-1, 3) / 3 ** 0.5))
    edge = np.linalg.norm(vertices[tets[:, 0]] - vertices[tets[:, 1]], axis=1).mean()

    def badness(q):  # sum of q^-4 per row: dominated by the worst tet, inverted = inf
        return np.where(q > 0, np.maximum(q, 1e-9) ** -4, np.inf).sum(-1)

    for _ in range(20):
        bad = np.unique(tets[_radius_ratio(vertices[tets]) < 0.45])
        bad = bad[free[bad]]
        if len(bad) == 0:
            break
        for v in bad:
            around = tets[order[start[v]:start[v + 1]] // 4]
            mine = around == v
            best, step = badness(_radius_ratio(vertices[around])), 0.2 * edge
            while step > 0.005 * edge:
                p = np.broadcast_to(vertices[around], (len(dirs), *around.shape, 3)).copy()
                p[:, mine] = (vertices[v] + step * dirs)[:, None]
                score = badness(_radius_ratio(p.reshape(-1, 4, 3)).reshape(len(dirs), -1))
                if score.min() < best:
                    best, vertices[v] = score.min(), vertices[v] + step * dirs[score.argmin()]
                else:
                    step *= 0.5
    down = Rotation.align_vectors([0.0, -1.0, 0.0], [-1.0, -1.0, -1.0])[0].as_matrix()  # (-1,-1,-1): a face centre
    return vertices @ down.T * radius, tets


def _jelly_scene(scene: dict, device) -> Scene:
    """Mixed cloth + tets: soft balls and a sheet fall onto the ground in the order of their heights."""
    n = scene["resolution"]
    vertices, faces = _sheet(n, scene["side"], scene["sheet_height"])
    vertices[:, [0, 2]] += scene.get("sheet_centre", [0.0, 0.0])
    pinned = np.zeros(len(vertices), dtype=bool)
    pin = scene.get("pin")  # None (free sheet), "two_corners" (hanging), "four_corners" (hammock), "border" (trampoline)
    if pin == "border":
        grid = np.arange(n * n).reshape(n, n)
        pinned[np.concatenate((grid[0], grid[-1], grid[:, 0], grid[:, -1]))] = True
    elif pin is not None:
        pinned[[0, n - 1, n * (n - 1), n * n - 1][:{"two_corners": 2, "four_corners": 4}[pin]]] = True
    parts, tets, components = [vertices], [], [np.zeros(len(vertices), dtype=np.int64)]
    count = len(vertices)
    for index, ball in enumerate(scene["balls"], 1):
        ball_vertices, ball_tets = _soft_ball(ball["cells"], ball["radius"])
        parts.append(ball_vertices + np.asarray(ball["centre"]))
        tets.append(ball_tets + count)
        components.append(np.full(len(ball_vertices), index, dtype=np.int64))
        count += len(ball_vertices)
    rest = _to_tensor(np.concatenate(parts), device)
    pin_mask = torch.zeros(len(rest), dtype=torch.bool, device=device)
    pin_mask[:len(pinned)] = _to_tensor(pinned, device, torch.bool)
    pin_targets = rest[pin_mask].clone()

    ground_faces = ground_at = None
    if scene.get("ground", True):  # false when a `rigid.mjcf` plane is the ground
        ground = trimesh.creation.box(extents=[scene["ground_side"], scene["ground_thickness"], scene["ground_side"]])
        ground.apply_translation([0, -scene["ground_thickness"] / 2, 0])
        ground_vertices = _to_tensor(ground.vertices, device)
        ground_faces = _to_tensor(ground.faces, device, torch.long)
        ground_at = lambda _t: ground_vertices

    return Scene.procedural(
        rest=rest,
        faces=_to_tensor(faces, device, torch.long),
        positions=rest.clone(),
        velocity=torch.zeros_like(rest),
        components=np.concatenate(components),
        body_faces=ground_faces,
        times=np.array([0.0, scene["duration"]]),
        body_at=ground_at,
        device=device,
        pin_mask=pin_mask if pinned.any() else None,
        pins_at=lambda _t: pin_targets,
        tets=_to_tensor(np.concatenate(tets), device, torch.long) if tets else None,
        # The sheet and each ball are separate optimizer groups unless `scene.groups: false`.
        groups=_to_tensor(np.concatenate(components), device, torch.long) if tets and scene.get("groups", True) else None,
    )


def generated_scene(plan: dict, directory, dt: float, device) -> Scene:
    kind = plan["scene"]["type"]
    if kind == "jelly":
        return _jelly_scene(plan["scene"], device)
    if kind == "can":
        return _can_scene(plan["scene"], device)
    if kind == "cup":
        return _cup_scene(plan["scene"], device)
    if kind == "crumple":
        return _crumple_scene(plan["scene"], device)
    if kind == "cloth_sphere":
        return _cloth_sphere_scene(plan["scene"], device)
    if kind == "twist":
        return _twist_scene(plan, directory, dt, device)
    if kind == "squishy_ball":
        return _squishy_ball_scene(plan, directory, device)
    if kind == "teapot":
        return _teapot_scene(plan, directory, device)
    if kind == "layered_beam":
        return _layered_beam_scene(plan, device)
    raise ValueError(f"unknown scene type: {kind}")
