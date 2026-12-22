"""Render a saved rollout to an MP4 video from a single fixed view (requires PyVista)."""
import argparse
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np
import pyvista as pv
import yaml

_PALETTE = [
    "#dda849", "#277da8", "#a061a8", "#409c7d", "#da715e", "#758abd", "#bfad78",
    "#c58d68", "#639cad", "#b98095", "#8da36a", "#be8752", "#8c83a4", "#b5b0a0",
]


def _fit_view(trajectories: list, direction: np.ndarray):
    """A fixed camera that keeps the (T, N, 3) `trajectories` in view for the whole rollout, looking along
    -`direction`. Returns (center, extent across the screen [m], extent up the screen [m])."""
    back = direction / np.linalg.norm(direction)
    right = np.cross((0.0, 1.0, 0.0), back)
    right /= np.linalg.norm(right)
    axes = np.stack([right, np.cross(back, right), back])
    low = np.min([[(points @ axis).min() for axis in axes] for points in trajectories], axis=0)
    high = np.max([[(points @ axis).max() for axis in axes] for points in trajectories], axis=0)
    return (low + high) / 2 @ axes, high[0] - low[0], high[1] - low[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Rollout output directory containing rollout.npz")
    parser.add_argument("--output", type=Path, default=None, help="Output MP4 path (default: <folder>/rollout.mp4)")
    args = parser.parse_args()

    data = np.load(args.folder / "rollout.npz")
    plan = yaml.safe_load((args.folder / "plan.yaml").read_text()) or {}
    render = plan.get("render") or {}

    cloth = data["positions"]
    body = data["body_positions"]
    faces = data["faces"]
    body_faces = data["body_faces"]
    components = data["component_id"]

    direction = np.array(render.get("direction", [0.0, 0.0, 3.0]), dtype=float)
    # The camera never moves (one that follows the subject's bounding box shakes with every limb).
    if "center" in render:
        center = np.asarray(render["center"], dtype=float)
        width, height = render.get("resolution", [1080, 1080])
        framing = body if body.shape[1] else cloth
        scale = max(float(np.ptp(framing[0, :, 1])) * 0.65, 0.1)
    else:  # fitted to the whole rollout, on a wide frame if the motion travels sideways
        center, across, along = _fit_view([part for part in (body, cloth) if part.shape[1]], direction)
        width, height = render.get("resolution", [1920 if across > 1.4 * along else 1080, 1080])
        scale = 0.54 * max(along, across * height / width)
    plot = pv.Plotter(window_size=(width, height), off_screen=True)
    plot.set_background("#ffffff")

    # render.body_opacity < 1 keeps colliders that enclose the cloth from hiding it
    surfaces = [(body, body_faces, "#b8bfc7", render.get("body_opacity", 1.0))] if len(body_faces) else []
    face_components = data["face_component_id"] if "face_component_id" in data else components[faces[:, 0]]
    for comp in np.unique(face_components):
        comp_faces = faces[face_components == comp]
        surfaces.append((cloth, comp_faces, _PALETTE[int(comp) % len(_PALETTE)], 1.0))

    items = []
    for verts, triangles, color, opacity in surfaces:
        ids, local = np.unique(triangles, return_inverse=True)
        cells = np.column_stack([np.full(len(triangles), 3), local.reshape(-1, 3)]).ravel()
        mesh = pv.PolyData(verts[0, ids], cells)
        mesh.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
        actor = plot.add_mesh(mesh, color=color, smooth_shading=False, ambient=0.35, specular=0.1, opacity=opacity)
        actor.prop.interpolation = "phong"
        items.append((mesh, verts, ids))

    plot.camera_position = [center + direction, center, (0, 1, 0)]
    plot.enable_parallel_projection()
    plot.camera.parallel_scale = render.get("parallel_scale", scale)
    plot.enable_anti_aliasing("ssaa")

    output_path = args.output or (args.folder / "rollout.mp4")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fps = 1.0 / float(data["dt"])
    process = subprocess.Popen(
        [
            imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps),
            "-i", "-", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-pix_fmt", "yuv420p", str(output_path),
        ],
        stdin=subprocess.PIPE,
    )
    failed = False
    try:
        for index in range(len(cloth)):
            for mesh, verts, ids in items:
                mesh.points = verts[index, ids]
                mesh.clear_point_data()
                mesh.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
            plot.reset_camera_clipping_range()
            plot.render()
            frame = np.ascontiguousarray(plot.screenshot(return_img=True)[:, :, :3])
            process.stdin.write(frame.tobytes())
    except BaseException:
        failed = True
        raise
    finally:
        process.stdin.close()
        returncode = process.wait()
        plot.close()
        if not failed and returncode != 0:
            raise RuntimeError("video encoder failed")
    print(f"Saved {output_path} ({len(cloth)} frames, {width}x{height} @ {fps:.1f} fps)", flush=True)


if __name__ == "__main__":
    main()
