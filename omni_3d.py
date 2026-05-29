import argparse
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import rerun as rr
from plyfile import PlyData

from omni_demo import equirect_to_pinhole, view_rotation


# Open3D's fragment.ply: a real RGB room-scan with 196k colored points.
DEFAULT_SCENE_URL = (
    "https://github.com/isl-org/open3d_downloads/releases/download/"
    "20220201-data/fragment.ply"
)


def download(url: str, dst: Path) -> Path:
    if dst.exists():
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {dst}")
    urllib.request.urlretrieve(url, dst)
    return dst


def load_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    pd = PlyData.read(str(path))
    v = pd["vertex"]
    points = np.stack([v["x"], v["y"], v["z"]], axis=-1).astype(np.float32)
    colors = np.stack([v["red"], v["green"], v["blue"]], axis=-1).astype(np.uint8)
    return points, colors


def render_equirect_from_points(points: np.ndarray, colors: np.ndarray,
                                camera_pos: np.ndarray, width: int, height: int,
                                splat: int = 2) -> np.ndarray:
    """Painter's-algorithm splat of a 3D point cloud into an equirectangular image
    taken from `camera_pos`. Closer points overwrite farther ones."""
    p = points - camera_pos  # (N, 3)
    r = np.linalg.norm(p, axis=1)
    valid = r > 1e-6
    p, colors, r = p[valid], colors[valid], r[valid]

    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    lon = np.arctan2(x, z)
    lat = np.arcsin(np.clip(y / r, -1.0, 1.0))
    lat = -lat
    px = np.mod(((lon + np.pi) / (2 * np.pi) * width).astype(np.int32), width)
    py = np.clip(((np.pi / 2 - lat) / np.pi * height).astype(np.int32), 0, height - 1)

    # back-to-front so closer points overwrite farther ones (painter's algorithm)
    order = np.argsort(-r)
    px, py, colors = px[order], py[order], colors[order]

    image = np.zeros((height, width, 3), dtype=np.uint8)
    for dy in range(-splat, splat + 1):
        for dx in range(-splat, splat + 1):
            if dx * dx + dy * dy > splat * splat:
                continue
            yy = np.clip(py + dy, 0, height - 1)
            xx = (px + dx) % width
            image[yy, xx] = colors
    return image  # RGB


def log_intrinsics(entity_path: str, K: np.ndarray, *, fov_deg: float, model: str) -> None:
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    md = "\n".join([
        f"### intrinsics — {model}",
        "",
        f"- horizontal FoV: **{fov_deg:.1f}°**",
        f"- fx, fy = `{fx:.3f}`, `{fy:.3f}`",
        f"- cx, cy = `{cx:.3f}`, `{cy:.3f}`",
        "",
        "**K =**",
        "```",
        np.array2string(K, precision=4, suppress_small=True),
        "```",
    ])
    rr.log(entity_path, rr.TextDocument(md, media_type=rr.MediaType.MARKDOWN))
    rr.log(f"{entity_path}/K", rr.Tensor(K))


def main(args):
    rr.init("omni_3d", spawn=True)

    # 1. download a 3D points scene.
    ply_path = download(args.scene_url, Path(args.cache_dir) / Path(args.scene_url).name)
    points, colors = load_ply(ply_path)
    print(f"loaded {len(points)} colored points  bbox={points.min(0)} .. {points.max(0)}")

    # 2. put an omni camera in the scene center (centroid of the points).
    camera_pos = points.mean(axis=0)
    # camera_pos = np.array([2.90, 1.19158, 0.950])  # Replace with actual camera position if needed
    # camera_pos = np.array([-2.35, -1.75, 0.33])  # Replace with actual camera position if needed
    # breakpoint()
    camera_pos[2] = 0.45

    # 3 + 4. render the scene from the omni camera → equirectangular image.
    equirect_rgb = render_equirect_from_points(
        points, colors, camera_pos,
        width=args.equirect_width, height=args.equirect_height,
        splat=args.splat,
    )

    # 5. extract a pinhole view from the equirect using (yaw, pitch, FoV).
    equirect_bgr = cv2.cvtColor(equirect_rgb, cv2.COLOR_RGB2BGR)
    pinhole_bgr, K = equirect_to_pinhole(
        equirect_bgr,
        yaw_deg=args.yaw, pitch_deg=args.pitch, roll_deg=args.roll,
        hfov_deg=args.fov,
        out_w=args.pinhole_width, out_h=args.pinhole_height,
    )
    pinhole_rgb = cv2.cvtColor(pinhole_bgr, cv2.COLOR_BGR2RGB)

    # 6. visualize: 3D scene, the omni camera marker, the equirect, the pinhole frustum + image,
    #    and the pinhole intrinsic.
    rr.log("world/points", rr.Points3D(points, colors=colors, radii=0.005))
    rr.log("world/omni_cam", rr.Points3D(camera_pos.reshape(1, 3),
                                         colors=[[255, 64, 64]], radii=0.05))
    rr.log("equirect", rr.Image(equirect_rgb))

    R = view_rotation(args.yaw, args.pitch, args.roll)
    rr.log("world/pinhole", rr.Transform3D(translation=camera_pos, mat3x3=R))
    rr.log("world/pinhole/image", rr.Pinhole(
        image_from_camera=K, width=args.pinhole_width, height=args.pinhole_height,
        image_plane_distance=0.5,
    ))
    rr.log("world/pinhole/image", rr.Image(pinhole_rgb))


    # save PNGs
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / "omni_equirect.png"), equirect_bgr)
    pin_name = f"omni_pinhole_yaw{args.yaw:+.0f}_pitch{args.pitch:+.0f}_fov{args.fov:.0f}.png"
    cv2.imwrite(str(out_dir / pin_name), pinhole_bgr)
    print(f"wrote {out_dir}/omni_equirect.png and {out_dir}/{pin_name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Omni camera in a 3D point-cloud scene, visualized in rerun.")
    parser.add_argument("--scene-url", default=DEFAULT_SCENE_URL,
                        help="URL of a .ply colored point cloud to use as the scene.")
    parser.add_argument("--cache-dir", default=".cache")
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--equirect-width", type=int, default=1440)
    parser.add_argument("--equirect-height", type=int, default=720)
    parser.add_argument("--splat", type=int, default=2,
                        help="Radius (in pixels) of the disk drawn per 3D point.")
    # pinhole crop knobs (same convention as omni_demo.py)
    parser.add_argument("--yaw", type=float, default=0.0,
                        help="Yaw (a.k.a. θ) in degrees: 0 = +z, +90 = +x.")
    parser.add_argument("--pitch", type=float, default=0.0,
                        help="Pitch (a.k.a. β) in degrees: + tilts up.")
    parser.add_argument("--roll", type=float, default=0.0)
    parser.add_argument("--fov", type=float, default=90.0,
                        help="Horizontal FoV of the pinhole crop (degrees, < 180).")
    parser.add_argument("--pinhole-width", type=int, default=720)
    parser.add_argument("--pinhole-height", type=int, default=720)
    main(parser.parse_args())
