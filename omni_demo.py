import argparse
from pathlib import Path

import cv2
import numpy as np
import rerun as rr


# Order matters: this is the order the rest of the file iterates faces in.
CUBE_FACES = ("+x", "-x", "+y", "-y", "+z", "-z")


def load_frame(video_path: Path, frame_index: int = 0) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_index < 0:
        frame_index = max(0, total + frame_index)  # negative indexing from end
    if total > 0 and frame_index >= total:
        cap.release()
        raise RuntimeError(f"frame_index={frame_index} out of range (video has {total} frames)")
    if frame_index > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"Could not read frame {frame_index} from: {video_path}")
    return frame  # BGR


def _face_directions(face: str, size: int) -> np.ndarray:
    """Return an (size, size, 3) array of unit direction vectors from the cube
    center through each pixel of `face`. Convention: x right, y up, z forward."""
    a = np.linspace(-1.0, 1.0, size, endpoint=False) + 1.0 / size  # pixel centers
    u, v = np.meshgrid(a, a)  # u: column → right, v: row → down
    ones = np.ones_like(u)
    if face == "+x":   x, y, z =  ones, -v, -u
    elif face == "-x": x, y, z = -ones, -v,  u
    elif face == "+y": x, y, z =     u,  ones,  v
    elif face == "-y": x, y, z =     u, -ones, -v
    elif face == "+z": x, y, z =     u, -v,  ones
    elif face == "-z": x, y, z =    -u, -v, -ones
    else:
        raise ValueError(f"unknown face: {face}")
    d = np.stack([x, y, z], axis=-1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    return d


def equirect_to_cubemap(equirect_bgr: np.ndarray, face_size: int) -> dict[str, np.ndarray]:
    """Sample the equirectangular image at the direction of each cube-face pixel."""
    h, w = equirect_bgr.shape[:2]
    faces: dict[str, np.ndarray] = {}
    for face in CUBE_FACES:
        d = _face_directions(face, face_size)
        x, y, z = d[..., 0], d[..., 1], d[..., 2]
        lon = np.arctan2(x, z)          # [-π, π]
        lat = np.arcsin(np.clip(y, -1.0, 1.0))  # [-π/2, π/2]
        map_x = ((lon + np.pi) / (2 * np.pi) * w).astype(np.float32)
        map_y = ((np.pi / 2 - lat) / np.pi * h).astype(np.float32)
        faces[face] = cv2.remap(
            equirect_bgr, map_x, map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_WRAP,
        )
    return faces


def view_rotation(yaw_deg: float, pitch_deg: float, roll_deg: float = 0.0) -> np.ndarray:
    """Camera-to-world rotation. World: x right, y down, z forward.
    yaw=0, pitch=0 looks along +z; +yaw turns right, +pitch tilts up, +roll rolls right."""
    y, p, r = np.deg2rad([yaw_deg, pitch_deg, roll_deg])
    cy, sy = np.cos(y), np.sin(y)
    cp, sp = np.cos(p), np.sin(p)
    cr, sr = np.cos(r), np.sin(r)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, +sp, cp]])
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return Ry @ Rx @ Rz


def equirect_to_pinhole(equirect_bgr: np.ndarray, yaw_deg: float, pitch_deg: float,
                        hfov_deg: float, out_w: int, out_h: int,
                        roll_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Crop a perspective (pinhole) view out of an equirectangular image.
    Returns (image_bgr, K)."""
    h, w = equirect_bgr.shape[:2]
    f = (out_w / 2.0) / np.tan(np.deg2rad(hfov_deg) / 2.0)
    K = np.array([[f, 0.0, out_w / 2.0],
                  [0.0, f, out_h / 2.0],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    j, i = np.meshgrid(np.arange(out_w), np.arange(out_h))
    x_cam = (j + 0.5 - K[0, 2]) / f
    y_cam = -(i + 0.5 - K[1, 2]) / f  # image y goes down, world y up
    z_cam = np.ones_like(x_cam)
    dirs = np.stack([x_cam, y_cam, z_cam], axis=-1)
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    R = view_rotation(yaw_deg, pitch_deg, roll_deg)
    dirs_world = dirs @ R.T  # rotate camera-space rays into world

    x, y, z = dirs_world[..., 0], dirs_world[..., 1], dirs_world[..., 2]
    lon = np.arctan2(x, z)
    lat = np.arcsin(np.clip(y, -1.0, 1.0))
    map_x = ((lon + np.pi) / (2 * np.pi) * w).astype(np.float32)
    map_y = ((np.pi / 2 - lat) / np.pi * h).astype(np.float32)
    pinhole_bgr = cv2.remap(
        equirect_bgr, map_x, map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_WRAP,
    )
    return pinhole_bgr, K


def cube_cross(faces: dict[str, np.ndarray]) -> np.ndarray:
    """Assemble the 6 faces into the classic 4x3 cross layout:
              [+y]
        [-x] [+z] [+x] [-z]
              [-y]
    """
    s = next(iter(faces.values())).shape[0]
    c = faces["+x"].shape[2] if faces["+x"].ndim == 3 else 1
    canvas = np.zeros((3 * s, 4 * s, c), dtype=faces["+x"].dtype)
    canvas[0:s,     s:2*s] = faces["+y"]
    canvas[s:2*s,   0:s]   = faces["-x"]
    canvas[s:2*s,   s:2*s] = faces["+z"]
    canvas[s:2*s,   2*s:3*s] = faces["+x"]
    canvas[s:2*s,   3*s:4*s] = faces["-z"]
    canvas[2*s:3*s, s:2*s] = faces["-y"]
    return canvas


def main(args):
    rr.init("omni_demo", spawn=True)

    # 1. load the requested frame from X4.qt (equirectangular).
    equirect_bgr = load_frame(Path(args.video), args.frame_index)
    rr.set_time("frame", sequence=args.frame_index)
    equirect_rgb = cv2.cvtColor(equirect_bgr, cv2.COLOR_BGR2RGB)
    h, w = equirect_rgb.shape[:2]
    if abs(w / h - 2.0) > 0.05:
        print(f"warning: frame is {w}x{h}, not the 2:1 ratio expected of equirectangular")
    rr.log("equirect", rr.Image(equirect_rgb))

    # 2. convert to cube map.
    face_size = args.face_size or (h // 2)  # default: each face ≈ half the equirect height
    faces_bgr = equirect_to_cubemap(equirect_bgr, face_size)
    faces_rgb = {k: cv2.cvtColor(v, cv2.COLOR_BGR2RGB) for k, v in faces_bgr.items()}
    cross_bgr = cube_cross(faces_bgr)

    for name, img in faces_rgb.items():
        rr.log(f"cubemap/faces/{name}", rr.Image(img))
    rr.log("cubemap/cross", rr.Image(cv2.cvtColor(cross_bgr, cv2.COLOR_BGR2RGB)))

    # 3. extract a pinhole view at (yaw, pitch) with the given FoV.
    pinhole_bgr, K = equirect_to_pinhole(
        equirect_bgr,
        yaw_deg=args.yaw, pitch_deg=args.pitch, roll_deg=args.roll,
        hfov_deg=args.fov,
        out_w=args.pinhole_width, out_h=args.pinhole_height,
    )
    pinhole_rgb = cv2.cvtColor(pinhole_bgr, cv2.COLOR_BGR2RGB)
    R = view_rotation(args.yaw, args.pitch, args.roll)
    rr.log("world/pinhole", rr.Transform3D(mat3x3=R))
    rr.log("world/pinhole", rr.Pinhole(
        image_from_camera=K, width=args.pinhole_width, height=args.pinhole_height,
    ))
    rr.log("world/pinhole/image", rr.Image(pinhole_rgb))

    # 4. save results as PNGs (cv2.imwrite expects BGR, so use the *_bgr buffers).
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"frame{args.frame_index:06d}"
    written = []
    written.append(out_dir / f"{stem}_equirect.png")
    cv2.imwrite(str(written[-1]), equirect_bgr)
    for name, img in faces_bgr.items():
        safe = name.replace("+", "p").replace("-", "n")  # filename-safe
        path = out_dir / f"{stem}_face_{safe}.png"
        cv2.imwrite(str(path), img)
        written.append(path)
    written.append(out_dir / f"{stem}_cross.png")
    cv2.imwrite(str(written[-1]), cross_bgr)
    pin_name = f"{stem}_pinhole_yaw{args.yaw:+.0f}_pitch{args.pitch:+.0f}_fov{args.fov:.0f}.png"
    written.append(out_dir / pin_name)
    cv2.imwrite(str(written[-1]), pinhole_bgr)
    print(f"wrote {len(written)} files to {out_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Equirectangular -> cubemap demo in rerun.")
    parser.add_argument("--video", default="X4.qt", help="Path to the equirectangular video.")
    parser.add_argument("--frame-index", type=int, default=0,
                        help="Index of the frame to load (0-based; negative counts from the end).")
    parser.add_argument("--face-size", type=int, default=0,
                        help="Cube face side length in pixels (0 = equirect_height/2).")
    parser.add_argument("--output-dir", default="output",
                        help="Directory to save PNGs (equirect, 6 faces, cross, pinhole).")
    # pinhole crop: viewing direction + horizontal FoV + output size
    parser.add_argument("--yaw", type=float, default=0.0,
                        help="Yaw of pinhole view in degrees (0 = forward/+z, +90 = right/+x).")
    parser.add_argument("--pitch", type=float, default=0.0,
                        help="Pitch of pinhole view in degrees (+ tilts up).")
    parser.add_argument("--roll", type=float, default=0.0,
                        help="Roll of pinhole view in degrees (+ rolls right).")
    parser.add_argument("--fov", type=float, default=90.0,
                        help="Horizontal FoV of pinhole view in degrees (< 180).")
    parser.add_argument("--pinhole-width", type=int, default=720)
    parser.add_argument("--pinhole-height", type=int, default=720)
    main(parser.parse_args())
