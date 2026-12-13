#!/usr/bin/env python3
"""Generate a side-by-side CAM_FRONT + BEV LiDAR tracking demo GIF for README.md.

Left panel : CAM_FRONT image with projected 3D wireframe boxes & track IDs.
Right panel: Bird's-Eye View (BEV) LiDAR point cloud, oriented tracked boxes,
             and Kalman-filtered velocity arrows in matching track-ID colors.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
from nuscenes.nuscenes import NuScenes
from pyquaternion import Quaternion

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from python.render_cam_front import (
    box_corners_global,
    global_to_cam,
    project_edges_clipped,
    track_color_bgr,
)


def render_bev_panel(
    nusc: NuScenes,
    sample: dict,
    boxes: List[dict],
    size_px: int = 375,
    range_m: float = 45.0,
) -> np.ndarray:
    """Render BEV LiDAR + tracked boxes + velocity arrows in the ego frame (+X up, +Y left)."""
    canvas = np.full((size_px, size_px, 3), (18, 20, 24), dtype=np.uint8)
    cx = size_px // 2
    cy = size_px // 2
    scale = (size_px * 0.5) / range_m

    def ego_to_px(x_fwd: float, y_left: float) -> tuple[int, int]:
        u = int(round(cx - y_left * scale))
        v = int(round(cy - x_fwd * scale))
        return u, v

    # Subtle range rings (15 m, 30 m, 45 m)
    for r_m in (15, 30, 45):
        r_px = int(round(r_m * scale))
        cv2.circle(canvas, (cx, cy), r_px, (42, 46, 54), 1, cv2.LINE_AA)
        cv2.putText(
            canvas, f"{r_m}m", (cx + 4, cy - r_px + 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.34, (90, 96, 108), 1, cv2.LINE_AA,
        )

    # Load keyframe LIDAR_TOP points and transform to ego frame.
    sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
    cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    pose = nusc.get("ego_pose", sd["ego_pose_token"])

    raw = np.fromfile(f"{nusc.dataroot}/{sd['filename']}", dtype=np.float32).reshape(-1, 5)
    R_l2e = Quaternion(cs["rotation"]).rotation_matrix
    t_l2e = np.array(cs["translation"], dtype=np.float64)
    pts_ego = (raw[:, :3].astype(np.float64) @ R_l2e.T) + t_l2e

    in_r = (np.abs(pts_ego[:, 0]) < range_m) & (np.abs(pts_ego[:, 1]) < range_m)
    pts_ego = pts_ego[in_r]
    us = np.round(cx - pts_ego[:, 1] * scale).astype(np.int32)
    vs = np.round(cy - pts_ego[:, 0] * scale).astype(np.int32)
    valid = (us >= 0) & (us < size_px) & (vs >= 0) & (vs < size_px)
    canvas[vs[valid], us[valid]] = (115, 122, 132)

    # Draw ego vehicle marker at center.
    ego_pts = np.array(
        [ego_to_px(2.2, 0.9), ego_to_px(-2.2, 0.9), ego_to_px(-2.2, -0.9), ego_to_px(2.2, -0.9)],
        dtype=np.int32,
    )
    cv2.fillPoly(canvas, [ego_pts], (235, 235, 235))

    # Transform tracked boxes from global -> ego frame and draw oriented rectangles + velocity arrows.
    t_ego = np.array(pose["translation"], dtype=np.float64)
    R_ego = Quaternion(pose["rotation"]).rotation_matrix  # ego -> global

    for b in boxes:
        corners_glb = box_corners_global(b)[:4]  # bottom 4 corners
        corners_ego = (corners_glb - t_ego) @ R_ego
        poly = np.array([ego_to_px(p[0], p[1]) for p in corners_ego], dtype=np.int32)
        color = track_color_bgr(b["tracking_id"])
        cv2.polylines(canvas, [poly], True, color, 2, cv2.LINE_AA)

        # Velocity arrow (scaled 0.5 s ahead so fast cars show clear vectors).
        vx_g, vy_g = b.get("velocity", [0.0, 0.0])
        if math.hypot(vx_g, vy_g) > 0.4:
            center_glb = np.array(b["translation"], dtype=np.float64)
            c_ego = (center_glb - t_ego) @ R_ego
            v_ego = np.array([vx_g, vy_g, 0.0], dtype=np.float64) @ R_ego
            p0 = ego_to_px(c_ego[0], c_ego[1])
            p1 = ego_to_px(c_ego[0] + 0.5 * v_ego[0], c_ego[1] + 0.5 * v_ego[1])
            cv2.arrowedLine(canvas, p0, p1, color, 2, cv2.LINE_AA, tipLength=0.3)

    cv2.putText(
        canvas, "BEV LiDAR + Tracks + Vel", (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 235, 235), 1, cv2.LINE_AA,
    )
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Build side-by-side CAM_FRONT + BEV demo GIF.")
    parser.add_argument("--dataroot", type=str, default="/home/student/datasets/nuscenes")
    parser.add_argument("--version", type=str, default="v1.0-mini")
    parser.add_argument(
        "--tracking-json",
        type=Path,
        default=Path("build/nuscenes_eval/tracking_mini_train_detections_json.json"),
    )
    parser.add_argument("--scene", type=str, default="scene-0061")
    parser.add_argument("--out-gif", type=Path, default=Path("docs/demo_scene0061.gif"))
    parser.add_argument("--fps", type=int, default=4)
    parser.add_argument("--min-score", type=float, default=0.25)
    parser.add_argument("--panel-h", type=int, default=375)
    args = parser.parse_args()

    with args.tracking_json.open() as f:
        tracking_results: Dict[str, List[dict]] = json.load(f)["results"]

    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    scene = next((s for s in nusc.scene if s["name"] == args.scene), None)
    if scene is None:
        raise ValueError(f"Scene not found: {args.scene}")

    args.out_gif.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        tok = scene["first_sample_token"]
        frame_idx = 0
        while tok:
            sample = nusc.get("sample", tok)
            cam_sd = nusc.get("sample_data", sample["data"]["CAM_FRONT"])
            cam_cs = nusc.get("calibrated_sensor", cam_sd["calibrated_sensor_token"])
            cam_pose = nusc.get("ego_pose", cam_sd["ego_pose_token"])
            K = np.array(cam_cs["camera_intrinsic"], dtype=np.float64)

            img = cv2.imread(f"{nusc.dataroot}/{cam_sd['filename']}")
            h, w = img.shape[:2]

            boxes = [b for b in tracking_results.get(tok, []) if b["tracking_score"] >= args.min_score]
            draw_items = []
            for b in boxes:
                corners_cam = global_to_cam(box_corners_global(b), cam_pose, cam_cs)
                depth = float(corners_cam[:, 2].mean())
                edges, vis = project_edges_clipped(corners_cam, K, w, h)
                if vis:
                    draw_items.append((depth, b, edges))
            draw_items.sort(key=lambda x: -x[0])

            for _, b, edges in draw_items:
                color = track_color_bgr(b["tracking_id"])
                for u0, v0, u1, v1 in edges:
                    cv2.line(img, (u0, v0), (u1, v1), color, 3, cv2.LINE_AA)
                top_v = min(min(v0, v1) for _, v0, _, v1 in edges)
                left_u = min(min(u0, u1) for u0, _, u1, _ in edges)
                vx, vy = b.get("velocity", [0.0, 0.0])
                speed = math.hypot(vx, vy)
                short_id = b["tracking_id"].split("_")[-1]
                label = f"{b['tracking_name']} #{short_id} {speed:.1f}m/s"
                lu = max(6, min(w - 220, left_u))
                tv = max(24, min(h - 10, top_v - 6))
                cv2.putText(img, label, (lu, tv), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(img, label, (lu, tv), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2, cv2.LINE_AA)

            # Resize CAM_FRONT to match panel_h (16:9 -> ~667 x 375).
            cam_w = int(round(args.panel_h * (w / h)))
            cam_small = cv2.resize(img, (cam_w, args.panel_h), interpolation=cv2.INTER_AREA)
            cv2.putText(
                cam_small,
                f"velotrack-rt | {args.scene} | frame {frame_idx:02d} | CAM_FRONT",
                (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 0, 0),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                cam_small,
                f"velotrack-rt | {args.scene} | frame {frame_idx:02d} | CAM_FRONT",
                (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            bev = render_bev_panel(nusc, sample, boxes, size_px=args.panel_h, range_m=45.0)
            combined = np.concatenate([cam_small, bev], axis=1)
            cv2.imwrite(str(tmp / f"frame_{frame_idx:04d}.png"), combined)

            frame_idx += 1
            tok = sample["next"]

        # Two-pass ffmpeg palettegen for crisp, compact GitHub-friendly GIF.
        palette = tmp / "palette.png"
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-framerate", str(args.fps),
                "-i", str(tmp / "frame_%04d.png"),
                "-vf", "palettegen=max_colors=128:stats_mode=diff",
                str(palette),
            ],
            check=True,
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-framerate", str(args.fps),
                "-i", str(tmp / "frame_%04d.png"),
                "-i", str(palette),
                "-lavfi", "paletteuse=dither=bayer:bayer_scale=3",
                str(args.out_gif),
            ],
            check=True,
        )

    size_mb = args.out_gif.stat().st_size / (1024.0 * 1024.0)
    print(f"Wrote {args.out_gif} ({frame_idx} frames @ {args.fps} fps, {size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
