#!/usr/bin/env python3
"""Project tracked 3D boxes onto nuScenes CAM_FRONT images with near-plane clipping.

Reads a nuScenes tracking JSON (e.g. build/nuscenes_eval/tracking_mini_train_detections_json.json)
and renders crisp 3D wireframe boxes colored by track ID + velocity labels onto CAM_FRONT.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from nuscenes.eval.tracking.utils import category_to_tracking_name
from nuscenes.nuscenes import NuScenes
from pyquaternion import Quaternion

BOX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),  # bottom
    (4, 5), (5, 6), (6, 7), (7, 4),  # top
    (0, 4), (1, 5), (2, 6), (3, 7),  # vertical pillars
)


def track_color_bgr(track_id: str) -> Tuple[int, int, int]:
    """Deterministic vivid BGR color per track ID."""
    h = abs(hash(track_id))
    hue = (h * 47) % 180
    hsv = np.uint8([[[hue, 230, 240]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def box_corners_global(box: dict) -> np.ndarray:
    """Return (8, 3) corners in global frame from a nuScenes TrackingBox dict."""
    cx, cy, cz = box["translation"]
    w, l, h = box["size"]  # nuScenes order: [width, length, height]
    R = Quaternion(box["rotation"]).rotation_matrix
    hl, hw, hh = 0.5 * l, 0.5 * w, 0.5 * h
    local = np.array(
        [
            [hl, hw, -hh],
            [-hl, hw, -hh],
            [-hl, -hw, -hh],
            [hl, -hw, -hh],
            [hl, hw, hh],
            [-hl, hw, hh],
            [-hl, -hw, hh],
            [hl, -hw, hh],
        ],
        dtype=np.float64,
    )
    return (local @ R.T) + np.array([cx, cy, cz], dtype=np.float64)


def global_to_cam(pts_glb: np.ndarray, cam_pose: dict, cam_cs: dict) -> np.ndarray:
    """Transform (N, 3) points from global frame -> camera ego -> camera optical frame."""
    t_ego = np.array(cam_pose["translation"], dtype=np.float64)
    R_ego = Quaternion(cam_pose["rotation"]).rotation_matrix
    pts_ego = (pts_glb - t_ego) @ R_ego  # R^T * (p - t)

    t_cam = np.array(cam_cs["translation"], dtype=np.float64)
    R_cam = Quaternion(cam_cs["rotation"]).rotation_matrix
    return (pts_ego - t_cam) @ R_cam


def project_edges_clipped(
    corners_cam: np.ndarray, K: np.ndarray, w: int, h: int, z_min: float = 0.2
) -> Tuple[List[Tuple[int, int, int, int]], bool]:
    """Project 12 edges with near-plane clipping (mirrors cpp/src/projection.cpp)."""
    edges = []
    visible = False
    for i0, i1 in BOX_EDGES:
        p0 = corners_cam[i0].copy()
        p1 = corners_cam[i1].copy()
        in0, in1 = p0[2] >= z_min, p1[2] >= z_min
        if not in0 and not in1:
            continue
        if not in0:
            p0 = p0 + ((z_min - p0[2]) / (p1[2] - p0[2])) * (p1 - p0)
        elif not in1:
            p1 = p1 + ((z_min - p1[2]) / (p0[2] - p1[2])) * (p0 - p1)

        uv0 = K @ p0
        uv0 = uv0[:2] / uv0[2]
        uv1 = K @ p1
        uv1 = uv1[:2] / uv1[2]
        if (0 <= uv0[0] < w and 0 <= uv0[1] < h) or (0 <= uv1[0] < w and 0 <= uv1[1] < h):
            visible = True
        edges.append((int(round(uv0[0])), int(round(uv0[1])), int(round(uv1[0])), int(round(uv1[1]))))
    return edges, visible


def render_scene(
    nusc: NuScenes,
    tracking_results: Dict[str, List[dict]],
    scene_name: str,
    out_dir: Path,
    max_frames: int = 10,
    min_score: float = 0.25,
    show_gt: bool = False,
) -> int:
    scene = next((s for s in nusc.scene if s["name"] == scene_name), None)
    if scene is None:
        raise ValueError(f"Scene not found: {scene_name}")

    out_dir.mkdir(parents=True, exist_ok=True)
    tok = scene["first_sample_token"]
    rendered = 0
    while tok and rendered < max_frames:
        sample = nusc.get("sample", tok)
        cam_sd = nusc.get("sample_data", sample["data"]["CAM_FRONT"])
        cam_cs = nusc.get("calibrated_sensor", cam_sd["calibrated_sensor_token"])
        cam_pose = nusc.get("ego_pose", cam_sd["ego_pose_token"])
        K = np.array(cam_cs["camera_intrinsic"], dtype=np.float64)

        img = cv2.imread(f"{nusc.dataroot}/{cam_sd['filename']}")
        h, w = img.shape[:2]

        # Optional Ground Truth overlay in thin white wireframes (drawn underneath predictions).
        gt_visible = 0
        if show_gt:
            for ann_tok in sample["anns"]:
                ann = nusc.get("sample_annotation", ann_tok)
                if category_to_tracking_name(ann["category_name"]) is None:
                    continue
                gt_box = {
                    "translation": ann["translation"],
                    "size": ann["size"],
                    "rotation": ann["rotation"],
                }
                corners_cam = global_to_cam(box_corners_global(gt_box), cam_pose, cam_cs)
                if float(corners_cam[:, 2].mean()) > 55.0:
                    continue
                edges, vis = project_edges_clipped(corners_cam, K, w, h)
                if vis:
                    gt_visible += 1
                    for u0, v0, u1, v1 in edges:
                        cv2.line(img, (u0, v0), (u1, v1), (255, 255, 255), 1, cv2.LINE_AA)

        # Depth-sort predicted tracks (farthest first) so closer tracks draw on top.
        boxes = [b for b in tracking_results.get(tok, []) if b["tracking_score"] >= min_score]
        draw_items = []
        for b in boxes:
            corners_cam = global_to_cam(box_corners_global(b), cam_pose, cam_cs)
            depth = float(corners_cam[:, 2].mean())
            edges, vis = project_edges_clipped(corners_cam, K, w, h)
            if vis:
                draw_items.append((depth, b, edges, corners_cam))
        draw_items.sort(key=lambda x: -x[0])

        for depth, b, edges, corners_cam in draw_items:
            color = track_color_bgr(b["tracking_id"])
            for u0, v0, u1, v1 in edges:
                cv2.line(img, (u0, v0), (u1, v1), color, 2, cv2.LINE_AA)
            top_v = min(min(v0, v1) for _, v0, _, v1 in edges)
            left_u = min(min(u0, u1) for u0, _, u1, _ in edges)
            vx, vy = b.get("velocity", [0.0, 0.0])
            speed = math.hypot(vx, vy)
            short_id = b["tracking_id"].split("_")[-1]
            label = f"{b['tracking_name']} #{short_id} {speed:.1f}m/s"
            lu = max(4, min(w - 180, left_u))
            tv = max(18, min(h - 8, top_v - 4))
            cv2.putText(img, label, (lu, tv), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, label, (lu, tv), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)

        header = f"velotrack-rt | {scene_name} | frame {rendered:02d} | tracks={len(draw_items)}"
        if show_gt:
            header += f" | GT(white)={gt_visible}"
        cv2.putText(
            img,
            header,
            (16, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.80,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            img,
            header,
            (16, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.80,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        out_path = out_dir / f"{scene_name}_frame_{rendered:03d}.png"
        cv2.imwrite(str(out_path), img)
        rendered += 1
        tok = sample["next"]
    return rendered


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 3D tracked boxes onto CAM_FRONT.")
    parser.add_argument("--dataroot", type=str, default="/home/student/datasets/nuscenes")
    parser.add_argument("--version", type=str, default="v1.0-mini")
    parser.add_argument(
        "--tracking-json",
        type=Path,
        default=Path("build/nuscenes_eval/tracking_mini_train_detections_json.json"),
    )
    parser.add_argument("--scene", type=str, default="scene-0061")
    parser.add_argument("--out-dir", type=Path, default=Path("build/cam_front_vis"))
    parser.add_argument("--max-frames", type=int, default=10)
    parser.add_argument("--show-gt", action="store_true", help="Overlay nuScenes GT boxes in white.")
    args = parser.parse_args()

    with args.tracking_json.open() as f:
        tracking_results = json.load(f)["results"]
    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    n = render_scene(
        nusc, tracking_results, args.scene, args.out_dir, max_frames=args.max_frames, show_gt=args.show_gt
    )
    print(f"Rendered {n} CAM_FRONT frames to {args.out_dir}/ (show_gt={args.show_gt})")


if __name__ == "__main__":
    main()
