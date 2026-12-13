#!/usr/bin/env python3
"""Stress-test velotrack-rt (PointPillars TRT FP16 + C++ Tracker) on nuScenes-mini.

Quantifies AMOTA / AMOTP / MOTA / IDS degradation under:
  1. LiDAR extrinsic rotation miscalibration (0.5 deg, 1.0 deg, 2.0 deg yaw/pitch/roll)
  2. Temporal sweep reduction (10 -> 5 -> 1 sweeps)
  3. Random point dropout (50% of LiDAR returns dropped)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from nuscenes.eval.common.config import config_factory
from nuscenes.eval.tracking.evaluate import TrackingEval
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.splits import create_splits_scenes

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from python.build_trt_engines import TrtRunnerV3
from python.pointpillars import (
    build_anchors,
    decode_predictions,
    lidar_boxes_to_nuscenes_global,
    load_nuscenes_multisweep_points,
    scatter_pillars,
    voxelize_points,
)
from python.run_nuscenes import CLASS_TO_ID, TRACKING_CLASSES, quat_to_yaw, yaw_to_quat


def euler_rotation_matrix(deg: float) -> np.ndarray:
    """Small 3D rotation matrix Rz(yaw) @ Ry(pitch) @ Rx(roll) with angle `deg` on yaw and 0.5*deg on roll/pitch."""
    rz = math.radians(deg)
    ry = math.radians(0.5 * deg)
    rx = math.radians(0.5 * deg)
    cz, sz = math.cos(rz), math.sin(rz)
    cy, sy = math.cos(ry), math.sin(ry)
    cx, sx = math.cos(rx), math.sin(rx)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    return Rz @ Ry @ Rx


def run_cpp_tracker(tracker_bin: Path, frames: List[Tuple[int, int, List[tuple]]], min_birth_score: float = 0.25):
    lines = []
    for fidx, ts, dets in frames:
        lines.append(f"F,{fidx},{ts}")
        for x, y, z, l, w, h, yaw, score, cls_id in dets:
            lines.append(f"D,{x:.4f},{y:.4f},{z:.4f},{l:.4f},{w:.4f},{h:.4f},{yaw:.6f},{score:.4f},{cls_id}")
    cmd = [str(tracker_bin), "-", "-", "2", "3", "-0.5", str(min_birth_score)]
    proc = subprocess.run(cmd, input="\n".join(lines) + "\n", text=True, capture_output=True, check=True)
    out: Dict[int, List[dict]] = {}
    for row in csv.DictReader(proc.stdout.splitlines()):
        out.setdefault(int(row["frame_idx"]), []).append(
            {
                "track_id": int(row["track_id"]),
                "x": float(row["x"]),
                "y": float(row["y"]),
                "z": float(row["z"]),
                "l": float(row["l"]),
                "w": float(row["w"]),
                "h": float(row["h"]),
                "yaw": float(row["yaw"]),
                "vx": float(row["vx"]),
                "vy": float(row["vy"]),
                "score": float(row["score"]),
                "class_id": int(row["class_id"]),
            }
        )
    return out


def eval_scenario(
    name: str,
    nusc: NuScenes,
    split_scenes: set,
    pfe_trt: TrtRunnerV3,
    rpn_trt: TrtRunnerV3,
    anchors: np.ndarray,
    tracker_bin: Path,
    eval_set: str,
    out_dir: Path,
    num_sweeps: int = 10,
    rot_deg: float = 0.0,
    drop_ratio: float = 0.0,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    R_err = euler_rotation_matrix(rot_deg) if rot_deg != 0.0 else None

    results: Dict[str, List[dict]] = {}
    for scene in nusc.scene:
        if scene["name"] not in split_scenes:
            continue
        sample_tokens = []
        frames = []
        tok = scene["first_sample_token"]
        fidx = 0
        while tok:
            sample = nusc.get("sample", tok)
            pts = load_nuscenes_multisweep_points(nusc, sample, num_sweeps=num_sweeps)

            if drop_ratio > 0.0 and len(pts) > 0:
                keep = rng.random(len(pts)) >= drop_ratio
                pts = pts[keep]
            if R_err is not None and len(pts) > 0:
                pts = pts.copy()
                pts[:, :3] = pts[:, :3] @ R_err.T

            pf, pm, cyx = voxelize_points(pts)
            pf_t = torch.from_numpy(pf).cuda()
            pm_t = torch.from_numpy(pm).cuda()
            cyx_t = torch.from_numpy(cyx).cuda()

            p_out = pfe_trt.run({"pillar_feats": pf_t, "point_mask": pm_t})["pillar_out"]
            bev = scatter_pillars(p_out, cyx_t)
            outs = rpn_trt.run({"bev_canvas": bev})

            boxes, scores, labels = decode_predictions(
                outs["cls_score"].cpu().numpy(),
                outs["bbox_pred"].cpu().numpy(),
                outs["dir_cls_pred"].cpu().numpy(),
                anchors,
                score_thr=0.15,
                nms_thr=0.2,
            )
            glb_dets = lidar_boxes_to_nuscenes_global(nusc, sample, boxes, scores, labels)

            trk_dets = []
            for d in glb_dets:
                dn = d["detection_name"]
                if dn not in CLASS_TO_ID:
                    continue
                x, y, z = d["translation"]
                w, l, h = d["size"]
                trk_dets.append((x, y, z, l, w, h, quat_to_yaw(d["rotation"]), d["detection_score"], CLASS_TO_ID[dn]))

            sample_tokens.append(tok)
            frames.append((fidx, int(sample["timestamp"]), trk_dets))
            tok = sample["next"]
            fidx += 1

        tracks_by_frame = run_cpp_tracker(tracker_bin, frames)
        for idx, tok in enumerate(sample_tokens):
            results[tok] = [
                {
                    "sample_token": tok,
                    "translation": [t["x"], t["y"], t["z"]],
                    "size": [t["w"], t["l"], t["h"]],
                    "rotation": yaw_to_quat(t["yaw"]),
                    "velocity": [t["vx"], t["vy"]],
                    "tracking_id": f"{scene['name']}_{t['track_id']}",
                    "tracking_name": TRACKING_CLASSES[t["class_id"]],
                    "tracking_score": t["score"],
                }
                for t in tracks_by_frame.get(idx, [])
            ]

    scen_dir = out_dir / name
    scen_dir.mkdir(parents=True, exist_ok=True)
    res_path = scen_dir / "tracking.json"
    with res_path.open("w") as f:
        json.dump(
            {
                "meta": {
                    "use_camera": False,
                    "use_lidar": True,
                    "use_radar": False,
                    "use_map": False,
                    "use_external": False,
                },
                "results": results,
            },
            f,
        )

    evaluator = TrackingEval(
        config=config_factory("tracking_nips_2019"),
        result_path=str(res_path),
        eval_set=eval_set,
        output_dir=str(scen_dir),
        nusc_version=nusc.version,
        nusc_dataroot=nusc.dataroot,
        verbose=False,
    )
    s = evaluator.main(render_curves=False)
    row = {
        "scenario": name,
        "amota": float(s["amota"]),
        "amotp": float(s["amotp"]),
        "mota": float(s["mota"]),
        "ids": int(s["ids"]),
        "recall": float(s["recall"]),
        "car_amota": float(s["label_metrics"]["amota"]["car"]),
    }
    print(
        f"  {name:<22} | AMOTA={row['amota']:.4f} | AMOTP={row['amotp']:.3f}m | "
        f"MOTA={row['mota']:.4f} | IDS={row['ids']:3d} | car={row['car_amota']:.4f}"
    )
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Run velotrack-rt stress tests on nuScenes-mini.")
    parser.add_argument("--dataroot", type=str, default="/home/student/datasets/nuscenes")
    parser.add_argument("--version", type=str, default="v1.0-mini")
    parser.add_argument("--eval-set", type=str, default="mini_train", choices=["mini_train", "mini_val"])
    parser.add_argument("--engine-dir", type=Path, default=Path("build/engines"))
    parser.add_argument("--tracker-bin", type=Path, default=Path("build/velotrack_track_csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("build/stress_test"))
    args = parser.parse_args()

    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    split_scenes = set(create_splits_scenes()[args.eval_set])
    pfe_trt = TrtRunnerV3(args.engine_dir / "pfe_fp16.engine")
    rpn_trt = TrtRunnerV3(args.engine_dir / "rpn_head_fp16.engine")
    anchors = build_anchors()

    scenarios = [
        ("baseline_10sweeps", dict(num_sweeps=10, rot_deg=0.0, drop_ratio=0.0)),
        ("extrinsic_rot_0.5deg", dict(num_sweeps=10, rot_deg=0.5, drop_ratio=0.0)),
        ("extrinsic_rot_1.0deg", dict(num_sweeps=10, rot_deg=1.0, drop_ratio=0.0)),
        ("extrinsic_rot_2.0deg", dict(num_sweeps=10, rot_deg=2.0, drop_ratio=0.0)),
        ("sweeps_5", dict(num_sweeps=5, rot_deg=0.0, drop_ratio=0.0)),
        ("sweeps_1", dict(num_sweeps=1, rot_deg=0.0, drop_ratio=0.0)),
        ("point_drop_50pct", dict(num_sweeps=10, rot_deg=0.0, drop_ratio=0.5)),
    ]

    print(f"Stress testing on {args.eval_set} ({len(split_scenes)} scenes) with TensorRT FP16 + C++ Tracker:")
    rows = []
    for name, kwargs in scenarios:
        rows.append(
            eval_scenario(
                name, nusc, split_scenes, pfe_trt, rpn_trt, anchors,
                args.tracker_bin, args.eval_set, args.out_dir, **kwargs
            )
        )

    summary_path = args.out_dir / f"summary_{args.eval_set}.json"
    with summary_path.open("w") as f:
        json.dump(rows, f, indent=2)
    print(f"Saved summary -> {summary_path}")


if __name__ == "__main__":
    main()
