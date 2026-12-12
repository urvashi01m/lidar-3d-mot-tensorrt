#!/usr/bin/env python3
"""Offline nuScenes tracking runner & evaluator for velotrack-rt.

Bridges nuScenes (v1.0-mini) to the pure-C++ `velotrack_track_csv` binary and
evaluates the resulting tracks with the official `nuscenes-devkit` TrackingEval
(AMOTA, AMOTP, IDS, MOTA, etc.).

Modes:
  - gt_clean:        Exact GT boxes (oracle sanity check for coordinate/format bugs).
  - gt_noisy:        Synthetic detector (Gaussian pose/size noise, missed detections,
                     false positives, and 180-deg heading flips).
  - detections_json: Real detector outputs in standard nuScenes detection JSON format.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from pyquaternion import Quaternion

from nuscenes.eval.common.config import config_factory
from nuscenes.eval.tracking.evaluate import TrackingEval
from nuscenes.eval.tracking.utils import category_to_tracking_name
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.splits import create_splits_scenes

TRACKING_CLASSES = [
    "bicycle",
    "bus",
    "car",
    "motorcycle",
    "pedestrian",
    "trailer",
    "truck",
]
CLASS_TO_ID = {name: i for i, name in enumerate(TRACKING_CLASSES)}


def quat_to_yaw(q_wxyz: List[float]) -> float:
    """Extract yaw (rotation around +z, radians) from nuScenes [w, x, y, z] quaternion."""
    return float(Quaternion(q_wxyz).yaw_pitch_roll[0])


def yaw_to_quat(yaw: float) -> List[float]:
    """Convert yaw (radians about +z) to nuScenes [w, x, y, z] quaternion."""
    return [float(v) for v in Quaternion(axis=[0.0, 0.0, 1.0], angle=yaw).elements]


def get_ego_xy(nusc: NuScenes, sample: dict) -> Tuple[float, float]:
    sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
    pose = nusc.get("ego_pose", sd["ego_pose_token"])
    return float(pose["translation"][0]), float(pose["translation"][1])


def extract_gt_detections(
    nusc: NuScenes,
    sample: dict,
    noisy: bool,
    rng: np.random.Generator,
    args: argparse.Namespace,
) -> List[Tuple[float, float, float, float, float, float, float, float, int]]:
    """Return detections as (x, y, z, l, w, h, yaw, score, class_id) in global frame."""
    dets = []
    ego_x, ego_y = get_ego_xy(nusc, sample)
    cfg = config_factory("tracking_nips_2019")

    for ann_token in sample["anns"]:
        ann = nusc.get("sample_annotation", ann_token)
        tname = category_to_tracking_name(ann["category_name"])
        if tname is None:
            continue
        # Match official eval distance filter so synthetic FPs/drops are comparable.
        x, y, z = [float(v) for v in ann["translation"]]
        if math.hypot(x - ego_x, y - ego_y) > cfg.class_range[tname]:
            continue
        # nuScenes size is [width, length, height]; BBox3D is (length, width, height).
        w, l, h = [float(v) for v in ann["size"]]
        yaw = quat_to_yaw(ann["rotation"])
        cls_id = CLASS_TO_ID[tname]
        score = 1.0

        if noisy:
            if rng.random() < args.drop_prob:
                continue
            x += float(rng.normal(0.0, args.pos_std))
            y += float(rng.normal(0.0, args.pos_std))
            z += float(rng.normal(0.0, args.pos_std * 0.5))
            l = max(0.2, l + float(rng.normal(0.0, args.size_std)))
            w = max(0.2, w + float(rng.normal(0.0, args.size_std)))
            h = max(0.2, h + float(rng.normal(0.0, args.size_std)))
            yaw += float(rng.normal(0.0, args.yaw_std))
            if rng.random() < args.flip_prob:
                yaw += math.pi
            score = float(np.clip(rng.normal(0.85, 0.1), 0.1, 1.0))

        dets.append((x, y, z, l, w, h, yaw, score, cls_id))

    if noisy and args.fp_per_frame > 0:
        n_fp = int(rng.poisson(args.fp_per_frame))
        for _ in range(n_fp):
            r = float(rng.uniform(5.0, 40.0))
            theta = float(rng.uniform(-math.pi, math.pi))
            cls_id = int(rng.integers(0, len(TRACKING_CLASSES)))
            score = float(rng.uniform(0.15, 0.65))
            dets.append(
                (
                    ego_x + r * math.cos(theta),
                    ego_y + r * math.sin(theta),
                    0.8,
                    4.2,
                    1.8,
                    1.5,
                    float(rng.uniform(-math.pi, math.pi)),
                    score,
                    cls_id,
                )
            )
    return dets


def extract_json_detections(
    det_results: Dict[str, List[dict]], sample_token: str
) -> List[Tuple[float, float, float, float, float, float, float, float, int]]:
    """Convert nuScenes detection JSON entries for one sample to tracker tuples."""
    dets = []
    for box in det_results.get(sample_token, []):
        name = box.get("detection_name")
        if name not in CLASS_TO_ID:
            continue
        x, y, z = [float(v) for v in box["translation"]]
        w, l, h = [float(v) for v in box["size"]]
        yaw = quat_to_yaw(box["rotation"])
        score = float(box["detection_score"])
        dets.append((x, y, z, l, w, h, yaw, score, CLASS_TO_ID[name]))
    return dets


def run_cpp_tracker(
    tracker_bin: Path,
    frames: List[Tuple[int, int, List[tuple]]],
    args: argparse.Namespace,
) -> Dict[int, List[dict]]:
    """Invoke velotrack_track_csv on one scene and parse its CSV output."""
    lines = []
    for frame_idx, timestamp_us, dets in frames:
        lines.append(f"F,{frame_idx},{timestamp_us}")
        for x, y, z, l, w, h, yaw, score, cls_id in dets:
            lines.append(
                f"D,{x:.4f},{y:.4f},{z:.4f},{l:.4f},{w:.4f},{h:.4f},{yaw:.6f},{score:.4f},{cls_id}"
            )
    payload = "\n".join(lines) + "\n"

    cmd = [
        str(tracker_bin),
        "-",
        "-",
        str(args.min_hits),
        str(args.max_age),
        str(args.giou_gate),
        str(args.min_birth_score),
    ]
    proc = subprocess.run(cmd, input=payload, text=True, capture_output=True, check=True)

    tracks_by_frame: Dict[int, List[dict]] = {}
    reader = csv.DictReader(proc.stdout.splitlines())
    for row in reader:
        fidx = int(row["frame_idx"])
        tracks_by_frame.setdefault(fidx, []).append(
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
    return tracks_by_frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Run velotrack-rt on nuScenes and evaluate.")
    parser.add_argument("--dataroot", type=str, default="/home/student/datasets/nuscenes")
    parser.add_argument("--version", type=str, default="v1.0-mini")
    parser.add_argument("--eval-set", type=str, default="mini_train", choices=["mini_train", "mini_val"])
    parser.add_argument("--tracker-bin", type=Path, default=Path("build/velotrack_track_csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("build/nuscenes_eval"))
    parser.add_argument("--mode", type=str, default="gt_noisy", choices=["gt_clean", "gt_noisy", "detections_json"])
    parser.add_argument("--detections-json", type=Path, default=None)
    # Tracker parameters
    parser.add_argument("--min-hits", type=int, default=2)
    parser.add_argument("--max-age", type=int, default=3)
    parser.add_argument("--giou-gate", type=float, default=-0.5)
    parser.add_argument("--min-birth-score", type=float, default=0.0)
    # Synthetic noise parameters (only used in gt_noisy mode)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pos-std", type=float, default=0.25)
    parser.add_argument("--yaw-std", type=float, default=0.10)
    parser.add_argument("--size-std", type=float, default=0.10)
    parser.add_argument("--drop-prob", type=float, default=0.10)
    parser.add_argument("--fp-per-frame", type=float, default=2.0)
    parser.add_argument("--flip-prob", type=float, default=0.05)
    args = parser.parse_args()

    if not args.tracker_bin.is_file():
        raise FileNotFoundError(f"Tracker binary not found: {args.tracker_bin} (build C++ first)")

    det_results = None
    if args.mode == "detections_json":
        if args.detections_json is None:
            raise ValueError("--detections-json is required when --mode detections_json")
        with args.detections_json.open() as f:
            det_results = json.load(f)["results"]

    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    split_scenes = set(create_splits_scenes()[args.eval_set])
    rng = np.random.default_rng(args.seed)

    results: Dict[str, List[dict]] = {}
    total_frames = 0
    total_dets = 0
    total_tracks = 0

    for scene in nusc.scene:
        if scene["name"] not in split_scenes:
            continue

        sample_tokens: List[str] = []
        frames: List[Tuple[int, int, List[tuple]]] = []
        tok = scene["first_sample_token"]
        fidx = 0
        while tok:
            sample = nusc.get("sample", tok)
            if args.mode == "detections_json":
                dets = extract_json_detections(det_results, tok)
            else:
                dets = extract_gt_detections(nusc, sample, noisy=(args.mode == "gt_noisy"), rng=rng, args=args)
            sample_tokens.append(tok)
            frames.append((fidx, int(sample["timestamp"]), dets))
            total_dets += len(dets)
            tok = sample["next"]
            fidx += 1

        total_frames += len(frames)
        tracks_by_frame = run_cpp_tracker(args.tracker_bin, frames, args)

        for idx, tok in enumerate(sample_tokens):
            entries = []
            for t in tracks_by_frame.get(idx, []):
                entries.append(
                    {
                        "sample_token": tok,
                        "translation": [t["x"], t["y"], t["z"]],
                        # Swap back from (l, w, h) to nuScenes [w, l, h].
                        "size": [t["w"], t["l"], t["h"]],
                        "rotation": yaw_to_quat(t["yaw"]),
                        "velocity": [t["vx"], t["vy"]],
                        "tracking_id": f"{scene['name']}_{t['track_id']}",
                        "tracking_name": TRACKING_CLASSES[t["class_id"]],
                        "tracking_score": t["score"],
                    }
                )
            results[tok] = entries
            total_tracks += len(entries)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_path = args.output_dir / f"tracking_{args.eval_set}_{args.mode}.json"
    submission = {
        "meta": {
            "use_camera": False,
            "use_lidar": True,
            "use_radar": False,
            "use_map": False,
            "use_external": False,
        },
        "results": results,
    }
    with result_path.open("w") as f:
        json.dump(submission, f)

    print(
        f"[{args.eval_set} | {args.mode}] scenes={len(split_scenes)} "
        f"frames={total_frames} dets={total_dets} reported_tracks={total_tracks}"
    )

    eval_out = args.output_dir / f"eval_{args.eval_set}_{args.mode}"
    eval_out.mkdir(parents=True, exist_ok=True)
    cfg = config_factory("tracking_nips_2019")
    evaluator = TrackingEval(
        config=cfg,
        result_path=str(result_path),
        eval_set=args.eval_set,
        output_dir=str(eval_out),
        nusc_version=args.version,
        nusc_dataroot=args.dataroot,
        verbose=False,
    )
    summary = evaluator.main(render_curves=False)

    print(
        f"  AMOTA = {summary['amota']:.4f} | "
        f"AMOTP = {summary['amotp']:.4f} m | "
        f"MOTA = {summary['mota']:.4f} | "
        f"IDS = {int(summary['ids'])} | "
        f"FRAG = {int(summary['frag'])} | "
        f"RECALL = {summary['recall']:.4f}"
    )
    print("  Per-class AMOTA:", {k: round(v, 4) for k, v in summary["label_metrics"]["amota"].items()})


if __name__ == "__main__":
    main()
