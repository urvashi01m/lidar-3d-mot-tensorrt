#!/usr/bin/env python3
"""Run standalone PyTorch PointPillars on nuScenes-mini and save detection JSON.

Outputs standard nuScenes detection JSON (`build/nuscenes_eval/detections_<split>.json`)
which can be fed directly into `python/run_nuscenes.py --mode detections_json`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.splits import create_splits_scenes

# Allow running as `python python/run_detector.py` from repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from python.pointpillars import (
    PointPillars,
    build_anchors,
    decode_predictions,
    lidar_boxes_to_nuscenes_global,
    load_nuscenes_multisweep_points,
    voxelize_points,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PointPillars on nuScenes-mini.")
    parser.add_argument("--dataroot", type=str, default="/home/student/datasets/nuscenes")
    parser.add_argument("--version", type=str, default="v1.0-mini")
    parser.add_argument("--eval-set", type=str, default="mini_train", choices=["mini_train", "mini_val"])
    parser.add_argument("--weights", type=Path, default=Path("weights/pointpillars_nus.pth"))
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--num-sweeps", type=int, default=10)
    parser.add_argument("--score-thr", type=float, default=0.15)
    parser.add_argument("--nms-thr", type=float, default=0.2)
    args = parser.parse_args()

    if args.output_json is None:
        args.output_json = Path(f"build/nuscenes_eval/detections_{args.eval_set}.json")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PointPillars().to(device).eval()
    model.load_mmdet3d_checkpoint(str(args.weights))

    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    split_scenes = set(create_splits_scenes()[args.eval_set])
    anchors = build_anchors()

    results: Dict[str, List[dict]] = {}
    n_frames = 0
    n_dets = 0
    t_vox = 0.0
    t_gpu = 0.0
    t_post = 0.0

    for scene in nusc.scene:
        if scene["name"] not in split_scenes:
            continue
        tok = scene["first_sample_token"]
        while tok:
            sample = nusc.get("sample", tok)
            pts = load_nuscenes_multisweep_points(nusc, sample, num_sweeps=args.num_sweeps)

            t0 = time.perf_counter()
            pf, pm, cyx = voxelize_points(pts)
            t1 = time.perf_counter()

            with torch.no_grad():
                pf_t = torch.from_numpy(pf).to(device)
                pm_t = torch.from_numpy(pm).to(device)
                cyx_t = torch.from_numpy(cyx).to(device)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                tg0 = time.perf_counter()
                p_feat = model.pts_voxel_encoder(pf_t, pm_t)
                bev = scatter_pillars_gpu(p_feat, cyx_t)
                cls, reg, dcl = model.rpn_head(bev)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                tg1 = time.perf_counter()

            t2 = time.perf_counter()
            boxes, scores, labels = decode_predictions(
                cls.cpu().numpy(),
                reg.cpu().numpy(),
                dcl.cpu().numpy(),
                anchors,
                score_thr=args.score_thr,
                nms_thr=args.nms_thr,
            )
            dets = lidar_boxes_to_nuscenes_global(nusc, sample, boxes, scores, labels)
            t3 = time.perf_counter()

            results[tok] = dets
            n_frames += 1
            n_dets += len(dets)
            t_vox += t1 - t0
            t_gpu += tg1 - tg0
            t_post += t3 - t2
            tok = sample["next"]

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {
            "use_camera": False,
            "use_lidar": True,
            "use_radar": False,
            "use_map": False,
            "use_external": False,
        },
        "results": results,
    }
    with args.output_json.open("w") as f:
        json.dump(payload, f)

    print(
        f"[{args.eval_set}] frames={n_frames} dets={n_dets} ({n_dets/max(n_frames,1):.1f}/fr) | "
        f"mean ms: vox={1000*t_vox/n_frames:.2f}, gpu_net={1000*t_gpu/n_frames:.2f}, "
        f"post={1000*t_post/n_frames:.2f} -> saved {args.output_json}"
    )


def scatter_pillars_gpu(pillar_feats: torch.Tensor, coords_yx: torch.Tensor) -> torch.Tensor:
    from python.pointpillars import scatter_pillars

    return scatter_pillars(pillar_feats, coords_yx)


if __name__ == "__main__":
    main()
