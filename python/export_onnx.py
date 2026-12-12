#!/usr/bin/env python3
"""Mini-Step A: Split-graph ONNX export (PFE + RPN/Head) and PyTorch FP32 parity check.

Exports:
  - build/engines/pfe.onnx       : (P, 64, 10) + (P, 64, 1) -> (P, 64) [dynamic P]
  - build/engines/rpn_head.onnx  : (1, 64, 400, 400) -> (cls, reg, dir_cls)

Verifies both ONNX graphs with `onnx.checker` and compares ONNX Runtime (CUDA) outputs
against PyTorch FP32 on real nuScenes-mini frames with varying pillar counts.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from nuscenes.nuscenes import NuScenes

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from python.pointpillars import (
    PointPillars,
    load_nuscenes_multisweep_points,
    scatter_pillars,
    voxelize_points,
)


def export_models(model: PointPillars, out_dir: Path, opset: int = 17) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pfe_path = out_dir / "pfe.onnx"
    rpn_path = out_dir / "rpn_head.onnx"

    model.cpu().eval()

    # 1. Export PFE with dynamic pillar dimension P.
    dummy_pf = torch.randn(1024, 64, 10, dtype=torch.float32)
    dummy_pm = torch.ones(1024, 64, 1, dtype=torch.float32)
    torch.onnx.export(
        model.pts_voxel_encoder,
        (dummy_pf, dummy_pm),
        str(pfe_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["pillar_feats", "point_mask"],
        output_names=["pillar_out"],
        dynamic_axes={
            "pillar_feats": {0: "num_pillars"},
            "point_mask": {0: "num_pillars"},
            "pillar_out": {0: "num_pillars"},
        },
        dynamo=False,
    )
    onnx.checker.check_model(str(pfe_path))

    # 2. Export RPN + Head with fixed BEV canvas (1, 64, 400, 400).
    dummy_bev = torch.randn(1, 64, 400, 400, dtype=torch.float32)
    torch.onnx.export(
        model.rpn_head,
        (dummy_bev,),
        str(rpn_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["bev_canvas"],
        output_names=["cls_score", "bbox_pred", "dir_cls_pred"],
        dynamo=False,
    )
    onnx.checker.check_model(str(rpn_path))
    return pfe_path, rpn_path


def verify_parity(
    model: PointPillars,
    pfe_path: Path,
    rpn_path: Path,
    dataroot: str,
    version: str,
    sample_indices: list[int],
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Disable TF32 on Ampere+ GPUs during strict FP32 parity verification; otherwise
    # ORT CUDA uses 10-bit TF32 mantissas by default (~5e-3 diff vs IEEE FP32).
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model.to(device).eval()

    providers = [("CUDAExecutionProvider", {"use_tf32": 0}), "CPUExecutionProvider"]
    pfe_sess = ort.InferenceSession(str(pfe_path), providers=providers)
    rpn_sess = ort.InferenceSession(str(rpn_path), providers=providers)
    print(f"ORT PFE providers : {pfe_sess.get_providers()}")
    print(f"ORT RPN providers : {rpn_sess.get_providers()}")
    print(
        "PFE ONNX inputs   :",
        [(i.name, i.shape, i.type) for i in pfe_sess.get_inputs()],
        "->",
        [(o.name, o.shape, o.type) for o in pfe_sess.get_outputs()],
    )
    print(
        "RPN ONNX inputs   :",
        [(i.name, i.shape, i.type) for i in rpn_sess.get_inputs()],
        "->",
        [(o.name, o.shape, o.type) for o in rpn_sess.get_outputs()],
    )

    nusc = NuScenes(version=version, dataroot=dataroot, verbose=False)
    print("\nParity check (PyTorch FP32 vs ONNX Runtime CUDA) on real nuScenes-mini frames:")
    print(
        f"{'sample':>6} {'pillars':>8} | {'PFE max':>10} | "
        f"{'cls max':>10} {'reg max':>10} {'dir max':>10} | {'finite':>6}"
    )
    print("-" * 76)

    for idx in sample_indices:
        sample = nusc.sample[idx]
        pts = load_nuscenes_multisweep_points(nusc, sample, num_sweeps=10)
        pf, pm, cyx = voxelize_points(pts)

        # PyTorch FP32 reference
        with torch.no_grad():
            pt_pfe = model.pts_voxel_encoder(
                torch.from_numpy(pf).to(device), torch.from_numpy(pm).to(device)
            )
            pt_bev = scatter_pillars(pt_pfe, torch.from_numpy(cyx).to(device))
            pt_cls, pt_reg, pt_dir = model.rpn_head(pt_bev)
            pt_pfe_np = pt_pfe.cpu().numpy()
            pt_cls_np = pt_cls.cpu().numpy()
            pt_reg_np = pt_reg.cpu().numpy()
            pt_dir_np = pt_dir.cpu().numpy()

        # ONNX Runtime CUDA (PFE -> scatter -> RPN/Head)
        ort_pfe = pfe_sess.run(None, {"pillar_feats": pf, "point_mask": pm})[0]
        ort_bev = scatter_pillars(
            torch.from_numpy(ort_pfe), torch.from_numpy(cyx)
        ).numpy()
        ort_cls, ort_reg, ort_dir = rpn_sess.run(None, {"bev_canvas": ort_bev})

        pfe_diff = float(np.max(np.abs(pt_pfe_np - ort_pfe)))
        cls_diff = float(np.max(np.abs(pt_cls_np - ort_cls)))
        reg_diff = float(np.max(np.abs(pt_reg_np - ort_reg)))
        dir_diff = float(np.max(np.abs(pt_dir_np - ort_dir)))
        finite = all(np.isfinite(x).all() for x in (ort_pfe, ort_cls, ort_reg, ort_dir))

        print(
            f"{idx:6d} {len(pf):8d} | {pfe_diff:10.3e} | "
            f"{cls_diff:10.3e} {reg_diff:10.3e} {dir_diff:10.3e} | {str(finite):>6}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export PointPillars split ONNX & check parity.")
    parser.add_argument("--weights", type=Path, default=Path("weights/pointpillars_nus.pth"))
    parser.add_argument("--out-dir", type=Path, default=Path("build/engines"))
    parser.add_argument("--dataroot", type=str, default="/home/student/datasets/nuscenes")
    parser.add_argument("--version", type=str, default="v1.0-mini")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    model = PointPillars()
    model.load_mmdet3d_checkpoint(str(args.weights))

    pfe_path, rpn_path = export_models(model, args.out_dir, opset=args.opset)
    print(f"Exported {pfe_path} ({pfe_path.stat().st_size / 1e3:.1f} KB)")
    print(f"Exported {rpn_path} ({rpn_path.stat().st_size / 1e6:.2f} MB)")

    # Sample 0 (1 sweep, ~6.5k pillars) + 4 later 10-sweep frames (~15k-25k pillars).
    verify_parity(model, pfe_path, rpn_path, args.dataroot, args.version, [0, 15, 50, 120, 250])


if __name__ == "__main__":
    main()
