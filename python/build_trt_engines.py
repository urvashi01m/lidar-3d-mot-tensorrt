#!/usr/bin/env python3
"""Mini-Step B: Build FP16 TensorRT engines and verify numerical & detection parity.

TensorRT 11 removed legacy weak-typing `BuilderFlag.FP16` in favor of strongly-typed
networks where layer precision is determined by the ONNX graph dtypes. We export
FP16-compute ONNX graphs (FP32 I/O boundaries, FP16 weights & compute inside) and
build strongly-typed TensorRT engines:
  - build/engines/pfe_fp16.engine       : dynamic P in [1, 16000, 40000]
  - build/engines/rpn_head_fp16.engine  : fixed (1, 64, 400, 400)

Verifies FP16 outputs against PyTorch FP32 on 5 real nuScenes-mini frames using the
modern TensorRT v3 execution API (`set_tensor_address` + `execute_async_v3`).
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import tensorrt as trt
import torch
import torch.nn as nn
from nuscenes.nuscenes import NuScenes

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from python.pointpillars import (
    PointPillars,
    build_anchors,
    decode_predictions,
    load_nuscenes_multisweep_points,
    scatter_pillars,
    voxelize_points,
)


class HalfComputeWrapper(nn.Module):
    """Wraps a module so internal weights/compute are FP16 while I/O stays FP32."""

    def __init__(self, mod: nn.Module) -> None:
        super().__init__()
        self.mod = copy.deepcopy(mod).half().eval()

    def forward(self, *xs: torch.Tensor):
        outs = self.mod(*[x.half() for x in xs])
        if isinstance(outs, tuple):
            return tuple(o.float() for o in outs)
        return outs.float()


def export_fp16_onnx(model: PointPillars, out_dir: Path, opset: int = 17) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pfe_onnx = out_dir / "pfe_fp16.onnx"
    rpn_onnx = out_dir / "rpn_head_fp16.onnx"

    pfe_half = HalfComputeWrapper(model.pts_voxel_encoder.cpu()).cuda().eval()
    rpn_half = HalfComputeWrapper(model.rpn_head.cpu()).cuda().eval()

    dummy_pf = torch.randn(1024, 64, 10, dtype=torch.float32, device="cuda")
    dummy_pm = torch.ones(1024, 64, 1, dtype=torch.float32, device="cuda")
    torch.onnx.export(
        pfe_half,
        (dummy_pf, dummy_pm),
        str(pfe_onnx),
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

    dummy_bev = torch.randn(1, 64, 400, 400, dtype=torch.float32, device="cuda")
    torch.onnx.export(
        rpn_half,
        (dummy_bev,),
        str(rpn_onnx),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["bev_canvas"],
        output_names=["cls_score", "bbox_pred", "dir_cls_pred"],
        dynamo=False,
    )
    return pfe_onnx, rpn_onnx


def build_engine(
    onnx_path: Path,
    engine_path: Path,
    dynamic_profiles: Optional[Dict[str, Tuple[tuple, tuple, tuple]]] = None,
    workspace_gb: int = 2,
) -> float:
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)

    if not parser.parse_from_file(str(onnx_path)):
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(f"ONNX parse failed for {onnx_path}:\n" + "\n".join(errs))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb * (1 << 30))

    if dynamic_profiles:
        profile = builder.create_optimization_profile()
        for name, (mn, opt, mx) in dynamic_profiles.items():
            profile.set_shape(name, mn, opt, mx)
        config.add_optimization_profile(profile)

    t0 = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    dt = time.perf_counter() - t0
    if serialized is None:
        raise RuntimeError(f"TensorRT build failed for {onnx_path}")

    engine_path.parent.mkdir(parents=True, exist_ok=True)
    with engine_path.open("wb") as f:
        f.write(bytes(serialized))
    return dt


class TrtRunnerV3:
    """Minimal TensorRT v3 runner using PyTorch CUDA tensors for zero-copy buffers."""

    def __init__(self, engine_path: Path) -> None:
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        with engine_path.open("rb") as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize {engine_path}")
        self.context = self.engine.create_execution_context()

    def run(self, inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        stream = torch.cuda.current_stream()
        for name, tensor in inputs.items():
            if not tensor.is_contiguous():
                tensor = tensor.contiguous()
                inputs[name] = tensor
            self.context.set_input_shape(name, tuple(tensor.shape))
            self.context.set_tensor_address(name, int(tensor.data_ptr()))

        outputs: Dict[str, torch.Tensor] = {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                shape = tuple(self.context.get_tensor_shape(name))
                dtype = _trt_to_torch_dtype(self.engine.get_tensor_dtype(name))
                out = torch.empty(shape, dtype=dtype, device="cuda")
                self.context.set_tensor_address(name, int(out.data_ptr()))
                outputs[name] = out

        ok = self.context.execute_async_v3(int(stream.cuda_stream))
        if not ok:
            raise RuntimeError("TensorRT execute_async_v3 returned False")
        stream.synchronize()
        return outputs


def _trt_to_torch_dtype(dt: trt.DataType) -> torch.dtype:
    if dt == trt.DataType.FLOAT:
        return torch.float32
    if dt == trt.DataType.HALF:
        return torch.float16
    if dt == trt.DataType.INT32:
        return torch.int32
    raise ValueError(f"Unsupported TRT dtype: {dt}")


def verify_fp16_parity(
    model: PointPillars,
    pfe_engine: Path,
    rpn_engine: Path,
    dataroot: str,
    version: str,
    sample_indices: list[int],
) -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model.cuda().eval()

    pfe_trt = TrtRunnerV3(pfe_engine)
    rpn_trt = TrtRunnerV3(rpn_engine)
    anchors = build_anchors()
    nusc = NuScenes(version=version, dataroot=dataroot, verbose=False)

    print("\nPrecision check (PyTorch FP32 vs TensorRT FP16) on real nuScenes-mini frames:")
    print(
        f"{'sample':>6} {'pillars':>7} | {'PFE max/mean':>19} | "
        f"{'cls max/mean':>19} | {'reg max':>9} {'dir max':>9} | "
        f"{'dets(32/16)':>11} {'box_err':>8} | {'ok':>4}"
    )
    print("-" * 106)

    for idx in sample_indices:
        sample = nusc.sample[idx]
        pts = load_nuscenes_multisweep_points(nusc, sample, num_sweeps=10)
        pf, pm, cyx = voxelize_points(pts)

        pf_t = torch.from_numpy(pf).cuda()
        pm_t = torch.from_numpy(pm).cuda()
        cyx_t = torch.from_numpy(cyx).cuda()

        with torch.no_grad():
            pt_pfe = model.pts_voxel_encoder(pf_t, pm_t)
            pt_bev = scatter_pillars(pt_pfe, cyx_t)
            pt_cls, pt_reg, pt_dir = model.rpn_head(pt_bev)

        trt_pfe = pfe_trt.run({"pillar_feats": pf_t, "point_mask": pm_t})["pillar_out"]
        trt_bev = scatter_pillars(trt_pfe, cyx_t)
        trt_outs = rpn_trt.run({"bev_canvas": trt_bev})
        trt_cls = trt_outs["cls_score"]
        trt_reg = trt_outs["bbox_pred"]
        trt_dir = trt_outs["dir_cls_pred"]

        d_pfe = (pt_pfe - trt_pfe).abs()
        d_cls = (pt_cls - trt_cls).abs()
        d_reg = (pt_reg - trt_reg).abs()
        d_dir = (pt_dir - trt_dir).abs()
        finite = all(torch.isfinite(t).all().item() for t in (trt_pfe, trt_cls, trt_reg, trt_dir))

        b32, _, _ = decode_predictions(
            pt_cls.cpu().numpy(), pt_reg.cpu().numpy(), pt_dir.cpu().numpy(), anchors, score_thr=0.3
        )
        b16, _, _ = decode_predictions(
            trt_cls.cpu().numpy(), trt_reg.cpu().numpy(), trt_dir.cpu().numpy(), anchors, score_thr=0.3
        )
        if len(b32) > 0 and len(b16) > 0:
            dists = np.hypot(
                b32[:, None, 0] - b16[None, :, 0], b32[:, None, 1] - b16[None, :, 1]
            ).min(axis=1)
            box_err = f"{dists.mean() * 100:.2f}cm"
        else:
            box_err = "n/a"

        print(
            f"{idx:6d} {len(pf):7d} | "
            f"{d_pfe.max().item():8.2e}/{d_pfe.mean().item():8.2e} | "
            f"{d_cls.max().item():8.2e}/{d_cls.mean().item():8.2e} | "
            f"{d_reg.max().item():9.2e} {d_dir.max().item():9.2e} | "
            f"{len(b32):5d}/{len(b16):<5d} {box_err:>8} | {str(finite):>4}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build PointPillars FP16 TensorRT engines & verify.")
    parser.add_argument("--weights", type=Path, default=Path("weights/pointpillars_nus.pth"))
    parser.add_argument("--engine-dir", type=Path, default=Path("build/engines"))
    parser.add_argument("--dataroot", type=str, default="/home/student/datasets/nuscenes")
    parser.add_argument("--version", type=str, default="v1.0-mini")
    parser.add_argument("--skip-build", action="store_true", help="Reuse existing .engine files.")
    args = parser.parse_args()

    model = PointPillars()
    model.load_mmdet3d_checkpoint(str(args.weights))

    pfe_eng = args.engine_dir / "pfe_fp16.engine"
    rpn_eng = args.engine_dir / "rpn_head_fp16.engine"

    print(f"GPU: {torch.cuda.get_device_name(0)} | TensorRT: {trt.__version__}")
    if not args.skip_build:
        pfe_onnx, rpn_onnx = export_fp16_onnx(model, args.engine_dir)
        print(
            f"Exported FP16 ONNX: {pfe_onnx.name} ({pfe_onnx.stat().st_size / 1e3:.1f} KB), "
            f"{rpn_onnx.name} ({rpn_onnx.stat().st_size / 1e6:.2f} MB)"
        )
        dt1 = build_engine(
            pfe_onnx,
            pfe_eng,
            dynamic_profiles={
                "pillar_feats": ((1, 64, 10), (16000, 64, 10), (40000, 64, 10)),
                "point_mask": ((1, 64, 1), (16000, 64, 1), (40000, 64, 1)),
            },
        )
        print(f"Built {pfe_eng} ({pfe_eng.stat().st_size / 1e3:.1f} KB) in {dt1:.1f}s")

        dt2 = build_engine(rpn_onnx, rpn_eng)
        print(f"Built {rpn_eng} ({rpn_eng.stat().st_size / 1e6:.2f} MB) in {dt2:.1f}s")

    verify_fp16_parity(model, pfe_eng, rpn_eng, args.dataroot, args.version, [0, 15, 50, 120, 250])


if __name__ == "__main__":
    main()
