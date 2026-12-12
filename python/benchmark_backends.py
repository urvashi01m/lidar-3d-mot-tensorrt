#!/usr/bin/env python3
"""Mini-Step C (Part 1): Fair per-stage latency & peak VRAM benchmark on nuScenes-mini.

Compares three GPU backends on the exact same 30 real 10-sweep nuScenes-mini frames:
  1. PyTorch FP32      (torch.backends TF32 disabled for true FP32 baseline)
  2. ONNX Runtime CUDA (with GPU IO-Binding so PFE->Scatter->RPN stays on GPU)
  3. TensorRT FP16     (strongly-typed TRT 11.5, non-default CUDA stream, pre-allocated buffers)

Each backend runs in its own clean subprocess so Peak VRAM reflects that backend's
actual GPU memory footprint rather than a shared CUDA context.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from nuscenes.nuscenes import NuScenes

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from python.pointpillars import (
    MAX_PILLARS,
    PointPillars,
    load_nuscenes_multisweep_points,
    scatter_pillars,
    voxelize_points,
)


def load_frames(dataroot: str, version: str, start: int, count: int) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    nusc = NuScenes(version=version, dataroot=dataroot, verbose=False)
    frames = []
    for i in range(start, min(start + count, len(nusc.sample))):
        pts = load_nuscenes_multisweep_points(nusc, nusc.sample[i], num_sweeps=10)
        frames.append(voxelize_points(pts))
    return frames


def gpu_used_mb() -> float:
    free_b, total_b = torch.cuda.mem_get_info()
    return (total_b - free_b) / (1024.0 * 1024.0)


def bench_pytorch(frames, weights: Path, warmup: int) -> dict:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    base_vram = gpu_used_mb()

    model = PointPillars().cuda().eval()
    model.load_mmdet3d_checkpoint(str(weights))
    stream = torch.cuda.Stream()

    # Pre-stage frames on GPU to measure pure GPU pipeline latency.
    gpu_frames = [
        (torch.from_numpy(pf).cuda(), torch.from_numpy(pm).cuda(), torch.from_numpy(cyx).cuda())
        for pf, pm, cyx in frames
    ]

    e0, e1, e2, e3 = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    t_pfe, t_scat, t_rpn, t_tot = [], [], [], []
    peak_vram = gpu_used_mb()

    with torch.no_grad(), torch.cuda.stream(stream):
        for step in range(warmup + len(gpu_frames)):
            pf, pm, cyx = gpu_frames[step % len(gpu_frames)]
            e0.record(stream)
            p_feat = model.pts_voxel_encoder(pf, pm)
            e1.record(stream)
            bev = scatter_pillars(p_feat, cyx)
            e2.record(stream)
            _ = model.rpn_head(bev)
            e3.record(stream)
            stream.synchronize()
            peak_vram = max(peak_vram, gpu_used_mb())
            if step >= warmup:
                t_pfe.append(e0.elapsed_time(e1))
                t_scat.append(e1.elapsed_time(e2))
                t_rpn.append(e2.elapsed_time(e3))
                t_tot.append(e0.elapsed_time(e3))

    return _summarize("PyTorch FP32", t_pfe, t_scat, t_rpn, t_tot, peak_vram - base_vram)


def bench_onnxruntime(frames, engine_dir: Path, warmup: int) -> dict:
    import onnxruntime as ort

    base_vram = gpu_used_mb()
    providers = [("CUDAExecutionProvider", {"use_tf32": 0})]
    pfe_sess = ort.InferenceSession(str(engine_dir / "pfe.onnx"), providers=providers)
    rpn_sess = ort.InferenceSession(str(engine_dir / "rpn_head.onnx"), providers=providers)

    gpu_frames = [
        (torch.from_numpy(pf).cuda(), torch.from_numpy(pm).cuda(), torch.from_numpy(cyx).cuda())
        for pf, pm, cyx in frames
    ]
    # Pre-allocated GPU output buffers for zero-copy IO binding.
    pfe_out_buf = torch.empty((MAX_PILLARS, 64), dtype=torch.float32, device="cuda")
    cls_buf = torch.empty((1, 140, 200, 200), dtype=torch.float32, device="cuda")
    reg_buf = torch.empty((1, 126, 200, 200), dtype=torch.float32, device="cuda")
    dir_buf = torch.empty((1, 28, 200, 200), dtype=torch.float32, device="cuda")

    e0, e1, e2, e3 = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    t_pfe, t_scat, t_rpn, t_tot = [], [], [], []
    peak_vram = gpu_used_mb()

    for step in range(warmup + len(gpu_frames)):
        pf, pm, cyx = gpu_frames[step % len(gpu_frames)]
        p_cnt = pf.shape[0]
        pfe_out = pfe_out_buf[:p_cnt]

        pfe_io = pfe_sess.io_binding()
        pfe_io.bind_input("pillar_feats", "cuda", 0, np.float32, tuple(pf.shape), int(pf.data_ptr()))
        pfe_io.bind_input("point_mask", "cuda", 0, np.float32, tuple(pm.shape), int(pm.data_ptr()))
        pfe_io.bind_output("pillar_out", "cuda", 0, np.float32, tuple(pfe_out.shape), int(pfe_out.data_ptr()))

        torch.cuda.synchronize()
        e0.record()
        pfe_sess.run_with_iobinding(pfe_io)
        e1.record()
        bev = scatter_pillars(pfe_out, cyx).contiguous()
        e2.record()

        rpn_io = rpn_sess.io_binding()
        rpn_io.bind_input("bev_canvas", "cuda", 0, np.float32, tuple(bev.shape), int(bev.data_ptr()))
        rpn_io.bind_output("cls_score", "cuda", 0, np.float32, tuple(cls_buf.shape), int(cls_buf.data_ptr()))
        rpn_io.bind_output("bbox_pred", "cuda", 0, np.float32, tuple(reg_buf.shape), int(reg_buf.data_ptr()))
        rpn_io.bind_output("dir_cls_pred", "cuda", 0, np.float32, tuple(dir_buf.shape), int(dir_buf.data_ptr()))
        rpn_sess.run_with_iobinding(rpn_io)
        e3.record()
        torch.cuda.synchronize()

        peak_vram = max(peak_vram, gpu_used_mb())
        if step >= warmup:
            t_pfe.append(e0.elapsed_time(e1))
            t_scat.append(e1.elapsed_time(e2))
            t_rpn.append(e2.elapsed_time(e3))
            t_tot.append(e0.elapsed_time(e3))

    return _summarize("ONNX Runtime FP32 (CUDA)", t_pfe, t_scat, t_rpn, t_tot, peak_vram - base_vram)


def bench_tensorrt(frames, engine_dir: Path, warmup: int) -> dict:
    import tensorrt as trt

    base_vram = gpu_used_mb()
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)

    with (engine_dir / "pfe_fp16.engine").open("rb") as f:
        pfe_eng = runtime.deserialize_cuda_engine(f.read())
    with (engine_dir / "rpn_head_fp16.engine").open("rb") as f:
        rpn_eng = runtime.deserialize_cuda_engine(f.read())

    pfe_ctx = pfe_eng.create_execution_context()
    rpn_ctx = rpn_eng.create_execution_context()
    stream = torch.cuda.Stream()

    gpu_frames = [
        (torch.from_numpy(pf).cuda(), torch.from_numpy(pm).cuda(), torch.from_numpy(cyx).cuda())
        for pf, pm, cyx in frames
    ]
    # Pre-allocated reusable GPU buffers (zero per-frame mallocs, matching C++).
    pfe_out_buf = torch.empty((MAX_PILLARS, 64), dtype=torch.float32, device="cuda")
    cls_buf = torch.empty((1, 140, 200, 200), dtype=torch.float32, device="cuda")
    reg_buf = torch.empty((1, 126, 200, 200), dtype=torch.float32, device="cuda")
    dir_buf = torch.empty((1, 28, 200, 200), dtype=torch.float32, device="cuda")

    rpn_ctx.set_tensor_address("cls_score", int(cls_buf.data_ptr()))
    rpn_ctx.set_tensor_address("bbox_pred", int(reg_buf.data_ptr()))
    rpn_ctx.set_tensor_address("dir_cls_pred", int(dir_buf.data_ptr()))

    e0, e1, e2, e3 = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    t_pfe, t_scat, t_rpn, t_tot = [], [], [], []
    peak_vram = gpu_used_mb()

    with torch.cuda.stream(stream):
        s_ptr = int(stream.cuda_stream)
        for step in range(warmup + len(gpu_frames)):
            pf, pm, cyx = gpu_frames[step % len(gpu_frames)]
            p_cnt = pf.shape[0]
            pfe_out = pfe_out_buf[:p_cnt]

            pfe_ctx.set_input_shape("pillar_feats", tuple(pf.shape))
            pfe_ctx.set_input_shape("point_mask", tuple(pm.shape))
            pfe_ctx.set_tensor_address("pillar_feats", int(pf.data_ptr()))
            pfe_ctx.set_tensor_address("point_mask", int(pm.data_ptr()))
            pfe_ctx.set_tensor_address("pillar_out", int(pfe_out.data_ptr()))

            e0.record(stream)
            assert pfe_ctx.execute_async_v3(s_ptr)
            e1.record(stream)
            bev = scatter_pillars(pfe_out, cyx).contiguous()
            e2.record(stream)
            rpn_ctx.set_tensor_address("bev_canvas", int(bev.data_ptr()))
            assert rpn_ctx.execute_async_v3(s_ptr)
            e3.record(stream)
            stream.synchronize()

            peak_vram = max(peak_vram, gpu_used_mb())
            if step >= warmup:
                t_pfe.append(e0.elapsed_time(e1))
                t_scat.append(e1.elapsed_time(e2))
                t_rpn.append(e2.elapsed_time(e3))
                t_tot.append(e0.elapsed_time(e3))

    return _summarize("TensorRT FP16 (v3)", t_pfe, t_scat, t_rpn, t_tot, peak_vram - base_vram)


def _summarize(name: str, pfe, scat, rpn, tot, vram_mb: float) -> dict:
    mean_tot = float(np.mean(tot))
    return {
        "backend": name,
        "pfe_ms": float(np.mean(pfe)),
        "scatter_ms": float(np.mean(scat)),
        "rpn_ms": float(np.mean(rpn)),
        "total_mean_ms": mean_tot,
        "total_p50_ms": float(np.percentile(tot, 50)),
        "total_p95_ms": float(np.percentile(tot, 95)),
        "fps": 1000.0 / mean_tot if mean_tot > 0 else 0.0,
        "peak_vram_mb": max(0.0, float(vram_mb)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark PointPillars backends on nuScenes-mini.")
    parser.add_argument("--backend", choices=["all", "pytorch", "onnxruntime", "tensorrt"], default="all")
    parser.add_argument("--dataroot", type=str, default="/home/student/datasets/nuscenes")
    parser.add_argument("--version", type=str, default="v1.0-mini")
    parser.add_argument("--weights", type=Path, default=Path("weights/pointpillars_nus.pth"))
    parser.add_argument("--engine-dir", type=Path, default=Path("build/engines"))
    parser.add_argument("--start-sample", type=int, default=10)
    parser.add_argument("--num-frames", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args()

    if args.backend == "all":
        print(f"GPU: {torch.cuda.get_device_name(0)} | Frames: {args.num_frames} (10-sweep nuScenes-mini) | Warmup: {args.warmup}")
        rows = []
        for b in ("pytorch", "onnxruntime", "tensorrt"):
            cmd = [
                sys.executable,
                __file__,
                "--backend", b,
                "--dataroot", args.dataroot,
                "--version", args.version,
                "--weights", str(args.weights),
                "--engine-dir", str(args.engine_dir),
                "--start-sample", str(args.start_sample),
                "--num-frames", str(args.num_frames),
                "--warmup", str(args.warmup),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
            # Last JSON line from subprocess
            json_line = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")][-1]
            rows.append(json.loads(json_line))

        print(
            f"\n{'Backend':<25} | {'PFE':>7} {'Scatter':>8} {'RPN/Hd':>8} | "
            f"{'Mean':>7} {'p50':>7} {'p95':>7} | {'FPS':>7} | {'VRAM':>8}"
        )
        print("-" * 105)
        base_ms = rows[0]["total_mean_ms"]
        for r in rows:
            spd = base_ms / r["total_mean_ms"]
            print(
                f"{r['backend']:<25} | {r['pfe_ms']:6.2f}m {r['scatter_ms']:7.2f}m {r['rpn_ms']:7.2f}m | "
                f"{r['total_mean_ms']:6.2f}m {r['total_p50_ms']:6.2f}m {r['total_p95_ms']:6.2f}m | "
                f"{r['fps']:7.1f} | {r['peak_vram_mb']:6.0f}MB  ({spd:.2f}x)"
            )
        return

    frames = load_frames(args.dataroot, args.version, args.start_sample, args.num_frames)
    if args.backend == "pytorch":
        res = bench_pytorch(frames, args.weights, args.warmup)
    elif args.backend == "onnxruntime":
        res = bench_onnxruntime(frames, args.engine_dir, args.warmup)
    else:
        res = bench_tensorrt(frames, args.engine_dir, args.warmup)
    res["mean_pillars"] = float(np.mean([len(f[0]) for f in frames]))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
