#!/usr/bin/env python3
"""Standalone PyTorch PointPillars matching MMDetection3D's nuScenes checkpoint.

Split into two ONNX/TensorRT-friendly sub-graphs with the BEV scatter kept outside:
  1. PointPillarsPFE      : (P, 64, 10) + (P, 64, 1) -> (P, 64)
  2. scatter_pillars()    : (P, 64) + (P, 2) -> (1, 64, 400, 400)  [outside TRT]
  3. PointPillarsRPNHead  : (1, 64, 400, 400) -> (cls, reg, dir_cls)

Zero mmcv/mmdet3d/spconv dependencies: loads official OpenMMLab weights directly
with `strict=True`.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pyquaternion import Quaternion
from shapely.geometry import Polygon

# Exact nuScenes PointPillars config (hv_pointpillars_secfpn_sbn-all_4x8_2x_nus-3d).
POINT_CLOUD_RANGE = (-50.0, -50.0, -5.0, 50.0, 50.0, 3.0)
VOXEL_SIZE = (0.25, 0.25, 8.0)
GRID_SIZE = (400, 400)  # (W_x, H_y)
MAX_POINTS_PER_PILLAR = 64
MAX_PILLARS = 40000

CLASS_NAMES = [
    "car",
    "truck",
    "trailer",
    "bus",
    "construction_vehicle",
    "bicycle",
    "motorcycle",
    "pedestrian",
    "traffic_cone",
    "barrier",
]

ANCHOR_RANGES = [
    [-49.6, -49.6, -1.80032795, 49.6, 49.6, -1.80032795],
    [-49.6, -49.6, -1.74440365, 49.6, 49.6, -1.74440365],
    [-49.6, -49.6, -1.68526504, 49.6, 49.6, -1.68526504],
    [-49.6, -49.6, -1.67339111, 49.6, 49.6, -1.67339111],
    [-49.6, -49.6, -1.61785072, 49.6, 49.6, -1.61785072],
    [-49.6, -49.6, -1.80984986, 49.6, 49.6, -1.80984986],
    [-49.6, -49.6, -1.76396500, 49.6, 49.6, -1.76396500],
]
# MMDet3D v1.0.0 LiDARInstance3DBoxes anchor sizes: (dx, dy, dz) = (length, width, height)
ANCHOR_SIZES = [
    [4.60718145, 1.95017717, 1.72270761],
    [6.73778078, 2.45609390, 2.73004906],
    [12.01320693, 2.87427237, 3.81509561],
    [1.68452161, 0.60058911, 1.27192197],
    [0.72564370, 0.66344886, 1.75748069],
    [0.40359262, 0.39694519, 1.06232151],
    [0.48578221, 2.49008838, 0.98297065],
]
ANCHOR_ROTATIONS = [0.0, 1.57]
DIR_OFFSET = -0.7854  # -pi / 4


class VFELayer(nn.Module):
    """Single PointPillars VFE layer: Linear -> BN1d -> ReLU -> optional max-concat."""

    def __init__(self, in_channels: int, out_channels: int, return_point_feats: bool):
        super().__init__()
        self.return_point_feats = return_point_feats
        self.linear = nn.Linear(in_channels, out_channels, bias=False)
        self.norm = nn.BatchNorm1d(out_channels, eps=1e-3, momentum=0.01)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: (P, N, C_in), mask: (P, N, 1) with 1.0 for valid points, 0.0 for padding
        p, n, _ = x.shape
        x = self.linear(x)
        x = self.norm(x.transpose(1, 2).contiguous()).transpose(1, 2).contiguous()
        x = F.relu(x)
        # Mask padded points before max-pooling so negative/zero padding never wins.
        x = x * mask
        pooled = x.max(dim=1, keepdim=True)[0]  # (P, 1, C_out)
        if self.return_point_feats:
            tiled = pooled.expand(-1, n, -1)
            return torch.cat([x, tiled], dim=-1) * mask
        return pooled.squeeze(1)  # (P, C_out)


class PointPillarsPFE(nn.Module):
    """Sub-graph 1: Pillar Feature Encoder (exportable to pfe.onnx)."""

    def __init__(self) -> None:
        super().__init__()
        self.vfe_layers = nn.ModuleList(
            [
                VFELayer(10, 64, return_point_feats=True),
                VFELayer(128, 64, return_point_feats=False),
            ]
        )

    def forward(self, pillar_feats: torch.Tensor, point_mask: torch.Tensor) -> torch.Tensor:
        x = self.vfe_layers[0](pillar_feats, point_mask)
        return self.vfe_layers[1](x, point_mask)


def _make_second_block(in_c: int, out_c: int, num_layers: int, stride: int) -> nn.Sequential:
    layers: List[nn.Module] = [
        nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(out_c, eps=1e-3, momentum=0.01),
        nn.ReLU(inplace=True),
    ]
    for _ in range(num_layers):
        layers.extend(
            [
                nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(out_c, eps=1e-3, momentum=0.01),
                nn.ReLU(inplace=True),
            ]
        )
    return nn.Sequential(*layers)


class SECOND(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                _make_second_block(64, 64, num_layers=3, stride=2),
                _make_second_block(64, 128, num_layers=5, stride=2),
                _make_second_block(128, 256, num_layers=5, stride=2),
            ]
        )

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        outs = []
        for blk in self.blocks:
            x = blk(x)
            outs.append(x)
        return outs


class SECONDFPN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.deblocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.ConvTranspose2d(64, 128, kernel_size=1, stride=1, bias=False),
                    nn.BatchNorm2d(128, eps=1e-3, momentum=0.01),
                    nn.ReLU(inplace=True),
                ),
                nn.Sequential(
                    nn.ConvTranspose2d(128, 128, kernel_size=2, stride=2, bias=False),
                    nn.BatchNorm2d(128, eps=1e-3, momentum=0.01),
                    nn.ReLU(inplace=True),
                ),
                nn.Sequential(
                    nn.ConvTranspose2d(256, 128, kernel_size=4, stride=4, bias=False),
                    nn.BatchNorm2d(128, eps=1e-3, momentum=0.01),
                    nn.ReLU(inplace=True),
                ),
            ]
        )

    def forward(self, xs: List[torch.Tensor]) -> torch.Tensor:
        return torch.cat([deb(x) for deb, x in zip(self.deblocks, xs)], dim=1)


class Anchor3DHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv_cls = nn.Conv2d(384, 140, kernel_size=1)
        self.conv_reg = nn.Conv2d(384, 126, kernel_size=1)
        self.conv_dir_cls = nn.Conv2d(384, 28, kernel_size=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.conv_cls(x), self.conv_reg(x), self.conv_dir_cls(x)


class PointPillarsRPNHead(nn.Module):
    """Sub-graph 2: 2D SECOND backbone + SECONDFPN + Anchor3DHead (exportable to rpn_head.onnx)."""

    def __init__(self) -> None:
        super().__init__()
        self.pts_backbone = SECOND()
        self.pts_neck = SECONDFPN()
        self.pts_bbox_head = Anchor3DHead()

    def forward(self, bev_canvas: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feats = self.pts_backbone(bev_canvas)
        neck_out = self.pts_neck(feats)
        return self.pts_bbox_head(neck_out)


class PointPillars(nn.Module):
    """Full PointPillars model wrapping the two split sub-graphs."""

    def __init__(self) -> None:
        super().__init__()
        self.pts_voxel_encoder = PointPillarsPFE()
        self.rpn_head = PointPillarsRPNHead()

    def load_mmdet3d_checkpoint(self, ckpt_path: str) -> None:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ckpt["state_dict"]
        pfe_sd = {k[len("pts_voxel_encoder."):]: v for k, v in sd.items() if k.startswith("pts_voxel_encoder.")}
        rpn_sd = {k: v for k, v in sd.items() if not k.startswith("pts_voxel_encoder.")}
        self.pts_voxel_encoder.load_state_dict(pfe_sd, strict=True)
        self.rpn_head.load_state_dict(rpn_sd, strict=True)


def scatter_pillars(
    pillar_feats: torch.Tensor, coords_yx: torch.Tensor, grid_h: int = 400, grid_w: int = 400
) -> torch.Tensor:
    """Scatter (P, C) pillar features onto (1, C, H, W) BEV canvas."""
    c = pillar_feats.shape[1]
    canvas = pillar_feats.new_zeros((c, grid_h * grid_w))
    flat_idx = coords_yx[:, 0].long() * grid_w + coords_yx[:, 1].long()
    canvas[:, flat_idx] = pillar_feats.t()
    return canvas.view(1, c, grid_h, grid_w)


def voxelize_points(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert (N, 4) [x, y, z, dt] points into PointPillars PFE inputs.

    Returns:
      pillar_feats: (P, 64, 10) float32
      point_mask:   (P, 64, 1)  float32
      coords_yx:    (P, 2)      int32   (row=y_idx, col=x_idx)
    """
    x_min, y_min, z_min, x_max, y_max, z_max = POINT_CLOUD_RANGE
    vx, vy, _ = VOXEL_SIZE
    gw, gh = GRID_SIZE

    in_range = (
        (points[:, 0] >= x_min)
        & (points[:, 0] < x_max)
        & (points[:, 1] >= y_min)
        & (points[:, 1] < y_max)
        & (points[:, 2] >= z_min)
        & (points[:, 2] < z_max)
    )
    pts = points[in_range]
    if len(pts) == 0:
        return (
            np.zeros((1, MAX_POINTS_PER_PILLAR, 10), dtype=np.float32),
            np.zeros((1, MAX_POINTS_PER_PILLAR, 1), dtype=np.float32),
            np.zeros((1, 2), dtype=np.int32),
        )

    ix = np.floor((pts[:, 0] - x_min) / vx).astype(np.int32)
    iy = np.floor((pts[:, 1] - y_min) / vy).astype(np.int32)
    pillar_keys = iy * gw + ix

    # Group points by pillar using a single argsort (vectorized, fast).
    order = np.argsort(pillar_keys, kind="stable")
    pts = pts[order]
    keys_sorted = pillar_keys[order]
    ix_sorted = ix[order]
    iy_sorted = iy[order]

    uniq_keys, start_idx, counts = np.unique(keys_sorted, return_index=True, return_counts=True)
    num_pillars = min(len(uniq_keys), MAX_PILLARS)
    start_idx = start_idx[:num_pillars]
    counts = np.minimum(counts[:num_pillars], MAX_POINTS_PER_PILLAR)

    raw = np.zeros((num_pillars, MAX_POINTS_PER_PILLAR, 4), dtype=np.float32)
    mask = np.zeros((num_pillars, MAX_POINTS_PER_PILLAR, 1), dtype=np.float32)
    coords_yx = np.stack([iy_sorted[start_idx], ix_sorted[start_idx]], axis=1).astype(np.int32)

    for p_i in range(num_pillars):
        s = start_idx[p_i]
        c = counts[p_i]
        raw[p_i, :c, :] = pts[s : s + c]
        mask[p_i, :c, 0] = 1.0

    # Cluster center (mean of valid points in each pillar).
    denom = np.maximum(counts[:, None, None].astype(np.float32), 1.0)
    cluster_mean = raw[:, :, :3].sum(axis=1, keepdims=True) / denom
    f_cluster = (raw[:, :, :3] - cluster_mean) * mask

    # Pillar geometric center.
    xc = (coords_yx[:, 1].astype(np.float32) + 0.5) * vx + x_min
    yc = (coords_yx[:, 0].astype(np.float32) + 0.5) * vy + y_min
    zc = (z_min + z_max) * 0.5
    f_center = np.stack(
        [
            raw[:, :, 0] - xc[:, None],
            raw[:, :, 1] - yc[:, None],
            raw[:, :, 2] - zc,
        ],
        axis=-1,
    ) * mask

    pillar_feats = np.concatenate([raw, f_cluster, f_center], axis=-1).astype(np.float32)
    return pillar_feats, mask, coords_yx


def load_nuscenes_multisweep_points(nusc, sample: dict, num_sweeps: int = 10) -> np.ndarray:
    """Load keyframe + up to (num_sweeps - 1) past LIDAR_TOP sweeps in keyframe LiDAR frame.

    Returns (N, 4) float32: [x, y, z, dt_sec].
    """
    sd_token = sample["data"]["LIDAR_TOP"]
    ref_sd = nusc.get("sample_data", sd_token)
    ref_cs = nusc.get("calibrated_sensor", ref_sd["calibrated_sensor_token"])
    ref_pose = nusc.get("ego_pose", ref_sd["ego_pose_token"])
    ref_ts = ref_sd["timestamp"]

    # Transform matrix: global -> ref_ego -> ref_lidar
    def rt_inv(trans, rot):
        m = np.eye(4, dtype=np.float64)
        r = Quaternion(rot).rotation_matrix.T
        m[:3, :3] = r
        m[:3, 3] = -r @ np.array(trans, dtype=np.float64)
        return m

    def rt_fwd(trans, rot):
        m = np.eye(4, dtype=np.float64)
        m[:3, :3] = Quaternion(rot).rotation_matrix
        m[:3, 3] = np.array(trans, dtype=np.float64)
        return m

    global_to_ref_lidar = rt_inv(ref_cs["translation"], ref_cs["rotation"]) @ rt_inv(
        ref_pose["translation"], ref_pose["rotation"]
    )

    all_pts = []
    cur_sd = ref_sd
    for sweep_idx in range(num_sweeps):
        pcd_path = f"{nusc.dataroot}/{cur_sd['filename']}"
        raw = np.fromfile(pcd_path, dtype=np.float32).reshape(-1, 5)
        xyz = raw[:, :3].astype(np.float64)

        # Filter close-to-ego noise points (standard nuScenes radius > 1.0 m) for sweeps.
        if sweep_idx > 0:
            cur_cs = nusc.get("calibrated_sensor", cur_sd["calibrated_sensor_token"])
            cur_pose = nusc.get("ego_pose", cur_sd["ego_pose_token"])
            cur_to_ref = global_to_ref_lidar @ rt_fwd(
                cur_pose["translation"], cur_pose["rotation"]
            ) @ rt_fwd(cur_cs["translation"], cur_cs["rotation"])
            xyz = (xyz @ cur_to_ref[:3, :3].T) + cur_to_ref[:3, 3]

        dt = np.full((len(xyz), 1), (ref_ts - cur_sd["timestamp"]) * 1e-6, dtype=np.float32)
        all_pts.append(np.concatenate([xyz.astype(np.float32), dt], axis=1))

        if not cur_sd["prev"]:
            break
        cur_sd = nusc.get("sample_data", cur_sd["prev"])

    return np.concatenate(all_pts, axis=0)


def build_anchors(feat_h: int = 200, feat_w: int = 200) -> np.ndarray:
    """Generate the exact (200, 200, 14, 7) AlignedAnchor3DRangeGenerator anchor grid."""
    anchor_sets = []
    for rng, sz in zip(ANCHOR_RANGES, ANCHOR_SIZES):
        xs = np.linspace(rng[0], rng[3], feat_w + 1)[:-1] + (rng[3] - rng[0]) / (2 * feat_w)
        ys = np.linspace(rng[1], rng[4], feat_h + 1)[:-1] + (rng[4] - rng[1]) / (2 * feat_h)
        # Grid order in MMDet3D AlignedAnchor3DRangeGenerator: (y, x, z, rot)
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        for rot in ANCHOR_ROTATIONS:
            a = np.zeros((feat_h, feat_w, 7), dtype=np.float32)
            a[:, :, 0] = xx
            a[:, :, 1] = yy
            a[:, :, 2] = rng[2]
            a[:, :, 3] = sz[0]  # dx (length)
            a[:, :, 4] = sz[1]  # dy (width)
            a[:, :, 5] = sz[2]  # dz (height)
            a[:, :, 6] = rot
            anchor_sets.append(a)
    # Shape: (H, W, 14, 7)
    return np.stack(anchor_sets, axis=2)


def _bev_polygon(x: float, y: float, l: float, w: float, yaw: float) -> Polygon:
    c, s = math.cos(yaw), math.sin(yaw)
    hl, hw = 0.5 * l, 0.5 * w
    corners = [
        (x + c * hl - s * hw, y + s * hl + c * hw),
        (x - c * hl - s * hw, y - s * hl + c * hw),
        (x - c * hl + s * hw, y - s * hl - c * hw),
        (x + c * hl + s * hw, y + s * hl - c * hw),
    ]
    return Polygon(corners)


def rotated_bev_nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.2, max_num: int = 500) -> List[int]:
    """Greedy rotated BEV NMS on decoded boxes [x, y, z, dx, dy, dz, yaw]."""
    order = np.argsort(-scores)
    polys = [_bev_polygon(b[0], b[1], b[3], b[4], b[6]) for b in boxes]
    areas = [p.area for p in polys]
    # Fast circle pre-filter radius = 0.5 * hypot(dx, dy)
    radii = 0.5 * np.hypot(boxes[:, 3], boxes[:, 4])

    keep: List[int] = []
    for idx in order:
        i = int(idx)
        suppressed = False
        pi = polys[i]
        for k in keep:
            if math.hypot(boxes[i, 0] - boxes[k, 0], boxes[i, 1] - boxes[k, 1]) > (radii[i] + radii[k]):
                continue
            inter = pi.intersection(polys[k]).area
            if inter > 0.0:
                iou = inter / (areas[i] + areas[k] - inter)
                if iou > iou_thr:
                    suppressed = True
                    break
        if not suppressed:
            keep.append(i)
            if len(keep) >= max_num:
                break
    return keep


def decode_predictions(
    cls_score: np.ndarray,
    bbox_pred: np.ndarray,
    dir_cls_pred: np.ndarray,
    anchors: np.ndarray,
    score_thr: float = 0.2,
    nms_pre: int = 1000,
    nms_thr: float = 0.2,
    cross_class_nms_thr: float = 0.0,
    max_num: int = 500,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode raw head outputs into LiDAR-frame boxes [x, y, z_center, l, w, h, yaw, vx, vy].

    Returns (boxes, scores, labels) where labels index CLASS_NAMES.
    """
    # Inputs are (1, C, H, W) -> transpose to (H, W, A, *)
    _, _, h, w = cls_score.shape
    cls = cls_score[0].transpose(1, 2, 0).reshape(-1, 10)  # (H*W*14, 10)
    reg = bbox_pred[0].transpose(1, 2, 0).reshape(-1, 9)   # (H*W*14, 9)
    dcl = dir_cls_pred[0].transpose(1, 2, 0).reshape(-1, 2)
    anc = anchors.reshape(-1, 7)

    # Sigmoid on class logits.
    probs = 1.0 / (1.0 + np.exp(-np.clip(cls, -50.0, 50.0)))
    max_scores = probs.max(axis=1)
    labels = probs.argmax(axis=1)

    keep_mask = max_scores > score_thr
    if not np.any(keep_mask):
        return np.zeros((0, 9), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64)

    scores_f = max_scores[keep_mask]
    labels_f = labels[keep_mask]
    reg_f = reg[keep_mask]
    dcl_f = dcl[keep_mask]
    anc_f = anc[keep_mask]

    if len(scores_f) > nms_pre:
        top = np.argpartition(-scores_f, nms_pre)[:nms_pre]
        scores_f, labels_f, reg_f, dcl_f, anc_f = (
            scores_f[top],
            labels_f[top],
            reg_f[top],
            dcl_f[top],
            anc_f[top],
        )

    # DeltaXYZWLHRBBoxCoder decode.
    xa, ya, za, dxa, dya, dza, ra = [anc_f[:, i] for i in range(7)]
    diag = np.hypot(dxa, dya)
    xg = reg_f[:, 0] * diag + xa
    yg = reg_f[:, 1] * diag + ya
    zg_bottom = reg_f[:, 2] * dza + za
    dxg = np.exp(np.clip(reg_f[:, 3], -5.0, 5.0)) * dxa
    dyg = np.exp(np.clip(reg_f[:, 4], -5.0, 5.0)) * dya
    dzg = np.exp(np.clip(reg_f[:, 5], -5.0, 5.0)) * dza
    rg = reg_f[:, 6] + ra
    vx = reg_f[:, 7]
    vy = reg_f[:, 8]

    # Direction classifier: flip yaw into the bin selected by dir_cls_pred.
    dir_label = dcl_f.argmax(axis=1)
    # Map (rg - dir_offset) into [0, pi), then add pi if dir_label == 1.
    rot_mod = (rg - DIR_OFFSET) % math.pi
    yaw = rot_mod + DIR_OFFSET + dir_label * math.pi
    # Wrap into (-pi, pi].
    yaw = (yaw + math.pi) % (2.0 * math.pi) - math.pi

    # MMDet3D uses bottom-center z; convert to box center z.
    zg_center = zg_bottom + 0.5 * dzg

    boxes = np.stack([xg, yg, zg_center, dxg, dyg, dzg, yaw, vx, vy], axis=1).astype(np.float32)

    # Class-agnostic or per-class NMS; MMDet3D nuScenes PointPillars uses per-class NMS.
    final_boxes, final_scores, final_labels = [], [], []
    for c_id in np.unique(labels_f):
        c_idx = np.where(labels_f == c_id)[0]
        kept = rotated_bev_nms(boxes[c_idx], scores_f[c_idx], iou_thr=nms_thr, max_num=max_num)
        final_boxes.append(boxes[c_idx[kept]])
        final_scores.append(scores_f[c_idx[kept]])
        final_labels.append(labels_f[c_idx[kept]])

    if not final_boxes:
        return np.zeros((0, 9), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64)

    out_boxes = np.concatenate(final_boxes, axis=0)
    out_scores = np.concatenate(final_scores, axis=0)
    out_labels = np.concatenate(final_labels, axis=0)

    # Cross-class BEV NMS: prevent two classes (e.g. truck + car) from sitting on the
    # same physical vehicle and spawning duplicate tracks.
    if cross_class_nms_thr > 0.0 and len(out_scores) > 1:
        kept_cc = rotated_bev_nms(out_boxes, out_scores, iou_thr=cross_class_nms_thr, max_num=max_num)
        out_boxes = out_boxes[kept_cc]
        out_scores = out_scores[kept_cc]
        out_labels = out_labels[kept_cc]

    if len(out_scores) > max_num:
        top = np.argsort(-out_scores)[:max_num]
        out_boxes, out_scores, out_labels = out_boxes[top], out_scores[top], out_labels[top]
    return out_boxes, out_scores, out_labels


def lidar_boxes_to_nuscenes_global(
    nusc, sample: dict, boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray
) -> List[dict]:
    """Transform LiDAR-frame boxes [x, y, z_c, l, w, h, yaw, vx, vy] to nuScenes global JSON."""
    sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
    cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    pose = nusc.get("ego_pose", sd["ego_pose_token"])

    q_l2e = Quaternion(cs["rotation"])
    t_l2e = np.array(cs["translation"], dtype=np.float64)
    q_e2g = Quaternion(pose["rotation"])
    t_e2g = np.array(pose["translation"], dtype=np.float64)

    out = []
    for box, score, lbl in zip(boxes, scores, labels):
        x, y, z, l, w, h, yaw, vx, vy = [float(v) for v in box]
        # Center: lidar -> ego -> global
        p_ego = q_l2e.rotate(np.array([x, y, z])) + t_l2e
        p_glb = q_e2g.rotate(p_ego) + t_e2g
        # Rotation: MMDet3D LiDARInstance3DBoxes yaw is about +z; nuScenes box yaw matches
        # when l is along +x and w is along +y.
        q_box = q_e2g * q_l2e * Quaternion(axis=[0.0, 0.0, 1.0], angle=yaw)
        v_glb = q_e2g.rotate(q_l2e.rotate(np.array([vx, vy, 0.0])))

        out.append(
            {
                "sample_token": sample["token"],
                "translation": p_glb.tolist(),
                "size": [w, l, h],  # nuScenes order: [width, length, height]
                "rotation": q_box.elements.tolist(),
                "velocity": [float(v_glb[0]), float(v_glb[1])],
                "detection_name": CLASS_NAMES[int(lbl)],
                "detection_score": float(score),
                "attribute_name": "",
            }
        )
    return out
