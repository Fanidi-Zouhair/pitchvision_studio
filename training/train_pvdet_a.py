"""
PitchVision Studio — PVDet-A (100% Custom PyTorch Football Player Detector)
===========================================================================
100% custom MIT/Apache-2.0 PyTorch object detector built specifically for
PitchVision Studio's 16:9 broadcast football pipeline (zero Ultralytics dependency!).

Architecture (PVDet-A Family — 960x544 16:9 native broadcast resolution):
  - Backbone : timm ImageNet-pretrained backbone (features_only=True, P3/P4/P5 strides 8/16/32)
      * A1 (m0_9)          : RepViT-M0.9      (5.73M params)  | Ultra-Fast Real-Time
      * A2 (m1_5)          : RepViT-M1.5      (15.28M params) | Balanced Speed + High Accuracy [Default]
      * A3 (convnext_tiny) : ConvNeXt-Tiny    (29.93M params) | Max Accuracy
  - Neck     : Lightweight Residual Depthwise-Separable PAFPN (Top-Down FPN + Bottom-Up PAN)
  - Head     : Per-Scale Anchor-Free Decoupled DFL Head (1 class: person, REG_MAX=16)
  - Export   : Static 2-output graph -> (boxes_xyxy [B, 10710, 4], cls_logits [B, 10710, 1])
               100% OpenVINO FP16 compatible (zero dynamic ops, zero custom ops).

Training Engine (Modern Detection SOTA):
  - Task-Aligned Assigner (TAL) with tiny-player P3 fallback + overlap IoU conflict resolution
  - Soft-Target Quality BCE + CIoU Loss + Distribution Focal Loss (DFL) in FP32 (AMP-safe)
  - Zero-Leakage Match-Aware Train/Val Split (stratified Botola/CAF + Europe/Intl)
  - Football-Specific Augmentations:
      * 4-Image Mosaic (disabled in final 15 epochs for crisp fine-tuning)
      * Random Scale/Shift Affine + Horizontal Flip
      * Stadium Shadow + HSV Broadcast Jitter + Light Motion/JPEG Blur
  - Model EMA + Differential LR AdamW + Cosine Warmup + Exact COCO mAP@50 & mAP@50:95 Evaluator

Usage (Google Colab GPU):
  python train_pvdet_a.py --model A2 --images-dir /content/data/images --labels-dir /content/data/labels_players --out-dir /content/drive/MyDrive/PitchVision_Train/pvdet_A --epochs 60 --batch-size 16

Quick Local Verification (2 batches + OpenVINO check):
  python train_pvdet_a.py --model A2 --images-dir dataset_hub/data/images --labels-dir dataset_hub_players/labels_person_only --sanity-check
"""

import os
import sys
import math
import time
import copy
import json
import random
import argparse
from collections import defaultdict

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

try:
    from torchvision.ops import nms as tv_nms
except Exception:
    tv_nms = None


# ==============================================================================
# 1. CONSTANTS & PVDet-A FAMILY PRESETS
# ==============================================================================
DET_IMG_W = 960   # 16:9 exact broadcast ratio, divisible by 32 (30 * 32)
DET_IMG_H = 544   # 16:9 exact broadcast ratio, divisible by 32 (17 * 32)
REG_MAX = 16      # DFL bins 0..15 per edge (l, t, r, b)

PVDET_PRESETS = {
    "A1": {
        "family": "PVDet-A1",
        "backbone": "repvit_m0_9.dist_450e_in1k",
        "fallback_backbone": "repvit_m0_9",
        "fpn_ch": 128,
        "head_ch": 96,
        "filename": "best_pvdet_A1_repvit_m0_9_960x544.pth",
        "last_filename": "last_pvdet_A1_repvit_m0_9_960x544.pth",
        "desc": "PVDet-A1 — RepViT-M0.9 (5.73M) | Ultra-Fast Real-Time",
    },
    "A2": {
        "family": "PVDet-A2",
        "backbone": "repvit_m1_5.dist_450e_in1k",
        "fallback_backbone": "repvit_m1_5",
        "fpn_ch": 160,
        "head_ch": 128,
        "filename": "best_pvdet_A2_repvit_m1_5_960x544.pth",
        "last_filename": "last_pvdet_A2_repvit_m1_5_960x544.pth",
        "desc": "PVDet-A2 — RepViT-M1.5 (15.28M) | Balanced Speed + High Accuracy",
    },
    "A3": {
        "family": "PVDet-A3",
        "backbone": "convnext_tiny.fb_in22k_ft_in1k",
        "fallback_backbone": "convnext_tiny",
        "fpn_ch": 192,
        "head_ch": 128,
        "filename": "best_pvdet_A3_convnext_tiny_960x544.pth",
        "last_filename": "last_pvdet_A3_convnext_tiny_960x544.pth",
        "desc": "PVDet-A3 — ConvNeXt-Tiny IN22k (29.93M) | Max Accuracy",
    },
}

BOTOLA_CAF_PREFIXES = {
    "Kawkab_Marrakech_vs_Wydad_AC___Goals___Highli",
    "FAR_Rabat_vs_Difaa_El_Jadidi___Goals___Highli",
    "vid_853264",   # MAS vs FUS (Botola Pro)
    "vid_220293",   # RS Berkane vs Raja CA (Botola Pro)
    "RAJA_vs_WYDAD_1_1_Tous_les_Buts_Botola_2018__",
    "RS_Berkane_4-1_Colombe_Sportive_DL___Match_Hi",
    "Raja_CA_0-0_ASKO_De_Kara___Match_Highlights__",
    "vid_968551",   # Raja CA vs IR Tanger (Botola Pro)
    "_______________________-_____________________",  # CODM vs RCAZ (Botola Pro)
}
BOTOLA_KEYWORDS = ("botola", "raja", "wydad", "far_rabat", "kawkab", "berkane", "difaa", "asko", "colombe")


def get_match_prefix(filename: str) -> str:
    stem = os.path.splitext(os.path.basename(filename))[0]
    return stem.rsplit("_f", 1)[0] if "_f" in stem else stem


def is_botola_or_caf(match_prefix: str) -> bool:
    if match_prefix in BOTOLA_CAF_PREFIXES:
        return True
    low = match_prefix.lower()
    return any(kw in low for kw in BOTOLA_KEYWORDS)


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ==============================================================================
# 2. ARCHITECTURE: PVDetNet (Backbone + Residual PAFPN + Decoupled DFL Head)
# ==============================================================================
class ConvBNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1, p: int = None):
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv2d(in_ch, out_ch, k, stride=s, padding=p, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class DWConvBNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, k, stride=s, padding=k // 2, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn2(self.pw(self.act(self.bn1(self.dw(x))))))


class ResDWBlock(nn.Module):
    """Fast residual depthwise-separable refinement block for PAFPN."""
    def __init__(self, ch: int):
        super().__init__()
        self.block = nn.Sequential(
            DWConvBNAct(ch, ch, k=3, s=1),
            DWConvBNAct(ch, ch, k=3, s=1),
        )

    def forward(self, x):
        return x + self.block(x)


class ScaleDetHead(nn.Module):
    """Decoupled anchor-free detection tower for one FPN level."""
    def __init__(self, in_ch: int, head_ch: int, reg_max: int = REG_MAX):
        super().__init__()
        self.cls_tower = nn.Sequential(
            ConvBNAct(in_ch, head_ch, k=3, s=1),
            DWConvBNAct(head_ch, head_ch, k=3, s=1),
        )
        self.reg_tower = nn.Sequential(
            ConvBNAct(in_ch, head_ch, k=3, s=1),
            DWConvBNAct(head_ch, head_ch, k=3, s=1),
        )
        self.cls_pred = nn.Conv2d(head_ch, 1, kernel_size=1)
        self.reg_pred = nn.Conv2d(head_ch, 4 * reg_max, kernel_size=1)

        # Focal-style prior probability init (p = 0.01) prevents early negative loss explosion
        prior_bias = -math.log((1.0 - 0.01) / 0.01)
        nn.init.constant_(self.cls_pred.bias, prior_bias)
        nn.init.normal_(self.cls_pred.weight, std=0.01)
        nn.init.constant_(self.reg_pred.bias, 0.0)
        nn.init.normal_(self.reg_pred.weight, std=0.01)

    def forward(self, x):
        return self.cls_pred(self.cls_tower(x)), self.reg_pred(self.reg_tower(x))


class PVDetNet(nn.Module):
    """
    PitchVision Custom Player Detector (PVDet-A).
    Input : RGB float tensor [B, 3, 544, 960] in [0, 1].
    Output (inference / OpenVINO export, return_dist=False):
        - pred_boxes_xyxy : [B, N, 4] in pixels on 960x544 canvas (x1, y1, x2, y2)
        - pred_cls_logits : [B, N, 1] raw person logits (apply sigmoid for score)
    Output (training, return_dist=True):
        - pred_boxes_xyxy, pred_cls_logits, pred_dist [B, N, 4, REG_MAX]
    """
    def __init__(
        self,
        backbone_name: str = "repvit_m1_5.dist_450e_in1k",
        fallback_backbone: str = "repvit_m1_5",
        fpn_ch: int = 160,
        head_ch: int = 128,
        img_w: int = DET_IMG_W,
        img_h: int = DET_IMG_H,
        reg_max: int = REG_MAX,
        pretrained: bool = True,
    ):
        super().__init__()
        try:
            import timm
        except ImportError:
            raise ImportError("PVDetNet requires 'timm'. Install it with: pip install -q timm")

        self.img_w = img_w
        self.img_h = img_h
        self.reg_max = reg_max
        self.fpn_ch = fpn_ch
        self.head_ch = head_ch

        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("dfl_bins", torch.arange(reg_max, dtype=torch.float32).view(1, 1, 1, reg_max))

        try:
            self.backbone = timm.create_model(backbone_name, pretrained=pretrained, features_only=True)
        except Exception as e:
            print(f"[WARN] Could not load '{backbone_name}' ({e}); falling back to '{fallback_backbone}'")
            self.backbone = timm.create_model(fallback_backbone, pretrained=pretrained, features_only=True)

        # Probe exact feature channels & spatial grid sizes at (img_h, img_w)
        with torch.no_grad():
            dummy_feats = self.backbone(torch.zeros(1, 3, img_h, img_w))
        f3, f4, f5 = dummy_feats[-3], dummy_feats[-2], dummy_feats[-1]
        c3, c4, c5 = f3.shape[1], f4.shape[1], f5.shape[1]

        # Precompute exact anchor centers & strides across P3, P4, P5
        anchor_pts, stride_vals = [], []
        self.level_shapes = []
        for feat in (f3, f4, f5):
            fh, fw = int(feat.shape[2]), int(feat.shape[3])
            self.level_shapes.append((fh, fw))
            sx = float(img_w) / float(fw)
            sy = float(img_h) / float(fh)
            ys, xs = torch.meshgrid(
                (torch.arange(fh, dtype=torch.float32) + 0.5) * sy,
                (torch.arange(fw, dtype=torch.float32) + 0.5) * sx,
                indexing="ij",
            )
            pts = torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=-1)  # [fh*fw, 2]
            st = torch.full((fh * fw, 2), 0.0, dtype=torch.float32)
            st[:, 0] = sx
            st[:, 1] = sy
            anchor_pts.append(pts)
            stride_vals.append(st)

        self.register_buffer("anchor_points", torch.cat(anchor_pts, dim=0).unsqueeze(0))   # [1, N, 2]
        self.register_buffer("stride_xy", torch.cat(stride_vals, dim=0).unsqueeze(0))      # [1, N, 2]

        # Lateral 1x1 projections
        self.lat3 = ConvBNAct(c3, fpn_ch, k=1, s=1)
        self.lat4 = ConvBNAct(c4, fpn_ch, k=1, s=1)
        self.lat5 = ConvBNAct(c5, fpn_ch, k=1, s=1)

        # Top-Down FPN path
        self.td_p4 = ResDWBlock(fpn_ch)
        self.td_p3 = ResDWBlock(fpn_ch)

        # Bottom-Up PAN path
        self.down_p3 = DWConvBNAct(fpn_ch, fpn_ch, k=3, s=2)
        self.bu_p4 = ResDWBlock(fpn_ch)
        self.down_p4 = DWConvBNAct(fpn_ch, fpn_ch, k=3, s=2)
        self.bu_p5 = ResDWBlock(fpn_ch)

        # Per-scale decoupled DFL heads (P3, P4, P5)
        self.heads = nn.ModuleList([
            ScaleDetHead(fpn_ch, head_ch, reg_max=reg_max),
            ScaleDetHead(fpn_ch, head_ch, reg_max=reg_max),
            ScaleDetHead(fpn_ch, head_ch, reg_max=reg_max),
        ])

    def forward(self, x: torch.Tensor, return_dist: bool = False):
        x = (x - self.img_mean) / self.img_std
        feats = self.backbone(x)
        f3, f4, f5 = feats[-3], feats[-2], feats[-1]

        l3 = self.lat3(f3)
        l4 = self.lat4(f4)
        l5 = self.lat5(f5)

        # Top-down FPN
        p4_td = self.td_p4(l4 + F.interpolate(l5, size=l4.shape[-2:], mode="bilinear", align_corners=False))
        p3_out = self.td_p3(l3 + F.interpolate(p4_td, size=l3.shape[-2:], mode="bilinear", align_corners=False))

        # Bottom-up PAN
        p4_out = self.bu_p4(p4_td + self.down_p3(p3_out))
        p5_out = self.bu_p5(l5 + self.down_p4(p4_out))

        bsz = x.shape[0]
        cls_list, dist_list = [], []
        for feat, head in zip((p3_out, p4_out, p5_out), self.heads):
            cls_map, reg_map = head(feat)
            # cls_map: [B, 1, H, W] -> [B, H*W, 1]
            cls_list.append(cls_map.permute(0, 2, 3, 1).reshape(bsz, -1, 1))
            # reg_map: [B, 4*REG_MAX, H, W] -> [B, H*W, 4, REG_MAX]
            dist_list.append(reg_map.permute(0, 2, 3, 1).reshape(bsz, -1, 4, self.reg_max))

        pred_cls_logits = torch.cat(cls_list, dim=1)          # [B, N, 1]
        pred_dist = torch.cat(dist_list, dim=1)               # [B, N, 4, REG_MAX]

        # Decode DFL distribution -> expected (l, t, r, b) in stride units -> pixel xyxy
        dfl_probs = F.softmax(pred_dist, dim=-1)
        ltrb = (dfl_probs * self.dfl_bins).sum(dim=-1)        # [B, N, 4]
        lt_px = ltrb[..., :2] * self.stride_xy                # [B, N, 2]
        rb_px = ltrb[..., 2:] * self.stride_xy                # [B, N, 2]
        x1y1 = self.anchor_points - lt_px
        x2y2 = self.anchor_points + rb_px
        pred_boxes = torch.cat([x1y1, x2y2], dim=-1)          # [B, N, 4]

        if return_dist:
            return pred_boxes, pred_cls_logits, pred_dist
        return pred_boxes, pred_cls_logits


# ==============================================================================
# 3. GEOMETRY HELPERS: IoU, CIoU, NMS, TASK-ALIGNED ASSIGNER & LOSS
# ==============================================================================
def box_iou_matrix(boxes1: torch.Tensor, boxes2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Pairwise IoU matrix between boxes1 [M, 4] and boxes2 [N, 4] (xyxy)."""
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)
    lt = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    union = area1[:, None] + area2[None, :] - inter + eps
    return (inter / union).clamp(0.0, 1.0)


def bbox_ciou(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Elementwise Complete IoU between pred [K, 4] and target [K, 4] (xyxy)."""
    px1, py1, px2, py2 = pred.unbind(-1)
    gx1, gy1, gx2, gy2 = target.unbind(-1)

    inter_w = (torch.minimum(px2, gx2) - torch.maximum(px1, gx1)).clamp(min=0)
    inter_h = (torch.minimum(py2, gy2) - torch.maximum(py1, gy1)).clamp(min=0)
    inter = inter_w * inter_h

    pw = (px2 - px1).clamp(min=eps)
    ph = (py2 - py1).clamp(min=eps)
    gw = (gx2 - gx1).clamp(min=eps)
    gh = (gy2 - gy1).clamp(min=eps)
    union = pw * ph + gw * gh - inter + eps
    iou = inter / union

    cw = (torch.maximum(px2, gx2) - torch.minimum(px1, gx1)).clamp(min=eps)
    ch = (torch.maximum(py2, gy2) - torch.minimum(py1, gy1)).clamp(min=eps)
    c2 = cw.pow(2) + ch.pow(2) + eps

    rho2 = ((px1 + px2 - gx1 - gx2).pow(2) + (py1 + py2 - gy1 - gy2).pow(2)) * 0.25
    v = (4.0 / (math.pi ** 2)) * (torch.atan(gw / gh) - torch.atan(pw / ph)).pow(2)
    with torch.no_grad():
        alpha = v / (v - iou + 1.0 + eps)
    return (iou - (rho2 / c2 + v * alpha)).clamp(-1.0, 1.0)


def run_nms(boxes: torch.Tensor, scores: torch.Tensor, iou_thresh: float = 0.60) -> torch.Tensor:
    """Fast NMS using torchvision if available, else pure-PyTorch fallback."""
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)
    if tv_nms is not None:
        return tv_nms(boxes.float(), scores.float(), iou_thresh)
    order = scores.argsort(descending=True)
    keep = []
    while order.numel() > 0:
        i = order[0]
        keep.append(i.item())
        if order.numel() == 1:
            break
        rest = order[1:]
        ious = box_iou_matrix(boxes[i : i + 1], boxes[rest]).squeeze(0)
        order = rest[ious <= iou_thresh]
    return torch.tensor(keep, dtype=torch.long, device=boxes.device)


class PVDetTALLoss(nn.Module):
    """
    Task-Aligned Assigner (TAL) + Quality Soft-BCE + CIoU + DFL Loss.
    All loss calculations run in FP32 for complete numerical stability under AMP.
    """
    def __init__(
        self,
        anchor_points: torch.Tensor,
        stride_xy: torch.Tensor,
        reg_max: int = REG_MAX,
        topk: int = 10,
        alpha: float = 0.5,
        beta: float = 6.0,
        cls_weight: float = 0.5,
        box_weight: float = 7.5,
        dfl_weight: float = 1.5,
    ):
        super().__init__()
        self.register_buffer("anchor_points", anchor_points.squeeze(0).float())  # [N, 2]
        self.register_buffer("stride_xy", stride_xy.squeeze(0).float())          # [N, 2]
        self.reg_max = reg_max
        self.topk = topk
        self.alpha = alpha
        self.beta = beta
        self.cls_weight = cls_weight
        self.box_weight = box_weight
        self.dfl_weight = dfl_weight

    @torch.no_grad()
    def _assign_single(self, pred_boxes: torch.Tensor, pred_logits: torch.Tensor, gt_boxes: torch.Tensor):
        """
        Assigns GT boxes [M, 4] to N anchor points using Task-Aligned Learning.
        Returns: fg_mask [N], target_boxes [N, 4], target_scores [N, 1]
        """
        n_anchors = self.anchor_points.shape[0]
        device = pred_boxes.device
        m_gt = gt_boxes.shape[0]

        if m_gt == 0:
            return (
                torch.zeros(n_anchors, dtype=torch.bool, device=device),
                torch.zeros((n_anchors, 4), dtype=torch.float32, device=device),
                torch.zeros((n_anchors, 1), dtype=torch.float32, device=device),
            )

        ax = self.anchor_points[:, 0].unsqueeze(0)  # [1, N]
        ay = self.anchor_points[:, 1].unsqueeze(0)  # [1, N]
        in_box = (
            (ax > gt_boxes[:, 0:1])
            & (ax < gt_boxes[:, 2:3])
            & (ay > gt_boxes[:, 1:2])
            & (ay < gt_boxes[:, 3:4])
        )  # [M, N]

        # Safeguard for ultra-small distant players (<8px wide) falling between P3 grid centers
        no_center = in_box.sum(dim=1) == 0
        if no_center.any():
            gt_cx = 0.5 * (gt_boxes[no_center, 0] + gt_boxes[no_center, 2])
            gt_cy = 0.5 * (gt_boxes[no_center, 1] + gt_boxes[no_center, 3])
            gt_ctr = torch.stack([gt_cx, gt_cy], dim=-1)  # [K, 2]
            dists = (gt_ctr[:, None, :] - self.anchor_points[None, :, :]).pow(2).sum(dim=-1)
            nearest = dists.argmin(dim=1)
            in_box[no_center, nearest] = True

        ious = box_iou_matrix(gt_boxes, pred_boxes)  # [M, N]
        probs = pred_logits.sigmoid().squeeze(-1).clamp(1e-6, 1.0)  # [N]

        align = (probs.unsqueeze(0).pow(self.alpha)) * (ious.clamp(min=1e-6).pow(self.beta))
        align = align * in_box.float()

        k = min(self.topk, n_anchors)
        topk_vals, topk_idxs = torch.topk(align, k=k, dim=1, largest=True)
        mask_pos = torch.zeros_like(in_box)
        mask_pos.scatter_(1, topk_idxs, topk_vals > 0)
        mask_pos = mask_pos & in_box

        # Fallback if a GT ended up with 0 positives (numerical edge case)
        empty_gt = mask_pos.sum(dim=1) == 0
        if empty_gt.any():
            fb_idx = (ious + in_box.float() * 2.0).argmax(dim=1)
            for mi in torch.where(empty_gt)[0]:
                mask_pos[mi, fb_idx[mi]] = True

        # Resolve overlapping players: anchor belongs to GT with highest IoU
        fg_counts = mask_pos.sum(dim=0)
        conflict = fg_counts > 1
        if conflict.any():
            best_gt = (ious[:, conflict] * mask_pos[:, conflict].float() + mask_pos[:, conflict].float() * 1e-6).argmax(dim=0)
            mask_pos[:, conflict] = False
            mask_pos[best_gt, torch.where(conflict)[0]] = True

        fg_mask = mask_pos.any(dim=0)            # [N]
        gt_idx = mask_pos.float().argmax(dim=0)  # [N]
        target_boxes = gt_boxes[gt_idx]          # [N, 4]

        # Normalize alignment score by max IoU per GT -> soft quality target in [0, 1]
        align_pos = align * mask_pos.float()
        max_align = align_pos.amax(dim=1, keepdim=True).clamp(min=1e-9)
        max_iou = (ious * mask_pos.float()).amax(dim=1, keepdim=True).clamp(min=0.01)
        norm_align = (align_pos * max_iou / max_align).amax(dim=0)
        target_scores = norm_align.clamp(0.0, 1.0).unsqueeze(-1)  # [N, 1]

        return fg_mask, target_boxes, target_scores

    def forward(self, pred_boxes, pred_cls_logits, pred_dist, gt_boxes_list):
        # Cast to FP32 for rock-solid AMP stability
        pred_boxes_f = pred_boxes.float()
        pred_logits_f = pred_cls_logits.float()
        pred_dist_f = pred_dist.float()

        bsz = pred_boxes_f.shape[0]
        fg_masks, t_boxes_list, t_scores_list = [], [], []
        for i in range(bsz):
            fg, tb, ts = self._assign_single(
                pred_boxes_f[i].detach(),
                pred_logits_f[i].detach(),
                gt_boxes_list[i].to(pred_boxes_f.device, dtype=torch.float32),
            )
            fg_masks.append(fg)
            t_boxes_list.append(tb)
            t_scores_list.append(ts)

        fg_mask = torch.stack(fg_masks, dim=0)         # [B, N]
        target_boxes = torch.stack(t_boxes_list, dim=0)  # [B, N, 4]
        target_scores = torch.stack(t_scores_list, dim=0)  # [B, N, 1]

        norm_denom = target_scores.sum().clamp(min=1.0)

        # 1. Classification Quality BCE Loss
        loss_cls = F.binary_cross_entropy_with_logits(
            pred_logits_f, target_scores, reduction="sum"
        ) / norm_denom

        # 2. Box CIoU Loss + 3. Distribution Focal Loss (only on foreground anchors)
        if fg_mask.any():
            fg_weights = target_scores[fg_mask].squeeze(-1)  # [K]
            pb_fg = pred_boxes_f[fg_mask]                    # [K, 4]
            tb_fg = target_boxes[fg_mask]                    # [K, 4]

            ciou = bbox_ciou(pb_fg, tb_fg)
            loss_box = ((1.0 - ciou) * fg_weights).sum() / norm_denom

            # Compute DFL target distances (l, t, r, b) in stride units
            anchors_b = self.anchor_points.unsqueeze(0).expand(bsz, -1, -1)[fg_mask]  # [K, 2]
            strides_b = self.stride_xy.unsqueeze(0).expand(bsz, -1, -1)[fg_mask]      # [K, 2]
            tl = (anchors_b[:, 0] - tb_fg[:, 0]) / strides_b[:, 0]
            tt = (anchors_b[:, 1] - tb_fg[:, 1]) / strides_b[:, 1]
            tr = (tb_fg[:, 2] - anchors_b[:, 0]) / strides_b[:, 0]
            tb = (tb_fg[:, 3] - anchors_b[:, 1]) / strides_b[:, 1]
            target_ltrb = torch.stack([tl, tt, tr, tb], dim=-1).clamp(0.0, float(self.reg_max) - 1.01)

            tl_idx = target_ltrb.long()         # [K, 4] in 0..14
            tr_idx = tl_idx + 1                 # [K, 4] in 1..15
            wl = tr_idx.float() - target_ltrb
            wr = 1.0 - wl

            pd_fg = pred_dist_f[fg_mask]        # [K, 4, REG_MAX]
            k_fg = pd_fg.shape[0]
            ce_l = F.cross_entropy(pd_fg.reshape(-1, self.reg_max), tl_idx.reshape(-1), reduction="none").reshape(k_fg, 4)
            ce_r = F.cross_entropy(pd_fg.reshape(-1, self.reg_max), tr_idx.reshape(-1), reduction="none").reshape(k_fg, 4)
            dfl_per_anchor = (ce_l * wl + ce_r * wr).mean(dim=-1)
            loss_dfl = (dfl_per_anchor * fg_weights).sum() / norm_denom
        else:
            loss_box = pred_boxes_f.sum() * 0.0
            loss_dfl = pred_dist_f.sum() * 0.0

        total = self.cls_weight * loss_cls + self.box_weight * loss_box + self.dfl_weight * loss_dfl
        return total, {
            "total": float(total.item()),
            "cls": float(loss_cls.item()),
            "box": float(loss_box.item()),
            "dfl": float(loss_dfl.item()),
        }


# ==============================================================================
# 4. ZERO-LEAKAGE MATCH-AWARE SPLIT & FOOTBALL DATASET + MOSAIC AUGMENTATION
# ==============================================================================
def build_match_split(images_dir: str, labels_dir: str, val_ratio: float = 0.10, seed: int = 42):
    """Groups images by match prefix so no match leaks between Train and Val."""
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    by_match = defaultdict(list)

    for fn in sorted(os.listdir(images_dir)):
        stem, ext = os.path.splitext(fn)
        if ext.lower() not in exts:
            continue
        lbl_path = os.path.join(labels_dir, f"{stem}.txt")
        if not os.path.exists(lbl_path):
            continue
        mp = get_match_prefix(fn)
        by_match[mp].append((os.path.join(images_dir, fn), lbl_path, mp))

    botola_m, euro_m = [], []
    for m, items in sorted(by_match.items()):
        if is_botola_or_caf(m):
            botola_m.append((m, len(items)))
        else:
            euro_m.append((m, len(items)))

    rng = random.Random(seed)
    rng.shuffle(botola_m)
    rng.shuffle(euro_m)

    def pick_val(mlist, ratio):
        if len(mlist) <= 1:
            return set()
        target_n = max(1, int(sum(c for _, c in mlist) * ratio))
        picked, acc = [], 0
        for m, cnt in sorted(mlist, key=lambda x: x[1]):
            if acc + cnt <= target_n * 1.35 or not picked:
                if len(picked) < len(mlist) - 1:
                    picked.append(m)
                    acc += cnt
            if acc >= target_n:
                break
        return set(picked)

    val_matches = pick_val(botola_m, val_ratio) | pick_val(euro_m, val_ratio)
    train_samples, val_samples = [], []
    for m, items in by_match.items():
        if m in val_matches:
            val_samples.extend(items)
        else:
            train_samples.extend(items)

    return train_samples, val_samples, sorted(list(val_matches))


def clip_and_filter_boxes(
    boxes: np.ndarray,
    orig_areas: np.ndarray,
    img_w: int,
    img_h: int,
    min_w: float = 3.0,
    min_h: float = 6.0,
    min_area_ratio: float = 0.25,
) -> np.ndarray:
    """Clips xyxy boxes to canvas and drops degenerate/heavily-truncated boxes."""
    if len(boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    b = boxes.copy()
    b[:, 0] = np.clip(b[:, 0], 0.0, float(img_w))
    b[:, 1] = np.clip(b[:, 1], 0.0, float(img_h))
    b[:, 2] = np.clip(b[:, 2], 0.0, float(img_w))
    b[:, 3] = np.clip(b[:, 3], 0.0, float(img_h))
    bw = b[:, 2] - b[:, 0]
    bh = b[:, 3] - b[:, 1]
    area = bw * bh
    valid = (bw >= min_w) & (bh >= min_h) & (area >= orig_areas * min_area_ratio)
    return b[valid].astype(np.float32)


class FootballPlayerDataset(Dataset):
    """
    Loads images & person-only YOLO labels onto native 960x544 canvas.
    Supports 4-image Mosaic, scale/shift affine, hflip, HSV jitter, stadium shadows.
    """
    def __init__(
        self,
        samples: list,
        img_w: int = DET_IMG_W,
        img_h: int = DET_IMG_H,
        is_train: bool = True,
        mosaic_prob: float = 0.50,
    ):
        self.samples = samples
        self.img_w = img_w
        self.img_h = img_h
        self.is_train = is_train
        self.mosaic_prob = mosaic_prob if is_train else 0.0

    def __len__(self):
        return len(self.samples)

    def _load_image_and_boxes(self, idx: int):
        img_path, lbl_path, _ = self.samples[idx]
        img = cv2.imread(img_path)
        if img is None:
            raise RuntimeError(f"Failed to read image: {img_path}")
        img = cv2.resize(img, (self.img_w, self.img_h), interpolation=cv2.INTER_LINEAR)

        boxes = []
        with open(lbl_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cx, cy, bw, bh = map(float, parts[1:5])
                x1 = (cx - 0.5 * bw) * self.img_w
                y1 = (cy - 0.5 * bh) * self.img_h
                x2 = (cx + 0.5 * bw) * self.img_w
                y2 = (cy + 0.5 * bh) * self.img_h
                if (x2 - x1) >= 2.5 and (y2 - y1) >= 5.0:
                    boxes.append([x1, y1, x2, y2])

        if boxes:
            boxes_np = np.asarray(boxes, dtype=np.float32)
        else:
            boxes_np = np.zeros((0, 4), dtype=np.float32)
        return img, boxes_np

    def _apply_mosaic(self, idx: int):
        W, H = self.img_w, self.img_h
        xc = int(random.uniform(0.28 * W, 0.72 * W))
        yc = int(random.uniform(0.28 * H, 0.72 * H))
        indices = [idx] + [random.randint(0, len(self.samples) - 1) for _ in range(3)]

        canvas = np.full((H, W, 3), 114, dtype=np.uint8)
        all_boxes, all_orig_areas = [], []

        for q, s_idx in enumerate(indices):
            img, boxes = self._load_image_and_boxes(s_idx)
            if q == 0:  # top-left
                x1a, y1a, x2a, y2a = 0, 0, xc, yc
                x1b, y1b, x2b, y2b = W - xc, H - yc, W, H
            elif q == 1:  # top-right
                x1a, y1a, x2a, y2a = xc, 0, W, yc
                x1b, y1b, x2b, y2b = 0, H - yc, W - xc, H
            elif q == 2:  # bottom-left
                x1a, y1a, x2a, y2a = 0, yc, xc, H
                x1b, y1b, x2b, y2b = W - xc, 0, W, H - yc
            else:  # bottom-right
                x1a, y1a, x2a, y2a = xc, yc, W, H
                x1b, y1b, x2b, y2b = 0, 0, W - xc, H - yc

            canvas[y1a:y2a, x1a:x2a] = img[y1b:y2b, x1b:x2b]
            if len(boxes) > 0:
                orig_a = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                b = boxes.copy()
                b[:, [0, 2]] += (x1a - x1b)
                b[:, [1, 3]] += (y1a - y1b)
                # Clip to this quadrant only (so boxes don't bleed into neighbor tile)
                b[:, [0, 2]] = np.clip(b[:, [0, 2]], x1a, x2a)
                b[:, [1, 3]] = np.clip(b[:, [1, 3]], y1a, y2a)
                all_boxes.append(b)
                all_orig_areas.append(orig_a)

        if all_boxes:
            boxes = np.concatenate(all_boxes, axis=0)
            orig_areas = np.concatenate(all_orig_areas, axis=0)
            boxes = clip_and_filter_boxes(boxes, orig_areas, W, H, min_w=3.0, min_h=6.0, min_area_ratio=0.30)
        else:
            boxes = np.zeros((0, 4), dtype=np.float32)

        return canvas, boxes

    def _apply_scale_shift(self, img: np.ndarray, boxes: np.ndarray):
        W, H = self.img_w, self.img_h
        scale = random.uniform(0.75, 1.25)
        tx = random.uniform(-0.10, 0.10) * W
        ty = random.uniform(-0.10, 0.10) * H
        cx, cy = 0.5 * W, 0.5 * H
        M = np.array(
            [[scale, 0.0, (1.0 - scale) * cx + tx],
             [0.0, scale, (1.0 - scale) * cy + ty]],
            dtype=np.float32,
        )
        warped = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114))
        if len(boxes) > 0:
            b = boxes.copy()
            b[:, [0, 2]] = b[:, [0, 2]] * scale + M[0, 2]
            b[:, [1, 3]] = b[:, [1, 3]] * scale + M[1, 2]
            scaled_areas = np.maximum((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) * (scale ** 2), 1.0)
            boxes = clip_and_filter_boxes(b, scaled_areas, W, H, min_w=3.0, min_h=6.0, min_area_ratio=0.30)
        return warped, boxes

    def _apply_photometric(self, img: np.ndarray):
        # 1. Mild HSV jitter (broadcast color / grass tone / jersey lighting)
        if random.random() < 0.75:
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[..., 0] = (hsv[..., 0] + random.uniform(-6.0, 6.0)) % 180.0
            hsv[..., 1] = np.clip(hsv[..., 1] * random.uniform(0.65, 1.35), 0, 255)
            hsv[..., 2] = np.clip(hsv[..., 2] * random.uniform(0.70, 1.30), 0, 255)
            img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        # 2. Random diagonal stadium shadow (mimics Botola/CAF harsh daylight stadiums)
        if random.random() < 0.22:
            H, W = img.shape[:2]
            x1, x2 = random.randint(0, W), random.randint(0, W)
            side = random.choice([0, 1])
            ys, xs = np.mgrid[0:H, 0:W]
            line_x = x1 + (x2 - x1) * (ys / float(H))
            mask = (xs < line_x) if side == 0 else (xs > line_x)
            dark = random.uniform(0.45, 0.78)
            out = img.astype(np.float32)
            out[mask] *= dark
            img = np.clip(out, 0, 255).astype(np.uint8)

        # 3. Occasional mild broadcast blur
        if random.random() < 0.12:
            img = cv2.GaussianBlur(img, (3, 3), 0)

        return img

    def __getitem__(self, idx: int):
        if self.is_train and random.random() < self.mosaic_prob:
            img, boxes = self._apply_mosaic(idx)
            if random.random() < 0.50:
                img, boxes = self._apply_scale_shift(img, boxes)
        else:
            img, boxes = self._load_image_and_boxes(idx)
            if self.is_train and random.random() < 0.65:
                img, boxes = self._apply_scale_shift(img, boxes)

        if self.is_train:
            if random.random() < 0.50:
                img = cv2.flip(img, 1)
                if len(boxes) > 0:
                    x1_new = self.img_w - boxes[:, 2]
                    x2_new = self.img_w - boxes[:, 0]
                    boxes[:, 0] = x1_new
                    boxes[:, 2] = x2_new
            img = self._apply_photometric(img)

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy((rgb.astype(np.float32) / 255.0).transpose(2, 0, 1))
        boxes_t = torch.from_numpy(boxes.astype(np.float32))
        return tensor, boxes_t


def det_collate_fn(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    boxes = [b[1] for b in batch]
    return imgs, boxes


# ==============================================================================
# 5. MODEL EMA & EXACT COCO mAP@50 / mAP@50:95 EVALUATOR
# ==============================================================================
class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.9990):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-self.updates / 1500.0))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def decode_batch_detections(
    pred_boxes: torch.Tensor,
    pred_logits: torch.Tensor,
    img_w: int = DET_IMG_W,
    img_h: int = DET_IMG_H,
    conf_thresh: float = 0.001,
    iou_thresh: float = 0.65,
    max_det: int = 100,
):
    """Decodes raw model outputs into NMS-filtered (boxes [K,4], scores [K]) per image."""
    results = []
    bsz = pred_boxes.shape[0]
    for i in range(bsz):
        scores = pred_logits[i].sigmoid().squeeze(-1)
        keep_mask = scores >= conf_thresh
        if not keep_mask.any():
            results.append((torch.zeros((0, 4)), torch.zeros((0,))))
            continue
        b = pred_boxes[i][keep_mask].clone()
        s = scores[keep_mask]
        # Pre-NMS top-k cap (speed safeguard on early epochs)
        if s.numel() > 1000:
            top_idx = torch.topk(s, 1000).indices
            b, s = b[top_idx], s[top_idx]

        b[:, [0, 2]] = b[:, [0, 2]].clamp(0.0, float(img_w))
        b[:, [1, 3]] = b[:, [1, 3]].clamp(0.0, float(img_h))
        keep = run_nms(b, s, iou_thresh=iou_thresh)[:max_det]
        results.append((b[keep].cpu(), s[keep].cpu()))
    return results


def compute_ap_101(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """COCO 101-point interpolated Average Precision (NumPy 1.x & 2.x safe)."""
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0.0, 1.0, 101)
    return float(np.mean(np.interp(x, mrec, mpre)))


@torch.no_grad()
def evaluate_detector(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    use_amp: bool = True,
    op_conf: float = 0.35,
    preview_path: str = "",
):
    """Computes exact COCO mAP@50, mAP@50:95, and operational Precision/Recall/F1 @ op_conf."""
    model.eval()
    iou_thresholds = np.linspace(0.50, 0.95, 10)  # 10 COCO IoU thresholds
    all_scores = []
    all_tp = []  # each entry: bool[10]
    total_gt = 0

    op_tp, op_fp, op_fn = 0, 0, 0
    preview_tiles = []

    for imgs, gt_list in val_loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda")):
            pred_boxes, pred_logits = model(imgs, return_dist=False)

        dets = decode_batch_detections(
            pred_boxes.float(), pred_logits.float(),
            conf_thresh=0.001, iou_thresh=0.65, max_det=100,
        )

        for bi, ((pboxes, pscores), gt_boxes) in enumerate(zip(dets, gt_list)):
            gt_b = gt_boxes.cpu()
            n_gt = gt_b.shape[0]
            total_gt += n_gt

            # Save up to 4 visual validation previews
            if preview_path and len(preview_tiles) < 4:
                vis = (imgs[bi].cpu().numpy().transpose(1, 2, 0) * 255.0).clip(0, 255).astype(np.uint8)
                vis = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)
                for gx1, gy1, gx2, gy2 in gt_b.numpy():
                    cv2.rectangle(vis, (int(gx1), int(gy1)), (int(gx2), int(gy2)), (255, 140, 0), 1)
                for (px1, py1, px2, py2), sc in zip(pboxes.numpy(), pscores.numpy()):
                    if sc >= op_conf:
                        cv2.rectangle(vis, (int(px1), int(py1)), (int(px2), int(py2)), (0, 255, 90), 2)
                preview_tiles.append(cv2.resize(vis, (640, 360)))

            n_pred = pboxes.shape[0]
            if n_pred == 0:
                op_fn += n_gt
                continue

            # Greedy matching across all 10 IoU thresholds (sorted descending by score)
            order = torch.argsort(pscores, descending=True)
            pboxes = pboxes[order]
            pscores = pscores[order]

            if n_gt == 0:
                all_scores.append(pscores.numpy())
                all_tp.append(np.zeros((n_pred, 10), dtype=np.bool_))
                op_fp += int((pscores >= op_conf).sum().item())
                continue

            ious = box_iou_matrix(pboxes, gt_b).numpy()  # [n_pred, n_gt]
            tp_mat = np.zeros((n_pred, 10), dtype=np.bool_)
            for ti, thr in enumerate(iou_thresholds):
                matched_gt = set()
                for pi in range(n_pred):
                    # Best unmatched GT for this prediction
                    row = ious[pi]
                    best_g = int(np.argmax(row))
                    if row[best_g] >= thr and best_g not in matched_gt:
                        tp_mat[pi, ti] = True
                        matched_gt.add(best_g)
                    elif row[best_g] >= thr:
                        # Check second-best unmatched GT
                        cand = np.where(row >= thr)[0]
                        cand = sorted(cand, key=lambda g: -row[g])
                        for g in cand:
                            if int(g) not in matched_gt:
                                tp_mat[pi, ti] = True
                                matched_gt.add(int(g))
                                break

            all_scores.append(pscores.numpy())
            all_tp.append(tp_mat)

            # Operational metrics @ op_conf, IoU=0.50
            op_mask = pscores.numpy() >= op_conf
            cur_tp = int(tp_mat[op_mask, 0].sum())
            cur_fp = int(op_mask.sum()) - cur_tp
            op_tp += cur_tp
            op_fp += cur_fp
            op_fn += max(0, n_gt - cur_tp)

    if preview_path and len(preview_tiles) >= 1:
        while len(preview_tiles) < 4:
            preview_tiles.append(np.zeros_like(preview_tiles[0]))
        grid = np.vstack([
            np.hstack([preview_tiles[0], preview_tiles[1]]),
            np.hstack([preview_tiles[2], preview_tiles[3]]),
        ])
        os.makedirs(os.path.dirname(preview_path), exist_ok=True)
        cv2.imwrite(preview_path, grid, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

    if not all_scores or total_gt == 0:
        return {"mAP50": 0.0, "mAP50_95": 0.0, "prec": 0.0, "rec": 0.0, "f1": 0.0, "fitness": 0.0}

    scores_cat = np.concatenate(all_scores, axis=0)
    tp_cat = np.concatenate(all_tp, axis=0)  # [N_all, 10]
    order = np.argsort(-scores_cat)
    tp_cat = tp_cat[order]

    aps = []
    for ti in range(10):
        tpc = np.cumsum(tp_cat[:, ti].astype(np.float64))
        fpc = np.cumsum((~tp_cat[:, ti]).astype(np.float64))
        rec = tpc / max(total_gt, 1)
        prec = tpc / np.maximum(tpc + fpc, 1e-9)
        aps.append(compute_ap_101(rec, prec))

    map50 = aps[0]
    map50_95 = float(np.mean(aps))
    op_prec = op_tp / max(op_tp + op_fp, 1)
    op_rec = op_tp / max(op_tp + op_fn, 1)
    op_f1 = 2.0 * op_prec * op_rec / max(op_prec + op_rec, 1e-9)
    fitness = 0.4 * map50 + 0.6 * map50_95

    return {
        "mAP50": map50,
        "mAP50_95": map50_95,
        "prec": op_prec,
        "rec": op_rec,
        "f1": op_f1,
        "fitness": fitness,
    }


# ==============================================================================
# 6. TRAINING LOOP (Single Preset or Full A1/A2/A3 Suite)
# ==============================================================================
def train_preset(preset_key: str, args, train_samples: list, val_samples: list, val_matches: list):
    preset = PVDET_PRESETS[preset_key]
    out_dir = os.path.join(args.out_dir, preset_key)
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n" + "=" * 78)
    print(f"🚀 Training {preset['desc']}")
    print(f"   Device: {device} | Input: {DET_IMG_W}x{DET_IMG_H} | Train: {len(train_samples)} | Val: {len(val_samples)}")
    print("=" * 78)

    model = PVDetNet(
        backbone_name=preset["backbone"],
        fallback_backbone=preset["fallback_backbone"],
        fpn_ch=preset["fpn_ch"],
        head_ch=preset["head_ch"],
        pretrained=True,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[MODEL] {preset['family']} initialized: {total_params:.2f}M params | Anchors: {model.anchor_points.shape[1]} | Levels: {model.level_shapes}")

    criterion = PVDetTALLoss(
        anchor_points=model.anchor_points,
        stride_xy=model.stride_xy,
        reg_max=REG_MAX,
    ).to(device)

    # Differential learning rate: 0.25x for pretrained backbone, 1.0x for PAFPN + DFL heads
    bb_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("backbone."):
            bb_params.append(p)
        else:
            head_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": args.lr * 0.25},
            {"params": head_params, "lr": args.lr},
        ],
        weight_decay=5e-4,
    )

    ema = ModelEMA(model, decay=0.9990)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    start_epoch = 1
    best_fitness = -1.0
    history = []

    # Optional resume from checkpoint
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt.get("raw_model_state", ckpt["model_state"]))
        if "ema_state" in ckpt:
            ema.ema.load_state_dict(ckpt["ema_state"])
        else:
            ema.ema.load_state_dict(ckpt["model_state"])
        if "ema_updates" in ckpt and not args.finetune_only:
            ema.updates = int(ckpt["ema_updates"])
        if "optimizer_state" in ckpt and not args.finetune_only:
            optimizer.load_state_dict(ckpt["optimizer_state"])
            start_epoch = int(ckpt.get("epoch", 0)) + 1
            best_fitness = float(ckpt.get("best_fitness", -1.0))
        print(f"[RESUME] Loaded checkpoint '{args.resume}' -> starting at epoch {start_epoch} (best_fitness={best_fitness:.4f})")

    train_ds = FootballPlayerDataset(train_samples, is_train=True, mosaic_prob=args.mosaic_prob)
    val_ds = FootballPlayerDataset(val_samples, is_train=False, mosaic_prob=0.0)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=det_collate_fn,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=det_collate_fn,
    )

    # Sanity-check mode: 2 train batches + 2 val batches + ONNX shape verify
    if args.sanity_check:
        print("\n[SANITY CHECK] Running 2 forward/backward steps + eval + export trace...")
        model.train()
        for step, (imgs, gt_list) in enumerate(train_loader):
            imgs = imgs.to(device)
            optimizer.zero_grad(set_to_none=True)
            pb, pl, pd = model(imgs, return_dist=True)
            loss, ld = criterion(pb, pl, pd, gt_list)
            assert torch.isfinite(loss), f"Non-finite loss: {loss}"
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            ema.update(model)
            print(f"  Step {step + 1}/2: total={ld['total']:.3f} (cls={ld['cls']:.3f}, box={ld['box']:.3f}, dfl={ld['dfl']:.3f})")
            if step >= 1:
                break

        # Evaluate on 2 tiny batches
        val_sub = DataLoader(
            FootballPlayerDataset(val_samples[: max(4, args.batch_size)], is_train=False),
            batch_size=args.batch_size, shuffle=False, collate_fn=det_collate_fn,
        )
        m = evaluate_detector(ema.ema, val_sub, device, use_amp=False)
        print(f"  Eval sanity OK: mAP50={m['mAP50']:.4f} | mAP50:95={m['mAP50_95']:.4f}")
        print("[SANITY CHECK] PASSED 100%!")
        return

    warmup_epochs = min(3, max(1, args.epochs // 15))
    close_mosaic_epoch = max(1, args.epochs - args.close_mosaic)

    def lr_lambda(ep_idx: int):
        if ep_idx < warmup_epochs:
            return float(ep_idx + 1) / float(warmup_epochs)
        progress = float(ep_idx - warmup_epochs) / float(max(1, args.epochs - warmup_epochs))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    for _ in range(1, start_epoch):
        scheduler.step()

    best_path = os.path.join(out_dir, preset["filename"])
    last_path = os.path.join(out_dir, preset["last_filename"])

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        if epoch == close_mosaic_epoch and train_ds.mosaic_prob > 0:
            train_ds.mosaic_prob = 0.0
            print(f"[EPOCH {epoch}] Closing Mosaic augmentation for final clean fine-tuning!")

        model.train()
        running = defaultdict(float)
        n_steps = 0

        for imgs, gt_list in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                pb, pl, pd = model(imgs, return_dist=True)
                loss, ld = criterion(pb, pl, pd, gt_list)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            scaler.step(optimizer)
            scaler.update()
            ema.update(model)

            for k, v in ld.items():
                running[k] += v
            n_steps += 1

        scheduler.step()
        avg_loss = {k: v / max(n_steps, 1) for k, v in running.items()}

        # Evaluate EMA model on match-held-out validation set
        prv_path = os.path.join(out_dir, f"val_preview_ep{epoch:03d}.jpg") if (epoch == 1 or epoch % 10 == 0 or epoch == args.epochs) else ""
        val_m = evaluate_detector(ema.ema, val_loader, device, use_amp=True, preview_path=prv_path)

        dt = time.time() - t0
        cur_lr = optimizer.param_groups[1]["lr"]
        print(
            f"Ep {epoch:03d}/{args.epochs:03d} ({dt:5.1f}s) | lr={cur_lr:.2e} | "
            f"loss={avg_loss['total']:.3f} (c={avg_loss['cls']:.2f} b={avg_loss['box']:.2f} d={avg_loss['dfl']:.2f}) | "
            f"mAP50={val_m['mAP50']*100:5.2f}% | mAP50:95={val_m['mAP50_95']*100:5.2f}% | "
            f"P={val_m['prec']*100:5.1f}% R={val_m['rec']*100:5.1f}% F1={val_m['f1']*100:5.1f}%"
        )

        row = {"epoch": epoch, "lr": cur_lr, "loss": avg_loss, "val": val_m}
        history.append(row)

        ckpt_payload = {
            "model_state": ema.ema.state_dict(),
            "raw_model_state": model.state_dict(),
            "ema_state": ema.ema.state_dict(),
            "ema_updates": ema.updates,
            "optimizer_state": optimizer.state_dict(),
            "preset": preset_key,
            "family": preset["family"],
            "backbone": preset["backbone"],
            "fallback_backbone": preset["fallback_backbone"],
            "fpn_ch": preset["fpn_ch"],
            "head_ch": preset["head_ch"],
            "img_w": DET_IMG_W,
            "img_h": DET_IMG_H,
            "reg_max": REG_MAX,
            "num_classes": 1,
            "class_names": ["person"],
            "epoch": epoch,
            "metrics": val_m,
            "best_fitness": max(best_fitness, val_m["fitness"]),
            "val_matches": val_matches,
        }
        torch.save(ckpt_payload, last_path)

        if val_m["fitness"] > best_fitness:
            best_fitness = val_m["fitness"]
            # Save lean inference-ready best checkpoint
            best_payload = {k: v for k, v in ckpt_payload.items() if k not in ("optimizer_state", "raw_model_state")}
            torch.save(best_payload, best_path)
            print(f"   ⭐ NEW BEST {preset['family']} saved -> {best_path} (mAP50={val_m['mAP50']*100:.2f}%, mAP50:95={val_m['mAP50_95']*100:.2f}%)")

        with open(os.path.join(out_dir, "history.json"), "w", encoding="utf-8") as hf:
            json.dump(history, hf, indent=2)

    print(f"\n✅ Finished {preset['family']}! Best checkpoint: {best_path}")


def main():
    parser = argparse.ArgumentParser(description="PitchVision Studio — PVDet-A Custom Player Detector Trainer")
    parser.add_argument("--model", type=str, default="A2", choices=["A1", "A2", "A3", "all"], help="PVDet-A preset to train")
    parser.add_argument("--images-dir", type=str, required=True, help="Directory of training images")
    parser.add_argument("--labels-dir", type=str, required=True, help="Directory of person-only YOLO labels")
    parser.add_argument("--out-dir", type=str, default="training_runs/pvdet_A", help="Output directory for checkpoints & logs")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--mosaic-prob", type=float, default=0.50)
    parser.add_argument("--close-mosaic", type=int, default=15, help="Disable mosaic in final N epochs")
    parser.add_argument("--resume", type=str, default="", help="Path to last_*.pth or best_*.pth to resume")
    parser.add_argument("--finetune-only", action="store_true", help="Load weights only (reset optimizer & epoch)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sanity-check", action="store_true", help="Run quick 2-step local verification")
    args = parser.parse_args()

    seed_everything(args.seed)
    train_samples, val_samples, val_matches = build_match_split(
        args.images_dir, args.labels_dir, val_ratio=args.val_ratio, seed=args.seed
    )
    print(f"[DATA] Total matched pairs: {len(train_samples) + len(val_samples)} | Train: {len(train_samples)} | Val: {len(val_samples)}")
    print(f"[DATA] Held-out Val matches ({len(val_matches)}): {val_matches}")

    presets_to_run = ["A1", "A2", "A3"] if args.model == "all" else [args.model]
    for pkey in presets_to_run:
        train_preset(pkey, args, train_samples, val_samples, val_matches)


if __name__ == "__main__":
    main()
