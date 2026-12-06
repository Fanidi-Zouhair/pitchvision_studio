"""
PitchVision Studio — V2 Master Training Script (Model E: RepViT-M0.9 + Bi-FPN + SafeGAU + Raw SimCC 512x288)
=============================================================================================================
100% plug-and-play compatible with:
  - import_models_from_downloads.py  (OpenVINO FP16 converter)
  - backend/engine/pitch_detector.py (PitchPoseDetectorOV V2 Raw SimCC 3-output decoder)

Key Features:
  1. Exact PitchVisionV2Net architecture (512x288 16:9, 33 FIFA Keypoints, 1024x576 SimCC bins, tau=0.1).
  2. Zero-Leakage Match-Aware Train/Val Split (groups frames by match prefix, stratified Botola + Europe).
  3. Domain-Aware Augmentation Policy:
       - Horizontal Flip (p=0.5) with exact 33-point mirror ID swap (P1<->P22, P2<->P21, ..., P13<->P15).
       - Gentle Random Affine (scale, shift, ±5 deg rotation) with automatic out-of-bounds masking.
       - Botola / CAF matches : 20% Clean | 45% Preset 1 (Light) | 35% Preset 2 (Balanced) | 0% Preset 3.
       - European / Intl      : 15% Clean | 40% Preset 1 (Light) | 35% Preset 2 (Balanced) | 10% Preset 3 (Hardcore).
  4. SOTA SimCC KL-Divergence Loss + Sub-pixel SmoothL1 Coordinate Loss + Visibility BCE Loss.
  5. Model EMA + Differential LR AdamW + Cosine Warmup + CUDA AMP + Exact PitchPoseDetectorOV Eval Metrics.

Usage (Google Colab / Kaggle / Local GPU):
  pip install -q timm opencv-python-headless
  python train_pitchvision_v2.py --data-dir dataset_hub/data --epochs 60 --batch-size 32

Fine-tuning from existing Model E weights:
  python train_pitchvision_v2.py --data-dir dataset_hub/data --resume best_model_E_v2_repvit_simcc_512x288.pth --lr 2e-4 --epochs 45

Quick local verification (2 batches):
  python train_pitchvision_v2.py --data-dir dataset_hub/data --sanity-check
"""

import os
import sys
import math
import time
import copy
import json
import random
import argparse
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ==============================================================================
# 1. CONSTANTS & 33-KEYPOINT SYMMETRY MAP
# ==============================================================================
NUM_KPTS = 33
V2_IMG_W = 512
V2_IMG_H = 288
V2_BINS_X = V2_IMG_W * 2   # 1024
V2_BINS_Y = V2_IMG_H * 2   # 576
V2_SIMCC_TAU = 0.1
K_RADIUS = 2               # Matches PitchPoseDetectorOV(k_radius=2)

# 3-Tier V2 Master Model Lineup (Family F — all 512x288 Raw SimCC, 100% OpenVINO & PitchPoseDetectorOV compatible)
MODEL_PRESETS = {
    "m0_9": {
        "family": "F1",
        "backbone": "repvit_m0_9.dist_450e_in1k",
        "filename": "best_model_F1_repvit_m0_9_512x288.pth",
        "ov_filename": "model_F1_fp16.xml",
        "desc": "Model F1 — RepViT-M0.9 (~6.0M) | Ultra-Fast Real-Time",
    },
    "m1_5": {
        "family": "F2",
        "backbone": "repvit_m1_5.dist_450e_in1k",
        "filename": "best_model_F2_repvit_m1_5_512x288.pth",
        "ov_filename": "model_F2_fp16.xml",
        "desc": "Model F2 — RepViT-M1.5 (~14.9M) | Balanced Speed + High Accuracy",
    },
    "convnext_tiny": {
        "family": "F3",
        "backbone": "convnext_tiny.fb_in22k_ft_in1k",
        "filename": "best_model_F3_convnext_tiny_512x288.pth",
        "ov_filename": "model_F3_fp16.xml",
        "desc": "Model F3 — ConvNeXt-Tiny IN22k (~29.1M) | Max Accuracy + Ensemble Diversity",
    },
}

# Exact Left <-> Right FIFA 33-keypoint mirror mapping (1-indexed)
FLIP_MAP_33 = {
    1: 22, 22: 1,
    2: 21, 21: 2,
    3: 20, 20: 3,
    4: 19, 19: 4,
    5: 18, 18: 5,
    6: 17, 17: 6,
    7: 26, 26: 7,
    8: 24, 24: 8,
    9: 23, 23: 9,
    10: 25, 25: 10,
    11: 11,
    12: 12,
    13: 15, 15: 13,
    14: 14,
    16: 16,
    27: 30, 30: 27,
    28: 29, 29: 28,
    31: 32, 32: 31,
    33: 33,
}

# Known Botola Pro & CAF match filename prefixes (already have natural glare / broadcast compression)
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
# 2. EXACT V2 MASTER ARCHITECTURE (Matches import_models_from_downloads.py)
# ==============================================================================
class DWConvBNAct(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, k, stride=s, padding=k // 2, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn2(self.pw(self.act(self.bn1(self.dw(x))))))


class SafeGAU(nn.Module):
    def __init__(self, dim=256, expand=2, qk_dim=128, eps=1e-5):
        super().__init__()
        hidden = dim * expand
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))
        self.uv = nn.Linear(dim, hidden * 2 + qk_dim, bias=False)
        self.q_scale = nn.Parameter(torch.ones(qk_dim))
        self.q_bias = nn.Parameter(torch.zeros(qk_dim))
        self.k_scale = nn.Parameter(torch.ones(qk_dim))
        self.k_bias = nn.Parameter(torch.zeros(qk_dim))
        self.out = nn.Linear(hidden, dim, bias=False)
        self.qk_dim = qk_dim
        self.hidden = hidden

    def forward(self, x):
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        xn = x * rms * self.scale
        u, v, z = self.uv(xn).split([self.hidden, self.hidden, self.qk_dim], dim=-1)
        u = F.silu(u)
        v = F.silu(v)
        q = z * self.q_scale + self.q_bias
        k = z * self.k_scale + self.k_bias
        attn = F.relu(torch.matmul(q, k.transpose(-1, -2)) * (self.qk_dim ** -0.5)).pow(2) / float(x.shape[1])
        return x + self.out(u * torch.matmul(attn, v))


class PitchVisionV2Net(nn.Module):
    def __init__(self, backbone_name="repvit_m0_9.dist_450e_in1k", num_kpts=NUM_KPTS, pretrained=True):
        super().__init__()
        try:
            import timm
        except ImportError:
            raise ImportError("PitchVisionV2Net requires 'timm'. Install it with: pip install -q timm")

        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        try:
            self.backbone = timm.create_model(backbone_name, pretrained=pretrained, features_only=True)
        except Exception:
            self.backbone = timm.create_model("repvit_m0_9", pretrained=pretrained, features_only=True)

        with torch.no_grad():
            feats = self.backbone(torch.zeros(1, 3, V2_IMG_H, V2_IMG_W))
        c3, c4, c5 = feats[-3].shape[1], feats[-2].shape[1], feats[-1].shape[1]
        h4, w4 = feats[-2].shape[2], feats[-2].shape[3]

        self.lat5 = nn.Sequential(nn.Conv2d(c5, 96, 1, bias=False), nn.BatchNorm2d(96), nn.SiLU(True))
        self.lat4 = nn.Sequential(nn.Conv2d(c4, 96, 1, bias=False), nn.BatchNorm2d(96), nn.SiLU(True))
        self.lat3 = nn.Sequential(nn.Conv2d(c3, 64, 1, bias=False), nn.BatchNorm2d(64), nn.SiLU(True))

        self.p4_refine = DWConvBNAct(96, 96, k=3, s=1)
        self.p4_to_p3 = nn.Sequential(nn.Conv2d(96, 64, 1, bias=False), nn.BatchNorm2d(64))
        self.p3_refine = DWConvBNAct(64, 64, k=3, s=1)
        self.p3_down = DWConvBNAct(64, 96, k=3, s=2)

        self.kpt_conv = nn.Sequential(
            nn.Conv2d(96, num_kpts, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm2d(num_kpts),
            nn.SiLU(inplace=True),
        )
        self.token_proj = nn.Sequential(nn.Linear(h4 * w4, 256), nn.SiLU(inplace=True), nn.Dropout(0.10))
        self.gau = SafeGAU(dim=256, expand=2, qk_dim=128)

        self.head_x = nn.Linear(256, V2_BINS_X)
        self.head_y = nn.Linear(256, V2_BINS_Y)
        self.head_vis = nn.Linear(256, 1)

    def forward(self, x):
        x = (x - self.img_mean) / self.img_std
        feats = self.backbone(x)
        f3, f4, f5 = feats[-3], feats[-2], feats[-1]

        l5 = self.lat5(f5)
        p4 = self.p4_refine(self.lat4(f4) + F.interpolate(l5, size=f4.shape[-2:], mode="bilinear", align_corners=False))
        p3 = self.p3_refine(self.lat3(f3) + F.interpolate(self.p4_to_p3(p4), size=f3.shape[-2:], mode="bilinear", align_corners=False))
        fused = p4 + self.p3_down(p3)

        k = self.kpt_conv(fused).flatten(2)
        k = self.gau(self.token_proj(k))
        return self.head_x(k), self.head_y(k), self.head_vis(k).squeeze(-1)


# ==============================================================================
# 3. DOMAIN-AWARE SMART AUGMENTATION PIPELINE
# ==============================================================================
class PitchAugmentor:
    """
    Domain-aware on-the-fly augmentor:
      - Horizontal Flip (p=0.5) + exact 33-point ID mirror swap.
      - Gentle Affine (scale 0.90..1.10, shift ±5%, rotation ±5 deg).
      - Photometric / Broadcast degradation presets:
          * Botola / CAF : 20% Clean | 45% Preset 1 (Light) | 35% Preset 2 (Balanced)
          * Europe / Intl: 15% Clean | 40% Preset 1 (Light) | 35% Preset 2 (Balanced) | 10% Preset 3 (Hardcore)
    """

    def __init__(self, img_w=V2_IMG_W, img_h=V2_IMG_H):
        self.img_w = img_w
        self.img_h = img_h

    def _apply_hflip(self, img: np.ndarray, kpts: np.ndarray, vis: np.ndarray):
        img_f = cv2.flip(img, 1)
        new_kpts = np.zeros_like(kpts)
        new_vis = np.zeros_like(vis)
        for old_id, new_id in FLIP_MAP_33.items():
            oi, ni = old_id - 1, new_id - 1
            if vis[oi] > 0.5:
                new_kpts[ni, 0] = 1.0 - kpts[oi, 0]
                new_kpts[ni, 1] = kpts[oi, 1]
                new_vis[ni] = 1.0
        return img_f, new_kpts, new_vis

    def _apply_affine(self, img: np.ndarray, kpts: np.ndarray, vis: np.ndarray):
        h, w = img.shape[:2]
        angle = random.uniform(-5.0, 5.0)
        scale = random.uniform(0.90, 1.10)
        tx = random.uniform(-0.05, 0.05) * w
        ty = random.uniform(-0.05, 0.05) * h

        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
        M[0, 2] += tx
        M[1, 2] += ty

        img_w = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        new_kpts = np.zeros_like(kpts)
        new_vis = np.zeros_like(vis)
        for i in range(NUM_KPTS):
            if vis[i] > 0.5:
                px = kpts[i, 0] * w
                py = kpts[i, 1] * h
                nx = (M[0, 0] * px + M[0, 1] * py + M[0, 2]) / w
                ny = (M[1, 0] * px + M[1, 1] * py + M[1, 2]) / h
                if 0.004 <= nx <= 0.996 and 0.004 <= ny <= 0.996:
                    new_kpts[i, 0] = nx
                    new_kpts[i, 1] = ny
                    new_vis[i] = 1.0
        return img_w, new_kpts, new_vis

    def _apply_preset(self, img: np.ndarray, preset: int) -> np.ndarray:
        """
        preset == 0: Clean
        preset == 1: Light & Realistic
        preset == 2: Balanced (Recommended)
        preset == 3: Hardcore (applied sparingly ONLY on European/Intl matches)
        """
        if preset == 0:
            return img

        out = img.copy()
        h, w = out.shape[:2]

        if preset == 1:
            # 1. Light motion blur (40% prob)
            if random.random() < 0.40:
                k = random.choice([3, 5, 7])
                kernel = np.zeros((k, k), dtype=np.float32)
                kernel[k // 2, :] = 1.0 / k
                out = cv2.filter2D(out, -1, kernel)
            # 2. Gentle lighting / shadow gradient (60% prob)
            if random.random() < 0.60:
                lo, hi = random.uniform(0.82, 0.92), random.uniform(1.06, 1.18)
                X = np.linspace(lo, hi, w, dtype=np.float32)
                if random.random() < 0.5:
                    X = X[::-1]
                out = np.clip(out.astype(np.float32) * X[None, :, None], 0, 255).astype(np.uint8)
            # 3. Mild HSV grass/exposure jitter (50% prob)
            if random.random() < 0.50:
                hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
                hsv[:, :, 0] = (hsv[:, :, 0] + random.uniform(-6, 6)) % 180
                hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.85, 1.15), 0, 255)
                hsv[:, :, 2] = np.clip(hsv[:, :, 2] * random.uniform(0.88, 1.12), 0, 255)
                out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
            # 4. Mild noise or JPEG compression (40% prob)
            if random.random() < 0.40:
                q = random.randint(45, 75)
                _, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
                out = cv2.imdecode(enc, 1)
            # 5. Small player-like occlusion cutout (30% prob)
            if random.random() < 0.30:
                cw = int(w * random.uniform(0.03, 0.06))
                ch = int(h * random.uniform(0.07, 0.14))
                x1 = random.randint(0, max(0, w - cw))
                y1 = random.randint(0, max(0, h - ch))
                col = tuple(random.randint(15, 65) for _ in range(3))
                cv2.rectangle(out, (x1, y1), (x1 + cw, y1 + ch), col, -1)

        elif preset == 2:
            # 1. Medium motion blur (55% prob)
            if random.random() < 0.55:
                k = random.choice([5, 7, 9, 11])  # scaled for 512x288
                kernel = np.zeros((k, k), dtype=np.float32)
                kernel[k // 2, :] = 1.0 / k
                out = cv2.filter2D(out, -1, kernel)
            # 2. Sun glare + stadium shadow gradient (70% prob)
            if random.random() < 0.70:
                lo, hi = random.uniform(0.60, 0.78), random.uniform(1.20, 1.40)
                Y, X = np.ogrid[:h, :w]
                if random.random() < 0.5:
                    grad = (hi - (hi - lo) * (X / float(w)))[:, :, None]
                else:
                    grad = (lo + (hi - lo) * (X / float(w)))[:, :, None]
                gx, gy = random.uniform(0.15, 0.85) * w, random.uniform(0.10, 0.45) * h
                glare_s = random.uniform(35.0, 85.0)
                glare = np.exp(-((X - gx) ** 2 + (Y - gy) ** 2) / (2.0 * (w * 0.20) ** 2))[:, :, None] * glare_s
                out = np.clip(out.astype(np.float32) * grad + glare, 0, 255).astype(np.uint8)
            # 3. Downscale + ISO noise + medium JPEG compression (60% prob)
            if random.random() < 0.60:
                if random.random() < 0.5:
                    sf = random.uniform(0.55, 0.80)
                    small = cv2.resize(out, (int(w * sf), int(h * sf)), interpolation=cv2.INTER_LINEAR)
                    out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
                noise = np.random.normal(0, random.uniform(6.0, 14.0), out.shape).astype(np.float32)
                out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
                q = random.randint(25, 50)
                _, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
                out = cv2.imdecode(enc, 1)
            # 4. Grass hue/saturation variation (65% prob)
            if random.random() < 0.65:
                hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
                hsv[:, :, 0] = (hsv[:, :, 0] + random.uniform(-12, 12)) % 180
                hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.70, 1.25), 0, 255)
                hsv[:, :, 2] = np.clip(hsv[:, :, 2] * random.uniform(0.80, 1.18), 0, 255)
                out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
            # 5. 1-2 occlusion blocks simulating players/overlays (45% prob)
            if random.random() < 0.45:
                for _ in range(random.randint(1, 2)):
                    cw = int(w * random.uniform(0.04, 0.08))
                    ch = int(h * random.uniform(0.10, 0.20))
                    x1 = random.randint(0, max(0, w - cw))
                    y1 = random.randint(0, max(0, h - ch))
                    col = tuple(random.randint(15, 70) for _ in range(3))
                    cv2.rectangle(out, (x1, y1), (x1 + cw, y1 + ch), col, -1)

        elif preset == 3:
            # Hardcore stress-test (European HD matches only, ~10% share)
            if random.random() < 0.70:
                k = random.choice([9, 13, 17])  # scaled for 512x288
                kernel = np.zeros((k, k), dtype=np.float32)
                kernel[k // 2, :] = 1.0 / k
                out = cv2.filter2D(out, -1, kernel)
            if random.random() < 0.85:
                lo, hi = random.uniform(0.42, 0.60), random.uniform(1.35, 1.65)
                Y, X = np.ogrid[:h, :w]
                grad = (hi - (hi - lo) * (X / float(w)))[:, :, None] if random.random() < 0.5 else (lo + (hi - lo) * (X / float(w)))[:, :, None]
                gx, gy = random.uniform(0.15, 0.85) * w, random.uniform(0.10, 0.45) * h
                glare = np.exp(-((X - gx) ** 2 + (Y - gy) ** 2) / (2.0 * (w * 0.20) ** 2))[:, :, None] * random.uniform(85.0, 135.0)
                out = np.clip(out.astype(np.float32) * grad + glare, 0, 255).astype(np.uint8)
            sf = random.uniform(0.35, 0.55)
            small = cv2.resize(out, (int(w * sf), int(h * sf)), interpolation=cv2.INTER_LINEAR)
            out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
            noise = np.random.normal(0, random.uniform(14.0, 24.0), out.shape).astype(np.float32)
            out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            q = random.randint(14, 28)
            _, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
            out = cv2.imdecode(enc, 1)
            if random.random() < 0.70:
                hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
                hsv[:, :, 0] = (hsv[:, :, 0] + random.uniform(-16, 16)) % 180
                hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.65, 1.30), 0, 255)
                out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
            if random.random() < 0.50:
                for _ in range(2):
                    cw = int(w * random.uniform(0.05, 0.10))
                    ch = int(h * random.uniform(0.12, 0.22))
                    x1 = random.randint(0, max(0, w - cw))
                    y1 = random.randint(0, max(0, h - ch))
                    col = tuple(random.randint(15, 60) for _ in range(3))
                    cv2.rectangle(out, (x1, y1), (x1 + cw, y1 + ch), col, -1)

        return out

    def __call__(self, img_bgr: np.ndarray, kpts: np.ndarray, vis: np.ndarray, is_botola: bool):
        # Resize first to 512x288 for fast, consistent photometric augmentations
        img = cv2.resize(img_bgr, (self.img_w, self.img_h), interpolation=cv2.INTER_LINEAR)

        # 1. Horizontal Flip + 33-point ID mirror swap (50%)
        if random.random() < 0.50:
            img, kpts, vis = self._apply_hflip(img, kpts, vis)

        # 2. Gentle Affine (scale, shift, rotation) (60%)
        if random.random() < 0.60:
            img, kpts, vis = self._apply_affine(img, kpts, vis)

        # 3. Domain-Aware Photometric Preset Mix
        r = random.random()
        if is_botola:
            # Botola/CAF: 20% Clean | 45% Preset 1 | 35% Preset 2 (NO Preset 3)
            if r < 0.20:
                preset = 0
            elif r < 0.65:
                preset = 1
            else:
                preset = 2
        else:
            # European/Intl: 15% Clean | 40% Preset 1 | 35% Preset 2 | 10% Preset 3 (Hardcore)
            if r < 0.15:
                preset = 0
            elif r < 0.55:
                preset = 1
            elif r < 0.90:
                preset = 2
            else:
                preset = 3

        img = self._apply_preset(img, preset)
        return img, kpts, vis


# ==============================================================================
# 4. DATASET & STRATIFIED MATCH-AWARE SPLIT
# ==============================================================================
def build_match_aware_split(data_dir: str, val_ratio: float = 0.15, seed: int = 42):
    """
    Groups all images by match prefix so NO match leaks across Train and Val.
    Stratifies so both Botola/CAF and European/Intl matches appear in Val.
    """
    img_dir = os.path.join(data_dir, "images")
    lbl_dir = os.path.join(data_dir, "labels")
    all_imgs = sorted([f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".png", ".jpeg"))])

    by_match = defaultdict(list)
    for f in all_imgs:
        stem = os.path.splitext(f)[0]
        lbl_p = os.path.join(lbl_dir, f"{stem}.txt")
        if os.path.exists(lbl_p):
            by_match[get_match_prefix(f)].append((os.path.join(img_dir, f), lbl_p, get_match_prefix(f)))

    botola_matches = sorted([m for m in by_match if is_botola_or_caf(m)])
    euro_matches = sorted([m for m in by_match if not is_botola_or_caf(m)])

    rng = random.Random(seed)
    rng.shuffle(botola_matches)
    rng.shuffle(euro_matches)

    def pick_val(match_list, target_ratio):
        total_n = sum(len(by_match[m]) for m in match_list)
        target_n = int(total_n * target_ratio)
        val_m, acc = [], 0
        for m in match_list:
            cnt = len(by_match[m])
            # Stop if adding this match overshoots target_n more than stopping now (once we have >= 1 match)
            if val_m and abs((acc + cnt) - target_n) > abs(acc - target_n):
                continue
            if acc < target_n and len(val_m) < max(1, len(match_list) - 1):
                val_m.append(m)
                acc += cnt
        return set(val_m)

    val_matches = pick_val(botola_matches, val_ratio) | pick_val(euro_matches, val_ratio)

    train_samples, val_samples = [], []
    for m, items in by_match.items():
        if m in val_matches:
            val_samples.extend(items)
        else:
            train_samples.extend(items)

    return train_samples, val_samples, sorted(list(val_matches))


class PitchKeypointDataset(Dataset):
    def __init__(self, samples: list, is_train: bool = True, sigma_x: float = 6.0, sigma_y: float = 4.5):
        self.samples = samples
        self.is_train = is_train
        self.augmentor = PitchAugmentor(V2_IMG_W, V2_IMG_H) if is_train else None
        self.sigma_x = sigma_x
        self.sigma_y = sigma_y
        self.bins_x = np.arange(V2_BINS_X, dtype=np.float32)
        self.bins_y = np.arange(V2_BINS_Y, dtype=np.float32)

    def __len__(self):
        return len(self.samples)

    def _read_label(self, lbl_path: str):
        kpts = np.zeros((NUM_KPTS, 2), dtype=np.float32)
        vis = np.zeros((NUM_KPTS,), dtype=np.float32)
        with open(lbl_path, "r", encoding="utf-8") as f:
            parts = f.read().strip().split()
        if len(parts) >= 5 + NUM_KPTS * 3:
            vals = parts[5:]
            for i in range(NUM_KPTS):
                idx = i * 3
                x = float(vals[idx])
                y = float(vals[idx + 1])
                v = int(float(vals[idx + 2]))
                if v > 0 and (x > 0.0 or y > 0.0):
                    kpts[i, 0] = np.clip(x, 0.0, 1.0)
                    kpts[i, 1] = np.clip(y, 0.0, 1.0)
                    vis[i] = 1.0
        return kpts, vis

    def _make_simcc_targets(self, kpts: np.ndarray, vis: np.ndarray):
        tx = np.zeros((NUM_KPTS, V2_BINS_X), dtype=np.float32)
        ty = np.zeros((NUM_KPTS, V2_BINS_Y), dtype=np.float32)
        for i in range(NUM_KPTS):
            if vis[i] > 0.5:
                mx = kpts[i, 0] * (V2_BINS_X - 1)
                my = kpts[i, 1] * (V2_BINS_Y - 1)
                gx = np.exp(-0.5 * ((self.bins_x - mx) / self.sigma_x) ** 2)
                gy = np.exp(-0.5 * ((self.bins_y - my) / self.sigma_y) ** 2)
                tx[i] = gx / (gx.sum() + 1e-8)
                ty[i] = gy / (gy.sum() + 1e-8)
        return tx, ty

    def __getitem__(self, idx):
        img_path, lbl_path, match_pref = self.samples[idx]
        img = cv2.imread(img_path)
        if img is None:
            raise RuntimeError(f"Failed to read image: {img_path}")
        kpts, vis = self._read_label(lbl_path)

        if self.is_train:
            img, kpts, vis = self.augmentor(img, kpts, vis, is_botola=is_botola_or_caf(match_pref))
        else:
            img = cv2.resize(img, (V2_IMG_W, V2_IMG_H), interpolation=cv2.INTER_LINEAR)

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy((rgb.astype(np.float32) / 255.0).transpose(2, 0, 1))

        tx, ty = self._make_simcc_targets(kpts, vis)
        return (
            tensor,
            torch.from_numpy(kpts),
            torch.from_numpy(vis),
            torch.from_numpy(tx),
            torch.from_numpy(ty),
        )


# ==============================================================================
# 5. SOTA SIMCC + SUB-PIXEL COORDINATE + VISIBILITY LOSS
# ==============================================================================
class PitchSimCCLoss(nn.Module):
    def __init__(self, tau: float = V2_SIMCC_TAU, coord_weight: float = 20.0, vis_weight: float = 1.5):
        super().__init__()
        self.tau = tau
        self.coord_weight = coord_weight
        self.vis_weight = vis_weight
        self.register_buffer("grid_x", torch.linspace(0.0, 1.0, V2_BINS_X).view(1, 1, -1))
        self.register_buffer("grid_y", torch.linspace(0.0, 1.0, V2_BINS_Y).view(1, 1, -1))

    def forward(self, lx, ly, vis_logits, gt_kpts, gt_vis, target_x, target_y):
        # Compute loss in FP32 for numerical stability under AMP
        lx = lx.float() / self.tau
        ly = ly.float() / self.tau
        vis_logits = vis_logits.float()

        log_px = F.log_softmax(lx, dim=-1)
        log_py = F.log_softmax(ly, dim=-1)

        # 1. SimCC KL-Divergence Loss (masked on visible keypoints)
        kl_x = -(target_x * log_px).sum(dim=-1)  # [B, 33]
        kl_y = -(target_y * log_py).sum(dim=-1)  # [B, 33]
        vis_mask = gt_vis > 0.5
        denom = vis_mask.float().sum().clamp(min=1.0)
        loss_kl = ((kl_x + kl_y) * vis_mask.float()).sum() / denom

        # 2. Sub-pixel Soft-Argmax SmoothL1 Coordinate Loss
        px = log_px.exp()
        py = log_py.exp()
        pred_x = (px * self.grid_x).sum(dim=-1)
        pred_y = (py * self.grid_y).sum(dim=-1)
        pred_coords = torch.stack([pred_x, pred_y], dim=-1)
        coord_err = F.smooth_l1_loss(pred_coords, gt_kpts, beta=0.005, reduction="none").sum(dim=-1)
        loss_coord = (coord_err * vis_mask.float()).sum() / denom

        # 3. Visibility BCEWithLogitsLoss (mild pos_weight=1.5 to boost rare keypoints)
        loss_vis = F.binary_cross_entropy_with_logits(
            vis_logits, gt_vis, pos_weight=torch.tensor(1.5, device=vis_logits.device)
        )

        total = loss_kl + self.coord_weight * loss_coord + self.vis_weight * loss_vis
        return total, {
            "kl": float(loss_kl.detach()),
            "coord": float(loss_coord.detach()),
            "vis": float(loss_vis.detach()),
        }


# ==============================================================================
# 6. EXACT PITCHPOSEDETECTOROV DECODER & VALIDATION METRICS
# ==============================================================================
@torch.no_grad()
def decode_simcc_topk_np(logits_x: np.ndarray, logits_y: np.ndarray, tau: float = V2_SIMCC_TAU, k_radius: int = K_RADIUS):
    """Identical to PitchPoseDetectorOV._decode_raw_simcc_fp32 for 1:1 deployment parity."""
    lx = logits_x.astype(np.float32) / tau
    ly = logits_y.astype(np.float32) / tau
    px = np.exp(lx - lx.max(axis=-1, keepdims=True))
    px /= (px.sum(axis=-1, keepdims=True) + 1e-8)
    py = np.exp(ly - ly.max(axis=-1, keepdims=True))
    py /= (py.sum(axis=-1, keepdims=True) + 1e-8)

    def local_exp(p):
        B, K, n_bins = p.shape
        peak = p.argmax(axis=-1)
        out = np.empty((B, K), dtype=np.float32)
        for b in range(B):
            for i in range(K):
                lo = max(0, int(peak[b, i]) - k_radius)
                hi = min(n_bins, int(peak[b, i]) + k_radius + 1)
                w = p[b, i, lo:hi]
                out[b, i] = float(np.sum(w * np.arange(lo, hi, dtype=np.float32)) / (w.sum() + 1e-8)) / float(n_bins - 1)
        return out

    return np.stack([local_exp(px), local_exp(py)], axis=-1)


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.998):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(msd[k])


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: PitchSimCCLoss, device: torch.device, max_batches: int = 0):
    model.eval()
    val_loss_sum = 0.0
    n_batches = 0
    px_errors_1080 = []
    tp, fp, fn = 0, 0, 0

    for b_idx, (imgs, gt_kpts, gt_vis, tx, ty) in enumerate(loader):
        if max_batches > 0 and b_idx >= max_batches:
            break
        imgs = imgs.to(device, non_blocking=True)
        gt_kpts_d = gt_kpts.to(device, non_blocking=True)
        gt_vis_d = gt_vis.to(device, non_blocking=True)
        tx_d = tx.to(device, non_blocking=True)
        ty_d = ty.to(device, non_blocking=True)

        lx, ly, vis_logits = model(imgs)
        loss, _ = criterion(lx, ly, vis_logits, gt_kpts_d, gt_vis_d, tx_d, ty_d)
        val_loss_sum += float(loss.item())
        n_batches += 1

        pred_coords = decode_simcc_topk_np(lx.cpu().numpy(), ly.cpu().numpy())
        vis_probs = torch.sigmoid(vis_logits).cpu().numpy()
        gt_k = gt_kpts.numpy()
        gt_v = gt_vis.numpy() > 0.5
        pred_v = vis_probs >= 0.50

        tp += int(np.sum(pred_v & gt_v))
        fp += int(np.sum(pred_v & (~gt_v)))
        fn += int(np.sum((~pred_v) & gt_v))

        # Pixel error at 1920x1080 for all GT visible keypoints
        dx = (pred_coords[..., 0] - gt_k[..., 0]) * 1920.0
        dy = (pred_coords[..., 1] - gt_k[..., 1]) * 1080.0
        dists = np.hypot(dx, dy)
        if gt_v.any():
            px_errors_1080.append(dists[gt_v])

    errs = np.concatenate(px_errors_1080) if px_errors_1080 else np.array([999.0])
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-8, prec + rec)

    return {
        "val_loss": val_loss_sum / max(1, n_batches),
        "mean_px_1080p": float(np.mean(errs)),
        "median_px_1080p": float(np.median(errs)),
        "pck5": float(np.mean(errs <= 5.0) * 100.0),
        "pck10": float(np.mean(errs <= 10.0) * 100.0),
        "pck15": float(np.mean(errs <= 15.0) * 100.0),
        "vis_f1": float(f1 * 100.0),
        "vis_prec": float(prec * 100.0),
        "vis_rec": float(rec * 100.0),
    }


# ==============================================================================
# 7. SINGLE-MODEL TRAINER & 3-MODEL SUITE RUNNER
# ==============================================================================
def train_one_model(model_key: str, args, train_samples: list, val_samples: list, device: torch.device, use_amp: bool):
    preset = MODEL_PRESETS[model_key]
    backbone_name = preset["backbone"]
    model_out_dir = os.path.join(args.out_dir, model_key)
    os.makedirs(model_out_dir, exist_ok=True)

    print("\n" + "=" * 95)
    print(f"  🚀 TRAINING [{model_key.upper()}]: {preset['desc']}")
    print(f"     Backbone : {backbone_name}")
    print(f"     Out dir  : {os.path.abspath(model_out_dir)}")
    print("=" * 95)

    seed_everything(args.seed)
    n_workers = 0 if (args.sanity_check or device.type == "cpu") else args.workers
    bs = 4 if args.sanity_check else args.batch_size

    train_ds = PitchKeypointDataset(train_samples, is_train=True)
    val_ds = PitchKeypointDataset(val_samples, is_train=False)
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=n_workers, pin_memory=use_amp, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=n_workers, pin_memory=use_amp)

    use_pretrained = (not args.no_pretrained) and (not args.resume)
    model = PitchVisionV2Net(backbone_name=backbone_name, pretrained=use_pretrained).to(device)
    if args.resume and os.path.exists(args.resume):
        print(f"  [RESUME] Loading checkpoint: {args.resume}")
        raw_sd = torch.load(args.resume, map_location=device)
        if isinstance(raw_sd, dict) and "state_dict" in raw_sd:
            sd = raw_sd["state_dict"]
        elif isinstance(raw_sd, dict) and "model_state_dict" in raw_sd:
            sd = raw_sd["model_state_dict"]
        else:
            sd = raw_sd
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"  [RESUME] Loaded weights | missing={len(missing)}, unexpected={len(unexpected)}")

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  Model params : {n_params:.2f}M")

    criterion = PitchSimCCLoss(tau=V2_SIMCC_TAU).to(device)
    ema = ModelEMA(model, decay=0.998)

    # Differential LR: backbone 0.25x for ConvNeXt / 0.30x for RepViT, neck+GAU+SimCC head 1.0x
    bb_mult = 0.20 if "convnext" in backbone_name else 0.30
    backbone_params = list(model.backbone.parameters())
    backbone_ids = set(id(p) for p in backbone_params)
    head_params = [p for p in model.parameters() if id(p) not in backbone_ids]
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": args.lr * bb_mult},
        {"params": head_params, "lr": args.lr},
    ], weight_decay=args.weight_decay)

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def lr_lambda(epoch):
        if epoch < args.warmup_epochs:
            return float(epoch + 1) / float(max(1, args.warmup_epochs))
        progress = float(epoch - args.warmup_epochs) / float(max(1, args.epochs - args.warmup_epochs))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_px_err = 9999.0
    best_metrics = {}
    best_path = os.path.join(model_out_dir, preset["filename"])
    history = []
    t_start = time.time()

    total_epochs = 1 if args.sanity_check else args.epochs
    for epoch in range(1, total_epochs + 1):
        t0 = time.time()
        model.train()
        loss_acc, kl_acc, coord_acc, vis_acc = 0.0, 0.0, 0.0, 0.0
        steps = 0

        for b_idx, (imgs, gt_kpts, gt_vis, tx, ty) in enumerate(train_loader):
            if args.sanity_check and b_idx >= 2:
                break
            imgs = imgs.to(device, non_blocking=True)
            gt_kpts = gt_kpts.to(device, non_blocking=True)
            gt_vis = gt_vis.to(device, non_blocking=True)
            tx = tx.to(device, non_blocking=True)
            ty = ty.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                lx, ly, vis_logits = model(imgs)
                loss, parts = criterion(lx, ly, vis_logits, gt_kpts, gt_vis, tx, ty)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
            ema.update(model)

            loss_acc += float(loss.item())
            kl_acc += parts["kl"]
            coord_acc += parts["coord"]
            vis_acc += parts["vis"]
            steps += 1

        scheduler.step()
        eval_model = model if args.sanity_check else ema.ema
        val_metrics = evaluate(eval_model, val_loader, criterion, device, max_batches=(2 if args.sanity_check else 0))
        dt = time.time() - t0

        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[1]["lr"],
            "train_loss": loss_acc / max(1, steps),
            "train_kl": kl_acc / max(1, steps),
            "train_coord": coord_acc / max(1, steps),
            "train_vis": vis_acc / max(1, steps),
            **val_metrics,
            "sec": round(dt, 1),
        }
        history.append(row)

        is_best = val_metrics["mean_px_1080p"] < best_px_err
        if is_best:
            best_px_err = val_metrics["mean_px_1080p"]
            best_metrics = dict(val_metrics)
            torch.save({
                "state_dict": eval_model.state_dict(),
                "backbone_name": backbone_name,
                "img_w": V2_IMG_W,
                "img_h": V2_IMG_H,
                "num_kpts": NUM_KPTS,
                "bins_x": V2_BINS_X,
                "bins_y": V2_BINS_Y,
                "simcc_tau": V2_SIMCC_TAU,
                "best_val_px512": float(val_metrics["mean_px_1080p"] * (512.0 / 1920.0)),
                "best_val_px1080": float(val_metrics["mean_px_1080p"]),
            }, best_path)

        tag = " ★ BEST" if is_best else ""
        print(
            f"  [{model_key}] [Ep {epoch:02d}/{total_epochs:02d}] "
            f"TrLoss={row['train_loss']:.3f} (KL={row['train_kl']:.2f} C={row['train_coord']:.4f} V={row['train_vis']:.3f}) | "
            f"ValPx={val_metrics['mean_px_1080p']:.2f}px (Med={val_metrics['median_px_1080p']:.2f}px) | "
            f"PCK@5={val_metrics['pck5']:.1f}% PCK@10={val_metrics['pck10']:.1f}% | "
            f"VisF1={val_metrics['vis_f1']:.1f}% | {dt:.1f}s{tag}"
        )

        with open(os.path.join(model_out_dir, "history.json"), "w", encoding="utf-8") as hf:
            json.dump(history, hf, indent=2)

    total_min = (time.time() - t_start) / 60.0
    print(f"  ✅ [{model_key}] Done in {total_min:.1f} min | Best Val Error @ 1080p: {best_px_err:.2f}px -> {best_path}")

    if args.export_ov and not args.sanity_check:
        try:
            import openvino as ov
            export_m = PitchVisionV2Net(backbone_name=backbone_name, pretrained=False).cpu().eval()
            ck = torch.load(best_path, map_location="cpu")
            export_m.load_state_dict(ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck)
            dummy = torch.zeros(1, 3, V2_IMG_H, V2_IMG_W)
            ov_model = ov.convert_model(export_m, example_input=dummy)
            xml_out = os.path.join(model_out_dir, preset["ov_filename"])
            ov.save_model(ov_model, xml_out, compress_to_fp16=True)
            print(f"  ✅ OpenVINO FP16 exported: {xml_out}")
        except Exception as e:
            print(f"  [WARN] OpenVINO export skipped: {e}")

    return {
        "model": model_key,
        "backbone": backbone_name,
        "params_m": round(n_params, 2),
        "best_px_1080p": round(best_px_err, 2),
        "median_px_1080p": round(best_metrics.get("median_px_1080p", 999.0), 2),
        "pck5": round(best_metrics.get("pck5", 0.0), 1),
        "pck10": round(best_metrics.get("pck10", 0.0), 1),
        "vis_f1": round(best_metrics.get("vis_f1", 0.0), 1),
        "train_min": round(total_min, 1),
        "checkpoint": best_path,
    }


def main():
    parser = argparse.ArgumentParser(description="Train PitchVision V2 Master 3-Model Suite (RepViT-M0.9, RepViT-M1.5, ConvNeXt-Tiny)")
    parser.add_argument("--model", type=str, default="all", choices=["all", "m0_9", "m1_5", "convnext_tiny"], help="Which model(s) to train (default: all 3)")
    parser.add_argument("--data-dir", type=str, default="dataset_hub/data", help="Path to dataset directory containing images/ and labels/")
    parser.add_argument("--out-dir", type=str, default="training_runs/v2_suite", help="Output directory for checkpoints and leaderboard")
    parser.add_argument("--resume", type=str, default="", help="Optional .pth checkpoint to fine-tune from (single-model mode)")
    parser.add_argument("--epochs", type=int, default=65, help="Total training epochs per model (default: 65)")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size (32 for L4/T4, 64 for A100)")
    parser.add_argument("--lr", type=float, default=5e-4, help="Peak learning rate for head")
    parser.add_argument("--weight-decay", type=float, default=1e-2, help="AdamW weight decay")
    parser.add_argument("--warmup-epochs", type=int, default=3, help="Linear warmup epochs")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Fraction of matches held out for validation")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader workers (2-4 on Colab)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--no-pretrained", action="store_true", help="Do not download pretrained ImageNet backbone weights")
    parser.add_argument("--export-ov", action="store_true", help="Export best model(s) to OpenVINO FP16 XML/BIN after training")
    parser.add_argument("--sanity-check", action="store_true", help="Run 2 train batches + 2 val batches per model to verify end-to-end")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda")

    print("=" * 95)
    print(f"  PITCHVISION V2 MASTER SUITE | Device: {device} | AMP: {use_amp} | Target: {args.model}")
    print(f"  Data dir : {os.path.abspath(args.data_dir)}")
    print(f"  Out dir  : {os.path.abspath(args.out_dir)}")
    print("=" * 95)

    train_samples, val_samples, val_matches = build_match_aware_split(args.data_dir, val_ratio=args.val_ratio, seed=args.seed)
    train_botola = sum(1 for _, _, m in train_samples if is_botola_or_caf(m))
    val_botola = sum(1 for _, _, m in val_samples if is_botola_or_caf(m))
    print(f"  Train images : {len(train_samples)} (Botola/CAF: {train_botola} | Europe/Intl: {len(train_samples) - train_botola})")
    print(f"  Val images   : {len(val_samples)} (Botola/CAF: {val_botola} | Europe/Intl: {len(val_samples) - val_botola})")
    print(f"  Val matches  : {val_matches}")
    print("=" * 95)

    models_to_run = ["m0_9", "m1_5", "convnext_tiny"] if args.model == "all" else [args.model]
    results = []
    for mk in models_to_run:
        res = train_one_model(mk, args, train_samples, val_samples, device, use_amp)
        results.append(res)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Print final leaderboard
    results.sort(key=lambda r: r["best_px_1080p"])
    print("\n" + "=" * 95)
    print("  🏆 FINAL V2 SUITE LEADERBOARD (Sorted by Val Mean Pixel Error @ 1080p)")
    print("=" * 95)
    for rank, r in enumerate(results, 1):
        print(
            f"  #{rank} {r['model']:14s} ({r['params_m']:5.2f}M) | "
            f"ValPx={r['best_px_1080p']:6.2f}px (Med={r['median_px_1080p']:5.2f}px) | "
            f"PCK@5={r['pck5']:5.1f}% | PCK@10={r['pck10']:5.1f}% | VisF1={r['vis_f1']:5.1f}% | {r['train_min']}m"
        )
    print("=" * 95)

    with open(os.path.join(args.out_dir, "leaderboard.json"), "w", encoding="utf-8") as lf:
        json.dump(results, lf, indent=2)


if __name__ == "__main__":
    main()
