"""
PitchVision Studio — Automatic SOTA Teacher Labeler (PnLCalib -> Native 1..33 YOLO-Pose)
========================================================================================
Uses the external SoccerNet Calibration SOTA model (PnLCalib: Dual HRNetV2-w48 +
Points & Lines Non-Linear Refinement, https://github.com/mguti97/PnLCalib) as an
independent Teacher to automatically annotate match videos into a clean `data/` folder.

Output matches PitchVision Studio's EXACT native 1..33 keypoint schema (104 values/line)
so you can upload `data/` straight to Roboflow or train Model E directly!

Quick Start (Test on 10 frames first):
    python auto_label_pnlcalib_teacher.py --video "C:\\Users\\hp\\Videos\\Video Project 2.mp4" --num-frames 10

Full Video Extraction (after verifying data/preview_grid.jpg):
    python auto_label_pnlcalib_teacher.py --video "path/to/match.mp4" --stride 15
"""

import os
import re
import sys
import glob
import math
import json
import yaml
import time
import shutil
import argparse
import subprocess
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image


# ==============================================================================
# 1. VERIFIED NATIVE 1..33 FIFA PITCH COORDINATES (105m x 68m)
#    Matches PitchVision Studio (Models A, B, C, D, E) & dataset3 100%!
# ==============================================================================
NUM_KEYPOINTS = 33
PITCH_L = 105.0
PITCH_W = 68.0

PITCH_COORDS_33 = {
    # --- Left Half (13 pts) ---
    1:  (0.0, 0.0),         # Corner top-left
    2:  (0.0, 13.84),       # 18m top goal-line
    3:  (16.5, 13.84),      # 18m top inside
    4:  (16.5, 54.16),      # 18m bottom inside
    5:  (0.0, 54.16),       # 18m bottom goal-line
    6:  (0.0, 68.0),        # Corner bottom-left
    7:  (0.0, 43.16),       # 6m bottom goal-line
    8:  (0.0, 24.84),       # 6m top goal-line
    9:  (5.5, 24.84),       # 6m top inside
    10: (5.5, 43.16),       # 6m bottom inside
    27: (16.5, 26.69),      # 18m arc top left
    28: (16.5, 41.31),      # 18m arc bottom left
    31: (20.15, 34.0),      # 18m arc tip left

    # --- Center (7 pts) ---
    11: (52.5, 0.0),        # Halfway top
    12: (52.5, 24.85),      # Center circle top
    13: (43.35, 34.0),      # Center circle left
    14: (52.5, 43.15),      # Center circle bottom
    15: (61.65, 34.0),      # Center circle right
    16: (52.5, 68.0),       # Halfway bottom
    33: (52.5, 34.0),       # Center spot

    # --- Right Half (13 pts) ---
    22: (105.0, 0.0),       # Corner top-right
    21: (105.0, 13.84),     # 18m top goal-line
    20: (88.5, 13.84),      # 18m top inside
    19: (88.5, 54.16),      # 18m bottom inside
    18: (105.0, 54.16),     # 18m bottom goal-line
    17: (105.0, 68.0),      # Corner bottom-right
    24: (105.0, 24.84),     # 6m top goal-line
    23: (99.5, 24.84),      # 6m top inside
    26: (105.0, 43.16),     # 6m bottom goal-line
    25: (99.5, 43.16),      # 6m bottom inside
    30: (88.5, 26.69),      # 18m arc top right
    29: (88.5, 41.31),      # 18m arc bottom right
    32: (84.85, 34.0),      # 18m arc tip right
}

FIFA_WIREFRAME_SEGMENTS = [
    ((0, 0), (105, 0)), ((105, 0), (105, 68)), ((105, 68), (0, 68)), ((0, 68), (0, 0)),
    ((52.5, 0), (52.5, 68)),
    ((0, 13.84), (16.5, 13.84)), ((16.5, 13.84), (16.5, 54.16)), ((16.5, 54.16), (0, 54.16)),
    ((0, 24.84), (5.5, 24.84)), ((5.5, 24.84), (5.5, 43.16)), ((5.5, 43.16), (0, 43.16)),
    ((105, 13.84), (88.5, 13.84)), ((88.5, 13.84), (88.5, 54.16)), ((88.5, 54.16), (105, 54.16)),
    ((105, 24.84), (99.5, 24.84)), ((99.5, 24.84), (99.5, 43.16)), ((99.5, 43.16), (105, 43.16)),
]


# ==============================================================================
# 2. AUTO-SETUP: CLONE PNLCALIB REPO + DOWNLOAD OFFICIAL SV_kp & SV_lines WEIGHTS
# ==============================================================================
PNLCALIB_REPO_URL = "https://github.com/mguti97/PnLCalib.git"
PNLCALIB_RELEASES_API = "https://api.github.com/repos/mguti97/PnLCalib/releases"


def download_file_with_progress(url: str, dst_path: str):
    """Download a binary file with a simple console progress indicator."""
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    tmp_path = dst_path + ".part"
    print(f"  [DOWNLOAD] {os.path.basename(dst_path)} <- {url}")

    req = urllib.request.Request(url, headers={"User-Agent": "PitchVision-AutoLabeler/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_path, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        chunk_size = 1024 * 256
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total > 0:
                pct = done * 100.0 / total
                print(f"\r    {done / (1024*1024):6.1f} MB / {total / (1024*1024):.1f} MB ({pct:5.1f}%)", end="", flush=True)
    print()
    os.replace(tmp_path, dst_path)


def ensure_pnlcalib_installed(teacher_dir: str):
    """
    1. Clones mguti97/PnLCalib into `teacher_dir` if missing.
    2. Queries GitHub Releases API to download `SV_kp` and `SV_lines` weights automatically.
    """
    if not os.path.exists(os.path.join(teacher_dir, "model", "cls_hrnet.py")):
        print(f"[SETUP] Cloning official PnLCalib teacher repo into '{teacher_dir}'...")
        subprocess.run(["git", "clone", "--depth", "1", PNLCALIB_REPO_URL, teacher_dir], check=True)

    weights_dir = os.path.join(teacher_dir, "weights")
    os.makedirs(weights_dir, exist_ok=True)
    kp_path = os.path.join(weights_dir, "SV_kp")
    line_path = os.path.join(weights_dir, "SV_lines")

    if os.path.exists(kp_path) and os.path.exists(line_path):
        return kp_path, line_path

    print("[SETUP] Fetching official PnLCalib release links from GitHub API...")
    asset_urls = {}
    try:
        req = urllib.request.Request(PNLCALIB_RELEASES_API, headers={"User-Agent": "PitchVision-AutoLabeler/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            releases = json.loads(resp.read().decode("utf-8"))
        for rel in releases:
            for asset in rel.get("assets", []):
                name = asset.get("name", "")
                url = asset.get("browser_download_url", "")
                if name and url and name not in asset_urls:
                    asset_urls[name] = url
    except Exception as e:
        print(f"[WARN] GitHub API query failed: {e}")

    for target_name, target_path in [("SV_kp", kp_path), ("SV_lines", line_path)]:
        if os.path.exists(target_path):
            continue
        url = asset_urls.get(target_name)
        if not url:
            # Try case-insensitive / partial match (e.g. SV_kp.pth)
            for k, v in asset_urls.items():
                if k.lower().startswith(target_name.lower()) and "ft" not in k.lower():
                    url = v
                    break
        if not url:
            raise RuntimeError(
                f"Could not auto-download '{target_name}' from GitHub Releases.\n"
                f"Please download 'SV_kp' and 'SV_lines' manually from:\n"
                f"  https://github.com/mguti97/PnLCalib/releases\n"
                f"and place them inside: {weights_dir}"
            )
        download_file_with_progress(url, target_path)

    return kp_path, line_path


# ==============================================================================
# 3. PNLCALIB SOTA TEACHER WRAPPER (Dual HRNetV2-w48 + PnL Refinement)
# ==============================================================================
class PnLCalibTeacher:
    """
    Wraps PnLCalib's Dual-HRNetV2-w48 (Keypoints + Lines) and 3D Camera Calibration
    with PnL refinement, then projects our exact 33 FIFA pitch keypoints into the frame.
    """

    def __init__(self, teacher_dir: str, weights_kp: str, weights_line: str, device: str = None, pnl_refine: bool = True):
        self.teacher_dir = os.path.abspath(teacher_dir)
        if self.teacher_dir not in sys.path:
            sys.path.insert(0, self.teacher_dir)

        self.use_ov_gpu = False
        self.ov_kp = None
        self.ov_line = None

        requested_dev = (device or "auto").lower()
        if requested_dev == "auto":
            if torch.cuda.is_available():
                self.device = "cuda"
            else:
                try:
                    import openvino as ov
                    if "GPU" in ov.Core().available_devices:
                        self.device = "ov_gpu"
                    else:
                        self.device = "cpu"
                except Exception:
                    self.device = "cpu"
        else:
            self.device = requested_dev

        if self.device == "ov_gpu":
            self.use_ov_gpu = True
            torch_dev = "cpu"
        else:
            torch_dev = self.device

        self.pnl_refine = pnl_refine

        # Auto-install any missing PnLCalib utility packages (matplotlib, scikit-learn, shapely)
        for mod_name, pip_pkg in [("matplotlib", "matplotlib"), ("sklearn", "scikit-learn"), ("shapely", "shapely")]:
            try:
                __import__(mod_name)
            except ImportError:
                print(f"[SETUP] Installing missing PnLCalib dependency '{pip_pkg}'...")
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip_pkg], check=True)

        # Import PnLCalib modules dynamically after adding repo to sys.path
        from model.cls_hrnet import get_cls_net
        from model.cls_hrnet_l import get_cls_net as get_cls_net_l
        import utils.utils_calib as utils_calib_mod
        from utils.utils_calib import FramebyFrameCalib
        from utils.utils_heatmap import (
            get_keypoints_from_heatmap_batch_maxpool,
            get_keypoints_from_heatmap_batch_maxpool_l,
            complete_keypoints,
            coords_to_dict,
        )

        self.FramebyFrameCalib = FramebyFrameCalib
        self.proj_fn = getattr(utils_calib_mod, "projection_from_cam_params", None)
        self.get_kpts = get_keypoints_from_heatmap_batch_maxpool
        self.get_lines = get_keypoints_from_heatmap_batch_maxpool_l
        self.complete_keypoints = complete_keypoints
        self.coords_to_dict = coords_to_dict
        self._debug_printed = False

        # SoccerNet 57-point 3D world table (in meters, centered at (0, 0, 0) = center spot)
        # Fallback table for common SoccerNet landmark IDs -> FIFA (x_m, y_m) on 105x68 pitch
        self.sn_to_fifa33 = {
            1: (0.0, 0.0), 2: (0.0, 13.84), 3: (16.5, 13.84), 4: (16.5, 54.16),
            5: (0.0, 54.16), 6: (0.0, 68.0), 7: (0.0, 43.16), 8: (0.0, 24.84),
            9: (5.5, 24.84), 10: (5.5, 43.16), 11: (52.5, 0.0), 12: (52.5, 24.85),
            13: (43.35, 34.0), 14: (52.5, 43.15), 15: (61.65, 34.0), 16: (52.5, 68.0),
            17: (105.0, 68.0), 18: (105.0, 54.16), 19: (88.5, 54.16), 20: (88.5, 13.84),
            21: (105.0, 13.84), 22: (105.0, 0.0), 23: (99.5, 24.84), 24: (105.0, 24.84),
            25: (99.5, 43.16), 26: (105.0, 43.16), 27: (16.5, 26.69), 28: (16.5, 41.31),
            29: (88.5, 41.31), 30: (88.5, 26.69), 31: (20.15, 34.0), 32: (84.85, 34.0),
            33: (52.5, 34.0),
        }

        cfg_kp_path = os.path.join(self.teacher_dir, "config", "hrnetv2_w48.yaml")
        cfg_l_path = os.path.join(self.teacher_dir, "config", "hrnetv2_w48_l.yaml")
        with open(cfg_kp_path, "r", encoding="utf-8") as f:
            cfg_kp = yaml.safe_load(f)
        with open(cfg_l_path, "r", encoding="utf-8") as f:
            cfg_l = yaml.safe_load(f)

        print(f"[TEACHER] Loading PnLCalib Dual-HRNetV2-w48 on [{self.device}]...")
        if self.use_ov_gpu:
            import openvino as ov
            ov_cache_dir = os.path.join(self.teacher_dir, "ov_cache")
            os.makedirs(ov_cache_dir, exist_ok=True)
            kp_xml = os.path.join(ov_cache_dir, "pnlcalib_kp.xml")
            line_xml = os.path.join(ov_cache_dir, "pnlcalib_line.xml")

            core = ov.Core()
            core.set_property({"CACHE_DIR": ov_cache_dir})

            if not (os.path.exists(kp_xml) and os.path.exists(line_xml)):
                print("[TEACHER] First-time OpenVINO IR conversion for Intel GPU (cached for future runs)...")
                m_kp = get_cls_net(cfg_kp)
                m_kp.load_state_dict(torch.load(weights_kp, map_location="cpu"))
                m_kp.eval()
                m_l = get_cls_net_l(cfg_l)
                m_l.load_state_dict(torch.load(weights_line, map_location="cpu"))
                m_l.eval()
                dummy_inp = torch.randn(1, 3, 540, 960)
                ov_kp_model = ov.convert_model(m_kp, example_input=dummy_inp)
                ov_l_model = ov.convert_model(m_l, example_input=dummy_inp)
                ov.save_model(ov_kp_model, kp_xml)
                ov.save_model(ov_l_model, line_xml)
                del m_kp, m_l, ov_kp_model, ov_l_model

            print("[TEACHER] Compiling PnLCalib Dual-HRNetV2-w48 on Intel [GPU] via OpenVINO...")
            self.ov_kp = core.compile_model(kp_xml, "GPU")
            self.ov_line = core.compile_model(line_xml, "GPU")
        else:
            self.model_kp = get_cls_net(cfg_kp)
            st_kp = torch.load(weights_kp, map_location=torch_dev)
            self.model_kp.load_state_dict(st_kp)
            self.model_kp.to(torch_dev).eval()

            self.model_line = get_cls_net_l(cfg_l)
            st_l = torch.load(weights_line, map_location=torch_dev)
            self.model_line.load_state_dict(st_l)
            self.model_line.to(torch_dev).eval()

        # Standard PnLCalib input transform (960x540): PnLCalib expects raw [0, 1] RGB without ImageNet normalization!
        self.tf_img = T.Compose([
            T.Resize((540, 960)),
            T.ToTensor(),
        ])

    def _build_projection_matrix(self, cam, cam_params, w: int, h: int):
        """Builds a 3x4 projection matrix P compatible with different PnLCalib versions."""
        if callable(self.proj_fn):
            return self.proj_fn(cam_params)

        if not isinstance(cam_params, dict):
            return None

        fx = float(cam_params.get("x_focal_length", cam_params.get("fx", 0.0)))
        fy = float(cam_params.get("y_focal_length", cam_params.get("fy", fx)))
        pp = cam_params.get("principal_point", [w * 0.5, h * 0.5])
        cx, cy = float(pp[0]), float(pp[1])

        # Normalize principal point if provided in [0, 1] range
        if 0.0 < cx <= 2.0 and 0.0 < cy <= 2.0 and max(w, h) > 10:
            cx *= float(w)
            cy *= float(h)

        pos = cam_params.get("position_meters", cam_params.get("pos", None))
        if pos is None or len(pos) < 3 or fx <= 0.0:
            return None

        pan = math.radians(float(cam_params.get("pan_degrees", 0.0)))
        tilt = math.radians(float(cam_params.get("tilt_degrees", 0.0)))
        roll = math.radians(float(cam_params.get("roll_degrees", 0.0)))

        # Standard camera orientation rotation from pan, tilt, roll
        Rz_pan = np.array([
            [math.cos(pan), -math.sin(pan), 0.0],
            [math.sin(pan),  math.cos(pan), 0.0],
            [0.0,            0.0,           1.0],
        ], dtype=np.float64)
        Rx_tilt = np.array([
            [1.0, 0.0,             0.0],
            [0.0, math.cos(tilt), -math.sin(tilt)],
            [0.0, math.sin(tilt),  math.cos(tilt)],
        ], dtype=np.float64)
        Ry_roll = np.array([
            [ math.cos(roll), 0.0, math.sin(roll)],
            [ 0.0,            1.0, 0.0],
            [-math.sin(roll), 0.0, math.cos(roll)],
        ], dtype=np.float64)

        R_wc = Rz_pan @ Rx_tilt @ Ry_roll
        R = R_wc.T
        C = np.asarray(pos[:3], dtype=np.float64).reshape(3, 1)
        t = -R @ C

        K = np.array([
            [fx,  0.0, cx],
            [0.0, fy,  cy],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)

        Rt = np.hstack([R, t])
        return K @ Rt

    def calibrate_frame(self, frame_bgr: np.ndarray):
        """Runs PnLCalib Dual-HRNetV2-w48 on a BGR frame and returns (P_3x4, cam_params, num_kpts)."""
        if frame_bgr is None or frame_bgr.size == 0:
            return None, None, 0

        h, w = frame_bgr.shape[:2]
        pil_img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        inp_tensor = self.tf_img(pil_img).unsqueeze(0)

        if self.use_ov_gpu:
            inp_np = inp_tensor.numpy()
            hm_kp = torch.from_numpy(np.array(self.ov_kp(inp_np)[0]))
            hm_line = torch.from_numpy(np.array(self.ov_line(inp_np)[0]))
        else:
            inp = inp_tensor.to(self.device)
            with torch.no_grad():
                hm_kp = self.model_kp(inp)
                hm_line = self.model_line(inp)

        # Slice out the background channel (channel -1) so maxpool only extracts pitch keypoints/lines
        if hm_kp.shape[1] > 57:
            hm_kp = hm_kp[:, :57]
        if hm_line.shape[1] > 23:
            hm_line = hm_line[:, :23]

        coords_kp = None
        coords_line = None
        kp_dict = {}
        lines_dict = {}
        try:
            coords_kp = self.get_kpts(hm_kp)
            coords_line = self.get_lines(hm_line)
            
            # coords_to_dict returns a list of dicts (one per batch element)
            raw_kps = self.coords_to_dict(coords_kp, threshold=0.10)
            raw_lines = self.coords_to_dict(coords_line, threshold=0.10)
            
            kps_0 = raw_kps[0] if isinstance(raw_kps, list) and len(raw_kps) > 0 else (raw_kps if isinstance(raw_kps, dict) else {})
            lines_0 = raw_lines[0] if isinstance(raw_lines, list) and len(raw_lines) > 0 else (raw_lines if isinstance(raw_lines, dict) else {})
            
            if callable(self.complete_keypoints) and kps_0 and lines_0:
                try:
                    c_kp, c_l = self.complete_keypoints(kps_0, lines_0, 960, 540)
                    kp_dict, lines_dict = c_kp, c_l
                except Exception:
                    kp_dict, lines_dict = kps_0, lines_0
            else:
                kp_dict, lines_dict = kps_0, lines_0
        except Exception as e:
            if not self._debug_printed:
                print(f"  [DEBUG] heatmap postproc error: {e}")

        if not self._debug_printed:
            self._debug_printed = True
            sample_items = list(kp_dict.items())[:4] if isinstance(kp_dict, dict) else []
            print(f"  [DEBUG] kp_dict count={len(kp_dict)} | lines count={len(lines_dict)} | sample={sample_items}")

        final_params = None
        cam = None
        try:
            cam = self.FramebyFrameCalib(iwidth=960, iheight=540, denormalize=False)
            cam.update(kp_dict, lines_dict)
            vote_res = cam.heuristic_voting(refine=self.pnl_refine, refine_lines=self.pnl_refine)
            if vote_res is not None:
                final_params = vote_res.get("cam_params")
        except Exception as e:
            if not getattr(self, "_calib_err_printed", False):
                self._calib_err_printed = True
                print(f"  [DEBUG] FramebyFrameCalib error: {e}")
            final_params = None

        P = None
        cam_params = None
        if final_params is not None:
            cam_params = final_params.get("cam_params", final_params) if isinstance(final_params, dict) else final_params
            try:
                P = cam.projection_from_cam()
            except Exception:
                try:
                    P = self._build_projection_matrix(cam, cam_params, 960, 540)
                except Exception:
                    P = None

        # Scale P from 960x540 calibration space to original frame (w x h)
        if P is not None and np.all(np.isfinite(P)):
            P = np.asarray(P, dtype=np.float64)
            S_scale = np.diag([w / 960.0, h / 540.0, 1.0])
            return S_scale @ P, cam_params, len(kp_dict)

        # Fallback 2D Homography (USAC_MAGSAC) from detected keypoints in kp_dict (in 960x540 space)
        pts_src, pts_dst = [], []
        if isinstance(kp_dict, dict):
            for k, val in kp_dict.items():
                try:
                    kid = int(k)
                except Exception:
                    continue
                if kid not in self.sn_to_fifa33 or val is None:
                    continue
                
                # val can be a dict {'x': ..., 'y': ...} or list/tuple [x, y]
                if isinstance(val, dict):
                    if 'x' not in val or 'y' not in val:
                        continue
                    pt_x, pt_y = float(val['x']), float(val['y'])
                elif isinstance(val, (list, tuple, np.ndarray)):
                    pt = val[0] if len(val) > 0 and isinstance(val[0], (list, tuple, np.ndarray, dict)) else val
                    if isinstance(pt, dict):
                        pt_x, pt_y = float(pt.get('x', 0)), float(pt.get('y', 0))
                    elif len(pt) >= 2:
                        pt_x, pt_y = float(pt[0]), float(pt[1])
                    else:
                        continue
                else:
                    continue

                ux_960 = pt_x * (960.0 if pt_x <= 1.5 else 1.0)
                uy_960 = pt_y * (540.0 if pt_y <= 1.5 else 1.0)
                if 0.0 <= ux_960 < 960.0 and 0.0 <= uy_960 < 540.0:
                    xm, ym = self.sn_to_fifa33[kid]
                    pts_src.append([xm - 52.5, ym - 34.0])
                    pts_dst.append([ux_960 * (w / 960.0), uy_960 * (h / 540.0)])

        if len(pts_src) >= 4:
            method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
            H_2d, mask = cv2.findHomography(
                np.array(pts_src, dtype=np.float32),
                np.array(pts_dst, dtype=np.float32),
                method,
                16.0,
            )
            if H_2d is not None and np.all(np.isfinite(H_2d)) and abs(float(np.linalg.det(H_2d))) > 1e-9:
                P_fb = np.column_stack([H_2d[:, :2], np.zeros((3, 1), dtype=np.float64), H_2d[:, 2]])
                return P_fb, None, len(kp_dict)

        return None, None, len(kp_dict)

    @staticmethod
    def project_fifa_33_keypoints(P: np.ndarray, frame_w: int, frame_h: int, margin_px: float = 4.0):
        """
        Projects our EXACT 33 FIFA pitch keypoints into the image using PnLCalib's 3x4 matrix P.
        SoccerNet/PnLCalib 3D world convention:
          - Origin (0, 0, 0) is at Center Spot (52.5m, 34.0m)
          - X_sn = x_fifa - 52.5  in [-52.5, +52.5]
          - Y_sn = y_fifa - 34.0  in [-34.0, +34.0]
          - Z_sn = 0.0 (ground plane)
        Returns dict {kpt_id (1..33): (x_norm, y_norm)} for keypoints visible inside the frame.
        """
        visible_kpts = {}
        for kid, (xm, ym) in PITCH_COORDS_33.items():
            world_pt = np.array([xm - 52.5, ym - 34.0, 0.0, 1.0], dtype=np.float64)
            proj = P @ world_pt
            z = float(proj[2])
            if z <= 1e-4:
                continue
            u = float(proj[0] / z)
            v = float(proj[1] / z)
            if margin_px <= u <= (frame_w - 1.0 - margin_px) and margin_px <= v <= (frame_h - 1.0 - margin_px):
                visible_kpts[kid] = (u / float(frame_w), v / float(frame_h))
        return visible_kpts


# ==============================================================================
# 4. YOLO-POSE FORMAT WRITER (EXACT 104 VALUES) & VISUAL PREVIEW
# ==============================================================================
def format_yolo_pose_33_line(visible_kpts: dict) -> str:
    """
    Produces the EXACT 104-value YOLO-Pose line expected by Roboflow & Model E:
      0 <cx> <cy> <bw> <bh> <x1> <y1> <v1> ... <x33> <y33> <v33>
    """
    xs = [xy[0] for xy in visible_kpts.values()]
    ys = [xy[1] for xy in visible_kpts.values()]

    pad = 0.02
    x1 = max(0.0, min(xs) - pad)
    y1 = max(0.0, min(ys) - pad)
    x2 = min(1.0, max(xs) + pad)
    y2 = min(1.0, max(ys) + pad)

    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    bw = max(0.01, x2 - x1)
    bh = max(0.01, y2 - y1)

    parts = ["0", f"{cx:.6f}", f"{cy:.6f}", f"{bw:.6f}", f"{bh:.6f}"]
    for kid in range(1, NUM_KEYPOINTS + 1):
        if kid in visible_kpts:
            nx, ny = visible_kpts[kid]
            parts.extend([f"{nx:.6f}", f"{ny:.6f}", "2"])
        else:
            parts.extend(["0.000000", "0.000000", "0"])

    assert len(parts) == 5 + NUM_KEYPOINTS * 3 == 104, f"Expected 104 values, got {len(parts)}"
    return " ".join(parts)


def render_preview(frame_bgr: np.ndarray, P: np.ndarray, visible_kpts: dict, title: str) -> np.ndarray:
    """Draws projected FIFA wireframe (Cyan) + exact P1..P33 labels (Green/Yellow) for visual verification."""
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]

    def proj_pt(xm, ym):
        p = P @ np.array([xm - 52.5, ym - 34.0, 0.0, 1.0], dtype=np.float64)
        if p[2] <= 1e-4:
            return None
        return (int(round(p[0] / p[2])), int(round(p[1] / p[2])))

    # 1. Straight FIFA lines
    for (x1, y1), (x2, y2) in FIFA_WIREFRAME_SEGMENTS:
        pts = []
        for t in np.linspace(0.0, 1.0, 12):
            pt = proj_pt(x1 + t * (x2 - x1), y1 + t * (y2 - y1))
            if pt is not None and -w <= pt[0] <= 2 * w and -h <= pt[1] <= 2 * h:
                pts.append(pt)
        if len(pts) >= 2:
            cv2.polylines(vis, [np.array(pts, dtype=np.int32)], False, (255, 200, 0), 2, cv2.LINE_AA)

    # 2. Center circle (9.15m)
    cc_pts = []
    for ang in np.linspace(0.0, 2.0 * math.pi, 65):
        pt = proj_pt(52.5 + 9.15 * math.cos(ang), 34.0 + 9.15 * math.sin(ang))
        if pt is not None and -w <= pt[0] <= 2 * w and -h <= pt[1] <= 2 * h:
            cc_pts.append(pt)
    if len(cc_pts) >= 4:
        cv2.polylines(vis, [np.array(cc_pts, dtype=np.int32)], False, (255, 200, 0), 2, cv2.LINE_AA)

    # 3. Native 1..33 Keypoints
    for kid, (nx, ny) in visible_kpts.items():
        px, py = int(round(nx * w)), int(round(ny * h))
        cv2.circle(vis, (px, py), 7, (0, 255, 0), -1, cv2.LINE_AA)
        cv2.circle(vis, (px, py), 7, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(vis, f"P{kid}", (px + 8, py - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, f"P{kid}", (px + 8, py - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)

    # Top banner
    cv2.rectangle(vis, (0, 0), (w, 40), (15, 18, 24), -1)
    cv2.putText(vis, title, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    return vis


def save_contact_sheet(preview_paths: list, out_grid_path: str):
    """Creates a clean contact sheet grid so you can inspect all labeled frames at once."""
    if not preview_paths:
        return
    tile_w, tile_h = 640, 360
    cols = 2 if len(preview_paths) <= 4 else 3
    rows = int(math.ceil(len(preview_paths) / float(cols)))

    tiles = [cv2.resize(cv2.imread(p), (tile_w, tile_h)) for p in preview_paths[: cols * rows]]
    while len(tiles) < rows * cols:
        tiles.append(np.zeros((tile_h, tile_w, 3), dtype=np.uint8))

    grid_rows = []
    for r in range(rows):
        grid_rows.append(np.hstack(tiles[r * cols : (r + 1) * cols]))
    cv2.imwrite(out_grid_path, np.vstack(grid_rows))


def find_default_video() -> str:
    """Auto-locate the user's video if --video is not passed."""
    candidates = [
        r"C:\Users\hp\Videos\Video Project 2.mp4",
        os.path.join("backend", "uploads", "Video Project 2.mp4"),
        "Video Project 2.mp4",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    # Fallback: any video file in current directory
    for ext in ("*.mp4", "*.webm", "*.mkv", "*.mov", "*.avi"):
        found = glob.glob(ext)
        if found:
            return found[0]
    return ""


# ==============================================================================
# 5. MULTI-VIDEO PIPELINE (Auto-scan, Skip Done Videos & Replays/Crowd Filter)
# ==============================================================================
DEFAULT_VIDEOS_DIR = r"C:\Users\hp\Videos\video_data"
DONE_REGISTRY_FILE = "processed_videos.json"


def load_processed_registry(out_dir: str) -> dict:
    path = os.path.join(out_dir, DONE_REGISTRY_FILE)
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_processed_registry(out_dir: str, registry: dict):
    path = os.path.join(out_dir, DONE_REGISTRY_FILE)
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(registry, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"[WARN] Failed to save processed registry: {e}")


def is_tactical_pitch_frame(frame_bgr: np.ndarray, min_green_ratio: float = 0.28) -> bool:
    """
    Fast pre-filter for match highlights:
    Rejects crowd reactions, close-up interviews, replays/celebrations where
    pitch grass does not occupy the dominant portion of the screen.
    Runs in <1ms using HSV color thresholding on a tiny downsampled thumbnail.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return False
    # Resize to tiny thumbnail (160x90) for near-instant check
    thumb = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_NEAREST)
    hsv = cv2.cvtColor(thumb, cv2.COLOR_BGR2HSV)
    # Football grass green hue range in HSV: H: ~30-85, S: >35, V: >35
    mask_green = cv2.inRange(hsv, (30, 35, 35), (85, 255, 255))
    green_ratio = float(np.count_nonzero(mask_green)) / float(160 * 90)
    return green_ratio >= min_green_ratio


def process_single_video(video_path: str, teacher: PnLCalibTeacher, out_dir: str, args) -> int:
    img_dir = os.path.join(out_dir, "images")
    lbl_dir = os.path.join(out_dir, "labels")
    prv_dir = os.path.join(out_dir, "preview")

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    
    # Safe ascii/clean stem for filenames
    video_stem = re.sub(r'[^a-zA-Z0-9_\-]', '_', Path(video_path).stem)[:45]
    if not video_stem.strip("_"):
        video_stem = f"vid_{abs(hash(Path(video_path).name)) % 1000000}"

    if total_frames <= 0:
        print(f"  [ERROR] Impossible d'ouvrir la vidéo: {video_path}")
        cap.release()
        return 0

    duration_min = (total_frames / fps) / 60.0
    print("-" * 95)
    print(f"  🎥 Traitement: {os.path.basename(video_path)}")
    print(f"     Taille: {width}x{height} | {fps:.1f} fps | {total_frames} frames ({duration_min:.1f} min)")

    # Check if stride mode was explicitly requested
    stride_mode = (args.stride > 0)
    stride_step = args.stride if stride_mode else max(15, int(fps // 2))

    # Total frames to check across the whole video in stride mode
    total_steps_in_video = (total_frames + stride_step - 1) // stride_step
    target_display = total_steps_in_video if stride_mode else min(args.num_frames, total_frames)

    saved_count = 0
    preview_paths = []
    used_frames = set()

    curr_frame_idx = 0
    slot_num = 0

    while curr_frame_idx < total_frames:
        if not stride_mode and saved_count >= args.num_frames:
            break

        cand_idx = int(curr_frame_idx)
        curr_frame_idx += stride_step
        slot_num += 1

        if cand_idx in used_frames:
            continue

        cap.set(cv2.CAP_PROP_POS_FRAMES, cand_idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        # STEP 1: Fast Green/Pitch check (Skip crowd / closeups / replays in <1ms without neural net)
        if not is_tactical_pitch_frame(frame, min_green_ratio=0.25):
            continue

        # STEP 2: Run PnLCalib Teacher
        t_f = time.time()
        P, cam_params, teacher_kpts = teacher.calibrate_frame(frame)
        dt_s = time.time() - t_f

        if P is None:
            continue

        # STEP 3: Project 33 FIFA keypoints & check if enough keypoints visible
        visible_kpts = teacher.project_fifa_33_keypoints(P, width, height)
        if len(visible_kpts) < args.min_kpts:
            continue

        # Valid tactical frame with clear pitch keypoints -> SAVE!
        stem_name = f"{video_stem}_f{cand_idx:06d}"
        out_img = os.path.join(img_dir, stem_name + ".jpg")
        out_lbl = os.path.join(lbl_dir, stem_name + ".txt")
        out_prv = os.path.join(prv_dir, stem_name + "_preview.jpg")

        yolo_line = format_yolo_pose_33_line(visible_kpts)
        cv2.imwrite(out_img, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        with open(out_lbl, "w", encoding="utf-8") as f:
            f.write(yolo_line + "\n")

        title = f"Frame {cand_idx:06d} | {len(visible_kpts)}/33 Keypoints (TeacherRaw: {teacher_kpts})"
        prv_img = render_preview(frame, P, visible_kpts, title)
        cv2.imwrite(out_prv, prv_img, [cv2.IMWRITE_JPEG_QUALITY, 90])

        used_frames.add(cand_idx)
        preview_paths.append(out_prv)
        saved_count += 1
        if stride_mode:
            print(f"  [Step {slot_num:04d}/{total_steps_in_video:04d} | Saved: {saved_count:04d}] Frame {cand_idx:06d} -> ✅ SAUVEGARDÉ ({len(visible_kpts):2d}/33 kpts | Teacher: {teacher_kpts:2d} | {dt_s:.2f}s)")
        else:
            print(f"  [Progress: {saved_count:04d}/{args.num_frames:04d}] Frame {cand_idx:06d} -> ✅ SAUVEGARDÉ ({len(visible_kpts):2d}/33 kpts | Teacher: {teacher_kpts:2d} | {dt_s:.2f}s)")

    cap.release()

    # Generate or append contact sheet preview
    if preview_paths:
        grid_path = os.path.join(out_dir, "preview_grid.jpg")
        save_contact_sheet(preview_paths[:24], grid_path)

    return saved_count


def main():
    parser = argparse.ArgumentParser(description="Auto-label football pitch videos into 33-pt YOLO-Pose using PnLCalib SOTA Teacher.")
    parser.add_argument("--video", type=str, default="", help="Single video path (optional; if empty, scans --videos-dir)")
    parser.add_argument("--videos-dir", type=str, default=DEFAULT_VIDEOS_DIR, help=f"Folder containing highlight videos (default: {DEFAULT_VIDEOS_DIR})")
    parser.add_argument("--out-dir", type=str, default="data", help="Output dataset folder (default: data/)")
    parser.add_argument("--teacher-dir", type=str, default="PnLCalib_teacher", help="Directory for PnLCalib repo & weights")
    parser.add_argument("--num-frames", type=int, default=25, help="Number of candidate frames to sample per video (default: 25)")
    parser.add_argument("--stride", type=int, default=0, help="If > 0, sample every Nth frame instead of --num-frames")
    parser.add_argument("--min-kpts", type=int, default=5, help="Minimum visible keypoints required to keep a frame (default: 5)")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto (prefers cuda or OpenVINO Intel GPU), ov_gpu, cuda, cpu")
    parser.add_argument("--no-refine", action="store_true", help="Disable PnL non-linear line refinement (faster on CPU)")
    parser.add_argument("--force", action="store_true", help="Re-process videos even if already recorded in processed_videos.json")
    args = parser.parse_args()

    # 1. Setup PnLCalib Teacher
    kp_w, line_w = ensure_pnlcalib_installed(args.teacher_dir)
    teacher = PnLCalibTeacher(args.teacher_dir, kp_w, line_w, device=args.device, pnl_refine=(not args.no_refine))

    # 2. Output structure & data.yaml
    out_dir = args.out_dir
    img_dir = os.path.join(out_dir, "images")
    lbl_dir = os.path.join(out_dir, "labels")
    prv_dir = os.path.join(out_dir, "preview")
    for d in (img_dir, lbl_dir, prv_dir):
        os.makedirs(d, exist_ok=True)

    data_yaml = {
        "path": os.path.abspath(out_dir),
        "train": "images",
        "val": "images",
        "nc": 1,
        "names": ["pitch"],
        "kpt_shape": [NUM_KEYPOINTS, 3],
    }
    with open(os.path.join(out_dir, "data.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)

    # 3. Discover videos list
    if args.video:
        if not os.path.exists(args.video):
            raise FileNotFoundError(f"Video file not found: {args.video}")
        video_files = [args.video]
    else:
        v_dir = args.videos_dir
        if not os.path.exists(v_dir):
            raise FileNotFoundError(f"Videos directory not found: {v_dir}")
        video_files = []
        for ext in ("*.webm", "*.mp4", "*.mkv", "*.mov", "*.avi"):
            video_files.extend(glob.glob(os.path.join(v_dir, ext)))
        video_files = sorted(list(set(video_files)))

    if not video_files:
        print(f"Aucune vidéo trouvée dans: {args.videos_dir}")
        return

    # 4. Check processed videos registry (SKIP already done!)
    registry = load_processed_registry(out_dir)

    print("=" * 95)
    print(f"  PNLCALIB SOTA TEACHER AUTO-LABELER -> '{out_dir}/'")
    print(f"  Dossier Vidéos: {args.videos_dir if not args.video else args.video}")
    print(f"  Total vidéos trouvées : {len(video_files)}")
    print(f"  Déjà traitées         : {len(registry)} vidéos enregistrées")
    print(f"  Frames cibles / vidéo : {args.num_frames} (Min kpts requis: {args.min_kpts})")
    print(f"  Filtre Joumhour/Replay: ACTIF (HSV Green Check + PnL Calibration Guard)")
    print("=" * 95)

    grand_total_saved = 0
    t_start = time.time()

    for idx_v, vpath in enumerate(video_files, start=1):
        vname = os.path.basename(vpath)
        v_size_mb = round(os.path.getsize(vpath) / (1024 * 1024), 1)

        # Check if already processed
        if not args.force and vname in registry:
            prev_info = registry[vname]
            print(f"\n[{idx_v}/{len(video_files)}] ⏩ DÉJÀ TRAITÉE: '{vname}' ({prev_info.get('saved_frames', 0)} frames enregistrées). Skipping!")
            continue

        print(f"\n[{idx_v}/{len(video_files)}] 🚀 Démarrage: '{vname}' ({v_size_mb} MB)...")
        saved = process_single_video(vpath, teacher, out_dir, args)
        grand_total_saved += saved

        # Update registry
        registry[vname] = {
            "processed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "size_mb": v_size_mb,
            "saved_frames": saved,
        }
        save_processed_registry(out_dir, registry)

    # 5. Programmatic integrity check on all labels in data/labels
    lbl_files = sorted(glob.glob(os.path.join(lbl_dir, "*.txt")))
    bad_files = 0
    for lf in lbl_files:
        with open(lf, "r", encoding="utf-8") as f:
            vals = f.read().strip().split()
        if len(vals) != 104:
            bad_files += 1

    total_time = time.time() - t_start
    print("\n" + "=" * 95)
    print(f"🎉 TOUTES LES VIDÉOS SONT TERMINÉES!")
    print(f"  - Nouvelles frames annotées : {grand_total_saved}")
    print(f"  - Total dataset actuel      : {len(lbl_files)} frames prêtes pour entraînement")
    print(f"  - Labels conformes (104 pts): {len(lbl_files) - bad_files}/{len(lbl_files)} OK")
    print(f"  - Registre de suivi         : {os.path.join(out_dir, DONE_REGISTRY_FILE)}")
    print(f"  - Temps total écoulé        : {total_time:.1f}s")
    print("=" * 95)


if __name__ == "__main__":
    main()