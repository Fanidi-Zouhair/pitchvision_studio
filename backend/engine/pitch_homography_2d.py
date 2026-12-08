import math
import cv2
import numpy as np

# ==============================================================================
# FIFA STANDARD PITCH DIMENSIONS (105m x 68m)
# ==============================================================================
PITCH_L = 105.0
PITCH_W = 68.0

# 1. VERIFIED NATIVE DATASET3 (1..33) FIFA COORDINATES (Models A, B, C, D, E)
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

# 2. LEGACY 39-KEYPOINT FIFA COORDINATES (old best_pose_pro_320)
PITCH_COORDS_39 = {
    17: (0.0, 0.0), 16: (0.0, 13.84), 15: (0.0, 24.84), 12: (0.0, 43.16), 11: (0.0, 54.16), 10: (0.0, 68.0),
    36: (5.5, 24.84), 37: (5.5, 43.16), 31: (16.5, 13.84), 32: (16.5, 26.69), 34: (16.5, 41.31), 35: (16.5, 54.16), 33: (20.15, 34.0),
    18: (52.5, 0.0), 19: (52.5, 24.85), 21: (43.35, 34.0), 39: (52.5, 34.0), 20: (61.65, 34.0), 22: (52.5, 43.15), 9: (52.5, 68.0),
    1: (105.0, 0.0), 2: (105.0, 13.84), 3: (105.0, 24.84), 6: (105.0, 43.16), 7: (105.0, 54.16), 8: (105.0, 68.0),
    28: (99.5, 24.84), 29: (99.5, 43.16), 23: (88.5, 13.84), 24: (88.5, 26.69), 26: (88.5, 41.31), 27: (88.5, 54.16), 25: (84.85, 34.0),
}

PITCH_COORDS_M = PITCH_COORDS_33

LEGACY_REMAP_HYPOTHESES = [
    ("raw", {}),
    ("arc_left_fix", {26: 33, 25: 33}),
    ("center_from_right", {1: 18, 2: 19, 23: 21, 27: 22, 8: 9, 26: 33, 25: 33}),
    ("center_from_left", {17: 18, 16: 19, 31: 20, 35: 22, 10: 9, 34: 25, 33: 25}),
]


# ==============================================================================
# ADAPTIVE ONE EURO FILTER (Zero-Jitter When Static + Zero-Lag On Fast Pans)
# ==============================================================================
class OneEuroFilterND:
    """
    Casiez et al. (CHI 2012) 1€ Filter for arbitrary NumPy arrays (2D points or 4x2 ref corners).
    - Low velocity  -> low cutoff -> rock-solid static pitch lines (0 jitter)
    - High velocity -> high cutoff -> instant tracking on fast camera pans (0 lag)
    """

    def __init__(self, min_cutoff=1.4, beta=0.06, d_cutoff=1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev = None
        self._dx_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-4))
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def reset(self):
        self._x_prev = None
        self._dx_prev = None

    def set_state(self, x):
        self._x_prev = np.asarray(x, dtype=np.float64).copy()
        self._dx_prev = np.zeros_like(self._x_prev)

    def __call__(self, x, dt=1.0 / 30.0, jump_reset_thresh=None):
        x_arr = np.asarray(x, dtype=np.float64)
        if self._x_prev is None:
            self.set_state(x_arr)
            return x_arr.astype(np.float32)

        if jump_reset_thresh is not None:
            diff_mag = float(np.mean(np.linalg.norm(x_arr - self._x_prev, axis=-1)))
            if diff_mag > jump_reset_thresh:
                self.set_state(x_arr)
                return x_arr.astype(np.float32)

        dt = max(float(dt), 1e-4)
        dx = (x_arr - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        # Speed magnitude per point (keeps x/y isotropic so diagonal pans don't lag)
        if x_arr.ndim >= 1 and x_arr.shape[-1] == 2:
            speed = np.linalg.norm(dx_hat, axis=-1, keepdims=True)
        else:
            speed = np.abs(dx_hat)

        cutoff = self.min_cutoff + self.beta * speed
        a = 1.0 / (1.0 + (1.0 / (2.0 * math.pi * np.maximum(cutoff, 1e-4))) / dt)
        x_hat = a * x_arr + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat.astype(np.float32)


# ==============================================================================
# WEIGHTED NORMALIZED DLT + HUBER IRLS REFINEMENT
# ==============================================================================
def _normalize_points_2d(pts):
    """Hartley isotropic normalization for numerically stable DLT."""
    pts = np.asarray(pts, dtype=np.float64)
    mean = np.mean(pts, axis=0)
    shifted = pts - mean
    mean_dist = float(np.mean(np.linalg.norm(shifted, axis=1)))
    scale = math.sqrt(2.0) / max(mean_dist, 1e-6)
    T = np.array([
        [scale, 0.0, -scale * mean[0]],
        [0.0, scale, -scale * mean[1]],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    pts_h = np.concatenate([pts, np.ones((len(pts), 1), dtype=np.float64)], axis=1)
    pts_n = (T @ pts_h.T).T[:, :2]
    return pts_n, T


def solve_weighted_homography_dlt(src_pts, dst_pts, weights):
    """
    Confidence-weighted Normalized Direct Linear Transform (DLT).
    High-confidence keypoints dominate the homography fit over occluded/noisy points.
    """
    n = len(src_pts)
    if n < 4:
        return None
    w = np.sqrt(np.clip(np.asarray(weights, dtype=np.float64), 1e-4, None))
    src_n, T_src = _normalize_points_2d(src_pts)
    dst_n, T_dst = _normalize_points_2d(dst_pts)

    x = src_n[:, 0]
    y = src_n[:, 1]
    u = dst_n[:, 0]
    v = dst_n[:, 1]

    A = np.zeros((2 * n, 9), dtype=np.float64)
    A[0::2, 0] = -w * x
    A[0::2, 1] = -w * y
    A[0::2, 2] = -w
    A[0::2, 6] = w * u * x
    A[0::2, 7] = w * u * y
    A[0::2, 8] = w * u

    A[1::2, 3] = -w * x
    A[1::2, 4] = -w * y
    A[1::2, 5] = -w
    A[1::2, 6] = w * v * x
    A[1::2, 7] = w * v * y
    A[1::2, 8] = w * v

    try:
        _, _, Vt = np.linalg.svd(A)
        H_n = Vt[-1].reshape(3, 3)
        H = np.linalg.inv(T_dst) @ H_n @ T_src
        if abs(H[2, 2]) < 1e-10:
            return None
        return H / H[2, 2]
    except np.linalg.LinAlgError:
        return None


# ==============================================================================
# PITCH HOMOGRAPHY 2D V2 ENGINE
# ==============================================================================
class PitchHomography2D:
    """
    PitchVision V2 FIFA 2D Homography Engine:
      1. cv2.USAC_MAGSAC robust outlier rejection (fallback to RANSAC if unavailable)
      2. Confidence-Weighted Huber IRLS refinement (high-conf landmarks anchor the grid)
      3. Adaptive One Euro Filter on reference pitch corners (0 jitter static + 0 lag pans)
      4. Optical Flow Bridge support when < 4 keypoints are visible
    """

    def __init__(
        self,
        schema="native33",
        min_conf=0.45,
        fallback_conf=0.35,
        ransac_px_thresh=22.0,
        max_reproj_px=26.0,
        smooth_alpha=0.65,
        max_hold_frames=14,
        scale=5,
        pad=16,
    ):
        self.schema = schema
        self.coords_map = PITCH_COORDS_33 if schema == "native33" else PITCH_COORDS_39
        self.hypotheses = [("raw", {})] if schema == "native33" else LEGACY_REMAP_HYPOTHESES

        self.min_conf = min_conf
        self.fallback_conf = fallback_conf
        self.ransac_px_thresh = ransac_px_thresh
        self.max_reproj_px = max_reproj_px
        self.smooth_alpha = smooth_alpha
        self.max_hold_frames = max_hold_frames
        self.scale = scale
        self.pad = pad

        self.H_p2i = None
        self.H_i2p = None
        self._last_inlier_pitch = np.array([[52.5, 34.0]], dtype=np.float32)
        # Adaptive One Euro Filter for 4 IN-FRAME screen anchor points mapped to pitch meters
        # (Never smooths far off-screen corners that explode near the horizon!)
        self._ref_filter = OneEuroFilterND(min_cutoff=2.2, beta=0.12, d_cutoff=1.0)
        self.hold_count = 0

        gx = np.linspace(0.0, PITCH_L, 28)
        gy = np.linspace(0.0, PITCH_W, 20)
        xx, yy = np.meshgrid(gx, gy)
        self._pitch_grid = np.stack([xx.ravel(), yy.ravel()], axis=-1).astype(np.float32)
        self._pitch_grid_h = np.concatenate(
            [self._pitch_grid, np.ones((len(self._pitch_grid), 1), dtype=np.float32)], axis=1
        )
        self._grid_mm_px = np.stack([
            np.round(self._pitch_grid[:, 0] * self.scale + self.pad),
            np.round(self._pitch_grid[:, 1] * self.scale + self.pad),
        ], axis=-1).astype(np.int32)

        max_kid = max(self.coords_map.keys())
        self._kpt_pitch_h = np.zeros((max_kid + 1, 3), dtype=np.float32)
        self._kpt_valid_mask = np.zeros(max_kid + 1, dtype=bool)
        for kid, (xm, ym) in self.coords_map.items():
            self._kpt_pitch_h[kid, 0] = xm
            self._kpt_pitch_h[kid, 1] = ym
            self._kpt_pitch_h[kid, 2] = 1.0
            self._kpt_valid_mask[kid] = True

    @staticmethod
    def _apply_remap(raw_valid, remap_dict):
        if not remap_dict:
            return list(raw_valid)
        used_ids = set()
        out = []
        for k_id, x, y, conf in raw_valid:
            if k_id not in remap_dict:
                used_ids.add(k_id)
                out.append((k_id, x, y, conf))
        for k_id, x, y, conf in raw_valid:
            if k_id in remap_dict:
                new_id = remap_dict[k_id]
                if new_id not in used_ids:
                    used_ids.add(new_id)
                    out.append((new_id, x, y, conf))
        return out

    def _filter_spatial_outliers(self, valid_list):
        cmap = self.coords_map
        pts = list(valid_list)

        left_pts = [p for p in pts if cmap[p[0]][0] < 35.0]
        right_pts = [p for p in pts if cmap[p[0]][0] > 70.0]
        if len(left_pts) >= 4 and 0 < len(right_pts) <= 2:
            pts = [p for p in pts if cmap[p[0]][0] <= 70.0]
        elif len(right_pts) >= 4 and 0 < len(left_pts) <= 2:
            pts = [p for p in pts if cmap[p[0]][0] >= 35.0]

        while len(pts) >= 5:
            px_arr = np.array([cmap[p[0]][0] for p in pts], dtype=np.float32)
            py_arr = np.array([cmap[p[0]][1] for p in pts], dtype=np.float32)
            ix_arr = np.array([p[1] for p in pts], dtype=np.float32)
            iy_arr = np.array([p[2] for p in pts], dtype=np.float32)

            dpx = px_arr[None, :] - px_arr[:, None]
            dpy = py_arr[None, :] - py_arr[:, None]
            dix = ix_arr[None, :] - ix_arr[:, None]
            diy = iy_arr[None, :] - iy_arr[:, None]

            viol_x = (np.abs(dpy) <= 15.0) & (dpx > 10.0) & (dix < -18.0)
            viol_y = (np.abs(dpx) <= 12.0) & (dpy > 10.0) & (diy < -18.0)
            bad = viol_x | viol_x.T | viol_y | viol_y.T
            violations = bad.sum(axis=1)

            worst_idx = int(np.argmax(violations))
            if violations[worst_idx] == 0:
                break
            pts.pop(worst_idx)
        return pts

    @staticmethod
    def _is_non_collinear(pitch_pts):
        return (
            (float(np.max(pitch_pts[:, 0]) - np.min(pitch_pts[:, 0])) >= 4.0)
            and (float(np.max(pitch_pts[:, 1]) - np.min(pitch_pts[:, 1])) >= 4.0)
        )

    def _is_valid_homography(self, H_p2i, pitch_pts_inliers):
        if H_p2i is None or not np.all(np.isfinite(H_p2i)):
            return False
        if abs(float(np.linalg.det(H_p2i))) < 1e-8:
            return False
        cx = float(np.clip(np.mean(pitch_pts_inliers[:, 0]), 5.0, PITCH_L - 5.0))
        cy = float(np.clip(np.mean(pitch_pts_inliers[:, 1]), 5.0, PITCH_W - 5.0))
        patch = np.array(
            [[[cx - 2.0, cy - 2.0]], [[cx + 2.0, cy - 2.0]],
             [[cx + 2.0, cy + 2.0]], [[cx - 2.0, cy + 2.0]]],
            dtype=np.float32,
        )
        proj = cv2.perspectiveTransform(patch, H_p2i).reshape(-1, 2)
        if not np.all(np.isfinite(proj)):
            return False
        x, y = proj[:, 0], proj[:, 1]
        area = 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
        if area <= 10.0:
            return False
        len_x = float(np.linalg.norm(proj[1] - proj[0]))
        len_y = float(np.linalg.norm(proj[3] - proj[0]))
        if len_x < 4.0 or len_y < 1.0 or not (0.04 <= (len_y / len_x) <= 2.50):
            return False
        return (proj[1, 0] - proj[0, 0]) > 0.0 and (proj[3, 1] - proj[0, 1]) > 0.0

    def _refine_huber_irls(self, H_init, pitch_in, img_in, conf_in, px_scale):
        """
        Confidence-Weighted Huber IRLS Refinement (4 iterations):
        Gives higher authority to sharp high-confidence landmarks and smoothly down-weights noisy edges.
        """
        if len(pitch_in) <= 4:
            return H_init

        base_w = np.clip(conf_in.astype(np.float64), 0.25, 1.0) ** 1.6
        huber_delta = max(4.0, 7.5 * px_scale)
        H_best = H_init.copy()

        def _weighted_err(H_mat):
            proj = cv2.perspectiveTransform(pitch_in.reshape(-1, 1, 2), H_mat).reshape(-1, 2)
            errs = np.linalg.norm(proj - img_in, axis=1)
            return float(np.sum(errs * base_w) / np.sum(base_w)), errs

        best_werr, errs = _weighted_err(H_best)
        H_cur = H_best

        for _ in range(4):
            huber_w = np.where(errs <= huber_delta, 1.0, huber_delta / np.maximum(errs, 1e-6))
            w_total = base_w * huber_w
            H_cand = solve_weighted_homography_dlt(pitch_in, img_in, w_total)
            if H_cand is None or not self._is_valid_homography(H_cand, pitch_in):
                break
            werr, new_errs = _weighted_err(H_cand)
            if werr < best_werr - 1e-3:
                best_werr = werr
                H_best = H_cand
                errs = new_errs
                H_cur = H_cand
            else:
                break

        return H_best

    def _solve_single_hypothesis(self, pts_list, ransac_thresh, max_err_thresh, total_raw, px_scale):
        valid = self._filter_spatial_outliers(pts_list)
        if len(valid) < 4:
            return None
        pitch_pts = np.array([self.coords_map[k_id] for (k_id, _, _, _) in valid], dtype=np.float32)
        img_pts = np.array([[x, y] for (_, x, y, _) in valid], dtype=np.float32)
        confs = np.array([c for (_, _, _, c) in valid], dtype=np.float32)

        if not self._is_non_collinear(pitch_pts):
            return None

        # Upgrade #1: USAC_MAGSAC robust estimator (strict pass, then wide-angle lens fallback)
        method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
        min_needed = 4 if len(valid) <= 5 else min(6, max(4, int(np.ceil(len(valid) * 0.35))))

        H_cand, inlier_mask, inliers = None, None, 0
        pass_configs = [(ransac_thresh, min_needed)]
        if len(valid) >= 7:
            pass_configs.append((max(ransac_thresh * 1.65, 34.0 * px_scale), max(6, min_needed)))

        for r_thr, m_req in pass_configs:
            try:
                H_try, mask_try = cv2.findHomography(
                    pitch_pts, img_pts, method,
                    ransacReprojThreshold=r_thr,
                    maxIters=320,
                    confidence=0.995,
                )
            except Exception:
                H_try, mask_try = cv2.findHomography(pitch_pts, img_pts, cv2.RANSAC, ransacReprojThreshold=r_thr)

            if H_try is None or mask_try is None:
                continue
            imask = mask_try.ravel().astype(bool)
            n_inl = int(imask.sum())
            if n_inl >= m_req and self._is_non_collinear(pitch_pts[imask]) and self._is_valid_homography(H_try, pitch_pts[imask]):
                H_cand, inlier_mask, inliers = H_try, imask, n_inl
                break

        if H_cand is None:
            return None

        pitch_in = pitch_pts[inlier_mask]
        img_in = img_pts[inlier_mask]
        conf_in = confs[inlier_mask]

        # Upgrade #1b: Confidence-Weighted Huber IRLS + Stage-2 Inlier Expansion across full screen span
        H_cand = self._refine_huber_irls(H_cand, pitch_in, img_in, conf_in, px_scale)

        if len(valid) > inliers:
            all_proj = cv2.perspectiveTransform(pitch_pts.reshape(-1, 1, 2), H_cand).reshape(-1, 2)
            all_errs = np.linalg.norm(all_proj - img_pts, axis=1)
            exp_mask = all_errs <= min(ransac_thresh, 18.0 * px_scale)
            if int(exp_mask.sum()) > inliers and self._is_non_collinear(pitch_pts[exp_mask]):
                H_exp = self._refine_huber_irls(H_cand, pitch_pts[exp_mask], img_pts[exp_mask], confs[exp_mask], px_scale)
                if self._is_valid_homography(H_exp, pitch_pts[exp_mask]):
                    H_cand = H_exp
                    inlier_mask = exp_mask
                    inliers = int(exp_mask.sum())
                    pitch_in = pitch_pts[inlier_mask]
                    img_in = img_pts[inlier_mask]
                    conf_in = confs[inlier_mask]

        proj_img = cv2.perspectiveTransform(pitch_in.reshape(-1, 1, 2), H_cand).reshape(-1, 2)
        reproj_px = float(np.mean(np.linalg.norm(proj_img - img_in, axis=1)))
        if reproj_px > max(max_err_thresh, 30.0 * px_scale):
            return None

        return {
            "H_p2i": H_cand,
            "inliers": inliers,
            "reproj_px": reproj_px,
            "inlier_pitch": pitch_in,
            "score": inliers * 100.0 + float(np.sum(conf_in)) * 10.0 - reproj_px * 1.5,
        }

    @staticmethod
    def _screen_anchor_pts(frame_w: int, frame_h: int) -> np.ndarray:
        """4 well-conditioned IN-FRAME anchor points that always project to finite pitch meters."""
        w, h = float(frame_w), float(frame_h)
        return np.array(
            [[0.22 * w, 0.30 * h], [0.78 * w, 0.30 * h], [0.78 * w, 0.78 * h], [0.22 * w, 0.78 * h]],
            dtype=np.float32,
        )

    def _smooth_homography(self, H_p2i_new, pitch_pts_inliers, frame_w: int, frame_h: int, fps=30.0):
        """
        Adaptive One Euro Filter on 4 IN-FRAME screen anchors mapped into PITCH METERS (H_i2p).
        Eliminates off-screen vanishing-line explosion (previously up to 360,000px!) and wireframe lag.
        """
        try:
            H_i2p_new = np.linalg.inv(H_p2i_new)
            H_i2p_new = H_i2p_new / H_i2p_new[2, 2]
        except np.linalg.LinAlgError:
            return H_p2i_new

        screen_anchors = self._screen_anchor_pts(frame_w, frame_h)
        pitch_anchors_new = cv2.perspectiveTransform(screen_anchors.reshape(-1, 1, 2), H_i2p_new).reshape(-1, 2)
        if not np.all(np.isfinite(pitch_anchors_new)) or float(np.max(np.abs(pitch_anchors_new))) > 250.0:
            self._ref_filter.reset()
            return H_p2i_new

        dt = 1.0 / max(float(fps), 1.0)
        pitch_anchors_smooth = self._ref_filter(pitch_anchors_new, dt=dt, jump_reset_thresh=6.5)

        try:
            H_i2p_smooth = cv2.getPerspectiveTransform(screen_anchors, pitch_anchors_smooth.astype(np.float32))
            H_p2i_smooth = np.linalg.inv(H_i2p_smooth)
            H_p2i_smooth = H_p2i_smooth / H_p2i_smooth[2, 2]
            if self._is_valid_homography(H_p2i_smooth, pitch_pts_inliers):
                return H_p2i_smooth
        except Exception:
            pass

        self._ref_filter.set_state(pitch_anchors_new)
        return H_p2i_new

    def reset(self):
        self.H_p2i = None
        self.H_i2p = None
        self._ref_filter.reset()
        self.hold_count = 0

    def update(self, kpts_px, frame_w, frame_h, fps=30.0, H_step_flow=None, apply_smoothing=True):
        px_scale = max(frame_w, frame_h) / 1920.0
        ransac_thresh = self.ransac_px_thresh * px_scale
        max_err_thresh = self.max_reproj_px * px_scale

        raw_valid = [
            (k_id, v[0], v[1], v[2])
            for k_id, v in kpts_px.items()
            if k_id in self.coords_map and v[2] >= self.min_conf
        ]
        if len(raw_valid) < 4:
            raw_valid = [
                (k_id, v[0], v[1], v[2])
                for k_id, v in kpts_px.items()
                if k_id in self.coords_map and v[2] >= self.fallback_conf
            ]

        best, best_name = None, "raw"
        if len(raw_valid) >= 4:
            raw_ids = {p[0] for p in raw_valid}
            n_raw = len(raw_valid)
            for hyp_name, remap_dict in self.hypotheses:
                if remap_dict and not (raw_ids & remap_dict.keys()):
                    continue
                cand_pts = self._apply_remap(raw_valid, remap_dict)
                sol = self._solve_single_hypothesis(
                    cand_pts, ransac_thresh, max_err_thresh, total_raw=n_raw, px_scale=px_scale
                )
                if sol is None:
                    continue
                adj_score = sol["score"] + (15.0 if hyp_name == "raw" else 0.0)
                if best is None or adj_score > best["adj_score"]:
                    sol["adj_score"] = adj_score
                    best = sol
                    best_name = hyp_name

        if best is not None:
            H_p2i_out = (
                self._smooth_homography(best["H_p2i"], best["inlier_pitch"], frame_w, frame_h, fps=fps)
                if apply_smoothing
                else best["H_p2i"]
            )
            try:
                H_i2p_out = np.linalg.inv(H_p2i_out)
                H_i2p_out = H_i2p_out / H_i2p_out[2, 2]
                self.H_p2i = H_p2i_out
                self.H_i2p = H_i2p_out
                self._last_inlier_pitch = best["inlier_pitch"]
                self.hold_count = 0
                return self.H_i2p, self.H_p2i, {
                    "status": "OK",
                    "inliers": best["inliers"],
                    "total": len(raw_valid),
                    "reproj_px": best["reproj_px"],
                    "hypothesis": best_name,
                    "inlier_pitch": best["inlier_pitch"],
                }
            except np.linalg.LinAlgError:
                pass

        # Upgrade #3: Optical Flow Bridge when AI has < 4 keypoints or bad fit
        if self.H_p2i is not None and self.hold_count < self.max_hold_frames:
            self.hold_count += 1
            if H_step_flow is not None:
                H_bridged = H_step_flow @ self.H_p2i
                if abs(H_bridged[2, 2]) > 1e-10:
                    H_bridged = H_bridged / H_bridged[2, 2]
                if self._is_valid_homography(H_bridged, self._last_inlier_pitch):
                    try:
                        H_inv = np.linalg.inv(H_bridged)
                        H_inv = H_inv / H_inv[2, 2]
                        self.H_p2i = H_bridged
                        self.H_i2p = H_inv
                        # Keep One Euro filter synced with optical flow transport in pitch-meter space
                        screen_anchors = self._screen_anchor_pts(frame_w, frame_h)
                        pitch_flow = cv2.perspectiveTransform(
                            screen_anchors.reshape(-1, 1, 2), H_inv
                        ).reshape(-1, 2)
                        if np.all(np.isfinite(pitch_flow)) and float(np.max(np.abs(pitch_flow))) <= 250.0:
                            self._ref_filter.set_state(pitch_flow)
                        bridge_status = "OK" if self.hold_count <= 6 else "HOLD"
                        return self.H_i2p, self.H_p2i, {
                            "status": bridge_status,
                            "inliers": 0,
                            "total": len(raw_valid),
                            "reproj_px": 0.0,
                            "hypothesis": "flow_bridge",
                        }
                    except np.linalg.LinAlgError:
                        pass

            return self.H_i2p, self.H_p2i, {
                "status": "HOLD",
                "inliers": 0,
                "total": len(raw_valid),
                "reproj_px": 0.0,
                "hypothesis": "hold",
            }

        self.reset()
        return None, None, {
            "status": "N/A",
            "inliers": 0,
            "total": len(raw_valid),
            "reproj_px": 0.0,
            "hypothesis": "none",
        }

    def image_to_pitch(self, pts_xy):
        if self.H_i2p is None or len(pts_xy) == 0:
            return np.empty((0, 2), dtype=np.float32)
        return cv2.perspectiveTransform(np.asarray(pts_xy, dtype=np.float32).reshape(-1, 1, 2), self.H_i2p).reshape(-1, 2)

    def pitch_to_image(self, pts_m):
        if self.H_p2i is None or len(pts_m) == 0:
            return np.empty((0, 2), dtype=np.float32)
        return cv2.perspectiveTransform(np.asarray(pts_m, dtype=np.float32).reshape(-1, 1, 2), self.H_p2i).reshape(-1, 2)