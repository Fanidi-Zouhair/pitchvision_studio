//! FIFA 2D Homography Engine (105m x 68m):
//! - Weighted Normalized DLT (Hartley normalization + nalgebra SVD)
//! - RANSAC/USAC-style robust solver with Huber IRLS + Stage-2 inlier expansion
//! - Adaptive 1€ Filter for screen anchors in pitch meters
//! - Pure-Rust sparse pyramidal Lucas-Kanade optical-flow bridge (Shi-Tomasi + FB check + RANSAC)
//! - 2D Convex Hull (Andrew's monotone chain) for camera FOV polygon

use crate::config::{PITCH_L, PITCH_W};
use crate::pitch_detector::KptMap;
use nalgebra::{DMatrix, Matrix3, Vector3};
use once_cell::sync::Lazy;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use std::collections::{HashMap, HashSet};

pub type Mat3 = Matrix3<f64>;

pub static PITCH_COORDS_33: Lazy<HashMap<i32, (f64, f64)>> = Lazy::new(|| {
    [
        // Left half (13 pts)
        (1, (0.0, 0.0)),
        (2, (0.0, 13.84)),
        (3, (16.5, 13.84)),
        (4, (16.5, 54.16)),
        (5, (0.0, 54.16)),
        (6, (0.0, 68.0)),
        (7, (0.0, 43.16)),
        (8, (0.0, 24.84)),
        (9, (5.5, 24.84)),
        (10, (5.5, 43.16)),
        (27, (16.5, 26.69)),
        (28, (16.5, 41.31)),
        (31, (20.15, 34.0)),
        // Center (7 pts)
        (11, (52.5, 0.0)),
        (12, (52.5, 24.85)),
        (13, (43.35, 34.0)),
        (14, (52.5, 43.15)),
        (15, (61.65, 34.0)),
        (16, (52.5, 68.0)),
        (33, (52.5, 34.0)),
        // Right half (13 pts)
        (22, (105.0, 0.0)),
        (21, (105.0, 13.84)),
        (20, (88.5, 13.84)),
        (19, (88.5, 54.16)),
        (18, (105.0, 54.16)),
        (17, (105.0, 68.0)),
        (24, (105.0, 24.84)),
        (23, (99.5, 24.84)),
        (26, (105.0, 43.16)),
        (25, (99.5, 43.16)),
        (30, (88.5, 26.69)),
        (29, (88.5, 41.31)),
        (32, (84.85, 34.0)),
    ]
    .into_iter()
    .collect()
});

pub static PITCH_COORDS_39: Lazy<HashMap<i32, (f64, f64)>> = Lazy::new(|| {
    [
        (17, (0.0, 0.0)),
        (16, (0.0, 13.84)),
        (15, (0.0, 24.84)),
        (12, (0.0, 43.16)),
        (11, (0.0, 54.16)),
        (10, (0.0, 68.0)),
        (36, (5.5, 24.84)),
        (37, (5.5, 43.16)),
        (31, (16.5, 13.84)),
        (32, (16.5, 26.69)),
        (34, (16.5, 41.31)),
        (35, (16.5, 54.16)),
        (33, (20.15, 34.0)),
        (18, (52.5, 0.0)),
        (19, (52.5, 24.85)),
        (21, (43.35, 34.0)),
        (39, (52.5, 34.0)),
        (20, (61.65, 34.0)),
        (22, (52.5, 43.15)),
        (9, (52.5, 68.0)),
        (1, (105.0, 0.0)),
        (2, (105.0, 13.84)),
        (3, (105.0, 24.84)),
        (6, (105.0, 43.16)),
        (7, (105.0, 54.16)),
        (8, (105.0, 68.0)),
        (28, (99.5, 24.84)),
        (29, (99.5, 43.16)),
        (23, (88.5, 13.84)),
        (24, (88.5, 26.69)),
        (26, (88.5, 41.31)),
        (27, (88.5, 54.16)),
        (25, (84.85, 34.0)),
    ]
    .into_iter()
    .collect()
});

#[inline]
pub fn project_pt(h: &Mat3, x: f64, y: f64) -> Option<(f64, f64)> {
    let v = h * Vector3::new(x, y, 1.0);
    if !v.z.is_finite() || v.z.abs() <= 1e-6 {
        return None;
    }
    let px = v.x / v.z;
    let py = v.y / v.z;
    if px.is_finite() && py.is_finite() {
        Some((px, py))
    } else {
        None
    }
}

#[inline]
pub fn invert_homography(h: &Mat3) -> Option<Mat3> {
    let inv = h.try_inverse()?;
    if inv[(2, 2)].abs() < 1e-12 || !inv.iter().all(|v| v.is_finite()) {
        return None;
    }
    Some(inv / inv[(2, 2)])
}

pub fn normalize_points_2d(pts: &[(f64, f64)]) -> (Vec<(f64, f64)>, Mat3) {
    let n = pts.len() as f64;
    let mx = pts.iter().map(|p| p.0).sum::<f64>() / n;
    let my = pts.iter().map(|p| p.1).sum::<f64>() / n;
    let mean_dist = pts
        .iter()
        .map(|p| (p.0 - mx).hypot(p.1 - my))
        .sum::<f64>()
        / n;
    let scale = std::f64::consts::SQRT_2 / mean_dist.max(1e-6);
    let t = Mat3::new(scale, 0.0, -scale * mx, 0.0, scale, -scale * my, 0.0, 0.0, 1.0);
    let norm = pts
        .iter()
        .map(|&(x, y)| (scale * (x - mx), scale * (y - my)))
        .collect();
    (norm, t)
}

pub fn solve_weighted_homography_dlt(
    src_pts: &[(f64, f64)],
    dst_pts: &[(f64, f64)],
    weights: &[f64],
) -> Option<Mat3> {
    let n = src_pts.len();
    if n < 4 || dst_pts.len() != n || weights.len() != n {
        return None;
    }
    let (src_n, t_src) = normalize_points_2d(src_pts);
    let (dst_n, t_dst) = normalize_points_2d(dst_pts);
    let t_dst_inv = t_dst.try_inverse()?;

    let mut a = DMatrix::<f64>::zeros(2 * n, 9);
    for i in 0..n {
        let w = weights[i].max(1e-4).sqrt();
        let (x, y) = src_n[i];
        let (u, v) = dst_n[i];
        let r0 = 2 * i;
        let r1 = r0 + 1;
        a[(r0, 0)] = -w * x;
        a[(r0, 1)] = -w * y;
        a[(r0, 2)] = -w;
        a[(r0, 6)] = w * u * x;
        a[(r0, 7)] = w * u * y;
        a[(r0, 8)] = w * u;

        a[(r1, 3)] = -w * x;
        a[(r1, 4)] = -w * y;
        a[(r1, 5)] = -w;
        a[(r1, 6)] = w * v * x;
        a[(r1, 7)] = w * v * y;
        a[(r1, 8)] = w * v;
    }

    // Fast exact 9x9 normal-equation eigendecomposition (handles n == 4 thin-SVD case cleanly & much faster than DMatrix SVD)
    let mut ata = nalgebra::SMatrix::<f64, 9, 9>::zeros();
    for r in 0..(2 * n) {
        for c in 0..9 {
            let v = a[(r, c)];
            if v != 0.0 {
                for c2 in c..9 {
                    ata[(c, c2)] += v * a[(r, c2)];
                }
            }
        }
    }
    for r in 0..9 {
        for c in 0..r {
            ata[(r, c)] = ata[(c, r)];
        }
    }
    let eig = ata.symmetric_eigen();
    let mut min_i = 0usize;
    let mut min_v = eig.eigenvalues[0];
    for i in 1..9 {
        if eig.eigenvalues[i] < min_v {
            min_v = eig.eigenvalues[i];
            min_i = i;
        }
    }
    let col = eig.eigenvectors.column(min_i);
    let h_n = Mat3::new(
        col[0], col[1], col[2], col[3], col[4], col[5], col[6], col[7], col[8],
    );
    let h = t_dst_inv * h_n * t_src;
    if h[(2, 2)].abs() < 1e-10 || !h.iter().all(|v| v.is_finite()) {
        return None;
    }
    Some(h / h[(2, 2)])
}

pub fn solve_homography_4pt(src: &[(f64, f64); 4], dst: &[(f64, f64); 4]) -> Option<Mat3> {
    solve_weighted_homography_dlt(src, dst, &[1.0, 1.0, 1.0, 1.0])
}

pub fn screen_anchor_pts(frame_w: usize, frame_h: usize) -> [(f64, f64); 4] {
    let w = frame_w as f64;
    let h = frame_h as f64;
    [
        (0.22 * w, 0.30 * h),
        (0.78 * w, 0.30 * h),
        (0.78 * w, 0.78 * h),
        (0.22 * w, 0.78 * h),
    ]
}

pub fn convex_hull_2d(mut pts: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
    if pts.len() < 3 {
        return pts;
    }
    pts.sort_by(|a, b| {
        a[0].partial_cmp(&b[0])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a[1].partial_cmp(&b[1]).unwrap_or(std::cmp::Ordering::Equal))
    });
    pts.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-6 && (a[1] - b[1]).abs() < 1e-6);
    if pts.len() < 3 {
        return pts;
    }
    let cross = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let mut lower = Vec::new();
    for &p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper = Vec::new();
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

#[derive(Clone, Debug)]
pub struct HomographyInfo {
    pub status: &'static str,
    pub inliers: usize,
    pub reproj_px: f64,
    pub inlier_pitch: Vec<(f64, f64)>,
}

pub struct PitchHomography2D {
    pub schema: String,
    pub coords_map: &'static HashMap<i32, (f64, f64)>,
    pub min_conf: f32,
    pub fallback_conf: f32,
    pub ransac_px_thresh: f64,
    pub max_reproj_px: f64,
    pub max_hold_frames: usize,
    pub h_p2i: Option<Mat3>,
    pub h_i2p: Option<Mat3>,
    pub last_inlier_pitch: Vec<(f64, f64)>,
    pub hold_count: usize,
    pub pitch_grid: Vec<(f64, f64)>,
}

impl PitchHomography2D {
    pub fn new(schema: &str) -> Self {
        let coords_map: &'static HashMap<i32, (f64, f64)> = if schema == "native33" {
            &PITCH_COORDS_33
        } else {
            &PITCH_COORDS_39
        };
        let mut pitch_grid = Vec::with_capacity(28 * 20);
        for iy in 0..20 {
            let y = (iy as f64 / 19.0) * PITCH_W as f64;
            for ix in 0..28 {
                let x = (ix as f64 / 27.0) * PITCH_L as f64;
                pitch_grid.push((x, y));
            }
        }
        Self {
            schema: schema.to_string(),
            coords_map,
            min_conf: 0.45,
            fallback_conf: 0.35,
            ransac_px_thresh: 22.0,
            max_reproj_px: 26.0,
            max_hold_frames: 14,
            h_p2i: None,
            h_i2p: None,
            last_inlier_pitch: vec![(52.5, 34.0)],
            hold_count: 0,
            pitch_grid,
        }
    }

    pub fn reset(&mut self) {
        self.h_p2i = None;
        self.h_i2p = None;
        self.hold_count = 0;
    }

    fn apply_remap(raw_valid: &[(i32, f64, f64, f64)], remap: &[(i32, i32)]) -> Vec<(i32, f64, f64, f64)> {
        if remap.is_empty() {
            return raw_valid.to_vec();
        }
        let remap_map: HashMap<i32, i32> = remap.iter().copied().collect();
        let mut used = HashSet::new();
        let mut out = Vec::new();
        for &p in raw_valid {
            if !remap_map.contains_key(&p.0) {
                used.insert(p.0);
                out.push(p);
            }
        }
        for &p in raw_valid {
            if let Some(&new_id) = remap_map.get(&p.0) {
                if !used.contains(&new_id) {
                    used.insert(new_id);
                    out.push((new_id, p.1, p.2, p.3));
                }
            }
        }
        out
    }

    fn filter_spatial_outliers(&self, valid_list: &[(i32, f64, f64, f64)]) -> Vec<(i32, f64, f64, f64)> {
        let cmap = self.coords_map;
        let mut pts = valid_list.to_vec();

        let left_n = pts.iter().filter(|p| cmap[&p.0].0 < 35.0).count();
        let right_n = pts.iter().filter(|p| cmap[&p.0].0 > 70.0).count();
        if left_n >= 4 && right_n > 0 && right_n <= 2 {
            pts.retain(|p| cmap[&p.0].0 <= 70.0);
        } else if right_n >= 4 && left_n > 0 && left_n <= 2 {
            pts.retain(|p| cmap[&p.0].0 >= 35.0);
        }

        while pts.len() >= 5 {
            let m = pts.len();
            let mut violations = vec![0usize; m];
            for i in 0..m {
                let (px_i, py_i) = cmap[&pts[i].0];
                let (ix_i, iy_i) = (pts[i].1, pts[i].2);
                for j in 0..m {
                    let (px_j, py_j) = cmap[&pts[j].0];
                    let (ix_j, iy_j) = (pts[j].1, pts[j].2);
                    let dpx = px_j - px_i;
                    let dpy = py_j - py_i;
                    let dix = ix_j - ix_i;
                    let diy = iy_j - iy_i;
                    let vx = dpy.abs() <= 15.0 && dpx > 10.0 && dix < -18.0;
                    let vy = dpx.abs() <= 12.0 && dpy > 10.0 && diy < -18.0;
                    if vx || vy {
                        violations[i] += 1;
                        violations[j] += 1;
                    }
                }
            }
            let (worst_i, &worst_v) = violations
                .iter()
                .enumerate()
                .max_by_key(|(_, &v)| v)
                .unwrap();
            if worst_v == 0 {
                break;
            }
            pts.remove(worst_i);
        }
        pts
    }

    fn is_non_collinear(pitch_pts: &[(f64, f64)]) -> bool {
        if pitch_pts.len() < 4 {
            return false;
        }
        let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut min_y, mut max_y) = (f64::INFINITY, f64::NEG_INFINITY);
        for &(x, y) in pitch_pts {
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
        (max_x - min_x) >= 4.0 && (max_y - min_y) >= 4.0
    }

    pub fn is_valid_homography(h_p2i: &Mat3, pitch_inliers: &[(f64, f64)]) -> bool {
        if !h_p2i.iter().all(|v| v.is_finite()) {
            return false;
        }
        if h_p2i.determinant().abs() < 1e-8 {
            return false;
        }
        if pitch_inliers.is_empty() {
            return false;
        }
        let mx = pitch_inliers.iter().map(|p| p.0).sum::<f64>() / pitch_inliers.len() as f64;
        let my = pitch_inliers.iter().map(|p| p.1).sum::<f64>() / pitch_inliers.len() as f64;
        let cx = mx.clamp(5.0, PITCH_L as f64 - 5.0);
        let cy = my.clamp(5.0, PITCH_W as f64 - 5.0);
        let patch = [
            (cx - 2.0, cy - 2.0),
            (cx + 2.0, cy - 2.0),
            (cx + 2.0, cy + 2.0),
            (cx - 2.0, cy + 2.0),
        ];
        let mut proj = [(0.0, 0.0); 4];
        for i in 0..4 {
            match project_pt(h_p2i, patch[i].0, patch[i].1) {
                Some(p) => proj[i] = p,
                None => return false,
            }
        }
        let mut area = 0.0;
        for i in 0..4 {
            let j = (i + 1) % 4;
            area += proj[i].0 * proj[j].1 - proj[i].1 * proj[j].0;
        }
        area *= 0.5;
        if area <= 10.0 {
            return false;
        }
        let len_x = (proj[1].0 - proj[0].0).hypot(proj[1].1 - proj[0].1);
        let len_y = (proj[3].0 - proj[0].0).hypot(proj[3].1 - proj[0].1);
        if len_x < 4.0 || len_y < 1.0 {
            return false;
        }
        let ratio = len_y / len_x;
        if !(0.04..=2.50).contains(&ratio) {
            return false;
        }
        (proj[1].0 - proj[0].0) > 0.0 && (proj[3].1 - proj[0].1) > 0.0
    }

    fn refine_huber_irls(
        h_init: &Mat3,
        pitch_in: &[(f64, f64)],
        img_in: &[(f64, f64)],
        conf_in: &[f64],
        px_scale: f64,
    ) -> Mat3 {
        let n = pitch_in.len();
        if n <= 4 {
            return *h_init;
        }
        let base_w: Vec<f64> = conf_in.iter().map(|c| c.clamp(0.25, 1.0).powf(1.6)).collect();
        let w_sum: f64 = base_w.iter().sum();
        let huber_delta = (7.5 * px_scale).max(4.0);

        let eval_err = |h_mat: &Mat3| -> (f64, Vec<f64>) {
            let mut errs = Vec::with_capacity(n);
            let mut acc = 0.0;
            for i in 0..n {
                let e = match project_pt(h_mat, pitch_in[i].0, pitch_in[i].1) {
                    Some((px, py)) => (px - img_in[i].0).hypot(py - img_in[i].1),
                    None => 1e6,
                };
                acc += e * base_w[i];
                errs.push(e);
            }
            (acc / w_sum.max(1e-9), errs)
        };

        let mut h_best = *h_init;
        let (mut best_werr, mut errs) = eval_err(&h_best);

        for _ in 0..4 {
            let w_tot: Vec<f64> = (0..n)
                .map(|i| {
                    let hw = if errs[i] <= huber_delta {
                        1.0
                    } else {
                        huber_delta / errs[i].max(1e-6)
                    };
                    base_w[i] * hw
                })
                .collect();
            let Some(h_cand) = solve_weighted_homography_dlt(pitch_in, img_in, &w_tot) else {
                break;
            };
            if !Self::is_valid_homography(&h_cand, pitch_in) {
                break;
            }
            let (werr, new_errs) = eval_err(&h_cand);
            if werr < best_werr - 1e-3 {
                best_werr = werr;
                h_best = h_cand;
                errs = new_errs;
            } else {
                break;
            }
        }
        h_best
    }

    fn ransac_homography(
        pitch_pts: &[(f64, f64)],
        img_pts: &[(f64, f64)],
        thresh: f64,
        max_iters: usize,
        min_needed: usize,
    ) -> Option<(Mat3, Vec<bool>, usize)> {
        let n = pitch_pts.len();
        if n < 4 {
            return None;
        }
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let idxs: Vec<usize> = (0..n).collect();

        let mut best_score = f64::NEG_INFINITY;
        let mut best_h: Option<Mat3> = None;
        let mut best_mask: Vec<bool> = Vec::new();
        let mut best_inliers = 0usize;

        let iters = if n == 4 { 1 } else { max_iters };
        let thresh_sq = thresh * thresh;

        for _ in 0..iters {
            let sample: Vec<usize> = if n == 4 {
                idxs.clone()
            } else {
                idxs.choose_multiple(&mut rng, 4).copied().collect()
            };
            let s_src = [
                pitch_pts[sample[0]],
                pitch_pts[sample[1]],
                pitch_pts[sample[2]],
                pitch_pts[sample[3]],
            ];
            let s_dst = [
                img_pts[sample[0]],
                img_pts[sample[1]],
                img_pts[sample[2]],
                img_pts[sample[3]],
            ];
            if !Self::is_non_collinear(&s_src) {
                continue;
            }
            let Some(h_try) = solve_homography_4pt(&s_src, &s_dst) else {
                continue;
            };
            // MAGSAC-like truncated quadratic score (smoother than hard binary count)
            let mut mask = vec![false; n];
            let mut n_inl = 0usize;
            let mut score = 0.0;
            let mut inl_pitch = Vec::with_capacity(n);
            for i in 0..n {
                if let Some((px, py)) = project_pt(&h_try, pitch_pts[i].0, pitch_pts[i].1) {
                    let dx = px - img_pts[i].0;
                    let dy = py - img_pts[i].1;
                    let d2 = dx * dx + dy * dy;
                    if d2 <= thresh_sq {
                        mask[i] = true;
                        n_inl += 1;
                        inl_pitch.push(pitch_pts[i]);
                        score += 1.0 - 0.5 * (d2 / thresh_sq);
                    }
                }
            }
            if n_inl >= min_needed
                && score > best_score
                && Self::is_non_collinear(&inl_pitch)
                && Self::is_valid_homography(&h_try, &inl_pitch)
            {
                best_score = score;
                best_h = Some(h_try);
                best_mask = mask;
                best_inliers = n_inl;
                if n_inl == n && score > n as f64 * 0.92 {
                    break;
                }
            }
        }
        best_h.map(|h| (h, best_mask, best_inliers))
    }

    fn solve_single_hypothesis(
        &self,
        pts_list: &[(i32, f64, f64, f64)],
        ransac_thresh: f64,
        max_err_thresh: f64,
        px_scale: f64,
    ) -> Option<(Mat3, usize, f64, Vec<(f64, f64)>, f64)> {
        let valid = self.filter_spatial_outliers(pts_list);
        if valid.len() < 4 {
            return None;
        }
        let pitch_pts: Vec<(f64, f64)> = valid.iter().map(|p| self.coords_map[&p.0]).collect();
        let img_pts: Vec<(f64, f64)> = valid.iter().map(|p| (p.1, p.2)).collect();
        let confs: Vec<f64> = valid.iter().map(|p| p.3).collect();
        if !Self::is_non_collinear(&pitch_pts) {
            return None;
        }

        let min_needed = if valid.len() <= 5 {
            4
        } else {
            6.min(4.max((valid.len() as f64 * 0.35).ceil() as usize))
        };

        let mut pass_cfgs = vec![(ransac_thresh, min_needed)];
        if valid.len() >= 7 {
            pass_cfgs.push(((ransac_thresh * 1.65).max(34.0 * px_scale), 6.max(min_needed)));
        }

        let mut chosen: Option<(Mat3, Vec<bool>, usize)> = None;
        for (r_thr, m_req) in pass_cfgs {
            if let Some(res) = Self::ransac_homography(&pitch_pts, &img_pts, r_thr, 160, m_req) {
                chosen = Some(res);
                break;
            }
        }
        let (mut h_cand, mut inlier_mask, mut inliers) = chosen?;

        let collect_in = |mask: &[bool]| -> (Vec<(f64, f64)>, Vec<(f64, f64)>, Vec<f64>) {
            let mut p = Vec::new();
            let mut im = Vec::new();
            let mut cf = Vec::new();
            for i in 0..mask.len() {
                if mask[i] {
                    p.push(pitch_pts[i]);
                    im.push(img_pts[i]);
                    cf.push(confs[i]);
                }
            }
            (p, im, cf)
        };

        let (mut pitch_in, mut img_in, mut conf_in) = collect_in(&inlier_mask);
        h_cand = Self::refine_huber_irls(&h_cand, &pitch_in, &img_in, &conf_in, px_scale);

        if valid.len() > inliers {
            let exp_thr = ransac_thresh.min(18.0 * px_scale);
            let mut exp_mask = vec![false; valid.len()];
            let mut exp_n = 0usize;
            for i in 0..valid.len() {
                if let Some((px, py)) = project_pt(&h_cand, pitch_pts[i].0, pitch_pts[i].1) {
                    if (px - img_pts[i].0).hypot(py - img_pts[i].1) <= exp_thr {
                        exp_mask[i] = true;
                        exp_n += 1;
                    }
                }
            }
            if exp_n > inliers {
                let (ep, ei, ec) = collect_in(&exp_mask);
                if Self::is_non_collinear(&ep) {
                    let h_exp = Self::refine_huber_irls(&h_cand, &ep, &ei, &ec, px_scale);
                    if Self::is_valid_homography(&h_exp, &ep) {
                        h_cand = h_exp;
                        inlier_mask = exp_mask;
                        inliers = exp_n;
                        pitch_in = ep;
                        img_in = ei;
                        conf_in = ec;
                    }
                }
            }
        }
        let _ = &inlier_mask;

        let mut err_sum = 0.0;
        for i in 0..pitch_in.len() {
            if let Some((px, py)) = project_pt(&h_cand, pitch_in[i].0, pitch_in[i].1) {
                err_sum += (px - img_in[i].0).hypot(py - img_in[i].1);
            } else {
                return None;
            }
        }
        let reproj_px = err_sum / pitch_in.len() as f64;
        if reproj_px > max_err_thresh.max(30.0 * px_scale) {
            return None;
        }
        let conf_sum: f64 = conf_in.iter().sum();
        let score = inliers as f64 * 100.0 + conf_sum * 10.0 - reproj_px * 1.5;
        Some((h_cand, inliers, reproj_px, pitch_in, score))
    }

    pub fn update(
        &mut self,
        kpts_px: &KptMap,
        frame_w: usize,
        frame_h: usize,
        h_step_flow: Option<&Mat3>,
    ) -> (Option<Mat3>, Option<Mat3>, HomographyInfo) {
        let px_scale = frame_w.max(frame_h) as f64 / 1920.0;
        let ransac_thresh = self.ransac_px_thresh * px_scale;
        let max_err_thresh = self.max_reproj_px * px_scale;

        let mut raw_valid: Vec<(i32, f64, f64, f64)> = kpts_px
            .iter()
            .filter(|(k, v)| self.coords_map.contains_key(k) && v.2 >= self.min_conf)
            .map(|(&k, &(x, y, c))| (k, x as f64, y as f64, c as f64))
            .collect();
        if raw_valid.len() < 4 {
            raw_valid = kpts_px
                .iter()
                .filter(|(k, v)| self.coords_map.contains_key(k) && v.2 >= self.fallback_conf)
                .map(|(&k, &(x, y, c))| (k, x as f64, y as f64, c as f64))
                .collect();
        }

        let hyps: &[(&str, &[(i32, i32)])] = if self.schema == "native33" {
            &[("raw", &[])]
        } else {
            &[
                ("raw", &[]),
                ("arc_left_fix", &[(26, 33), (25, 33)]),
                (
                    "center_from_right",
                    &[(1, 18), (2, 19), (23, 21), (27, 22), (8, 9), (26, 33), (25, 33)],
                ),
                (
                    "center_from_left",
                    &[(17, 18), (16, 19), (31, 20), (35, 22), (10, 9), (34, 25), (33, 25)],
                ),
            ]
        };

        let mut best: Option<(Mat3, usize, f64, Vec<(f64, f64)>, f64)> = None;
        if raw_valid.len() >= 4 {
            let raw_ids: HashSet<i32> = raw_valid.iter().map(|p| p.0).collect();
            for &(h_name, remap) in hyps {
                if !remap.is_empty() && !remap.iter().any(|(k, _)| raw_ids.contains(k)) {
                    continue;
                }
                let cand = Self::apply_remap(&raw_valid, remap);
                if let Some((h, inl, rpx, inl_p, score)) =
                    self.solve_single_hypothesis(&cand, ransac_thresh, max_err_thresh, px_scale)
                {
                    let adj = score + if h_name == "raw" { 15.0 } else { 0.0 };
                    if best.as_ref().map_or(true, |b| adj > b.4) {
                        best = Some((h, inl, rpx, inl_p, adj));
                    }
                }
            }
        }

        if let Some((h_p2i, inliers, reproj_px, inl_pitch, _)) = best {
            if let Some(h_i2p) = invert_homography(&h_p2i) {
                self.h_p2i = Some(h_p2i);
                self.h_i2p = Some(h_i2p);
                self.last_inlier_pitch = inl_pitch.clone();
                self.hold_count = 0;
                return (
                    Some(h_i2p),
                    Some(h_p2i),
                    HomographyInfo {
                        status: "OK",
                        inliers,
                        reproj_px,
                        inlier_pitch: inl_pitch,
                    },
                );
            }
        }

        if let Some(prev_p2i) = self.h_p2i {
            if self.hold_count < self.max_hold_frames {
                self.hold_count += 1;
                if let Some(h_step) = h_step_flow {
                    let mut h_b = h_step * prev_p2i;
                    if h_b[(2, 2)].abs() > 1e-10 {
                        h_b /= h_b[(2, 2)];
                        if Self::is_valid_homography(&h_b, &self.last_inlier_pitch) {
                            if let Some(h_inv) = invert_homography(&h_b) {
                                self.h_p2i = Some(h_b);
                                self.h_i2p = Some(h_inv);
                                let status = if self.hold_count <= 6 { "OK" } else { "HOLD" };
                                return (
                                    Some(h_inv),
                                    Some(h_b),
                                    HomographyInfo {
                                        status,
                                        inliers: 0,
                                        reproj_px: 0.0,
                                        inlier_pitch: Vec::new(),
                                    },
                                );
                            }
                        }
                    }
                }
                return (
                    self.h_i2p,
                    self.h_p2i,
                    HomographyInfo {
                        status: "HOLD",
                        inliers: 0,
                        reproj_px: 0.0,
                        inlier_pitch: Vec::new(),
                    },
                );
            }
        }

        self.reset();
        (
            None,
            None,
            HomographyInfo {
                status: "N/A",
                inliers: 0,
                reproj_px: 0.0,
                inlier_pitch: Vec::new(),
            },
        )
    }
}

/// Simple sparse Lucas-Kanade optical-flow homography bridge on strided grayscale frames.
pub fn estimate_camera_flow_homography(
    prev: &[u8],
    curr: &[u8],
    gw: usize,
    gh: usize,
    scale_x: f64,
    scale_y: f64,
) -> Option<Mat3> {
    if prev.len() != gw * gh || curr.len() != gw * gh || gw < 32 || gh < 24 {
        return None;
    }

    // Fast Shi-Tomasi corner selection (grid step 8x8)
    let mut corners: Vec<(f64, f64, f32)> = Vec::new();
    let half = 3isize;
    for y in (8..(gh - 8)).step_by(6) {
        for x in (8..(gw - 8)).step_by(6) {
            let mut sxx = 0.0_f32;
            let mut syy = 0.0_f32;
            let mut sxy = 0.0_f32;
            for dy in -half..=half {
                let yy = (y as isize + dy) as usize;
                for dx in -half..=half {
                    let xx = (x as isize + dx) as usize;
                    let gx = prev[yy * gw + xx + 1] as f32 - prev[yy * gw + xx - 1] as f32;
                    let gy = prev[(yy + 1) * gw + xx] as f32 - prev[(yy - 1) * gw + xx] as f32;
                    sxx += gx * gx;
                    syy += gy * gy;
                    sxy += gx * gy;
                }
            }
            let trace = sxx + syy;
            let det = sxx * syy - sxy * sxy;
            let disc = ((trace * trace * 0.25) - det).max(0.0).sqrt();
            let lam_min = trace * 0.5 - disc;
            if lam_min > 500.0 {
                corners.push((x as f64, y as f64, lam_min));
            }
        }
    }
    if corners.len() < 10 {
        return None;
    }
    corners.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
    let mut selected: Vec<(f64, f64)> = Vec::with_capacity(64);
    for (x, y, _) in corners {
        if !selected.iter().any(|&(sx, sy)| (x - sx).hypot(y - sy) < 10.0) {
            selected.push((x, y));
            if selected.len() >= 64 {
                break;
            }
        }
    }
    if selected.len() < 10 {
        return None;
    }

    #[inline]
    fn sample_bilin(img: &[u8], w: usize, h: usize, x: f64, y: f64) -> f64 {
        let xc = x.clamp(0.0, (w - 1) as f64);
        let yc = y.clamp(0.0, (h - 1) as f64);
        let x0 = xc.floor() as usize;
        let y0 = yc.floor() as usize;
        let x1 = (x0 + 1).min(w - 1);
        let y1 = (y0 + 1).min(h - 1);
        let fx = xc - x0 as f64;
        let fy = yc - y0 as f64;
        let top = img[y0 * w + x0] as f64 * (1.0 - fx) + img[y0 * w + x1] as f64 * fx;
        let bot = img[y1 * w + x0] as f64 * (1.0 - fx) + img[y1 * w + x1] as f64 * fx;
        top * (1.0 - fy) + bot * fy
    }

    let lk_track = |img0: &[u8], img1: &[u8], x0: f64, y0: f64| -> Option<(f64, f64)> {
        let mut vx = 0.0_f64;
        let mut vy = 0.0_f64;
        let win = 5isize;
        let mut gxx = 0.0;
        let mut gyy = 0.0;
        let mut gxy = 0.0;
        let mut gxs = Vec::with_capacity(121);
        let mut gys = Vec::with_capacity(121);
        let mut i0s = Vec::with_capacity(121);

        for dy in -win..=win {
            for dx in -win..=win {
                let px = x0 + dx as f64;
                let py = y0 + dy as f64;
                if px < 1.0 || py < 1.0 || px >= (gw - 2) as f64 || py >= (gh - 2) as f64 {
                    return None;
                }
                let gx = 0.5 * (sample_bilin(img0, gw, gh, px + 1.0, py) - sample_bilin(img0, gw, gh, px - 1.0, py));
                let gy = 0.5 * (sample_bilin(img0, gw, gh, px, py + 1.0) - sample_bilin(img0, gw, gh, px, py - 1.0));
                gxx += gx * gx;
                gyy += gy * gy;
                gxy += gx * gy;
                gxs.push(gx);
                gys.push(gy);
                i0s.push(sample_bilin(img0, gw, gh, px, py));
            }
        }
        let det = gxx * gyy - gxy * gxy;
        if det < 1e-2 {
            return None;
        }
        let inv_det = 1.0 / det;

        for _ in 0..8 {
            let mut bx = 0.0;
            let mut by = 0.0;
            let mut k = 0;
            for dy in -win..=win {
                for dx in -win..=win {
                    let qx = x0 + dx as f64 + vx;
                    let qy = y0 + dy as f64 + vy;
                    if qx < 0.0 || qy < 0.0 || qx >= (gw - 1) as f64 || qy >= (gh - 1) as f64 {
                        return None;
                    }
                    let it = sample_bilin(img1, gw, gh, qx, qy) - i0s[k];
                    bx -= gxs[k] * it;
                    by -= gys[k] * it;
                    k += 1;
                }
            }
            let dvx = (gyy * bx - gxy * by) * inv_det;
            let dvy = (-gxy * bx + gxx * by) * inv_det;
            vx += dvx;
            vy += dvy;
            if dvx.hypot(dvy) < 0.03 {
                break;
            }
            if vx.hypot(vy) > 18.0 {
                return None;
            }
        }
        Some((x0 + vx, y0 + vy))
    };

    let inv_sx = 1.0 / scale_x;
    let inv_sy = 1.0 / scale_y;
    let mut p0_full = Vec::new();
    let mut p1_full = Vec::new();

    for &(x0, y0) in &selected {
        if let Some((x1, y1)) = lk_track(prev, curr, x0, y0) {
            if let Some((xb, yb)) = lk_track(curr, prev, x1, y1) {
                if (x0 - xb).hypot(y0 - yb) < 1.8 {
                    p0_full.push((x0 * inv_sx, y0 * inv_sy));
                    p1_full.push((x1 * inv_sx, y1 * inv_sy));
                }
            }
        }
    }
    if p0_full.len() < 8 {
        return None;
    }

    // RANSAC homography on matched flow points
    let mut rng = rand::rngs::StdRng::seed_from_u64(7);
    let n = p0_full.len();
    let idxs: Vec<usize> = (0..n).collect();
    let mut best_h = None;
    let mut best_inl = 0usize;
    let mut best_mask = Vec::new();
    for _ in 0..80 {
        let s: Vec<usize> = idxs.choose_multiple(&mut rng, 4).copied().collect();
        let src = [p0_full[s[0]], p0_full[s[1]], p0_full[s[2]], p0_full[s[3]]];
        let dst = [p1_full[s[0]], p1_full[s[1]], p1_full[s[2]], p1_full[s[3]]];
        let Some(h) = solve_homography_4pt(&src, &dst) else {
            continue;
        };
        let mut mask = vec![false; n];
        let mut inl = 0usize;
        for i in 0..n {
            if let Some((px, py)) = project_pt(&h, p0_full[i].0, p0_full[i].1) {
                if (px - p1_full[i].0).hypot(py - p1_full[i].1) <= 3.5 {
                    mask[i] = true;
                    inl += 1;
                }
            }
        }
        if inl > best_inl {
            best_inl = inl;
            best_h = Some(h);
            best_mask = mask;
        }
    }
    if best_inl < 8 {
        return None;
    }
    let _ = best_h?;
    let s_in: Vec<(f64, f64)> = (0..n).filter(|&i| best_mask[i]).map(|i| p0_full[i]).collect();
    let d_in: Vec<(f64, f64)> = (0..n).filter(|&i| best_mask[i]).map(|i| p1_full[i]).collect();
    let w_in = vec![1.0; s_in.len()];
    solve_weighted_homography_dlt(&s_in, &d_in, &w_in)
}
