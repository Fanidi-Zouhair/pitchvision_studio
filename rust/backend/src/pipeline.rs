//! PitchVision Studio V4 Ultra-High-Speed Zero-Lag Pipeline in Rust:
//! 1. Single-pass FFmpeg decode -> 960x544 BGR24 feeding Pitch Pose + PVDet concurrently on GPU+NPU.
//! 2. Scene-cut detection + CIE-Lab team classification + zero-lag Huber local quadratic keypoint smoother.
//! 3. Unlagged per-frame homography + lazy sparse LK optical-flow bridge.
//! 4. Zero-lag Savitzky-Golay homography smoother + homography-compensated bidirectional player interpolation.
//! 5. Wireframe projection, consensus polish, persistent 2D track IDs, temporal team smoothing, fast JSON output.

use crate::config::{round_n, PITCH_L, PITCH_W};
use crate::homography::{
    convex_hull_2d, estimate_camera_flow_homography, invert_homography, project_pt,
    screen_anchor_pts, solve_homography_4pt, Mat3, PitchHomography2D,
};
use crate::metrics::{
    AnalysisResult, DecodeTimings, FrameEntry, ModelStageTimings, PipelineTimings, Player2D,
};
use crate::pitch_detector::{
    EnsemblePitchDetectorOV, InferStats, KptMap, PitchDetector, PitchPoseDetectorOV,
};
use crate::player_detector::{get_shared_player_detector, PVDetPlayerDetectorOV, RawBox};
use crate::team_classifier::{classify_keyframe_teams, smooth_teams_by_track, KfFrame};
use crate::video_stream::{probe_video_header, FfmpegFrameStream};
use anyhow::{bail, Result};
use crossbeam_channel::bounded;
use nalgebra::{Matrix3, Vector3};
use once_cell::sync::Lazy;
use rayon::prelude::*;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

static FIFA_WIREFRAME_POLYLINES: Lazy<Vec<Vec<(f64, f64)>>> = Lazy::new(|| {
    let mut polylines = Vec::new();
    let segs: &[((f64, f64), (f64, f64))] = &[
        ((0.0, 0.0), (105.0, 0.0)),
        ((105.0, 0.0), (105.0, 68.0)),
        ((105.0, 68.0), (0.0, 68.0)),
        ((0.0, 68.0), (0.0, 0.0)),
        ((52.5, 0.0), (52.5, 68.0)),
        ((0.0, 13.84), (16.5, 13.84)),
        ((16.5, 13.84), (16.5, 54.16)),
        ((16.5, 54.16), (0.0, 54.16)),
        ((0.0, 24.84), (5.5, 24.84)),
        ((5.5, 24.84), (5.5, 43.16)),
        ((5.5, 43.16), (0.0, 43.16)),
        ((105.0, 13.84), (88.5, 13.84)),
        ((88.5, 13.84), (88.5, 54.16)),
        ((88.5, 54.16), (105.0, 54.16)),
        ((105.0, 24.84), (99.5, 24.84)),
        ((99.5, 24.84), (99.5, 43.16)),
        ((99.5, 43.16), (105.0, 43.16)),
    ];
    for &((x1, y1), (x2, y2)) in segs {
        let mut pl = Vec::with_capacity(8);
        for i in 0..8 {
            let t = i as f64 / 7.0;
            pl.push((x1 + (x2 - x1) * t, y1 + (y2 - y1) * t));
        }
        polylines.push(pl);
    }

    let mut cc = Vec::with_capacity(49);
    for i in 0..49 {
        let a = (i as f64 / 48.0) * std::f64::consts::TAU;
        cc.push((52.5 + 9.15 * a.cos(), 34.0 + 9.15 * a.sin()));
    }
    polylines.push(cc);

    let half_ang = (5.5_f64 / 9.15_f64).acos();
    let mut left_arc = Vec::with_capacity(21);
    let mut right_arc = Vec::with_capacity(21);
    for i in 0..21 {
        let t = i as f64 / 20.0;
        let al = -half_ang + t * 2.0 * half_ang;
        left_arc.push((11.0 + 9.15 * al.cos(), 34.0 + 9.15 * al.sin()));
        let ar = std::f64::consts::PI - half_ang + t * 2.0 * half_ang;
        right_arc.push((94.0 + 9.15 * ar.cos(), 34.0 + 9.15 * ar.sin()));
    }
    polylines.push(left_arc);
    polylines.push(right_arc);

    for (sx, sy) in [(52.5, 34.0), (11.0, 34.0), (94.0, 34.0)] {
        let d = 0.55;
        polylines.push(vec![
            (sx - d, sy),
            (sx, sy - d),
            (sx + d, sy),
            (sx, sy + d),
            (sx - d, sy),
        ]);
    }
    polylines
});

#[derive(Clone)]
struct TaggedBox {
    b: [f64; 5],
    team: &'static str,
}

pub struct MatchAnalysisPipeline {
    pub pitch_detector: PitchDetector,
    pub player_detector: Option<Arc<PVDetPlayerDetectorOV>>,
    pub schema: String,
    infer_lock: Mutex<()>,
}

impl MatchAnalysisPipeline {
    pub fn new_single(pitch_xml: &Path, device: &str, player_xml: Option<&Path>) -> Result<Self> {
        let det = Arc::new(PitchPoseDetectorOV::new(pitch_xml, device, 0.09, 16)?);
        let schema = if det.num_kpts == 33 {
            "native33".to_string()
        } else {
            "legacy39".to_string()
        };
        let player_detector = match player_xml {
            Some(p) if p.exists() => Some(get_shared_player_detector(p, device)?),
            _ => None,
        };
        Ok(Self {
            pitch_detector: PitchDetector::Single(det),
            player_detector,
            schema,
            infer_lock: Mutex::new(()),
        })
    }

    pub fn new_ensemble(
        weighted_xmls: &[(PathBuf, f32)],
        device: &str,
        player_xml: Option<&Path>,
    ) -> Result<Self> {
        let ens = EnsemblePitchDetectorOV::new(weighted_xmls, device)?;
        let schema = if ens.num_kpts == 33 {
            "native33".to_string()
        } else {
            "legacy39".to_string()
        };
        let player_detector = match player_xml {
            Some(p) if p.exists() => Some(get_shared_player_detector(p, device)?),
            _ => None,
        };
        Ok(Self {
            pitch_detector: PitchDetector::Ensemble(ens),
            player_detector,
            schema,
            infer_lock: Mutex::new(()),
        })
    }

    pub fn set_player_detector(&mut self, player_xml: Option<&Path>, device: &str) -> Result<()> {
        let want = player_xml.map(|p| p.to_path_buf());
        let cur = self.player_detector.as_ref().map(|d| d.model_xml.clone());
        if want == cur {
            return Ok(());
        }
        self.player_detector = match want {
            Some(p) if p.exists() => Some(get_shared_player_detector(&p, device)?),
            _ => None,
        };
        Ok(())
    }

    fn summarize_stats(stats_list: &[Arc<Mutex<InferStats>>]) -> ModelStageTimings {
        let mut lat_sum = 0.0_f64;
        let mut lat_cnt = 0usize;
        let mut max_span = 0.0_f64;
        let mut max_n = 0usize;

        for st_arc in stats_list {
            let st = st_arc.lock().unwrap();
            if st.done.is_empty() || st.submit.is_empty() {
                continue;
            }
            let sub_map: HashMap<usize, Instant> = st.submit.iter().copied().collect();
            let mut min_sub: Option<Instant> = None;
            let mut max_done: Option<Instant> = None;
            let mut cnt = 0usize;
            for &(k, dt) in &st.done {
                if let Some(&sb) = sub_map.get(&k) {
                    lat_sum += dt.saturating_duration_since(sb).as_secs_f64();
                    lat_cnt += 1;
                    min_sub = Some(min_sub.map_or(sb, |m| m.min(sb)));
                    max_done = Some(max_done.map_or(dt, |m| m.max(dt)));
                    cnt += 1;
                }
            }
            if let (Some(a), Some(b)) = (min_sub, max_done) {
                max_span = max_span.max(b.saturating_duration_since(a).as_secs_f64());
                max_n = max_n.max(cnt);
            }
        }

        if max_n == 0 {
            return ModelStageTimings {
                frames: 0,
                latency_ms: 0.0,
                ms_per_frame: 0.0,
                fps: 0.0,
                span_sec: 0.0,
            };
        }
        ModelStageTimings {
            frames: max_n,
            latency_ms: round_n(1000.0 * (lat_sum / lat_cnt.max(1) as f64), 1),
            ms_per_frame: round_n(1000.0 * max_span / max_n as f64, 2),
            fps: round_n(max_n as f64 / max_span.max(1e-6), 1),
            span_sec: round_n(max_span, 2),
        }
    }

    fn detect_scene_cuts(raw_seq: &[KptMap], w: usize) -> Vec<usize> {
        let n = raw_seq.len();
        let mut cuts = vec![0usize];
        let jump_thresh = w as f64 * 0.055;
        for t in 1..n {
            let mut jumps = Vec::new();
            for (&kid, &(x1, y1, _)) in &raw_seq[t] {
                if let Some(&(x0, y0, _)) = raw_seq[t - 1].get(&kid) {
                    jumps.push(((x1 - x0) as f64).hypot((y1 - y0) as f64));
                }
            }
            if jumps.len() >= 2 {
                jumps.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let med = jumps[jumps.len() / 2];
                if med > jump_thresh {
                    cuts.push(t);
                }
            }
        }
        cuts.push(n);
        cuts
    }

    fn interp_1d(full_t: &[f64], ts: &[f64], ys: &[f64]) -> Vec<f64> {
        let mut out = Vec::with_capacity(full_t.len());
        let mut j = 0usize;
        for &t in full_t {
            if t <= ts[0] {
                out.push(ys[0]);
                continue;
            }
            if t >= *ts.last().unwrap() {
                out.push(*ys.last().unwrap());
                continue;
            }
            while j + 1 < ts.len() && ts[j + 1] < t {
                j += 1;
            }
            let alpha = (t - ts[j]) / (ts[j + 1] - ts[j]).max(1e-9);
            out.push(ys[j] + alpha * (ys[j + 1] - ys[j]));
        }
        out
    }

    fn weighted_huber_quad_smooth_xy(
        ts_obs: &[usize],
        xs_obs: &[f64],
        ys_obs: &[f64],
        confs_obs: &[f64],
        t_start: usize,
        t_end: usize,
        half_win: usize,
    ) -> (Vec<f64>, Vec<f64>) {
        let n = t_end - t_start + 1;
        let full_t: Vec<f64> = (t_start..=t_end).map(|t| t as f64).collect();
        let ts_f: Vec<f64> = ts_obs.iter().map(|&t| t as f64).collect();
        let w_init_obs: Vec<f64> = confs_obs
            .iter()
            .map(|c| {
                let cc = c.clamp(0.20, 1.0);
                cc * cc
            })
            .collect();

        let obs_x = Self::interp_1d(&full_t, &ts_f, xs_obs);
        let obs_y = Self::interp_1d(&full_t, &ts_f, ys_obs);
        let mut obs_w = Self::interp_1d(&full_t, &ts_f, &w_init_obs);

        let mut present = vec![false; n];
        for &t in ts_obs {
            present[t - t_start] = true;
        }
        for i in 0..n {
            if !present[i] {
                obs_w[i] = 0.12;
            }
        }

        let solve_1d = |arr: &[f64], i: usize| -> f64 {
            let lo = i.saturating_sub(half_win);
            let hi = (i + half_win + 1).min(n);
            let m = hi - lo;
            if m < 3 {
                return arr[i];
            }
            let mut w: Vec<f64> = obs_w[lo..hi].to_vec();
            let mut val_i = arr[i];

            for pass_i in 0..2 {
                let mut a = Matrix3::<f64>::zeros();
                let mut b = Vector3::<f64>::zeros();
                for k in 0..m {
                    let tau = (lo + k) as f64 - i as f64;
                    let t2 = tau * tau;
                    let wt = w[k];
                    let yk = arr[lo + k];
                    let x0 = 1.0;
                    let x1 = tau;
                    let x2 = t2;
                    a[(0, 0)] += wt * x0 * x0;
                    a[(0, 1)] += wt * x0 * x1;
                    a[(0, 2)] += wt * x0 * x2;
                    a[(1, 1)] += wt * x1 * x1;
                    a[(1, 2)] += wt * x1 * x2;
                    a[(2, 2)] += wt * x2 * x2;
                    b[0] += wt * x0 * yk;
                    b[1] += wt * x1 * yk;
                    b[2] += wt * x2 * yk;
                }
                a[(1, 0)] = a[(0, 1)];
                a[(2, 0)] = a[(0, 2)];
                a[(2, 1)] = a[(1, 2)];
                a[(0, 0)] += 1e-6;
                a[(1, 1)] += 1e-6;
                a[(2, 2)] += 1e-6;

                let Some(inv) = a.try_inverse() else {
                    break;
                };
                let beta = inv * b;
                if !beta[0].is_finite() {
                    break;
                }
                val_i = beta[0];
                if pass_i == 0 {
                    let mut res = Vec::with_capacity(m);
                    for k in 0..m {
                        let tau = (lo + k) as f64 - i as f64;
                        let pred = beta[0] + beta[1] * tau + beta[2] * tau * tau;
                        res.push((arr[lo + k] - pred).abs());
                    }
                    let mut sorted_r = res.clone();
                    sorted_r.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
                    let delta = (1.8 * sorted_r[sorted_r.len() / 2]).max(2.5);
                    for k in 0..m {
                        if res[k] > delta {
                            w[k] *= delta / res[k].max(1e-6);
                        }
                    }
                }
            }
            val_i
        };

        let out_x: Vec<f64> = (0..n).map(|i| solve_1d(&obs_x, i)).collect();
        let out_y: Vec<f64> = (0..n).map(|i| solve_1d(&obs_y, i)).collect();
        (out_x, out_y)
    }

    fn smooth_keypoints_zero_lag(
        raw_seq: &[KptMap],
        cuts: &[usize],
        num_kpts: usize,
        w: usize,
    ) -> Vec<KptMap> {
        let mut out_seq: Vec<KptMap> = raw_seq.to_vec();
        let spike_thresh = w as f64 * 0.045;

        for s_i in 0..cuts.len().saturating_sub(1) {
            let a = cuts[s_i];
            let b = cuts[s_i + 1];
            if b - a < 4 {
                continue;
            }

            let per_kid: Vec<(i32, Vec<(usize, f64, f64)>)> = (1..=num_kpts as i32)
                .into_par_iter()
                .map(|kid| {
                    let ts: Vec<usize> = (a..b).filter(|&t| raw_seq[t].contains_key(&kid)).collect();
                    if ts.len() < 4 {
                        return (kid, Vec::new());
                    }
                    let mut runs: Vec<Vec<usize>> = vec![vec![ts[0]]];
                    for &tv in &ts[1..] {
                        let prev_t = *runs.last().unwrap().last().unwrap();
                        let cur = raw_seq[tv][&kid];
                        let prv = raw_seq[prev_t][&kid];
                        let dist = ((cur.0 - prv.0) as f64).hypot((cur.1 - prv.1) as f64);
                        if (tv - prev_t) <= 3 && dist <= spike_thresh * (tv - prev_t) as f64 {
                            runs.last_mut().unwrap().push(tv);
                        } else {
                            runs.push(vec![tv]);
                        }
                    }
                    let mut updates = Vec::new();
                    for run in runs {
                        if run.len() < 4 {
                            continue;
                        }
                        let xs_r: Vec<f64> = run.iter().map(|&t| raw_seq[t][&kid].0 as f64).collect();
                        let ys_r: Vec<f64> = run.iter().map(|&t| raw_seq[t][&kid].1 as f64).collect();
                        let cs_r: Vec<f64> = run.iter().map(|&t| raw_seq[t][&kid].2 as f64).collect();
                        let t0 = run[0];
                        let t1 = *run.last().unwrap();
                        let (xs_s, ys_s) =
                            Self::weighted_huber_quad_smooth_xy(&run, &xs_r, &ys_r, &cs_r, t0, t1, 4);
                        for (li, ft) in (t0..=t1).enumerate() {
                            if raw_seq[ft].contains_key(&kid) {
                                updates.push((ft, xs_s[li], ys_s[li]));
                            }
                        }
                    }
                    (kid, updates)
                })
                .collect();

            for (kid, updates) in per_kid {
                for (ft, sx, sy) in updates {
                    if let Some(entry) = out_seq[ft].get_mut(&kid) {
                        entry.0 = sx as f32;
                        entry.1 = sy as f32;
                    }
                }
            }
        }
        out_seq
    }

    /// Quadratic Savitzky-Golay filter (interior weights) for window 7 or 5.
    fn savgol_smooth_1d(arr: &[f64], win: usize) -> Vec<f64> {
        let n = arr.len();
        if n < win {
            return arr.to_vec();
        }
        let mut out = arr.to_vec();
        if win == 7 {
            let coeff = [-2.0, 3.0, 6.0, 7.0, 6.0, 3.0, -2.0];
            let norm = 21.0;
            for i in 3..(n - 3) {
                let mut s = 0.0;
                for k in 0..7 {
                    s += coeff[k] * arr[i + k - 3];
                }
                out[i] = s / norm;
            }
        } else {
            let coeff = [-3.0, 12.0, 17.0, 12.0, -3.0];
            let norm = 35.0;
            for i in 2..(n - 2) {
                let mut s = 0.0;
                for k in 0..5 {
                    s += coeff[k] * arr[i + k - 2];
                }
                out[i] = s / norm;
            }
        }
        out
    }

    fn smooth_homographies_zero_lag(
        h_p2i_list: &[Option<Mat3>],
        inlier_pitches: &[Vec<(f64, f64)>],
        cuts: &[usize],
        w: usize,
        h: usize,
    ) -> (Vec<Option<Mat3>>, Vec<Option<Mat3>>) {
        let n = h_p2i_list.len();
        let mut h_p2i_out = h_p2i_list.to_vec();
        let mut h_i2p_out: Vec<Option<Mat3>> = vec![None; n];
        let anchors = screen_anchor_pts(w, h);

        let mut anchor_m: Vec<Option<[(f64, f64); 4]>> = vec![None; n];
        for (t, hp) in h_p2i_list.iter().enumerate() {
            if let Some(mat) = hp {
                if let Some(inv) = invert_homography(mat) {
                    h_i2p_out[t] = Some(inv);
                    let mut pm = [(0.0, 0.0); 4];
                    let mut ok = true;
                    for c in 0..4 {
                        match project_pt(&inv, anchors[c].0, anchors[c].1) {
                            Some((x, y)) if x.abs() <= 250.0 && y.abs() <= 250.0 => pm[c] = (x, y),
                            _ => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok {
                        anchor_m[t] = Some(pm);
                    }
                }
            }
        }

        for s_i in 0..cuts.len().saturating_sub(1) {
            let a = cuts[s_i];
            let b = cuts[s_i + 1];
            let valid_ts: Vec<usize> = (a..b).filter(|&t| anchor_m[t].is_some()).collect();
            if valid_ts.len() < 5 {
                continue;
            }
            let mut runs: Vec<Vec<usize>> = vec![vec![valid_ts[0]]];
            for &tv in &valid_ts[1..] {
                let prev_t = *runs.last().unwrap().last().unwrap();
                let p_cur = anchor_m[tv].unwrap();
                let p_prv = anchor_m[prev_t].unwrap();
                let jump_m = (0..4)
                    .map(|c| (p_cur[c].0 - p_prv[c].0).hypot(p_cur[c].1 - p_prv[c].1))
                    .sum::<f64>()
                    / 4.0;
                if (tv - prev_t) <= 3 && jump_m <= 5.0 * (tv - prev_t) as f64 {
                    runs.last_mut().unwrap().push(tv);
                } else {
                    runs.push(vec![tv]);
                }
            }

            for run in runs {
                if run.len() < 5 {
                    continue;
                }
                let t0 = run[0];
                let t1 = *run.last().unwrap();
                let full_t: Vec<f64> = (t0..=t1).map(|t| t as f64).collect();
                let ts_f: Vec<f64> = run.iter().map(|&t| t as f64).collect();
                let win = if full_t.len() >= 7 { 7 } else { 5 };

                let mut smooth_c: Vec<Vec<(f64, f64)>> = vec![Vec::new(); 4];
                for c in 0..4 {
                    let xs: Vec<f64> = run.iter().map(|&t| anchor_m[t].unwrap()[c].0).collect();
                    let ys: Vec<f64> = run.iter().map(|&t| anchor_m[t].unwrap()[c].1).collect();
                    let ix = Self::interp_1d(&full_t, &ts_f, &xs);
                    let iy = Self::interp_1d(&full_t, &ts_f, &ys);
                    let smx = Self::savgol_smooth_1d(&ix, win);
                    let smy = Self::savgol_smooth_1d(&iy, win);
                    smooth_c[c] = smx.into_iter().zip(smy).collect();
                }

                for (li, ft) in (t0..=t1).enumerate() {
                    if h_p2i_out[ft].is_none() {
                        continue;
                    }
                    let dst = [
                        smooth_c[0][li],
                        smooth_c[1][li],
                        smooth_c[2][li],
                        smooth_c[3][li],
                    ];
                    if let Some(h_i2p_s) = solve_homography_4pt(&anchors, &dst) {
                        if let Some(h_p2i_s) = invert_homography(&h_i2p_s) {
                            let ref_in = if !inlier_pitches[ft].is_empty() {
                                inlier_pitches[ft].as_slice()
                            } else {
                                &[(52.5, 34.0)]
                            };
                            if PitchHomography2D::is_valid_homography(&h_p2i_s, ref_in) {
                                h_p2i_out[ft] = Some(h_p2i_s);
                                h_i2p_out[ft] = Some(h_i2p_s);
                            }
                        }
                    }
                }
            }
        }
        (h_i2p_out, h_p2i_out)
    }

    fn warp_boxes_camera_delta(
        boxes: &[TaggedBox],
        h_src_i2p: Option<&Mat3>,
        h_dst_p2i: Option<&Mat3>,
        w: usize,
        h: usize,
    ) -> Vec<TaggedBox> {
        let (Some(src), Some(dst)) = (h_src_i2p, h_dst_p2i) else {
            return boxes.to_vec();
        };
        let hw = dst * src;
        let wf = w as f64;
        let hf = h as f64;
        let mut out = boxes.to_vec();
        for tb in &mut out {
            let fx = 0.5 * (tb.b[0] + tb.b[2]) * wf;
            let fy = tb.b[3] * hf;
            if let Some((px, py)) = project_pt(&hw, fx, fy) {
                let dx = px / wf - 0.5 * (tb.b[0] + tb.b[2]);
                let dy = py / hf - tb.b[3];
                if dx.is_finite() && dy.is_finite() && dx.hypot(dy) <= 0.16 {
                    tb.b[0] = (tb.b[0] + dx).clamp(0.0, 1.0);
                    tb.b[2] = (tb.b[2] + dx).clamp(0.0, 1.0);
                    tb.b[1] = (tb.b[1] + dy).clamp(0.0, 1.0);
                    tb.b[3] = (tb.b[3] + dy).clamp(0.0, 1.0);
                }
            }
        }
        out
    }

    fn match_and_interp_boxes(
        boxes_a: &[TaggedBox],
        boxes_b: &[TaggedBox],
        alpha: f64,
        h_i2p_a: Option<&Mat3>,
        h_i2p_b: Option<&Mat3>,
        h_p2i_t: Option<&Mat3>,
        w: usize,
        h: usize,
    ) -> Vec<TaggedBox> {
        if boxes_a.is_empty() && boxes_b.is_empty() {
            return Vec::new();
        }
        if boxes_a.is_empty() {
            return if alpha > 0.6 { boxes_b.to_vec() } else { Vec::new() };
        }
        if boxes_b.is_empty() {
            return if alpha < 0.4 { boxes_a.to_vec() } else { Vec::new() };
        }
        let a = Self::warp_boxes_camera_delta(boxes_a, h_i2p_a, h_p2i_t, w, h);
        let b = Self::warp_boxes_camera_delta(boxes_b, h_i2p_b, h_p2i_t, w, h);
        let iou_min = 0.18;
        let max_shift = 0.085;

        let mut pairs = Vec::with_capacity(a.len() * b.len());
        for (ia, ba) in a.iter().enumerate() {
            let cax = 0.5 * (ba.b[0] + ba.b[2]);
            let cay = 0.5 * (ba.b[1] + ba.b[3]);
            let area_a = (ba.b[2] - ba.b[0]).max(0.0) * (ba.b[3] - ba.b[1]).max(0.0);
            for (ib, bb) in b.iter().enumerate() {
                let cbx = 0.5 * (bb.b[0] + bb.b[2]);
                let cby = 0.5 * (bb.b[1] + bb.b[3]);
                let dist = (cax - cbx).hypot(cay - cby);
                let xx1 = ba.b[0].max(bb.b[0]);
                let yy1 = ba.b[1].max(bb.b[1]);
                let xx2 = ba.b[2].min(bb.b[2]);
                let yy2 = ba.b[3].min(bb.b[3]);
                let inter = (xx2 - xx1).max(0.0) * (yy2 - yy1).max(0.0);
                let area_b = (bb.b[2] - bb.b[0]).max(0.0) * (bb.b[3] - bb.b[1]).max(0.0);
                let iou = inter / (area_a + area_b - inter + 1e-7);
                if iou < iou_min && dist > max_shift * 0.65 {
                    continue;
                }
                let score = iou + (1.0 - dist / max_shift).clamp(0.0, 1.0) * 0.35;
                pairs.push((score, ia, ib));
            }
        }
        pairs.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap_or(std::cmp::Ordering::Equal));

        let mut used_a = vec![false; a.len()];
        let mut used_b = vec![false; b.len()];
        let mut out = Vec::new();
        for (_, ia, ib) in pairs {
            if used_a[ia] || used_b[ib] {
                continue;
            }
            used_a[ia] = true;
            used_b[ib] = true;
            let ba = &a[ia].b;
            let bb = &b[ib].b;
            out.push(TaggedBox {
                b: [
                    round_n((1.0 - alpha) * ba[0] + alpha * bb[0], 4),
                    round_n((1.0 - alpha) * ba[1] + alpha * bb[1], 4),
                    round_n((1.0 - alpha) * ba[2] + alpha * bb[2], 4),
                    round_n((1.0 - alpha) * ba[3] + alpha * bb[3], 4),
                    round_n((1.0 - alpha) * ba[4] + alpha * bb[4], 3),
                ],
                team: if alpha <= 0.5 { a[ia].team } else { b[ib].team },
            });
        }
        if alpha <= 0.5 {
            for (ia, tb) in a.iter().enumerate() {
                if !used_a[ia] && tb.b[4] >= 0.48 {
                    out.push(tb.clone());
                }
            }
        } else {
            for (ib, tb) in b.iter().enumerate() {
                if !used_b[ib] && tb.b[4] >= 0.48 {
                    out.push(tb.clone());
                }
            }
        }
        out
    }

    fn build_full_players_seq(
        kf_tagged: &HashMap<usize, Vec<TaggedBox>>,
        n_frames: usize,
        cuts: &[usize],
        h_i2p: &[Option<Mat3>],
        h_p2i: &[Option<Mat3>],
        w: usize,
        h: usize,
    ) -> Vec<Vec<TaggedBox>> {
        let mut full = vec![Vec::new(); n_frames];
        for (&k, v) in kf_tagged {
            if k < n_frames {
                full[k] = v.clone();
            }
        }
        for s_i in 0..cuts.len().saturating_sub(1) {
            let a = cuts[s_i];
            let b = cuts[s_i + 1];
            let mut kfs: Vec<usize> = (a..b).filter(|t| kf_tagged.contains_key(t)).collect();
            kfs.sort_unstable();
            if kfs.is_empty() {
                continue;
            }
            let first = kfs[0];
            for t in a..first {
                if first - t <= 3 {
                    full[t] = Self::warp_boxes_camera_delta(
                        &kf_tagged[&first],
                        h_i2p[first].as_ref(),
                        h_p2i[t].as_ref(),
                        w,
                        h,
                    );
                }
            }
            for j in 0..kfs.len().saturating_sub(1) {
                let k0 = kfs[j];
                let k1 = kfs[j + 1];
                if k1 - k0 <= 1 {
                    continue;
                }
                let span = (k1 - k0) as f64;
                for t in (k0 + 1)..k1 {
                    let alpha = (t - k0) as f64 / span;
                    full[t] = Self::match_and_interp_boxes(
                        &kf_tagged[&k0],
                        &kf_tagged[&k1],
                        alpha,
                        h_i2p[k0].as_ref(),
                        h_i2p[k1].as_ref(),
                        h_p2i[t].as_ref(),
                        w,
                        h,
                    );
                }
            }
            let last = *kfs.last().unwrap();
            for t in (last + 1)..b {
                if t - last <= 3 {
                    full[t] = Self::warp_boxes_camera_delta(
                        &kf_tagged[&last],
                        h_i2p[last].as_ref(),
                        h_p2i[t].as_ref(),
                        w,
                        h,
                    );
                }
            }
        }
        full
    }

    fn dedupe_and_classify_kpts(
        kpts: &KptMap,
        h_p2i: Option<&Mat3>,
        coords_map: &HashMap<i32, (f64, f64)>,
        w: usize,
        h: usize,
    ) -> Vec<Vec<Value>> {
        if kpts.is_empty() {
            return Vec::new();
        }
        let px_scale = w.max(h) as f64 / 1920.0;
        let inlier_thresh = 30.0 * px_scale;
        let nms_dist = (w as f64 * 0.014).max(16.0);

        let mut scored: Vec<((i32, i64, i64), i32, f64, f64, f64, i32)> = Vec::with_capacity(kpts.len());
        for (&kid, &(xf, yf, cf)) in kpts {
            let x = xf as f64;
            let y = yf as f64;
            let c = cf as f64;
            let mut err_px = 999.0;
            let mut is_ok = 1;
            if let (Some(hp), Some(&(xm, ym))) = (h_p2i, coords_map.get(&kid)) {
                if let Some((prx, pry)) = project_pt(hp, xm, ym) {
                    err_px = (prx - x).hypot(pry - y);
                    is_ok = if err_px <= inlier_thresh { 1 } else { 0 };
                }
            }
            let key = (
                is_ok,
                -(err_px.min(200.0) * 1000.0) as i64,
                (c * 10000.0) as i64,
            );
            scored.push((key, kid, x, y, c, is_ok));
        }
        scored.sort_by(|a, b| b.0.cmp(&a.0));

        let mut kept: Vec<(i32, f64, f64, f64, i32)> = Vec::new();
        for (_, kid, x, y, c, is_ok) in scored {
            if !kept.iter().any(|&(_, kx, ky, _, _)| (x - kx).hypot(y - ky) < nms_dist) {
                kept.push((kid, x, y, c, is_ok));
            }
        }
        let inv_w = 1.0 / w as f64;
        let inv_h = 1.0 / h as f64;
        kept.into_iter()
            .map(|(kid, x, y, c, ok)| {
                vec![
                    json!(kid),
                    json!(round_n(x * inv_w, 4)),
                    json!(round_n(y * inv_h, 4)),
                    json!(round_n(c, 2)),
                    json!(ok),
                ]
            })
            .collect()
    }

    fn project_wireframe(h_p2i: &Mat3, w: usize, h: usize) -> Vec<Vec<[f64; 2]>> {
        let inv_w = 1.0 / w as f64;
        let inv_h = 1.0 / h as f64;
        let mut out = Vec::new();
        for pl in FIFA_WIREFRAME_POLYLINES.iter() {
            let mut pts = Vec::with_capacity(pl.len());
            let mut any_vis = false;
            for &(xm, ym) in pl {
                let v = h_p2i * Vector3::new(xm, ym, 1.0);
                if v.z > 1e-3 {
                    let nx = v.x / v.z * inv_w;
                    let ny = v.y / v.z * inv_h;
                    if (-0.15..=1.15).contains(&nx) && (-0.15..=1.15).contains(&ny) {
                        any_vis = true;
                    }
                    pts.push([round_n(nx, 4), round_n(ny, 4)]);
                }
            }
            if any_vis && pts.len() >= 2 {
                out.push(pts);
            }
        }
        out
    }

    fn compute_fov_meters(h_p2i: &Mat3, pitch_grid: &[(f64, f64)], w: usize, h: usize) -> Vec<[f64; 2]> {
        let wf = w as f64;
        let hf = h as f64;
        let mut pts_m = Vec::new();
        for &(xm, ym) in pitch_grid {
            let v = h_p2i * Vector3::new(xm, ym, 1.0);
            if v.z > 1e-4 {
                let u = v.x / v.z;
                let vv = v.y / v.z;
                if (0.0..=wf).contains(&u) && (0.0..=hf).contains(&vv) {
                    pts_m.push([xm, ym]);
                }
            }
        }
        if pts_m.len() < 3 {
            return Vec::new();
        }
        convex_hull_2d(pts_m)
            .into_iter()
            .map(|p| [round_n(p[0], 2), round_n(p[1], 2)])
            .collect()
    }

    pub fn analyze_video(&self, video_path: &Path, out_json_path: &Path) -> Result<AnalysisResult> {
        let t0 = Instant::now();
        let hdr = probe_video_header(video_path)?;
        let (w, h, fps) = (hdr.w, hdr.h, hdr.fps);

        let has_pv = self.player_detector.is_some();
        let pv_stride = if fps <= 38.0 { 2usize } else { 3usize };
        let (max_w, max_h) = match &self.player_detector {
            Some(pd) => (pd.img_w, pd.img_h),
            None => (640, 360),
        };

        let _guard = self.infer_lock.lock().unwrap();
        let t_stage1 = Instant::now();
        let err_holder: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));

        // Spawn pitch workers
        let mut pitch_txs = Vec::new();
        let mut pitch_handles = Vec::new();
        let mut pitch_outputs_list: Vec<Arc<Mutex<HashMap<usize, KptMap>>>> = Vec::new();
        let mut pitch_stats_list: Vec<Arc<Mutex<InferStats>>> = Vec::new();

        match &self.pitch_detector {
            PitchDetector::Single(det) => {
                let (tx, rx) = bounded::<(usize, Vec<u8>)>(24);
                let out_m = Arc::new(Mutex::new(HashMap::new()));
                let st = Arc::new(Mutex::new(InferStats::default()));
                let hs = det.spawn_queue_consumers(
                    rx,
                    out_m.clone(),
                    w,
                    h,
                    Some(st.clone()),
                    err_holder.clone(),
                );
                pitch_txs.push((det.img_w, det.img_h, tx));
                pitch_outputs_list.push(out_m);
                pitch_stats_list.push(st);
                pitch_handles.extend(hs);
            }
            PitchDetector::Ensemble(ens) => {
                for det in &ens.detectors {
                    let (tx, rx) = bounded::<(usize, Vec<u8>)>(20);
                    let out_m = Arc::new(Mutex::new(HashMap::new()));
                    let st = Arc::new(Mutex::new(InferStats::default()));
                    let hs = det.spawn_queue_consumers(
                        rx,
                        out_m.clone(),
                        w,
                        h,
                        Some(st.clone()),
                        err_holder.clone(),
                    );
                    pitch_txs.push((det.img_w, det.img_h, tx));
                    pitch_outputs_list.push(out_m);
                    pitch_stats_list.push(st);
                    pitch_handles.extend(hs);
                }
            }
        }

        // Spawn player workers
        let kf_players_arc: Arc<Mutex<HashMap<usize, Vec<RawBox>>>> = Arc::new(Mutex::new(HashMap::new()));
        let player_stats = Arc::new(Mutex::new(InferStats::default()));
        let mut player_handles = Vec::new();
        let player_tx = if let Some(pd) = &self.player_detector {
            let (tx, rx) = bounded::<(usize, Vec<u8>)>(16);
            let hs = pd.spawn_queue_consumers(
                rx,
                kf_players_arc.clone(),
                Some(player_stats.clone()),
                err_holder.clone(),
            );
            player_handles = hs;
            Some(tx)
        } else {
            None
        };

        // Single-pass decode loop
        let mut stream = FfmpegFrameStream::open(video_path, &hdr, max_w, max_h)?;
        let fw = stream.out_w;
        let fh = stream.out_h;

        let mut grays: Vec<Vec<u8>> = Vec::new();
        let mut gray_w = 0usize;
        let mut gray_h = 0usize;
        let mut flow_sx = 1.0_f64;
        let mut flow_sy = 1.0_f64;

        let mut kf_frames: HashMap<usize, KfFrame> = HashMap::new();
        let mut pts_list: Vec<f64> = Vec::new();
        let mut n_frames = 0usize;
        let mut last_pv_idx: isize = -999;
        let mut last_idx: isize = -1;
        let mut last_frame: Option<Vec<u8>> = None;
        let mut decode_acc = 0.0_f64;

        let g_step = (fw / 320).max(1);

        loop {
            let t_d0 = Instant::now();
            let next = stream.next_frame()?;
            decode_acc += t_d0.elapsed().as_secs_f64();
            let Some((idx, t_sec, frame_bgr)) = next else {
                break;
            };
            pts_list.push(t_sec);

            // Strided green-channel grayscale (~320px wide) + fast cut check
            if idx == 0 {
                gray_w = (fw + g_step - 1) / g_step;
                gray_h = (fh + g_step - 1) / g_step;
                flow_sx = gray_w as f64 / w as f64;
                flow_sy = gray_h as f64 / h as f64;
            }
            let mut gray = Vec::with_capacity(gray_w * gray_h);
            for y in (0..fh).step_by(g_step) {
                let row_off = y * fw * 3;
                for x in (0..fw).step_by(g_step) {
                    gray.push(frame_bgr[row_off + x * 3 + 1]);
                }
            }

            let mut is_hard_cut = false;
            if let Some(prev_g) = grays.last() {
                if prev_g.len() == gray.len() {
                    let mut sum_abs = 0u64;
                    let mut cnt = 0u64;
                    for y in (0..gray_h).step_by(2) {
                        let ro = y * gray_w;
                        for x in (0..gray_w).step_by(2) {
                            sum_abs += (gray[ro + x] as i32 - prev_g[ro + x] as i32).unsigned_abs() as u64;
                            cnt += 1;
                        }
                    }
                    if cnt > 0 && (sum_abs as f64 / cnt as f64) > 22.0 {
                        is_hard_cut = true;
                    }
                }
            }
            grays.push(gray);

            // Dispatch Pitch Pose on every frame (dedup resize by (img_w, img_h))
            let mut size_cache: HashMap<(usize, usize), Vec<u8>> = HashMap::new();
            for (dw, dh, tx) in &pitch_txs {
                let key = (*dw, *dh);
                let buf = size_cache
                    .entry(key)
                    .or_insert_with(|| crate::video_stream::resize_bgr_bilinear(&frame_bgr, fw, fh, *dw, *dh));
                let _ = tx.send((idx, buf.clone()));
            }

            // Dispatch PVDet on keyframes + hard cuts
            if let (Some(pd), Some(ptx)) = (&self.player_detector, &player_tx) {
                if idx == 0 || (idx as isize - last_pv_idx) >= pv_stride as isize || is_hard_cut {
                    let pv_in = pd.preprocess_u8(&frame_bgr, fw, fh);
                    let _ = ptx.send((idx, pv_in));
                    // Downsample 2x for fast jersey Lab extraction
                    let kw = (fw + 1) / 2;
                    let kh = (fh + 1) / 2;
                    let mut kbgr = Vec::with_capacity(kw * kh * 3);
                    for y in (0..fh).step_by(2) {
                        let ro = y * fw * 3;
                        for x in (0..fw).step_by(2) {
                            let p = ro + x * 3;
                            kbgr.push(frame_bgr[p]);
                            kbgr.push(frame_bgr[p + 1]);
                            kbgr.push(frame_bgr[p + 2]);
                        }
                    }
                    kf_frames.insert(idx, KfFrame { w: kw, h: kh, bgr: kbgr });
                    last_pv_idx = idx as isize;
                } else {
                    last_idx = idx as isize;
                    last_frame = Some(frame_bgr);
                }
            }

            n_frames += 1;
        }

        // Ensure final frame is also a PVDet keyframe
        if let (Some(pd), Some(ptx), Some(lf)) = (&self.player_detector, &player_tx, last_frame) {
            if n_frames > 1 && last_pv_idx != (n_frames as isize - 1) && last_idx == (n_frames as isize - 1) {
                let li = last_idx as usize;
                let _ = ptx.send((li, pd.preprocess_u8(&lf, fw, fh)));
                let kw = (fw + 1) / 2;
                let kh = (fh + 1) / 2;
                let mut kbgr = Vec::with_capacity(kw * kh * 3);
                for y in (0..fh).step_by(2) {
                    let ro = y * fw * 3;
                    for x in (0..fw).step_by(2) {
                        let p = ro + x * 3;
                        kbgr.push(lf[p]);
                        kbgr.push(lf[p + 1]);
                        kbgr.push(lf[p + 2]);
                    }
                }
                kf_frames.insert(li, KfFrame { w: kw, h: kh, bgr: kbgr });
            }
        }

        // Close channels and join all workers
        drop(pitch_txs);
        drop(player_tx);
        for h_th in pitch_handles {
            let _ = h_th.join();
        }
        for h_th in player_handles {
            let _ = h_th.join();
        }
        drop(_guard);

        if let Some(err) = err_holder.lock().unwrap().take() {
            bail!("Inference worker failed: {err}");
        }

        let stage1_sec = t_stage1.elapsed().as_secs_f64();

        let raw_seq: Vec<KptMap> = match &self.pitch_detector {
            PitchDetector::Single(_) => {
                let m = pitch_outputs_list[0].lock().unwrap();
                (0..n_frames)
                    .map(|i| m.get(&i).cloned().unwrap_or_default())
                    .collect()
            }
            PitchDetector::Ensemble(ens) => ens.fuse_all_frames(&pitch_outputs_list, n_frames, w, h),
        };

        let keyframe_players = kf_players_arc.lock().unwrap().clone();

        // STAGE 2: Scene cuts + team classification + zero-lag Huber keypoint smoothing
        let cuts = Self::detect_scene_cuts(&raw_seq, w);
        let mut kf_tagged: HashMap<usize, Vec<TaggedBox>> = HashMap::new();
        if !keyframe_players.is_empty() && !kf_frames.is_empty() {
            let kf_teams = classify_keyframe_teams(&keyframe_players, &kf_frames, &cuts, n_frames);
            for (&f_idx, boxes) in &keyframe_players {
                let tms = kf_teams.get(&f_idx);
                let mut v = Vec::with_capacity(boxes.len());
                for (bi, b) in boxes.iter().enumerate() {
                    let tm = tms.and_then(|t| t.get(bi)).copied().unwrap_or("P");
                    v.push(TaggedBox { b: *b, team: tm });
                }
                kf_tagged.insert(f_idx, v);
            }
        }
        drop(kf_frames);

        let kpts_seq = Self::smooth_keypoints_zero_lag(&raw_seq, &cuts, self.pitch_detector.num_kpts(), w);

        // STAGE 3: Unlagged per-frame homography + lazy optical-flow bridge
        let mut hom = PitchHomography2D::new(&self.schema);
        let mut h_p2i_raw: Vec<Option<Mat3>> = vec![None; n_frames];
        let mut h_infos = Vec::with_capacity(n_frames);
        let mut inlier_pitches: Vec<Vec<(f64, f64)>> = vec![Vec::new(); n_frames];
        let cut_set: HashSet<usize> = cuts.iter().copied().collect();

        for i in 0..n_frames {
            if i > 0 && cut_set.contains(&i) {
                hom.reset();
            }
            let kpts = &kpts_seq[i];
            let n_valid_cand = kpts.values().filter(|v| v.2 >= hom.fallback_conf).count();
            let mut h_step_flow = None;
            let mut flow_tried = false;
            if n_valid_cand < 4 && hom.h_p2i.is_some() && hom.hold_count < 6 && i > 0 {
                flow_tried = true;
                h_step_flow = estimate_camera_flow_homography(
                    &grays[i - 1],
                    &grays[i],
                    gray_w,
                    gray_h,
                    flow_sx,
                    flow_sy,
                );
            }
            let (_, hp, mut hi) = hom.update(kpts, w, h, h_step_flow.as_ref());
            if hi.status == "HOLD" && !flow_tried && hom.hold_count <= 6 && i > 0 {
                if let Some(hf) = estimate_camera_flow_homography(
                    &grays[i - 1],
                    &grays[i],
                    gray_w,
                    gray_h,
                    flow_sx,
                    flow_sy,
                ) {
                    hom.hold_count = hom.hold_count.saturating_sub(1);
                    let (_, hp2, hi2) = hom.update(&KptMap::new(), w, h, Some(&hf));
                    h_p2i_raw[i] = hp2;
                    inlier_pitches[i] = hi2.inlier_pitch.clone();
                    hi = hi2;
                    h_infos.push(hi);
                    continue;
                }
            }
            h_p2i_raw[i] = hp;
            inlier_pitches[i] = hi.inlier_pitch.clone();
            h_infos.push(hi);
        }
        drop(grays);

        // STAGE 4: Zero-lag Savitzky-Golay homography smoothing + player interpolation
        let (h_i2p_smooth, h_p2i_smooth) =
            Self::smooth_homographies_zero_lag(&h_p2i_raw, &inlier_pitches, &cuts, w, h);

        let raw_players_seq = if has_pv {
            Some(Self::build_full_players_seq(
                &kf_tagged,
                n_frames,
                &cuts,
                &h_i2p_smooth,
                &h_p2i_smooth,
                w,
                h,
            ))
        } else {
            None
        };

        // STAGE 5: Projection, geometric consensus polish, persistent 2D IDs & timeline assembly
        let px_scale = w.max(h) as f64 / 1920.0;
        let polish_max_px = 18.0 * px_scale;
        let mut timeline = Vec::with_capacity(n_frames);
        let mut active_tracks: HashMap<i32, (f64, f64, usize)> = HashMap::new();
        let mut next_track_id = 1i32;

        // Parallelize per-frame wireframe / FOV / kpts_img / kpts_2d computation across all CPU cores
        let precomputed: Vec<(Vec<Vec<Value>>, Vec<[f64; 3]>, Vec<[f64; 2]>, Vec<Vec<[f64; 2]>>)> =
            (0..n_frames)
                .into_par_iter()
                .map(|i| {
                    let h_i2p = h_i2p_smooth[i].as_ref();
                    let h_p2i = h_p2i_smooth[i].as_ref();
                    let h_info = &h_infos[i];

                    let mut kpts = kpts_seq[i].clone();
                    if let Some(hp) = h_p2i {
                        if h_info.status == "OK" && h_info.inliers >= 6 && h_info.reproj_px <= 6.0 {
                            for (&kid, v) in kpts.iter_mut() {
                                if v.2 < 0.62 {
                                    if let Some(&(xm, ym)) = hom.coords_map.get(&kid) {
                                        if let Some((prx, pry)) = project_pt(hp, xm, ym) {
                                            let err = (prx - v.0 as f64).hypot(pry - v.1 as f64);
                                            if err >= 2.0 && err <= polish_max_px {
                                                let alpha = (0.35 * ((0.65 - v.2 as f64) / 0.30)).min(0.35);
                                                v.0 = ((1.0 - alpha) * v.0 as f64 + alpha * prx) as f32;
                                                v.1 = ((1.0 - alpha) * v.1 as f64 + alpha * pry) as f32;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    let kpts_img = Self::dedupe_and_classify_kpts(&kpts, h_p2i, hom.coords_map, w, h);
                    let mut kpts_2d = Vec::new();
                    let mut fov_m = Vec::new();
                    let mut wireframe = Vec::new();
                    if let (Some(hi), Some(hp)) = (h_i2p, h_p2i) {
                        fov_m = Self::compute_fov_meters(hp, &hom.pitch_grid, w, h);
                        wireframe = Self::project_wireframe(hp, w, h);
                        for item in &kpts_img {
                            if item[4].as_i64().unwrap_or(0) == 1 {
                                let nx = item[1].as_f64().unwrap_or(0.0) * w as f64;
                                let ny = item[2].as_f64().unwrap_or(0.0) * h as f64;
                                let conf = item[3].as_f64().unwrap_or(0.0);
                                if let Some((xm, ym)) = project_pt(hi, nx, ny) {
                                    if (-2.0..=(PITCH_L as f64 + 2.0)).contains(&xm)
                                        && (-2.0..=(PITCH_W as f64 + 2.0)).contains(&ym)
                                    {
                                        kpts_2d.push([round_n(xm, 2), round_n(ym, 2), conf]);
                                    }
                                }
                            }
                        }
                    }
                    (kpts_img, kpts_2d, fov_m, wireframe)
                })
                .collect();

        for (i, (kpts_img, kpts_2d, fov_m, wireframe)) in precomputed.into_iter().enumerate() {
            if cut_set.contains(&i) {
                active_tracks.clear();
            }
            let h_i2p = h_i2p_smooth[i].as_ref();
            let h_info = &h_infos[i];

            let mut players_img = Vec::new();
            let mut players_2d = Vec::new();
            if let Some(ref seq) = raw_players_seq {
                let raw_p = &seq[i];
                if !raw_p.is_empty() {
                    if let Some(hi) = h_i2p {
                        let mut cand_pts = Vec::new();
                        for tb in raw_p {
                            let fx = 0.5 * (tb.b[0] + tb.b[2]) * w as f64;
                            let fy = tb.b[3] * h as f64;
                            if let Some((xm, ym)) = project_pt(hi, fx, fy) {
                                if (-2.5..=(PITCH_L as f64 + 2.5)).contains(&xm)
                                    && (-2.5..=(PITCH_W as f64 + 2.5)).contains(&ym)
                                {
                                    players_img.push(vec![
                                        json!(tb.b[0]),
                                        json!(tb.b[1]),
                                        json!(tb.b[2]),
                                        json!(tb.b[3]),
                                        json!(tb.b[4]),
                                        json!(tb.team),
                                    ]);
                                    cand_pts.push((
                                        round_n(xm.clamp(0.0, PITCH_L as f64), 2),
                                        round_n(ym.clamp(0.0, PITCH_W as f64), 2),
                                        tb.b[4],
                                        tb.team,
                                    ));
                                }
                            }
                        }

                        active_tracks.retain(|_, (_, _, lf)| i.saturating_sub(*lf) <= 8);
                        let mut used_tids = HashSet::new();
                        for (cx_m, cy_m, pconf, pteam) in cand_pts {
                            let mut best_tid = None;
                            let mut best_d = 2.2;
                            for (&tid, &(tx, ty, _)) in &active_tracks {
                                if used_tids.contains(&tid) {
                                    continue;
                                }
                                let dm = (cx_m - tx).hypot(cy_m - ty);
                                if dm < best_d {
                                    best_d = dm;
                                    best_tid = Some(tid);
                                }
                            }
                            let tid = best_tid.unwrap_or_else(|| {
                                let id = next_track_id;
                                next_track_id += 1;
                                id
                            });
                            used_tids.insert(tid);
                            active_tracks.insert(tid, (cx_m, cy_m, i));
                            players_2d.push(Player2D {
                                id: tid,
                                x: cx_m,
                                y: cy_m,
                                team: pteam.to_string(),
                                conf: pconf,
                            });
                        }
                    } else {
                        for tb in raw_p {
                            players_img.push(vec![
                                json!(tb.b[0]),
                                json!(tb.b[1]),
                                json!(tb.b[2]),
                                json!(tb.b[3]),
                                json!(tb.b[4]),
                                json!(tb.team),
                            ]);
                        }
                    }
                }
            }

            let t_frame = pts_list.get(i).copied().unwrap_or(i as f64 / fps);
            timeline.push(FrameEntry {
                frame: i + 1,
                t: round_n(t_frame, 4),
                radar_status: h_info.status.to_string(),
                inliers: h_info.inliers,
                reproj_px: round_n(h_info.reproj_px, 2),
                kpts_img,
                kpts_2d,
                fov: fov_m,
                wireframe,
                players_img,
                players: players_2d,
                ball: None,
            });
        }

        smooth_teams_by_track(&mut timeline);

        let elapsed = round_n(t0.elapsed().as_secs_f64(), 2);
        let post_sec = round_n((elapsed - stage1_sec).max(0.0), 2);
        let timings = PipelineTimings {
            stage1_sec: round_n(stage1_sec, 2),
            decode: DecodeTimings {
                total_sec: round_n(decode_acc, 2),
                ms_per_frame: round_n(1000.0 * decode_acc / n_frames.max(1) as f64, 2),
                fps: round_n(n_frames as f64 / decode_acc.max(1e-6), 1),
            },
            keypoints: Self::summarize_stats(&pitch_stats_list),
            players: if has_pv {
                Self::summarize_stats(&[player_stats])
            } else {
                ModelStageTimings {
                    frames: 0,
                    latency_ms: 0.0,
                    ms_per_frame: 0.0,
                    fps: 0.0,
                    span_sec: 0.0,
                }
            },
            post_sec,
            post_ms_per_frame: round_n(1000.0 * post_sec / n_frames.max(1) as f64, 2),
            total_sec: elapsed,
            total_ms_per_frame: round_n(1000.0 * elapsed / n_frames.max(1) as f64, 2),
        };

        let result = AnalysisResult {
            video: video_path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
            schema: self.schema.clone(),
            player_model: self.player_detector.as_ref().map(|d| {
                d.model_xml
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned()
            }),
            width: w,
            height: h,
            fps,
            total_frames: n_frames,
            elapsed_sec: elapsed,
            avg_fps: round_n(n_frames as f64 / elapsed.max(1e-3), 1),
            timings,
            timeline,
        };

        let json_bytes = serde_json::to_vec(&result)?;
        std::fs::write(out_json_path, json_bytes)?;
        Ok(result)
    }
}
