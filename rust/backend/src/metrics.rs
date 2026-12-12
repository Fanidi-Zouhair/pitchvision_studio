use crate::config::{round_n, NATIVE33_TO_LEGACY39};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Player2D {
    pub id: i32,
    pub x: f64,
    pub y: f64,
    pub team: String,
    pub conf: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrameEntry {
    pub frame: usize,
    pub t: f64,
    pub radar_status: String,
    pub inliers: usize,
    pub reproj_px: f64,
    pub kpts_img: Vec<Vec<serde_json::Value>>, // [kid, nx, ny, conf, ok]
    pub kpts_2d: Vec<[f64; 3]>,                // [xm, ym, conf]
    pub fov: Vec<[f64; 2]>,
    pub wireframe: Vec<Vec<[f64; 2]>>,
    pub players_img: Vec<Vec<serde_json::Value>>, // [nx1, ny1, nx2, ny2, conf, team]
    pub players: Vec<Player2D>,
    pub ball: Option<[f64; 2]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecodeTimings {
    pub total_sec: f64,
    pub ms_per_frame: f64,
    pub fps: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelStageTimings {
    pub frames: usize,
    pub latency_ms: f64,
    pub ms_per_frame: f64,
    pub fps: f64,
    pub span_sec: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineTimings {
    pub stage1_sec: f64,
    pub decode: DecodeTimings,
    pub keypoints: ModelStageTimings,
    pub players: ModelStageTimings,
    pub post_sec: f64,
    pub post_ms_per_frame: f64,
    pub total_sec: f64,
    pub total_ms_per_frame: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnalysisResult {
    pub video: String,
    pub schema: String,
    pub player_model: Option<String>,
    pub width: usize,
    pub height: usize,
    pub fps: f64,
    pub total_frames: usize,
    pub elapsed_sec: f64,
    pub avg_fps: f64,
    pub timings: PipelineTimings,
    pub timeline: Vec<FrameEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatchSummary {
    pub total_frames: usize,
    pub radar_ok_pct: f64,
    pub tracked_players: usize,
    pub distances_m: HashMap<String, f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GtMetrics {
    pub gt_frames_count: usize,
    pub gt_pts_total: usize,
    pub gt_pts_matched: usize,
    pub gt_recall_pct: Option<f64>,
    pub gt_mean_px: Option<f64>,
    pub gt_pck5_pct: Option<f64>,
    pub gt_pck10_pct: Option<f64>,
}

pub fn compute_match_summary(timeline: &[FrameEntry]) -> MatchSummary {
    let total = timeline.len();
    let ok_frames = timeline.iter().filter(|f| f.radar_status == "OK").count();
    let mut player_dist_m: HashMap<i32, f64> = HashMap::new();
    let mut last_pos: HashMap<i32, (f64, f64)> = HashMap::new();

    for f in timeline {
        for p in &f.players {
            let pos = (p.x, p.y);
            if let Some(&prev) = last_pos.get(&p.id) {
                let d = (pos.0 - prev.0).hypot(pos.1 - prev.1);
                if d < 1.5 {
                    *player_dist_m.entry(p.id).or_insert(0.0) += d;
                }
            }
            last_pos.insert(p.id, pos);
        }
    }

    let distances_m = player_dist_m
        .iter()
        .map(|(k, v)| (k.to_string(), round_n(*v, 1)))
        .collect();

    MatchSummary {
        total_frames: total,
        radar_ok_pct: round_n((ok_frames as f64 / total.max(1) as f64) * 100.0, 1),
        tracked_players: player_dist_m.len(),
        distances_m,
    }
}

pub fn compute_temporal_jitter_px(timeline: &[FrameEntry], ref_size: f64) -> f64 {
    if timeline.len() < 3 {
        return 0.0;
    }
    let mut frame_maps: Vec<HashMap<i32, (f64, f64)>> = Vec::with_capacity(timeline.len());
    for f in timeline {
        let mut m = HashMap::with_capacity(f.kpts_img.len());
        for item in &f.kpts_img {
            if item.len() >= 3 {
                let kid = item[0].as_i64().unwrap_or(0) as i32;
                let nx = item[1].as_f64().unwrap_or(0.0);
                let ny = item[2].as_f64().unwrap_or(0.0);
                m.insert(kid, (nx * ref_size, ny * ref_size));
            }
        }
        frame_maps.push(m);
    }

    let mut sum_accel = 0.0;
    let mut count = 0usize;
    for i in 1..(frame_maps.len() - 1) {
        let prev_m = &frame_maps[i - 1];
        let curr_m = &frame_maps[i];
        let next_m = &frame_maps[i + 1];
        for (kid, &(cx, cy)) in curr_m {
            if let (Some(&(px, py)), Some(&(nx, ny))) = (prev_m.get(kid), next_m.get(kid)) {
                let ax = (nx - cx) - (cx - px);
                let ay = (ny - cy) - (cy - py);
                sum_accel += ax.hypot(ay);
                count += 1;
            }
        }
    }
    if count == 0 {
        0.0
    } else {
        round_n(sum_accel / count as f64, 2)
    }
}

pub fn evaluate_timeline_against_gt(
    result: &AnalysisResult,
    user_gt: &serde_json::Value,
    ref_size: f64,
) -> GtMetrics {
    let empty = GtMetrics {
        gt_frames_count: 0,
        gt_pts_total: 0,
        gt_pts_matched: 0,
        gt_recall_pct: None,
        gt_mean_px: None,
        gt_pck5_pct: None,
        gt_pck10_pct: None,
    };

    let Some(gt_frames) = user_gt.get("frames").and_then(|v| v.as_object()) else {
        return empty;
    };
    if gt_frames.is_empty() {
        return empty;
    }

    let tl_by_frame: HashMap<usize, &FrameEntry> =
        result.timeline.iter().map(|f| (f.frame, f)).collect();
    let is_legacy = result.schema == "legacy39";

    let mut errs = Vec::new();
    let mut total_gt_pts = 0usize;
    let mut matched_pts = 0usize;
    let mut non_empty_frames = 0usize;

    for (f_str, pts_val) in gt_frames {
        let Some(pts_dict) = pts_val.as_object() else {
            continue;
        };
        if pts_dict.is_empty() {
            continue;
        }
        non_empty_frames += 1;
        let Ok(f_idx) = f_str.parse::<usize>() else {
            continue;
        };

        let mut pred_map: HashMap<i32, (f64, f64)> = HashMap::new();
        if let Some(frame_data) = tl_by_frame.get(&f_idx) {
            for item in &frame_data.kpts_img {
                if item.len() >= 3 {
                    let kid = item[0].as_i64().unwrap_or(0) as i32;
                    let nx = item[1].as_f64().unwrap_or(0.0);
                    let ny = item[2].as_f64().unwrap_or(0.0);
                    pred_map.insert(kid, (nx, ny));
                }
            }
        }

        for (kid_str, coords_val) in pts_dict {
            let Some(coords) = coords_val.as_array() else {
                continue;
            };
            if coords.len() < 2 {
                continue;
            }
            let gt_x = coords[0].as_f64().unwrap_or(0.0);
            let gt_y = coords[1].as_f64().unwrap_or(0.0);
            let Ok(kid_33) = kid_str.parse::<i32>() else {
                continue;
            };
            total_gt_pts += 1;
            let lookup_id = if is_legacy {
                *NATIVE33_TO_LEGACY39.get(&kid_33).unwrap_or(&kid_33)
            } else {
                kid_33
            };
            if let Some(&(px, py)) = pred_map.get(&lookup_id) {
                let err = ((px - gt_x) * ref_size).hypot((py - gt_y) * ref_size);
                errs.push(err);
                matched_pts += 1;
            }
        }
    }

    if total_gt_pts == 0 {
        return empty;
    }

    let recall = round_n((matched_pts as f64 / total_gt_pts as f64) * 100.0, 1);
    if errs.is_empty() {
        return GtMetrics {
            gt_frames_count: non_empty_frames,
            gt_pts_total: total_gt_pts,
            gt_pts_matched: 0,
            gt_recall_pct: Some(0.0),
            gt_mean_px: Some(99.9),
            gt_pck5_pct: Some(0.0),
            gt_pck10_pct: Some(0.0),
        };
    }

    let n = errs.len() as f64;
    let mean = errs.iter().sum::<f64>() / n;
    let pck5 = (errs.iter().filter(|&&e| e <= 5.0).count() as f64 / n) * 100.0;
    let pck10 = (errs.iter().filter(|&&e| e <= 10.0).count() as f64 / n) * 100.0;

    GtMetrics {
        gt_frames_count: non_empty_frames,
        gt_pts_total: total_gt_pts,
        gt_pts_matched: matched_pts,
        gt_recall_pct: Some(recall),
        gt_mean_px: Some(round_n(mean, 2)),
        gt_pck5_pct: Some(round_n(pck5, 1)),
        gt_pck10_pct: Some(round_n(pck10, 1)),
    }
}
