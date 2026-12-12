//! Fast CIE-Lab Jersey Team Classifier ('A' / 'B' / 'REF') with HSV pitch-green masking,
//! K-Means++ clustering anchored to global centroids, and temporal majority-vote smoothing.

use crate::metrics::FrameEntry;
use std::collections::{HashMap, HashSet};

/// Downsampled keyframe BGR snapshot (w x h x 3).
pub struct KfFrame {
    pub w: usize,
    pub h: usize,
    pub bgr: Vec<u8>,
}

/// Convert BGR (0..255) to OpenCV-compatible HSV (H: 0..179, S: 0..255, V: 0..255).
#[inline]
fn bgr_to_hsv_cv(b: u8, g: u8, r: u8) -> (f32, f32, f32) {
    let bf = b as f32;
    let gf = g as f32;
    let rf = r as f32;
    let max_c = rf.max(gf).max(bf);
    let min_c = rf.min(gf).min(bf);
    let delta = max_c - min_c;
    let v = max_c;
    let s = if max_c > 1e-6 {
        255.0 * delta / max_c
    } else {
        0.0
    };
    let h = if delta <= 1e-6 {
        0.0
    } else if (max_c - rf).abs() < 1e-6 {
        30.0 * ((gf - bf) / delta).rem_euclid(6.0)
    } else if (max_c - gf).abs() < 1e-6 {
        30.0 * ((bf - rf) / delta + 2.0)
    } else {
        30.0 * ((rf - gf) / delta + 4.0)
    };
    (h, s, v)
}

static SRGB_TO_LIN: once_cell::sync::Lazy<[f32; 256]> = once_cell::sync::Lazy::new(|| {
    let mut lut = [0.0_f32; 256];
    for i in 0..256 {
        let v = i as f32 / 255.0;
        lut[i] = if v > 0.04045 {
            ((v + 0.055) / 1.055).powf(2.4)
        } else {
            v / 12.92
        };
    }
    lut
});

/// Convert sRGB (BGR u8) to OpenCV-scaled CIE-Lab (L: 0..255, a: 0..255 centered at 128, b: 0..255 centered at 128).
#[inline]
fn bgr_to_lab_cv(b: u8, g: u8, r: u8) -> [f32; 3] {
    let lut = &*SRGB_TO_LIN;
    let rl = lut[r as usize];
    let gl = lut[g as usize];
    let bl = lut[b as usize];

    let x = (0.412453 * rl + 0.357580 * gl + 0.180423 * bl) / 0.950456;
    let y = 0.212671 * rl + 0.715160 * gl + 0.072169 * bl;
    let z = (0.019334 * rl + 0.119193 * gl + 0.950227 * bl) / 1.088754;

    #[inline]
    fn f_lab(t: f32) -> f32 {
        if t > 0.008856 {
            t.cbrt()
        } else {
            7.787 * t + 16.0 / 116.0
        }
    }
    let fx = f_lab(x);
    let fy = f_lab(y);
    let fz = f_lab(z);

    let l_star = if y > 0.008856 {
        116.0 * fy - 16.0
    } else {
        903.3 * y
    };
    let a_star = 500.0 * (fx - fy);
    let b_star = 200.0 * (fy - fz);

    // Match OpenCV 8-bit Lab scale
    [l_star * 2.55, a_star + 128.0, b_star + 128.0]
}

fn median_f32(vals: &mut [f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        vals[mid]
    } else {
        0.5 * (vals[mid - 1] + vals[mid])
    }
}

pub fn extract_jersey_lab(frame: &KfFrame, box5: &[f64; 5]) -> Option<[f32; 3]> {
    let fw = frame.w as f64;
    let fh = frame.h as f64;
    let (nx1, ny1, nx2, ny2) = (box5[0], box5[1], box5[2], box5[3]);
    let bw = nx2 - nx1;
    let bh = ny2 - ny1;
    if bw <= 0.0 || bh <= 0.0 {
        return None;
    }

    let x1 = ((nx1 + 0.22 * bw) * fw).max(0.0) as usize;
    let x2 = ((nx2 - 0.22 * bw) * fw).min(fw) as usize;
    let y1 = ((ny1 + 0.18 * bh) * fh).max(0.0) as usize;
    let y2 = ((ny1 + 0.52 * bh) * fh).min(fh) as usize;
    if x2 <= x1 + 1 || y2 <= y1 + 1 {
        return None;
    }

    let total_px = (x2 - x1) * (y2 - y1);
    let mut non_grass_l = Vec::with_capacity(total_px);
    let mut non_grass_a = Vec::with_capacity(total_px);
    let mut non_grass_b = Vec::with_capacity(total_px);
    let mut all_l = Vec::with_capacity(total_px);
    let mut all_a = Vec::with_capacity(total_px);
    let mut all_b = Vec::with_capacity(total_px);

    for y in y1..y2 {
        let row_off = y * frame.w * 3;
        for x in x1..x2 {
            let p = row_off + x * 3;
            let b = frame.bgr[p];
            let g = frame.bgr[p + 1];
            let r = frame.bgr[p + 2];
            let (h, s, v) = bgr_to_hsv_cv(b, g, r);
            let lab = bgr_to_lab_cv(b, g, r);
            all_l.push(lab[0]);
            all_a.push(lab[1]);
            all_b.push(lab[2]);
            let is_grass = (32.0..=92.0).contains(&h) && s >= 42.0 && v >= 35.0;
            if !is_grass {
                non_grass_l.push(lab[0]);
                non_grass_a.push(lab[1]);
                non_grass_b.push(lab[2]);
            }
        }
    }

    let min_ng = 4.max((0.20 * total_px as f64) as usize);
    let (ml, ma, mb) = if non_grass_l.len() >= min_ng {
        (
            median_f32(&mut non_grass_l),
            median_f32(&mut non_grass_a),
            median_f32(&mut non_grass_b),
        )
    } else {
        (
            median_f32(&mut all_l),
            median_f32(&mut all_a),
            median_f32(&mut all_b),
        )
    };

    Some([ml * 0.65, (ma - 128.0) * 1.15, (mb - 128.0) * 1.15])
}

#[inline]
fn dist_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

fn kmeans2(feats: &[[f32; 3]], init: Option<[[f32; 3]; 2]>, iters: usize) -> (Vec<usize>, [[f32; 3]; 2]) {
    let n = feats.len();
    let (mut c0, mut c1) = if let Some([ic0, ic1]) = init {
        (ic0, ic1)
    } else {
        let mut mean = [0.0_f32; 3];
        for f in feats {
            mean[0] += f[0];
            mean[1] += f[1];
            mean[2] += f[2];
        }
        mean[0] /= n as f32;
        mean[1] /= n as f32;
        mean[2] /= n as f32;
        let f0 = feats
            .iter()
            .copied()
            .max_by(|a, b| {
                dist_sq(*a, mean)
                    .partial_cmp(&dist_sq(*b, mean))
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap();
        let f1 = feats
            .iter()
            .copied()
            .max_by(|a, b| {
                dist_sq(*a, f0)
                    .partial_cmp(&dist_sq(*b, f0))
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap();
        (f0, f1)
    };

    let mut labels = vec![0usize; n];
    for iter in 0..iters {
        let mut changed = false;
        let mut s0 = [0.0_f32; 3];
        let mut s1 = [0.0_f32; 3];
        let mut n0 = 0usize;
        let mut n1 = 0usize;

        for (i, &f) in feats.iter().enumerate() {
            let l = if dist_sq(f, c1) < dist_sq(f, c0) {
                1
            } else {
                0
            };
            if l != labels[i] {
                changed = true;
                labels[i] = l;
            }
            if l == 0 {
                s0[0] += f[0];
                s0[1] += f[1];
                s0[2] += f[2];
                n0 += 1;
            } else {
                s1[0] += f[0];
                s1[1] += f[1];
                s1[2] += f[2];
                n1 += 1;
            }
        }
        if n0 > 0 {
            c0 = [s0[0] / n0 as f32, s0[1] / n0 as f32, s0[2] / n0 as f32];
        }
        if n1 > 0 {
            c1 = [s1[0] / n1 as f32, s1[1] / n1 as f32, s1[2] / n1 as f32];
        }
        if !changed && iter > 0 {
            break;
        }
    }
    (labels, [c0, c1])
}

pub fn classify_keyframe_teams(
    keyframe_players: &HashMap<usize, Vec<[f64; 5]>>,
    kf_frames: &HashMap<usize, KfFrame>,
    cuts: &[usize],
    n_frames: usize,
) -> HashMap<usize, Vec<&'static str>> {
    let mut keyframe_teams: HashMap<usize, Vec<&'static str>> = keyframe_players
        .iter()
        .map(|(&f, boxes)| (f, vec!["P"; boxes.len()]))
        .collect();

    use rayon::prelude::*;
    let all_items: Vec<(usize, usize, [f32; 3])> = keyframe_players
        .par_iter()
        .flat_map(|(&f_idx, boxes)| {
            let mut local = Vec::new();
            if let Some(frm) = kf_frames.get(&f_idx) {
                for (b_idx, bx) in boxes.iter().enumerate() {
                    if let Some(feat) = extract_jersey_lab(frm, bx) {
                        local.push((f_idx, b_idx, feat));
                    }
                }
            }
            local
        })
        .collect();

    if all_items.len() < 4 {
        return keyframe_teams;
    }

    let all_feats: Vec<[f32; 3]> = all_items.iter().map(|it| it.2).collect();
    let (_, mut global_centers) = kmeans2(&all_feats, None, 12);

    // Deterministic ordering so Team A vs Team B is consistent
    let k0 = (global_centers[0][1], global_centers[0][2], global_centers[0][0]);
    let k1 = (global_centers[1][1], global_centers[1][2], global_centers[1][0]);
    if k0 > k1 {
        global_centers.swap(0, 1);
    }

    let mut frame_to_shot = vec![0usize; n_frames.max(1)];
    for s_i in 0..cuts.len().saturating_sub(1) {
        let a = cuts[s_i].min(frame_to_shot.len());
        let b = cuts[s_i + 1].min(frame_to_shot.len());
        for slot in &mut frame_to_shot[a..b] {
            *slot = s_i;
        }
    }

    let mut shot_buckets: HashMap<usize, Vec<(usize, usize, [f32; 3])>> = HashMap::new();
    for it in all_items {
        let s_id = frame_to_shot[it.0.min(frame_to_shot.len() - 1)];
        shot_buckets.entry(s_id).or_default().push(it);
    }

    for (_s_id, bucket) in shot_buckets {
        let feats: Vec<[f32; 3]> = bucket.iter().map(|it| it.2).collect();
        let (mut labels, mut centers) = if feats.len() >= 12 {
            let (mut l, mut c) = kmeans2(&feats, Some(global_centers), 8);
            let d_same = dist_sq(c[0], global_centers[0]).sqrt() + dist_sq(c[1], global_centers[1]).sqrt();
            let d_swap = dist_sq(c[0], global_centers[1]).sqrt() + dist_sq(c[1], global_centers[0]).sqrt();
            if d_swap < d_same {
                for li in &mut l {
                    *li = 1 - *li;
                }
                c.swap(0, 1);
            }
            (l, c)
        } else {
            let l = feats
                .iter()
                .map(|&f| {
                    if dist_sq(f, global_centers[1]) < dist_sq(f, global_centers[0]) {
                        1
                    } else {
                        0
                    }
                })
                .collect();
            (l, global_centers)
        };
        let _ = &mut centers;

        let mut dists: Vec<f32> = feats
            .iter()
            .enumerate()
            .map(|(k, &f)| dist_sq(f, centers[labels[k]]).sqrt())
            .collect();
        let mut sorted_d = dists.clone();
        let med_dist = if sorted_d.is_empty() {
            15.0
        } else {
            median_f32(&mut sorted_d)
        };
        let ref_thresh = 55.0_f32.max(2.9 * med_dist);

        for (k, (f_idx, b_idx, _)) in bucket.into_iter().enumerate() {
            let tm = if dists[k] > ref_thresh {
                "REF"
            } else if labels[k] == 0 {
                "A"
            } else {
                "B"
            };
            if let Some(v) = keyframe_teams.get_mut(&f_idx) {
                if b_idx < v.len() {
                    v[b_idx] = tm;
                }
            }
        }
        dists.clear();
        labels.clear();
    }

    keyframe_teams
}

pub fn smooth_teams_by_track(timeline: &mut [FrameEntry]) {
    let mut votes: HashMap<(usize, i32), HashMap<String, usize>> = HashMap::new();
    let mut shot_epoch = 0usize;
    let mut prev_tids: HashSet<i32> = HashSet::new();
    let mut frame_epochs = Vec::with_capacity(timeline.len());

    for f in timeline.iter() {
        let cur_tids: HashSet<i32> = f.players.iter().map(|p| p.id).collect();
        if !prev_tids.is_empty() && !cur_tids.is_empty() && prev_tids.is_disjoint(&cur_tids) {
            shot_epoch += 1;
        }
        prev_tids = cur_tids;
        frame_epochs.push(shot_epoch);
        for p in &f.players {
            *votes
                .entry((shot_epoch, p.id))
                .or_default()
                .entry(p.team.clone())
                .or_insert(0) += 1;
        }
    }

    let best_team: HashMap<(usize, i32), String> = votes
        .into_iter()
        .map(|(key, vb)| {
            let best = vb
                .into_iter()
                .max_by_key(|(tm, cnt)| (tm != "P", *cnt))
                .map(|(tm, _)| tm)
                .unwrap_or_else(|| "P".to_string());
            (key, best)
        })
        .collect();

    for (idx_f, f) in timeline.iter_mut().enumerate() {
        let ep = frame_epochs[idx_f];
        for (j, p) in f.players.iter_mut().enumerate() {
            if let Some(tm) = best_team.get(&(ep, p.id)) {
                p.team = tm.clone();
                if j < f.players_img.len() && f.players_img[j].len() >= 6 {
                    f.players_img[j][5] = serde_json::Value::String(tm.clone());
                }
            }
        }
    }
}
