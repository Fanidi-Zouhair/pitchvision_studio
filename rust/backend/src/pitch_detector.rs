//! High-throughput OpenVINO FP16 Pitch Pose Detector (Dual-Accelerator GPU + NPU)
//! + Multi-Architecture Spatial-Median Consensus Ensemble.

use crate::config::{resolve_fused_xml, CONF_THRESHOLD};
use crate::ov_c_api::{
    compile_work_stealing_engines, get_shared_ov_core, AcceleratorEngine, OvInferRequest,
};
use crate::video_stream::resize_bgr_bilinear;
use anyhow::Result;
use crossbeam_channel::Receiver;
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

pub type KptMap = HashMap<i32, (f32, f32, f32)>; // kid -> (px, py, conf)

#[derive(Default)]
pub struct InferStats {
    pub submit: Vec<(usize, Instant)>,
    pub done: Vec<(usize, Instant)>,
}

pub struct PitchPoseDetectorOV {
    #[allow(dead_code)]
    pub orig_xml_path: PathBuf,
    pub xml_path: PathBuf,
    pub active_devices: String,
    pub img_w: usize,
    pub img_h: usize,
    pub num_outputs: usize,
    pub num_kpts: usize,
    pub is_v2_raw_simcc: bool,
    pub bins_x: usize,
    pub bins_y: usize,
    pub inv_tau: f32,
    pub k_radius: i32,
    engines: Vec<AcceleratorEngine>,
}

impl PitchPoseDetectorOV {
    pub fn new(xml_path: &Path, device: &str, simcc_tau: f32, k_radius: i32) -> Result<Self> {
        let resolved = resolve_fused_xml(xml_path);
        let core = get_shared_ov_core()?;
        let (ov_model, img_h, img_w) = core.read_model_with_u8_bgr_ppp(&resolved)?;
        let engines = compile_work_stealing_engines(&core, &ov_model, device)?;
        let active_devices = engines
            .iter()
            .map(|e| e.device_name.as_str())
            .collect::<Vec<_>>()
            .join("+");
        let primary = &engines[0].compiled;
        let num_outputs = primary.outputs_size()?;
        let out0_shape = primary.output_shape(0)?;
        let num_kpts = out0_shape.get(1).copied().unwrap_or(33) as usize;
        let is_v2_raw_simcc = num_outputs == 3;
        let bins_x = if is_v2_raw_simcc {
            *out0_shape.last().unwrap_or(&512) as usize
        } else {
            0
        };
        let bins_y = if is_v2_raw_simcc {
            let out1_shape = primary.output_shape(1)?;
            *out1_shape.last().unwrap_or(&288) as usize
        } else {
            0
        };

        tracing::info!(
            "Loaded PitchPoseDetectorOV {} on {} ({}x{}, kpts={}, raw_simcc={})",
            resolved.file_name().unwrap_or_default().to_string_lossy(),
            active_devices,
            img_w,
            img_h,
            num_kpts,
            is_v2_raw_simcc
        );

        Ok(Self {
            orig_xml_path: xml_path.to_path_buf(),
            xml_path: resolved,
            active_devices,
            img_w,
            img_h,
            num_outputs,
            num_kpts,
            is_v2_raw_simcc,
            bins_x,
            bins_y,
            inv_tau: 1.0 / simcc_tau,
            k_radius,
            engines,
        })
    }

    pub fn preprocess_u8(&self, frame_bgr: &[u8], fw: usize, fh: usize) -> Vec<u8> {
        resize_bgr_bilinear(frame_bgr, fw, fh, self.img_w, self.img_h)
    }

    #[inline]
    fn local_exp_1d(logits: &[f32], n_bins: usize, inv_tau: f32, k_radius: i32) -> f32 {
        let mut max_v = f32::NEG_INFINITY;
        for &l in logits {
            let s = l * inv_tau;
            if s > max_v {
                max_v = s;
            }
        }
        let mut probs = vec![0.0_f32; n_bins];
        let mut sum_p = 0.0_f32;
        let mut peak_idx = 0usize;
        let mut peak_p = f32::NEG_INFINITY;
        for (i, &l) in logits.iter().enumerate() {
            let p = (l * inv_tau - max_v).exp();
            probs[i] = p;
            sum_p += p;
            if p > peak_p {
                peak_p = p;
                peak_idx = i;
            }
        }
        let inv_sum = 1.0 / (sum_p + 1e-8);
        let lo = (peak_idx as i32 - k_radius).max(0) as usize;
        let hi = (peak_idx as i32 + k_radius).min(n_bins as i32 - 1) as usize;

        let mut w_sum = 0.0_f32;
        let mut wx_sum = 0.0_f32;
        for i in lo..=hi {
            let w = probs[i] * inv_sum;
            w_sum += w;
            wx_sum += w * i as f32;
        }
        let exp_bin = wx_sum / (w_sum + 1e-8);
        exp_bin / (n_bins.saturating_sub(1).max(1) as f32)
    }

    fn extract_kpts_from_req(&self, req: &OvInferRequest, w: usize, h: usize) -> Result<KptMap> {
        let mut kpts = KptMap::new();
        let wf = w as f32;
        let hf = h as f32;

        if self.is_v2_raw_simcc {
            let (lx, _) = req.get_output_f32(0)?;
            let (ly, _) = req.get_output_f32(1)?;
            let (vl, _) = req.get_output_f32(2)?;
            for i in 0..self.num_kpts {
                let logit = vl.get(i).copied().unwrap_or(-40.0).clamp(-40.0, 40.0);
                let prob = 1.0 / (1.0 + (-logit).exp());
                if prob < CONF_THRESHOLD {
                    continue;
                }
                let x_slice = &lx[i * self.bins_x..(i + 1) * self.bins_x];
                let y_slice = &ly[i * self.bins_y..(i + 1) * self.bins_y];
                let nx = Self::local_exp_1d(x_slice, self.bins_x, self.inv_tau, self.k_radius);
                let ny = Self::local_exp_1d(y_slice, self.bins_y, self.inv_tau, self.k_radius);
                let px = (nx * wf).clamp(0.0, wf - 1.0);
                let py = (ny * hf).clamp(0.0, hf - 1.0);
                kpts.insert(i as i32 + 1, (px, py, prob));
            }
        } else {
            let (coords, _) = req.get_output_f32(0)?;
            let (vl, _) = req.get_output_f32(1)?;
            for i in 0..self.num_kpts {
                let logit = vl.get(i).copied().unwrap_or(-40.0).clamp(-40.0, 40.0);
                let prob = 1.0 / (1.0 + (-logit).exp());
                if prob < CONF_THRESHOLD {
                    continue;
                }
                let nx = coords.get(i * 2).copied().unwrap_or(0.0);
                let ny = coords.get(i * 2 + 1).copied().unwrap_or(0.0);
                let px = (nx * wf).clamp(0.0, wf - 1.0);
                let py = (ny * hf).clamp(0.0, hf - 1.0);
                kpts.insert(i as i32 + 1, (px, py, prob));
            }
        }
        Ok(kpts)
    }

    pub fn spawn_queue_consumers(
        self: &Arc<Self>,
        rx: Receiver<(usize, Vec<u8>)>,
        outputs: Arc<Mutex<HashMap<usize, KptMap>>>,
        w: usize,
        h: usize,
        stats: Option<Arc<Mutex<InferStats>>>,
        err_holder: Arc<Mutex<Option<String>>>,
    ) -> Vec<thread::JoinHandle<()>> {
        let mut handles = Vec::new();
        for eng in &self.engines {
            let det = self.clone();
            let compiled = eng.compiled.clone();
            let n_ireq = eng.n_ireq.max(1);
            let rx_c = rx.clone();
            let out_c = outputs.clone();
            let stats_c = stats.clone();
            let err_c = err_holder.clone();

            let h_th = thread::spawn(move || {
                let run = || -> Result<()> {
                    let mut reqs: Vec<OvInferRequest> = (0..n_ireq)
                        .map(|_| compiled.create_infer_request())
                        .collect::<Result<_>>()?;
                    let mut in_flight: VecDeque<(usize, usize)> = VecDeque::with_capacity(n_ireq);
                    let mut free_slots: VecDeque<usize> = (0..n_ireq).collect();

                    loop {
                        match rx_c.recv() {
                            Ok((f_idx, ten_u8)) => {
                                if free_slots.is_empty() {
                                    if let Some((slot, done_idx)) = in_flight.pop_front() {
                                        reqs[slot].wait()?;
                                        let done_t = Instant::now();
                                        let kpts = det.extract_kpts_from_req(&reqs[slot], w, h)?;
                                        out_c.lock().unwrap().insert(done_idx, kpts);
                                        if let Some(st) = &stats_c {
                                            st.lock().unwrap().done.push((done_idx, done_t));
                                        }
                                        free_slots.push_back(slot);
                                    }
                                }
                                let slot = free_slots.pop_front().unwrap();
                                reqs[slot].set_input_u8(0, &ten_u8)?;
                                if let Some(st) = &stats_c {
                                    st.lock().unwrap().submit.push((f_idx, Instant::now()));
                                }
                                reqs[slot].start_async()?;
                                in_flight.push_back((slot, f_idx));
                            }
                            Err(_) => break,
                        }
                    }

                    while let Some((slot, done_idx)) = in_flight.pop_front() {
                        reqs[slot].wait()?;
                        let done_t = Instant::now();
                        let kpts = det.extract_kpts_from_req(&reqs[slot], w, h)?;
                        out_c.lock().unwrap().insert(done_idx, kpts);
                        if let Some(st) = &stats_c {
                            st.lock().unwrap().done.push((done_idx, done_t));
                        }
                    }
                    Ok(())
                };

                if let Err(e) = run() {
                    let mut g = err_c.lock().unwrap();
                    if g.is_none() {
                        *g = Some(format!("{e:#}"));
                    }
                }
            });
            handles.push(h_th);
        }
        handles
    }
}

pub struct EnsemblePitchDetectorOV {
    pub detectors: Vec<Arc<PitchPoseDetectorOV>>,
    pub weights: Vec<f32>,
    pub num_kpts: usize,
}

impl EnsemblePitchDetectorOV {
    pub fn new(weighted_xmls: &[(PathBuf, f32)], device: &str) -> Result<Self> {
        let mut detectors = Vec::with_capacity(weighted_xmls.len());
        let mut weights = Vec::with_capacity(weighted_xmls.len());
        for (p, w) in weighted_xmls {
            let det = Arc::new(PitchPoseDetectorOV::new(p, device, 0.09, 16)?);
            detectors.push(det);
            weights.push(*w);
        }
        let num_kpts = detectors[0].num_kpts;
        Ok(Self {
            detectors,
            weights,
            num_kpts,
        })
    }

    pub fn fuse_frame_votes(
        &self,
        per_kpt: &HashMap<i32, Vec<(f32, f32, f32, f32)>>,
        w: usize,
        h: usize,
    ) -> KptMap {
        let px_scale = w.max(h) as f32 / 1920.0;
        let agree_thresh = (22.0 * px_scale).max(12.0);
        let n_models = self.detectors.len();
        let min_votes = if n_models >= 3 { 2 } else { 1 };
        let mut fused = KptMap::new();

        for (&kid, votes) in per_kpt {
            let max_conf = votes.iter().map(|v| v.2).fold(0.0_f32, f32::max);
            if votes.len() < min_votes && max_conf < 0.72 {
                continue;
            }
            let mut active: Vec<(f32, f32, f32, f32)> = votes.clone();
            if votes.len() >= 3 {
                let mut xs: Vec<f32> = votes.iter().map(|v| v.0).collect();
                let mut ys: Vec<f32> = votes.iter().map(|v| v.1).collect();
                xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                ys.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let med_x = xs[xs.len() / 2];
                let med_y = ys[ys.len() / 2];

                let inliers: Vec<_> = votes
                    .iter()
                    .copied()
                    .filter(|v| (v.0 - med_x).hypot(v.1 - med_y) <= agree_thresh)
                    .collect();
                if inliers.len() >= 2 {
                    active = inliers;
                } else {
                    let mut with_d: Vec<_> = votes
                        .iter()
                        .copied()
                        .map(|v| ((v.0 - med_x).hypot(v.1 - med_y), v))
                        .collect();
                    with_d.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                    let take_n = 2.max((votes.len() + 1) / 2);
                    active = with_d.into_iter().take(take_n).map(|(_, v)| v).collect();
                }
            }

            let mut w_sum = 0.0_f32;
            let mut fx_sum = 0.0_f32;
            let mut fy_sum = 0.0_f32;
            let mut cm_sum = 0.0_f32;
            let mut mw_sum = 0.0_f32;
            for &(x, y, c, mw) in &active {
                let wt = mw * c;
                w_sum += wt;
                fx_sum += x * wt;
                fy_sum += y * wt;
                cm_sum += c * mw;
                mw_sum += mw;
            }
            if w_sum <= 1e-6 {
                continue;
            }
            let avg_conf = cm_sum / mw_sum.max(1e-6);
            let vote_ratio = (active.len() as f32 / (n_models as f32 * 0.6).max(1.0)).min(1.0);
            let final_conf = (avg_conf * (0.85 + 0.15 * vote_ratio)).min(0.99);
            fused.insert(kid, (fx_sum / w_sum, fy_sum / w_sum, final_conf));
        }
        fused
    }

    pub fn fuse_all_frames(
        &self,
        model_outputs: &[Arc<Mutex<HashMap<usize, KptMap>>>],
        n_frames: usize,
        w: usize,
        h: usize,
    ) -> Vec<KptMap> {
        let locked: Vec<_> = model_outputs.iter().map(|m| m.lock().unwrap()).collect();
        let mut out = Vec::with_capacity(n_frames);
        for f_i in 0..n_frames {
            let mut per_kpt: HashMap<i32, Vec<(f32, f32, f32, f32)>> = HashMap::new();
            for (m_map, &mw) in locked.iter().zip(self.weights.iter()) {
                if let Some(km) = m_map.get(&f_i) {
                    for (&kid, &(x, y, c)) in km {
                        per_kpt.entry(kid).or_default().push((x, y, c, mw));
                    }
                }
            }
            out.push(self.fuse_frame_votes(&per_kpt, w, h));
        }
        out
    }
}

pub enum PitchDetector {
    Single(Arc<PitchPoseDetectorOV>),
    Ensemble(EnsemblePitchDetectorOV),
}

impl PitchDetector {
    pub fn num_kpts(&self) -> usize {
        match self {
            PitchDetector::Single(d) => d.num_kpts,
            PitchDetector::Ensemble(e) => e.num_kpts,
        }
    }
}
