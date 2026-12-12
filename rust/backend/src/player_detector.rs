//! PVDet-A OpenVINO FP16 High-Speed Player Detector (Dual-Accelerator GPU + NPU).

use crate::config::{resolve_fused_xml, round_n};
use crate::ov_c_api::{
    compile_work_stealing_engines, get_shared_ov_core, AcceleratorEngine, OvInferRequest,
};
use crate::pitch_detector::InferStats;
use crate::video_stream::resize_bgr_bilinear;
use anyhow::Result;
use crossbeam_channel::Receiver;
use once_cell::sync::Lazy;
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

pub type RawBox = [f64; 5]; // [nx1, ny1, nx2, ny2, conf]

fn nms(boxes: &[[f32; 4]], scores: &[f32], iou_thresh: f32, max_det: usize) -> Vec<usize> {
    if scores.is_empty() {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let areas: Vec<f32> = boxes
        .iter()
        .map(|b| (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0))
        .collect();

    let mut keep = Vec::with_capacity(max_det.min(scores.len()));
    let mut suppressed = vec![false; scores.len()];
    for &i in &order {
        if suppressed[i] {
            continue;
        }
        keep.push(i);
        if keep.len() >= max_det {
            break;
        }
        let bi = &boxes[i];
        let ai = areas[i];
        for &j in &order {
            if suppressed[j] || j == i {
                continue;
            }
            let bj = &boxes[j];
            let xx1 = bi[0].max(bj[0]);
            let yy1 = bi[1].max(bj[1]);
            let xx2 = bi[2].min(bj[2]);
            let yy2 = bi[3].min(bj[3]);
            let inter = (xx2 - xx1).max(0.0) * (yy2 - yy1).max(0.0);
            let iou = inter / (ai + areas[j] - inter + 1e-7);
            if iou > iou_thresh {
                suppressed[j] = true;
            }
        }
    }
    keep
}

pub struct PVDetPlayerDetectorOV {
    pub model_xml: PathBuf,
    pub active_devices: String,
    pub img_w: usize,
    pub img_h: usize,
    inv_w: f64,
    inv_h: f64,
    logit_thresh: f32,
    iou_thresh: f32,
    max_det: usize,
    engines: Vec<AcceleratorEngine>,
}

impl PVDetPlayerDetectorOV {
    pub fn new(
        model_xml: &Path,
        device: &str,
        conf_thresh: f32,
        iou_thresh: f32,
        max_det: usize,
    ) -> Result<Self> {
        let resolved = resolve_fused_xml(model_xml);
        let p = conf_thresh.clamp(1e-5, 1.0 - 1e-5);
        let logit_thresh = (p / (1.0 - p)).ln();

        let core = get_shared_ov_core()?;
        let (ov_model, img_h, img_w) = core.read_model_with_u8_bgr_ppp(&resolved)?;
        let engines = compile_work_stealing_engines(&core, &ov_model, device)?;
        let active_devices = engines
            .iter()
            .map(|e| e.device_name.as_str())
            .collect::<Vec<_>>()
            .join("+");

        tracing::info!(
            "Loaded PVDetPlayerDetectorOV {} on {} ({}x{})",
            resolved.file_name().unwrap_or_default().to_string_lossy(),
            active_devices,
            img_w,
            img_h
        );

        Ok(Self {
            model_xml: resolved,
            active_devices,
            img_w,
            img_h,
            inv_w: 1.0 / img_w as f64,
            inv_h: 1.0 / img_h as f64,
            logit_thresh,
            iou_thresh,
            max_det,
            engines,
        })
    }

    pub fn preprocess_u8(&self, frame_bgr: &[u8], fw: usize, fh: usize) -> Vec<u8> {
        resize_bgr_bilinear(frame_bgr, fw, fh, self.img_w, self.img_h)
    }

    fn decode_outputs(&self, boxes_raw: &[f32], logits_raw: &[f32]) -> Vec<RawBox> {
        let n = logits_raw.len();
        let mut cands: Vec<([f32; 4], f32)> = Vec::new();
        for i in 0..n {
            let l = logits_raw[i];
            if l >= self.logit_thresh {
                let s = 1.0 / (1.0 + (-l.clamp(-20.0, 20.0)).exp());
                let bi = i * 4;
                if bi + 3 < boxes_raw.len() {
                    cands.push((
                        [
                            boxes_raw[bi].clamp(0.0, self.img_w as f32),
                            boxes_raw[bi + 1].clamp(0.0, self.img_h as f32),
                            boxes_raw[bi + 2].clamp(0.0, self.img_w as f32),
                            boxes_raw[bi + 3].clamp(0.0, self.img_h as f32),
                        ],
                        s,
                    ));
                }
            }
        }
        if cands.is_empty() {
            return Vec::new();
        }
        if cands.len() > 400 {
            cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            cands.truncate(400);
        }
        let b_arr: Vec<[f32; 4]> = cands.iter().map(|c| c.0).collect();
        let s_arr: Vec<f32> = cands.iter().map(|c| c.1).collect();
        let keep = nms(&b_arr, &s_arr, self.iou_thresh, self.max_det);

        let mut out = Vec::with_capacity(keep.len());
        for idx in keep {
            let b = b_arr[idx];
            if (b[2] - b[0]) < 2.0 || (b[3] - b[1]) < 4.0 {
                continue;
            }
            out.push([
                round_n(b[0] as f64 * self.inv_w, 4),
                round_n(b[1] as f64 * self.inv_h, 4),
                round_n(b[2] as f64 * self.inv_w, 4),
                round_n(b[3] as f64 * self.inv_h, 4),
                round_n(s_arr[idx] as f64, 3),
            ]);
        }
        out
    }

    pub fn spawn_queue_consumers(
        self: &Arc<Self>,
        rx: Receiver<(usize, Vec<u8>)>,
        outputs: Arc<Mutex<HashMap<usize, Vec<RawBox>>>>,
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
                                        let (boxes_raw, _) = reqs[slot].get_output_f32(0)?;
                                        let (logits_raw, _) = reqs[slot].get_output_f32(1)?;
                                        let res = det.decode_outputs(&boxes_raw, &logits_raw);
                                        out_c.lock().unwrap().insert(done_idx, res);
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
                        let (boxes_raw, _) = reqs[slot].get_output_f32(0)?;
                        let (logits_raw, _) = reqs[slot].get_output_f32(1)?;
                        let res = det.decode_outputs(&boxes_raw, &logits_raw);
                        out_c.lock().unwrap().insert(done_idx, res);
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

static SHARED_PLAYER_DETECTORS: Lazy<Mutex<HashMap<(PathBuf, String), Arc<PVDetPlayerDetectorOV>>>> =
    Lazy::new(|| Mutex::new(HashMap::new()));

pub fn get_shared_player_detector(model_xml: &Path, device: &str) -> Result<Arc<PVDetPlayerDetectorOV>> {
    let resolved = resolve_fused_xml(model_xml);
    let key = (resolved.clone(), device.to_uppercase());
    let mut cache = SHARED_PLAYER_DETECTORS.lock().unwrap();
    if let Some(det) = cache.get(&key) {
        return Ok(det.clone());
    }
    let det = Arc::new(PVDetPlayerDetectorOV::new(&resolved, device, 0.35, 0.55, 45)?);
    cache.insert(key, det.clone());
    Ok(det)
}
