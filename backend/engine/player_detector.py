"""
PitchVision Studio — PVDet-A OpenVINO FP16 High-Speed Player Detector (V4 Dual-Accelerator)
===========================================================================================
Runs 100% custom PyTorch-trained PVDet-A models (A1 / A2 / A3, 960x544 16:9)
with RepViT structural re-parameterization (`*_fused_fp16.xml`), zero-copy uint8 NHWC BGR
OpenVINO PrePostProcessor, and Work-Stealing GPU (LATENCY) + NPU (THROUGHPUT) co-execution.
"""

import os
import time
import queue
import threading
import cv2
import numpy as np
import openvino as ov
from engine.pitch_detector import (
    get_shared_ov_core,
    resolve_fused_xml,
    build_u8_bgr_ov_model,
    compile_work_stealing_engines,
)
from engine.video_stream import iter_video_frames_single_pass

DET_IMG_W = 960
DET_IMG_H = 544


def _nms_numpy(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.55, max_det: int = 45) -> np.ndarray:
    """Fast vectorized NumPy NMS for xyxy boxes [N, 4] and scores [N]."""
    if len(scores) == 0:
        return np.empty((0,), dtype=np.int32)
    order = scores.argsort()[::-1]
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    keep = []
    while order.size > 0 and len(keep) < max_det:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-7)
        order = rest[iou <= iou_thresh]
    return np.asarray(keep, dtype=np.int32)


_SHARED_PLAYER_DETECTORS = {}
_PLAYER_DET_LOCK = threading.Lock()


def get_shared_player_detector(model_xml: str, device: str = "GPU"):
    """Singleton cache so multiple Pitch pipelines share ONE GPU+NPU PVDet instance (0 VRAM duplication)."""
    resolved = resolve_fused_xml(model_xml)
    key = (os.path.abspath(resolved), (device or "GPU").upper())
    if key not in _SHARED_PLAYER_DETECTORS:
        with _PLAYER_DET_LOCK:
            if key not in _SHARED_PLAYER_DETECTORS:
                _SHARED_PLAYER_DETECTORS[key] = PVDetPlayerDetectorOV(resolved, device=device)
    return _SHARED_PLAYER_DETECTORS[key]


class PVDetPlayerDetectorOV:
    """
    OpenVINO FP16 Player Detector for PVDet-A1 / A2 / A3.
    Outputs per frame: list of [nx1, ny1, nx2, ny2, conf] normalized to [0, 1].
    """

    def __init__(
        self,
        model_xml: str,
        device: str = "GPU",
        conf_thresh: float = 0.35,
        iou_thresh: float = 0.55,
        max_det: int = 45,
    ):
        self.orig_model_xml = model_xml
        self.model_xml = resolve_fused_xml(model_xml)
        self.conf_thresh = float(conf_thresh)
        self.iou_thresh = float(iou_thresh)
        self.max_det = int(max_det)

        p = np.clip(self.conf_thresh, 1e-5, 1.0 - 1.0e-5)
        self.logit_thresh = float(np.log(p / (1.0 - p)))

        core = get_shared_ov_core()
        ov_u8_model, self.img_h, self.img_w = build_u8_bgr_ov_model(core, self.model_xml)
        self.engines = compile_work_stealing_engines(core, ov_u8_model, device=device)
        self.compiled = self.engines[0][1]
        self.device = "+".join(d for d, _, _ in self.engines)

        self._sync_req = self.compiled.create_infer_request()
        self.inv_w = 1.0 / float(self.img_w)
        self.inv_h = 1.0 / float(self.img_h)
        print(f"[PVDetPlayerDetectorOV] Loaded {os.path.basename(self.model_xml)} on {self.device} ({self.img_w}x{self.img_h})")

    def preprocess_u8(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Zero-copy NHWC uint8 BGR input when frame is already 960x544; fast resize otherwise."""
        fh, fw = frame_bgr.shape[:2]
        if fw == self.img_w and fh == self.img_h:
            if not frame_bgr.flags["C_CONTIGUOUS"]:
                frame_bgr = np.ascontiguousarray(frame_bgr)
            return frame_bgr[None, ...]
        resized = cv2.resize(frame_bgr, (self.img_w, self.img_h), interpolation=cv2.INTER_LINEAR)
        return resized[None, ...]

    def _decode_outputs(self, boxes_raw: np.ndarray, logits_raw: np.ndarray) -> list:
        """
        boxes_raw  : [1, N, 4] in pixels on (img_w, img_h)
        logits_raw : [1, N, 1] raw person logits
        Returns list of [nx1, ny1, nx2, ny2, conf] normalized to [0, 1].
        """
        logits = logits_raw[0, :, 0]
        mask = logits >= self.logit_thresh
        if not np.any(mask):
            return []

        b = boxes_raw[0][mask]
        l = logits[mask].astype(np.float32)
        scores = 1.0 / (1.0 + np.exp(-np.clip(l, -20.0, 20.0)))

        if scores.size > 400:
            top = np.argpartition(-scores, 400)[:400]
            b = b[top]
            scores = scores[top]

        b = b.copy()
        b[:, 0] = np.clip(b[:, 0], 0.0, float(self.img_w))
        b[:, 1] = np.clip(b[:, 1], 0.0, float(self.img_h))
        b[:, 2] = np.clip(b[:, 2], 0.0, float(self.img_w))
        b[:, 3] = np.clip(b[:, 3], 0.0, float(self.img_h))

        keep = _nms_numpy(b, scores, iou_thresh=self.iou_thresh, max_det=self.max_det)
        if keep.size == 0:
            return []

        bk = b[keep]
        sk = scores[keep]
        valid_wh = ((bk[:, 2] - bk[:, 0]) >= 2.0) & ((bk[:, 3] - bk[:, 1]) >= 4.0)
        bk = bk[valid_wh]
        sk = sk[valid_wh]
        if bk.shape[0] == 0:
            return []

        norm = np.empty((bk.shape[0], 5), dtype=np.float64)
        norm[:, 0] = np.round(bk[:, 0] * self.inv_w, 4)
        norm[:, 1] = np.round(bk[:, 1] * self.inv_h, 4)
        norm[:, 2] = np.round(bk[:, 2] * self.inv_w, 4)
        norm[:, 3] = np.round(bk[:, 3] * self.inv_h, 4)
        norm[:, 4] = np.round(sk, 3)
        return norm.tolist()

    def detect(self, frame_bgr: np.ndarray) -> list:
        inp = self.preprocess_u8(frame_bgr)
        self._sync_req.infer({0: inp})
        boxes_raw = self._sync_req.get_output_tensor(0).data
        logits_raw = self._sync_req.get_output_tensor(1).data
        return self._decode_outputs(boxes_raw, logits_raw)

    def start_queue_consumers(self, q_in: queue.Queue, results_map: dict, err_holder: list = None, stats: dict = None):
        """
        Spawns work-stealing consumer threads across GPU + NPU pulling `(fidx, inp_u8)` from `q_in`.
        Returns `(threads, n_sentinels_needed)`.
        """
        threads = []

        def _make_worker(comp_model, n_req):
            iq = ov.AsyncInferQueue(comp_model, n_req)

            def _on_done(req, fidx):
                boxes_raw = req.get_output_tensor(0).data
                logits_raw = req.get_output_tensor(1).data
                results_map[fidx] = self._decode_outputs(boxes_raw, logits_raw)
                if stats is not None:
                    stats["done"][fidx] = time.perf_counter()

            iq.set_callback(_on_done)

            def _run():
                try:
                    while True:
                        item = q_in.get()
                        if item is None:
                            break
                        fidx, inp = item
                        if stats is not None:
                            stats["submit"][fidx] = time.perf_counter()
                        iq.start_async({0: inp}, userdata=fidx)
                    iq.wait_all()
                except Exception as e:
                    if err_holder is not None and err_holder[0] is None:
                        err_holder[0] = e

            t = threading.Thread(target=_run, daemon=True)
            t.start()
            return t

        for _, comp_model, n_req in self.engines:
            threads.append(_make_worker(comp_model, n_req))
        return threads, len(threads)

    def detect_video_async(self, video_path: str, n_ireq: int = 6) -> list:
        """Standalone high-speed single-pass video detection across GPU + NPU."""
        results_map = {}
        err_holder = [None]
        frame_q = queue.Queue(maxsize=24)
        workers, n_sentinels = self.start_queue_consumers(frame_q, results_map, err_holder)

        total = 0
        try:
            for idx, _t, frame_bgr in iter_video_frames_single_pass(video_path, max_w=self.img_w, max_h=self.img_h):
                frame_q.put((idx, self.preprocess_u8(frame_bgr)))
                total += 1
        finally:
            for _ in range(n_sentinels):
                frame_q.put(None)
            for t in workers:
                t.join()

        if err_holder[0] is not None:
            raise err_holder[0]

        return [results_map.get(i, []) for i in range(total)]
