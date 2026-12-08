"""
PitchVision Studio — Comprehensive Multi-Model Benchmark Runner
===============================================================
Evaluates all available models (A, B, C, D, E, F1, F2, F3, Ensembles) on:
  1. Static Frames GT (benchmark_suite/frames_gt/): Mean px @ 1080p, Median px, PCK@5, PCK@10, VisF1.
  2. Short Clips HD vs Low-Res (clips_short/ & clips_lowres/): Radar OK%, Reproj px, GT Mean px, Jitter, FPS.
  3. Long Clips (clips_long/): Sustained throughput FPS, Radar OK%, stability.

Usage:
  C:\\Users\\hp\\Documents\\model_ai\\venv\\Scripts\\python.exe benchmark_suite\\run_benchmark.py
  C:\\Users\\hp\\Documents\\model_ai\\venv\\Scripts\\python.exe benchmark_suite\\run_benchmark.py --models model_E model_F1 model_F2 ensemble_F
"""

import os
import gc
import sys
import json
import time
import math
import argparse
import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND_DIR = os.path.join(PROJECT_ROOT, "backend")
sys.path.insert(0, BACKEND_DIR)

from main import MODEL_REGISTRY, get_available_models, compute_temporal_jitter_px
from config import MODELS_DIR, OV_DEVICE
from engine.pitch_detector import PitchPoseDetectorOV, EnsemblePitchDetectorOV
from engine.pipeline import MatchAnalysisPipeline


def load_yolo_pose_33(lbl_path: str) -> dict:
    parts = open(lbl_path, "r", encoding="utf-8").read().strip().split()
    gt = {}
    if len(parts) >= 5 + 33 * 3:
        vals = parts[5:]
        for kid in range(1, 34):
            idx = (kid - 1) * 3
            x, y, v = float(vals[idx]), float(vals[idx + 1]), int(float(vals[idx + 2]))
            if v > 0 and (x > 0.0 or y > 0.0):
                gt[kid] = (x, y)
    return gt


def eval_static_frames(detector, frames_gt_dir: str) -> dict:
    img_dir = os.path.join(frames_gt_dir, "images")
    lbl_dir = os.path.join(frames_gt_dir, "labels")
    imgs = sorted([f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".png"))])

    px_errs = []
    tp, fp, fn = 0, 0, 0
    gt_keypoints = 0
    is_legacy39 = (detector.num_kpts == 39)

    for fn_img in imgs:
        stem = os.path.splitext(fn_img)[0]
        lbl_p = os.path.join(lbl_dir, f"{stem}.txt")
        if not os.path.exists(lbl_p):
            continue
        frame = cv2.imread(os.path.join(img_dir, fn_img))
        h, w = frame.shape[:2]
        detector.prev_kpts = None
        preds = detector.detect(frame)

        gt = load_yolo_pose_33(lbl_p)
        if is_legacy39:
            from main import NATIVE33_TO_LEGACY39
            gt = {NATIVE33_TO_LEGACY39[k]: v for k, v in gt.items() if k in NATIVE33_TO_LEGACY39}

        gt_ids = set(gt.keys())
        pred_ids = set(preds.keys())
        gt_keypoints += len(gt_ids)
        tp += len(gt_ids & pred_ids)
        fp += len(pred_ids - gt_ids)
        fn += len(gt_ids - pred_ids)

        for kid, (gx, gy) in gt.items():
            if kid in preds:
                px, py, _ = preds[kid]
                err = math.hypot((px / w - gx) * 1920.0, (py / h - gy) * 1080.0)
                px_errs.append(err)

    errs = np.array(px_errs if px_errs else [999.0], dtype=np.float32)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-8, prec + rec)
    return {
        "frames_n": len(imgs),
        "gt_keypoints": gt_keypoints,
        "matched_gt_keypoints": tp,
        "gt_coverage_pct": round(100.0 * tp / max(1, gt_keypoints), 1),
        "mean_px_1080": round(float(np.mean(errs)), 2),
        "median_px_1080": round(float(np.median(errs)), 2),
        "pck5": round(float(np.mean(errs <= 5.0) * 100.0), 1),
        "pck10": round(float(np.mean(errs <= 10.0) * 100.0), 1),
        "pck5_gt": round(100.0 * sum(err <= 5.0 for err in px_errs) / max(1, gt_keypoints), 1),
        "pck10_gt": round(100.0 * sum(err <= 10.0 for err in px_errs) / max(1, gt_keypoints), 1),
        "vis_f1": round(float(f1 * 100.0), 1),
    }


def eval_video_folder(pipeline: MatchAnalysisPipeline, video_dir: str, clips_gt_dir: str, tmp_json: str) -> dict:
    if not os.path.exists(video_dir):
        return {}
    vids = sorted([f for f in os.listdir(video_dir) if f.endswith(".mp4")])
    per_video = {}
    all_fps, all_ok, all_rep, all_jit, all_gt_err = [], [], [], [], []

    for vname in vids:
        vpath = os.path.join(video_dir, vname)
        res = pipeline.analyze_video(vpath, tmp_json)
        tl = res["timeline"]
        n = max(1, len(tl))
        ok_pct = 100.0 * sum(1 for f in tl if f["radar_status"] == "OK") / n
        reps = [f["reproj_px"] for f in tl if f["reproj_px"] > 0]
        avg_rep = float(np.mean(reps)) if reps else 0.0
        jit = compute_temporal_jitter_px(tl)

        # Match to GT JSON (handle lowres -> short pairing)
        stem = os.path.splitext(vname)[0]
        gt_stem = stem.replace("lowres_fcb1_360p_crf35", "short_fcb1_720p60")
        gt_stem = gt_stem.replace("lowres_botola_husa_480p_crf34", "short_botola_husa_1080p")
        gt_stem = gt_stem.replace("lowres_caf_raja_360p_crf35", "short_caf_raja_1080p")
        gt_path = os.path.join(clips_gt_dir, f"{gt_stem}_gt.json")

        gt_err = None
        gt_keypoints = 0
        matched_gt_keypoints = 0
        if os.path.exists(gt_path):
            gt_data = json.load(open(gt_path, encoding="utf-8"))
            tl_map = {int(f["frame"]): f for f in tl}
            errs = []
            for f_str, pts in gt_data.get("frames", {}).items():
                gt_keypoints += len(pts)
                fd = tl_map.get(int(f_str))
                if not fd:
                    continue
                pmap = {int(it[0]): (it[1], it[2]) for it in fd["kpts_img"]}
                for ks, (gx, gy) in pts.items():
                    kid = int(ks)
                    if res.get("schema") == "legacy39":
                        from main import NATIVE33_TO_LEGACY39
                        mapped_kid = NATIVE33_TO_LEGACY39.get(kid)
                        if mapped_kid is None:
                            continue
                        kid = mapped_kid
                    if kid in pmap:
                        matched_gt_keypoints += 1
                        errs.append(math.hypot((pmap[kid][0] - gx) * 1920.0, (pmap[kid][1] - gy) * 1080.0))
            if errs:
                gt_err = round(float(np.mean(errs)), 2)
                all_gt_err.append(gt_err)
            gt_hits_10 = sum(err <= 10.0 for err in errs)
            gt_pck10 = round(100.0 * gt_hits_10 / max(1, gt_keypoints), 1)
            gt_coverage = round(100.0 * matched_gt_keypoints / max(1, gt_keypoints), 1)
        else:
            gt_pck10 = None
            gt_coverage = None

        per_video[vname] = {
            "fps": res["avg_fps"],
            "ok_pct": round(ok_pct, 1),
            "reproj_px": round(avg_rep, 2),
            "jitter_px": jit,
            "gt_mean_px": gt_err,
            "gt_keypoints": gt_keypoints,
            "matched_gt_keypoints": matched_gt_keypoints,
            "gt_coverage_pct": gt_coverage,
            "pck10_gt": gt_pck10,
        }
        all_fps.append(res["avg_fps"])
        all_ok.append(ok_pct)
        all_rep.append(avg_rep)
        all_jit.append(jit)

    return {
        "avg_fps": round(float(np.mean(all_fps)), 1) if all_fps else 0.0,
        "avg_ok_pct": round(float(np.mean(all_ok)), 1) if all_ok else 0.0,
        "avg_reproj_px": round(float(np.mean(all_rep)), 2) if all_rep else 0.0,
        "avg_jitter_px": round(float(np.mean(all_jit)), 2) if all_jit else 0.0,
        "avg_gt_mean_px": round(float(np.mean(all_gt_err)), 2) if all_gt_err else None,
        "avg_gt_coverage_pct": round(
            float(np.mean([v["gt_coverage_pct"] for v in per_video.values() if v["gt_coverage_pct"] is not None])), 1
        ) if any(v["gt_coverage_pct"] is not None for v in per_video.values()) else None,
        "avg_pck10_gt": round(
            float(np.mean([v["pck10_gt"] for v in per_video.values() if v["pck10_gt"] is not None])), 1
        ) if any(v["pck10_gt"] is not None for v in per_video.values()) else None,
        "videos": per_video,
    }


def main():
    parser = argparse.ArgumentParser(description="Run PitchVision Multi-Model Benchmark Suite")
    parser.add_argument("--suite-dir", type=str, default=os.path.join(PROJECT_ROOT, "benchmark_suite"))
    parser.add_argument("--models", nargs="*", default=[], help="Specific model IDs (empty = all available)")
    parser.add_argument("--skip-long", action="store_true", help="Skip 60s long clips for faster benchmarking")
    parser.add_argument("--static-only", action="store_true", help="Evaluate static labeled frames only")
    parser.add_argument("--output", type=str, default=None, help="Results JSON path (default: <suite-dir>/benchmark_results.json)")
    args = parser.parse_args()

    avail = get_available_models()
    if args.models:
        available_ids = {m["id"] for m in avail}
        unknown = set(args.models) - available_ids
        if unknown:
            parser.error(f"Unknown or unavailable model IDs: {', '.join(sorted(unknown))}")
        avail = [m for m in avail if m["id"] in args.models]
    if not avail:
        parser.error("No available models to benchmark")

    print("=" * 100)
    print(f"  PITCHVISION STUDIO — MULTI-MODEL BENCHMARK ({len(avail)} models)")
    print(f"  Suite Dir: {args.suite_dir}")
    print("=" * 100)

    tmp_json = os.path.join(args.suite_dir, "_tmp_analysis.json")
    all_results = []

    for m in avail:
        mid = m["id"]
        meta = MODEL_REGISTRY[mid]
        print(f"\n>>> Benchmarking [{mid}] — {m['label']}...")
        if "ensemble" in meta:
            present = [(os.path.join(MODELS_DIR, fn), w) for fn, w in meta["ensemble"] if os.path.exists(os.path.join(MODELS_DIR, fn))]
            pipe = MatchAnalysisPipeline(present, device=OV_DEVICE)
        else:
            pipe = MatchAnalysisPipeline(os.path.join(MODELS_DIR, meta["file"]), device=OV_DEVICE)

        st_res = eval_static_frames(pipe.pitch_detector, os.path.join(args.suite_dir, "frames_gt"))
        short_res = {} if args.static_only else eval_video_folder(
            pipe, os.path.join(args.suite_dir, "clips_short"), os.path.join(args.suite_dir, "clips_gt"), tmp_json
        )
        low_res = {} if args.static_only else eval_video_folder(
            pipe, os.path.join(args.suite_dir, "clips_lowres"), os.path.join(args.suite_dir, "clips_gt"), tmp_json
        )
        long_res = {} if args.static_only or args.skip_long else eval_video_folder(
            pipe, os.path.join(args.suite_dir, "clips_long"), os.path.join(args.suite_dir, "clips_gt"), tmp_json
        )

        row = {
            "model_id": mid,
            "label": m["label"],
            "frames_gt": st_res,
            "clips_short": short_res,
            "clips_lowres": low_res,
            "clips_long": long_res,
        }
        all_results.append(row)
        frame_summary = (
            f"Frames: matchedErr={st_res['mean_px_1080']:.2f}px "
            f"(Med {st_res['median_px_1080']:.2f}px, PCK@10={st_res['pck10_gt']}%, "
            f"coverage={st_res['gt_coverage_pct']}%, F1={st_res['vis_f1']}%)"
        )
        if args.static_only:
            print(f"    {frame_summary}")
        else:
            print(
                f"    {frame_summary} | "
                f"Short: {short_res.get('avg_fps')} FPS, OK={short_res.get('avg_ok_pct')}%, GT={short_res.get('avg_gt_mean_px')}px | "
                f"LowRes: OK={low_res.get('avg_ok_pct')}%, GT={low_res.get('avg_gt_mean_px')}px"
            )
        del pipe
        gc.collect()

    if os.path.exists(tmp_json):
        os.remove(tmp_json)

    all_results.sort(key=lambda r: r["frames_gt"]["pck10_gt"], reverse=True)
    out_path = args.output or os.path.join(args.suite_dir, "benchmark_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 100)
    print("  🏆 BENCHMARK LEADERBOARD (Sorted by Static Frames GT PCK@10, misses included)")
    print("=" * 100)
    for i, r in enumerate(all_results, 1):
        fg = r["frames_gt"]
        if args.static_only:
            print(
                f"  #{i} {r['model_id']:14s} | "
                f"PCK10={fg['pck10_gt']:5.1f}% cov={fg['gt_coverage_pct']:5.1f}% | "
                f"matchedErr={fg['mean_px_1080']:6.2f}px Med={fg['median_px_1080']:5.2f}px"
            )
            continue
        cs = r["clips_short"]
        cl = r["clips_lowres"]
        print(
            f"  #{i} {r['model_id']:14s} | "
            f"PCK10={fg['pck10_gt']:4.1f}% cov={fg['gt_coverage_pct']:4.1f}% "
            f"matchedErr={fg['mean_px_1080']:5.2f}px | "
            f"ShortFPS={cs.get('avg_fps',0):5.1f} OK={cs.get('avg_ok_pct',0):5.1f}% | "
            f"LowResErr={str(cl.get('avg_gt_mean_px','-')):5s}px | Jit={cs.get('avg_jitter_px',0):4.2f}px"
        )
    print("=" * 100)
    print("Saved full report to:", out_path)


if __name__ == "__main__":
    main()
