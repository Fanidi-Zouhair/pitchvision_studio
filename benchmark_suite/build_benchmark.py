"""
PitchVision Studio — Benchmark Suite Builder
============================================
Builds a comprehensive multi-tier benchmark suite from C:\\Users\\hp\\Videos\\benchmark:
  1. clips_short/  : 6 short clips (9–18s) covering 720p60 Broadcast, Veo Wide, Botola 1080p, CAF 1080p, Tactical Cam.
  2. clips_lowres/ : 3 low-quality / low-bitrate compressed versions (360p/480p CRF 34-35) paired with clips_short/.
  3. clips_long/   : 3 long continuous multi-shot clips (60s each) for sustained FPS & scene-cut stability tests.
  4. frames_gt/    : ~180 diverse frames auto-labeled with PnLCalib Teacher (ov_gpu) into 33-pt YOLO-Pose GT + previews.
  5. clips_gt/     : Per-clip sampled frame GT JSONs (from PnLCalib) so full video pipelines can be scored against GT.

Usage:
  C:\\Users\\hp\\Documents\\model_ai\\venv\\Scripts\\python.exe benchmark_suite\\build_benchmark.py
"""

import os
import sys
import json
import time
import glob
import argparse
import subprocess
import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_HUB_DIR = os.path.join(PROJECT_ROOT, "dataset_hub")
sys.path.insert(0, DATASET_HUB_DIR)

from auto_label_pnlcalib_teacher import (
    ensure_pnlcalib_installed,
    PnLCalibTeacher,
    is_tactical_pitch_frame,
    format_yolo_pose_33_line,
    render_preview,
)


def find_source_videos(src_dir: str) -> dict:
    files = sorted(glob.glob(os.path.join(src_dir, "*.mp4")))
    mapping = {}
    for p in files:
        name = os.path.basename(p)
        low = name.lower()
        if "2129326010738896896" in name:
            mapping["fcb1"] = p
        elif "2129328669113954305" in name:
            mapping["fcb2"] = p
        elif "veo" in low:
            mapping["veo"] = p
        elif "inter vs arsenal" in low or "fdyknggfw_a" in low:
            mapping["tactical"] = p
        elif "1aoyx15kxms" in low or "أغوستو" in name:
            mapping["caf_raja"] = p
        elif "smrvrxsjsxe" in low or "حسنية" in name:
            mapping["botola_husa"] = p
    return mapping


def run_ffmpeg(cmd: list, desc: str):
    print(f"  [FFMPEG] {desc}...")
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)


def build_clips(src_map: dict, out_root: str, force: bool = False):
    short_dir = os.path.join(out_root, "clips_short")
    low_dir = os.path.join(out_root, "clips_lowres")
    long_dir = os.path.join(out_root, "clips_long")
    for d in (short_dir, low_dir, long_dir):
        os.makedirs(d, exist_ok=True)

    # 1. Short clips (exact frame-clean segments)
    short_specs = [
        ("fcb1",        "short_fcb1_720p60.mp4",               0,   None, None),
        ("fcb2",        "short_fcb2_720p60.mp4",               0,   None, None),
        ("veo",         "short_veo_1080p.mp4",                 0,   None, None),
        ("botola_husa", "short_botola_husa_1080p.mp4",         45,  15,   "23.976"),
        ("caf_raja",    "short_caf_raja_1080p.mp4",            60,  15,   "25"),
        ("tactical",    "short_tactical_inter_arsenal_720p.mp4", 90, 15,  "25"),
    ]
    for key, out_name, start_s, dur_s, _ in short_specs:
        if key not in src_map:
            continue
        dst = os.path.join(short_dir, out_name)
        if os.path.exists(dst) and not force:
            print(f"  [SKIP] {out_name} already exists")
            continue
        if dur_s is None:
            run_ffmpeg(["ffmpeg", "-y", "-i", src_map[key], "-c", "copy", "-an", dst], f"Copy {out_name}")
        else:
            run_ffmpeg(
                ["ffmpeg", "-y", "-ss", str(start_s), "-i", src_map[key], "-t", str(dur_s),
                 "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-an", dst],
                f"Cut {out_name} ({dur_s}s)"
            )

    # 2. Low-res / heavy broadcast compression stress clips (same frame count/timing as short clips!)
    lowres_specs = [
        ("short_fcb1_720p60.mp4",        "lowres_fcb1_360p_crf35.mp4",         "640:360",  "35"),
        ("short_botola_husa_1080p.mp4",  "lowres_botola_husa_480p_crf34.mp4",  "854:480",  "34"),
        ("short_caf_raja_1080p.mp4",     "lowres_caf_raja_360p_crf35.mp4",     "640:360",  "35"),
    ]
    for src_short, out_low, scale_str, crf in lowres_specs:
        src_p = os.path.join(short_dir, src_short)
        dst = os.path.join(low_dir, out_low)
        if not os.path.exists(src_p):
            continue
        if os.path.exists(dst) and not force:
            print(f"  [SKIP] {out_low} already exists")
            continue
        run_ffmpeg(
            ["ffmpeg", "-y", "-i", src_p, "-vf", f"scale={scale_str}",
             "-c:v", "libx264", "-preset", "fast", "-crf", crf, "-an", dst],
            f"Compress {out_low} ({scale_str}, CRF={crf})"
        )

    # 3. Long 60s continuous multi-shot clips
    long_specs = [
        ("botola_husa", "long_botola_husa_60s.mp4",           45,  60),
        ("caf_raja",    "long_caf_raja_60s.mp4",              60,  60),
        ("tactical",    "long_tactical_inter_arsenal_60s.mp4", 90, 60),
    ]
    for key, out_name, start_s, dur_s in long_specs:
        if key not in src_map:
            continue
        dst = os.path.join(long_dir, out_name)
        if os.path.exists(dst) and not force:
            print(f"  [SKIP] {out_name} already exists")
            continue
        run_ffmpeg(
            ["ffmpeg", "-y", "-ss", str(start_s), "-i", src_map[key], "-t", str(dur_s),
             "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-an", dst],
            f"Cut {out_name} ({dur_s}s)"
        )


def extract_pnlcalib_gt(src_map: dict, out_root: str, teacher: PnLCalibTeacher, frames_per_video: int = 35):
    """
    1. Extracts diverse labeled frames from all 6 source videos into frames_gt/ (images/ + labels/ + preview/).
    2. Samples frames inside every clip in clips_short/ and writes clips_gt/<clip>_gt.json for video GT evaluation.
    """
    frames_dir = os.path.join(out_root, "frames_gt")
    img_dir = os.path.join(frames_dir, "images")
    lbl_dir = os.path.join(frames_dir, "labels")
    prv_dir = os.path.join(frames_dir, "preview")
    clips_gt_dir = os.path.join(out_root, "clips_gt")
    for d in (img_dir, lbl_dir, prv_dir, clips_gt_dir):
        os.makedirs(d, exist_ok=True)

    # Part A: Static Frames GT across all 6 source videos
    print("\n" + "=" * 85)
    print(f"  EXTRACTING STATIC FRAMES GT WITH PNLCALIB ({frames_per_video} candidates / video)")
    print("=" * 85)

    total_saved = 0
    for key, vpath in src_map.items():
        cap = cv2.VideoCapture(vpath)
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_f <= 0:
            cap.release()
            continue

        # Sample evenly across 5%..95% of video
        s_idx = int(total_f * 0.05)
        e_idx = max(s_idx + 1, int(total_f * 0.95))
        cand_indices = np.linspace(s_idx, e_idx - 1, frames_per_video, dtype=int)

        saved_v = 0
        for fidx in cand_indices:
            stem = f"bench_{key}_f{fidx:06d}"
            img_p = os.path.join(img_dir, f"{stem}.jpg")
            lbl_p = os.path.join(lbl_dir, f"{stem}.txt")
            if os.path.exists(img_p) and os.path.exists(lbl_p):
                saved_v += 1
                total_saved += 1
                continue

            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fidx))
            ret, frame = cap.read()
            if not ret or not is_tactical_pitch_frame(frame):
                continue

            h, w = frame.shape[:2]
            P, _, _ = teacher.calibrate_frame(frame)
            if P is None:
                continue
            kpts_33 = teacher.project_fifa_33_keypoints(P, w, h)
            if len(kpts_33) < 6:
                continue

            cv2.imwrite(img_p, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            with open(lbl_p, "w", encoding="utf-8") as lf:
                lf.write(format_yolo_pose_33_line(kpts_33) + "\n")
            prv_img = render_preview(frame, P, kpts_33, f"{key} f{fidx}")
            cv2.imwrite(os.path.join(prv_dir, f"{stem}_preview.jpg"), prv_img)
            saved_v += 1
            total_saved += 1

        cap.release()
        print(f"  [{key:12s}] Saved {saved_v} GT frames")

    print(f"  -> Total Static Benchmark GT Frames: {total_saved}")

    # Part B: Per-Clip Video GT (sampled every ~0.5s inside each short clip)
    print("\n" + "=" * 85)
    print("  EXTRACTING PER-CLIP VIDEO GT (clips_gt/)")
    print("=" * 85)

    short_dir = os.path.join(out_root, "clips_short")
    for clip_name in sorted(os.listdir(short_dir)):
        if not clip_name.endswith(".mp4"):
            continue
        clip_stem = os.path.splitext(clip_name)[0]
        gt_json_p = os.path.join(clips_gt_dir, f"{clip_stem}_gt.json")
        if os.path.exists(gt_json_p):
            print(f"  [SKIP] {clip_stem}_gt.json already exists")
            continue

        cap = cv2.VideoCapture(os.path.join(short_dir, clip_name))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        step = max(1, int(round(fps * 0.5)))  # 2 GT frames per second

        gt_frames = {}
        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            idx += 1
            if (idx - 1) % step != 0:
                continue
            if not is_tactical_pitch_frame(frame):
                continue
            P, _, _ = teacher.calibrate_frame(frame)
            if P is None:
                continue
            kpts_33 = teacher.project_fifa_33_keypoints(P, w, h)
            if len(kpts_33) >= 6:
                gt_frames[str(idx)] = {str(k): [round(x, 5), round(y, 5)] for k, (x, y) in kpts_33.items()}
        cap.release()

        with open(gt_json_p, "w", encoding="utf-8") as f:
            json.dump({"video": clip_name, "fps": fps, "total_frames": n_f, "frames": gt_frames}, f, indent=2)
        print(f"  [{clip_stem:38s}] Labeled {len(gt_frames)} GT frames")


def main():
    parser = argparse.ArgumentParser(description="Build PitchVision Multi-Tier Benchmark Suite with PnLCalib GT")
    parser.add_argument("--src-dir", type=str, default=r"C:\Users\hp\Videos\benchmark")
    parser.add_argument("--out-dir", type=str, default=os.path.join(PROJECT_ROOT, "benchmark_suite"))
    parser.add_argument("--frames-per-video", type=int, default=35)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--force-clips", action="store_true")
    args = parser.parse_args()

    src_map = find_source_videos(args.src_dir)
    print(f"Found {len(src_map)} benchmark source videos: {list(src_map.keys())}")
    os.makedirs(args.out_dir, exist_ok=True)

    # 1. Build video clips (short, lowres, long)
    build_clips(src_map, args.out_dir, force=args.force_clips)

    # 2. Setup PnLCalib Teacher (uses cached OpenVINO Intel GPU!)
    teacher_dir = os.path.join(DATASET_HUB_DIR, "PnLCalib_teacher")
    kp_w, line_w = ensure_pnlcalib_installed(teacher_dir)
    teacher = PnLCalibTeacher(teacher_dir, kp_w, line_w, device=args.device, pnl_refine=True)

    # 3. Extract static frames GT + per-clip GT
    extract_pnlcalib_gt(src_map, args.out_dir, teacher, frames_per_video=args.frames_per_video)
    print("\n✅ Benchmark Suite ready in:", args.out_dir)


if __name__ == "__main__":
    main()
