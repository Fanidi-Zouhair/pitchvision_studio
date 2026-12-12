"""
PitchVision Studio — Phase 2 Dual-Teacher Auto-Labeler (Players + Ball)
=======================================================================
Uses TWO specialized open-source HuggingFace teacher models:
  1. Player/Person Specialist : mobadam/football-player-detection (merges player+gk+ref -> class 1: person)
  2. Ball Specialist          : ouss100/football-player-detection-yolo8 (1280px + 2x2 tile fallback -> class 0: ball)

BONUS — Pitch-Boundary Homography Filter:
  When --pitch-labels-dir is provided (e.g. dataset_hub/data/labels), it solves the exact FIFA 105x68m
  homography per image and automatically rejects off-pitch cameramen, coaches, spectators, and spare balls!

Output format (YOLO Detection):
  - 0 <cx> <cy> <bw> <bh>   (ball)
  - 1 <cx> <cy> <bw> <bh>   (person: player / goalkeeper / referee on pitch)

Usage (Mode 1 — Label existing 5,193 curated images with Homography off-pitch filter):
  C:\\Users\\hp\\Documents\\model_ai\\venv\\Scripts\\python.exe dataset_hub_players\\auto_label_players_teacher.py ^
      --images-dir dataset_hub\\data\\images ^
      --pitch-labels-dir dataset_hub\\data\\labels ^
      --out-dir dataset_hub_players\\data

Usage (Mode 2 — Extract & label frames directly from new videos):
  C:\\Users\\hp\\Documents\\model_ai\\venv\\Scripts\\python.exe dataset_hub_players\\auto_label_players_teacher.py ^
      --videos-dir "C:\\Users\\hp\\Videos\\video_data" ^
      --num-frames 200 ^
      --out-dir dataset_hub_players\\data_videos
"""

import os
import sys
import glob
import time
import shutil
import argparse
import yaml
import cv2
import numpy as np

# Auto-locate existing ultralytics installation if not in active venv
try:
    import ultralytics  # noqa: F401
except ImportError:
    _fallback_sp = os.path.join(
        "C:", os.sep, "Users", "hp", "Documents",
        "Projet fin d'ann\u00e9e", "venv", "Lib", "site-packages"
    )
    if os.path.isdir(_fallback_sp) and _fallback_sp not in sys.path:
        sys.path.append(_fallback_sp)

from ultralytics import YOLO
from huggingface_hub import hf_hub_download

# Exact 33-point FIFA coordinates (105m x 68m) for off-pitch filtering
PITCH_COORDS_33 = {
    1: (0.0, 0.0), 2: (0.0, 13.84), 3: (16.5, 13.84), 4: (16.5, 54.16), 5: (0.0, 54.16), 6: (0.0, 68.0),
    7: (0.0, 43.16), 8: (0.0, 24.84), 9: (5.5, 24.84), 10: (5.5, 43.16),
    11: (52.5, 0.0), 12: (52.5, 24.85), 13: (43.35, 34.0), 14: (52.5, 43.15), 15: (61.65, 34.0), 16: (52.5, 68.0),
    17: (105.0, 68.0), 18: (105.0, 54.16), 19: (88.5, 54.16), 20: (88.5, 13.84), 21: (105.0, 13.84), 22: (105.0, 0.0),
    23: (99.5, 24.84), 24: (105.0, 24.84), 25: (99.5, 43.16), 26: (105.0, 43.16),
    27: (16.5, 26.69), 28: (16.5, 41.31), 29: (88.5, 41.31), 30: (88.5, 26.69),
    31: (20.15, 34.0), 32: (84.85, 34.0), 33: (52.5, 34.0),
}


def solve_pitch_homography_from_label(lbl_path: str, w: int, h: int):
    """Computes H_i2p (image pixels -> FIFA meters) from a 33-point YOLO-Pose label."""
    if not lbl_path or not os.path.exists(lbl_path):
        return None
    try:
        parts = open(lbl_path, "r", encoding="utf-8").read().strip().split()
        if len(parts) < 5 + 33 * 3:
            return None
        vals = parts[5:]
        pts_i, pts_p = [], []
        for kid in range(1, 34):
            idx = (kid - 1) * 3
            x, y, v = float(vals[idx]), float(vals[idx + 1]), int(float(vals[idx + 2]))
            if v > 0 and (x > 0.0 or y > 0.0):
                pts_i.append([x * w, y * h])
                pts_p.append(PITCH_COORDS_33[kid])
        if len(pts_i) < 4:
            return None
        H_i2p, mask = cv2.findHomography(
            np.asarray(pts_i, dtype=np.float32),
            np.asarray(pts_p, dtype=np.float32),
            cv2.RANSAC,
            5.0,
        )
        if H_i2p is None or mask is None or int(mask.sum()) < 4:
            return None
        return H_i2p
    except Exception:
        return None


def is_inside_pitch(pt_xy, H_i2p, margin_m: float = 3.0) -> bool:
    """Returns True if pixel point projects inside [-margin, 105+margin] x [-margin, 68+margin]."""
    if H_i2p is None:
        return True
    p = cv2.perspectiveTransform(np.array([[[pt_xy[0], pt_xy[1]]]], dtype=np.float32), H_i2p)[0, 0]
    if not np.all(np.isfinite(p)):
        return True
    return (-margin_m <= float(p[0]) <= 105.0 + margin_m) and (-margin_m <= float(p[1]) <= 68.0 + margin_m)


class DualPlayersBallTeacher:
    """
    2-Model Teacher:
      - mobadam/football-player-detection : clean on-pitch person boxes (class 1)
      - ouss100/football-player-detection-yolo8 : 1280px + 2x2 tile fallback ball boxes (class 0)
    """

    def __init__(self, person_conf: float = 0.30, ball_conf: float = 0.24, imgsz: int = 1280, use_tile_ball: bool = True):
        print("[TEACHER] Loading Player Specialist (mobadam/football-player-detection)...")
        w_player = hf_hub_download("mobadam/football-player-detection", "player_detector.pt")
        self.m_player = YOLO(w_player)

        print("[TEACHER] Loading Ball Specialist (ouss100/football-player-detection-yolo8)...")
        w_ball = hf_hub_download("ouss100/football-player-detection-yolo8", "best.pt")
        self.m_ball = YOLO(w_ball)

        self.person_conf = person_conf
        self.ball_conf = ball_conf
        self.imgsz = imgsz
        self.use_tile_ball = use_tile_ball

    def detect(self, frame_bgr: np.ndarray, H_i2p=None):
        h, w = frame_bgr.shape[:2]

        # 1. Detect all on-pitch persons (merge player=1, referee=2, goalkeeper=3 -> class 1)
        persons = []
        r_p = self.m_player.predict(
            frame_bgr, imgsz=self.imgsz, conf=self.person_conf, iou=0.45, agnostic_nms=True, verbose=False
        )[0]
        for b in r_p.boxes:
            cid = int(b.cls[0])
            if cid not in (1, 2, 3):
                continue
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            foot_xy = (0.5 * (x1 + x2), y2)
            if not is_inside_pitch(foot_xy, H_i2p, margin_m=3.5):
                continue
            persons.append((x1, y1, x2, y2, float(b.conf[0])))

        # 2. Detect ball (full-frame 1280px + optional 2x2 tile fallback for tiny distant balls)
        balls = []
        r_b = self.m_ball.predict(
            frame_bgr, imgsz=self.imgsz, conf=self.ball_conf, classes=[0], verbose=False
        )[0]
        for b in r_b.boxes:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            bw, bh = x2 - x1, y2 - y1
            if bw >= w * 0.045 or bh >= h * 0.065:
                continue
            if not is_inside_pitch((0.5 * (x1 + x2), 0.5 * (y1 + y2)), H_i2p, margin_m=2.0):
                continue
            balls.append((x1, y1, x2, y2, float(b.conf[0])))

        if not balls and self.use_tile_ball:
            ov = 0.20
            ww, wh = int(w / (2 - ov)), int(h / (2 - ov))
            for y0 in (0, max(0, h - wh)):
                for x0 in (0, max(0, w - ww)):
                    crop = frame_bgr[y0:min(h, y0 + wh), x0:min(w, x0 + ww)]
                    rc = self.m_ball.predict(crop, imgsz=960, conf=self.ball_conf, classes=[0], verbose=False)[0]
                    for b in rc.boxes:
                        bx1, by1, bx2, by2 = b.xyxy[0].tolist()
                        if (bx2 - bx1) >= w * 0.045 or (by2 - by1) >= h * 0.065:
                            continue
                        gx1, gy1, gx2, gy2 = x0 + bx1, y0 + by1, x0 + bx2, y0 + by2
                        if not is_inside_pitch((0.5 * (gx1 + gx2), 0.5 * (gy1 + gy2)), H_i2p, margin_m=2.0):
                            continue
                        balls.append((gx1, gy1, gx2, gy2, float(b.conf[0])))

        # Keep at most 1 highest-confidence ball per frame
        best_ball = []
        if balls:
            balls.sort(key=lambda t: -t[4])
            best_ball = [balls[0]]

        return persons, best_ball


def save_yolo_det_label(lbl_path: str, persons: list, balls: list, w: int, h: int):
    lines = []
    for x1, y1, x2, y2, _ in balls:
        cx = np.clip(0.5 * (x1 + x2) / w, 0.0, 1.0)
        cy = np.clip(0.5 * (y1 + y2) / h, 0.0, 1.0)
        bw = np.clip((x2 - x1) / w, 1e-4, 1.0)
        bh = np.clip((y2 - y1) / h, 1e-4, 1.0)
        lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    for x1, y1, x2, y2, _ in persons:
        cx = np.clip(0.5 * (x1 + x2) / w, 0.0, 1.0)
        cy = np.clip(0.5 * (y1 + y2) / h, 0.0, 1.0)
        bw = np.clip((x2 - x1) / w, 1e-4, 1.0)
        bh = np.clip((y2 - y1) / h, 1e-4, 1.0)
        lines.append(f"1 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    with open(lbl_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))


def save_preview(frame_bgr: np.ndarray, persons: list, balls: list, out_path: str):
    vis = frame_bgr.copy()
    for x1, y1, x2, y2, _ in persons:
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 100), 2)
    for x1, y1, x2, y2, cf in balls:
        cv2.rectangle(vis, (int(x1) - 3, int(y1) - 3), (int(x2) + 3, int(y2) + 3), (0, 255, 255), 3)
        cv2.putText(vis, f"BALL {cf:.2f}", (int(x1), max(18, int(y1) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    cv2.imwrite(out_path, cv2.resize(vis, (960, 540)), [int(cv2.IMWRITE_JPEG_QUALITY), 88])


def main():
    parser = argparse.ArgumentParser(description="Auto-label Players (person) + Ball using Dual HF Teacher Models")
    parser.add_argument("--images-dir", type=str, default="", help="Folder of existing images to label (e.g. dataset_hub/data/images)")
    parser.add_argument("--pitch-labels-dir", type=str, default="", help="Optional 33-pt pitch labels dir for automatic off-pitch homography filtering")
    parser.add_argument("--videos-dir", type=str, default="", help="Alternative: folder of videos to sample & label")
    parser.add_argument("--num-frames", type=int, default=200, help="Frames per video when using --videos-dir")
    parser.add_argument("--out-dir", type=str, default="dataset_hub_players/data", help="Output dataset directory")
    parser.add_argument("--person-conf", type=float, default=0.30)
    parser.add_argument("--ball-conf", type=float, default=0.24)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--no-tile-ball", action="store_true", help="Disable 2x2 tile ball fallback (faster)")
    parser.add_argument("--preview-every", type=int, default=25, help="Save visual preview every N images (0=off)")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit of images to process (for quick tests)")
    parser.add_argument("--force", action="store_true", help="Overwrite existing labels")
    args = parser.parse_args()

    img_out = os.path.join(args.out_dir, "images")
    lbl_out = os.path.join(args.out_dir, "labels")
    prv_out = os.path.join(args.out_dir, "preview")
    for d in (img_out, lbl_out, prv_out):
        os.makedirs(d, exist_ok=True)

    # Write data.yaml
    data_yaml = {
        "path": os.path.abspath(args.out_dir),
        "train": "images",
        "val": "images",
        "nc": 2,
        "names": ["ball", "person"],
    }
    with open(os.path.join(args.out_dir, "data.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)

    teacher = DualPlayersBallTeacher(
        person_conf=args.person_conf,
        ball_conf=args.ball_conf,
        imgsz=args.imgsz,
        use_tile_ball=(not args.no_tile_ball),
    )

    t0 = time.time()
    total_done = 0
    total_persons = 0
    total_balls = 0

    if args.images_dir:
        all_imgs = sorted([f for f in os.listdir(args.images_dir) if f.lower().endswith((".jpg", ".png", ".jpeg"))])
        if args.limit > 0:
            all_imgs = all_imgs[:args.limit]
        print(f"\n🚀 Mode IMAGES: {len(all_imgs)} images | Homography Filter: {'ON' if args.pitch_labels_dir else 'OFF'}")

        for i, fname in enumerate(all_imgs, 1):
            stem = os.path.splitext(fname)[0]
            dst_img = os.path.join(img_out, fname)
            dst_lbl = os.path.join(lbl_out, f"{stem}.txt")
            if os.path.exists(dst_lbl) and os.path.exists(dst_img) and not args.force:
                continue

            src_img = os.path.join(args.images_dir, fname)
            frame = cv2.imread(src_img)
            if frame is None:
                continue
            h, w = frame.shape[:2]

            H_i2p = None
            if args.pitch_labels_dir:
                H_i2p = solve_pitch_homography_from_label(os.path.join(args.pitch_labels_dir, f"{stem}.txt"), w, h)

            persons, balls = teacher.detect(frame, H_i2p=H_i2p)
            shutil.copy2(src_img, dst_img)
            save_yolo_det_label(dst_lbl, persons, balls, w, h)

            total_done += 1
            total_persons += len(persons)
            total_balls += len(balls)

            if args.preview_every > 0 and (total_done == 1 or total_done % args.preview_every == 0):
                save_preview(frame, persons, balls, os.path.join(prv_out, f"{stem}_preview.jpg"))

            if total_done % 20 == 0 or i == len(all_imgs):
                dt = time.time() - t0
                fps = total_done / max(dt, 1e-3)
                ball_pct = 100.0 * total_balls / max(1, total_done)
                print(f"  [{i}/{len(all_imgs)}] done={total_done} | avg_persons={total_persons/max(1,total_done):.1f} | ball_rate={ball_pct:.1f}% | {fps:.2f} img/s")

    elif args.videos_dir:
        vids = []
        for ext in ("*.mp4", "*.webm", "*.mkv", "*.mov", "*.avi"):
            vids.extend(glob.glob(os.path.join(args.videos_dir, ext)))
        vids = sorted(set(vids))
        print(f"\n🚀 Mode VIDEOS: {len(vids)} videos | {args.num_frames} frames/video")

        for vi, vp in enumerate(vids, 1):
            vstem = os.path.splitext(os.path.basename(vp))[0][:40]
            cap = cv2.VideoCapture(vp)
            nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if nf <= 0:
                cap.release()
                continue
            indices = np.linspace(int(nf * 0.03), max(1, int(nf * 0.97) - 1), args.num_frames, dtype=int)
            for fidx in indices:
                if args.limit > 0 and total_done >= args.limit:
                    break
                stem = f"v{vi:02d}_{vstem}_f{fidx:06d}"
                dst_img = os.path.join(img_out, f"{stem}.jpg")
                dst_lbl = os.path.join(lbl_out, f"{stem}.txt")
                if os.path.exists(dst_lbl) and not args.force:
                    continue
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(fidx))
                ret, frame = cap.read()
                if not ret:
                    continue
                h, w = frame.shape[:2]
                persons, balls = teacher.detect(frame, H_i2p=None)
                if len(persons) < 4:
                    continue
                cv2.imwrite(dst_img, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                save_yolo_det_label(dst_lbl, persons, balls, w, h)
                total_done += 1
                total_persons += len(persons)
                total_balls += len(balls)
                if args.preview_every > 0 and (total_done == 1 or total_done % args.preview_every == 0):
                    save_preview(frame, persons, balls, os.path.join(prv_out, f"{stem}_preview.jpg"))
            cap.release()
            print(f"  [{vi}/{len(vids)}] {os.path.basename(vp)} -> total_done={total_done}")
    else:
        raise ValueError("Please pass either --images-dir or --videos-dir")

    dt = time.time() - t0
    print(f"\n✅ Finished! Labeled {total_done} images in {dt:.1f}s | persons={total_persons} | balls={total_balls} ({100.0*total_balls/max(1,total_done):.1f}%)")
    print(f"   Output saved to: {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
