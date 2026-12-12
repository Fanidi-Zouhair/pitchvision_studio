"""
PitchVision Studio — Prepare Clean Person-Only Labels ZIP for PVDet-A Training
==============================================================================
Reads raw dual-class labels from `dataset_hub_players/data/labels/` (0=ball, 1=person),
removes noisy ball labels (class 0), remaps person (1 -> 0), validates every bounding box,
and packages a lightweight ~2 MB ZIP (`pvdet_player_labels_5k.zip`) ready for Google Drive.

Since all 5,193 image filenames match `pitchvision_dataset_5k.zip` 1-to-1, you do NOT need
to re-upload 1.5 GB of images to Google Drive if `pitchvision_dataset_5k.zip` is already there!
"""

import os
import glob
import zipfile
import argparse
from collections import defaultdict


def main():
    parser = argparse.ArgumentParser(description="Clean person-only labels and build Drive ZIP")
    parser.add_argument("--src-labels", type=str, default="dataset_hub_players/data/labels")
    parser.add_argument("--src-images", type=str, default="dataset_hub_players/data/images")
    parser.add_argument("--out-dir", type=str, default="dataset_hub_players/labels_person_only")
    parser.add_argument("--out-zip", type=str, default="dataset_hub_players/pvdet_player_labels_5k.zip")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    lbl_files = sorted(glob.glob(os.path.join(args.src_labels, "*.txt")))
    if not lbl_files:
        raise FileNotFoundError(f"No label files found in {args.src_labels}")

    total_files = 0
    empty_files = 0
    total_persons = 0
    dropped_balls = 0
    dropped_invalid = 0
    min_w, max_w = 1.0, 0.0
    min_h, max_h = 1.0, 0.0
    by_match = defaultdict(int)

    with zipfile.ZipFile(args.out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for lp in lbl_files:
            fname = os.path.basename(lp)
            stem = os.path.splitext(fname)[0]
            match_pref = stem.rsplit("_f", 1)[0] if "_f" in stem else stem
            by_match[match_pref] += 1

            clean_lines = []
            with open(lp, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cls_id = int(float(parts[0]))
                    if cls_id == 0:
                        dropped_balls += 1
                        continue
                    if cls_id != 1:
                        dropped_invalid += 1
                        continue

                    cx, cy, bw, bh = map(float, parts[1:5])
                    # Sanity bounds for broadcast football players
                    if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
                        dropped_invalid += 1
                        continue
                    if not (0.003 <= bw <= 0.55 and 0.008 <= bh <= 0.85):
                        dropped_invalid += 1
                        continue

                    # Clip corners safely inside [0, 1] and recompute clean cx, cy, bw, bh
                    x1 = max(0.0, cx - 0.5 * bw)
                    y1 = max(0.0, cy - 0.5 * bh)
                    x2 = min(1.0, cx + 0.5 * bw)
                    y2 = min(1.0, cy + 0.5 * bh)
                    bw_c = x2 - x1
                    bh_c = y2 - y1
                    if bw_c < 0.003 or bh_c < 0.008:
                        dropped_invalid += 1
                        continue
                    cx_c = 0.5 * (x1 + x2)
                    cy_c = 0.5 * (y1 + y2)

                    min_w = min(min_w, bw_c)
                    max_w = max(max_w, bw_c)
                    min_h = min(min_h, bh_c)
                    max_h = max(max_h, bh_c)

                    # Remap person: class 1 -> class 0
                    clean_lines.append(f"0 {cx_c:.6f} {cy_c:.6f} {bw_c:.6f} {bh_c:.6f}")

            content = "\n".join(clean_lines) + ("\n" if clean_lines else "")
            out_path = os.path.join(args.out_dir, fname)
            with open(out_path, "w", encoding="utf-8") as out_f:
                out_f.write(content)

            # Store inside ZIP under labels_players/<fname>
            zf.writestr(f"labels_players/{fname}", content)

            total_files += 1
            total_persons += len(clean_lines)
            if not clean_lines:
                empty_files += 1

    zip_mb = os.path.getsize(args.out_zip) / (1024 * 1024)
    print("=" * 72)
    print("PVDet-A Person-Only Labels Prepared Successfully!")
    print("=" * 72)
    print(f"  Total label files     : {total_files}")
    print(f"  Unique matches        : {len(by_match)}")
    print(f"  Total clean persons   : {total_persons:,} (avg {total_persons / max(total_files, 1):.2f}/img)")
    print(f"  Empty label files     : {empty_files}")
    print(f"  Removed ball labels   : {dropped_balls:,}")
    print(f"  Removed invalid boxes : {dropped_invalid:,}")
    print(f"  Box width  range (rel): [{min_w:.4f}, {max_w:.4f}]")
    print(f"  Box height range (rel): [{min_h:.4f}, {max_h:.4f}]")
    print(f"  Clean labels dir      : {os.path.abspath(args.out_dir)}")
    print(f"  Google Drive ZIP      : {os.path.abspath(args.out_zip)} ({zip_mb:.2f} MB)")
    print("=" * 72)


if __name__ == "__main__":
    main()
