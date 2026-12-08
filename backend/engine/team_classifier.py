"""
PitchVision Studio — Fast CIE-Lab Jersey Team Classifier
=======================================================
Separates detected players into Team A ('A'), Team B ('B'), and distinct
Referee/GK outliers ('REF') using:
  1. Torso-only crop (y: 18%..52%, x: 22%..78%) to avoid grass/shorts/heads.
  2. HSV pitch-green masking so turf pixels never contaminate jersey color.
  3. Perceptually uniform CIE-Lab median features + K-Means++ (k=2) per shot,
     anchored to global video centroids for cross-cut A/B consistency.
  4. Temporal majority-vote smoothing per persistent 2D track ID.
"""

import cv2
import numpy as np


def extract_jersey_lab(frame_bgr: np.ndarray, box: list) -> np.ndarray | None:
    """
    Extracts weighted CIE-Lab [0.65*L, 1.15*a, 1.15*b] torso feature for one box
    [nx1, ny1, nx2, ny2, conf]. Returns None if crop is too small.
    """
    fh, fw = frame_bgr.shape[:2]
    nx1, ny1, nx2, ny2 = box[0], box[1], box[2], box[3]
    bw = nx2 - nx1
    bh = ny2 - ny1
    if bw <= 0.0 or bh <= 0.0:
        return None

    x1 = max(0, int((nx1 + 0.22 * bw) * fw))
    x2 = min(fw, int((nx2 - 0.22 * bw) * fw))
    y1 = max(0, int((ny1 + 0.18 * bh) * fh))
    y2 = min(fh, int((ny1 + 0.52 * bh) * fh))
    if (x2 - x1) < 2 or (y2 - y1) < 2:
        return None

    crop = frame_bgr[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    # Mask out green pitch background (OpenCV Hue 0..179 -> green ~32..92)
    non_grass = ~((h >= 32) & (h <= 92) & (s >= 42) & (v >= 35))
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2Lab)
    if int(non_grass.sum()) >= max(4, int(0.20 * non_grass.size)):
        px = lab[non_grass]
    else:
        px = lab.reshape(-1, 3)

    med = np.median(px, axis=0).astype(np.float32)
    return np.array([med[0] * 0.65, (med[1] - 128.0) * 1.15, (med[2] - 128.0) * 1.15], dtype=np.float32)


def _kmeans2(feats: np.ndarray, init_centers: np.ndarray | None = None, iters: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized 2-cluster K-Means++ in NumPy (<0.5ms for 2,000 samples)."""
    n = len(feats)
    if init_centers is not None and init_centers.shape == (2, 3):
        c0 = init_centers[0].copy()
        c1 = init_centers[1].copy()
    else:
        c0 = np.mean(feats, axis=0)
        d_sq = np.sum((feats - c0) ** 2, axis=1)
        c0 = feats[int(np.argmax(d_sq))].copy()
        d_sq2 = np.sum((feats - c0) ** 2, axis=1)
        c1 = feats[int(np.argmax(d_sq2))].copy()

    labels = np.zeros(n, dtype=np.int32)
    for _ in range(iters):
        d0 = np.sum((feats - c0) ** 2, axis=1)
        d1 = np.sum((feats - c1) ** 2, axis=1)
        new_labels = (d1 < d0).astype(np.int32)
        if np.array_equal(new_labels, labels) and _ > 0:
            break
        labels = new_labels
        m0 = labels == 0
        m1 = ~m0
        if np.any(m0):
            c0 = np.mean(feats[m0], axis=0)
        if np.any(m1):
            c1 = np.mean(feats[m1], axis=0)

    return labels, np.stack([c0, c1], axis=0)


def classify_keyframe_teams(keyframe_players: dict, kf_frames: dict, cuts: list, n_frames: int) -> dict:
    """
    Assigns team label ('A', 'B', or 'REF') to every box in `keyframe_players`.
    Returns `keyframe_teams`: {frame_idx: ['A' | 'B' | 'REF', ...]} matching `keyframe_players`.
    """
    all_items = []  # (frame_idx, box_idx, feat)
    for f_idx, boxes in keyframe_players.items():
        frm = kf_frames.get(f_idx)
        if frm is None or not boxes:
            continue
        for b_idx, box in enumerate(boxes):
            feat = extract_jersey_lab(frm, box)
            if feat is not None:
                all_items.append((f_idx, b_idx, feat))

    keyframe_teams = {f_idx: ["P"] * len(boxes) for f_idx, boxes in keyframe_players.items()}
    if len(all_items) < 4:
        return keyframe_teams

    all_feats = np.stack([it[2] for it in all_items], axis=0)
    _, global_centers = _kmeans2(all_feats, init_centers=None, iters=12)

    # Deterministic ordering so Team A vs Team B is consistent
    if (global_centers[0, 1], global_centers[0, 2], global_centers[0, 0]) > (
        global_centers[1, 1], global_centers[1, 2], global_centers[1, 0]
    ):
        global_centers = global_centers[[1, 0]]

    # Map frame_idx -> shot_id
    frame_to_shot = np.zeros(max(1, n_frames), dtype=np.int32)
    for s_i in range(len(cuts) - 1):
        a, b = max(0, cuts[s_i]), min(n_frames, cuts[s_i + 1])
        frame_to_shot[a:b] = s_i

    shot_buckets = {}
    for idx_it, (f_idx, b_idx, feat) in enumerate(all_items):
        s_id = int(frame_to_shot[min(f_idx, len(frame_to_shot) - 1)])
        shot_buckets.setdefault(s_id, []).append((f_idx, b_idx, feat))

    for s_id, bucket in shot_buckets.items():
        feats = np.stack([it[2] for it in bucket], axis=0)
        if len(feats) >= 12:
            labels, centers = _kmeans2(feats, init_centers=global_centers, iters=8)
            # Ensure shot cluster 0 aligns with global cluster 0 (prevents A/B swap across cuts)
            d_same = float(np.linalg.norm(centers[0] - global_centers[0]) + np.linalg.norm(centers[1] - global_centers[1]))
            d_swap = float(np.linalg.norm(centers[0] - global_centers[1]) + np.linalg.norm(centers[1] - global_centers[0]))
            if d_swap < d_same:
                labels = 1 - labels
                centers = centers[[1, 0]]
        else:
            d0 = np.sum((feats - global_centers[0]) ** 2, axis=1)
            d1 = np.sum((feats - global_centers[1]) ** 2, axis=1)
            labels = (d1 < d0).astype(np.int32)
            centers = global_centers

        # Conservative Referee / GK outlier check (distinct neon/high-contrast kit far from both teams)
        dists = np.linalg.norm(feats - centers[labels], axis=1)
        med_dist = float(np.median(dists)) if len(dists) > 0 else 15.0
        ref_thresh = max(55.0, 2.9 * med_dist)

        for k_it, (f_idx, b_idx, _feat) in enumerate(bucket):
            if dists[k_it] > ref_thresh:
                keyframe_teams[f_idx][b_idx] = "REF"
            else:
                keyframe_teams[f_idx][b_idx] = "A" if labels[k_it] == 0 else "B"

    return keyframe_teams


def smooth_teams_by_track(timeline: list) -> None:
    """
    Applies temporal majority-vote smoothing per persistent `track_id` across each shot
    so a player's team ('A' / 'B' / 'REF') never flickers mid-run.
    Updates both `timeline[t]["players"]` and `timeline[t]["players_img"][k][5]` in-place.
    """
    votes = {}  # (shot_epoch_key, track_id) -> {"A": count, "B": count, "REF": count}
    shot_epoch = 0
    prev_tids = set()

    # Pass 1: accumulate votes per track ID (detecting shot resets when all IDs vanish/restart)
    frame_epochs = []
    for f in timeline:
        plist = f.get("players", [])
        cur_tids = {p["id"] for p in plist}
        if prev_tids and cur_tids and not (cur_tids & prev_tids):
            shot_epoch += 1
        prev_tids = cur_tids
        frame_epochs.append(shot_epoch)
        for p in plist:
            key = (shot_epoch, p["id"])
            vb = votes.setdefault(key, {})
            tm = p.get("team", "P")
            vb[tm] = vb.get(tm, 0) + 1

    best_team = {}
    for key, vb in votes.items():
        # Prefer 'A' or 'B' over 'P'; allow 'REF' if dominant
        best_tm = max(vb.items(), key=lambda kv: (kv[0] != "P", kv[1]))[0]
        best_team[key] = best_tm

    # Pass 2: write smoothed team back to players (2D) and players_img (boxes)
    for idx_f, f in enumerate(timeline):
        ep = frame_epochs[idx_f]
        plist = f.get("players", [])
        pimg = f.get("players_img", [])
        for j, p in enumerate(plist):
            tm = best_team.get((ep, p["id"]), p.get("team", "P"))
            p["team"] = tm
            if j < len(pimg) and len(pimg[j]) >= 6:
                pimg[j][5] = tm
