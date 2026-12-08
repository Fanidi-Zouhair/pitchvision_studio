import os
import gc
import json
import math
import shutil
import subprocess
from urllib.parse import quote
from fastapi import FastAPI, UploadFile, File, Query, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from config import MODELS_DIR, OV_DEVICE, UPLOADS_DIR, OUTPUTS_DIR
from engine.pipeline import MatchAnalysisPipeline
from analytics.metrics import compute_match_summary

DATASET_HUB_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "dataset_hub", "data"))
DATASET_IMAGES_DIR = os.path.join(DATASET_HUB_DIR, "images")
DATASET_LABELS_DIR = os.path.join(DATASET_HUB_DIR, "labels")
DATASET_PREVIEW_DIR = os.path.join(DATASET_HUB_DIR, "preview")
for d in (DATASET_IMAGES_DIR, DATASET_LABELS_DIR, DATASET_PREVIEW_DIR):
    os.makedirs(d, exist_ok=True)

DATASET_PC2_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "dataset_hub", "dataPc2"))
DATASET_PC2_IMAGES_DIR = os.path.join(DATASET_PC2_DIR, "images")
DATASET_PC2_LABELS_DIR = os.path.join(DATASET_PC2_DIR, "labels")
DATASET_PC2_PREVIEW_DIR = os.path.join(DATASET_PC2_DIR, "preview")
for d in (DATASET_PC2_IMAGES_DIR, DATASET_PC2_LABELS_DIR, DATASET_PC2_PREVIEW_DIR):
    os.makedirs(d, exist_ok=True)

DATASET_HUB2_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "dataset_hub2"))
DATASET_HUB2_IMAGES_DIR = os.path.join(DATASET_HUB2_DIR, "images")
DATASET_HUB2_LABELS_DIR = os.path.join(DATASET_HUB2_DIR, "labels")
DATASET_HUB2_PREVIEW_DIR = os.path.join(DATASET_HUB2_DIR, "preview")
for d in (DATASET_HUB2_IMAGES_DIR, DATASET_HUB2_LABELS_DIR, DATASET_HUB2_PREVIEW_DIR):
    os.makedirs(d, exist_ok=True)

BENCHMARK_GT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "benchmark_suite", "frames_gt"))
BENCHMARK_GT_IMAGES_DIR = os.path.join(BENCHMARK_GT_DIR, "images")
BENCHMARK_GT_LABELS_DIR = os.path.join(BENCHMARK_GT_DIR, "labels")
BENCHMARK_GT_PREVIEW_DIR = os.path.join(BENCHMARK_GT_DIR, "preview")
for d in (BENCHMARK_GT_IMAGES_DIR, BENCHMARK_GT_LABELS_DIR, BENCHMARK_GT_PREVIEW_DIR):
    os.makedirs(d, exist_ok=True)

def get_dataset_paths(source: str = "pc1"):
    """Returns (images_dir, labels_dir, preview_dir, url_path) based on dataset source."""
    s = str(source).lower()
    if s in ("benchmark", "bench", "frames_gt"):
        return BENCHMARK_GT_IMAGES_DIR, BENCHMARK_GT_LABELS_DIR, BENCHMARK_GT_PREVIEW_DIR, "/benchmark_gt_images"
    if s in ("hub2", "data2", "dataset_hub2"):
        return DATASET_HUB2_IMAGES_DIR, DATASET_HUB2_LABELS_DIR, DATASET_HUB2_PREVIEW_DIR, "/dataset_hub2_images"
    if s in ("pc2", "datapc2"):
        return DATASET_PC2_IMAGES_DIR, DATASET_PC2_LABELS_DIR, DATASET_PC2_PREVIEW_DIR, "/dataset_pc2_images"
    return DATASET_IMAGES_DIR, DATASET_LABELS_DIR, DATASET_PREVIEW_DIR, "/dataset_images"

DEFAULT_VIDEO_PATH = r"C:\Users\hp\Videos\Video Project 2.mp4"
USER_VIDEOS_DIR = os.path.join(os.path.expanduser("~"), "Videos")
USER_DOWNLOADS_DIR = os.path.join(os.path.expanduser("~"), "Downloads")
VIDEO_EXTS = (".mp4", ".webm", ".mkv", ".mov", ".avi", ".m4v")

app = FastAPI(title="PitchVision Studio API", version="0.3.3")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/uploads", StaticFiles(directory=UPLOADS_DIR), name="uploads")
app.mount("/outputs", StaticFiles(directory=OUTPUTS_DIR), name="outputs")
app.mount("/dataset_images", StaticFiles(directory=DATASET_IMAGES_DIR), name="dataset_images")
app.mount("/dataset_pc2_images", StaticFiles(directory=DATASET_PC2_IMAGES_DIR), name="dataset_pc2_images")
app.mount("/dataset_hub2_images", StaticFiles(directory=DATASET_HUB2_IMAGES_DIR), name="dataset_hub2_images")
app.mount("/benchmark_gt_images", StaticFiles(directory=BENCHMARK_GT_IMAGES_DIR), name="benchmark_gt_images")

MODEL_REGISTRY = {
    "ensemble_F": {
        "label": "🔥 Ensemble F (F1+F2+F3) — Consensus Famille F (5K • Anti-Jitter)",
        "ensemble": [
            ("model_F3_fp16.xml", 1.5),
            ("model_F2_fp16.xml", 1.3),
            ("model_F1_fp16.xml", 1.0),
        ],
    },
    "model_F1": {
        "label": "🆕 Model F1 — RepViT-M0.9 + FPN + SafeGAU (5K • 512×288)",
        "file": "model_F1_fp16.xml",
    },
    "model_F2": {
        "label": "🆕 Model F2 — RepViT-M1.5 + FPN + SafeGAU (5K • 512×288)",
        "file": "model_F2_fp16.xml",
    },
    "model_F3": {
        "label": "🆕 Model F3 — ConvNeXt-Tiny + FPN + SafeGAU (5K • 512×288)",
        "file": "model_F3_fp16.xml",
    },
    "ensemble_ABCDE": {
        "label": "🔥 Ensemble (A+B+C+D+E) — Consensus 5 Modèles (Anti-Jitter Max)",
        "ensemble": [
            ("model_E_fp16.xml", 1.8),
            ("model_D_fp16.xml", 1.3),
            ("model_A_fp16.xml", 1.0),
            ("model_B_fp16.xml", 1.0),
            ("model_C_fp16.xml", 1.0),
        ],
    },
    "ensemble_EDA": {
        "label": "⚡ Ensemble Rapide (E+D+A) — 3 Architectures (RepViT+SimCC+ResNet)",
        "ensemble": [
            ("model_E_fp16.xml", 1.8),
            ("model_D_fp16.xml", 1.2),
            ("model_A_fp16.xml", 1.0),
        ],
    },
    "model_E":   {"label": "Model E — V2 Master RepViT-M0.9 + FPN + SafeGAU (512×288)", "file": "model_E_fp16.xml"},
    "model_D":   {"label": "Model D — SimCC 1D (3.7M • Ultra-Fast)",                    "file": "model_D_fp16.xml"},
    "model_A":   {"label": "Model A — ResNet34 Pure Vision (23.7M)",                     "file": "model_A_fp16.xml"},
    "model_B":   {"label": "Model B — ResNet34 Mask + Soft Math (23.7M)",                "file": "model_B_fp16.xml"},
    "model_C":   {"label": "Model C — ResNet34 Heatmap + Heavy Math (23.7M)",            "file": "model_C_fp16.xml"},
    "legacy_39": {"label": "Legacy — Pro 320 (Old 39-pt Model)",                         "file": "best_pose_pro_320_fp16.xml"},
}

PLAYER_MODEL_REGISTRY = {
    "pvdet_A2": {
        "label": "⚽ PVDet-A2 (RepViT-M1.5 • 960×544)",
        "files": ("pvdet_A2_fused_fp16.xml", "pvdet_A2_fp16.xml"),
    },
    "pvdet_A1": {
        "label": "⚡ PVDet-A1 (RepViT-M0.9 • 960×544)",
        "files": ("pvdet_A1_fused_fp16.xml", "pvdet_A1_fp16.xml"),
    },
    "pvdet_A3": {
        "label": "🎯 PVDet-A3 (ConvNeXt-Tiny • 960×544)",
        "files": ("pvdet_A3_fused_fp16.xml", "pvdet_A3_fp16.xml"),
    },
}

NATIVE33_TO_LEGACY39 = {
    1: 17, 2: 16, 3: 31, 4: 35, 5: 11, 6: 10, 7: 12, 8: 15, 9: 36, 10: 37,
    27: 32, 28: 34, 31: 33,
    11: 18, 12: 19, 13: 21, 14: 22, 15: 20, 16: 9, 33: 39,
    22: 1, 21: 2, 20: 23, 19: 27, 18: 7, 17: 8, 24: 3, 23: 28, 26: 6, 25: 29,
    30: 24, 29: 26, 32: 25,
}

_pipelines_cache = {}


def ensure_default_video():
    """Make sure DEFAULT_VIDEO_PATH is available inside UPLOADS_DIR for browser streaming."""
    if os.path.exists(DEFAULT_VIDEO_PATH):
        fname = os.path.basename(DEFAULT_VIDEO_PATH)
        dst = os.path.join(UPLOADS_DIR, fname)
        if not os.path.exists(dst):
            try:
                shutil.copy2(DEFAULT_VIDEO_PATH, dst)
            except Exception:
                return None
        return fname
    vids = [f for f in os.listdir(UPLOADS_DIR) if f.lower().endswith(VIDEO_EXTS) and not f.endswith("_web.mp4")]
    if vids:
        vids.sort(key=lambda f: os.path.getmtime(os.path.join(UPLOADS_DIR, f)), reverse=True)
        return vids[0]
    return None


def list_available_videos():
    """Scan uploads/, Videos/, and Downloads/ for video files (.mp4, .webm, .mkv, .mov, .avi)."""
    seen = set()
    items = []
    sources = [
        ("uploads", UPLOADS_DIR),
        ("Videos", USER_VIDEOS_DIR),
        ("Downloads", USER_DOWNLOADS_DIR),
    ]
    for src_label, folder in sources:
        if not folder or not os.path.exists(folder):
            continue
        try:
            names = os.listdir(folder)
        except Exception:
            continue
        for fname in names:
            if fname.endswith("_web.mp4") or not fname.lower().endswith(VIDEO_EXTS):
                continue
            if fname in seen:
                continue
            full_p = os.path.join(folder, fname)
            if os.path.isfile(full_p):
                seen.add(fname)
                sz_mb = round(os.path.getsize(full_p) / (1024 * 1024), 1)
                items.append({
                    "filename": fname,
                    "size_mb": sz_mb,
                    "source": src_label,
                    "mtime": os.path.getmtime(full_p),
                })
    items.sort(key=lambda x: x["mtime"], reverse=True)
    for it in items:
        it.pop("mtime", None)
    return items


def stage_video_to_uploads(filename: str) -> str:
    """Ensure 'filename' exists in UPLOADS_DIR (copying from Videos/ or Downloads/ if needed)."""
    dst = os.path.join(UPLOADS_DIR, filename)
    if os.path.exists(dst):
        return dst
    for folder in (USER_VIDEOS_DIR, USER_DOWNLOADS_DIR):
        src = os.path.join(folder, filename)
        if os.path.isfile(src):
            shutil.copy2(src, dst)
            return dst
    raise HTTPException(status_code=404, detail=f"Video not found: {filename}")


def ensure_browser_playable_video(fname: str) -> str:
    """If a video is .mkv/.avi, transcode a browser-safe .mp4 copy in UPLOADS_DIR. .mp4 and .webm are natively supported by browsers."""
    src_in_uploads = os.path.join(UPLOADS_DIR, fname)
    stem, ext = os.path.splitext(fname)
    ext_lower = ext.lower()
    # Modern browsers natively play mp4 and webm
    if ext_lower in (".mp4", ".webm"):
        return fname
    mp4_name = f"{stem}_web.mp4"
    mp4_path = os.path.join(UPLOADS_DIR, mp4_name)
    if os.path.exists(mp4_path):
        return mp4_name
    if os.path.exists(src_in_uploads) and shutil.which("ffmpeg"):
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-i", src_in_uploads, "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", "-an", mp4_path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=600,
            )
            if os.path.exists(mp4_path) and os.path.getsize(mp4_path) > 0:
                return mp4_name
        except Exception:
            pass
    return fname


def get_available_models():
    avail = []
    for mid, meta in MODEL_REGISTRY.items():
        if "ensemble" in meta:
            present = [
                (os.path.join(MODELS_DIR, fname), w)
                for fname, w in meta["ensemble"]
                if os.path.exists(os.path.join(MODELS_DIR, fname))
            ]
            if len(present) >= 2:
                avail.append({"id": mid, "label": meta["label"], "file": f"{len(present)} models"})
        else:
            xml_path = os.path.join(MODELS_DIR, meta["file"])
            if os.path.exists(xml_path):
                avail.append({"id": mid, "label": meta["label"], "file": meta["file"]})
    return avail


def get_available_player_models():
    avail = []
    for pid, meta in PLAYER_MODEL_REGISTRY.items():
        for fname in meta["files"]:
            xp = os.path.join(MODELS_DIR, fname)
            if os.path.exists(xp):
                avail.append({"id": pid, "label": meta["label"], "file": fname})
                break
    return avail


def resolve_player_xml(player_model_id: str = "auto"):
    pid = (player_model_id or "auto").strip()
    if pid.lower() == "none":
        return ""
    if pid in PLAYER_MODEL_REGISTRY:
        for fname in PLAYER_MODEL_REGISTRY[pid]["files"]:
            xp = os.path.join(MODELS_DIR, fname)
            if os.path.exists(xp):
                return xp
        raise HTTPException(status_code=404, detail=f"Player model not found: {pid}")
    # "auto": pick highest-priority available (A2 -> A1 -> A3)
    for meta in PLAYER_MODEL_REGISTRY.values():
        for fname in meta["files"]:
            xp = os.path.join(MODELS_DIR, fname)
            if os.path.exists(xp):
                return xp
    return ""


def get_pipeline(model_id: str, player_model_id: str = "auto"):
    if model_id not in MODEL_REGISTRY:
        raise HTTPException(status_code=400, detail=f"Model ID unknown: {model_id}")
    meta = MODEL_REGISTRY[model_id]
    player_xml = resolve_player_xml(player_model_id)
    if model_id not in _pipelines_cache:
        # Bound GPU+NPU compiled model cache to at most 2 active Pitch pipelines to prevent NPU/VRAM thrashing
        while len(_pipelines_cache) >= 2:
            oldest_key = next(iter(_pipelines_cache))
            _pipelines_cache.pop(oldest_key, None)
            gc.collect()
        if "ensemble" in meta:
            present = [
                (os.path.join(MODELS_DIR, fname), w)
                for fname, w in meta["ensemble"]
                if os.path.exists(os.path.join(MODELS_DIR, fname))
            ]
            if len(present) < 2:
                raise HTTPException(status_code=404, detail=f"Not enough models found for {model_id}")
            _pipelines_cache[model_id] = MatchAnalysisPipeline(present, device=OV_DEVICE, player_xml=player_xml)
        else:
            xml_path = os.path.join(MODELS_DIR, meta["file"])
            if not os.path.exists(xml_path):
                raise HTTPException(status_code=404, detail=f"Model file not found: {xml_path}")
            _pipelines_cache[model_id] = MatchAnalysisPipeline(xml_path, device=OV_DEVICE, player_xml=player_xml)
    else:
        pipe = _pipelines_cache[model_id]
        cur_px = os.path.abspath(pipe.player_detector.model_xml) if pipe.player_detector else ""
        want_px = os.path.abspath(player_xml) if player_xml else ""
        if cur_px != want_px:
            if not want_px:
                pipe.player_detector = None
            else:
                from engine.player_detector import get_shared_player_detector
                pipe.player_detector = get_shared_player_detector(want_px, device=OV_DEVICE)
    return _pipelines_cache[model_id]


def gt_file_path(filename: str) -> str:
    stem = os.path.splitext(os.path.basename(filename))[0]
    return os.path.join(OUTPUTS_DIR, f"{stem}_user_gt.json")


def load_user_gt(filename: str) -> dict:
    path = gt_file_path(filename)
    if not os.path.exists(path):
        return {"video": filename, "frames": {}}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "frames" not in data:
            data["frames"] = {}
        return data
    except Exception:
        return {"video": filename, "frames": {}}


def compute_temporal_jitter_px(timeline: list, ref_size: float = 320.0) -> float:
    if len(timeline) < 3:
        return 0.0
    frame_maps = []
    for f in timeline:
        m = {}
        for item in f.get("kpts_img", []):
            kid, nx, ny = int(item[0]), float(item[1]), float(item[2])
            m[kid] = (nx * ref_size, ny * ref_size)
        frame_maps.append(m)

    accels = []
    for i in range(1, len(frame_maps) - 1):
        prev_m, curr_m, next_m = frame_maps[i - 1], frame_maps[i], frame_maps[i + 1]
        for kid, (cx, cy) in curr_m.items():
            if kid in prev_m and kid in next_m:
                px, py = prev_m[kid]
                nx, ny = next_m[kid]
                ax = (nx - cx) - (cx - px)
                ay = (ny - cy) - (cy - py)
                accels.append(math.hypot(ax, ay))
    return round(float(sum(accels) / len(accels)), 2) if accels else 0.0


def evaluate_timeline_against_gt(result: dict, user_gt: dict, ref_size: float = 320.0) -> dict:
    gt_frames = user_gt.get("frames", {})
    if not gt_frames:
        return {
            "gt_frames_count": 0,
            "gt_pts_total": 0,
            "gt_pts_matched": 0,
            "gt_recall_pct": None,
            "gt_mean_px": None,
            "gt_pck5_pct": None,
            "gt_pck10_pct": None,
        }

    schema = result.get("schema", "native33")
    tl_by_frame = {int(f["frame"]): f for f in result.get("timeline", [])}

    errs = []
    total_gt_pts = 0
    matched_pts = 0

    for f_str, pts_dict in gt_frames.items():
        if not pts_dict:
            continue
        f_idx = int(f_str)
        frame_data = tl_by_frame.get(f_idx)
        pred_map = {}
        if frame_data:
            for item in frame_data.get("kpts_img", []):
                pred_map[int(item[0])] = (float(item[1]), float(item[2]))

        for kid_str, coords in pts_dict.items():
            if not isinstance(coords, list) or len(coords) < 2:
                continue
            total_gt_pts += 1
            gt_x, gt_y = float(coords[0]), float(coords[1])
            kid_33 = int(kid_str)
            lookup_id = NATIVE33_TO_LEGACY39.get(kid_33, kid_33) if schema == "legacy39" else kid_33

            if lookup_id in pred_map:
                px, py = pred_map[lookup_id]
                err = math.hypot((px - gt_x) * ref_size, (py - gt_y) * ref_size)
                errs.append(err)
                matched_pts += 1

    if total_gt_pts == 0:
        return {
            "gt_frames_count": 0,
            "gt_pts_total": 0,
            "gt_pts_matched": 0,
            "gt_recall_pct": None,
            "gt_mean_px": None,
            "gt_pck5_pct": None,
            "gt_pck10_pct": None,
        }

    recall = round((matched_pts / total_gt_pts) * 100.0, 1)
    if not errs:
        return {
            "gt_frames_count": len([k for k, v in gt_frames.items() if v]),
            "gt_pts_total": total_gt_pts,
            "gt_pts_matched": 0,
            "gt_recall_pct": 0.0,
            "gt_mean_px": 99.9,
            "gt_pck5_pct": 0.0,
            "gt_pck10_pct": 0.0,
        }

    return {
        "gt_frames_count": len([k for k, v in gt_frames.items() if v]),
        "gt_pts_total": total_gt_pts,
        "gt_pts_matched": matched_pts,
        "gt_recall_pct": recall,
        "gt_mean_px": round(float(sum(errs) / len(errs)), 2),
        "gt_pck5_pct": round(float(sum(1 for e in errs if e <= 5.0) / len(errs)) * 100.0, 1),
        "gt_pck10_pct": round(float(sum(1 for e in errs if e <= 10.0) / len(errs)) * 100.0, 1),
    }


def run_analysis_for_video(filename: str, model_id: str, use_cache: bool = False, player_model_id: str = "auto"):
    avail = get_available_models()
    if not avail:
        raise HTTPException(status_code=500, detail="No OpenVINO models found in backend/models/!")
    avail_ids = [m["id"] for m in avail]
    chosen_id = model_id if model_id in avail_ids else avail_ids[0]

    video_path = stage_video_to_uploads(filename)
    playable = ensure_browser_playable_video(filename)

    stem = os.path.splitext(filename)[0]
    out_name = f"{stem}_{chosen_id}_analysis.json"
    out_json = os.path.join(OUTPUTS_DIR, out_name)

    result = None
    if use_cache and os.path.exists(out_json):
        with open(out_json, "r", encoding="utf-8") as f:
            cached = json.load(f)
        pipe = get_pipeline(chosen_id, player_model_id=player_model_id)
        expected_pm = os.path.basename(pipe.player_detector.model_xml) if pipe.player_detector else None
        if cached.get("player_model") == expected_pm:
            result = cached
    if result is None:
        result = get_pipeline(chosen_id, player_model_id=player_model_id).analyze_video(video_path, out_json)

    summary = compute_match_summary(result["timeline"], fps=result["fps"])
    jitter_px = compute_temporal_jitter_px(result["timeline"])

    return {
        "model_id": chosen_id,
        "model_label": MODEL_REGISTRY[chosen_id]["label"],
        "player_model": result.get("player_model"),
        "timings": result.get("timings"),
        "schema": result.get("schema", "native33"),
        "filename": filename,
        "video_url": f"http://127.0.0.1:8000/uploads/{quote(playable)}",
        "analysis_url": f"http://127.0.0.1:8000/outputs/{quote(out_name)}",
        "elapsed_sec": result["elapsed_sec"],
        "avg_fps": result["avg_fps"],
        "ms_per_frame": round(1000.0 / max(result["avg_fps"], 0.1), 1),
        "jitter_px": jitter_px,
        "summary": summary,
        "result_obj": result,
    }


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "device": OV_DEVICE,
        "models": get_available_models(),
        "player_models": get_available_player_models(),
    }


@app.get("/api/models")
def list_models():
    default_file = ensure_default_video()
    playable = ensure_browser_playable_video(default_file) if default_file else None
    return {
        "models": get_available_models(),
        "player_models": get_available_player_models(),
        "videos": list_available_videos(),
        "default_video": {
            "filename": default_file,
            "video_url": f"http://127.0.0.1:8000/uploads/{quote(playable)}" if playable else None,
        },
    }


@app.post("/api/select-video")
def select_existing_video(filename: str = Query(...)):
    stage_video_to_uploads(filename)
    playable = ensure_browser_playable_video(filename)
    return {
        "filename": filename,
        "video_url": f"http://127.0.0.1:8000/uploads/{quote(playable)}",
    }


@app.post("/api/analyze")
async def analyze_uploaded_match(
    file: UploadFile = File(...),
    model_id: str = Query(default="model_D"),
    player_model_id: str = Query(default="auto"),
):
    video_path = os.path.join(UPLOADS_DIR, file.filename)
    with open(video_path, "wb") as buf:
        shutil.copyfileobj(file.file, buf)

    res = run_analysis_for_video(file.filename, model_id, use_cache=False, player_model_id=player_model_id)
    res.pop("result_obj", None)
    return res


@app.post("/api/analyze-existing")
def analyze_existing_match(
    filename: str = Query(...),
    model_id: str = Query(default="model_D"),
    player_model_id: str = Query(default="auto"),
):
    ensure_default_video()
    res = run_analysis_for_video(filename, model_id, use_cache=False, player_model_id=player_model_id)
    res.pop("result_obj", None)
    return res


@app.get("/api/gt")
def get_video_gt(filename: str = Query(...)):
    return load_user_gt(filename)


@app.post("/api/gt")
def save_video_gt(filename: str = Query(...), payload: dict = Body(...)):
    path = gt_file_path(filename)
    data = {
        "video": filename,
        "frames": payload.get("frames", {}),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return {"status": "saved", "path": path, "frames_count": len([k for k, v in data["frames"].items() if v])}


@app.post("/api/benchmark-all")
def benchmark_all_models(
    filename: str = Query(...),
    force: bool = Query(default=False),
):
    ensure_default_video()
    avail = get_available_models()
    if not avail:
        raise HTTPException(status_code=500, detail="No models available.")

    user_gt = load_user_gt(filename)
    rows = []

    for m in avail:
        res = run_analysis_for_video(filename, m["id"], use_cache=(not force))
        gt_metrics = evaluate_timeline_against_gt(res["result_obj"], user_gt)
        rows.append({
            "model_id": res["model_id"],
            "model_label": res["model_label"],
            "schema": res["schema"],
            "analysis_url": res["analysis_url"],
            "elapsed_sec": res["elapsed_sec"],
            "avg_fps": res["avg_fps"],
            "ms_per_frame": res["ms_per_frame"],
            "jitter_px": res["jitter_px"],
            "radar_ok_pct": res["summary"]["radar_ok_pct"],
            **gt_metrics,
        })

    has_gt = any(r["gt_mean_px"] is not None for r in rows)
    if has_gt:
        rows.sort(key=lambda r: (r["gt_mean_px"] if r["gt_mean_px"] is not None else 999.0, -r["avg_fps"]))
    else:
        rows.sort(key=lambda r: (-r["radar_ok_pct"], r["jitter_px"], -r["avg_fps"]))

    return {
        "filename": filename,
        "has_user_gt": has_gt,
        "leaderboard": rows,
    }


# ==============================================================================
# DATASET CURATOR API (PC 1 & PC 2 DATASETS MANAGEMENT)
# ==============================================================================
@app.get("/api/dataset/items")
def list_dataset_items(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=10, le=200),
    min_kpts: int = Query(default=0, ge=0, le=33),
    max_kpts: int = Query(default=33, ge=0, le=33),
    search: str = Query(default=""),
    source: str = Query(default="pc1"),
):
    """Lists dataset images with flexible min/max keypoint filtering & pagination for PC1 or PC2."""
    images_dir, labels_dir, _, url_prefix = get_dataset_paths(source)
    if not os.path.exists(images_dir):
        return {"total": 0, "page": page, "page_size": page_size, "items": []}

    img_files = [f for f in os.listdir(images_dir) if f.lower().endswith((".jpg", ".png", ".jpeg"))]
    img_files.sort()

    search_lower = search.strip().lower()
    items = []
    for f in img_files:
        if search_lower and search_lower not in f.lower():
            continue

        stem = os.path.splitext(f)[0]
        lbl_path = os.path.join(labels_dir, f"{stem}.txt")
        kpts_count = 0
        if os.path.exists(lbl_path):
            try:
                with open(lbl_path, "r", encoding="utf-8") as lf:
                    parts = lf.read().strip().split()
                if len(parts) >= 5:
                    kpt_vals = parts[5:]
                    for ki in range(0, len(kpt_vals), 3):
                        if ki + 2 < len(kpt_vals) and int(float(kpt_vals[ki + 2])) > 0:
                            kpts_count += 1
            except Exception:
                pass

        if not (min_kpts <= kpts_count <= max_kpts):
            continue

        items.append({
            "id": stem,
            "filename": f,
            "image_url": f"http://127.0.0.1:8000{url_prefix}/{quote(f)}",
            "kpts_count": kpts_count,
        })

    total = len(items)
    start = (page - 1) * page_size
    paged = items[start : start + page_size]

    return {
        "source": source,
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": max(1, math.ceil(total / page_size)),
        "items": paged,
    }


@app.post("/api/dataset/batch-delete")
def batch_delete_dataset_items(
    payload: dict = Body(...),
    source: str = Query(default="pc1"),
):
    """Bulk deletes a list of items by their ids from the specified dataset source."""
    ids_to_delete = payload.get("ids", [])
    if not ids_to_delete:
        return {"deleted_count": 0, "status": "no items specified"}

    images_dir, labels_dir, preview_dir, _ = get_dataset_paths(source)
    deleted_count = 0
    for item_id in ids_to_delete:
        for d, ext in [
            (images_dir, ".jpg"),
            (images_dir, ".png"),
            (labels_dir, ".txt"),
            (preview_dir, "_preview.jpg"),
        ]:
            p = os.path.join(d, f"{item_id}{ext}")
            if os.path.exists(p):
                try:
                    os.remove(p)
                except Exception:
                    pass
        deleted_count += 1

    return {"deleted_count": deleted_count, "source": source, "status": "ok"}


@app.get("/api/dataset/item/{item_id}")
def get_dataset_item(item_id: str, source: str = Query(default="pc1")):
    """Loads a single image's annotation in Native 33 format from source."""
    images_dir, labels_dir, _, url_prefix = get_dataset_paths(source)
    img_name = f"{item_id}.jpg"
    img_path = os.path.join(images_dir, img_name)
    if not os.path.exists(img_path):
        # try png
        img_name = f"{item_id}.png"
        img_path = os.path.join(images_dir, img_name)

    lbl_path = os.path.join(labels_dir, f"{item_id}.txt")

    if not os.path.exists(img_path):
        raise HTTPException(status_code=404, detail=f"Image not found in {source}: {item_id}")

    keypoints = {}
    bbox = [0.0, 0.0, 1.0, 1.0]

    if os.path.exists(lbl_path):
        try:
            with open(lbl_path, "r", encoding="utf-8") as f:
                parts = f.read().strip().split()
            if len(parts) >= 5:
                bbox = [float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])]
                kpt_vals = parts[5:]
                for kid in range(1, 34):
                    idx = (kid - 1) * 3
                    if idx + 2 < len(kpt_vals):
                        x = float(kpt_vals[idx])
                        y = float(kpt_vals[idx + 1])
                        v = int(float(kpt_vals[idx + 2]))
                        if v > 0 and (x > 0.0 or y > 0.0):
                            keypoints[kid] = [round(x, 4), round(y, 4)]
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Error reading label: {e}")

    return {
        "id": item_id,
        "source": source,
        "filename": img_name,
        "image_url": f"http://127.0.0.1:8000{url_prefix}/{quote(img_name)}",
        "bbox": bbox,
        "keypoints": keypoints,
    }


@app.post("/api/dataset/item/{item_id}")
def update_dataset_item(item_id: str, payload: dict = Body(...), source: str = Query(default="pc1")):
    """Saves updated keypoints back to exact YOLO-Pose 104-value label format in source dataset."""
    images_dir, labels_dir, _, _ = get_dataset_paths(source)
    lbl_path = os.path.join(labels_dir, f"{item_id}.txt")
    kpts_dict = payload.get("keypoints", {})  # { "1": [x, y], "2": [x, y], ... }

    # Parse and compute bounding box
    xs, ys = [], []
    parsed_kpts = {}
    for k, v in kpts_dict.items():
        if isinstance(v, (list, tuple)) and len(v) >= 2:
            kx, ky = float(v[0]), float(v[1])
            parsed_kpts[int(k)] = (kx, ky)
            xs.append(kx)
            ys.append(ky)

    if xs and ys:
        pad = 0.02
        x1 = max(0.0, min(xs) - pad)
        y1 = max(0.0, min(ys) - pad)
        x2 = min(1.0, max(xs) + pad)
        y2 = min(1.0, max(ys) + pad)
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        bw = max(0.01, x2 - x1)
        bh = max(0.01, y2 - y1)
    else:
        cx, cy, bw, bh = 0.5, 0.5, 1.0, 1.0

    parts = ["0", f"{cx:.6f}", f"{cy:.6f}", f"{bw:.6f}", f"{bh:.6f}"]
    for kid in range(1, 34):
        if kid in parsed_kpts:
            kx, ky = parsed_kpts[kid]
            parts.extend([f"{kx:.6f}", f"{ky:.6f}", "2"])
        else:
            parts.extend(["0.000000", "0.000000", "0"])

    assert len(parts) == 104, f"Label must have 104 values, got {len(parts)}"
    with open(lbl_path, "w", encoding="utf-8") as f:
        f.write(" ".join(parts) + "\n")

    return {"status": "updated", "id": item_id, "source": source, "kpts_count": len(parsed_kpts)}


@app.delete("/api/dataset/item/{item_id}")
def delete_dataset_item(item_id: str, source: str = Query(default="pc1")):
    """Deletes image + label + preview file completely from disk from specified source."""
    images_dir, labels_dir, preview_dir, _ = get_dataset_paths(source)
    deleted = []
    for d, ext in [
        (images_dir, ".jpg"),
        (images_dir, ".png"),
        (labels_dir, ".txt"),
        (preview_dir, "_preview.jpg"),
    ]:
        p = os.path.join(d, f"{item_id}{ext}")
        if os.path.exists(p):
            try:
                os.remove(p)
                deleted.append(os.path.basename(p))
            except Exception:
                pass

    if not deleted:
        raise HTTPException(status_code=404, detail="File not found or already deleted.")

    return {"status": "deleted", "id": item_id, "source": source, "deleted_files": deleted}