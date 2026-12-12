mod config;
mod dataset;
mod homography;
mod metrics;
mod ov_c_api;
mod pipeline;
mod pitch_detector;
mod player_detector;
mod team_classifier;
mod video_stream;

use crate::config::{
    find_model_entry, find_player_model_entry, is_video_ext, round_n, ModelSpec,
    DEFAULT_VIDEO_PATH, MODEL_REGISTRY, OV_DEVICE, PATHS, PLAYER_MODEL_REGISTRY,
};
use crate::metrics::{
    compute_match_summary, compute_temporal_jitter_px, evaluate_timeline_against_gt,
    AnalysisResult,
};
use crate::pipeline::MatchAnalysisPipeline;
use axum::extract::{DefaultBodyLimit, Multipart, Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Json};
use axum::routing::{get, post};
use axum::Router;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;
use tower_http::cors::{Any, CorsLayer};
use tower_http::services::ServeDir;

struct AppState {
    pipelines: Mutex<(VecDeque<String>, std::collections::HashMap<String, Arc<Mutex<MatchAnalysisPipeline>>>)>,
}

impl AppState {
    fn new() -> Self {
        Self {
            pipelines: Mutex::new((VecDeque::new(), std::collections::HashMap::new())),
        }
    }

    fn get_or_build_pipeline(
        &self,
        model_id: &str,
        player_model_id: &str,
    ) -> Result<Arc<Mutex<MatchAnalysisPipeline>>, (StatusCode, String)> {
        let Some(meta) = find_model_entry(model_id) else {
            return Err((
                StatusCode::BAD_REQUEST,
                format!("Model ID unknown: {model_id}"),
            ));
        };
        let player_xml = resolve_player_xml(player_model_id)?;

        let mut guard = self.pipelines.lock().unwrap();
        if let Some(pipe_arc) = guard.1.get(model_id).cloned() {
            drop(guard);
            {
                let mut pipe = pipe_arc.lock().unwrap();
                pipe.set_player_detector(player_xml.as_deref(), OV_DEVICE)
                    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")))?;
            }
            return Ok(pipe_arc);
        }

        // Bound active compiled pipelines to at most 2 to avoid NPU/VRAM thrashing
        while guard.1.len() >= 2 {
            if let Some(oldest) = guard.0.pop_front() {
                guard.1.remove(&oldest);
            } else {
                break;
            }
        }

        let pipe = match &meta.spec {
            ModelSpec::Ensemble(entries) => {
                let present: Vec<(PathBuf, f32)> = entries
                    .iter()
                    .filter_map(|&(fname, w)| {
                        let p = PATHS.models_dir.join(fname);
                        if p.exists() {
                            Some((p, w))
                        } else {
                            None
                        }
                    })
                    .collect();
                if present.len() < 2 {
                    return Err((
                        StatusCode::NOT_FOUND,
                        format!("Not enough models found for {model_id}"),
                    ));
                }
                MatchAnalysisPipeline::new_ensemble(&present, OV_DEVICE, player_xml.as_deref())
                    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")))?
            }
            ModelSpec::Single(fname) => {
                let p = PATHS.models_dir.join(fname);
                if !p.exists() {
                    return Err((
                        StatusCode::NOT_FOUND,
                        format!("Model file not found: {}", p.display()),
                    ));
                }
                MatchAnalysisPipeline::new_single(&p, OV_DEVICE, player_xml.as_deref())
                    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")))?
            }
        };

        let pipe_arc = Arc::new(Mutex::new(pipe));
        guard.0.push_back(model_id.to_string());
        guard.1.insert(model_id.to_string(), pipe_arc.clone());
        Ok(pipe_arc)
    }
}

fn get_available_models() -> Vec<Value> {
    let mut avail = Vec::new();
    for meta in MODEL_REGISTRY {
        match &meta.spec {
            ModelSpec::Ensemble(entries) => {
                let present = entries
                    .iter()
                    .filter(|&&(fname, _)| PATHS.models_dir.join(fname).exists())
                    .count();
                if present >= 2 {
                    avail.push(json!({
                        "id": meta.id,
                        "label": meta.label,
                        "file": format!("{present} models"),
                    }));
                }
            }
            ModelSpec::Single(fname) => {
                if PATHS.models_dir.join(fname).exists() {
                    avail.push(json!({
                        "id": meta.id,
                        "label": meta.label,
                        "file": fname,
                    }));
                }
            }
        }
    }
    avail
}

fn get_available_player_models() -> Vec<Value> {
    let mut avail = Vec::new();
    for meta in PLAYER_MODEL_REGISTRY {
        for &fname in meta.files {
            if PATHS.models_dir.join(fname).exists() {
                avail.push(json!({
                    "id": meta.id,
                    "label": meta.label,
                    "file": fname,
                }));
                break;
            }
        }
    }
    avail
}

fn resolve_player_xml(player_model_id: &str) -> Result<Option<PathBuf>, (StatusCode, String)> {
    let pid = player_model_id.trim();
    if pid.eq_ignore_ascii_case("none") {
        return Ok(None);
    }
    if let Some(meta) = find_player_model_entry(pid) {
        for &fname in meta.files {
            let p = PATHS.models_dir.join(fname);
            if p.exists() {
                return Ok(Some(p));
            }
        }
        return Err((
            StatusCode::NOT_FOUND,
            format!("Player model not found: {pid}"),
        ));
    }
    // "auto": pick highest priority available (A2 -> A1 -> A3)
    for meta in PLAYER_MODEL_REGISTRY {
        for &fname in meta.files {
            let p = PATHS.models_dir.join(fname);
            if p.exists() {
                return Ok(Some(p));
            }
        }
    }
    Ok(None)
}

fn ensure_default_video() -> Option<String> {
    let def_p = Path::new(DEFAULT_VIDEO_PATH);
    if def_p.exists() {
        let fname = def_p.file_name()?.to_string_lossy().into_owned();
        let dst = PATHS.uploads_dir.join(&fname);
        if !dst.exists() {
            std::fs::copy(def_p, &dst).ok()?;
        }
        return Some(fname);
    }
    let mut vids: Vec<(SystemTime, String)> = std::fs::read_dir(&PATHS.uploads_dir)
        .ok()?
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            if name.ends_with("_web.mp4") || !is_video_ext(&name) {
                return None;
            }
            let mtime = e.metadata().ok()?.modified().ok()?;
            Some((mtime, name))
        })
        .collect();
    vids.sort_by(|a, b| b.0.cmp(&a.0));
    vids.into_iter().next().map(|(_, n)| n)
}

fn list_available_videos() -> Vec<Value> {
    let mut seen = HashSet::new();
    let mut items: Vec<(SystemTime, Value)> = Vec::new();
    let sources = [
        ("uploads", PATHS.uploads_dir.as_path()),
        ("Videos", PATHS.user_videos_dir.as_path()),
        ("Downloads", PATHS.user_downloads_dir.as_path()),
    ];
    for (src_label, folder) in sources {
        if !folder.exists() {
            continue;
        }
        let Ok(rd) = std::fs::read_dir(folder) else {
            continue;
        };
        for e in rd.flatten() {
            let fname = e.file_name().to_string_lossy().into_owned();
            if fname.ends_with("_web.mp4") || !is_video_ext(&fname) || seen.contains(&fname) {
                continue;
            }
            let Ok(meta) = e.metadata() else { continue };
            if !meta.is_file() {
                continue;
            }
            seen.insert(fname.clone());
            let sz_mb = round_n(meta.len() as f64 / (1024.0 * 1024.0), 1);
            let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
            items.push((
                mtime,
                json!({
                    "filename": fname,
                    "size_mb": sz_mb,
                    "source": src_label,
                }),
            ));
        }
    }
    items.sort_by(|a, b| b.0.cmp(&a.0));
    items.into_iter().map(|(_, v)| v).collect()
}

fn stage_video_to_uploads(filename: &str) -> Result<PathBuf, (StatusCode, String)> {
    let dst = PATHS.uploads_dir.join(filename);
    if dst.exists() {
        return Ok(dst);
    }
    for folder in [&PATHS.user_videos_dir, &PATHS.user_downloads_dir] {
        let src = folder.join(filename);
        if src.is_file() {
            std::fs::copy(&src, &dst)
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("Copy error: {e}")))?;
            return Ok(dst);
        }
    }
    Err((StatusCode::NOT_FOUND, format!("Video not found: {filename}")))
}

fn ensure_browser_playable_video(fname: &str) -> String {
    let lower = fname.to_lowercase();
    if lower.ends_with(".mp4") || lower.ends_with(".webm") {
        return fname.to_string();
    }
    let stem = Path::new(fname)
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy();
    let mp4_name = format!("{stem}_web.mp4");
    let mp4_path = PATHS.uploads_dir.join(&mp4_name);
    if mp4_path.exists() {
        return mp4_name;
    }
    let src = PATHS.uploads_dir.join(fname);
    if src.exists() {
        let status = Command::new("ffmpeg")
            .args(["-y", "-i"])
            .arg(&src)
            .args(["-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", "-an"])
            .arg(&mp4_path)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        if status.map(|s| s.success()).unwrap_or(false)
            && mp4_path.metadata().map(|m| m.len() > 0).unwrap_or(false)
        {
            return mp4_name;
        }
    }
    fname.to_string()
}

fn gt_file_path(filename: &str) -> PathBuf {
    let stem = Path::new(filename)
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy();
    PATHS.outputs_dir.join(format!("{stem}_user_gt.json"))
}

fn load_user_gt(filename: &str) -> Value {
    let p = gt_file_path(filename);
    if !p.exists() {
        return json!({ "video": filename, "frames": {} });
    }
    match std::fs::read_to_string(&p)
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(&s).ok())
    {
        Some(mut v) => {
            if v.get("frames").is_none() {
                v["frames"] = json!({});
            }
            v
        }
        None => json!({ "video": filename, "frames": {} }),
    }
}

fn run_analysis_sync(
    state: &AppState,
    filename: &str,
    model_id: &str,
    use_cache: bool,
    player_model_id: &str,
) -> Result<(Value, AnalysisResult), (StatusCode, String)> {
    let avail = get_available_models();
    if avail.is_empty() {
        return Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            "No OpenVINO models found in backend/models/!".to_string(),
        ));
    }
    let avail_ids: Vec<&str> = avail
        .iter()
        .filter_map(|m| m.get("id").and_then(|v| v.as_str()))
        .collect();
    let chosen_id = if avail_ids.contains(&model_id) {
        model_id
    } else {
        avail_ids[0]
    };

    let video_path = stage_video_to_uploads(filename)?;
    let playable = ensure_browser_playable_video(filename);

    let stem = Path::new(filename)
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy();
    let out_name = format!("{stem}_{chosen_id}_analysis.json");
    let out_json = PATHS.outputs_dir.join(&out_name);

    let pipe_arc = state.get_or_build_pipeline(chosen_id, player_model_id)?;

    let mut cached_res: Option<AnalysisResult> = None;
    if use_cache && out_json.exists() {
        if let Ok(raw) = std::fs::read_to_string(&out_json) {
            if let Ok(parsed) = serde_json::from_str::<AnalysisResult>(&raw) {
                let expected_pm = pipe_arc.lock().unwrap().player_detector.as_ref().map(|d| {
                    d.model_xml
                        .file_name()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .into_owned()
                });
                if parsed.player_model == expected_pm {
                    cached_res = Some(parsed);
                }
            }
        }
    }

    let result = match cached_res {
        Some(r) => r,
        None => {
            let pipe = pipe_arc.lock().unwrap();
            pipe.analyze_video(&video_path, &out_json)
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")))?
        }
    };

    let summary = compute_match_summary(&result.timeline);
    let jitter_px = compute_temporal_jitter_px(&result.timeline, 320.0);
    let label = find_model_entry(chosen_id).map(|m| m.label).unwrap_or(chosen_id);

    let resp = json!({
        "model_id": chosen_id,
        "model_label": label,
        "player_model": result.player_model,
        "timings": result.timings,
        "schema": result.schema,
        "filename": filename,
        "video_url": format!("http://127.0.0.1:8000/uploads/{}", urlencoding::encode(&playable)),
        "analysis_url": format!("http://127.0.0.1:8000/outputs/{}", urlencoding::encode(&out_name)),
        "elapsed_sec": result.elapsed_sec,
        "avg_fps": result.avg_fps,
        "ms_per_frame": round_n(1000.0 / result.avg_fps.max(0.1), 1),
        "jitter_px": jitter_px,
        "summary": summary,
    });
    Ok((resp, result))
}

// ============================================================================
// HTTP HANDLERS
// ============================================================================
async fn health() -> impl IntoResponse {
    Json(json!({
        "status": "ok",
        "backend": "rust-axum",
        "device": OV_DEVICE,
        "models": get_available_models(),
        "player_models": get_available_player_models(),
    }))
}

async fn list_models() -> impl IntoResponse {
    let default_file = ensure_default_video();
    let playable = default_file.as_deref().map(ensure_browser_playable_video);
    Json(json!({
        "models": get_available_models(),
        "player_models": get_available_player_models(),
        "videos": list_available_videos(),
        "default_video": {
            "filename": default_file,
            "video_url": playable.map(|p| format!("http://127.0.0.1:8000/uploads/{}", urlencoding::encode(&p))),
        },
    }))
}

#[derive(Deserialize)]
struct FilenameQuery {
    filename: String,
}

async fn select_video(Query(q): Query<FilenameQuery>) -> Result<Json<Value>, (StatusCode, String)> {
    stage_video_to_uploads(&q.filename)?;
    let playable = ensure_browser_playable_video(&q.filename);
    Ok(Json(json!({
        "filename": q.filename,
        "video_url": format!("http://127.0.0.1:8000/uploads/{}", urlencoding::encode(&playable)),
    })))
}

#[derive(Deserialize)]
struct AnalyzeQuery {
    #[serde(default = "default_model_id")]
    model_id: String,
    #[serde(default = "default_player_model_id")]
    player_model_id: String,
}

#[derive(Deserialize)]
struct AnalyzeExistingQuery {
    filename: String,
    #[serde(default = "default_model_id")]
    model_id: String,
    #[serde(default = "default_player_model_id")]
    player_model_id: String,
}

fn default_model_id() -> String {
    "model_D".to_string()
}
fn default_player_model_id() -> String {
    "auto".to_string()
}

async fn analyze_upload(
    State(state): State<Arc<AppState>>,
    Query(q): Query<AnalyzeQuery>,
    mut multipart: Multipart,
) -> Result<Json<Value>, (StatusCode, String)> {
    let mut saved_name: Option<String> = None;
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| (StatusCode::BAD_REQUEST, format!("Multipart error: {e}")))?
    {
        if field.name() == Some("file") {
            let fname = field
                .file_name()
                .unwrap_or("upload.mp4")
                .to_string();
            let data = field
                .bytes()
                .await
                .map_err(|e| (StatusCode::BAD_REQUEST, format!("Read error: {e}")))?;
            let dst = PATHS.uploads_dir.join(&fname);
            std::fs::write(&dst, &data)
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("Write error: {e}")))?;
            saved_name = Some(fname);
            break;
        }
    }
    let Some(filename) = saved_name else {
        return Err((StatusCode::BAD_REQUEST, "No file uploaded".to_string()));
    };

    let mid = q.model_id;
    let pmid = q.player_model_id;
    let (resp, _) = tokio::task::spawn_blocking(move || {
        run_analysis_sync(&state, &filename, &mid, false, &pmid)
    })
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("Task join error: {e}")))??;
    Ok(Json(resp))
}

async fn analyze_existing(
    State(state): State<Arc<AppState>>,
    Query(q): Query<AnalyzeExistingQuery>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let _ = ensure_default_video();
    let filename = q.filename;
    let mid = q.model_id;
    let pmid = q.player_model_id;
    let (resp, _) = tokio::task::spawn_blocking(move || {
        run_analysis_sync(&state, &filename, &mid, false, &pmid)
    })
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("Task join error: {e}")))??;
    Ok(Json(resp))
}

async fn get_gt(Query(q): Query<FilenameQuery>) -> impl IntoResponse {
    Json(load_user_gt(&q.filename))
}

async fn save_gt(
    Query(q): Query<FilenameQuery>,
    Json(payload): Json<Value>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let p = gt_file_path(&q.filename);
    let frames = payload.get("frames").cloned().unwrap_or_else(|| json!({}));
    let frames_count = frames
        .as_object()
        .map(|m| {
            m.values()
                .filter(|v| v.as_object().map(|o| !o.is_empty()).unwrap_or(false))
                .count()
        })
        .unwrap_or(0);
    let data = json!({
        "video": q.filename,
        "frames": frames,
    });
    let text = serde_json::to_string_pretty(&data)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("JSON error: {e}")))?;
    std::fs::write(&p, text)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("Write error: {e}")))?;
    Ok(Json(json!({
        "status": "saved",
        "path": p.to_string_lossy(),
        "frames_count": frames_count,
    })))
}

#[derive(Deserialize)]
struct BenchmarkQuery {
    filename: String,
    #[serde(default)]
    force: bool,
}

async fn benchmark_all(
    State(state): State<Arc<AppState>>,
    Query(q): Query<BenchmarkQuery>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let _ = ensure_default_video();
    let filename = q.filename;
    let force = q.force;

    let resp = tokio::task::spawn_blocking(move || -> Result<Value, (StatusCode, String)> {
        let avail = get_available_models();
        if avail.is_empty() {
            return Err((StatusCode::INTERNAL_SERVER_ERROR, "No models available.".to_string()));
        }
        let user_gt = load_user_gt(&filename);
        let mut rows: Vec<Value> = Vec::new();

        for m in avail {
            let mid = m["id"].as_str().unwrap_or("model_D");
            let (res, result_obj) = run_analysis_sync(&state, &filename, mid, !force, "auto")?;
            let gt_m = evaluate_timeline_against_gt(&result_obj, &user_gt, 320.0);
            rows.push(json!({
                "model_id": res["model_id"],
                "model_label": res["model_label"],
                "schema": res["schema"],
                "analysis_url": res["analysis_url"],
                "elapsed_sec": res["elapsed_sec"],
                "avg_fps": res["avg_fps"],
                "ms_per_frame": res["ms_per_frame"],
                "jitter_px": res["jitter_px"],
                "radar_ok_pct": res["summary"]["radar_ok_pct"],
                "gt_frames_count": gt_m.gt_frames_count,
                "gt_pts_total": gt_m.gt_pts_total,
                "gt_pts_matched": gt_m.gt_pts_matched,
                "gt_recall_pct": gt_m.gt_recall_pct,
                "gt_mean_px": gt_m.gt_mean_px,
                "gt_pck5_pct": gt_m.gt_pck5_pct,
                "gt_pck10_pct": gt_m.gt_pck10_pct,
            }));
        }

        let has_gt = rows.iter().any(|r| !r["gt_mean_px"].is_null());
        if has_gt {
            rows.sort_by(|a, b| {
                let ea = a["gt_mean_px"].as_f64().unwrap_or(999.0);
                let eb = b["gt_mean_px"].as_f64().unwrap_or(999.0);
                ea.partial_cmp(&eb)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| {
                        let fa = a["avg_fps"].as_f64().unwrap_or(0.0);
                        let fb = b["avg_fps"].as_f64().unwrap_or(0.0);
                        fb.partial_cmp(&fa).unwrap_or(std::cmp::Ordering::Equal)
                    })
            });
        } else {
            rows.sort_by(|a, b| {
                let ra = a["radar_ok_pct"].as_f64().unwrap_or(0.0);
                let rb = b["radar_ok_pct"].as_f64().unwrap_or(0.0);
                rb.partial_cmp(&ra)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| {
                        let ja = a["jitter_px"].as_f64().unwrap_or(999.0);
                        let jb = b["jitter_px"].as_f64().unwrap_or(999.0);
                        ja.partial_cmp(&jb).unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .then_with(|| {
                        let fa = a["avg_fps"].as_f64().unwrap_or(0.0);
                        let fb = b["avg_fps"].as_f64().unwrap_or(0.0);
                        fb.partial_cmp(&fa).unwrap_or(std::cmp::Ordering::Equal)
                    })
            });
        }

        Ok(json!({
            "filename": filename,
            "has_user_gt": has_gt,
            "leaderboard": rows,
        }))
    })
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("Task join error: {e}")))??;

    Ok(Json(resp))
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    // Ensure lazy paths are initialized
    let _ = &*PATHS;
    let state = Arc::new(AppState::new());

    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);

    let app = Router::new()
        .route("/api/health", get(health))
        .route("/api/models", get(list_models))
        .route("/api/select-video", post(select_video))
        .route("/api/analyze", post(analyze_upload).layer(DefaultBodyLimit::disable()))
        .route("/api/analyze-existing", post(analyze_existing))
        .route("/api/gt", get(get_gt).post(save_gt))
        .route("/api/benchmark-all", post(benchmark_all))
        .route("/api/dataset/items", get(dataset::list_dataset_items))
        .route("/api/dataset/batch-delete", post(dataset::batch_delete_dataset_items))
        .route(
            "/api/dataset/item/:item_id",
            get(dataset::get_dataset_item)
                .post(dataset::update_dataset_item)
                .delete(dataset::delete_dataset_item),
        )
        .nest_service("/uploads", ServeDir::new(&PATHS.uploads_dir))
        .nest_service("/outputs", ServeDir::new(&PATHS.outputs_dir))
        .nest_service("/dataset_images", ServeDir::new(&PATHS.dataset_images_dir))
        .nest_service("/dataset_pc2_images", ServeDir::new(&PATHS.dataset_pc2_images_dir))
        .nest_service("/dataset_hub2_images", ServeDir::new(&PATHS.dataset_hub2_images_dir))
        .nest_service("/benchmark_gt_images", ServeDir::new(&PATHS.benchmark_gt_images_dir))
        .layer(cors)
        .with_state(state);

    let addr = "127.0.0.1:8000";
    tracing::info!(
        "PitchVision Studio Rust backend listening on http://{addr} (workspace: {})",
        PATHS.workspace_root.display()
    );
    let listener = tokio::net::TcpListener::bind(addr).await.unwrap();
    axum::serve(listener, app).await.unwrap();
}
