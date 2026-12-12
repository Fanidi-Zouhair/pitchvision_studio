//! Dataset Curator API handlers (`/api/dataset/*`).

use crate::config::get_dataset_paths;
use axum::extract::{Path as AxumPath, Query};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Json};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::path::Path;

#[derive(Deserialize)]
pub struct ListQuery {
    #[serde(default = "default_page")]
    pub page: usize,
    #[serde(default = "default_page_size")]
    pub page_size: usize,
    #[serde(default)]
    pub min_kpts: usize,
    #[serde(default = "default_max_kpts")]
    pub max_kpts: usize,
    #[serde(default)]
    pub search: String,
    #[serde(default = "default_source")]
    pub source: String,
}

#[derive(Deserialize)]
pub struct SourceQuery {
    #[serde(default = "default_source")]
    pub source: String,
}

fn default_page() -> usize {
    1
}
fn default_page_size() -> usize {
    50
}
fn default_max_kpts() -> usize {
    33
}
fn default_source() -> String {
    "pc1".to_string()
}

fn count_visible_kpts(lbl_path: &Path) -> usize {
    let Ok(text) = std::fs::read_to_string(lbl_path) else {
        return 0;
    };
    let parts: Vec<&str> = text.split_whitespace().collect();
    if parts.len() < 5 {
        return 0;
    }
    let kpt_vals = &parts[5..];
    let mut cnt = 0usize;
    let mut ki = 0usize;
    while ki + 2 < kpt_vals.len() {
        if let Ok(v) = kpt_vals[ki + 2].parse::<f64>() {
            if (v as i32) > 0 {
                cnt += 1;
            }
        }
        ki += 3;
    }
    cnt
}

pub async fn list_dataset_items(Query(q): Query<ListQuery>) -> impl IntoResponse {
    let page = q.page.max(1);
    let page_size = q.page_size.clamp(10, 200);
    let (images_dir, labels_dir, _, url_prefix) = get_dataset_paths(&q.source);
    if !images_dir.exists() {
        return Json(json!({
            "source": q.source,
            "total": 0,
            "page": page,
            "page_size": page_size,
            "total_pages": 1,
            "items": []
        }));
    }

    let mut img_files: Vec<String> = match std::fs::read_dir(images_dir) {
        Ok(rd) => rd
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().to_string_lossy().into_owned();
                let low = name.to_lowercase();
                if low.ends_with(".jpg") || low.ends_with(".png") || low.ends_with(".jpeg") {
                    Some(name)
                } else {
                    None
                }
            })
            .collect(),
        Err(_) => Vec::new(),
    };
    img_files.sort();

    let search_lower = q.search.trim().to_lowercase();
    let mut items = Vec::new();
    for f in img_files {
        if !search_lower.is_empty() && !f.to_lowercase().contains(&search_lower) {
            continue;
        }
        let stem = Path::new(&f)
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let lbl_path = labels_dir.join(format!("{stem}.txt"));
        let kpts_count = count_visible_kpts(&lbl_path);
        if kpts_count < q.min_kpts || kpts_count > q.max_kpts {
            continue;
        }
        let encoded = urlencoding::encode(&f);
        items.push(json!({
            "id": stem,
            "filename": f,
            "image_url": format!("http://127.0.0.1:8000{url_prefix}/{encoded}"),
            "kpts_count": kpts_count,
        }));
    }

    let total = items.len();
    let start = (page - 1) * page_size;
    let paged: Vec<Value> = if start < total {
        items.into_iter().skip(start).take(page_size).collect()
    } else {
        Vec::new()
    };
    let total_pages = ((total + page_size - 1) / page_size).max(1);

    Json(json!({
        "source": q.source,
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
        "items": paged,
    }))
}

pub async fn batch_delete_dataset_items(
    Query(q): Query<SourceQuery>,
    Json(payload): Json<Value>,
) -> impl IntoResponse {
    let ids: Vec<String> = payload
        .get("ids")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();
    if ids.is_empty() {
        return Json(json!({ "deleted_count": 0, "status": "no items specified" }));
    }

    let (images_dir, labels_dir, preview_dir, _) = get_dataset_paths(&q.source);
    let mut deleted_count = 0usize;
    for item_id in ids {
        for (dir, ext) in [
            (images_dir, ".jpg"),
            (images_dir, ".png"),
            (labels_dir, ".txt"),
            (preview_dir, "_preview.jpg"),
        ] {
            let p = dir.join(format!("{item_id}{ext}"));
            if p.exists() {
                let _ = std::fs::remove_file(p);
            }
        }
        deleted_count += 1;
    }

    Json(json!({ "deleted_count": deleted_count, "source": q.source, "status": "ok" }))
}

pub async fn get_dataset_item(
    AxumPath(item_id): AxumPath<String>,
    Query(q): Query<SourceQuery>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let (images_dir, labels_dir, _, url_prefix) = get_dataset_paths(&q.source);
    let mut img_name = format!("{item_id}.jpg");
    let mut img_path = images_dir.join(&img_name);
    if !img_path.exists() {
        img_name = format!("{item_id}.png");
        img_path = images_dir.join(&img_name);
    }
    if !img_path.exists() {
        return Err((
            StatusCode::NOT_FOUND,
            format!("Image not found in {}: {item_id}", q.source),
        ));
    }

    let lbl_path = labels_dir.join(format!("{item_id}.txt"));
    let mut bbox = [0.0_f64, 0.0, 1.0, 1.0];
    let mut keypoints = Map::new();

    if lbl_path.exists() {
        let text = std::fs::read_to_string(&lbl_path)
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("Error reading label: {e}")))?;
        let parts: Vec<&str> = text.split_whitespace().collect();
        if parts.len() >= 5 {
            for i in 0..4 {
                bbox[i] = parts[i + 1].parse::<f64>().unwrap_or(0.0);
            }
            let kpt_vals = &parts[5..];
            for kid in 1..=33usize {
                let idx = (kid - 1) * 3;
                if idx + 2 < kpt_vals.len() {
                    let x = kpt_vals[idx].parse::<f64>().unwrap_or(0.0);
                    let y = kpt_vals[idx + 1].parse::<f64>().unwrap_or(0.0);
                    let v = kpt_vals[idx + 2].parse::<f64>().unwrap_or(0.0) as i32;
                    if v > 0 && (x > 0.0 || y > 0.0) {
                        keypoints.insert(
                            kid.to_string(),
                            json!([(x * 10000.0).round() / 10000.0, (y * 10000.0).round() / 10000.0]),
                        );
                    }
                }
            }
        }
    }

    let encoded = urlencoding::encode(&img_name);
    Ok(Json(json!({
        "id": item_id,
        "source": q.source,
        "filename": img_name,
        "image_url": format!("http://127.0.0.1:8000{url_prefix}/{encoded}"),
        "bbox": bbox,
        "keypoints": keypoints,
    })))
}

pub async fn update_dataset_item(
    AxumPath(item_id): AxumPath<String>,
    Query(q): Query<SourceQuery>,
    Json(payload): Json<Value>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let (_, labels_dir, _, _) = get_dataset_paths(&q.source);
    let lbl_path = labels_dir.join(format!("{item_id}.txt"));

    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let mut parsed: HashMap<usize, (f64, f64)> = HashMap::new();

    if let Some(obj) = payload.get("keypoints").and_then(|v| v.as_object()) {
        for (k, v) in obj {
            if let (Ok(kid), Some(arr)) = (k.parse::<usize>(), v.as_array()) {
                if arr.len() >= 2 {
                    let kx = arr[0].as_f64().unwrap_or(0.0);
                    let ky = arr[1].as_f64().unwrap_or(0.0);
                    parsed.insert(kid, (kx, ky));
                    xs.push(kx);
                    ys.push(ky);
                }
            }
        }
    }

    let (cx, cy, bw, bh) = if !xs.is_empty() && !ys.is_empty() {
        let pad = 0.02;
        let x1 = (xs.iter().copied().fold(f64::INFINITY, f64::min) - pad).max(0.0);
        let y1 = (ys.iter().copied().fold(f64::INFINITY, f64::min) - pad).max(0.0);
        let x2 = (xs.iter().copied().fold(f64::NEG_INFINITY, f64::max) + pad).min(1.0);
        let y2 = (ys.iter().copied().fold(f64::NEG_INFINITY, f64::max) + pad).min(1.0);
        (
            0.5 * (x1 + x2),
            0.5 * (y1 + y2),
            (x2 - x1).max(0.01),
            (y2 - y1).max(0.01),
        )
    } else {
        (0.5, 0.5, 1.0, 1.0)
    };

    let mut parts = vec![
        "0".to_string(),
        format!("{cx:.6}"),
        format!("{cy:.6}"),
        format!("{bw:.6}"),
        format!("{bh:.6}"),
    ];
    for kid in 1..=33usize {
        if let Some(&(kx, ky)) = parsed.get(&kid) {
            parts.push(format!("{kx:.6}"));
            parts.push(format!("{ky:.6}"));
            parts.push("2".to_string());
        } else {
            parts.push("0.000000".to_string());
            parts.push("0.000000".to_string());
            parts.push("0".to_string());
        }
    }
    debug_assert_eq!(parts.len(), 104);
    let content = format!("{}\n", parts.join(" "));
    std::fs::write(&lbl_path, content)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("Failed to write label: {e}")))?;

    Ok(Json(json!({
        "status": "updated",
        "id": item_id,
        "source": q.source,
        "kpts_count": parsed.len(),
    })))
}

pub async fn delete_dataset_item(
    AxumPath(item_id): AxumPath<String>,
    Query(q): Query<SourceQuery>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let (images_dir, labels_dir, preview_dir, _) = get_dataset_paths(&q.source);
    let mut deleted = Vec::new();
    for (dir, ext) in [
        (images_dir, ".jpg"),
        (images_dir, ".png"),
        (labels_dir, ".txt"),
        (preview_dir, "_preview.jpg"),
    ] {
        let p = dir.join(format!("{item_id}{ext}"));
        if p.exists() {
            if std::fs::remove_file(&p).is_ok() {
                deleted.push(format!("{item_id}{ext}"));
            }
        }
    }
    if deleted.is_empty() {
        return Err((
            StatusCode::NOT_FOUND,
            "File not found or already deleted.".to_string(),
        ));
    }
    Ok(Json(json!({
        "status": "deleted",
        "id": item_id,
        "source": q.source,
        "deleted_files": deleted,
    })))
}
