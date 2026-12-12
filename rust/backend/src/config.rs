use once_cell::sync::Lazy;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub const OV_DEVICE: &str = "GPU";
pub const CONF_THRESHOLD: f32 = 0.35;
pub const EMA_ALPHA: f32 = 0.70;
pub const PITCH_L: f32 = 105.0;
pub const PITCH_W: f32 = 68.0;
pub const DEFAULT_VIDEO_PATH: &str = r"C:\Users\hp\Videos\Video Project 2.mp4";
pub const VIDEO_EXTS: &[&str] = &[".mp4", ".webm", ".mkv", ".mov", ".avi", ".m4v"];

pub struct AppPaths {
    pub workspace_root: PathBuf,
    pub models_dir: PathBuf,
    pub ov_cache_dir: PathBuf,
    pub uploads_dir: PathBuf,
    pub outputs_dir: PathBuf,
    pub dataset_images_dir: PathBuf,
    pub dataset_labels_dir: PathBuf,
    pub dataset_preview_dir: PathBuf,
    pub dataset_pc2_images_dir: PathBuf,
    pub dataset_pc2_labels_dir: PathBuf,
    pub dataset_pc2_preview_dir: PathBuf,
    pub dataset_hub2_images_dir: PathBuf,
    pub dataset_hub2_labels_dir: PathBuf,
    pub dataset_hub2_preview_dir: PathBuf,
    pub benchmark_gt_images_dir: PathBuf,
    pub benchmark_gt_labels_dir: PathBuf,
    pub benchmark_gt_preview_dir: PathBuf,
    pub user_videos_dir: PathBuf,
    pub user_downloads_dir: PathBuf,
}

fn find_workspace_root() -> PathBuf {
    // Allow explicit override
    if let Ok(root) = std::env::var("PITCHVISION_ROOT") {
        let p = PathBuf::from(root);
        if p.join("backend").join("models").exists() {
            return p;
        }
    }
    // Walk up from current dir
    if let Ok(mut cur) = std::env::current_dir() {
        for _ in 0..6 {
            if cur.join("backend").join("models").exists() {
                return cur;
            }
            if !cur.pop() {
                break;
            }
        }
    }
    // Walk up from exe dir
    if let Ok(mut cur) = std::env::current_exe() {
        for _ in 0..6 {
            if cur.join("backend").join("models").exists() {
                return cur;
            }
            if !cur.pop() {
                break;
            }
        }
    }
    PathBuf::from(r"C:\Users\hp\Documents\pitchvision-studio")
}

pub static PATHS: Lazy<AppPaths> = Lazy::new(|| {
    let root = find_workspace_root();
    let backend = root.join("backend");
    let models_dir = backend.join("models");
    let ov_cache_dir = models_dir.join(".ov_cache");
    let uploads_dir = backend.join("uploads");
    let outputs_dir = backend.join("outputs");

    let ds_hub = root.join("dataset_hub").join("data");
    let ds_pc2 = root.join("dataset_hub").join("dataPc2");
    let ds_hub2 = root.join("dataset_hub2");
    let bench_gt = root.join("benchmark_suite").join("frames_gt");

    let home = dirs::home_dir().unwrap_or_else(|| PathBuf::from(r"C:\Users\hp"));
    let user_videos_dir = home.join("Videos");
    let user_downloads_dir = home.join("Downloads");

    let paths = AppPaths {
        workspace_root: root,
        models_dir,
        ov_cache_dir,
        uploads_dir,
        outputs_dir,
        dataset_images_dir: ds_hub.join("images"),
        dataset_labels_dir: ds_hub.join("labels"),
        dataset_preview_dir: ds_hub.join("preview"),
        dataset_pc2_images_dir: ds_pc2.join("images"),
        dataset_pc2_labels_dir: ds_pc2.join("labels"),
        dataset_pc2_preview_dir: ds_pc2.join("preview"),
        dataset_hub2_images_dir: ds_hub2.join("images"),
        dataset_hub2_labels_dir: ds_hub2.join("labels"),
        dataset_hub2_preview_dir: ds_hub2.join("preview"),
        benchmark_gt_images_dir: bench_gt.join("images"),
        benchmark_gt_labels_dir: bench_gt.join("labels"),
        benchmark_gt_preview_dir: bench_gt.join("preview"),
        user_videos_dir,
        user_downloads_dir,
    };

    for d in [
        &paths.models_dir,
        &paths.ov_cache_dir,
        &paths.uploads_dir,
        &paths.outputs_dir,
        &paths.dataset_images_dir,
        &paths.dataset_labels_dir,
        &paths.dataset_preview_dir,
        &paths.dataset_pc2_images_dir,
        &paths.dataset_pc2_labels_dir,
        &paths.dataset_pc2_preview_dir,
        &paths.dataset_hub2_images_dir,
        &paths.dataset_hub2_labels_dir,
        &paths.dataset_hub2_preview_dir,
        &paths.benchmark_gt_images_dir,
        &paths.benchmark_gt_labels_dir,
        &paths.benchmark_gt_preview_dir,
    ] {
        let _ = std::fs::create_dir_all(d);
    }

    paths
});

pub fn get_dataset_paths(source: &str) -> (&'static Path, &'static Path, &'static Path, &'static str) {
    match source.to_lowercase().as_str() {
        "benchmark" | "bench" | "frames_gt" => (
            &PATHS.benchmark_gt_images_dir,
            &PATHS.benchmark_gt_labels_dir,
            &PATHS.benchmark_gt_preview_dir,
            "/benchmark_gt_images",
        ),
        "hub2" | "data2" | "dataset_hub2" => (
            &PATHS.dataset_hub2_images_dir,
            &PATHS.dataset_hub2_labels_dir,
            &PATHS.dataset_hub2_preview_dir,
            "/dataset_hub2_images",
        ),
        "pc2" | "datapc2" => (
            &PATHS.dataset_pc2_images_dir,
            &PATHS.dataset_pc2_labels_dir,
            &PATHS.dataset_pc2_preview_dir,
            "/dataset_pc2_images",
        ),
        _ => (
            &PATHS.dataset_images_dir,
            &PATHS.dataset_labels_dir,
            &PATHS.dataset_preview_dir,
            "/dataset_images",
        ),
    }
}

#[derive(Clone)]
pub enum ModelSpec {
    Single(&'static str),
    Ensemble(&'static [(&'static str, f32)]),
}

#[derive(Clone)]
pub struct ModelEntry {
    pub id: &'static str,
    pub label: &'static str,
    pub spec: ModelSpec,
}

#[derive(Clone)]
pub struct PlayerModelEntry {
    pub id: &'static str,
    pub label: &'static str,
    pub files: &'static [&'static str],
}

pub const MODEL_REGISTRY: &[ModelEntry] = &[
    ModelEntry {
        id: "ensemble_F",
        label: "🔥 Ensemble F (F1+F2+F3) — Consensus Famille F (5K • Anti-Jitter)",
        spec: ModelSpec::Ensemble(&[
            ("model_F3_fp16.xml", 1.5),
            ("model_F2_fp16.xml", 1.3),
            ("model_F1_fp16.xml", 1.0),
        ]),
    },
    ModelEntry {
        id: "model_F1",
        label: "🆕 Model F1 — RepViT-M0.9 + FPN + SafeGAU (5K • 512×288)",
        spec: ModelSpec::Single("model_F1_fp16.xml"),
    },
    ModelEntry {
        id: "model_F2",
        label: "🆕 Model F2 — RepViT-M1.5 + FPN + SafeGAU (5K • 512×288)",
        spec: ModelSpec::Single("model_F2_fp16.xml"),
    },
    ModelEntry {
        id: "model_F3",
        label: "🆕 Model F3 — ConvNeXt-Tiny + FPN + SafeGAU (5K • 512×288)",
        spec: ModelSpec::Single("model_F3_fp16.xml"),
    },
    ModelEntry {
        id: "ensemble_ABCDE",
        label: "🔥 Ensemble (A+B+C+D+E) — Consensus 5 Modèles (Anti-Jitter Max)",
        spec: ModelSpec::Ensemble(&[
            ("model_E_fp16.xml", 1.8),
            ("model_D_fp16.xml", 1.3),
            ("model_A_fp16.xml", 1.0),
            ("model_B_fp16.xml", 1.0),
            ("model_C_fp16.xml", 1.0),
        ]),
    },
    ModelEntry {
        id: "ensemble_EDA",
        label: "⚡ Ensemble Rapide (E+D+A) — 3 Architectures (RepViT+SimCC+ResNet)",
        spec: ModelSpec::Ensemble(&[
            ("model_E_fp16.xml", 1.8),
            ("model_D_fp16.xml", 1.2),
            ("model_A_fp16.xml", 1.0),
        ]),
    },
    ModelEntry {
        id: "model_E",
        label: "Model E — V2 Master RepViT-M0.9 + FPN + SafeGAU (512×288)",
        spec: ModelSpec::Single("model_E_fp16.xml"),
    },
    ModelEntry {
        id: "model_D",
        label: "Model D — SimCC 1D (3.7M • Ultra-Fast)",
        spec: ModelSpec::Single("model_D_fp16.xml"),
    },
    ModelEntry {
        id: "model_A",
        label: "Model A — ResNet34 Pure Vision (23.7M)",
        spec: ModelSpec::Single("model_A_fp16.xml"),
    },
    ModelEntry {
        id: "model_B",
        label: "Model B — ResNet34 Mask + Soft Math (23.7M)",
        spec: ModelSpec::Single("model_B_fp16.xml"),
    },
    ModelEntry {
        id: "model_C",
        label: "Model C — ResNet34 Heatmap + Heavy Math (23.7M)",
        spec: ModelSpec::Single("model_C_fp16.xml"),
    },
    ModelEntry {
        id: "legacy_39",
        label: "Legacy — Pro 320 (Old 39-pt Model)",
        spec: ModelSpec::Single("best_pose_pro_320_fp16.xml"),
    },
];

pub const PLAYER_MODEL_REGISTRY: &[PlayerModelEntry] = &[
    PlayerModelEntry {
        id: "pvdet_A2",
        label: "⚽ PVDet-A2 (RepViT-M1.5 • 960×544)",
        files: &["pvdet_A2_fused_fp16.xml", "pvdet_A2_fp16.xml"],
    },
    PlayerModelEntry {
        id: "pvdet_A1",
        label: "⚡ PVDet-A1 (RepViT-M0.9 • 960×544)",
        files: &["pvdet_A1_fused_fp16.xml", "pvdet_A1_fp16.xml"],
    },
    PlayerModelEntry {
        id: "pvdet_A3",
        label: "🎯 PVDet-A3 (ConvNeXt-Tiny • 960×544)",
        files: &["pvdet_A3_fused_fp16.xml", "pvdet_A3_fp16.xml"],
    },
];

pub static NATIVE33_TO_LEGACY39: Lazy<HashMap<i32, i32>> = Lazy::new(|| {
    [
        (1, 17), (2, 16), (3, 31), (4, 35), (5, 11), (6, 10), (7, 12), (8, 15), (9, 36), (10, 37),
        (27, 32), (28, 34), (31, 33),
        (11, 18), (12, 19), (13, 21), (14, 22), (15, 20), (16, 9), (33, 39),
        (22, 1), (21, 2), (20, 23), (19, 27), (18, 7), (17, 8), (24, 3), (23, 28), (26, 6), (25, 29),
        (30, 24), (29, 26), (32, 25),
    ]
    .into_iter()
    .collect()
});

pub fn find_model_entry(model_id: &str) -> Option<&'static ModelEntry> {
    MODEL_REGISTRY.iter().find(|m| m.id == model_id)
}

pub fn find_player_model_entry(pid: &str) -> Option<&'static PlayerModelEntry> {
    PLAYER_MODEL_REGISTRY.iter().find(|m| m.id == pid)
}

pub fn is_video_ext(name: &str) -> bool {
    let lower = name.to_lowercase();
    VIDEO_EXTS.iter().any(|ext| lower.ends_with(ext))
}

pub fn round_n(v: f64, decimals: i32) -> f64 {
    let f = 10_f64.powi(decimals);
    (v * f).round() / f
}

pub fn resolve_fused_xml(xml_path: &Path) -> PathBuf {
    let s = xml_path.to_string_lossy();
    if s.ends_with("_fp16.xml") && !s.ends_with("_fused_fp16.xml") {
        let fused_xml = PathBuf::from(format!("{}_fused_fp16.xml", &s[..s.len() - 9]));
        let fused_bin = fused_xml.with_extension("bin");
        if fused_xml.exists() && fused_bin.exists() {
            return fused_xml;
        }
    }
    xml_path.to_path_buf()
}
