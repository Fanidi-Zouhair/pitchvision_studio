# ⚽ PitchVision Studio — Complete Architecture, Benchmarks & Engineering Handbook

**AI-Powered Football Broadcast Analytics: 33-Keypoint Pitch Calibration, 2D FIFA Tactical Radar, Player Detection & Tracking, Jersey Team Classification, GT Test Lab, and Dataset Curator.**

This repository documents the full evolution of **PitchVision Studio** — from the original **Python + React** prototype and **12-model accuracy suite**, through **4 native systems rewrites** (**Rust**, **C++20**, **Zig + Flutter**), all the way to the **`best_pitchvision/` Hybrid Ultimate** engine achieving **`124.1 FPS`** end-to-end on full 1080p broadcast matches on an **Intel Core Ultra 5 135U** laptop (`iGPU + NPU`).

---

## 📋 Table of Contents
1. [Hardware & Software Stack](#-hardware--software-stack)
2. [Repository Map (All 5 Implementations)](#-repository-map-all-5-implementations)
3. [System Architecture & Pipeline](#-system-architecture--pipeline)
4. [12-Model Static Accuracy & Speed Leaderboard (Earlier Benchmark Suite)](#-12-model-static-accuracy--speed-leaderboard-earlier-benchmark-suite)
5. [Multi-Language & Optimization Benchmarks (All Runs)](#-multi-language--optimization-benchmarks-all-runs)
   - [Full ~8-Minute 1080p Match (`11,695` frames) — Complete Progression](#1-full-8-minute-1080p-match-11695-frames--complete-progression)
   - [Short Clip (`Video Project 2.mp4`, `196` frames) + User GT Accuracy](#2-short-clip-video-project-2mp4-196-frames--user-gt-accuracy)
6. [Deep Dive: `best_pitchvision/` Hybrid Ultimate](#-deep-dive-best_pitchvision-hybrid-ultimate)
7. [Key Engineering Findings & Lessons Learned](#-key-engineering-findings--lessons-learned)
8. [Available Models (FP16 & NNCF INT8)](#-available-models-fp16--nncf-int8)
9. [Quick Start & Build Commands (Every Stack)](#-quick-start--build-commands-every-stack)
10. [API Reference & `curl.exe` Examples](#-api-reference--curlexe-examples)

---

## 💻 Hardware & Software Stack

All benchmarks in this handbook were measured on the same machine:

| Component | Version / Spec |
|---|---|
| **OS** | Windows 11 (x64) |
| **CPU** | Intel Core Ultra 5 135U |
| **Accelerators** | Intel Graphics (iGPU) + Intel AI Boost (NPU) |
| **AI Runtime** | OpenVINO `2026.4.1` (`openvino_c.dll` + `.ov_cache`) |
| **Quantization** | OpenVINO NNCF `3.5.0` (MIXED INT8 PTQ + Fast Bias Correction) |
| **Video Decode** | FFmpeg `8.1` (`-threads 4`, `fast_bilinear` pipe to `960×544` BGR24) |
| **C++ Toolchain** | WinLibs MinGW-w64 GCC `16.2.0` + OpenMP `5.2` + CMake `4.4.4` + Ninja `1.13.2` |
| **Rust Toolchain** | `rustc 1.100.1` (`stable-x86_64-pc-windows-gnu`) |
| **Zig Toolchain** | Zig `0.17.1` (`-Doptimize=ReleaseFast`, `@Vector` SIMD) |
| **Web / Mobile** | Node `v24.11.1`, Vite `6.4.6`, SolidJS, React, Flutter `3.50.3` / Dart `3.14.3` |
| **Python** | Python `3.14.0` + FastAPI |

---

## 🗂 Repository Map (All 5 Implementations)

| Folder | Backend | Frontend | Binary / Bundle | Status & Best Role |
|---|---|---|---|---|
| **`best_pitchvision/`** | **C++20 + OpenMP 5.2 + LTO + Zig SimCC + Rust Homography + NNCF INT8** | **SolidJS + TypeScript** | `pitchvision-best.exe` (5.7 MB standalone) / `23.6 kB` gz | 🏆 **Production Winner (`124.1 FPS`, 100% API parity)** |
| `cpp/` | C++20 (`cpp-httplib` + `nlohmann/json` + OpenMP 5.2) | SolidJS + TypeScript | `pitchvision-backend-cpp.exe` | Clean pure C++20 baseline (`88.2 FPS`) |
| `rust/` | Rust (`axum` + `tokio` + `nalgebra` + `rayon`) | SolidJS + TypeScript | `pitchvision-backend.exe` | Highest Radar OK (`65.6%`) via multi-hypothesis remap |
| `zig_flutter/` | Zig `0.17.1` (`@Vector` SIMD + WinSock2) | Flutter `3.50.3` Web (`CustomPainter`, Wasm-ready) | `pitchvision-backend-zig.exe` (**399 KB**) | Smallest binary + fastest raw post-proc (`3.80s`*) |
| `backend/` + `frontend/` | Python `3.14` (FastAPI + OpenCV + NumPy) | React + Vite | Python scripts | Original reference implementation + model/upload storage |
| `benchmark_suite/` | Python benchmark runner + GT frames | — | — | 12-model static & multi-clip evaluation suite |
| `dataset_hub/`, `dataset_hub2/`, `portable_annotator_pc2/` | PnLCalib teacher & curation datasets | — | — | Training & annotation datasets |

---

## 🏗 System Architecture & Pipeline

```mermaid
flowchart LR
    V["1080p Broadcast Video"] --> FF["Single-Pass FFmpeg Pipe<br/>960x544 BGR24 (~1,400-1,695 FPS)"]
    FF --> CUT["Strided L1 Scene-Cut<br/>Detector"]
    FF -->|"Adaptive kp_stride=2<br/>+ scene cuts"| KP["Pitch Pose (model_F1 FP16)<br/>OpenVINO GPU+NPU Work-Stealing"]
    FF -->|"pv_stride=2<br/>+ scene cuts"| PV["Player Det (pvdet_A1 INT8)<br/>OpenVINO GPU+NPU Work-Stealing"]
    KP --> SIMCC["33-Bin Local Exp SimCC<br/>+ Shot-Aware Interpolation"]
    SIMCC --> SMOOTH["Zero-Lag Huber Quadratic<br/>Keypoint Smoother"]
    SMOOTH --> HOM["Multi-Hypothesis RANSAC +<br/>9x9 Jacobi DLT + Huber IRLS +<br/>Optical-Flow Bridge"]
    PV --> TEAM["CIE-Lab (sRGB LUT) + HSV Mask<br/>+ K-Means++ (A / B / REF)"]
    HOM --> PROJ["2D FIFA Pitch Projection<br/>+ Bidirectional Box Interp<br/>+ Persistent Track IDs"]
    TEAM --> PROJ
    PROJ --> JSON["Direct snprintf JSON Writer<br/>+ Per-Stage Timings"]
    JSON --> UI["SolidJS / Flutter 60fps UI<br/>Canvas2D Overlay + 2D Radar"]
```

### Core UI Tabs (100% Parity Across React, SolidJS & Flutter)
1. **Studio & 2D Tactical Radar**: Video selector/upload, pitch model selector (including `model_F1` FP16 & INT8), player model selector (including `pvdet_A1_int8`), team-colored bounding boxes (`A` / `B` / `REF`), FIFA pitch wireframe overlay, keypoint & outlier toggles, 60fps synced 2D Radar, and per-stage timing breakdown (`decode`, `keypoints`, `players`, `post`, `total`).
2. **Test Lab**: Interactive User GT keypoint annotator (click/drag/delete/copy model predictions/save GT) + multi-model benchmark leaderboard (`mean_px`, `PCK@5`, `PCK@10`, `recall`, `jitter_px`).
3. **Dataset Curator**: Multi-source browser (`benchmark`, `hub2`, `pc1`, `pc2`), search, min/max keypoint filtering, multi-select batch delete, zoom/pan canvas editor, and P1..P33 keypoint palette.

---

## 🎯 12-Model Static Accuracy & Speed Leaderboard (Earlier Benchmark Suite)

From [benchmark_suite/OPTIMIZATION_FINDINGS.md](benchmark_suite/OPTIMIZATION_FINDINGS.md) — evaluated on **93 static frames / 968 visible ground-truth points** (recall-aware `pck10_gt` where **missed points are included in the denominator**) paired with stored Python full-pipeline short-clip FPS:

| Model | Static `PCK@10` (misses included) | GT Coverage | Matched Mean Error (px) | Python Short-Clip FPS (baseline) | Recommended Use |
|---|---:|---:|---:|---:|---|
| **Ensemble F** (`F1+F2+F3`) | **80.2%** | **99.0%** | **10.40** | 14.6 | Offline maximum accuracy / anti-jitter |
| **Model F3** (ConvNeXt-Tiny) | 77.5% | **99.0%** | 11.57 | 28.0 | High-accuracy single model |
| **Model F1** (RepViT-M0.9) | **75.3%** | 98.9% | 11.39 | **52.3** | 🏆 **Best speed/accuracy balance (Production Default)** |
| **Model F2** (RepViT-M1.5) | 75.3% | 98.6% | 11.10 | 36.3 | Mid-tier RepViT |
| Model B (ResNet34 Mask) | 57.9% | 96.6% | 14.68 | 69.4 | Legacy |
| Ensemble ABCDE | 57.5% | 98.8% | 13.74 | 15.4 | Legacy ensemble |
| Ensemble EDA | 55.9% | 98.5% | 13.61 | 28.7 | Legacy ensemble |
| Model A (ResNet34 Vision) | 53.5% | 97.3% | 14.59 | 69.1 | Legacy |
| Model E (V2 Master RepViT) | 53.1% | 96.3% | 14.05 | 65.5 | Legacy (low jitter `0.92px`) |
| Model C (ResNet34 Heatmap) | 48.7% | 96.5% | 15.08 | 57.9 | Legacy |
| Model D (SimCC 1D 3.7M) | 40.1% | 97.2% | 16.25 | 66.4 | Ultra-fast / low-res only (`168.2 FPS` low-res) |
| Legacy 39 (`best_pose_pro_320`) | 22.6% | 57.4% | 223.69 | 70.0 | Deprecated 39-pt schema |

> **Measurement Correction Finding:** Earlier benchmark runs excluded missed keypoints from `PCK`/`mean_px`, artificially inflating low-recall models. All modern evaluations use `gt_coverage_pct` and `pck5_gt`/`pck10_gt` with all labeled GT points in the denominator.

---

## 🚀 Multi-Language & Optimization Benchmarks (All Runs)

### 1. Full ~8-Minute 1080p Match (`11,695` frames) — Complete Progression
- **Video:** `ملخص ｜ حسنية أكادير - وداد تمارة ｜ البطولة الاحترافية «إنوي» ｜ الجولة 9 [SMrVRXsjsxE].mp4`
- **Specs:** `1920×1080`, `23.976 FPS`, `487.78s` (~8m 08s), `11,695` frames, dual `Intel GPU + NPU`.

| Rank | Configuration | Total Time | End-to-End FPS | Speedup vs Python | Decode | Keypoints | Players | Post (`ms/f`) | Radar OK | Jitter | Teams (`A / B / REF`) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 🥇 **1** | **Golden Combo** (`best_pitchvision`: `model_F1` FP16 + `pvdet_A1_int8` + `kp_stride=2`) | **94.24s** | **124.1** | **1.64× (-60.0s)** | 8.43s (`1,386.9 FPS`) | **85.52s** (`69.7 FPS`, 5,961f) | **85.93s** (`68.8 FPS`, 5,914f) | 6.82s (`0.58`) | 61.7% | **6.78px** | Full `A/B/REF` |
| 🥈 **2** | **Full INT8** (`best_pitchvision`: `model_F1_int8` + `pvdet_A1_int8` + `kp_stride=2`) | 103.43s | 113.1 | 1.49× (-50.8s) | 8.46s (`1,383.1 FPS`) | 94.21s (`63.3 FPS`, 5,961f) | 94.46s (`62.6 FPS`, 5,914f) | 7.19s (`0.61`) | 56.2% | 4.48px | `44755 / 42099 / 2948` |
| 🥉 **3** | **Best Hybrid + `kp_stride=2`** (`model_F1` FP16 + `pvdet_A1` FP16) | 119.88s | 97.6 | 1.29× (-34.3s) | 7.96s (`1,470.1 FPS`) | 113.44s (`52.5 FPS`, 5,961f) | 113.90s (`51.9 FPS`, 5,914f) | 4.95s (`0.42`) | 61.7% | 6.78px | Full `A/B/REF` |
| 4 | Best Hybrid (`GPU THROUGHPUT` test, `kp_stride=2` — *reverted*) | 127.37s | 91.8 | 1.21× | 7.83s (`1,493.9 FPS`) | 120.03s (`49.7 FPS`) | 119.06s (`49.7 FPS`) | 6.30s (`0.54`) | 61.8% | 6.77px | Full `A/B/REF` |
| 5 | **Best Hybrid (`kp_stride=1`, FP16)** | 131.53s | 88.9 | 1.17× (-22.7s) | **6.90s (`1,694.7 FPS`)** | 126.31s (`92.6 FPS`, 11,695f) | 126.39s (`46.8 FPS`, 5,914f) | 4.14s (`0.35`) | 62.1% | 8.82px | `48749 / 52339 / 2610` |
| 6 | **C++20** (`cpp/backend`, FP16, `kp_stride=1`) | 132.64s | 88.2 | 1.16× (-21.6s) | 6.94s (`1,684.3 FPS`) | 127.48s (`91.7 FPS`) | 127.57s (`46.4 FPS`) | 4.06s (`0.35`) | 62.0% | — | `48874 / 52269 / 2600` |
| 7 | **Zig `0.17.1`** (`zig_flutter/backend`, FP16, `kp_stride=1`) | 138.48s | 84.5 | 1.11× (-15.7s) | 9.04s (`1,294.2 FPS`) | 133.59s (`87.5 FPS`) | 133.69s (`44.2 FPS`) | **3.80s (`0.32`)\*** | 60.9% | — | skipped on long clips\* |
| 8 | **Rust** (`rust/backend`, FP16, `kp_stride=1`) | 139.33s | 83.9 | 1.11× (-14.9s) | 17.92s (`652.7 FPS`) | 133.34s (`87.7 FPS`) | 133.44s (`44.3 FPS`) | 4.91s (`0.42`) | **65.6%** | — | `48617 / 54063 / 2582` |
| 9 | **Python** (`backend/`, FP16, `kp_stride=1`) | 154.22s | 75.8 | 1.00× | 52.31s (`223.6 FPS`) | 139.30s (`84.0 FPS`) | 139.35s (`42.4 FPS`) | 13.86s (`1.19`) | 61.3% | — | `48156 / 52589 / 2555` |

*\*Note: Zig's `3.80s` full-match post-processing skipped CIE-Lab team snapshot storage on long clips (`max_kf_store == 0`), emitting `'P'` instead of `'A'/'B'/'REF'`.*

---

### 2. Short Clip (`Video Project 2.mp4`, `196` frames) + User GT Accuracy
- **Specs:** `1920×1080`, `196` frames, warm cache; User GT (`Video Project 2_user_gt.json`) has **31 annotated frames / 252 GT points**.

| Backend / Config | Warm Time | FPS | Decode | Keypoints | Players | Post | Radar OK | Jitter | User GT (`512×288` scale) | Teams (`A / B / REF`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **Python (FP16)** | **3.05s** | **64.3** | 1.54s (`127.1 FPS`) | 2.49s (`78.7 FPS`) | 2.59s (`38.2 FPS`) | **0.38s** | 100% | — | `250/252` (`99.2%`), mean `2.16px`, `PCK@5 93.2%`, `PCK@10 100%` | `2272 / 1273 / 124` |
| **Rust (FP16)** | 4.30s | 45.6 | 0.38s (`519.6 FPS`) | 2.22s (`88.5 FPS`) | 2.30s (`43.0 FPS`) | 1.00s | 100% | 0.25px | `250/252`, mean `2.19px` | `2073 / 1437 / 141` |
| **Best Hybrid (FP16, stride=1)** | 4.31s | 45.5 | **0.23s (`859.7 FPS`)** | **2.14s (`91.5 FPS`)** | 2.25s (`44.0 FPS`) | 1.03s | 100% | 0.25px | Matches C++20/Python | Full `A/B/REF` |
| **C++20 (FP16)** | 4.37s | 44.9 | 0.28s (`688.8 FPS`) | 2.23s (`87.9 FPS`) | 2.33s (`42.5 FPS`) | 1.02s | 100% | 0.25px | `250/252`, mean `2.18px` | `2035 / 1476 / 144` |
| **Zig 0.17.1 (FP16)** | 4.43s | 44.2 | 0.30s (`651.8 FPS`) | 2.28s (`86.1 FPS`) | 2.33s (`42.1 FPS`) | 1.08s | 96.4% | — | `252/252` (`100%`), mean `3.08px`, `PCK@10 98.8%` | `1999 / 1434 / 131` |
| **Best Hybrid (FP16, `kp_stride=2`)** | 4.45s | 44.0 | 0.26s (`750.5 FPS`) | 1.57s (`62.9 FPS`, 99f) | 2.06s (`48.0 FPS`, 99f) | 1.19s | 100% | **0.17px** | `252/252` (`100%`), mean `3.15px`, `PCK@10 98.8%` | Full `A/B/REF` |
| **Best Hybrid (Full INT8, `kp_stride=2`)** | 4.79s | 40.9 | 0.42s (`467.4 FPS`) | 1.46s (`67.8 FPS`, 99f) | **1.66s (`59.6 FPS`, 99f)** | 1.62s | 100% | 0.36px | `237/252` (`94.0%`), mean `4.58px`, `PCK@10 93.7%` | `1941 / 1460 / 114` |

*(Why is Python slightly faster on the tiny 196-frame clip? Short clips are dominated by one-time FFmpeg process spawn + OpenMP thread-pool spin-up; on any real match >30 seconds, native `best_pitchvision` pulls ahead massively — up to **1.64× faster**!)*

---

## 🏆 Deep Dive: `best_pitchvision/` Hybrid Ultimate

`best_pitchvision/` merges every winning technique discovered across all 4 languages:

| Source | Technique Ported Into `best_pitchvision/` | File |
|---|---|---|
| **C++20** | GCC `16.2` `-O3 -march=native -ffast-math -flto=auto` + OpenMP `5.2` parallel post-processing + zero-copy `OutputView` + `snprintf` JSON writer + 100% API parity | [CMakeLists.txt](best_pitchvision/backend/CMakeLists.txt), [main.cpp](best_pitchvision/backend/src/main.cpp) |
| **Zig** | 33-bin local-window SimCC decoder (single vectorizable `argmax` scan + `expf` only on `peak_idx ± 16`, eliminating **~97% of `expf` calls** with mathematically identical output) | [pitch_detector.hpp](best_pitchvision/backend/src/pitch_detector.hpp) |
| **Rust** | Multi-hypothesis homography `apply_remap` + score-ranked selection (`inliers*100 - reproj_px*1.5`) + 9×9 Jacobi normal equations + Huber IRLS + Lucas-Kanade optical-flow bridge | [homography.hpp](best_pitchvision/backend/src/homography.hpp) |
| **Adaptive Stride** | `kp_stride = 2` with shot-aware bidirectional keypoint interpolation (never blends across scene cuts; automatically runs full-rate around cuts) | [pipeline.hpp](best_pitchvision/backend/src/pipeline.hpp) |
| **NNCF INT8** | `pvdet_A1_fused_int8.xml` (MIXED INT8 PTQ + Fast Bias Correction on 146 calibration frames) paired with `model_F1` FP16 | [config.hpp](best_pitchvision/backend/src/config.hpp) |
| **SolidJS** | Zero-VDOM signal-driven UI (`23.6 kB` gzipped), 60fps `requestVideoFrameCallback` Canvas2D + 2D Tactical Radar | [best_pitchvision/frontend/](best_pitchvision/frontend/) |

---

## 🧠 Key Engineering Findings & Lessons Learned

1. **97% of wall time is AI Inference — optimize models & scheduling, not CPU glue.**
   Once decode (`6.9s`, overlapped) and post-processing (`4.1s`) were moved to native C++20/OpenMP, Stage 1 inference (`model_F1` + `pvdet_A1`) accounted for **97%** of total runtime. Further speedups came exclusively from `kp_stride=2` and INT8 quantization of `pvdet_A1`.
2. **Mixed precision across models beats uniform INT8 (`124.1 FPS` vs `113.1 FPS`).**
   - `pvdet_A1` (`960×544` detection backbone) loves NNCF INT8: jumped from **`46.8` → `68.8 FPS`** on keyframes with clean `A/B/REF` team separation.
   - `model_F1` (`512×288` SimCC 1D coordinate heads) is sensitive to INT8 (`Radar OK` dropped `61.7%` → `56.2%`, `mean_px` rose `3.15px` → `4.58px`) AND ran *slower* in INT8 due to extra dequantize ops on GPU.
   - **Rule:** Keep **coordinate/SimCC regressors in FP16**, quantize **high-res object detectors (`960×544`) to INT8**.
3. **Intel iGPU `PERFORMANCE_HINT=LATENCY` beats `THROUGHPUT` when 2 models share the iGPU.**
   Switching GPU to `THROUGHPUT` regressed full-match time from `119.88s` → `127.37s` (`-7.5s`) because OpenVINO spawned multiple GPU execution streams per model that thrashed the shared iGPU L3 cache. `GPU=LATENCY (4 ireq)` + `NPU=THROUGHPUT (optimal 4–8 ireq)` is consistently fastest.
4. **Adaptive `kp_stride = 2` improves BOTH speed AND smoothness.**
   Cutting keypoint inference in half (`11,695` → `5,961` frames) with shot-aware interpolation reduced temporal jitter by **-23%** on the full match (`8.82px` → `6.78px`) and **-32%** on the short clip (`0.25px` → `0.17px`) while keeping `Radar OK` at `61.7%` / `100%`.
5. **9×9 Normal-Equation Eigendecomposition > Thin SVD for 4-pt / N-pt DLT.**
   In Rust (`nalgebra`), thin SVD on `8×9` matrices panicked on `n == 4`. Switching to stack-allocated `9×9` `A^T A` symmetric eigendecomposition (Jacobi in C++/Zig, `SMatrix<f64,9,9>::symmetric_eigen()` in Rust) is both crash-proof and significantly faster.
6. **OpenVINO `2026.4.1` C API & Windows Packaging Gotchas:**
   - Non-variadic property functions are `ov_core_set_properties` and `ov_core_compile_model_props` (taking `ov_property_t`).
   - MinGW GCC OpenMP executables statically linked with `-static-libgcc -static-libstdc++` still require `libgomp-1.dll`, `libwinpthread-1.dll`, `libgcc_s_seh-1.dll`, and `libdl.dll` alongside the `.exe` for true standalone execution (already bundled in `best_pitchvision/backend/build/`).
   - For long percent-encoded UTF-8 (Arabic) query strings against `cpp-httplib`, use `curl.exe -X POST` rather than PowerShell `Invoke-RestMethod`.

---

## 📦 Available Models (FP16 & NNCF INT8)

All models live in `backend/models/` (auto-discovered by every backend):

| Model ID | File(s) | Input | Precision | Notes |
|---|---|---|---|---|
| `model_F1` | `model_F1_fused_fp16.xml` | `512×288` | FP16 | 🏆 Best pitch model for Golden Combo |
| `model_F1_int8` | `model_F1_fused_int8.xml` | `512×288` | NNCF INT8 | Experimental INT8 SimCC |
| `model_F2` / `model_F3` | `model_F2_fused_fp16.xml`, `model_F3_fp16.xml` | `512×288` | FP16 | Higher-capacity RepViT-M1.5 / ConvNeXt-Tiny |
| `ensemble_F` | `F1 + F2 + F3` | `512×288` | FP16 | Highest static accuracy (`80.2% PCK@10`) |
| `pvdet_A1_int8` | `pvdet_A1_fused_int8.xml` | `960×544` | NNCF INT8 | 🏆 Fastest player detector (`68.8 FPS` keyframes) |
| `pvdet_A1` | `pvdet_A1_fused_fp16.xml` | `960×544` | FP16 | Balanced FP16 player detector |
| `pvdet_A2` / `pvdet_A3` | `pvdet_A2_fused_fp16.xml`, `pvdet_A3_fused_fp16.xml` | `960×544` | FP16 | Heavier RepViT-M1.5 / ConvNeXt-Tiny detectors |
| `model_A..E`, `legacy_39` | `model_*_fp16.xml`, `best_pose_pro_320_fp16.xml` | `320×320`–`512×288` | FP16 | Legacy comparison models |

---

## 🛠 Quick Start & Build Commands (Every Stack)

### 🏆 1. Run `best_pitchvision/` (Recommended — 124.1 FPS)
```powershell
cd c:\Users\hp\Documents\pitchvision-studio\best_pitchvision
.\start.ps1
```
- **Rebuild Backend (C++20 + OpenMP + LTO):**
```powershell
$mingw = "C:\Users\hp\AppData\Local\Microsoft\WinGet\Packages\BrechtSanders.WinLibs.POSIX.UCRT_Microsoft.Winget.Source_8wekyb3d8bbwe\mingw64\bin"
$env:PATH = "$mingw;$env:PATH"
cd c:\Users\hp\Documents\pitchvision-studio\best_pitchvision\backend
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```
- **Rebuild Frontend (SolidJS):**
```powershell
cd c:\Users\hp\Documents\pitchvision-studio\best_pitchvision\frontend
npm ci && npm run build
```

### 2. Rust + SolidJS (`rust/`)
```powershell
cd c:\Users\hp\Documents\pitchvision-studio\rust\backend
cargo build --release
.\target\release\pitchvision-backend.exe
```

### 3. Zig + Flutter (`zig_flutter/`)
```powershell
# Zig 0.17.1 Backend (399 KB ReleaseFast binary)
cd c:\Users\hp\Documents\pitchvision-studio\zig_flutter\backend
zig build -Doptimize=ReleaseFast
.\zig-out\bin\pitchvision-backend-zig.exe

# Flutter 3.50.3 Web Frontend (Wasm-ready)
cd c:\Users\hp\Documents\pitchvision-studio\zig_flutter\frontend
C:\src\flutter\bin\flutter.bat pub get
C:\src\flutter\bin\flutter.bat build web --release
```

### 4. Python Benchmark Suite (`benchmark_suite/`)
```powershell
# Full 12-model suite
python benchmark_suite\run_benchmark.py --output benchmark_suite\benchmark_results_current.json

# Recall-aware static accuracy only
python benchmark_suite\run_benchmark.py --static-only --output benchmark_suite\benchmark_results_accuracy_current.json
```

---

## 📡 API Reference & `curl.exe` Examples

All backends listen on `http://127.0.0.1:8000` with full CORS enabled:

### Health & Available Models
```powershell
curl.exe -s http://127.0.0.1:8000/api/health
curl.exe -s http://127.0.0.1:8000/api/models
```

### Analyze Video — Golden Combo (`124.1 FPS`)
```powershell
# Short clip
curl.exe -s -X POST "http://127.0.0.1:8000/api/analyze-existing?filename=Video%20Project%202.mp4&model_id=model_F1&player_model_id=pvdet_A1_int8"

# Full ~8m Arabic-filename match (URL-encoded)
$enc = [uri]::EscapeDataString("ملخص ｜ حسنية أكادير - وداد تمارة ｜ البطولة الاحترافية «إنوي» ｜ الجولة 9 [SMrVRXsjsxE].mp4")
curl.exe -s -X POST "http://127.0.0.1:8000/api/analyze-existing?filename=$enc&model_id=model_F1&player_model_id=pvdet_A1_int8"
```

### Example Response Snippet (`timings` + `summary`)
```json
{
  "model_id": "model_F1",
  "player_model": "pvdet_A1_fused_int8.xml",
  "elapsed_sec": 94.24,
  "avg_fps": 124.1,
  "jitter_px": 6.78,
  "summary": {
    "total_frames": 11695,
    "radar_ok_pct": 61.7,
    "tracked_players": 4912
  },
  "timings": {
    "decode":    { "total_sec": 8.43,  "fps": 1386.9 },
    "keypoints": { "span_sec": 85.52,  "fps": 69.7, "frames": 5961 },
    "players":   { "span_sec": 85.93,  "fps": 68.8, "frames": 5914 },
    "post_sec": 6.82,
    "total_sec": 94.24
  }
}
```

### User GT & Dataset Curator Endpoints
```powershell
# Fetch saved User GT annotations
curl.exe -s "http://127.0.0.1:8000/api/gt?filename=Video%20Project%202.mp4"

# List Dataset Curator items (sources: benchmark | hub2 | pc1 | pc2)
curl.exe -s "http://127.0.0.1:8000/api/dataset/items?source=benchmark"
```
