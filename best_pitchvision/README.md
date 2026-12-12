# PitchVision Studio — `best_pitchvision/` (Hybrid Ultimate)

Combines the best verified components and optimizations across all 4 language rewrites:

- **Core Backend (C++20 + OpenMP 5.2 + LTO `-flto=auto -O3 -march=native`)**: Dual Intel `GPU + NPU` work-stealing OpenVINO 2026.4.1 C API, zero-copy `OutputView`, single-pass FFmpeg pipe, full CIE-Lab + K-Means++ (`A`/`B`/`REF`) team classifier, persistent 2D pitch tracks, and 100% API parity.
- **Zig-inspired SIMD SimCC Decoder**: Single-pass argmax + 33-bin local `expf` window (~31× fewer `expf` calls with mathematically identical output).
- **Rust-ported Multi-Hypothesis Homography**: `apply_remap` + score-ranked hypothesis selection + weighted normalized DLT + Huber IRLS + sparse Lucas-Kanade optical-flow bridge.
- **Frontend (SolidJS + TypeScript + Vite)**: 23.6 kB gzipped bundle, zero Virtual DOM overhead, 60fps Canvas2D overlay + 2D Tactical Radar, full 3 tabs (Studio & Radar, Test Lab, Dataset Curator).

## Quick Start
```powershell
.\start.ps1
```
- Backend: `http://127.0.0.1:8000` (`backend\build\pitchvision-best.exe` — standalone with bundled runtime DLLs)
- Frontend: `http://127.0.0.1:5173` (production build in `frontend\dist\`)

## Full-Match Benchmark Progression (`SMrVRXsjsxE`, 11,695 frames, 1080p)
| Configuration | Total | End-to-End FPS | Decode | Keypoints | Players | Post (`ms/f`) | Radar OK | Jitter |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Golden Combo (`model_F1` FP16 + `pvdet_A1_int8` + `kp_stride=2`)** | **94.24s** | **124.1** | 8.43s (1,386.9 FPS) | **85.52s (69.7 FPS, 5,961f)** | **85.93s (68.8 FPS, 5,914f)** | 6.82s (0.58) | 61.7% | **6.78px** |
| Full INT8 (`model_F1_int8` + `pvdet_A1_int8` + `kp_stride=2`) | 103.43s | 113.1 | 8.46s (1,383.1 FPS) | 94.21s (63.3 FPS, 5,961f) | 94.46s (62.6 FPS, 5,914f) | 7.19s (0.61) | 56.2% | 4.48px |
| Best Hybrid (`model_F1` FP16 + `pvdet_A1` FP16 + `kp_stride=2`) | 119.88s | 97.6 | 7.96s (1,470.1 FPS) | 113.44s (52.5 FPS, 5,961f) | 113.90s (51.9 FPS, 5,914f) | 4.95s (0.42) | 61.7% | 6.78px |
| Best Hybrid (`model_F1` FP16 + `pvdet_A1` FP16, `kp_stride=1`) | 131.53s | 88.9 | **6.90s (1,694.7 FPS)** | 126.31s (92.6 FPS, 11,695f) | 126.39s (46.8 FPS, 5,914f) | 4.14s (0.35) | 62.1% | 8.82px |
| C++20 | 132.64s | 88.2 | 6.94s (1,684.3 FPS) | 127.48s (91.7 FPS) | 127.57s (46.4 FPS) | 4.06s (0.35) | 62.0% | — |
| Zig 0.17.1 | 138.48s | 84.5 | 9.04s (1,294.2 FPS) | 133.59s (87.5 FPS) | 133.69s (44.2 FPS) | **3.80s (0.32)\*** | 60.9% | — |
| Rust | 139.33s | 83.9 | 17.92s (652.7 FPS) | 133.34s (87.7 FPS) | 133.44s (44.3 FPS) | 4.91s (0.42) | **65.6%** | — |
| Python (baseline) | 154.22s | 75.8 | 52.31s (223.6 FPS) | 139.30s (84.0 FPS) | 139.35s (42.4 FPS) | 13.86s (1.19) | 61.3% | — |
