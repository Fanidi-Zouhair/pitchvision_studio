# Build a 1-click Portable Windows Release Pack (zero Python / zero OpenVINO install required!)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$ver  = "v5.1.0"
$out  = Join-Path $root "dist_release\PitchVisionStudio-$ver-win64"

if (Test-Path $out) { Remove-Item -Recurse -Force $out }
New-Item -ItemType Directory -Force -Path "$out\ov_libs","$out\backend\models","$out\backend\uploads","$out\backend\outputs" | Out-Null

# 1. Copy Tauri Desktop App + C++20 Hybrid Backend + MinGW runtime DLLs
$tauriExe = Join-Path $root "desktop_apps\tauri_app\src-tauri\target\release\pitchvision-tauri.exe"
if (-not (Test-Path $tauriExe)) {
  $tauriExe = Join-Path $root "desktop\src-tauri\target\release\pitchvision-tauri.exe"
}
Copy-Item $tauriExe "$out\PitchVisionStudio.exe" -Force
Copy-Item "$root\backend\build\pitchvision-best.exe" "$out\" -Force
Copy-Item "$root\backend\build\*.dll" "$out\" -Force

# 2. Bundle OpenVINO C runtime + CPU/GPU/NPU plugins (runs on ANY Windows PC!)
$ovLibs = "$env:USERPROFILE\AppData\Roaming\Python\Python314\site-packages\openvino\libs"
if (Test-Path $ovLibs) {
  Copy-Item "$ovLibs\*.dll","$ovLibs\plugins.xml" "$out\ov_libs\" -Force -ErrorAction SilentlyContinue
}

# 3. Copy versioned production models + SHA-256 manifest
$prodModels = @(
  "model_F1_fused_fp16.xml","model_F1_fused_fp16.bin",
  "pvdet_A1_fused_int8.xml","pvdet_A1_fused_int8.bin",
  "pvdet_A1_fused_fp16.xml","pvdet_A1_fused_fp16.bin",
  "model_F1_fused_int8.xml","model_F1_fused_int8.bin",
  "model_D_fp16.xml","model_D_fp16.bin",
  "models_manifest.json"
)
foreach ($f in $prodModels) {
  $p = Join-Path "$root\backend\models" $f
  if (Test-Path $p) { Copy-Item $p "$out\backend\models\" -Force }
}

# 4. Copy small sample test clip + GT
$sample = Join-Path $root "backend\uploads\Video Project 2.mp4"
if (Test-Path $sample) { Copy-Item $sample "$out\backend\uploads\" -Force }
$gt = Join-Path $root "backend\outputs\Video Project 2_user_gt.json"
if (Test-Path $gt) { Copy-Item $gt "$out\backend\outputs\" -Force }

$mb = [math]::Round(((Get-ChildItem $out -Recurse -File | Measure-Object Length -Sum).Sum / 1MB), 1)
Write-Host "Portable Release Pack built at: $out ($mb MB)"
