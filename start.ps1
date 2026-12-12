# PitchVision Studio v5.0 — Root Launcher (C++20 Hybrid Backend + Obsidian SolidJS Frontend)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$exe  = Join-Path $root "backend\build\pitchvision-best.exe"
$fe   = Join-Path $root "frontend"

if (-not (Test-Path $exe)) {
  Write-Error "Backend binary not found at $exe. Build it first with: cmake -S backend -B backend/build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build backend/build -j"
}

Write-Host "Starting PitchVision Studio v5.0 (C++20 Hybrid • 124 FPS) on http://127.0.0.1:8000 ..."
$be = Start-Process -FilePath $exe -WorkingDirectory (Join-Path $root "backend") -PassThru
try {
  Write-Host "Starting Obsidian SolidJS frontend on http://127.0.0.1:5173 ..."
  Push-Location $fe
  if (-not (Test-Path "node_modules")) { npm ci }
  npm run dev -- --host 127.0.0.1 --port 5173
} finally {
  Pop-Location
  if ($be -and -not $be.HasExited) { Stop-Process -Id $be.Id -Force }
}
