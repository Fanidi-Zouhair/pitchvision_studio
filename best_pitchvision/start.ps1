# PitchVision Studio — Single-Exe Launcher (C++20 SIMD Backend + Embedded SolidJS UI)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$exe  = Join-Path $root "backend\build\pitchvision-best.exe"

if (-not (Test-Path $exe)) {
  Write-Error "Backend binary not found at $exe. Build it first with cmake --build backend/build."
}

# Clean up any stale instance on port 8000
Get-Process -Name "pitchvision-best" -ErrorAction SilentlyContinue | Stop-Process -Force

Write-Host "Starting PitchVision Studio (Single-Exe) on http://127.0.0.1:8000 ..."
$be = Start-Process -FilePath $exe -WorkingDirectory (Join-Path $root "backend") -PassThru
try {
  # Wait briefly for health endpoint before opening browser
  for ($i = 0; $i -lt 30; $i++) {
    Start-Sleep -Milliseconds 200
    try {
      $r = Invoke-WebRequest -Uri "http://127.0.0.1:8000/api/health" -UseBasicParsing -TimeoutSec 2
      if ($r.StatusCode -eq 200) { break }
    } catch {}
  }
  Write-Host "Ready! Opening http://127.0.0.1:8000 (Ctrl+C to stop)"
  Start-Process "http://127.0.0.1:8000"
  Wait-Process -Id $be.Id
} finally {
  if ($be -and -not $be.HasExited) { Stop-Process -Id $be.Id -Force }
}
