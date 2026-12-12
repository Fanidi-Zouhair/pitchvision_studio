# Verify SHA-256 integrity of all production models in backend/models/
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$modelsDir = Join-Path $root "backend\models"
$manifestPath = Join-Path $modelsDir "models_manifest.json"

if (-not (Test-Path $manifestPath)) {
  Write-Error "models_manifest.json not found at $manifestPath"
}

$manifest = Get-Content $manifestPath -Raw | ConvertFrom-Json
$ok = 0; $fail = 0
foreach ($entry in $manifest.models) {
  $p = Join-Path $modelsDir $entry.file
  if (-not (Test-Path $p)) {
    Write-Host "[MISSING] $($entry.file)" -ForegroundColor Red
    $fail++
    continue
  }
  $h = (Get-FileHash -Algorithm SHA256 $p).Hash.ToLower()
  if ($h -eq $entry.sha256.ToLower()) {
    Write-Host "[OK]      $($entry.file) ($($entry.size_mb) MB)" -ForegroundColor Green
    $ok++
  } else {
    Write-Host "[MISMATCH] $($entry.file) expected=$($entry.sha256) got=$h" -ForegroundColor Red
    $fail++
  }
}
Write-Host "`nSummary: $ok OK, $fail failed."
if ($fail -gt 0) { exit 1 }
