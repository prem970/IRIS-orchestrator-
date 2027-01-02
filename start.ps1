# IRIS — Start everything (API server + Dashboard)
# Usage: .\start.ps1

Write-Host "Starting IRIS..." -ForegroundColor Cyan

# Copy .env if needed
if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host ".env created from .env.example" -ForegroundColor Yellow
}

# Create required data directories
if (-not (Test-Path "data/experience_store")) {
    New-Item -ItemType Directory -Path "data/experience_store" -Force | Out-Null
}
if (-not (Test-Path "results")) {
    New-Item -ItemType Directory -Path "results" -Force | Out-Null
}

$cwd = Get-Location

# Free port 8000 if in use
$existing = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue
if ($existing) {
    Write-Host "Freeing port 8000 (PID: $($existing.OwningProcess))..." -ForegroundColor Yellow
    Stop-Process -Id $existing.OwningProcess -Force -ErrorAction SilentlyContinue
}

# Launch API Server in background window
Write-Host "Launching IRIS API Server on http://localhost:8000..." -ForegroundColor Green
$apiProcess = Start-Process python -ArgumentList "-m", "iris.cli", "serve" -WorkingDirectory $cwd -PassThru

# Launch Dashboard in background window
Write-Host "Launching Dashboard on http://localhost:3000..." -ForegroundColor Green
$dashCwd = Join-Path $cwd "dashboard"
if (Test-Path (Join-Path $dashCwd "package.json")) {
    $dashProcess = Start-Process npm -ArgumentList "run", "dev" -WorkingDirectory $dashCwd -PassThru
} else {
    Write-Host "No dashboard code in this repository; only the API was started." -ForegroundColor Yellow
}

Write-Host ""
Write-Host "IRIS is running!" -ForegroundColor Cyan
Write-Host "  API Server: http://localhost:8000" -ForegroundColor White
Write-Host "  Dashboard:  http://localhost:3000" -ForegroundColor White
Write-Host "  API Docs:   http://localhost:8000/docs" -ForegroundColor White
Write-Host ""
