# AgriSarthi AI — Windows Development Startup
# Run from: agrisarthi\agrisarthi\
# Usage: .\scripts\dev_start.ps1

$ErrorActionPreference = "Stop"
$ROOT = Split-Path -Parent $MyInvocation.MyCommand.Path | Split-Path -Parent

Write-Host ""
Write-Host "Starting AgriSarthi AI..." -ForegroundColor Green
Write-Host ""

# ── Backend ──────────────────────────────────────────────────
$backendDir = Join-Path $ROOT "backend"

if (-not (Test-Path "$backendDir\.env")) {
    Copy-Item "$backendDir\.env.example" "$backendDir\.env"
    Write-Host "Created backend\.env — add your GROQ_API_KEY" -ForegroundColor Yellow
}

Write-Host "Starting backend on http://localhost:8000 ..." -ForegroundColor Cyan
$backend = Start-Process powershell -ArgumentList `
    "-NoExit", "-Command", `
    "cd '$backendDir'; uvicorn app.main:app --reload --host 0.0.0.0 --port 8000" `
    -PassThru

# ── Frontend ─────────────────────────────────────────────────
$frontendDir = Join-Path $ROOT "frontend"

if (-not (Test-Path "$frontendDir\.env.local")) {
    Copy-Item "$frontendDir\.env.example" "$frontendDir\.env.local"
}

Write-Host "Starting frontend on http://localhost:3000 ..." -ForegroundColor Cyan
$frontend = Start-Process powershell -ArgumentList `
    "-NoExit", "-Command", `
    "cd '$frontendDir'; npm install --silent; npm run dev" `
    -PassThru

Write-Host ""
Write-Host "AgriSarthi AI is running:" -ForegroundColor Green
Write-Host "  Backend  -> http://localhost:8000" -ForegroundColor White
Write-Host "  Frontend -> http://localhost:3000" -ForegroundColor White
Write-Host "  API Docs -> http://localhost:8000/docs" -ForegroundColor White
Write-Host ""
Write-Host "Close the two opened PowerShell windows to stop." -ForegroundColor Gray