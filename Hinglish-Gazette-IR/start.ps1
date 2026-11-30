<#
.SYNOPSIS
    One-click launcher for Hinglish-Gazette-IR (FastAPI + Streamlit).
.EXAMPLE
    .\start.ps1
    .\start.ps1 -UiOnly
    .\start.ps1 -Offline
#>
param(
    [switch]$UiOnly,
    [switch]$Offline,
    [switch]$BuildMissing,
    [int]$ApiPort = 8000,
    [int]$UiPort = 8501
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    throw "Virtual environment not found at $PythonExe. Run 'uv venv .venv' and install requirements.txt first."
}

$env:KMP_DUPLICATE_LIB_OK = "TRUE"
if ($Offline) {
    $env:HF_HUB_OFFLINE = "1"
}

if ($BuildMissing) {
    if (-not (Test-Path "data\cleaned\documents.jsonl")) {
        Write-Host "[Setup] Running Phase 1 PDF extraction & cleaning..." -ForegroundColor Cyan
        & $PythonExe "scripts\run_phase1.py"
    }
    if (-not (Test-Path "data\index\faiss.index")) {
        Write-Host "[Setup] Building Phase 2-5 chunks, BM25 & FAISS indices..." -ForegroundColor Cyan
        & $PythonExe "scripts\build_indices.py"
    }
}

if (-not $UiOnly) {
    Write-Host "[Launcher] Starting FastAPI backend on http://127.0.0.1:$ApiPort ..." -ForegroundColor Green
    $apiProc = Start-Process -FilePath $PythonExe `
        -ArgumentList "-m", "uvicorn", "src.api:app", "--host", "127.0.0.1", "--port", "$ApiPort" `
        -WorkingDirectory $ProjectRoot `
        -PassThru

    $env:GAZETTE_API_URL = "http://127.0.0.1:$ApiPort"
    Write-Host "[Launcher] Waiting for FastAPI /health..." -ForegroundColor Yellow
    for ($i = 0; $i -lt 25; $i++) {
        Start-Sleep -Seconds 1
        try {
            $resp = Invoke-WebRequest -Uri "http://127.0.0.1:$ApiPort/health" -UseBasicParsing -TimeoutSec 2
            if ($resp.StatusCode -eq 200) {
                Write-Host "[Launcher] FastAPI is ready!" -ForegroundColor Green
                break
            }
        } catch {
            # Keep waiting until API finishes loading indices
        }
    }
}

Write-Host "[Launcher] Starting Streamlit UI on http://localhost:$UiPort ..." -ForegroundColor Green
try {
    & $PythonExe -m streamlit run "app.py" --server.port "$UiPort" --browser.gatherUsageStats false
} finally {
    if ($apiProc -and -not $apiProc.HasExited) {
        Write-Host "[Launcher] Stopping FastAPI backend (PID $($apiProc.Id))..." -ForegroundColor Yellow
        Stop-Process -Id $apiProc.Id -Force -ErrorAction SilentlyContinue
    }
}
