# Start CodeLens AI Dashboard & Multi-VCS Webhook Server
$ErrorActionPreference = "Stop"

$VenvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    & (Join-Path $PSScriptRoot "setup.ps1")
}

Write-Host "Starting CodeLens AI Dashboard at http://127.0.0.1:8001 ..." -ForegroundColor Cyan
& $VenvPython -m codelens serve --port 8001
