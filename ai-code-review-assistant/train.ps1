# Resource-Maximizing QLoRA Training Launcher
$ErrorActionPreference = "Stop"

$VenvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    & (Join-Path $PSScriptRoot "setup.ps1")
}

Write-Host "Preparing code review dataset (curated + HuggingFace + local git mining)..." -ForegroundColor Cyan
& $VenvPython -m training.prepare_dataset --out .\data\datasets --hf-limit 200 --mine-repo .

Write-Host "Launching QLoRA fine-tuning on max GPU/CPU resources..." -ForegroundColor Yellow
& $VenvPython -m codelens train --epochs 3

Write-Host "Evaluating fine-tuned LoRA adapter on validation split..." -ForegroundColor Cyan
& $VenvPython -m codelens eval

Write-Host "`nTraining & evaluation complete! Start the dashboard with .\run.ps1" -ForegroundColor Green
