# CodeLens AI Setup Script (Windows CUDA + uv/venv)
$ErrorActionPreference = "Stop"

Write-Host "=== CodeLens AI Setup ===" -ForegroundColor Cyan

if (-not (Test-Path ".venv")) {
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        Write-Host "Creating .venv with uv..." -ForegroundColor Yellow
        uv venv .venv --python 3.11
    } else {
        Write-Host "Creating .venv with python -m venv..." -ForegroundColor Yellow
        python -m venv .venv
    }
}

$VenvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

Write-Host "Installing CUDA-enabled PyTorch (for GPU QLoRA training & inference)..." -ForegroundColor Yellow
if (Get-Command uv -ErrorAction SilentlyContinue) {
    uv pip install --python $VenvPython torch --index-url https://download.pytorch.org/whl/cu124
    Write-Host "Installing CodeLens dependencies (transformers, peft, trl, bitsandbytes, FastAPI)..." -ForegroundColor Yellow
    uv pip install --python $VenvPython -r requirements.txt
    uv pip install --python $VenvPython -e . --no-deps
} else {
    & $VenvPython -m pip install --upgrade pip
    & $VenvPython -m pip install torch --index-url https://download.pytorch.org/whl/cu124
    & $VenvPython -m pip install -r requirements.txt
    & $VenvPython -m pip install -e . --no-deps
}

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example." -ForegroundColor Green
}

Write-Host "Detected hardware & QLoRA training plan:" -ForegroundColor Cyan
& $VenvPython -m codelens hardware

Write-Host "`nSetup complete! Run .\train.ps1 to fine-tune the model, or .\run.ps1 to start the dashboard." -ForegroundColor Green
