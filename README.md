[README.md](https://github.com/user-attachments/files/35987766/README.md)
# CodeLens AI — Context-Aware Code Review Assistant

CodeLens AI is an end-to-end AI code review platform combining **cross-file AST dependency analysis**, **QLoRA LLM fine-tuning on code review data**, **GitHub/GitLab/Bitbucket webhook integrations**, and an **Engineering Team Quality Dashboard**.

## Key Capabilities

1. **Cross-File Codebase Context Graph (`codelens/context_graph.py`)**:
   - Indexes repositories in parallel across CPU cores, extracting Python AST definitions, imports, call sites, and JS/TS/Go/Rust/Java symbols.
   - Pulls caller/callee context across multiple files for every changed hunk and detects circular import dependencies.
2. **Security & Architectural Analysis (`codelens/static_analyzer.py`, `codelens/reviewer.py`)**:
   - Flags SQL injection (`CWE-89`), OS command injection (`CWE-78`), hardcoded secrets (`CWE-798`), unsafe deserialization (`CWE-502`), path traversal (`CWE-22`), TLS bypass (`CWE-295`), blocking calls in `async def`, mutable defaults, and layer violations—with concrete `suggested_fix` patches.
3. **Resource-Maximizing QLoRA Fine-Tuning (`training/`)**:
   - Automatically profiles GPU VRAM & CPU cores (`codelens/config.py`).
   - On **NVIDIA GTX 1650 (4 GB VRAM)** + **8 CPU cores**: fine-tunes **`Qwen/Qwen2.5-Coder-1.5B-Instruct`** (or **`3B-Instruct`** with `--profile gtx1650_ultra`) using **4-bit NF4 QLoRA (`r=32, alpha=64`)**, all 7 linear projections, `paged_adamw_8bit`, gradient checkpointing, FP16 compute, and multi-core dataset mapping.
   - Auto-scales to `Qwen2.5-Coder-7B`/`14B` on larger GPUs (`>=12 GB` / `>=24 GB` VRAM).
4. **Multi-VCS Webhooks (`codelens/vcs/`)**:
   - Verifies signatures, fetches PR/MR diffs, and posts inline markdown summaries for **GitHub**, **GitLab**, **Bitbucket**, and **local Git** (`staged`, `HEAD`, `main..HEAD`).
5. **Engineering Quality Dashboard (`static/` + `codelens/storage.py`)**:
   - Tracks code quality scores, security findings, architectural issues, PR reviews, and QLoRA training metrics over time in SQLite.

## Quick Start (Windows PowerShell)

### 1. Setup Environment & CUDA PyTorch
```powershell
cd C:\Users\ASUS\ai-code-review-assistant
.\setup.ps1
```

### 2. Fine-Tune the Code Review Model (Max GPU/CPU Resources)
```powershell
.\train.ps1
```
To push the 4 GB GTX 1650 even harder with the 3B model:
```powershell
.\.venv\Scripts\python.exe -m codelens train --profile gtx1650_ultra --epochs 3 --mine-repo C:\path\to\your\repo
```

### 3. Launch the Engineering Dashboard & Webhook Server
```powershell
.\run.ps1
```
Open **http://127.0.0.1:8001** in your browser.

### 4. CLI Usage & Webhook Endpoints
```powershell
# Review staged or branch changes in any local git repository
.\.venv\Scripts\python.exe -m codelens review --repo C:\path\to\repo --target HEAD

# Webhook endpoints (expose with ngrok/Cloudflare Tunnel for live GitHub/GitLab/Bitbucket events)
# POST http://127.0.0.1:8001/api/webhooks/github
# POST http://127.0.0.1:8001/api/webhooks/gitlab
# POST http://127.0.0.1:8001/api/webhooks/bitbucket
```
