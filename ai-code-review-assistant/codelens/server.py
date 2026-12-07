"""FastAPI backend for CodeLens AI: Dashboard API, Review Runner, and Multi-VCS Webhooks."""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import psutil
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from codelens.config import build_training_plan
from codelens.models import DiffReviewRequest, ReviewFinding, ReviewReport
from codelens.reviewer import lora_reviewer, run_code_review
from codelens.storage import ReviewStore
from codelens.vcs.bitbucket import BitbucketProvider
from codelens.vcs.github import GitHubProvider
from codelens.vcs.gitlab import GitLabProvider
from codelens.vcs.local_git import get_local_git_diff

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

app = FastAPI(title="CodeLens AI Code Review Assistant", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_VCS_PROVIDERS = {
    "github": GitHubProvider(),
    "gitlab": GitLabProvider(),
    "bitbucket": BitbucketProvider(),
}


class LocalGitReviewRequest(BaseModel):
    repo_path: str
    target: str = "HEAD"
    repo_name: Optional[str] = None
    pr_title: str = "Local Git Diff Review"
    provider_override: Optional[str] = None


@app.get("/")
async def serve_dashboard():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return {"status": "CodeLens API running", "docs": "/docs"}
    return FileResponse(index_path)


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
        '<rect width="64" height="64" rx="14" fill="#0a0e17"/>'
        '<path d="M24 20 L12 32 L24 44 M40 20 L52 32 L40 44" fill="none" stroke="#22d3ee" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>'
        '<line x1="35" y1="16" x2="29" y2="48" stroke="#3b82f6" stroke-width="5" stroke-linecap="round"/>'
        '</svg>'
    )
    return Response(content=svg, media_type="image/svg+xml")


@app.get("/api/dashboard")
async def get_dashboard(repo: Optional[str] = None):
    return ReviewStore().get_dashboard_summary(repo_filter=repo)


@app.post("/api/review")
async def review_diff(req: DiffReviewRequest):
    return await run_code_review(req)


@app.post("/api/review/git")
async def review_local_git(req: LocalGitReviewRequest):
    try:
        diff_text = get_local_git_diff(req.repo_path, req.target)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if not diff_text.strip():
        raise HTTPException(status_code=400, detail="No diff changes found for the selected git target.")

    repo_label = req.repo_name or Path(req.repo_path).resolve().name
    return await run_code_review(
        DiffReviewRequest(
            repo_name=repo_label,
            pr_title=req.pr_title,
            vcs_provider="local",
            repo_path=req.repo_path,
            diff_text=diff_text,
            provider_override=req.provider_override,
        )
    )


@app.post("/api/webhooks/{provider_name}")
async def handle_vcs_webhook(provider_name: str, request: Request):
    provider = _VCS_PROVIDERS.get(provider_name.lower())
    if provider is None:
        raise HTTPException(status_code=404, detail=f"Unsupported VCS provider: {provider_name}")

    raw_body = await request.body()
    headers = {k.lower(): v for k, v in request.headers.items()}
    if not provider.verify_webhook(raw_body, headers):
        raise HTTPException(status_code=401, detail="Invalid webhook signature")

    payload = json.loads(raw_body.decode("utf-8"))
    event = provider.parse_pull_request_event(payload, headers)
    if event is None:
        return {"status": "ignored", "reason": "Not an actionable PR/MR event"}

    diff_text = await provider.fetch_diff(event)
    report = await run_code_review(
        DiffReviewRequest(
            repo_name=event.repo_name,
            pr_number=event.pr_number,
            pr_title=event.pr_title,
            author=event.author,
            vcs_provider=provider.name,  # type: ignore[arg-type]
            base_branch=event.base_branch,
            head_branch=event.head_branch,
            diff_text=diff_text,
        )
    )

    posted = await provider.post_review_summary(event, report)
    if posted:
        report.posted_to_vcs = True
        ReviewStore().save_review(report)

    return report


@app.get("/api/hardware")
async def get_hardware():
    vm = psutil.virtual_memory()
    plan = build_training_plan()
    return {
        "cpu_cores": os.cpu_count() or 1,
        "cpu_percent": psutil.cpu_percent(interval=None),
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_used_gb": round(vm.used / (1024**3), 2),
        "gpu_name": plan.gpu_name,
        "vram_total_mb": plan.vram_total_mb,
        "training_profile": plan.profile_name,
        "base_coder_model": plan.base_model,
        "lora_r": plan.lora_r,
        "max_seq_length": plan.max_seq_length,
        "lora_adapter_ready": lora_reviewer.is_available(),
    }


@app.post("/api/demo/seed")
async def seed_sample_history():
    """Populate realistic multi-PR history for exploring team dashboard trends."""
    store = ReviewStore()
    now = datetime.now(timezone.utc)
    samples = [
        ("acme/payments-api", 101, "Add legacy invoice export", "alice", "github", 62.0, "critical", [
            ReviewFinding(severity="critical", category="security", file_path="api/export.py", line=34, title="SQL Injection in invoice filter", rationale="f-string SQL query allows arbitrary injection.", suggested_fix='cursor.execute("SELECT * FROM invoices WHERE org = ?", (org,))', cwe_id="CWE-89"),
            ReviewFinding(severity="medium", category="architecture", file_path="api/export.py", line=12, title="Direct DB import from presentation controller", rationale="Bypasses repository boundary.", suggested_fix="Inject InvoiceRepository."),
        ]),
        ("acme/payments-api", 108, "Refactor settlement batch worker", "bob", "github", 76.0, "high", [
            ReviewFinding(severity="high", category="performance", file_path="workers/settle.py", line=45, title="Blocking requests.post inside async loop", rationale="Stalls worker event loop.", suggested_fix="Use httpx.AsyncClient."),
        ]),
        ("acme/auth-gateway", 42, "Rotate signing keys via KMS", "carol", "gitlab", 89.0, "moderate", [
            ReviewFinding(severity="medium", category="correctness", file_path="auth/keys.py", line=19, title="Mutable default cache dict", rationale="Shared default across calls.", suggested_fix="Default to None."),
        ]),
        ("acme/payments-api", 115, "Enforce parameterized SQL + async HTTP client", "alice", "bitbucket", 96.5, "low", []),
    ]
    for idx, (repo, pr_num, title, author, vcs, score, risk, findings) in enumerate(samples):
        ts = (now - timedelta(days=(len(samples) - idx) * 2)).isoformat()
        store.save_review(
            ReviewReport(
                review_id=f"demo_{uuid.uuid4().hex[:8]}",
                created_at=ts,
                repo_name=repo,
                pr_number=pr_num,
                pr_title=title,
                author=author,
                vcs_provider=vcs,
                quality_score=score,
                risk_level=risk,  # type: ignore[arg-type]
                files_changed=3,
                lines_added=48,
                lines_removed=19,
                summary=f"Historical sample review for {title}.",
                findings=findings,
                context_references=[],
                model_used="local_lora:Qwen2.5-Coder-1.5B-Instruct",
                latency_ms=412.0,
            )
        )
    return {"seeded": len(samples)}
