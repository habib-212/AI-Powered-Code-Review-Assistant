"""Pydantic schemas for code reviews, context graphs, VCS webhooks, training runs, and quality metrics."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


SeverityLevel = Literal["critical", "high", "medium", "low", "info"]
CategoryType = Literal["security", "architecture", "performance", "correctness", "maintainability"]


class ReviewFinding(BaseModel):
    severity: SeverityLevel
    category: CategoryType
    file_path: str
    line: int = 1
    title: str
    rationale: str
    cross_file_impact: str = ""
    suggested_fix: str = ""
    cwe_id: Optional[str] = None
    confidence: float = 0.85


class ContextReference(BaseModel):
    file_path: str
    symbol_name: str
    relation: Literal["defines", "imports", "calls", "caller", "similar"]
    line: int = 1
    snippet: str


class DiffReviewRequest(BaseModel):
    repo_name: str = "local/workspace"
    pr_number: Optional[int] = None
    pr_title: str = "Manual Diff Review"
    author: str = "developer"
    vcs_provider: Literal["local", "github", "gitlab", "bitbucket"] = "local"
    base_branch: str = "main"
    head_branch: str = "feature"
    repo_path: Optional[str] = None
    diff_text: str = Field(..., min_length=1)
    provider_override: Optional[str] = None


class ReviewReport(BaseModel):
    review_id: str
    created_at: str
    repo_name: str
    pr_number: Optional[int] = None
    pr_title: str
    author: str
    vcs_provider: str
    quality_score: float
    risk_level: Literal["low", "moderate", "high", "critical"]
    files_changed: int
    lines_added: int
    lines_removed: int
    summary: str
    findings: List[ReviewFinding]
    context_references: List[ContextReference]
    model_used: str
    latency_ms: float
    posted_to_vcs: bool = False


class QualityTrendPoint(BaseModel):
    review_id: str
    created_at: str
    repo_name: str
    pr_title: str
    quality_score: float
    critical_count: int
    high_count: int
    security_count: int
    architecture_count: int


class DashboardSummary(BaseModel):
    total_reviews: int
    avg_quality_score: float
    total_findings: int
    security_findings: int
    architecture_findings: int
    repos_tracked: int
    trend: List[QualityTrendPoint]
    recent_reviews: List[ReviewReport]
    training_runs: List[Dict[str, Any]]
