"""Unified VCS event abstraction for webhook handling and review comment posting."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional

from codelens.models import ReviewReport


@dataclass
class VCSPullRequestEvent:
    provider: str
    repo_name: str
    pr_number: int
    pr_title: str
    author: str
    base_branch: str
    head_branch: str
    diff_url: str = ""
    api_base: str = ""
    head_sha: str = ""
    raw_diff: str = ""


class VCSProvider(ABC):
    """Abstract interface implemented by GitHub, GitLab, and Bitbucket providers."""

    name: str

    @abstractmethod
    def verify_webhook(self, payload: bytes, headers: Dict[str, str]) -> bool:
        """Verify HMAC or token signature on incoming webhook requests."""

    @abstractmethod
    def parse_pull_request_event(self, payload: dict, headers: Dict[str, str]) -> Optional[VCSPullRequestEvent]:
        """Extract normalized PR/MR metadata or return None if event should be ignored."""

    @abstractmethod
    async def fetch_diff(self, event: VCSPullRequestEvent) -> str:
        """Download the unified git diff for the pull/merge request."""

    @abstractmethod
    async def post_review_summary(self, event: VCSPullRequestEvent, report: ReviewReport) -> bool:
        """Post structured markdown review comments back to the VCS provider."""


def format_pr_markdown_summary(report: ReviewReport) -> str:
    """Format a ReviewReport into an actionable PR/MR review comment."""
    lines = [
        f"## CodeLens AI Review — Score: **{report.quality_score:.1f}/100** (`{report.risk_level.upper()}` risk)",
        "",
        report.summary,
        "",
        f"**Model:** `{report.model_used}` | **Files changed:** {report.files_changed} | **Cross-file refs:** {len(report.context_references)}",
        "",
    ]
    if not report.findings:
        lines.append("No security, architectural, or correctness issues detected.")
        return "\n".join(lines)

    lines.append("### Actionable Findings")
    for f in report.findings[:15]:
        cwe = f" ({f.cwe_id})" if f.cwe_id else ""
        lines.append(f"- **[{f.severity.upper()} | {f.category}]** `{f.file_path}:{f.line}` — **{f.title}**{cwe}")
        lines.append(f"  - *Why:* {f.rationale}")
        if f.cross_file_impact:
            lines.append(f"  - *Cross-file impact:* {f.cross_file_impact}")
        if f.suggested_fix:
            lines.append(f"  - *Suggested fix:* `{f.suggested_fix}`")
    return "\n".join(lines)
